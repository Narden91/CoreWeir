"""Pre-allocated Green Context pool and closed-loop silicon SM controller for RTX 5080."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Sequence

import numpy as np
import torch

from src.cuda.nvml_telemetry import GpuSnapshot
from src.cuda.silicon import (
    DeviceSmInfo,
    GreenContextSplit,
    SiliconController,
    evaluate_split_safety,
)


@dataclass(frozen=True)
class StreamPair:
    label: str
    urgent_sms: int
    background_sms: int
    urgent_stream: torch.cuda.Stream | torch.cuda.ExternalStream
    background_stream: torch.cuda.Stream | torch.cuda.ExternalStream
    is_partitioned: bool


@dataclass(frozen=True)
class ControlDecision:
    step: int
    previous_label: str
    next_label: str
    action: str  # "hold" | "step_up" | "step_down" | "rollback_mem_bound" | "thermal_fallback"
    reason: str
    observed_p95_ms: float
    sla_ms: float
    mem_util_pct: int
    thermal_headroom_c: float
    switch_cost_ms: float


class GreenContextPool:
    """Pre-allocates hardware-aligned Green Context splits once so runtime switching is an O(1) stream swap."""

    def __init__(
        self,
        controller: SiliconController,
        urgent_targets: Sequence[int] = (8, 16, 24),
    ) -> None:
        self._controller = controller
        self.sm_info: DeviceSmInfo = controller.query_sm_info()
        self._splits: list[GreenContextSplit] = []
        self._pairs: dict[str, StreamPair] = {}
        self._order: list[str] = []
        self._closed = False

        t0 = time.perf_counter()
        unpart_u = torch.cuda.Stream(priority=0)
        unpart_b = torch.cuda.Stream(priority=0)
        self._pairs["unpartitioned"] = StreamPair(
            label="unpartitioned",
            urgent_sms=self.sm_info.total_sms,
            background_sms=self.sm_info.total_sms,
            urgent_stream=unpart_u,
            background_stream=unpart_b,
            is_partitioned=False,
        )
        self._order.append("unpartitioned")

        align = max(self.sm_info.min_partition_size, self.sm_info.coscheduled_alignment)
        seen_sms: set[int] = set()
        for target in sorted(urgent_targets):
            snapped = max(self.sm_info.min_partition_size, (int(target) // align) * align)
            if snapped in seen_sms:
                continue
            verdict = evaluate_split_safety(self.sm_info, snapped)
            if not verdict.passed:
                continue
            sp = controller.create_split(snapped, enforce_safety=True)
            seen_sms.add(sp.urgent_sms)
            self._splits.append(sp)
            label = f"green_{sp.urgent_sms}u_{sp.background_sms}b"
            self._pairs[label] = StreamPair(
                label=label,
                urgent_sms=sp.urgent_sms,
                background_sms=sp.background_sms,
                urgent_stream=sp.urgent_torch_stream,
                background_stream=sp.background_torch_stream,
                is_partitioned=True,
            )
            self._order.append(label)

        self.init_ms = (time.perf_counter() - t0) * 1000.0

    @property
    def labels(self) -> tuple[str, ...]:
        return tuple(self._order)

    def get(self, label: str) -> StreamPair:
        if self._closed:
            raise RuntimeError("GreenContextPool is closed.")
        return self._pairs[label]

    def __enter__(self) -> GreenContextPool:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        if self._closed:
            return
        for sp in self._splits:
            sp.close()
        self._splits.clear()
        self._closed = True


class AdaptiveSiliconController:
    """Closed-loop SM partition controller driven by live CUDA Event latency and NVML telemetry.

    Policy:
      - Zero runtime profiler overhead (no Nsight replay).
      - Safety check blocks partitions during thermal throttling or low thermal headroom.
      - Regime guard detects memory-bandwidth degradation when a small SM slice slows urgent work
        compared to the prior unpartitioned state and rolls back or avoids the degraded slice.
      - Hysteresis + cooldown prevent thrashing between adjacent SM partitions.
    """

    def __init__(
        self,
        pool: GreenContextPool,
        sla_ms: float,
        *,
        up_margin: float = 1.0,
        down_margin: float = 0.55,
        confirm_steps: int = 2,
        cooldown_steps: int = 1,
        min_thermal_headroom_c: float = 8.0,
        mem_bw_threshold_pct: int = 50,
    ) -> None:
        if sla_ms <= 0.0:
            raise ValueError("sla_ms must be positive.")
        self._pool = pool
        self.sla_ms = float(sla_ms)
        self._up_margin = up_margin
        self._down_margin = down_margin
        self._confirm_steps = max(1, confirm_steps)
        self._cooldown_steps = max(0, cooldown_steps)
        self._min_headroom_c = min_thermal_headroom_c
        self._mem_bw_threshold_pct = mem_bw_threshold_pct

        self._labels = pool.labels
        self._state_idx = 0  # start at "unpartitioned"
        self._step = 0
        self._breach_streak = 0
        self._slack_streak = 0
        self._cooldown_left = 0
        self._last_transition: tuple[int, int, float] | None = None  # (from_idx, to_idx, prev_p95_ms)
        self._blocked_small_slice_steps = 0
        self.history: list[ControlDecision] = []

    @property
    def active_label(self) -> str:
        return self._labels[self._state_idx]

    @property
    def active_pair(self) -> StreamPair:
        return self._pool.get(self.active_label)

    def _switch_to(self, target_idx: int) -> float:
        t0 = time.perf_counter()
        self._state_idx = target_idx
        _ = self._pool.get(self._labels[target_idx])
        return (time.perf_counter() - t0) * 1000.0

    def observe_and_decide(
        self, latencies_ms: Sequence[float], snapshot: GpuSnapshot
    ) -> ControlDecision:
        if not latencies_ms:
            raise ValueError("latencies_ms must contain at least one CUDA Event timing sample.")

        self._step += 1
        prev_idx = self._state_idx
        prev_label = self._labels[prev_idx]
        p95 = float(np.percentile(np.asarray(latencies_ms, dtype=float), 95))

        if self._blocked_small_slice_steps > 0:
            self._blocked_small_slice_steps -= 1

        # 1. Thermal safety guard always overrides performance optimization.
        if snapshot.is_thermal_throttled or snapshot.thermal_headroom_c < self._min_headroom_c:
            self._breach_streak = 0
            self._slack_streak = 0
            self._last_transition = None
            if prev_idx != 0:
                sw_ms = self._switch_to(0)
                return self._record(
                    prev_label, "thermal_fallback",
                    f"Thermal guard triggered (headroom {snapshot.thermal_headroom_c:.1f} C, "
                    f"throttled={snapshot.is_thermal_throttled}); reverted to unpartitioned",
                    p95, snapshot, sw_ms,
                )
            return self._record(
                prev_label, "hold",
                f"Thermal guard active (headroom {snapshot.thermal_headroom_c:.1f} C); holding unpartitioned",
                p95, snapshot, 0.0,
            )

        # 2. Memory-bandwidth regime guard: if stepping from unpartitioned -> smallest split worsened p95,
        # avoid staying trapped in an under-provisioned memory-bound slice (e.g. 8/52 on GDDR7 triad).
        if self._last_transition is not None:
            from_idx, to_idx, prev_p95 = self._last_transition
            self._last_transition = None
            worsened_ratio = p95 / max(prev_p95, 1e-6)
            if (
                from_idx == 0
                and to_idx == 1
                and prev_idx == 1
                and (
                    (worsened_ratio > 1.05 and snapshot.mem_util_pct >= self._mem_bw_threshold_pct)
                    or worsened_ratio > 1.20
                )
            ):
                self._breach_streak = 0
                self._slack_streak = 0
                self._cooldown_left = self._cooldown_steps
                self._blocked_small_slice_steps = 4
                # If unpartitioned already met SLA (or no wider split exists), revert to unpartitioned;
                # otherwise skip the narrow slice to a wider SM partition that can issue enough memory requests.
                if prev_p95 <= self.sla_ms or len(self._labels) <= 2:
                    target = 0
                    reason = (
                        f"Small slice degraded p95 ({prev_p95:.3f} -> {p95:.3f} ms, mem={snapshot.mem_util_pct}%); "
                        "rolled back to unpartitioned"
                    )
                else:
                    target = 2
                    reason = (
                        f"Small slice degraded memory-bound p95 ({prev_p95:.3f} -> {p95:.3f} ms, "
                        f"mem={snapshot.mem_util_pct}%); widened to {self._labels[target]}"
                    )
                sw_ms = self._switch_to(target)
                return self._record(prev_label, "rollback_mem_bound", reason, p95, snapshot, sw_ms)

        # Track hysteresis streaks.
        if p95 > self.sla_ms * self._up_margin:
            self._breach_streak += 1
            self._slack_streak = 0
        elif p95 < self.sla_ms * self._down_margin:
            self._slack_streak += 1
            self._breach_streak = 0
        else:
            self._breach_streak = 0
            self._slack_streak = 0

        if self._cooldown_left > 0:
            self._cooldown_left -= 1
            return self._record(prev_label, "hold", "Cooldown active after recent partition switch", p95, snapshot, 0.0)

        # 3. Step up on confirmed SLA breach (or immediate step-up on severe > 1.5x SLA breach).
        severe_breach = p95 > self.sla_ms * 1.5
        if (self._breach_streak >= self._confirm_steps or severe_breach) and prev_idx < len(self._labels) - 1:
            next_idx = prev_idx + 1
            if next_idx == 1 and self._blocked_small_slice_steps > 0 and len(self._labels) > 2:
                next_idx = 2
            pair = self._pool.get(self._labels[next_idx])
            verdict = evaluate_split_safety(
                self._pool.sm_info,
                pair.urgent_sms,
                snapshot=snapshot,
                min_thermal_headroom_c=self._min_headroom_c,
            )
            if verdict.passed:
                self._breach_streak = 0
                self._slack_streak = 0
                self._cooldown_left = self._cooldown_steps
                self._last_transition = (prev_idx, next_idx, p95)
                sw_ms = self._switch_to(next_idx)
                return self._record(
                    prev_label, "step_up",
                    f"Urgent p95 {p95:.3f} ms > SLA {self.sla_ms:.3f} ms; switched to {self._labels[next_idx]}",
                    p95, snapshot, sw_ms,
                )

        # 4. Step down when latency has ample slack to return SMs to background work.
        if self._slack_streak >= self._confirm_steps and prev_idx > 0:
            next_idx = prev_idx - 1
            if next_idx == 1 and self._blocked_small_slice_steps > 0:
                next_idx = 0
            self._breach_streak = 0
            self._slack_streak = 0
            self._cooldown_left = self._cooldown_steps
            sw_ms = self._switch_to(next_idx)
            return self._record(
                prev_label, "step_down",
                f"Urgent p95 {p95:.3f} ms < {self._down_margin:.0%} of SLA; reclaimed SMs -> {self._labels[next_idx]}",
                p95, snapshot, sw_ms,
            )

        return self._record(
            prev_label, "hold",
            f"Holding {prev_label} (p95={p95:.3f} ms vs SLA={self.sla_ms:.3f} ms)",
            p95, snapshot, 0.0,
        )

    def _record(
        self,
        prev_label: str,
        action: str,
        reason: str,
        p95_ms: float,
        snapshot: GpuSnapshot,
        switch_cost_ms: float,
    ) -> ControlDecision:
        dec = ControlDecision(
            step=self._step,
            previous_label=prev_label,
            next_label=self.active_label,
            action=action,
            reason=reason,
            observed_p95_ms=p95_ms,
            sla_ms=self.sla_ms,
            mem_util_pct=snapshot.mem_util_pct,
            thermal_headroom_c=snapshot.thermal_headroom_c,
            switch_cost_ms=switch_cost_ms,
        )
        self.history.append(dec)
        return dec
