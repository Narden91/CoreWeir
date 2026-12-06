"""RTX 5080 (sm_120) steady-state CoreWeir silicon benchmark.

Controls against five measurement confounders:
  1. Fixed-duration steady-state co-location loop with bounded background ring (depth 4)
     so urgent and background streams overlap for 100% of the timed window (zero drain tail).
  2. Per-Green-Context warmup (>= 16 launches on both streams) before timing to remove
     lazy cuBLAS handle / context init p99 spikes.
  3. Consistent NVML hardware energy counter across 100% of trials (window >= 1.5 s),
     also logging trapezoidal power energy side-by-side for verification.
  4. Clock-normalized latency (kcycles = latency_ms * sm_clock_mhz) to separate pure
     spatial SM isolation from laptop power-cap DVFS clock boosts.
  5. Solo baseline latency and SLA-compliant CoreWeir goodput (eta_CW), where urgent
     completions that exceed the regime latency SLA receive zero goodput credit.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sys
import time
from typing import Callable

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.cuda import DeviceSmInfo, NvmlMonitor, PowerSampler, SiliconController  # noqa: E402
from src.cuda.controller import GreenContextPool  # noqa: E402

OUTPUT_PATH = ROOT_DIR / "outputs" / "rtx5080_silicon_bench.json"


@dataclass(frozen=True)
class SoloBaseline:
    regime: str
    solo_p50_ms: float
    solo_p95_ms: float
    solo_p99_ms: float
    sla_ms: float
    mean_sm_clock_mhz: float


@dataclass(frozen=True)
class TrialResult:
    regime: str
    condition: str
    round_idx: int
    urgent_sms: int
    background_sms: int
    n_urgent_samples: int
    urgent_p50_ms: float
    urgent_p95_ms: float
    urgent_p99_ms: float
    urgent_p50_kcycles: float
    sla_ms: float
    sla_hit_rate: float
    bg_completed_ops: int
    bg_throughput_unit: str
    bg_throughput: float
    duration_s: float
    energy_j: float
    hw_energy_j: float | None
    trap_energy_j: float
    energy_source: str
    mean_power_w: float
    power_limit_w: float
    mean_temp_c: float
    mean_sm_clock_mhz: float
    mean_gpu_util_pct: float
    mean_mem_util_pct: float
    thermal_throttle_frac: float
    power_throttle_frac: float
    raw_goodput_per_j: float
    sla_goodput_per_j: float
    sla_urgent_ops_per_j: float
    goodput_unit: str


def _warmup_gpu(seconds: float = 2.5) -> None:
    a = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
    b = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
    t_end = time.perf_counter() + seconds
    while time.perf_counter() < t_end:
        _ = a @ b
    torch.cuda.synchronize()


def _bootstrap_ci95(values: list[float], seed: int = 20261204) -> tuple[float, float]:
    arr = np.asarray(values, dtype=float)
    if len(arr) < 2:
        val = float(arr[0]) if len(arr) == 1 else 0.0
        return (val, val)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(2000, len(arr)))
    meds = np.median(arr[idx], axis=1)
    return (float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5)))


def _measure_solo(
    regime: str,
    launch_urgent: Callable[[torch.cuda.Stream | torch.cuda.ExternalStream], None],
    mon: NvmlMonitor,
    n_warmup: int = 20,
    n_samples: int = 120,
) -> SoloBaseline:
    stream = torch.cuda.Stream(priority=0)
    for _ in range(n_warmup):
        launch_urgent(stream)
    stream.synchronize()

    lat_ms: list[float] = []
    clocks: list[int] = []
    ev_start = torch.cuda.Event(enable_timing=True)
    ev_end = torch.cuda.Event(enable_timing=True)
    for i in range(n_samples):
        ev_start.record(stream)
        launch_urgent(stream)
        ev_end.record(stream)
        ev_end.synchronize()
        lat_ms.append(float(ev_start.elapsed_time(ev_end)))
        if i % 10 == 0:
            clocks.append(mon.snapshot().sm_clock_mhz)

    arr = np.asarray(lat_ms, dtype=float)
    p50 = float(np.percentile(arr, 50))
    p95 = float(np.percentile(arr, 95))
    p99 = float(np.percentile(arr, 99))
    # SLA = generous multiple of isolated solo latency (2.5x p50, floored at 1.5x p95).
    sla_ms = max(2.5 * p50, 1.5 * p95)
    return SoloBaseline(
        regime=regime,
        solo_p50_ms=p50,
        solo_p95_ms=p95,
        solo_p99_ms=p99,
        sla_ms=sla_ms,
        mean_sm_clock_mhz=float(np.mean(clocks)) if clocks else 0.0,
    )


def _run_steady_state_trial(
    *,
    regime: str,
    condition: str,
    round_idx: int,
    urgent_sms: int,
    bg_sms: int,
    urgent_stream: torch.cuda.Stream | torch.cuda.ExternalStream,
    bg_stream: torch.cuda.Stream | torch.cuda.ExternalStream,
    launch_urgent: Callable[[torch.cuda.Stream | torch.cuda.ExternalStream], None],
    launch_bg: Callable[[torch.cuda.Stream | torch.cuda.ExternalStream], None],
    urgent_work_per_op: float,
    bg_work_per_op: float,
    throughput_unit: str,
    throughput_scale: float,
    goodput_unit: str,
    solo: SoloBaseline,
    mon: NvmlMonitor,
    window_s: float = 1.6,
    bg_ring_depth: int = 4,
    warmup_ops: int = 16,
) -> TrialResult:
    """Measure steady-state co-location over a fixed wall-clock window with zero drain-tail bias."""
    # Warm up both streams inside this exact Green Context before recording any telemetry.
    for _ in range(warmup_ops):
        launch_bg(bg_stream)
        launch_urgent(urgent_stream)
    torch.cuda.synchronize()

    bg_events = [torch.cuda.Event(enable_timing=False) for _ in range(bg_ring_depth)]
    u_start = torch.cuda.Event(enable_timing=True)
    u_end = torch.cuda.Event(enable_timing=True)

    # Pre-fill bounded background ring so the GPU is saturated at t = 0.
    for ev in bg_events:
        launch_bg(bg_stream)
        ev.record(bg_stream)

    lat_ms: list[float] = []
    bg_completed = 0
    power_limit_w = mon.snapshot().power_limit_w

    with PowerSampler(mon, interval_s=0.01) as sampler:
        t_end = time.perf_counter() + window_s
        u_start.record(urgent_stream)
        launch_urgent(urgent_stream)
        u_end.record(urgent_stream)

        while time.perf_counter() < t_end:
            # Keep background ring saturated without building unbounded backlog.
            for ev in bg_events:
                if ev.query():
                    bg_completed += 1
                    launch_bg(bg_stream)
                    ev.record(bg_stream)

            if u_end.query():
                lat_ms.append(float(u_start.elapsed_time(u_end)))
                u_start.record(urgent_stream)
                launch_urgent(urgent_stream)
                u_end.record(urgent_stream)
            else:
                time.sleep(0.0001)

    # Drain leftover ring ops OUTSIDE PowerSampler so drain-only execution never biases energy.
    torch.cuda.synchronize()
    assert sampler.result is not None
    ew = sampler.result

    arr = np.asarray(lat_ms if lat_ms else [0.0], dtype=float)
    p50 = float(np.percentile(arr, 50))
    p95 = float(np.percentile(arr, 95))
    p99 = float(np.percentile(arr, 99))
    sla_hits = int(np.sum(arr <= solo.sla_ms)) if lat_ms else 0
    sla_hit_rate = sla_hits / max(len(lat_ms), 1)

    bg_work = bg_completed * bg_work_per_op
    raw_u_work = len(lat_ms) * urgent_work_per_op
    sla_u_work = sla_hits * urgent_work_per_op
    energy_j = max(ew.energy_j, 1e-6)

    return TrialResult(
        regime=regime,
        condition=condition,
        round_idx=round_idx,
        urgent_sms=urgent_sms,
        background_sms=bg_sms,
        n_urgent_samples=len(lat_ms),
        urgent_p50_ms=p50,
        urgent_p95_ms=p95,
        urgent_p99_ms=p99,
        urgent_p50_kcycles=p50 * ew.mean_sm_clock_mhz,
        sla_ms=solo.sla_ms,
        sla_hit_rate=sla_hit_rate,
        bg_completed_ops=bg_completed,
        bg_throughput_unit=throughput_unit,
        bg_throughput=(bg_work * throughput_scale) / ew.duration_s,
        duration_s=ew.duration_s,
        energy_j=ew.energy_j,
        hw_energy_j=ew.hw_energy_j,
        trap_energy_j=ew.trap_energy_j,
        energy_source=ew.energy_source,
        mean_power_w=ew.mean_power_w,
        power_limit_w=power_limit_w,
        mean_temp_c=ew.mean_temp_c,
        mean_sm_clock_mhz=ew.mean_sm_clock_mhz,
        mean_gpu_util_pct=ew.mean_gpu_util_pct,
        mean_mem_util_pct=ew.mean_mem_util_pct,
        thermal_throttle_frac=ew.thermal_throttle_frac,
        power_throttle_frac=ew.power_throttle_frac,
        raw_goodput_per_j=(bg_work + raw_u_work) / energy_j,
        sla_goodput_per_j=(bg_work + sla_u_work) / energy_j,
        sla_urgent_ops_per_j=sla_hits / energy_j,
        goodput_unit=goodput_unit,
    )


def _build_regimes(ctrl: SiliconController) -> list[dict[str, object]]:
    # 1. Compute-bound FMA (SM pipeline limited)
    bg_blocks = 240
    bg_n = bg_blocks * 256
    bg_iters = 8_000
    fma_out = torch.empty(bg_n, device="cuda", dtype=torch.float32)

    u_blocks = 32
    u_n = u_blocks * 256 * 4
    u_fma = 256
    u_in = torch.randn(u_n, device="cuda", dtype=torch.float32)
    u_out = torch.empty(u_blocks, device="cuda", dtype=torch.float32)

    # 2. Memory-bandwidth-bound float4 triad (384 MB >> 48 MB L2)
    triad_n = 32 * 1024 * 1024
    triad_a = torch.randn(triad_n, device="cuda", dtype=torch.float32)
    triad_b = torch.randn(triad_n, device="cuda", dtype=torch.float32)
    triad_c = torch.empty(triad_n, device="cuda", dtype=torch.float32)
    mu_n = 4 * 1024 * 1024
    mu_blocks = 128
    mu_in = torch.randn(mu_n, device="cuda", dtype=torch.float32)
    mu_out = torch.empty(mu_blocks, device="cuda", dtype=torch.float32)

    # 3. PyTorch FP16 Tensor Core co-location
    gemm_bg_a = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
    gemm_bg_b = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
    gemm_u_a = torch.randn(256, 4096, device="cuda", dtype=torch.float16)
    gemm_u_b = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)

    torch.cuda.synchronize()

    return [
        {
            "regime": "compute_bound_fma",
            "launch_bg": lambda s: ctrl.launch_fma_compute(int(s.cuda_stream), fma_out, bg_iters, bg_blocks),
            "launch_urgent": lambda s: ctrl.launch_urgent_reduce(int(s.cuda_stream), u_in, u_out, u_fma, u_blocks),
            "bg_work_per_op": (bg_n * bg_iters * 8.0) / 1e9,  # GFLOP
            "urgent_work_per_op": (u_n * u_fma * 2.0) / 1e9,  # GFLOP
            "throughput_unit": "TFLOP/s",
            "throughput_scale": 1e-3,
            "goodput_unit": "GFLOP/J",
        },
        {
            "regime": "memory_bound_triad",
            "launch_bg": lambda s: ctrl.launch_stream_triad(
                int(s.cuda_stream), triad_a, triad_b, triad_c, 1.5, 480
            ),
            "launch_urgent": lambda s: ctrl.launch_urgent_reduce(int(s.cuda_stream), mu_in, mu_out, 2, mu_blocks),
            "bg_work_per_op": (triad_n * 12.0) / 1e9,  # GB moved
            "urgent_work_per_op": (mu_n * 4.0) / 1e9,  # GB moved
            "throughput_unit": "GB/s",
            "throughput_scale": 1.0,
            "goodput_unit": "GB/J",
        },
        {
            "regime": "pytorch_fp16_gemm",
            "launch_bg": lambda s: _torch_matmul(s, gemm_bg_a, gemm_bg_b),
            "launch_urgent": lambda s: _torch_matmul(s, gemm_u_a, gemm_u_b),
            "bg_work_per_op": (2.0 * 4096 * 4096 * 4096) / 1e9,  # GFLOP
            "urgent_work_per_op": (2.0 * 256 * 4096 * 4096) / 1e9,  # GFLOP
            "throughput_unit": "TFLOP/s",
            "throughput_scale": 1e-3,
            "goodput_unit": "GFLOP/J",
        },
    ]


def _torch_matmul(
    stream: torch.cuda.Stream | torch.cuda.ExternalStream, a: torch.Tensor, b: torch.Tensor
) -> None:
    with torch.cuda.stream(stream):
        _ = a @ b


def _aggregate(
    trials: list[TrialResult], solos: dict[str, SoloBaseline]
) -> dict[str, dict[str, dict[str, object]]]:
    grouped: dict[str, dict[str, list[TrialResult]]] = {}
    for t in trials:
        grouped.setdefault(t.regime, {}).setdefault(t.condition, []).append(t)

    summary: dict[str, dict[str, dict[str, object]]] = {}
    for regime, conds in grouped.items():
        solo = solos[regime]
        summary[regime] = {}
        for cond, rows in conds.items():
            p99_ci = _bootstrap_ci95([r.urgent_p99_ms for r in rows])
            eta_ci = _bootstrap_ci95([r.sla_goodput_per_j for r in rows])
            sources = sorted({r.energy_source for r in rows})
            summary[regime][cond] = {
                "n_trials": len(rows),
                "total_urgent_samples": int(sum(r.n_urgent_samples for r in rows)),
                "urgent_sms": rows[0].urgent_sms,
                "background_sms": rows[0].background_sms,
                "solo_p50_ms": round(solo.solo_p50_ms, 4),
                "sla_ms": round(solo.sla_ms, 4),
                "urgent_p50_ms": round(float(np.median([r.urgent_p50_ms for r in rows])), 4),
                "urgent_p95_ms": round(float(np.median([r.urgent_p95_ms for r in rows])), 4),
                "urgent_p99_ms": round(float(np.median([r.urgent_p99_ms for r in rows])), 4),
                "urgent_p99_ci95": [round(p99_ci[0], 4), round(p99_ci[1], 4)],
                "urgent_p50_kcycles": round(float(np.median([r.urgent_p50_kcycles for r in rows])), 1),
                "sla_hit_rate": round(float(np.median([r.sla_hit_rate for r in rows])), 4),
                "bg_throughput": round(float(np.median([r.bg_throughput for r in rows])), 2),
                "bg_throughput_unit": rows[0].bg_throughput_unit,
                "mean_power_w": round(float(np.median([r.mean_power_w for r in rows])), 2),
                "mean_temp_c": round(float(np.median([r.mean_temp_c for r in rows])), 1),
                "mean_sm_clock_mhz": round(float(np.median([r.mean_sm_clock_mhz for r in rows])), 1),
                "mean_mem_util_pct": round(float(np.median([r.mean_mem_util_pct for r in rows])), 1),
                "power_throttle_frac": round(float(np.median([r.power_throttle_frac for r in rows])), 2),
                "raw_goodput_per_j": round(float(np.median([r.raw_goodput_per_j for r in rows])), 2),
                "sla_goodput_per_j": round(float(np.median([r.sla_goodput_per_j for r in rows])), 2),
                "sla_goodput_ci95": [round(eta_ci[0], 2), round(eta_ci[1], 2)],
                "sla_urgent_ops_per_j": round(float(np.median([r.sla_urgent_ops_per_j for r in rows])), 2),
                "goodput_unit": rows[0].goodput_unit,
                "energy_sources": sources,
            }
    return summary


def main(rounds: int = 2, window_s: float = 1.6) -> None:
    ctrl = SiliconController()
    info: DeviceSmInfo = ctrl.query_sm_info()
    regimes = _build_regimes(ctrl)

    print(
        f"Device: {info.device_name} (sm_{info.compute_capability.replace('.', '')}, "
        f"{info.total_sms} SMs, {info.l2_cache_mb:.0f} MB L2, {info.total_memory_mb:.0f} MB VRAM)"
    )
    print(
        f"SM Partition Constraints: min={info.min_partition_size} SMs, "
        f"coscheduled_alignment={info.coscheduled_alignment} SMs"
    )
    print("Warming up GPU to stabilize Dynamic Boost clocks...")
    _warmup_gpu(seconds=2.5)

    trials: list[TrialResult] = []
    solos: dict[str, SoloBaseline] = {}

    with NvmlMonitor() as mon, GreenContextPool(ctrl, urgent_targets=(8, 16, 24)) as pool:
        print(f"Pre-allocated GreenContextPool ({len(pool.labels)} states) in {pool.init_ms:.2f} ms")
        for reg in regimes:
            name = str(reg["regime"])
            solos[name] = _measure_solo(name, reg["launch_urgent"], mon)  # type: ignore[arg-type]
            sb = solos[name]
            print(
                f"  Solo [{name}]: p50={sb.solo_p50_ms:.3f} ms, p95={sb.solo_p95_ms:.3f} ms, "
                f"SLA={sb.sla_ms:.3f} ms (SM={sb.mean_sm_clock_mhz:.0f} MHz)"
            )

        labels = list(pool.labels)
        for rnd in range(rounds):
            order = labels if (rnd % 2 == 0) else list(reversed(labels))
            for cond in order:
                pair = pool.get(cond)
                for reg in regimes:
                    name = str(reg["regime"])
                    trials.append(
                        _run_steady_state_trial(
                            regime=name,
                            condition=cond,
                            round_idx=rnd,
                            urgent_sms=pair.urgent_sms,
                            bg_sms=pair.background_sms,
                            urgent_stream=pair.urgent_stream,
                            bg_stream=pair.background_stream,
                            launch_urgent=reg["launch_urgent"],  # type: ignore[arg-type]
                            launch_bg=reg["launch_bg"],  # type: ignore[arg-type]
                            urgent_work_per_op=float(reg["urgent_work_per_op"]),  # type: ignore[arg-type]
                            bg_work_per_op=float(reg["bg_work_per_op"]),  # type: ignore[arg-type]
                            throughput_unit=str(reg["throughput_unit"]),
                            throughput_scale=float(reg["throughput_scale"]),  # type: ignore[arg-type]
                            goodput_unit=str(reg["goodput_unit"]),
                            solo=solos[name],
                            mon=mon,
                            window_s=window_s,
                        )
                    )

    summary = _aggregate(trials, solos)
    sources_all = sorted({t.energy_source for t in trials})
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "device": asdict(info),
        "rounds": rounds,
        "window_s": window_s,
        "energy_sources_observed": sources_all,
        "solos": {k: asdict(v) for k, v in solos.items()},
        "summary": summary,
        "raw_trials": [asdict(t) for t in trials],
    }
    OUTPUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"\nEnergy meter(s) used across all {len(trials)} trials: {sources_all}")
    print("\n=== RTX 5080 Steady-State Silicon Benchmark (Medians across ABBA rounds) ===")
    for regime, conds in summary.items():
        sb = solos[regime]
        print(f"\n[{regime}] (solo p50={sb.solo_p50_ms:.3f} ms, SLA={sb.sla_ms:.3f} ms)")
        header = (
            f"{'Condition':<16} {'SM(U/B)':>7} {'N':>5} {'p50(ms)':>8} {'p99(ms)':>8} "
            f"{'kCyc':>7} {'SLA%':>6} {'BG Rate':>12} {'P(W)':>6} {'SM':>5} {'Mem%':>5} "
            f"{'SLA Eta_CW':>14} {'U-SLA/J':>8}"
        )
        print(header)
        print("-" * len(header))
        for cond, m in conds.items():
            sm_str = f"{m['urgent_sms']}/{m['background_sms']}"
            bg_str = f"{m['bg_throughput']} {m['bg_throughput_unit']}"
            eta_str = f"{m['sla_goodput_per_j']} {m['goodput_unit']}"
            print(
                f"{cond:<16} {sm_str:>7} {m['total_urgent_samples']:>5} "
                f"{m['urgent_p50_ms']:>8.3f} {m['urgent_p99_ms']:>8.3f} "
                f"{m['urgent_p50_kcycles']:>7.0f} {100.0 * float(m['sla_hit_rate']):>5.1f}% "
                f"{bg_str:>12} {m['mean_power_w']:>6.1f} {m['mean_sm_clock_mhz']:>5.0f} "
                f"{m['mean_mem_util_pct']:>4.0f}% {eta_str:>14} {m['sla_urgent_ops_per_j']:>8.2f}"
            )
    print(f"\nSaved full results to: {OUTPUT_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RTX 5080 steady-state CoreWeir silicon benchmark.")
    parser.add_argument("--rounds", type=int, default=2, help="Number of ABBA rounds (default: 2).")
    parser.add_argument("--window-s", type=float, default=1.6, help="Steady-state window per trial in seconds.")
    args = parser.parse_args()
    main(rounds=args.rounds, window_s=args.window_s)
