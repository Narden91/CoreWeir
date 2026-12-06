"""RTX 5080 (sm_120) Phase 3 CUDA silicon tests: NVML, Green Contexts, pool, safety check, closed-loop controller."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.cuda import (
    AdaptiveSiliconController,
    GpuSnapshot,
    GreenContextPool,
    NvmlMonitor,
    PowerSampler,
    SiliconController,
    evaluate_split_safety,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")


@pytest.fixture(scope="module")
def controller() -> SiliconController:
    return SiliconController()


def _make_snapshot(
    *,
    temp_c: int = 58,
    temp_slowdown_c: int = 97,
    mem_util_pct: int = 25,
    throttle_mask: int = 0,
) -> GpuSnapshot:
    return GpuSnapshot(
        timestamp_s=0.0,
        power_w=50.0,
        power_limit_w=55.0,
        temp_c=temp_c,
        temp_slowdown_c=temp_slowdown_c,
        sm_clock_mhz=1000,
        mem_clock_mhz=10000,
        gpu_util_pct=95,
        mem_util_pct=mem_util_pct,
        throttle_mask=throttle_mask,
        throttle_labels=("sw_thermal_slowdown",) if (throttle_mask & 0x20) else (),
        energy_mj=None,
    )


def test_nvml_live_snapshot_and_dual_energy_window():
    with NvmlMonitor() as mon:
        snap = mon.snapshot()
        assert 0.5 < snap.power_w < 600.0
        assert 15 <= snap.temp_c <= 105
        assert snap.sm_clock_mhz > 0
        assert 0.0 <= snap.soh_score <= 100.0

        with PowerSampler(mon, interval_s=0.01) as sampler:
            a = torch.randn(2048, 2048, device="cuda", dtype=torch.float16)
            for _ in range(15):
                _ = a @ a
            torch.cuda.synchronize()

        assert sampler.result is not None
        assert sampler.result.duration_s > 0.0
        assert sampler.result.energy_j > 0.0
        assert sampler.result.trap_energy_j > 0.0
        assert sampler.result.samples >= 2
        assert sampler.result.energy_source in ("nvml_hardware_counter", "nvml_power_trapezoid")


def test_safety_check_blocks_invalid_splits_and_thermal_throttle(controller: SiliconController):
    info = controller.query_sm_info()
    assert info.total_sms > 0
    assert info.min_partition_size > 0

    assert not evaluate_split_safety(info, urgent_sms=1).passed
    assert not evaluate_split_safety(info, urgent_sms=info.total_sms).passed
    if info.coscheduled_alignment > 1:
        assert not evaluate_split_safety(info, urgent_sms=info.min_partition_size + 1).passed

    valid_urgent = max(info.min_partition_size, info.coscheduled_alignment * 2)
    hot = _make_snapshot(temp_c=92, temp_slowdown_c=97, throttle_mask=0x20)
    hot_verdict = evaluate_split_safety(info, urgent_sms=valid_urgent, snapshot=hot)
    assert not hot_verdict.passed
    assert any("Thermal" in r or "thermal" in r for r in hot_verdict.reasons)

    cool = _make_snapshot(temp_c=55, temp_slowdown_c=97, throttle_mask=0)
    assert evaluate_split_safety(info, urgent_sms=valid_urgent, snapshot=cool).passed


def test_green_context_hardware_smid_disjointness_and_pytorch_interop(controller: SiliconController):
    info = controller.query_sm_info()
    urgent_req = max(info.min_partition_size, info.coscheduled_alignment * 2)

    with controller.create_split(urgent_req) as split:
        assert split.urgent_sms >= urgent_req
        assert split.background_sms > 0
        assert split.urgent_sms + split.background_sms == info.total_sms

        urgent_smids = controller.probe_sm_ids(split.urgent_stream_ptr, num_blocks=256, spin_cycles=3_000_000)
        bg_smids = controller.probe_sm_ids(split.background_stream_ptr, num_blocks=256, spin_cycles=3_000_000)
        assert len(urgent_smids) == split.urgent_sms
        assert len(bg_smids) == split.background_sms
        assert urgent_smids.isdisjoint(bg_smids)

        # Synchronize default stream first because Green Context streams are CU_STREAM_NON_BLOCKING.
        a = torch.randn(1024, 1024, device="cuda", dtype=torch.float16)
        b = torch.randn(1024, 1024, device="cuda", dtype=torch.float16)
        torch.cuda.synchronize()
        with torch.cuda.stream(split.urgent_torch_stream):
            c_u = a @ b
        with torch.cuda.stream(split.background_torch_stream):
            c_b = a @ b
        torch.cuda.synchronize()
        assert torch.allclose(c_u, c_b, rtol=1e-2, atol=1e-1)


def test_pool_and_adaptive_controller_policy_transitions(controller: SiliconController):
    with GreenContextPool(controller, urgent_targets=(8, 16, 24)) as pool:
        assert pool.labels[0] == "unpartitioned"
        assert len(pool.labels) >= 3
        assert pool.init_ms < 200.0

        # 1. Hysteresis step-up -> hold -> step-down -> thermal fallback
        ctrl = AdaptiveSiliconController(pool, sla_ms=3.0, confirm_steps=2, cooldown_steps=0)
        cool = _make_snapshot(temp_c=58, mem_util_pct=20)

        d1 = ctrl.observe_and_decide([3.4, 3.5, 3.6], cool)
        assert d1.action == "hold"  # 1st mild breach does not thrash
        d2 = ctrl.observe_and_decide([3.4, 3.5, 3.6], cool)
        assert d2.action == "step_up"
        assert d2.next_label == pool.labels[1]
        assert d2.switch_cost_ms < 1.0  # O(1) pre-allocated stream swap

        # Inside [0.55*SLA, SLA] -> hold
        d3 = ctrl.observe_and_decide([2.2, 2.3, 2.4], cool)
        assert d3.action == "hold"

        # Ample slack (< 0.55 * 3.0 = 1.65 ms) for 2 steps -> reclaim SMs
        d4 = ctrl.observe_and_decide([1.0, 1.1, 1.2], cool)
        assert d4.action == "hold"
        d5 = ctrl.observe_and_decide([1.0, 1.1, 1.2], cool)
        assert d5.action == "step_down"
        assert d5.next_label == "unpartitioned"

        # Severe breach (> 1.5 * SLA) steps up immediately, then thermal throttle forces fallback
        d6 = ctrl.observe_and_decide([5.5, 5.8, 6.0], cool)
        assert d6.action == "step_up"
        hot = _make_snapshot(temp_c=92, temp_slowdown_c=97, throttle_mask=0x20)
        d7 = ctrl.observe_and_decide([2.0, 2.1, 2.2], hot)
        assert d7.action == "thermal_fallback"
        assert d7.next_label == "unpartitioned"

        # 2. Memory-bandwidth regime guard detects 8/52 degradation and widens out of small slice
        mem_ctrl = AdaptiveSiliconController(pool, sla_ms=1.0, confirm_steps=1, cooldown_steps=0)
        mem_snap = _make_snapshot(temp_c=58, mem_util_pct=85)
        dm1 = mem_ctrl.observe_and_decide([1.2, 1.25, 1.3], mem_snap)
        assert dm1.action == "step_up" and dm1.next_label == pool.labels[1]
        # Small slice worsened latency under high memory utilization -> must NOT stay trapped at 8/52
        dm2 = mem_ctrl.observe_and_decide([1.5, 1.55, 1.6], mem_snap)
        assert dm2.action == "rollback_mem_bound"
        assert dm2.next_label == pool.labels[2]


def test_live_closed_loop_convergence_on_rtx5080(controller: SiliconController):
    """Run real FP16 Tensor Core co-location on RTX 5080 and verify closed-loop SLA recovery."""
    bg_a = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
    bg_b = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
    u_a = torch.randn(256, 4096, device="cuda", dtype=torch.float16)
    u_b = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
    torch.cuda.synchronize()

    with NvmlMonitor() as mon, GreenContextPool(controller, urgent_targets=(8, 16, 24)) as pool:
        # Warm up every pool state briefly so cuBLAS handles are initialized.
        for label in pool.labels:
            pair = pool.get(label)
            for _ in range(4):
                with torch.cuda.stream(pair.background_stream):
                    _ = bg_a @ bg_b
                with torch.cuda.stream(pair.urgent_stream):
                    _ = u_a @ u_b
        torch.cuda.synchronize()

        def sample_window(pair, n_urgent: int = 20) -> list[float]:
            bg_events = [torch.cuda.Event(enable_timing=False) for _ in range(3)]
            for ev in bg_events:
                with torch.cuda.stream(pair.background_stream):
                    _ = bg_a @ bg_b
                ev.record(pair.background_stream)

            u_s = torch.cuda.Event(enable_timing=True)
            u_e = torch.cuda.Event(enable_timing=True)
            lats: list[float] = []
            for _ in range(n_urgent):
                for ev in bg_events:
                    if ev.query():
                        with torch.cuda.stream(pair.background_stream):
                            _ = bg_a @ bg_b
                        ev.record(pair.background_stream)
                with torch.cuda.stream(pair.urgent_stream):
                    u_s.record(pair.urgent_stream)
                    _ = u_a @ u_b
                    u_e.record(pair.urgent_stream)
                u_e.synchronize()
                lats.append(float(u_s.elapsed_time(u_e)))
            torch.cuda.synchronize()
            return lats

        # Measure unpartitioned p95 first, then set SLA at 65% of unpartitioned contention latency.
        base_lats = sample_window(pool.get("unpartitioned"), n_urgent=20)
        base_p95 = float(np.percentile(base_lats, 95))
        sla_ms = base_p95 * 0.65

        loop = AdaptiveSiliconController(pool, sla_ms=sla_ms, confirm_steps=1, cooldown_steps=0)
        loop.observe_and_decide(base_lats, mon.snapshot())
        assert loop.active_label != "unpartitioned"

        for _ in range(3):
            lats = sample_window(loop.active_pair, n_urgent=20)
            dec = loop.observe_and_decide(lats, mon.snapshot())
            if dec.observed_p95_ms <= sla_ms:
                break

        final_p95 = loop.history[-1].observed_p95_ms
        assert final_p95 < base_p95, f"Expected Green Context split to reduce p95 ({final_p95:.3f} vs {base_p95:.3f})"
        assert final_p95 <= sla_ms * 1.10
