//! Zero-CUDA integration tests for CoreWeir's portable L0–L3 stack:
//! - Online roofline regime epochs, `probe_unpart` / `rollback_mem_bound` control logic (`src/roofline.rs`)
//! - Thermal safety barrier & dynamic DVFS power-cap advisor (including restore on breach/hazard)
//! - 4-tier closed-loop load-conserving hierarchical benchmark with multi-seed CIs & 4-arm ablations (`src/hierarchy.rs`)
//! - Hardware-honesty invariants ensuring simulated backends/telemetry never masquerade as real GPUs
//!
//! Note: All relative `eta_CW` / SLA comparisons executed against `SimulatedGpuBackend` are
//! **simulator physics and control-logic sanity checks**, not independent physical hardware proof.

use coreweir::backend::{
    DeviceCapabilities, GpuPartitionBackend, GpuVendor, PartitionCapability, SimWorkloadKind,
    SimulatedGpuBackend, DEFAULT_SIM_URGENT_RATE_OPS_S,
};
use coreweir::hierarchy::{run_hierarchy_benchmark, HierarchyConfig};
use coreweir::nvml::{GpuSnapshot, THERMAL_THROTTLE_MASK};
use coreweir::roofline::{
    RooflineConfig, RooflineEtaController, RooflineObservation, WorkloadRegime,
};
use coreweir::telemetry::{discover_telemetry, SimulatedTelemetryProvider, TelemetryProvider};

fn sla_hits(latencies_ms: &[f64], urgent_ops: u64, sla_ms: f64) -> f64 {
    if latencies_ms.is_empty() {
        return 0.0;
    }
    let hits = latencies_ms.iter().filter(|&&v| v <= sla_ms).count();
    (urgent_ops as f64) * ((hits as f64) / (latencies_ms.len() as f64))
}

#[test]
fn roofline_phase_shift_isolates_compute_and_rolls_back_on_memory_bw() {
    let sla_ms = 1.65;
    let window_s = 0.25;
    let seed_base = 20_261_204_u64;

    // 3-phase workload: 12 ComputeBound -> 12 MemoryBwBound -> 12 ComputeBound.
    let mut schedule = Vec::with_capacity(36);
    schedule.extend(std::iter::repeat_n(SimWorkloadKind::ComputeBound, 12));
    schedule.extend(std::iter::repeat_n(SimWorkloadKind::MemoryBwBound, 12));
    schedule.extend(std::iter::repeat_n(SimWorkloadKind::ComputeBound, 12));

    let mut sim_adapt = SimulatedGpuBackend::rtx5080_like(0, &[8, 16, 24]);
    let mut sim_base = SimulatedGpuBackend::rtx5080_like(0, &[8, 16, 24]);
    let cfg = RooflineConfig {
        alpha_ewma: 0.45,
        confirm_steps: 1,
        cooldown_steps: 1,
        mem_block_steps: 4,
        ..RooflineConfig::default()
    };
    let mut ctrl = RooflineEtaController::new(sla_ms, cfg).expect("init RooflineEtaController");

    let mut adapt_useful = 0.0_f64;
    let mut adapt_total = 0.0_f64;
    let mut adapt_energy = 0.0_f64;

    let mut base_useful = 0.0_f64;
    let mut base_total = 0.0_f64;
    let mut base_energy = 0.0_f64;

    let mut phase1_partitioned = false;
    let mut phase2_saw_membw_regime = false;
    let mut phase2_probed_or_rolled_back = false;
    let mut phase2_reached_unpartitioned = false;
    let mut phase3_partitioned = false;
    let initial_epoch = ctrl.regime_epoch();

    for (step, &kind) in schedule.iter().enumerate() {
        let step_seed = seed_base.wrapping_add((step as u64).wrapping_mul(7919));

        // Identical fixed offered arrival rate & bg load on both arms (load conservation).
        let b_out = sim_base.simulate_window_with_load(
            kind,
            window_s,
            DEFAULT_SIM_URGENT_RATE_OPS_S,
            1.0,
            None,
            step_seed,
        );
        base_useful += sla_hits(&b_out.latencies_ms, b_out.urgent_ops, sla_ms);
        base_total += b_out.urgent_ops as f64;
        base_energy += b_out.energy_j;

        let cap_w = ctrl.recommended_power_cap_w();
        let a_out = sim_adapt.simulate_window_with_load(
            kind,
            window_s,
            DEFAULT_SIM_URGENT_RATE_OPS_S,
            1.0,
            cap_w,
            step_seed,
        );
        // Load-conservation check: completed urgent ops cannot exceed offered arrivals.
        let offered_max = (DEFAULT_SIM_URGENT_RATE_OPS_S * window_s).ceil() as u64 + 1;
        assert!(a_out.urgent_ops <= offered_max && b_out.urgent_ops <= offered_max);

        adapt_useful += sla_hits(&a_out.latencies_ms, a_out.urgent_ops, sla_ms);
        adapt_total += a_out.urgent_ops as f64;
        adapt_energy += a_out.energy_j;

        let obs = RooflineObservation {
            latencies_ms: &a_out.latencies_ms,
            urgent_ops_completed: a_out.urgent_ops,
            bg_progress: a_out.bg_ops,
            energy_j: a_out.energy_j,
            duration_s: a_out.duration_s,
            snapshot: &a_out.snapshot,
        };
        let dec = ctrl
            .observe_and_control(&mut sim_adapt, &obs)
            .expect("observe_and_control")
            .clone();

        if step < 12 && sim_adapt.active_index() > 0 {
            phase1_partitioned = true;
        }
        if (12..24).contains(&step) {
            if dec.regime == WorkloadRegime::MemoryBandwidthBound {
                phase2_saw_membw_regime = true;
            }
            if dec.action == "probe_unpart" || dec.action == "rollback_mem_bound" {
                phase2_probed_or_rolled_back = true;
                assert_eq!(sim_adapt.active_index(), 0);
            }
            if sim_adapt.active_index() == 0 {
                phase2_reached_unpartitioned = true;
            }
        }
        if step >= 24 && sim_adapt.active_index() > 0 {
            phase3_partitioned = true;
        }
    }

    // Core control-logic invariants (regime detection, epoch advance, rollback while partitioned, re-isolation).
    assert!(
        ctrl.regime_epoch() > initial_epoch,
        "confirmed phase shifts must advance regime_epoch to clear stale cross-regime stats"
    );
    assert!(
        phase1_partitioned,
        "controller must isolate urgent work in Phase 1 (ComputeBound)"
    );
    assert!(
        phase2_saw_membw_regime,
        "classifier must detect MemoryBandwidthBound during Phase 2"
    );
    assert!(
        phase2_probed_or_rolled_back && phase2_reached_unpartitioned,
        "transitioning ComputeBound (partitioned) -> MemoryBwBound must probe_unpart / rollback_mem_bound to index 0"
    );
    assert!(
        phase3_partitioned,
        "controller must re-isolate urgent work in Phase 3 (ComputeBound)"
    );

    // Simulator physics sanity check (NOT hardware evidence; verified separately on RTX 5080).
    let adapt_eta = adapt_useful / adapt_energy;
    let base_eta = base_useful / base_energy;
    let adapt_sla = adapt_useful / adapt_total;
    let base_sla = base_useful / base_total;
    assert!(
        adapt_eta > base_eta && adapt_sla > base_sla,
        "simulator sanity check: expected adaptive (eta={adapt_eta:.3}, sla={adapt_sla:.3}) > unpartitioned (eta={base_eta:.3}, sla={base_sla:.3})"
    );
}

#[test]
fn roofline_thermal_barrier_and_power_cap_advisor() {
    let mut backend = SimulatedGpuBackend::rtx5080_like(0, &[8, 16, 24]);
    let cfg = RooflineConfig {
        confirm_steps: 2,
        cooldown_steps: 0,
        enable_power_cap_advisor: true,
        power_slack_ratio: 0.65,
        power_restore_ratio: 0.90,
        power_trim_step_frac: 0.08,
        min_power_w: 80.0,
        max_power_w: Some(150.0),
        min_thermal_headroom_c: 8.0,
        ..RooflineConfig::default()
    };
    let mut ctrl = RooflineEtaController::new(2.0, cfg).expect("init controller");

    // 1. Place backend on isolated partition and verify sustained latency slack trims power cap.
    backend.select_profile(2).unwrap();
    let cool_snap = GpuSnapshot {
        power_w: Some(125.0),
        power_limit_w: Some(150.0),
        gpu_util_pct: Some(92),
        mem_util_pct: Some(20),
        ..GpuSnapshot::synthetic(58, 87, 20, 0)
    };
    let slack_lats = [0.75, 0.78, 0.80, 0.82]; // p95 ~= 0.817 < 0.65 * 2.0 = 1.30
    let mut caps = Vec::new();
    for _ in 0..20 {
        let obs = RooflineObservation {
            latencies_ms: &slack_lats,
            urgent_ops_completed: 40,
            bg_progress: 30.0,
            energy_j: 28.0,
            duration_s: 0.25,
            snapshot: &cool_snap,
        };
        let dec = ctrl.observe_and_control(&mut backend, &obs).unwrap();
        caps.push(dec.recommended_power_cap_w.expect("power cap advised"));
    }
    assert!(
        caps[1] < 150.0 && (caps[1] - 150.0 * 0.92).abs() < 1e-6,
        "expected 8% trim after confirm_steps=2, got {}",
        caps[1]
    );
    assert!(
        caps.iter().all(|&w| (80.0..=150.0).contains(&w)),
        "power cap left [min_power_w, max_power_w]: {caps:?}"
    );
    assert!(
        (*caps.last().unwrap() - 80.0).abs() < 1e-6,
        "repeated slack trims must clamp cleanly at min_power_w=80 W, got {:?}",
        caps.last()
    );

    // 2. Near-breach / breach window (p95 > 0.90 * 2.0 = 1.80 ms) immediately restores nominal 150 W cap.
    let breach_lats = [1.85, 1.90, 1.92, 1.95];
    let restore_obs = RooflineObservation {
        latencies_ms: &breach_lats,
        urgent_ops_completed: 20,
        bg_progress: 15.0,
        energy_j: 32.0,
        duration_s: 0.25,
        snapshot: &cool_snap,
    };
    let restore_dec = ctrl.observe_and_control(&mut backend, &restore_obs).unwrap();
    assert_eq!(restore_dec.recommended_power_cap_w, Some(150.0));

    // Trim once again before testing thermal throttle override.
    backend.select_profile(2).unwrap();
    for _ in 0..2 {
        let obs = RooflineObservation {
            latencies_ms: &slack_lats,
            urgent_ops_completed: 40,
            bg_progress: 30.0,
            energy_j: 28.0,
            duration_s: 0.25,
            snapshot: &cool_snap,
        };
        let _ = ctrl.observe_and_control(&mut backend, &obs).unwrap();
    }
    assert!(ctrl.recommended_power_cap_w().unwrap() < 150.0);

    // 3. Active thermal throttle flag forces immediate fallback to profile 0 and restores power cap.
    let throttled_snap = GpuSnapshot {
        power_w: Some(135.0),
        power_limit_w: Some(150.0),
        ..GpuSnapshot::synthetic(76, 87, 20, THERMAL_THROTTLE_MASK)
    };
    let th_obs = RooflineObservation {
        latencies_ms: &slack_lats,
        urgent_ops_completed: 32,
        bg_progress: 20.0,
        energy_j: 30.0,
        duration_s: 0.25,
        snapshot: &throttled_snap,
    };
    let th_dec = ctrl.observe_and_control(&mut backend, &th_obs).unwrap();
    assert_eq!(th_dec.action, "thermal_fallback");
    assert_eq!(th_dec.next_label, "unpartitioned");
    assert_eq!(backend.active_index(), 0);
    assert_eq!(th_dec.recommended_power_cap_w, Some(150.0));

    // 4. Low thermal headroom (< 8.0 C) without throttle bit also triggers hard thermal barrier.
    backend.select_profile(1).unwrap();
    let low_headroom_snap = GpuSnapshot {
        power_w: Some(130.0),
        power_limit_w: Some(150.0),
        ..GpuSnapshot::synthetic(82, 87, 20, 0) // headroom = 5 C < 8 C
    };
    let lh_obs = RooflineObservation {
        latencies_ms: &slack_lats,
        urgent_ops_completed: 32,
        bg_progress: 20.0,
        energy_j: 30.0,
        duration_s: 0.25,
        snapshot: &low_headroom_snap,
    };
    let lh_dec = ctrl.observe_and_control(&mut backend, &lh_obs).unwrap();
    assert_eq!(lh_dec.action, "thermal_fallback");
    assert_eq!(backend.active_index(), 0);

    // 5. Disabling the advisor turns off power-cap recommendations cleanly.
    ctrl.set_power_cap_advisor_enabled(false);
    let disabled_dec = ctrl.observe_and_control(&mut backend, &restore_obs).unwrap();
    assert_eq!(disabled_dec.recommended_power_cap_w, None);
}

#[test]
fn hierarchy_4tier_closed_loop_conserves_load_and_verifies_safety_twin() {
    // Use 4 seeds here to keep CI execution brisk while exercising multi-seed Student-t CIs.
    let cfg = HierarchyConfig {
        n_seeds: 4,
        ..HierarchyConfig::default()
    };
    let run1 = run_hierarchy_benchmark(&cfg).expect("hierarchy benchmark run 1");
    let run2 = run_hierarchy_benchmark(&cfg).expect("hierarchy benchmark run 2");

    // Honest simulation flag and 4-arm ablation presence.
    assert!(run1.is_simulated, "run_hierarchy_benchmark must be tagged is_simulated == true");
    assert!(!run1.ablation_static_split.policy_name.is_empty());
    assert!(!run1.ablation_health_only.policy_name.is_empty());

    // Honest Safety-Twin execution invariants (distinct from twin_rejections).
    assert_eq!(
        run1.coreweir.unsafe_plans_executed, 0,
        "Safety-Twin-gated CoreWeir arm must never execute an unverified plan"
    );
    assert_eq!(
        run1.ablation_health_only.unsafe_plans_executed, 0,
        "Safety-Twin-gated health-only ablation must never execute an unverified plan"
    );
    assert!(
        run1.baseline.unsafe_plans_executed > 0,
        "unverified baseline arm should expose unsafe plans under burst/fault conditions"
    );

    // Multi-seed CI ordering & finite accounting checks (including bg_shortfall).
    for arm in [
        &run1.baseline,
        &run1.ablation_static_split,
        &run1.ablation_health_only,
        &run1.coreweir,
    ] {
        assert!(arm.bg_shortfall >= 0.0 && arm.bg_shortfall.is_finite());
        assert!(arm.eta_cw_ci95[0] <= arm.eta_cw && arm.eta_cw <= arm.eta_cw_ci95[1]);
        assert!(
            arm.sla_compliance_ci95[0] <= arm.mean_sla_compliance
                && arm.mean_sla_compliance <= arm.sla_compliance_ci95[1]
        );
        assert!(
            arm.effective_time_loss_ci95[0] <= arm.effective_time_loss
                && arm.effective_time_loss <= arm.effective_time_loss_ci95[1]
        );
    }
    assert!(
        run1.eta_cw_gain_pct_ci95[0] <= run1.eta_cw_gain_pct
            && run1.eta_cw_gain_pct <= run1.eta_cw_gain_pct_ci95[1]
    );

    // Control-logic activity invariants.
    assert!(
        run1.coreweir.thermal_failover_events > 0,
        "expected L1 thermal/SoH failover events"
    );
    assert!(
        run1.coreweir.offline_fallback_steps > 0,
        "expected autonomous offline WCMP fallback steps"
    );
    assert!(
        run1.coreweir.partition_switches > 0,
        "expected L0 roofline partition switches"
    );

    // Simulator physics sanity checks (NOT independent physical hardware proof).
    assert!(
        run1.eta_cw_gain_pct > 0.0 && run1.coreweir.eta_cw > run1.baseline.eta_cw,
        "simulator sanity check: expected positive eta_cw gain over unpartitioned baseline (base={}, cw={}, gain={}%)",
        run1.baseline.eta_cw,
        run1.coreweir.eta_cw,
        run1.eta_cw_gain_pct
    );
    assert!(
        run1.sla_gain_pct_pts > 0.0
            && run1.coreweir.mean_sla_compliance > run1.baseline.mean_sla_compliance,
        "simulator sanity check: expected positive SLA gain (base={}, cw={}, gain={} pp)",
        run1.baseline.mean_sla_compliance,
        run1.coreweir.mean_sla_compliance,
        run1.sla_gain_pct_pts
    );
    assert!(
        run1.effective_time_loss_reduction >= 0.0,
        "simulator sanity check: expected non-negative time-loss reduction, got {}",
        run1.effective_time_loss_reduction
    );
    assert!(run1.eta_cw_vs_static_split_pct.is_finite());

    // Bit-exact determinism across independent runs with identical seed.
    assert_eq!(run1, run2, "run_hierarchy_benchmark must be strictly deterministic");
    let json1 = serde_json::to_string(&run1).expect("serialize run1");
    let json2 = serde_json::to_string(&run2).expect("serialize run2");
    assert_eq!(json1, json2, "serialized HierarchyReport JSON must match identically");
}

#[test]
fn simulated_backend_and_telemetry_never_masquerade_as_real_hardware() {
    // Attempt to spoof a real NVIDIA GPU inside DeviceCapabilities; both simulated types must reject spoofing.
    let spoofed = DeviceCapabilities {
        device_index: 0,
        name: "Spoofed H100 SXM".to_string(),
        vendor: GpuVendor::Nvidia,
        compute_capability: Some("9.0".to_string()),
        total_compute_units: 132,
        min_partition_size: 8,
        partition_alignment: 8,
        l2_cache_bytes: 50 * 1024 * 1024,
        total_memory_bytes: 80 * 1024 * 1024 * 1024,
        pci_bus_id: Some("0000:01:00.0".to_string()),
        partition_capability: PartitionCapability::HardwareGreenContext,
        supports_balanced_wq: true,
        supports_power_cap: true,
        supports_hw_energy: true,
        is_simulated: false,
    };

    let sim_backend = SimulatedGpuBackend::custom(spoofed.clone(), &[8, 16, 32]);
    assert!(sim_backend.capabilities().is_simulated);
    assert_eq!(sim_backend.capabilities().vendor, GpuVendor::Simulated);

    let rtx_sim = SimulatedGpuBackend::rtx5080_like(0, &[8, 16, 24]);
    assert!(rtx_sim.capabilities().is_simulated);
    assert_eq!(rtx_sim.capabilities().vendor, GpuVendor::Simulated);

    let sim_prov = SimulatedTelemetryProvider::new(vec![spoofed]);
    assert!(sim_prov.is_simulated());
    assert_eq!(sim_prov.backend_name(), "simulated");
    let prov_caps = sim_prov.device_capabilities(0).unwrap();
    assert!(prov_caps.is_simulated);
    assert_eq!(prov_caps.vendor, GpuVendor::Simulated);

    // Honesty check on discover_telemetry(false, 4): NEVER silently returns a simulated provider.
    match discover_telemetry(false, 4) {
        Ok(live) => {
            assert!(
                !live.is_simulated(),
                "discover_telemetry(false, 4) returned a simulated provider!"
            );
            assert_ne!(live.backend_name(), "simulated");
            for idx in 0..live.device_count() {
                let c = live.device_capabilities(idx).expect("live device capabilities");
                assert!(!c.is_simulated, "live device {idx} flagged is_simulated=true");
                assert_ne!(c.vendor, GpuVendor::Simulated);
            }
        }
        Err(err) => {
            let msg = err.to_string();
            assert!(
                msg.contains("No live GPU telemetry"),
                "unexpected error message: {msg}"
            );
        }
    }

    // Without NVML on non-Linux hosts, no live provider exists so allow_simulated_fallback=false MUST fail.
    #[cfg(all(not(feature = "nvml"), not(target_os = "linux")))]
    assert!(
        discover_telemetry(false, 4).is_err(),
        "zero-NVML non-Linux discover_telemetry(false, 4) must return Err"
    );

    // Explicit opt-in fallback returns honest simulated metadata whenever no live hardware provider is active.
    let opt_in = discover_telemetry(true, 4).expect("discover_telemetry(true, 4) must succeed");
    if opt_in.is_simulated() {
        assert_eq!(opt_in.backend_name(), "simulated");
        assert_eq!(opt_in.device_count(), 4);
        for idx in 0..4 {
            let c = opt_in.device_capabilities(idx).unwrap();
            assert!(c.is_simulated);
            assert_eq!(c.vendor, GpuVendor::Simulated);
        }
    } else {
        assert_ne!(opt_in.backend_name(), "simulated");
    }
}
