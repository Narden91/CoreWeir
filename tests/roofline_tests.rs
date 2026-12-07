//! Pure-Rust integration tests for CoreWeir's portable L0 runtime:
//! - Online roofline regime epochs, `probe_unpart` / `rollback_mem_bound` control logic (`src/roofline.rs`)
//! - Thermal safety barrier & dynamic DVFS power-cap advisor (including restore on breach/hazard)
//! - Deterministic `evaluate_nway_split_safety` thermal-headroom and throttle gating (`src/silicon.rs`)
//! - Live `discover_telemetry()` hardware contract check (`src/telemetry.rs`)

use coreweir::backend::{GpuVendor, PartitionCapability, PartitionProfile};
use coreweir::error::CoreWeirError;
use coreweir::nvml::{decode_throttle_reasons, normalize_pci_bus_id, GpuSnapshot, THERMAL_THROTTLE_MASK};
use coreweir::roofline::{
    CbfAction, CbfAdmissionGate, RooflineConfig, RooflineEtaController, RooflineObservation,
    WorkloadRegime,
};
use coreweir::silicon::{evaluate_nway_split_safety, DeviceSmInfo};
use coreweir::telemetry::discover_telemetry;

fn rtx5080_profiles() -> Vec<PartitionProfile> {
    vec![
        PartitionProfile {
            index: 0,
            label: "unpartitioned".to_string(),
            compute_units_per_class: vec![60, 60],
            urgent_units: 60,
            background_units: 60,
            is_partitioned: false,
            capability: PartitionCapability::HardwareGreenContext,
            urgent_stream: 0,
            background_stream: 0,
        },
        PartitionProfile {
            index: 1,
            label: "green_8u_52b".to_string(),
            compute_units_per_class: vec![8, 52],
            urgent_units: 8,
            background_units: 52,
            is_partitioned: true,
            capability: PartitionCapability::HardwareGreenContext,
            urgent_stream: 0,
            background_stream: 0,
        },
        PartitionProfile {
            index: 2,
            label: "green_16u_44b".to_string(),
            compute_units_per_class: vec![16, 44],
            urgent_units: 16,
            background_units: 44,
            is_partitioned: true,
            capability: PartitionCapability::HardwareGreenContext,
            urgent_stream: 0,
            background_stream: 0,
        },
        PartitionProfile {
            index: 3,
            label: "green_24u_36b".to_string(),
            compute_units_per_class: vec![24, 36],
            urgent_units: 24,
            background_units: 36,
            is_partitioned: true,
            capability: PartitionCapability::HardwareGreenContext,
            urgent_stream: 0,
            background_stream: 0,
        },
    ]
}

fn make_snapshot(
    temp_c: u32,
    temp_slowdown_c: Option<u32>,
    gpu_util_pct: u32,
    mem_util_pct: u32,
    power_w: f64,
    power_limit_w: f64,
    throttle_mask: u64,
) -> GpuSnapshot {
    GpuSnapshot {
        power_w: Some(power_w),
        power_limit_w: Some(power_limit_w),
        temp_c: Some(temp_c),
        temp_slowdown_c,
        sm_clock_mhz: Some(2100),
        mem_clock_mhz: Some(14001),
        gpu_util_pct: Some(gpu_util_pct),
        mem_util_pct: Some(mem_util_pct),
        throttle_mask: Some(throttle_mask),
        throttle_labels: decode_throttle_reasons(throttle_mask),
        ..GpuSnapshot::default()
    }
}

#[test]
fn roofline_phase_shift_isolates_compute_and_rolls_back_on_memory_bw() {
    let sla_ms = 1.65;
    let profiles = rtx5080_profiles();
    let cfg = RooflineConfig {
        alpha_ewma: 0.45,
        confirm_steps: 1,
        cooldown_steps: 1,
        mem_block_steps: 4,
        ..RooflineConfig::default()
    };
    let mut ctrl = RooflineEtaController::new(sla_ms, cfg).expect("init RooflineEtaController");

    let comp_snap = make_snapshot(60, Some(87), 94, 20, 118.0, 150.0, 0);
    let mem_snap = make_snapshot(64, Some(87), 82, 78, 110.0, 150.0, 0);

    let mut phase1_partitioned = false;
    let mut phase2_saw_membw_regime = false;
    let mut phase2_probed_or_rolled_back = false;
    let mut phase2_reached_unpartitioned = false;
    let mut phase3_partitioned = false;
    let initial_epoch = ctrl.regime_epoch();

    // 3-phase workload: 6 ComputeBound -> 6 MemoryBandwidthBound -> 6 ComputeBound.
    for step in 0..18 {
        let (lats, snap, urgent_ops, energy_j) = if step < 6 || step >= 12 {
            let lats = if ctrl.active_index() == 0 {
                [2.1, 2.2, 2.4, 2.6]
            } else {
                [0.62, 0.66, 0.68, 0.72]
            };
            (lats, &comp_snap, 50u64, 28.0)
        } else {
            let lats = if ctrl.active_index() == 0 {
                [1.32, 1.36, 1.40, 1.44]
            } else {
                [1.78, 1.82, 1.88, 1.94]
            };
            (lats, &mem_snap, 44u64, 27.0)
        };

        let obs = RooflineObservation {
            latencies_ms: &lats,
            urgent_ops_completed: urgent_ops,
            bg_progress: 25.0,
            energy_j,
            duration_s: 0.25,
            snapshot: snap,
        };
        let (next_idx, dec) = ctrl
            .observe_profiles(&profiles, &obs)
            .expect("observe_profiles");

        if step < 6 && next_idx > 0 {
            phase1_partitioned = true;
        }
        if (6..12).contains(&step) {
            if dec.regime == WorkloadRegime::MemoryBandwidthBound {
                phase2_saw_membw_regime = true;
            }
            if dec.action == "probe_unpart" || dec.action == "rollback_mem_bound" {
                phase2_probed_or_rolled_back = true;
                assert_eq!(next_idx, 0);
            }
            if next_idx == 0 {
                phase2_reached_unpartitioned = true;
            }
        }
        if step >= 12 && next_idx > 0 {
            phase3_partitioned = true;
        }
    }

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
        "transitioning ComputeBound (partitioned) -> MemoryBandwidthBound must probe_unpart / rollback_mem_bound to index 0"
    );
    assert!(
        phase3_partitioned,
        "controller must re-isolate urgent work in Phase 3 (ComputeBound)"
    );
}

#[test]
fn roofline_thermal_barrier_and_power_cap_advisor() {
    let profiles = rtx5080_profiles();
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

    // 1. Place controller on isolated partition and verify sustained latency slack trims power cap.
    ctrl.sync_active_index(2);
    let cool_snap = make_snapshot(58, Some(87), 92, 20, 125.0, 150.0, 0);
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
        let (_, dec) = ctrl.observe_profiles(&profiles, &obs).unwrap();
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
    let (_, restore_dec) = ctrl.observe_profiles(&profiles, &restore_obs).unwrap();
    assert_eq!(restore_dec.recommended_power_cap_w, Some(150.0));

    // Trim once again before testing thermal throttle override.
    ctrl.sync_active_index(2);
    for _ in 0..2 {
        let obs = RooflineObservation {
            latencies_ms: &slack_lats,
            urgent_ops_completed: 40,
            bg_progress: 30.0,
            energy_j: 28.0,
            duration_s: 0.25,
            snapshot: &cool_snap,
        };
        let _ = ctrl.observe_profiles(&profiles, &obs).unwrap();
    }
    assert!(ctrl.recommended_power_cap_w().unwrap() < 150.0);

    // 3. Active thermal throttle flag forces immediate fallback to profile 0 and restores power cap.
    let throttled_snap = make_snapshot(76, Some(87), 90, 20, 135.0, 150.0, THERMAL_THROTTLE_MASK);
    let th_obs = RooflineObservation {
        latencies_ms: &slack_lats,
        urgent_ops_completed: 32,
        bg_progress: 20.0,
        energy_j: 30.0,
        duration_s: 0.25,
        snapshot: &throttled_snap,
    };
    let (th_idx, th_dec) = ctrl.observe_profiles(&profiles, &th_obs).unwrap();
    assert_eq!(th_dec.action, "thermal_fallback");
    assert_eq!(th_dec.next_label, "unpartitioned");
    assert_eq!(th_idx, 0);
    assert_eq!(th_dec.recommended_power_cap_w, Some(150.0));

    // 4. Low thermal headroom (< 8.0 C) without throttle bit also triggers hard thermal barrier.
    ctrl.sync_active_index(1);
    let low_headroom_snap = make_snapshot(82, Some(87), 90, 20, 130.0, 150.0, 0);
    let lh_obs = RooflineObservation {
        latencies_ms: &slack_lats,
        urgent_ops_completed: 32,
        bg_progress: 20.0,
        energy_j: 30.0,
        duration_s: 0.25,
        snapshot: &low_headroom_snap,
    };
    let (lh_idx, lh_dec) = ctrl.observe_profiles(&profiles, &lh_obs).unwrap();
    assert_eq!(lh_dec.action, "thermal_fallback");
    assert_eq!(lh_idx, 0);

    // 5. Disabling the advisor turns off power-cap recommendations cleanly.
    ctrl.set_power_cap_advisor_enabled(false);
    let (_, disabled_dec) = ctrl.observe_profiles(&profiles, &restore_obs).unwrap();
    assert_eq!(disabled_dec.recommended_power_cap_w, None);
}

#[test]
fn nway_split_safety_validates_thermal_headroom_and_throttling() {
    let info = DeviceSmInfo {
        device_index: 0,
        device_name: "NVIDIA GeForce RTX 5080 Laptop GPU".to_string(),
        compute_capability: "12.0".to_string(),
        total_sms: 60,
        min_partition_size: 8,
        coscheduled_alignment: 8,
        l2_cache_mb: 48.0,
        total_memory_mb: 16303.0,
    };

    let cool_snap = make_snapshot(55, Some(97), 25, 25, 45.0, 80.0, 0);
    let ok = evaluate_nway_split_safety(&info, &[8, 8, 16, 28], Some(&cool_snap), false, 8.0, true);
    assert!(ok.passed, "unexpected failure: {:?}", ok.reasons);

    let hot_snap = make_snapshot(92, Some(97), 85, 25, 78.0, 80.0, 0); // headroom = 5 C < 8 C
    let hot = evaluate_nway_split_safety(&info, &[8, 8, 16, 28], Some(&hot_snap), false, 8.0, true);
    assert!(!hot.passed);
    assert!(hot.reasons.iter().any(|r| r.contains("Thermal headroom")));

    let throttled_snap = make_snapshot(70, Some(97), 85, 25, 78.0, 80.0, THERMAL_THROTTLE_MASK);
    let th = evaluate_nway_split_safety(
        &info,
        &[8, 8, 16, 28],
        Some(&throttled_snap),
        false,
        8.0,
        true,
    );
    assert!(!th.passed);
    assert!(th.reasons.iter().any(|r| r.contains("thermal-throttled")));
}

#[test]
fn discover_telemetry_contract_reports_live_hardware_or_explicit_unavailable() {
    match discover_telemetry() {
        Ok(live) => {
            assert_ne!(live.backend_name(), "simulated");
            assert!(live.device_count() >= 1);
            for idx in 0..live.device_count() {
                let c = live
                    .device_capabilities(idx)
                    .expect("live device capabilities");
                assert!(matches!(c.vendor, GpuVendor::Nvidia | GpuVendor::Amd));
            }
        }
        Err(err) => {
            if cfg!(feature = "live-gpu-tests") {
                panic!("live-gpu-tests enabled, expected live telemetry provider: {err}");
            }
            assert!(
                matches!(err, CoreWeirError::TelemetryUnavailable(_)),
                "unexpected error variant: {err}"
            );
        }
    }
}

#[test]
fn cbf_admission_gate_rejects_zero_sla_and_handles_max_queue_without_overflow() {
    assert!(CbfAdmissionGate::new(0.0, 3, 2, 0, 0.35, 4).is_err());
    assert!(CbfAdmissionGate::new(-1.0, 3, 2, 0, 0.35, 4).is_err());
    assert!(CbfAdmissionGate::new(f64::NAN, 3, 2, 0, 0.35, 4).is_err());

    let mut gate = CbfAdmissionGate::new(0.115, 3, 2, 0, 0.35, 4).unwrap();
    assert!(gate.set_sla_ms(0.0).is_err());
    gate.observe_exec(0, 0.025);

    let d_zero = gate.evaluate(0, 0, 0.0);
    assert_eq!(d_zero.action, CbfAction::Hold);
    assert_eq!(d_zero.next_idx, 0);

    // Must not overflow `q_waiting + 1` in debug or wrap to 0 in release.
    let d_max = gate.evaluate(0, usize::MAX, 0.0);
    assert_eq!(d_max.action, CbfAction::FallbackSwitch);
    assert_eq!(d_max.next_idx, 2);
    assert!(d_max.barrier_h_ms < 0.0);
}

#[test]
fn soh_score_and_pci_normalization_boundary_cases() {
    assert_eq!(normalize_pci_bus_id(""), None);
    assert_eq!(normalize_pci_bus_id("   "), None);
    assert_eq!(normalize_pci_bus_id("invalid"), None);
    assert_eq!(normalize_pci_bus_id("0000:01"), None);
    assert_eq!(normalize_pci_bus_id("0000:01:00.0:1"), None);
    assert_eq!(normalize_pci_bus_id("0000:zz:00.0"), None);
    assert_eq!(
        normalize_pci_bus_id("0000:01:00.0"),
        Some("00000000:01:00.0".to_string())
    );
    assert_eq!(
        normalize_pci_bus_id("00000000:01:00.0"),
        Some("00000000:01:00.0".to_string())
    );
    assert_eq!(
        normalize_pci_bus_id("  0000:AB:0C.1 "),
        Some("00000000:ab:0c.1".to_string())
    );
    assert_eq!(
        normalize_pci_bus_id("0000:01:00"),
        Some("00000000:01:00.0".to_string())
    );

    let mut snap = make_snapshot(60, Some(87), 80, 20, 50.0, 80.0, 0);
    assert_eq!(snap.thermal_headroom_c(), Some(27.0));
    assert_eq!(snap.soh_score(), Some(100.0));

    // Missing temp_c disables both thermal_headroom_c and soh_score.
    let mut no_temp = snap.clone();
    no_temp.temp_c = None;
    assert_eq!(no_temp.thermal_headroom_c(), None);
    assert_eq!(no_temp.soh_score(), None);

    // Missing power_w disables soh_score even when temp_c and temp_slowdown_c exist.
    let mut no_power = snap.clone();
    no_power.power_w = None;
    assert_eq!(no_power.thermal_headroom_c(), Some(27.0));
    assert_eq!(no_power.soh_score(), None);

    // Missing temp_slowdown_c disables thermal_headroom_c but soh_score still runs with temp_c + power_w.
    snap.temp_slowdown_c = None;
    assert_eq!(snap.thermal_headroom_c(), None);
    assert_eq!(snap.soh_score(), Some(100.0));
    snap.temp_c = Some(85);
    assert_eq!(snap.soh_score(), Some(88.0));
}

#[test]
fn controller_mid_epoch_all_optional_telemetry_drop_preserves_epoch_and_unit() {
    let profiles = rtx5080_profiles();
    let cfg = RooflineConfig {
        confirm_steps: 2,
        cooldown_steps: 0,
        ..RooflineConfig::default()
    };
    let mut ctrl = RooflineEtaController::new(1.50, cfg).expect("init controller");

    // Step 0 starts without sm_clock_mhz (normalized in microseconds), then clock appears mid-epoch.
    let no_clk_snap = GpuSnapshot {
        power_w: Some(115.0),
        power_limit_w: Some(150.0),
        temp_c: Some(60),
        temp_slowdown_c: Some(87),
        gpu_util_pct: Some(94),
        mem_util_pct: Some(20),
        sm_clock_mhz: None,
        ..GpuSnapshot::default()
    };
    let breach_lats = [2.2, 2.3, 2.4, 2.5];
    let obs0 = RooflineObservation {
        latencies_ms: &breach_lats,
        urgent_ops_completed: 40,
        bg_progress: 25.0,
        energy_j: 28.0,
        duration_s: 0.25,
        snapshot: &no_clk_snap,
    };
    let (idx0, d0) = ctrl.observe_profiles(&profiles, &obs0).unwrap();
    assert!(idx0 > 0, "expected step-up from unpartitioned on breach");
    assert!((d0.p95_kcycles - d0.observed_p95_ms * 1000.0).abs() < 1e-6);

    // Now real sm_clock_mhz (2200 MHz) arrives cleanly without triggering a false rollback.
    let full_snap = GpuSnapshot {
        sm_clock_mhz: Some(2200),
        ..no_clk_snap
    };
    let ok_lats = [0.75, 0.78, 0.80, 0.82];
    let obs1 = RooflineObservation {
        latencies_ms: &ok_lats,
        urgent_ops_completed: 50,
        bg_progress: 28.0,
        energy_j: 26.0,
        duration_s: 0.25,
        snapshot: &full_snap,
    };
    let (_, d1) = ctrl.observe_profiles(&profiles, &obs1).unwrap();
    assert_ne!(d1.action, "rollback_regression");
    assert!((d1.p95_kcycles - d1.observed_p95_ms * 2200.0).abs() < 1e-6);
    let epoch_before = ctrl.regime_epoch();

    // Mid-epoch drop of gpu_util_pct, mem_util_pct, and sm_clock_mhz to None must retain
    // prior EWMA utilization and epoch clock without flipping regime or jumping units.
    let dropped_snap = GpuSnapshot {
        power_w: Some(115.0),
        power_limit_w: Some(150.0),
        temp_c: Some(61),
        temp_slowdown_c: Some(87),
        gpu_util_pct: None,
        mem_util_pct: None,
        sm_clock_mhz: None,
        ..GpuSnapshot::default()
    };
    let obs2 = RooflineObservation {
        latencies_ms: &ok_lats,
        urgent_ops_completed: 50,
        bg_progress: 28.0,
        energy_j: 26.0,
        duration_s: 0.25,
        snapshot: &dropped_snap,
    };
    let (_, d2) = ctrl.observe_profiles(&profiles, &obs2).unwrap();
    assert_ne!(d2.action, "rollback_regression");
    assert!((d2.p95_kcycles - d2.observed_p95_ms * 2200.0).abs() < 1e-6);
    assert_eq!(ctrl.regime_epoch(), epoch_before);
}

#[test]
fn cbf_admission_gate_hysteresis_blocks_jitter_thrashing() {
    let mut gate = CbfAdmissionGate::new(1.0, 3, 2, 1, 0.5, 4)
        .unwrap()
        .with_hysteresis(3, 3);
    gate.observe_exec(1, 0.25);
    gate.observe_exec(2, 0.15);

    // Single or double mild queue-slack jitter (0.65 + 0.25 = 0.90 > 0.85, < 1.0) must hold.
    let d1 = gate.evaluate(1, 0, 0.65);
    assert_eq!(d1.action, CbfAction::Hold);
    let d2 = gate.evaluate(1, 0, 0.65);
    assert_eq!(d2.action, CbfAction::Hold);

    // Reset streak on clean arrival, then trigger on 3rd consecutive mild breach.
    assert_eq!(gate.evaluate(1, 0, 0.05).action, CbfAction::Hold);
    assert_eq!(gate.evaluate(1, 0, 0.65).action, CbfAction::Hold);
    assert_eq!(gate.evaluate(1, 0, 0.65).action, CbfAction::Hold);
    let d3 = gate.evaluate(1, 0, 0.65);
    assert_eq!(d3.action, CbfAction::FallbackSwitch);
    assert_eq!(d3.next_idx, 2);

    // Must dwell on fallback for min_dwell_evals (3) before counting safe_return_streak.
    for _ in 0..3 {
        let d = gate.evaluate(2, 0, 0.0);
        assert_eq!(d.action, CbfAction::Hold);
        assert_eq!(d.safe_return_streak, 0);
    }
    for _ in 0..3 {
        assert_eq!(gate.evaluate(2, 0, 0.0).action, CbfAction::Hold);
    }
    let ret = gate.evaluate(2, 0, 0.0);
    assert_eq!(ret.action, CbfAction::SafeReturnSwitch);
    assert_eq!(ret.next_idx, 1);

    // Hard GPU execution barrier breach (h = 1.0 - (4 + 1) * 0.25 = -0.25 < 0) bypasses dwell/confirm immediately.
    gate.observe_exec(1, 0.25);
    let hard = gate.evaluate(1, 4, 0.0);
    assert_eq!(hard.action, CbfAction::FallbackSwitch);
    assert_eq!(hard.next_idx, 2);
}
