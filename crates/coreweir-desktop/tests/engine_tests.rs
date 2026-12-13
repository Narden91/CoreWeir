use coreweir::backend::{DeviceCapabilities, GpuVendor, PartitionCapability, PartitionProfile};
use coreweir::error::CoreWeirError;
use coreweir::nvml::{decode_throttle_reasons, GpuProcessInfo, GpuProcessKind, GpuSnapshot, THERMAL_THROTTLE_MASK};
use coreweir::os_telemetry::read_current_proc_rss_bytes;
#[cfg(all(feature = "driver", feature = "nvml"))]
use coreweir::os_telemetry::OsTelemetryProvider;

use coreweir_desktop::diagnostics::SystemDiagnostics;
use coreweir_desktop::engine::{
    AbSavingsMetrics, DesktopConfig, DesktopEngine, GpuAvailability, OptimizerMode,
    PairedArmInput, SavingsSummary, TargetSmChoice, DECISION_LOG_CAP, PROCESS_TABLE_CAP,
    TELEMETRY_HISTORY_CAP,
};
use coreweir_desktop::misuse::{
    MisuseDetector, MisuseKind, PowerTailorAdvisor, PowerTailorMode, ProbeGuard, ProbePolicy,
};
use coreweir_desktop::ring::RingBuffer;

#[test]
fn ring_buffer_zero_growth_and_overwrite_invariants() {
    let mut ring: RingBuffer<u64, 240> = RingBuffer::new();
    assert_eq!(ring.cap(), 240);
    assert_eq!(ring.backing_capacity(), 240);
    assert!(ring.is_empty());
    assert_eq!(ring.latest(), None);
    assert_eq!(ring.oldest(), None);

    for i in 0..1_000_u64 {
        ring.push(i);
        assert_eq!(ring.backing_capacity(), 240);
    }

    assert!(ring.is_full());
    assert_eq!(ring.len(), 240);
    assert_eq!(ring.oldest(), Some(&760));
    assert_eq!(ring.latest(), Some(&999));
    assert_eq!(ring.get(0), Some(&760));
    assert_eq!(ring.get(239), Some(&999));
    assert_eq!(ring.get(240), None);

    let collected: Vec<u64> = ring.iter().copied().collect();
    let expected: Vec<u64> = (760..1_000).collect();
    assert_eq!(collected, expected);

    ring.clear();
    assert!(ring.is_empty());
    assert_eq!(ring.len(), 0);
    assert_eq!(ring.backing_capacity(), 240);
}

#[test]
fn unsupported_environment_reports_actionable_diagnostics_without_fabricating() {
    let nvml_err = CoreWeirError::Nvml("nvml.dll not found in System32".to_string());
    let cuda_err = CoreWeirError::Cuda {
        code: -5,
        message: "nvcuda.dll could not be loaded".to_string(),
    };

    for (os, arch) in [("macos", "aarch64"), ("linux", "x86_64"), ("windows", "x86_64")] {
        let diag = SystemDiagnostics::from_probe_errors(os, arch, Some(&nvml_err), Some(&cuda_err));
        assert_eq!(diag.os, os);
        assert_eq!(diag.arch, arch);
        assert!(!diag.nvml_available);
        assert!(!diag.cuda_driver_available);
        assert!(!diag.green_ctx_supported);
        assert_eq!(diag.driver_version, None);
        assert_eq!(diag.nvml_version, None);
        assert!(!diag.summary.is_empty());
        assert!(!diag.probed_paths.is_empty());
        assert!(!diag.diagnostics.is_empty());
        assert!(!diag.remediation_steps.is_empty());
    }

    // Live system probe must never panic regardless of host hardware/feature flags.
    let live_diag = SystemDiagnostics::probe_current_system();
    assert!(!live_diag.summary.is_empty());
    assert!(!live_diag.probed_paths.is_empty());

    #[cfg(not(any(feature = "nvml", feature = "driver", feature = "cuda")))]
    {
        let mut engine = DesktopEngine::new(DesktopConfig::default());
        engine.tick();
        let snap = engine.snapshot();
        assert!(matches!(snap.availability, GpuAvailability::Unavailable(_)));
        assert!(snap.latest_gpu.is_none());
        assert!(snap.soh_score.is_none());
        assert!(!snap.diagnostics.diagnostics.is_empty());
        assert!(!snap.diagnostics.remediation_steps.is_empty());
    }
}

#[test]
fn probe_guard_hysteresis_and_five_signal_misuse_detector_and_power_cap_fallback() {
    let self_pid = 9999_u32;
    let mut guard = ProbeGuard::default();
    assert_eq!(guard.policy(), ProbePolicy::AllowMinimal);

    // At exactly 15% GPU utilization and no external compute PIDs -> stays AllowMinimal.
    assert_eq!(guard.evaluate(Some(15), &[], self_pid), ProbePolicy::AllowMinimal);

    // Crossing > 15% immediately pauses spin-probing.
    assert_eq!(guard.evaluate(Some(16), &[], self_pid), ProbePolicy::PauseBusy);

    // Inside hysteresis deadband (11..=15%) remains PauseBusy.
    assert_eq!(guard.evaluate(Some(12), &[], self_pid), ProbePolicy::PauseBusy);

    // Requires 2 consecutive ticks <= 10% to resume AllowMinimal.
    assert_eq!(guard.evaluate(Some(10), &[], self_pid), ProbePolicy::PauseBusy);
    assert_eq!(guard.evaluate(Some(9), &[], self_pid), ProbePolicy::AllowMinimal);

    // Idle graphics PID (e.g. desktop compositor) must NOT pause minimal probes.
    let idle_gfx = vec![GpuProcessInfo {
        pid: 42,
        kind: GpuProcessKind::Graphics,
        used_gpu_memory_bytes: Some(128 * 1024 * 1024),
        sm_util_pct: None,
        mem_util_pct: None,
        enc_util_pct: None,
        dec_util_pct: None,
    }];
    assert_eq!(guard.evaluate(Some(4), &idle_gfx, self_pid), ProbePolicy::AllowMinimal);

    // Idle ComputeAndGraphics browser PID (sm_util_pct: None, mem_util_pct: None) at 3% GPU util
    // must NOT false-pause minimal probes.
    let idle_browser = vec![GpuProcessInfo {
        pid: 9024,
        kind: GpuProcessKind::ComputeAndGraphics,
        used_gpu_memory_bytes: Some(256 * 1024 * 1024),
        sm_util_pct: None,
        mem_util_pct: None,
        enc_util_pct: None,
        dec_util_pct: None,
    }];
    assert_eq!(guard.evaluate(Some(3), &idle_browser, self_pid), ProbePolicy::AllowMinimal);

    // Active ComputeAndGraphics PID with > 15% per-process SM util must pause probes.
    let busy_gfx_compute = vec![GpuProcessInfo {
        pid: 9025,
        kind: GpuProcessKind::ComputeAndGraphics,
        used_gpu_memory_bytes: Some(512 * 1024 * 1024),
        sm_util_pct: Some(28),
        mem_util_pct: Some(5),
        enc_util_pct: None,
        dec_util_pct: None,
    }];
    assert_eq!(guard.evaluate(Some(3), &busy_gfx_compute, self_pid), ProbePolicy::PauseBusy);
    assert_eq!(guard.evaluate(Some(3), &[], self_pid), ProbePolicy::PauseBusy);
    assert_eq!(guard.evaluate(Some(3), &[], self_pid), ProbePolicy::AllowMinimal);

    // External compute PID immediately pauses probes even if aggregate util is low.
    let ext_compute = vec![GpuProcessInfo {
        pid: 77,
        kind: GpuProcessKind::Compute,
        used_gpu_memory_bytes: Some(512 * 1024 * 1024),
        sm_util_pct: Some(5),
        mem_util_pct: Some(2),
        enc_util_pct: None,
        dec_util_pct: None,
    }];
    assert_eq!(guard.evaluate(Some(4), &ext_compute, self_pid), ProbePolicy::PauseBusy);

    // Test all 5 MisuseDetector signals.
    let caps = DeviceCapabilities {
        device_index: 0,
        name: "Test GPU".to_string(),
        vendor: GpuVendor::Nvidia,
        compute_capability: Some("12.0".to_string()),
        total_compute_units: 60,
        min_partition_size: 8,
        partition_alignment: 8,
        l2_cache_bytes: 48 * 1024 * 1024,
        total_memory_bytes: 16 * 1024 * 1024 * 1024,
        pci_bus_id: Some("00000000:01:00.0".to_string()),
        partition_capability: PartitionCapability::HardwareGreenContext,
        supports_balanced_wq: true,
        supports_power_cap: true,
        supports_hw_energy: true,
        power_bounds_w: Some((45.0, 150.0)),
        power_default_limit_w: Some(115.0),
    };

    let unpart_prof = PartitionProfile {
        index: 0,
        label: "unpartitioned".to_string(),
        compute_units_per_class: vec![60, 60],
        urgent_units: 60,
        background_units: 60,
        is_partitioned: false,
        capability: PartitionCapability::HardwareGreenContext,
        urgent_stream: 0,
        background_stream: 0,
    };
    let sliced_prof = PartitionProfile {
        index: 1,
        label: "green_16u_44b".to_string(),
        compute_units_per_class: vec![16, 44],
        urgent_units: 16,
        background_units: 44,
        is_partitioned: true,
        capability: PartitionCapability::HardwareGreenContext,
        urgent_stream: 0,
        background_stream: 0,
    };

    let mut detector = MisuseDetector::new();

    // Baseline healthy loaded snapshot (Gen4 x16, 0 replays).
    let baseline_snap = GpuSnapshot {
        gpu_util_pct: Some(60),
        mem_util_pct: Some(20),
        temp_c: Some(60),
        temp_slowdown_c: Some(87),
        mem_used_bytes: Some(4 * 1024 * 1024 * 1024),
        pcie_link_gen: Some(4),
        pcie_link_width: Some(16),
        pcie_replay_count: Some(0),
        ..GpuSnapshot::default()
    };
    assert!(detector
        .evaluate(&baseline_snap, Some(&caps), Some(&unpart_prof), &[])
        .is_empty());

    // Idle PCIe ASPM drop must NOT false-trigger link degradation.
    let idle_aspm = GpuSnapshot {
        gpu_util_pct: Some(3),
        pcie_link_gen: Some(1),
        pcie_link_width: Some(16),
        pcie_replay_count: Some(0),
        ..baseline_snap.clone()
    };
    assert!(detector
        .evaluate(&idle_aspm, Some(&caps), Some(&unpart_prof), &[])
        .is_empty());

    // Trigger Signal 1 (VRAM >= 90%), Signal 2 (Thermal headroom < 8 C + bit),
    // Signal 3 (DRAM >= 60% under slice), Signal 4 (PCIe replay delta + Gen drop under load).
    let fault_snap = GpuSnapshot {
        gpu_util_pct: Some(85),
        mem_util_pct: Some(65),
        temp_c: Some(82),
        temp_slowdown_c: Some(87),
        mem_used_bytes: Some((15_usize * 1024 * 1024 * 1024) as u64), // 93.75%
        pcie_link_gen: Some(2),
        pcie_link_width: Some(8),
        pcie_replay_count: Some(4),
        throttle_mask: Some(THERMAL_THROTTLE_MASK),
        throttle_labels: decode_throttle_reasons(THERMAL_THROTTLE_MASK),
        ..GpuSnapshot::default()
    };
    let alerts_sliced = detector.evaluate(&fault_snap, Some(&caps), Some(&sliced_prof), &[]);
    assert!(alerts_sliced.iter().any(|a| a.kind == MisuseKind::VramOversubscriptionRisk));
    assert!(alerts_sliced.iter().any(|a| a.kind == MisuseKind::ThermalSlowdownOrThrottle));
    assert!(alerts_sliced
        .iter()
        .any(|a| a.kind == MisuseKind::DramBandwidthContentionUnderSlicing));
    assert!(alerts_sliced.iter().any(|a| a.kind == MisuseKind::PcieLinkDegradationOrReplay));

    // Trigger Signal 5 (Unisolated multi-process contention).
    let two_procs = vec![
        GpuProcessInfo {
            pid: 1001,
            kind: GpuProcessKind::Compute,
            used_gpu_memory_bytes: Some(256 * 1024 * 1024),
            sm_util_pct: Some(45),
            mem_util_pct: Some(10),
            enc_util_pct: None,
            dec_util_pct: None,
        },
        GpuProcessInfo {
            pid: 1002,
            kind: GpuProcessKind::ComputeAndGraphics,
            used_gpu_memory_bytes: Some(512 * 1024 * 1024),
            sm_util_pct: Some(35),
            mem_util_pct: Some(15),
            enc_util_pct: None,
            dec_util_pct: None,
        },
    ];
    let alerts_unpart = detector.evaluate(&baseline_snap, Some(&caps), Some(&unpart_prof), &two_procs);
    let mp = alerts_unpart
        .iter()
        .find(|a| a.kind == MisuseKind::UnisolatedMultiProcessContention)
        .expect("expected UnisolatedMultiProcessContention alert");
    assert_eq!(mp.pids, vec![1001, 1002]);

    // PowerTailorAdvisor: Ok(false) when supports_power_cap == true must switch to Advisory!
    let mut advisor = PowerTailorAdvisor::new();
    let advice_denied =
        advisor.evaluate_and_apply(true, Some(&caps), &baseline_snap, Some(100.0), |_| Ok(false));
    assert_eq!(advice_denied.mode, PowerTailorMode::Advisory);
    assert!(advice_denied.permission_denied);
    assert_eq!(advice_denied.applied_watts, None);
    assert_eq!(advice_denied.target_watts, Some(100.0));

    // Bounds clamping + AutoCap when apply_fn succeeds.
    let mut advisor_ok = PowerTailorAdvisor::new();
    let advice_clamped =
        advisor_ok.evaluate_and_apply(true, Some(&caps), &baseline_snap, Some(10.0), |_| Ok(true));
    assert_eq!(advice_clamped.mode, PowerTailorMode::AutoCap);
    assert!(!advice_clamped.permission_denied);
    assert_eq!(advice_clamped.applied_watts, Some(45.0));
}

#[test]
fn sustained_polling_and_optimization_bounded_memory() {
    let mut engine = DesktopEngine::new(DesktopConfig {
        poll_interval_ms: 50,
        ..DesktopConfig::default()
    });

    let mut rss_100: Option<u64> = None;
    for tick_idx in 1..=1_500_u64 {
        engine.tick();
        if tick_idx == 100 {
            match read_current_proc_rss_bytes() {
                Ok(rss) => rss_100 = Some(rss),
                Err(CoreWeirError::TelemetryUnavailable(_)) => {}
                Err(err) => panic!("unexpected OS RSS error: {err}"),
            }
        }
    }

    let snap = engine.snapshot();
    assert_eq!(snap.tick_count, 1_500);
    assert_eq!(snap.history.len(), TELEMETRY_HISTORY_CAP);
    assert_eq!(snap.history.backing_capacity(), TELEMETRY_HISTORY_CAP);
    assert!(snap.decisions.len() <= DECISION_LOG_CAP);
    assert!(snap.decisions.capacity() <= DECISION_LOG_CAP);
    assert!(snap.processes.capacity() <= PROCESS_TABLE_CAP);

    if let Some(base_rss) = rss_100 {
        let rss_1500 = read_current_proc_rss_bytes().expect("RSS available at tick 1500");
        let growth = rss_1500.saturating_sub(base_rss);
        assert!(
            growth < 2 * 1024 * 1024,
            "RSS grew by {growth} bytes between tick 100 ({base_rss}) and tick 1500 ({rss_1500})"
        );
    }

    // Exercise background loop start/stop + clean Drop join.
    engine.start_background_loop();
    std::thread::sleep(std::time::Duration::from_millis(80));
    engine.stop_background_loop();
    let bg_snap = engine.snapshot();
    assert!(!bg_snap.background_running);
    drop(engine);
}

#[test]
fn out_of_range_device_index_transitions_to_unavailable() {
    let mut engine = DesktopEngine::new(DesktopConfig {
        device_index: 99,
        ..DesktopConfig::default()
    });
    engine.tick();
    let snap = engine.snapshot();
    match &snap.availability {
        GpuAvailability::Unavailable(diag) => {
            assert!(
                !diag.diagnostics.is_empty(),
                "expected explicit out-of-range diagnostics"
            );
        }
        GpuAvailability::Available(caps) => {
            panic!("Expected Unavailable for device_index 99, got Available({caps:?})");
        }
    }
    assert!(!snap.diagnostics.nvml_available);
    assert!(!snap.diagnostics.cuda_driver_available);
    assert!(snap.available_profiles.is_empty());
}

#[test]
fn single_decision_entry_per_profile_transition_and_power_tailor_toggle() {
    let mut engine = DesktopEngine::new(DesktopConfig {
        sla_ms: 0.5,
        initial_mode: OptimizerMode::AutoOptimize,
        initial_target_sms: TargetSmChoice::Auto,
        power_tailor_enabled: false,
        ..DesktopConfig::default()
    });
    engine.tick();

    let init_snap = engine.snapshot();
    let base_decisions = init_snap.decisions.len();
    if init_snap.available_profiles.len() >= 2 {
        // Explicit target SM transitions must emit exactly 1 DecisionEntry per transition.
        let fixed_target = init_snap.available_profiles[1].urgent_units;
        engine.set_target_sms(TargetSmChoice::Fixed(fixed_target));
        let after_fixed = engine.snapshot();
        assert_eq!(
            after_fixed.decisions.len(),
            base_decisions + 1,
            "expected exactly 1 DecisionEntry for Fixed target switch, got {:?}",
            after_fixed.decisions
        );

        engine.set_target_sms(TargetSmChoice::Unpartitioned);
        let after_unpart = engine.snapshot();
        assert_eq!(
            after_unpart.decisions.len(),
            base_decisions + 2,
            "expected exactly 1 DecisionEntry for Unpartitioned switch, got {:?}",
            after_unpart.decisions
        );

        // AutoOptimize via CooperativeWorkloadHandle must emit 1 DecisionEntry per profile switch.
        engine.set_target_sms(TargetSmChoice::Auto);
        let coop = engine.cooperative_handle();
        let before_auto = engine.snapshot();
        let mut prev_label = before_auto
            .active_profile
            .as_ref()
            .map(|p| p.label.clone());
        let mut observed_switches = 0usize;
        for _ in 0..8 {
            coop.report_window_metrics(vec![1.4, 1.6, 1.8], 20, 4.0, 8.0, 0.2)
                .expect("report window metrics");
            let s = engine.snapshot();
            let cur_label = s.active_profile.as_ref().map(|p| p.label.clone());
            if cur_label != prev_label {
                observed_switches += 1;
                prev_label = cur_label;
            }
        }
        let after_auto = engine.snapshot();
        assert_eq!(
            after_auto.decisions.len() - before_auto.decisions.len(),
            observed_switches,
            "expected 1 DecisionEntry per AutoOptimize switch ({observed_switches}), got {}",
            after_auto.decisions.len() - before_auto.decisions.len()
        );
    }

    // PowerTailor toggle on -> off -> Drop restoration check.
    #[cfg(feature = "nvml")]
    let pre_limit_w = coreweir::nvml::NvmlMonitor::new(0)
        .ok()
        .and_then(|m| m.power_management_limit_w());

    engine.set_power_tailor_enabled(true);
    engine.tick();
    let enabled_snap = engine.snapshot();
    assert!(enabled_snap.power_tailor_enabled);
    if matches!(enabled_snap.availability, GpuAvailability::Available(_)) {
        assert!(
            matches!(
                enabled_snap.power_tailor_mode,
                PowerTailorMode::AutoCap | PowerTailorMode::Advisory
            ),
            "expected AutoCap or Advisory when GPU is available, got {:?}",
            enabled_snap.power_tailor_mode
        );
    } else {
        assert_eq!(enabled_snap.power_tailor_mode, PowerTailorMode::Off);
    }

    engine.set_power_tailor_enabled(false);
    let disabled_snap = engine.snapshot();
    assert!(!disabled_snap.power_tailor_enabled);
    assert_eq!(disabled_snap.power_tailor_mode, PowerTailorMode::Off);
    assert_eq!(disabled_snap.applied_power_cap_w, None);

    #[cfg(feature = "nvml")]
    if let Some(expected_w) = pre_limit_w {
        if let Some(got_w) = coreweir::nvml::NvmlMonitor::new(0)
            .ok()
            .and_then(|m| m.power_management_limit_w())
        {
            assert!(
                (got_w - expected_w).abs() < 0.5,
                "power limit not restored after SetPowerTailor(false): pre={expected_w:.2}W post={got_w:.2}W"
            );
        }
    }

    drop(engine);

    #[cfg(feature = "nvml")]
    if let Some(expected_w) = pre_limit_w {
        if let Some(got_w) = coreweir::nvml::NvmlMonitor::new(0)
            .ok()
            .and_then(|m| m.power_management_limit_w())
        {
            assert!(
                (got_w - expected_w).abs() < 0.5,
                "power limit drifted after Drop: pre={expected_w:.2}W post={got_w:.2}W"
            );
        }
    }
}

#[cfg(all(feature = "driver", feature = "nvml"))]
static GPU_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(all(feature = "driver", feature = "nvml"))]
fn ensure_live_gpu() -> bool {
    let cuda_ok = match coreweir::silicon::device_count() {
        Ok(c) if c >= 1 => true,
        Ok(_) | Err(_) if !cfg!(feature = "live-gpu-tests") => return false,
        Ok(_) => panic!("live-gpu-tests enabled, expected at least one CUDA GPU"),
        Err(e) => panic!("live-gpu-tests enabled, CUDA device_count failed: {e}"),
    };
    let nvml_ok = match coreweir::nvml::NvmlMonitor::device_count() {
        Ok(c) if c >= 1 => true,
        Ok(_) | Err(_) if !cfg!(feature = "live-gpu-tests") => return false,
        Ok(_) => panic!("live-gpu-tests enabled, expected at least one NVML GPU"),
        Err(e) => panic!("live-gpu-tests enabled, NVML device_count failed: {e}"),
    };
    cuda_ok && nvml_ok
}

#[test]
fn savings_math_handles_improvements_regressions_and_honest_power_tailor() {
    // 1. Verified improvement: p99 drops 20ms -> 0.2ms (-99%), eta_CW rises 10 -> 80 U/J.
    let base = PairedArmInput {
        profile_label: "unpartitioned".to_string(),
        urgent_p50_ms: 0.40,
        urgent_p99_ms: 20.0,
        urgent_ops: 100,
        sla_compliant_ops: 20,
        bg_ops_per_s: 1000.0,
        power_w: Some(50.0),
        energy_j: Some(2.0),
    };
    let opt = PairedArmInput {
        profile_label: "green_8u_52b".to_string(),
        urgent_p50_ms: 0.03,
        urgent_p99_ms: 0.20,
        urgent_ops: 100,
        sla_compliant_ops: 96,
        bg_ops_per_s: 880.0,
        power_w: Some(48.0),
        energy_j: Some(1.2),
    };
    let ab = AbSavingsMetrics::from_paired_arms(
        &base,
        &opt,
        0.25,
        8,
        52,
        60,
        true,
        Some(128 * 1024 * 1024),
    );
    assert!((ab.p99_latency_saved_pct - 99.0).abs() < 1e-6);
    assert!((ab.p99_speedup_x.unwrap() - 100.0).abs() < 1e-6);
    assert!((ab.bg_throughput_retained_pct.unwrap() - 88.0).abs() < 1e-6);
    assert!((ab.baseline_eta_cw.unwrap() - 10.0).abs() < 1e-6);
    assert!((ab.optimized_eta_cw.unwrap() - 80.0).abs() < 1e-6);
    assert!((ab.eta_cw_gain_pct.unwrap() - 700.0).abs() < 1e-6);
    assert!((ab.energy_per_op_saved_pct.unwrap() - 87.5).abs() < 1e-6);
    assert!(ab.smid_disjoint_verified);
    assert_eq!(ab.cuda_vram_reclaimed_bytes, Some(128 * 1024 * 1024));

    // 2. Honest negative regression when slicing hurts latency (e.g. DRAM-bound case).
    let regressed_opt = PairedArmInput {
        profile_label: "green_8u_52b".to_string(),
        urgent_p50_ms: 1.5,
        urgent_p99_ms: 25.0,
        urgent_ops: 100,
        sla_compliant_ops: 10,
        bg_ops_per_s: 700.0,
        power_w: None,
        energy_j: None,
    };
    let ab_reg = AbSavingsMetrics::from_paired_arms(&base, &regressed_opt, 0.25, 8, 52, 60, false, None);
    assert!((ab_reg.p99_latency_saved_pct - (-25.0)).abs() < 1e-6);
    assert!(ab_reg.optimized_eta_cw.is_none());
    assert!(ab_reg.energy_per_op_saved_pct.is_none());

    // 3. Honest Power Tailor Wh accounting: idle GPU must NOT accumulate fake energy savings!
    let mut summary = SavingsSummary::default();
    let idle_gpu = GpuSnapshot {
        power_w: Some(9.5),
        ..GpuSnapshot::default()
    };
    summary.update_power_tailor(
        PowerTailorMode::AutoCap,
        Some(150.0),
        Some(130.0),
        Some(130.0),
        Some(&idle_gpu),
        60.0,
    );
    assert_eq!(summary.active_power_cap_delta_w, Some(20.0));
    assert!((summary.active_power_cap_delta_pct.unwrap() - (20.0 / 150.0 * 100.0)).abs() < 1e-6);
    assert_eq!(summary.cumulative_power_cap_saved_wh, 0.0);
    assert_eq!(summary.active_cap_seconds, 0.0);

    // Loaded GPU hitting the 130 W cap integrates real Wh saved.
    let loaded_gpu = GpuSnapshot {
        power_w: Some(128.0), // >= 130 * 0.92
        ..GpuSnapshot::default()
    };
    summary.update_power_tailor(
        PowerTailorMode::AutoCap,
        Some(150.0),
        Some(130.0),
        Some(130.0),
        Some(&loaded_gpu),
        180.0,
    );
    assert!((summary.active_cap_seconds - 180.0).abs() < 1e-6);
    assert!((summary.cumulative_power_cap_saved_wh - 1.0).abs() < 1e-6); // 20W * 180s / 3600 = 1.0 Wh

    // Advisory mode must never populate active cap delta or integrate Wh.
    summary.update_power_tailor(
        PowerTailorMode::Advisory,
        Some(150.0),
        None,
        Some(135.0),
        Some(&loaded_gpu),
        180.0,
    );
    assert_eq!(summary.active_power_cap_delta_w, None);
    assert_eq!(summary.advisory_power_cap_delta_w, Some(15.0));
    assert!((summary.cumulative_power_cap_saved_wh - 1.0).abs() < 1e-6);
}

#[cfg(all(feature = "driver", feature = "nvml"))]
#[test]
fn live_nvml_and_cuda_telemetry_accuracy() {
    if !ensure_live_gpu() {
        return;
    }
    let _gpu_guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    let mon = coreweir::nvml::NvmlMonitor::new(0).expect("open NVML device 0");
    let expected_name = mon.device_name().expect("NVML device name");
    let expected_sys = mon.system_info();
    let expected_meta = coreweir::silicon::query_device_meta(0).expect("CUDA device meta");
    let expected_procs_before = mon.running_processes().expect("NVML running processes");

    let mut engine = DesktopEngine::new(DesktopConfig::default());
    engine.tick();
    let snap = engine.snapshot();
    let expected_procs_after = mon.running_processes().expect("NVML running processes after");

    let caps = match &snap.availability {
        GpuAvailability::Available(c) => c,
        GpuAvailability::Unavailable(d) => {
            panic!("Expected live GPU availability, got Unavailable: {}", d.summary)
        }
    };

    assert!(!caps.name.is_empty());
    assert!(
        caps.name == expected_meta.sm_info.device_name || caps.name == expected_name,
        "caps.name={} vs expected_meta={} / nvml={}",
        caps.name,
        expected_meta.sm_info.device_name,
        expected_name
    );
    assert_eq!(
        caps.total_compute_units,
        expected_meta.sm_info.total_sms as u32
    );
    assert_eq!(
        snap.diagnostics.driver_version,
        expected_sys.driver_version
    );

    let gpu = snap.latest_gpu.as_ref().expect("live GpuSnapshot");
    assert!(gpu.temp_c.is_some());
    assert!(gpu.power_w.is_some());
    assert!(gpu.power_limit_w.is_some());
    assert!(gpu.sm_clock_mhz.is_some());
    assert!(gpu.gpu_util_pct.is_some());
    assert!(gpu.mem_used_bytes.is_some());
    assert_eq!(snap.soh_score, gpu.soh_score());
    assert!(snap.soh_score.is_some_and(|s| (0.0..=100.0).contains(&s)));
    if OsTelemetryProvider::new().is_ok() {
        assert!(snap.latest_os.is_some(), "expected latest_os snapshot");
    }

    // Verify all reported processes match NVML PIDs & kinds (never fabricated or stale).
    for proc_entry in &snap.processes {
        assert!(proc_entry.pid > 0);
        let matched = expected_procs_before
            .iter()
            .chain(expected_procs_after.iter())
            .any(|e| e.pid == proc_entry.pid && e.kind == proc_entry.kind);
        assert!(
            matched,
            "snapshot process pid={} kind={:?} missing from NVML running_processes",
            proc_entry.pid, proc_entry.kind
        );
    }
    for stable in expected_procs_before
        .iter()
        .filter(|b| expected_procs_after.iter().any(|a| a.pid == b.pid && a.kind == b.kind))
        .take(PROCESS_TABLE_CAP)
    {
        assert!(
            snap.processes
                .iter()
                .any(|p| p.pid == stable.pid && p.kind == stable.kind),
            "stable NVML process pid={} kind={:?} missing from snap.processes",
            stable.pid,
            stable.kind
        );
    }
}

#[cfg(all(feature = "driver", feature = "nvml"))]
#[test]
fn active_workload_sm_optimization_preserves_continuity_and_crc() {
    if !ensure_live_gpu() {
        return;
    }
    let _gpu_guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    let mut engine = DesktopEngine::new(DesktopConfig::default());
    let init_snap = engine.snapshot();
    let report = engine
        .run_continuity_integrity_check(800)
        .expect("live CUDA continuity integrity check");

    assert!(!report.stalled, "workload stalled: {report:?}");
    assert!(report.urgent_ops > 0, "expected urgent_ops > 0");
    assert!(report.bg_ops > 0, "expected bg_ops > 0");
    assert!(
        report.output_crc_verified,
        "CRC mismatch: urgent_err={}, bg_err={}",
        report.urgent_max_abs_err,
        report.bg_max_abs_err
    );
    assert!(report.urgent_max_abs_err < 1e-4);
    assert!(report.bg_max_abs_err < 1e-4);

    if init_snap.diagnostics.green_ctx_supported {
        assert!(
            report.switch_count >= 1,
            "expected >= 1 Green Context switch, got {}",
            report.switch_count
        );
        let ab = report
            .savings
            .as_ref()
            .expect("paired A/B savings must be reported when Green Context is supported");
        assert!(ab.baseline_urgent_p99_ms > 0.0);
        assert!(ab.optimized_urgent_p99_ms > 0.0);
        assert!(ab.smid_disjoint_verified, "expected verified %smid disjointness");
        let after_snap = engine.snapshot();
        assert!(after_snap.savings.last_ab.is_some());
    }
    assert!(report.probe_paused_during_busy);
    assert_eq!(report.spin_probes_during_busy, 0);
}

#[test]
fn idle_browsers_do_not_false_alert_and_laptop_power_tailor_anchors_enforced_limit() {
    let caps = DeviceCapabilities {
        device_index: 0,
        name: "NVIDIA GeForce RTX 5080 Laptop GPU".to_string(),
        vendor: GpuVendor::Nvidia,
        compute_capability: Some("12.0".to_string()),
        total_compute_units: 60,
        min_partition_size: 8,
        partition_alignment: 8,
        l2_cache_bytes: 48 * 1024 * 1024,
        total_memory_bytes: 16 * 1024 * 1024 * 1024,
        pci_bus_id: Some("00000000:01:00.0".to_string()),
        partition_capability: PartitionCapability::HardwareGreenContext,
        supports_balanced_wq: true,
        supports_power_cap: false,
        supports_hw_energy: true,
        power_bounds_w: Some((5.0, 130.0)),
        power_default_limit_w: Some(80.0),
    };
    let unpart = PartitionProfile {
        index: 0,
        label: "unpartitioned".to_string(),
        compute_units_per_class: vec![60, 60],
        urgent_units: 60,
        background_units: 60,
        is_partitioned: false,
        capability: PartitionCapability::HardwareGreenContext,
        urgent_stream: 0,
        background_stream: 0,
    };
    let sliced = PartitionProfile {
        index: 1,
        label: "green_16u_44b".to_string(),
        compute_units_per_class: vec![16, 44],
        urgent_units: 16,
        background_units: 44,
        is_partitioned: true,
        capability: PartitionCapability::HardwareGreenContext,
        urgent_stream: 0,
        background_stream: 0,
    };

    // 1. Two idle browser C+G processes at 2% GPU util must NOT trigger contention alert.
    let idle_snap = GpuSnapshot {
        gpu_util_pct: Some(2),
        mem_util_pct: Some(3),
        temp_c: Some(47),
        temp_slowdown_c: Some(87),
        power_w: Some(14.5),
        power_limit_w: Some(55.0),
        power_default_limit_w: Some(80.0),
        ..GpuSnapshot::default()
    };
    let idle_browsers = vec![
        GpuProcessInfo {
            pid: 4040,
            kind: GpuProcessKind::ComputeAndGraphics,
            used_gpu_memory_bytes: None,
            sm_util_pct: None,
            mem_util_pct: None,
            enc_util_pct: None,
            dec_util_pct: None,
        },
        GpuProcessInfo {
            pid: 16468,
            kind: GpuProcessKind::ComputeAndGraphics,
            used_gpu_memory_bytes: None,
            sm_util_pct: None,
            mem_util_pct: None,
            enc_util_pct: None,
            dec_util_pct: None,
        },
    ];
    let mut detector = MisuseDetector::new();
    let idle_alerts = detector.evaluate(&idle_snap, Some(&caps), Some(&unpart), &idle_browsers);
    assert!(
        !idle_alerts
            .iter()
            .any(|a| a.kind == MisuseKind::UnisolatedMultiProcessContention),
        "idle browser processes must not false-trigger contention: {idle_alerts:?}"
    );

    // 2. Active external compute processes still trigger contention even when internal slice is active.
    let active_procs = vec![
        GpuProcessInfo {
            pid: 2001,
            kind: GpuProcessKind::Compute,
            used_gpu_memory_bytes: Some(512 * 1024 * 1024),
            sm_util_pct: Some(45),
            mem_util_pct: Some(10),
            enc_util_pct: None,
            dec_util_pct: None,
        },
        GpuProcessInfo {
            pid: 2002,
            kind: GpuProcessKind::Compute,
            used_gpu_memory_bytes: Some(512 * 1024 * 1024),
            sm_util_pct: Some(40),
            mem_util_pct: Some(15),
            enc_util_pct: None,
            dec_util_pct: None,
        },
    ];
    let active_alerts = detector.evaluate(&idle_snap, Some(&caps), Some(&sliced), &active_procs);
    assert!(
        active_alerts
            .iter()
            .any(|a| a.kind == MisuseKind::UnisolatedMultiProcessContention),
        "active multi-process external contention must remain visible under internal slicing"
    );

    // 3. Laptop PowerTailor must anchor on enforced 55 W (< 80 W default) and never recommend > 55 W.
    let warm_laptop = GpuSnapshot {
        temp_c: Some(81),
        temp_slowdown_c: Some(87),
        power_limit_w: Some(55.0),
        power_default_limit_w: Some(80.0),
        gpu_util_pct: Some(80),
        mem_util_pct: Some(25),
        ..GpuSnapshot::default()
    };
    let target = PowerTailorAdvisor::compute_bounded_target_w(Some(&caps), &warm_laptop, None)
        .expect("bounded target");
    assert!(
        target <= 55.0 * 0.90 + 1e-6,
        "expected thermal trim below enforced 55 W (<= 49.5 W), got {target:.2} W"
    );

    // 3b. Writable desktop AutoCap must NOT exponentially ratchet (0.90^k) when NVML reflects
    //     a previously written lower `power_management_limit_w`, and must recover to default once cool.
    let desktop_caps = DeviceCapabilities {
        supports_power_cap: true,
        power_bounds_w: Some((100.0, 300.0)),
        power_default_limit_w: Some(200.0),
        ..caps.clone()
    };
    let warm_after_cap = GpuSnapshot {
        temp_c: Some(81),
        temp_slowdown_c: Some(87),
        power_management_limit_w: Some(180.0),
        power_limit_w: Some(180.0),
        power_default_limit_w: Some(200.0),
        gpu_util_pct: Some(85),
        mem_util_pct: Some(30),
        ..GpuSnapshot::default()
    };
    let stable_target =
        PowerTailorAdvisor::compute_bounded_target_w(Some(&desktop_caps), &warm_after_cap, None)
            .expect("writable bounded target");
    assert!(
        (stable_target - 180.0).abs() < 1e-6,
        "writable AutoCap must stay anchored at 0.90*default (180 W) without ratcheting, got {stable_target:.2} W"
    );
    let cooled_after_cap = GpuSnapshot {
        temp_c: Some(60),
        temp_slowdown_c: Some(87),
        power_management_limit_w: Some(180.0),
        power_limit_w: Some(180.0),
        power_default_limit_w: Some(200.0),
        gpu_util_pct: Some(85),
        mem_util_pct: Some(30),
        ..GpuSnapshot::default()
    };
    let recovered_target =
        PowerTailorAdvisor::compute_bounded_target_w(Some(&desktop_caps), &cooled_after_cap, None)
            .expect("recovered target");
    assert!(
        (recovered_target - 200.0).abs() < 1e-6,
        "writable AutoCap must recover to default 200 W once cooled, got {recovered_target:.2} W"
    );

    // 4. Repeated ticks with PowerTailor enabled must not flood the decision log.
    let mut engine = DesktopEngine::new(DesktopConfig {
        power_tailor_enabled: true,
        ..DesktopConfig::default()
    });
    for _ in 0..20 {
        engine.tick();
    }
    let snap = engine.snapshot();
    let advisory_entries = snap
        .decisions
        .iter()
        .filter(|d| d.action == "power_tailor_advisory")
        .count();
    assert!(
        advisory_entries <= 1,
        "power_tailor_advisory flooded decision log: {advisory_entries} entries"
    );
}

#[test]
fn loopback_control_bridge_serves_policy_observes_admits_and_blocks_csrf() {
    use std::io::{Read, Write};
    use std::net::TcpStream;

    use coreweir_desktop::control_bridge::{
        BridgeAdmitResponse, BridgePolicyResponse, DesktopControlBridge,
    };

    let mut engine = DesktopEngine::new(DesktopConfig::default());
    engine.tick();
    let bridge = DesktopControlBridge::start(0, engine.control_bridge_handle())
        .expect("start loopback desktop control bridge");
    let addr = bridge.local_addr();
    assert!(addr.ip().is_loopback());

    let send_raw = |raw: &[u8]| -> String {
        let mut s = TcpStream::connect(addr).expect("connect bridge");
        s.write_all(raw).expect("write request");
        let mut out = String::new();
        s.read_to_string(&mut out).expect("read response");
        out
    };

    // 1. GET /api/policy returns live optimizer state.
    let policy_resp = send_raw(b"GET /api/policy HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
    assert!(policy_resp.starts_with("HTTP/1.1 200 OK\r\n"));
    let (_, body) = policy_resp.split_once("\r\n\r\n").expect("http split");
    let pol: BridgePolicyResponse = serde_json::from_str(body).expect("valid policy json");
    assert_eq!(pol.connected_workloads, 0);

    // 2. Cross-origin browser POST is rejected with 403 Forbidden.
    let csrf_body = r#"{"q_waiting":1,"queue_delay_ms":0.5}"#;
    let csrf_req = format!(
        "POST /api/admit HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nOrigin: https://evil.example\r\nContent-Type: text/plain\r\nContent-Length: {}\r\n\r\n{csrf_body}",
        addr.port(),
        csrf_body.len()
    );
    let csrf_resp = send_raw(csrf_req.as_bytes());
    assert!(
        csrf_resp.starts_with("HTTP/1.1 403 Forbidden\r\n"),
        "expected 403 CSRF rejection, got: {csrf_resp}"
    );

    // 3. Local POST /api/observe updates connected_workloads and returns live policy.
    let obs_body = r#"{"workload_id":"pytest_demo","latencies_ms":[0.5,0.6,0.7],"urgent_ops_completed":3,"bg_progress":10.0,"energy_j":4.0,"duration_s":0.2}"#;
    let obs_req = format!(
        "POST /api/observe HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{obs_body}",
        addr.port(),
        obs_body.len()
    );
    let obs_resp = send_raw(obs_req.as_bytes());
    assert!(obs_resp.starts_with("HTTP/1.1 200 OK\r\n"));
    let (_, obs_json) = obs_resp.split_once("\r\n\r\n").expect("http split");
    let pol_after: BridgePolicyResponse = serde_json::from_str(obs_json).expect("policy json");
    assert_eq!(pol_after.connected_workloads, 1);

    // 4. Local POST /api/admit returns valid admission JSON.
    let admit_body = r#"{"q_waiting":2,"queue_delay_ms":0.4}"#;
    let admit_req = format!(
        "POST /api/admit HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{admit_body}",
        addr.port(),
        admit_body.len()
    );
    let admit_resp = send_raw(admit_req.as_bytes());
    assert!(admit_resp.starts_with("HTTP/1.1 200 OK\r\n"));
    let (_, admit_json) = admit_resp.split_once("\r\n\r\n").expect("http split");
    let _: BridgeAdmitResponse = serde_json::from_str(admit_json).expect("admit json");

    drop(bridge);
}
