#![forbid(unsafe_code)]

use std::collections::VecDeque;
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::Instant;

use coreweir::backend::{DeviceCapabilities, GpuVendor, PartitionCapability, PartitionProfile};
use coreweir::nvml::{GpuProcessInfo, GpuProcessKind, GpuSnapshot};
use coreweir::os_telemetry::{read_current_proc_rss_bytes, OsHostSnapshot, OsTelemetryProvider};
use coreweir::roofline::WorkloadRegime;

use coreweir_desktop::diagnostics::SystemDiagnostics;
use coreweir_desktop::engine::{
    DesktopConfig, DesktopEngine, DesktopSnapshot, GpuAvailability, ObservedGpuProcess,
    OptimizerMode, SavingsSummary, TargetSmChoice, TelemetrySample, DECISION_LOG_CAP,
    PROCESS_TABLE_CAP, TELEMETRY_HISTORY_CAP,
};
use coreweir_desktop::font::MAX_GLYPH_CACHE_ENTRIES;
use coreweir_desktop::misuse::{
    MisuseAlert, MisuseKind, MisuseSeverity, PowerTailorMode, ProbeGuard, ProbePolicy,
};
use coreweir_desktop::renderer::SoftwareRenderer;
use coreweir_desktop::ring::RingBuffer;
use coreweir_desktop::ui_kit::{AppView, UiState};

fn mib(bytes: u64) -> f64 {
    (bytes as f64) / (1024.0 * 1024.0)
}

#[test]
fn challenger_rss_layer_breakdown_and_ui_render_stress() {
    let rss_base = read_current_proc_rss_bytes().ok();

    let t_os = Instant::now();
    let os_prov = OsTelemetryProvider::new().ok();
    if let Some(ref prov) = os_prov {
        for _ in 0..10 {
            let _ = prov.snapshot();
        }
    }
    let os_10_ms = t_os.elapsed().as_secs_f64() * 1000.0;
    let rss_after_os = read_current_proc_rss_bytes().ok();

    // 240 UI renders at 1680x1080 + 36 resize cycles across 960x640..1920x1200
    let mut renderer = SoftwareRenderer::new();
    let diag = SystemDiagnostics::from_probe_errors("windows", "x86_64", None, None);
    let snap = DesktopSnapshot {
        availability: GpuAvailability::Unavailable(diag.clone()),
        diagnostics: diag,
        mode: OptimizerMode::Paused,
        target_sm_choice: TargetSmChoice::Auto,
        power_tailor_enabled: false,
        power_tailor_mode: PowerTailorMode::Off,
        power_tailor_notice: None,
        recommended_power_cap_w: None,
        applied_power_cap_w: None,
        latest_gpu: None,
        latest_os: None,
        proc_rss_bytes: rss_after_os,
        soh_score: None,
        thermal_headroom_c: None,
        active_profile: None,
        available_profiles: Vec::new(),
        regime: None,
        history: RingBuffer::new(),
        decisions: VecDeque::with_capacity(DECISION_LOG_CAP),
        processes: Vec::new(),
        alerts: Vec::new(),
        probe_policy: ProbePolicy::AllowMinimal,
        last_smid_probe: None,
        last_continuity: None,
        savings: SavingsSummary::default(),
        background_running: false,
        tick_count: 1,
        last_error: None,
    };
    let mut ui = UiState::new();
    for _ in 0..20 {
        let _ = renderer.render(&snap, &ui, 1680, 1080).expect("warmup render");
    }
    let rss_ui_warm = read_current_proc_rss_bytes().ok();
    let t_ui = Instant::now();
    for i in 0..240_u32 {
        ui.view = match i % 3 {
            0 => AppView::Live,
            1 => AppView::Processes,
            _ => AppView::Diagnostics,
        };
        let (w, h) = if i % 6 == 0 {
            match (i / 6) % 4 {
                0 => (960, 640),
                1 => (1280, 800),
                2 => (1920, 1200),
                _ => (1680, 1080),
            }
        } else {
            (1680, 1080)
        };
        let frame = renderer.render(&snap, &ui, w, h).expect("stress render");
        assert_eq!(frame.width(), w);
        assert_eq!(frame.height(), h);
    }
    let ui_240_ms = t_ui.elapsed().as_secs_f64() * 1000.0;
    let rss_after_ui = read_current_proc_rss_bytes().ok();
    assert!(renderer.glyph_cache_len() <= MAX_GLYPH_CACHE_ENTRIES);

    if let (Some(w0), Some(w1)) = (rss_ui_warm, rss_after_ui) {
        let ui_growth = w1.saturating_sub(w0);
        assert!(
            ui_growth < 2 * 1024 * 1024,
            "UI 240-render + resize stress leaked {ui_growth} bytes"
        );
    }

    #[cfg(feature = "nvml")]
    let (rss_after_nvml, nvml_10_ms) = {
        let t0 = Instant::now();
        let mon = coreweir::nvml::NvmlMonitor::new(0).ok();
        if let Some(ref m) = mon {
            for _ in 0..10 {
                let _ = m.snapshot();
                let _ = m.running_processes();
            }
        }
        let elapsed = t0.elapsed().as_secs_f64() * 1000.0;
        let rss = read_current_proc_rss_bytes().ok();
        drop(mon);
        (rss, elapsed)
    };
    #[cfg(not(feature = "nvml"))]
    let (rss_after_nvml, nvml_10_ms) = (None::<u64>, 0.0_f64);

    #[cfg(any(feature = "driver", feature = "cuda"))]
    let (rss_after_cuda_ctx, rss_after_green_pool) = {
        let mut ctx_rss = None;
        let mut pool_rss = None;
        if let Ok(ctrl) = coreweir::silicon::SiliconController::new(0) {
            ctx_rss = read_current_proc_rss_bytes().ok();
            if let Ok(meta) = ctrl.query_meta() {
                if meta.supports_green_ctx {
                    if let Ok(pool) = coreweir::controller::GreenContextPool::new_with_options(
                        &ctrl,
                        &[8, 16, 24],
                        meta.supports_balanced_wq,
                    ) {
                        pool_rss = read_current_proc_rss_bytes().ok();
                        drop(pool);
                    }
                }
            }
            drop(ctrl);
        }
        (ctx_rss, pool_rss)
    };
    #[cfg(not(any(feature = "driver", feature = "cuda")))]
    let (rss_after_cuda_ctx, rss_after_green_pool) = (None::<u64>, None::<u64>);

    eprintln!(
        "RSS_PROBE base={:?} os={:?} (10x={:.1}ms) ui_warm={:?} ui_240={:?} (240x={:.1}ms) nvml={:?} (10x={:.1}ms) cuda_ctx={:?} green_pool={:?}",
        rss_base.map(mib),
        rss_after_os.map(mib),
        os_10_ms,
        rss_ui_warm.map(mib),
        rss_after_ui.map(mib),
        ui_240_ms,
        rss_after_nvml.map(mib),
        nvml_10_ms,
        rss_after_cuda_ctx.map(mib),
        rss_after_green_pool.map(mib),
    );
}

#[test]
fn challenger_concurrency_stress_and_nvml_power_restore() {
    #[cfg(feature = "nvml")]
    let pre_power_limit_w = coreweir::nvml::NvmlMonitor::new(0)
        .ok()
        .and_then(|m| m.power_management_limit_w());

    let mut engine = DesktopEngine::new(DesktopConfig {
        poll_interval_ms: 50,
        ..DesktopConfig::default()
    });
    engine.start_background_loop();

    let handle_a = engine.cooperative_handle();
    let handle_b = engine.cooperative_handle();
    let barrier = Arc::new(Barrier::new(3));

    let b1 = Arc::clone(&barrier);
    let t1 = thread::spawn(move || {
        b1.wait();
        for i in 0..60_u64 {
            let _ = handle_a.active_partition();
            let _ = handle_a.admit_urgent_launch((i % 5) as usize, (i % 3) as f64);
            let _ = handle_a.report_window_metrics(
                vec![0.3, 0.4, 0.5],
                12,
                8.0,
                4.0,
                0.05,
            );
        }
    });

    let b2 = Arc::clone(&barrier);
    let t2 = thread::spawn(move || {
        b2.wait();
        for i in 0..60_u64 {
            let _ = handle_b.active_partition();
            let _ = handle_b.admit_urgent_launch((i % 2) as usize, 0.1);
        }
    });

    barrier.wait();
    for i in 0..60_u32 {
        let mode = match i % 3 {
            0 => OptimizerMode::AutoOptimize,
            1 => OptimizerMode::Manual,
            _ => OptimizerMode::Paused,
        };
        engine.set_optimizer_mode(mode);
        let target = match i % 4 {
            0 => TargetSmChoice::Auto,
            1 => TargetSmChoice::Unpartitioned,
            2 => TargetSmChoice::Fixed(8),
            _ => TargetSmChoice::Fixed(16),
        };
        engine.set_target_sms(target);
        engine.set_power_tailor_enabled(i % 2 == 0);
        if i % 10 == 0 {
            engine.request_smid_probe();
        }
        let snap = engine.snapshot();
        assert!(snap.history.len() <= TELEMETRY_HISTORY_CAP);
        assert!(snap.decisions.len() <= DECISION_LOG_CAP);
        assert!(snap.processes.capacity() <= PROCESS_TABLE_CAP);
    }

    t1.join().expect("coop thread 1");
    t2.join().expect("coop thread 2");

    // Verify CooperativeWorkloadHandle rejects cleanly after Drop without hanging.
    let post_drop_handle = engine.cooperative_handle();
    engine.stop_background_loop();
    drop(engine);

    let post_res = post_drop_handle.admit_urgent_launch(1, 0.5);
    assert!(post_res.is_err(), "expected error after DesktopEngine drop");

    #[cfg(feature = "nvml")]
    if let Some(expected_w) = pre_power_limit_w {
        let post_power_limit_w = coreweir::nvml::NvmlMonitor::new(0)
            .ok()
            .and_then(|m| m.power_management_limit_w());
        if let Some(got_w) = post_power_limit_w {
            assert!(
                (got_w - expected_w).abs() < 0.5,
                "NVML power limit drifted after Drop: pre={expected_w:.2}W, post={got_w:.2}W"
            );
        }
    }
}

#[test]
fn challenger_bitmap_fallback_resolutions_and_auto_optimize_adaptation() {
    let caps = DeviceCapabilities {
        device_index: 0,
        name: "NVIDIA RTX PRO 6000 Blackwell Workstation Edition Max-Q".to_string(),
        vendor: GpuVendor::Nvidia,
        compute_capability: Some("12.0".to_string()),
        total_compute_units: 60,
        min_partition_size: 8,
        partition_alignment: 8,
        l2_cache_bytes: 48 * 1024 * 1024,
        total_memory_bytes: 16_303 * 1024 * 1024,
        pci_bus_id: Some("00000000:01:00.0".to_string()),
        partition_capability: PartitionCapability::HardwareGreenContext,
        supports_balanced_wq: true,
        supports_power_cap: true,
        supports_hw_energy: true,
        power_bounds_w: Some((55.0, 175.0)),
        power_default_limit_w: Some(150.0),
    };
    let prof0 = PartitionProfile {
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
    let mut history = RingBuffer::new();
    for i in 0..240_u32 {
        history.push(TelemetrySample {
            timestamp_s: f64::from(i) * 0.25,
            gpu_util_pct: Some(50),
            mem_util_pct: Some(30),
            power_w: Some(110.0),
            power_limit_w: Some(150.0),
            temp_c: Some(65),
            sm_clock_mhz: Some(2100),
            urgent_sms: Some(60),
            background_sms: Some(60),
            soh_score: Some(95.0),
            host_cpu_util_pct: Some(22.0),
            proc_rss_bytes: Some(147 * 1024 * 1024),
        });
    }
    let long_snap = DesktopSnapshot {
        availability: GpuAvailability::Available(caps),
        diagnostics: SystemDiagnostics::from_probe_errors("windows", "x86_64", None, None),
        mode: OptimizerMode::AutoOptimize,
        target_sm_choice: TargetSmChoice::Auto,
        power_tailor_enabled: true,
        power_tailor_mode: PowerTailorMode::Advisory,
        power_tailor_notice: Some(
            "Advisory mode: elevated privileges (Admin/root) required to apply NVML power caps."
                .to_string(),
        ),
        recommended_power_cap_w: Some(140.0),
        applied_power_cap_w: None,
        latest_gpu: Some(GpuSnapshot {
            power_w: Some(112.4),
            temp_c: Some(65),
            temp_slowdown_c: Some(87),
            sm_clock_mhz: Some(2100),
            gpu_util_pct: Some(55),
            mem_util_pct: Some(32),
            mem_used_bytes: Some(12_800 * 1024 * 1024),
            mem_free_bytes: Some(3_503 * 1024 * 1024),
            ..GpuSnapshot::default()
        }),
        latest_os: Some(OsHostSnapshot {
            timestamp_s: 1.0,
            cpu_util_pct: 20.0,
            logical_cpus: 16,
            ram_total_bytes: 32 * 1024 * 1024 * 1024,
            ram_avail_bytes: 16 * 1024 * 1024 * 1024,
            ram_used_pct: 50.0,
            proc_rss_bytes: 147 * 1024 * 1024,
            proc_cpu_pct: 1.0,
            nics: Vec::new(),
        }),
        proc_rss_bytes: Some(147 * 1024 * 1024),
        soh_score: Some(95.0),
        thermal_headroom_c: Some(22.0),
        active_profile: Some(prof0.clone()),
        available_profiles: vec![prof0],
        regime: Some(WorkloadRegime::ComputeBound),
        history,
        decisions: VecDeque::new(),
        processes: vec![ObservedGpuProcess {
            pid: 4242,
            name: Some("very_long_training_worker_executable_name_v2.exe".to_string()),
            kind: GpuProcessKind::ComputeAndGraphics,
            used_gpu_memory_bytes: Some(10_500 * 1024 * 1024),
            sm_util_pct: Some(52),
            mem_util_pct: Some(30),
            enc_util_pct: None,
            dec_util_pct: None,
        }],
        alerts: vec![MisuseAlert {
            kind: MisuseKind::VramOversubscriptionRisk,
            severity: MisuseSeverity::Warning,
            title: "VRAM oversubscription risk".to_string(),
            detail: "14.5 / 15.9 GiB used".to_string(),
            recommendation: "Reduce batch size".to_string(),
            pids: Vec::new(),
        }],
        probe_policy: ProbePolicy::PauseBusy,
        last_smid_probe: None,
        last_continuity: None,
        savings: SavingsSummary::default(),
        background_running: true,
        tick_count: 100,
        last_error: None,
    };

    let mut renderer = SoftwareRenderer::with_bitmap_fallback();
    let mut ui = UiState::new();
    for (w, h) in [(960_u32, 640_u32), (1280, 800), (1920, 1200)] {
        for view in [AppView::Live, AppView::Processes, AppView::Diagnostics] {
            ui.view = view;
            let t0 = Instant::now();
            let frame = renderer
                .render(&long_snap, &ui, w, h)
                .expect("bitmap fallback render");
            let render_ms = t0.elapsed().as_secs_f64() * 1000.0;
            eprintln!("BITMAP_RENDER {w}x{h} {view:?} -> {render_ms:.2} ms");
            frame.ui_tree().assert_no_overlaps().expect("no overlaps");
            frame
                .ui_tree()
                .assert_within_bounds(w, h)
                .expect("within bounds");
            frame
                .ui_tree()
                .assert_one_to_three_toolbar()
                .expect("1-to-3 toolbar");
            frame
                .ui_tree()
                .assert_no_anti_slop_violations()
                .expect("no anti-slop");
        }
    }

    // Verify ProbeGuard on idle ComputeAndGraphics (e.g. desktop browser) at 3% GPU load
    let mut guard = ProbeGuard::default();
    let idle_browser = vec![GpuProcessInfo {
        pid: 9024,
        kind: GpuProcessKind::ComputeAndGraphics,
        used_gpu_memory_bytes: Some(256 * 1024 * 1024),
        sm_util_pct: None,
        mem_util_pct: None,
        enc_util_pct: None,
        dec_util_pct: None,
    }];
    let pol = guard.evaluate(Some(3), &idle_browser, 100);
    eprintln!("PROBE_GUARD_IDLE_BROWSER_POLICY={pol:?}");

    // Drive DesktopEngine's AutoOptimize loop via CooperativeWorkloadHandle observations
    let mut engine = DesktopEngine::new(DesktopConfig {
        sla_ms: 0.5,
        initial_mode: OptimizerMode::AutoOptimize,
        initial_target_sms: TargetSmChoice::Auto,
        ..DesktopConfig::default()
    });
    engine.tick();
    let coop = engine.cooperative_handle();
    for _ in 0..8 {
        coop.report_window_metrics(vec![1.4, 1.6, 1.8], 20, 4.0, 8.0, 0.2)
            .expect("report compute-bound latency spike");
    }
    let after_spike = engine.snapshot();
    eprintln!(
        "AUTO_OPT_AFTER_SPIKE profile={:?} regime={:?} decisions_len={}",
        after_spike.active_profile.as_ref().map(|p| &p.label),
        after_spike.regime,
        after_spike.decisions.len()
    );
    assert!(after_spike.decisions.len() <= DECISION_LOG_CAP);
}
