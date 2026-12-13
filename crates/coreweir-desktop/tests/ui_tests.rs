#![forbid(unsafe_code)]

use std::collections::VecDeque;

use coreweir::backend::{DeviceCapabilities, GpuVendor, PartitionCapability, PartitionProfile};
use coreweir::error::CoreWeirError;
use coreweir::nvml::{GpuProcessKind, GpuSnapshot};
use coreweir::os_telemetry::{read_current_proc_rss_bytes, OsHostSnapshot};
use coreweir::roofline::WorkloadRegime;

use coreweir_desktop::diagnostics::SystemDiagnostics;
use coreweir_desktop::engine::{
    AbSavingsMetrics, ContinuityReport, DecisionEntry, DesktopSnapshot, GpuAvailability,
    ObservedGpuProcess, OptimizerMode, SavingsSummary, SmidProbeSnapshot, TargetSmChoice,
    TelemetrySample, DECISION_LOG_CAP,
};
use coreweir_desktop::font::{
    CachedGlyph, FontBank, FontRole, GlyphCache, GlyphCacheKey, TextRasterizer,
    MAX_GLYPH_CACHE_ENTRIES,
};
use coreweir_desktop::misuse::{
    MisuseAlert, MisuseKind, MisuseSeverity, PowerTailorMode, ProbePolicy,
};
use coreweir_desktop::renderer::SoftwareRenderer;
use coreweir_desktop::ring::RingBuffer;
use coreweir_desktop::theme::{rgb, BG_CANVAS, TEXT_PRIMARY, WidgetState};
use coreweir_desktop::ui_kit::{AppView, ControlId, UiState};

fn sample_available_snapshot() -> DesktopSnapshot {
    let caps = DeviceCapabilities {
        device_index: 0,
        name: "NVIDIA GeForce RTX 5080 Laptop GPU".to_string(),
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
    let prof1 = PartitionProfile {
        index: 1,
        label: "green_16u_44b".to_string(),
        compute_units_per_class: vec![16, 44],
        urgent_units: 16,
        background_units: 44,
        is_partitioned: true,
        capability: PartitionCapability::HardwareGreenContext,
        urgent_stream: 101,
        background_stream: 102,
    };

    let mut history = RingBuffer::new();
    for i in 0..240_u32 {
        history.push(TelemetrySample {
            timestamp_s: f64::from(i) * 0.25,
            gpu_util_pct: Some(25 + (i * 7) % 55),
            mem_util_pct: Some(12 + (i * 3) % 35),
            power_w: Some(82.0 + f64::from(i % 20)),
            power_limit_w: Some(135.0),
            temp_c: Some(61 + (i % 7)),
            sm_clock_mhz: Some(1920),
            urgent_sms: Some(16),
            background_sms: Some(44),
            soh_score: Some(96.0),
            host_cpu_util_pct: Some(18.5),
            proc_rss_bytes: Some(22 * 1024 * 1024),
        });
    }

    let mut decisions = VecDeque::with_capacity(DECISION_LOG_CAP);
    decisions.push_back(DecisionEntry {
        seq: 1,
        timestamp_s: 1.5,
        action: "switch".to_string(),
        profile_label: "green_16u_44b".to_string(),
        regime: Some(WorkloadRegime::ComputeBound),
        reason: "Compute-bound urgent latency slack optimized".to_string(),
        power_cap_w: Some(135.0),
    });
    decisions.push_back(DecisionEntry {
        seq: 2,
        timestamp_s: 4.0,
        action: "power_cap".to_string(),
        profile_label: "green_16u_44b".to_string(),
        regime: Some(WorkloadRegime::ComputeBound),
        reason: "Applied bounded NVML power cap: 135.0 W".to_string(),
        power_cap_w: Some(135.0),
    });

    let processes = vec![
        ObservedGpuProcess {
            pid: 4120,
            name: Some("python.exe".to_string()),
            kind: GpuProcessKind::Compute,
            used_gpu_memory_bytes: Some(4_200 * 1024 * 1024),
            sm_util_pct: Some(48),
            mem_util_pct: Some(22),
            enc_util_pct: None,
            dec_util_pct: None,
        },
        ObservedGpuProcess {
            pid: 1844,
            name: Some("dwm.exe".to_string()),
            kind: GpuProcessKind::Graphics,
            used_gpu_memory_bytes: None, // WDDM NVML_VALUE_NOT_AVAILABLE -> displays N/A
            sm_util_pct: None,
            mem_util_pct: None,
            enc_util_pct: None,
            dec_util_pct: None,
        },
    ];

    let alerts = vec![MisuseAlert {
        kind: MisuseKind::UnisolatedMultiProcessContention,
        severity: MisuseSeverity::Warning,
        title: "Unisolated multi-process GPU contention".to_string(),
        detail: "2 GPU processes active (PIDs: [4120, 1844])".to_string(),
        recommendation: "Route cooperative workloads via ExternalStream.".to_string(),
        pids: vec![4120, 1844],
    }];

    DesktopSnapshot {
        availability: GpuAvailability::Available(caps),
        diagnostics: SystemDiagnostics::from_probe_errors("windows", "x86_64", None, None),
        mode: OptimizerMode::AutoOptimize,
        target_sm_choice: TargetSmChoice::Auto,
        power_tailor_enabled: true,
        power_tailor_mode: PowerTailorMode::AutoCap,
        power_tailor_notice: Some(
            "Auto-Cap active: baseline limit restores on normal exit/window close; SIGKILL/crash skips Drop"
                .to_string(),
        ),
        recommended_power_cap_w: Some(135.0),
        applied_power_cap_w: Some(135.0),
        latest_gpu: Some(GpuSnapshot {
            timestamp_s: 60.0,
            power_w: Some(92.4),
            power_limit_w: Some(135.0),
            power_management_limit_w: Some(135.0),
            power_default_limit_w: Some(150.0),
            temp_c: Some(64),
            temp_slowdown_c: Some(87),
            sm_clock_mhz: Some(1965),
            gpu_util_pct: Some(48),
            mem_util_pct: Some(24),
            mem_used_bytes: Some(4_600 * 1024 * 1024),
            mem_free_bytes: Some(11_703 * 1024 * 1024),
            ..GpuSnapshot::default()
        }),
        latest_os: Some(OsHostSnapshot {
            timestamp_s: 60.0,
            cpu_util_pct: 18.2,
            logical_cpus: 16,
            ram_total_bytes: 32 * 1024 * 1024 * 1024,
            ram_avail_bytes: 18 * 1024 * 1024 * 1024,
            ram_used_pct: 43.7,
            proc_rss_bytes: 22 * 1024 * 1024,
            proc_cpu_pct: 0.4,
            nics: Vec::new(),
        }),
        proc_rss_bytes: Some(22 * 1024 * 1024),
        soh_score: Some(96.0),
        thermal_headroom_c: Some(23.0),
        active_profile: Some(prof1.clone()),
        available_profiles: vec![prof0, prof1],
        regime: Some(WorkloadRegime::ComputeBound),
        history,
        decisions,
        processes,
        alerts,
        probe_policy: ProbePolicy::PauseBusy,
        last_smid_probe: Some(SmidProbeSnapshot {
            timestamp_ms: 59_000,
            slice_enabled: true,
            urgent_sms_target: 16,
            total_sms: 60,
            urgent_smids: (0..16).collect(),
            bg_smids: (16..60).collect(),
            disjoint: true,
            paused_by_guard: false,
            note: "Disjoint SM slices verified".to_string(),
        }),
        last_continuity: Some(ContinuityReport {
            duration_ms: 400,
            urgent_ops: 240,
            bg_ops: 1200,
            urgent_p50_ms: 0.42,
            urgent_p99_ms: 0.89,
            bg_ops_per_s: 3000.0,
            switch_count: 3,
            active_profiles_used: vec!["unpartitioned".to_string(), "green_16u_44b".to_string()],
            output_crc_verified: true,
            urgent_max_abs_err: 1e-6,
            bg_max_abs_err: 2e-6,
            stalled: false,
            probe_paused_during_busy: true,
            spin_probes_during_busy: 0,
            partition_mechanism: "HardwareGreenContext".to_string(),
            savings: Some(AbSavingsMetrics {
                baseline_profile: "unpartitioned".to_string(),
                optimized_profile: "green_16u_44b".to_string(),
                baseline_urgent_p50_ms: 0.35,
                baseline_urgent_p99_ms: 14.20,
                optimized_urgent_p50_ms: 0.04,
                optimized_urgent_p99_ms: 0.19,
                p99_latency_saved_pct: 98.66,
                p99_speedup_x: Some(74.7),
                sla_ms: 0.25,
                baseline_sla_pct: 22.0,
                optimized_sla_pct: 99.2,
                baseline_bg_ops_per_s: 1650.0,
                optimized_bg_ops_per_s: 1480.0,
                bg_throughput_retained_pct: Some(89.7),
                baseline_power_w: Some(46.2),
                optimized_power_w: Some(45.1),
                baseline_energy_j: Some(18.5),
                optimized_energy_j: Some(18.0),
                baseline_eta_cw: Some(14.0),
                optimized_eta_cw: Some(86.0),
                eta_cw_gain_pct: Some(514.3),
                energy_per_op_saved_pct: Some(83.7),
                urgent_sms_isolated: 16,
                background_sms_isolated: 44,
                total_sms: 60,
                smid_disjoint_verified: true,
                cuda_vram_reclaimed_bytes: Some(184 * 1024 * 1024),
            }),
        }),
        savings: SavingsSummary {
            baseline_power_limit_w: Some(150.0),
            active_power_cap_delta_w: Some(15.0),
            active_power_cap_delta_pct: Some(10.0),
            advisory_power_cap_delta_w: None,
            cumulative_power_cap_saved_wh: 0.42,
            active_cap_seconds: 100.8,
            app_gpu_vram_bytes: Some(0),
            lazy_cuda_vram_reclaimed_bytes: Some(184 * 1024 * 1024),
            profiles_swept: 3,
            energy_discrepancy_pct: Some(2.4),
            triad_control_p99_ms: Some(0.68),
            last_ab: Some(AbSavingsMetrics {
                baseline_profile: "unpartitioned".to_string(),
                optimized_profile: "green_16u_44b".to_string(),
                baseline_urgent_p50_ms: 0.35,
                baseline_urgent_p99_ms: 14.20,
                optimized_urgent_p50_ms: 0.04,
                optimized_urgent_p99_ms: 0.19,
                p99_latency_saved_pct: 98.66,
                p99_speedup_x: Some(74.7),
                sla_ms: 0.25,
                baseline_sla_pct: 22.0,
                optimized_sla_pct: 99.2,
                baseline_bg_ops_per_s: 1650.0,
                optimized_bg_ops_per_s: 1480.0,
                bg_throughput_retained_pct: Some(89.7),
                baseline_power_w: Some(46.2),
                optimized_power_w: Some(45.1),
                baseline_energy_j: Some(18.5),
                optimized_energy_j: Some(18.0),
                baseline_eta_cw: Some(14.0),
                optimized_eta_cw: Some(86.0),
                eta_cw_gain_pct: Some(514.3),
                energy_per_op_saved_pct: Some(83.7),
                urgent_sms_isolated: 16,
                background_sms_isolated: 44,
                total_sms: 60,
                smid_disjoint_verified: true,
                cuda_vram_reclaimed_bytes: Some(184 * 1024 * 1024),
            }),
        },
        background_running: true,
        tick_count: 240,
        last_error: None,
    }
}

fn sample_unavailable_snapshot() -> DesktopSnapshot {
    let nvml_err = CoreWeirError::Nvml("nvml.dll not found in System32".to_string());
    let cuda_err = CoreWeirError::Cuda {
        code: -5,
        message: "nvcuda.dll could not be loaded".to_string(),
    };
    let diag = SystemDiagnostics::from_probe_errors("macos", "aarch64", Some(&nvml_err), Some(&cuda_err));
    DesktopSnapshot {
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
        proc_rss_bytes: None,
        soh_score: None,
        thermal_headroom_c: None,
        active_profile: None,
        available_profiles: Vec::new(),
        regime: None,
        history: RingBuffer::new(),
        decisions: VecDeque::new(),
        processes: Vec::new(),
        alerts: Vec::new(),
        probe_policy: ProbePolicy::AllowMinimal,
        last_smid_probe: None,
        last_continuity: None,
        savings: SavingsSummary::default(),
        background_running: false,
        tick_count: 1,
        last_error: None,
    }
}

#[test]
fn render_all_views_and_dimensions_pass_structural_and_png_checks() {
    let mut renderer = SoftwareRenderer::new();
    let avail = sample_available_snapshot();
    let unavail = sample_unavailable_snapshot();

    let mut ui = UiState::new();
    let out_path = std::env::temp_dir().join("coreweir_desktop_m3_test.png");

    for (w, h) in [(1280_u32, 800_u32), (960_u32, 640_u32)] {
        for view in [AppView::Live, AppView::Processes, AppView::Diagnostics] {
            ui.view = view;
            let frame = renderer
                .render(&avail, &ui, w, h)
                .expect("available view renders");
            assert_eq!(frame.width(), w);
            assert_eq!(frame.height(), h);
            assert_eq!(frame.pixels().len(), (w as usize) * (h as usize) * 4);

            frame.ui_tree().assert_no_overlaps().expect("no overlaps");
            frame
                .ui_tree()
                .assert_within_bounds(w, h)
                .expect("within bounds");
            frame
                .ui_tree()
                .assert_one_to_three_toolbar()
                .expect("1-to-3 toolbar rule");
            frame
                .ui_tree()
                .assert_no_anti_slop_violations()
                .expect("no anti-slop violations");

            if w == 1280 && view == AppView::Live {
                frame.save_png(&out_path).expect("save png");
                let png_bytes = std::fs::read(&out_path).expect("read png");
                assert!(png_bytes.starts_with(b"\x89PNG\r\n\x1a\n"));
                let _ = std::fs::remove_file(&out_path);
            }
        }

        // Unsupported view when GPU unavailable
        ui.view = AppView::Live;
        let frame = renderer
            .render(&unavail, &ui, w, h)
            .expect("unsupported view renders");
        frame.ui_tree().assert_no_overlaps().expect("no overlaps");
        frame
            .ui_tree()
            .assert_within_bounds(w, h)
            .expect("within bounds");
        frame
            .ui_tree()
            .assert_one_to_three_toolbar()
            .expect("1-to-3 toolbar rule");
        frame
            .ui_tree()
            .assert_no_anti_slop_violations()
            .expect("no anti-slop violations");
    }

    assert!(renderer.glyph_cache_len() <= MAX_GLYPH_CACHE_ENTRIES);
}

#[test]
fn missing_optional_nvml_fields_render_cleanly_without_panics() {
    let mut snap = sample_available_snapshot();
    snap.latest_gpu = Some(GpuSnapshot::default());
    snap.proc_rss_bytes = None;
    snap.soh_score = None;
    snap.thermal_headroom_c = None;

    let mut renderer = SoftwareRenderer::with_bitmap_fallback();
    let ui = UiState::new();
    let frame = renderer
        .render(&snap, &ui, 1280, 800)
        .expect("renders with None optional NVML fields");
    frame.ui_tree().assert_no_overlaps().expect("no overlaps");
    frame
        .ui_tree()
        .assert_within_bounds(1280, 800)
        .expect("within bounds");
}

#[test]
fn text_rasterizer_ab_glyph_and_bitmap8x14_produce_non_empty_pixels_and_bounded_cache() {
    // 1. Bitmap8x14 always produces non-empty ink pixels inside glyph bounds.
    let mut pixmap_bmp = tiny_skia::Pixmap::new(260, 40).expect("pixmap");
    pixmap_bmp.fill(tiny_skia::Color::from_rgba8(
        BG_CANVAS.red(),
        BG_CANVAS.green(),
        BG_CANVAS.blue(),
        255,
    ));
    let mut cache = GlyphCache::new();
    let bmp = TextRasterizer::Bitmap8x14;
    let adv = bmp.draw_text(
        &mut pixmap_bmp,
        8.0,
        8.0,
        14.0,
        "CoreWeir 48% 1965 MHz",
        TEXT_PRIMARY,
        &mut cache,
        FontRole::Mono,
    );
    assert!(adv > 50.0);
    let bg_r = BG_CANVAS.red();
    let bg_g = BG_CANVAS.green();
    let bg_b = BG_CANVAS.blue();
    let bmp_lit = pixmap_bmp
        .data()
        .chunks_exact(4)
        .filter(|px| px[0] != bg_r || px[1] != bg_g || px[2] != bg_b)
        .count();
    assert!(bmp_lit > 40, "Bitmap8x14 produced too few lit pixels: {bmp_lit}");

    // 2. AbGlyph system font (if present on host) also produces non-empty ink pixels.
    let bank = FontBank::probe_system();
    if bank.ui.is_ab_glyph() {
        let mut pixmap_sfnt = tiny_skia::Pixmap::new(260, 40).expect("pixmap");
        pixmap_sfnt.fill(tiny_skia::Color::from_rgba8(bg_r, bg_g, bg_b, 255));
        let adv2 = bank.ui.draw_text(
            &mut pixmap_sfnt,
            8.0,
            8.0,
            14.0,
            "CoreWeir SM Allocation",
            rgb(0xE6, 0xED, 0xF3),
            &mut cache,
            FontRole::Ui,
        );
        assert!(adv2 > 40.0);
        let sfnt_lit = pixmap_sfnt
            .data()
            .chunks_exact(4)
            .filter(|px| px[0] != bg_r || px[1] != bg_g || px[2] != bg_b)
            .count();
        assert!(sfnt_lit > 40, "AbGlyph produced too few lit pixels: {sfnt_lit}");
    }

    // Invalid font bytes must return None without panicking.
    assert!(TextRasterizer::from_font_bytes(b"invalid font bytes".to_vec()).is_none());

    // 3. GlyphCache stays hard-capped at 512 entries.
    for i in 0..800_u32 {
        let key = GlyphCacheKey {
            role: FontRole::Mono,
            ch: char::from_u32(0x20 + (i % 95)).unwrap_or('A'),
            size_tenths: 100 + (i / 95) as u16 * 10,
        };
        let _ = cache.get_or_insert(key, || CachedGlyph {
            width: 4,
            height: 4,
            xmin: 0,
            ymin: 0,
            raw_advance: 6.0,
            alpha: vec![255; 16],
        });
        assert!(cache.len() <= MAX_GLYPH_CACHE_ENTRIES);
    }
    assert_eq!(cache.len(), MAX_GLYPH_CACHE_ENTRIES);
}

#[test]
fn all_eight_widget_states_render_distinct_pixel_diffs() {
    let mut renderer = SoftwareRenderer::with_bitmap_fallback();
    let mut snap = sample_available_snapshot();
    // Ensure RunIntegrityCheck is always enabled by default.
    snap.probe_policy = ProbePolicy::AllowMinimal;

    let mut buffers: Vec<(WidgetState, Vec<u8>)> = Vec::with_capacity(8);

    for state in WidgetState::ALL {
        let mut ui = UiState::new();
        ui.view = AppView::Live;
        match state {
            WidgetState::Default => {}
            WidgetState::Hover => ui.hovered = Some(ControlId::RunIntegrityCheck),
            WidgetState::FocusVisible => ui.focused = Some(ControlId::RunIntegrityCheck),
            WidgetState::Active => ui.pressed = Some(ControlId::RunIntegrityCheck),
            WidgetState::Disabled
            | WidgetState::Loading
            | WidgetState::Error
            | WidgetState::Success => {
                ui.set_override(ControlId::RunIntegrityCheck, Some(state));
            }
        }
        let frame = renderer
            .render(&snap, &ui, 960, 640)
            .expect("render 8-state frame");
        assert_eq!(
            frame
                .ui_tree()
                .node(ControlId::RunIntegrityCheck)
                .expect("RunIntegrityCheck node")
                .state,
            state
        );
        buffers.push((state, frame.pixels().to_vec()));
    }

    for i in 0..buffers.len() {
        for j in (i + 1)..buffers.len() {
            let (st_a, ref buf_a) = buffers[i];
            let (st_b, ref buf_b) = buffers[j];
            let diff_bytes = buf_a.iter().zip(buf_b.iter()).filter(|(a, b)| a != b).count();
            assert!(
                diff_bytes > 0,
                "WidgetState::{st_a:?} and WidgetState::{st_b:?} produced identical pixels"
            );
        }
    }
}

#[test]
fn tab_focus_cycles_every_interactive_control_and_hit_test_matches_rects() {
    let mut renderer = SoftwareRenderer::with_bitmap_fallback();
    let mut snap = sample_available_snapshot();
    snap.probe_policy = ProbePolicy::AllowMinimal;

    let mut ui = UiState::new();
    let frame = renderer.render(&snap, &ui, 1280, 800).expect("render");
    let order = frame.ui_tree().focus_order.clone();
    assert!(
        order.len() >= 8,
        "expected >= 8 focusable controls in Live view, got {}",
        order.len()
    );

    // Every interactive node must hit-test at its center.
    for node in &frame.ui_tree().nodes {
        if node.interactive && node.state != WidgetState::Disabled {
            let cx = node.rect.x + node.rect.w * 0.5;
            let cy = node.rect.y + node.rect.h * 0.5;
            assert_eq!(frame.ui_tree().hit_test(cx, cy), node.id);
        }
    }

    // Tab forward through every control and wrap back to the first.
    let mut visited = Vec::with_capacity(order.len());
    for _ in 0..order.len() {
        ui.focus_next(&order);
        visited.push(ui.focused.expect("focused control"));
    }
    assert_eq!(visited, order);

    ui.focus_next(&order);
    assert_eq!(ui.focused, Some(order[0]));

    // Shift+Tab backward wraps to the last control.
    ui.focus_prev(&order);
    assert_eq!(ui.focused, Some(order[order.len() - 1]));
}

#[test]
fn zero_text_clipping_across_views_resolutions_and_both_rasterizers() {
    let mut avail_auto = sample_available_snapshot();
    avail_auto.mode = OptimizerMode::AutoOptimize;
    avail_auto.power_tailor_mode = PowerTailorMode::AutoCap;
    avail_auto.target_sm_choice = TargetSmChoice::Auto;
    avail_auto.proc_rss_bytes = Some(49_700 * 1024);
    avail_auto.diagnostics = SystemDiagnostics {
        os: "windows".to_string(),
        arch: "x86_64".to_string(),
        compiled_features: vec!["cli".into(), "gui".into(), "driver".into(), "nvml".into()],
        nvml_available: true,
        cuda_driver_available: true,
        green_ctx_supported: true,
        os_telemetry_available: true,
        driver_version: Some("610.47".to_string()),
        nvml_version: Some("13.610.47".to_string()),
        compute_mode: Some("Default".to_string()),
        probed_paths: vec![
            r"C:\Windows\System32\nvml.dll".to_string(),
            r"C:\Program Files\NVIDIA Corporation\NVSMI\nvml.dll".to_string(),
            r"C:\Windows\System32\nvcuda.dll".to_string(),
        ],
        diagnostics: vec![
            "Green Context partition probe succeeded (60 SMs, min_part=8, align=8); fallback test string for wrapping audit across 960x640 viewports.".to_string(),
        ],
        remediation_steps: vec![
            "Run with administrator privileges or enable NVML power limit permissions for Auto-Cap mode.".to_string(),
        ],
        summary: "NVIDIA GeForce RTX 5080 Laptop GPU ready: Hardware Green Context + NVML active on Windows 11 x86_64.".to_string(),
    };

    let mut avail_paused = avail_auto.clone();
    avail_paused.mode = OptimizerMode::Paused;
    avail_paused.power_tailor_mode = PowerTailorMode::Advisory;
    avail_paused.target_sm_choice = TargetSmChoice::Unpartitioned;
    avail_paused.savings.active_power_cap_delta_w = None;
    avail_paused.savings.active_power_cap_delta_pct = None;
    avail_paused.savings.advisory_power_cap_delta_w = Some(12.5);
    if let Some(ref mut ab) = avail_paused.savings.last_ab {
        ab.baseline_urgent_p99_ms = 1.20;
        ab.optimized_urgent_p99_ms = 1.56;
        ab.p99_latency_saved_pct = -30.0;
        ab.energy_per_op_saved_pct = Some(-18.0);
    }

    let mut avail_unmeasured = avail_auto.clone();
    avail_unmeasured.last_continuity = None;
    avail_unmeasured.savings = SavingsSummary {
        app_gpu_vram_bytes: Some(0),
        ..SavingsSummary::default()
    };
    avail_unmeasured.power_tailor_mode = PowerTailorMode::Off;

    let unavail = sample_unavailable_snapshot();

    let renderers: [(&str, SoftwareRenderer); 2] = [
        ("AbGlyph/System", SoftwareRenderer::new()),
        ("Bitmap8x14", SoftwareRenderer::with_bitmap_fallback()),
    ];

    let viewports = [(960_u32, 640_u32), (1280_u32, 800_u32), (1920_u32, 1200_u32)];

    for (rast_name, mut renderer) in renderers {
        for &(w, h) in &viewports {
            for (snap_tag, snap) in [
                ("avail_auto", &avail_auto),
                ("avail_paused_regressed", &avail_paused),
                ("avail_unmeasured", &avail_unmeasured),
                ("unavailable", &unavail),
            ] {
                for view in [AppView::Live, AppView::Processes, AppView::Diagnostics] {
                    let mut ui = UiState::new();
                    ui.view = view;
                    let frame = renderer
                        .render(snap, &ui, w, h)
                        .expect("render for text audit");

                    frame
                        .ui_tree()
                        .assert_no_overlaps()
                        .unwrap_or_else(|e| panic!("{rast_name} {w}x{h} {snap_tag} {view:?}: {e}"));
                    frame
                        .ui_tree()
                        .assert_within_bounds(w, h)
                        .unwrap_or_else(|e| panic!("{rast_name} {w}x{h} {snap_tag} {view:?}: {e}"));

                    let clipped: Vec<_> = frame
                        .text_audits()
                        .iter()
                        .filter(|a| a.clipped)
                        .collect();
                    assert!(
                        clipped.is_empty(),
                        "{rast_name} {w}x{h} {snap_tag} {view:?} had clipped text(s): {clipped:#?}"
                    );
                }
            }
        }
    }
}

#[test]
fn sustained_software_renderer_stress_bounds_rss_across_resizes() {
    let mut renderer = SoftwareRenderer::new();
    let snap = sample_available_snapshot();
    let mut ui = UiState::new();

    let sizes = [(960_u32, 640_u32), (1280_u32, 800_u32), (1920_u32, 1200_u32)];
    let views = [AppView::Live, AppView::Processes, AppView::Diagnostics];

    let mut rss_warmup: Option<u64> = None;
    for iter in 0..360_usize {
        let (w, h) = sizes[iter % sizes.len()];
        ui.view = views[iter % views.len()];
        let frame = renderer.render(&snap, &ui, w, h).expect("stress render");
        assert_eq!(frame.width(), w);
        assert_eq!(frame.height(), h);
        // Sample at iter 59 (1920x1200) so warmup and steady-state (iter 359, 1920x1200) match Pixmap size.
        if iter == 59 {
            rss_warmup = read_current_proc_rss_bytes().ok();
        }
    }

    assert!(renderer.glyph_cache_len() <= MAX_GLYPH_CACHE_ENTRIES);
    if let (Some(init), Ok(steady)) = (rss_warmup, read_current_proc_rss_bytes()) {
        let delta_mib = ((steady as f64) - (init as f64)) / (1024.0 * 1024.0);
        assert!(
            delta_mib < 2.0,
            "SoftwareRenderer stress RSS delta exceeded 2.0 MiB: {delta_mib:.3} MiB (init={init}, steady={steady})"
        );
    }
}
