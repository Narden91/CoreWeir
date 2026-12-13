//! CLI and native desktop GUI entrypoint for `coreweir-desktop`.

#![forbid(unsafe_code)]

use std::collections::VecDeque;
use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, ValueEnum};
use serde::Serialize;

use coreweir::os_telemetry::read_current_proc_rss_bytes;

use coreweir_desktop::diagnostics::SystemDiagnostics;
use coreweir_desktop::engine::{
    ContinuityReport, DesktopConfig, DesktopEngine, DesktopSnapshot, GpuAvailability,
    OptimizerMode, SavingsSummary, TargetSmChoice, DECISION_LOG_CAP, PROCESS_TABLE_CAP,
    TELEMETRY_HISTORY_CAP,
};
use coreweir_desktop::misuse::{PowerTailorMode, ProbePolicy};
use coreweir_desktop::renderer::SoftwareRenderer;
use coreweir_desktop::ring::RingBuffer;
use coreweir_desktop::ui_kit::{AppView, UiState};

#[cfg(feature = "gui")]
use coreweir_desktop::app::{run_desktop_app, AppLaunchConfig, DesktopAppError};

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum RenderViewArg {
    Live,
    Processes,
    Diagnostics,
    Unsupported,
}

#[derive(Debug, Parser)]
#[command(
    name = "coreweir_desktop",
    version,
    about = "CoreWeir Desktop GPU & SM Optimizer (low-RSS CPU-rendered GUI & diagnostics CLI)"
)]
struct Cli {
    /// Target GPU ordinal (default: 0).
    #[arg(long, default_value_t = 0)]
    device_index: u32,

    /// Run headless telemetry & optimization ticks without opening a window.
    #[arg(long)]
    headless_check: bool,

    /// Number of ticks to execute during `--headless-check`.
    #[arg(long, default_value_t = 300)]
    ticks: u64,

    /// Render a single desktop frame off-screen to a PNG file and exit.
    #[arg(long, value_name = "PATH")]
    render_png: Option<PathBuf>,

    /// View to render when `--render-png` is specified.
    #[arg(long, value_enum, default_value_t = RenderViewArg::Live)]
    view: RenderViewArg,

    /// Framebuffer width in pixels for `--render-png`.
    #[arg(long, default_value_t = 1280)]
    width: u32,

    /// Framebuffer height in pixels for `--render-png`.
    #[arg(long, default_value_t = 800)]
    height: u32,

    /// Run a paired A/B SM savings benchmark before rendering `--render-png`.
    #[arg(long)]
    measure_savings: bool,

    /// Run the live dual-stream CUDA continuity and output-CRC integrity benchmark.
    #[arg(long)]
    bench_continuity: bool,

    /// Benchmark duration in milliseconds for `--bench-continuity`.
    #[arg(long, default_value_t = 1200)]
    duration_ms: u64,

    /// Launch the live desktop window for `<N>` milliseconds, render frames, and exit.
    #[arg(long, value_name = "MS")]
    smoke_window_ms: Option<u64>,

    /// Run an active non-blocking GPU continuity workload during `--smoke-window-ms`.
    #[arg(long)]
    with_active_workload: bool,

    /// Optional loopback port (`127.0.0.1:<PORT>`) for external cooperative workloads (`GET /api/policy`, `POST /api/observe`, `POST /api/admit`).
    #[arg(long, value_name = "PORT")]
    control_port: Option<u16>,

    /// Emit machine-readable JSON output.
    #[arg(long)]
    json: bool,
}

#[derive(Debug, Serialize)]
struct HeadlessCheckReport {
    ticks: u64,
    gpu_available: bool,
    gpu_name: Option<String>,
    total_sms: Option<u32>,
    history_len: usize,
    history_cap: usize,
    decisions_len: usize,
    decisions_cap: usize,
    processes_len: usize,
    processes_cap: usize,
    rss_initial_mib: Option<f64>,
    rss_steady_mib: Option<f64>,
    rss_delta_mib: Option<f64>,
    savings: SavingsSummary,
    diagnostics: SystemDiagnostics,
}

#[derive(Debug, Serialize)]
struct RenderPngReport {
    path: String,
    view: String,
    width: u32,
    height: u32,
    gpu_available: bool,
    nodes_count: usize,
}

#[derive(Debug, Serialize)]
struct BenchContinuitySuccess {
    gpu_available: bool,
    supports_green_ctx: bool,
    #[serde(flatten)]
    report: ContinuityReport,
}

#[derive(Debug, Serialize)]
struct BenchContinuityUnavailable {
    gpu_available: bool,
    supports_green_ctx: bool,
    error: String,
    diagnostics: SystemDiagnostics,
}

#[cfg(feature = "gui")]
#[derive(Debug, Serialize)]
struct HeadlessSkipReport {
    window_created: bool,
    headless_skipped: bool,
    error: String,
}

fn main() -> ExitCode {
    let cli = Cli::parse();

    if cli.headless_check {
        return run_headless_check(&cli);
    }

    if let Some(ref png_path) = cli.render_png {
        return run_render_png(&cli, png_path);
    }

    if cli.bench_continuity {
        return run_bench_continuity(&cli);
    }

    run_gui_or_smoke(&cli)
}

fn run_headless_check(cli: &Cli) -> ExitCode {
    let cfg = DesktopConfig {
        device_index: cli.device_index,
        ..DesktopConfig::default()
    };
    let mut engine = DesktopEngine::new(cfg);

    let ticks = cli.ticks.max(1);
    let sample_init_at = ticks.min(10);
    let mut rss_initial_bytes: Option<u64> = None;

    for i in 1..=ticks {
        engine.tick();
        if i == sample_init_at {
            rss_initial_bytes = read_current_proc_rss_bytes().ok();
        }
    }
    let rss_steady_bytes = read_current_proc_rss_bytes().ok();
    let snap = engine.snapshot();

    let (gpu_available, gpu_name, total_sms) = match &snap.availability {
        GpuAvailability::Available(caps) => {
            (true, Some(caps.name.clone()), Some(caps.total_compute_units))
        }
        GpuAvailability::Unavailable(_) => (false, None, None),
    };

    let rss_initial_mib = rss_initial_bytes.map(bytes_to_mib);
    let rss_steady_mib = rss_steady_bytes.map(bytes_to_mib);
    let rss_delta_mib = match (rss_initial_bytes, rss_steady_bytes) {
        (Some(init), Some(steady)) => Some(((steady as f64) - (init as f64)) / (1024.0 * 1024.0)),
        _ => None,
    };

    let report = HeadlessCheckReport {
        ticks,
        gpu_available,
        gpu_name,
        total_sms,
        history_len: snap.history.len(),
        history_cap: TELEMETRY_HISTORY_CAP,
        decisions_len: snap.decisions.len(),
        decisions_cap: DECISION_LOG_CAP,
        processes_len: snap.processes.len(),
        processes_cap: PROCESS_TABLE_CAP,
        rss_initial_mib,
        rss_steady_mib,
        rss_delta_mib,
        savings: snap.savings.clone(),
        diagnostics: snap.diagnostics.clone(),
    };

    if cli.json {
        match serde_json::to_string_pretty(&report) {
            Ok(s) => println!("{s}"),
            Err(err) => {
                eprintln!("Failed to serialize headless report: {err}");
                return ExitCode::FAILURE;
            }
        }
    } else {
        println!(
            "CoreWeir Desktop headless check: ticks={}, gpu_available={}, history={}/{}, decisions={}/{}",
            report.ticks,
            report.gpu_available,
            report.history_len,
            report.history_cap,
            report.decisions_len,
            report.decisions_cap
        );
        if let (Some(name), Some(sms)) = (&report.gpu_name, report.total_sms) {
            println!("GPU: {name} ({sms} SMs)");
        } else {
            println!("Diagnostics: {}", report.diagnostics.summary);
        }
        if let (Some(init), Some(steady), Some(delta)) =
            (report.rss_initial_mib, report.rss_steady_mib, report.rss_delta_mib)
        {
            println!(
                "RSS: initial={init:.2} MiB, steady={steady:.2} MiB, delta={delta:+.3} MiB"
            );
        }
    }

    drop(engine);
    ExitCode::SUCCESS
}

fn run_render_png(cli: &Cli, png_path: &PathBuf) -> ExitCode {
    if cli.width == 0 || cli.height == 0 {
        eprintln!("--width and --height must be non-zero");
        return ExitCode::FAILURE;
    }

    let mut ui = UiState::new();
    let snap = if cli.view == RenderViewArg::Unsupported {
        build_unsupported_snapshot()
    } else {
        ui.view = match cli.view {
            RenderViewArg::Live => AppView::Live,
            RenderViewArg::Processes => AppView::Processes,
            RenderViewArg::Diagnostics => AppView::Diagnostics,
            RenderViewArg::Unsupported => AppView::Live,
        };
        let cfg = DesktopConfig {
            device_index: cli.device_index,
            ..DesktopConfig::default()
        };
        let mut engine = DesktopEngine::new(cfg);
        engine.tick();
        engine.tick();
        if cli.measure_savings {
            let _ = engine.run_continuity_integrity_check(cli.duration_ms);
            engine.tick();
        }
        engine.snapshot()
    };

    let mut renderer = SoftwareRenderer::new();
    let frame = match renderer.render(&snap, &ui, cli.width, cli.height) {
        Ok(f) => f,
        Err(err) => {
            eprintln!("Render failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    if let Err(err) = frame.save_png(png_path) {
        eprintln!("Failed to save PNG {}: {err}", png_path.display());
        return ExitCode::FAILURE;
    }

    let report = RenderPngReport {
        path: png_path.display().to_string(),
        view: format!("{:?}", cli.view).to_ascii_lowercase(),
        width: frame.width(),
        height: frame.height(),
        gpu_available: matches!(snap.availability, GpuAvailability::Available(_)),
        nodes_count: frame.ui_tree().nodes.len(),
    };

    if cli.json {
        match serde_json::to_string_pretty(&report) {
            Ok(s) => println!("{s}"),
            Err(err) => {
                eprintln!("Failed to serialize PNG report: {err}");
                return ExitCode::FAILURE;
            }
        }
    } else {
        println!(
            "Rendered {} ({}x{}, view={}, gpu_available={})",
            report.path, report.width, report.height, report.view, report.gpu_available
        );
    }

    ExitCode::SUCCESS
}

fn run_bench_continuity(cli: &Cli) -> ExitCode {
    let cfg = DesktopConfig {
        device_index: cli.device_index,
        ..DesktopConfig::default()
    };
    let mut engine = DesktopEngine::new(cfg);
    engine.tick();
    let snap = engine.snapshot();
    let supports_green_ctx = snap.diagnostics.green_ctx_supported;

    match engine.run_continuity_integrity_check(cli.duration_ms) {
        Ok(report) => {
            if cli.json {
                let out = BenchContinuitySuccess {
                    gpu_available: true,
                    supports_green_ctx,
                    report,
                };
                match serde_json::to_string_pretty(&out) {
                    Ok(s) => println!("{s}"),
                    Err(err) => {
                        eprintln!("Serialization failed: {err}");
                        return ExitCode::FAILURE;
                    }
                }
            } else {
                println!(
                    "Continuity check ok ({}): urgent_ops={}, bg_ops={}, p50={:.3}ms, p99={:.3}ms, switches={}, crc_ok={}, stalled={}",
                    report.partition_mechanism,
                    report.urgent_ops,
                    report.bg_ops,
                    report.urgent_p50_ms,
                    report.urgent_p99_ms,
                    report.switch_count,
                    report.output_crc_verified,
                    report.stalled
                );
                if let Some(ref ab) = report.savings {
                    println!(
                        "A/B Savings ({} vs {}): p99 {:.3} -> {:.3} ms ({:+.1}%), SLA {:.1}% -> {:.1}%, bg retained={:.1}%, smid_disjoint={}",
                        ab.baseline_profile,
                        ab.optimized_profile,
                        ab.baseline_urgent_p99_ms,
                        ab.optimized_urgent_p99_ms,
                        -ab.p99_latency_saved_pct,
                        ab.baseline_sla_pct,
                        ab.optimized_sla_pct,
                        ab.bg_throughput_retained_pct.unwrap_or(0.0),
                        ab.smid_disjoint_verified
                    );
                }
            }
            ExitCode::SUCCESS
        }
        Err(err) => {
            let err_str = err.to_string();
            if cli.json {
                let out = BenchContinuityUnavailable {
                    gpu_available: matches!(snap.availability, GpuAvailability::Available(_)),
                    supports_green_ctx,
                    error: err_str,
                    diagnostics: snap.diagnostics,
                };
                if let Ok(s) = serde_json::to_string_pretty(&out) {
                    println!("{s}");
                }
            } else {
                eprintln!("Continuity benchmark unavailable: {err_str}");
                eprintln!("Diagnostics: {}", snap.diagnostics.summary);
            }
            ExitCode::from(2)
        }
    }
}

#[cfg(feature = "gui")]
fn run_gui_or_smoke(cli: &Cli) -> ExitCode {
    let launch_cfg = AppLaunchConfig {
        desktop: DesktopConfig {
            device_index: cli.device_index,
            ..DesktopConfig::default()
        },
        smoke_window_ms: cli.smoke_window_ms,
        with_active_workload: cli.with_active_workload,
        render_png_on_exit: None,
        control_port: cli.control_port,
        json: cli.json,
    };

    match run_desktop_app(launch_cfg) {
        Ok(Some(report)) => {
            if cli.json {
                match serde_json::to_string_pretty(&report) {
                    Ok(s) => println!("{s}"),
                    Err(err) => {
                        eprintln!("Failed to serialize smoke report: {err}");
                        return ExitCode::FAILURE;
                    }
                }
            } else {
                println!(
                    "Smoke window ok: frames={}, size={}x{}, render_p50={:.2}ms, render_max={:.2}ms, rss_steady={:?} MiB",
                    report.frames_rendered,
                    report.window_size[0],
                    report.window_size[1],
                    report.render_p50_ms,
                    report.render_max_ms,
                    report.rss_steady_mib
                );
            }
            ExitCode::SUCCESS
        }
        Ok(None) => ExitCode::SUCCESS,
        Err(DesktopAppError::HeadlessDisplayUnavailable(msg)) => {
            if cli.json {
                let skip = HeadlessSkipReport {
                    window_created: false,
                    headless_skipped: true,
                    error: msg,
                };
                if let Ok(s) = serde_json::to_string_pretty(&skip) {
                    println!("{s}");
                }
            } else {
                eprintln!("GUI unavailable in headless environment: {msg}");
            }
            ExitCode::from(3)
        }
        Err(err) => {
            eprintln!("{err}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(not(feature = "gui"))]
fn run_gui_or_smoke(cli: &Cli) -> ExitCode {
    let _ = cli.smoke_window_ms;
    let _ = cli.with_active_workload;
    let _ = cli.control_port;
    eprintln!(
        "GUI mode is disabled because `coreweir-desktop` was compiled without the `gui` feature. \
         Rebuild with default features or `--features gui`, or pass `--headless-check` / `--render-png` / `--bench-continuity`."
    );
    ExitCode::FAILURE
}

fn build_unsupported_snapshot() -> DesktopSnapshot {
    let diag = SystemDiagnostics::from_probe_errors(
        std::env::consts::OS,
        std::env::consts::ARCH,
        Some(&coreweir::error::CoreWeirError::Nvml(
            "NVML library not available (explicit unsupported view preview)".to_string(),
        )),
        Some(&coreweir::error::CoreWeirError::Cuda {
            code: -5,
            message: "CUDA Driver not available (explicit unsupported view preview)".to_string(),
        }),
    );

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
        proc_rss_bytes: read_current_proc_rss_bytes().ok(),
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
        tick_count: 0,
        last_error: None,
    }
}

#[inline]
fn bytes_to_mib(bytes: u64) -> f64 {
    (bytes as f64) / (1024.0 * 1024.0)
}
