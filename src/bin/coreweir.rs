//! Unified CLI for CoreWeir (`doctor`, `inspect`, `xray`, `bench`, `monitor`).

use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;

use clap::{Args, Parser, Subcommand};
use serde::Serialize;

use coreweir::backend::{GpuVendor, PartitionCapability};
use coreweir::telemetry::{discover_telemetry, TelemetryProvider};

const DEFAULT_SEED: u64 = 20_261_204;

#[derive(Debug, Parser)]
#[command(
    name = "coreweir",
    version,
    about = "Hardware SM-slicing runtime and adaptive roofline controller maximizing eta_CW",
    long_about = "Hardware SM-slicing runtime and adaptive roofline controller maximizing eta_CW\n(SLA-compliant urgent completions per Joule).\n\nDefault builds run live CUDA Driver/NVML inspection, Silicon X-Ray, hardware\nbenchmarks (`coreweir bench`), and monitoring with zero nvcc or Python.",
    after_help = "Examples:\n  coreweir doctor\n  coreweir inspect\n  coreweir monitor\n  coreweir xray --svg card.svg --json gpu.json\n  coreweir bench --rounds 2 --window-s 0.8\n  cargo run -p coreweir-cluster -- plan --burst"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Report build features, detected telemetry backend, and CUDA Green Context capabilities.
    #[command(
        long_about = "Inspect compiled Cargo feature flags, detected telemetry backend, CUDA driver\nand cuBLAS availability, and hardware Green Context SM-partitioning support.",
        after_help = "Examples:\n  coreweir doctor\n  coreweir doctor --json"
    )]
    Doctor {
        /// Output machine-readable JSON.
        #[arg(long)]
        json: bool,
    },
    /// Inspect discovered live GPUs and hardware telemetry snapshots.
    #[command(
        long_about = "Query live GPU capabilities, temperature, power, clocks, utilization, and\nState-of-Health (SoH) from physical hardware telemetry.",
        after_help = "Examples:\n  coreweir inspect\n  coreweir inspect --json"
    )]
    Inspect {
        /// Output machine-readable JSON.
        #[arg(long)]
        json: bool,
    },
    /// Run a ~20s zero-nvcc Silicon X-Ray audit and emit an anonymized SVG card + JSON.
    #[command(
        long_about = "Run a non-destructive ~20-second zero-nvcc Silicon X-Ray audit across FMA and\noptional FP16 GEMM regimes, verifying SM-mask disjointness and writing an\nanonymized SVG card and JSON report.",
        after_help = "Examples:\n  coreweir xray\n  coreweir xray --device 0 --rounds 2 --svg card.svg --json gpu.json"
    )]
    Xray(XrayArgs),
    /// Run the steady-state ABBA-interleaved hardware silicon benchmark.
    #[command(
        long_about = "Run the steady-state open-loop ABBA-interleaved silicon benchmark across SM\npartition targets and adaptive roofline control (runs under default zero-nvcc driver or `--features full`).",
        after_help = "Examples:\n  coreweir bench --rounds 4 --window-s 1.6\n  cargo run --release --features full --bin coreweir -- bench --rounds 4 --window-s 1.6"
    )]
    Bench(BenchArgs),
    /// Start the local interactive HTTP/SSE monitoring dashboard.
    #[command(
        long_about = "Start the local pure-Rust HTTP/SSE monitoring dashboard serving live GPU\ntelemetry and interactive hardware SM-slicing controls.",
        after_help = "Examples:\n  coreweir monitor\n  coreweir monitor --bind 127.0.0.1:7879 --interval-ms 500\n  coreweir monitor --bench-json outputs/rtx5080_silicon_bench.json"
    )]
    Monitor {
        /// Local socket address to bind (default: 127.0.0.1:7878).
        #[arg(long, default_value = "127.0.0.1:7878")]
        bind: String,
        /// Telemetry push interval in milliseconds, clamped to 200..=10000 (default: 1000).
        #[arg(long, default_value_t = 1000)]
        interval_ms: u64,
        /// CUDA/telemetry device ordinal to monitor (default: 0).
        #[arg(long, default_value_t = 0)]
        device: i32,
        /// Optional path to a saved benchmark JSON file for the Silicon Bench view (skipped if absent).
        #[arg(long, default_value = "outputs/rtx5080_silicon_bench.json")]
        bench_json: PathBuf,
    },
}

#[derive(Debug, Clone, Args)]
struct XrayArgs {
    /// CUDA device ordinal (default: 0).
    #[arg(long, default_value_t = 0)]
    device: i32,

    /// Output path for the standalone SVG Silicon X-Ray Card.
    #[arg(long, default_value = "coreweir_xray.svg")]
    svg: PathBuf,

    /// Output path for the anonymized X-Ray JSON report.
    #[arg(long, default_value = "coreweir_xray.json")]
    json: PathBuf,

    /// Number of ABBA rounds per regime (default: 2).
    #[arg(long, default_value_t = 2)]
    rounds: usize,

    /// Measurement window per trial in seconds (default: 1.0).
    #[arg(long, default_value_t = 1.0)]
    window_s: f64,
}

#[derive(Debug, Clone, Args)]
struct BenchArgs {
    /// Number of ABBA-interleaved rounds (default: 4).
    #[arg(long, default_value_t = 4)]
    rounds: usize,

    /// Fixed measurement window per trial in seconds (default: 1.6).
    #[arg(long, default_value_t = 1.6)]
    window_s: f64,

    /// Pre-benchmark GPU warmup duration in seconds (default: 2.5).
    #[arg(long, default_value_t = 2.5)]
    warmup_s: f64,

    /// Urgent SM partition targets (comma-separated, default: 8,16,24).
    #[arg(long, value_delimiter = ',', default_values_t = vec![8, 16, 24])]
    targets: Vec<i32>,

    /// Benchmark regimes (comma-separated: compute_bound_fma,memory_bound_triad,fp16_gemm,phase_shift_mixed).
    #[arg(
        long,
        value_delimiter = ',',
        default_values_t = vec![
            "compute_bound_fma".to_string(),
            "memory_bound_triad".to_string(),
            "fp16_gemm".to_string(),
            "phase_shift_mixed".to_string()
        ]
    )]
    regimes: Vec<String>,

    /// Deterministic PRNG seed for fills and bootstrap CIs (default: 20261204).
    #[arg(long, default_value_t = DEFAULT_SEED)]
    seed: u64,

    /// JSON output path (default: outputs/rtx5080_silicon_bench.json).
    #[arg(long, default_value = "outputs/rtx5080_silicon_bench.json")]
    output: PathBuf,
}

#[derive(Debug, Serialize)]
struct FeatureFlags {
    cli: bool,
    driver: bool,
    nvml: bool,
    cuda: bool,
    full: bool,
}

#[derive(Debug, Serialize)]
struct CudaDeviceSummary {
    device_index: i32,
    name: String,
    compute_capability: String,
    total_sms: i32,
    min_partition_size: i32,
    coscheduled_alignment: i32,
    supports_green_ctx: bool,
    supports_balanced_wq: bool,
    stream_priority_least: i32,
    stream_priority_greatest: i32,
    pci_bus_id: String,
}

#[derive(Debug, Serialize)]
struct DoctorReport {
    version: &'static str,
    os: &'static str,
    arch: &'static str,
    features: FeatureFlags,
    telemetry_backend: &'static str,
    telemetry_device_count: u32,
    driver_version: Option<String>,
    cublas_available: bool,
    cublas_source: Option<String>,
    cuda_device_count: usize,
    cuda_devices: Vec<CudaDeviceSummary>,
    cuda_error: Option<String>,
    hint: Option<String>,
}

#[derive(Debug, Serialize)]
struct InspectedGpu {
    device_index: u32,
    vendor: GpuVendor,
    name: String,
    compute_units: u32,
    memory_mib: f64,
    partition_capability: PartitionCapability,
    temp_c: Option<u32>,
    temp_slowdown_c: Option<u32>,
    power_w: Option<f64>,
    power_limit_w: Option<f64>,
    sm_clock_mhz: Option<u32>,
    gpu_util_pct: Option<u32>,
    mem_util_pct: Option<u32>,
    soh_score: Option<f64>,
    throttle_labels: Vec<String>,
}

#[derive(Debug, Serialize)]
struct InspectReport {
    backend: &'static str,
    device_count: u32,
    devices: Vec<InspectedGpu>,
}

fn vendor_label(v: GpuVendor) -> &'static str {
    match v {
        GpuVendor::Nvidia => "NVIDIA",
        GpuVendor::Amd => "AMD",
        GpuVendor::Apple => "Apple",
        GpuVendor::Intel => "Intel",
        GpuVendor::Unknown => "Unknown",
    }
}

fn capability_label(c: PartitionCapability) -> &'static str {
    match c {
        PartitionCapability::HardwareGreenContext => "GreenContext",
        PartitionCapability::StreamPriority => "StreamPriority",
        PartitionCapability::SoftwareQueue => "SoftwareQueue",
        PartitionCapability::None => "None",
    }
}

fn run_doctor(json: bool) -> ExitCode {
    let features = FeatureFlags {
        cli: cfg!(feature = "cli"),
        driver: cfg!(feature = "driver"),
        nvml: cfg!(feature = "nvml"),
        cuda: cfg!(feature = "cuda"),
        full: cfg!(all(feature = "cli", feature = "cuda", feature = "nvml")),
    };

    let (telemetry_backend, telemetry_device_count) = match discover_telemetry() {
        Ok(provider) => (provider.backend_name(), provider.device_count()),
        Err(_) => ("none", 0),
    };

    #[cfg(feature = "driver")]
    let (driver_version, cublas_available, cublas_source, cuda_devices, cuda_error) = {
        let cublas_opt = coreweir::cuda_driver::DynamicCublas::discover().ok();
        let cublas_avail = cublas_opt.is_some();
        let cublas_src = cublas_opt.map(|c| c.source_path().to_string());

        match coreweir::cuda_driver::CudaDriver::load() {
            Ok(drv) => {
                let drv_ver = Some(drv.driver_version_string());
                match drv.device_count() {
                    Ok(count) => {
                        let mut list = Vec::with_capacity(count.max(0) as usize);
                        let mut err_msg = None;
                        for idx in 0..count {
                            match drv.open_context(idx) {
                                Ok(ctx) => {
                                    let meta = ctx.meta().clone();
                                    list.push(CudaDeviceSummary {
                                        device_index: meta.device_index,
                                        name: meta.sm_info.device_name,
                                        compute_capability: meta.sm_info.compute_capability,
                                        total_sms: meta.sm_info.total_sms,
                                        min_partition_size: meta.sm_info.min_partition_size,
                                        coscheduled_alignment: meta.sm_info.coscheduled_alignment,
                                        supports_green_ctx: meta.supports_green_ctx,
                                        supports_balanced_wq: meta.supports_balanced_wq,
                                        stream_priority_least: meta.stream_priority_least,
                                        stream_priority_greatest: meta.stream_priority_greatest,
                                        pci_bus_id: meta.pci_bus_id,
                                    });
                                }
                                Err(e) => {
                                    err_msg = Some(format!("device {idx}: {e}"));
                                }
                            }
                        }
                        (drv_ver, cublas_avail, cublas_src, list, err_msg)
                    }
                    Err(e) => (drv_ver, cublas_avail, cublas_src, Vec::new(), Some(e.to_string())),
                }
            }
            Err(e) => (None, cublas_avail, cublas_src, Vec::new(), Some(e.to_string())),
        }
    };

    #[cfg(not(feature = "driver"))]
    let (driver_version, cublas_available, cublas_source, cuda_devices, cuda_error): (
        Option<String>,
        bool,
        Option<String>,
        Vec<CudaDeviceSummary>,
        Option<String>,
    ) = (None, false, None, Vec::new(), None);

    let hint = if !features.driver && !features.nvml {
        Some(
            "Running in CPU-only portable mode. Rebuild with default features for zero-nvcc CUDA driver + NVML support."
                .to_string(),
        )
    } else if !features.driver {
        Some(
            "CUDA driver loader is disabled in this build. Rebuild with `--features driver` (enabled by default) for zero-nvcc Green Contexts, `coreweir xray`, and `coreweir bench`."
                .to_string(),
        )
    } else if !features.nvml {
        Some(
            "NVML telemetry is disabled in this build. Rebuild with `--features nvml` to enable live NVIDIA power/temperature monitoring, `coreweir xray`, and `coreweir bench`."
                .to_string(),
        )
    } else if !features.cuda {
        Some(
            "Zero-nvcc driver mode active (`coreweir xray`, `bench`, `monitor`, `inspect` ready). Add `--features full` for static `nvcc` builds."
                .to_string(),
        )
    } else {
        None
    };

    let report = DoctorReport {
        version: env!("CARGO_PKG_VERSION"),
        os: std::env::consts::OS,
        arch: std::env::consts::ARCH,
        features,
        telemetry_backend,
        telemetry_device_count,
        driver_version,
        cublas_available,
        cublas_source,
        cuda_device_count: cuda_devices.len(),
        cuda_devices,
        cuda_error,
        hint,
    };

    if json {
        match serde_json::to_string_pretty(&report) {
            Ok(out) => println!("{out}"),
            Err(e) => {
                eprintln!("Failed to serialize doctor report: {e}");
                return ExitCode::FAILURE;
            }
        }
        return ExitCode::SUCCESS;
    }

    println!(
        "CoreWeir v{} ({}/{})",
        report.version, report.os, report.arch
    );
    println!(
        "Features:          cli={} driver={} nvml={} cuda={} full={}",
        report.features.cli,
        report.features.driver,
        report.features.nvml,
        report.features.cuda,
        report.features.full
    );
    println!(
        "Telemetry backend: {} (devices: {})",
        report.telemetry_backend, report.telemetry_device_count
    );

    if report.features.driver {
        println!(
            "CUDA driver:       {} | cuBLAS: {}",
            report.driver_version.as_deref().unwrap_or("unavailable"),
            report
                .cublas_source
                .as_deref()
                .unwrap_or(if report.cublas_available { "loaded" } else { "not found" })
        );
        println!("CUDA devices:      {}", report.cuda_device_count);
        for dev in &report.cuda_devices {
            println!(
                "  [{}] {} (sm_{}, {} SMs, green_ctx={}, balanced_wq={}, min_part={}, align={}, prio={}..={})",
                dev.device_index,
                dev.name,
                dev.compute_capability.replace('.', ""),
                dev.total_sms,
                dev.supports_green_ctx,
                dev.supports_balanced_wq,
                dev.min_partition_size,
                dev.coscheduled_alignment,
                dev.stream_priority_greatest,
                dev.stream_priority_least
            );
        }
        if let Some(err) = &report.cuda_error {
            println!("CUDA notice:       {err}");
        }
    } else {
        println!("CUDA driver:       disabled (compile with `--features driver` or default features)");
    }

    if let Some(hint) = &report.hint {
        println!("Hint:              {hint}");
    }

    ExitCode::SUCCESS
}

fn run_inspect(json: bool) -> ExitCode {
    let provider: Arc<dyn TelemetryProvider> = match discover_telemetry() {
        Ok(p) => p,
        Err(e) => {
            eprintln!("No live GPU telemetry detected: {e}");
            if cfg!(feature = "nvml") {
                eprintln!("Hint: run `coreweir doctor` to verify GPU/driver visibility.");
            } else {
                eprintln!(
                    "Hint: rebuild with default features (`nvml`) on NVIDIA hardware, or run on Linux with AMDGPU sysfs."
                );
            }
            return ExitCode::from(2);
        }
    };

    let count = provider.device_count();
    let mut devices = Vec::with_capacity(count as usize);
    for idx in 0..count {
        let caps = match provider.device_capabilities(idx) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("Failed to query capabilities for GPU {idx}: {e}");
                return ExitCode::FAILURE;
            }
        };
        let snap = match provider.snapshot(idx) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("Failed to capture telemetry snapshot for GPU {idx}: {e}");
                return ExitCode::FAILURE;
            }
        };

        devices.push(InspectedGpu {
            device_index: caps.device_index,
            vendor: caps.vendor,
            name: caps.name,
            compute_units: caps.total_compute_units,
            memory_mib: caps.total_memory_bytes as f64 / (1024.0 * 1024.0),
            partition_capability: caps.partition_capability,
            temp_c: snap.temp_c,
            temp_slowdown_c: snap.temp_slowdown_c,
            power_w: snap.power_w,
            power_limit_w: snap.power_limit_w,
            sm_clock_mhz: snap.sm_clock_mhz,
            gpu_util_pct: snap.gpu_util_pct,
            mem_util_pct: snap.mem_util_pct,
            soh_score: snap.soh_score(),
            throttle_labels: snap.throttle_labels,
        });
    }

    let report = InspectReport {
        backend: provider.backend_name(),
        device_count: count,
        devices,
    };

    if json {
        match serde_json::to_string_pretty(&report) {
            Ok(out) => println!("{out}"),
            Err(e) => {
                eprintln!("Failed to serialize inspect report: {e}");
                return ExitCode::FAILURE;
            }
        }
        return ExitCode::SUCCESS;
    }

    println!(
        "Telemetry backend: {} ({} device(s))",
        report.backend, report.device_count
    );
    let header = format!(
        "{:<3} {:<9} {:<34} {:>4} {:>9} {:<14} {:>6} {:>11} {:>7} {:>8} {:>6}",
        "ID", "Vendor", "Name", "CUs", "Mem(MiB)", "Partition", "Temp", "Power(W)", "Clock", "GPU/Mem", "SoH"
    );
    println!("{header}");
    println!("{}", "-".repeat(header.len()));
    for d in &report.devices {
        let cu_str = if d.compute_units > 0 {
            d.compute_units.to_string()
        } else {
            "-".to_string()
        };
        let mem_str = if d.memory_mib > 0.0 {
            format!("{:.0}", d.memory_mib)
        } else {
            "-".to_string()
        };
        let temp_str = d
            .temp_c
            .map_or_else(|| "-".to_string(), |t| format!("{t}C"));
        let power_str = match (d.power_w, d.power_limit_w) {
            (Some(p), Some(lim)) => format!("{p:.1}/{lim:.0}"),
            (Some(p), None) => format!("{p:.1}"),
            _ => "-".to_string(),
        };
        let clk_str = d
            .sm_clock_mhz
            .map_or_else(|| "-".to_string(), |c| format!("{c}M"));
        let util_str = match (d.gpu_util_pct, d.mem_util_pct) {
            (Some(g), Some(m)) => format!("{g}%/{m}%"),
            (Some(g), None) => format!("{g}%/-"),
            _ => "-".to_string(),
        };
        let soh_str = d
            .soh_score
            .map_or_else(|| "-".to_string(), |s| format!("{s:.1}"));

        let truncated_name: String = d.name.chars().take(34).collect();
        println!(
            "{:<3} {:<9} {:<34} {:>4} {:>9} {:<14} {:>6} {:>11} {:>7} {:>8} {:>6}",
            d.device_index,
            vendor_label(d.vendor),
            truncated_name,
            cu_str,
            mem_str,
            capability_label(d.partition_capability),
            temp_str,
            power_str,
            clk_str,
            util_str,
            soh_str
        );
        if !d.throttle_labels.is_empty() {
            println!("    throttles: {}", d.throttle_labels.join(", "));
        }
    }

    ExitCode::SUCCESS
}

fn validate_xray_args(args: &XrayArgs) -> std::result::Result<(), String> {
    if args.device < 0 {
        return Err(format!("--device must be >= 0 (got {})", args.device));
    }
    if args.rounds == 0 {
        return Err("--rounds must be >= 1 (got 0)".to_string());
    }
    if !args.window_s.is_finite() || args.window_s <= 0.0 {
        return Err(format!(
            "--window-s must be a finite number > 0 (got {})",
            args.window_s
        ));
    }
    Ok(())
}

#[cfg(all(any(feature = "cuda", feature = "driver"), feature = "nvml"))]
fn validate_bench_args(args: &BenchArgs) -> std::result::Result<(), String> {
    coreweir::bench::BenchConfig::from_cli_args(
        args.rounds,
        args.window_s,
        args.warmup_s,
        args.targets.clone(),
        &args.regimes,
        args.seed,
        Some(args.output.clone()),
    )
    .map(|_| ())
    .map_err(|e| e.to_string())
}

#[cfg(not(all(any(feature = "cuda", feature = "driver"), feature = "nvml")))]
fn validate_bench_args(args: &BenchArgs) -> std::result::Result<(), String> {
    if args.rounds == 0 {
        return Err("--rounds must be >= 1 (got 0)".to_string());
    }
    if !args.window_s.is_finite() || args.window_s <= 0.0 {
        return Err(format!(
            "--window-s must be a finite number > 0 (got {})",
            args.window_s
        ));
    }
    if !args.warmup_s.is_finite() || args.warmup_s < 0.0 {
        return Err(format!(
            "--warmup-s must be a finite number >= 0 (got {})",
            args.warmup_s
        ));
    }
    if args.targets.is_empty() || args.targets.iter().any(|&t| t <= 0) {
        return Err("--targets must be non-empty with all values > 0".to_string());
    }
    if args.regimes.is_empty() {
        return Err("--regimes must contain at least one regime".to_string());
    }
    for raw in &args.regimes {
        let r = raw.trim();
        if !matches!(
            r,
            "compute_bound_fma" | "memory_bound_triad" | "fp16_gemm" | "phase_shift_mixed"
        ) {
            return Err(format!(
                "Unknown regime '{r}' (expected compute_bound_fma, memory_bound_triad, fp16_gemm, or phase_shift_mixed)"
            ));
        }
    }
    Ok(())
}

#[cfg(all(feature = "driver", feature = "nvml"))]
fn run_xray_cmd(args: XrayArgs) -> ExitCode {
    use coreweir::xray::{format_xray_report, render_xray_svg, run_xray, XrayConfig};

    let cfg = XrayConfig {
        device_index: args.device,
        rounds: args.rounds,
        window_s: args.window_s,
        ..XrayConfig::default()
    };

    eprintln!(
        "Running Silicon X-Ray on device {} ({} rounds, {:.2}s window; ~20s)...",
        args.device, args.rounds, args.window_s
    );
    let report = match run_xray(&cfg) {
        Ok(r) => r,
        Err(err) => {
            eprintln!("Silicon X-Ray unavailable: {err}");
            match err {
                coreweir::error::CoreWeirError::Cuda { code: -1, .. } => {
                    eprintln!(
                        "Hint: check `--device`, `--rounds`, and `--window-s` arguments, or run `coreweir doctor`."
                    );
                }
                _ => {
                    eprintln!(
                        "Hint: ensure an NVIDIA driver (`nvcuda.dll` / `libcuda.so.1`) and GPU are present (check `coreweir doctor`)."
                    );
                }
            }
            return ExitCode::from(2);
        }
    };

    let svg = render_xray_svg(&report);
    if let Some(parent) = args.svg.parent() {
        if !parent.as_os_str().is_empty() {
            if let Err(e) = std::fs::create_dir_all(parent) {
                eprintln!("Failed to create SVG parent directory: {e}");
                return ExitCode::FAILURE;
            }
        }
    }
    if let Err(e) = std::fs::write(&args.svg, svg) {
        eprintln!("Failed to write SVG {}: {e}", args.svg.display());
        return ExitCode::FAILURE;
    }

    if let Some(parent) = args.json.parent() {
        if !parent.as_os_str().is_empty() {
            if let Err(e) = std::fs::create_dir_all(parent) {
                eprintln!("Failed to create JSON parent directory: {e}");
                return ExitCode::FAILURE;
            }
        }
    }
    let json = match serde_json::to_string_pretty(&report) {
        Ok(j) => j,
        Err(e) => {
            eprintln!("Failed to serialize X-Ray report: {e}");
            return ExitCode::FAILURE;
        }
    };
    if let Err(e) = std::fs::write(&args.json, json) {
        eprintln!("Failed to write JSON {}: {e}", args.json.display());
        return ExitCode::FAILURE;
    }

    print!("{}", format_xray_report(&report));
    println!(
        "Saved X-Ray SVG:  {}\nSaved X-Ray JSON: {}",
        args.svg.display(),
        args.json.display()
    );
    ExitCode::SUCCESS
}

#[cfg(not(all(feature = "driver", feature = "nvml")))]
fn run_xray_cmd(_args: XrayArgs) -> ExitCode {
    eprintln!(
        "Silicon X-Ray unavailable: this binary was compiled without both `driver` and `nvml` features."
    );
    eprintln!("Rebuild with default features (zero nvcc required): `cargo run -- xray`");
    ExitCode::from(2)
}

#[cfg(all(any(feature = "cuda", feature = "driver"), feature = "nvml"))]
fn run_bench(args: BenchArgs) -> ExitCode {
    use coreweir::bench::{format_benchmark_report, run_benchmark, BenchConfig};

    let cfg = match BenchConfig::from_cli_args(
        args.rounds,
        args.window_s,
        args.warmup_s,
        args.targets,
        &args.regimes,
        args.seed,
        Some(args.output.clone()),
    ) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("Argument error: {e}");
            return ExitCode::from(2);
        }
    };

    let report = match run_benchmark(&cfg) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("Benchmark failed: {e}");
            return ExitCode::FAILURE;
        }
    };

    print!("{}", format_benchmark_report(&report));
    println!("\nSaved full JSON results to: {}", args.output.display());
    ExitCode::SUCCESS
}

#[cfg(not(all(any(feature = "cuda", feature = "driver"), feature = "nvml")))]
fn run_bench(args: BenchArgs) -> ExitCode {
    let targets = args
        .targets
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(",");
    let regimes = args.regimes.join(",");
    eprintln!(
        "Hardware silicon benchmark unavailable: this binary was compiled without (`driver` or `cuda`) and `nvml` features."
    );
    eprintln!("Rebuild with default features (or `--features full`) on an NVIDIA GPU host:");
    eprintln!(
        "  cargo run --release -- bench --rounds {} --window-s {} --warmup-s {} --targets {} --regimes {} --seed {} --output {}",
        args.rounds,
        args.window_s,
        args.warmup_s,
        targets,
        regimes,
        args.seed,
        args.output.display()
    );
    ExitCode::from(2)
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match cli.command {
        Commands::Doctor { json } => run_doctor(json),
        Commands::Inspect { json } => run_inspect(json),
        Commands::Xray(args) => {
            if let Err(msg) = validate_xray_args(&args) {
                eprintln!("Argument error: {msg}");
                return ExitCode::from(2);
            }
            run_xray_cmd(args)
        }
        Commands::Bench(args) => {
            if let Err(msg) = validate_bench_args(&args) {
                eprintln!("Argument error: {msg}");
                return ExitCode::from(2);
            }
            run_bench(args)
        }
        Commands::Monitor {
            bind,
            interval_ms,
            device,
            bench_json,
        } => {
            if device < 0 {
                eprintln!("Argument error: --device must be >= 0 (got {device})");
                return ExitCode::from(2);
            }
            let cfg = coreweir::monitor::MonitorConfig {
                bind_addr: bind,
                interval_ms,
                device_index: device,
                bench_json_path: bench_json,
            };
            match coreweir::monitor::serve_monitor(&cfg) {
                Ok(()) => ExitCode::SUCCESS,
                Err(coreweir::error::CoreWeirError::Io(msg)) => {
                    eprintln!("Monitor failed: I/O error: {msg}");
                    eprintln!(
                        "Hint: port may already be in use or bind address is invalid; try `--bind 127.0.0.1:7879` or `--bind 127.0.0.1:0`."
                    );
                    ExitCode::from(2)
                }
                Err(err) => {
                    eprintln!("Monitor failed: {err}");
                    eprintln!(
                        "Hint: run `coreweir doctor` to verify live CUDA driver and NVML GPU visibility."
                    );
                    ExitCode::from(2)
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_preserves_existing_subcommands_and_defaults() {
        let cli = Cli::try_parse_from(["coreweir", "doctor", "--json"]).unwrap();
        assert!(matches!(cli.command, Commands::Doctor { json: true }));

        let cli = Cli::try_parse_from(["coreweir", "inspect", "--json"]).unwrap();
        assert!(matches!(cli.command, Commands::Inspect { json: true }));

        let cli = Cli::try_parse_from(["coreweir", "xray"]).unwrap();
        match cli.command {
            Commands::Xray(a) => {
                assert_eq!(a.device, 0);
                assert_eq!(a.rounds, 2);
                assert!((a.window_s - 1.0).abs() < 1e-12);
                assert!(validate_xray_args(&a).is_ok());
            }
            _ => panic!("expected xray"),
        }

        let cli = Cli::try_parse_from(["coreweir", "bench"]).unwrap();
        match cli.command {
            Commands::Bench(a) => {
                assert_eq!(a.rounds, 4);
                assert!((a.window_s - 1.6).abs() < 1e-12);
                assert!((a.warmup_s - 2.5).abs() < 1e-12);
                assert_eq!(a.targets, vec![8, 16, 24]);
                assert_eq!(a.regimes.len(), 4);
                assert_eq!(a.seed, DEFAULT_SEED);
                assert!(validate_bench_args(&a).is_ok());
            }
            _ => panic!("expected bench"),
        }

        let cli = Cli::try_parse_from(["coreweir", "monitor"]).unwrap();
        match cli.command {
            Commands::Monitor {
                bind,
                interval_ms,
                device,
                ..
            } => {
                assert_eq!(bind, "127.0.0.1:7878");
                assert_eq!(interval_ms, 1000);
                assert_eq!(device, 0);
            }
            _ => panic!("expected monitor"),
        }
    }

    #[test]
    fn validate_xray_args_rejects_invalid_inputs() {
        let base = XrayArgs {
            device: 0,
            svg: PathBuf::from("a.svg"),
            json: PathBuf::from("a.json"),
            rounds: 2,
            window_s: 1.0,
        };
        assert!(validate_xray_args(&base).is_ok());
        assert!(validate_xray_args(&XrayArgs {
            device: -1,
            ..base.clone()
        })
        .is_err());
        assert!(validate_xray_args(&XrayArgs {
            rounds: 0,
            ..base.clone()
        })
        .is_err());
        assert!(validate_xray_args(&XrayArgs {
            window_s: 0.0,
            ..base.clone()
        })
        .is_err());
        assert!(validate_xray_args(&XrayArgs {
            window_s: f64::NAN,
            ..base
        })
        .is_err());
    }

    #[test]
    fn validate_bench_args_rejects_invalid_inputs() {
        let base = BenchArgs {
            rounds: 4,
            window_s: 1.6,
            warmup_s: 2.5,
            targets: vec![8, 16, 24],
            regimes: vec!["compute_bound_fma".to_string()],
            seed: DEFAULT_SEED,
            output: PathBuf::from("out.json"),
        };
        assert!(validate_bench_args(&base).is_ok());
        assert!(validate_bench_args(&BenchArgs {
            rounds: 0,
            ..base.clone()
        })
        .is_err());
        assert!(validate_bench_args(&BenchArgs {
            window_s: -1.0,
            ..base.clone()
        })
        .is_err());
        assert!(validate_bench_args(&BenchArgs {
            warmup_s: -0.1,
            ..base.clone()
        })
        .is_err());
        assert!(validate_bench_args(&BenchArgs {
            targets: vec![],
            ..base.clone()
        })
        .is_err());
        assert!(validate_bench_args(&BenchArgs {
            targets: vec![8, 0],
            ..base.clone()
        })
        .is_err());
        assert!(validate_bench_args(&BenchArgs {
            regimes: vec![],
            ..base.clone()
        })
        .is_err());
        assert!(validate_bench_args(&BenchArgs {
            regimes: vec!["invalid_regime".to_string()],
            ..base
        })
        .is_err());
    }
}
