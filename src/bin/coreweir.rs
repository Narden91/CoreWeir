//! Unified CLI for CoreWeir (`doctor`, `inspect`, `xray`, `bench`, `monitor`).

use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;

use clap::{Args, Parser, Subcommand};
use serde::Serialize;

use coreweir::backend::{GpuVendor, PartitionCapability};
use coreweir::telemetry::{discover_telemetry, SimulatedTelemetryProvider, TelemetryProvider};

const DEFAULT_SEED: u64 = 20_261_204;

#[derive(Debug, Parser)]
#[command(
    name = "coreweir",
    version,
    about = "Hardware SM-slicing runtime and adaptive roofline controller maximizing eta_CW"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Report build features, detected telemetry backend, and CUDA Green Context capabilities.
    Doctor {
        /// Output machine-readable JSON.
        #[arg(long)]
        json: bool,
    },
    /// Inspect discovered (or simulated) GPUs and live telemetry snapshots.
    Inspect {
        /// Inspect N deterministic simulated GPUs instead of querying physical hardware.
        #[arg(long, value_name = "N")]
        simulate: Option<u32>,
        /// Output machine-readable JSON.
        #[arg(long)]
        json: bool,
    },
    /// Run a ~20s zero-nvcc Silicon X-Ray audit and emit an anonymized SVG card + JSON.
    Xray(XrayArgs),
    /// Run the steady-state ABBA-interleaved hardware silicon benchmark (requires --features full).
    Bench(BenchArgs),
    /// Start the local interactive HTTP/SSE monitoring dashboard.
    Monitor {
        /// Local socket address to bind (default: 127.0.0.1:7878).
        #[arg(long, default_value = "127.0.0.1:7878")]
        bind: String,
        /// Telemetry push interval in milliseconds (default: 1000).
        #[arg(long, default_value_t = 1000)]
        interval_ms: u64,
        /// Serve N deterministic simulated GPUs instead of querying physical sensors.
        #[arg(long, value_name = "N")]
        simulate: Option<u32>,
        /// Optional path to a saved benchmark JSON file for the Silicon Bench view.
        #[arg(long, default_value = "outputs/rtx5080_silicon_bench.json")]
        bench_json: PathBuf,
    },
}

#[derive(Debug, Args)]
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

#[derive(Debug, Args)]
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
    is_simulated: bool,
    temp_c: Option<u32>,
    temp_slowdown_c: u32,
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
    is_simulated: bool,
    device_count: u32,
    devices: Vec<InspectedGpu>,
}

fn vendor_label(v: GpuVendor) -> &'static str {
    match v {
        GpuVendor::Nvidia => "NVIDIA",
        GpuVendor::Amd => "AMD",
        GpuVendor::Apple => "Apple",
        GpuVendor::Intel => "Intel",
        GpuVendor::Simulated => "Simulated",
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

    let (telemetry_backend, telemetry_device_count) = match discover_telemetry(false, 0) {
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
            "Running in CPU-only portable mode. Rebuild with default features for zero-nvcc CUDA driver + NVML support, or run `coreweir inspect --simulate 4` and `cargo run -p coreweir-cluster -- hierarchy` without a GPU."
                .to_string(),
        )
    } else if !features.driver {
        Some(
            "CUDA driver loader is disabled in this build. Rebuild with `--features driver` (enabled by default) for zero-nvcc Green Contexts and `coreweir xray`."
                .to_string(),
        )
    } else if !features.nvml {
        Some(
            "NVML telemetry is disabled in this build. Rebuild with `--features nvml` to enable live NVIDIA power/temperature monitoring and `coreweir xray`."
                .to_string(),
        )
    } else if !features.cuda {
        Some(
            "Zero-nvcc driver mode active (`coreweir xray`, `monitor`, `inspect` ready). Add `--features full` if you also want native `nvcc` `coreweir bench`."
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

fn run_inspect(simulate: Option<u32>, json: bool) -> ExitCode {
    let provider: Arc<dyn TelemetryProvider> = match simulate {
        Some(0) => {
            eprintln!("Argument error: --simulate N must be >= 1");
            return ExitCode::from(2);
        }
        Some(n) => Arc::new(SimulatedTelemetryProvider::rtx5080_cluster(n)),
        None => match discover_telemetry(false, 0) {
            Ok(p) => p,
            Err(e) => {
                eprintln!("No live GPU telemetry detected: {e}");
                eprintln!(
                    "Run `coreweir inspect --simulate 4` for a simulated cluster, or rebuild with `--features full` on NVIDIA hardware."
                );
                return ExitCode::from(2);
            }
        },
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
            is_simulated: caps.is_simulated || provider.is_simulated(),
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
        is_simulated: provider.is_simulated(),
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

    let sim_tag = if report.is_simulated {
        " [SIMULATED]"
    } else {
        ""
    };
    println!(
        "Telemetry backend: {}{} ({} device(s))",
        report.backend, sim_tag, report.device_count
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

#[cfg(all(feature = "driver", feature = "nvml"))]
fn run_xray_cmd(args: XrayArgs) -> ExitCode {
    use coreweir::xray::{format_xray_report, render_xray_svg, run_xray, XrayConfig};

    let cfg = XrayConfig {
        device_index: args.device,
        rounds: args.rounds,
        window_s: args.window_s,
        ..XrayConfig::default()
    };

    let report = match run_xray(&cfg) {
        Ok(r) => r,
        Err(err) => {
            eprintln!("Silicon X-Ray unavailable: {err}");
            eprintln!("Ensure an NVIDIA driver (`nvcuda.dll` / `libcuda.so.1`) and GPU are present.");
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

#[cfg(all(feature = "cuda", feature = "nvml"))]
fn run_bench(args: BenchArgs) -> ExitCode {
    use coreweir::bench::{format_benchmark_report, run_benchmark, BenchConfig, BenchRegime};

    let regimes = match args
        .regimes
        .iter()
        .map(|s| BenchRegime::parse(s))
        .collect::<Result<Vec<_>, _>>()
    {
        Ok(r) => r,
        Err(e) => {
            eprintln!("Argument error: {e}");
            return ExitCode::from(2);
        }
    };

    let cfg = BenchConfig {
        rounds: args.rounds,
        window_s: args.window_s,
        warmup_s: args.warmup_s,
        targets: args.targets,
        regimes,
        seed: args.seed,
        output_path: Some(args.output.clone()),
        ..BenchConfig::default()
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

#[cfg(not(all(feature = "cuda", feature = "nvml")))]
fn run_bench(args: BenchArgs) -> ExitCode {
    let targets = args
        .targets
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(",");
    let regimes = args.regimes.join(",");
    eprintln!(
        "Hardware silicon benchmark unavailable: this binary was compiled without both `cuda` and `nvml` features."
    );
    eprintln!("Rebuild on an NVIDIA CUDA host with:");
    eprintln!(
        "  cargo run --release --features full -- bench --rounds {} --window-s {} --warmup-s {} --targets {} --regimes {} --seed {} --output {}",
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
        Commands::Inspect { simulate, json } => run_inspect(simulate, json),
        Commands::Xray(args) => run_xray_cmd(args),
        Commands::Bench(args) => run_bench(args),
        Commands::Monitor {
            bind,
            interval_ms,
            simulate,
            bench_json,
        } => {
            let cfg = coreweir::monitor::MonitorConfig {
                bind_addr: bind,
                interval_ms,
                simulate_gpus: simulate,
                bench_json_path: bench_json,
            };
            match coreweir::monitor::serve_monitor(&cfg) {
                Ok(()) => ExitCode::SUCCESS,
                Err(err) => {
                    eprintln!("Monitor failed: {err}");
                    if simulate.is_none() {
                        eprintln!(
                            "Hint: pass `--simulate 4` to run the dashboard without a physical GPU."
                        );
                    }
                    ExitCode::from(2)
                }
            }
        }
    }
}
