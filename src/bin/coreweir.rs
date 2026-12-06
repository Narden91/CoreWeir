//! Unified command-line interface for CoreWeir (`doctor`, `inspect`, `plan`, `hierarchy`, `bench`).

use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;

use clap::{Args, Parser, Subcommand};
use serde::Serialize;

use coreweir::backend::{GpuVendor, PartitionCapability};
use coreweir::hierarchy::{run_hierarchy_benchmark, HierarchyConfig};
use coreweir::impact::{site_impact, SiteAssumptions, SiteImpact};
use coreweir::placement::DEFAULT_CKPT_MIN;
use coreweir::routing::{route_plans, COMM_SHARE, PFC_CEILING};
use coreweir::soh::{build_default_fleet, fit_default_risk_model, SEED};
use coreweir::telemetry::{discover_telemetry, SimulatedTelemetryProvider, TelemetryProvider};
use coreweir::twin::run_controller;

const DEFAULT_CRASH_LIMIT: f64 = 0.35;

#[derive(Debug, Parser)]
#[command(
    name = "coreweir",
    version,
    about = "Cross-layer GPU and hierarchical AI infrastructure optimizer maximizing eta_CW"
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
    /// Run L2+L3 fabric routing, SoH placement, Safety-Twin verification, and site impact analysis.
    Plan {
        /// Simulate burst traffic and degraded primary optical trunk.
        #[arg(long)]
        burst: bool,
        /// Simulate loss of centralized controller link (triggers local WCMP offline fallback).
        #[arg(long)]
        offline: bool,
        /// Number of GPUs requested for the training job.
        #[arg(long, default_value_t = 64, value_name = "K")]
        job_gpus: usize,
        /// Output machine-readable JSON.
        #[arg(long)]
        json: bool,
    },
    /// Run the 4-tier closed-loop hierarchical benchmark (Baseline vs Ablations vs CoreWeir).
    Hierarchy {
        /// Number of multi-GPU nodes in the cluster.
        #[arg(long, default_value_t = 4, value_name = "N")]
        nodes: usize,
        /// Number of GPUs managed per node.
        #[arg(long, default_value_t = 4, value_name = "M")]
        gpus_per_node: usize,
        /// Number of discrete simulation steps.
        #[arg(long, default_value_t = 24, value_name = "S")]
        steps: usize,
        /// Number of stochastic fleet seeds for paired mean and 95% CI reporting.
        #[arg(long, default_value_t = 10, value_name = "R")]
        seeds: usize,
        /// Deterministic ChaCha8Rng base seed.
        #[arg(long, default_value_t = SEED)]
        seed: u64,
        /// Output machine-readable JSON.
        #[arg(long)]
        json: bool,
    },
    /// Run the steady-state ABBA-interleaved hardware silicon benchmark (requires --features full).
    Bench(BenchArgs),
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
    #[arg(long, default_value_t = SEED)]
    seed: u64,

    /// JSON output path (default: outputs/rtx5080_silicon_bench.json).
    #[arg(long, default_value = "outputs/rtx5080_silicon_bench.json")]
    output: PathBuf,
}

#[derive(Debug, Serialize)]
struct FeatureFlags {
    cli: bool,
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

#[derive(Debug, Serialize)]
struct CandidatePlanSummary {
    plan_id: String,
    label: String,
    passed: bool,
    needs_controller: bool,
    peak_load: f64,
    mean_latency_ms: f64,
    min_soh: f64,
    crash_prob: f64,
    wasted_share: f64,
    effective_time_loss: f64,
    reasons: Vec<String>,
}

#[derive(Debug, Serialize)]
struct PlanReport {
    burst: bool,
    offline: bool,
    job_gpus: usize,
    fleet_size: usize,
    risk_model_auroc: f64,
    risk_model_ece: f64,
    pfc_ceiling: f64,
    selected_plan_id: String,
    selected_label: String,
    selected_passed_twin: bool,
    controller_ms: f64,
    candidates: Vec<CandidatePlanSummary>,
    site_impact: SiteImpact,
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
        nvml: cfg!(feature = "nvml"),
        cuda: cfg!(feature = "cuda"),
        full: cfg!(all(feature = "cli", feature = "cuda", feature = "nvml")),
    };

    let (telemetry_backend, telemetry_device_count) = match discover_telemetry(false, 0) {
        Ok(provider) => (provider.backend_name(), provider.device_count()),
        Err(_) => ("none", 0),
    };

    #[cfg(feature = "cuda")]
    let (cuda_devices, cuda_error) = match coreweir::silicon::device_count() {
        Ok(count) => {
            let mut list = Vec::with_capacity(count.max(0) as usize);
            let mut err_msg = None;
            for idx in 0..count {
                match coreweir::silicon::query_device_meta(idx) {
                    Ok(meta) => list.push(CudaDeviceSummary {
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
                    }),
                    Err(e) => {
                        err_msg = Some(format!("device {idx}: {e}"));
                    }
                }
            }
            (list, err_msg)
        }
        Err(e) => (Vec::new(), Some(e.to_string())),
    };

    #[cfg(not(feature = "cuda"))]
    let (cuda_devices, cuda_error): (Vec<CudaDeviceSummary>, Option<String>) = (Vec::new(), None);

    let hint = if !features.cuda && !features.nvml {
        Some(
            "Running in CPU-only portable mode. On an NVIDIA GPU host, rebuild with `cargo run --release --features full -- doctor` to enable NVML telemetry and CUDA Green Contexts, or run `coreweir inspect --simulate 4` and `coreweir hierarchy` without a GPU."
                .to_string(),
        )
    } else if !features.cuda {
        Some(
            "CUDA support is disabled in this build. Rebuild with `--features full` to enable hardware SM partitioning and `coreweir bench`."
                .to_string(),
        )
    } else if !features.nvml {
        Some(
            "NVML telemetry is disabled in this build. Rebuild with `--features full` to enable live NVIDIA power/temperature monitoring."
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
        "Features:          cli={} nvml={} cuda={} full={}",
        report.features.cli, report.features.nvml, report.features.cuda, report.features.full
    );
    println!(
        "Telemetry backend: {} (devices: {})",
        report.telemetry_backend, report.telemetry_device_count
    );

    if report.features.cuda {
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
        println!("CUDA runtime:      disabled (compile with `--features cuda` or `--features full`)");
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

fn run_plan(burst: bool, offline: bool, job_gpus: usize, json: bool) -> ExitCode {
    let risk = match fit_default_risk_model() {
        Ok(r) => r,
        Err(e) => {
            eprintln!("SoH model training failed: {e}");
            return ExitCode::FAILURE;
        }
    };
    let fleet = match build_default_fleet(&risk) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("Fleet synthesis failed: {e}");
            return ExitCode::FAILURE;
        }
    };
    if job_gpus == 0 || job_gpus > fleet.len() {
        eprintln!(
            "Argument error: --job-gpus must be in 1..={} (got {job_gpus})",
            fleet.len()
        );
        return ExitCode::from(2);
    }

    let run = match run_controller(
        &fleet,
        burst,
        offline,
        job_gpus,
        DEFAULT_CRASH_LIMIT,
        DEFAULT_CKPT_MIN,
        COMM_SHARE,
    ) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("Safety-Twin controller failed: {e}");
            return ExitCode::FAILURE;
        }
    };

    let burst_routes = if burst {
        run.routes.clone()
    } else {
        match route_plans(true) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("Burst route evaluation failed: {e}");
                return ExitCode::FAILURE;
            }
        }
    };

    let assumptions = SiteAssumptions::default();
    let impact = match site_impact(&run, &burst_routes, &assumptions) {
        Ok(i) => i,
        Err(e) => {
            eprintln!("Site impact calculation failed: {e}");
            return ExitCode::FAILURE;
        }
    };

    let candidates: Vec<CandidatePlanSummary> = run
        .checks
        .iter()
        .map(|c| CandidatePlanSummary {
            plan_id: c.plan_id.clone(),
            label: c.label.clone(),
            passed: c.passed(),
            needs_controller: c.needs_controller,
            peak_load: c.route.peak_load,
            mean_latency_ms: c.route.mean_latency_ms,
            min_soh: c.placement.min_soh,
            crash_prob: c.placement.crash_prob,
            wasted_share: c.wasted_share,
            effective_time_loss: c.effective_time_loss,
            reasons: c.reasons.clone(),
        })
        .collect();

    let report = PlanReport {
        burst,
        offline,
        job_gpus,
        fleet_size: fleet.len(),
        risk_model_auroc: risk.auroc,
        risk_model_ece: risk.ece,
        pfc_ceiling: PFC_CEILING,
        selected_plan_id: run.selected.plan_id.clone(),
        selected_label: run.selected.label.clone(),
        selected_passed_twin: run.selected.passed(),
        controller_ms: run.total_ms,
        candidates,
        site_impact: impact,
    };

    if json {
        match serde_json::to_string_pretty(&report) {
            Ok(out) => println!("{out}"),
            Err(e) => {
                eprintln!("Failed to serialize plan report: {e}");
                return ExitCode::FAILURE;
            }
        }
        return ExitCode::SUCCESS;
    }

    println!(
        "CoreWeir L2+L3 Plan (burst={}, offline={}, job_gpus={}/{}, controller={:.2} ms)",
        report.burst, report.offline, report.job_gpus, report.fleet_size, report.controller_ms
    );
    println!(
        "SoH Risk Model: holdout AUROC={:.3}, 10-bin ECE={:.4}",
        report.risk_model_auroc, report.risk_model_ece
    );

    let header = format!(
        "{:<11} {:<6} {:>9} {:>9} {:>8} {:>8} {:>9} {:>9}",
        "Plan", "Twin", "PeakLoad", "Lat(ms)", "MinSoH", "Crash%", "Waste%", "EffLoss%"
    );
    println!("\n{header}");
    println!("{}", "-".repeat(header.len()));
    for c in &report.candidates {
        let marker = if c.plan_id == report.selected_plan_id {
            "*"
        } else {
            " "
        };
        let status = if c.passed { "PASS" } else { "FAIL" };
        println!(
            "{marker}{:<10} {:<6} {:>8.1}% {:>9.2} {:>7.1}% {:>7.1}% {:>8.2}% {:>8.2}%",
            c.plan_id,
            status,
            c.peak_load * 100.0,
            c.mean_latency_ms,
            c.min_soh,
            c.crash_prob * 100.0,
            c.wasted_share * 100.0,
            c.effective_time_loss * 100.0
        );
        for reason in &c.reasons {
            println!("    violation: {reason}");
        }
    }

    println!(
        "\nSelected verified plan: {} — {}",
        report.selected_plan_id, report.selected_label
    );
    println!(
        "Annualized Waste (Baseline -> CoreWeir): {:.2}% -> {:.2}% (net stalls {:.2}%->{:.2}%, rollbacks {:.2}%->{:.2}%, stragglers {:.2}%->{:.2}%)",
        report.site_impact.baseline_waste * 100.0,
        report.site_impact.new_waste * 100.0,
        report.site_impact.parts_baseline.network_stalls * 100.0,
        report.site_impact.parts_new.network_stalls * 100.0,
        report.site_impact.parts_baseline.crash_rollbacks * 100.0,
        report.site_impact.parts_new.crash_rollbacks * 100.0,
        report.site_impact.parts_baseline.thermal_stragglers * 100.0,
        report.site_impact.parts_new.thermal_stragglers * 100.0,
    );
    println!(
        "Yearly Site Savings (1024-GPU ref): {:.0} GPU-h | {:.1} MWh | {:.0} L water (+{:.0} L Nordic shift) | {:.0} EUR",
        report.site_impact.saved_gpu_h,
        report.site_impact.saved_mwh,
        report.site_impact.saved_water_l,
        report.site_impact.nordic_water_l,
        report.site_impact.saved_eur
    );

    ExitCode::SUCCESS
}

fn build_hierarchy_config(
    nodes: usize,
    gpus_per_node: usize,
    steps: usize,
    seeds: usize,
    seed: u64,
) -> HierarchyConfig {
    let mut cfg = HierarchyConfig {
        n_nodes: nodes,
        gpus_per_node,
        steps,
        n_seeds: seeds,
        seed,
        ..HierarchyConfig::default()
    };

    if steps != HierarchyConfig::default().steps {
        let burst_start = (steps / 6).min(steps.saturating_sub(1));
        let burst_end = ((steps * 2) / 3)
            .max(burst_start.saturating_add(1))
            .min(steps);
        let thermal_fault_step = (steps / 4).min(steps.saturating_sub(1));
        let offline_start = (steps / 2).min(steps.saturating_sub(1));
        let offline_end = ((steps * 2) / 3)
            .max(offline_start.saturating_add(1))
            .min(steps);
        cfg.burst_step_range = (burst_start, burst_end);
        cfg.thermal_fault_step = thermal_fault_step;
        cfg.offline_step_range = (offline_start, offline_end);
    }

    cfg
}

fn run_hierarchy(
    nodes: usize,
    gpus_per_node: usize,
    steps: usize,
    seeds: usize,
    seed: u64,
    json: bool,
) -> ExitCode {
    if nodes == 0 || gpus_per_node == 0 || steps == 0 || seeds == 0 {
        eprintln!(
            "Argument error: --nodes, --gpus-per-node, --steps, and --seeds must all be >= 1"
        );
        return ExitCode::from(2);
    }

    let cfg = build_hierarchy_config(nodes, gpus_per_node, steps, seeds, seed);
    let report = match run_hierarchy_benchmark(&cfg) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("Hierarchy benchmark failed: {e}");
            return ExitCode::FAILURE;
        }
    };

    if json {
        match serde_json::to_string_pretty(&report) {
            Ok(out) => println!("{out}"),
            Err(e) => {
                eprintln!("Failed to serialize hierarchy report: {e}");
                return ExitCode::FAILURE;
            }
        }
        return ExitCode::SUCCESS;
    }

    if report.is_simulated {
        println!("[SIMULATED] Deterministic physics & fleet model — not live GPU hardware.");
    }
    println!(
        "CoreWeir 4-Tier Hierarchical Benchmark ({} nodes x {} GPUs, {} steps, {} seeds, base_seed={})",
        cfg.n_nodes, cfg.gpus_per_node, cfg.steps, cfg.n_seeds, cfg.seed
    );

    let arms = [
        ("Baseline (OSPF+FF)", &report.baseline),
        ("StaticSplit (24u)", &report.ablation_static_split),
        ("HealthOnly (L2+LP)", &report.ablation_health_only),
        ("CoreWeir (4-Tier)", &report.coreweir),
    ];

    let header = format!(
        "{:<20} {:>19} {:>19} {:>17} {:>8} {:>7} {:>6} {:>6} {:>6}",
        "Arm",
        "eta_CW [95% CI]",
        "SLA% [95% CI]",
        "EffLoss% [95% CI]",
        "BGShort",
        "TwinRej",
        "Unsafe",
        "Failov",
        "Switch"
    );
    println!("\n{header}");
    println!("{}", "-".repeat(header.len()));
    for (name, m) in &arms {
        let eta_str = format!(
            "{:.2} [{:.2},{:.2}]",
            m.eta_cw, m.eta_cw_ci95[0], m.eta_cw_ci95[1]
        );
        let sla_str = format!(
            "{:.1} [{:.1},{:.1}]",
            m.mean_sla_compliance * 100.0,
            m.sla_compliance_ci95[0] * 100.0,
            m.sla_compliance_ci95[1] * 100.0
        );
        let loss_str = format!(
            "{:.2} [{:.2},{:.2}]",
            m.effective_time_loss * 100.0,
            m.effective_time_loss_ci95[0] * 100.0,
            m.effective_time_loss_ci95[1] * 100.0
        );
        println!(
            "{:<20} {:>19} {:>19} {:>17} {:>8.2} {:>7} {:>6} {:>6} {:>6}",
            name,
            eta_str,
            sla_str,
            loss_str,
            m.bg_shortfall,
            m.twin_rejections,
            m.unsafe_plans_executed,
            m.thermal_failover_events,
            m.partition_switches
        );
    }

    let c = &report.coreweir;
    println!(
        "\nCoreWeir vs Baseline:    eta_CW {:+.1}% [95% CI: {:+.1}%, {:+.1}%] | SLA {:+.1} pp | EffLoss {:+.2} pp",
        report.eta_cw_gain_pct,
        report.eta_cw_gain_pct_ci95[0],
        report.eta_cw_gain_pct_ci95[1],
        report.sla_gain_pct_pts,
        -report.effective_time_loss_reduction * 100.0
    );
    println!(
        "CoreWeir vs StaticSplit: eta_CW {:+.1}% | OfflineFallback={} steps | DVFS trim={} gpu-steps",
        report.eta_cw_vs_static_split_pct,
        c.offline_fallback_steps,
        c.power_cap_trim_steps
    );
    println!(
        "Site Impact (1024-GPU ref{}): {:.1} MWh/yr saved | {:.0} L water/yr (+{:.0} L Nordic shift) | {:.0} EUR/yr",
        if report.is_simulated {
            ", SIMULATED"
        } else {
            ""
        },
        report.site_impact.saved_mwh,
        report.site_impact.saved_water_l,
        report.site_impact.nordic_water_l,
        report.site_impact.saved_eur
    );
    println!(
        "Final L3 Site Budget: nominal={:.0} W | budget={:.0} W | sla_mult={:.2} | batch_shift={:.1}% | offline={}",
        report.final_site_budget.nominal_site_power_w,
        report.final_site_budget.site_power_budget_w,
        report.final_site_budget.sla_multiplier,
        report.final_site_budget.batch_shift_fraction * 100.0,
        report.final_site_budget.offline_mode
    );

    ExitCode::SUCCESS
}

#[cfg(all(feature = "cuda", feature = "nvml"))]
fn run_bench(args: BenchArgs) -> ExitCode {
    use coreweir::bench::{run_benchmark, BenchConfig, BenchRegime};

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

    println!(
        "Device: {} (sm_{}, {} SMs, {:.0} MB L2, {:.0} MB VRAM)",
        report.device.device_name,
        report.device.compute_capability.replace('.', ""),
        report.device.total_sms,
        report.device.l2_cache_mb,
        report.device.total_memory_mb
    );
    println!(
        "SM Partition Constraints: min={} SMs, coscheduled_alignment={} SMs | bg_ring_depth={} | arrivals={}",
        report.device.min_partition_size,
        report.device.coscheduled_alignment,
        report.bg_ring_depth,
        report.arrival_mode
    );
    println!(
        "Pre-allocated GreenContextPool ({} states) in {:.2} ms | Energy meters: {:?}",
        report.pool_labels.len(),
        report.pool_init_ms,
        report.energy_sources_observed
    );
    if let Some(p) = &report.nway_split_probe {
        println!(
            "3-way Green Context probe {:?} -> actual={:?}, observed_smids={:?}, disjoint={}, exact={} ({:.2} ms)",
            p.requested_sms,
            p.actual_sms,
            p.observed_smid_counts,
            p.pairwise_disjoint,
            p.exact_sm_coverage,
            p.probe_ms
        );
    }

    println!(
        "\n=== CoreWeir Steady-State Silicon Benchmark (ABBA rounds = {}) ===",
        report.rounds
    );
    for (regime, conds) in &report.summary {
        let sb = &report.solos[regime];
        println!(
            "\n[{regime}] (solo p50={:.3} ms, solo p99={:.3} ms, SLA={:.3} ms / {:.0} kCyc, SM={:.0} MHz, period={:.3} ms)",
            sb.solo_p50_ms,
            sb.solo_p99_ms,
            sb.sla_ms,
            sb.sla_kcycles,
            sb.mean_sm_clock_mhz,
            sb.target_period_ms
        );
        if !sb.sub_regime_sla_ms.is_empty() {
            let parts: Vec<String> = sb
                .sub_regime_sla_ms
                .iter()
                .map(|(k, v)| {
                    let kc = sb.sub_regime_sla_kcycles.get(k).copied().unwrap_or(0.0);
                    format!("{k}={v:.3} ms ({kc:.0} kCyc)")
                })
                .collect();
            println!("  Per-sub-regime solo SLAs: {}", parts.join(" | "));
        }
        let mut ordered_labels: Vec<&str> = report
            .pool_labels
            .iter()
            .map(String::as_str)
            .filter(|l| conds.contains_key(*l))
            .collect();
        for key in conds.keys() {
            if !ordered_labels.contains(&key.as_str()) {
                ordered_labels.push(key.as_str());
            }
        }

        let header = format!(
            "{:<18} {:>7} {:>6} {:>8} {:>8} {:>9} {:>9} {:>6} {:>9} {:>14} {:>6} {:>6} {:>5} {:>5} {:>10}",
            "Condition",
            "SM(U/B)",
            "N",
            "p50(ms)",
            "p99(ms)",
            "p50kCyc",
            "p99kCyc",
            "SLA%",
            "Off op/s",
            "BG Rate",
            "BG%",
            "P(W)",
            "SM",
            "Mem%",
            "Eta_CW(U/J)"
        );
        println!("{header}");
        println!("{}", "-".repeat(header.len()));
        for label in &ordered_labels {
            if let Some(m) = conds.get(*label) {
                let sm_str = format!("{}/{}", m.urgent_sms, m.background_sms);
                let bg_str = format!("{:.2} {}", m.bg_throughput, m.bg_throughput_unit);
                let bg_ret = m
                    .bg_throughput_retention_pct
                    .map_or_else(|| "   -".to_string(), |r| format!("{r:5.1}%"));
                let sw_note = match m.adaptive_switches_median {
                    Some(sw) => format!("  [sw={sw:.1}]"),
                    None => String::new(),
                };
                println!(
                    "{:<18} {:>7} {:>6} {:>8.3} {:>8.3} {:>9.0} {:>9.0} {:>5.1}% {:>9.1} {:>14} {:>6} {:>6.1} {:>5.0} {:>4.0}% {:>10.2}{}",
                    label,
                    sm_str,
                    m.total_urgent_samples,
                    m.urgent_p50_ms,
                    m.urgent_p99_ms,
                    m.urgent_p50_kcycles,
                    m.urgent_p99_kcycles,
                    100.0 * m.sla_compliance_rate,
                    m.urgent_offered_ops_s,
                    bg_str,
                    bg_ret,
                    m.mean_power_w,
                    m.mean_sm_clock_mhz,
                    m.mean_mem_util_pct,
                    m.eta_cw,
                    sw_note
                );
            }
        }
        println!("  Note: Eta_CW = SLA-compliant urgent completions / J at fixed offered arrival rate; evaluate alongside BG Rate, BG%, and P(W).");

        let has_breakdown = ordered_labels
            .iter()
            .filter_map(|l| conds.get(*l))
            .any(|m| !m.sub_regime_breakdown.is_empty());
        if has_breakdown {
            println!("  Sub-regime breakdown (each sample scored against its own solo SLA):");
            for label in &ordered_labels {
                if let Some(m) = conds.get(*label) {
                    if !m.sub_regime_breakdown.is_empty() {
                        let bits: Vec<String> = m
                            .sub_regime_breakdown
                            .iter()
                            .map(|(k, s)| {
                                format!(
                                    "{k}: n={} p50={:.3}ms p99={:.3}ms SLA={:.1}%",
                                    s.n_samples,
                                    s.p50_ms,
                                    s.p99_ms,
                                    100.0 * s.sla_compliance_rate
                                )
                            })
                            .collect();
                        println!("    {:<17} {}", label, bits.join(" | "));
                    }
                }
            }
        }

        if let Some(paired) = report.paired_abba.get(regime) {
            println!(
                "  Paired ABBA deltas vs unpartitioned (n={} rounds, median | mean +/- SE, Student-t 95% CI):",
                report.rounds
            );
            for label in &ordered_labels {
                if let Some(p) = paired.get(*label) {
                    println!(
                        "    {:<17} dp50={:+.3} ms ({:+.3}+/-{:.3}) | dp99={:+.3} ms [{:+.3}, {:+.3}] | p99_cyc={:.3}x | d_eta={:+.2} [{:+.2}, {:+.2}] U/J",
                        p.condition,
                        p.p50_delta_ms.median,
                        p.p50_delta_ms.mean,
                        p.p50_delta_ms.se,
                        p.p99_delta_ms.median,
                        p.p99_delta_ms.ci95_low,
                        p.p99_delta_ms.ci95_high,
                        p.p99_kcycles_ratio.median,
                        p.eta_cw_delta.median,
                        p.eta_cw_delta.ci95_low,
                        p.eta_cw_delta.ci95_high
                    );
                }
            }
        }

        if let Some(vs_static) = report.paired_abba_vs_static.get(regime) {
            let prereg = report.preregistered_static_split.as_deref().unwrap_or("");
            println!(
                "  Paired ABBA deltas: adaptive_roofline minus static splits (* = pre-registered primary comparator, n={} rounds):",
                report.rounds
            );
            for label in &ordered_labels {
                if let Some(p) = vs_static.get(*label) {
                    let star = if p.condition == prereg { "*" } else { " " };
                    println!(
                        "   {star}{:<17} dp50={:+.3} ms | dp99={:+.3} ms [{:+.3}, {:+.3}] | p99_cyc={:.3}x | d_eta={:+.2} [{:+.2}, {:+.2}] U/J",
                        p.condition,
                        p.p50_delta_ms.median,
                        p.p99_delta_ms.median,
                        p.p99_delta_ms.ci95_low,
                        p.p99_delta_ms.ci95_high,
                        p.p99_kcycles_ratio.median,
                        p.eta_cw_delta.median,
                        p.eta_cw_delta.ci95_low,
                        p.eta_cw_delta.ci95_high
                    );
                }
            }
        }
    }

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
        Commands::Plan {
            burst,
            offline,
            job_gpus,
            json,
        } => run_plan(burst, offline, job_gpus, json),
        Commands::Hierarchy {
            nodes,
            gpus_per_node,
            steps,
            seeds,
            seed,
            json,
        } => run_hierarchy(nodes, gpus_per_node, steps, seeds, seed, json),
        Commands::Bench(args) => run_bench(args),
    }
}
