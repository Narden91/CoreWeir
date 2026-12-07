//! `[SIMULATED]` CLI for CoreWeir cluster & fabric simulation (`plan`, `hierarchy`, `monitor`).

use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;

use clap::{Parser, Subcommand};
use serde::{Deserialize, Serialize};

use coreweir::error::Result;
use coreweir::monitor::{serve_monitor_with_cluster, ClusterMonitorHandler, MonitorConfig};
use coreweir_cluster::hierarchy::{run_hierarchy_benchmark, HierarchyConfig, HierarchyReport};
use coreweir_cluster::impact::{site_impact, SiteAssumptions, SiteImpact};
use coreweir_cluster::placement::DEFAULT_CKPT_MIN;
use coreweir_cluster::routing::{build_fabric, route_plans, COMM_SHARE, PFC_CEILING};
use coreweir_cluster::soh::{build_default_fleet, fit_default_risk_model, SEED};
use coreweir_cluster::twin::{run_controller, PlanCheck};

const DEFAULT_CRASH_LIMIT: f64 = 0.35;

#[derive(Debug, Parser)]
#[command(
    name = "coreweir-cluster",
    version,
    about = "[SIMULATED] CoreWeir L1-L3 cluster, fabric routing, SoH, and Safety-Twin simulator"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// [SIMULATED] Run L2+L3 fabric routing, SoH placement, Safety-Twin verification, and site impact analysis.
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
    /// [SIMULATED] Run the 4-tier closed-loop hierarchical benchmark (Baseline vs Ablations vs CoreWeir).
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
    /// Start the local interactive HTTP/SSE monitoring dashboard with simulated cluster endpoints attached.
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
    is_simulated: bool,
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

#[derive(Debug, Deserialize)]
struct PlanRequest {
    #[serde(default)]
    burst: bool,
    #[serde(default)]
    offline: bool,
    #[serde(default = "default_job_gpus")]
    job_gpus: usize,
}

fn default_job_gpus() -> usize {
    64
}

#[derive(Debug, Serialize)]
struct MonitorPlanCheckSummary {
    plan_id: String,
    label: String,
    passed: bool,
    needs_controller: bool,
    peak_load: f64,
    mean_latency_ms: f64,
    min_soh: f64,
    n_below_soh: usize,
    crash_prob: f64,
    wasted_share: f64,
    effective_time_loss: f64,
    reasons: Vec<String>,
}

impl From<&PlanCheck> for MonitorPlanCheckSummary {
    fn from(c: &PlanCheck) -> Self {
        Self {
            plan_id: c.plan_id.clone(),
            label: c.label.clone(),
            passed: c.passed(),
            needs_controller: c.needs_controller,
            peak_load: c.route.peak_load,
            mean_latency_ms: c.route.mean_latency_ms,
            min_soh: c.placement.min_soh,
            n_below_soh: c.placement.n_below_soh,
            crash_prob: c.placement.crash_prob,
            wasted_share: c.wasted_share,
            effective_time_loss: c.effective_time_loss,
            reasons: c.reasons.clone(),
        }
    }
}

#[derive(Debug, Serialize)]
struct FabricEdgeLoad {
    edge: String,
    capacity_gbps: f64,
    latency_ms: f64,
    baseline_flow_gbps: f64,
    baseline_load_pct: f64,
    selected_flow_gbps: f64,
    selected_load_pct: f64,
}

#[derive(Debug, Serialize)]
struct MonitorPlanResponse {
    is_simulated: bool,
    burst: bool,
    offline: bool,
    job_gpus: usize,
    fleet_size: usize,
    controller_ms: f64,
    auroc_holdout: f64,
    ece_holdout: f64,
    pfc_ceiling: f64,
    selected: MonitorPlanCheckSummary,
    checks: Vec<MonitorPlanCheckSummary>,
    edge_loads: Vec<FabricEdgeLoad>,
    site_impact: SiteImpact,
}

#[derive(Debug, Deserialize)]
struct HierarchyRequest {
    #[serde(default = "default_nodes")]
    nodes: usize,
    #[serde(default = "default_gpus_per_node")]
    gpus_per_node: usize,
    #[serde(default = "default_steps")]
    steps: usize,
    #[serde(default = "default_seeds")]
    seeds: usize,
    #[serde(default = "default_seed")]
    seed: u64,
}

fn default_nodes() -> usize {
    4
}
fn default_gpus_per_node() -> usize {
    4
}
fn default_steps() -> usize {
    24
}
fn default_seeds() -> usize {
    5
}
fn default_seed() -> u64 {
    SEED
}

fn handle_plan_request(body: &[u8]) -> Result<MonitorPlanResponse> {
    let req: PlanRequest = if body.is_empty() {
        PlanRequest {
            burst: false,
            offline: false,
            job_gpus: 64,
        }
    } else {
        serde_json::from_slice(body)?
    };
    let risk = fit_default_risk_model()?;
    let fleet = build_default_fleet(&risk)?;
    let job_gpus = req.job_gpus.clamp(1, fleet.gpus.len());
    let run = run_controller(
        &fleet.gpus,
        req.burst,
        req.offline,
        job_gpus,
        DEFAULT_CRASH_LIMIT,
        DEFAULT_CKPT_MIN,
        COMM_SHARE,
    )?;
    let burst_routes = if req.burst {
        run.routes.clone()
    } else {
        route_plans(true)?
    };
    let impact = site_impact(&run, &burst_routes, &SiteAssumptions::default())?;
    let graph = build_fabric(req.burst);
    let edge_loads: Vec<FabricEdgeLoad> = graph
        .edges()
        .iter()
        .map(|e| {
            let id = e.id();
            let from = graph.node_name(e.from).unwrap_or("?");
            let to = graph.node_name(e.to).unwrap_or("?");
            let base_f = run.baseline.route.flows_gbps.get(&id).copied().unwrap_or(0.0);
            let base_l = run.baseline.route.loads.get(&id).copied().unwrap_or(0.0) * 100.0;
            let sel_f = run.selected.route.flows_gbps.get(&id).copied().unwrap_or(0.0);
            let sel_l = run.selected.route.loads.get(&id).copied().unwrap_or(0.0) * 100.0;
            FabricEdgeLoad {
                edge: format!("{from} -> {to}"),
                capacity_gbps: e.capacity_gbps,
                latency_ms: e.latency_ms,
                baseline_flow_gbps: base_f,
                baseline_load_pct: base_l,
                selected_flow_gbps: sel_f,
                selected_load_pct: sel_l,
            }
        })
        .collect();
    Ok(MonitorPlanResponse {
        is_simulated: true,
        burst: req.burst,
        offline: req.offline,
        job_gpus,
        fleet_size: fleet.gpus.len(),
        controller_ms: run.total_ms,
        auroc_holdout: risk.auroc,
        ece_holdout: risk.ece,
        pfc_ceiling: PFC_CEILING,
        selected: MonitorPlanCheckSummary::from(&run.selected),
        checks: run.checks.iter().map(MonitorPlanCheckSummary::from).collect(),
        edge_loads,
        site_impact: impact,
    })
}

fn handle_hierarchy_request(body: &[u8]) -> Result<HierarchyReport> {
    let req: HierarchyRequest = if body.is_empty() {
        HierarchyRequest {
            nodes: default_nodes(),
            gpus_per_node: default_gpus_per_node(),
            steps: default_steps(),
            seeds: default_seeds(),
            seed: default_seed(),
        }
    } else {
        serde_json::from_slice(body)?
    };
    let cfg = HierarchyConfig {
        n_nodes: req.nodes.clamp(1, 8),
        gpus_per_node: req.gpus_per_node.clamp(1, 8),
        steps: req.steps.clamp(4, 80),
        n_seeds: req.seeds.clamp(1, 20),
        seed: req.seed,
        ..HierarchyConfig::default()
    };
    run_hierarchy_benchmark(&cfg)
}

struct SimulatedClusterMonitor;

impl ClusterMonitorHandler for SimulatedClusterMonitor {
    fn handle_plan(&self, body: &[u8]) -> Result<Vec<u8>> {
        let resp = handle_plan_request(body)?;
        Ok(serde_json::to_vec(&resp)?)
    }

    fn handle_hierarchy(&self, body: &[u8]) -> Result<Vec<u8>> {
        let report = handle_hierarchy_request(body)?;
        Ok(serde_json::to_vec(&report)?)
    }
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
        is_simulated: true,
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

    println!("[SIMULATED] Deterministic fabric & fleet model — not live cluster hardware.");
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
        "Yearly Site Savings (1024-GPU ref, SIMULATED): {:.0} GPU-h | {:.1} MWh | {:.0} L water (+{:.0} L Nordic shift) | {:.0} EUR",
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

fn main() -> ExitCode {
    let cli = Cli::parse();
    match cli.command {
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
        Commands::Monitor {
            bind,
            interval_ms,
            simulate,
            bench_json,
        } => {
            let cfg = MonitorConfig {
                bind_addr: bind,
                interval_ms,
                simulate_gpus: simulate,
                bench_json_path: bench_json,
            };
            let cluster = Arc::new(SimulatedClusterMonitor);
            match serve_monitor_with_cluster(&cfg, Some(cluster)) {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simulated_cluster_monitor_handlers_return_valid_json() {
        let handler = SimulatedClusterMonitor;
        let plan_bytes = handler
            .handle_plan(br#"{"burst":true,"offline":false,"job_gpus":64}"#)
            .expect("handle_plan");
        let plan: serde_json::Value = serde_json::from_slice(&plan_bytes).unwrap();
        assert_eq!(plan["is_simulated"], true);
        assert_eq!(plan["selected"]["plan_id"], "coreweir");
        assert_eq!(plan["selected"]["passed"], true);
        assert_eq!(plan["edge_loads"].as_array().unwrap().len(), 9);

        let hier_bytes = handler
            .handle_hierarchy(br#"{"nodes":2,"gpus_per_node":2,"steps":8,"seeds":2}"#)
            .expect("handle_hierarchy");
        let hier: serde_json::Value = serde_json::from_slice(&hier_bytes).unwrap();
        assert_eq!(hier["is_simulated"], true);
    }
}
