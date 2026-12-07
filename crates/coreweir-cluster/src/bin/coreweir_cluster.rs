//! CLI for CoreWeir live cluster & fabric control (`plan`, `hierarchy`, `monitor`).

use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Duration;

use clap::{Parser, Subcommand};
use serde::{Deserialize, Serialize};

use coreweir::error::Result;
use coreweir::monitor::{serve_monitor_with_cluster, ClusterMonitorHandler, MonitorConfig};
use coreweir::os_telemetry::{probe_loopback_fabric, OsHostSnapshot, OsTelemetryProvider};
use coreweir::telemetry::discover_telemetry;
use coreweir_cluster::federation::{
    poll_and_build_federated_cluster, push_policy_to_peer, serve_node_agent, NodeAgentConfig,
    NodePolicyDirective,
};
use coreweir_cluster::hierarchy::{
    run_live_hierarchy_benchmark, LiveHierarchyConfig, LiveHierarchyReport,
};
use coreweir_cluster::impact::{site_impact, SiteAssumptions, SiteImpact};
use coreweir_cluster::placement::DEFAULT_CKPT_MIN;
use coreweir_cluster::routing::{route_plans_for_graph, Graph, COMM_SHARE, PFC_CEILING};
use coreweir_cluster::soh::{GpuRecord, RiskModel};
use coreweir_cluster::twin::{run_controller, run_fabric_only_controller, ControllerRun, PlanCheck};

const DEFAULT_CRASH_LIMIT: f64 = 0.35;

#[derive(Debug, Parser)]
#[command(
    name = "coreweir-cluster",
    version,
    about = "CoreWeir L1-L3 live hardware/OS cluster, fabric routing, SoH, and Safety-Twin CLI",
    long_about = "Cross-layer L1-L3 fabric routing, State-of-Health (SoH), Safety-Twin verification,\nand live 4-tier closed-loop GPU/OS control (`plan`, `hierarchy`, `monitor`).",
    after_help = "Examples:\n  coreweir-cluster plan --burst\n  coreweir-cluster plan --burst --offline --json\n  coreweir-cluster hierarchy --workers 2 --rounds 2 --window-s 0.8\n  coreweir-cluster monitor"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Run L2+L3 fabric routing, SoH placement, Safety-Twin verification, and site impact over live OS/GPU telemetry.
    #[command(
        long_about = "Evaluate OSPF, WCMP, and CoreWeir lexicographic LP routing together with\nmeasured NVML GPU SoH placement (or OS-only fabric routing when no GPU is present),\nSafety-Twin checks, and annualized site impact.",
        after_help = "Examples:\n  coreweir-cluster plan --burst\n  coreweir-cluster plan --burst --offline --json"
    )]
    Plan {
        /// Evaluate burst fabric demand and 50% degraded primary fabric lane.
        #[arg(long)]
        burst: bool,
        /// Test loss of centralized controller link (triggers local WCMP offline fallback).
        #[arg(long)]
        offline: bool,
        /// Number of GPUs requested for the training job (defaults to local GPU count).
        #[arg(long, value_name = "K")]
        job_gpus: Option<usize>,
        /// Optional JSON fabric topology file overriding live OS NIC/loopback discovery.
        #[arg(long, value_name = "PATH")]
        topology: Option<PathBuf>,
        /// Optional JSON-lines file of labeled GPU records to fit RiskModel (uses calibrated_prior if omitted).
        #[arg(long, value_name = "PATH")]
        labeled_soh: Option<PathBuf>,
        /// Optional comma-separated peer node agent addresses (e.g. `127.0.0.1:7881,127.0.0.1:7882`) for live multi-node TCP federation.
        #[arg(long, value_delimiter = ',', value_name = "HOST:PORT")]
        peers: Vec<String>,
        /// Push the verified Safety-Twin policy directive back to every polled peer agent via `POST /api/node/policy`.
        #[arg(long)]
        push_policy: bool,
        /// Output machine-readable JSON.
        #[arg(long)]
        json: bool,
    },
    /// Run a live multi-node HTTP/TCP telemetry & policy node agent (`GET /api/node/health`, `POST /api/node/policy`).
    #[command(
        long_about = "Start a zero-dependency HTTP/TCP node agent serving live NVML/OS/loopback telemetry\nand accepting verified Safety-Twin policy directives from `coreweir-cluster plan --peers`.",
        after_help = "Examples:\n  coreweir-cluster agent --bind 127.0.0.1:7881 --node-id node-a\n  coreweir-cluster plan --burst --peers 127.0.0.1:7881,127.0.0.1:7882 --push-policy"
    )]
    Agent {
        /// TCP address to bind the node agent listener (default: 127.0.0.1:7881).
        #[arg(long, default_value = "127.0.0.1:7881")]
        bind: String,
        /// Logical node identifier advertised in `/api/node/health` (default: node-0).
        #[arg(long, default_value = "node-0")]
        node_id: String,
    },
    /// Run the live 4-tier closed-loop hierarchical benchmark on physical GPU(s) and OS telemetry.
    #[command(
        long_about = "Execute the live 4-tier closed-loop benchmark comparing Baseline (OSPF+FF),\nStaticSplit, HealthOnly, and CoreWeir (L0-L3) across real GPU/Green-Context\nworkers, NVML power telemetry, and OS/loopback fabric measurements.",
        after_help = "Examples:\n  coreweir-cluster hierarchy --workers 2 --rounds 2 --window-s 0.8\n  coreweir-cluster hierarchy --workers 2 --rounds 3 --json"
    )]
    Hierarchy {
        /// Number of GPU or Green-Context workers (1..=8).
        #[arg(long, default_value_t = 2, value_name = "W")]
        workers: usize,
        /// Number of paired comparison rounds (1..=20).
        #[arg(long, default_value_t = 2, value_name = "R")]
        rounds: usize,
        /// Kernel window duration per arm per round in seconds (0.1..=30.0).
        #[arg(long, default_value_t = 0.8, value_name = "S")]
        window_s: f64,
        /// Base CUDA device ordinal on single-GPU hosts.
        #[arg(long, default_value_t = 0, value_name = "DEV")]
        device_index: i32,
        /// Output machine-readable JSON.
        #[arg(long)]
        json: bool,
    },
    /// Start the local live HTTP/SSE monitoring dashboard with cluster & fabric endpoints attached.
    #[command(
        long_about = "Start the local pure-Rust HTTP/SSE monitoring dashboard with live L1-L3\ncluster endpoints (`/api/plan`, `/api/hierarchy`) attached.",
        after_help = "Examples:\n  coreweir-cluster monitor\n  coreweir-cluster monitor --bind 127.0.0.1:7879 --interval-ms 500"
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
        device_index: i32,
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
    fabric_source: String,
    fleet_source: String,
    gpu_count: usize,
    burst: bool,
    offline: bool,
    job_gpus: usize,
    fleet_size: usize,
    risk_model_auroc: Option<f64>,
    risk_model_ece: Option<f64>,
    pfc_ceiling: f64,
    selected_plan_id: String,
    selected_label: String,
    selected_passed_twin: bool,
    controller_ms: f64,
    os_host: OsHostSnapshot,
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
    #[serde(default)]
    topology_path: Option<String>,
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
    fabric_source: String,
    fleet_source: String,
    burst: bool,
    offline: bool,
    job_gpus: usize,
    fleet_size: usize,
    controller_ms: f64,
    auroc_holdout: Option<f64>,
    ece_holdout: Option<f64>,
    pfc_ceiling: f64,
    selected: MonitorPlanCheckSummary,
    checks: Vec<MonitorPlanCheckSummary>,
    edge_loads: Vec<FabricEdgeLoad>,
    site_impact: SiteImpact,
}

#[derive(Debug, Deserialize)]
struct HierarchyRequest {
    #[serde(default = "default_workers")]
    workers: usize,
    #[serde(default = "default_rounds")]
    rounds: usize,
    #[serde(default = "default_window_s")]
    window_s: f64,
}

fn default_workers() -> usize {
    2
}
fn default_rounds() -> usize {
    2
}
fn default_window_s() -> f64 {
    0.8
}

struct EvaluatedPlan {
    fabric_source: String,
    fleet_source: String,
    os_host: OsHostSnapshot,
    fleet_size: usize,
    job_gpus: usize,
    risk: RiskModel,
    graph: Graph,
    run: ControllerRun,
    impact: SiteImpact,
}

fn evaluate_live_plan(
    burst: bool,
    offline: bool,
    requested_job_gpus: Option<usize>,
    topology_path: Option<&str>,
    labeled_soh_path: Option<&PathBuf>,
    peers: &[String],
) -> Result<EvaluatedPlan> {
    let risk = match labeled_soh_path {
        Some(p) => RiskModel::fit_from_jsonl(p)?,
        None => RiskModel::calibrated_prior(),
    };

    let (
        graph,
        burst_graph,
        burst_demand,
        fabric_source,
        os_host,
        fleet,
        fleet_source,
        power_samples,
        demand_gbps,
        src,
        dst,
    ) = if !peers.is_empty() {
            let fed = poll_and_build_federated_cluster(
                peers,
                &risk,
                burst,
                Duration::from_secs(5),
            )?;
            let (s, d) = fed.graph.default_endpoints()?;
            let mut b_graph = fed.graph.clone();
            if !burst {
                let _ = b_graph.degrade_lowest_latency_lane(s, 0.5);
            }
            let b_total = b_graph.total_egress_capacity_gbps(s).max(0.5);
            let b_max_edge = b_graph.max_egress_edge_capacity_gbps(s).max(0.2);
            let b_demand = (b_max_edge * 1.10).min(b_total * 0.72).max(0.2);
            let host = fed.peers[0].health.host.clone();
            let mut pws = Vec::new();
            for peer in &fed.peers {
                for g in &peer.health.gpus {
                    if let Some(pw) = g.snapshot.power_w {
                        pws.push(pw);
                    }
                }
            }
            let fab_src = format!("tcp_federated ({} peers)", fed.peers.len());
            let fl_src = if fed.fleet.is_empty() {
                format!("tcp_federated_os_only ({} peers)", fed.peers.len())
            } else {
                format!(
                    "tcp_federated_nvml ({} peers, {} GPU)",
                    fed.peers.len(),
                    fed.fleet.len()
                )
            };
            (
                fed.graph,
                b_graph,
                b_demand,
                fab_src,
                host,
                fed.fleet,
                fl_src,
                pws,
                fed.demand_gbps,
                s,
                d,
            )
        } else {
            let os_prov = OsTelemetryProvider::new()?;
            let os_host = os_prov.snapshot()?;
            let loopback = probe_loopback_fabric(128 * 1024, 15)?;

            let (mut graph, fabric_source) = match topology_path {
                Some(p) => {
                    let text = fs::read_to_string(p)?;
                    (Graph::from_json(&text)?, format!("json_topology:{p}"))
                }
                None => (
                    Graph::from_measured_host_fabric(&os_host.nics, &loopback, 1.0)?,
                    "os_nic_loopback_measured".to_string(),
                ),
            };
            let (src, dst) = graph.default_endpoints()?;

            let mut burst_graph = graph.clone();
            let _ = burst_graph.degrade_lowest_latency_lane(src, 0.5);
            let burst_total = burst_graph.total_egress_capacity_gbps(src).max(0.5);
            let burst_max_edge = burst_graph.max_egress_edge_capacity_gbps(src).max(0.2);
            let burst_demand = (burst_max_edge * 1.10).min(burst_total * 0.72).max(0.2);

            if burst {
                graph = burst_graph.clone();
            }
            let demand_gbps = if burst {
                burst_demand
            } else {
                (graph.total_egress_capacity_gbps(src) * 0.40).max(0.2)
            };

            let mut fleet = Vec::new();
            let mut power_samples = Vec::new();
            let fleet_source = match discover_telemetry() {
                Ok(prov) if prov.device_count() > 0 => {
                    for idx in 0..prov.device_count() {
                        let caps = prov.device_capabilities(idx)?;
                        let snap = prov.snapshot(idx)?;
                        if let Some(pw) = snap.power_w {
                            power_samples.push(pw);
                        }
                        fleet.push(GpuRecord::from_measured_telemetry_with_model(
                            idx as usize,
                            &caps,
                            &snap,
                            &os_host,
                            0.0,
                            1.0,
                            &risk,
                        )?);
                    }
                    format!("{}_os_measured ({} GPU)", prov.backend_name(), fleet.len())
                }
                _ => "os_host_only_no_gpu".to_string(),
            };
            (
                graph,
                burst_graph,
                burst_demand,
                fabric_source,
                os_host,
                fleet,
                fleet_source,
                power_samples,
                demand_gbps,
                src,
                dst,
            )
        };

    let fleet_size = fleet.len();
    let job_gpus = if fleet_size > 0 {
        requested_job_gpus.unwrap_or(fleet_size).clamp(1, fleet_size)
    } else {
        0
    };

    let run = if fleet_size > 0 {
        run_controller(
            &graph,
            src,
            dst,
            demand_gbps,
            &fleet,
            burst,
            offline,
            job_gpus,
            DEFAULT_CRASH_LIMIT,
            DEFAULT_CKPT_MIN,
            COMM_SHARE,
        )?
    } else {
        run_fabric_only_controller(
            &graph,
            src,
            dst,
            demand_gbps,
            burst,
            offline,
            DEFAULT_CRASH_LIMIT,
            COMM_SHARE,
        )?
    };

    let burst_routes = if burst {
        run.routes.clone()
    } else {
        let (bs, bd) = burst_graph.default_endpoints()?;
        route_plans_for_graph(&burst_graph, bs, bd, burst_demand)?
    };

    let mean_power_w = if power_samples.is_empty() {
        None
    } else {
        Some(power_samples.iter().sum::<f64>() / (power_samples.len() as f64))
    };
    let assumptions = SiteAssumptions::from_measured_node(mean_power_w, 1.2, 1024);
    let impact = site_impact(&run, &burst_routes, &assumptions)?;

    Ok(EvaluatedPlan {
        fabric_source,
        fleet_source,
        os_host,
        fleet_size,
        job_gpus,
        risk,
        graph,
        run,
        impact,
    })
}

fn handle_plan_request(body: &[u8]) -> Result<MonitorPlanResponse> {
    let req: PlanRequest = if body.is_empty() {
        PlanRequest {
            burst: false,
            offline: false,
            job_gpus: 64,
            topology_path: None,
        }
    } else {
        serde_json::from_slice(body)?
    };

    let eval = evaluate_live_plan(
        req.burst,
        req.offline,
        Some(req.job_gpus),
        req.topology_path.as_deref(),
        None,
        &[],
    )?;

    let edge_loads: Vec<FabricEdgeLoad> = eval
        .graph
        .edges()
        .iter()
        .map(|e| {
            let id = e.id();
            let from = eval.graph.node_name(e.from).unwrap_or("?");
            let to = eval.graph.node_name(e.to).unwrap_or("?");
            let base_f = eval
                .run
                .baseline
                .route
                .flows_gbps
                .get(&id)
                .copied()
                .unwrap_or(0.0);
            let base_l = eval.run.baseline.route.loads.get(&id).copied().unwrap_or(0.0) * 100.0;
            let sel_f = eval
                .run
                .selected
                .route
                .flows_gbps
                .get(&id)
                .copied()
                .unwrap_or(0.0);
            let sel_l = eval.run.selected.route.loads.get(&id).copied().unwrap_or(0.0) * 100.0;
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
        fabric_source: eval.fabric_source,
        fleet_source: eval.fleet_source,
        burst: req.burst,
        offline: req.offline,
        job_gpus: eval.job_gpus,
        fleet_size: eval.fleet_size,
        controller_ms: eval.run.total_ms,
        auroc_holdout: eval.risk.auroc_holdout,
        ece_holdout: eval.risk.ece_holdout,
        pfc_ceiling: PFC_CEILING,
        selected: MonitorPlanCheckSummary::from(&eval.run.selected),
        checks: eval
            .run
            .checks
            .iter()
            .map(MonitorPlanCheckSummary::from)
            .collect(),
        edge_loads,
        site_impact: eval.impact,
    })
}

fn handle_hierarchy_request(body: &[u8]) -> Result<LiveHierarchyReport> {
    let req: HierarchyRequest = if body.is_empty() {
        HierarchyRequest {
            workers: default_workers(),
            rounds: default_rounds(),
            window_s: default_window_s(),
        }
    } else {
        serde_json::from_slice(body)?
    };
    let cfg = LiveHierarchyConfig {
        workers: req.workers,
        rounds: req.rounds,
        window_s: req.window_s,
        device_index: 0,
    };
    run_live_hierarchy_benchmark(&cfg)
}

struct LiveClusterMonitor;

impl ClusterMonitorHandler for LiveClusterMonitor {
    fn handle_plan(&self, body: &[u8]) -> Result<Vec<u8>> {
        let resp = handle_plan_request(body)?;
        Ok(serde_json::to_vec(&resp)?)
    }

    fn handle_hierarchy(&self, body: &[u8]) -> Result<Vec<u8>> {
        let report = handle_hierarchy_request(body)?;
        Ok(serde_json::to_vec(&report)?)
    }
}

fn run_plan(
    burst: bool,
    offline: bool,
    job_gpus: Option<usize>,
    topology: Option<PathBuf>,
    labeled_soh: Option<PathBuf>,
    peers: Vec<String>,
    push_policy: bool,
    json: bool,
) -> ExitCode {
    let topo_str = topology.as_ref().map(|p| p.to_string_lossy().into_owned());
    let eval = match evaluate_live_plan(
        burst,
        offline,
        job_gpus,
        topo_str.as_deref(),
        labeled_soh.as_ref(),
        &peers,
    ) {
        Ok(e) => e,
        Err(err) => {
            eprintln!("Plan evaluation failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    if push_policy && !peers.is_empty() {
        let directive = NodePolicyDirective {
            plan_id: eval.run.selected.plan_id.clone(),
            power_cap_w: None,
            urgent_sms_hint: None,
            max_fabric_load: eval.run.selected.route.peak_load.max(0.01),
        };
        for peer in &peers {
            match push_policy_to_peer(peer, &directive, Duration::from_secs(5)) {
                Ok(ack) if !json => {
                    println!(
                        "Pushed policy '{}' -> {} (node={}, caps_applied={})",
                        ack.plan_id, peer, ack.node_id, ack.power_caps_applied
                    );
                }
                Ok(_) => {}
                Err(err) => {
                    eprintln!("Policy push failed for peer '{peer}': {err}");
                    return ExitCode::FAILURE;
                }
            }
        }
    }

    let candidates: Vec<CandidatePlanSummary> = eval
        .run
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
        fabric_source: eval.fabric_source,
        fleet_source: eval.fleet_source,
        gpu_count: eval.fleet_size,
        burst,
        offline,
        job_gpus: eval.job_gpus,
        fleet_size: eval.fleet_size,
        risk_model_auroc: eval.risk.auroc_holdout,
        risk_model_ece: eval.risk.ece_holdout,
        pfc_ceiling: PFC_CEILING,
        selected_plan_id: eval.run.selected.plan_id.clone(),
        selected_label: eval.run.selected.label.clone(),
        selected_passed_twin: eval.run.selected.passed(),
        controller_ms: eval.run.total_ms,
        os_host: eval.os_host,
        candidates,
        site_impact: eval.impact,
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
        "CoreWeir Live L2+L3 Plan (fabric={}, fleet={}, burst={}, offline={}, job_gpus={}/{}, controller={:.2} ms)",
        report.fabric_source,
        report.fleet_source,
        report.burst,
        report.offline,
        report.job_gpus,
        report.fleet_size,
        report.controller_ms
    );
    println!(
        "Host OS: CPU {:.1}% ({} CPUs) | RAM {:.1}% | active NICs: {}",
        report.os_host.cpu_util_pct,
        report.os_host.logical_cpus,
        report.os_host.ram_used_pct,
        report.os_host.nics.len()
    );
    match (report.risk_model_auroc, report.risk_model_ece) {
        (Some(auc), Some(ece)) => {
            println!("SoH Risk Model: holdout AUROC={auc:.3}, 10-bin ECE={ece:.4}")
        }
        _ => println!("SoH Risk Model: calibrated_prior (no holdout labels supplied)"),
    }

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
        "Reference {}-GPU Site Projection (measured_kw_per_gpu={}): {:.0} GPU-h | {:.1} MWh | {:.0} L water (+{:.0} L Nordic shift) | {:.0} EUR",
        report.site_impact.reference_gpus,
        report
            .site_impact
            .measured_kw_per_gpu
            .map_or_else(|| "analytical_default".to_string(), |k| format!("{k:.3} kW")),
        report.site_impact.saved_gpu_h,
        report.site_impact.saved_mwh,
        report.site_impact.saved_water_l,
        report.site_impact.nordic_water_l,
        report.site_impact.saved_eur
    );

    ExitCode::SUCCESS
}

fn run_hierarchy(
    workers: usize,
    rounds: usize,
    window_s: f64,
    device_index: i32,
    json: bool,
) -> ExitCode {
    let cfg = LiveHierarchyConfig {
        workers,
        rounds,
        window_s,
        device_index,
    };
    if let Err(err) = cfg.validate() {
        eprintln!("Argument error: {err}");
        return ExitCode::from(2);
    }

    let report = match run_live_hierarchy_benchmark(&cfg) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("Live hierarchy benchmark failed: {e}");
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

    println!(
        "CoreWeir Live 4-Tier Hierarchical Benchmark ({} | {} workers [{}], {} rounds x {:.1}s)",
        report.config.device_name,
        report.config.n_workers,
        report.config.hardware_mode,
        report.config.rounds,
        report.config.window_s
    );
    println!(
        "Host OS: CPU {:.1}% ({} CPUs) | RAM {:.1}% | Loopback p50 {:.3} ms ({:.2} Gbps)",
        report.os_host.cpu_util_pct,
        report.os_host.logical_cpus,
        report.os_host.ram_used_pct,
        report.loopback_fabric.rtt_p50_ms,
        report.loopback_fabric.throughput_gbps
    );

    let arms = [
        ("Baseline (OSPF+FF)", &report.baseline),
        ("StaticSplit", &report.ablation_static_split),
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
            topology,
            labeled_soh,
            peers,
            push_policy,
            json,
        } => run_plan(
            burst,
            offline,
            job_gpus,
            topology,
            labeled_soh,
            peers,
            push_policy,
            json,
        ),
        Commands::Agent { bind, node_id } => {
            let cfg = NodeAgentConfig { bind_addr: bind, node_id };
            match serve_node_agent(&cfg) {
                Ok(()) => ExitCode::SUCCESS,
                Err(err) => {
                    eprintln!("Node agent failed: {err}");
                    ExitCode::from(1)
                }
            }
        }
        Commands::Hierarchy {
            workers,
            rounds,
            window_s,
            device_index,
            json,
        } => run_hierarchy(workers, rounds, window_s, device_index, json),
        Commands::Monitor {
            bind,
            interval_ms,
            device_index,
            bench_json,
        } => {
            if device_index < 0 {
                eprintln!("Argument error: --device-index must be >= 0");
                return ExitCode::from(2);
            }
            let cfg = MonitorConfig {
                bind_addr: bind,
                interval_ms,
                device_index,
                bench_json_path: bench_json,
            };
            let cluster = Arc::new(LiveClusterMonitor);
            match serve_monitor_with_cluster(&cfg, Some(cluster)) {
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
    fn cli_preserves_subcommands_and_live_defaults() {
        let cli = Cli::try_parse_from(["coreweir-cluster", "plan", "--burst"]).unwrap();
        assert!(matches!(
            cli.command,
            Commands::Plan {
                burst: true,
                offline: false,
                job_gpus: None,
                topology: None,
                labeled_soh: None,
                peers,
                push_policy: false,
                json: false,
            } if peers.is_empty()
        ));

        let cli = Cli::try_parse_from(["coreweir-cluster", "hierarchy"]).unwrap();
        assert!(matches!(
            cli.command,
            Commands::Hierarchy {
                workers: 2,
                rounds: 2,
                window_s: 0.8,
                device_index: 0,
                json: false
            }
        ));

        let cli = Cli::try_parse_from(["coreweir-cluster", "monitor"]).unwrap();
        match cli.command {
            Commands::Monitor {
                bind,
                interval_ms,
                device_index,
                ..
            } => {
                assert_eq!(bind, "127.0.0.1:7878");
                assert_eq!(interval_ms, 1000);
                assert_eq!(device_index, 0);
            }
            _ => panic!("expected monitor"),
        }
    }

    #[cfg(any(target_os = "windows", target_os = "linux"))]
    #[test]
    fn plan_runs_on_live_os_telemetry_without_simulation() {
        let res = handle_plan_request(br#"{"burst":true,"offline":false,"job_gpus":64}"#)
            .expect("live OS/GPU plan request should succeed");
        assert!(!res.fabric_source.is_empty());
        assert!(!res.fleet_source.is_empty());
        assert!(!res.edge_loads.is_empty());
        assert!(res.selected.passed);
    }

    #[cfg(not(any(target_os = "windows", target_os = "linux")))]
    #[test]
    fn plan_reports_explicit_error_when_os_telemetry_unsupported() {
        let err = handle_plan_request(br#"{"burst":true,"offline":false,"job_gpus":64}"#)
            .expect_err("non-Windows/Linux host should return explicit TelemetryUnavailable error");
        assert!(matches!(
            err,
            coreweir::error::CoreWeirError::TelemetryUnavailable(_)
        ));
    }
}
