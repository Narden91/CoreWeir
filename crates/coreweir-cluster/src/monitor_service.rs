//! Live cluster plan evaluation and HTTP monitor handler services (`POST /api/plan`, `POST /api/hierarchy`).

use std::fs;
use std::path::Path;
use std::time::Duration;

use serde::{Deserialize, Serialize};

use coreweir::error::{CoreWeirError, Result};
use coreweir::monitor::ClusterMonitorHandler;
use coreweir::os_telemetry::{probe_loopback_fabric, OsHostSnapshot, OsTelemetryProvider};
use coreweir::telemetry::discover_telemetry;

use crate::federation::poll_and_build_federated_cluster;
use crate::hierarchy::{
    run_live_hierarchy_benchmark, LiveHierarchyConfig, LiveHierarchyReport,
};
use crate::impact::{site_impact, SiteAssumptions, SiteImpact};
use crate::placement::DEFAULT_CKPT_MIN;
use crate::routing::{route_plans_for_graph, Graph, COMM_SHARE, PFC_CEILING};
use crate::soh::{GpuRecord, RiskModel};
use crate::twin::{run_controller, run_fabric_only_controller, ControllerRun, PlanCheck};

const DEFAULT_CRASH_LIMIT: f64 = 0.35;

/// JSON request payload for `POST /api/plan`.
#[derive(Debug, Clone, Deserialize)]
pub struct PlanRequest {
    /// Evaluate burst fabric demand and 50% degraded primary fabric lane.
    #[serde(default)]
    pub burst: bool,
    /// Test loss of centralized controller link (triggers local WCMP offline fallback).
    #[serde(default)]
    pub offline: bool,
    /// Number of GPUs requested for the training job.
    #[serde(default = "default_job_gpus")]
    pub job_gpus: usize,
    /// Optional path to a JSON fabric topology file overriding live OS NIC/loopback discovery.
    #[serde(default)]
    pub topology_path: Option<String>,
}

fn default_job_gpus() -> usize {
    64
}

/// Summary of one candidate plan evaluated by the Safety-Twin for monitor responses.
#[derive(Debug, Clone, Serialize)]
pub struct MonitorPlanCheckSummary {
    pub plan_id: String,
    pub label: String,
    pub passed: bool,
    pub needs_controller: bool,
    pub peak_load: f64,
    pub mean_latency_ms: f64,
    pub min_soh: f64,
    pub n_below_soh: usize,
    pub crash_prob: f64,
    pub wasted_share: f64,
    pub effective_time_loss: f64,
    pub reasons: Vec<String>,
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

/// Per-edge baseline vs selected flow/utilization comparison in `MonitorPlanResponse`.
#[derive(Debug, Clone, Serialize)]
pub struct FabricEdgeLoad {
    pub edge: String,
    pub capacity_gbps: f64,
    pub latency_ms: f64,
    pub baseline_flow_gbps: f64,
    pub baseline_load_pct: f64,
    pub selected_flow_gbps: f64,
    pub selected_load_pct: f64,
}

/// JSON response payload returned by `POST /api/plan`.
#[derive(Debug, Clone, Serialize)]
pub struct MonitorPlanResponse {
    pub fabric_source: String,
    pub fleet_source: String,
    pub burst: bool,
    pub offline: bool,
    pub job_gpus: usize,
    pub fleet_size: usize,
    pub controller_ms: f64,
    pub auroc_holdout: Option<f64>,
    pub ece_holdout: Option<f64>,
    pub pfc_ceiling: f64,
    pub selected: MonitorPlanCheckSummary,
    pub checks: Vec<MonitorPlanCheckSummary>,
    pub edge_loads: Vec<FabricEdgeLoad>,
    pub site_impact: SiteImpact,
}

/// JSON request payload for `POST /api/hierarchy`.
#[derive(Debug, Clone, Deserialize)]
pub struct HierarchyRequest {
    #[serde(default = "default_workers")]
    pub workers: usize,
    #[serde(default = "default_rounds")]
    pub rounds: usize,
    #[serde(default = "default_window_s")]
    pub window_s: f64,
    /// Optional CUDA device ordinal override; defaults to the monitor's configured `--device-index`.
    #[serde(default)]
    pub device_index: Option<i32>,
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

/// Complete live L2+L3 evaluation output shared by CLI `plan` and HTTP `POST /api/plan`.
#[derive(Debug, Clone)]
pub struct EvaluatedPlan {
    pub fabric_source: String,
    pub fleet_source: String,
    pub os_host: OsHostSnapshot,
    pub fleet_size: usize,
    pub job_gpus: usize,
    pub risk: RiskModel,
    pub graph: Graph,
    pub run: ControllerRun,
    pub impact: SiteImpact,
}

/// Summary row for a single candidate plan in CLI `plan --json` reports.
#[derive(Debug, Clone, Serialize)]
pub struct CandidatePlanSummary {
    pub plan_id: String,
    pub label: String,
    pub passed: bool,
    pub needs_controller: bool,
    pub peak_load: f64,
    pub mean_latency_ms: f64,
    pub min_soh: f64,
    pub crash_prob: f64,
    pub wasted_share: f64,
    pub effective_time_loss: f64,
    pub reasons: Vec<String>,
}

/// Machine-readable report emitted by `coreweir-cluster plan --json`.
#[derive(Debug, Clone, Serialize)]
pub struct PlanReport {
    pub fabric_source: String,
    pub fleet_source: String,
    pub gpu_count: usize,
    pub burst: bool,
    pub offline: bool,
    pub job_gpus: usize,
    pub fleet_size: usize,
    pub risk_model_auroc: Option<f64>,
    pub risk_model_ece: Option<f64>,
    pub pfc_ceiling: f64,
    pub selected_plan_id: String,
    pub selected_label: String,
    pub selected_passed_twin: bool,
    pub controller_ms: f64,
    pub os_host: OsHostSnapshot,
    pub candidates: Vec<CandidatePlanSummary>,
    pub site_impact: SiteImpact,
}

impl EvaluatedPlan {
    /// Converts this evaluated plan into a serializable [`PlanReport`].
    #[must_use]
    pub fn into_plan_report(self, burst: bool, offline: bool) -> PlanReport {
        let candidates = self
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

        PlanReport {
            fabric_source: self.fabric_source,
            fleet_source: self.fleet_source,
            gpu_count: self.fleet_size,
            burst,
            offline,
            job_gpus: self.job_gpus,
            fleet_size: self.fleet_size,
            risk_model_auroc: self.risk.auroc_holdout,
            risk_model_ece: self.risk.ece_holdout,
            pfc_ceiling: PFC_CEILING,
            selected_plan_id: self.run.selected.plan_id.clone(),
            selected_label: self.run.selected.label.clone(),
            selected_passed_twin: self.run.selected.passed(),
            controller_ms: self.run.total_ms,
            os_host: self.os_host,
            candidates,
            site_impact: self.impact,
        }
    }
}

/// Evaluates live fabric routing, GPU `SoH` placement, Safety-Twin verification, and site impact
/// over local OS/GPU telemetry or federated TCP peer nodes.
pub fn evaluate_live_plan(
    burst: bool,
    offline: bool,
    requested_job_gpus: Option<usize>,
    topology_path: Option<&str>,
    labeled_soh_path: Option<&Path>,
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
        let fed =
            poll_and_build_federated_cluster(peers, &risk, burst, Duration::from_secs(5))?;
        let (s, d) = fed.graph.default_endpoints()?;
        let (b_graph, b_demand) = if burst {
            let dem = fed.graph.calibrated_burst_demand(s);
            (fed.graph.clone(), dem)
        } else {
            fed.graph.prepare_burst(s)?
        };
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
        let (burst_graph, burst_demand) = graph.prepare_burst(src)?;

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

fn validate_http_topology_path(raw: &str) -> Result<()> {
    use std::path::Component;

    let path = Path::new(raw);
    if path.is_absolute() {
        return Err(CoreWeirError::Routing(
            "HTTP topology_path must be a relative .json path inside the workspace".to_string(),
        ));
    }
    if !path
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("json"))
    {
        return Err(CoreWeirError::Routing(
            "HTTP topology_path must have a .json extension".to_string(),
        ));
    }
    for comp in path.components() {
        match comp {
            Component::Normal(_) | Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(CoreWeirError::Routing(
                    "HTTP topology_path cannot escape the workspace root".to_string(),
                ));
            }
        }
    }
    let cwd = std::env::current_dir()?.canonicalize()?;
    let resolved = cwd.join(path).canonicalize()?;
    if !resolved.starts_with(&cwd) {
        return Err(CoreWeirError::Routing(
            "HTTP topology_path resolves outside the workspace root".to_string(),
        ));
    }
    Ok(())
}

/// Parses a `POST /api/plan` JSON body and returns a [`MonitorPlanResponse`].
pub fn handle_plan_request(body: &[u8]) -> Result<MonitorPlanResponse> {
    let req: PlanRequest = if body.is_empty() {
        PlanRequest {
            burst: false,
            offline: false,
            job_gpus: default_job_gpus(),
            topology_path: None,
        }
    } else {
        serde_json::from_slice(body)?
    };
    if let Some(ref p) = req.topology_path {
        validate_http_topology_path(p)?;
    }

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

/// Parses a `POST /api/hierarchy` JSON body and executes [`run_live_hierarchy_benchmark`],
/// defaulting `device_index` to `default_device_index` and rejecting negative ordinals.
pub fn handle_hierarchy_request(
    body: &[u8],
    default_device_index: i32,
) -> Result<LiveHierarchyReport> {
    let req: HierarchyRequest = if body.is_empty() {
        HierarchyRequest {
            workers: default_workers(),
            rounds: default_rounds(),
            window_s: default_window_s(),
            device_index: None,
        }
    } else {
        serde_json::from_slice(body)?
    };
    let device_index = req.device_index.unwrap_or(default_device_index);
    if device_index < 0 {
        return Err(CoreWeirError::Hierarchy(format!(
            "device_index must be >= 0, got {device_index}"
        )));
    }
    let cfg = LiveHierarchyConfig {
        workers: req.workers,
        rounds: req.rounds,
        window_s: req.window_s,
        device_index,
    };
    run_live_hierarchy_benchmark(&cfg)
}

/// `ClusterMonitorHandler` implementation backed by live OS/GPU cluster evaluation and
/// the 4-tier hierarchy benchmark.
#[derive(Debug, Clone, Copy, Default)]
pub struct LiveClusterMonitor {
    /// Default CUDA device ordinal inherited from `--device-index` when omitted in requests.
    pub default_device_index: i32,
}

impl LiveClusterMonitor {
    /// Creates a [`LiveClusterMonitor`] with the configured default CUDA device ordinal.
    #[must_use]
    pub fn new(default_device_index: i32) -> Self {
        Self {
            default_device_index,
        }
    }
}

impl ClusterMonitorHandler for LiveClusterMonitor {
    fn handle_plan(&self, body: &[u8]) -> Result<Vec<u8>> {
        let resp = handle_plan_request(body)?;
        Ok(serde_json::to_vec(&resp)?)
    }

    fn handle_hierarchy(&self, body: &[u8]) -> Result<Vec<u8>> {
        let report = handle_hierarchy_request(body, self.default_device_index)?;
        Ok(serde_json::to_vec(&report)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
        assert!(matches!(err, CoreWeirError::TelemetryUnavailable(_)));
    }

    #[test]
    fn hierarchy_request_validates_negative_device_index_and_stores_default() {
        let monitor = LiveClusterMonitor::new(3);
        assert_eq!(monitor.default_device_index, 3);

        let err = handle_hierarchy_request(
            br#"{"workers":2,"rounds":1,"window_s":0.5,"device_index":-1}"#,
            monitor.default_device_index,
        )
        .expect_err("negative device_index must be rejected");
        assert!(matches!(err, CoreWeirError::Hierarchy(_)));

        let err_default = handle_hierarchy_request(b"{}", -2)
            .expect_err("negative default_device_index must be rejected");
        assert!(matches!(err_default, CoreWeirError::Hierarchy(_)));
    }

    #[test]
    fn http_plan_rejects_traversal_and_non_json_topology_paths() {
        for bad in [
            r#"{"topology_path":"../Cargo.toml"}"#,
            r#"{"topology_path":"/etc/passwd"}"#,
            r#"{"topology_path":"C:\\Windows\\win.ini"}"#,
            r#"{"topology_path":"Cargo.toml"}"#,
        ] {
            let err = handle_plan_request(bad.as_bytes())
                .expect_err("unsafe HTTP topology_path must be rejected");
            assert!(
                matches!(err, CoreWeirError::Routing(_)),
                "expected Routing error for {bad}, got {err:?}"
            );
        }
    }
}
