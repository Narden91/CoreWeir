//! Full 4-tier closed-loop hierarchical controller coupling Site (`L3`), Cluster (`L2`),
//! Multi-GPU Node (`L1`), and Silicon Roofline (`L0`) optimization.
//!
//! ### Timescale & Safety Architecture
//! - **Tier 3 — [`SitePolicy`] (`L3`):** Maps facility [`SiteAssumptions`] (power, WUE cooling
//!   intensity, Nordic hydro batch-shift capacity) and upward [`ClusterTelemetrySummary`] into a
//!   site-wide [`SiteBudget`].
//! - **Tier 2 — [`ClusterCoordinator`] (`L2`):** Bridges live per-GPU [`GpuSnapshot`] readings
//!   into heuristic [`GpuRecord`] health proxies via [`live_snapshot_to_gpu_record_smoothed`],
//!   solves $O(N^2)$ joint crash+straggler placement ([`place_min_waste`]) and two-pass
//!   lexicographic minimum-congestion routing ([`solve_min_congestion_routing`]), and gates
//!   every candidate through [`verify_plan`]. Cleanly enters autonomous `WCMP` + local-SoH
//!   fallback (`offline_fallback = true`) when the controller link is offline, and surfaces
//!   any rejected cycle explicitly via `Err(CoreWeirError::SafetyTwin)` (`twin_rejections`).
//! - **Tier 1 — [`NodeSupervisor`] (`L1`):** Supervises $M \ge 1$ GPUs on a node (each paired
//!   with a [`GpuPartitionBackend`] and an `L0` [`RooflineEtaController`]), conserves total
//!   node-level offered urgent and background load across healthy siblings, deduplicates hardware
//!   power-cap writes, and refuses simulated steps on non-simulated backends.
//! - **Tier 0 — [`RooflineEtaController`] (`L0`):** Sub-second primal-dual SM partition and
//!   DVFS power-cap controller with regime-epoch isolation.

use std::collections::BTreeSet;

use rand::rngs::ChaCha8Rng;
use rand::{RngExt, SeedableRng};
use serde::{Deserialize, Serialize};

use coreweir::backend::{
    GpuPartitionBackend, SimWorkloadKind, SimulatedGpuBackend, DEFAULT_SIM_URGENT_RATE_OPS_S,
};
use coreweir::error::{CoreWeirError, Result};
use crate::impact::{site_impact, SiteAssumptions, SiteImpact};
use coreweir::nvml::GpuSnapshot;
use crate::placement::{
    evaluate_placement, place_first_fit, place_min_waste, PlacementPlan, DEFAULT_CKPT_MIN,
    DEFAULT_HOURS, DEFAULT_RESTART_MIN,
};
use coreweir::roofline::{
    RooflineConfig, RooflineDecision, RooflineEtaController, RooflineObservation,
};
use crate::routing::{
    build_fabric, network_waste, ospf_route, route_plans, solve_min_congestion_routing,
    wcmp_route, RoutePlan, COMM_SHARE, DEMAND_BURST_GBPS, DEMAND_NORMAL_GBPS, DST_NODE, SRC_NODE,
};
use crate::soh::{
    fit_default_risk_model, throttle_slowdown, GpuFeatures, GpuRecord, RiskModel, SEED, SOH_MIN,
};
use coreweir::telemetry::TelemetryProvider;
use crate::twin::{run_controller, verify_plan};

/// Nominal simulated background throughput scale matching [`SimulatedGpuBackend`] (`ops/s` at 1.0 load).
const NOMINAL_BG_OPS_PER_S: f64 = 120.0;

/// Downward site-level power, SLA, carbon/water, and batch-shifting envelope emitted by `L3`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SiteBudget {
    /// Uncapped nominal facility + IT power envelope (`gpus * kw_per_gpu * 1000.0`) in Watts.
    pub nominal_site_power_w: f64,
    /// Active target site IT + facility power envelope in Watts.
    pub site_power_budget_w: f64,
    /// Multiplicative SLA tightness factor (`<= 1.0` tightens L0 latency targets under stress).
    pub sla_multiplier: f64,
    /// Composite carbon and evaporative water intensity weight in `[0.0, 1.0]`.
    pub carbon_weight: f64,
    /// Fraction of flexible batch training shifted off-site / deferred in `[0.0, 1.0]`.
    pub batch_shift_fraction: f64,
    /// `true` when centralized L2/L3 control link is unavailable.
    pub offline_mode: bool,
}

/// Upward cluster-wide efficiency, SLA, reliability, and safety summary consumed by `L3`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ClusterTelemetrySummary {
    /// Cumulative SLA-compliant urgent operations completed.
    pub total_useful_ops: u64,
    /// Cumulative GPU board energy consumed in Joules.
    pub total_energy_j: f64,
    /// Cluster-wide $\eta_{\mathrm{CW}} = \text{total\_useful\_ops} / \max(\text{total\_energy\_j}, 10^{-6})$.
    pub cluster_eta_cw: f64,
    /// Mean urgent SLA compliance fraction in `[0.0, 1.0]`.
    pub mean_sla_compliance: f64,
    /// Total active GPUs reporting telemetry.
    pub active_gpus: usize,
    /// Count of GPUs currently below [`SOH_MIN`] or thermally throttled.
    pub degraded_gpus: usize,
    /// Mean heuristic GPU State-of-Health score (`0..=100`).
    pub mean_soh: f64,
    /// Cumulative count of `L2` cycles rejected by the Safety-Twin (forcing safe hold).
    pub twin_rejections: usize,
    /// Cumulative count of unverified / invariant-violating plans executed (`0` under Safety-Twin).
    pub unsafe_plans_executed: usize,
}

impl Default for ClusterTelemetrySummary {
    fn default() -> Self {
        Self {
            total_useful_ops: 0,
            total_energy_j: 0.0,
            cluster_eta_cw: 0.0,
            mean_sla_compliance: 1.0,
            active_gpus: 0,
            degraded_gpus: 0,
            mean_soh: 98.0,
            twin_rejections: 0,
            unsafe_plans_executed: 0,
        }
    }
}

/// Tier 3 (`L3`) Site & Fleet Policy controller.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct SitePolicy {
    assumptions: SiteAssumptions,
}

impl SitePolicy {
    /// Creates a new `L3` site policy from [`SiteAssumptions`].
    #[must_use]
    pub fn new(assumptions: SiteAssumptions) -> Self {
        Self { assumptions }
    }

    /// Underlying facility assumptions.
    #[inline]
    #[must_use]
    pub fn assumptions(&self) -> &SiteAssumptions {
        &self.assumptions
    }

    /// Computes the downward [`SiteBudget`] from facility assumptions and upward cluster telemetry.
    #[must_use]
    pub fn compute_budget(
        &self,
        summary: &ClusterTelemetrySummary,
        offline_mode: bool,
    ) -> SiteBudget {
        let gpus_f = (self.assumptions.gpus.max(1)) as f64;
        let nominal_site_power_w = gpus_f * self.assumptions.kw_per_gpu.max(0.05) * 1000.0;

        let water_delta =
            (self.assumptions.wue_l_per_kwh - self.assumptions.nordic_wue_l_per_kwh).max(0.0);
        let water_intensity =
            (water_delta / self.assumptions.wue_l_per_kwh.max(0.1)).clamp(0.0, 1.0);

        let degraded_frac = if summary.active_gpus > 0 {
            (summary.degraded_gpus as f64) / (summary.active_gpus as f64)
        } else {
            0.0
        };
        let soh_deficit = ((92.0 - summary.mean_soh) / 20.0).clamp(0.0, 1.0);

        let carbon_weight =
            (0.25 + 0.45 * water_intensity + 0.30 * degraded_frac).clamp(0.0, 1.0);
        let batch_shift_fraction = (self.assumptions.nordic_shift_share
            + 0.25 * degraded_frac
            + 0.15 * soh_deficit)
            .clamp(0.0, 0.65);

        // Protect urgent SLAs first: never trim site power if SLA compliance dips below 96%.
        let sla_healthy = summary.active_gpus == 0 || summary.mean_sla_compliance >= 0.96;
        let site_power_budget_w = if sla_healthy {
            nominal_site_power_w * (1.0 - 0.10 * batch_shift_fraction).clamp(0.84, 1.0)
        } else {
            nominal_site_power_w
        };

        let sla_multiplier = if summary.active_gpus > 0 && summary.mean_sla_compliance < 0.94 {
            0.94
        } else {
            1.0
        };

        SiteBudget {
            nominal_site_power_w,
            site_power_budget_w,
            sla_multiplier,
            carbon_weight,
            batch_shift_fraction,
            offline_mode,
        }
    }
}

/// Maps an instantaneous [`GpuSnapshot`] and cumulative wear estimate into a **heuristic `SoH`
/// proxy** [`GpuRecord`] using default single-tick throttle weight (`0.35`).
///
/// **Note on Scientific Interpretation:** Because [`GpuSnapshot`] provides instantaneous board
/// telemetry rather than longitudinal ECC/thermal-cycle logs, the resulting `p7` / `soh` fields
/// act as a bounded **heuristic health proxy** for online placement ranking rather than a
/// calibrated 7-day hardware survival probability. Prefer [`live_snapshot_to_gpu_record_smoothed`]
/// when longitudinal throttle EWMA state is available so single transient ticks do not trigger
/// cluster-wide GPU draining.
pub fn live_snapshot_to_gpu_record(
    gpu_id: usize,
    node_id: usize,
    snap: &GpuSnapshot,
    risk_model: &RiskModel,
    wear_est: f64,
) -> Result<GpuRecord> {
    let inst_throttle = if snap.is_thermal_throttled() {
        0.35
    } else {
        0.0
    };
    live_snapshot_to_gpu_record_smoothed(gpu_id, node_id, snap, risk_model, wear_est, inst_throttle)
}

/// Maps a [`GpuSnapshot`], cumulative `wear_est` in `[0, 1]`, and EWMA-smoothed thermal-throttle
/// duty cycle `ewma_throttle_frac` in `[0, 1]` into a **heuristic `SoH` proxy** [`GpuRecord`].
///
/// Smoothing `ewma_throttle_frac` enforces timescale separation: `L0`/`L1` react immediately to
/// a single throttled window locally, whereas `L2` cluster placement only drains a healthy GPU
/// once thermal throttling persists across multiple windows.
pub fn live_snapshot_to_gpu_record_smoothed(
    gpu_id: usize,
    node_id: usize,
    snap: &GpuSnapshot,
    risk_model: &RiskModel,
    wear_est: f64,
    ewma_throttle_frac: f64,
) -> Result<GpuRecord> {
    let w = if wear_est.is_finite() {
        wear_est.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let smooth_th = if ewma_throttle_frac.is_finite() {
        ewma_throttle_frac.clamp(0.0, 1.0)
    } else {
        0.0
    };

    let live_headroom = snap
        .thermal_headroom_c()
        .unwrap_or_else(|| (24.0 - 22.0 * w).max(0.0))
        .max(0.0);

    // Heuristic thermal-stress proxy: 1 transient tick (`smooth_th = 0.35`) stays ~0.24 (< 0.54
    // SOH_MIN boundary), whereas sustained throttling (`smooth_th >= 0.55` with low headroom)
    // crosses ~0.64 to trigger L2 draining cleanly.
    let headroom_penalty = if smooth_th >= 0.50 && live_headroom < 4.0 {
        0.24 * ((4.0 - live_headroom) / 4.0)
    } else {
        0.0
    };
    let proxy_wear = w.max((0.68 * smooth_th + headroom_penalty).clamp(0.0, 0.90));
    let throttle_bonus = 8.0 * smooth_th + if snap.is_power_throttled() { 0.5 } else { 0.0 };

    let features = GpuFeatures {
        thermal_cycles_k: (2.0 + 18.0 * proxy_wear).max(0.0),
        temp_headroom_c: live_headroom,
        ecc_rate_log: (0.5 + 4.0 * proxy_wear).max(0.0),
        throttle_events_7d: (1.0 + 14.0 * proxy_wear + throttle_bonus).max(0.0),
        age_months: (6.0 + 36.0 * w).max(1.0),
    };

    let p7 = risk_model.predict_proba(&features)?;
    let soh = 100.0 * (1.0 - p7);
    let slowdown = throttle_slowdown(live_headroom);
    let true_fault_p7 = 1.0 / (1.0 + (5.5 - 7.0 * w).exp());

    Ok(GpuRecord {
        gpu_id,
        node: node_id,
        slot: gpu_id % 8,
        name: format!("N{node_id:02}-G{gpu_id:03}"),
        features,
        true_fault_p7,
        p7,
        soh,
        slowdown,
    })
}

/// Verified downward directive emitted by [`ClusterCoordinator`] (`L2`) to [`NodeSupervisor`] (`L1`).
#[derive(Debug, Clone)]
pub struct ClusterDirective {
    /// Winning Safety-Twin plan identifier (`"coreweir"`, `"coreweir_elastic"`, or `"offline"`).
    pub selected_plan_id: String,
    /// Verified fabric routing plan (`LP` online, `WCMP` offline).
    pub route: RoutePlan,
    /// Verified `SoH`- and straggler-aware GPU placement plan.
    pub placement: PlacementPlan,
    /// `true` iff [`verify_plan`] passed all Safety-Twin invariants.
    pub verified_by_twin: bool,
    /// Per-GPU urgent latency SLA target in milliseconds.
    pub per_gpu_sla_ms: f64,
    /// Optional per-GPU board power budget ceiling in Watts.
    pub per_gpu_power_cap_w: Option<f64>,
    /// Global GPU IDs marked for background drain due to sustained low `SoH` or severe slowdown.
    pub draining_gpu_ids: Vec<usize>,
    /// `true` when operating in autonomous local-node fallback (`WCMP` + local `SoH`).
    pub offline_fallback: bool,
}

/// Tier 2 (`L2`) Cluster, Fabric & Safety-Twin Coordinator.
#[derive(Debug, Clone)]
pub struct ClusterCoordinator {
    risk_model: RiskModel,
    base_sla_ms: f64,
    nominal_gpu_power_w: f64,
    crash_limit: f64,
    ckpt_min: f64,
    comm_share: f64,
    cached_healthy_idx: Option<Vec<usize>>,
}

impl ClusterCoordinator {
    /// Creates a new `L2` cluster coordinator with a fitted [`RiskModel`].
    pub fn new(
        risk_model: RiskModel,
        base_sla_ms: f64,
        nominal_gpu_power_w: f64,
        crash_limit: f64,
    ) -> Result<Self> {
        if !base_sla_ms.is_finite() || base_sla_ms <= 0.0 {
            return Err(CoreWeirError::Hierarchy(format!(
                "base_sla_ms must be finite and > 0, got {base_sla_ms}"
            )));
        }
        if !nominal_gpu_power_w.is_finite() || nominal_gpu_power_w <= 0.0 {
            return Err(CoreWeirError::Hierarchy(format!(
                "nominal_gpu_power_w must be finite and > 0, got {nominal_gpu_power_w}"
            )));
        }
        if !crash_limit.is_finite() || !(0.0..=1.0).contains(&crash_limit) {
            return Err(CoreWeirError::Hierarchy(format!(
                "crash_limit must be in [0, 1], got {crash_limit}"
            )));
        }
        Ok(Self {
            risk_model,
            base_sla_ms,
            nominal_gpu_power_w,
            crash_limit,
            ckpt_min: DEFAULT_CKPT_MIN,
            comm_share: COMM_SHARE,
            cached_healthy_idx: None,
        })
    }

    /// Reference to the fitted `L2` [`RiskModel`].
    #[inline]
    #[must_use]
    pub fn risk_model(&self) -> &RiskModel {
        &self.risk_model
    }

    /// Builds a heuristic [`GpuRecord`] fleet from `(node_id, snapshot, wear_est)` tuples.
    pub fn build_live_fleet(&self, observations: &[(usize, GpuSnapshot, f64)]) -> Result<Vec<GpuRecord>> {
        let mut fleet = Vec::with_capacity(observations.len());
        for (gpu_id, (node_id, snap, wear)) in observations.iter().enumerate() {
            fleet.push(live_snapshot_to_gpu_record(
                gpu_id,
                *node_id,
                snap,
                &self.risk_model,
                *wear,
            )?);
        }
        Ok(fleet)
    }

    /// Builds a heuristic [`GpuRecord`] fleet using EWMA-smoothed throttle fractions
    /// `(node_id, snapshot, wear_est, ewma_throttle_frac)`.
    pub fn build_live_fleet_smoothed(
        &self,
        observations: &[(usize, GpuSnapshot, f64, f64)],
    ) -> Result<Vec<GpuRecord>> {
        let mut fleet = Vec::with_capacity(observations.len());
        for (gpu_id, &(node_id, ref snap, wear, ewma_th)) in observations.iter().enumerate() {
            fleet.push(live_snapshot_to_gpu_record_smoothed(
                gpu_id,
                node_id,
                snap,
                &self.risk_model,
                wear,
                ewma_th,
            )?);
        }
        Ok(fleet)
    }

    /// Solves placement + routing on the exact fabric demand (`DEMAND_NORMAL_GBPS` /
    /// `DEMAND_BURST_GBPS`) and enforces Safety-Twin verification before emitting a
    /// [`ClusterDirective`].
    ///
    /// Returns `Err(CoreWeirError::SafetyTwin)` if no candidate plan passes [`verify_plan`].
    pub fn compute_directive(
        &mut self,
        fleet: &[GpuRecord],
        site_budget: &SiteBudget,
        _site_gpus: usize,
        burst: bool,
        job_gpus: usize,
    ) -> Result<ClusterDirective> {
        if fleet.is_empty() {
            return Err(CoreWeirError::Hierarchy(
                "cannot coordinate an empty GPU fleet".to_string(),
            ));
        }
        let requested_k = job_gpus.clamp(1, fleet.len());

        let draining_gpu_ids: Vec<usize> = fleet
            .iter()
            .filter(|g| g.soh < SOH_MIN || g.slowdown > 1.18)
            .map(|g| g.gpu_id)
            .collect();

        let graph = build_fabric(burst);
        let src = graph.node_id(SRC_NODE)?;
        let dst = graph.node_id(DST_NODE)?;
        // Identical routed fabric demand across all policies (no policy-specific demand discount).
        let demand = if burst {
            DEMAND_BURST_GBPS
        } else {
            DEMAND_NORMAL_GBPS
        };

        let offline = site_budget.offline_mode;
        let route = if offline {
            wcmp_route(&graph, demand)?
        } else {
            solve_min_congestion_routing(
                &graph,
                src,
                dst,
                demand,
                "lp",
                "LP multi-path split (microlp)",
            )?
        };

        let n_healthy = fleet.iter().filter(|g| g.soh >= SOH_MIN).count();
        let mut candidate_ks = vec![requested_k];
        if n_healthy >= 1 && n_healthy < requested_k {
            candidate_ks.push(n_healthy);
        }

        let mut verified_plan = None;
        for &k_try in &candidate_ks {
            let idx = if offline {
                if let Some(cached) = &self.cached_healthy_idx {
                    let valid_cached = cached.len() == k_try
                        && cached
                            .iter()
                            .all(|&i| i < fleet.len() && fleet[i].soh >= SOH_MIN);
                    if valid_cached {
                        cached.clone()
                    } else {
                        place_min_waste(fleet, k_try, self.ckpt_min, DEFAULT_RESTART_MIN)?
                    }
                } else {
                    place_min_waste(fleet, k_try, self.ckpt_min, DEFAULT_RESTART_MIN)?
                }
            } else {
                place_min_waste(fleet, k_try, self.ckpt_min, DEFAULT_RESTART_MIN)?
            };

            let (plan_id, label, needs_ctrl) = if offline {
                (
                    "offline",
                    "CoreWeir offline: local WCMP + autonomous SoH guard",
                    false,
                )
            } else if k_try == requested_k {
                ("coreweir", "CoreWeir: LP split + SoH-aware placement", true)
            } else {
                (
                    "coreweir_elastic",
                    "CoreWeir elastic: LP split + healthy-subset placement",
                    true,
                )
            };

            let placement = evaluate_placement(
                fleet,
                &idx,
                plan_id,
                label,
                DEFAULT_HOURS,
                self.ckpt_min,
                DEFAULT_RESTART_MIN,
            )?;

            let check = verify_plan(
                plan_id,
                label,
                route.clone(),
                placement,
                needs_ctrl,
                offline,
                self.crash_limit,
                self.comm_share,
            )?;

            if check.passed() {
                if !offline {
                    self.cached_healthy_idx = Some(check.placement.gpu_idx.clone());
                }
                verified_plan = Some(check);
                break;
            }
        }

        let check = verified_plan.ok_or_else(|| {
            CoreWeirError::SafetyTwin(
                "ClusterCoordinator rejected all candidate plans under Safety-Twin invariants"
                    .to_string(),
            )
        })?;

        let site_trim_ratio = (site_budget.site_power_budget_w
            / site_budget.nominal_site_power_w.max(1.0))
        .clamp(0.80, 1.0);
        let per_gpu_power_cap_w = Some(self.nominal_gpu_power_w * site_trim_ratio);
        let per_gpu_sla_ms = (self.base_sla_ms * site_budget.sla_multiplier).max(0.05);

        let verified_by_twin = check.passed();

        Ok(ClusterDirective {
            selected_plan_id: check.plan_id,
            route: check.route,
            placement: check.placement,
            verified_by_twin,
            per_gpu_sla_ms,
            per_gpu_power_cap_w,
            draining_gpu_ids,
            offline_fallback: offline,
        })
    }
}

/// Live kernel timing window supplied per GPU to [`NodeSupervisor::step_live`].
#[derive(Debug, Clone)]
pub struct LiveGpuWindow {
    /// Measured urgent kernel latencies in milliseconds.
    pub latencies_ms: Vec<f64>,
    /// Completed urgent operations in this window.
    pub urgent_ops_completed: u64,
    /// Completed background throughput progress in this window.
    pub bg_progress: f64,
    /// Measured window energy in Joules (`None` estimates `power_w * duration_s` from snapshot).
    pub energy_j: Option<f64>,
    /// Window duration in seconds (`> 0`).
    pub duration_s: f64,
}

/// Upward telemetry and load-distribution summary emitted by a single [`NodeSupervisor`] (`L1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NodeTelemetrySummary {
    /// Node index.
    pub node_id: usize,
    /// Global GPU IDs managed by this node.
    pub gpu_ids: Vec<usize>,
    /// Latest [`GpuSnapshot`] per GPU slot.
    pub snapshots: Vec<GpuSnapshot>,
    /// Latest heuristic `SoH` score (`0..=100`) per GPU slot.
    pub soh_scores: Vec<f64>,
    /// Window SLA compliance fraction (`0..=1`) per GPU slot.
    pub sla_compliance: Vec<f64>,
    /// Normalized composite urgent dispatch weights summing to `1.0` across node GPUs.
    pub dispatch_weights: Vec<f64>,
    /// Conserved per-GPU offered background load multipliers (`sum <= num_gpus`).
    pub bg_allocations: Vec<f64>,
    /// SLA-compliant urgent operations completed across this node in the window.
    pub useful_ops: u64,
    /// Background throughput progress completed across this node in the window.
    pub bg_ops: f64,
    /// Uncompleted / shed offered background throughput units in the window (`>= 0`).
    pub bg_shortfall: f64,
    /// Total node GPU energy consumed in the window (Joules).
    pub energy_j: f64,
    /// Node-level $\eta_{\mathrm{CW}}$ for this window.
    pub node_eta_cw: f64,
    /// Count of node GPUs currently below [`SOH_MIN`] or thermally throttled.
    pub degraded_gpus: usize,
    /// Background load migration / shedding failover events triggered in this step.
    pub failover_events: usize,
}

/// Full per-step report returned by [`NodeSupervisor::step_live`] and [`NodeSupervisor::step_simulated`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NodeStepReport {
    /// `true` iff any backend or telemetry provider in this step is simulated rather than physical silicon.
    pub is_simulated: bool,
    /// Aggregated upward node summary for `L2`/`L3`.
    pub summary: NodeTelemetrySummary,
    /// Per-GPU `L0` [`RooflineDecision`] records emitted in this step.
    pub l0_decisions: Vec<RooflineDecision>,
}

enum ManagedBackend {
    Dynamic(Box<dyn GpuPartitionBackend>),
    Simulated(SimulatedGpuBackend),
}

impl ManagedBackend {
    fn as_backend(&self) -> &dyn GpuPartitionBackend {
        match self {
            Self::Dynamic(b) => b.as_ref(),
            Self::Simulated(s) => s,
        }
    }

    fn as_backend_mut(&mut self) -> &mut dyn GpuPartitionBackend {
        match self {
            Self::Dynamic(b) => b.as_mut(),
            Self::Simulated(s) => s,
        }
    }
}

struct NodeGpuSlot {
    gpu_id: usize,
    backend: ManagedBackend,
    l0: RooflineEtaController,
    wear_est: f64,
    ewma_throttle: f64,
    last_soh: f64,
    last_headroom_c: f64,
    last_throttled: bool,
    last_sla_compliance: f64,
    draining: bool,
    dispatch_weight: f64,
    bg_allocation: f64,
    power_cap_supported: bool,
    applied_power_cap_w: Option<f64>,
}

/// Tier 1 (`L1`) Multi-GPU Node Supervisor coupling `L2` directives to per-GPU `L0` roofline controllers.
pub struct NodeSupervisor {
    node_id: usize,
    slots: Vec<NodeGpuSlot>,
    min_thermal_headroom_c: f64,
}

impl NodeSupervisor {
    /// Creates an `L1` supervisor managing $M \ge 1$ boxed [`GpuPartitionBackend`] instances.
    pub fn new(
        node_id: usize,
        base_gpu_id: usize,
        backends: Vec<Box<dyn GpuPartitionBackend>>,
        sla_ms: f64,
        l0_cfg: RooflineConfig,
    ) -> Result<Self> {
        if backends.is_empty() {
            return Err(CoreWeirError::Hierarchy(
                "NodeSupervisor requires at least 1 GPU backend".to_string(),
            ));
        }
        let m = backends.len();
        let uniform_w = 1.0 / (m as f64);
        let min_thermal_headroom_c = l0_cfg.min_thermal_headroom_c;
        let mut slots = Vec::with_capacity(m);
        for (idx, backend) in backends.into_iter().enumerate() {
            let power_cap_supported = backend.capabilities().supports_power_cap;
            let l0 = RooflineEtaController::new(sla_ms, l0_cfg.clone())?;
            slots.push(NodeGpuSlot {
                gpu_id: base_gpu_id + idx,
                backend: ManagedBackend::Dynamic(backend),
                l0,
                wear_est: 0.05,
                ewma_throttle: 0.0,
                last_soh: 98.0,
                last_headroom_c: 25.0,
                last_throttled: false,
                last_sla_compliance: 1.0,
                draining: false,
                dispatch_weight: uniform_w,
                bg_allocation: 1.0,
                power_cap_supported,
                applied_power_cap_w: None,
            });
        }
        Ok(Self {
            node_id,
            slots,
            min_thermal_headroom_c,
        })
    }

    /// Creates an `L1` supervisor managing $M \ge 1$ [`SimulatedGpuBackend`] instances for
    /// deterministic load-conserving closed-loop simulation and fault-injection benchmarks.
    pub fn new_simulated(
        node_id: usize,
        base_gpu_id: usize,
        backends: Vec<SimulatedGpuBackend>,
        sla_ms: f64,
        l0_cfg: RooflineConfig,
    ) -> Result<Self> {
        if backends.is_empty() {
            return Err(CoreWeirError::Hierarchy(
                "NodeSupervisor requires at least 1 SimulatedGpuBackend".to_string(),
            ));
        }
        let m = backends.len();
        let uniform_w = 1.0 / (m as f64);
        let min_thermal_headroom_c = l0_cfg.min_thermal_headroom_c;
        let mut slots = Vec::with_capacity(m);
        for (idx, sim) in backends.into_iter().enumerate() {
            let wear_est = sim.degradation();
            let power_cap_supported = sim.capabilities().supports_power_cap;
            let l0 = RooflineEtaController::new(sla_ms, l0_cfg.clone())?;
            slots.push(NodeGpuSlot {
                gpu_id: base_gpu_id + idx,
                backend: ManagedBackend::Simulated(sim),
                l0,
                wear_est,
                ewma_throttle: 0.0,
                last_soh: 98.0,
                last_headroom_c: 25.0,
                last_throttled: false,
                last_sla_compliance: 1.0,
                draining: false,
                dispatch_weight: uniform_w,
                bg_allocation: 1.0,
                power_cap_supported,
                applied_power_cap_w: None,
            });
        }
        Ok(Self {
            node_id,
            slots,
            min_thermal_headroom_c,
        })
    }

    /// Node index.
    #[inline]
    #[must_use]
    pub fn node_id(&self) -> usize {
        self.node_id
    }

    /// Number of GPUs managed on this node.
    #[inline]
    #[must_use]
    pub fn num_gpus(&self) -> usize {
        self.slots.len()
    }

    /// Smoothed thermal-throttle duty cycle per local GPU slot.
    pub fn ewma_throttle_fractions(&self) -> Vec<f64> {
        self.slots.iter().map(|s| s.ewma_throttle).collect()
    }

    /// Injects deterministic thermal stress and/or wear degradation onto local GPU `slot`.
    pub fn inject_fault(&mut self, slot: usize, extra_temp_c: f64, wear: f64) -> Result<()> {
        let num_gpus = self.slots.len();
        let node_id = self.node_id;
        let s = self.slots.get_mut(slot).ok_or_else(|| {
            CoreWeirError::Hierarchy(format!(
                "GPU slot {slot} out of bounds for node {node_id} (num_gpus={num_gpus})"
            ))
        })?;
        if wear.is_finite() {
            s.wear_est = wear.clamp(0.0, 1.0);
        }
        if let ManagedBackend::Simulated(sim) = &mut s.backend {
            sim.set_degradation(s.wear_est);
            sim.inject_thermal_stress(extra_temp_c);
        }
        Ok(())
    }

    /// Applies a verified downward [`ClusterDirective`] (`L2 -> L1 -> L0`), updating per-GPU
    /// SLA targets, power-cap ceilings, draining flags, and rebalance weights.
    pub fn apply_directive(&mut self, directive: &ClusterDirective) -> Result<()> {
        if !directive.verified_by_twin {
            return Err(CoreWeirError::SafetyTwin(
                "NodeSupervisor refused unverified ClusterDirective".to_string(),
            ));
        }
        let drain_set: BTreeSet<usize> = directive.draining_gpu_ids.iter().copied().collect();
        for slot in &mut self.slots {
            slot.draining = drain_set.contains(&slot.gpu_id);
            slot.l0.set_sla_ms(directive.per_gpu_sla_ms)?;
            if slot.power_cap_supported {
                slot.l0.set_power_budget_w(directive.per_gpu_power_cap_w);
            }
        }
        let _ = self.recompute_weights_and_bg_failover();
        Ok(())
    }

    /// Recomputes normalized urgent dispatch weights (`sum == 1.0`) and strictly conserves
    /// node background load (`sum(bg_allocation) <= M`), migrating background load off
    /// thermally throttled or degraded GPUs onto healthy siblings up to `1.85x` per sibling.
    fn recompute_weights_and_bg_failover(&mut self) -> usize {
        let m = self.slots.len();
        let mut raw_weights = Vec::with_capacity(m);
        let mut healthy_cap = Vec::with_capacity(m);
        let mut shed_demand = 0.0_f64;
        let mut failover_events = 0usize;

        for slot in &self.slots {
            let soh_factor = ((slot.last_soh - 50.0) / 50.0).clamp(0.05, 1.0);
            let therm_factor = if slot.last_throttled {
                0.08
            } else {
                (slot.last_headroom_c / 16.0).clamp(0.10, 1.0)
            };
            let sla_factor = slot.last_sla_compliance.clamp(0.20, 1.0);
            let drain_factor = if slot.draining || slot.last_soh < SOH_MIN {
                0.15
            } else {
                1.0
            };

            raw_weights.push(soh_factor * therm_factor * sla_factor * drain_factor);

            let unhealthy = slot.last_throttled
                || slot.last_headroom_c < self.min_thermal_headroom_c
                || slot.last_soh < SOH_MIN
                || slot.draining;
            if unhealthy {
                shed_demand += 1.0;
                failover_events += 1;
                healthy_cap.push(0.0);
            } else {
                healthy_cap.push(soh_factor * therm_factor);
            }
        }

        let w_sum: f64 = raw_weights.iter().sum();
        for (slot, &rw) in self.slots.iter_mut().zip(raw_weights.iter()) {
            slot.dispatch_weight = if w_sum > 1e-12 {
                rw / w_sum
            } else {
                1.0 / (m as f64)
            };
        }

        let healthy_sum: f64 = healthy_cap.iter().sum();
        for (slot, &hc) in self.slots.iter_mut().zip(healthy_cap.iter()) {
            if hc == 0.0 {
                slot.bg_allocation = 0.0;
            } else if shed_demand > 0.0 && healthy_sum > 1e-12 {
                let migrated = shed_demand * (hc / healthy_sum);
                slot.bg_allocation = (1.0 + migrated).min(1.85);
            } else {
                slot.bg_allocation = 1.0;
            }
        }

        failover_events
    }

    /// Executes one live hardware (or `SimulatedTelemetryProvider`) control window across all
    /// node GPUs using `telemetry` snapshots and measured `windows`.
    ///
    /// Deduplicates `set_power_limit_w` writes and disables the power-cap advisor on any GPU
    /// returning `Ok(false)` or `Err(_)` (preventing controller-hardware state divergence).
    pub fn step_live(
        &mut self,
        telemetry: &dyn TelemetryProvider,
        windows: &[LiveGpuWindow],
        risk_model: &RiskModel,
    ) -> Result<NodeStepReport> {
        if windows.len() != self.slots.len() {
            return Err(CoreWeirError::Hierarchy(format!(
                "windows.len() ({}) must match node GPU count ({})",
                windows.len(),
                self.slots.len()
            )));
        }

        let failover_before = self.recompute_weights_and_bg_failover();
        let any_sim_backend = self
            .slots
            .iter()
            .any(|s| s.backend.as_backend().capabilities().is_simulated);
        let is_simulated = telemetry.is_simulated() || any_sim_backend;

        let mut gpu_ids = Vec::with_capacity(self.slots.len());
        let mut snapshots = Vec::with_capacity(self.slots.len());
        let mut soh_scores = Vec::with_capacity(self.slots.len());
        let mut sla_compliance = Vec::with_capacity(self.slots.len());
        let mut l0_decisions = Vec::with_capacity(self.slots.len());

        let mut node_useful_ops = 0u64;
        let mut node_offered_bg = 0.0_f64;
        let mut node_bg_ops = 0.0_f64;
        let mut node_energy_j = 0.0_f64;
        let mut degraded_gpus = 0usize;

        for (slot, win) in self.slots.iter_mut().zip(windows.iter()) {
            if !win.duration_s.is_finite() || win.duration_s <= 0.0 {
                return Err(CoreWeirError::Hierarchy(format!(
                    "LiveGpuWindow.duration_s must be finite and > 0, got {}",
                    win.duration_s
                )));
            }
            let dev_idx = slot.backend.as_backend().capabilities().device_index;
            let snap = telemetry.snapshot(dev_idx)?;
            let energy_j = win
                .energy_j
                .unwrap_or_else(|| snap.power_w.unwrap_or(60.0).max(1.0) * win.duration_s);

            node_offered_bg += win.bg_progress;
            let effective_bg = win.bg_progress * slot.bg_allocation;
            let obs = RooflineObservation {
                latencies_ms: &win.latencies_ms,
                urgent_ops_completed: win.urgent_ops_completed,
                bg_progress: effective_bg,
                energy_j,
                duration_s: win.duration_s,
                snapshot: &snap,
            };

            let sla_target = slot.l0.sla_ms();
            let hits = win.latencies_ms.iter().filter(|&&l| l <= sla_target).count();
            let comp = if win.latencies_ms.is_empty() {
                1.0
            } else {
                (hits as f64) / (win.latencies_ms.len() as f64)
            };
            let useful = ((win.urgent_ops_completed as f64) * comp).round() as u64;

            let dec = slot
                .l0
                .observe_and_control(slot.backend.as_backend_mut(), &obs)?
                .clone();

            // Write power limit only on meaningful change (> 0.05 W); disable advisor if
            // hardware/OS denies permission (`Ok(false)` or `Err`).
            if slot.power_cap_supported {
                if let Some(cap_w) = dec.recommended_power_cap_w {
                    let changed = slot
                        .applied_power_cap_w
                        .is_none_or(|prev| (prev - cap_w).abs() > 0.05);
                    if changed {
                        match telemetry.set_power_limit_w(dev_idx, cap_w) {
                            Ok(true) => {
                                slot.applied_power_cap_w = Some(cap_w);
                            }
                            Ok(false) | Err(_) => {
                                slot.power_cap_supported = false;
                                slot.applied_power_cap_w = None;
                                slot.l0.set_power_cap_advisor_enabled(false);
                            }
                        }
                    }
                }
            }

            let inst_th = if snap.is_thermal_throttled() {
                1.0
            } else {
                0.0
            };
            slot.ewma_throttle = 0.65 * slot.ewma_throttle + 0.35 * inst_th;

            let rec = live_snapshot_to_gpu_record_smoothed(
                slot.gpu_id,
                self.node_id,
                &snap,
                risk_model,
                slot.wear_est,
                slot.ewma_throttle,
            )?;

            slot.last_soh = rec.soh;
            slot.last_headroom_c = snap.thermal_headroom_c().unwrap_or(20.0);
            slot.last_throttled = snap.is_thermal_throttled();
            slot.last_sla_compliance = comp;

            if rec.soh < SOH_MIN || snap.is_thermal_throttled() {
                degraded_gpus += 1;
            }

            gpu_ids.push(slot.gpu_id);
            snapshots.push(snap);
            soh_scores.push(rec.soh);
            sla_compliance.push(comp);
            l0_decisions.push(dec);

            node_useful_ops += useful;
            node_bg_ops += effective_bg;
            node_energy_j += energy_j;
        }

        let failover_after = self.recompute_weights_and_bg_failover();
        let dispatch_weights = self.slots.iter().map(|s| s.dispatch_weight).collect();
        let bg_allocations = self.slots.iter().map(|s| s.bg_allocation).collect();
        let bg_shortfall = (node_offered_bg - node_bg_ops).max(0.0);

        Ok(NodeStepReport {
            is_simulated,
            summary: NodeTelemetrySummary {
                node_id: self.node_id,
                gpu_ids,
                snapshots,
                soh_scores,
                sla_compliance,
                dispatch_weights,
                bg_allocations,
                useful_ops: node_useful_ops,
                bg_ops: node_bg_ops,
                bg_shortfall,
                energy_j: node_energy_j,
                node_eta_cw: (node_useful_ops as f64) / node_energy_j.max(1e-6),
                degraded_gpus,
                failover_events: failover_before.max(failover_after),
            },
            l0_decisions,
        })
    }

    /// Executes one deterministic load-conserving simulated window across all node GPUs via
    /// [`SimulatedGpuBackend::simulate_window_with_load`].
    ///
    /// Returns `Err(CoreWeirError::Hierarchy)` if this supervisor was constructed with dynamic
    /// (potentially live hardware) backends via [`Self::new`], guaranteeing simulated physics
    /// can never mutate physical GPU partitions.
    pub fn step_simulated(
        &mut self,
        workload: SimWorkloadKind,
        window_s: f64,
        risk_model: &RiskModel,
        seed: u64,
    ) -> Result<NodeStepReport> {
        self.step_simulated_with_rate(
            workload,
            window_s,
            DEFAULT_SIM_URGENT_RATE_OPS_S,
            risk_model,
            seed,
        )
    }

    /// Load-conserving simulated step with explicit per-GPU nominal urgent arrival rate (`ops/s`).
    ///
    /// Total node offered urgent rate is strictly `num_gpus * per_gpu_urgent_rate_ops_s`, and
    /// total node offered background work is `num_gpus * window_s * 120.0`.
    pub fn step_simulated_with_rate(
        &mut self,
        workload: SimWorkloadKind,
        window_s: f64,
        per_gpu_urgent_rate_ops_s: f64,
        risk_model: &RiskModel,
        seed: u64,
    ) -> Result<NodeStepReport> {
        if self
            .slots
            .iter()
            .any(|s| matches!(s.backend, ManagedBackend::Dynamic(_)))
        {
            return Err(CoreWeirError::Hierarchy(
                "step_simulated requires SimulatedGpuBackend slots; refusing to run simulated physics on a live/dynamic backend".to_string(),
            ));
        }

        let failover_before = self.recompute_weights_and_bg_failover();

        let num_slots = self.slots.len();
        let num_slots_f = num_slots as f64;
        let total_node_urgent_rate = num_slots_f * per_gpu_urgent_rate_ops_s.max(0.0);
        let dur_clean = if window_s.is_finite() && window_s > 1e-3 {
            window_s
        } else {
            0.25
        };
        let total_offered_node_bg_ops = num_slots_f * dur_clean * NOMINAL_BG_OPS_PER_S;

        let mut gpu_ids = Vec::with_capacity(num_slots);
        let mut snapshots = Vec::with_capacity(num_slots);
        let mut soh_scores = Vec::with_capacity(num_slots);
        let mut sla_compliance = Vec::with_capacity(num_slots);
        let mut l0_decisions = Vec::with_capacity(num_slots);

        let mut node_useful_ops = 0u64;
        let mut node_bg_ops = 0.0_f64;
        let mut node_energy_j = 0.0_f64;
        let mut degraded_gpus = 0usize;

        for slot in &mut self.slots {
            let cap_w = slot.l0.recommended_power_cap_w();
            let slot_seed = seed ^ ((slot.gpu_id as u64).wrapping_mul(0x517C_C1B7_2722_0A95));

            // Strictly conserved node urgent arrival rate (`sum_m(dispatch_weight_m) == 1.0`)
            // and strictly conserved/shed background load passed directly into simulator physics.
            let offered_urgent_rate = total_node_urgent_rate * slot.dispatch_weight;
            let offered_bg_load = slot.bg_allocation;

            let sim = match &mut slot.backend {
                ManagedBackend::Simulated(sim) => sim,
                ManagedBackend::Dynamic(_) => unreachable!("checked above"),
            };
            let out = sim.simulate_window_with_load(
                workload,
                dur_clean,
                offered_urgent_rate,
                offered_bg_load,
                cap_w,
                slot_seed,
            );

            let sla_target = slot.l0.sla_ms();
            let hits = out.latencies_ms.iter().filter(|&&l| l <= sla_target).count();
            let comp = if out.latencies_ms.is_empty() {
                1.0
            } else {
                (hits as f64) / (out.latencies_ms.len() as f64)
            };
            let useful = ((out.urgent_ops as f64) * comp).round() as u64;

            let obs = RooflineObservation {
                latencies_ms: &out.latencies_ms,
                urgent_ops_completed: out.urgent_ops,
                bg_progress: out.bg_ops,
                energy_j: out.energy_j,
                duration_s: out.duration_s,
                snapshot: &out.snapshot,
            };

            let dec = slot.l0.observe_and_control(sim, &obs)?.clone();

            let inst_th = if out.snapshot.is_thermal_throttled() {
                1.0
            } else {
                0.0
            };
            slot.ewma_throttle = 0.65 * slot.ewma_throttle + 0.35 * inst_th;

            let rec = live_snapshot_to_gpu_record_smoothed(
                slot.gpu_id,
                self.node_id,
                &out.snapshot,
                risk_model,
                slot.wear_est,
                slot.ewma_throttle,
            )?;

            slot.last_soh = rec.soh;
            slot.last_headroom_c = out.snapshot.thermal_headroom_c().unwrap_or(20.0);
            slot.last_throttled = out.snapshot.is_thermal_throttled();
            slot.last_sla_compliance = comp;

            if rec.soh < SOH_MIN || out.snapshot.is_thermal_throttled() {
                degraded_gpus += 1;
            }

            gpu_ids.push(slot.gpu_id);
            snapshots.push(out.snapshot);
            soh_scores.push(rec.soh);
            sla_compliance.push(comp);
            l0_decisions.push(dec);

            node_useful_ops += useful;
            node_bg_ops += out.bg_ops;
            node_energy_j += out.energy_j;
        }

        let failover_after = self.recompute_weights_and_bg_failover();
        let dispatch_weights = self.slots.iter().map(|s| s.dispatch_weight).collect();
        let bg_allocations = self.slots.iter().map(|s| s.bg_allocation).collect();
        let bg_shortfall = (total_offered_node_bg_ops - node_bg_ops).max(0.0);

        Ok(NodeStepReport {
            is_simulated: true,
            summary: NodeTelemetrySummary {
                node_id: self.node_id,
                gpu_ids,
                snapshots,
                soh_scores,
                sla_compliance,
                dispatch_weights,
                bg_allocations,
                useful_ops: node_useful_ops,
                bg_ops: node_bg_ops,
                bg_shortfall,
                energy_j: node_energy_j,
                node_eta_cw: (node_useful_ops as f64) / node_energy_j.max(1e-6),
                degraded_gpus,
                failover_events: failover_before.max(failover_after),
            },
            l0_decisions,
        })
    }
}

fn default_n_seeds() -> usize {
    10
}

/// Configuration for the end-to-end 4-tier closed-loop benchmark ([`run_hierarchy_benchmark`]).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HierarchyConfig {
    /// Number of multi-GPU nodes in the cluster (`>= 1`).
    pub n_nodes: usize,
    /// Number of GPUs managed per node (`>= 1`).
    pub gpus_per_node: usize,
    /// Total discrete simulation control steps (`>= 1`).
    pub steps: usize,
    /// Half-open step interval `[start, end)` with burst demand + degraded optical trunk.
    pub burst_step_range: (usize, usize),
    /// Control step at which an acute GPU thermal runaway + degradation fault is injected.
    pub thermal_fault_step: usize,
    /// Half-open step interval `[start, end)` during which the centralized L2/L3 link is offline.
    pub offline_step_range: (usize, usize),
    /// Base deterministic `ChaCha8Rng` seed.
    pub seed: u64,
    /// Number of independent stochastic fleet/workload seeds evaluated for mean ± 95% CI (`>= 1`).
    #[serde(default = "default_n_seeds")]
    pub n_seeds: usize,
    /// `L2` cluster coordination period in `L0` steps (`>= 1`).
    pub l2_period_steps: usize,
    /// `L3` site budget update period in `L0` steps (`>= 1`).
    pub l3_period_steps: usize,
}

impl Default for HierarchyConfig {
    fn default() -> Self {
        Self {
            n_nodes: 4,
            gpus_per_node: 4,
            steps: 24,
            burst_step_range: (4, 16),
            thermal_fault_step: 6,
            offline_step_range: (11, 16),
            seed: SEED,
            n_seeds: 10,
            l2_period_steps: 2,
            l3_period_steps: 4,
        }
    }
}

/// Multi-seed aggregated closed-loop metrics (mean ± 95% Student-$t$ CI) for one evaluated arm.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PolicyRunMetrics {
    /// Policy identifier (`"static_first_fit_unpartitioned"`, `"ablation_static_split_24u"`,
    /// `"ablation_health_only_unpartitioned"`, or `"coreweir_4tier"`).
    pub policy_name: String,
    /// Mean per-seed SLA-compliant urgent operations completed.
    pub total_useful_ops: u64,
    /// Mean per-seed background throughput work units completed.
    pub total_bg_ops: f64,
    /// Mean per-seed uncompleted / shed offered background work units (`offered - completed`).
    pub bg_shortfall: f64,
    /// Mean per-seed GPU board energy consumed in Joules.
    pub total_energy_j: f64,
    /// Mean across seeds of per-seed $\eta_{\mathrm{CW}}$ (`useful_ops / energy_j`).
    pub eta_cw: f64,
    /// Two-sided 95% Student-$t$ confidence interval on `eta_cw` across `n_seeds`.
    pub eta_cw_ci95: [f64; 2],
    /// Mean across seeds of urgent SLA compliance fraction (`0..=1`).
    pub mean_sla_compliance: f64,
    /// Two-sided 95% Student-$t$ confidence interval on `mean_sla_compliance`.
    pub sla_compliance_ci95: [f64; 2],
    /// Mean across seeds of cluster `effective_time_loss` (`0..=1`).
    pub effective_time_loss: f64,
    /// Two-sided 95% Student-$t$ confidence interval on `effective_time_loss`.
    pub effective_time_loss_ci95: [f64; 2],
    /// Total count of `L2` cycles rejected by Safety-Twin across all evaluated seeds.
    pub twin_rejections: usize,
    /// Total count of unverified / invariant-violating plans executed across all evaluated seeds.
    pub unsafe_plans_executed: usize,
    /// Total `L1` thermal/degradation sibling failover events across evaluated seeds.
    pub thermal_failover_events: usize,
    /// Total steps executed in autonomous offline fallback mode across evaluated seeds.
    pub offline_fallback_steps: usize,
    /// Total `L0` partition profile switches across evaluated seeds.
    pub partition_switches: usize,
    /// Total GPU-steps operating with an active DVFS power-cap trim across evaluated seeds.
    pub power_cap_trim_steps: usize,
}

/// Multi-seed 4-arm ablation benchmark report emitted by [`run_hierarchy_benchmark`].
///
/// Explicitly tagged `is_simulated = true` because GPU execution windows come from
/// [`SimulatedGpuBackend::simulate_window_with_load`] rather than physical silicon.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct HierarchyReport {
    /// Always `true` for [`run_hierarchy_benchmark`] (simulated physics model).
    pub is_simulated: bool,
    /// Benchmark configuration executed.
    pub config: HierarchyConfig,
    /// Arm 1: Static Unpartitioned + Health-Blind First-Fit + Static OSPF.
    pub baseline: PolicyRunMetrics,
    /// Arm 2: Best Static SM Split (`green_24u_36b`) + Health-Blind First-Fit + Static OSPF.
    pub ablation_static_split: PolicyRunMetrics,
    /// Arm 3: Unpartitioned + `SoH` `place_min_waste` + `LP`/`WCMP` + Safety-Twin (`L2` only).
    pub ablation_health_only: PolicyRunMetrics,
    /// Arm 4: Full CoreWeir 4-Tier Hierarchical Controller (`L3 -> L2 -> L1 -> L0`).
    pub coreweir: PolicyRunMetrics,
    /// Mean paired percentage gain in $\eta_{\mathrm{CW}}$ (`coreweir` vs `baseline`).
    pub eta_cw_gain_pct: f64,
    /// Two-sided 95% Student-$t$ CI on paired $\eta_{\mathrm{CW}}$ percentage gain vs `baseline`.
    pub eta_cw_gain_pct_ci95: [f64; 2],
    /// Mean paired percentage gain in $\eta_{\mathrm{CW}}$ (`coreweir` vs `ablation_static_split`).
    pub eta_cw_vs_static_split_pct: f64,
    /// Mean absolute SLA compliance gain in percentage points (`coreweir` vs `baseline`).
    pub sla_gain_pct_pts: f64,
    /// Mean absolute reduction in cluster `effective_time_loss` (`baseline - coreweir`).
    pub effective_time_loss_reduction: f64,
    /// Annualized facility energy (MWh), cooling water (L), and EUR savings via [`site_impact`].
    pub site_impact: SiteImpact,
    /// Final `L3` [`SiteBudget`] from the CoreWeir run.
    pub final_site_budget: SiteBudget,
}

#[derive(Debug, Clone, Copy, Default)]
struct SingleSeedMetrics {
    useful_ops: u64,
    bg_ops: f64,
    bg_shortfall: f64,
    energy_j: f64,
    eta_cw: f64,
    mean_sla: f64,
    eff_loss: f64,
    twin_rejections: usize,
    unsafe_plans_executed: usize,
    failovers: usize,
    offline_steps: usize,
    switches: usize,
    power_trims: usize,
}

fn t_crit_95(df: usize) -> f64 {
    const TABLE: [f64; 30] = [
        12.7062, 4.3027, 3.1824, 2.7764, 2.5706, 2.4469, 2.3646, 2.3060, 2.2622, 2.2281,
        2.2010, 2.1788, 2.1604, 2.1448, 2.1314, 2.1199, 2.1098, 2.1009, 2.0930, 2.0860,
        2.0796, 2.0739, 2.0687, 2.0639, 2.0595, 2.0555, 2.0518, 2.0484, 2.0452, 2.0423,
    ];
    if df == 0 {
        0.0
    } else if df <= 30 {
        TABLE[df - 1]
    } else {
        let z = 1.959_963_984_540_054;
        let d = df as f64;
        z + (z * z * z + z) / (4.0 * d)
    }
}

fn mean_and_t_ci95(vals: &[f64]) -> (f64, [f64; 2]) {
    if vals.is_empty() {
        return (0.0, [0.0, 0.0]);
    }
    let n = vals.len();
    let mean = vals.iter().sum::<f64>() / (n as f64);
    if n == 1 {
        return (mean, [mean, mean]);
    }
    let var = vals.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / ((n - 1) as f64);
    let se = (var / (n as f64)).sqrt();
    let half = t_crit_95(n - 1) * se;
    (mean, [mean - half, mean + half])
}

fn aggregate_seed_runs(policy_name: &str, runs: &[SingleSeedMetrics]) -> PolicyRunMetrics {
    let n_f = (runs.len().max(1)) as f64;
    let total_useful_ops =
        (runs.iter().map(|r| r.useful_ops as f64).sum::<f64>() / n_f).round() as u64;
    let total_bg_ops = runs.iter().map(|r| r.bg_ops).sum::<f64>() / n_f;
    let bg_shortfall = runs.iter().map(|r| r.bg_shortfall).sum::<f64>() / n_f;
    let total_energy_j = runs.iter().map(|r| r.energy_j).sum::<f64>() / n_f;

    let etas: Vec<f64> = runs.iter().map(|r| r.eta_cw).collect();
    let slas: Vec<f64> = runs.iter().map(|r| r.mean_sla).collect();
    let losses: Vec<f64> = runs.iter().map(|r| r.eff_loss).collect();

    let (eta_cw, eta_ci) = mean_and_t_ci95(&etas);
    let (mean_sla_compliance, sla_ci_raw) = mean_and_t_ci95(&slas);
    let (effective_time_loss, loss_ci_raw) = mean_and_t_ci95(&losses);

    PolicyRunMetrics {
        policy_name: policy_name.to_string(),
        total_useful_ops,
        total_bg_ops,
        bg_shortfall,
        total_energy_j,
        eta_cw,
        eta_cw_ci95: [eta_ci[0].max(0.0), eta_ci[1].max(0.0)],
        mean_sla_compliance,
        sla_compliance_ci95: [sla_ci_raw[0].clamp(0.0, 1.0), sla_ci_raw[1].clamp(0.0, 1.0)],
        effective_time_loss,
        effective_time_loss_ci95: [
            loss_ci_raw[0].clamp(0.0, 1.0),
            loss_ci_raw[1].clamp(0.0, 1.0),
        ],
        twin_rejections: runs.iter().map(|r| r.twin_rejections).sum(),
        unsafe_plans_executed: runs.iter().map(|r| r.unsafe_plans_executed).sum(),
        thermal_failover_events: runs.iter().map(|r| r.failovers).sum(),
        offline_fallback_steps: runs.iter().map(|r| r.offline_steps).sum(),
        partition_switches: runs.iter().map(|r| r.switches).sum(),
        power_cap_trim_steps: runs.iter().map(|r| r.power_trims).sum(),
    }
}

/// Multi-phase step workload including Compute, Tensor, and a contiguous Memory-BW phase
/// (`[2*steps/3 .. 5*steps/6)`) so online regime switching and MemBW rollback are tested fairly
/// against static SM splits.
fn step_workload_kind(step: usize, total_steps: usize, burst: bool) -> SimWorkloadKind {
    let mem_start = (total_steps * 2) / 3;
    let mem_end = ((total_steps * 5) / 6).max(mem_start + 1);
    if step >= mem_start && step < mem_end && total_steps >= 6 {
        SimWorkloadKind::MemoryBwBound
    } else if burst {
        if step % 2 == 0 {
            SimWorkloadKind::ComputeBound
        } else {
            SimWorkloadKind::TensorBound
        }
    } else {
        SimWorkloadKind::ComputeBound
    }
}

#[inline]
fn sample_unit_open01(rng: &mut ChaCha8Rng) -> f64 {
    loop {
        let u: f64 = rng.random();
        if u > 0.0 && u < 1.0 {
            return u;
        }
    }
}

#[inline]
fn sample_normal(rng: &mut ChaCha8Rng) -> f64 {
    let u1 = sample_unit_open01(rng);
    let u2: f64 = rng.random();
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

/// Marsaglia-Tsang Gamma(shape, 1.0) matching `crate::soh` fleet wear distribution.
fn sample_gamma(rng: &mut ChaCha8Rng, shape: f64) -> f64 {
    if shape < 1.0 {
        let g = sample_gamma(rng, shape + 1.0);
        return g * sample_unit_open01(rng).powf(1.0 / shape);
    }
    let d = shape - 1.0 / 3.0;
    let c = 1.0 / (9.0 * d).sqrt();
    loop {
        let z = sample_normal(rng);
        let v_root = 1.0 + c * z;
        if v_root <= 0.0 {
            continue;
        }
        let v = v_root * v_root * v_root;
        let u = sample_unit_open01(rng);
        let z2 = z * z;
        if u < 1.0 - 0.0331 * z2 * z2 || u.ln() < 0.5 * z2 + d * (1.0 - v + v.ln()) {
            return d * v;
        }
    }
}

#[inline]
fn sample_beta(rng: &mut ChaCha8Rng, alpha: f64, beta: f64) -> f64 {
    let x = sample_gamma(rng, alpha);
    let y = sample_gamma(rng, beta);
    x / (x + y)
}

/// Draws i.i.d. fleet wear from the exact `soh::draw_wear` mixture (`0.12` `Beta(6, 3)` degraded
/// share, `0.88` `Beta(2, 7)` healthy share) plus a uniformly sampled thermal-fault target GPU.
fn draw_stochastic_cluster_wear(seed: u64, total_gpus: usize) -> (Vec<f64>, usize) {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let degraded_share = 0.12;
    let mut wear = Vec::with_capacity(total_gpus);
    for _ in 0..total_gpus {
        let u: f64 = rng.random();
        if u < degraded_share {
            wear.push(sample_beta(&mut rng, 6.0, 3.0));
        } else {
            wear.push(sample_beta(&mut rng, 2.0, 7.0));
        }
    }
    let fault_gpu = rng.random_range(0..total_gpus.max(1));
    (wear, fault_gpu)
}

/// Runs the deterministic multi-seed 4-arm ablation benchmark comparing:
/// 1. `baseline` (Unpartitioned + First-Fit + OSPF)
/// 2. `ablation_static_split` (Static `green_24u_36b` + First-Fit + OSPF)
/// 3. `ablation_health_only` (Unpartitioned + `place_min_waste` + LP/WCMP + Safety-Twin)
/// 4. `coreweir` (Full 4-Tier Hierarchical Controller `L3 -> L2 -> L1 -> L0`)
pub fn run_hierarchy_benchmark(cfg: &HierarchyConfig) -> Result<HierarchyReport> {
    if cfg.n_nodes == 0 || cfg.gpus_per_node == 0 || cfg.steps == 0 || cfg.n_seeds == 0 {
        return Err(CoreWeirError::Hierarchy(format!(
            "n_nodes ({}), gpus_per_node ({}), steps ({}), and n_seeds ({}) must all be >= 1",
            cfg.n_nodes, cfg.gpus_per_node, cfg.steps, cfg.n_seeds
        )));
    }
    let l2_period = cfg.l2_period_steps.max(1);
    let l3_period = cfg.l3_period_steps.max(1);

    let total_gpus = cfg.n_nodes * cfg.gpus_per_node;
    let job_gpus = (total_gpus / 2).max(1);
    let base_sla_ms = 1.65;
    let window_s = 0.25;
    let crash_limit = 0.35;

    let risk_model = fit_default_risk_model()?;
    let site_assumptions = SiteAssumptions::default();

    let mut base_runs = Vec::with_capacity(cfg.n_seeds);
    let mut static_split_runs = Vec::with_capacity(cfg.n_seeds);
    let mut health_only_runs = Vec::with_capacity(cfg.n_seeds);
    let mut cw_runs = Vec::with_capacity(cfg.n_seeds);
    let mut paired_gain_vs_base_pct = Vec::with_capacity(cfg.n_seeds);
    let mut paired_gain_vs_split_pct = Vec::with_capacity(cfg.n_seeds);

    let mut final_site_budget =
        SitePolicy::new(site_assumptions).compute_budget(&ClusterTelemetrySummary::default(), false);

    for s_idx in 0..cfg.n_seeds {
        let trial_seed = cfg
            .seed
            .wrapping_add((s_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let (initial_wear, fault_gpu) = draw_stochastic_cluster_wear(trial_seed, total_gpus);

        let b_res = run_fixed_l0_arm(
            cfg,
            &risk_model,
            &initial_wear,
            fault_gpu,
            trial_seed,
            job_gpus,
            base_sla_ms,
            window_s,
            crash_limit,
            l2_period,
            0,     // profile 0 ("unpartitioned")
            false, // First-Fit + OSPF (unverified)
        )?;

        let sp_res = run_fixed_l0_arm(
            cfg,
            &risk_model,
            &initial_wear,
            fault_gpu,
            trial_seed,
            job_gpus,
            base_sla_ms,
            window_s,
            crash_limit,
            l2_period,
            3,     // profile 3 ("green_24u_36b" widest static SM split)
            false, // First-Fit + OSPF (unverified)
        )?;

        let ho_res = run_fixed_l0_arm(
            cfg,
            &risk_model,
            &initial_wear,
            fault_gpu,
            trial_seed,
            job_gpus,
            base_sla_ms,
            window_s,
            crash_limit,
            l2_period,
            0,    // profile 0 ("unpartitioned")
            true, // L2 SafetyTwin + LP/WCMP + place_min_waste
        )?;

        let (cw_res, seed_budget) = run_coreweir_4tier_seed(
            cfg,
            &risk_model,
            &site_assumptions,
            &initial_wear,
            fault_gpu,
            trial_seed,
            job_gpus,
            base_sla_ms,
            window_s,
            crash_limit,
            l2_period,
            l3_period,
        )?;
        final_site_budget = seed_budget;

        paired_gain_vs_base_pct
            .push(100.0 * (cw_res.eta_cw - b_res.eta_cw) / b_res.eta_cw.max(1e-9));
        paired_gain_vs_split_pct
            .push(100.0 * (cw_res.eta_cw - sp_res.eta_cw) / sp_res.eta_cw.max(1e-9));

        base_runs.push(b_res);
        static_split_runs.push(sp_res);
        health_only_runs.push(ho_res);
        cw_runs.push(cw_res);
    }

    let baseline = aggregate_seed_runs("static_first_fit_unpartitioned", &base_runs);
    let ablation_static_split =
        aggregate_seed_runs("ablation_static_split_24u", &static_split_runs);
    let ablation_health_only =
        aggregate_seed_runs("ablation_health_only_unpartitioned", &health_only_runs);
    let coreweir = aggregate_seed_runs("coreweir_4tier", &cw_runs);

    let (eta_cw_gain_pct, eta_cw_gain_pct_ci95) = mean_and_t_ci95(&paired_gain_vs_base_pct);
    let (eta_cw_vs_static_split_pct, _) = mean_and_t_ci95(&paired_gain_vs_split_pct);
    let sla_gain_pct_pts = 100.0 * (coreweir.mean_sla_compliance - baseline.mean_sla_compliance);
    let effective_time_loss_reduction =
        (baseline.effective_time_loss - coreweir.effective_time_loss).max(0.0);

    // Annualized facility energy, cooling water, and EUR impact on the reference 128-GPU fleet.
    let burst_routes = route_plans(true)?;
    let ref_fleet = crate::soh::build_fleet(&risk_model, cfg.seed.wrapping_add(1), 0.12)?;
    let ctrl_run = run_controller(
        &ref_fleet,
        true,
        false,
        64,
        crash_limit,
        DEFAULT_CKPT_MIN,
        COMM_SHARE,
    )?;
    let impact = site_impact(&ctrl_run, &burst_routes, &site_assumptions)?;

    Ok(HierarchyReport {
        is_simulated: true,
        config: cfg.clone(),
        baseline,
        ablation_static_split,
        ablation_health_only,
        coreweir,
        eta_cw_gain_pct,
        eta_cw_gain_pct_ci95,
        eta_cw_vs_static_split_pct,
        sla_gain_pct_pts,
        effective_time_loss_reduction,
        site_impact: impact,
        final_site_budget,
    })
}

#[allow(clippy::too_many_arguments)]
fn run_coreweir_4tier_seed(
    cfg: &HierarchyConfig,
    risk_model: &RiskModel,
    site_assumptions: &SiteAssumptions,
    initial_wear: &[f64],
    fault_gpu: usize,
    trial_seed: u64,
    job_gpus: usize,
    base_sla_ms: f64,
    window_s: f64,
    crash_limit: f64,
    l2_period: usize,
    l3_period: usize,
) -> Result<(SingleSeedMetrics, SiteBudget)> {
    let total_gpus = cfg.n_nodes * cfg.gpus_per_node;
    let site_policy = SitePolicy::new(*site_assumptions);
    let mut coordinator =
        ClusterCoordinator::new(risk_model.clone(), base_sla_ms, 150.0, crash_limit)?;

    let mut nodes = Vec::with_capacity(cfg.n_nodes);
    for n in 0..cfg.n_nodes {
        let base_id = n * cfg.gpus_per_node;
        let mut sims = Vec::with_capacity(cfg.gpus_per_node);
        for s in 0..cfg.gpus_per_node {
            let gid = base_id + s;
            let mut sim = SimulatedGpuBackend::rtx5080_like(gid as u32, &[8, 16, 24]);
            sim.set_degradation(initial_wear[gid]);
            sims.push(sim);
        }
        nodes.push(NodeSupervisor::new_simulated(
            n,
            base_id,
            sims,
            base_sla_ms,
            RooflineConfig::default(),
        )?);
    }

    let mut cluster_summary = ClusterTelemetrySummary {
        active_gpus: total_gpus,
        ..ClusterTelemetrySummary::default()
    };
    let mut site_budget = site_policy.compute_budget(&cluster_summary, false);

    let init_obs: Vec<(usize, GpuSnapshot, f64, f64)> = (0..total_gpus)
        .map(|gid| {
            let node_id = gid / cfg.gpus_per_node;
            let snap = GpuSnapshot::synthetic(58, 87, 20, 0);
            (node_id, snap, initial_wear[gid], 0.0)
        })
        .collect();
    let mut latest_fleet = coordinator.build_live_fleet_smoothed(&init_obs)?;

    let mut twin_rejections = 0usize;
    let mut unsafe_plans_executed = 0usize;

    let mut current_directive = match coordinator.compute_directive(
        &latest_fleet,
        &site_budget,
        site_assumptions.gpus,
        false,
        job_gpus,
    ) {
        Ok(dir) => {
            if !dir.verified_by_twin {
                unsafe_plans_executed += 1;
            }
            for node in &mut nodes {
                node.apply_directive(&dir)?;
            }
            Some(dir)
        }
        Err(_) => {
            twin_rejections += 1;
            None
        }
    };

    let mut wear_vec = initial_wear.to_vec();
    let mut useful_ops = 0u64;
    let mut bg_ops = 0.0_f64;
    let mut bg_shortfall = 0.0_f64;
    let mut energy_j = 0.0_f64;
    let mut sla_sum = 0.0_f64;
    let mut sla_count = 0usize;
    let mut loss_sum = 0.0_f64;
    let mut failovers = 0usize;
    let mut offline_steps = 0usize;
    let mut switches = 0usize;
    let mut power_trims = 0usize;

    let mut prev_offline = false;
    let mut prev_burst = false;

    for step in 0..cfg.steps {
        let burst = step >= cfg.burst_step_range.0 && step < cfg.burst_step_range.1;
        let offline = step >= cfg.offline_step_range.0 && step < cfg.offline_step_range.1;
        let fault_injected = step == cfg.thermal_fault_step;

        if fault_injected && fault_gpu < total_gpus {
            let f_node = fault_gpu / cfg.gpus_per_node;
            let f_slot = fault_gpu % cfg.gpus_per_node;
            wear_vec[fault_gpu] = wear_vec[fault_gpu].max(0.76);
            nodes[f_node].inject_fault(f_slot, 32.0, wear_vec[fault_gpu])?;
        }

        if step % l3_period == 0 || offline != prev_offline {
            site_budget = site_policy.compute_budget(&cluster_summary, offline);
        }

        if step % l2_period == 0
            || offline != prev_offline
            || burst != prev_burst
            || fault_injected
        {
            match coordinator.compute_directive(
                &latest_fleet,
                &site_budget,
                site_assumptions.gpus,
                burst,
                job_gpus,
            ) {
                Ok(dir) => {
                    if !dir.verified_by_twin {
                        unsafe_plans_executed += 1;
                    }
                    for node in &mut nodes {
                        node.apply_directive(&dir)?;
                    }
                    current_directive = Some(dir);
                }
                Err(_) => {
                    twin_rejections += 1;
                }
            }
        }
        prev_offline = offline;
        prev_burst = burst;

        if current_directive
            .as_ref()
            .is_some_and(|d| d.offline_fallback)
            || (current_directive.is_none() && offline)
        {
            offline_steps += 1;
        }

        let wl = step_workload_kind(step, cfg.steps, burst);
        let step_seed = trial_seed.wrapping_add((step as u64).wrapping_mul(10_007));

        let mut step_obs = Vec::with_capacity(total_gpus);
        let mut step_soh_sum = 0.0_f64;
        let mut step_degraded = 0usize;
        let mut step_sla_acc = 0.0_f64;

        for node in &mut nodes {
            let rep = node.step_simulated(wl, window_s, risk_model, step_seed)?;
            let ewma_ths = node.ewma_throttle_fractions();

            useful_ops += rep.summary.useful_ops;
            bg_ops += rep.summary.bg_ops;
            bg_shortfall += rep.summary.bg_shortfall;
            energy_j += rep.summary.energy_j;
            failovers += rep.summary.failover_events;
            step_degraded += rep.summary.degraded_gpus;

            for (((&gid, snap), (&soh, &comp)), &ewma_th) in rep
                .summary
                .gpu_ids
                .iter()
                .zip(rep.summary.snapshots.iter())
                .zip(
                    rep.summary
                        .soh_scores
                        .iter()
                        .zip(rep.summary.sla_compliance.iter()),
                )
                .zip(ewma_ths.iter())
            {
                step_obs.push((rep.summary.node_id, snap.clone(), wear_vec[gid], ewma_th));
                step_soh_sum += soh;
                step_sla_acc += comp;
                sla_sum += comp;
                sla_count += 1;
            }

            for dec in &rep.l0_decisions {
                if dec.previous_label != dec.next_label {
                    switches += 1;
                }
                if dec.recommended_power_cap_w.is_some_and(|w| w < 149.0) {
                    power_trims += 1;
                }
            }
        }

        latest_fleet = coordinator.build_live_fleet_smoothed(&step_obs)?;

        let step_loss = if let Some(dir) = &current_directive {
            let live_place = evaluate_placement(
                &latest_fleet,
                &dir.placement.gpu_idx,
                &dir.placement.plan_id,
                &dir.placement.label,
                DEFAULT_HOURS,
                DEFAULT_CKPT_MIN,
                DEFAULT_RESTART_MIN,
            )?;
            let g = build_fabric(burst);
            let demand = if burst {
                DEMAND_BURST_GBPS
            } else {
                DEMAND_NORMAL_GBPS
            };
            let live_route = if dir.offline_fallback {
                wcmp_route(&g, demand)?
            } else {
                let src = g.node_id(SRC_NODE)?;
                let dst = g.node_id(DST_NODE)?;
                solve_min_congestion_routing(&g, src, dst, demand, "lp", "LP")?
            };
            let net_stretch = network_waste(live_route.peak_load, COMM_SHARE);
            (1.0 - (1.0 - live_place.rollback_share).max(0.0)
                / (live_place.straggler_slowdown * (1.0 + net_stretch)))
                .clamp(0.0, 1.0)
        } else {
            0.25
        };
        loss_sum += step_loss;

        cluster_summary = ClusterTelemetrySummary {
            total_useful_ops: useful_ops,
            total_energy_j: energy_j,
            cluster_eta_cw: (useful_ops as f64) / energy_j.max(1e-6),
            mean_sla_compliance: step_sla_acc / (total_gpus as f64),
            active_gpus: total_gpus,
            degraded_gpus: step_degraded,
            mean_soh: step_soh_sum / (total_gpus as f64),
            twin_rejections,
            unsafe_plans_executed,
        };
    }

    Ok((
        SingleSeedMetrics {
            useful_ops,
            bg_ops,
            bg_shortfall,
            energy_j,
            eta_cw: (useful_ops as f64) / energy_j.max(1e-6),
            mean_sla: sla_sum / (sla_count.max(1) as f64),
            eff_loss: loss_sum / (cfg.steps as f64),
            twin_rejections,
            unsafe_plans_executed,
            failovers,
            offline_steps,
            switches,
            power_trims,
        },
        site_budget,
    ))
}

#[allow(clippy::too_many_arguments)]
fn run_fixed_l0_arm(
    cfg: &HierarchyConfig,
    risk_model: &RiskModel,
    initial_wear: &[f64],
    fault_gpu: usize,
    trial_seed: u64,
    job_gpus: usize,
    base_sla_ms: f64,
    window_s: f64,
    crash_limit: f64,
    l2_period: usize,
    fixed_profile_idx: usize,
    use_health_and_twin_l2: bool,
) -> Result<SingleSeedMetrics> {
    let total_gpus = cfg.n_nodes * cfg.gpus_per_node;
    let mut sims = Vec::with_capacity(total_gpus);
    for (gid, &w) in initial_wear.iter().enumerate() {
        let mut sim = SimulatedGpuBackend::rtx5080_like(gid as u32, &[8, 16, 24]);
        sim.set_degradation(w);
        let target_idx = fixed_profile_idx.min(sim.profiles().len().saturating_sub(1));
        sim.select_profile(target_idx)?;
        sims.push(sim);
    }

    let mut coordinator = if use_health_and_twin_l2 {
        Some(ClusterCoordinator::new(
            risk_model.clone(),
            base_sla_ms,
            150.0,
            crash_limit,
        )?)
    } else {
        None
    };
    let static_budget = SitePolicy::new(SiteAssumptions::default())
        .compute_budget(&ClusterTelemetrySummary::default(), false);

    let mut wear_vec = initial_wear.to_vec();
    let mut ewma_th_vec = vec![0.0_f64; total_gpus];
    let mut active_gpu_idx: Vec<usize> = (0..job_gpus).collect();

    let mut useful_ops = 0u64;
    let mut bg_ops = 0.0_f64;
    let mut bg_shortfall = 0.0_f64;
    let mut energy_j = 0.0_f64;
    let mut sla_sum = 0.0_f64;
    let mut sla_count = 0usize;
    let mut loss_sum = 0.0_f64;
    let mut twin_rejections = 0usize;
    let mut unsafe_plans_executed = 0usize;
    let mut offline_steps = 0usize;

    let offered_bg_per_gpu = window_s * NOMINAL_BG_OPS_PER_S;
    let mut prev_offline = false;
    let mut prev_burst = false;

    for step in 0..cfg.steps {
        let burst = step >= cfg.burst_step_range.0 && step < cfg.burst_step_range.1;
        let offline = step >= cfg.offline_step_range.0 && step < cfg.offline_step_range.1;
        let fault_injected = step == cfg.thermal_fault_step;

        if fault_injected && fault_gpu < total_gpus {
            wear_vec[fault_gpu] = wear_vec[fault_gpu].max(0.76);
            sims[fault_gpu].set_degradation(wear_vec[fault_gpu]);
            sims[fault_gpu].inject_thermal_stress(32.0);
        }

        let wl = step_workload_kind(step, cfg.steps, burst);
        let step_seed = trial_seed.wrapping_add((step as u64).wrapping_mul(10_007));

        let mut fleet_records = Vec::with_capacity(total_gpus);
        for (gid, sim) in sims.iter_mut().enumerate() {
            let gpu_seed = step_seed ^ ((gid as u64).wrapping_mul(0x517C_C1B7_2722_0A95));
            let out = sim.simulate_window_with_load(
                wl,
                window_s,
                DEFAULT_SIM_URGENT_RATE_OPS_S,
                1.0,
                None,
                gpu_seed,
            );
            let hits = out
                .latencies_ms
                .iter()
                .filter(|&&l| l <= base_sla_ms)
                .count();
            let comp = if out.latencies_ms.is_empty() {
                1.0
            } else {
                (hits as f64) / (out.latencies_ms.len() as f64)
            };
            let useful = ((out.urgent_ops as f64) * comp).round() as u64;

            useful_ops += useful;
            bg_ops += out.bg_ops;
            bg_shortfall += (offered_bg_per_gpu - out.bg_ops).max(0.0);
            energy_j += out.energy_j;
            sla_sum += comp;
            sla_count += 1;

            let inst_th = if out.snapshot.is_thermal_throttled() {
                1.0
            } else {
                0.0
            };
            ewma_th_vec[gid] = 0.65 * ewma_th_vec[gid] + 0.35 * inst_th;
            let node_id = gid / cfg.gpus_per_node;
            fleet_records.push(live_snapshot_to_gpu_record_smoothed(
                gid,
                node_id,
                &out.snapshot,
                risk_model,
                wear_vec[gid],
                ewma_th_vec[gid],
            )?);
        }

        let g = build_fabric(burst);
        let src = g.node_id(SRC_NODE)?;
        let dst = g.node_id(DST_NODE)?;
        let demand = if burst {
            DEMAND_BURST_GBPS
        } else {
            DEMAND_NORMAL_GBPS
        };

        if let Some(coord) = &mut coordinator {
            let mut bud = static_budget;
            bud.offline_mode = offline;
            if step == 0
                || step % l2_period == 0
                || offline != prev_offline
                || burst != prev_burst
                || fault_injected
            {
                match coord.compute_directive(&fleet_records, &bud, 1024, burst, job_gpus) {
                    Ok(dir) => {
                        if !dir.verified_by_twin {
                            unsafe_plans_executed += 1;
                        }
                        active_gpu_idx = dir.placement.gpu_idx;
                    }
                    Err(_) => {
                        twin_rejections += 1;
                    }
                }
            }
            if offline {
                offline_steps += 1;
            }
            let route = if offline {
                wcmp_route(&g, demand)?
            } else {
                solve_min_congestion_routing(&g, src, dst, demand, "lp", "LP")?
            };
            let place = evaluate_placement(
                &fleet_records,
                &active_gpu_idx,
                "health",
                "Health-only L2",
                DEFAULT_HOURS,
                DEFAULT_CKPT_MIN,
                DEFAULT_RESTART_MIN,
            )?;
            let net_stretch = network_waste(route.peak_load, COMM_SHARE);
            let step_loss = (1.0
                - (1.0 - place.rollback_share).max(0.0)
                    / (place.straggler_slowdown * (1.0 + net_stretch)))
                .clamp(0.0, 1.0);
            loss_sum += step_loss;
        } else {
            let ospf = ospf_route(&g, src, dst, demand)?;
            let ff_idx = place_first_fit(&fleet_records, job_gpus)?;
            let ff_place = evaluate_placement(
                &fleet_records,
                &ff_idx,
                "first_fit",
                "Health-blind first-fit",
                DEFAULT_HOURS,
                DEFAULT_CKPT_MIN,
                DEFAULT_RESTART_MIN,
            )?;
            let check = verify_plan(
                "static",
                "Static baseline: OSPF + first-fit",
                ospf,
                ff_place,
                false,
                offline,
                crash_limit,
                COMM_SHARE,
            )?;
            if !check.passed() {
                unsafe_plans_executed += 1;
            }
            loss_sum += check.effective_time_loss;
        }

        prev_offline = offline;
        prev_burst = burst;
    }

    Ok(SingleSeedMetrics {
        useful_ops,
        bg_ops,
        bg_shortfall,
        energy_j,
        eta_cw: (useful_ops as f64) / energy_j.max(1e-6),
        mean_sla: sla_sum / (sla_count.max(1) as f64),
        eff_loss: loss_sum / (cfg.steps as f64),
        twin_rejections,
        unsafe_plans_executed,
        failovers: 0,
        offline_steps,
        switches: 0,
        power_trims: 0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use coreweir::telemetry::SimulatedTelemetryProvider;

    #[test]
    fn hierarchy_4arm_ablation_conserves_load_and_verifies_safety_twin() {
        let cfg = HierarchyConfig {
            n_nodes: 4,
            gpus_per_node: 4,
            steps: 20,
            n_seeds: 10,
            ..HierarchyConfig::default()
        };
        let rep = run_hierarchy_benchmark(&cfg).expect("run_hierarchy_benchmark");

        assert!(rep.is_simulated);
        assert_eq!(
            rep.coreweir.unsafe_plans_executed, 0,
            "CoreWeir must never execute an unverified plan"
        );
        assert_eq!(
            rep.ablation_health_only.unsafe_plans_executed, 0,
            "Health-only L2 SafetyTwin ablation must never execute an unverified plan"
        );
        assert!(
            rep.baseline.unsafe_plans_executed > 0,
            "Unverified OSPF + First-Fit baseline executes unsafe plans during burst/fault"
        );

        // Simulator sanity checks across 10 stochastic seeds:
        assert!(
            rep.coreweir.eta_cw > rep.baseline.eta_cw
                && rep.eta_cw_gain_pct_ci95[0] > 0.0,
            "expected positive 95% CI on eta_cw gain vs baseline: {:?}%",
            rep.eta_cw_gain_pct_ci95
        );
        assert!(
            rep.coreweir.eta_cw > rep.ablation_health_only.eta_cw,
            "L0 partitioning must raise eta_cw over L2-only health ablation ({} vs {})",
            rep.coreweir.eta_cw,
            rep.ablation_health_only.eta_cw
        );
        assert!(
            rep.coreweir.effective_time_loss < rep.ablation_static_split.effective_time_loss,
            "L2 LP + SoH placement must lower effective_time_loss vs static-split OSPF+First-Fit ({} vs {})",
            rep.coreweir.effective_time_loss,
            rep.ablation_static_split.effective_time_loss
        );
        assert!(
            rep.coreweir.total_bg_ops > rep.ablation_static_split.total_bg_ops,
            "Adaptive SM reclamation + MemBW rollback must complete more background work than permanent 24u split ({} vs {})",
            rep.coreweir.total_bg_ops,
            rep.ablation_static_split.total_bg_ops
        );
        assert!(rep.coreweir.thermal_failover_events > 0);
        assert!(rep.coreweir.offline_fallback_steps > 0);
    }

    #[test]
    fn node_supervisor_rejects_dynamic_backend_in_step_simulated_and_dedups_power_writes() {
        let risk = fit_default_risk_model().unwrap();
        let telem = SimulatedTelemetryProvider::rtx5080_cluster(2);
        telem.inject_thermal_spike(0, 88, true).unwrap();

        let b0: Box<dyn GpuPartitionBackend> =
            Box::new(SimulatedGpuBackend::rtx5080_like(0, &[8, 16, 24]));
        let b1: Box<dyn GpuPartitionBackend> =
            Box::new(SimulatedGpuBackend::rtx5080_like(1, &[8, 16, 24]));
        let mut sup =
            NodeSupervisor::new(0, 0, vec![b0, b1], 1.50, RooflineConfig::default()).unwrap();

        // Hard safety check: `step_simulated` must reject `Dynamic` backends!
        assert!(sup
            .step_simulated(SimWorkloadKind::ComputeBound, 0.25, &risk, 42)
            .is_err());

        // Single transient throttle tick must NOT drop heuristic SoH below SOH_MIN (85.0),
        // while L1 local reflex still sheds background load immediately!
        let windows = vec![
            LiveGpuWindow {
                latencies_ms: vec![1.1, 1.2, 1.3, 1.4],
                urgent_ops_completed: 40,
                bg_progress: 25.0,
                energy_j: Some(30.0),
                duration_s: 0.25,
            },
            LiveGpuWindow {
                latencies_ms: vec![0.6, 0.7, 0.75, 0.8],
                urgent_ops_completed: 40,
                bg_progress: 25.0,
                energy_j: Some(30.0),
                duration_s: 0.25,
            },
        ];

        let rep = sup.step_live(&telem, &windows, &risk).unwrap();
        assert!(rep.is_simulated);
        assert!(
            rep.summary.soh_scores[0] >= SOH_MIN,
            "single transient throttle tick must not drain healthy GPU at L2 (soh={})",
            rep.summary.soh_scores[0]
        );
        assert_eq!(rep.summary.degraded_gpus, 1);
        assert!(rep.summary.failover_events >= 1);
        assert_eq!(rep.summary.bg_allocations[0], 0.0);
        assert!(rep.summary.bg_allocations[1] > 1.0);
        assert!(
            (rep.summary.dispatch_weights[0] + rep.summary.dispatch_weights[1] - 1.0).abs() < 1e-12
        );
    }
}
