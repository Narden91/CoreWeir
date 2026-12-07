//! Full 4-tier closed-loop hierarchical controller coupling Site (`L3`), Cluster (`L2`),
//! Multi-GPU Node (`L1`), and Silicon Roofline (`L0`) optimization over live hardware & OS telemetry.
//!
//! ### Timescale & Safety Architecture
//! - **Tier 3 — [`SitePolicy`] (`L3`):** Maps facility [`SiteAssumptions`] (grounded in measured
//!   NVML power when available) and upward [`ClusterTelemetrySummary`] into a site-wide [`SiteBudget`].
//! - **Tier 2 — [`ClusterCoordinator`] (`L2`):** Converts live [`GpuSnapshot`],
//!   [`DeviceCapabilities`], and [`OsHostSnapshot`] readings into [`GpuRecord`]s via
//!   [`GpuRecord::from_measured_telemetry_with_model`], solves $O(N^2)$ joint crash+straggler
//!   placement ([`place_min_waste`]) and two-pass lexicographic minimum-congestion routing
//!   ([`solve_min_congestion_routing`]) over [`Graph::from_measured_host_fabric`], and gates
//!   every candidate through [`verify_plan`].
//! - **Tier 1 — [`NodeSupervisor`] (`L1`):** Supervises $M \ge 1$ live [`GpuPartitionBackend`]
//!   slots (each paired with an `L0` [`RooflineEtaController`]), enforces real measured energy/power
//!   inputs (returning `Err` if absent), deduplicates hardware power-cap writes clamped to
//!   `TelemetryProvider::power_limit_bounds_w`, and sheds/migrates load off thermally throttled
//!   or degraded siblings.
//! - **Tier 0 — [`RooflineEtaController`] (`L0`):** Sub-second primal-dual SM partition and
//!   DVFS power-cap controller with regime-epoch isolation.

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use coreweir::backend::{DeviceCapabilities, GpuPartitionBackend};
use coreweir::error::{CoreWeirError, Result};
use coreweir::nvml::{normalize_pci_bus_id, GpuSnapshot};
use coreweir::os_telemetry::{LoopbackProbeMetrics, OsHostSnapshot};
use coreweir::roofline::{
    RooflineConfig, RooflineDecision, RooflineEtaController, RooflineObservation,
};
use coreweir::telemetry::TelemetryProvider;

use crate::impact::{SiteAssumptions, SiteImpact};
use crate::placement::{
    evaluate_placement, place_min_waste, PlacementPlan, DEFAULT_CKPT_MIN, DEFAULT_HOURS,
    DEFAULT_RESTART_MIN,
};
use crate::routing::{solve_min_congestion_routing, wcmp_route, Graph, RoutePlan, COMM_SHARE};
use crate::soh::{GpuRecord, RiskModel, SOH_MIN};
use crate::twin::verify_plan;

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
    /// Mean GPU State-of-Health score (`0..=100`).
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
            mean_soh: 100.0,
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
    /// Optional per-GPU board power budget ceiling in Watts (clamped to real NVML bounds).
    pub per_gpu_power_cap_w: Option<f64>,
    /// Global GPU IDs marked for background drain due to sustained low `SoH` or severe slowdown.
    pub draining_gpu_ids: Vec<usize>,
    /// `true` when operating in autonomous local-node fallback (`WCMP` + local `SoH`).
    pub offline_fallback: bool,
}

/// Live GPU telemetry observation fed into [`ClusterCoordinator::build_live_fleet`].
#[derive(Debug, Clone)]
pub struct MeasuredGpuObservation<'a> {
    /// Hardware capability descriptor for this GPU.
    pub capabilities: &'a DeviceCapabilities,
    /// Measured instantaneous NVML/sysfs snapshot.
    pub snapshot: &'a GpuSnapshot,
    /// Observed urgent p95 latency (ms) in the current window (`0.0` if idle).
    pub p95_ms: f64,
    /// Active urgent SLA target (ms).
    pub target_sla_ms: f64,
}

/// Tier 2 (`L2`) Cluster, Fabric & Safety-Twin Coordinator.
#[derive(Debug, Clone)]
pub struct ClusterCoordinator {
    risk_model: RiskModel,
    base_sla_ms: f64,
    nominal_gpu_power_w: f64,
    power_bounds_w: Option<(f64, f64)>,
    crash_limit: f64,
    ckpt_min: f64,
    comm_share: f64,
    cached_healthy_idx: Option<Vec<usize>>,
}

impl ClusterCoordinator {
    /// Creates a new `L2` cluster coordinator grounded in real hardware `nominal_gpu_power_w`
    /// and optional `(min_w, max_w)` NVML power bounds.
    pub fn new(
        risk_model: RiskModel,
        base_sla_ms: f64,
        nominal_gpu_power_w: f64,
        power_bounds_w: Option<(f64, f64)>,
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
            power_bounds_w,
            crash_limit,
            ckpt_min: DEFAULT_CKPT_MIN,
            comm_share: COMM_SHARE,
            cached_healthy_idx: None,
        })
    }

    /// Reference to the [`RiskModel`] used by this coordinator.
    #[inline]
    #[must_use]
    pub fn risk_model(&self) -> &RiskModel {
        &self.risk_model
    }

    /// Builds a [`GpuRecord`] fleet strictly from measured GPU and OS telemetry.
    pub fn build_live_fleet(
        &self,
        observations: &[MeasuredGpuObservation<'_>],
        os_host: &OsHostSnapshot,
    ) -> Result<Vec<GpuRecord>> {
        let mut fleet = Vec::with_capacity(observations.len());
        for (gpu_id, obs) in observations.iter().enumerate() {
            fleet.push(GpuRecord::from_measured_telemetry_with_model(
                gpu_id,
                obs.capabilities,
                obs.snapshot,
                os_host,
                obs.p95_ms,
                obs.target_sla_ms,
                &self.risk_model,
            )?);
        }
        Ok(fleet)
    }

    /// Solves placement + routing on a measured fabric `graph` and enforces Safety-Twin
    /// verification before emitting a [`ClusterDirective`].
    #[allow(clippy::too_many_arguments)]
    pub fn compute_directive(
        &mut self,
        graph: &Graph,
        source: usize,
        target: usize,
        demand_gbps: f64,
        fleet: &[GpuRecord],
        site_budget: &SiteBudget,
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

        let offline = site_budget.offline_mode;
        let route = if offline {
            wcmp_route(graph, source, target, demand_gbps)?
        } else {
            solve_min_congestion_routing(
                graph,
                source,
                target,
                demand_gbps,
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
        let raw_cap = self.nominal_gpu_power_w * site_trim_ratio;
        let clamped_cap = match self.power_bounds_w {
            Some((lo, hi)) if hi >= lo && lo > 0.0 => raw_cap.clamp(lo, hi),
            _ => raw_cap,
        };
        let per_gpu_power_cap_w = Some(clamped_cap);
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
    /// Measured window energy in Joules (`None` uses measured `snap.power_w * duration_s`).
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
    /// Latest `SoH` score (`0..=100`) per GPU slot.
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

/// Full per-step report returned by [`NodeSupervisor::step_live`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NodeStepReport {
    /// Aggregated upward node summary for `L2`/`L3`.
    pub summary: NodeTelemetrySummary,
    /// Per-GPU `L0` [`RooflineDecision`] records emitted in this step.
    pub l0_decisions: Vec<RooflineDecision>,
}

struct NodeGpuSlot {
    gpu_id: usize,
    backend: Box<dyn GpuPartitionBackend>,
    l0: RooflineEtaController,
    ewma_throttle: f64,
    last_soh: Option<f64>,
    last_headroom_c: Option<f64>,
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
    /// Creates an `L1` supervisor managing $M \ge 1$ boxed live [`GpuPartitionBackend`] instances.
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
            let caps = backend.capabilities().clone();
            let mut slot_cfg = l0_cfg.clone();
            if let Some((min_w, max_w)) = caps.power_bounds_w {
                slot_cfg.min_power_w = min_w;
                if let Some(cur_max) = slot_cfg.max_power_w {
                    slot_cfg.max_power_w = Some(cur_max.clamp(min_w, max_w));
                } else {
                    slot_cfg.max_power_w = caps.power_default_limit_w.map(|d| d.clamp(min_w, max_w));
                }
            }
            let power_cap_supported = caps.supports_power_cap;
            let l0 = RooflineEtaController::new(sla_ms, slot_cfg)?;
            slots.push(NodeGpuSlot {
                gpu_id: base_gpu_id + idx,
                backend,
                l0,
                ewma_throttle: 0.0,
                last_soh: None,
                last_headroom_c: None,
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

    /// Current urgent dispatch weights across node GPU slots (summing to `1.0`).
    #[must_use]
    pub fn dispatch_weights(&self) -> Vec<f64> {
        self.slots.iter().map(|s| s.dispatch_weight).collect()
    }

    /// Smoothed thermal-throttle duty cycle per local GPU slot.
    #[must_use]
    pub fn ewma_throttle_fractions(&self) -> Vec<f64> {
        self.slots.iter().map(|s| s.ewma_throttle).collect()
    }

    /// Currently applied hardware power caps in Watts per slot (`None` if unset/unsupported).
    #[must_use]
    pub fn applied_power_caps(&self) -> Vec<Option<f64>> {
        self.slots.iter().map(|s| s.applied_power_cap_w).collect()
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
            let soh_val = slot.last_soh.unwrap_or(100.0);
            let soh_factor = ((soh_val - 50.0) / 50.0).clamp(0.05, 1.0);
            let therm_factor = if slot.last_throttled {
                0.08
            } else if let Some(h) = slot.last_headroom_c {
                (h / 16.0).clamp(0.10, 1.0)
            } else {
                1.0
            };
            let sla_factor = slot.last_sla_compliance.clamp(0.20, 1.0);
            let drain_factor = if slot.draining || soh_val < SOH_MIN {
                0.15
            } else {
                1.0
            };

            raw_weights.push(soh_factor * therm_factor * sla_factor * drain_factor);

            let low_headroom = slot
                .last_headroom_c
                .is_some_and(|h| h < self.min_thermal_headroom_c);
            let unhealthy = slot.last_throttled || low_headroom || soh_val < SOH_MIN || slot.draining;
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

    /// Executes one live hardware control window across all node GPUs using `telemetry`
    /// snapshots, `os_host` telemetry, and measured kernel `windows`.
    ///
    /// Fails loudly (`Err`) if energy/power or core thermal telemetry is unavailable.
    /// Deduplicates `set_power_limit_w` writes (clamped to `power_limit_bounds_w`) and
    /// disables the power-cap advisor on any GPU returning `Ok(false)` or `Err(_)`.
    pub fn step_live(
        &mut self,
        telemetry: &dyn TelemetryProvider,
        os_host: &OsHostSnapshot,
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
            let caps = slot.backend.capabilities().clone();
            let dev_idx = resolve_telemetry_device_index(telemetry, &caps);
            let snap = telemetry.snapshot(dev_idx)?;

            let energy_j = match win.energy_j {
                Some(e) if e.is_finite() && e > 0.0 => e,
                Some(e) => {
                    return Err(CoreWeirError::TelemetryUnavailable(format!(
                        "GPU {dev_idx} reported invalid window energy {e} J"
                    )));
                }
                None => {
                    let pw = snap.power_w.ok_or_else(|| {
                        CoreWeirError::TelemetryUnavailable(format!(
                            "GPU {dev_idx} missing both LiveGpuWindow.energy_j and live snap.power_w"
                        ))
                    })?;
                    if !pw.is_finite() || pw <= 0.0 {
                        return Err(CoreWeirError::TelemetryUnavailable(format!(
                            "GPU {dev_idx} reported non-positive power_w {pw}"
                        )));
                    }
                    pw * win.duration_s
                }
            };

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

            let (p95_ms, _) = slot.l0.compute_p95_p99(&win.latencies_ms)?;
            let dec = slot
                .l0
                .observe_and_control(slot.backend.as_mut(), &obs)?
                .clone();

            if slot.power_cap_supported {
                if let Some(raw_cap_w) = dec.recommended_power_cap_w {
                    let bounds = telemetry
                        .power_limit_bounds_w(dev_idx)
                        .ok()
                        .flatten()
                        .or(caps.power_bounds_w);
                    let cap_w = match bounds {
                        Some((lo, hi)) if hi >= lo && lo > 0.0 => raw_cap_w.clamp(lo, hi),
                        _ => raw_cap_w,
                    };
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

            let rec = GpuRecord::from_measured_telemetry_with_model(
                slot.gpu_id,
                &caps,
                &snap,
                os_host,
                p95_ms,
                sla_target,
                risk_model,
            )?;

            slot.last_soh = Some(rec.soh);
            slot.last_headroom_c = snap.thermal_headroom_c();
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

fn resolve_telemetry_device_index(
    telemetry: &dyn TelemetryProvider,
    caps: &DeviceCapabilities,
) -> u32 {
    let count = telemetry.device_count();
    if count <= 1 {
        return caps.device_index.min(count.saturating_sub(1));
    }
    if let Some(want) = caps.pci_bus_id.as_deref().and_then(normalize_pci_bus_id) {
        for idx in 0..count {
            if let Ok(tcaps) = telemetry.device_capabilities(idx) {
                if tcaps
                    .pci_bus_id
                    .as_deref()
                    .and_then(normalize_pci_bus_id)
                    .as_deref()
                    == Some(want.as_str())
                {
                    return idx;
                }
            }
        }
    }
    caps.device_index.min(count.saturating_sub(1))
}

/// Configuration for the live hardware 4-tier closed-loop benchmark ([`run_live_hierarchy_benchmark`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LiveHierarchyConfig {
    /// Number of concurrent GPU or Green-Context workers (`1..=8`, default `2`).
    pub workers: usize,
    /// Number of paired comparison rounds (`1..=20`, default `2`).
    pub rounds: usize,
    /// Measured execution window duration per arm per round in seconds (`0.1..=30.0`, default `0.8`).
    pub window_s: f64,
    /// Base CUDA device ordinal when running on a single GPU (`0`).
    pub device_index: i32,
}

impl Default for LiveHierarchyConfig {
    fn default() -> Self {
        Self {
            workers: 2,
            rounds: 2,
            window_s: 0.8,
            device_index: 0,
        }
    }
}

impl LiveHierarchyConfig {
    /// Validates live benchmark arguments cleanly.
    pub fn validate(&self) -> Result<()> {
        if !(1..=8).contains(&self.workers) {
            return Err(CoreWeirError::Hierarchy(format!(
                "workers must be in 1..=8, got {}",
                self.workers
            )));
        }
        if !(1..=20).contains(&self.rounds) {
            return Err(CoreWeirError::Hierarchy(format!(
                "rounds must be in 1..=20, got {}",
                self.rounds
            )));
        }
        if !self.window_s.is_finite() || !(0.1..=30.0).contains(&self.window_s) {
            return Err(CoreWeirError::Hierarchy(format!(
                "window_s must be finite and in [0.1, 30.0], got {}",
                self.window_s
            )));
        }
        if self.device_index < 0 {
            return Err(CoreWeirError::Hierarchy(format!(
                "device_index must be >= 0, got {}",
                self.device_index
            )));
        }
        Ok(())
    }
}

/// Metadata summarizing the live hardware configuration executed.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LiveHierarchyConfigSummary {
    /// Actual number of physical GPUs or verified Green Context workers executed.
    pub n_workers: usize,
    /// Number of paired comparison rounds executed.
    pub rounds: usize,
    /// Window duration per arm per round in seconds.
    pub window_s: f64,
    /// Hardware GPU device name reported by CUDA/NVML.
    pub device_name: String,
    /// Execution topology (`"single_gpu_1way"`, `"single_gpu_Nway_green_context"`, `"multi_gpu_N"`).
    pub hardware_mode: String,
}

/// Aggregated live metrics (mean ± 95% Student-$t$ CI) for one control arm.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LiveArmSummary {
    /// Policy identifier (`"static_first_fit_unpartitioned"`, `"ablation_static_split"`,
    /// `"ablation_health_only"`, `"coreweir_4tier"`).
    pub policy_name: String,
    /// Mean per-round SLA-compliant urgent operations completed.
    pub total_useful_ops: u64,
    /// Mean per-round background work units completed.
    pub total_bg_ops: f64,
    /// Mean per-round background shortfall relative to measured baseline throughput.
    pub bg_shortfall: f64,
    /// Mean per-round measured GPU board energy in Joules.
    pub total_energy_j: f64,
    /// Mean $\eta_{\mathrm{CW}}$ (`useful_ops / energy_j`) across rounds.
    pub eta_cw: f64,
    /// Two-sided 95% Student-$t$ CI on `eta_cw`.
    pub eta_cw_ci95: [f64; 2],
    /// Mean urgent SLA compliance fraction in `[0, 1]`.
    pub mean_sla_compliance: f64,
    /// Two-sided 95% Student-$t$ CI on `mean_sla_compliance`.
    pub sla_compliance_ci95: [f64; 2],
    /// Mean cluster `effective_time_loss` in `[0, 1]`.
    pub effective_time_loss: f64,
    /// Two-sided 95% Student-$t$ CI on `effective_time_loss`.
    pub effective_time_loss_ci95: [f64; 2],
    /// Total `L2` cycles rejected by Safety-Twin across rounds.
    pub twin_rejections: usize,
    /// Total unverified / invariant-violating plans executed across rounds (`0` for Safety-Twin arms).
    pub unsafe_plans_executed: usize,
    /// Total `L1` thermal/degradation failover events across rounds.
    pub thermal_failover_events: usize,
    /// Total steps executed in autonomous offline fallback mode across rounds.
    pub offline_fallback_steps: usize,
    /// Total `L0` partition profile switches across rounds.
    pub partition_switches: usize,
    /// Total GPU-steps operating with an active DVFS power-cap trim below baseline limit.
    pub power_cap_trim_steps: usize,
}

/// Live 4-arm paired ablation benchmark report emitted by [`run_live_hierarchy_benchmark`].
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct LiveHierarchyReport {
    /// Hardware & execution summary.
    pub config: LiveHierarchyConfigSummary,
    /// Live host CPU, RAM, process, and active NIC telemetry snapshot.
    pub os_host: OsHostSnapshot,
    /// Live TCP loopback RTT & throughput probe metrics.
    pub loopback_fabric: LoopbackProbeMetrics,
    /// Final `L3` [`SiteBudget`] from the CoreWeir arm.
    pub final_site_budget: SiteBudget,
    /// Arm 1: Static Unpartitioned + Health-Blind First-Fit + Static OSPF.
    pub baseline: LiveArmSummary,
    /// Arm 2: Static Hardware SM Split + Health-Blind First-Fit + Static OSPF.
    pub ablation_static_split: LiveArmSummary,
    /// Arm 3: Unpartitioned + `SoH` `place_min_waste` + LP + Safety-Twin (`L2` only).
    pub ablation_health_only: LiveArmSummary,
    /// Arm 4: Full CoreWeir 4-Tier Hierarchical Controller (`L3 -> L2 -> L1 -> L0`).
    pub coreweir: LiveArmSummary,
    /// Mean paired percentage gain in $\eta_{\mathrm{CW}}$ (`coreweir` vs `baseline`).
    pub eta_cw_gain_pct: f64,
    /// Two-sided 95% Student-$t$ CI on paired $\eta_{\mathrm{CW}}$ percentage gain vs `baseline`.
    pub eta_cw_gain_pct_ci95: [f64; 2],
    /// Mean absolute SLA compliance gain in percentage points (`coreweir` vs `baseline`).
    pub sla_gain_pct_pts: f64,
    /// Mean absolute reduction in cluster `effective_time_loss` (`baseline - coreweir`).
    pub effective_time_loss_reduction: f64,
    /// Mean paired percentage gain in $\eta_{\mathrm{CW}}$ (`coreweir` vs `ablation_static_split`).
    pub eta_cw_vs_static_split_pct: f64,
    /// Annualized site projection grounded in live measured NVML power.
    pub site_impact: SiteImpact,
}

#[cfg(any(feature = "cuda", feature = "driver"))]
#[derive(Debug, Clone, Copy, Default)]
struct LiveRoundMetrics {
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

#[cfg(any(feature = "cuda", feature = "driver"))]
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

#[cfg(any(feature = "cuda", feature = "driver"))]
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

#[cfg(any(feature = "cuda", feature = "driver"))]
fn aggregate_live_rounds(policy_name: &str, runs: &[LiveRoundMetrics]) -> LiveArmSummary {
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

    LiveArmSummary {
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

/// Runs a live 4-arm paired ablation (`baseline`, `ablation_static_split`,
/// `ablation_health_only`, `coreweir`) on physical GPU hardware, NVML energy telemetry,
/// and OS/loopback fabric measurements.
///
/// Fails loudly (`Err`) if no live CUDA GPU or NVML/OS telemetry is available.
pub fn run_live_hierarchy_benchmark(cfg: &LiveHierarchyConfig) -> Result<LiveHierarchyReport> {
    cfg.validate()?;

    #[cfg(not(any(feature = "cuda", feature = "driver")))]
    {
        Err(CoreWeirError::TelemetryUnavailable(
            "run_live_hierarchy_benchmark requires the `driver` or `cuda` feature".to_string(),
        ))
    }

    #[cfg(any(feature = "cuda", feature = "driver"))]
    {
        live_impl::execute_live_hierarchy(cfg)
    }
}

#[cfg(any(feature = "cuda", feature = "driver"))]
mod live_impl {
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    use coreweir::backend::{
        CudaGreenContextBackend, CudaStreamPriorityBackend, GpuPartitionBackend,
    };
    use coreweir::nvml::normalize_pci_bus_id;
    use coreweir::os_telemetry::{probe_loopback_fabric, OsTelemetryProvider};
    use coreweir::roofline::RooflineConfig;
    use coreweir::silicon::{
        device_count, CudaBuffer, CudaEvent, CudaStream, GreenContextNwaySplit, SiliconController,
        StreamRef,
    };
    use coreweir::telemetry::{discover_telemetry, GenericPowerSampler, TelemetryProvider};

    use crate::impact::site_impact;
    use crate::placement::place_first_fit;
    use crate::routing::{network_waste, ospf_route, route_plans_for_graph};
    use crate::twin::run_controller;

    use super::*;

    fn match_nvml_device(
        telemetry: &dyn TelemetryProvider,
        cuda_pci_bus_id: &str,
        fallback_idx: i32,
    ) -> Result<u32> {
        let count = telemetry.device_count();
        if count == 0 {
            return Err(CoreWeirError::TelemetryUnavailable(
                "Telemetry provider reported 0 devices".to_string(),
            ));
        }
        if let Some(want) = normalize_pci_bus_id(cuda_pci_bus_id) {
            for idx in 0..count {
                if let Ok(caps) = telemetry.device_capabilities(idx) {
                    if caps
                        .pci_bus_id
                        .as_deref()
                        .and_then(normalize_pci_bus_id)
                        .as_deref()
                        == Some(want.as_str())
                    {
                        return Ok(idx);
                    }
                }
            }
            if count > 1 {
                return Err(CoreWeirError::TelemetryUnavailable(format!(
                    "No telemetry device matched CUDA PCI bus ID {cuda_pci_bus_id}"
                )));
            }
        }
        let idx = fallback_idx.max(0) as u32;
        if idx < count {
            Ok(idx)
        } else {
            Ok(0)
        }
    }

    struct KernelBuffers {
        u_in: CudaBuffer,
        u_out: CudaBuffer,
        u_n: i32,
        u_blocks: i32,
        bg_fma: CudaBuffer,
        bg_fma_n: i32,
        bg_fma_blocks: i32,
    }

    impl KernelBuffers {
        fn allocate(ctrl: &SiliconController, total_sms: i32) -> Result<Self> {
            ctrl.bind_device()?;
            let init_stream = CudaStream::new()?;
            let u_blocks = 16_i32;
            let u_n = u_blocks * 256 * 4;
            let mut u_in = CudaBuffer::alloc_f32(u_n as usize)?;
            let u_out = CudaBuffer::alloc_f32(u_blocks as usize)?;
            u_in.fill_f32(init_stream.stream_ref(), u_n, 4242)?;

            let bg_fma_n = 2 * 1024 * 1024;
            let bg_fma_blocks = (total_sms * 2).clamp(16, 256);
            let mut bg_fma = CudaBuffer::alloc_f32(bg_fma_n as usize)?;
            bg_fma.fill_f32(init_stream.stream_ref(), bg_fma_n, 9001)?;

            ctrl.stream_synchronize(init_stream.stream_ref())?;
            Ok(Self {
                u_in,
                u_out,
                u_n,
                u_blocks,
                bg_fma,
                bg_fma_n,
                bg_fma_blocks,
            })
        }
    }

    fn linear_p95_ms(latencies_ms: &[f64]) -> Result<f64> {
        if latencies_ms.is_empty() {
            return Ok(0.0);
        }
        let mut sorted = Vec::with_capacity(latencies_ms.len());
        for &v in latencies_ms {
            if !v.is_finite() || v < 0.0 {
                return Err(CoreWeirError::Backend(format!(
                    "Latency sample must be finite and >= 0, got {v}"
                )));
            }
            sorted.push(v);
        }
        sorted.sort_by(f64::total_cmp);
        if sorted.len() == 1 {
            return Ok(sorted[0]);
        }
        let pos = 0.95 * ((sorted.len() - 1) as f64);
        let lo = pos.floor() as usize;
        let hi = pos.ceil() as usize;
        Ok(sorted[lo] + (pos - (lo as f64)) * (sorted[hi] - sorted[lo]))
    }

    fn measure_solo_p95_ms(ctrl: &SiliconController, bufs: &mut KernelBuffers) -> Result<f64> {
        ctrl.bind_device()?;
        let stream = CudaStream::new()?;
        let ev_s = CudaEvent::new(true)?;
        let ev_e = CudaEvent::new(true)?;

        for _ in 0..8 {
            ctrl.launch_urgent_reduce(
                stream.stream_ref(),
                &bufs.u_in,
                &mut bufs.u_out,
                bufs.u_n,
                128,
                bufs.u_blocks,
            )?;
        }
        ctrl.stream_synchronize(stream.stream_ref())?;

        let mut lats = Vec::with_capacity(24);
        for _ in 0..24 {
            ev_s.record(stream.stream_ref())?;
            ctrl.launch_urgent_reduce(
                stream.stream_ref(),
                &bufs.u_in,
                &mut bufs.u_out,
                bufs.u_n,
                128,
                bufs.u_blocks,
            )?;
            ev_e.record(stream.stream_ref())?;
            ev_e.synchronize()?;
            lats.push(f64::from(ev_s.elapsed_ms(&ev_e)?));
        }
        linear_p95_ms(&lats)
    }

    fn build_nway_partition_plan(
        total_sms: i32,
        min_part: i32,
        align: i32,
        requested_workers: usize,
    ) -> Option<Vec<i32>> {
        if requested_workers < 2 || min_part <= 0 || total_sms < min_part * 2 {
            return None;
        }
        let step = align.max(min_part).max(1);
        let max_parts = (total_sms / step).min(8) as usize;
        let k = requested_workers.min(max_parts);
        if k < 2 {
            return None;
        }
        let per = ((total_sms / (k as i32)) / step).max(1) * step;
        let per = if per * ((k - 1) as i32) + min_part <= total_sms {
            per
        } else {
            step
        };
        let mut parts = vec![per; k - 1];
        let carved: i32 = parts.iter().sum();
        let rem = total_sms - carved;
        if rem < min_part {
            return None;
        }
        parts.push(rem.min(total_sms - carved));
        Some(parts)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_gpu_window(
        ctrl: &SiliconController,
        telemetry: &Arc<dyn TelemetryProvider>,
        nvml_idx: u32,
        urgent_stream: StreamRef<'_>,
        bg_stream: StreamRef<'_>,
        extra_worker_streams: &[StreamRef<'_>],
        bufs: &mut KernelBuffers,
        window_s: f64,
    ) -> Result<(Vec<f64>, u64, f64, f64, f64)> {
        ctrl.bind_device()?;

        // Warmup 2 urgent + 1 bg launch before opening sampler window.
        for _ in 0..2 {
            ctrl.launch_urgent_reduce(
                urgent_stream,
                &bufs.u_in,
                &mut bufs.u_out,
                bufs.u_n,
                128,
                bufs.u_blocks,
            )?;
        }
        ctrl.launch_fma_compute(
            bg_stream,
            &mut bufs.bg_fma,
            bufs.bg_fma_n,
            320,
            bufs.bg_fma_blocks,
        )?;
        ctrl.stream_synchronize(urgent_stream)?;
        ctrl.stream_synchronize(bg_stream)?;

        let sampler = GenericPowerSampler::start(
            Arc::clone(telemetry),
            nvml_idx,
            ((window_s * 1000.0).ceil() as u64).max(100),
            25,
        )?;

        let ev_s = CudaEvent::new(true)?;
        let ev_e = CudaEvent::new(true)?;
        let target_dur = Duration::from_secs_f64(window_s);
        let t_start = Instant::now();

        let mut latencies_ms = Vec::with_capacity(256);
        let mut bg_launches = 0u64;
        let mut step_idx = 0usize;

        while t_start.elapsed() < target_dur {
            // Queue background compute wave on background stream(s) to contend with urgent work.
            ctrl.launch_fma_compute(
                bg_stream,
                &mut bufs.bg_fma,
                bufs.bg_fma_n,
                320,
                bufs.bg_fma_blocks,
            )?;
            bg_launches += 1;

            if !extra_worker_streams.is_empty() {
                let ws = extra_worker_streams[step_idx % extra_worker_streams.len()];
                ctrl.launch_fma_compute(
                    ws,
                    &mut bufs.bg_fma,
                    bufs.bg_fma_n,
                    160,
                    (bufs.bg_fma_blocks / 2).max(8),
                )?;
                bg_launches += 1;
            }

            ev_s.record(urgent_stream)?;
            ctrl.launch_urgent_reduce(
                urgent_stream,
                &bufs.u_in,
                &mut bufs.u_out,
                bufs.u_n,
                128,
                bufs.u_blocks,
            )?;
            ev_e.record(urgent_stream)?;
            ev_e.synchronize()?;
            latencies_ms.push(f64::from(ev_s.elapsed_ms(&ev_e)?));
            step_idx += 1;
        }

        // R3-07: Drain ALL active streams before stopping power sampler so tail energy is captured.
        ctrl.stream_synchronize(urgent_stream)?;
        ctrl.stream_synchronize(bg_stream)?;
        for &ws in extra_worker_streams {
            ctrl.stream_synchronize(ws)?;
        }

        let energy_win = sampler.stop()?;
        let urgent_ops = latencies_ms.len() as u64;
        let bg_progress = bg_launches as f64;
        Ok((
            latencies_ms,
            urgent_ops,
            bg_progress,
            energy_win.energy_j,
            energy_win.duration_s,
        ))
    }

    fn backend_for_device(
        ctrl: &SiliconController,
        telemetry: &Arc<dyn TelemetryProvider>,
    ) -> Result<Box<dyn GpuPartitionBackend>> {
        let meta = ctrl.query_meta()?;
        if meta.supports_green_ctx && meta.sm_info.total_sms >= meta.sm_info.min_partition_size * 2 {
            let align = meta
                .sm_info
                .min_partition_size
                .max(meta.sm_info.coscheduled_alignment)
                .max(1);
            let targets: Vec<i32> = [1, 2, 3]
                .into_iter()
                .map(|m| m * align)
                .filter(|&t| meta.sm_info.total_sms - t >= meta.sm_info.min_partition_size)
                .collect();
            if !targets.is_empty() {
                if let Ok(gc) =
                    CudaGreenContextBackend::new_with_telemetry(ctrl, &targets, Some(telemetry.as_ref()))
                {
                    return Ok(Box::new(gc));
                }
            }
        }
        let sp = CudaStreamPriorityBackend::new_with_telemetry(
            ctrl.device_index(),
            Some(telemetry.as_ref()),
        )?;
        Ok(Box::new(sp))
    }

    struct LiveGpuDevice {
        nvml_idx: u32,
        caps: DeviceCapabilities,
        ctrl: SiliconController,
        bufs: KernelBuffers,
        solo_p95_ms: f64,
        base_sla_ms: f64,
        nominal_power_w: f64,
        power_bounds_w: Option<(f64, f64)>,
        initial_power_w: Option<f64>,
    }

    struct ArmGpuOutput {
        latencies_ms: Vec<f64>,
        urgent_ops: u64,
        bg_progress: f64,
        energy_j: f64,
        duration_s: f64,
    }

    fn run_arm_across_devices(
        devices: &mut [LiveGpuDevice],
        stream_pairs: &[(u64, u64)],
        extra_streams_dev0: &[u64],
        telemetry: &Arc<dyn TelemetryProvider>,
        window_s: f64,
    ) -> Result<Vec<ArmGpuOutput>> {
        if devices.len() != stream_pairs.len() {
            return Err(CoreWeirError::Hierarchy(format!(
                "device count ({}) != stream pair count ({})",
                devices.len(),
                stream_pairs.len()
            )));
        }
        if devices.len() == 1 {
            let dev = &mut devices[0];
            let (u_raw, bg_raw) = stream_pairs[0];
            // SAFETY: Streams live inside the active backend for the duration of this window.
            let u_s = unsafe { StreamRef::from_raw_unchecked(u_raw) };
            // SAFETY: Streams live inside the active backend for the duration of this window.
            let bg_s = unsafe { StreamRef::from_raw_unchecked(bg_raw) };
            let extra_refs: Vec<StreamRef<'_>> = extra_streams_dev0
                .iter()
                // SAFETY: Streams live inside `GreenContextNwaySplit` for the duration of this window.
                .map(|&h| unsafe { StreamRef::from_raw_unchecked(h) })
                .collect();
            let (latencies_ms, urgent_ops, bg_progress, energy_j, duration_s) = run_gpu_window(
                &dev.ctrl,
                telemetry,
                dev.nvml_idx,
                u_s,
                bg_s,
                &extra_refs,
                &mut dev.bufs,
                window_s,
            )?;
            return Ok(vec![ArmGpuOutput {
                latencies_ms,
                urgent_ops,
                bg_progress,
                energy_j,
                duration_s,
            }]);
        }

        let results: Vec<Result<ArmGpuOutput>> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(devices.len());
            for (dev, &(u_raw, bg_raw)) in devices.iter_mut().zip(stream_pairs.iter()) {
                let tel = Arc::clone(telemetry);
                handles.push(scope.spawn(move || {
                    // SAFETY: Streams live inside the active per-device backend for this window.
                    let u_s = unsafe { StreamRef::from_raw_unchecked(u_raw) };
                    // SAFETY: Streams live inside the active per-device backend for this window.
                    let bg_s = unsafe { StreamRef::from_raw_unchecked(bg_raw) };
                    let (latencies_ms, urgent_ops, bg_progress, energy_j, duration_s) =
                        run_gpu_window(
                            &dev.ctrl,
                            &tel,
                            dev.nvml_idx,
                            u_s,
                            bg_s,
                            &[],
                            &mut dev.bufs,
                            window_s,
                        )?;
                    Ok(ArmGpuOutput {
                        latencies_ms,
                        urgent_ops,
                        bg_progress,
                        energy_j,
                        duration_s,
                    })
                }));
            }
            handles
                .into_iter()
                .map(|h| {
                    h.join().unwrap_or_else(|_| {
                        Err(CoreWeirError::Hierarchy(
                            "Multi-GPU worker thread panicked during window execution".to_string(),
                        ))
                    })
                })
                .collect()
        });

        results.into_iter().collect()
    }

    pub fn execute_live_hierarchy(cfg: &LiveHierarchyConfig) -> Result<LiveHierarchyReport> {
        let telemetry = discover_telemetry()?;
        let os_prov = OsTelemetryProvider::new()?;
        let cuda_n = device_count()?;
        if cuda_n <= 0 {
            return Err(CoreWeirError::TelemetryUnavailable(
                "No CUDA GPU devices detected".to_string(),
            ));
        }

        let multi_gpu = cuda_n >= 2 && cfg.workers >= 2;
        let device_ordinals: Vec<i32> = if multi_gpu {
            let nw = cfg.workers.min(cuda_n as usize) as i32;
            (0..nw).collect()
        } else {
            if cfg.device_index >= cuda_n {
                return Err(CoreWeirError::TelemetryUnavailable(format!(
                    "Requested device_index {} out of range ({} CUDA devices)",
                    cfg.device_index, cuda_n
                )));
            }
            vec![cfg.device_index]
        };

        let mut devices = Vec::with_capacity(device_ordinals.len());
        for &cuda_idx in &device_ordinals {
            let ctrl = SiliconController::new(cuda_idx)?;
            let meta = ctrl.query_meta()?;
            let nvml_idx = match_nvml_device(telemetry.as_ref(), &meta.pci_bus_id, cuda_idx)?;
            let caps = telemetry.device_capabilities(nvml_idx)?;
            let snap = telemetry.snapshot(nvml_idx)?;
            let power_bounds_w = telemetry.power_limit_bounds_w(nvml_idx).ok().flatten();
            let nominal_power_w = snap
                .power_limit_w
                .or(snap.power_default_limit_w)
                .or(power_bounds_w.map(|(_, hi)| hi))
                .ok_or_else(|| {
                    CoreWeirError::TelemetryUnavailable(format!(
                        "GPU {} ({}) reported no power limit or power bounds",
                        nvml_idx, caps.name
                    ))
                })?;
            let mut bufs = KernelBuffers::allocate(&ctrl, meta.sm_info.total_sms)?;
            let solo_p95_ms = measure_solo_p95_ms(&ctrl, &mut bufs)?;
            let base_sla_ms = (solo_p95_ms * 2.5).max(0.15);
            devices.push(LiveGpuDevice {
                nvml_idx,
                caps,
                ctrl,
                bufs,
                solo_p95_ms,
                base_sla_ms,
                nominal_power_w,
                power_bounds_w,
                initial_power_w: snap.power_w,
            });
        }

        let mut nway_split: Option<GreenContextNwaySplit> = None;
        let (n_workers, hardware_mode) = if multi_gpu {
            let nw = devices.len();
            (nw, format!("multi_gpu_{nw}_devices"))
        } else {
            let meta0 = devices[0].ctrl.query_meta()?;
            if cfg.workers >= 2 && meta0.supports_green_ctx {
                if let Some(parts) = build_nway_partition_plan(
                    meta0.sm_info.total_sms,
                    meta0.sm_info.min_partition_size,
                    meta0.sm_info.coscheduled_alignment,
                    cfg.workers,
                ) {
                    let split = devices[0].ctrl.create_nway_split(
                        &parts,
                        false,
                        meta0.supports_balanced_wq,
                        None,
                        true,
                    )?;
                    let verified_sets = devices[0].ctrl.probe_nway_sm_ids(&split, 16, 50_000)?;
                    let nw = verified_sets.len();
                    nway_split = Some(split);
                    (nw, format!("single_gpu_{nw}way_green_context"))
                } else {
                    (1, "single_gpu_1way".to_string())
                }
            } else {
                (1, "single_gpu_1way".to_string())
            }
        };

        let job_gpus = devices.len();
        let base_sla_ms =
            devices.iter().map(|d| d.base_sla_ms).sum::<f64>() / (devices.len() as f64);
        let nominal_gpu_power_w =
            devices.iter().map(|d| d.nominal_power_w).sum::<f64>() / (devices.len() as f64);
        let agg_bounds = devices.iter().filter_map(|d| d.power_bounds_w).reduce(
            |(lo_a, hi_a), (lo_b, hi_b)| (lo_a.max(lo_b), hi_a.min(hi_b)),
        );
        let mean_init_power_w = {
            let vals: Vec<f64> = devices.iter().filter_map(|d| d.initial_power_w).collect();
            if vals.is_empty() {
                None
            } else {
                Some(vals.iter().sum::<f64>() / (vals.len() as f64))
            }
        };

        let mut backends_base = Vec::with_capacity(devices.len());
        let mut backends_static = Vec::with_capacity(devices.len());
        let mut backends_health = Vec::with_capacity(devices.len());
        let mut backends_cw = Vec::with_capacity(devices.len());
        for dev in &devices {
            backends_base.push(backend_for_device(&dev.ctrl, &telemetry)?);
            let mut b_st = backend_for_device(&dev.ctrl, &telemetry)?;
            let last_idx = b_st.profiles().len().saturating_sub(1);
            b_st.select_profile(last_idx)?;
            backends_static.push(b_st);
            backends_health.push(backend_for_device(&dev.ctrl, &telemetry)?);
            backends_cw.push(backend_for_device(&dev.ctrl, &telemetry)?);
        }

        let mut l0_cfg = RooflineConfig::default();
        if let Some((min_w, max_w)) = agg_bounds {
            if max_w >= min_w {
                l0_cfg.min_power_w = min_w;
                l0_cfg.max_power_w = Some(nominal_gpu_power_w.clamp(min_w, max_w));
            }
        }

        let mut supervisor = NodeSupervisor::new(0, 0, backends_cw, base_sla_ms, l0_cfg)?;
        let risk_model = RiskModel::calibrated_prior();
        let site_assumptions = SiteAssumptions::from_measured_node(mean_init_power_w, 1.2, 1024);
        let site_policy = SitePolicy::new(site_assumptions);
        let mut coordinator = ClusterCoordinator::new(
            risk_model.clone(),
            base_sla_ms,
            nominal_gpu_power_w,
            agg_bounds,
            0.35,
        )?;
        let mut health_coord = ClusterCoordinator::new(
            risk_model.clone(),
            base_sla_ms,
            nominal_gpu_power_w,
            agg_bounds,
            0.35,
        )?;

        let mut base_rounds = Vec::with_capacity(cfg.rounds);
        let mut static_rounds = Vec::with_capacity(cfg.rounds);
        let mut health_rounds = Vec::with_capacity(cfg.rounds);
        let mut cw_rounds = Vec::with_capacity(cfg.rounds);
        let mut paired_gain_base_pct = Vec::with_capacity(cfg.rounds);
        let mut paired_gain_split_pct = Vec::with_capacity(cfg.rounds);

        let mut last_os_host = os_prov.snapshot()?;
        let mut last_loopback = probe_loopback_fabric(128 * 1024, 15)?;
        let mut final_site_budget =
            site_policy.compute_budget(&ClusterTelemetrySummary::default(), false);
        let mut last_site_impact: Option<SiteImpact> = None;

        for round in 0..cfg.rounds {
            let os_host = os_prov.snapshot()?;
            let loopback = probe_loopback_fabric(128 * 1024, 15)?;
            let burst = round % 2 == 1;

            let mut graph = Graph::from_measured_host_fabric(&os_host.nics, &loopback, 1.0)?;
            let (src, dst) = graph.default_endpoints()?;
            if burst {
                let _ = graph.degrade_lowest_latency_lane(src, 0.5);
            }
            let total_cap = graph.total_egress_capacity_gbps(src).max(0.5);
            let max_edge_cap = graph.max_egress_edge_capacity_gbps(src).max(0.2);
            let demand_gbps = if burst {
                (max_edge_cap * 1.10).min(total_cap * 0.72).max(0.2)
            } else {
                (total_cap * 0.40).max(0.2)
            };

            let extra_raw_dev0: Vec<u64> = match &nway_split {
                Some(sp) => (1..sp.partition_count())
                    .filter_map(|i| sp.stream(i))
                    .collect(),
                None => Vec::new(),
            };

            // 1. Baseline arm (profile 0 unpartitioned + OSPF + First-Fit unverified)
            for b in &mut backends_base {
                b.select_profile(0)?;
            }
            let b_streams: Vec<(u64, u64)> = backends_base
                .iter()
                .map(|b| {
                    let p = b.active_profile();
                    (p.urgent_stream, p.background_stream)
                })
                .collect();
            let b_outs = run_arm_across_devices(
                &mut devices,
                &b_streams,
                &extra_raw_dev0,
                &telemetry,
                cfg.window_s,
            )?;

            let mut b_useful = 0u64;
            let mut b_bg = 0.0_f64;
            let mut b_ej = 0.0_f64;
            let mut b_sla_sum = 0.0_f64;
            let mut b_fleet = Vec::with_capacity(devices.len());
            for (gid, (dev, out)) in devices.iter().zip(b_outs.iter()).enumerate() {
                let snap = telemetry.snapshot(dev.nvml_idx)?;
                let p95 = linear_p95_ms(&out.latencies_ms)?;
                let hits = out
                    .latencies_ms
                    .iter()
                    .filter(|&&l| l <= base_sla_ms)
                    .count();
                let sla = if out.latencies_ms.is_empty() {
                    1.0
                } else {
                    (hits as f64) / (out.latencies_ms.len() as f64)
                };
                b_useful += ((out.urgent_ops as f64) * sla).round() as u64;
                b_bg += out.bg_progress;
                b_ej += out.energy_j;
                b_sla_sum += sla;
                b_fleet.push(GpuRecord::from_measured_telemetry_with_model(
                    gid,
                    &dev.caps,
                    &snap,
                    &os_host,
                    p95,
                    base_sla_ms,
                    &risk_model,
                )?);
            }
            let b_sla = b_sla_sum / (devices.len() as f64);
            let b_ospf = ospf_route(&graph, src, dst, demand_gbps)?;
            let b_ff = evaluate_placement(
                &b_fleet,
                &place_first_fit(&b_fleet, job_gpus)?,
                "first_fit",
                "Health-blind first-fit",
                DEFAULT_HOURS,
                DEFAULT_CKPT_MIN,
                DEFAULT_RESTART_MIN,
            )?;
            let b_check = verify_plan(
                "static",
                "Static baseline",
                b_ospf,
                b_ff,
                false,
                false,
                0.35,
                COMM_SHARE,
            )?;
            let ref_bg = b_bg.max(1.0);

            base_rounds.push(LiveRoundMetrics {
                useful_ops: b_useful,
                bg_ops: b_bg,
                bg_shortfall: 0.0,
                energy_j: b_ej,
                eta_cw: (b_useful as f64) / b_ej.max(1e-6),
                mean_sla: b_sla,
                eff_loss: b_check.effective_time_loss,
                twin_rejections: 0,
                unsafe_plans_executed: usize::from(!b_check.passed()),
                failovers: 0,
                offline_steps: 0,
                switches: 0,
                power_trims: 0,
            });

            // 2. Static Split arm (widest SM split + OSPF + First-Fit unverified)
            let s_streams: Vec<(u64, u64)> = backends_static
                .iter()
                .map(|b| {
                    let p = b.active_profile();
                    (p.urgent_stream, p.background_stream)
                })
                .collect();
            let s_outs = run_arm_across_devices(
                &mut devices,
                &s_streams,
                &extra_raw_dev0,
                &telemetry,
                cfg.window_s,
            )?;

            let mut s_useful = 0u64;
            let mut s_bg = 0.0_f64;
            let mut s_ej = 0.0_f64;
            let mut s_sla_sum = 0.0_f64;
            let mut s_fleet = Vec::with_capacity(devices.len());
            for (gid, (dev, out)) in devices.iter().zip(s_outs.iter()).enumerate() {
                let snap = telemetry.snapshot(dev.nvml_idx)?;
                let p95 = linear_p95_ms(&out.latencies_ms)?;
                let hits = out
                    .latencies_ms
                    .iter()
                    .filter(|&&l| l <= base_sla_ms)
                    .count();
                let sla = if out.latencies_ms.is_empty() {
                    1.0
                } else {
                    (hits as f64) / (out.latencies_ms.len() as f64)
                };
                s_useful += ((out.urgent_ops as f64) * sla).round() as u64;
                s_bg += out.bg_progress;
                s_ej += out.energy_j;
                s_sla_sum += sla;
                s_fleet.push(GpuRecord::from_measured_telemetry_with_model(
                    gid,
                    &dev.caps,
                    &snap,
                    &os_host,
                    p95,
                    base_sla_ms,
                    &risk_model,
                )?);
            }
            let s_sla = s_sla_sum / (devices.len() as f64);
            let s_ospf = ospf_route(&graph, src, dst, demand_gbps)?;
            let s_ff = evaluate_placement(
                &s_fleet,
                &place_first_fit(&s_fleet, job_gpus)?,
                "first_fit",
                "Health-blind first-fit",
                DEFAULT_HOURS,
                DEFAULT_CKPT_MIN,
                DEFAULT_RESTART_MIN,
            )?;
            let s_check = verify_plan(
                "static_split",
                "Static split baseline",
                s_ospf,
                s_ff,
                false,
                false,
                0.35,
                COMM_SHARE,
            )?;

            static_rounds.push(LiveRoundMetrics {
                useful_ops: s_useful,
                bg_ops: s_bg,
                bg_shortfall: (ref_bg - s_bg).max(0.0),
                energy_j: s_ej,
                eta_cw: (s_useful as f64) / s_ej.max(1e-6),
                mean_sla: s_sla,
                eff_loss: s_check.effective_time_loss,
                twin_rejections: 0,
                unsafe_plans_executed: usize::from(!s_check.passed()),
                failovers: 0,
                offline_steps: 0,
                switches: 0,
                power_trims: 0,
            });

            // 3. Health-Only arm (unpartitioned L0 + L2 LP + SoH + SafetyTwin)
            for b in &mut backends_health {
                b.select_profile(0)?;
            }
            let h_streams: Vec<(u64, u64)> = backends_health
                .iter()
                .map(|b| {
                    let p = b.active_profile();
                    (p.urgent_stream, p.background_stream)
                })
                .collect();
            let h_outs = run_arm_across_devices(
                &mut devices,
                &h_streams,
                &extra_raw_dev0,
                &telemetry,
                cfg.window_s,
            )?;

            let mut h_useful = 0u64;
            let mut h_bg = 0.0_f64;
            let mut h_ej = 0.0_f64;
            let mut h_sla_sum = 0.0_f64;
            let mut h_snaps = Vec::with_capacity(devices.len());
            let mut h_p95s = Vec::with_capacity(devices.len());
            for (dev, out) in devices.iter().zip(h_outs.iter()) {
                let snap = telemetry.snapshot(dev.nvml_idx)?;
                let p95 = linear_p95_ms(&out.latencies_ms)?;
                let hits = out
                    .latencies_ms
                    .iter()
                    .filter(|&&l| l <= base_sla_ms)
                    .count();
                let sla = if out.latencies_ms.is_empty() {
                    1.0
                } else {
                    (hits as f64) / (out.latencies_ms.len() as f64)
                };
                h_useful += ((out.urgent_ops as f64) * sla).round() as u64;
                h_bg += out.bg_progress;
                h_ej += out.energy_j;
                h_sla_sum += sla;
                h_snaps.push(snap);
                h_p95s.push(p95);
            }
            let h_sla = h_sla_sum / (devices.len() as f64);
            let h_obs: Vec<MeasuredGpuObservation<'_>> = devices
                .iter()
                .zip(h_snaps.iter().zip(h_p95s.iter()))
                .map(|(dev, (snap, &p95))| MeasuredGpuObservation {
                    capabilities: &dev.caps,
                    snapshot: snap,
                    p95_ms: p95,
                    target_sla_ms: base_sla_ms,
                })
                .collect();
            let h_fleet = health_coord.build_live_fleet(&h_obs, &os_host)?;
            let h_budget = site_policy.compute_budget(&ClusterTelemetrySummary::default(), false);
            let mut h_rej = 0usize;
            let mut h_unsafe = 0usize;
            let h_loss = match health_coord.compute_directive(
                &graph,
                src,
                dst,
                demand_gbps,
                &h_fleet,
                &h_budget,
                job_gpus,
            ) {
                Ok(dir) => {
                    if !dir.verified_by_twin {
                        h_unsafe += 1;
                    }
                    let net_s = network_waste(dir.route.peak_load, COMM_SHARE);
                    (1.0 - (1.0 - dir.placement.rollback_share).max(0.0)
                        / (dir.placement.straggler_slowdown * (1.0 + net_s)))
                        .clamp(0.0, 1.0)
                }
                Err(_) => {
                    h_rej += 1;
                    0.0
                }
            };

            health_rounds.push(LiveRoundMetrics {
                useful_ops: h_useful,
                bg_ops: h_bg,
                bg_shortfall: (ref_bg - h_bg).max(0.0),
                energy_j: h_ej,
                eta_cw: (h_useful as f64) / h_ej.max(1e-6),
                mean_sla: h_sla,
                eff_loss: h_loss,
                twin_rejections: h_rej,
                unsafe_plans_executed: h_unsafe,
                failovers: 0,
                offline_steps: 0,
                switches: 0,
                power_trims: 0,
            });

            // 4. Full CoreWeir 4-Tier arm (L3 -> L2 -> L1 -> L0 closed loop across 2 sub-windows)
            let sub_windows = 2usize;
            let sub_s = (cfg.window_s / (sub_windows as f64)).max(0.15);
            let mut cw_useful = 0u64;
            let mut cw_bg = 0.0_f64;
            let mut cw_ej = 0.0_f64;
            let mut cw_sla_sum = 0.0_f64;
            let mut cw_loss_sum = 0.0_f64;
            let mut cw_rej = 0usize;
            let mut cw_unsafe = 0usize;
            let mut cw_failovers = 0usize;
            let mut cw_switches = 0usize;
            let mut cw_trims = 0usize;

            for _sub in 0..sub_windows {
                let cw_streams: Vec<(u64, u64)> = supervisor
                    .slots
                    .iter()
                    .map(|s| {
                        let p = s.backend.active_profile();
                        (p.urgent_stream, p.background_stream)
                    })
                    .collect();
                let outs = run_arm_across_devices(
                    &mut devices,
                    &cw_streams,
                    &extra_raw_dev0,
                    &telemetry,
                    sub_s,
                )?;
                let windows: Vec<LiveGpuWindow> = outs
                    .into_iter()
                    .map(|o| LiveGpuWindow {
                        latencies_ms: o.latencies_ms,
                        urgent_ops_completed: o.urgent_ops,
                        bg_progress: o.bg_progress,
                        energy_j: Some(o.energy_j),
                        duration_s: o.duration_s,
                    })
                    .collect();
                let step_rep = supervisor.step_live(&*telemetry, &os_host, &windows, &risk_model)?;

                cw_useful += step_rep.summary.useful_ops;
                cw_bg += step_rep.summary.bg_ops;
                cw_ej += step_rep.summary.energy_j;
                let mean_sub_sla = step_rep.summary.sla_compliance.iter().sum::<f64>()
                    / (step_rep.summary.sla_compliance.len().max(1) as f64);
                cw_sla_sum += mean_sub_sla;
                cw_failovers += step_rep.summary.failover_events;

                for dec in &step_rep.l0_decisions {
                    if dec.previous_label != dec.next_label {
                        cw_switches += 1;
                    }
                }
                for (dev, applied_cap) in devices.iter().zip(supervisor.applied_power_caps()) {
                    if applied_cap.is_some_and(|w| w < dev.nominal_power_w - 0.1) {
                        cw_trims += 1;
                    }
                }

                let mean_soh = step_rep.summary.soh_scores.iter().sum::<f64>()
                    / (step_rep.summary.soh_scores.len().max(1) as f64);
                let c_summary = ClusterTelemetrySummary {
                    total_useful_ops: step_rep.summary.useful_ops,
                    total_energy_j: step_rep.summary.energy_j,
                    cluster_eta_cw: step_rep.summary.node_eta_cw,
                    mean_sla_compliance: mean_sub_sla,
                    active_gpus: devices.len(),
                    degraded_gpus: step_rep.summary.degraded_gpus,
                    mean_soh,
                    twin_rejections: cw_rej,
                    unsafe_plans_executed: cw_unsafe,
                };
                final_site_budget = site_policy.compute_budget(&c_summary, false);

                let cw_obs: Vec<MeasuredGpuObservation<'_>> = devices
                    .iter()
                    .enumerate()
                    .map(|(i, dev)| MeasuredGpuObservation {
                        capabilities: &dev.caps,
                        snapshot: &step_rep.summary.snapshots[i],
                        p95_ms: step_rep
                            .l0_decisions
                            .get(i)
                            .map_or(0.0, |d| d.observed_p95_ms),
                        target_sla_ms: supervisor.slots[i].l0.sla_ms(),
                    })
                    .collect();
                let live_fleet = coordinator.build_live_fleet(&cw_obs, &os_host)?;
                match coordinator.compute_directive(
                    &graph,
                    src,
                    dst,
                    demand_gbps,
                    &live_fleet,
                    &final_site_budget,
                    job_gpus,
                ) {
                    Ok(dir) => {
                        if !dir.verified_by_twin {
                            cw_unsafe += 1;
                        }
                        supervisor.apply_directive(&dir)?;
                        let net_s = network_waste(dir.route.peak_load, COMM_SHARE);
                        let l = (1.0 - (1.0 - dir.placement.rollback_share).max(0.0)
                            / (dir.placement.straggler_slowdown * (1.0 + net_s)))
                            .clamp(0.0, 1.0);
                        cw_loss_sum += l;
                    }
                    Err(_) => {
                        cw_rej += 1;
                    }
                }
            }

            let cw_eta = (cw_useful as f64) / cw_ej.max(1e-6);
            let b_eta = (b_useful as f64) / b_ej.max(1e-6);
            let s_eta = (s_useful as f64) / s_ej.max(1e-6);
            paired_gain_base_pct.push(100.0 * (cw_eta - b_eta) / b_eta.max(1e-9));
            paired_gain_split_pct.push(100.0 * (cw_eta - s_eta) / s_eta.max(1e-9));

            cw_rounds.push(LiveRoundMetrics {
                useful_ops: cw_useful,
                bg_ops: cw_bg,
                bg_shortfall: (ref_bg - cw_bg).max(0.0),
                energy_j: cw_ej,
                eta_cw: cw_eta,
                mean_sla: cw_sla_sum / (sub_windows as f64),
                eff_loss: cw_loss_sum / (sub_windows as f64),
                twin_rejections: cw_rej,
                unsafe_plans_executed: cw_unsafe,
                failovers: cw_failovers,
                offline_steps: 0,
                switches: cw_switches,
                power_trims: cw_trims,
            });

            if round + 1 == cfg.rounds {
                let mut g_b = Graph::from_measured_host_fabric(&os_host.nics, &loopback, 1.0)?;
                let (gs, gd) = g_b.default_endpoints()?;
                let _ = g_b.degrade_lowest_latency_lane(gs, 0.5);
                let b_dem = (g_b.max_egress_edge_capacity_gbps(gs) * 1.10)
                    .min(g_b.total_egress_capacity_gbps(gs) * 0.72)
                    .max(0.2);
                let burst_routes = route_plans_for_graph(&g_b, gs, gd, b_dem)?;
                let mut snaps_last = Vec::with_capacity(devices.len());
                for dev in &devices {
                    snaps_last.push(telemetry.snapshot(dev.nvml_idx)?);
                }
                let obs_last: Vec<MeasuredGpuObservation<'_>> = devices
                    .iter()
                    .zip(snaps_last.iter())
                    .map(|(dev, snap)| MeasuredGpuObservation {
                        capabilities: &dev.caps,
                        snapshot: snap,
                        p95_ms: dev.solo_p95_ms,
                        target_sla_ms: dev.base_sla_ms,
                    })
                    .collect();
                let fleet_last = coordinator.build_live_fleet(&obs_last, &os_host)?;
                let ctrl_run = run_controller(
                    &g_b,
                    gs,
                    gd,
                    b_dem,
                    &fleet_last,
                    true,
                    false,
                    job_gpus,
                    0.35,
                    DEFAULT_CKPT_MIN,
                    COMM_SHARE,
                )?;
                last_site_impact = Some(site_impact(&ctrl_run, &burst_routes, &site_assumptions)?);
            }

            last_os_host = os_host;
            last_loopback = loopback;
        }

        if let Some(mut sp) = nway_split {
            let _ = sp.close();
        }

        let baseline = aggregate_live_rounds("static_first_fit_unpartitioned", &base_rounds);
        let ablation_static_split =
            aggregate_live_rounds("ablation_static_split", &static_rounds);
        let ablation_health_only =
            aggregate_live_rounds("ablation_health_only", &health_rounds);
        let coreweir = aggregate_live_rounds("coreweir_4tier", &cw_rounds);

        let (eta_cw_gain_pct, eta_cw_gain_pct_ci95) = mean_and_t_ci95(&paired_gain_base_pct);
        let (eta_cw_vs_static_split_pct, _) = mean_and_t_ci95(&paired_gain_split_pct);
        let sla_gain_pct_pts = 100.0 * (coreweir.mean_sla_compliance - baseline.mean_sla_compliance);
        let effective_time_loss_reduction =
            (baseline.effective_time_loss - coreweir.effective_time_loss).max(0.0);

        let site_impact_res = last_site_impact.ok_or_else(|| {
            CoreWeirError::Hierarchy("missing final site_impact calculation".to_string())
        })?;

        Ok(LiveHierarchyReport {
            config: LiveHierarchyConfigSummary {
                n_workers,
                rounds: cfg.rounds,
                window_s: cfg.window_s,
                device_name: devices[0].caps.name.clone(),
                hardware_mode,
            },
            os_host: last_os_host,
            loopback_fabric: last_loopback,
            final_site_budget,
            baseline,
            ablation_static_split,
            ablation_health_only,
            coreweir,
            eta_cw_gain_pct,
            eta_cw_gain_pct_ci95,
            sla_gain_pct_pts,
            effective_time_loss_reduction,
            eta_cw_vs_static_split_pct,
            site_impact: site_impact_res,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use coreweir::backend::{GpuVendor, PartitionCapability};

    fn test_caps() -> DeviceCapabilities {
        DeviceCapabilities {
            device_index: 0,
            name: "RTX 5080 Test".to_string(),
            vendor: GpuVendor::Nvidia,
            compute_capability: Some("12.0".to_string()),
            total_compute_units: 60,
            min_partition_size: 8,
            partition_alignment: 8,
            l2_cache_bytes: 48 * 1024 * 1024,
            total_memory_bytes: 16 * 1024 * 1024 * 1024,
            pci_bus_id: Some("00000000:01:00.0".to_string()),
            partition_capability: PartitionCapability::HardwareGreenContext,
            supports_balanced_wq: true,
            supports_power_cap: true,
            supports_hw_energy: true,
            power_bounds_w: Some((5.0, 130.0)),
            power_default_limit_w: Some(80.0),
        }
    }

    fn test_os() -> OsHostSnapshot {
        OsHostSnapshot {
            timestamp_s: 1.0,
            cpu_util_pct: 10.0,
            logical_cpus: 16,
            ram_total_bytes: 32 * 1024 * 1024 * 1024,
            ram_avail_bytes: 20 * 1024 * 1024 * 1024,
            ram_used_pct: 37.5,
            proc_rss_bytes: 32 * 1024 * 1024,
            proc_cpu_pct: 0.5,
            nics: Vec::new(),
        }
    }

    #[test]
    fn site_policy_and_cluster_coordinator_work_with_measured_bounds() {
        let mut cfg = LiveHierarchyConfig::default();
        assert!(cfg.validate().is_ok());
        cfg.workers = 0;
        assert!(cfg.validate().is_err());

        let site = SitePolicy::new(SiteAssumptions::from_measured_node(Some(55.0), 1.2, 1024));
        let budget = site.compute_budget(&ClusterTelemetrySummary::default(), false);
        assert!(budget.site_power_budget_w <= budget.nominal_site_power_w);

        let mut g = Graph::new();
        let a = g.add_node("Host-Pod");
        let b = g.add_node("Fabric-Sink");
        g.add_edge_by_name("Host-Pod", "Lane-0", 100.0, 0.5).unwrap();
        g.add_edge_by_name("Lane-0", "Fabric-Sink", 100.0, 0.5).unwrap();
        g.add_edge_by_name("Host-Pod", "Lane-1", 100.0, 1.0).unwrap();
        g.add_edge_by_name("Lane-1", "Fabric-Sink", 100.0, 1.0).unwrap();

        let caps = test_caps();
        let os = test_os();
        let snap = GpuSnapshot {
            temp_c: Some(55),
            temp_slowdown_c: Some(87),
            power_w: Some(45.0),
            power_limit_w: Some(55.0),
            gpu_util_pct: Some(70),
            ..GpuSnapshot::default()
        };

        let mut coord = ClusterCoordinator::new(
            RiskModel::calibrated_prior(),
            0.5,
            55.0,
            Some((5.0, 130.0)),
            0.35,
        )
        .unwrap();
        let fleet = coord
            .build_live_fleet(
                &[MeasuredGpuObservation {
                    capabilities: &caps,
                    snapshot: &snap,
                    p95_ms: 0.2,
                    target_sla_ms: 0.5,
                }],
                &os,
            )
            .unwrap();
        let dir = coord
            .compute_directive(&g, a, b, 50.0, &fleet, &budget, 1)
            .unwrap();
        assert!(dir.verified_by_twin);
        assert!(dir.per_gpu_power_cap_w.unwrap() >= 5.0);
        assert!(dir.per_gpu_power_cap_w.unwrap() <= 130.0);
    }
}
