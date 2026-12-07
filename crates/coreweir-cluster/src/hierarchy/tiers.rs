//! Tier 3 (`SitePolicy`), Tier 2 (`ClusterCoordinator`), and Tier 1 (`NodeSupervisor`) controllers.

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use coreweir::_internal::pci::find_matching_device_index;
use coreweir::backend::{DeviceCapabilities, GpuPartitionBackend};
use coreweir::error::{CoreWeirError, Result};
use coreweir::nvml::GpuSnapshot;
use coreweir::os_telemetry::OsHostSnapshot;
use coreweir::roofline::{
    RooflineConfig, RooflineDecision, RooflineEtaController, RooflineObservation,
};
use coreweir::telemetry::TelemetryProvider;

use crate::impact::SiteAssumptions;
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

    #[cfg(any(feature = "cuda", feature = "driver"))]
    pub(crate) fn slot_streams(&self) -> Vec<(u64, u64)> {
        self.slots
            .iter()
            .map(|s| {
                let p = s.backend.active_profile();
                (p.urgent_stream, p.background_stream)
            })
            .collect()
    }

    #[cfg(any(feature = "cuda", feature = "driver"))]
    pub(crate) fn slot_sla_ms(&self, idx: usize) -> f64 {
        self.slots[idx].l0.sla_ms()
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
    let fallback = caps.device_index.min(count.saturating_sub(1));
    find_matching_device_index(caps.pci_bus_id.as_deref(), count, Some(fallback), |idx| {
        telemetry
            .device_capabilities(idx)
            .ok()
            .and_then(|c| c.pci_bus_id)
    })
    .unwrap_or(fallback)
}
