//! Deterministic digital safety twin verifying combined route and GPU placement plans.
//!
//! - Uses [`place_min_waste`] (joint crash + thermal straggler optimization) for `SoH`-aware
//!   placement.
//! - Exposes both `additive_wasted_share` and multiplicative `effective_time_loss`.
//! - Uses explicit deterministic tuple ordering
//!   `(wasted_share_quantized, peak_load, mean_latency_ms, needs_controller)` when selecting
//!   the winning passing plan.

use std::cmp::Ordering;
use std::time::Instant;

use coreweir::error::{CoreWeirError, Result};
use crate::placement::{
    evaluate_placement, place_first_fit, place_min_waste, PlacementPlan, DEFAULT_HOURS,
    DEFAULT_RESTART_MIN,
};
use crate::routing::{network_waste, route_plans_for_graph, Graph, RoutePlan, RoutePlans, PFC_CEILING};
use crate::soh::{GpuRecord, SOH_MIN};

/// Verification outcome for a single candidate `(route, placement)` plan.
#[derive(Debug, Clone)]
pub struct PlanCheck {
    /// Plan identifier (`"static"`, `"route_only"`, `"coreweir"`, or `"offline"`).
    pub plan_id: String,
    /// Human-readable description.
    pub label: String,
    /// Candidate routing plan.
    pub route: RoutePlan,
    /// Candidate GPU placement plan.
    pub placement: PlacementPlan,
    /// Whether this plan requires an active centralized controller link.
    pub needs_controller: bool,
    /// Safety invariant violations; empty when [`Self::passed`] is `true`.
    pub reasons: Vec<String>,
    /// Reference additive waste share `min(1.0, placement.wasted_share + network_waste)`.
    pub additive_wasted_share: f64,
    /// Alias for `additive_wasted_share`.
    pub wasted_share: f64,
    /// Multiplicative effective time loss
    /// `1 - max(0, 1 - rollback_share) / (straggler_slowdown * (1 + network_stretch))`.
    pub effective_time_loss: f64,
}

impl PlanCheck {
    /// Returns `true` iff no safety invariants were violated.
    #[inline]
    #[must_use]
    pub fn passed(&self) -> bool {
        self.reasons.is_empty()
    }
}

/// Full output of a controller decision cycle across all candidate plans.
#[derive(Debug, Clone)]
pub struct ControllerRun {
    /// Whether burst / degraded-trunk demand was active.
    pub burst: bool,
    /// Whether centralized controller link was unavailable.
    pub offline: bool,
    /// Collective communication share of a training step.
    pub comm_share: f64,
    /// Evaluated `OSPF`, `LP`, and `WCMP` routing plans.
    pub routes: RoutePlans,
    /// Evaluated health-blind first-fit placement.
    pub first_fit_placement: PlacementPlan,
    /// Evaluated joint waste-minimizing `SoH`-aware placement.
    pub health_placement: PlacementPlan,
    /// All 4 safety-twin evaluations (`static`, `route_only`, `coreweir`, `offline`).
    pub checks: Vec<PlanCheck>,
    /// Deterministic lowest-waste passing plan selected by the twin.
    pub selected: PlanCheck,
    /// Static baseline (`OSPF` + health-blind first-fit) for savings comparison.
    pub baseline: PlanCheck,
    /// Controller execution wall-clock time in milliseconds.
    pub total_ms: f64,
}

/// Multiplicative effective time loss:
/// `1 - max(0, 1 - rollback_share) / (straggler_slowdown * (1 + net_stretch))`, clamped to `[0, 1]`.
#[inline]
pub(crate) fn compute_effective_time_loss(
    rollback_share: f64,
    straggler_slowdown: f64,
    net_stretch: f64,
) -> f64 {
    (1.0 - (1.0 - rollback_share).max(0.0) / (straggler_slowdown * (1.0 + net_stretch)))
        .clamp(0.0, 1.0)
}

/// Evaluates safety invariants (`PFC_CEILING`, `SOH_MIN`, `crash_limit`, `offline`) for one plan.
#[allow(clippy::too_many_arguments)]
pub fn verify_plan(
    plan_id: impl Into<String>,
    label: impl Into<String>,
    route: RoutePlan,
    placement: PlacementPlan,
    needs_controller: bool,
    offline: bool,
    crash_limit: f64,
    comm_share: f64,
) -> Result<PlanCheck> {
    if !crash_limit.is_finite() || !(0.0..=1.0).contains(&crash_limit) {
        return Err(CoreWeirError::SafetyTwin(format!(
            "crash_limit must be in [0, 1], got {crash_limit}"
        )));
    }
    if !comm_share.is_finite() || !(0.0..=1.0).contains(&comm_share) {
        return Err(CoreWeirError::SafetyTwin(format!(
            "comm_share must be in [0, 1], got {comm_share}"
        )));
    }

    let mut reasons = Vec::new();
    if route.peak_load > PFC_CEILING {
        reasons.push(format!(
            "Peak link load {:.1}% > {:.0}% RoCEv2 PFC ceiling",
            route.peak_load * 100.0,
            PFC_CEILING * 100.0
        ));
    }
    if placement.n_below_soh > 0 {
        reasons.push(format!(
            "{} training GPUs below SoH {:.0}% (min {:.1}%)",
            placement.n_below_soh, SOH_MIN, placement.min_soh
        ));
    }
    if placement.crash_prob > crash_limit {
        reasons.push(format!(
            "24 h crash risk {:.1}% > {:.0}% limit",
            placement.crash_prob * 100.0,
            crash_limit * 100.0
        ));
    }
    if offline && needs_controller {
        reasons.push("Needs controller link (offline mode active)".to_string());
    }

    let net_stretch = network_waste(route.peak_load, comm_share);
    let additive_wasted_share = (placement.additive_wasted_share + net_stretch).min(1.0);
    let effective_time_loss = compute_effective_time_loss(
        placement.rollback_share,
        placement.straggler_slowdown,
        net_stretch,
    );

    Ok(PlanCheck {
        plan_id: plan_id.into(),
        label: label.into(),
        route,
        placement,
        needs_controller,
        reasons,
        additive_wasted_share,
        wasted_share: additive_wasted_share,
        effective_time_loss,
    })
}

fn compare_passing_plans(a: &PlanCheck, b: &PlanCheck) -> Ordering {
    let aq = (a.wasted_share * 1_000_000.0).round() as i64;
    let bq = (b.wasted_share * 1_000_000.0).round() as i64;
    aq.cmp(&bq)
        .then_with(|| a.route.peak_load.total_cmp(&b.route.peak_load))
        .then_with(|| a.route.mean_latency_ms.total_cmp(&b.route.mean_latency_ms))
        .then_with(|| a.needs_controller.cmp(&b.needs_controller))
        .then_with(|| a.plan_id.cmp(&b.plan_id))
}

struct TwinPlans {
    routes: RoutePlans,
    first_fit_placement: PlacementPlan,
    health_placement: PlacementPlan,
}

struct TwinMode {
    burst: bool,
    offline: bool,
    crash_limit: f64,
    comm_share: f64,
}

fn evaluate_controller_plans(plans: TwinPlans, mode: TwinMode, t0: Instant) -> Result<ControllerRun> {
    let TwinPlans {
        routes,
        first_fit_placement,
        health_placement,
    } = plans;
    let specs = [
        (
            "static",
            "Static baseline: OSPF + health-blind placement",
            &routes.ospf,
            &first_fit_placement,
            false,
        ),
        (
            "route_only",
            "Network-only fix: LP split + health-blind placement",
            &routes.lp,
            &first_fit_placement,
            true,
        ),
        (
            "coreweir",
            "CoreWeir: LP split + SoH-aware placement",
            &routes.lp,
            &health_placement,
            true,
        ),
        (
            "offline",
            "CoreWeir offline: local WCMP + cached SoH placement",
            &routes.wcmp,
            &health_placement,
            false,
        ),
    ];

    let mut checks = Vec::with_capacity(specs.len());
    for (pid, lbl, route, placement, needs_ctrl) in specs {
        checks.push(verify_plan(
            pid,
            lbl,
            route.clone(),
            placement.clone(),
            needs_ctrl,
            mode.offline,
            mode.crash_limit,
            mode.comm_share,
        )?);
    }

    let selected = checks
        .iter()
        .filter(|c| c.passed())
        .min_by(|a, b| compare_passing_plans(a, b))
        .cloned()
        .ok_or_else(|| {
            CoreWeirError::SafetyTwin(
                "Safety twin rejected every plan; keep current config and alert operator."
                    .to_string(),
            )
        })?;

    let baseline = checks[0].clone();
    let total_ms = t0.elapsed().as_secs_f64() * 1000.0;

    Ok(ControllerRun {
        burst: mode.burst,
        offline: mode.offline,
        comm_share: mode.comm_share,
        routes,
        first_fit_placement,
        health_placement,
        checks,
        selected,
        baseline,
        total_ms,
    })
}

/// Runs the CoreWeir route + placement + safety twin controller on `graph` for a `k`-GPU job.
#[allow(clippy::too_many_arguments)]
pub fn run_controller(
    graph: &Graph,
    source: usize,
    target: usize,
    demand_gbps: f64,
    fleet: &[GpuRecord],
    burst: bool,
    offline: bool,
    k: usize,
    crash_limit: f64,
    ckpt_min: f64,
    comm_share: f64,
) -> Result<ControllerRun> {
    let t0 = Instant::now();
    let routes = route_plans_for_graph(graph, source, target, demand_gbps)?;

    let ff_idx = place_first_fit(fleet, k)?;
    let health_idx = place_min_waste(fleet, k, ckpt_min, DEFAULT_RESTART_MIN)?;

    let first_fit_placement = evaluate_placement(
        fleet,
        &ff_idx,
        "first_fit",
        "Health-blind first-fit",
        DEFAULT_HOURS,
        ckpt_min,
        DEFAULT_RESTART_MIN,
    )?;
    let health_placement = evaluate_placement(
        fleet,
        &health_idx,
        "health",
        "SoH-aware waste-minimizing placement",
        DEFAULT_HOURS,
        ckpt_min,
        DEFAULT_RESTART_MIN,
    )?;

    evaluate_controller_plans(
        TwinPlans {
            routes,
            first_fit_placement,
            health_placement,
        },
        TwinMode {
            burst,
            offline,
            crash_limit,
            comm_share,
        },
        t0,
    )
}

/// Runs the CoreWeir fabric routing + safety twin controller on an OS-only host (`gpu_count == 0`).
#[allow(clippy::too_many_arguments)]
pub fn run_fabric_only_controller(
    graph: &Graph,
    source: usize,
    target: usize,
    demand_gbps: f64,
    burst: bool,
    offline: bool,
    crash_limit: f64,
    comm_share: f64,
) -> Result<ControllerRun> {
    let t0 = Instant::now();
    let routes = route_plans_for_graph(graph, source, target, demand_gbps)?;
    let empty_place = |id: &str, label: &str| PlacementPlan {
        plan_id: id.to_string(),
        label: label.to_string(),
        gpu_idx: Vec::new(),
        min_soh: 100.0,
        n_below_soh: 0,
        crash_prob: 0.0,
        expected_crashes: 0.0,
        lost_gpu_h: 0.0,
        straggler_slowdown: 1.0,
        rollback_share: 0.0,
        straggler_share: 0.0,
        additive_wasted_share: 0.0,
        wasted_share: 0.0,
        effective_time_loss: 0.0,
    };

    evaluate_controller_plans(
        TwinPlans {
            routes,
            first_fit_placement: empty_place("os_only", "No local GPU telemetry (OS fabric only)"),
            health_placement: empty_place("os_only", "No local GPU telemetry (OS fabric only)"),
        },
        TwinMode {
            burst,
            offline,
            crash_limit,
            comm_share,
        },
        t0,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::routing::COMM_SHARE;
    use crate::soh::{throttle_slowdown, GpuFeatures};

    fn fixture_gpu(gpu_id: usize, p7: f64, headroom_c: f64) -> GpuRecord {
        GpuRecord {
            gpu_id,
            device_index: gpu_id as u32,
            pci_bus_id: format!("00000000:{:02x}:00.0", gpu_id + 1),
            node: gpu_id / 8,
            slot: gpu_id % 8,
            name: format!("Fixture-GPU-{gpu_id}"),
            soh_source: "caller_provided",
            features: GpuFeatures {
                thermal_margin_norm: headroom_c / 30.0,
                util_load: 0.5,
                ecc_or_replay_log: 0.0,
                throttle_events: 0.0,
                clock_health_ratio: 1.0,
            },
            p7,
            soh: 100.0 * (1.0 - p7),
            slowdown: throttle_slowdown(headroom_c),
        }
    }

    fn test_fabric() -> Graph {
        let mut g = Graph::new();
        g.add_edge_by_name("GPU-Pod-A", "Leaf-01", 240.0, 0.4).unwrap();
        g.add_edge_by_name("GPU-Pod-A", "Leaf-02", 200.0, 0.5).unwrap();
        g.add_edge_by_name("Leaf-01", "Opt-800G-Pri", 110.0, 1.8).unwrap();
        g.add_edge_by_name("Leaf-01", "Spine-SRLinux", 140.0, 2.4).unwrap();
        g.add_edge_by_name("Leaf-02", "Spine-SRLinux", 160.0, 2.2).unwrap();
        g.add_edge_by_name("Leaf-02", "Opt-800G-Prot", 160.0, 2.9).unwrap();
        g.add_edge_by_name("Opt-800G-Pri", "GPU-Pod-B", 110.0, 1.2).unwrap();
        g.add_edge_by_name("Spine-SRLinux", "GPU-Pod-B", 150.0, 1.9).unwrap();
        g.add_edge_by_name("Opt-800G-Prot", "GPU-Pod-B", 160.0, 2.1).unwrap();
        g
    }

    #[test]
    fn controller_online_and_offline_selection() {
        let g = test_fabric();
        let (src, dst) = g.default_endpoints().unwrap();
        let fleet: Vec<GpuRecord> = (0..16)
            .map(|i| {
                if i < 4 {
                    fixture_gpu(i, 0.25, 0.5)
                } else {
                    fixture_gpu(i, 0.004, 22.0)
                }
            })
            .collect();

        let online = run_controller(&g, src, dst, 155.0, &fleet, true, false, 8, 0.35, 60.0, COMM_SHARE)
            .unwrap();
        assert_eq!(online.selected.plan_id, "coreweir");
        assert!(online.selected.wasted_share < 0.02);

        let offline = run_controller(&g, src, dst, 155.0, &fleet, true, true, 8, 0.35, 60.0, COMM_SHARE)
            .unwrap();
        assert_eq!(offline.selected.plan_id, "offline");
        assert!(!offline.selected.needs_controller);
    }
}
