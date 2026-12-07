//! Deterministic digital safety twin verifying combined route and GPU placement plans.
//!
//! Fixes audit findings R3-ML-03, R3-ML-04, and R3-ML-05:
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
use crate::routing::{network_waste, route_plans, RoutePlan, RoutePlans, PFC_CEILING};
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
    let effective_time_loss = (1.0
        - (1.0 - placement.rollback_share).max(0.0)
            / (placement.straggler_slowdown * (1.0 + net_stretch)))
        .clamp(0.0, 1.0);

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

/// Runs the CoreWeir route + placement + safety twin controller for a `k`-GPU job.
pub fn run_controller(
    fleet: &[GpuRecord],
    burst: bool,
    offline: bool,
    k: usize,
    crash_limit: f64,
    ckpt_min: f64,
    comm_share: f64,
) -> Result<ControllerRun> {
    let t0 = Instant::now();
    let routes = route_plans(burst)?;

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
            offline,
            crash_limit,
            comm_share,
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
        burst,
        offline,
        comm_share,
        routes,
        first_fit_placement,
        health_placement,
        checks,
        selected,
        baseline,
        total_ms,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::routing::COMM_SHARE;
    use crate::soh::{build_default_fleet, fit_default_risk_model};

    #[test]
    fn controller_online_and_offline_selection() {
        let risk = fit_default_risk_model().unwrap();
        let fleet = build_default_fleet(&risk).unwrap();

        let online = run_controller(&fleet, true, false, 64, 0.35, 60.0, COMM_SHARE).unwrap();
        assert_eq!(online.selected.plan_id, "coreweir");
        assert!(online.selected.wasted_share < 0.02);

        let offline = run_controller(&fleet, true, true, 64, 0.35, 60.0, COMM_SHARE).unwrap();
        assert_eq!(offline.selected.plan_id, "offline");
        assert!(!offline.selected.needs_controller);
    }
}
