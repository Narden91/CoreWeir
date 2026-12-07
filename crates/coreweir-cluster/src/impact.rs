//! Yearly site energy, water, and cost impact plus Nokia EDA dry-run transaction payload.
//!
//! Fixes audit findings R3-ML-04 and R3-ML-05:
//! - Accepts cached burst [`RoutePlans`] in [`site_impact`] instead of re-solving the LP.
//! - Reports both additive annual waste and annualized multiplicative effective time loss.
//! - Derives [`EdaPayload`] cleanly with `serde::Serialize` / `serde_json`.

use std::collections::BTreeMap;

use serde::Serialize;

use coreweir::error::{CoreWeirError, Result};
use crate::routing::{network_waste, Graph, RoutePlans, PFC_CEILING};
use crate::soh::GpuRecord;
use crate::twin::{ControllerRun, PlanCheck};

/// Hours in a 365-day year.
pub const HOURS_PER_YEAR: f64 = 8760.0;

/// Site-level power, cooling, tariff, and burst duty-cycle assumptions.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct SiteAssumptions {
    /// Total fleet GPUs at the site (default `1024`, ~1 MW).
    pub gpus: usize,
    /// All-in site IT + facility power per GPU in kW (default `0.98`).
    pub kw_per_gpu: f64,
    /// Water Usage Effectiveness in liters per kWh (default `1.5`).
    pub wue_l_per_kwh: f64,
    /// All-in GPU-hour economic value in EUR (default `2.2`).
    pub eur_per_gpu_h: f64,
    /// Fraction of the year experiencing burst + degraded-trunk conditions (default `0.25`).
    pub burst_duty: f64,
    /// Share of site energy that is location-flexible batch training (default `0.20`).
    pub nordic_shift_share: f64,
    /// Target Nordic hydro-cooled facility WUE in L/kWh (default `0.1`).
    pub nordic_wue_l_per_kwh: f64,
}

impl Default for SiteAssumptions {
    fn default() -> Self {
        Self {
            gpus: 1024,
            kw_per_gpu: 0.98,
            wue_l_per_kwh: 1.5,
            eur_per_gpu_h: 2.2,
            burst_duty: 0.25,
            nordic_shift_share: 0.20,
            nordic_wue_l_per_kwh: 0.1,
        }
    }
}

/// Annualized share of site GPU-hours lost by cause.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct WasteBreakdown {
    /// `burst_duty * network_waste(burst_peak_load, comm_share)`.
    pub network_stalls: f64,
    /// Expected checkpoint-rollback and restart share.
    pub crash_rollbacks: f64,
    /// Expected straggler slowdown share.
    pub thermal_stragglers: f64,
}

impl WasteBreakdown {
    /// Reference additive total capped at `1.0`.
    #[inline]
    #[must_use]
    pub fn total_additive(&self) -> f64 {
        (self.network_stalls + self.crash_rollbacks + self.thermal_stragglers).min(1.0)
    }
}

/// Annualized site impact summary comparing `selected` against `baseline`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct SiteImpact {
    /// Waste breakdown for the static baseline (`OSPF` + first-fit).
    pub parts_baseline: WasteBreakdown,
    /// Waste breakdown for the selected CoreWeir plan.
    pub parts_new: WasteBreakdown,
    /// Additive baseline annual waste share.
    pub baseline_waste: f64,
    /// Additive CoreWeir annual waste share.
    pub new_waste: f64,
    /// Multiplicative annualized baseline effective time loss.
    pub baseline_effective_time_loss: f64,
    /// Multiplicative annualized CoreWeir effective time loss.
    pub new_effective_time_loss: f64,
    /// Fractional GPU-hour share recovered (`max(0, baseline_waste - new_waste)`).
    pub saved_share: f64,
    /// Annual GPU-hours saved across `site.gpus`.
    pub saved_gpu_h: f64,
    /// Annual site energy saved in MWh.
    pub saved_mwh: f64,
    /// Annual evaporative cooling water saved in liters.
    pub saved_water_l: f64,
    /// Annual economic value saved in EUR.
    pub saved_eur: f64,
    /// Additional annual cooling water saved by shifting flexible batch load to Nordic WUE.
    pub nordic_water_l: f64,
}

/// Computes yearly GPU-hour waste by cause using precomputed `burst_routes`.
pub fn waste_breakdown(
    check: &PlanCheck,
    burst_routes: &RoutePlans,
    comm_share: f64,
    site: &SiteAssumptions,
) -> Result<WasteBreakdown> {
    if !site.burst_duty.is_finite() || !(0.0..=1.0).contains(&site.burst_duty) {
        return Err(CoreWeirError::Placement(format!(
            "burst_duty must be in [0, 1], got {}",
            site.burst_duty
        )));
    }
    let burst_route = burst_routes.get(&check.route.plan_id).ok_or_else(|| {
        CoreWeirError::Routing(format!(
            "missing burst route '{}' in cached RoutePlans",
            check.route.plan_id
        ))
    })?;
    Ok(WasteBreakdown {
        network_stalls: site.burst_duty * network_waste(burst_route.peak_load, comm_share),
        crash_rollbacks: check.placement.rollback_share,
        thermal_stragglers: check.placement.straggler_share,
    })
}

fn annualized_effective_time_loss(
    check: &PlanCheck,
    burst_routes: &RoutePlans,
    comm_share: f64,
    site: &SiteAssumptions,
) -> Result<f64> {
    let burst_route = burst_routes.get(&check.route.plan_id).ok_or_else(|| {
        CoreWeirError::Routing(format!(
            "missing burst route '{}' in cached RoutePlans",
            check.route.plan_id
        ))
    })?;
    let burst_stretch = network_waste(burst_route.peak_load, comm_share);
    let normal_stretch = 0.0_f64;
    let effective_net = 1.0 + site.burst_duty * burst_stretch + (1.0 - site.burst_duty) * normal_stretch;
    let loss = 1.0
        - (1.0 - check.placement.rollback_share).max(0.0)
            / (check.placement.straggler_slowdown * effective_net);
    Ok(loss.clamp(0.0, 1.0))
}

/// Computes yearly site savings for `run.selected` vs `run.baseline` using cached `burst_routes`.
pub fn site_impact(
    run: &ControllerRun,
    burst_routes: &RoutePlans,
    site: &SiteAssumptions,
) -> Result<SiteImpact> {
    let parts_baseline = waste_breakdown(&run.baseline, burst_routes, run.comm_share, site)?;
    let parts_new = waste_breakdown(&run.selected, burst_routes, run.comm_share, site)?;
    let baseline_waste = parts_baseline.total_additive();
    let new_waste = parts_new.total_additive();
    let baseline_effective_time_loss =
        annualized_effective_time_loss(&run.baseline, burst_routes, run.comm_share, site)?;
    let new_effective_time_loss =
        annualized_effective_time_loss(&run.selected, burst_routes, run.comm_share, site)?;

    let saved_share = (baseline_waste - new_waste).max(0.0);
    let gpus_f = site.gpus as f64;
    let site_kwh = gpus_f * site.kw_per_gpu * HOURS_PER_YEAR;
    let saved_kwh = site_kwh * saved_share;
    let nordic_kwh = site_kwh * site.nordic_shift_share;

    Ok(SiteImpact {
        parts_baseline,
        parts_new,
        baseline_waste,
        new_waste,
        baseline_effective_time_loss,
        new_effective_time_loss,
        saved_share,
        saved_gpu_h: gpus_f * HOURS_PER_YEAR * saved_share,
        saved_mwh: saved_kwh / 1000.0,
        saved_water_l: saved_kwh * site.wue_l_per_kwh,
        saved_eur: gpus_f * HOURS_PER_YEAR * saved_share * site.eur_per_gpu_h,
        nordic_water_l: nordic_kwh * (site.wue_l_per_kwh - site.nordic_wue_l_per_kwh).max(0.0),
    })
}

/// Dry-run transaction payload formatted for Nokia EDA / SR Linux gNMI configuration.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct EdaPayload {
    /// Target control interface (`gNMI` transaction vs local ASIC tables).
    pub target: String,
    /// Selected plan identifier (`"coreweir"` or `"offline"`).
    pub plan: String,
    /// Per-switch next-hop egress bandwidth allocations in Gbps (rounded to 2 decimals).
    pub next_hop_gbps: BTreeMap<String, BTreeMap<String, f64>>,
    /// Ordered names of selected training GPUs.
    pub training_gpus: Vec<String>,
    /// Active RoCEv2 lossless PFC ceiling.
    pub pfc_ceiling: f64,
    /// Indicates digital safety twin verification succeeded.
    pub dry_run_verified: bool,
}

impl EdaPayload {
    /// Serializes the payload as pretty-printed JSON.
    pub fn to_json_pretty(&self) -> Result<String> {
        Ok(serde_json::to_string_pretty(self)?)
    }
}

/// Builds the Nokia EDA / SR Linux dry-run payload for `run.selected`.
pub fn eda_payload(
    run: &ControllerRun,
    graph: &Graph,
    fleet: &[GpuRecord],
) -> Result<EdaPayload> {
    let sel = &run.selected;
    let mut next_hop_gbps: BTreeMap<String, BTreeMap<String, f64>> = BTreeMap::new();

    for (&(u, v), &flow) in &sel.route.flows_gbps {
        if flow > 1e-6 {
            let u_name = graph.node_name(u)?.to_string();
            let v_name = graph.node_name(v)?.to_string();
            let rounded = (flow * 100.0).round() / 100.0;
            next_hop_gbps
                .entry(u_name)
                .or_default()
                .insert(v_name, rounded);
        }
    }

    let mut training_gpus = Vec::with_capacity(sel.placement.gpu_idx.len());
    for &idx in &sel.placement.gpu_idx {
        let gpu = fleet.get(idx).ok_or_else(|| {
            CoreWeirError::Placement(format!("GPU index {idx} out of bounds for fleet"))
        })?;
        training_gpus.push(gpu.name.clone());
    }

    let target = if sel.needs_controller {
        "Nokia EDA transaction -> SR Linux (gNMI set)"
    } else {
        "local SR Linux ASIC tables"
    };

    Ok(EdaPayload {
        target: target.to_string(),
        plan: sel.plan_id.clone(),
        next_hop_gbps,
        training_gpus,
        pfc_ceiling: PFC_CEILING,
        dry_run_verified: sel.passed(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::routing::{build_fabric, route_plans, COMM_SHARE};
    use crate::soh::{build_default_fleet, fit_default_risk_model};
    use crate::twin::run_controller;

    #[test]
    fn site_impact_and_eda_payload_succeed() {
        let risk = fit_default_risk_model().unwrap();
        let fleet = build_default_fleet(&risk).unwrap();
        let burst_routes = route_plans(true).unwrap();
        let run = run_controller(&fleet, true, false, 64, 0.35, 60.0, COMM_SHARE).unwrap();
        let impact = site_impact(&run, &burst_routes, &SiteAssumptions::default()).unwrap();

        assert!(impact.saved_share > 0.0);
        assert!(impact.new_waste <= impact.baseline_waste);
        assert!(impact.saved_mwh > 0.0);
        assert!(impact.saved_eur > 0.0);

        let g = build_fabric(true);
        let payload = eda_payload(&run, &g, &fleet).unwrap();
        assert!(payload.dry_run_verified);
        assert_eq!(payload.training_gpus.len(), 64);
        let json = payload.to_json_pretty().unwrap();
        assert!(json.contains("coreweir"));
    }
}
