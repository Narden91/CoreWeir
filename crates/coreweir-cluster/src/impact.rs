//! Yearly site energy, water, and cost impact plus Nokia EDA dry-run transaction payload.
//!
//! - Accepts cached burst [`RoutePlans`] in [`site_impact`] instead of re-solving the LP.
//! - Grounds `kw_per_gpu` in live NVML board power via [`SiteAssumptions::from_measured_node`]
//!   when available and marks analytical reference-site scaling (`is_reference_projection`,
//!   `reference_gpus`, `measured_kw_per_gpu`).
//! - Reports both additive annual waste and annualized multiplicative effective time loss.

use std::collections::BTreeMap;

use serde::Serialize;

use coreweir::error::{CoreWeirError, Result};
use crate::routing::{network_waste, Graph, RoutePlans, PFC_CEILING};
use crate::soh::GpuRecord;
use crate::twin::{compute_effective_time_loss, ControllerRun, PlanCheck};

/// Hours in a 365-day year.
pub const HOURS_PER_YEAR: f64 = 8760.0;

/// Site-level power, cooling, tariff, and burst duty-cycle assumptions.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct SiteAssumptions {
    /// Total fleet GPUs at the reference site (default `1024`).
    pub gpus: usize,
    /// All-in site IT + facility power per GPU in kW (default `0.98`, or NVML-measured when set).
    pub kw_per_gpu: f64,
    /// Measured per-GPU kW grounded in live NVML power (`None` when using analytical default).
    pub measured_kw_per_gpu: Option<f64>,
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
            measured_kw_per_gpu: None,
            wue_l_per_kwh: 1.5,
            eur_per_gpu_h: 2.2,
            burst_duty: 0.25,
            nordic_shift_share: 0.20,
            nordic_wue_l_per_kwh: 0.1,
        }
    }
}

impl SiteAssumptions {
    /// Grounds `kw_per_gpu` in live measured NVML GPU power (`measured_gpu_power_w * pue / 1000`)
    /// when available, while tracking `measured_kw_per_gpu` explicitly.
    #[must_use]
    pub fn from_measured_node(
        measured_gpu_power_w: Option<f64>,
        pue: f64,
        reference_gpus: usize,
    ) -> Self {
        let mut base = Self::default();
        if reference_gpus > 0 {
            base.gpus = reference_gpus;
        }
        let clean_pue = if pue.is_finite() && pue >= 1.0 { pue } else { 1.2 };
        if let Some(pw) = measured_gpu_power_w.filter(|w| w.is_finite() && *w > 0.0) {
            let kw = (pw * clean_pue) / 1000.0;
            base.kw_per_gpu = kw;
            base.measured_kw_per_gpu = Some(kw);
        }
        base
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
    /// `true` when scaled analytically to a reference site beyond local measured GPUs.
    pub is_reference_projection: bool,
    /// GPU count used for the site projection.
    pub reference_gpus: usize,
    /// Measured IT+PUE kW per GPU from NVML (`None` if projected from analytical default).
    pub measured_kw_per_gpu: Option<f64>,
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

fn validate_site_assumptions(site: &SiteAssumptions) -> Result<()> {
    let non_neg_fields = [
        ("kw_per_gpu", site.kw_per_gpu),
        ("wue_l_per_kwh", site.wue_l_per_kwh),
        ("eur_per_gpu_h", site.eur_per_gpu_h),
        ("nordic_wue_l_per_kwh", site.nordic_wue_l_per_kwh),
    ];
    for (name, val) in non_neg_fields {
        if !val.is_finite() || val < 0.0 {
            return Err(CoreWeirError::Placement(format!(
                "{name} must be finite and >= 0, got {val}"
            )));
        }
    }
    if !site.burst_duty.is_finite() || !(0.0..=1.0).contains(&site.burst_duty) {
        return Err(CoreWeirError::Placement(format!(
            "burst_duty must be in [0, 1], got {}",
            site.burst_duty
        )));
    }
    if !site.nordic_shift_share.is_finite() || !(0.0..=1.0).contains(&site.nordic_shift_share) {
        return Err(CoreWeirError::Placement(format!(
            "nordic_shift_share must be in [0, 1], got {}",
            site.nordic_shift_share
        )));
    }
    Ok(())
}

/// Computes yearly GPU-hour waste by cause using precomputed `burst_routes`.
pub fn waste_breakdown(
    check: &PlanCheck,
    burst_routes: &RoutePlans,
    comm_share: f64,
    site: &SiteAssumptions,
) -> Result<WasteBreakdown> {
    validate_site_assumptions(site)?;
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
    Ok(compute_effective_time_loss(
        check.placement.rollback_share,
        check.placement.straggler_slowdown,
        site.burst_duty * burst_stretch,
    ))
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
        is_reference_projection: site.gpus > run.selected.placement.gpu_idx.len().max(1),
        reference_gpus: site.gpus,
        measured_kw_per_gpu: site.measured_kw_per_gpu,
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
    use crate::routing::{route_plans_for_graph, COMM_SHARE};
    use crate::soh::{throttle_slowdown, GpuFeatures};
    use crate::twin::run_controller;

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
    fn site_impact_measured_assumptions_and_eda_payload_succeed() {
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

        let burst_routes = route_plans_for_graph(&g, src, dst, 155.0).unwrap();
        let run = run_controller(&g, src, dst, 155.0, &fleet, true, false, 8, 0.35, 60.0, COMM_SHARE)
            .unwrap();
        let site = SiteAssumptions::from_measured_node(Some(55.0), 1.2, 1024);
        assert_eq!(site.measured_kw_per_gpu, Some(0.066));
        assert!((site.kw_per_gpu - 0.066).abs() < 1e-12);

        let impact = site_impact(&run, &burst_routes, &site).unwrap();
        assert!(impact.is_reference_projection);
        assert_eq!(impact.reference_gpus, 1024);
        assert_eq!(impact.measured_kw_per_gpu, Some(0.066));
        assert!(impact.saved_share > 0.0);
        assert!(impact.new_waste <= impact.baseline_waste);
        assert!(impact.saved_mwh > 0.0);
        assert!(impact.saved_eur > 0.0);

        let payload = eda_payload(&run, &g, &fleet).unwrap();
        assert!(payload.dry_run_verified);
        assert_eq!(payload.training_gpus.len(), 8);
        let json = payload.to_json_pretty().unwrap();
        assert!(json.contains("coreweir"));

        let bad_kw = SiteAssumptions {
            kw_per_gpu: -0.1,
            ..site
        };
        assert!(site_impact(&run, &burst_routes, &bad_kw).is_err());

        let bad_shift = SiteAssumptions {
            nordic_shift_share: 1.5,
            ..site
        };
        assert!(site_impact(&run, &burst_routes, &bad_shift).is_err());

        let bad_wue = SiteAssumptions {
            wue_l_per_kwh: f64::NAN,
            ..site
        };
        assert!(site_impact(&run, &burst_routes, &bad_wue).is_err());
    }
}
