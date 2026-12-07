//! Full 4-tier closed-loop hierarchical controller coupling Site (`L3`), Cluster (`L2`),
//! Multi-GPU Node (`L1`), and Silicon Roofline (`L0`) optimization over live hardware & OS telemetry.
//!
//! ### Timescale & Safety Architecture
//! - **Tier 3 — [`SitePolicy`] (`L3`):** Maps facility [`SiteAssumptions`](crate::impact::SiteAssumptions) (grounded in measured
//!   NVML power when available) and upward [`ClusterTelemetrySummary`] into a site-wide [`SiteBudget`].
//! - **Tier 2 — [`ClusterCoordinator`] (`L2`):** Converts live [`GpuSnapshot`](coreweir::nvml::GpuSnapshot),
//!   [`DeviceCapabilities`](coreweir::backend::DeviceCapabilities), and [`OsHostSnapshot`](coreweir::os_telemetry::OsHostSnapshot) readings into [`GpuRecord`](crate::soh::GpuRecord)s via
//!   [`GpuRecord::from_measured_telemetry_with_model`](crate::soh::GpuRecord::from_measured_telemetry_with_model), solves $O(N^2)$ joint crash+straggler
//!   placement ([`place_min_waste`](crate::placement::place_min_waste)) and two-pass lexicographic minimum-congestion routing
//!   ([`solve_min_congestion_routing`](crate::routing::solve_min_congestion_routing)) over [`Graph::from_measured_host_fabric`](crate::routing::Graph::from_measured_host_fabric), and gates
//!   every candidate through [`verify_plan`](crate::twin::verify_plan).
//! - **Tier 1 — [`NodeSupervisor`] (`L1`):** Supervises $M \ge 1$ live [`GpuPartitionBackend`](coreweir::backend::GpuPartitionBackend)
//!   slots (each paired with an `L0` [`RooflineEtaController`](coreweir::roofline::RooflineEtaController)), enforces real measured energy/power
//!   inputs (returning `Err` if absent), deduplicates hardware power-cap writes clamped to
//!   `TelemetryProvider::power_limit_bounds_w`, and sheds/migrates load off thermally throttled
//!   or degraded siblings.
//! - **Tier 0 — [`RooflineEtaController`](coreweir::roofline::RooflineEtaController) (`L0`):** Sub-second primal-dual SM partition and
//!   DVFS power-cap controller with regime-epoch isolation.

pub mod live;
pub mod tiers;

pub use live::{
    run_live_hierarchy_benchmark, LiveArmSummary, LiveHierarchyConfig, LiveHierarchyConfigSummary,
    LiveHierarchyReport,
};
pub use tiers::{
    ClusterCoordinator, ClusterDirective, ClusterTelemetrySummary, LiveGpuWindow,
    MeasuredGpuObservation, NodeStepReport, NodeSupervisor, NodeTelemetrySummary, SiteBudget,
    SitePolicy,
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::impact::SiteAssumptions;
    use crate::routing::Graph;
    use crate::soh::RiskModel;
    use coreweir::backend::{DeviceCapabilities, GpuVendor, PartitionCapability};
    use coreweir::nvml::GpuSnapshot;
    use coreweir::os_telemetry::OsHostSnapshot;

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
