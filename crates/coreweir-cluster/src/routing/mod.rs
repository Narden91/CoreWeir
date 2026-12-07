//! Fabric topology and multi-path / shortest-path / WCMP routing for CoreWeir.
//!
//! - Constructs topologies from live OS NICs and measured loopback socket metrics
//!   ([`Graph::from_measured_host_fabric`]) or explicit JSON topologies ([`Graph::from_json`]).
//! - Enforces strict edge and demand validation (no self-loops, duplicate directed edges, or NaNs).
//! - Keeps full `f64` flow precision indexed by typed [`EdgeId`] (`(usize, usize)`).
//! - Solves two-pass lexicographic LP via `microlp` without artificial `f_e <= cap_e` bounds,
//!   minimizing peak congestion `u*` first and total latency second.
//! - Reports additive congestion diagnostics (`total_excess_gbps`, `congested_edges`) alongside
//!   `paused_share`.

pub mod graph;
pub mod solvers;

pub use graph::{Edge, EdgeId, Graph};
pub use solvers::{
    evaluate_flows, network_waste, ospf_route, route_plans_for_graph,
    solve_min_congestion_routing, wcmp_route, RoutePlan, RoutePlans,
};

/// RoCEv2 lossless fabric PFC pause-storm utilization ceiling (80%).
pub const PFC_CEILING: f64 = 0.80;

/// Share of a training step spent in AllReduce collectives.
pub const COMM_SHARE: f64 = 0.30;

#[cfg(test)]
mod tests {
    use super::*;
    use coreweir::os_telemetry::{LoopbackProbeMetrics, NicSnapshot};
    #[cfg(any(target_os = "windows", target_os = "linux"))]
    use coreweir::os_telemetry::{probe_loopback_fabric, OsTelemetryProvider};

    fn test_dual_leaf_fabric(burst: bool) -> Graph {
        let primary_cap = if burst { 110.0 } else { 200.0 };
        let edges = [
            ("GPU-Pod-A", "Leaf-01", 240.0, 0.4),
            ("GPU-Pod-A", "Leaf-02", 200.0, 0.5),
            ("Leaf-01", "Opt-800G-Pri", primary_cap, 1.8),
            ("Leaf-01", "Spine-SRLinux", 140.0, 2.4),
            ("Leaf-02", "Spine-SRLinux", 160.0, 2.2),
            ("Leaf-02", "Opt-800G-Prot", 160.0, 2.9),
            ("Opt-800G-Pri", "GPU-Pod-B", primary_cap, 1.2),
            ("Spine-SRLinux", "GPU-Pod-B", 150.0, 1.9),
            ("Opt-800G-Prot", "GPU-Pod-B", 160.0, 2.1),
        ];
        let mut g = Graph::new();
        for (u, v, cap, lat) in edges {
            g.add_edge_by_name(u, v, cap, lat).unwrap();
        }
        g
    }

    #[test]
    fn dual_leaf_lp_and_ospf_optimality_and_overloaded_lp() {
        let g = test_dual_leaf_fabric(true);
        let (src, dst) = g.default_endpoints().unwrap();

        let ospf = ospf_route(&g, src, dst, 155.0).unwrap();
        assert!((ospf.peak_load - 155.0 / 110.0).abs() < 1e-6);
        assert!((ospf.mean_latency_ms - 3.40).abs() < 1e-6);
        assert_eq!(ospf.congested_edges.len(), 2);

        let lp = solve_min_congestion_routing(&g, src, dst, 155.0, "lp", "LP").unwrap();
        assert!((lp.peak_load - 155.0 / 420.0).abs() < 1e-7);
        assert!((lp.mean_latency_ms - 1955.0 / 420.0).abs() < 1e-6);
        assert_eq!(lp.paused_share, 0.0);
        assert!(lp.passes_ceiling);

        let wcmp = wcmp_route(&g, src, dst, 155.0).unwrap();
        assert!(wcmp.passes_ceiling);

        let overloaded = solve_min_congestion_routing(&g, src, dst, 600.0, "lp", "LP").unwrap();
        assert!(overloaded.peak_load > 1.0);
        assert!(overloaded.total_excess_gbps > 0.0);
    }

    #[cfg(any(target_os = "windows", target_os = "linux"))]
    #[test]
    fn from_measured_host_fabric_works_with_real_os_telemetry() {
        let os_prov = OsTelemetryProvider::new().expect("OsTelemetryProvider::new");
        let snap = os_prov.snapshot().expect("os snapshot");
        let lo = probe_loopback_fabric(64 * 1024, 10).expect("loopback probe");

        let g = Graph::from_measured_host_fabric(&snap.nics, &lo, 10.0).expect("measured fabric");
        let (src, dst) = g.default_endpoints().unwrap();
        let plans = route_plans_for_graph(&g, src, dst, 10.0).expect("route plans");
        assert!(plans.lp.peak_load <= plans.ospf.peak_load + 1e-9);
        assert!(plans.wcmp.mean_latency_ms.is_finite());
    }

    #[test]
    fn from_measured_host_fabric_avoids_double_counting_loopback_nic() {
        let lo_nic = NicSnapshot {
            name: "lo".to_string(),
            alias: "Loopback Pseudo-Interface 1".to_string(),
            mtu: 65536,
            tx_link_bps: 10_000_000_000,
            rx_link_bps: 10_000_000_000,
            in_octets: 0,
            out_octets: 0,
            in_errors: 0,
            out_errors: 0,
            in_discards: 0,
            out_discards: 0,
        };
        let lo_metrics = LoopbackProbeMetrics {
            rtt_p50_ms: 0.04,
            rtt_p95_ms: 0.08,
            throughput_gbps: 25.0,
            payload_bytes: 65536,
            rtt_iters: 10,
        };
        let g = Graph::from_measured_host_fabric(&[lo_nic], &lo_metrics, 5.0).unwrap();
        // Should contain only the single loopback NIC lane (2 directed edges), not a second Loopback-TCP lane.
        assert_eq!(g.edges().len(), 2);
        let (src, _) = g.default_endpoints().unwrap();
        assert!((g.total_egress_capacity_gbps(src) - 10.0).abs() < 1e-9);

        let (burst_g, burst_dem) = g.prepare_burst(src).unwrap();
        assert!((burst_g.total_egress_capacity_gbps(src) - 5.0).abs() < 1e-9);
        assert!((burst_dem - (5.0 * 0.72)).abs() < 1e-9);
    }

    #[test]
    fn from_json_topology_solves_lp_cleanly() {
        let json_str = r#"{
            "source": "A",
            "target": "D",
            "edges": [
                { "from": "A", "to": "B", "capacity_gbps": 100.0, "latency_ms": 1.0 },
                { "from": "B", "to": "D", "capacity_gbps": 100.0, "latency_ms": 1.0 },
                { "from": "A", "to": "C", "capacity_gbps": 200.0, "latency_ms": 2.0 },
                { "from": "C", "to": "D", "capacity_gbps": 200.0, "latency_ms": 2.0 }
            ]
        }"#;
        let gj = Graph::from_json(json_str).expect("from_json");
        let (js, jt) = gj.default_endpoints().unwrap();
        let jlp = solve_min_congestion_routing(&gj, js, jt, 150.0, "lp", "LP").unwrap();
        assert!((jlp.peak_load - 0.5).abs() < 1e-7);
    }

    #[test]
    fn rejects_invalid_graph_and_zero_demand() {
        let mut g = Graph::new();
        let a = g.add_node("A");
        let b = g.add_node("B");
        assert!(g.add_edge(a, a, 100.0, 1.0).is_err());
        assert!(g.add_edge(a, b, 0.0, 1.0).is_err());
        assert!(g.add_edge(a, b, 100.0, -0.1).is_err());
        g.add_edge(a, b, 100.0, 1.0).unwrap();
        assert!(g.add_edge(a, b, 100.0, 1.0).is_err());

        let zero = solve_min_congestion_routing(&g, a, b, 0.0, "lp", "LP").unwrap();
        assert_eq!(zero.peak_load, 0.0);
        assert_eq!(zero.mean_latency_ms, 0.0);

        let same = solve_min_congestion_routing(&g, a, a, 50.0, "lp", "LP").unwrap();
        assert_eq!(same.peak_load, 0.0);
    }
}
