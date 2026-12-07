//! Black-box acceptance and regression tests for CoreWeir's control plane:
//! fabric routing (`OSPF`, `LP`, `WCMP`), measured host/loopback topology, GPU `SoH` modeling,
//! placement optimization, deterministic safety twin, and site impact / EDA payload.

use std::collections::{BTreeMap, BTreeSet};

use coreweir::backend::{DeviceCapabilities, GpuVendor, PartitionCapability};
use coreweir::error::CoreWeirError;
use coreweir::nvml::GpuSnapshot;
#[cfg(any(target_os = "windows", target_os = "linux"))]
use coreweir::os_telemetry::probe_loopback_fabric;
use coreweir::os_telemetry::{OsHostSnapshot, OsTelemetryProvider};
use coreweir_cluster::impact::{eda_payload, site_impact, SiteAssumptions};
use coreweir_cluster::placement::{
    evaluate_placement, place_first_fit, place_min_crash_risk, place_min_waste, DEFAULT_CKPT_MIN,
    DEFAULT_HOURS, DEFAULT_RESTART_MIN,
};
use coreweir_cluster::routing::{
    evaluate_flows, network_waste, ospf_route, route_plans_for_graph,
    solve_min_congestion_routing, wcmp_route, EdgeId, Graph, RoutePlans, COMM_SHARE, PFC_CEILING,
};
use coreweir_cluster::soh::{
    auroc, brier_score, expected_calibration_error, log_loss, throttle_slowdown, GpuFeatures,
    GpuRecord, LabeledGpuRecord, LogisticRegression, RiskModel, StandardScaler, SOH_MIN,
};
use coreweir_cluster::twin::{run_controller, verify_plan};

const SRC_NODE: &str = "GPU-Pod-A";
const DST_NODE: &str = "GPU-Pod-B";
const DEMAND_NORMAL_GBPS: f64 = 90.0;
const DEMAND_BURST_GBPS: f64 = 155.0;

fn reference_fabric(burst: bool) -> Graph {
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

fn reference_route_plans(burst: bool) -> RoutePlans {
    let g = reference_fabric(burst);
    let src = g.node_id(SRC_NODE).unwrap();
    let dst = g.node_id(DST_NODE).unwrap();
    let demand = if burst {
        DEMAND_BURST_GBPS
    } else {
        DEMAND_NORMAL_GBPS
    };
    route_plans_for_graph(&g, src, dst, demand).unwrap()
}

fn assert_flow_conservation(
    graph: &Graph,
    flows: &BTreeMap<EdgeId, f64>,
    source: usize,
    target: usize,
    demand: f64,
    tol: f64,
) {
    for node in 0..graph.num_nodes() {
        let mut net = 0.0_f64;
        for (&(u, v), &f) in flows {
            assert!(f >= -1e-12, "negative flow {f} on edge ({u}, {v})");
            if u == node {
                net += f;
            }
            if v == node {
                net -= f;
            }
        }
        let expected = if node == source {
            demand
        } else if node == target {
            -demand
        } else {
            0.0
        };
        assert!(
            (net - expected).abs() < tol,
            "node {node} ({}) flow residual {} >= {tol}",
            graph.node_name(node).unwrap_or("?"),
            (net - expected).abs()
        );
    }
}

fn fixture_gpu(gpu_id: usize, p7: f64, headroom_c: f64) -> GpuRecord {
    GpuRecord {
        gpu_id,
        device_index: gpu_id as u32,
        pci_bus_id: format!("00000000:{:02x}:00.0", gpu_id + 1),
        node: gpu_id / 8,
        slot: gpu_id % 8,
        name: format!("Fixture-n{:02}-g{}", gpu_id / 8, gpu_id % 8),
        soh_source: "caller_provided",
        features: GpuFeatures {
            thermal_margin_norm: (headroom_c / 30.0).max(0.0),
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

fn fixture_fleet(n: usize) -> Vec<GpuRecord> {
    (0..n)
        .map(|i| {
            // Deterministic mix: every 9th GPU is degraded/hot, others healthy.
            if i % 9 == 0 {
                fixture_gpu(i, 0.25, 0.5)
            } else {
                fixture_gpu(i, 0.004 + ((i % 7) as f64) * 0.001, 20.0)
            }
        })
        .collect()
}

#[test]
fn routing_normal_and_burst_parity_and_flow_conservation() {
    let normal = reference_route_plans(false);
    let g_norm = reference_fabric(false);
    let src_n = g_norm.node_id(SRC_NODE).unwrap();
    let dst_n = g_norm.node_id(DST_NODE).unwrap();

    assert!((normal.ospf.peak_load - 0.45).abs() < 1e-6);
    assert!((normal.ospf.mean_latency_ms - 3.40).abs() < 1e-6);
    assert_eq!(normal.ospf.paused_share, 0.0);
    assert!(normal.ospf.passes_ceiling);
    assert_flow_conservation(
        &g_norm,
        &normal.ospf.flows_gbps,
        src_n,
        dst_n,
        DEMAND_NORMAL_GBPS,
        1e-7,
    );

    assert!((normal.lp.peak_load - 90.0 / 440.0).abs() < 1e-6);
    assert!((normal.lp.mean_latency_ms - 4.247727).abs() < 1e-4);
    assert_eq!(normal.lp.paused_share, 0.0);
    assert!(normal.lp.passes_ceiling);
    assert_flow_conservation(
        &g_norm,
        &normal.lp.flows_gbps,
        src_n,
        dst_n,
        DEMAND_NORMAL_GBPS,
        1e-7,
    );

    assert!(normal.wcmp.passes_ceiling);
    assert_flow_conservation(
        &g_norm,
        &normal.wcmp.flows_gbps,
        src_n,
        dst_n,
        DEMAND_NORMAL_GBPS,
        1e-7,
    );

    let burst = reference_route_plans(true);
    let g_burst = reference_fabric(true);
    let src_b = g_burst.node_id(SRC_NODE).unwrap();
    let dst_b = g_burst.node_id(DST_NODE).unwrap();

    assert!((burst.ospf.peak_load - 155.0 / 110.0).abs() < 1e-6);
    assert!((burst.ospf.mean_latency_ms - 3.40).abs() < 1e-6);
    assert!((burst.ospf.paused_share - 45.0 / 155.0).abs() < 1e-6);
    assert!(!burst.ospf.passes_ceiling);
    assert_eq!(burst.ospf.congested_edges.len(), 2);
    assert!((burst.ospf.total_excess_gbps - 90.0).abs() < 1e-6);
    assert_flow_conservation(
        &g_burst,
        &burst.ospf.flows_gbps,
        src_b,
        dst_b,
        DEMAND_BURST_GBPS,
        1e-7,
    );

    assert!((burst.lp.peak_load - 155.0 / 420.0).abs() < 1e-7);
    assert!((burst.lp.mean_latency_ms - 1955.0 / 420.0).abs() < 1e-6);
    assert_eq!(burst.lp.paused_share, 0.0);
    assert_eq!(burst.lp.total_excess_gbps, 0.0);
    assert!(burst.lp.congested_edges.is_empty());
    assert!(burst.lp.passes_ceiling);
    assert_flow_conservation(
        &g_burst,
        &burst.lp.flows_gbps,
        src_b,
        dst_b,
        DEMAND_BURST_GBPS,
        1e-7,
    );

    assert!(burst.wcmp.passes_ceiling);
    assert_flow_conservation(
        &g_burst,
        &burst.wcmp.flows_gbps,
        src_b,
        dst_b,
        DEMAND_BURST_GBPS,
        1e-7,
    );
}

#[cfg(any(target_os = "windows", target_os = "linux"))]
#[test]
fn measured_host_fabric_solves_real_os_metrics() {
    let os_prov = OsTelemetryProvider::new().expect("OsTelemetryProvider::new");
    let os_snap = os_prov.snapshot().expect("os snapshot");
    let loopback = probe_loopback_fabric(64 * 1024, 10).expect("probe_loopback_fabric");

    let g = Graph::from_measured_host_fabric(&os_snap.nics, &loopback, 10.0)
        .expect("Graph::from_measured_host_fabric");
    let (src, dst) = g.default_endpoints().unwrap();
    let plans = route_plans_for_graph(&g, src, dst, 10.0).expect("route_plans_for_graph");
    assert!(plans.lp.peak_load <= plans.ospf.peak_load + 1e-9);
    assert_flow_conservation(&g, &plans.lp.flows_gbps, src, dst, 10.0, 1e-7);
}

#[cfg(not(any(target_os = "windows", target_os = "linux")))]
#[test]
fn os_telemetry_returns_explicit_unavailable_on_unsupported_os() {
    assert!(matches!(
        OsTelemetryProvider::new(),
        Err(CoreWeirError::TelemetryUnavailable(_))
    ));
}

#[test]
fn json_topology_solves_lp_routing() {
    let json_topo = r#"{
        "source": "S",
        "target": "T",
        "edges": [
            { "from": "S", "to": "A", "capacity_gbps": 80.0, "latency_ms": 0.5 },
            { "from": "A", "to": "T", "capacity_gbps": 80.0, "latency_ms": 0.5 },
            { "from": "S", "to": "B", "capacity_gbps": 120.0, "latency_ms": 1.0 },
            { "from": "B", "to": "T", "capacity_gbps": 120.0, "latency_ms": 1.0 }
        ]
    }"#;
    let gj = Graph::from_json(json_topo).expect("from_json");
    let (js, jt) = gj.default_endpoints().unwrap();
    let lp = solve_min_congestion_routing(&gj, js, jt, 100.0, "lp", "LP").unwrap();
    assert!((lp.peak_load - 0.5).abs() < 1e-7);
}

#[test]
fn overloaded_lp_returns_valid_u_gt_one_and_strict_lexicographic_min_congestion() {
    let g = reference_fabric(true);
    let src = g.node_id(SRC_NODE).unwrap();
    let dst = g.node_id(DST_NODE).unwrap();

    let overloaded =
        solve_min_congestion_routing(&g, src, dst, 600.0, "lp", "LP overloaded").unwrap();
    assert!((overloaded.peak_load - 600.0 / 420.0).abs() < 1e-7);
    assert!(overloaded.peak_load > 1.0);
    assert!(overloaded.paused_share > 0.0);
    assert!(overloaded.total_excess_gbps >= 180.0 - 1e-7);
    assert!(!overloaded.congested_edges.is_empty());
    assert!(!overloaded.passes_ceiling);
    assert_flow_conservation(&g, &overloaded.flows_gbps, src, dst, 600.0, 1e-7);

    let mut g2 = Graph::new();
    let s = g2.add_node("S");
    let m1 = g2.add_node("M1");
    let m2 = g2.add_node("M2");
    let t = g2.add_node("T");
    g2.add_edge(s, m1, 100.0, 1.0).unwrap();
    g2.add_edge(m1, t, 100.0, 1.0).unwrap();
    g2.add_edge(s, m2, 100.0, 50_000.0).unwrap();
    g2.add_edge(m2, t, 100.0, 50_000.0).unwrap();

    let lex = solve_min_congestion_routing(&g2, s, t, 100.0, "lp", "Lex").unwrap();
    assert!((lex.peak_load - 0.5).abs() < 1e-7);
    assert_flow_conservation(&g2, &lex.flows_gbps, s, t, 100.0, 1e-7);
}

#[test]
fn routing_zero_demand_and_invalid_inputs_handled_cleanly() {
    let mut g = Graph::new();
    let a = g.add_node("A");
    let b = g.add_node("B");
    let c = g.add_node("C");

    assert!(matches!(g.add_edge(a, a, 100.0, 1.0), Err(CoreWeirError::Routing(_))));
    assert!(matches!(g.add_edge(a, b, 0.0, 1.0), Err(CoreWeirError::Routing(_))));
    assert!(matches!(g.add_edge(a, b, -50.0, 1.0), Err(CoreWeirError::Routing(_))));
    assert!(matches!(g.add_edge(a, b, f64::NAN, 1.0), Err(CoreWeirError::Routing(_))));
    assert!(matches!(g.add_edge(a, b, f64::INFINITY, 1.0), Err(CoreWeirError::Routing(_))));
    assert!(matches!(g.add_edge(a, b, 100.0, -0.01), Err(CoreWeirError::Routing(_))));
    assert!(matches!(g.add_edge(a, b, 100.0, f64::NAN), Err(CoreWeirError::Routing(_))));
    assert!(matches!(g.add_edge(a, 99, 100.0, 1.0), Err(CoreWeirError::Routing(_))));

    g.add_edge(a, b, 100.0, 1.5).unwrap();
    assert!(matches!(g.add_edge(a, b, 50.0, 2.0), Err(CoreWeirError::Routing(_))));
    g.add_edge(b, a, 100.0, 1.5).unwrap();

    let zero_lp = solve_min_congestion_routing(&g, a, b, 0.0, "lp", "LP").unwrap();
    assert_eq!(zero_lp.peak_load, 0.0);
    assert_eq!(zero_lp.mean_latency_ms, 0.0);
    assert!(zero_lp.flows_gbps.values().all(|&f| f == 0.0));

    let zero_ospf = ospf_route(&g, a, b, 0.0).unwrap();
    assert_eq!(zero_ospf.peak_load, 0.0);

    let zero_wcmp = wcmp_route(&g, a, b, 0.0).unwrap();
    assert_eq!(zero_wcmp.peak_load, 0.0);

    let same = solve_min_congestion_routing(&g, a, a, 50.0, "lp", "LP").unwrap();
    assert_eq!(same.peak_load, 0.0);

    assert!(matches!(
        solve_min_congestion_routing(&g, a, b, -1.0, "lp", "LP"),
        Err(CoreWeirError::Routing(_))
    ));
    assert!(matches!(
        ospf_route(&g, a, c, 10.0),
        Err(CoreWeirError::Routing(_))
    ));
    assert!(matches!(g.node_id("Missing"), Err(CoreWeirError::Routing(_))));
    assert!(matches!(
        evaluate_flows(&g, &BTreeMap::from([((a, c), 10.0)]), 10.0, "x", "x", 0.0),
        Err(CoreWeirError::Routing(_))
    ));
}

#[test]
fn soh_measured_telemetry_prior_and_labeled_fit_validation() {
    let prior = RiskModel::calibrated_prior();
    assert_eq!(prior.source, "calibrated_prior");
    assert!(prior.auroc_holdout.is_none());
    assert!(prior.ece_holdout.is_none());

    let caps = DeviceCapabilities {
        device_index: 0,
        name: "NVIDIA GeForce RTX 5080 Laptop GPU".to_string(),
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
    };
    let os = OsHostSnapshot {
        timestamp_s: 1.0,
        cpu_util_pct: 15.0,
        logical_cpus: 16,
        ram_total_bytes: 32 * 1024 * 1024 * 1024,
        ram_avail_bytes: 20 * 1024 * 1024 * 1024,
        ram_used_pct: 37.5,
        proc_rss_bytes: 64 * 1024 * 1024,
        proc_cpu_pct: 1.0,
        nics: Vec::new(),
    };

    // GeForce GPU without ECC, PCIe replay, violations, or max_sm_clock_mhz must succeed cleanly.
    let geforce_snap = GpuSnapshot {
        temp_c: Some(56),
        temp_slowdown_c: Some(87),
        power_w: Some(46.0),
        power_limit_w: Some(55.0),
        gpu_util_pct: Some(80),
        sm_clock_mhz: Some(2100),
        ..GpuSnapshot::default()
    };
    let rec = GpuRecord::from_measured_telemetry(0, &caps, &geforce_snap, &os, 0.12, 0.25)
        .expect("GeForce snapshot without ECC/replay/violations should succeed");
    assert_eq!(rec.soh_source, "nvml_os_measured");
    assert_eq!(rec.features.ecc_or_replay_log, 0.0);
    assert_eq!(rec.features.clock_health_ratio, 1.0);
    assert!(rec.soh > SOH_MIN);

    // Also succeeds when temp_slowdown_c is None as long as temp_c + power_w are present.
    let mut no_slowdown = geforce_snap.clone();
    no_slowdown.temp_slowdown_c = None;
    assert!(GpuRecord::from_measured_telemetry(0, &caps, &no_slowdown, &os, 0.12, 0.25).is_ok());

    // Fails loudly when core temp_c is missing.
    let mut no_temp = geforce_snap;
    no_temp.temp_c = None;
    assert!(matches!(
        GpuRecord::from_measured_telemetry(0, &caps, &no_temp, &os, 0.12, 0.25),
        Err(CoreWeirError::TelemetryUnavailable(_))
    ));

    // Labeled record fitting produces finite holdout AUROC/ECE and group-disjoint CV.
    let mut labeled = Vec::new();
    for gid in 0..24usize {
        let faulty = gid % 3 == 0;
        for step in 0..3usize {
            let d = (step as f64) * 0.02;
            labeled.push(LabeledGpuRecord {
                gpu_id: gid,
                features: if faulty {
                    GpuFeatures {
                        thermal_margin_norm: (0.15 - d).max(0.01),
                        util_load: 0.9 + d,
                        ecc_or_replay_log: 2.0 + d,
                        throttle_events: 2.2 + d,
                        clock_health_ratio: 0.70,
                    }
                } else {
                    GpuFeatures {
                        thermal_margin_norm: 0.85 + d,
                        util_load: 0.4 + d,
                        ecc_or_replay_log: 0.0,
                        throttle_events: 0.0,
                        clock_health_ratio: 1.0,
                    }
                },
                fault_within_7d: u8::from(faulty),
            });
        }
    }
    let fitted = RiskModel::fit_from_records(&labeled).expect("fit_from_records");
    assert!(fitted.classifier.grad_norm < 1e-12);
    assert!(fitted.auroc_holdout.unwrap() >= 0.90);
    assert!(fitted.ece_holdout.unwrap().is_finite());

    let y_bin = [0_u8, 0, 1, 1];
    let p_bin = [0.1, 0.2, 0.8, 0.9];
    assert!((auroc(&y_bin, &p_bin).unwrap() - 1.0).abs() < 1e-12);
    assert!(brier_score(&y_bin, &p_bin).unwrap() < 0.05);
    assert!(log_loss(&y_bin, &p_bin).unwrap() < 0.25);
    assert!(expected_calibration_error(&y_bin, &p_bin, 2).unwrap() < 0.2);

    // Negative / non-finite inference rejection.
    let bad_cases = [
        GpuFeatures {
            thermal_margin_norm: -0.01,
            util_load: 0.5,
            ecc_or_replay_log: 0.0,
            throttle_events: 0.0,
            clock_health_ratio: 1.0,
        },
        GpuFeatures {
            thermal_margin_norm: 0.5,
            util_load: f64::NAN,
            ecc_or_replay_log: 0.0,
            throttle_events: 0.0,
            clock_health_ratio: 1.0,
        },
    ];
    for bad in &bad_cases {
        assert!(matches!(prior.predict_proba(bad), Err(CoreWeirError::Model(_))));
    }

    // StandardScaler zero-variance guard.
    let const_col_data = [
        [1.0, 42.0, 0.0, 2.0, 10.0],
        [3.0, 42.0, 0.5, 4.0, 20.0],
        [5.0, 42.0, 1.0, 6.0, 30.0],
    ];
    let scaler = StandardScaler::fit(&const_col_data).unwrap();
    assert_eq!(scaler.std[1], 1.0);
    assert_eq!(scaler.transform(&[3.0, 42.0, 0.5, 4.0, 20.0])[1], 0.0);
}

fn next_combination(comb: &mut [usize], n: usize) -> bool {
    let k = comb.len();
    for i in (0..k).rev() {
        if comb[i] < n - k + i {
            comb[i] += 1;
            for j in (i + 1)..k {
                comb[j] = comb[j - 1] + 1;
            }
            return true;
        }
    }
    false
}

#[test]
fn placement_bounds_p7_clamping_exact_small_fleet_and_waste_metrics() {
    let fleet = fixture_fleet(32);

    assert!(matches!(place_first_fit(&fleet, 0), Err(CoreWeirError::Placement(_))));
    assert!(matches!(
        place_first_fit(&fleet, fleet.len() + 1),
        Err(CoreWeirError::Placement(_))
    ));
    assert!(matches!(
        place_min_crash_risk(&fleet, 0),
        Err(CoreWeirError::Placement(_))
    ));
    assert!(matches!(
        place_min_waste(&fleet, 0, DEFAULT_CKPT_MIN, DEFAULT_RESTART_MIN),
        Err(CoreWeirError::Placement(_))
    ));

    let small = &fleet[..10];
    let k = 4;
    let crash_sel: BTreeSet<usize> = place_min_crash_risk(small, k).unwrap().into_iter().collect();
    let waste_sel = place_min_waste(small, k, DEFAULT_CKPT_MIN, DEFAULT_RESTART_MIN).unwrap();
    let waste_plan = evaluate_placement(
        small,
        &waste_sel,
        "waste",
        "waste",
        DEFAULT_HOURS,
        DEFAULT_CKPT_MIN,
        DEFAULT_RESTART_MIN,
    )
    .unwrap();

    let mut comb: Vec<usize> = (0..k).collect();
    let mut best_surv = -1.0_f64;
    let mut best_crash_comb = BTreeSet::new();
    let mut best_brute_waste = f64::INFINITY;
    loop {
        let surv: f64 = comb.iter().map(|&i| 1.0 - small[i].p7).product();
        if surv > best_surv {
            best_surv = surv;
            best_crash_comb = comb.iter().copied().collect();
        }
        let eval = evaluate_placement(
            small,
            &comb,
            "c",
            "c",
            DEFAULT_HOURS,
            DEFAULT_CKPT_MIN,
            DEFAULT_RESTART_MIN,
        )
        .unwrap();
        if eval.wasted_share < best_brute_waste {
            best_brute_waste = eval.wasted_share;
        }
        if !next_combination(&mut comb, small.len()) {
            break;
        }
    }
    assert_eq!(crash_sel, best_crash_comb);
    assert!((waste_plan.wasted_share - best_brute_waste).abs() <= 1e-12);

    let crafted = vec![
        fixture_gpu(0, 0.001, 0.0),
        fixture_gpu(1, 0.010, 15.0),
        fixture_gpu(2, 0.011, 15.0),
        fixture_gpu(3, 0.012, 15.0),
    ];
    let c_idx = place_min_crash_risk(&crafted, 2).unwrap();
    let w_idx = place_min_waste(&crafted, 2, DEFAULT_CKPT_MIN, DEFAULT_RESTART_MIN).unwrap();
    assert!(c_idx.contains(&0));
    assert!(!w_idx.contains(&0));

    let extreme = vec![
        fixture_gpu(0, 1.0, 15.0),
        fixture_gpu(1, 0.02, 15.0),
        fixture_gpu(2, 0.03, 15.0),
    ];
    let clamp_idx = place_min_waste(&extreme, 2, DEFAULT_CKPT_MIN, DEFAULT_RESTART_MIN).unwrap();
    assert_eq!(clamp_idx, vec![1, 2]);
    let clamp_eval = evaluate_placement(
        &extreme,
        &[0, 1],
        "p7_one",
        "p7_one",
        DEFAULT_HOURS,
        DEFAULT_CKPT_MIN,
        DEFAULT_RESTART_MIN,
    )
    .unwrap();
    assert!(clamp_eval.wasted_share.is_finite());
    assert!(clamp_eval.effective_time_loss.is_finite());

    let bad_p7 = vec![fixture_gpu(0, f64::NAN, 15.0), fixture_gpu(1, 0.01, 15.0)];
    assert!(matches!(
        place_min_crash_risk(&bad_p7, 1),
        Err(CoreWeirError::Placement(_))
    ));
}

#[test]
fn twin_controller_waste_metrics_site_impact_and_eda_payload() {
    let fleet = fixture_fleet(32);
    let g_burst = reference_fabric(true);
    let (src, dst) = g_burst.default_endpoints().unwrap();
    let burst_routes = reference_route_plans(true);

    let online = run_controller(
        &g_burst,
        src,
        dst,
        DEMAND_BURST_GBPS,
        &fleet,
        true,
        false,
        16,
        0.35,
        DEFAULT_CKPT_MIN,
        COMM_SHARE,
    )
    .expect("online burst controller");
    let by_id: BTreeMap<&str, _> = online
        .checks
        .iter()
        .map(|c| (c.plan_id.as_str(), c))
        .collect();
    assert!(!by_id["static"].passed());
    assert!(!by_id["route_only"].passed());
    assert!(by_id["coreweir"].passed());
    assert!(by_id["offline"].passed());
    assert_eq!(online.selected.plan_id, "coreweir");
    assert!(online.selected.needs_controller);
    assert!(online
        .selected
        .placement
        .gpu_idx
        .iter()
        .all(|&idx| fleet[idx].soh >= SOH_MIN));

    let sel = &online.selected;
    let net_stretch = network_waste(sel.route.peak_load, COMM_SHARE);
    let expected_add = (sel.placement.additive_wasted_share + net_stretch).min(1.0);
    let expected_eff = (1.0
        - (1.0 - sel.placement.rollback_share).max(0.0)
            / (sel.placement.straggler_slowdown * (1.0 + net_stretch)))
    .clamp(0.0, 1.0);
    assert!((sel.additive_wasted_share - expected_add).abs() < 1e-12);
    assert!((sel.effective_time_loss - expected_eff).abs() < 1e-12);

    assert!(matches!(
        verify_plan(
            "bad",
            "bad",
            online.routes.lp.clone(),
            online.health_placement.clone(),
            true,
            false,
            1.5,
            COMM_SHARE
        ),
        Err(CoreWeirError::SafetyTwin(_))
    ));

    let offline = run_controller(
        &g_burst,
        src,
        dst,
        DEMAND_BURST_GBPS,
        &fleet,
        true,
        true,
        16,
        0.35,
        DEFAULT_CKPT_MIN,
        COMM_SHARE,
    )
    .expect("offline burst controller");
    assert_eq!(offline.selected.plan_id, "offline");
    assert!(!offline.selected.needs_controller);

    let impact = site_impact(&online, &burst_routes, &SiteAssumptions::default()).unwrap();
    assert!(impact.saved_share > 0.0);
    assert!(impact.new_waste <= impact.baseline_waste);
    assert!(impact.saved_mwh > 0.0);
    assert!(impact.saved_eur > 0.0);

    let payload = eda_payload(&online, &g_burst, &fleet).unwrap();
    assert_eq!(payload.plan, "coreweir");
    assert!(payload.dry_run_verified);
    assert_eq!(payload.training_gpus.len(), 16);
    assert_eq!(payload.pfc_ceiling, PFC_CEILING);
    let json_str = payload.to_json_pretty().unwrap();
    let parsed: serde_json::Value = serde_json::from_str(&json_str).expect("valid JSON");
    assert_eq!(parsed["plan"], "coreweir");
}

#[test]
fn soh_logistic_regression_rejects_non_finite_features_and_invalid_labels() {
    let x_nan = [
        [f64::NAN, 0.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0, 0.0, 0.0],
    ];
    let x_inf = [
        [f64::INFINITY, 0.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0, 0.0, 0.0],
    ];
    let y_ok = [0_u8, 1_u8, 0_u8];

    assert!(matches!(
        LogisticRegression::fit(&x_nan, &y_ok, 1.0),
        Err(CoreWeirError::Model(_))
    ));
    assert!(matches!(
        LogisticRegression::fit(&x_inf, &y_ok, 1.0),
        Err(CoreWeirError::Model(_))
    ));

    let x_ok = [[0.0; 5], [1.0; 5], [-1.0; 5]];
    let y_invalid = [0_u8, 1_u8, 2_u8];
    assert!(matches!(
        LogisticRegression::fit(&x_ok, &y_invalid, 1.0),
        Err(CoreWeirError::Model(_))
    ));
}

#[test]
fn from_measured_host_fabric_handles_empty_zero_speed_and_error_nics() {
    use coreweir::os_telemetry::{LoopbackProbeMetrics, NicSnapshot};

    let zero_lo = LoopbackProbeMetrics {
        rtt_p50_ms: 0.05,
        rtt_p95_ms: 0.10,
        throughput_gbps: 0.0,
        payload_bytes: 65536,
        rtt_iters: 10,
    };
    assert!(matches!(
        Graph::from_measured_host_fabric(&[], &zero_lo, 1.0),
        Err(CoreWeirError::Routing(_))
    ));

    let zero_speed_nic = NicSnapshot {
        name: "eth0".to_string(),
        alias: "eth0".to_string(),
        mtu: 1500,
        tx_link_bps: 0,
        rx_link_bps: 0,
        in_octets: 0,
        out_octets: 0,
        in_errors: 0,
        out_errors: 0,
        in_discards: 0,
        out_discards: 0,
    };
    assert!(matches!(
        Graph::from_measured_host_fabric(&[zero_speed_nic], &zero_lo, 1.0),
        Err(CoreWeirError::Routing(_))
    ));

    let pos_lo = LoopbackProbeMetrics {
        throughput_gbps: 20.0,
        ..zero_lo
    };
    let lo_only = Graph::from_measured_host_fabric(&[], &pos_lo, 4.0).expect("loopback-only fabric");
    assert_eq!(lo_only.edges().len(), 2);
    assert!((lo_only.edges()[0].capacity_gbps - 20.0).abs() < 1e-9);

    let err_nic = NicSnapshot {
        name: "eth1".to_string(),
        alias: "Primary-10G".to_string(),
        mtu: 1200,
        tx_link_bps: 10_000_000_000,
        rx_link_bps: 10_000_000_000,
        in_octets: 1000,
        out_octets: 1000,
        in_errors: 25,
        out_errors: 0,
        in_discards: 5,
        out_discards: 0,
    };
    let g_err =
        Graph::from_measured_host_fabric(&[err_nic], &zero_lo, 2.0).expect("error-derated NIC");
    assert_eq!(g_err.edges().len(), 2);
    // 10 Gbps derated by 10% for errors/discards -> 9.0 Gbps; total latency = 0.05 + 0.50 + 0.20 = 0.75 ms.
    assert!((g_err.edges()[0].capacity_gbps - 9.0).abs() < 1e-9);
    assert!((g_err.edges()[0].latency_ms - 0.375).abs() < 1e-9);
}

#[test]
fn from_measured_host_fabric_avoids_loopback_double_count_and_prepare_burst_works() {
    use coreweir::os_telemetry::{LoopbackProbeMetrics, NicSnapshot};

    let lo_nic = NicSnapshot {
        name: "lo".to_string(),
        alias: "Loopback Pseudo-Interface 1".to_string(),
        mtu: 65535,
        tx_link_bps: 20_000_000_000,
        rx_link_bps: 20_000_000_000,
        in_octets: 0,
        out_octets: 0,
        in_errors: 0,
        out_errors: 0,
        in_discards: 0,
        out_discards: 0,
    };
    let eth_nic = NicSnapshot {
        name: "eth0".to_string(),
        alias: "Ethernet".to_string(),
        mtu: 1500,
        tx_link_bps: 10_000_000_000,
        rx_link_bps: 10_000_000_000,
        in_octets: 0,
        out_octets: 0,
        in_errors: 0,
        out_errors: 0,
        in_discards: 0,
        out_discards: 0,
    };
    let lo_probe = LoopbackProbeMetrics {
        rtt_p50_ms: 0.04,
        rtt_p95_ms: 0.08,
        throughput_gbps: 25.0,
        payload_bytes: 65536,
        rtt_iters: 10,
    };

    let g = Graph::from_measured_host_fabric(&[lo_nic, eth_nic], &lo_probe, 1.0)
        .expect("measured fabric with loopback NIC");
    assert!(
        !g.nodes().iter().any(|n| n == "Loopback-TCP"),
        "must not add duplicate Loopback-TCP lane when a loopback NIC is already present: {:?}",
        g.nodes()
    );
    assert_eq!(g.edges().len(), 4);

    let (src, _) = g.default_endpoints().unwrap();
    let (burst_g, burst_demand) = g.prepare_burst(src).expect("prepare_burst");
    // Lowest-latency lane (loopback at 0.04 ms) is degraded by 0.5: 20 Gbps -> 10 Gbps.
    assert!((burst_g.edges()[0].capacity_gbps - 10.0).abs() < 1e-9);
    assert!((burst_g.edges()[1].capacity_gbps - 10.0).abs() < 1e-9);
    assert!((burst_g.edges()[2].capacity_gbps - 10.0).abs() < 1e-9);
    let expected_demand = burst_g.calibrated_burst_demand(src);
    assert!((burst_demand - expected_demand).abs() < 1e-12);
}

#[test]
fn soh_fit_from_records_rejects_single_positive_gpu_and_impact_rejects_invalid_domains() {
    let single_pos = vec![
        LabeledGpuRecord {
            gpu_id: 0,
            features: GpuFeatures {
                thermal_margin_norm: 0.1,
                util_load: 0.9,
                ecc_or_replay_log: 1.0,
                throttle_events: 1.0,
                clock_health_ratio: 0.7,
            },
            fault_within_7d: 1,
        },
        LabeledGpuRecord {
            gpu_id: 1,
            features: GpuFeatures {
                thermal_margin_norm: 0.8,
                util_load: 0.3,
                ecc_or_replay_log: 0.0,
                throttle_events: 0.0,
                clock_health_ratio: 1.0,
            },
            fault_within_7d: 0,
        },
        LabeledGpuRecord {
            gpu_id: 2,
            features: GpuFeatures {
                thermal_margin_norm: 0.85,
                util_load: 0.2,
                ecc_or_replay_log: 0.0,
                throttle_events: 0.0,
                clock_health_ratio: 1.0,
            },
            fault_within_7d: 0,
        },
        LabeledGpuRecord {
            gpu_id: 3,
            features: GpuFeatures {
                thermal_margin_norm: 0.9,
                util_load: 0.1,
                ecc_or_replay_log: 0.0,
                throttle_events: 0.0,
                clock_health_ratio: 1.0,
            },
            fault_within_7d: 0,
        },
    ];
    assert!(matches!(
        RiskModel::fit_from_records(&single_pos),
        Err(CoreWeirError::Model(_))
    ));

    let fleet = fixture_fleet(32);
    let g_burst = reference_fabric(true);
    let (src, dst) = g_burst.default_endpoints().unwrap();
    let burst_routes = reference_route_plans(true);
    let online = run_controller(
        &g_burst,
        src,
        dst,
        DEMAND_BURST_GBPS,
        &fleet,
        true,
        false,
        16,
        0.35,
        DEFAULT_CKPT_MIN,
        COMM_SHARE,
    )
    .unwrap();

    let bad_sites = [
        SiteAssumptions {
            kw_per_gpu: -0.1,
            ..SiteAssumptions::default()
        },
        SiteAssumptions {
            wue_l_per_kwh: -1.0,
            ..SiteAssumptions::default()
        },
        SiteAssumptions {
            eur_per_gpu_h: f64::NAN,
            ..SiteAssumptions::default()
        },
        SiteAssumptions {
            nordic_wue_l_per_kwh: -0.2,
            ..SiteAssumptions::default()
        },
        SiteAssumptions {
            burst_duty: 1.2,
            ..SiteAssumptions::default()
        },
        SiteAssumptions {
            nordic_shift_share: -0.05,
            ..SiteAssumptions::default()
        },
        SiteAssumptions {
            nordic_shift_share: 1.05,
            ..SiteAssumptions::default()
        },
    ];
    for bad in bad_sites {
        assert!(
            matches!(
                site_impact(&online, &burst_routes, &bad),
                Err(CoreWeirError::Placement(_))
            ),
            "expected Placement error for invalid site assumptions {bad:?}"
        );
    }
}
