//! Black-box acceptance and regression tests for CoreWeir's pure-Rust control plane:
//! fabric routing (`OSPF`, `LP`, `WCMP`), GPU State-of-Health (`SoH`) modeling,
//! placement optimization, deterministic safety twin, and site impact / EDA payload.

use std::collections::{BTreeMap, BTreeSet};

use coreweir::error::CoreWeirError;
use coreweir_cluster::impact::{eda_payload, site_impact, SiteAssumptions};
use coreweir_cluster::placement::{
    evaluate_placement, place_first_fit, place_min_crash_risk, place_min_waste, DEFAULT_CKPT_MIN,
    DEFAULT_HOURS, DEFAULT_RESTART_MIN,
};
use coreweir_cluster::routing::{
    build_fabric, evaluate_flows, network_waste, ospf_route, route_plans,
    solve_min_congestion_routing, wcmp_route, EdgeId, Graph, COMM_SHARE, DEMAND_BURST_GBPS,
    DEMAND_NORMAL_GBPS, DST_NODE, PFC_CEILING, SRC_NODE,
};
use coreweir_cluster::soh::{
    auroc, brier_score, build_default_fleet, expected_calibration_error, fit_default_risk_model,
    fit_risk_model, log_loss, throttle_slowdown, GpuFeatures, GpuRecord, LogisticRegression,
    StandardScaler, SOH_MIN,
};
use coreweir_cluster::twin::{run_controller, verify_plan};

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

#[test]
fn routing_normal_and_burst_parity_and_flow_conservation() {
    // Normal mode (90 Gbps, primary cap 200 Gbps)
    let normal = route_plans(false).expect("normal route_plans");
    let g_norm = build_fabric(false);
    let src_n = g_norm.node_id(SRC_NODE).unwrap();
    let dst_n = g_norm.node_id(DST_NODE).unwrap();

    assert!((normal.ospf.peak_load - 0.45).abs() < 1e-6);
    assert!((normal.ospf.mean_latency_ms - 3.40).abs() < 1e-6);
    assert_eq!(normal.ospf.paused_share, 0.0);
    assert!(normal.ospf.passes_ceiling);
    assert_flow_conservation(&g_norm, &normal.ospf.flows_gbps, src_n, dst_n, DEMAND_NORMAL_GBPS, 1e-7);

    // Source cut in normal mode is 240 + 200 = 440 Gbps -> u* = 90 / 440 = 0.204545...
    assert!((normal.lp.peak_load - 90.0 / 440.0).abs() < 1e-6);
    assert!((normal.lp.mean_latency_ms - 4.247727).abs() < 1e-4);
    assert_eq!(normal.lp.paused_share, 0.0);
    assert!(normal.lp.passes_ceiling);
    assert_flow_conservation(&g_norm, &normal.lp.flows_gbps, src_n, dst_n, DEMAND_NORMAL_GBPS, 1e-7);

    assert!((normal.wcmp.peak_load - 0.241071).abs() < 1e-5);
    assert!((normal.wcmp.mean_latency_ms - 4.675).abs() < 1e-6);
    assert_eq!(normal.wcmp.paused_share, 0.0);
    assert!(normal.wcmp.passes_ceiling);
    assert_flow_conservation(&g_norm, &normal.wcmp.flows_gbps, src_n, dst_n, DEMAND_NORMAL_GBPS, 1e-7);

    // Burst mode (155 Gbps, primary cap degraded to 110 Gbps)
    let burst = route_plans(true).expect("burst route_plans");
    let g_burst = build_fabric(true);
    let src_b = g_burst.node_id(SRC_NODE).unwrap();
    let dst_b = g_burst.node_id(DST_NODE).unwrap();

    assert!((burst.ospf.peak_load - 155.0 / 110.0).abs() < 1e-6);
    assert!((burst.ospf.mean_latency_ms - 3.40).abs() < 1e-6);
    assert!(burst.ospf.paused_share > 0.25);
    assert!((burst.ospf.paused_share - 45.0 / 155.0).abs() < 1e-6);
    assert!(!burst.ospf.passes_ceiling);
    assert_eq!(burst.ospf.congested_edges.len(), 2);
    assert!((burst.ospf.total_excess_gbps - 90.0).abs() < 1e-6);
    assert_flow_conservation(&g_burst, &burst.ospf.flows_gbps, src_b, dst_b, DEMAND_BURST_GBPS, 1e-7);

    // Exact 2-pass LP optimum on degraded fabric: min-cut = 110 + 150 + 160 = 420 Gbps
    // u* = 155 / 420 = 0.369047619..., exact latency = 1955 / 420 = 4.6547619... ms (R3-LP-02).
    assert!((burst.lp.peak_load - 155.0 / 420.0).abs() < 1e-7);
    assert_eq!((100.0 * burst.lp.peak_load * 10.0).round() / 10.0, 36.9);
    assert!((burst.lp.mean_latency_ms - 1955.0 / 420.0).abs() < 1e-6);
    assert_eq!((burst.lp.mean_latency_ms * 100.0).round() / 100.0, 4.65);
    assert_eq!(burst.lp.paused_share, 0.0);
    assert_eq!(burst.lp.total_excess_gbps, 0.0);
    assert!(burst.lp.congested_edges.is_empty());
    assert!(burst.lp.passes_ceiling);
    assert_flow_conservation(&g_burst, &burst.lp.flows_gbps, src_b, dst_b, DEMAND_BURST_GBPS, 1e-7);

    assert!(burst.wcmp.peak_load <= PFC_CEILING);
    assert!((burst.wcmp.peak_load - 0.415179).abs() < 1e-5);
    assert!((burst.wcmp.mean_latency_ms - 4.675).abs() < 1e-6);
    assert_eq!(burst.wcmp.paused_share, 0.0);
    assert_flow_conservation(&g_burst, &burst.wcmp.flows_gbps, src_b, dst_b, DEMAND_BURST_GBPS, 1e-7);
}

#[test]
fn overloaded_lp_returns_valid_u_gt_one_and_strict_lexicographic_min_congestion() {
    let g = build_fabric(true);
    let src = g.node_id(SRC_NODE).unwrap();
    let dst = g.node_id(DST_NODE).unwrap();

    // Demand 600 Gbps > 420 Gbps min-cut must succeed with u* = 600/420 > 1.0 (R3-LP-03).
    let overloaded =
        solve_min_congestion_routing(&g, src, dst, 600.0, "lp", "LP overloaded").unwrap();
    assert!((overloaded.peak_load - 600.0 / 420.0).abs() < 1e-7);
    assert!(overloaded.peak_load > 1.0);
    assert!(overloaded.paused_share > 0.0);
    assert!(overloaded.total_excess_gbps >= 180.0 - 1e-7);
    assert!(!overloaded.congested_edges.is_empty());
    assert!(!overloaded.passes_ceiling);
    assert_flow_conservation(&g, &overloaded.flows_gbps, src, dst, 600.0, 1e-7);

    // High-latency parallel link must still be used to minimize u* rather than trading u* for latency (R3-LP-03b).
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
    assert!((lex.peak_load - 0.5).abs() < 1e-7, "must split 50/50 despite high latency");
    assert_flow_conservation(&g2, &lex.flows_gbps, s, t, 100.0, 1e-7);
}

#[test]
fn routing_zero_demand_and_invalid_inputs_handled_cleanly() {
    let mut g = Graph::new();
    let a = g.add_node("A");
    let b = g.add_node("B");
    let c = g.add_node("C");

    // Self-loop rejection
    assert!(matches!(g.add_edge(a, a, 100.0, 1.0), Err(CoreWeirError::Routing(_))));
    // Non-positive or non-finite capacity rejection
    assert!(matches!(g.add_edge(a, b, 0.0, 1.0), Err(CoreWeirError::Routing(_))));
    assert!(matches!(g.add_edge(a, b, -50.0, 1.0), Err(CoreWeirError::Routing(_))));
    assert!(matches!(g.add_edge(a, b, f64::NAN, 1.0), Err(CoreWeirError::Routing(_))));
    assert!(matches!(g.add_edge(a, b, f64::INFINITY, 1.0), Err(CoreWeirError::Routing(_))));
    // Negative or non-finite latency rejection
    assert!(matches!(g.add_edge(a, b, 100.0, -0.01), Err(CoreWeirError::Routing(_))));
    assert!(matches!(g.add_edge(a, b, 100.0, f64::NAN), Err(CoreWeirError::Routing(_))));
    // Out-of-range endpoints
    assert!(matches!(g.add_edge(a, 99, 100.0, 1.0), Err(CoreWeirError::Routing(_))));

    g.add_edge(a, b, 100.0, 1.5).unwrap();
    // Duplicate directed edge rejection (R3-LP-01)
    assert!(matches!(g.add_edge(a, b, 50.0, 2.0), Err(CoreWeirError::Routing(_))));
    // Reverse edge is distinct and allowed
    g.add_edge(b, a, 100.0, 1.5).unwrap();

    // Zero demand returns exact zero-flow RoutePlan
    let zero_lp = solve_min_congestion_routing(&g, a, b, 0.0, "lp", "LP").unwrap();
    assert_eq!(zero_lp.peak_load, 0.0);
    assert_eq!(zero_lp.mean_latency_ms, 0.0);
    assert_eq!(zero_lp.paused_share, 0.0);
    assert!(zero_lp.flows_gbps.values().all(|&f| f == 0.0));

    let zero_ospf = ospf_route(&g, a, b, 0.0).unwrap();
    assert_eq!(zero_ospf.peak_load, 0.0);
    assert_eq!(zero_ospf.mean_latency_ms, 0.0);

    let zero_wcmp = wcmp_route(&g, 0.0).unwrap();
    assert_eq!(zero_wcmp.peak_load, 0.0);

    // source == target returns exact zero-flow RoutePlan
    let same = solve_min_congestion_routing(&g, a, a, 50.0, "lp", "LP").unwrap();
    assert_eq!(same.peak_load, 0.0);
    assert_eq!(same.mean_latency_ms, 0.0);
    assert!(same.flows_gbps.values().all(|&f| f == 0.0));

    // Negative / NaN demand & unreachable node & unknown node IDs
    assert!(matches!(
        solve_min_congestion_routing(&g, a, b, -1.0, "lp", "LP"),
        Err(CoreWeirError::Routing(_))
    ));
    assert!(matches!(
        solve_min_congestion_routing(&g, a, b, f64::NAN, "lp", "LP"),
        Err(CoreWeirError::Routing(_))
    ));
    assert!(matches!(
        ospf_route(&g, a, b, -10.0),
        Err(CoreWeirError::Routing(_))
    ));
    assert!(matches!(
        ospf_route(&g, a, c, 10.0),
        Err(CoreWeirError::Routing(_))
    ));
    assert!(matches!(
        solve_min_congestion_routing(&g, a, c, 10.0, "lp", "LP"),
        Err(CoreWeirError::Routing(_))
    ));
    assert!(matches!(g.node_id("Missing"), Err(CoreWeirError::Routing(_))));
    assert!(matches!(
        evaluate_flows(&g, &BTreeMap::from([((a, c), 10.0)]), 10.0, "x", "x", 0.0),
        Err(CoreWeirError::Routing(_))
    ));
}

#[test]
fn soh_risk_model_splits_calibration_domain_and_scaler_safety() {
    let risk = fit_default_risk_model().expect("fit_default_risk_model");

    // 75/25 GroupShuffleSplit sizes on 500 GPUs
    assert_eq!(risk.n_train_gpus, 375);
    assert_eq!(risk.n_test_gpus, 125);
    assert_eq!(risk.n_train_gpus + risk.n_test_gpus, 500);
    assert_eq!(risk.cv.n_folds, 5);

    // Convergence, discrimination, and calibration bounds (R3-ML-01)
    assert!(risk.classifier.grad_norm < 1e-12);
    assert!(risk.auroc >= 0.80, "auroc={}", risk.auroc);
    assert!(risk.brier <= 0.10, "brier={}", risk.brier);
    assert!(risk.ece <= 0.05, "ece={}", risk.ece);
    assert!(risk.log_loss.is_finite() && risk.log_loss > 0.0);
    assert!(risk.base_rate > 0.03 && risk.base_rate < 0.25);

    assert!(risk.cv.auroc_mean >= 0.80, "cv auroc_mean={}", risk.cv.auroc_mean);
    assert!(risk.cv.auroc_std >= 0.0 && risk.cv.auroc_std.is_finite());
    assert!(risk.cv.brier_mean <= 0.10, "cv brier_mean={}", risk.cv.brier_mean);
    assert!(risk.cv.ece_mean <= 0.05, "cv ece_mean={}", risk.cv.ece_mean);

    // Physical sign checks on fitted standardized weights
    assert!(risk.coefficients["thermal_cycles_k"] > 0.0);
    assert!(risk.coefficients["temp_headroom_c"] < 0.0);
    assert!(risk.coefficients["ecc_rate_log"] > 0.0);
    assert!(risk.coefficients["age_months"] > 0.0);

    // Deterministic reproducibility across repeated fits
    let risk2 = fit_risk_model(coreweir_cluster::soh::SEED, 500, 12).unwrap();
    assert!((risk.auroc - risk2.auroc).abs() < 1e-12);
    assert!((risk.brier - risk2.brier).abs() < 1e-12);

    // Fleet telemetry domain check (R3-ML-02): strictly non-negative physical quantities
    let fleet = build_default_fleet(&risk).expect("build_default_fleet");
    assert_eq!(fleet.len(), 128);
    for gpu in fleet.iter() {
        assert!(gpu.features.thermal_cycles_k >= 0.0);
        assert!(gpu.features.temp_headroom_c >= 0.0);
        assert!(gpu.features.ecc_rate_log >= 0.0);
        assert!(gpu.features.throttle_events_7d >= 0.0);
        assert!(gpu.features.age_months >= 1.0);
        assert!(gpu.p7 >= 0.0 && gpu.p7 <= 1.0);
        assert!((gpu.soh - 100.0 * (1.0 - gpu.p7)).abs() < 1e-12);
        assert!(gpu.slowdown >= 1.0 && gpu.slowdown <= 1.25);
    }

    // Inference validation rejects negative and non-finite telemetry features (R3-ML-02)
    let bad_cases = [
        GpuFeatures {
            thermal_cycles_k: -0.01,
            temp_headroom_c: 15.0,
            ecc_rate_log: 0.5,
            throttle_events_7d: 1.0,
            age_months: 12.0,
        },
        GpuFeatures {
            thermal_cycles_k: 5.0,
            temp_headroom_c: 15.0,
            ecc_rate_log: -0.2,
            throttle_events_7d: 1.0,
            age_months: 12.0,
        },
        GpuFeatures {
            thermal_cycles_k: 5.0,
            temp_headroom_c: f64::NAN,
            ecc_rate_log: 0.5,
            throttle_events_7d: 1.0,
            age_months: 12.0,
        },
        GpuFeatures {
            thermal_cycles_k: 5.0,
            temp_headroom_c: 15.0,
            ecc_rate_log: 0.5,
            throttle_events_7d: f64::INFINITY,
            age_months: 12.0,
        },
    ];
    for bad in &bad_cases {
        assert!(matches!(risk.predict_proba(bad), Err(CoreWeirError::Model(_))));
    }

    // StandardScaler zero-variance column safety (std == 0.0 -> 1.0)
    let const_col_data = [
        [1.0, 42.0, 0.0, 2.0, 10.0],
        [3.0, 42.0, 0.5, 4.0, 20.0],
        [5.0, 42.0, 1.0, 6.0, 30.0],
    ];
    let scaler = StandardScaler::fit(&const_col_data).unwrap();
    assert_eq!(scaler.mean[1], 42.0);
    assert_eq!(scaler.std[1], 1.0);
    let transformed = scaler.transform(&[3.0, 42.0, 0.5, 4.0, 20.0]);
    assert!(transformed.iter().all(|v| v.is_finite()));
    assert_eq!(transformed[1], 0.0);

    // Explicit group-disjointness + LogisticRegression + metrics check
    let train_groups: BTreeSet<usize> = (0..30).collect();
    let test_groups: BTreeSet<usize> = (30..40).collect();
    assert!(train_groups.is_disjoint(&test_groups));
    let mut x_tr = Vec::new();
    let mut y_tr = Vec::new();
    let mut x_te = Vec::new();
    let mut y_te = Vec::new();
    for g in 0..40usize {
        let feat = [g as f64 * 0.2, 20.0 - (g as f64) * 0.3, (g as f64) * 0.1, 1.0, 12.0];
        let label = u8::from(g % 3 == 0);
        if train_groups.contains(&g) {
            x_tr.push(feat);
            y_tr.push(label);
        } else {
            x_te.push(feat);
            y_te.push(label);
        }
    }
    let sc = StandardScaler::fit(&x_tr).unwrap();
    let x_tr_s: Vec<[f64; 5]> = x_tr.iter().map(|r| sc.transform(r)).collect();
    let clf = LogisticRegression::fit(&x_tr_s, &y_tr, 1.0).unwrap();
    assert!(clf.grad_norm < 1e-12);
    let probs: Vec<f64> = x_te.iter().map(|r| clf.predict_proba(&sc.transform(r))).collect();
    assert!(auroc(&y_te, &probs).unwrap().is_finite());
    assert!(brier_score(&y_te, &probs).unwrap().is_finite());
    assert!(log_loss(&y_te, &probs).unwrap().is_finite());
    assert!(expected_calibration_error(&y_te, &probs, 5).unwrap().is_finite());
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

fn synthetic_gpu(gpu_id: usize, p7: f64, headroom_c: f64) -> GpuRecord {
    GpuRecord {
        gpu_id,
        node: gpu_id / 8,
        slot: gpu_id % 8,
        name: format!("A-n{:02}-g{}", gpu_id / 8, gpu_id % 8),
        features: GpuFeatures {
            thermal_cycles_k: 2.0,
            temp_headroom_c: headroom_c,
            ecc_rate_log: 0.5,
            throttle_events_7d: 1.0,
            age_months: 12.0,
        },
        true_fault_p7: p7,
        p7,
        soh: 100.0 * (1.0 - p7),
        slowdown: throttle_slowdown(headroom_c),
    }
}

#[test]
fn placement_bounds_p7_clamping_exact_small_fleet_and_waste_metrics() {
    let risk = fit_default_risk_model().unwrap();
    let fleet = build_default_fleet(&risk).unwrap();

    // Bounds checks: 1 <= k <= fleet.len()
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
        place_min_crash_risk(&fleet, fleet.len() + 1),
        Err(CoreWeirError::Placement(_))
    ));
    assert!(matches!(
        place_min_waste(&fleet, 0, DEFAULT_CKPT_MIN, DEFAULT_RESTART_MIN),
        Err(CoreWeirError::Placement(_))
    ));
    assert!(matches!(
        place_min_waste(&fleet, fleet.len() + 1, DEFAULT_CKPT_MIN, DEFAULT_RESTART_MIN),
        Err(CoreWeirError::Placement(_))
    ));

    // Exact small-fleet brute-force check on first 10 GPUs, k = 4 (210 combinations)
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
    assert!(
        (waste_plan.wasted_share - best_brute_waste).abs() <= 1e-12,
        "place_min_waste={} != brute_min={}",
        waste_plan.wasted_share,
        best_brute_waste
    );

    // Crafted fleet where lowest-p7 GPU is severely throttled (0 C headroom -> slowdown 1.25):
    // place_min_waste must strictly outperform place_min_crash_risk (R3-ML-03).
    let crafted = vec![
        synthetic_gpu(0, 0.001, 0.0),  // lowest p7, but 25% straggler slowdown!
        synthetic_gpu(1, 0.010, 15.0), // cool, zero slowdown
        synthetic_gpu(2, 0.011, 15.0), // cool, zero slowdown
        synthetic_gpu(3, 0.012, 15.0), // cool, zero slowdown
    ];
    let c_idx = place_min_crash_risk(&crafted, 2).unwrap();
    let w_idx = place_min_waste(&crafted, 2, DEFAULT_CKPT_MIN, DEFAULT_RESTART_MIN).unwrap();
    assert!(c_idx.contains(&0), "crash-only picks throttled GPU 0");
    assert!(!w_idx.contains(&0), "joint waste avoids throttled GPU 0");

    let c_eval = evaluate_placement(
        &crafted,
        &c_idx,
        "crash",
        "crash",
        DEFAULT_HOURS,
        DEFAULT_CKPT_MIN,
        DEFAULT_RESTART_MIN,
    )
    .unwrap();
    let w_eval = evaluate_placement(
        &crafted,
        &w_idx,
        "waste",
        "waste",
        DEFAULT_HOURS,
        DEFAULT_CKPT_MIN,
        DEFAULT_RESTART_MIN,
    )
    .unwrap();
    assert!(w_eval.wasted_share < c_eval.wasted_share);

    // Full fleet dominance: place_min_waste <= place_min_crash_risk
    let full_crash = place_min_crash_risk(&fleet, 64).unwrap();
    let full_waste = place_min_waste(&fleet, 64, DEFAULT_CKPT_MIN, DEFAULT_RESTART_MIN).unwrap();
    let full_crash_eval = evaluate_placement(
        &fleet,
        &full_crash,
        "fc",
        "fc",
        DEFAULT_HOURS,
        DEFAULT_CKPT_MIN,
        DEFAULT_RESTART_MIN,
    )
    .unwrap();
    let full_waste_eval = evaluate_placement(
        &fleet,
        &full_waste,
        "fw",
        "fw",
        DEFAULT_HOURS,
        DEFAULT_CKPT_MIN,
        DEFAULT_RESTART_MIN,
    )
    .unwrap();
    assert!(full_waste_eval.wasted_share <= full_crash_eval.wasted_share + 1e-12);

    // p7 == 1.0 clamping safety (no NaN/inf) and invalid non-finite p7 rejection
    let extreme = vec![
        synthetic_gpu(0, 1.0, 15.0),
        synthetic_gpu(1, 0.02, 15.0),
        synthetic_gpu(2, 0.03, 15.0),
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
    assert!((0.0..=1.0).contains(&clamp_eval.additive_wasted_share));
    assert!((0.0..=1.0).contains(&clamp_eval.effective_time_loss));

    let bad_p7 = vec![synthetic_gpu(0, f64::NAN, 15.0), synthetic_gpu(1, 0.01, 15.0)];
    assert!(matches!(
        place_min_crash_risk(&bad_p7, 1),
        Err(CoreWeirError::Placement(_))
    ));
}

#[test]
fn twin_controller_waste_metrics_site_impact_and_eda_payload() {
    let risk = fit_default_risk_model().unwrap();
    let fleet = build_default_fleet(&risk).unwrap();
    let burst_routes = route_plans(true).unwrap();

    // Online burst mode selects "coreweir" and blocks unsafe plans
    let online = run_controller(&fleet, true, false, 64, 0.35, DEFAULT_CKPT_MIN, COMM_SHARE)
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

    // Verify both additive_wasted_share and multiplicative effective_time_loss formulas (R3-ML-04)
    let sel = &online.selected;
    let net_stretch = network_waste(sel.route.peak_load, COMM_SHARE);
    let expected_add = (sel.placement.additive_wasted_share + net_stretch).min(1.0);
    let expected_eff = (1.0
        - (1.0 - sel.placement.rollback_share).max(0.0)
            / (sel.placement.straggler_slowdown * (1.0 + net_stretch)))
    .clamp(0.0, 1.0);
    assert!((sel.additive_wasted_share - expected_add).abs() < 1e-12);
    assert!((sel.wasted_share - sel.additive_wasted_share).abs() < 1e-12);
    assert!((sel.effective_time_loss - expected_eff).abs() < 1e-12);

    // Verify verify_plan rejects invalid parameters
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

    // Offline burst mode selects "offline" with needs_controller == false
    let offline = run_controller(&fleet, true, true, 64, 0.35, DEFAULT_CKPT_MIN, COMM_SHARE)
        .expect("offline burst controller");
    let off_by_id: BTreeMap<&str, _> = offline
        .checks
        .iter()
        .map(|c| (c.plan_id.as_str(), c))
        .collect();
    assert!(!off_by_id["coreweir"].passed());
    assert!(!off_by_id["route_only"].passed());
    assert_eq!(offline.selected.plan_id, "offline");
    assert!(!offline.selected.needs_controller);

    // Impossible job size / crash limit fails cleanly with SafetyTwin error
    let blocked = run_controller(&fleet, true, false, 112, 0.35, DEFAULT_CKPT_MIN, COMM_SHARE);
    assert!(matches!(blocked, Err(CoreWeirError::SafetyTwin(_))));

    // Site impact savings & monotonicity
    let impact = site_impact(&online, &burst_routes, &SiteAssumptions::default()).unwrap();
    assert!(impact.saved_share > 0.0);
    assert!(impact.new_waste <= impact.baseline_waste);
    assert!(impact.new_effective_time_loss <= impact.baseline_effective_time_loss);
    assert!(impact.saved_mwh > 0.0);
    assert!(impact.saved_water_l > 0.0);
    assert!(impact.saved_eur > 0.0);
    assert!(impact.nordic_water_l > 0.0);

    // EDA payload JSON round-trip
    let g_burst = build_fabric(true);
    let payload = eda_payload(&online, &g_burst, &fleet).unwrap();
    assert_eq!(payload.plan, "coreweir");
    assert!(payload.dry_run_verified);
    assert_eq!(payload.training_gpus.len(), 64);
    assert_eq!(payload.pfc_ceiling, PFC_CEILING);

    let json_str = payload.to_json_pretty().unwrap();
    let parsed: serde_json::Value = serde_json::from_str(&json_str).expect("valid JSON");
    assert_eq!(parsed["plan"], "coreweir");
    assert_eq!(parsed["dry_run_verified"], true);
    assert_eq!(parsed["training_gpus"].as_array().unwrap().len(), 64);
    assert_eq!(
        parsed["target"],
        "Nokia EDA transaction -> SR Linux (gNMI set)"
    );
    let next_hops = parsed["next_hop_gbps"].as_object().unwrap();
    assert!(!next_hops.is_empty());
    let src_out: f64 = next_hops[SRC_NODE]
        .as_object()
        .unwrap()
        .values()
        .map(|v| v.as_f64().unwrap())
        .sum();
    assert!((src_out - DEMAND_BURST_GBPS).abs() < 0.05);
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

    assert!(
        matches!(
            LogisticRegression::fit(&x_nan, &y_ok, 1.0),
            Err(CoreWeirError::Model(_))
        ),
        "LogisticRegression::fit must reject NaN features instead of returning NaN weights"
    );
    assert!(
        matches!(
            LogisticRegression::fit(&x_inf, &y_ok, 1.0),
            Err(CoreWeirError::Model(_))
        ),
        "LogisticRegression::fit must reject Inf features instead of returning NaN weights"
    );

    let x_ok = [[0.0; 5], [1.0; 5], [-1.0; 5]];
    let y_invalid = [0_u8, 1_u8, 2_u8];
    assert!(
        matches!(
            LogisticRegression::fit(&x_ok, &y_invalid, 1.0),
            Err(CoreWeirError::Model(_))
        ),
        "LogisticRegression::fit must reject labels outside {{0, 1}}"
    );
}
