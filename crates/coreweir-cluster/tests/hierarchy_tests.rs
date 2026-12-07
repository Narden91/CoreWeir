//! Integration tests for `coreweir-cluster`:
//! - 4-tier closed-loop load-conserving hierarchical benchmark (`L3 -> L2 -> L1 -> L0`)
//! - Live `L1` `NodeSupervisor` telemetry integration on RTX 5080 (`#[cfg(feature = "full")]`)

use coreweir_cluster::hierarchy::{run_hierarchy_benchmark, HierarchyConfig};

#[test]
fn hierarchy_4tier_closed_loop_conserves_load_and_verifies_safety_twin() {
    // Use 4 seeds here to keep CI execution brisk while exercising multi-seed Student-t CIs.
    let cfg = HierarchyConfig {
        n_seeds: 4,
        ..HierarchyConfig::default()
    };
    let run1 = run_hierarchy_benchmark(&cfg).expect("hierarchy benchmark run 1");
    let run2 = run_hierarchy_benchmark(&cfg).expect("hierarchy benchmark run 2");

    // Honest simulation flag and 4-arm ablation presence.
    assert!(
        run1.is_simulated,
        "run_hierarchy_benchmark must be tagged is_simulated == true"
    );
    assert!(!run1.ablation_static_split.policy_name.is_empty());
    assert!(!run1.ablation_health_only.policy_name.is_empty());

    // Honest Safety-Twin execution invariants (distinct from twin_rejections).
    assert_eq!(
        run1.coreweir.unsafe_plans_executed, 0,
        "Safety-Twin-gated CoreWeir arm must never execute an unverified plan"
    );
    assert_eq!(
        run1.ablation_health_only.unsafe_plans_executed, 0,
        "Safety-Twin-gated health-only ablation must never execute an unverified plan"
    );
    assert!(
        run1.baseline.unsafe_plans_executed > 0,
        "unverified baseline arm should expose unsafe plans under burst/fault conditions"
    );

    // Multi-seed CI ordering & finite accounting checks (including bg_shortfall).
    for arm in [
        &run1.baseline,
        &run1.ablation_static_split,
        &run1.ablation_health_only,
        &run1.coreweir,
    ] {
        assert!(arm.bg_shortfall >= 0.0 && arm.bg_shortfall.is_finite());
        assert!(arm.eta_cw_ci95[0] <= arm.eta_cw && arm.eta_cw <= arm.eta_cw_ci95[1]);
        assert!(
            arm.sla_compliance_ci95[0] <= arm.mean_sla_compliance
                && arm.mean_sla_compliance <= arm.sla_compliance_ci95[1]
        );
        assert!(
            arm.effective_time_loss_ci95[0] <= arm.effective_time_loss
                && arm.effective_time_loss <= arm.effective_time_loss_ci95[1]
        );
    }
    assert!(
        run1.eta_cw_gain_pct_ci95[0] <= run1.eta_cw_gain_pct
            && run1.eta_cw_gain_pct <= run1.eta_cw_gain_pct_ci95[1]
    );

    // Control-logic activity invariants.
    assert!(
        run1.coreweir.thermal_failover_events > 0,
        "expected L1 thermal/SoH failover events"
    );
    assert!(
        run1.coreweir.offline_fallback_steps > 0,
        "expected autonomous offline WCMP fallback steps"
    );
    assert!(
        run1.coreweir.partition_switches > 0,
        "expected L0 roofline partition switches"
    );

    // Simulator physics sanity checks (NOT independent physical hardware proof).
    assert!(
        run1.eta_cw_gain_pct > 0.0 && run1.coreweir.eta_cw > run1.baseline.eta_cw,
        "simulator sanity check: expected positive eta_cw gain over unpartitioned baseline (base={}, cw={}, gain={}%)",
        run1.baseline.eta_cw,
        run1.coreweir.eta_cw,
        run1.eta_cw_gain_pct
    );
    assert!(
        run1.sla_gain_pct_pts > 0.0
            && run1.coreweir.mean_sla_compliance > run1.baseline.mean_sla_compliance,
        "simulator sanity check: expected positive SLA gain (base={}, cw={}, gain={} pp)",
        run1.baseline.mean_sla_compliance,
        run1.coreweir.mean_sla_compliance,
        run1.sla_gain_pct_pts
    );
    assert!(
        run1.effective_time_loss_reduction >= 0.0,
        "simulator sanity check: expected non-negative time-loss reduction, got {}",
        run1.effective_time_loss_reduction
    );
    assert!(run1.eta_cw_vs_static_split_pct.is_finite());

    // Bit-exact determinism across independent runs with identical seed.
    assert_eq!(
        run1, run2,
        "run_hierarchy_benchmark must be strictly deterministic"
    );
    let json1 = serde_json::to_string(&run1).expect("serialize run1");
    let json2 = serde_json::to_string(&run2).expect("serialize run2");
    assert_eq!(
        json1, json2,
        "serialized HierarchyReport JSON must match identically"
    );
}

#[cfg(feature = "full")]
#[test]
fn live_l1_node_supervisor_with_rtx5080_telemetry() {
    use std::time::Instant;

    use coreweir::backend::{CudaGreenContextBackend, SimWorkloadKind};
    use coreweir::error::CoreWeirError;
    use coreweir::roofline::RooflineConfig;
    use coreweir::silicon::{CudaBuffer, CudaEvent, SiliconController};
    use coreweir::telemetry::NvmlTelemetryProvider;
    use coreweir_cluster::hierarchy::{
        ClusterCoordinator, ClusterTelemetrySummary, LiveGpuWindow, NodeSupervisor, SitePolicy,
    };
    use coreweir_cluster::impact::SiteAssumptions;
    use coreweir_cluster::soh::fit_default_risk_model;

    let ctrl = SiliconController::new(0).expect("init RTX 5080 device 0");
    let backend =
        CudaGreenContextBackend::new(&ctrl, &[8, 16, 24]).expect("init CudaGreenContextBackend");
    let telemetry = NvmlTelemetryProvider::discover().expect("discover NVML telemetry");
    let risk_model = fit_default_risk_model().expect("fit_default_risk_model");

    let u_blocks = 16_i32;
    let u_n = u_blocks * 256 * 4;
    let mut d_in = CudaBuffer::alloc_f32(u_n as usize).unwrap();
    let mut d_out = CudaBuffer::alloc_f32(u_blocks as usize).unwrap();
    let (lats, dur_s) = {
        let u_stream = backend.pool().urgent_stream_ref(0).unwrap();
        d_in.fill_f32(u_stream, u_n, 4242).unwrap();
        for _ in 0..4 {
            ctrl.launch_urgent_reduce(u_stream, &d_in, &mut d_out, u_n, 128, u_blocks)
                .unwrap();
        }
        ctrl.stream_synchronize(u_stream).unwrap();

        let ev_start = CudaEvent::new(true).unwrap();
        let ev_end = CudaEvent::new(true).unwrap();
        let t0 = Instant::now();
        let mut lats = Vec::with_capacity(20);
        for _ in 0..20 {
            ev_start.record(u_stream).unwrap();
            ctrl.launch_urgent_reduce(u_stream, &d_in, &mut d_out, u_n, 128, u_blocks)
                .unwrap();
            ev_end.record(u_stream).unwrap();
            ev_end.synchronize().unwrap();
            lats.push(f64::from(ev_start.elapsed_ms(&ev_end).unwrap()));
        }
        (lats, t0.elapsed().as_secs_f64().max(0.01))
    };

    let mut supervisor = NodeSupervisor::new(
        0,
        0,
        vec![Box::new(backend)],
        25.0,
        RooflineConfig::default(),
    )
    .expect("create NodeSupervisor");

    let win = LiveGpuWindow {
        latencies_ms: lats.clone(),
        urgent_ops_completed: lats.len() as u64,
        bg_progress: 12.0,
        energy_j: None,
        duration_s: dur_s,
    };
    let rep1 = supervisor
        .step_live(&telemetry, &[win.clone()], &risk_model)
        .expect("step_live 1");

    assert!(
        !rep1.is_simulated,
        "live NVML step_live must report is_simulated == false"
    );
    assert_eq!(rep1.summary.node_id, 0);
    assert_eq!(rep1.summary.gpu_ids, vec![0]);
    assert_eq!(rep1.summary.snapshots.len(), 1);
    assert_eq!(rep1.l0_decisions.len(), 1);
    assert!((0.0..=100.0).contains(&rep1.summary.soh_scores[0]));
    assert!((0.0..=1.0).contains(&rep1.summary.sla_compliance[0]));
    let weight_sum: f64 = rep1.summary.dispatch_weights.iter().sum();
    assert!((weight_sum - 1.0).abs() < 1e-12, "weight_sum={weight_sum}");
    assert!(rep1.summary.energy_j > 0.0);
    assert!(rep1.summary.node_eta_cw > 0.0);

    // Real hardware backends must reject step_simulated so sim physics never drives live silicon.
    assert!(matches!(
        supervisor.step_simulated(SimWorkloadKind::ComputeBound, 0.25, &risk_model, 7),
        Err(CoreWeirError::Hierarchy(_))
    ));

    // Couple L3 -> L2 -> L1 downward verified ClusterDirective built from live NVML snapshot.
    let assumptions = SiteAssumptions::default();
    let site_policy = SitePolicy::new(assumptions);
    let cluster_summary = ClusterTelemetrySummary {
        total_useful_ops: rep1.summary.useful_ops,
        total_energy_j: rep1.summary.energy_j,
        cluster_eta_cw: rep1.summary.node_eta_cw,
        mean_sla_compliance: rep1.summary.sla_compliance[0],
        active_gpus: 1,
        degraded_gpus: rep1.summary.degraded_gpus,
        mean_soh: rep1.summary.soh_scores[0],
        twin_rejections: 0,
        unsafe_plans_executed: 0,
    };
    let site_budget = site_policy.compute_budget(&cluster_summary, false);
    let mut coordinator =
        ClusterCoordinator::new(risk_model.clone(), 4.5, 150.0, 0.35).expect("coordinator");
    let fleet = coordinator
        .build_live_fleet(&[(0, rep1.summary.snapshots[0].clone(), 0.05)])
        .expect("build_live_fleet");
    let directive = coordinator
        .compute_directive(&fleet, &site_budget, assumptions.gpus, false, 1)
        .expect("compute_directive");
    assert!(directive.verified_by_twin);

    // Reject any unverified directive before applying the Safety-Twin-approved one.
    let mut tampered = directive.clone();
    tampered.verified_by_twin = false;
    assert!(matches!(
        supervisor.apply_directive(&tampered),
        Err(CoreWeirError::SafetyTwin(_))
    ));

    supervisor
        .apply_directive(&directive)
        .expect("apply verified ClusterDirective");
    let rep2 = supervisor
        .step_live(&telemetry, &[win], &risk_model)
        .expect("step_live 2 after directive");
    assert!(
        (rep2.l0_decisions[0].sla_ms - directive.per_gpu_sla_ms).abs() < 1e-12,
        "L0 SLA {} did not reflect directive SLA {}",
        rep2.l0_decisions[0].sla_ms,
        directive.per_gpu_sla_ms
    );
}
