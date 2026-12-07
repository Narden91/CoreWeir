//! Integration tests for `coreweir-cluster`:
//! - Pure-Rust `SitePolicy` (`L3`), `ClusterCoordinator` (`L2`), and `SafetyTwin` invariants
//! - Live `L1` `NodeSupervisor::step_live` and `run_live_hierarchy_benchmark` hardware execution

use coreweir::backend::{DeviceCapabilities, GpuVendor, PartitionCapability};
use coreweir::nvml::GpuSnapshot;
use coreweir::os_telemetry::OsHostSnapshot;
use coreweir_cluster::hierarchy::{
    ClusterCoordinator, ClusterTelemetrySummary, LiveHierarchyConfig, MeasuredGpuObservation,
    SitePolicy,
};
use coreweir_cluster::impact::SiteAssumptions;
use coreweir_cluster::routing::Graph;
use coreweir_cluster::soh::RiskModel;

#[test]
fn hierarchy_l2_l3_pure_math_and_safety_twin_invariants() {
    let mut bad_cfg = LiveHierarchyConfig {
        workers: 0,
        ..LiveHierarchyConfig::default()
    };
    assert!(bad_cfg.validate().is_err());
    bad_cfg.workers = 2;
    bad_cfg.window_s = 0.0;
    assert!(bad_cfg.validate().is_err());

    let assumptions = SiteAssumptions::from_measured_node(Some(55.0), 1.2, 1024);
    let site_policy = SitePolicy::new(assumptions);
    let budget = site_policy.compute_budget(&ClusterTelemetrySummary::default(), false);
    assert!(budget.site_power_budget_w <= budget.nominal_site_power_w);

    let mut g = Graph::new();
    let s = g.add_node("Host-Pod");
    let t = g.add_node("Fabric-Sink");
    g.add_edge_by_name("Host-Pod", "NIC-0", 100.0, 0.5).unwrap();
    g.add_edge_by_name("NIC-0", "Fabric-Sink", 100.0, 0.5).unwrap();

    let caps = DeviceCapabilities {
        device_index: 0,
        name: "Fixture RTX".to_string(),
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
        cpu_util_pct: 12.0,
        logical_cpus: 16,
        ram_total_bytes: 32 * 1024 * 1024 * 1024,
        ram_avail_bytes: 20 * 1024 * 1024 * 1024,
        ram_used_pct: 37.5,
        proc_rss_bytes: 32 * 1024 * 1024,
        proc_cpu_pct: 1.0,
        nics: Vec::new(),
    };
    let snap = GpuSnapshot {
        temp_c: Some(58),
        temp_slowdown_c: Some(87),
        power_w: Some(46.0),
        power_limit_w: Some(55.0),
        gpu_util_pct: Some(75),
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
                p95_ms: 0.20,
                target_sla_ms: 0.50,
            }],
            &os,
        )
        .unwrap();
    let dir = coord
        .compute_directive(&g, s, t, 40.0, &fleet, &budget, 1)
        .unwrap();
    assert!(dir.verified_by_twin);
    assert_eq!(dir.selected_plan_id, "coreweir");

    // Offline mode selects WCMP fallback cleanly.
    let offline_budget = site_policy.compute_budget(&ClusterTelemetrySummary::default(), true);
    let off_dir = coord
        .compute_directive(&g, s, t, 40.0, &fleet, &offline_budget, 1)
        .unwrap();
    assert!(off_dir.verified_by_twin);
    assert!(off_dir.offline_fallback);
    assert_eq!(off_dir.selected_plan_id, "offline");
}

#[cfg(any(feature = "cuda", feature = "driver"))]
#[test]
fn live_node_supervisor_and_hierarchy_benchmark_on_gpu() {
    use std::time::Instant;

    use coreweir::backend::CudaGreenContextBackend;
    use coreweir::error::CoreWeirError;
    use coreweir::os_telemetry::{probe_loopback_fabric, OsTelemetryProvider};
    use coreweir::roofline::RooflineConfig;
    use coreweir::silicon::{device_count, CudaBuffer, CudaEvent, SiliconController};
    use coreweir::telemetry::discover_telemetry;
    use coreweir_cluster::hierarchy::{
        run_live_hierarchy_benchmark, LiveGpuWindow, NodeSupervisor,
    };

    let dev_res = device_count();
    let telem_res = discover_telemetry();
    match (dev_res, telem_res) {
        (Ok(n), Ok(telemetry)) if n >= 1 && telemetry.device_count() >= 1 => {
            let ctrl = SiliconController::new(0).expect("init GPU device 0");
            let backend = CudaGreenContextBackend::new_with_telemetry(
                &ctrl,
                &[8, 16, 24],
                Some(telemetry.as_ref()),
            )
            .expect("init CudaGreenContextBackend");
            let os_prov = OsTelemetryProvider::new().expect("OsTelemetryProvider");
            let os_host = os_prov.snapshot().expect("os snapshot");
            let lo = probe_loopback_fabric(64 * 1024, 10).expect("loopback probe");
            assert!(lo.throughput_gbps > 0.0);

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

            let mut supervisor =
                NodeSupervisor::new(0, 0, vec![Box::new(backend)], 25.0, RooflineConfig::default())
                    .expect("create NodeSupervisor");
            let risk_model = RiskModel::calibrated_prior();

            let win = LiveGpuWindow {
                latencies_ms: lats.clone(),
                urgent_ops_completed: lats.len() as u64,
                bg_progress: 12.0,
                energy_j: None,
                duration_s: dur_s,
            };
            let rep1 = supervisor
                .step_live(&*telemetry, &os_host, &[win], &risk_model)
                .expect("step_live 1");
            assert_eq!(rep1.summary.node_id, 0);
            assert_eq!(rep1.summary.gpu_ids, vec![0]);
            assert!((0.0..=100.0).contains(&rep1.summary.soh_scores[0]));
            assert!(rep1.summary.energy_j > 0.0);
            assert!(rep1.summary.node_eta_cw > 0.0);

            // Tampered directive must be rejected by Safety-Twin guard.
            let assumptions = SiteAssumptions::from_measured_node(
                rep1.summary.snapshots[0].power_w,
                1.2,
                1024,
            );
            let site_policy = SitePolicy::new(assumptions);
            let budget = site_policy.compute_budget(&ClusterTelemetrySummary::default(), false);
            let caps0 = telemetry.device_capabilities(0).unwrap();
            let mut coord = ClusterCoordinator::new(
                risk_model.clone(),
                4.5,
                rep1.summary.snapshots[0]
                    .power_limit_w
                    .unwrap_or(55.0),
                caps0.power_bounds_w,
                0.35,
            )
            .unwrap();
            let fleet = coord
                .build_live_fleet(
                    &[MeasuredGpuObservation {
                        capabilities: &caps0,
                        snapshot: &rep1.summary.snapshots[0],
                        p95_ms: 0.2,
                        target_sla_ms: 4.5,
                    }],
                    &os_host,
                )
                .unwrap();
            let g = Graph::from_measured_host_fabric(&os_host.nics, &lo, 1.0).unwrap();
            let (gs, gd) = g.default_endpoints().unwrap();
            let safe_demand = (g.total_egress_capacity_gbps(gs) * 0.40).max(0.1);
            let mut dir = coord
                .compute_directive(&g, gs, gd, safe_demand, &fleet, &budget, 1)
                .unwrap();
            dir.verified_by_twin = false;
            assert!(matches!(
                supervisor.apply_directive(&dir),
                Err(CoreWeirError::SafetyTwin(_))
            ));

            // Run live 4-tier benchmark end-to-end across 2 Green Context workers on GPU 0.
            let cfg = LiveHierarchyConfig {
                workers: 2,
                rounds: 1,
                window_s: 0.4,
                device_index: 0,
            };
            let report =
                run_live_hierarchy_benchmark(&cfg).expect("run_live_hierarchy_benchmark");
            assert_eq!(report.coreweir.unsafe_plans_executed, 0);
            assert_eq!(report.ablation_health_only.unsafe_plans_executed, 0);
            assert!(report.coreweir.eta_cw > 0.0);
            assert!(report.baseline.eta_cw > 0.0);
            assert!(report.loopback_fabric.throughput_gbps > 0.0);
        }
        (dev, tel) => {
            if cfg!(feature = "live-gpu-tests") {
                panic!(
                    "live-gpu-tests enabled, expected live CUDA GPU + telemetry (device_count={dev:?}, telemetry={:?})",
                    tel.err()
                );
            } else {
                eprintln!(
                    "Notice: skipping live GPU hierarchy integration test on GPU-less host (device_count={dev:?})"
                );
            }
        }
    }
}
