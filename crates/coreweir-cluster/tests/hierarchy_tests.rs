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

#[test]
fn coreweir_cluster_public_api_compatibility() {
    use coreweir::error::CoreWeirError;
    use coreweir::monitor::ClusterMonitorHandler;
    use coreweir_cluster::federation::{
        normalize_peer_addr, poll_and_build_federated_cluster, poll_peer_node, push_policy_to_peer,
        serve_node_agent, spawn_node_agent, NodeAgentConfig, NodePolicyDirective,
    };
    use coreweir_cluster::hierarchy::{
        run_live_hierarchy_benchmark, ClusterCoordinator, LiveHierarchyConfig, LiveHierarchyReport,
        NodeSupervisor, SitePolicy,
    };
    use coreweir_cluster::impact::{eda_payload, site_impact, SiteAssumptions, SiteImpact};
    use coreweir_cluster::monitor_service::{
        evaluate_live_plan, handle_hierarchy_request, handle_plan_request, EvaluatedPlan,
        HierarchyRequest, LiveClusterMonitor, MonitorPlanResponse, PlanRequest, PlanReport,
    };
    use coreweir_cluster::placement::{evaluate_placement, place_first_fit, place_min_waste};
    use coreweir_cluster::routing::{route_plans_for_graph, Graph, RoutePlans};
    use coreweir_cluster::soh::{GpuRecord, RiskModel};
    use coreweir_cluster::twin::{run_controller, verify_plan, ControllerRun};

    let monitor = LiveClusterMonitor::new(4);
    assert_eq!(monitor.default_device_index, 4);
    let _handler: &dyn ClusterMonitorHandler = &monitor;

    let _cfg = LiveHierarchyConfig::default();
    let _plan_req: PlanRequest =
        serde_json::from_str(r#"{"burst":true,"offline":false,"job_gpus":32}"#).unwrap();
    let _hier_req: HierarchyRequest =
        serde_json::from_str(r#"{"workers":2,"rounds":1,"window_s":0.4,"device_index":1}"#)
            .unwrap();
    assert_eq!(_hier_req.device_index, Some(1));

    let _ = (
        normalize_peer_addr as fn(&str) -> coreweir::error::Result<String>,
        poll_peer_node as fn(&str, std::time::Duration) -> coreweir::error::Result<_>,
        poll_and_build_federated_cluster
            as fn(&[String], &RiskModel, bool, std::time::Duration) -> coreweir::error::Result<_>,
        push_policy_to_peer
            as fn(&str, &NodePolicyDirective, std::time::Duration) -> coreweir::error::Result<_>,
        serve_node_agent as fn(&NodeAgentConfig) -> coreweir::error::Result<()>,
        spawn_node_agent as fn(&NodeAgentConfig) -> coreweir::error::Result<_>,
        run_live_hierarchy_benchmark as fn(&LiveHierarchyConfig) -> coreweir::error::Result<LiveHierarchyReport>,
        evaluate_live_plan
            as fn(
                bool,
                bool,
                Option<usize>,
                Option<&str>,
                Option<&std::path::Path>,
                &[String],
            ) -> coreweir::error::Result<EvaluatedPlan>,
        handle_plan_request as fn(&[u8]) -> coreweir::error::Result<MonitorPlanResponse>,
        handle_hierarchy_request as fn(&[u8], i32) -> coreweir::error::Result<LiveHierarchyReport>,
        std::any::type_name::<CoreWeirError>(),
        std::any::type_name::<ClusterCoordinator>(),
        std::any::type_name::<NodeSupervisor>(),
        std::any::type_name::<SitePolicy>(),
        std::any::type_name::<SiteAssumptions>(),
        std::any::type_name::<SiteImpact>(),
        std::any::type_name::<PlanReport>(),
        std::any::type_name::<GpuRecord>(),
        std::any::type_name::<RoutePlans>(),
        std::any::type_name::<ControllerRun>(),
        std::any::type_name::<NodeAgentConfig>(),
        site_impact as fn(&ControllerRun, &RoutePlans, &SiteAssumptions) -> coreweir::error::Result<SiteImpact>,
        eda_payload as fn(&ControllerRun, &Graph, &[GpuRecord]) -> coreweir::error::Result<_>,
        place_first_fit as fn(&[GpuRecord], usize) -> coreweir::error::Result<Vec<usize>>,
        place_min_waste as fn(&[GpuRecord], usize, f64, f64) -> coreweir::error::Result<Vec<usize>>,
    );
    let _eval_fn: fn(
        &[GpuRecord],
        &[usize],
        String,
        String,
        f64,
        f64,
        f64,
    ) -> coreweir::error::Result<_> = evaluate_placement;
    let _verify_fn: fn(String, String, _, _, bool, bool, f64, f64) -> coreweir::error::Result<_> =
        verify_plan;
    let _ = (
        route_plans_for_graph as fn(&Graph, usize, usize, f64) -> coreweir::error::Result<RoutePlans>,
        run_controller as fn(&Graph, usize, usize, f64, &[GpuRecord], bool, bool, usize, f64, f64, f64) -> coreweir::error::Result<ControllerRun>,
    );
}

#[test]
fn monitor_service_device_index_propagation_and_plan_modes() {
    use coreweir::error::CoreWeirError;
    use coreweir::monitor::ClusterMonitorHandler;
    use coreweir_cluster::monitor_service::{
        handle_hierarchy_request, handle_plan_request, LiveClusterMonitor,
    };

    // Negative device_index or negative default_device_index is rejected cleanly.
    let err_explicit = handle_hierarchy_request(
        br#"{"workers":2,"rounds":1,"window_s":0.3,"device_index":-1}"#,
        0,
    )
    .expect_err("explicit negative device_index must be rejected");
    assert!(matches!(err_explicit, CoreWeirError::Hierarchy(_)));

    let monitor_neg = LiveClusterMonitor::new(-3);
    let err_default = monitor_neg
        .handle_hierarchy(br#"{"workers":2,"rounds":1,"window_s":0.3}"#)
        .expect_err("negative default_device_index must propagate and fail");
    assert!(matches!(err_default, CoreWeirError::Hierarchy(_)));

    // Non-zero default_device_index propagates into LiveHierarchyConfig instead of hardcoding 0.
    let monitor_high = LiveClusterMonitor::new(99);
    let err_high = monitor_high
        .handle_hierarchy(br#"{"workers":2,"rounds":1,"window_s":0.3}"#)
        .expect_err("out-of-range default_device_index 99 must fail rather than falling back to 0");
    let msg = err_high.to_string();
    assert!(
        msg.contains("99") || msg.contains("requires") || msg.contains("CUDA") || msg.contains("device"),
        "unexpected error for device_index=99: {msg}"
    );

    #[cfg(any(target_os = "windows", target_os = "linux"))]
    {
        let normal = handle_plan_request(br#"{"burst":false,"offline":false,"job_gpus":64}"#)
            .expect("normal plan");
        assert!(!normal.burst);
        assert!(!normal.offline);
        assert!(normal.selected.passed);

        let burst = handle_plan_request(br#"{"burst":true,"offline":false,"job_gpus":64}"#)
            .expect("burst plan");
        assert!(burst.burst);
        assert!(!burst.offline);
        assert!(burst.selected.passed);

        let offline = handle_plan_request(br#"{"burst":true,"offline":true,"job_gpus":64}"#)
            .expect("offline plan");
        assert!(offline.burst);
        assert!(offline.offline);
        assert_eq!(offline.selected.plan_id, "offline");
        assert!(offline.selected.passed);
    }
}

#[cfg(feature = "cli")]
#[test]
fn coreweir_cluster_cli_help_compatibility() {
    use std::process::Command;

    let bin = env!("CARGO_BIN_EXE_coreweir-cluster");
    let root = Command::new(bin).arg("--help").output().expect("run --help");
    assert!(root.status.success());
    let root_out = String::from_utf8_lossy(&root.stdout);
    for sub in ["plan", "agent", "hierarchy", "monitor"] {
        assert!(root_out.contains(sub), "missing subcommand {sub} in --help");
    }

    let cases: [(&str, &[&str]); 4] = [
        (
            "plan",
            &[
                "--burst",
                "--offline",
                "--job-gpus",
                "--topology",
                "--labeled-soh",
                "--peers",
                "--push-policy",
                "--json",
            ],
        ),
        ("agent", &["--bind", "--node-id"]),
        (
            "hierarchy",
            &["--workers", "--rounds", "--window-s", "--device-index", "--json"],
        ),
        (
            "monitor",
            &["--bind", "--interval-ms", "--device-index", "--bench-json"],
        ),
    ];
    for (sub, expected_flags) in cases {
        let out = Command::new(bin)
            .args([sub, "--help"])
            .output()
            .expect("run subcommand --help");
        assert!(out.status.success(), "{sub} --help failed");
        let text = String::from_utf8_lossy(&out.stdout);
        for flag in expected_flags {
            assert!(text.contains(flag), "{sub} --help missing flag {flag}");
        }
    }
}

#[cfg(all(feature = "cli", feature = "driver", feature = "nvml"))]
mod live_cluster_http {
    use std::fs;
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::TcpStream;
    use std::path::PathBuf;
    use std::process::{Child, Command, Stdio};
    use std::time::{Duration, Instant};

    use coreweir::silicon::device_count;
    use coreweir::telemetry::discover_telemetry;

    struct ClusterMonitorGuard {
        child: Child,
        addr: String,
    }

    impl ClusterMonitorGuard {
        fn spawn(bench_json: &std::path::Path) -> Self {
            let bin = env!("CARGO_BIN_EXE_coreweir-cluster");
            let mut child = Command::new(bin)
                .args([
                    "monitor",
                    "--bind",
                    "127.0.0.1:0",
                    "--interval-ms",
                    "250",
                    "--device-index",
                    "0",
                    "--bench-json",
                ])
                .arg(bench_json)
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .expect("spawn coreweir-cluster monitor");

            let stdout = child.stdout.take().expect("piped stdout");
            let mut reader = BufReader::new(stdout);
            let mut addr = None;
            let deadline = Instant::now() + Duration::from_secs(10);
            while Instant::now() < deadline {
                let mut line = String::new();
                let n = reader.read_line(&mut line).expect("read stdout line");
                if n == 0 {
                    break;
                }
                if let Some(pos) = line.find("listening on http://") {
                    let rest = &line[pos + "listening on http://".len()..];
                    if let Some(tok) = rest.split_whitespace().next() {
                        addr = Some(tok.to_string());
                        break;
                    }
                }
            }
            let addr = match addr {
                Some(a) => a,
                None => {
                    let _ = child.kill();
                    let out = child.wait_with_output().ok();
                    panic!(
                        "coreweir-cluster monitor did not bind; stderr={:?}",
                        out.map(|o| String::from_utf8_lossy(&o.stderr).into_owned())
                    );
                }
            };
            std::thread::spawn(move || {
                let mut sink = String::new();
                let _ = reader.read_to_string(&mut sink);
            });
            Self { child, addr }
        }
    }

    impl Drop for ClusterMonitorGuard {
        fn drop(&mut self) {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }

    struct TempFileGuard(PathBuf);
    impl Drop for TempFileGuard {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.0);
        }
    }

    fn http_request(
        addr: &str,
        method: &str,
        path: &str,
        body: Option<&[u8]>,
        override_content_length: Option<usize>,
    ) -> (u16, String, Vec<u8>) {
        let mut stream = TcpStream::connect(addr).expect("connect cluster monitor");
        stream
            .set_read_timeout(Some(Duration::from_secs(30)))
            .expect("set read timeout");

        let mut req = format!("{method} {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n");
        if let Some(cl) = override_content_length {
            req.push_str(&format!("Content-Length: {cl}\r\n"));
        } else if let Some(b) = body {
            req.push_str(&format!(
                "Content-Type: application/json\r\nContent-Length: {}\r\n",
                b.len()
            ));
        }
        req.push_str("\r\n");
        stream.write_all(req.as_bytes()).expect("write request");
        if let Some(b) = body {
            stream.write_all(b).expect("write body");
        }
        stream.flush().expect("flush");

        let mut raw = Vec::new();
        let _ = stream.read_to_end(&mut raw);
        let split = raw
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .expect("HTTP header terminator");
        let head = String::from_utf8_lossy(&raw[..split]).into_owned();
        let body_bytes = raw[split + 4..].to_vec();
        let status_line = head.lines().next().unwrap_or("");
        let code: u16 = status_line
            .split_whitespace()
            .nth(1)
            .and_then(|s| s.parse().ok())
            .expect("HTTP status code");
        (code, head, body_bytes)
    }

    #[test]
    fn live_cluster_monitor_http_plan_and_hierarchy_endpoints() {
        match (device_count(), discover_telemetry()) {
            (Ok(n), Ok(t)) if n >= 1 && t.device_count() >= 1 => {}
            (d, t) => {
                if cfg!(feature = "live-gpu-tests") {
                    panic!(
                        "live-gpu-tests enabled, expected live CUDA + telemetry (dev={d:?}, tel={:?})",
                        t.err()
                    );
                }
                eprintln!("[skip] live GPU/telemetry unavailable for cluster HTTP monitor test");
                return;
            }
        }

        let bench_path = std::env::temp_dir().join(format!(
            "coreweir_cluster_bench_{}.json",
            std::process::id()
        ));
        fs::write(&bench_path, r#"{"rounds":1,"window_s":0.5,"solos":{},"summary":{}}"#)
            .expect("write temp bench JSON");
        let _cleanup = TempFileGuard(bench_path.clone());
        let guard = ClusterMonitorGuard::spawn(&bench_path);

        let (code, _, snap_body) = http_request(&guard.addr, "GET", "/api/snapshot", None, None);
        assert_eq!(code, 200);
        let snap: serde_json::Value = serde_json::from_slice(&snap_body).expect("snapshot JSON");
        assert_eq!(snap["cluster_enabled"], true);
        assert_eq!(snap["monitored_device_index"], 0);
        assert_eq!(snap["has_bench_json"], true);

        let (code, _, _) = http_request(&guard.addr, "GET", "/api/bench", None, None);
        assert_eq!(code, 200);

        for (payload, expected_burst, expected_offline) in [
            (br#"{"burst":false,"offline":false,"job_gpus":64}"#.as_slice(), false, false),
            (br#"{"burst":true,"offline":false,"job_gpus":64}"#.as_slice(), true, false),
            (br#"{"burst":true,"offline":true,"job_gpus":64}"#.as_slice(), true, true),
        ] {
            let (code, _, body) = http_request(&guard.addr, "POST", "/api/plan", Some(payload), None);
            assert_eq!(code, 200);
            let plan: serde_json::Value = serde_json::from_slice(&body).expect("plan JSON");
            assert_eq!(plan["burst"], expected_burst);
            assert_eq!(plan["offline"], expected_offline);
            assert_eq!(plan["selected"]["passed"], true);
            if expected_offline {
                assert_eq!(plan["selected"]["plan_id"], "offline");
            }
            assert!(!plan["edge_loads"].as_array().unwrap().is_empty());
        }

        let (code, _, _) = http_request(&guard.addr, "POST", "/api/plan", None, Some(65 * 1024));
        assert_eq!(code, 413);

        // Negative device_index -> 400 Bad Request.
        let (code, _, _) = http_request(
            &guard.addr,
            "POST",
            "/api/hierarchy",
            Some(br#"{"workers":2,"rounds":1,"window_s":0.3,"device_index":-1}"#),
            None,
        );
        assert_eq!(code, 400);

        // Oversized body -> 413 Payload Too Large.
        let (code, _, _) =
            http_request(&guard.addr, "POST", "/api/hierarchy", None, Some(65 * 1024));
        assert_eq!(code, 413);

        // Valid hierarchy run omitting device_index inherits --device-index 0.
        let (code, _, hier_body) = http_request(
            &guard.addr,
            "POST",
            "/api/hierarchy",
            Some(br#"{"workers":2,"rounds":1,"window_s":0.3}"#),
            None,
        );
        assert_eq!(code, 200);
        let hier: serde_json::Value = serde_json::from_slice(&hier_body).expect("hierarchy JSON");
        assert_eq!(hier["coreweir"]["unsafe_plans_executed"], 0);
        assert!(hier["coreweir"]["eta_cw"].as_f64().is_some_and(|v| v > 0.0));
    }
}
