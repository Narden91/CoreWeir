//! Black-box acceptance & compatibility tests for `coreweir` public APIs,
//! CLI subcommands, and the HTTP/SSE monitor endpoints (`tests/monitor_api_tests.rs`).

use std::path::PathBuf;

use coreweir::backend::{
    DeviceCapabilities, GpuPartitionBackend, GpuVendor, PartitionCapability, PartitionProfile,
};
use coreweir::controller::{AdaptiveConfig, CanaryProfile, ControlDecision, StreamPair};
use coreweir::error::{CoreWeirError, Result};
use coreweir::monitor::{
    serve_monitor, serve_monitor_with_cluster, ClusterMonitorHandler, MonitorConfig,
    PowerCapRequest, SliceRequest, SmidFrame,
};
use coreweir::nvml::{
    compute_energy_window, compute_energy_window_with_source, decode_throttle_reasons,
    normalize_pci_bus_id, EnergyWindow, GpuSnapshot, THERMAL_THROTTLE_MASK,
};
use coreweir::os_telemetry::{
    probe_loopback_fabric, LoopbackProbeMetrics, NicSnapshot, OsHostSnapshot, OsTelemetryProvider,
};
use coreweir::roofline::{
    CbfAction, CbfAdmissionGate, RooflineConfig, RooflineDecision, RooflineEtaController,
    RooflineObservation, WorkloadRegime,
};
use coreweir::silicon::{
    evaluate_nway_split_safety, evaluate_split_safety, evaluate_split_safety_default,
    CudaDeviceMeta, CudaPod, DeviceSmInfo, SafetyVerdict,
};
use coreweir::telemetry::{discover_telemetry, AmdSysfsTelemetryProvider, TelemetryProvider};
use coreweir::xray::{
    format_xray_report, render_xray_svg, XrayConditionMetrics, XrayConfig, XrayDeviceSummary,
    XrayRegimeResult, XrayReport, XraySmidProbe,
};

#[test]
fn coreweir_public_api_compatibility() {
    // Pure-Rust core types & functions compile identically across all feature combinations.
    fn _check_error(_: CoreWeirError) -> Result<()> {
        Ok(())
    }
    fn _check_pod<T: CudaPod>() {}
    _check_pod::<f32>();
    _check_pod::<i32>();

    let _cfg = MonitorConfig::default();
    assert_eq!(_cfg.bind_addr, "127.0.0.1:7878");
    assert_eq!(_cfg.interval_ms, 1000);
    assert_eq!(_cfg.device_index, 0);

    let _adaptive_cfg = AdaptiveConfig::default();
    let _roofline_cfg = RooflineConfig::default();
    let _xray_cfg = XrayConfig::default();

    let _slice: SliceRequest = serde_json::from_str(r#"{"enabled":true,"urgent_sms":16}"#).unwrap();
    assert!(_slice.enabled);
    assert_eq!(_slice.urgent_sms, Some(16));

    let _cap: PowerCapRequest = serde_json::from_str(r#"{"device_index":0,"watts":65.0}"#).unwrap();
    assert_eq!(_cap.device_index, Some(0));
    assert!((_cap.watts - 65.0).abs() < 1e-9);

    let _fn_ptrs: (
        fn(&MonitorConfig) -> Result<()>,
        fn(&MonitorConfig, Option<std::sync::Arc<dyn ClusterMonitorHandler>>) -> Result<()>,
        fn(&str) -> Option<String>,
        fn(&GpuSnapshot) -> Vec<String>,
        fn(u64) -> Vec<String>,
        fn(&[GpuSnapshot], f64, Option<u64>) -> EnergyWindow,
        fn(&[GpuSnapshot], f64, Option<u64>, &str) -> Result<EnergyWindow>,
        fn(usize, usize) -> Result<LoopbackProbeMetrics>,
        fn(&DeviceSmInfo, i32, Option<&GpuSnapshot>, bool, f64, bool) -> SafetyVerdict,
        fn(&DeviceSmInfo, i32, Option<&GpuSnapshot>) -> SafetyVerdict,
        fn(&DeviceSmInfo, &[i32], Option<&GpuSnapshot>, bool, f64, bool) -> SafetyVerdict,
        fn() -> Result<std::sync::Arc<dyn TelemetryProvider>>,
        fn(&XrayReport) -> String,
        fn(&XrayReport) -> String,
    ) = (
        serve_monitor,
        serve_monitor_with_cluster,
        normalize_pci_bus_id,
        |s| decode_throttle_reasons(s.throttle_mask.unwrap_or(0)),
        decode_throttle_reasons,
        compute_energy_window,
        compute_energy_window_with_source,
        probe_loopback_fabric,
        evaluate_split_safety,
        evaluate_split_safety_default,
        evaluate_nway_split_safety,
        discover_telemetry,
        render_xray_svg,
        format_xray_report,
    );
    let _ = THERMAL_THROTTLE_MASK;
    let _ = (
        std::any::type_name::<DeviceCapabilities>(),
        std::any::type_name::<GpuVendor>(),
        std::any::type_name::<PartitionCapability>(),
        std::any::type_name::<PartitionProfile>(),
        std::any::type_name::<dyn GpuPartitionBackend>(),
        std::any::type_name::<StreamPair>(),
        std::any::type_name::<CanaryProfile>(),
        std::any::type_name::<ControlDecision>(),
        std::any::type_name::<SmidFrame>(),
        std::any::type_name::<NicSnapshot>(),
        std::any::type_name::<OsHostSnapshot>(),
        std::any::type_name::<OsTelemetryProvider>(),
        std::any::type_name::<CbfAction>(),
        std::any::type_name::<CbfAdmissionGate>(),
        std::any::type_name::<RooflineDecision>(),
        std::any::type_name::<RooflineEtaController>(),
        std::any::type_name::<RooflineObservation<'_>>(),
        std::any::type_name::<WorkloadRegime>(),
        std::any::type_name::<AmdSysfsTelemetryProvider>(),
        std::any::type_name::<CudaDeviceMeta>(),
        std::any::type_name::<XrayConditionMetrics>(),
        std::any::type_name::<XrayDeviceSummary>(),
        std::any::type_name::<XrayRegimeResult>(),
        std::any::type_name::<XraySmidProbe>(),
    );

    #[cfg(feature = "driver")]
    {
        use coreweir::backend::{CudaGreenContextBackend, CudaStreamPriorityBackend};
        use coreweir::controller::{
            AdaptiveSiliconController, CanaryPool, GreenContextPool, GreenGraphPool,
        };
        use coreweir::cuda_driver::{
            CudaDriver, DriverContext, DriverGreenNwaySplit, DriverGreenSplit, DriverStream,
        };
        use coreweir::silicon::{
            device_count, CublasGemm, CudaBuffer, CudaEvent, CudaStream, SiliconController,
            StreamRef,
        };
        let _ = (
            device_count as fn() -> Result<i32>,
            std::any::type_name::<CudaDriver>(),
            std::any::type_name::<DriverContext>(),
            std::any::type_name::<DriverGreenSplit>(),
            std::any::type_name::<DriverGreenNwaySplit>(),
            std::any::type_name::<DriverStream>(),
            std::any::type_name::<SiliconController>(),
            std::any::type_name::<CudaBuffer>(),
            std::any::type_name::<CudaEvent>(),
            std::any::type_name::<CudaStream>(),
            std::any::type_name::<StreamRef<'_>>(),
            std::any::type_name::<CublasGemm>(),
            std::any::type_name::<CudaGreenContextBackend>(),
            std::any::type_name::<CudaStreamPriorityBackend>(),
            std::any::type_name::<GreenContextPool>(),
            std::any::type_name::<GreenGraphPool>(),
            std::any::type_name::<CanaryPool>(),
            std::any::type_name::<AdaptiveSiliconController>(),
        );
    }

    #[cfg(feature = "nvml")]
    {
        use coreweir::nvml::{NvmlMonitor, PowerSampler};
        use coreweir::telemetry::NvmlTelemetryProvider;
        let _ = (
            std::any::type_name::<NvmlMonitor>(),
            std::any::type_name::<PowerSampler>(),
            std::any::type_name::<NvmlTelemetryProvider>(),
        );
    }

    #[cfg(all(any(feature = "cuda", feature = "driver"), feature = "nvml"))]
    {
        use coreweir::bench::{run_benchmark, BenchConfig, BenchRegime, BenchmarkReport};
        let _ = (
            run_benchmark as fn(&BenchConfig) -> Result<BenchmarkReport>,
            std::any::type_name::<BenchRegime>(),
        );
    }

    #[cfg(all(feature = "driver", feature = "nvml"))]
    {
        use coreweir::xray::run_xray;
        let _ = run_xray as fn(&XrayConfig) -> Result<XrayReport>;
    }
}

#[test]
fn serve_monitor_rejects_negative_device_index_via_public_api() {
    let cfg = MonitorConfig {
        bind_addr: "127.0.0.1:0".to_string(),
        interval_ms: 500,
        device_index: -1,
        bench_json_path: PathBuf::from("outputs/nonexistent_bench.json"),
    };
    let err = serve_monitor(&cfg).expect_err("negative device_index must fail");
    assert!(matches!(err, CoreWeirError::Backend(_)));
}

#[cfg(feature = "cli")]
#[test]
fn coreweir_cli_subcommand_help_compatibility() {
    use std::process::Command;

    let bin = env!("CARGO_BIN_EXE_coreweir");
    let root = Command::new(bin).arg("--help").output().expect("run --help");
    assert!(root.status.success());
    let root_out = String::from_utf8_lossy(&root.stdout);
    for sub in ["doctor", "inspect", "xray", "bench", "monitor"] {
        assert!(root_out.contains(sub), "missing subcommand {sub} in --help");
    }

    let cases: [(&str, &[&str]); 5] = [
        ("doctor", &["--json"]),
        ("inspect", &["--json"]),
        ("xray", &["--device", "--svg", "--json", "--rounds", "--window-s"]),
        (
            "bench",
            &[
                "--rounds",
                "--window-s",
                "--warmup-s",
                "--targets",
                "--regimes",
                "--seed",
                "--output",
            ],
        ),
        ("monitor", &["--bind", "--interval-ms", "--device", "--bench-json"]),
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

    let neg = Command::new(bin)
        .args(["monitor", "--device", "-1"])
        .output()
        .expect("run monitor --device -1");
    assert!(!neg.status.success());
}

#[cfg(all(feature = "cli", feature = "driver", feature = "nvml"))]
mod live_http {
    use std::fs;
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::TcpStream;
    use std::path::PathBuf;
    use std::process::{Child, Command, Stdio};
    use std::time::{Duration, Instant};

    use coreweir::monitor::SmidFrame;
    use coreweir::silicon::device_count;
    use coreweir::telemetry::discover_telemetry;

    struct ChildMonitorGuard {
        child: Child,
        addr: String,
    }

    impl ChildMonitorGuard {
        fn spawn(bench_json: &std::path::Path) -> Self {
            let bin = env!("CARGO_BIN_EXE_coreweir");
            let mut child = Command::new(bin)
                .args([
                    "monitor",
                    "--bind",
                    "127.0.0.1:0",
                    "--interval-ms",
                    "250",
                    "--device",
                    "0",
                    "--bench-json",
                ])
                .arg(bench_json)
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .expect("spawn coreweir monitor");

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
                        "coreweir monitor did not emit listening address; output={:?}",
                        out.map(|o| String::from_utf8_lossy(&o.stderr).into_owned())
                    );
                }
            };
            // Drain stdout in background so child never blocks on pipe buffer.
            std::thread::spawn(move || {
                let mut sink = String::new();
                let _ = reader.read_to_string(&mut sink);
            });
            Self { child, addr }
        }
    }

    impl Drop for ChildMonitorGuard {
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
        let mut stream = TcpStream::connect(addr).expect("connect monitor");
        stream
            .set_read_timeout(Some(Duration::from_secs(8)))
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

    fn read_sse_until(addr: &str, path: &str, needle: &str) -> String {
        let mut stream = TcpStream::connect(addr).expect("connect SSE");
        stream
            .set_read_timeout(Some(Duration::from_secs(6)))
            .expect("set SSE timeout");
        let req = format!("GET {path} HTTP/1.1\r\nHost: {addr}\r\nAccept: text/event-stream\r\n\r\n");
        stream.write_all(req.as_bytes()).expect("write SSE request");
        stream.flush().expect("flush SSE request");

        let mut buf = [0u8; 4096];
        let mut text = String::new();
        let deadline = Instant::now() + Duration::from_secs(6);
        while Instant::now() < deadline {
            match stream.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => {
                    text.push_str(&String::from_utf8_lossy(&buf[..n]));
                    if let Some(idx) = text.find(needle) {
                        if text[idx..].contains("\n\n") {
                            break;
                        }
                    }
                }
                Err(e) => panic!("SSE read error on {path}: {e}; partial={text}"),
            }
        }
        text
    }

    #[test]
    fn live_monitor_http_endpoints_and_button_contracts() {
        match (device_count(), discover_telemetry()) {
            (Ok(n), Ok(t)) if n >= 1 && t.device_count() >= 1 => {}
            (d, t) => {
                if cfg!(feature = "live-gpu-tests") {
                    panic!(
                        "live-gpu-tests enabled, expected live CUDA + telemetry (dev={d:?}, tel={:?})",
                        t.err()
                    );
                }
                eprintln!("[skip] live GPU/telemetry unavailable for HTTP monitor test");
                return;
            }
        }

        // Case A: standalone monitor without bench JSON.
        let missing_bench = std::env::temp_dir().join(format!(
            "coreweir_missing_bench_{}.json",
            std::process::id()
        ));
        let _ = fs::remove_file(&missing_bench);
        let guard_a = ChildMonitorGuard::spawn(&missing_bench);

        // 1. GET / and GET /index.html return dashboard HTML with locked control IDs.
        for path in ["/", "/index.html"] {
            let (code, head, body) = http_request(&guard_a.addr, "GET", path, None, None);
            assert_eq!(code, 200, "GET {path} head={head}");
            let html = String::from_utf8(body).expect("UTF-8 HTML");
            for required_id in [
                "id=\"toast-banner\"",
                "id=\"toast-text\"",
                "id=\"btn-dismiss-toast\"",
                "id=\"btn-slice-toggle\"",
                "id=\"btn-apply-sm\"",
                "id=\"btn-apply-power\"",
                "id=\"btn-reset-power\"",
                "id=\"die-cam-details\"",
                "id=\"die-cam-summary\"",
                "id=\"pareto-cam-details\"",
                "id=\"pareto-cam-summary\"",
                "id=\"btn-run-plan\"",
                "id=\"btn-run-hier\"",
            ] {
                assert!(html.contains(required_id), "missing {required_id} in {path}");
            }
        }

        // 2. GET /api/snapshot returns live hardware schema with new additive fields.
        let (code, _, snap_body) = http_request(&guard_a.addr, "GET", "/api/snapshot", None, None);
        assert_eq!(code, 200);
        let snap_json: serde_json::Value = serde_json::from_slice(&snap_body).expect("snapshot JSON");
        assert_eq!(snap_json["has_bench_json"], false);
        assert_eq!(snap_json["cluster_enabled"], false);
        assert_eq!(snap_json["monitored_device_index"], 0);
        assert!(snap_json["version"].is_string());
        assert!(snap_json["backend"].is_string());
        assert!(snap_json["interval_ms"].is_u64());
        assert!(snap_json["timestamp_ms"].is_u64());
        assert!(snap_json["uptime_s"].is_f64());
        let devices = snap_json["devices"].as_array().expect("devices array");
        assert!(!devices.is_empty());

        // 3. GET /api/bench returns 404 when absent.
        let (code, _, _) = http_request(&guard_a.addr, "GET", "/api/bench", None, None);
        assert_eq!(code, 404);

        // 4. GET /api/stream and GET /api/smid emit SSE frames.
        let stream_sse = read_sse_until(&guard_a.addr, "/api/stream", "event: tick\n");
        assert!(stream_sse.contains("text/event-stream"));
        assert!(stream_sse.contains("event: tick\ndata: {"));

        let smid_sse = read_sse_until(&guard_a.addr, "/api/smid", "event: smid\n");
        assert!(smid_sse.contains("text/event-stream"));
        assert!(smid_sse.contains("event: smid\ndata: {"));

        // 5. POST /api/slice toggles Green Context slicing ON/OFF, rejects bad JSON (400) & oversized (413).
        let (code, _, _) = http_request(&guard_a.addr, "POST", "/api/slice", Some(b"{bad"), None);
        assert_eq!(code, 400);
        let (code, _, _) =
            http_request(&guard_a.addr, "POST", "/api/slice", None, Some(65 * 1024));
        assert_eq!(code, 413);

        let supports_green = devices[0]["capabilities"]["partition_capability"]
            .as_str()
            .is_some_and(|s| s == "HardwareGreenContext");
        if supports_green {
            let (code, _, body) = http_request(
                &guard_a.addr,
                "POST",
                "/api/slice",
                Some(br#"{"enabled":true,"urgent_sms":16}"#),
                None,
            );
            assert_eq!(code, 200);
            let frame: SmidFrame = serde_json::from_slice(&body).expect("SmidFrame ON");
            assert!(frame.slice_enabled);
            assert!(frame.disjoint);
            assert!(frame.collision_smids.is_empty());

            let (code, _, body) = http_request(
                &guard_a.addr,
                "POST",
                "/api/slice",
                Some(br#"{"enabled":false,"urgent_sms":16}"#),
                None,
            );
            assert_eq!(code, 200);
            let off: SmidFrame = serde_json::from_slice(&body).expect("SmidFrame OFF");
            assert!(!off.slice_enabled);
        }

        // 6. POST /api/power-cap validation (400, 413) and valid hardware response (200).
        let (code, _, _) = http_request(
            &guard_a.addr,
            "POST",
            "/api/power-cap",
            Some(br#"{"watts":-5.0}"#),
            None,
        );
        assert_eq!(code, 400);
        let (code, _, _) = http_request(
            &guard_a.addr,
            "POST",
            "/api/power-cap",
            Some(br#"{"device_index":99,"watts":50.0}"#),
            None,
        );
        assert_eq!(code, 400);
        let (code, _, _) =
            http_request(&guard_a.addr, "POST", "/api/power-cap", None, Some(65 * 1024));
        assert_eq!(code, 413);

        let nominal_w = devices[0]["snapshot"]["power_limit_w"]
            .as_f64()
            .or_else(|| devices[0]["capabilities"]["power_default_limit_w"].as_f64())
            .unwrap_or(55.0);
        let cap_req = serde_json::json!({ "device_index": 0, "watts": nominal_w }).to_string();
        let (code, _, cap_body) = http_request(
            &guard_a.addr,
            "POST",
            "/api/power-cap",
            Some(cap_req.as_bytes()),
            None,
        );
        assert_eq!(code, 200);
        let cap_json: serde_json::Value = serde_json::from_slice(&cap_body).expect("power-cap JSON");
        assert!(cap_json["applied"].is_boolean());
        assert_eq!(cap_json["device_index"], 0);
        assert!(cap_json["message"].is_string());

        // 7. POST /api/plan and POST /api/hierarchy return 501 without cluster handler.
        for path in ["/api/plan", "/api/hierarchy"] {
            let (code, _, _) = http_request(&guard_a.addr, "POST", path, Some(b"{}"), None);
            assert_eq!(code, 501, "expected 501 for {path}");
        }
        drop(guard_a);

        // Case B: monitor with valid --bench-json serves GET /api/bench 200 and has_bench_json=true.
        let bench_path = std::env::temp_dir().join(format!(
            "coreweir_test_bench_{}.json",
            std::process::id()
        ));
        fs::write(&bench_path, r#"{"rounds":1,"window_s":0.5,"solos":{},"summary":{}}"#)
            .expect("write temp bench JSON");
        let _bench_cleanup = TempFileGuard(bench_path.clone());
        let guard_b = ChildMonitorGuard::spawn(&bench_path);

        let (code, _, snap_b) = http_request(&guard_b.addr, "GET", "/api/snapshot", None, None);
        assert_eq!(code, 200);
        let snap_b_json: serde_json::Value = serde_json::from_slice(&snap_b).expect("snap B");
        assert_eq!(snap_b_json["has_bench_json"], true);

        let (code, _, bench_body) = http_request(&guard_b.addr, "GET", "/api/bench", None, None);
        assert_eq!(code, 200);
        let bench_val: serde_json::Value = serde_json::from_slice(&bench_body).expect("bench JSON");
        assert_eq!(bench_val["rounds"], 1);
    }
}
