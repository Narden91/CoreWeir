//! Lightweight pure-Rust HTTP + Server-Sent Events (SSE) monitoring server.
//!
//! Serves an embedded interactive dashboard (`assets/dashboard.html`) over
//! `std::net::TcpListener` with zero external web framework dependencies.
//! Loopback (`127.0.0.1:7878`) is the default bind address.

use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::backend::DeviceCapabilities;
use crate::error::{CoreWeirError, Result};
use crate::hierarchy::{run_hierarchy_benchmark, HierarchyConfig};
use crate::impact::{site_impact, SiteAssumptions, SiteImpact};
use crate::nvml::GpuSnapshot;
use crate::placement::DEFAULT_CKPT_MIN;
use crate::routing::{build_fabric, route_plans, COMM_SHARE, PFC_CEILING};
use crate::soh::{build_default_fleet, fit_default_risk_model, SEED};
use crate::telemetry::{discover_telemetry, SimulatedTelemetryProvider, TelemetryProvider};
use crate::twin::{run_controller, PlanCheck};

const DASHBOARD_HTML: &str = include_str!("../assets/dashboard.html");
const MAX_BODY_BYTES: usize = 64 * 1024;
const DEFAULT_CRASH_LIMIT: f64 = 0.35;

/// Configuration for [`serve_monitor`].
#[derive(Debug, Clone)]
pub struct MonitorConfig {
    /// Local socket address to bind (default `"127.0.0.1:7878"`).
    pub bind_addr: String,
    /// SSE telemetry push interval in milliseconds (clamped to `200..=10_000`).
    pub interval_ms: u64,
    /// If `Some(n)`, serve `n` deterministic simulated GPUs (`is_simulated = true`).
    pub simulate_gpus: Option<u32>,
    /// Path to an optional RTX 5080 benchmark JSON report served at `GET /api/bench`.
    pub bench_json_path: PathBuf,
}

impl Default for MonitorConfig {
    fn default() -> Self {
        Self {
            bind_addr: "127.0.0.1:7878".to_string(),
            interval_ms: 1000,
            simulate_gpus: None,
            bench_json_path: PathBuf::from("outputs/rtx5080_silicon_bench.json"),
        }
    }
}

#[derive(Debug, Clone, Serialize)]
struct DeviceTelemetryFrame {
    capabilities: DeviceCapabilities,
    snapshot: GpuSnapshot,
    thermal_headroom_c: Option<f64>,
    is_thermal_throttled: bool,
    is_power_throttled: bool,
    soh_score: Option<f64>,
    regime_hint: &'static str,
}

#[derive(Debug, Clone, Serialize)]
struct MonitorSnapshotPayload {
    version: &'static str,
    backend: &'static str,
    is_simulated: bool,
    interval_ms: u64,
    timestamp_ms: u64,
    uptime_s: f64,
    has_bench_json: bool,
    devices: Vec<DeviceTelemetryFrame>,
}

#[derive(Debug, Deserialize)]
struct PlanRequest {
    #[serde(default)]
    burst: bool,
    #[serde(default)]
    offline: bool,
    #[serde(default = "default_job_gpus")]
    job_gpus: usize,
}

fn default_job_gpus() -> usize {
    64
}

#[derive(Debug, Serialize)]
struct PlanCheckSummary {
    plan_id: String,
    label: String,
    passed: bool,
    needs_controller: bool,
    peak_load: f64,
    mean_latency_ms: f64,
    min_soh: f64,
    n_below_soh: usize,
    crash_prob: f64,
    wasted_share: f64,
    effective_time_loss: f64,
    reasons: Vec<String>,
}

impl From<&PlanCheck> for PlanCheckSummary {
    fn from(c: &PlanCheck) -> Self {
        Self {
            plan_id: c.plan_id.clone(),
            label: c.label.clone(),
            passed: c.passed(),
            needs_controller: c.needs_controller,
            peak_load: c.route.peak_load,
            mean_latency_ms: c.route.mean_latency_ms,
            min_soh: c.placement.min_soh,
            n_below_soh: c.placement.n_below_soh,
            crash_prob: c.placement.crash_prob,
            wasted_share: c.wasted_share,
            effective_time_loss: c.effective_time_loss,
            reasons: c.reasons.clone(),
        }
    }
}

#[derive(Debug, Serialize)]
struct FabricEdgeLoad {
    edge: String,
    capacity_gbps: f64,
    latency_ms: f64,
    baseline_flow_gbps: f64,
    baseline_load_pct: f64,
    selected_flow_gbps: f64,
    selected_load_pct: f64,
}

#[derive(Debug, Serialize)]
struct PlanResponse {
    is_simulated: bool,
    burst: bool,
    offline: bool,
    job_gpus: usize,
    fleet_size: usize,
    controller_ms: f64,
    auroc_holdout: f64,
    ece_holdout: f64,
    pfc_ceiling: f64,
    selected: PlanCheckSummary,
    checks: Vec<PlanCheckSummary>,
    edge_loads: Vec<FabricEdgeLoad>,
    site_impact: SiteImpact,
}

#[derive(Debug, Deserialize)]
struct HierarchyRequest {
    #[serde(default = "default_nodes")]
    nodes: usize,
    #[serde(default = "default_gpus_per_node")]
    gpus_per_node: usize,
    #[serde(default = "default_steps")]
    steps: usize,
    #[serde(default = "default_seeds")]
    seeds: usize,
    #[serde(default = "default_seed")]
    seed: u64,
}

fn default_nodes() -> usize {
    4
}
fn default_gpus_per_node() -> usize {
    4
}
fn default_steps() -> usize {
    24
}
fn default_seeds() -> usize {
    5
}
fn default_seed() -> u64 {
    SEED
}

struct MonitorState {
    provider: Arc<dyn TelemetryProvider>,
    sim_provider: Option<Arc<SimulatedTelemetryProvider>>,
    interval_ms: u64,
    bench_json_path: PathBuf,
    started_at: Instant,
}

fn infer_regime_hint(snap: &GpuSnapshot) -> &'static str {
    let gpu = snap.gpu_util_pct.unwrap_or(0);
    let mem = snap.mem_util_pct.unwrap_or(0);
    if gpu < 8 && mem < 8 {
        "idle"
    } else if mem >= 50 {
        "memory_bw"
    } else if gpu >= 45 && mem < 25 {
        "compute"
    } else {
        "mixed"
    }
}

fn epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn advance_simulated_wave(sim: &SimulatedTelemetryProvider, elapsed_s: f64) {
    let count = sim.device_count();
    for idx in 0..count {
        let phase = elapsed_s * 0.45 + f64::from(idx) * 1.1;
        let wave = 0.5 + 0.5 * phase.sin();
        let mem_burst = ((elapsed_s * 0.22 + f64::from(idx) * 0.7).sin() > 0.45) as u32;
        let gpu_util = (28.0 + 62.0 * wave).round() as u32;
        let mem_util = if mem_burst == 1 {
            (58.0 + 22.0 * wave).round() as u32
        } else {
            (10.0 + 24.0 * wave).round() as u32
        };
        let power_w = 58.0 + 78.0 * wave + f64::from(mem_burst) * 12.0;
        let temp_c = (54.0 + 21.0 * wave + f64::from(idx) * 2.5).round() as u32;
        let sm_clock = (1450.0 + 620.0 * wave).round() as u32;
        let throttle_mask = if temp_c >= 79 { 0x20 } else { 0 };
        let snap = GpuSnapshot {
            timestamp_s: elapsed_s,
            power_w: Some((power_w * 10.0).round() / 10.0),
            power_limit_w: Some(175.0),
            temp_c: Some(temp_c),
            temp_slowdown_c: 87,
            sm_clock_mhz: Some(sm_clock),
            mem_clock_mhz: Some(14_001),
            gpu_util_pct: Some(gpu_util),
            mem_util_pct: Some(mem_util),
            throttle_mask: Some(throttle_mask),
            throttle_labels: crate::nvml::decode_throttle_reasons(throttle_mask),
            energy_mj: Some((elapsed_s * power_w * 1000.0) as u64),
        };
        let _ = sim.update_snapshot(idx, snap);
    }
}

fn build_snapshot_payload(state: &MonitorState) -> Result<MonitorSnapshotPayload> {
    let uptime_s = state.started_at.elapsed().as_secs_f64();
    if let Some(sim) = &state.sim_provider {
        advance_simulated_wave(sim, uptime_s);
    }

    let count = state.provider.device_count();
    let mut devices = Vec::with_capacity(count as usize);
    for idx in 0..count {
        let capabilities = state.provider.device_capabilities(idx)?;
        let snapshot = state.provider.snapshot(idx)?;
        let thermal_headroom_c = snapshot.thermal_headroom_c();
        let is_thermal_throttled = snapshot.is_thermal_throttled();
        let is_power_throttled = snapshot.is_power_throttled();
        let soh_score = snapshot.soh_score();
        let regime_hint = infer_regime_hint(&snapshot);
        devices.push(DeviceTelemetryFrame {
            capabilities,
            snapshot,
            thermal_headroom_c,
            is_thermal_throttled,
            is_power_throttled,
            soh_score,
            regime_hint,
        });
    }

    Ok(MonitorSnapshotPayload {
        version: env!("CARGO_PKG_VERSION"),
        backend: state.provider.backend_name(),
        is_simulated: state.provider.is_simulated(),
        interval_ms: state.interval_ms,
        timestamp_ms: epoch_ms(),
        uptime_s,
        has_bench_json: state.bench_json_path.is_file(),
        devices,
    })
}

fn handle_plan_request(body: &[u8]) -> Result<PlanResponse> {
    let req: PlanRequest = if body.is_empty() {
        PlanRequest {
            burst: false,
            offline: false,
            job_gpus: 64,
        }
    } else {
        serde_json::from_slice(body)?
    };
    let risk = fit_default_risk_model()?;
    let fleet = build_default_fleet(&risk)?;
    let job_gpus = req.job_gpus.clamp(1, fleet.gpus.len());
    let run = run_controller(
        &fleet.gpus,
        req.burst,
        req.offline,
        job_gpus,
        DEFAULT_CRASH_LIMIT,
        DEFAULT_CKPT_MIN,
        COMM_SHARE,
    )?;
    let burst_routes = if req.burst {
        run.routes.clone()
    } else {
        route_plans(true)?
    };
    let impact = site_impact(&run, &burst_routes, &SiteAssumptions::default())?;
    let graph = build_fabric(req.burst);
    let edge_loads: Vec<FabricEdgeLoad> = graph
        .edges()
        .iter()
        .map(|e| {
            let id = e.id();
            let from = graph.node_name(e.from).unwrap_or("?");
            let to = graph.node_name(e.to).unwrap_or("?");
            let base_f = run.baseline.route.flows_gbps.get(&id).copied().unwrap_or(0.0);
            let base_l = run.baseline.route.loads.get(&id).copied().unwrap_or(0.0) * 100.0;
            let sel_f = run.selected.route.flows_gbps.get(&id).copied().unwrap_or(0.0);
            let sel_l = run.selected.route.loads.get(&id).copied().unwrap_or(0.0) * 100.0;
            FabricEdgeLoad {
                edge: format!("{from} -> {to}"),
                capacity_gbps: e.capacity_gbps,
                latency_ms: e.latency_ms,
                baseline_flow_gbps: base_f,
                baseline_load_pct: base_l,
                selected_flow_gbps: sel_f,
                selected_load_pct: sel_l,
            }
        })
        .collect();
    Ok(PlanResponse {
        is_simulated: true,
        burst: req.burst,
        offline: req.offline,
        job_gpus,
        fleet_size: fleet.gpus.len(),
        controller_ms: run.total_ms,
        auroc_holdout: risk.auroc,
        ece_holdout: risk.ece,
        pfc_ceiling: PFC_CEILING,
        selected: PlanCheckSummary::from(&run.selected),
        checks: run.checks.iter().map(PlanCheckSummary::from).collect(),
        edge_loads,
        site_impact: impact,
    })
}

fn handle_hierarchy_request(body: &[u8]) -> Result<crate::hierarchy::HierarchyReport> {
    let req: HierarchyRequest = if body.is_empty() {
        HierarchyRequest {
            nodes: default_nodes(),
            gpus_per_node: default_gpus_per_node(),
            steps: default_steps(),
            seeds: default_seeds(),
            seed: default_seed(),
        }
    } else {
        serde_json::from_slice(body)?
    };
    let cfg = HierarchyConfig {
        n_nodes: req.nodes.clamp(1, 8),
        gpus_per_node: req.gpus_per_node.clamp(1, 8),
        steps: req.steps.clamp(4, 80),
        n_seeds: req.seeds.clamp(1, 20),
        seed: req.seed,
        ..HierarchyConfig::default()
    };
    run_hierarchy_benchmark(&cfg)
}

#[derive(Debug, PartialEq, Eq)]
struct HttpRequest {
    method: String,
    path: String,
    body: Vec<u8>,
}

fn parse_http_request<R: BufRead>(reader: &mut R) -> Option<HttpRequest> {
    let mut request_line = String::new();
    if reader.read_line(&mut request_line).ok()? == 0 {
        return None;
    }
    let mut parts = request_line.split_whitespace();
    let method = parts.next()?.to_string();
    let raw_target = parts.next()?;
    let path = raw_target
        .split('?')
        .next()
        .unwrap_or(raw_target)
        .to_string();

    let mut content_length: usize = 0;
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line).ok()? == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            if k.eq_ignore_ascii_case("content-length") {
                if let Ok(len) = v.trim().parse::<usize>() {
                    content_length = len.min(MAX_BODY_BYTES);
                }
            }
        }
    }

    let mut body = vec![0u8; content_length];
    if content_length > 0 && reader.read_exact(&mut body).is_err() {
        return None;
    }
    Some(HttpRequest { method, path, body })
}

fn write_http_response(
    stream: &mut TcpStream,
    status: &str,
    content_type: &str,
    body: &[u8],
) -> std::io::Result<()> {
    let header = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(header.as_bytes())?;
    stream.write_all(body)?;
    stream.flush()
}

fn write_json_error(stream: &mut TcpStream, status: &str, msg: &str) {
    let body = serde_json::json!({ "error": msg }).to_string();
    let _ = write_http_response(stream, status, "application/json; charset=utf-8", body.as_bytes());
}

fn handle_client(mut stream: TcpStream, state: Arc<MonitorState>) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(10)));

    let req = {
        let mut reader = BufReader::new(&stream);
        match parse_http_request(&mut reader) {
            Some(r) => r,
            None => return,
        }
    };

    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/") | ("GET", "/index.html") => {
            let _ = write_http_response(
                &mut stream,
                "200 OK",
                "text/html; charset=utf-8",
                DASHBOARD_HTML.as_bytes(),
            );
        }
        ("GET", "/api/snapshot") => match build_snapshot_payload(&state) {
            Ok(payload) => match serde_json::to_vec(&payload) {
                Ok(bytes) => {
                    let _ = write_http_response(
                        &mut stream,
                        "200 OK",
                        "application/json; charset=utf-8",
                        &bytes,
                    );
                }
                Err(err) => write_json_error(&mut stream, "500 Internal Server Error", &err.to_string()),
            },
            Err(err) => write_json_error(&mut stream, "500 Internal Server Error", &err.to_string()),
        },
        ("GET", "/api/stream") => {
            let headers = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\nConnection: keep-alive\r\nX-Accel-Buffering: no\r\n\r\n";
            if stream.write_all(headers.as_bytes()).is_err() || stream.flush().is_err() {
                return;
            }
            let tick = Duration::from_millis(state.interval_ms);
            loop {
                match build_snapshot_payload(&state) {
                    Ok(payload) => match serde_json::to_string(&payload) {
                        Ok(json) => {
                            let frame = format!("event: tick\ndata: {json}\n\n");
                            if stream.write_all(frame.as_bytes()).is_err() || stream.flush().is_err() {
                                break;
                            }
                        }
                        Err(_) => break,
                    },
                    Err(err) => {
                        let msg = serde_json::json!({ "error": err.to_string() }).to_string();
                        let frame = format!("event: error\ndata: {msg}\n\n");
                        let _ = stream.write_all(frame.as_bytes());
                        let _ = stream.flush();
                        break;
                    }
                }
                thread::sleep(tick);
            }
        }
        ("GET", "/api/bench") => {
            if !state.bench_json_path.is_file() {
                write_json_error(
                    &mut stream,
                    "404 Not Found",
                    &format!(
                        "Benchmark JSON not found at {}. Run `coreweir bench` with `--features full` first.",
                        state.bench_json_path.display()
                    ),
                );
                return;
            }
            match fs::read(&state.bench_json_path) {
                Ok(bytes) => {
                    let _ = write_http_response(
                        &mut stream,
                        "200 OK",
                        "application/json; charset=utf-8",
                        &bytes,
                    );
                }
                Err(err) => write_json_error(&mut stream, "500 Internal Server Error", &err.to_string()),
            }
        }
        ("POST", "/api/plan") => match handle_plan_request(&req.body) {
            Ok(resp) => match serde_json::to_vec(&resp) {
                Ok(bytes) => {
                    let _ = write_http_response(
                        &mut stream,
                        "200 OK",
                        "application/json; charset=utf-8",
                        &bytes,
                    );
                }
                Err(err) => write_json_error(&mut stream, "500 Internal Server Error", &err.to_string()),
            },
            Err(err) => write_json_error(&mut stream, "400 Bad Request", &err.to_string()),
        },
        ("POST", "/api/hierarchy") => match handle_hierarchy_request(&req.body) {
            Ok(report) => match serde_json::to_vec(&report) {
                Ok(bytes) => {
                    let _ = write_http_response(
                        &mut stream,
                        "200 OK",
                        "application/json; charset=utf-8",
                        &bytes,
                    );
                }
                Err(err) => write_json_error(&mut stream, "500 Internal Server Error", &err.to_string()),
            },
            Err(err) => write_json_error(&mut stream, "400 Bad Request", &err.to_string()),
        },
        _ => write_json_error(&mut stream, "404 Not Found", "Unknown monitor route"),
    }
}

/// Starts the blocking HTTP + SSE monitor server until interrupted.
pub fn serve_monitor(cfg: &MonitorConfig) -> Result<()> {
    let interval_ms = cfg.interval_ms.clamp(200, 10_000);
    let (provider, sim_provider): (Arc<dyn TelemetryProvider>, Option<Arc<SimulatedTelemetryProvider>>) =
        if let Some(n) = cfg.simulate_gpus {
            let sim = Arc::new(SimulatedTelemetryProvider::rtx5080_cluster(n.max(1)));
            let trait_arc: Arc<dyn TelemetryProvider> = sim.clone();
            (trait_arc, Some(sim))
        } else {
            let live = discover_telemetry(false, 0)?;
            (live, None)
        };

    let listener = TcpListener::bind(&cfg.bind_addr).map_err(|e| {
        CoreWeirError::Io(format!("Failed to bind monitor on {}: {e}", cfg.bind_addr))
    })?;
    let local_addr = listener.local_addr().map_err(|e| CoreWeirError::Io(e.to_string()))?;

    let state = Arc::new(MonitorState {
        provider,
        sim_provider,
        interval_ms,
        bench_json_path: cfg.bench_json_path.clone(),
        started_at: Instant::now(),
    });

    println!(
        "CoreWeir Monitor listening on http://{local_addr} | telemetry={} ({} device(s), simulated={}) | tick={} ms",
        state.provider.backend_name(),
        state.provider.device_count(),
        state.provider.is_simulated(),
        state.interval_ms
    );
    if state.bench_json_path.is_file() {
        println!("Benchmark dataset loaded: {}", state.bench_json_path.display());
    }
    println!("Press Ctrl+C to stop.");

    for incoming in listener.incoming() {
        match incoming {
            Ok(stream) => {
                let st = Arc::clone(&state);
                thread::spawn(move || handle_client(stream, st));
            }
            Err(err) => {
                eprintln!("Monitor accept error: {err}");
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Cursor, Read};

    #[test]
    fn http_request_parser_extracts_method_path_and_body() {
        let raw = b"POST /api/plan?debug=1 HTTP/1.1\r\nHost: 127.0.0.1:7878\r\nContent-Length: 14\r\n\r\n{\"burst\":true}";
        let mut cursor = Cursor::new(&raw[..]);
        let req = parse_http_request(&mut cursor).expect("request must parse");
        assert_eq!(req.method, "POST");
        assert_eq!(req.path, "/api/plan");
        assert_eq!(req.body, br#"{"burst":true}"#);
    }

    #[test]
    fn monitor_handlers_return_valid_json_and_honest_simulation_flags() {
        let sim = Arc::new(SimulatedTelemetryProvider::rtx5080_cluster(2));
        let state = Arc::new(MonitorState {
            provider: sim.clone(),
            sim_provider: Some(sim),
            interval_ms: 500,
            bench_json_path: PathBuf::from("outputs/nonexistent_bench.json"),
            started_at: Instant::now(),
        });

        let snap = build_snapshot_payload(&state).unwrap();
        assert!(snap.is_simulated);
        assert_eq!(snap.devices.len(), 2);
        assert!(!snap.has_bench_json);

        let plan = handle_plan_request(br#"{"burst":true,"offline":false,"job_gpus":64}"#).unwrap();
        assert!(plan.is_simulated);
        assert_eq!(plan.selected.plan_id, "coreweir");
        assert!(plan.selected.passed);
        assert_eq!(plan.edge_loads.len(), 9);
        assert!(plan.edge_loads.iter().any(|e| e.baseline_load_pct > 100.0));
        assert!(plan.edge_loads.iter().all(|e| e.selected_load_pct <= 80.0));

        let hier = handle_hierarchy_request(br#"{"nodes":2,"gpus_per_node":2,"steps":8,"seeds":2}"#).unwrap();
        assert!(hier.is_simulated);

        // Live loopback roundtrip on an ephemeral port.
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server_state = Arc::clone(&state);
        let handle = thread::spawn(move || {
            if let Ok((stream, _)) = listener.accept() {
                handle_client(stream, server_state);
            }
        });

        let mut client = TcpStream::connect(addr).unwrap();
        client
            .write_all(b"GET /api/snapshot HTTP/1.1\r\nHost: localhost\r\n\r\n")
            .unwrap();
        let mut response = String::new();
        client.read_to_string(&mut response).unwrap();
        handle.join().unwrap();

        assert!(response.starts_with("HTTP/1.1 200 OK\r\n"));
        assert!(response.contains("\"is_simulated\":true"));
        assert!(response.contains("\"devices\":["));
    }
}
