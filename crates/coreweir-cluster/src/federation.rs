//! Zero-dependency multi-node HTTP/TCP agent and coordinator federation for CoreWeir.
//!
//! Enables real multi-process / multi-host cluster control using only `std::net::{TcpListener, TcpStream}`:
//! - [`serve_node_agent`] / [`spawn_node_agent`]: exposes `GET /api/node/health` (live NVML GPUs,
//!   [`OsHostSnapshot`], and measured loopback fabric probe) and `POST /api/node/policy` (applies
//!   verified [`NodePolicyDirective`] power-cap intents via [`TelemetryProvider`] and returns honest
//!   [`NodePolicyAck`] outcomes).
//! - [`poll_peer_node`] & [`push_policy_to_peer`]: real TCP/HTTP/1.1 client measuring per-peer
//!   wall-clock RTT and exchanging JSON health/policy payloads.
//! - [`poll_and_build_federated_cluster`]: aggregates multiple live TCP peer nodes into a unified
//!   multi-node fabric [`Graph`] and multi-node [`Vec<GpuRecord>`] ready for Safety-Twin LP routing
//!   and health-aware placement.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use coreweir::backend::DeviceCapabilities;
use coreweir::error::{CoreWeirError, Result};
use coreweir::nvml::GpuSnapshot;
use coreweir::os_telemetry::{
    probe_loopback_fabric, LoopbackProbeMetrics, OsHostSnapshot, OsTelemetryProvider,
};
use coreweir::telemetry::{discover_telemetry, TelemetryProvider};

use crate::routing::Graph;
use crate::soh::{GpuRecord, RiskModel};

const MAX_HTTP_BODY_BYTES: usize = 256 * 1024;
const MAX_HTTP_RESPONSE_BYTES: usize = 2 * 1024 * 1024;

/// Live telemetry snapshot for one physical GPU on a federated node.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NodeGpuTelemetry {
    /// Physical ordinal within the node's telemetry provider.
    pub device_index: u32,
    /// Capabilities descriptor (model, SMs, VRAM, PCI bus ID, power bounds).
    pub capabilities: DeviceCapabilities,
    /// Instantaneous live NVML/sysfs sensor snapshot.
    pub snapshot: GpuSnapshot,
}

/// JSON payload returned by `GET /api/node/health`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NodeHealthPayload {
    /// Logical node identifier (e.g. `"node-a"` or hostname).
    pub node_id: String,
    /// Crate version string.
    pub version: String,
    /// Telemetry backend name (`"nvml"`, `"amdgpu_sysfs"`, or `"os_only"`).
    pub telemetry_backend: String,
    /// Wall-clock UTC epoch milliseconds when sampled.
    pub timestamp_ms: u64,
    /// Measured host OS CPU, RAM, process, and active NICs.
    pub host: OsHostSnapshot,
    /// Measured local TCP loopback RTT & bulk throughput.
    pub loopback: LoopbackProbeMetrics,
    /// Live GPU snapshots on this node (empty on CPU/OS-only nodes).
    pub gpus: Vec<NodeGpuTelemetry>,
    /// Most recent policy directive acknowledged by this node, if any.
    pub last_policy: Option<NodePolicyDirective>,
}

/// Verified control directive pushed from L2 coordinator to a node agent (`POST /api/node/policy`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NodePolicyDirective {
    /// Selected Safety-Twin plan identifier (e.g. `"coreweir"`, `"offline"`).
    pub plan_id: String,
    /// Optional target board power limit in Watts (`None` leaves hardware cap unchanged).
    pub power_cap_w: Option<f64>,
    /// Optional urgent Green Context SM slice target hint.
    pub urgent_sms_hint: Option<u32>,
    /// Peak fabric utilization ceiling verified by the Safety Twin.
    pub max_fabric_load: f64,
}

/// Acknowledgement returned by a node agent on `POST /api/node/policy`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NodePolicyAck {
    /// Logical node identifier.
    pub node_id: String,
    /// Plan ID echoed from the directive.
    pub plan_id: String,
    /// Number of GPUs whose hardware power cap was updated.
    pub power_caps_applied: usize,
    /// Explicit per-GPU diagnostics if a power cap write was unsupported or denied.
    pub power_cap_errors: Vec<String>,
    /// Wall-clock UTC epoch milliseconds when recorded.
    pub recorded_at_ms: u64,
}

/// Polled peer health combined with measured coordinator-to-peer TCP RTT.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PeerNodeReport {
    /// Normalized `host:port` peer address.
    pub peer_addr: String,
    /// Measured end-to-end TCP/HTTP round-trip latency in milliseconds.
    pub rtt_ms: f64,
    /// Live health payload returned by the peer node.
    pub health: NodeHealthPayload,
}

/// Aggregated multi-node fabric graph, GPU fleet, and peer reports built from live TCP polls.
#[derive(Debug, Clone)]
pub struct FederatedClusterSnapshot {
    /// Individual peer health reports with measured RTTs.
    pub peers: Vec<PeerNodeReport>,
    /// Multi-node fabric topology graph (`Host-Pod` -> peer nodes -> `Fabric-Sink`).
    pub graph: Graph,
    /// Unified GPU fleet records across all reachable peers.
    pub fleet: Vec<GpuRecord>,
    /// Calibrated aggregate fabric demand in Gbps.
    pub demand_gbps: f64,
}

/// Configuration for a [`serve_node_agent`] / [`spawn_node_agent`] instance.
#[derive(Debug, Clone)]
pub struct NodeAgentConfig {
    /// Local TCP bind address (e.g. `"127.0.0.1:7881"` or `"0.0.0.0:7881"`).
    pub bind_addr: String,
    /// Logical node identifier advertised in `/api/node/health`.
    pub node_id: String,
}

/// Background handle to a running node agent server; stops cleanly on [`NodeAgentHandle::shutdown`].
pub struct NodeAgentHandle {
    addr: SocketAddr,
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl NodeAgentHandle {
    /// Bound socket address of the live agent listener.
    #[inline]
    #[must_use]
    pub fn local_addr(&self) -> SocketAddr {
        self.addr
    }

    /// Signals the agent accept loop to exit and joins the server thread.
    pub fn shutdown(mut self) {
        self.stop_inner();
    }

    fn stop_inner(&mut self) {
        self.stop.store(true, Ordering::Release);
        // Wake blocking/non-blocking accept promptly.
        let _ = TcpStream::connect_timeout(&self.addr, Duration::from_millis(50));
        if let Some(h) = self.thread.take() {
            let _ = h.join();
        }
    }
}

impl Drop for NodeAgentHandle {
    fn drop(&mut self) {
        self.stop_inner();
    }
}

struct AgentState {
    node_id: String,
    os_provider: OsTelemetryProvider,
    gpu_provider: Option<Arc<dyn TelemetryProvider>>,
    last_policy: Mutex<Option<NodePolicyDirective>>,
}

fn epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn collect_node_health(state: &AgentState) -> Result<NodeHealthPayload> {
    let host = state.os_provider.snapshot()?;
    let loopback = probe_loopback_fabric(128 * 1024, 15)?;
    let (telemetry_backend, gpus) = match &state.gpu_provider {
        Some(prov) => {
            let mut out = Vec::with_capacity(prov.device_count() as usize);
            for idx in 0..prov.device_count() {
                let capabilities = prov.device_capabilities(idx)?;
                let snapshot = prov.snapshot(idx)?;
                out.push(NodeGpuTelemetry {
                    device_index: idx,
                    capabilities,
                    snapshot,
                });
            }
            (prov.backend_name().to_string(), out)
        }
        None => ("os_only".to_string(), Vec::new()),
    };
    let last_policy = state
        .last_policy
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone();

    Ok(NodeHealthPayload {
        node_id: state.node_id.clone(),
        version: env!("CARGO_PKG_VERSION").to_string(),
        telemetry_backend,
        timestamp_ms: epoch_ms(),
        host,
        loopback,
        gpus,
        last_policy,
    })
}

fn apply_node_policy(state: &AgentState, directive: NodePolicyDirective) -> Result<NodePolicyAck> {
    if directive.plan_id.trim().is_empty() {
        return Err(CoreWeirError::Backend(
            "NodePolicyDirective.plan_id cannot be empty".to_string(),
        ));
    }
    if let Some(w) = directive.power_cap_w {
        if !w.is_finite() || w <= 0.0 {
            return Err(CoreWeirError::Backend(format!(
                "NodePolicyDirective.power_cap_w must be finite and > 0, got {w}"
            )));
        }
    }
    if !directive.max_fabric_load.is_finite() || directive.max_fabric_load <= 0.0 {
        return Err(CoreWeirError::Backend(format!(
            "NodePolicyDirective.max_fabric_load must be finite and > 0, got {}",
            directive.max_fabric_load
        )));
    }

    let mut applied = 0usize;
    let mut errors = Vec::new();
    if let Some(cap_w) = directive.power_cap_w {
        match &state.gpu_provider {
            Some(prov) => {
                for idx in 0..prov.device_count() {
                    match prov.set_power_limit_w(idx, cap_w) {
                        Ok(true) => applied += 1,
                        Ok(false) => errors.push(format!(
                            "gpu[{idx}]: power cap write unsupported or requires elevated privileges"
                        )),
                        Err(err) => errors.push(format!("gpu[{idx}]: {err}")),
                    }
                }
            }
            None => errors.push("no GPU telemetry provider attached to node agent".to_string()),
        }
    }

    {
        let mut guard = state.last_policy.lock().unwrap_or_else(|e| e.into_inner());
        *guard = Some(directive.clone());
    }

    Ok(NodePolicyAck {
        node_id: state.node_id.clone(),
        plan_id: directive.plan_id,
        power_caps_applied: applied,
        power_cap_errors: errors,
        recorded_at_ms: epoch_ms(),
    })
}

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

    let mut content_length = 0usize;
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
                    content_length = len.min(MAX_HTTP_BODY_BYTES);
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

fn write_json_response(
    stream: &mut TcpStream,
    status: &str,
    extra_headers: &str,
    body: &[u8],
) -> std::io::Result<()> {
    let header = format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/json; charset=utf-8\r\nContent-Length: {}\r\n{extra_headers}Cache-Control: no-store\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(header.as_bytes())?;
    stream.write_all(body)?;
    stream.flush()
}

fn handle_agent_client(mut stream: TcpStream, state: Arc<AgentState>) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));
    let req = {
        let mut reader = BufReader::new(&stream);
        match parse_http_request(&mut reader) {
            Some(r) => r,
            None => return,
        }
    };

    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/api/node/health") => match collect_node_health(&state) {
            Ok(payload) => match serde_json::to_vec(&payload) {
                Ok(bytes) => {
                    let _ = write_json_response(&mut stream, "200 OK", "", &bytes);
                }
                Err(err) => {
                    let b = serde_json::json!({ "error": err.to_string() }).to_string();
                    let _ = write_json_response(
                        &mut stream,
                        "500 Internal Server Error",
                        "",
                        b.as_bytes(),
                    );
                }
            },
            Err(err) => {
                let b = serde_json::json!({ "error": err.to_string() }).to_string();
                let _ = write_json_response(
                    &mut stream,
                    "503 Service Unavailable",
                    "",
                    b.as_bytes(),
                );
            }
        },
        ("POST", "/api/node/policy") => match serde_json::from_slice::<NodePolicyDirective>(&req.body)
        {
            Ok(dir) => match apply_node_policy(&state, dir) {
                Ok(ack) => match serde_json::to_vec(&ack) {
                    Ok(bytes) => {
                        let _ = write_json_response(&mut stream, "200 OK", "", &bytes);
                    }
                    Err(err) => {
                        let b = serde_json::json!({ "error": err.to_string() }).to_string();
                        let _ = write_json_response(
                            &mut stream,
                            "500 Internal Server Error",
                            "",
                            b.as_bytes(),
                        );
                    }
                },
                Err(err) => {
                    let b = serde_json::json!({ "error": err.to_string() }).to_string();
                    let _ = write_json_response(&mut stream, "400 Bad Request", "", b.as_bytes());
                }
            },
            Err(err) => {
                let b = serde_json::json!({ "error": format!("Invalid policy JSON: {err}") })
                    .to_string();
                let _ = write_json_response(&mut stream, "400 Bad Request", "", b.as_bytes());
            }
        },
        (_, "/api/node/health") => {
            let b = serde_json::json!({ "error": "Method not allowed; use GET" }).to_string();
            let _ = write_json_response(
                &mut stream,
                "405 Method Not Allowed",
                "Allow: GET\r\n",
                b.as_bytes(),
            );
        }
        (_, "/api/node/policy") => {
            let b = serde_json::json!({ "error": "Method not allowed; use POST" }).to_string();
            let _ = write_json_response(
                &mut stream,
                "405 Method Not Allowed",
                "Allow: POST\r\n",
                b.as_bytes(),
            );
        }
        _ => {
            let b = serde_json::json!({
                "error": "Not found",
                "routes": ["GET /api/node/health", "POST /api/node/policy"]
            })
            .to_string();
            let _ = write_json_response(&mut stream, "404 Not Found", "", b.as_bytes());
        }
    }
}

/// Spawns a live node agent HTTP/TCP server on a background thread and returns a [`NodeAgentHandle`].
///
/// Automatically discovers live GPU telemetry (`NVML` / `AMDGPU sysfs`) when available, or serves
/// live OS/NIC/loopback telemetry (`telemetry_backend = "os_only"`) on GPU-less nodes.
pub fn spawn_node_agent(cfg: &NodeAgentConfig) -> Result<NodeAgentHandle> {
    if cfg.node_id.trim().is_empty() {
        return Err(CoreWeirError::Backend(
            "NodeAgentConfig.node_id cannot be empty".to_string(),
        ));
    }
    let os_provider = OsTelemetryProvider::new()?;
    let gpu_provider = discover_telemetry().ok();
    let listener = TcpListener::bind(&cfg.bind_addr)?;
    listener.set_nonblocking(true)?;
    let addr = listener.local_addr()?;

    let state = Arc::new(AgentState {
        node_id: cfg.node_id.trim().to_string(),
        os_provider,
        gpu_provider,
        last_policy: Mutex::new(None),
    });
    let stop = Arc::new(AtomicBool::new(false));
    let stop_flag = Arc::clone(&stop);

    let thread = thread::spawn(move || {
        while !stop_flag.load(Ordering::Acquire) {
            match listener.accept() {
                Ok((stream, _)) => {
                    let _ = stream.set_nonblocking(false);
                    let st = Arc::clone(&state);
                    thread::spawn(move || handle_agent_client(stream, st));
                }
                Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(10));
                }
                Err(_) => break,
            }
        }
    });

    Ok(NodeAgentHandle {
        addr,
        stop,
        thread: Some(thread),
    })
}

/// Runs the CoreWeir node agent server in the foreground until interrupted.
pub fn serve_node_agent(cfg: &NodeAgentConfig) -> Result<()> {
    if cfg.node_id.trim().is_empty() {
        return Err(CoreWeirError::Backend(
            "NodeAgentConfig.node_id cannot be empty".to_string(),
        ));
    }
    let os_provider = OsTelemetryProvider::new()?;
    let gpu_provider = discover_telemetry().ok();
    let listener = TcpListener::bind(&cfg.bind_addr)?;
    let local_addr = listener.local_addr()?;
    let backend_label = gpu_provider
        .as_ref()
        .map_or("os_only", |p| p.backend_name());
    let gpu_count = gpu_provider.as_ref().map_or(0, |p| p.device_count());

    println!(
        "CoreWeir Node Agent '{}' listening on http://{local_addr} | telemetry={backend_label} ({gpu_count} GPU(s))",
        cfg.node_id.trim()
    );
    println!("Routes: GET /api/node/health | POST /api/node/policy");

    let state = Arc::new(AgentState {
        node_id: cfg.node_id.trim().to_string(),
        os_provider,
        gpu_provider,
        last_policy: Mutex::new(None),
    });

    for incoming in listener.incoming() {
        match incoming {
            Ok(stream) => {
                let st = Arc::clone(&state);
                thread::spawn(move || handle_agent_client(stream, st));
            }
            Err(err) => {
                eprintln!("[coreweir-agent] accept error: {err}");
            }
        }
    }
    Ok(())
}

/// Normalizes `"http://host:port/"` or `"host:port"` to bare `"host:port"`.
pub fn normalize_peer_addr(raw: &str) -> Result<String> {
    let trimmed = raw
        .trim()
        .strip_prefix("http://")
        .or_else(|| raw.trim().strip_prefix("https://"))
        .unwrap_or(raw.trim())
        .trim_end_matches('/');
    if trimmed.is_empty() || !trimmed.contains(':') {
        return Err(CoreWeirError::Routing(format!(
            "Invalid peer address '{raw}': expected host:port (e.g. 127.0.0.1:7881)"
        )));
    }
    Ok(trimmed.to_string())
}

fn http_json_exchange(
    peer_addr: &str,
    method: &str,
    path: &str,
    body: Option<&[u8]>,
    timeout: Duration,
) -> Result<(u16, Vec<u8>, f64)> {
    let normalized = normalize_peer_addr(peer_addr)?;
    let sock_addr = normalized
        .to_socket_addrs()
        .map_err(|e| CoreWeirError::Routing(format!("Failed to resolve peer '{normalized}': {e}")))?
        .next()
        .ok_or_else(|| {
            CoreWeirError::Routing(format!("Peer '{normalized}' resolved to no addresses"))
        })?;

    let t0 = Instant::now();
    let mut stream = TcpStream::connect_timeout(&sock_addr, timeout).map_err(|e| {
        CoreWeirError::Routing(format!("Failed to connect to peer '{normalized}': {e}"))
    })?;
    let _ = stream.set_nodelay(true);
    let _ = stream.set_read_timeout(Some(timeout));
    let _ = stream.set_write_timeout(Some(timeout));

    let payload = body.unwrap_or(&[]);
    let req = if body.is_some() {
        format!(
            "{method} {path} HTTP/1.1\r\nHost: {normalized}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            payload.len()
        )
    } else {
        format!("{method} {path} HTTP/1.1\r\nHost: {normalized}\r\nConnection: close\r\n\r\n")
    };
    stream.write_all(req.as_bytes())?;
    if !payload.is_empty() {
        stream.write_all(payload)?;
    }
    stream.flush()?;

    let mut raw = Vec::with_capacity(4096);
    let mut limited = stream.take(MAX_HTTP_RESPONSE_BYTES as u64);
    limited.read_to_end(&mut raw)?;
    let rtt_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let split_pos = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .ok_or_else(|| {
            CoreWeirError::Routing(format!(
                "Malformed HTTP response from peer '{normalized}' (missing header terminator)"
            ))
        })?;
    let header_str = std::str::from_utf8(&raw[..split_pos]).map_err(|e| {
        CoreWeirError::Routing(format!("Non-UTF8 HTTP headers from peer '{normalized}': {e}"))
    })?;
    let status_line = header_str.lines().next().unwrap_or("");
    let status_code = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .ok_or_else(|| {
            CoreWeirError::Routing(format!(
                "Invalid HTTP status line from peer '{normalized}': '{status_line}'"
            ))
        })?;
    let resp_body = raw[split_pos + 4..].to_vec();
    Ok((status_code, resp_body, rtt_ms))
}

/// Polls a remote or local peer node agent via `GET /api/node/health` and measures real TCP RTT.
pub fn poll_peer_node(peer_addr: &str, timeout: Duration) -> Result<PeerNodeReport> {
    let normalized = normalize_peer_addr(peer_addr)?;
    let (status, body, rtt_ms) =
        http_json_exchange(&normalized, "GET", "/api/node/health", None, timeout)?;
    if status != 200 {
        let msg = String::from_utf8_lossy(&body);
        return Err(CoreWeirError::Routing(format!(
            "Peer '{normalized}' returned HTTP {status}: {msg}"
        )));
    }
    let health: NodeHealthPayload = serde_json::from_slice(&body).map_err(|e| {
        CoreWeirError::Routing(format!(
            "Failed to parse health JSON from peer '{normalized}': {e}"
        ))
    })?;
    Ok(PeerNodeReport {
        peer_addr: normalized,
        rtt_ms,
        health,
    })
}

/// Pushes a verified [`NodePolicyDirective`] to a peer node agent via `POST /api/node/policy`.
pub fn push_policy_to_peer(
    peer_addr: &str,
    directive: &NodePolicyDirective,
    timeout: Duration,
) -> Result<NodePolicyAck> {
    let normalized = normalize_peer_addr(peer_addr)?;
    let req_bytes = serde_json::to_vec(directive)
        .map_err(|e| CoreWeirError::Backend(format!("Failed to serialize policy directive: {e}")))?;
    let (status, body, _) = http_json_exchange(
        &normalized,
        "POST",
        "/api/node/policy",
        Some(&req_bytes),
        timeout,
    )?;
    if status != 200 {
        let msg = String::from_utf8_lossy(&body);
        return Err(CoreWeirError::Routing(format!(
            "Peer '{normalized}' rejected policy with HTTP {status}: {msg}"
        )));
    }
    serde_json::from_slice(&body).map_err(|e| {
        CoreWeirError::Routing(format!(
            "Failed to parse policy ack JSON from peer '{normalized}': {e}"
        ))
    })
}

/// Polls all listed TCP peer agents and constructs a real multi-node fabric [`Graph`] and GPU
/// [`Vec<GpuRecord>`] grounded in measured peer RTTs, peer NIC speeds, and peer NVML telemetry.
pub fn poll_and_build_federated_cluster(
    peer_addrs: &[String],
    model: &RiskModel,
    burst: bool,
    timeout: Duration,
) -> Result<FederatedClusterSnapshot> {
    if peer_addrs.is_empty() {
        return Err(CoreWeirError::Routing(
            "peer_addrs must contain at least one peer host:port".to_string(),
        ));
    }

    let mut peers = Vec::with_capacity(peer_addrs.len());
    for addr in peer_addrs {
        peers.push(poll_peer_node(addr, timeout)?);
    }

    let mut graph = Graph::new();
    let src = graph.add_node("Host-Pod");
    let dst = graph.add_node("Fabric-Sink");

    let mut peer_node_ids = Vec::with_capacity(peers.len());
    let mut fleet = Vec::new();
    let mut next_gpu_id = 0usize;

    for (node_idx, peer) in peers.iter().enumerate() {
        let node_label = format!("{}@{}", peer.health.node_id, peer.peer_addr);
        let mid = graph.add_node(node_label);
        peer_node_ids.push(mid);

        // Derive real link capacity from fastest active peer NIC or measured loopback throughput.
        let max_nic_gbps = peer
            .health
            .host
            .nics
            .iter()
            .map(|n| (n.tx_link_bps.max(n.rx_link_bps) as f64) / 1e9)
            .filter(|g| g.is_finite() && *g > 0.0)
            .fold(0.0_f64, f64::max);
        let cap_gbps = if max_nic_gbps > 0.0 {
            max_nic_gbps
        } else {
            peer.health.loopback.throughput_gbps.max(1.0)
        };
        let half_lat_ms = (peer.rtt_ms * 0.5).max(0.01);
        graph.add_edge(src, mid, cap_gbps, half_lat_ms)?;
        graph.add_edge(mid, dst, cap_gbps, half_lat_ms)?;

        // Collect all real GPU telemetry records exposed by this peer.
        for (slot_idx, gpu) in peer.health.gpus.iter().enumerate() {
            let mut rec = GpuRecord::from_measured_telemetry_with_model(
                next_gpu_id,
                &gpu.capabilities,
                &gpu.snapshot,
                &peer.health.host,
                0.0,
                1.0,
                model,
            )?;
            rec.node = node_idx;
            rec.slot = slot_idx;
            rec.name = format!("{}:{}", peer.health.node_id, gpu.capabilities.name);
            fleet.push(rec);
            next_gpu_id += 1;
        }
    }

    // Add inter-peer east-west links when >= 2 peers participate, grounded in measured RTTs.
    for i in 0..peer_node_ids.len() {
        for j in (i + 1)..peer_node_ids.len() {
            let cap = peers[i]
                .health
                .loopback
                .throughput_gbps
                .min(peers[j].health.loopback.throughput_gbps)
                .max(1.0);
            let ew_lat = (0.5 * (peers[i].rtt_ms + peers[j].rtt_ms)).max(0.02);
            graph.add_edge(peer_node_ids[i], peer_node_ids[j], cap, ew_lat)?;
            graph.add_edge(peer_node_ids[j], peer_node_ids[i], cap, ew_lat)?;
        }
    }

    if burst {
        graph.degrade_lowest_latency_lane(src, 0.5)?;
    }

    let total_cap = graph.total_egress_capacity_gbps(src);
    let max_edge = graph.max_egress_edge_capacity_gbps(src);
    let demand_gbps = if burst {
        (max_edge * 1.10).min(total_cap * 0.72).max(1.0)
    } else {
        (max_edge * 0.55).min(total_cap * 0.55).max(1.0)
    };

    Ok(FederatedClusterSnapshot {
        peers,
        graph,
        fleet,
        demand_gbps,
    })
}
