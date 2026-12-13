//! Opt-in loopback-only HTTP/JSON bridge connecting external cooperative workloads
//! (e.g., `python/dual_workload_demo.py`) to the live [`crate::engine::DesktopEngine`] optimizer.
//!
//! Zero external web crates and `#![forbid(unsafe_code)]`; binds strictly to `127.0.0.1`.

use std::collections::HashMap;
use std::io::BufReader;
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use coreweir::_internal::http_util::{
    parse_http_request, validate_same_origin_post, write_http_response, write_json_error,
    HttpParseError,
};
use coreweir::backend::PartitionProfile;
use coreweir::error::{CoreWeirError, Result};
use coreweir::roofline::{CbfDecision, WorkloadRegime};

use crate::engine::{CooperativeWorkloadHandle, DesktopSnapshot, OptimizerMode, TargetSmChoice};
use crate::misuse::PowerTailorMode;

const MAX_BRIDGE_BODY_BYTES: usize = 64 * 1024;
const WORKLOAD_TTL: Duration = Duration::from_secs(15);
const MAX_TRACKED_WORKLOADS: usize = 32;

/// Request body for `POST /api/observe`.
#[derive(Debug, Clone, Deserialize)]
pub struct CoopObserveRequest {
    /// Optional caller identifier for active workload tracking.
    #[serde(default)]
    pub workload_id: Option<String>,
    /// Measured urgent latencies in milliseconds for the observation window.
    #[serde(default)]
    pub latencies_ms: Vec<f64>,
    /// Number of completed urgent operations in the window.
    #[serde(default)]
    pub urgent_ops_completed: u64,
    /// Background progress metric completed in the window.
    #[serde(default)]
    pub bg_progress: f64,
    /// Window energy consumed in Joules (`>= 0.0`).
    #[serde(default)]
    pub energy_j: f64,
    /// Window wall-clock duration in seconds (`> 0.0`).
    pub duration_s: f64,
}

/// Request body for `POST /api/admit`.
#[derive(Debug, Clone, Deserialize)]
pub struct CoopAdmitRequest {
    /// Current queued urgent requests waiting ahead of this launch.
    pub q_waiting: usize,
    /// Current queue wait delay in milliseconds.
    pub queue_delay_ms: f64,
}

/// JSON policy response returned by `GET /api/policy` and `POST /api/observe`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BridgePolicyResponse {
    pub mode: OptimizerMode,
    pub target_sm_choice: TargetSmChoice,
    pub active_profile: Option<PartitionProfile>,
    pub available_profiles: Vec<PartitionProfile>,
    pub regime: Option<WorkloadRegime>,
    pub power_tailor_mode: PowerTailorMode,
    pub recommended_power_cap_w: Option<f64>,
    pub applied_power_cap_w: Option<f64>,
    pub thermal_headroom_c: Option<f64>,
    pub alerts_count: usize,
    pub connected_workloads: usize,
}

/// JSON admission response returned by `POST /api/admit`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BridgeAdmitResponse {
    pub decision: Option<CbfDecision>,
    pub active_profile: Option<PartitionProfile>,
}

struct BridgeState {
    handle: CooperativeWorkloadHandle,
    workloads: Mutex<HashMap<String, Instant>>,
}

impl BridgeState {
    fn record_workload(&self, workload_id: Option<&str>) {
        let now = Instant::now();
        let mut map = self.workloads.lock().unwrap_or_else(|e| e.into_inner());
        map.retain(|_, seen| now.saturating_duration_since(*seen) <= WORKLOAD_TTL);
        if let Some(id) = workload_id.map(str::trim).filter(|s| !s.is_empty()) {
            let key: String = id.chars().take(64).collect();
            if map.len() < MAX_TRACKED_WORKLOADS || map.contains_key(&key) {
                map.insert(key, now);
            }
        }
    }

    fn connected_workloads(&self) -> usize {
        let now = Instant::now();
        let mut map = self.workloads.lock().unwrap_or_else(|e| e.into_inner());
        map.retain(|_, seen| now.saturating_duration_since(*seen) <= WORKLOAD_TTL);
        map.len()
    }

    fn build_policy(&self) -> BridgePolicyResponse {
        let snap = self.handle.snapshot();
        policy_from_snapshot(&snap, self.connected_workloads())
    }
}

fn policy_from_snapshot(
    snap: &DesktopSnapshot,
    connected_workloads: usize,
) -> BridgePolicyResponse {
    BridgePolicyResponse {
        mode: snap.mode,
        target_sm_choice: snap.target_sm_choice,
        active_profile: snap.active_profile.clone(),
        available_profiles: snap.available_profiles.clone(),
        regime: snap.regime,
        power_tailor_mode: snap.power_tailor_mode,
        recommended_power_cap_w: snap.recommended_power_cap_w,
        applied_power_cap_w: snap.applied_power_cap_w,
        thermal_headroom_c: snap.thermal_headroom_c,
        alerts_count: snap.alerts.len(),
        connected_workloads,
    }
}

/// Running loopback HTTP/JSON cooperative optimizer bridge (`127.0.0.1:<port>`).
///
/// Stops and joins its listener thread cleanly on [`Drop`].
pub struct DesktopControlBridge {
    addr: SocketAddr,
    shutdown: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
}

impl DesktopControlBridge {
    /// Starts the loopback bridge bound to `127.0.0.1:<port>` (`port = 0` selects an ephemeral port).
    pub fn start(port: u16, handle: CooperativeWorkloadHandle) -> Result<Self> {
        let listener = TcpListener::bind(("127.0.0.1", port)).map_err(|e| {
            CoreWeirError::Io(format!(
                "Failed to bind desktop control bridge on 127.0.0.1:{port}: {e}"
            ))
        })?;
        let addr = listener.local_addr()?;
        listener.set_nonblocking(true)?;

        let shutdown = Arc::new(AtomicBool::new(false));
        let stop_flag = Arc::clone(&shutdown);
        let state = Arc::new(BridgeState {
            handle,
            workloads: Mutex::new(HashMap::new()),
        });

        let worker = thread::Builder::new()
            .name("coreweir-desktop-bridge".to_string())
            .spawn(move || {
                while !stop_flag.load(Ordering::Acquire) {
                    match listener.accept() {
                        Ok((stream, _)) => {
                            let _ = stream.set_nonblocking(false);
                            handle_bridge_client(stream, &state);
                        }
                        Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                            thread::sleep(Duration::from_millis(15));
                        }
                        Err(_) => {
                            thread::sleep(Duration::from_millis(25));
                        }
                    }
                }
            })
            .map_err(|e| CoreWeirError::Io(format!("Failed to spawn bridge thread: {e}")))?;

        Ok(Self {
            addr,
            shutdown,
            worker: Some(worker),
        })
    }

    /// Bound loopback socket address (`127.0.0.1:<port>`).
    #[must_use]
    pub fn local_addr(&self) -> SocketAddr {
        self.addr
    }
}

impl Drop for DesktopControlBridge {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Release);
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

fn handle_bridge_client(mut stream: TcpStream, state: &BridgeState) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(3)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(3)));

    let req = {
        let mut reader = BufReader::new(&stream);
        match parse_http_request(&mut reader, MAX_BRIDGE_BODY_BYTES) {
            Ok(r) => r,
            Err(err @ HttpParseError::BodyTooLarge { .. }) => {
                write_json_error(&mut stream, "413 Payload Too Large", &err.to_string());
                return;
            }
            Err(_) => return,
        }
    };

    if req.method == "POST" {
        if let Err(reason) = validate_same_origin_post(&req) {
            write_json_error(&mut stream, "403 Forbidden", reason);
            return;
        }
    }

    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/api/policy") => {
            let policy = state.build_policy();
            match serde_json::to_vec(&policy) {
                Ok(bytes) => {
                    let _ = write_http_response(
                        &mut stream,
                        "200 OK",
                        "application/json; charset=utf-8",
                        &bytes,
                    );
                }
                Err(err) => {
                    write_json_error(&mut stream, "500 Internal Server Error", &err.to_string());
                }
            }
        }
        ("POST", "/api/observe") => {
            let parsed: std::result::Result<CoopObserveRequest, _> =
                serde_json::from_slice(&req.body);
            match parsed {
                Ok(obs) => {
                    if !obs.duration_s.is_finite() || obs.duration_s <= 0.0 {
                        write_json_error(
                            &mut stream,
                            "400 Bad Request",
                            "duration_s must be finite and > 0",
                        );
                        return;
                    }
                    match state.handle.report_window_metrics(
                        obs.latencies_ms,
                        obs.urgent_ops_completed,
                        obs.bg_progress,
                        obs.energy_j,
                        obs.duration_s,
                    ) {
                        Ok(()) => {
                            state.record_workload(obs.workload_id.as_deref());
                            let policy = state.build_policy();
                            if let Ok(bytes) = serde_json::to_vec(&policy) {
                                let _ = write_http_response(
                                    &mut stream,
                                    "200 OK",
                                    "application/json; charset=utf-8",
                                    &bytes,
                                );
                            }
                        }
                        Err(err) => write_json_error(&mut stream, "400 Bad Request", &err.to_string()),
                    }
                }
                Err(err) => write_json_error(
                    &mut stream,
                    "400 Bad Request",
                    &format!("Invalid /api/observe JSON body: {err}"),
                ),
            }
        }
        ("POST", "/api/admit") => {
            let parsed: std::result::Result<CoopAdmitRequest, _> =
                serde_json::from_slice(&req.body);
            match parsed {
                Ok(admit) => {
                    match state
                        .handle
                        .admit_urgent_launch(admit.q_waiting, admit.queue_delay_ms)
                    {
                        Ok(decision) => {
                            let resp = BridgeAdmitResponse {
                                decision,
                                active_profile: state.handle.active_partition(),
                            };
                            if let Ok(bytes) = serde_json::to_vec(&resp) {
                                let _ = write_http_response(
                                    &mut stream,
                                    "200 OK",
                                    "application/json; charset=utf-8",
                                    &bytes,
                                );
                            }
                        }
                        Err(err) => write_json_error(&mut stream, "400 Bad Request", &err.to_string()),
                    }
                }
                Err(err) => write_json_error(
                    &mut stream,
                    "400 Bad Request",
                    &format!("Invalid /api/admit JSON body: {err}"),
                ),
            }
        }
        _ => write_json_error(&mut stream, "404 Not Found", "Unknown desktop bridge route"),
    }
}
