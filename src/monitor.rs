//! Lightweight pure-Rust HTTP + Server-Sent Events (SSE) monitoring server.
//!
//! Serves an embedded interactive dashboard (`assets/dashboard.html`) over
//! `std::net::TcpListener` with zero external web framework dependencies.
//! Loopback (`127.0.0.1:7878`) is the default bind address.

#[cfg(feature = "driver")]
use std::collections::BTreeSet;
#[cfg(any(feature = "driver", test))]
use std::fs;
#[cfg(any(feature = "driver", test))]
use std::io::{BufReader, Write};
#[cfg(any(feature = "driver", test))]
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
#[cfg(feature = "driver")]
use std::sync::atomic::AtomicBool;
#[cfg(any(feature = "driver", test))]
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
#[cfg(any(feature = "driver", test))]
use std::sync::{Condvar, Mutex};
#[cfg(any(feature = "driver", test))]
use std::thread;
#[cfg(any(feature = "driver", test))]
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

#[cfg(any(feature = "driver", test))]
use crate::_internal::http_util::{
    epoch_ms, parse_http_request, validate_same_origin_post, write_http_response, write_json_error,
    write_json_error_with_headers, HttpParseError,
};

#[cfg(any(feature = "driver", test))]
use crate::backend::DeviceCapabilities;
use crate::error::{CoreWeirError, Result};
#[cfg(any(feature = "driver", test))]
use crate::nvml::{GpuProcessInfo, GpuSnapshot};
#[cfg(feature = "driver")]
use crate::telemetry::discover_telemetry;
#[cfg(any(feature = "driver", test))]
use crate::telemetry::TelemetryProvider;

#[cfg(any(feature = "driver", test))]
const DASHBOARD_HTML: &str = include_str!("../assets/dashboard.html");
#[cfg(any(feature = "driver", test))]
const MAX_BODY_BYTES: usize = 64 * 1024;
#[cfg(feature = "driver")]
const MAX_CONCURRENT_HTTP_CLIENTS: usize = 64;

/// Configuration for [`serve_monitor`].
#[derive(Debug, Clone)]
pub struct MonitorConfig {
    /// Local socket address to bind (default `"127.0.0.1:7878"`).
    pub bind_addr: String,
    /// SSE telemetry push interval in milliseconds (clamped to `200..=10_000`).
    pub interval_ms: u64,
    /// CUDA/telemetry device ordinal to probe (default `0`).
    pub device_index: i32,
    /// Path to an optional RTX 5080 benchmark JSON report served at `GET /api/bench`.
    pub bench_json_path: PathBuf,
}

impl Default for MonitorConfig {
    fn default() -> Self {
        Self {
            bind_addr: "127.0.0.1:7878".to_string(),
            interval_ms: 1000,
            device_index: 0,
            bench_json_path: PathBuf::from("outputs/rtx5080_silicon_bench.json"),
        }
    }
}

#[cfg(any(feature = "driver", test))]
#[derive(Debug, Clone, Serialize)]
struct DeviceTelemetryFrame {
    capabilities: DeviceCapabilities,
    snapshot: GpuSnapshot,
    thermal_headroom_c: Option<f64>,
    is_thermal_throttled: bool,
    is_power_throttled: bool,
    soh_score: Option<f64>,
    regime_hint: &'static str,
    #[serde(flatten)]
    process_reading: ProcessReading,
}

#[cfg(any(feature = "driver", test))]
#[derive(Debug, Clone, Serialize)]
struct ProcessReading {
    processes: Option<Vec<GpuProcessInfo>>,
    process_error: Option<String>,
}

#[cfg(any(feature = "driver", test))]
#[derive(Debug, Clone, Serialize)]
struct MonitorSnapshotPayload {
    version: &'static str,
    backend: &'static str,
    interval_ms: u64,
    timestamp_ms: u64,
    uptime_s: f64,
    has_bench_json: bool,
    pub cluster_enabled: bool,
    pub monitored_device_index: i32,
    devices: Vec<DeviceTelemetryFrame>,
}

/// Optional cluster/fabric handler injected by `coreweir-cluster`.
pub trait ClusterMonitorHandler: Send + Sync {
    /// Handles `POST /api/plan` and returns serialized JSON bytes.
    fn handle_plan(&self, body: &[u8]) -> Result<Vec<u8>>;
    /// Handles `POST /api/hierarchy` and returns serialized JSON bytes.
    fn handle_hierarchy(&self, body: &[u8]) -> Result<Vec<u8>>;
}

/// Request payload for `POST /api/slice`.
#[derive(Debug, Clone, Deserialize)]
pub struct SliceRequest {
    /// Whether hardware SM slicing is active (`true`) or unpartitioned shared (`false`).
    pub enabled: bool,
    /// Optional urgent SM target (defaults to `16` when omitted).
    #[serde(default)]
    pub urgent_sms: Option<i32>,
}

/// Request payload for `POST /api/power-cap`.
#[derive(Debug, Clone, Deserialize)]
pub struct PowerCapRequest {
    /// Optional GPU index (defaults to `0` when omitted).
    #[serde(default)]
    pub device_index: Option<u32>,
    /// Target board power management limit in Watts (`> 0` and within device hardware bounds).
    pub watts: f64,
}

/// Live `%smid` residency frame emitted by `GET /api/smid` and `POST /api/slice`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SmidFrame {
    /// Unix epoch timestamp in milliseconds.
    pub timestamp_ms: u64,
    /// Whether hardware Green Context SM slicing is currently enabled.
    pub slice_enabled: bool,
    /// Target urgent SM count when slicing is enabled.
    pub urgent_sms_target: i32,
    /// Total SMs on the monitored device.
    pub total_sms: i32,
    /// Hardware `%smid`s observed on the urgent stream.
    pub urgent_smids: Vec<i32>,
    /// Hardware `%smid`s observed on the background stream.
    pub bg_smids: Vec<i32>,
    /// Intersection `urgent_smids ∩ bg_smids` (non-empty when colliding).
    pub collision_smids: Vec<i32>,
    /// `true` iff `urgent_smids` and `bg_smids` are non-empty and pairwise disjoint.
    pub disjoint: bool,
    /// Probe source identifier (`"cuda_driver_smid_probe"`).
    pub probe_source: String,
}

#[cfg(any(feature = "driver", test))]
#[derive(Debug, Clone)]
struct SliceControlState {
    enabled: bool,
    urgent_sms: i32,
    target_seq: u64,
}

#[cfg(any(feature = "driver", test))]
#[derive(Debug, Clone)]
struct SmidFrameState {
    frame: Option<SmidFrame>,
    error: Option<String>,
    applied_seq: u64,
}

#[cfg(any(feature = "driver", test))]
struct SmidCoordinator {
    control: Mutex<SliceControlState>,
    ctrl_cv: Condvar,
    frame_state: Mutex<SmidFrameState>,
    frame_cv: Condvar,
    active_sse_clients: AtomicUsize,
    #[cfg(feature = "driver")]
    shutdown: AtomicBool,
}

#[cfg(any(feature = "driver", test))]
struct SmidClientGuard<'a>(&'a SmidCoordinator);

#[cfg(any(feature = "driver", test))]
impl Drop for SmidClientGuard<'_> {
    fn drop(&mut self) {
        self.0.active_sse_clients.fetch_sub(1, Ordering::AcqRel);
    }
}

#[cfg(any(feature = "driver", test))]
fn snap_urgent_sms(requested: i32, total_sms: i32, min_part: i32, align: i32) -> i32 {
    let total = total_sms.max(1);
    let min_p = min_part.max(1);
    let step = align.max(min_p).max(1);
    let max_u = (total - min_p).max(min_p);
    let clamped = requested.clamp(min_p, max_u);
    let snapped = ((clamped / step) * step).max(min_p);
    if total - snapped >= min_p {
        snapped
    } else {
        min_p
    }
}

#[cfg(any(feature = "driver", test))]
impl SmidCoordinator {
    fn new(total_sms: i32, min_part: i32, align_sms: i32) -> Result<Self> {
        if total_sms <= 0 {
            return Err(CoreWeirError::Backend(
                "SmidCoordinator requires total_sms > 0".to_string(),
            ));
        }
        let default_target = if min_part > 0 && total_sms > min_part {
            let step = align_sms.max(min_part).max(1);
            let clamped = 16.clamp(min_part, (total_sms - min_part).max(min_part));
            let snapped = ((clamped / step) * step).max(min_part);
            if total_sms - snapped >= min_part {
                snapped
            } else {
                min_part
            }
        } else {
            total_sms
        };
        Ok(Self {
            control: Mutex::new(SliceControlState {
                enabled: false,
                urgent_sms: default_target,
                target_seq: 0,
            }),
            ctrl_cv: Condvar::new(),
            frame_state: Mutex::new(SmidFrameState {
                frame: None,
                error: None,
                applied_seq: 0,
            }),
            frame_cv: Condvar::new(),
            active_sse_clients: AtomicUsize::new(0),
            #[cfg(feature = "driver")]
            shutdown: AtomicBool::new(false),
        })
    }

    fn set_slice(&self, req: SliceRequest) -> Result<SmidFrame> {
        let desired_u = req.urgent_sms.unwrap_or(16).max(1);
        let seq = {
            let mut ctrl = self.control.lock().unwrap_or_else(|e| e.into_inner());
            ctrl.enabled = req.enabled;
            ctrl.urgent_sms = desired_u;
            ctrl.target_seq = ctrl.target_seq.wrapping_add(1);
            ctrl.target_seq
        };

        self.ctrl_cv.notify_all();

        let deadline = Instant::now() + Duration::from_millis(1000);
        let mut fs = self.frame_state.lock().unwrap_or_else(|e| e.into_inner());
        while (fs.applied_seq.wrapping_sub(seq) as i64) < 0 {
            let rem = deadline.saturating_duration_since(Instant::now());
            if rem.is_zero() {
                break;
            }
            let (guard, timeout) = self
                .frame_cv
                .wait_timeout(fs, rem)
                .unwrap_or_else(|e| e.into_inner());
            fs = guard;
            if timeout.timed_out() {
                break;
            }
        }

        if let Some(err) = &fs.error {
            return Err(CoreWeirError::Backend(err.clone()));
        }
        if (fs.applied_seq.wrapping_sub(seq) as i64) < 0 {
            return Err(CoreWeirError::Backend(
                "Timed out waiting for live SMID probe worker".to_string(),
            ));
        }
        fs.frame.clone().ok_or_else(|| {
            CoreWeirError::Backend("SMID probe worker produced no live frame".to_string())
        })
    }

    fn current_state(&self) -> (Option<SmidFrame>, Option<String>) {
        let fs = self.frame_state.lock().unwrap_or_else(|e| e.into_inner());
        (fs.frame.clone(), fs.error.clone())
    }
}

#[cfg(any(feature = "driver", test))]
struct MonitorState {
    provider: Arc<dyn TelemetryProvider>,
    cluster: Option<Arc<dyn ClusterMonitorHandler>>,
    smid: Arc<SmidCoordinator>,
    interval_ms: u64,
    monitored_device_index: i32,
    bench_json_path: PathBuf,
    started_at: Instant,
    process_cache: Mutex<std::collections::BTreeMap<u32, (Instant, ProcessReading)>>,
}

#[cfg(any(feature = "driver", test))]
impl MonitorState {
    fn read_processes(&self, device: u32) -> ProcessReading {
        // NVML advances its utilization sampling cursor on each query.
        // Release the cache mutex before performing the blocking NVML ioctl.
        let min_age = Duration::from_millis(self.interval_ms.max(1000));
        {
            let cache = self.process_cache.lock().unwrap_or_else(|e| e.into_inner());
            if let Some((sampled_at, reading)) = cache.get(&device) {
                if sampled_at.elapsed() < min_age {
                    return reading.clone();
                }
            }
        }
        let reading = match self.provider.running_processes(device) {
            Ok(processes) => ProcessReading {
                processes: Some(processes),
                process_error: None,
            },
            Err(error) => ProcessReading {
                processes: None,
                process_error: Some(error.to_string()),
            },
        };
        let mut cache = self.process_cache.lock().unwrap_or_else(|e| e.into_inner());
        cache.insert(device, (Instant::now(), reading.clone()));
        reading
    }
}

#[cfg(any(feature = "driver", test))]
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

#[cfg(any(feature = "driver", test))]
fn build_snapshot_payload(state: &MonitorState) -> Result<MonitorSnapshotPayload> {
    let uptime_s = state.started_at.elapsed().as_secs_f64();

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
            process_reading: state.read_processes(idx),
        });
    }

    Ok(MonitorSnapshotPayload {
        version: env!("CARGO_PKG_VERSION"),
        backend: state.provider.backend_name(),
        interval_ms: state.interval_ms,
        timestamp_ms: epoch_ms(),
        uptime_s,
        has_bench_json: state.bench_json_path.is_file(),
        cluster_enabled: state.cluster.is_some(),
        monitored_device_index: state.monitored_device_index,
        devices,
    })
}

#[cfg(any(feature = "driver", test))]
fn write_cluster_unavailable(stream: &mut TcpStream) {
    let body = serde_json::json!({
        "error": "Cluster & fabric control lives in coreweir-cluster; run `cargo run -p coreweir-cluster -- monitor`",
    })
    .to_string();
    let _ = write_http_response(
        stream,
        "501 Not Implemented",
        "application/json; charset=utf-8",
        body.as_bytes(),
    );
}

#[cfg(any(feature = "driver", test))]
fn map_cluster_error_status(err: &CoreWeirError) -> &'static str {
    match err {
        CoreWeirError::TelemetryUnavailable(_)
        | CoreWeirError::Nvml(_)
        | CoreWeirError::Cuda { .. }
        | CoreWeirError::Backend(_) => "503 Service Unavailable",
        _ => "400 Bad Request",
    }
}

#[cfg(any(feature = "driver", test))]
fn handle_client(mut stream: TcpStream, state: Arc<MonitorState>) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(10)));

    let req = {
        let mut reader = BufReader::new(&stream);
        match parse_http_request(&mut reader, MAX_BODY_BYTES) {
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
        ("GET", "/api/smid") => {
            let headers = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\nConnection: keep-alive\r\nX-Accel-Buffering: no\r\n\r\n";
            if stream.write_all(headers.as_bytes()).is_err() || stream.flush().is_err() {
                return;
            }
            state.smid.active_sse_clients.fetch_add(1, Ordering::AcqRel);
            let _guard = SmidClientGuard(&state.smid);
            state.smid.ctrl_cv.notify_all();

            let smid_tick = Duration::from_millis(state.interval_ms.min(500));
            loop {
                let (frame_opt, err_opt) = state.smid.current_state();
                if let Some(err_msg) = err_opt {
                    let msg = serde_json::json!({
                        "error": err_msg,
                        "status": "unavailable",
                    })
                    .to_string();
                    let sse = format!("event: error\ndata: {msg}\n\n");
                    if stream.write_all(sse.as_bytes()).is_err() || stream.flush().is_err() {
                        break;
                    }
                } else if let Some(frame) = frame_opt {
                    match serde_json::to_string(&frame) {
                        Ok(json) => {
                            let sse = format!("event: smid\ndata: {json}\n\n");
                            if stream.write_all(sse.as_bytes()).is_err() || stream.flush().is_err() {
                                break;
                            }
                        }
                        Err(_) => break,
                    }
                }
                let fs = state.smid.frame_state.lock().unwrap_or_else(|e| e.into_inner());
                let _ = state.smid.frame_cv.wait_timeout(fs, smid_tick);
            }
        }
        ("POST", "/api/slice") => {
            let parsed: std::result::Result<SliceRequest, _> = serde_json::from_slice(&req.body);
            match parsed {
                Ok(slice_req) => match state.smid.set_slice(slice_req) {
                    Ok(frame) => match serde_json::to_vec(&frame) {
                        Ok(bytes) => {
                            let _ = write_http_response(
                                &mut stream,
                                "200 OK",
                                "application/json; charset=utf-8",
                                &bytes,
                            );
                        }
                        Err(err) => {
                            write_json_error(&mut stream, "500 Internal Server Error", &err.to_string())
                        }
                    },
                    Err(err) => {
                        let body = serde_json::json!({
                            "error": err.to_string(),
                            "status": "unavailable",
                        })
                        .to_string();
                        let _ = write_http_response(
                            &mut stream,
                            "503 Service Unavailable",
                            "application/json; charset=utf-8",
                            body.as_bytes(),
                        );
                    }
                },
                Err(err) => write_json_error(
                    &mut stream,
                    "400 Bad Request",
                    &format!("Invalid /api/slice JSON body: {err}"),
                ),
            }
        }
        ("POST", "/api/power-cap") => {
            let parsed: std::result::Result<PowerCapRequest, _> = serde_json::from_slice(&req.body);
            match parsed {
                Ok(cap_req) => {
                    let default_dev = state.monitored_device_index.max(0) as u32;
                    let dev_idx = cap_req.device_index.unwrap_or(default_dev);
                    if !cap_req.watts.is_finite() || cap_req.watts <= 0.0 {
                        write_json_error(
                            &mut stream,
                            "400 Bad Request",
                            &format!("watts must be finite and > 0, got {}", cap_req.watts),
                        );
                        return;
                    }
                    let count = state.provider.device_count();
                    if dev_idx >= count {
                        write_json_error(
                            &mut stream,
                            "400 Bad Request",
                            &format!("device_index {dev_idx} out of range (visible devices: {count})"),
                        );
                        return;
                    }
                    if let Ok(Some((min_w, max_w))) = state.provider.power_limit_bounds_w(dev_idx) {
                        if cap_req.watts < min_w || cap_req.watts > max_w {
                            write_json_error(
                                &mut stream,
                                "400 Bad Request",
                                &format!(
                                    "watts {:.1} outside hardware bounds [{:.1}, {:.1}] W",
                                    cap_req.watts, min_w, max_w
                                ),
                            );
                            return;
                        }
                    }
                    match state.provider.set_power_limit_w(dev_idx, cap_req.watts) {
                        Ok(applied) => {
                            let msg = if applied {
                                format!("Applied {:.1} W power cap on GPU {dev_idx}", cap_req.watts)
                            } else {
                                format!(
                                    "Hardware power cap write unsupported or requires elevated/admin privileges on GPU {dev_idx}"
                                )
                            };
                            let snap = state.provider.snapshot(dev_idx).ok();
                            let body = serde_json::json!({
                                "applied": applied,
                                "device_index": dev_idx,
                                "watts": cap_req.watts,
                                "message": msg,
                                "active_limit_w": snap.and_then(|s| s.power_limit_w),
                            })
                            .to_string();
                            let _ = write_http_response(
                                &mut stream,
                                "200 OK",
                                "application/json; charset=utf-8",
                                body.as_bytes(),
                            );
                        }
                        Err(err) => write_json_error(
                            &mut stream,
                            "503 Service Unavailable",
                            &format!("Failed to set power cap on GPU {dev_idx}: {err}"),
                        ),
                    }
                }
                Err(err) => write_json_error(
                    &mut stream,
                    "400 Bad Request",
                    &format!("Invalid /api/power-cap JSON body: {err}"),
                ),
            }
        }
        ("GET", "/api/bench") => {
            if !state.bench_json_path.is_file() {
                write_json_error(
                    &mut stream,
                    "404 Not Found",
                    &format!(
                        "Benchmark JSON not found at {}. Run `coreweir bench` first.",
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
        ("POST", "/api/plan") => match &state.cluster {
            Some(cluster) => match cluster.handle_plan(&req.body) {
                Ok(bytes) => {
                    let _ = write_http_response(
                        &mut stream,
                        "200 OK",
                        "application/json; charset=utf-8",
                        &bytes,
                    );
                }
                Err(err) => write_json_error(&mut stream, map_cluster_error_status(&err), &err.to_string()),
            },
            None => write_cluster_unavailable(&mut stream),
        },
        ("POST", "/api/hierarchy") => match &state.cluster {
            Some(cluster) => match cluster.handle_hierarchy(&req.body) {
                Ok(bytes) => {
                    let _ = write_http_response(
                        &mut stream,
                        "200 OK",
                        "application/json; charset=utf-8",
                        &bytes,
                    );
                }
                Err(err) => write_json_error(&mut stream, map_cluster_error_status(&err), &err.to_string()),
            },
            None => write_cluster_unavailable(&mut stream),
        },
        _ => {
            let allowed = match req.path.as_str() {
                "/" | "/index.html" | "/api/snapshot" | "/api/stream" | "/api/smid" | "/api/bench" => {
                    Some("GET")
                }
                "/api/slice" | "/api/power-cap" | "/api/plan" | "/api/hierarchy" => Some("POST"),
                _ => None,
            };
            if let Some(allow) = allowed {
                write_json_error_with_headers(
                    &mut stream,
                    "405 Method Not Allowed",
                    &format!("Allow: {allow}\r\n"),
                    &format!(
                        "Method {} not allowed for {}; use {allow}.",
                        req.method, req.path
                    ),
                );
            } else {
                write_json_error(
                    &mut stream,
                    "404 Not Found",
                    &format!(
                        "Unknown monitor route '{}'. Valid endpoints: GET /, GET /api/snapshot, GET /api/stream, GET /api/smid, GET /api/bench, POST /api/slice, POST /api/power-cap, POST /api/plan, POST /api/hierarchy",
                        req.path
                    ),
                );
            }
        }
    }
}

/// Starts the blocking HTTP + SSE monitor server until interrupted.
pub fn serve_monitor(cfg: &MonitorConfig) -> Result<()> {
    serve_monitor_with_cluster(cfg, None)
}

/// Starts the blocking HTTP + SSE monitor server with an optional [`ClusterMonitorHandler`]
/// backing `POST /api/plan` and `POST /api/hierarchy`.
pub fn serve_monitor_with_cluster(
    cfg: &MonitorConfig,
    cluster: Option<Arc<dyn ClusterMonitorHandler>>,
) -> Result<()> {
    if cfg.device_index < 0 {
        return Err(CoreWeirError::Backend(format!(
            "device_index must be >= 0 (got {})",
            cfg.device_index
        )));
    }
    #[cfg(not(feature = "driver"))]
    {
        let _ = cluster;
        return Err(CoreWeirError::Backend(
            "Live GPU SMID monitor requires the `driver` feature".to_string(),
        ));
    }

    #[cfg(feature = "driver")]
    {
        let interval_ms = cfg.interval_ms.clamp(200, 10_000);
        let provider = discover_telemetry()?;
        let dev_u32 = cfg.device_index as u32;
        if dev_u32 >= provider.device_count() {
            return Err(CoreWeirError::Backend(format!(
                "Monitor device_index {} out of range (telemetry reports {} device(s))",
                cfg.device_index,
                provider.device_count()
            )));
        }
        let caps = provider.device_capabilities(dev_u32)?;
        let prober = LiveSmidProber::new(cfg.device_index)?;
        let info = prober.ctx.sm_info().clone();
        let dev_total_sms = if caps.total_compute_units > 0 {
            caps.total_compute_units as i32
        } else {
            info.total_sms
        };
        if dev_total_sms <= 0 {
            return Err(CoreWeirError::Backend(format!(
                "Device {} reported 0 compute units; cannot start monitor",
                cfg.device_index
            )));
        }
        let dev_min_part = (caps.min_partition_size as i32).max(info.min_partition_size);
        let dev_align = (caps.partition_alignment as i32).max(info.coscheduled_alignment);

        let listener = TcpListener::bind(&cfg.bind_addr).map_err(|e| {
            CoreWeirError::Io(format!("Failed to bind monitor on {}: {e}", cfg.bind_addr))
        })?;
        let local_addr = listener.local_addr().map_err(|e| CoreWeirError::Io(e.to_string()))?;

        let smid = Arc::new(SmidCoordinator::new(
            dev_total_sms,
            dev_min_part,
            dev_align,
        )?);
        let worker_smid = Arc::clone(&smid);
        let worker_cadence = Duration::from_millis(interval_ms.min(500));
        let _probe_worker = thread::Builder::new()
            .name("coreweir-smid-probe".to_string())
            .spawn(move || run_smid_probe_worker(worker_smid, prober, worker_cadence));

        let state = Arc::new(MonitorState {
            provider,
            cluster,
            smid,
            interval_ms,
            monitored_device_index: cfg.device_index,
            bench_json_path: cfg.bench_json_path.clone(),
            started_at: Instant::now(),
            process_cache: Mutex::default(),
        });

        let cluster_status = if state.cluster.is_some() {
            "cluster=enabled"
        } else {
            "cluster=disabled; use coreweir-cluster -- monitor to enable Tab 3"
        };
        println!(
            "CoreWeir Monitor listening on http://{local_addr} | telemetry={} ({} device(s), device={}) | tick={} ms | {cluster_status}",
            state.provider.backend_name(),
            state.provider.device_count(),
            cfg.device_index,
            state.interval_ms
        );
        if state.bench_json_path.is_file() {
            println!("Benchmark dataset loaded: {}", state.bench_json_path.display());
        } else {
            println!(
                "Benchmark dataset not found at {} (pass --bench-json <path> to load one).",
                state.bench_json_path.display()
            );
        }
        println!("Press Ctrl+C to stop.");

        struct ActiveClientGuard(Arc<AtomicUsize>);
        impl Drop for ActiveClientGuard {
            fn drop(&mut self) {
                self.0.fetch_sub(1, Ordering::AcqRel);
            }
        }
        let active_clients = Arc::new(AtomicUsize::new(0));

        for incoming in listener.incoming() {
            match incoming {
                Ok(mut stream) => {
                    let prev = active_clients.fetch_add(1, Ordering::AcqRel);
                    if prev >= MAX_CONCURRENT_HTTP_CLIENTS {
                        active_clients.fetch_sub(1, Ordering::AcqRel);
                        write_json_error(
                            &mut stream,
                            "503 Service Unavailable",
                            "Too many concurrent monitor connections",
                        );
                        continue;
                    }
                    let st = Arc::clone(&state);
                    let guard = ActiveClientGuard(Arc::clone(&active_clients));
                    if thread::Builder::new()
                        .name("coreweir-http".to_string())
                        .spawn(move || {
                            let _client_guard = guard;
                            handle_client(stream, st);
                        })
                        .is_err()
                    {
                        // Guard drops automatically here and decrements `active_clients`.
                    }
                }
                Err(err) => {
                    eprintln!("Monitor accept error: {err}");
                }
            }
        }

        state.smid.shutdown.store(true, Ordering::Release);
        state.smid.ctrl_cv.notify_all();
        Ok(())
    }
}

#[cfg(feature = "driver")]
struct LiveSmidProber {
    ctx: crate::cuda_driver::DriverContext,
    u_unpart: crate::cuda_driver::DriverStream,
    b_unpart: crate::cuda_driver::DriverStream,
    u_buf: crate::cuda_driver::DriverBuffer,
    b_buf: crate::cuda_driver::DriverBuffer,
    cached_split: Option<(i32, crate::cuda_driver::DriverGreenSplit)>,
}

#[cfg(feature = "driver")]
impl LiveSmidProber {
    fn new(device_index: i32) -> Result<Self> {
        let drv = crate::cuda_driver::CudaDriver::load()?;
        let count = drv.device_count()?;
        if count <= 0 {
            return Err(CoreWeirError::Cuda {
                code: -5,
                message: "No NVIDIA CUDA devices detected for live SMID prober".to_string(),
            });
        }
        if device_index < 0 || device_index >= count {
            return Err(CoreWeirError::Cuda {
                code: -1,
                message: format!(
                    "Requested device_index {device_index} out of range (detected {count} device(s))"
                ),
            });
        }
        let ctx = drv.open_context(device_index)?;
        if ctx.sm_info().total_sms <= 0 {
            return Err(CoreWeirError::Cuda {
                code: -3,
                message: format!("CUDA device {device_index} reported 0 SMs"),
            });
        }
        let meta = ctx.meta().clone();
        let (u_unpart, b_unpart) = if meta.supports_green_ctx {
            (ctx.create_stream()?, ctx.create_stream()?)
        } else {
            let u = ctx
                .create_stream_with_priority(meta.stream_priority_greatest)
                .or_else(|_| ctx.create_stream())?;
            let b = ctx
                .create_stream_with_priority(meta.stream_priority_least)
                .or_else(|_| ctx.create_stream())?;
            (u, b)
        };
        let u_buf = ctx.alloc_i32(256)?;
        let b_buf = ctx.alloc_i32(256)?;
        Ok(Self {
            ctx,
            u_unpart,
            b_unpart,
            u_buf,
            b_buf,
            cached_split: None,
        })
    }

    fn probe(&mut self, enabled: bool, urgent_target: i32) -> Result<SmidFrame> {
        let total = self.ctx.sm_info().total_sms;
        if total <= 0 {
            return Err(CoreWeirError::Cuda {
                code: -3,
                message: "CUDA device reported 0 SMs during probe".to_string(),
            });
        }
        let min_p = self.ctx.sm_info().min_partition_size.max(1);
        let align = self.ctx.sm_info().coscheduled_alignment.max(1);
        let supports_green_ctx = self.ctx.meta().supports_green_ctx;

        if enabled && !supports_green_ctx {
            return Err(CoreWeirError::Cuda {
                code: -5,
                message: "Hardware Green Context SM slicing is unsupported on this GPU/driver"
                    .to_string(),
            });
        }

        let snapped = if supports_green_ctx {
            snap_urgent_sms(urgent_target, total, min_p, align)
        } else {
            total
        };

        let (u_set, b_set): (BTreeSet<i32>, BTreeSet<i32>) = if enabled {
            let need_rebuild = match &self.cached_split {
                Some((prev_u, sp)) => *prev_u != snapped || sp.is_closed(),
                None => true,
            };
            if need_rebuild {
                self.cached_split = None;
                let sp = self.ctx.create_green_split(
                    snapped,
                    false,
                    self.ctx.meta().supports_balanced_wq,
                )?;
                self.cached_split = Some((snapped, sp));
            }
            let (_, sp) = self.cached_split.as_ref().expect("cached_split initialized");
            self.ctx.probe_pair_sm_ids(
                sp.urgent_stream_ref()?,
                sp.background_stream_ref()?,
                &mut self.u_buf,
                &mut self.b_buf,
                256,
                2_000_000,
            )?
        } else {
            self.ctx.probe_pair_sm_ids(
                self.u_unpart.stream_ref(),
                self.b_unpart.stream_ref(),
                &mut self.u_buf,
                &mut self.b_buf,
                256,
                2_000_000,
            )?
        };

        let collision_smids: Vec<i32> = u_set.intersection(&b_set).copied().collect();
        let disjoint = !u_set.is_empty() && !b_set.is_empty() && collision_smids.is_empty();
        Ok(SmidFrame {
            timestamp_ms: epoch_ms(),
            slice_enabled: enabled,
            urgent_sms_target: snapped,
            total_sms: total,
            urgent_smids: u_set.into_iter().collect(),
            bg_smids: b_set.into_iter().collect(),
            collision_smids,
            disjoint,
            probe_source: "cuda_driver_smid_probe".to_string(),
        })
    }
}

#[cfg(feature = "driver")]
fn run_smid_probe_worker(
    smid: Arc<SmidCoordinator>,
    mut live: LiveSmidProber,
    cadence: Duration,
) {
    loop {
        if smid.shutdown.load(Ordering::Acquire) {
            break;
        }
        let (enabled, urgent_sms, seq) = {
            let ctrl = smid.control.lock().unwrap_or_else(|e| e.into_inner());
            (ctrl.enabled, ctrl.urgent_sms, ctrl.target_seq)
        };

        let probe_res = live.probe(enabled, urgent_sms);
        {
            let mut fs = smid.frame_state.lock().unwrap_or_else(|e| e.into_inner());
            match probe_res {
                Ok(frame) => {
                    fs.frame = Some(frame);
                    fs.error = None;
                }
                Err(err) => {
                    fs.frame = None;
                    fs.error = Some(err.to_string());
                }
            }
            fs.applied_seq = seq;
            smid.frame_cv.notify_all();
        }

        let mut ctrl = smid.control.lock().unwrap_or_else(|e| e.into_inner());
        while !smid.shutdown.load(Ordering::Acquire) && ctrl.target_seq == seq {
            if smid.active_sse_clients.load(Ordering::Acquire) > 0 {
                let (next, timeout) = smid
                    .ctrl_cv
                    .wait_timeout(ctrl, cadence)
                    .unwrap_or_else(|e| e.into_inner());
                ctrl = next;
                if timeout.timed_out() {
                    break;
                }
            } else {
                ctrl = smid.ctrl_cv.wait(ctrl).unwrap_or_else(|e| e.into_inner());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Cursor, Read};

    #[test]
    fn http_request_parser_extracts_method_path_and_body() {
        let raw = b"POST /api/plan?debug=1 HTTP/1.1\r\nHost: 127.0.0.1:7878\r\nContent-Length: 14\r\n\r\n{\"burst\":true}";
        let mut cursor = Cursor::new(&raw[..]);
        let req = parse_http_request(&mut cursor, MAX_BODY_BYTES).expect("request must parse");
        assert_eq!(req.method, "POST");
        assert_eq!(req.path, "/api/plan");
        assert_eq!(req.body, br#"{"burst":true}"#);
    }

    struct StubCluster {
        fail_503: bool,
    }

    impl ClusterMonitorHandler for StubCluster {
        fn handle_plan(&self, _body: &[u8]) -> Result<Vec<u8>> {
            if self.fail_503 {
                Err(CoreWeirError::TelemetryUnavailable("no live GPU".to_string()))
            } else {
                Ok(br#"{"ok":"plan"}"#.to_vec())
            }
        }

        fn handle_hierarchy(&self, _body: &[u8]) -> Result<Vec<u8>> {
            if self.fail_503 {
                Err(CoreWeirError::TelemetryUnavailable("no live GPU".to_string()))
            } else {
                Ok(br#"{"ok":"hierarchy"}"#.to_vec())
            }
        }
    }

    struct UnavailableTelemetryProvider;

    impl TelemetryProvider for UnavailableTelemetryProvider {
        fn backend_name(&self) -> &'static str {
            "unavailable"
        }

        fn device_count(&self) -> u32 {
            0
        }

        fn device_capabilities(&self, device_index: u32) -> Result<DeviceCapabilities> {
            Err(CoreWeirError::TelemetryUnavailable(format!(
                "device {device_index} unavailable"
            )))
        }

        fn snapshot(&self, device_index: u32) -> Result<GpuSnapshot> {
            Err(CoreWeirError::TelemetryUnavailable(format!(
                "device {device_index} unavailable"
            )))
        }
    }

    #[test]
    fn smid_coordinator_requires_positive_sms_and_snap_works() {
        assert!(SmidCoordinator::new(0, 8, 8).is_err());
        assert!(SmidCoordinator::new(-1, 8, 8).is_err());
        let coord = SmidCoordinator::new(60, 8, 8).unwrap();
        assert_eq!(coord.current_state(), (None, None));
        assert_eq!(snap_urgent_sms(16, 60, 8, 8), 16);
        assert_eq!(snap_urgent_sms(19, 60, 8, 8), 16);
        assert_eq!(snap_urgent_sms(56, 60, 8, 8), 48);
    }

    #[test]
    fn monitor_error_contracts_404_405_501_503_and_sse_error_work_without_simulation() {
        let smid = Arc::new(SmidCoordinator::new(60, 8, 8).unwrap());
        {
            let mut fs = smid.frame_state.lock().unwrap();
            fs.error = Some("CUDA driver missing".to_string());
            fs.applied_seq = 1;
        }
        let state = Arc::new(MonitorState {
            provider: Arc::new(UnavailableTelemetryProvider),
            cluster: None,
            smid: Arc::clone(&smid),
            interval_ms: 500,
            monitored_device_index: 0,
            bench_json_path: PathBuf::from("outputs/nonexistent_bench.json"),
            started_at: Instant::now(),
            process_cache: Mutex::default(),
        });

        // GET /api/smid emits explicit SSE error event when probe is unavailable.
        {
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
                .set_read_timeout(Some(Duration::from_secs(2)))
                .unwrap();
            client
                .write_all(b"GET /api/smid HTTP/1.1\r\nHost: localhost\r\n\r\n")
                .unwrap();
            let mut sse_text = String::new();
            let mut buf = [0u8; 1024];
            for _ in 0..4 {
                match client.read(&mut buf) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => {
                        sse_text.push_str(&String::from_utf8_lossy(&buf[..n]));
                        if sse_text.contains("event: error\n") {
                            break;
                        }
                    }
                }
            }
            assert!(sse_text.contains("event: error\n"), "sse={sse_text}");
            assert!(sse_text.contains("\"status\":\"unavailable\""), "sse={sse_text}");
            assert!(sse_text.contains("CUDA driver missing"), "sse={sse_text}");
            drop(client);
            let _ = handle.join();
        }

        // Without cluster handler, POST /api/plan and POST /api/hierarchy return HTTP 501 without is_simulated.
        for path in ["/api/plan", "/api/hierarchy"] {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let server_state = Arc::clone(&state);
            let handle = thread::spawn(move || {
                if let Ok((stream, _)) = listener.accept() {
                    handle_client(stream, server_state);
                }
            });

            let mut client = TcpStream::connect(addr).unwrap();
            let req = format!("POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\n\r\n{{}}");
            client.write_all(req.as_bytes()).unwrap();
            let mut resp = String::new();
            client.read_to_string(&mut resp).unwrap();
            handle.join().unwrap();

            assert!(resp.starts_with("HTTP/1.1 501 Not Implemented\r\n"));
            assert!(!resp.contains("is_simulated"));
            assert!(resp.contains("coreweir-cluster"));
        }

        // With cluster handler returning TelemetryUnavailable, POST /api/hierarchy returns HTTP 503.
        let unavailable_cluster_state = Arc::new(MonitorState {
            provider: Arc::new(UnavailableTelemetryProvider),
            cluster: Some(Arc::new(StubCluster { fail_503: true })),
            smid: Arc::clone(&smid),
            interval_ms: 500,
            monitored_device_index: 0,
            bench_json_path: PathBuf::from("outputs/nonexistent_bench.json"),
            started_at: Instant::now(),
            process_cache: Mutex::default(),
        });
        {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let server_state = Arc::clone(&unavailable_cluster_state);
            let handle = thread::spawn(move || {
                if let Ok((stream, _)) = listener.accept() {
                    handle_client(stream, server_state);
                }
            });
            let mut client = TcpStream::connect(addr).unwrap();
            client
                .write_all(b"POST /api/hierarchy HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\n\r\n{}")
                .unwrap();
            let mut resp = String::new();
            client.read_to_string(&mut resp).unwrap();
            handle.join().unwrap();
            assert!(resp.starts_with("HTTP/1.1 503 Service Unavailable\r\n"));
            assert!(resp.contains("\"error\""));
        }

        // With healthy cluster handler, POST /api/plan and POST /api/hierarchy return HTTP 200.
        let ok_cluster_state = Arc::new(MonitorState {
            provider: Arc::new(UnavailableTelemetryProvider),
            cluster: Some(Arc::new(StubCluster { fail_503: false })),
            smid: Arc::clone(&smid),
            interval_ms: 500,
            monitored_device_index: 0,
            bench_json_path: PathBuf::from("outputs/nonexistent_bench.json"),
            started_at: Instant::now(),
            process_cache: Mutex::default(),
        });
        for (path, expected) in [("/api/plan", "\"ok\":\"plan\""), ("/api/hierarchy", "\"ok\":\"hierarchy\"")] {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let server_state = Arc::clone(&ok_cluster_state);
            let handle = thread::spawn(move || {
                if let Ok((stream, _)) = listener.accept() {
                    handle_client(stream, server_state);
                }
            });
            let mut client = TcpStream::connect(addr).unwrap();
            let req = format!("POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\n\r\n{{}}");
            client.write_all(req.as_bytes()).unwrap();
            let mut resp = String::new();
            client.read_to_string(&mut resp).unwrap();
            handle.join().unwrap();
            assert!(resp.starts_with("HTTP/1.1 200 OK\r\n"));
            assert!(resp.contains(expected));
        }

        // 405 Method Not Allowed & 404 Not Found.
        for (method, path, expected_allow) in [
            ("GET", "/api/slice", "POST"),
            ("GET", "/api/power-cap", "POST"),
            ("GET", "/api/plan", "POST"),
            ("GET", "/api/hierarchy", "POST"),
            ("POST", "/api/snapshot", "GET"),
        ] {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let server_state = Arc::clone(&state);
            let handle = thread::spawn(move || {
                if let Ok((stream, _)) = listener.accept() {
                    handle_client(stream, server_state);
                }
            });

            let mut client = TcpStream::connect(addr).unwrap();
            let req = format!("{method} {path} HTTP/1.1\r\nHost: localhost\r\n\r\n");
            client.write_all(req.as_bytes()).unwrap();
            let mut resp = String::new();
            client.read_to_string(&mut resp).unwrap();
            handle.join().unwrap();

            assert!(resp.starts_with("HTTP/1.1 405 Method Not Allowed\r\n"));
            assert!(resp.contains(&format!("Allow: {expected_allow}\r\n")));
            assert!(resp.contains("\"error\""));
        }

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
            .write_all(b"GET /api/unknown HTTP/1.1\r\nHost: localhost\r\n\r\n")
            .unwrap();
        let mut resp = String::new();
        client.read_to_string(&mut resp).unwrap();
        handle.join().unwrap();

        assert!(resp.starts_with("HTTP/1.1 404 Not Found\r\n"));
        assert!(resp.contains("/api/snapshot"));
        assert!(resp.contains("/api/slice"));
        assert!(resp.contains("/api/power-cap"));
        assert!(resp.contains("/api/plan"));

        // POST /api/power-cap rejects invalid watts cleanly with HTTP 400.
        {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let server_state = Arc::clone(&state);
            let handle = thread::spawn(move || {
                if let Ok((stream, _)) = listener.accept() {
                    handle_client(stream, server_state);
                }
            });
            let body = r#"{"watts":-10.0}"#;
            let req = format!(
                "POST /api/power-cap HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{}",
                body.len(),
                body
            );
            let mut client = TcpStream::connect(addr).unwrap();
            client.write_all(req.as_bytes()).unwrap();
            let mut resp = String::new();
            client.read_to_string(&mut resp).unwrap();
            handle.join().unwrap();
            assert!(resp.starts_with("HTTP/1.1 400 Bad Request\r\n"));
        }

        // Oversized Content-Length > MAX_BODY_BYTES returns HTTP 413 Payload Too Large.
        {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let server_state = Arc::clone(&state);
            let handle = thread::spawn(move || {
                if let Ok((stream, _)) = listener.accept() {
                    handle_client(stream, server_state);
                }
            });
            let req = format!(
                "POST /api/plan HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n",
                MAX_BODY_BYTES + 1
            );
            let mut client = TcpStream::connect(addr).unwrap();
            client.write_all(req.as_bytes()).unwrap();
            let mut resp = String::new();
            client.read_to_string(&mut resp).unwrap();
            handle.join().unwrap();
            assert!(resp.starts_with("HTTP/1.1 413 Payload Too Large\r\n"), "resp={resp}");
            assert!(resp.contains("\"error\""));
        }
    }

    #[test]
    fn snapshot_payload_includes_cluster_enabled_and_monitored_device_index() {
        let smid = Arc::new(SmidCoordinator::new(60, 8, 8).unwrap());
        let state_no_cluster = MonitorState {
            provider: Arc::new(UnavailableTelemetryProvider),
            cluster: None,
            smid: Arc::clone(&smid),
            interval_ms: 500,
            monitored_device_index: 2,
            bench_json_path: PathBuf::from("outputs/nonexistent_bench.json"),
            started_at: Instant::now(),
            process_cache: Mutex::default(),
        };
        let payload_off = build_snapshot_payload(&state_no_cluster).unwrap();
        assert!(!payload_off.cluster_enabled);
        assert_eq!(payload_off.monitored_device_index, 2);
        let json_off = serde_json::to_string(&payload_off).unwrap();
        assert!(json_off.contains("\"cluster_enabled\":false"));
        assert!(json_off.contains("\"monitored_device_index\":2"));

        let state_with_cluster = MonitorState {
            provider: Arc::new(UnavailableTelemetryProvider),
            cluster: Some(Arc::new(StubCluster { fail_503: false })),
            smid,
            interval_ms: 500,
            monitored_device_index: 1,
            bench_json_path: PathBuf::from("outputs/nonexistent_bench.json"),
            started_at: Instant::now(),
            process_cache: Mutex::default(),
        };
        let payload_on = build_snapshot_payload(&state_with_cluster).unwrap();
        assert!(payload_on.cluster_enabled);
        assert_eq!(payload_on.monitored_device_index, 1);
        let json_on = serde_json::to_string(&payload_on).unwrap();
        assert!(json_on.contains("\"cluster_enabled\":true"));
        assert!(json_on.contains("\"monitored_device_index\":1"));
    }

    #[cfg(feature = "driver")]
    #[test]
    fn live_telemetry_and_probe_worker_handle_snapshot_and_slice_over_loopback() {
        let provider = match discover_telemetry() {
            Ok(p) => p,
            Err(e) => {
                if cfg!(feature = "live-gpu-tests") {
                    panic!("live-gpu-tests requires live telemetry: {e}");
                }
                eprintln!("[skip] live telemetry unavailable: {e}");
                return;
            }
        };
        let prober = match LiveSmidProber::new(0) {
            Ok(p) => p,
            Err(e) => {
                if cfg!(feature = "live-gpu-tests") {
                    panic!("live-gpu-tests requires LiveSmidProber: {e}");
                }
                eprintln!("[skip] LiveSmidProber unavailable: {e}");
                return;
            }
        };
        let info = prober.ctx.sm_info().clone();
        let supports_green = prober.ctx.meta().supports_green_ctx;

        let smid = Arc::new(
            SmidCoordinator::new(
                info.total_sms,
                info.min_partition_size,
                info.coscheduled_alignment,
            )
            .unwrap(),
        );
        let worker_smid = Arc::clone(&smid);
        let worker = thread::spawn(move || {
            run_smid_probe_worker(worker_smid, prober, Duration::from_millis(250));
        });

        let state = Arc::new(MonitorState {
            provider,
            cluster: None,
            smid: Arc::clone(&smid),
            interval_ms: 500,
            monitored_device_index: 0,
            bench_json_path: PathBuf::from("outputs/nonexistent_bench.json"),
            started_at: Instant::now(),
            process_cache: Mutex::default(),
        });

        // GET /api/snapshot over loopback returns real hardware telemetry without is_simulated.
        {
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
            assert!(!response.contains("is_simulated"));
            assert!(response.contains("\"devices\":["));
            let (_, body) = response.split_once("\r\n\r\n").unwrap();
            let payload: serde_json::Value = serde_json::from_str(body).unwrap();
            let frame = &payload["devices"][0];
            assert!(
                (frame["processes"].is_array() && frame["process_error"].is_null())
                    || (frame["processes"].is_null() && frame["process_error"].is_string())
            );
        }

        let off_frame = smid
            .set_slice(SliceRequest {
                enabled: false,
                urgent_sms: Some(16),
            })
            .expect("unpartitioned live probe should succeed");
        assert!(!off_frame.slice_enabled);
        assert_eq!(off_frame.probe_source, "cuda_driver_smid_probe");

        if supports_green {
            let on_frame = smid
                .set_slice(SliceRequest {
                    enabled: true,
                    urgent_sms: Some(16),
                })
                .expect("Green Context slice probe should succeed");
            assert!(on_frame.slice_enabled);
            assert!(on_frame.disjoint);
            assert!(on_frame.collision_smids.is_empty());

            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let server_state = Arc::clone(&state);
            let handle = thread::spawn(move || {
                if let Ok((stream, _)) = listener.accept() {
                    handle_client(stream, server_state);
                }
            });
            let mut client = TcpStream::connect(addr).unwrap();
            let body = r#"{"enabled":true,"urgent_sms":24}"#;
            let req = format!(
                "POST /api/slice HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{}",
                body.len(),
                body
            );
            client.write_all(req.as_bytes()).unwrap();
            let mut resp = String::new();
            client.read_to_string(&mut resp).unwrap();
            handle.join().unwrap();
            assert!(resp.starts_with("HTTP/1.1 200 OK\r\n"));
            assert!(resp.contains("\"disjoint\":true"));
        }

        smid.shutdown.store(true, Ordering::Release);
        smid.ctrl_cv.notify_all();
        worker.join().unwrap();
    }

    #[test]
    fn serve_monitor_rejects_negative_device_index() {
        let cfg = MonitorConfig {
            bind_addr: "127.0.0.1:0".to_string(),
            device_index: -1,
            ..MonitorConfig::default()
        };
        assert!(serve_monitor_with_cluster(&cfg, None).is_err());
    }

    #[test]
    fn dashboard_html_meets_usability_invariants() {
        assert!(!DASHBOARD_HTML.contains("v0.3.0"));
        assert!(DASHBOARD_HTML.contains("v0.4.0"));
        assert!(!DASHBOARD_HTML.contains("--simulate"));
        assert!(!DASHBOARD_HTML.contains("SIMULATED MODEL"));
        assert!(!DASHBOARD_HTML.contains("sim-banner"));
        assert!(DASHBOARD_HTML.contains("Cluster &amp; Fabric Control"));
        assert!(DASHBOARD_HTML.contains("Calibrated prior"));
        assert!(DASHBOARD_HTML.contains("addEventListener(\"error\""));
    }
}
