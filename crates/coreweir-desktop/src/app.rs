//! Native cross-platform `winit 0.30` + `softbuffer 0.4` CPU-composited desktop window shell.
//!
//! Zero `unsafe` code, zero GPU/OpenGL/Vulkan/DirectX context creation on the UI thread,
//! and bounded periodic refresh (`ControlFlow::WaitUntil`) so host RSS stays minimal.

use std::fmt;
use std::num::NonZeroU32;
use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use softbuffer::{Context, Surface};
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::error::EventLoopError;
use winit::event::{ElementState, MouseButton, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{Key, ModifiersState, NamedKey};
use winit::window::{Window, WindowId};

use coreweir::_internal::stats::quantiles_p50_p95_p99;
use coreweir::error::Result as CoreResult;
use coreweir::os_telemetry::read_current_proc_rss_bytes;

use crate::control_bridge::DesktopControlBridge;
use crate::engine::{
    ContinuityReport, DesktopConfig, DesktopEngine, DesktopSnapshot, GpuAvailability,
    OptimizerMode, TargetSmChoice,
};
use crate::misuse::{PowerTailorMode, ProbePolicy};
use crate::renderer::SoftwareRenderer;
use crate::theme::WidgetState;
use crate::ui_kit::{AppView, ControlId, UiState};

const INITIAL_WINDOW_WIDTH: f64 = 1280.0;
const INITIAL_WINDOW_HEIGHT: f64 = 800.0;
const MIN_WINDOW_WIDTH: f64 = 960.0;
const MIN_WINDOW_HEIGHT: f64 = 640.0;
const INTERACTIVE_REFRESH_MS: u64 = 120;
const SMOKE_REFRESH_MS: u64 = 30;
const INTEGRITY_FEEDBACK_MS: u64 = 1_500;
const MAX_SMOKE_FRAME_SAMPLES: usize = 4_096;

/// Typed errors emitted by the desktop GUI shell without panicking.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DesktopAppError {
    /// Headless or display-less environment cannot open a native OS window.
    HeadlessDisplayUnavailable(String),
    /// Native window creation failed.
    WindowCreation(String),
    /// `winit` event loop initialization or execution failed.
    EventLoop(String),
    /// Software framebuffer rendering or `softbuffer` presentation failed.
    Render(String),
}

impl fmt::Display for DesktopAppError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::HeadlessDisplayUnavailable(msg) => {
                write!(f, "Headless display unavailable: {msg}")
            }
            Self::WindowCreation(msg) => write!(f, "Window creation failed: {msg}"),
            Self::EventLoop(msg) => write!(f, "Event loop error: {msg}"),
            Self::Render(msg) => write!(f, "Render error: {msg}"),
        }
    }
}

impl std::error::Error for DesktopAppError {}

/// Launch configuration for [`run_desktop_app`].
#[derive(Debug, Clone, Default)]
pub struct AppLaunchConfig {
    pub desktop: DesktopConfig,
    /// Optional automated smoke window duration in milliseconds before clean exit.
    pub smoke_window_ms: Option<u64>,
    /// When set in smoke mode, runs an active non-blocking GPU continuity workload while rendering.
    pub with_active_workload: bool,
    /// Optional PNG path written from the final rendered window frame before exit.
    pub render_png_on_exit: Option<PathBuf>,
    /// Optional loopback port (`127.0.0.1:<port>`) for the cooperative workload optimizer bridge.
    pub control_port: Option<u16>,
    /// Emit machine-readable JSON (used by `--smoke-window-ms --json`).
    pub json: bool,
}

/// Metrics captured during an automated `--smoke-window-ms` GUI verification run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SmokeWindowReport {
    pub window_created: bool,
    pub frames_rendered: u64,
    pub resize_tested: bool,
    pub window_size: [u32; 2],
    pub render_p50_ms: f64,
    pub render_max_ms: f64,
    pub active_workload_ran: bool,
    pub continuity_report: Option<ContinuityReport>,
    pub continuity_error: Option<String>,
    pub rss_initial_mib: Option<f64>,
    pub rss_steady_mib: Option<f64>,
    pub rss_delta_mib: Option<f64>,
    pub gpu_available: bool,
    pub elapsed_ms: u64,
}

/// Converts premultiplied RGBA8888 bytes (`tiny_skia::Pixmap::data()`) into `softbuffer`
/// `0x00RRGGBB` `u32` pixels in-place without swaps, bounds checks, or extra heap allocations.
#[inline]
pub fn blit_rgba_to_xrgb(src_rgba: &[u8], dst_xrgb: &mut [u32]) {
    let count = dst_xrgb.len().min(src_rgba.len() / 4);
    let dst = &mut dst_xrgb[..count];
    let src = &src_rgba[..count * 4];

    let mut dst_chunks = dst.chunks_exact_mut(4);
    let mut src_chunks = src.chunks_exact(16);
    for (d, s) in (&mut dst_chunks).zip(&mut src_chunks) {
        d[0] = (u32::from(s[0]) << 16) | (u32::from(s[1]) << 8) | u32::from(s[2]);
        d[1] = (u32::from(s[4]) << 16) | (u32::from(s[5]) << 8) | u32::from(s[6]);
        d[2] = (u32::from(s[8]) << 16) | (u32::from(s[9]) << 8) | u32::from(s[10]);
        d[3] = (u32::from(s[12]) << 16) | (u32::from(s[13]) << 8) | u32::from(s[14]);
    }

    for (d, px) in dst_chunks
        .into_remainder()
        .iter_mut()
        .zip(src_chunks.remainder().chunks_exact(4))
    {
        *d = (u32::from(px[0]) << 16) | (u32::from(px[1]) << 8) | u32::from(px[2]);
    }
}

/// Launches the native `winit` + `softbuffer` CoreWeir Desktop window shell on the calling thread.
///
/// Returns `Ok(Some(SmokeWindowReport))` when `config.smoke_window_ms` is `Some(...)`,
/// `Ok(None)` after normal user window close, or [`DesktopAppError::HeadlessDisplayUnavailable`]
/// on display-less Linux/Unix/macOS hosts.
pub fn run_desktop_app(
    config: AppLaunchConfig,
) -> std::result::Result<Option<SmokeWindowReport>, DesktopAppError> {
    check_display_environment()?;

    let event_loop = EventLoop::new().map_err(map_event_loop_error)?;

    let mut engine = DesktopEngine::new(config.desktop.clone());
    engine.start_background_loop();

    let control_bridge = if let Some(port) = config.control_port {
        let bridge = DesktopControlBridge::start(port, engine.control_bridge_handle())
            .map_err(|e| DesktopAppError::EventLoop(e.to_string()))?;
        if !config.json {
            eprintln!(
                "CoreWeir Desktop cooperative bridge listening on http://{}",
                bridge.local_addr()
            );
        }
        Some(bridge)
    } else {
        None
    };

    let is_smoke = config.smoke_window_ms.is_some();
    let mut app = DesktopApp::new(config, engine);

    if let Err(err) = event_loop.run_app(&mut app) {
        drop(control_bridge);
        app.shutdown_engine();
        return Err(map_event_loop_error(err));
    }

    drop(control_bridge);
    app.shutdown_engine();
    if let Some(err) = app.exit_error.take() {
        return Err(err);
    }

    if is_smoke {
        Ok(Some(app.build_smoke_report()))
    } else {
        Ok(None)
    }
}

fn check_display_environment() -> std::result::Result<(), DesktopAppError> {
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        let has_x11 = std::env::var_os("DISPLAY").is_some_and(|v| !v.is_empty());
        let has_wayland = std::env::var_os("WAYLAND_DISPLAY").is_some_and(|v| !v.is_empty());
        if !has_x11 && !has_wayland {
            return Err(DesktopAppError::HeadlessDisplayUnavailable(
                "Neither DISPLAY nor WAYLAND_DISPLAY is set".to_string(),
            ));
        }
    }
    Ok(())
}

fn map_event_loop_error(err: EventLoopError) -> DesktopAppError {
    match err {
        EventLoopError::Os(os_err) => {
            let msg = os_err.to_string();
            let lower = msg.to_ascii_lowercase();
            if lower.contains("display")
                || lower.contains("wayland")
                || lower.contains("x11")
                || lower.contains("screen")
                || lower.contains("headless")
            {
                DesktopAppError::HeadlessDisplayUnavailable(msg)
            } else {
                DesktopAppError::EventLoop(msg)
            }
        }
        EventLoopError::NotSupported(_) => DesktopAppError::HeadlessDisplayUnavailable(
            "Platform windowing backend is not supported in this environment".to_string(),
        ),
        other => DesktopAppError::EventLoop(other.to_string()),
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct SnapshotKey {
    tick_count: u64,
    gpu_available: bool,
    mode: OptimizerMode,
    target_sm_choice: TargetSmChoice,
    power_tailor_mode: PowerTailorMode,
    probe_policy: ProbePolicy,
    active_profile_idx: Option<usize>,
    last_smid_probe_ts: Option<u64>,
    last_continuity_ops: Option<u64>,
    has_ab_savings: bool,
    app_vram_bytes: Option<u64>,
    reclaimed_vram_bytes: Option<u64>,
    decisions_len: usize,
    alerts_len: usize,
    processes_len: usize,
}

impl SnapshotKey {
    fn from_snapshot(s: &DesktopSnapshot) -> Self {
        Self {
            tick_count: s.tick_count,
            gpu_available: matches!(s.availability, GpuAvailability::Available(_)),
            mode: s.mode,
            target_sm_choice: s.target_sm_choice,
            power_tailor_mode: s.power_tailor_mode,
            probe_policy: s.probe_policy,
            active_profile_idx: s.active_profile.as_ref().map(|p| p.index),
            last_smid_probe_ts: s.last_smid_probe.as_ref().map(|p| p.timestamp_ms),
            last_continuity_ops: s.last_continuity.as_ref().map(|c| c.urgent_ops),
            has_ab_savings: s.savings.last_ab.is_some(),
            app_vram_bytes: s.savings.app_gpu_vram_bytes,
            reclaimed_vram_bytes: s.savings.lazy_cuda_vram_reclaimed_bytes,
            decisions_len: s.decisions.len(),
            alerts_len: s.alerts.len(),
            processes_len: s.processes.len(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct RenderSignature {
    snapshot: SnapshotKey,
    ui: UiState,
    width: u32,
    height: u32,
}

struct DesktopApp {
    config: AppLaunchConfig,
    engine: Option<DesktopEngine>,
    renderer: SoftwareRenderer,
    ui: UiState,
    window: Option<Arc<Window>>,
    context: Option<Context<Arc<Window>>>,
    surface: Option<Surface<Arc<Window>, Arc<Window>>>,
    width: u32,
    height: u32,
    surface_size: (u32, u32),
    cursor_pos: (f32, f32),
    modifiers: ModifiersState,
    last_snapshot_key: Option<SnapshotKey>,
    last_render_sig: Option<RenderSignature>,
    last_redraw: Instant,
    start_time: Instant,
    smoke_deadline: Option<Instant>,
    render_times_ms: Vec<f64>,
    frames_rendered: u64,
    resize_requested: bool,
    resize_tested: bool,
    initial_size: (u32, u32),
    rss_initial_bytes: Option<u64>,
    rss_steady_bytes: Option<u64>,
    gpu_available: bool,
    integrity_rx: Option<Receiver<CoreResult<ContinuityReport>>>,
    integrity_thread: Option<JoinHandle<()>>,
    integrity_feedback_until: Option<Instant>,
    active_workload_started: bool,
    last_continuity_report: Option<ContinuityReport>,
    last_continuity_error: Option<String>,
    exit_error: Option<DesktopAppError>,
}

impl DesktopApp {
    fn new(config: AppLaunchConfig, engine: DesktopEngine) -> Self {
        let now = Instant::now();
        let smoke_deadline = config
            .smoke_window_ms
            .map(|ms| now + Duration::from_millis(ms.max(100)));
        let gpu_available = matches!(
            engine.snapshot().availability,
            GpuAvailability::Available(_)
        );
        let render_cap = if smoke_deadline.is_some() { 128 } else { 0 };

        Self {
            config,
            engine: Some(engine),
            renderer: SoftwareRenderer::new(),
            ui: UiState::new(),
            window: None,
            context: None,
            surface: None,
            width: INITIAL_WINDOW_WIDTH as u32,
            height: INITIAL_WINDOW_HEIGHT as u32,
            surface_size: (0, 0),
            cursor_pos: (0.0, 0.0),
            modifiers: ModifiersState::empty(),
            last_snapshot_key: None,
            last_render_sig: None,
            last_redraw: now,
            start_time: now,
            smoke_deadline,
            render_times_ms: Vec::with_capacity(render_cap),
            frames_rendered: 0,
            resize_requested: false,
            resize_tested: false,
            initial_size: (0, 0),
            rss_initial_bytes: None,
            rss_steady_bytes: None,
            gpu_available,
            integrity_rx: None,
            integrity_thread: None,
            integrity_feedback_until: None,
            active_workload_started: false,
            last_continuity_report: None,
            last_continuity_error: None,
            exit_error: None,
        }
    }

    fn shutdown_engine(&mut self) {
        if self.frames_rendered > 0 {
            if let Some(path) = self.config.render_png_on_exit.take() {
                if let Err(err) = self.renderer.save_last_png(&path) {
                    if self.exit_error.is_none() {
                        self.exit_error = Some(DesktopAppError::Render(err));
                    }
                }
            }
        }
        if let Some(handle) = self.integrity_thread.take() {
            let _ = handle.join();
        }
        self.integrity_rx = None;
        if let Some(mut engine) = self.engine.take() {
            engine.stop_background_loop();
            drop(engine);
        }
        self.surface = None;
        self.context = None;
        self.window = None;
    }

    fn poll_integrity_worker(&mut self) -> bool {
        let Some(ref rx) = self.integrity_rx else {
            if let Some(until) = self.integrity_feedback_until {
                if Instant::now() >= until {
                    self.integrity_feedback_until = None;
                    self.ui.set_override(ControlId::RunIntegrityCheck, None);
                    return true;
                }
            }
            return false;
        };

        match rx.try_recv() {
            Ok(res) => {
                self.integrity_rx = None;
                if let Some(handle) = self.integrity_thread.take() {
                    let _ = handle.join();
                }
                match res {
                    Ok(report) => {
                        self.last_continuity_report = Some(report);
                        self.last_continuity_error = None;
                        self.ui
                            .set_override(ControlId::RunIntegrityCheck, Some(WidgetState::Success));
                    }
                    Err(err) => {
                        self.last_continuity_error = Some(err.to_string());
                        self.ui
                            .set_override(ControlId::RunIntegrityCheck, Some(WidgetState::Error));
                    }
                }
                self.integrity_feedback_until =
                    Some(Instant::now() + Duration::from_millis(INTEGRITY_FEEDBACK_MS));
                true
            }
            Err(TryRecvError::Empty) => false,
            Err(TryRecvError::Disconnected) => {
                self.integrity_rx = None;
                if let Some(handle) = self.integrity_thread.take() {
                    let _ = handle.join();
                }
                self.ui.set_override(ControlId::RunIntegrityCheck, None);
                true
            }
        }
    }

    fn start_integrity_check_async(&mut self, duration_ms: u64) {
        if self.integrity_rx.is_some() {
            return;
        }
        let Some(ref engine) = self.engine else {
            return;
        };
        let handle = engine.cooperative_handle();
        let (tx, rx) = mpsc::channel();
        match thread::Builder::new()
            .name("coreweir-desktop-continuity".to_string())
            .spawn(move || {
                let res = handle.run_continuity_check(duration_ms);
                let _ = tx.send(res);
            }) {
            Ok(join_handle) => {
                self.integrity_rx = Some(rx);
                self.integrity_thread = Some(join_handle);
                self.integrity_feedback_until = None;
                self.ui
                    .set_override(ControlId::RunIntegrityCheck, Some(WidgetState::Loading));
            }
            Err(err) => {
                self.last_continuity_error = Some(err.to_string());
                self.ui
                    .set_override(ControlId::RunIntegrityCheck, Some(WidgetState::Error));
                self.integrity_feedback_until =
                    Some(Instant::now() + Duration::from_millis(INTEGRITY_FEEDBACK_MS));
            }
        }
    }

    fn activate_control(&mut self, id: ControlId) {
        let Some(snap) = self.engine.as_ref().map(|e| e.snapshot()) else {
            return;
        };
        match id {
            ControlId::ToggleAutoOptimize => {
                let next_mode = if snap.mode == OptimizerMode::AutoOptimize {
                    OptimizerMode::Paused
                } else {
                    OptimizerMode::AutoOptimize
                };
                if let Some(ref mut engine) = self.engine {
                    engine.set_optimizer_mode(next_mode);
                }
            }
            ControlId::TargetSmPrev => {
                let next = step_target_sm(&snap, -1);
                if let Some(ref mut engine) = self.engine {
                    engine.set_target_sms(next);
                }
            }
            ControlId::TargetSmNext => {
                let next = step_target_sm(&snap, 1);
                if let Some(ref mut engine) = self.engine {
                    engine.set_target_sms(next);
                }
            }
            ControlId::PowerTailorToggle => {
                let next = !snap.power_tailor_enabled;
                if let Some(ref mut engine) = self.engine {
                    engine.set_power_tailor_enabled(next);
                }
            }
            ControlId::ViewLive => {
                self.ui.view = AppView::Live;
            }
            ControlId::ViewProcesses => {
                self.ui.view = AppView::Processes;
            }
            ControlId::ViewDiagnostics => {
                self.ui.view = AppView::Diagnostics;
            }
            ControlId::VerifySmid => {
                if let Some(ref mut engine) = self.engine {
                    engine.request_smid_probe();
                }
            }
            ControlId::RunIntegrityCheck => {
                self.start_integrity_check_async(1_000);
            }
        }
        if let Some(ref win) = self.window {
            win.request_redraw();
        }
    }

    fn render_and_present(&mut self) {
        if self.width == 0 || self.height == 0 {
            return;
        }
        let Some(ref engine) = self.engine else {
            return;
        };
        let snap = engine.snapshot();
        self.gpu_available = matches!(snap.availability, GpuAvailability::Available(_));

        let (Some(nw), Some(nh)) = (NonZeroU32::new(self.width), NonZeroU32::new(self.height))
        else {
            return;
        };

        let Some(ref mut surface) = self.surface else {
            return;
        };

        if self.surface_size != (self.width, self.height) {
            if let Err(err) = surface.resize(nw, nh) {
                self.exit_error = Some(DesktopAppError::Render(format!(
                    "softbuffer resize failed: {err}"
                )));
                return;
            }
            self.surface_size = (self.width, self.height);
        }

        let snap_key = SnapshotKey::from_snapshot(&snap);
        let sig = RenderSignature {
            snapshot: snap_key.clone(),
            ui: self.ui.clone(),
            width: self.width,
            height: self.height,
        };
        let needs_rasterize = self.last_render_sig.as_ref() != Some(&sig)
            || self.frames_rendered == 0
            || self.renderer.last_frame().width() != self.width
            || self.renderer.last_frame().height() != self.height;

        let t0 = Instant::now();
        let frame = if needs_rasterize {
            match self.renderer.render(&snap, &self.ui, self.width, self.height) {
                Ok(f) => f,
                Err(err) => {
                    self.exit_error = Some(DesktopAppError::Render(err));
                    return;
                }
            }
        } else {
            self.renderer.last_frame()
        };
        let render_elapsed = t0.elapsed();

        let mut buffer = match surface.buffer_mut() {
            Ok(buf) => buf,
            Err(err) => {
                self.exit_error = Some(DesktopAppError::Render(format!(
                    "softbuffer buffer_mut failed: {err}"
                )));
                return;
            }
        };
        let t_blit = Instant::now();
        blit_rgba_to_xrgb(frame.pixels(), &mut buffer);
        let cpu_render_ms = (render_elapsed + t_blit.elapsed()).as_secs_f64() * 1000.0;

        if let Err(err) = buffer.present() {
            self.exit_error = Some(DesktopAppError::Render(format!(
                "softbuffer present failed: {err}"
            )));
            return;
        }

        self.frames_rendered += 1;
        self.last_snapshot_key = Some(snap_key);
        self.last_render_sig = Some(sig);
        self.last_redraw = Instant::now();

        if self.smoke_deadline.is_some() && self.render_times_ms.len() < MAX_SMOKE_FRAME_SAMPLES {
            self.render_times_ms.push(cpu_render_ms);
        }

        if self.frames_rendered == 1 && self.rss_initial_bytes.is_none() {
            self.rss_initial_bytes = read_current_proc_rss_bytes().ok();
        }

        // In smoke mode, exercise a live window resize event after initial frames.
        if self.smoke_deadline.is_some() && self.frames_rendered == 3 && !self.resize_requested {
            self.resize_requested = true;
            if let Some(ref win) = self.window {
                let _ = win.request_inner_size(LogicalSize::new(1120.0_f64, 720.0_f64));
            }
        }
    }

    fn build_smoke_report(&self) -> SmokeWindowReport {
        let (render_p50_ms, _, _) = quantiles_p50_p95_p99(&self.render_times_ms);
        let render_max_ms = self
            .render_times_ms
            .iter()
            .copied()
            .fold(0.0_f64, f64::max);

        let rss_initial_mib = self
            .rss_initial_bytes
            .map(|b| (b as f64) / (1024.0 * 1024.0));
        let rss_steady_mib = self
            .rss_steady_bytes
            .map(|b| (b as f64) / (1024.0 * 1024.0));
        let rss_delta_mib = match (self.rss_initial_bytes, self.rss_steady_bytes) {
            (Some(init), Some(steady)) => {
                Some(((steady as f64) - (init as f64)) / (1024.0 * 1024.0))
            }
            _ => None,
        };

        SmokeWindowReport {
            window_created: self.window.is_some() || self.frames_rendered > 0,
            frames_rendered: self.frames_rendered,
            resize_tested: self.resize_tested,
            window_size: [self.width, self.height],
            render_p50_ms,
            render_max_ms,
            active_workload_ran: self.active_workload_started,
            continuity_report: self.last_continuity_report.clone(),
            continuity_error: self.last_continuity_error.clone(),
            rss_initial_mib,
            rss_steady_mib,
            rss_delta_mib,
            gpu_available: self.gpu_available,
            elapsed_ms: self.start_time.elapsed().as_millis() as u64,
        }
    }
}

impl Drop for DesktopApp {
    fn drop(&mut self) {
        self.shutdown_engine();
    }
}

impl ApplicationHandler for DesktopApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }

        let attrs = Window::default_attributes()
            .with_title("CoreWeir GPU & SM Optimizer")
            .with_inner_size(LogicalSize::new(INITIAL_WINDOW_WIDTH, INITIAL_WINDOW_HEIGHT))
            .with_min_inner_size(LogicalSize::new(MIN_WINDOW_WIDTH, MIN_WINDOW_HEIGHT))
            .with_resizable(true);

        let window = match event_loop.create_window(attrs) {
            Ok(win) => Arc::new(win),
            Err(err) => {
                self.exit_error = Some(DesktopAppError::WindowCreation(err.to_string()));
                event_loop.exit();
                return;
            }
        };

        let context = match Context::new(window.clone()) {
            Ok(ctx) => ctx,
            Err(err) => {
                self.exit_error = Some(DesktopAppError::WindowCreation(format!(
                    "softbuffer context creation failed: {err}"
                )));
                event_loop.exit();
                return;
            }
        };

        let surface = match Surface::new(&context, window.clone()) {
            Ok(surf) => surf,
            Err(err) => {
                self.exit_error = Some(DesktopAppError::WindowCreation(format!(
                    "softbuffer surface creation failed: {err}"
                )));
                event_loop.exit();
                return;
            }
        };

        let phys = window.inner_size();
        self.width = phys.width;
        self.height = phys.height;
        self.initial_size = (phys.width, phys.height);
        self.window = Some(window.clone());
        self.context = Some(context);
        self.surface = Some(surface);

        if phys.width > 0 && phys.height > 0 {
            if let Some(ref engine) = self.engine {
                let snap = engine.snapshot();
                let _ = self.renderer.render(&snap, &self.ui, phys.width, phys.height);
            }
        }

        if self.config.with_active_workload && !self.active_workload_started {
            self.active_workload_started = true;
            if self.gpu_available {
                let dur = self
                    .config
                    .smoke_window_ms
                    .map_or(600, |ms| (ms / 2).clamp(250, 1_000));
                self.start_integrity_check_async(dur);
            }
        }

        window.request_redraw();
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        window_id: WindowId,
        event: WindowEvent,
    ) {
        let Some(ref win) = self.window else {
            return;
        };
        if win.id() != window_id {
            return;
        }

        match event {
            WindowEvent::CloseRequested => {
                self.rss_steady_bytes = read_current_proc_rss_bytes().ok();
                self.shutdown_engine();
                event_loop.exit();
            }
            WindowEvent::Resized(new_size) => {
                self.width = new_size.width;
                self.height = new_size.height;
                if self.resize_requested && (new_size.width, new_size.height) != self.initial_size {
                    self.resize_tested = true;
                }
                win.request_redraw();
            }
            WindowEvent::ScaleFactorChanged { .. } => {
                let phys = win.inner_size();
                self.width = phys.width;
                self.height = phys.height;
                win.request_redraw();
            }
            WindowEvent::CursorMoved { position, .. } => {
                self.cursor_pos = (position.x as f32, position.y as f32);
                let next_hover = self
                    .renderer
                    .ui_tree()
                    .hit_test(self.cursor_pos.0, self.cursor_pos.1);
                if next_hover != self.ui.hovered {
                    self.ui.hovered = next_hover;
                    win.request_redraw();
                }
            }
            WindowEvent::CursorLeft { .. } => {
                if self.ui.hovered.is_some() || self.ui.pressed.is_some() {
                    self.ui.hovered = None;
                    self.ui.pressed = None;
                    win.request_redraw();
                }
            }
            WindowEvent::MouseInput {
                state,
                button: MouseButton::Left,
                ..
            } => {
                let hit = self
                    .renderer
                    .ui_tree()
                    .hit_test(self.cursor_pos.0, self.cursor_pos.1);
                match state {
                    ElementState::Pressed => {
                        self.ui.pressed = hit;
                        self.ui.focused = hit;
                        win.request_redraw();
                    }
                    ElementState::Released => {
                        let was_pressed = self.ui.pressed.take();
                        if was_pressed.is_some() && was_pressed == hit {
                            if let Some(cid) = was_pressed {
                                self.activate_control(cid);
                                return;
                            }
                        }
                        win.request_redraw();
                    }
                }
            }
            WindowEvent::ModifiersChanged(new_mods) => {
                self.modifiers = new_mods.state();
            }
            WindowEvent::KeyboardInput { event, .. } => {
                if event.state != ElementState::Pressed {
                    return;
                }
                match &event.logical_key {
                    Key::Named(NamedKey::Tab) => {
                        let order: Vec<ControlId> = self.renderer.ui_tree().focus_order.clone();
                        if self.modifiers.shift_key() {
                            self.ui.focus_prev(&order);
                        } else {
                            self.ui.focus_next(&order);
                        }
                        win.request_redraw();
                    }
                    Key::Named(NamedKey::Enter) | Key::Named(NamedKey::Space) => {
                        if let Some(cid) = self.ui.focused {
                            self.activate_control(cid);
                        }
                    }
                    Key::Character(ch) if ch.as_str() == " " => {
                        if let Some(cid) = self.ui.focused {
                            self.activate_control(cid);
                        }
                    }
                    Key::Named(NamedKey::Escape) => {
                        if self.ui.focused.is_some() || self.ui.pressed.is_some() {
                            self.ui.focused = None;
                            self.ui.pressed = None;
                            win.request_redraw();
                        }
                    }
                    _ => {}
                }
            }
            WindowEvent::RedrawRequested => {
                let _ = self.poll_integrity_worker();
                self.render_and_present();
                if self.exit_error.is_some() {
                    self.shutdown_engine();
                    event_loop.exit();
                }
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        let integrity_changed = self.poll_integrity_worker();
        let now = Instant::now();

        if let Some(deadline) = self.smoke_deadline {
            let continuity_done = self.integrity_rx.is_none();
            let grace_ms = if self.config.with_active_workload {
                2_500
            } else {
                800
            };
            let grace_deadline = deadline + Duration::from_millis(grace_ms);
            if now >= deadline && self.frames_rendered >= 2 && (continuity_done || now >= grace_deadline)
            {
                self.rss_steady_bytes = read_current_proc_rss_bytes().ok();
                self.shutdown_engine();
                event_loop.exit();
                return;
            }
        }

        let snap_changed = self.engine.as_ref().is_some_and(|e| {
            e.with_snapshot(|s| {
                self.last_snapshot_key
                    .as_ref()
                    .is_none_or(|prev| prev != &SnapshotKey::from_snapshot(s))
            })
        });

        let refresh_ms = if self.smoke_deadline.is_some() {
            SMOKE_REFRESH_MS
        } else {
            INTERACTIVE_REFRESH_MS
        };
        let due_periodic = now.duration_since(self.last_redraw) >= Duration::from_millis(refresh_ms);

        if integrity_changed
            || snap_changed
            || (self.smoke_deadline.is_some() && self.frames_rendered < 4 && due_periodic)
        {
            if let Some(ref win) = self.window {
                win.request_redraw();
            }
        }

        let mut next_wake = now + Duration::from_millis(refresh_ms);
        if let Some(deadline) = self.smoke_deadline {
            if deadline > now && deadline < next_wake {
                next_wake = deadline;
            }
        }
        event_loop.set_control_flow(ControlFlow::WaitUntil(next_wake));
    }

    fn exiting(&mut self, _event_loop: &ActiveEventLoop) {
        if self.rss_steady_bytes.is_none() {
            self.rss_steady_bytes = read_current_proc_rss_bytes().ok();
        }
        self.shutdown_engine();
    }
}

fn step_target_sm(snap: &DesktopSnapshot, delta: isize) -> TargetSmChoice {
    let mut choices = Vec::with_capacity(8);
    choices.push(TargetSmChoice::Auto);
    choices.push(TargetSmChoice::Unpartitioned);

    let mut fixed_units: Vec<u32> = snap
        .available_profiles
        .iter()
        .filter(|p| p.is_partitioned && p.urgent_units > 0)
        .map(|p| p.urgent_units)
        .collect();
    fixed_units.sort_unstable();
    fixed_units.dedup();
    for u in fixed_units {
        choices.push(TargetSmChoice::Fixed(u));
    }

    let cur_idx = choices
        .iter()
        .position(|c| *c == snap.target_sm_choice)
        .unwrap_or(0) as isize;
    let len = choices.len() as isize;
    let next_idx = (cur_idx + delta).rem_euclid(len) as usize;
    choices[next_idx]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::diagnostics::SystemDiagnostics;
    use crate::engine::{DesktopConfig, DesktopSnapshot, GpuAvailability, OptimizerMode};
    use crate::misuse::{PowerTailorMode, ProbePolicy};
    use crate::ring::RingBuffer;
    use coreweir::backend::{PartitionCapability, PartitionProfile};
    use std::collections::VecDeque;

    #[test]
    fn blit_rgba_to_xrgb_preserves_rgb_channel_order() {
        // [R=0x10, G=0xB9, B=0x81, A=0xFF], [R=0x38, G=0xBD, B=0xF8, A=0xFF], plus 3 more for remainder path
        let src = [
            0x10, 0xB9, 0x81, 0xFF, 0x38, 0xBD, 0xF8, 0xFF, 0xF5, 0x9E, 0x0B, 0xFF, 0xEF, 0x44,
            0x44, 0xFF, 0xE6, 0xED, 0xF3, 0xFF,
        ];
        let mut dst = [0_u32; 5];
        blit_rgba_to_xrgb(&src, &mut dst);
        assert_eq!(dst[0], 0x0010_B981);
        assert_eq!(dst[1], 0x0038_BDF8);
        assert_eq!(dst[2], 0x00F5_9E0B);
        assert_eq!(dst[3], 0x00EF_4444);
        assert_eq!(dst[4], 0x00E6_EDF3);
        assert_ne!(dst[0], 0x0081_B910);
    }

    #[test]
    fn step_target_sm_cycles_cleanly_through_available_profiles() {
        let diag = SystemDiagnostics::from_probe_errors("linux", "x86_64", None, None);
        let mut snap = DesktopSnapshot {
            availability: GpuAvailability::Unavailable(diag.clone()),
            diagnostics: diag,
            mode: OptimizerMode::AutoOptimize,
            target_sm_choice: TargetSmChoice::Auto,
            power_tailor_enabled: false,
            power_tailor_mode: PowerTailorMode::Off,
            power_tailor_notice: None,
            recommended_power_cap_w: None,
            applied_power_cap_w: None,
            latest_gpu: None,
            latest_os: None,
            proc_rss_bytes: None,
            soh_score: None,
            thermal_headroom_c: None,
            active_profile: None,
            available_profiles: vec![
                PartitionProfile {
                    index: 0,
                    label: "unpartitioned".to_string(),
                    compute_units_per_class: vec![60, 60],
                    urgent_units: 60,
                    background_units: 60,
                    is_partitioned: false,
                    capability: PartitionCapability::HardwareGreenContext,
                    urgent_stream: 0,
                    background_stream: 0,
                },
                PartitionProfile {
                    index: 1,
                    label: "green_8u_52b".to_string(),
                    compute_units_per_class: vec![8, 52],
                    urgent_units: 8,
                    background_units: 52,
                    is_partitioned: true,
                    capability: PartitionCapability::HardwareGreenContext,
                    urgent_stream: 1,
                    background_stream: 2,
                },
                PartitionProfile {
                    index: 2,
                    label: "green_16u_44b".to_string(),
                    compute_units_per_class: vec![16, 44],
                    urgent_units: 16,
                    background_units: 44,
                    is_partitioned: true,
                    capability: PartitionCapability::HardwareGreenContext,
                    urgent_stream: 3,
                    background_stream: 4,
                },
            ],
            regime: None,
            history: RingBuffer::new(),
            decisions: VecDeque::new(),
            processes: Vec::new(),
            alerts: Vec::new(),
            probe_policy: ProbePolicy::AllowMinimal,
            last_smid_probe: None,
            last_continuity: None,
            savings: crate::engine::SavingsSummary::default(),
            background_running: false,
            tick_count: 0,
            last_error: None,
        };

        let _ = DesktopConfig::default();
        assert_eq!(step_target_sm(&snap, 1), TargetSmChoice::Unpartitioned);
        snap.target_sm_choice = TargetSmChoice::Unpartitioned;
        assert_eq!(step_target_sm(&snap, 1), TargetSmChoice::Fixed(8));
        snap.target_sm_choice = TargetSmChoice::Fixed(8);
        assert_eq!(step_target_sm(&snap, 1), TargetSmChoice::Fixed(16));
        snap.target_sm_choice = TargetSmChoice::Fixed(16);
        assert_eq!(step_target_sm(&snap, 1), TargetSmChoice::Auto);
        snap.target_sm_choice = TargetSmChoice::Auto;
        assert_eq!(step_target_sm(&snap, -1), TargetSmChoice::Fixed(16));
    }
}
