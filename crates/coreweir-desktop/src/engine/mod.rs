//! Single-owner worker actor managing `!Sync` CUDA/NVML handles, bounded telemetry rings,
//! adaptive Green Context SM partitioning, and live continuity/CRC verification.

mod continuity;
mod savings;
mod worker;

use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use serde::{Deserialize, Serialize};

use coreweir::backend::{DeviceCapabilities, PartitionProfile};
use coreweir::error::{CoreWeirError, Result};
use coreweir::nvml::{GpuProcessKind, GpuSnapshot};
use coreweir::os_telemetry::OsHostSnapshot;
use coreweir::roofline::{CbfDecision, WorkloadRegime};

use crate::diagnostics::SystemDiagnostics;
use crate::misuse::{MisuseAlert, PowerTailorMode, ProbePolicy};
use crate::ring::RingBuffer;

pub use savings::{AbSavingsMetrics, PairedArmInput, SavingsSummary};
use worker::WorkerRuntime;

/// Fixed capacity of the telemetry sample history ring buffer.
pub const TELEMETRY_HISTORY_CAP: usize = 240;

/// Maximum retained optimizer/misuse decision entries.
pub const DECISION_LOG_CAP: usize = 128;

/// Maximum retained per-tick GPU process entries.
pub const PROCESS_TABLE_CAP: usize = 64;


/// Configuration for [`DesktopEngine`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DesktopConfig {
    /// Target GPU ordinal (default `0`).
    pub device_index: u32,
    /// Background polling interval in milliseconds (`50..=5000`, default `250`).
    pub poll_interval_ms: u64,
    /// Urgent latency SLA target in milliseconds for Roofline/CBF control (default `2.0`).
    pub sla_ms: f64,
    /// Initial optimizer operating mode.
    pub initial_mode: OptimizerMode,
    /// Initial urgent SM target policy.
    pub initial_target_sms: TargetSmChoice,
    /// Whether bounded NVML power-cap tailoring is armed initially.
    pub power_tailor_enabled: bool,
}

impl Default for DesktopConfig {
    fn default() -> Self {
        Self {
            device_index: 0,
            poll_interval_ms: 250,
            sla_ms: 2.0,
            initial_mode: OptimizerMode::AutoOptimize,
            initial_target_sms: TargetSmChoice::Auto,
            power_tailor_enabled: false,
        }
    }
}

/// High-level SM & GPU optimizer operating mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum OptimizerMode {
    /// Observe telemetry and misuse signals without changing SM partitions automatically.
    Manual,
    /// Automatically adapt Green Context SM slices and optional power cap via Roofline controller.
    AutoOptimize,
    /// Observation paused (retains last snapshot without issuing control transitions).
    Paused,
}

/// Target urgent SM count selector exposed in UI and CLI.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TargetSmChoice {
    /// Run unpartitioned (all SMs shared).
    Unpartitioned,
    /// Let [`coreweir::roofline::RooflineEtaController`] choose the optimal SM partition dynamically.
    Auto,
    /// Pin a fixed urgent SM count (snapped to device alignment).
    Fixed(u32),
}

/// Single bounded telemetry sample pushed into [`DesktopSnapshot::history`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TelemetrySample {
    pub timestamp_s: f64,
    pub gpu_util_pct: Option<u32>,
    pub mem_util_pct: Option<u32>,
    pub power_w: Option<f64>,
    pub power_limit_w: Option<f64>,
    pub temp_c: Option<u32>,
    pub sm_clock_mhz: Option<u32>,
    pub urgent_sms: Option<u32>,
    pub background_sms: Option<u32>,
    pub soh_score: Option<f64>,
    pub host_cpu_util_pct: Option<f64>,
    pub proc_rss_bytes: Option<u64>,
}

/// Active GPU process enriched with resolved OS executable name.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ObservedGpuProcess {
    pub pid: u32,
    pub name: Option<String>,
    pub kind: GpuProcessKind,
    pub used_gpu_memory_bytes: Option<u64>,
    pub sm_util_pct: Option<u32>,
    pub mem_util_pct: Option<u32>,
    pub enc_util_pct: Option<u32>,
    pub dec_util_pct: Option<u32>,
}

/// Bounded decision/misuse event entry retained in [`DesktopSnapshot::decisions`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DecisionEntry {
    pub seq: u64,
    pub timestamp_s: f64,
    pub action: String,
    pub profile_label: String,
    pub regime: Option<WorkloadRegime>,
    pub reason: String,
    pub power_cap_w: Option<f64>,
}

/// Honest GPU availability state (never fabricated).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum GpuAvailability {
    Available(DeviceCapabilities),
    Unavailable(SystemDiagnostics),
}

/// Result of a minimal `%smid` verification probe.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SmidProbeSnapshot {
    pub timestamp_ms: u64,
    pub slice_enabled: bool,
    pub urgent_sms_target: i32,
    pub total_sms: i32,
    pub urgent_smids: Vec<i32>,
    pub bg_smids: Vec<i32>,
    pub disjoint: bool,
    pub paused_by_guard: bool,
    pub note: String,
}


/// Result of [`DesktopEngine::run_continuity_integrity_check`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContinuityReport {
    pub duration_ms: u64,
    pub urgent_ops: u64,
    pub bg_ops: u64,
    pub urgent_p50_ms: f64,
    pub urgent_p99_ms: f64,
    pub bg_ops_per_s: f64,
    pub switch_count: usize,
    pub active_profiles_used: Vec<String>,
    pub output_crc_verified: bool,
    pub urgent_max_abs_err: f64,
    pub bg_max_abs_err: f64,
    pub stalled: bool,
    pub probe_paused_during_busy: bool,
    pub spin_probes_during_busy: u64,
    pub partition_mechanism: String,
    /// Paired Baseline (Unpartitioned) vs. Optimized (SM-sliced) hardware savings.
    pub savings: Option<AbSavingsMetrics>,
}

/// Complete immutable snapshot cloned out of the single-owner worker for UI/CLI consumers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DesktopSnapshot {
    pub availability: GpuAvailability,
    pub diagnostics: SystemDiagnostics,
    pub mode: OptimizerMode,
    pub target_sm_choice: TargetSmChoice,
    pub power_tailor_enabled: bool,
    pub power_tailor_mode: PowerTailorMode,
    pub power_tailor_notice: Option<String>,
    pub recommended_power_cap_w: Option<f64>,
    pub applied_power_cap_w: Option<f64>,
    pub latest_gpu: Option<GpuSnapshot>,
    pub latest_os: Option<OsHostSnapshot>,
    pub proc_rss_bytes: Option<u64>,
    pub soh_score: Option<f64>,
    pub thermal_headroom_c: Option<f64>,
    pub active_profile: Option<PartitionProfile>,
    pub available_profiles: Vec<PartitionProfile>,
    pub regime: Option<WorkloadRegime>,
    pub history: RingBuffer<TelemetrySample, TELEMETRY_HISTORY_CAP>,
    pub decisions: VecDeque<DecisionEntry>,
    pub processes: Vec<ObservedGpuProcess>,
    pub alerts: Vec<MisuseAlert>,
    pub probe_policy: ProbePolicy,
    pub last_smid_probe: Option<SmidProbeSnapshot>,
    pub last_continuity: Option<ContinuityReport>,
    pub savings: SavingsSummary,
    pub background_running: bool,
    pub tick_count: u64,
    pub last_error: Option<String>,
}

impl DesktopSnapshot {
    fn initial(cfg: &DesktopConfig, diagnostics: SystemDiagnostics) -> Self {
        Self {
            availability: GpuAvailability::Unavailable(diagnostics.clone()),
            diagnostics,
            mode: cfg.initial_mode,
            target_sm_choice: cfg.initial_target_sms,
            power_tailor_enabled: cfg.power_tailor_enabled,
            power_tailor_mode: if cfg.power_tailor_enabled {
                PowerTailorMode::Advisory
            } else {
                PowerTailorMode::Off
            },
            power_tailor_notice: None,
            recommended_power_cap_w: None,
            applied_power_cap_w: None,
            latest_gpu: None,
            latest_os: None,
            proc_rss_bytes: None,
            soh_score: None,
            thermal_headroom_c: None,
            active_profile: None,
            available_profiles: Vec::new(),
            regime: None,
            history: RingBuffer::new(),
            decisions: VecDeque::with_capacity(DECISION_LOG_CAP),
            processes: Vec::with_capacity(PROCESS_TABLE_CAP),
            alerts: Vec::with_capacity(8),
            probe_policy: ProbePolicy::AllowMinimal,
            last_smid_probe: None,
            last_continuity: None,
            savings: SavingsSummary::default(),
            background_running: false,
            tick_count: 0,
            last_error: None,
        }
    }
}

/// Typed control commands processed exclusively by the single-owner worker actor.
#[derive(Debug, Clone)]
pub enum EngineCommand {
    SetMode(OptimizerMode),
    SetTargetSms(TargetSmChoice),
    SetPowerTailor(bool),
    ProbeSmid,
    RunContinuityCheck {
        duration_ms: u64,
    },
    ApplyCooperativeObservation {
        latencies_ms: Vec<f64>,
        urgent_ops_completed: u64,
        bg_progress: f64,
        energy_j: f64,
        duration_s: f64,
    },
    AdmitUrgentLaunch {
        q_waiting: usize,
        queue_delay_ms: f64,
    },
    TickNow,
    Shutdown,
}

#[derive(Debug)]
pub(super) enum CommandReply {
    Ack(Result<()>),
    Continuity(Result<ContinuityReport>),
    Cbf(Result<Option<CbfDecision>>),
}

pub(super) struct PendingReply {
    done: Mutex<Option<CommandReply>>,
    cv: Condvar,
}

impl PendingReply {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            done: Mutex::new(None),
            cv: Condvar::new(),
        })
    }

    pub(super) fn complete(&self, reply: CommandReply) {
        let mut g = self.done.lock().unwrap_or_else(|e| e.into_inner());
        *g = Some(reply);
        self.cv.notify_all();
    }

    fn wait(&self) -> CommandReply {
        let mut g = self.done.lock().unwrap_or_else(|e| e.into_inner());
        while g.is_none() {
            g = self.cv.wait(g).unwrap_or_else(|e| e.into_inner());
        }
        g.take().expect("checked is_some")
    }
}

pub(super) struct QueuedCommand {
    pub(super) cmd: EngineCommand,
    pub(super) reply: Option<Arc<PendingReply>>,
}

pub(super) struct WorkerShared {
    pub(super) queue: VecDeque<QueuedCommand>,
    pub(super) background_enabled: bool,
    pub(super) shutdown: bool,
    pub(super) poll_interval: Duration,
}

/// Tier C cooperative workload handle allowing in-process tasks to query active Green Context
/// partitions and submit measured observations to the single-owner [`DesktopEngine`] actor.
#[derive(Clone)]
pub struct CooperativeWorkloadHandle {
    shared: Arc<(Mutex<WorkerShared>, Condvar)>,
    snapshot: Arc<RwLock<DesktopSnapshot>>,
    _coop_token: Option<Arc<()>>,
}

impl CooperativeWorkloadHandle {
    /// Returns a cloned [`DesktopSnapshot`] from the shared engine state.
    #[must_use]
    pub fn snapshot(&self) -> DesktopSnapshot {
        self.snapshot
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Returns the currently active [`PartitionProfile`], if a GPU backend is active.
    #[must_use]
    pub fn active_partition(&self) -> Option<PartitionProfile> {
        self.snapshot
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .active_profile
            .clone()
    }

    /// Evaluates fast-timescale CBF admission on the single-owner worker before an urgent launch.
    pub fn admit_urgent_launch(
        &self,
        q_waiting: usize,
        queue_delay_ms: f64,
    ) -> Result<Option<CbfDecision>> {
        let reply = send_sync_command(
            &self.shared,
            EngineCommand::AdmitUrgentLaunch {
                q_waiting,
                queue_delay_ms,
            },
        );
        match reply {
            CommandReply::Cbf(res) => res,
            CommandReply::Ack(Err(e)) => Err(e),
            _ => Ok(None),
        }
    }

    /// Reports measured cooperative window telemetry to drive live Roofline adaptation.
    pub fn report_window_metrics(
        &self,
        latencies_ms: Vec<f64>,
        urgent_ops_completed: u64,
        bg_progress: f64,
        energy_j: f64,
        duration_s: f64,
    ) -> Result<()> {
        let reply = send_sync_command(
            &self.shared,
            EngineCommand::ApplyCooperativeObservation {
                latencies_ms,
                urgent_ops_completed,
                bg_progress,
                energy_j,
                duration_s,
            },
        );
        match reply {
            CommandReply::Ack(res) => res,
            _ => Ok(()),
        }
    }

    /// Runs the dual-stream live CUDA continuity and CPU-reference verification check.
    pub fn run_continuity_check(&self, duration_ms: u64) -> Result<ContinuityReport> {
        let reply = send_sync_command(
            &self.shared,
            EngineCommand::RunContinuityCheck { duration_ms },
        );
        match reply {
            CommandReply::Continuity(res) => res,
            CommandReply::Ack(Err(e)) => Err(e),
            _ => Err(CoreWeirError::Backend(
                "Unexpected reply for continuity check".to_string(),
            )),
        }
    }
}

/// Single-owner actor engine managing GPU/OS telemetry, misuse guardrails, power-cap tailoring,
/// and hardware Green Context SM optimization.
pub struct DesktopEngine {
    shared: Arc<(Mutex<WorkerShared>, Condvar)>,
    snapshot: Arc<RwLock<DesktopSnapshot>>,
    coop_token: Arc<()>,
    worker_thread: Option<JoinHandle<()>>,
}

fn pending_diagnostics_placeholder() -> SystemDiagnostics {
    SystemDiagnostics {
        os: std::env::consts::OS.to_string(),
        arch: std::env::consts::ARCH.to_string(),
        compiled_features: Vec::new(),
        nvml_available: false,
        cuda_driver_available: false,
        green_ctx_supported: false,
        os_telemetry_available: false,
        driver_version: None,
        nvml_version: None,
        compute_mode: None,
        probed_paths: Vec::new(),
        diagnostics: Vec::new(),
        remediation_steps: Vec::new(),
        summary: "Probing device capabilities on worker thread...".to_string(),
    }
}

impl DesktopEngine {
    /// Initializes [`DesktopEngine`] and spawns its dedicated single-owner worker thread.
    ///
    /// Always succeeds even on hosts without NVIDIA GPUs/drivers, recording explicit
    /// [`GpuAvailability::Unavailable`] diagnostics without fabricating GPU telemetry.
    #[must_use]
    pub fn new(cfg: DesktopConfig) -> Self {
        let poll_interval = Duration::from_millis(cfg.poll_interval_ms.clamp(50, 5_000));
        let snapshot = Arc::new(RwLock::new(DesktopSnapshot::initial(
            &cfg,
            pending_diagnostics_placeholder(),
        )));
        let shared = Arc::new((
            Mutex::new(WorkerShared {
                queue: VecDeque::with_capacity(32),
                background_enabled: false,
                shutdown: false,
                poll_interval,
            }),
            Condvar::new(),
        ));
        let coop_token = Arc::new(());

        let init_done = PendingReply::new();
        let shared_w = Arc::clone(&shared);
        let snap_w = Arc::clone(&snapshot);
        #[cfg(any(feature = "cuda", feature = "driver"))]
        let coop_w = Arc::downgrade(&coop_token);
        let init_w = Arc::clone(&init_done);

        let worker_thread = thread::Builder::new()
            .name("coreweir-desktop-worker".to_string())
            .spawn(move || {
                #[cfg(any(feature = "cuda", feature = "driver"))]
                let mut runtime = WorkerRuntime::new(cfg, snap_w, coop_w);
                #[cfg(not(any(feature = "cuda", feature = "driver")))]
                let mut runtime = WorkerRuntime::new(cfg, snap_w);
                runtime.publish_snapshot();
                init_w.complete(CommandReply::Ack(Ok(())));
                runtime.run_loop(shared_w);
            })
            .expect("spawn coreweir-desktop worker thread");

        let _ = init_done.wait();

        Self {
            shared,
            snapshot,
            coop_token,
            worker_thread: Some(worker_thread),
        }
    }

    /// Returns a cloned [`DesktopSnapshot`] safely from any UI or caller thread.
    #[must_use]
    pub fn snapshot(&self) -> DesktopSnapshot {
        self.snapshot
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Borrows the latest [`DesktopSnapshot`] under a read lock without cloning.
    pub fn with_snapshot<R>(&self, f: impl FnOnce(&DesktopSnapshot) -> R) -> R {
        let guard = self.snapshot.read().unwrap_or_else(|e| e.into_inner());
        f(&guard)
    }

    /// Returns a Tier C [`CooperativeWorkloadHandle`] bound to this engine's worker actor.
    ///
    /// While an in-process handle created by this method is alive, lazy CUDA execution handles
    /// remain resident so in-process streams stay valid.
    #[must_use]
    pub fn cooperative_handle(&self) -> CooperativeWorkloadHandle {
        CooperativeWorkloadHandle {
            shared: Arc::clone(&self.shared),
            snapshot: Arc::clone(&self.snapshot),
            _coop_token: Some(Arc::clone(&self.coop_token)),
        }
    }

    /// Returns a lightweight control-bridge [`CooperativeWorkloadHandle`] for out-of-process HTTP
    /// clients that does not pin the lazy CUDA context in GPU VRAM while idle.
    #[must_use]
    pub fn control_bridge_handle(&self) -> CooperativeWorkloadHandle {
        CooperativeWorkloadHandle {
            shared: Arc::clone(&self.shared),
            snapshot: Arc::clone(&self.snapshot),
            _coop_token: None,
        }
    }

    /// Executes a single synchronous telemetry + misuse + optimization tick on the owner thread.
    pub fn tick(&mut self) {
        let _ = send_sync_command(&self.shared, EngineCommand::TickNow);
    }

    /// Starts periodic background polling on the single-owner worker thread.
    pub fn start_background_loop(&mut self) {
        {
            let (lock, cv) = &*self.shared;
            let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
            st.background_enabled = true;
            cv.notify_all();
        }
        let _ = send_sync_command(&self.shared, EngineCommand::TickNow);
    }

    /// Pauses periodic background polling (worker stays alive to preserve `!Sync` CUDA state).
    pub fn stop_background_loop(&mut self) {
        {
            let (lock, cv) = &*self.shared;
            let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
            st.background_enabled = false;
            cv.notify_all();
        }
        let _ = send_sync_command(&self.shared, EngineCommand::TickNow);
    }

    /// Updates optimizer operating mode (`Manual`, `AutoOptimize`, `Paused`).
    pub fn set_optimizer_mode(&mut self, mode: OptimizerMode) {
        let _ = send_sync_command(&self.shared, EngineCommand::SetMode(mode));
    }

    /// Updates target urgent SM allocation (`Unpartitioned`, `Auto`, `Fixed(n)`).
    pub fn set_target_sms(&mut self, target: TargetSmChoice) {
        let _ = send_sync_command(&self.shared, EngineCommand::SetTargetSms(target));
    }

    /// Enables or disables bounded NVML power-cap tailoring.
    pub fn set_power_tailor_enabled(&mut self, enabled: bool) {
        let _ = send_sync_command(&self.shared, EngineCommand::SetPowerTailor(enabled));
    }

    /// Requests a minimal (`<= 50_000` spin cycles) `%smid` verification probe if permitted by [`crate::misuse::ProbeGuard`].
    pub fn request_smid_probe(&mut self) {
        let _ = send_sync_command(&self.shared, EngineCommand::ProbeSmid);
    }

    /// Executes the live dual-stream CUDA workload + adaptive partition switching + CPU reference verification.
    pub fn run_continuity_integrity_check(&mut self, duration_ms: u64) -> Result<ContinuityReport> {
        let reply = send_sync_command(
            &self.shared,
            EngineCommand::RunContinuityCheck { duration_ms },
        );
        match reply {
            CommandReply::Continuity(res) => res,
            CommandReply::Ack(Err(e)) => Err(e),
            _ => Err(CoreWeirError::Backend(
                "Unexpected reply from continuity worker".to_string(),
            )),
        }
    }
}

impl Drop for DesktopEngine {
    fn drop(&mut self) {
        {
            let (lock, cv) = &*self.shared;
            let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
            st.shutdown = true;
            st.background_enabled = false;
            cv.notify_all();
        }
        if let Some(handle) = self.worker_thread.take() {
            let _ = handle.join();
        }
    }
}

fn send_sync_command(
    shared: &Arc<(Mutex<WorkerShared>, Condvar)>,
    cmd: EngineCommand,
) -> CommandReply {
    let reply = PendingReply::new();
    {
        let (lock, cv) = &**shared;
        let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
        if st.shutdown {
            return CommandReply::Ack(Err(CoreWeirError::Backend(
                "DesktopEngine worker already shut down".to_string(),
            )));
        }
        st.queue.push_back(QueuedCommand {
            cmd,
            reply: Some(Arc::clone(&reply)),
        });
        cv.notify_all();
    }
    reply.wait()
}
