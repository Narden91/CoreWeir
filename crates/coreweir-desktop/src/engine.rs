//! Single-owner worker actor managing `!Sync` CUDA/NVML handles, bounded telemetry rings,
//! adaptive Green Context SM partitioning, and live continuity/CRC verification.

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Condvar, Mutex, RwLock};
#[cfg(any(feature = "cuda", feature = "driver"))]
use std::sync::Weak;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

#[cfg(any(feature = "cuda", feature = "driver"))]
use coreweir::_internal::stats::quantiles_p50_p95_p99;
use coreweir::backend::{DeviceCapabilities, PartitionProfile};
#[cfg(any(feature = "nvml", feature = "driver"))]
use coreweir::backend::{GpuVendor, PartitionCapability};
use coreweir::error::{CoreWeirError, Result};
use coreweir::nvml::{GpuProcessInfo, GpuProcessKind, GpuSnapshot};
use coreweir::os_telemetry::{
    read_current_proc_rss_bytes, resolve_process_name, OsHostSnapshot, OsTelemetryProvider,
};
use coreweir::roofline::{
    CbfAdmissionGate, CbfDecision, RooflineConfig, RooflineEtaController, RooflineObservation,
    WorkloadRegime,
};

#[cfg(any(feature = "cuda", feature = "driver"))]
use coreweir::backend::{CudaStreamPriorityBackend, GpuPartitionBackend};
#[cfg(any(feature = "cuda", feature = "driver"))]
use coreweir::controller::GreenContextPool;
#[cfg(feature = "driver")]
use coreweir::cuda_driver::CudaDriver;
#[cfg(any(feature = "cuda", feature = "driver"))]
use coreweir::silicon::{CudaBuffer, CudaEvent, CudaStream, SiliconController};
#[cfg(feature = "driver")]
use coreweir::silicon::{evaluate_split_safety_default, CudaDeviceMeta};

#[cfg(feature = "nvml")]
use coreweir::nvml::NvmlMonitor;

use crate::diagnostics::SystemDiagnostics;
use crate::misuse::{
    MisuseAlert, MisuseDetector, PowerTailorAdvisor, PowerTailorMode, ProbeGuard, ProbePolicy,
};
#[cfg(any(feature = "cuda", feature = "driver"))]
use crate::misuse::MAX_PROBE_SPIN_CYCLES;
use crate::ring::RingBuffer;

/// Fixed capacity of the telemetry sample history ring buffer.
pub const TELEMETRY_HISTORY_CAP: usize = 240;

/// Maximum retained optimizer/misuse decision entries.
pub const DECISION_LOG_CAP: usize = 128;

/// Maximum retained per-tick GPU process entries.
pub const PROCESS_TABLE_CAP: usize = 64;

#[cfg(feature = "nvml")]
/// Minimum interval between NVML `running_processes()` queries so NVML's utilization cursor
/// accumulates real samples instead of flickering to `None` on sub-second polls.
const PROCESS_QUERY_MIN_INTERVAL: Duration = Duration::from_millis(1_000);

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
    /// Let [`RooflineEtaController`] choose the optimal SM partition dynamically.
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

/// Hardware-measured paired A/B optimization savings comparing unpartitioned baseline vs.
/// SM-partitioned execution on the live GPU (never fabricated; negative values report regression).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AbSavingsMetrics {
    pub baseline_profile: String,
    pub optimized_profile: String,
    pub baseline_urgent_p50_ms: f64,
    pub baseline_urgent_p99_ms: f64,
    pub optimized_urgent_p50_ms: f64,
    pub optimized_urgent_p99_ms: f64,
    /// `(baseline_p99 - optimized_p99) / baseline_p99 * 100.0`; negative means regression.
    pub p99_latency_saved_pct: f64,
    /// `baseline_p99 / optimized_p99` (`None` when optimized latency is non-positive).
    pub p99_speedup_x: Option<f64>,
    /// Urgent latency SLA target (ms) calibrated from solo GPU execution and shared by both arms.
    pub sla_ms: f64,
    pub baseline_sla_pct: f64,
    pub optimized_sla_pct: f64,
    pub baseline_bg_ops_per_s: f64,
    pub optimized_bg_ops_per_s: f64,
    /// `optimized_bg_ops_per_s / baseline_bg_ops_per_s * 100.0`.
    pub bg_throughput_retained_pct: Option<f64>,
    pub baseline_power_w: Option<f64>,
    pub optimized_power_w: Option<f64>,
    pub baseline_energy_j: Option<f64>,
    pub optimized_energy_j: Option<f64>,
    /// SLA-compliant urgent completions per Joule ($\eta_{\mathrm{CW}}$) on unpartitioned baseline.
    pub baseline_eta_cw: Option<f64>,
    /// SLA-compliant urgent completions per Joule ($\eta_{\mathrm{CW}}$) on optimized SM slice.
    pub optimized_eta_cw: Option<f64>,
    /// Relative $\eta_{\mathrm{CW}}$ improvement `(opt - base) / base * 100.0` (when `base > 0`).
    pub eta_cw_gain_pct: Option<f64>,
    /// Energy per SLA-compliant op saved `(1 - base_eta / opt_eta) * 100.0` (when `opt > 0`).
    pub energy_per_op_saved_pct: Option<f64>,
    pub urgent_sms_isolated: u32,
    pub background_sms_isolated: u32,
    pub total_sms: u32,
    pub smid_disjoint_verified: bool,
    /// Measured GPU VRAM reclaimed (bytes) when the lazy CUDA context releases after the check.
    pub cuda_vram_reclaimed_bytes: Option<u64>,
}

/// Pure input pair for [`AbSavingsMetrics::from_paired_arms`].
#[derive(Debug, Clone)]
pub struct PairedArmInput {
    pub profile_label: String,
    pub urgent_p50_ms: f64,
    pub urgent_p99_ms: f64,
    pub urgent_ops: u64,
    pub sla_compliant_ops: u64,
    pub bg_ops_per_s: f64,
    pub power_w: Option<f64>,
    pub energy_j: Option<f64>,
}

impl AbSavingsMetrics {
    /// Computes honest paired A/B savings from baseline (unpartitioned) and optimized arms.
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn from_paired_arms(
        baseline: &PairedArmInput,
        optimized: &PairedArmInput,
        sla_ms: f64,
        urgent_sms_isolated: u32,
        background_sms_isolated: u32,
        total_sms: u32,
        smid_disjoint_verified: bool,
        cuda_vram_reclaimed_bytes: Option<u64>,
    ) -> Self {
        let p99_latency_saved_pct =
            if baseline.urgent_p99_ms.is_finite() && baseline.urgent_p99_ms > 1e-9 {
                ((baseline.urgent_p99_ms - optimized.urgent_p99_ms) / baseline.urgent_p99_ms)
                    * 100.0
            } else {
                0.0
            };
        let p99_speedup_x = (baseline.urgent_p99_ms.is_finite()
            && optimized.urgent_p99_ms.is_finite()
            && baseline.urgent_p99_ms > 0.0
            && optimized.urgent_p99_ms > 1e-9)
            .then_some(baseline.urgent_p99_ms / optimized.urgent_p99_ms);

        let baseline_sla_pct = if baseline.urgent_ops > 0 {
            (baseline.sla_compliant_ops as f64 / baseline.urgent_ops as f64) * 100.0
        } else {
            0.0
        };
        let optimized_sla_pct = if optimized.urgent_ops > 0 {
            (optimized.sla_compliant_ops as f64 / optimized.urgent_ops as f64) * 100.0
        } else {
            0.0
        };

        let bg_throughput_retained_pct =
            (baseline.bg_ops_per_s.is_finite() && baseline.bg_ops_per_s > 1e-9)
                .then_some((optimized.bg_ops_per_s / baseline.bg_ops_per_s) * 100.0);

        let baseline_eta_cw = baseline
            .energy_j
            .filter(|e| e.is_finite() && *e > 1e-6)
            .map(|e| (baseline.sla_compliant_ops as f64) / e);
        let optimized_eta_cw = optimized
            .energy_j
            .filter(|e| e.is_finite() && *e > 1e-6)
            .map(|e| (optimized.sla_compliant_ops as f64) / e);

        let (eta_cw_gain_pct, energy_per_op_saved_pct) =
            match (baseline_eta_cw, optimized_eta_cw) {
                (Some(b), Some(o)) if b > 1e-9 && o > 1e-9 => (
                    Some(((o - b) / b) * 100.0),
                    Some((1.0 - (b / o)) * 100.0),
                ),
                (Some(b), Some(o)) if b <= 1e-9 && o > 1e-9 => (None, Some(100.0)),
                _ => (None, None),
            };

        Self {
            baseline_profile: baseline.profile_label.clone(),
            optimized_profile: optimized.profile_label.clone(),
            baseline_urgent_p50_ms: baseline.urgent_p50_ms,
            baseline_urgent_p99_ms: baseline.urgent_p99_ms,
            optimized_urgent_p50_ms: optimized.urgent_p50_ms,
            optimized_urgent_p99_ms: optimized.urgent_p99_ms,
            p99_latency_saved_pct,
            p99_speedup_x,
            sla_ms,
            baseline_sla_pct,
            optimized_sla_pct,
            baseline_bg_ops_per_s: baseline.bg_ops_per_s,
            optimized_bg_ops_per_s: optimized.bg_ops_per_s,
            bg_throughput_retained_pct,
            baseline_power_w: baseline.power_w,
            optimized_power_w: optimized.power_w,
            baseline_energy_j: baseline.energy_j,
            optimized_energy_j: optimized.energy_j,
            baseline_eta_cw,
            optimized_eta_cw,
            eta_cw_gain_pct,
            energy_per_op_saved_pct,
            urgent_sms_isolated,
            background_sms_isolated,
            total_sms,
            smid_disjoint_verified,
            cuda_vram_reclaimed_bytes,
        }
    }
}

/// Live session and paired A/B optimization savings tracked without fabricated baselines.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SavingsSummary {
    /// Hardware baseline power management limit recorded at startup (Watts).
    pub baseline_power_limit_w: Option<f64>,
    /// Active power-cap reduction `baseline_limit - applied_cap` in Watts (only under `AutoCap`).
    pub active_power_cap_delta_w: Option<f64>,
    /// Active power-cap reduction percentage vs. baseline limit (only under `AutoCap`).
    pub active_power_cap_delta_pct: Option<f64>,
    /// Read-only advisory cap delta `baseline_limit - recommended_cap` in Watts (`Advisory`).
    pub advisory_power_cap_delta_w: Option<f64>,
    /// Cumulative energy headroom saved while `AutoCap` actively caps a loaded GPU (Wh).
    pub cumulative_power_cap_saved_wh: f64,
    /// Seconds spent actively capping a loaded GPU under `AutoCap`.
    pub active_cap_seconds: f64,
    /// This desktop app's own live GPU VRAM allocation reported by NVML (`Some(0)` while idle).
    pub app_gpu_vram_bytes: Option<u64>,
    /// Measured GPU VRAM reclaimed (bytes) when lazy CUDA context released after probing/benchmarking.
    pub lazy_cuda_vram_reclaimed_bytes: Option<u64>,
    /// Number of partitioned SM profiles swept in the latest paired auto-tune run.
    #[serde(default)]
    pub profiles_swept: usize,
    /// Relative discrepancy (%) between NVML hardware energy counter and sampled power integral in the latest sweep.
    #[serde(default)]
    pub energy_discrepancy_pct: Option<f64>,
    /// Memory-bound Triad control `p99` latency (ms) measured during the latest continuity check.
    #[serde(default)]
    pub triad_control_p99_ms: Option<f64>,
    /// Latest paired A/B SM optimization savings from a live hardware check.
    pub last_ab: Option<AbSavingsMetrics>,
}

impl SavingsSummary {
    /// Updates live Power Tailor savings metrics honestly without claiming idle Watt savings.
    ///
    /// Cumulative `Wh` only integrates when `AutoCap` is active, `applied_cap_w < baseline_limit_w`,
    /// and the GPU is actively loaded near its applied cap (`power_w >= applied_cap_w * 0.92` or
    /// `sw_power_cap` throttle active).
    pub fn update_power_tailor(
        &mut self,
        mode: PowerTailorMode,
        baseline_limit_w: Option<f64>,
        applied_cap_w: Option<f64>,
        recommended_cap_w: Option<f64>,
        gpu_snap: Option<&GpuSnapshot>,
        dt_s: f64,
    ) {
        self.baseline_power_limit_w = baseline_limit_w;
        self.active_power_cap_delta_w = None;
        self.active_power_cap_delta_pct = None;
        self.advisory_power_cap_delta_w = None;

        let Some(base_w) = baseline_limit_w.filter(|w| w.is_finite() && *w > 0.0) else {
            return;
        };

        match mode {
            PowerTailorMode::AutoCap => {
                if let Some(app_w) = applied_cap_w.filter(|w| w.is_finite() && *w > 0.0) {
                    let delta_w = (base_w - app_w).max(0.0);
                    self.active_power_cap_delta_w = Some(delta_w);
                    self.active_power_cap_delta_pct = Some((delta_w / base_w) * 100.0);
                    if delta_w > 0.1 && dt_s.is_finite() && dt_s > 0.0 {
                        let cap_engaged = gpu_snap.is_some_and(|g| {
                            let near_cap = g
                                .power_w
                                .is_some_and(|p| p.is_finite() && p >= app_w * 0.92);
                            let sw_cap_bit = g
                                .throttle_labels
                                .iter()
                                .any(|l| l.eq_ignore_ascii_case("sw_power_cap"));
                            near_cap || sw_cap_bit
                        });
                        if cap_engaged {
                            self.active_cap_seconds += dt_s;
                            self.cumulative_power_cap_saved_wh += (delta_w * dt_s) / 3600.0;
                        }
                    }
                }
            }
            PowerTailorMode::Advisory => {
                if let Some(rec_w) = recommended_cap_w.filter(|w| w.is_finite() && *w > 0.0) {
                    self.advisory_power_cap_delta_w = Some((base_w - rec_w).max(0.0));
                }
            }
            PowerTailorMode::Off => {}
        }
    }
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
enum CommandReply {
    Ack(Result<()>),
    Continuity(Result<ContinuityReport>),
    Cbf(Result<Option<CbfDecision>>),
}

struct PendingReply {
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

    fn complete(&self, reply: CommandReply) {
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

struct QueuedCommand {
    cmd: EngineCommand,
    reply: Option<Arc<PendingReply>>,
}

struct WorkerShared {
    queue: VecDeque<QueuedCommand>,
    background_enabled: bool,
    shutdown: bool,
    poll_interval: Duration,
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

    /// Requests a minimal (`<= 50_000` spin cycles) `%smid` verification probe if permitted by [`ProbeGuard`].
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

#[cfg(any(feature = "cuda", feature = "driver"))]
struct CudaExecutionState {
    silicon: SiliconController,
    green_pool: Option<GreenContextPool>,
    prio_backend: Option<CudaStreamPriorityBackend>,
}

#[cfg(feature = "driver")]
fn build_profiles_from_meta(meta: &CudaDeviceMeta) -> Vec<PartitionProfile> {
    let total = meta.sm_info.total_sms.max(0);
    let total_u32 = total as u32;
    let mut profiles = Vec::new();
    if meta.supports_green_ctx {
        profiles.push(PartitionProfile {
            index: 0,
            label: "unpartitioned".to_string(),
            compute_units_per_class: vec![total_u32, total_u32],
            urgent_units: total_u32,
            background_units: total_u32,
            is_partitioned: false,
            capability: PartitionCapability::HardwareGreenContext,
            urgent_stream: 0,
            background_stream: 0,
        });
        let min_p = meta.sm_info.min_partition_size.max(1);
        let align = meta
            .sm_info
            .min_partition_size
            .max(meta.sm_info.coscheduled_alignment)
            .max(1);
        let mut seen_snapped = std::collections::BTreeSet::new();
        for target in [8_i32, 16, 24] {
            let aligned = (target / align) * align;
            let snapped = meta.sm_info.min_partition_size.max(aligned);
            if snapped < min_p || total - snapped < min_p || !seen_snapped.insert(snapped) {
                continue;
            }
            if !evaluate_split_safety_default(&meta.sm_info, snapped, None).passed {
                continue;
            }
            let bg = (total - snapped).max(0) as u32;
            let u = snapped as u32;
            profiles.push(PartitionProfile {
                index: profiles.len(),
                label: format!("green_{u}u_{bg}b"),
                compute_units_per_class: vec![u, bg],
                urgent_units: u,
                background_units: bg,
                is_partitioned: true,
                capability: PartitionCapability::HardwareGreenContext,
                urgent_stream: 0,
                background_stream: 0,
            });
        }
    } else {
        profiles.push(PartitionProfile {
            index: 0,
            label: "unpartitioned".to_string(),
            compute_units_per_class: vec![total_u32, total_u32],
            urgent_units: total_u32,
            background_units: total_u32,
            is_partitioned: false,
            capability: PartitionCapability::StreamPriority,
            urgent_stream: 0,
            background_stream: 0,
        });
        profiles.push(PartitionProfile {
            index: 1,
            label: "stream_priority_high".to_string(),
            compute_units_per_class: vec![total_u32, total_u32],
            urgent_units: total_u32,
            background_units: total_u32,
            is_partitioned: true,
            capability: PartitionCapability::StreamPriority,
            urgent_stream: 0,
            background_stream: 0,
        });
    }
    profiles
}

struct WorkerRuntime {
    shared_snapshot: Arc<RwLock<DesktopSnapshot>>,
    #[cfg(any(feature = "cuda", feature = "driver"))]
    coop_handles: Weak<()>,
    origin: Instant,
    last_tick: Instant,
    diagnostics: SystemDiagnostics,
    availability: GpuAvailability,
    capabilities: Option<DeviceCapabilities>,
    os_provider: Option<OsTelemetryProvider>,
    #[cfg(feature = "nvml")]
    nvml_monitor: Option<NvmlMonitor>,
    #[cfg(any(feature = "cuda", feature = "driver"))]
    cuda_device_index: Option<i32>,
    #[cfg(feature = "driver")]
    cuda_meta: Option<CudaDeviceMeta>,
    #[cfg(any(feature = "cuda", feature = "driver"))]
    cuda_exec: Option<CudaExecutionState>,
    roofline: RooflineEtaController,
    cbf: Option<CbfAdmissionGate>,
    profiles: Vec<PartitionProfile>,
    active_profile_idx: usize,
    misuse: MisuseDetector,
    probe_guard: ProbeGuard,
    power_tailor: PowerTailorAdvisor,
    mode: OptimizerMode,
    target_sm_choice: TargetSmChoice,
    power_tailor_enabled: bool,
    baseline_power_limit_w: Option<f64>,
    power_tailor_notice: Option<String>,
    recommended_power_cap_w: Option<f64>,
    applied_power_cap_w: Option<f64>,
    latest_gpu: Option<GpuSnapshot>,
    latest_os: Option<OsHostSnapshot>,
    proc_rss_bytes: Option<u64>,
    soh_score: Option<f64>,
    thermal_headroom_c: Option<f64>,
    regime: Option<WorkloadRegime>,
    history: RingBuffer<TelemetrySample, TELEMETRY_HISTORY_CAP>,
    decisions: VecDeque<DecisionEntry>,
    processes: Vec<ObservedGpuProcess>,
    cached_raw_procs: Vec<GpuProcessInfo>,
    #[cfg(feature = "nvml")]
    last_process_poll: Option<Instant>,
    pid_name_cache: HashMap<u32, Option<String>>,
    alerts: Vec<MisuseAlert>,
    last_smid_probe: Option<SmidProbeSnapshot>,
    last_continuity: Option<ContinuityReport>,
    savings: SavingsSummary,
    background_running: bool,
    tick_count: u64,
    decision_seq: u64,
    last_error: Option<String>,
}

impl WorkerRuntime {
    fn new(
        cfg: DesktopConfig,
        shared_snapshot: Arc<RwLock<DesktopSnapshot>>,
        #[cfg(any(feature = "cuda", feature = "driver"))] coop_handles: Weak<()>,
    ) -> Self {
        let origin = Instant::now();
        let diagnostics = SystemDiagnostics::probe_device(cfg.device_index);
        let os_provider = OsTelemetryProvider::new().ok();

        #[allow(unused_mut)]
        let mut profiles: Vec<PartitionProfile> = Vec::new();
        #[allow(unused_mut)]
        let mut capabilities: Option<DeviceCapabilities> = None;
        #[allow(unused_mut)]
        let mut baseline_power_limit_w: Option<f64> = None;

        #[cfg(feature = "nvml")]
        let (nvml_monitor, nvml_out_of_range) = match NvmlMonitor::device_count() {
            Ok(count) if cfg.device_index >= count => (None, true),
            Ok(_) => (NvmlMonitor::new(cfg.device_index).ok(), false),
            Err(_) => (None, false),
        };
        #[cfg(not(feature = "nvml"))]
        let nvml_out_of_range = false;

        #[cfg(feature = "nvml")]
        if let Some(ref mon) = nvml_monitor {
            let pci_bus_id = mon.pci_bus_id();
            let power_bounds_w = mon.power_limit_bounds_w().ok().flatten();
            let power_default_limit_w = mon.power_default_limit_w();
            baseline_power_limit_w = mon
                .power_management_limit_w()
                .or(power_default_limit_w);
            capabilities = Some(DeviceCapabilities {
                device_index: cfg.device_index,
                name: mon
                    .device_name()
                    .unwrap_or_else(|| format!("NVIDIA GPU {}", cfg.device_index)),
                vendor: GpuVendor::Nvidia,
                compute_capability: None,
                total_compute_units: 0,
                min_partition_size: 0,
                partition_alignment: 0,
                l2_cache_bytes: 0,
                total_memory_bytes: mon.memory_total_bytes().unwrap_or(0),
                pci_bus_id,
                partition_capability: PartitionCapability::None,
                supports_balanced_wq: false,
                supports_power_cap: mon.supports_power_cap(),
                supports_hw_energy: mon.read_energy_mj().ok().flatten().is_some(),
                power_bounds_w,
                power_default_limit_w,
            });
        }

        #[cfg(feature = "driver")]
        let mut cuda_device_index: Option<i32> = None;
        #[cfg(feature = "driver")]
        let mut cuda_meta: Option<CudaDeviceMeta> = None;

        #[cfg(feature = "driver")]
        if !nvml_out_of_range {
            if let Ok(drv) = CudaDriver::load() {
                if let Ok(cuda_count) = drv.device_count() {
                    if cuda_count > 0 {
                        let nvml_pci = capabilities
                            .as_ref()
                            .and_then(|c| c.pci_bus_id.as_deref())
                            .map(str::to_owned);

                        let matched_meta: Option<(i32, CudaDeviceMeta)> = if let Some(ref pci) =
                            nvml_pci
                        {
                            let mut probed = Vec::with_capacity(cuda_count as usize);
                            for idx in 0..cuda_count {
                                if let Ok((_, m)) = drv.probe_device_info(idx) {
                                    probed.push((idx, m));
                                }
                            }
                            let fallback_idx = (i64::from(cfg.device_index)
                                < i64::from(cuda_count))
                            .then_some(cfg.device_index);
                            let matched_u32 = coreweir::_internal::pci::find_matching_device_index(
                                Some(pci.as_str()),
                                cuda_count as u32,
                                fallback_idx,
                                |idx| {
                                    probed
                                        .iter()
                                        .find(|(i, _)| *i == idx as i32)
                                        .map(|(_, m)| m.pci_bus_id.clone())
                                },
                            );
                            matched_u32.and_then(|u| {
                                probed.into_iter().find(|(i, _)| *i == u as i32)
                            })
                        } else if i64::from(cfg.device_index) < i64::from(cuda_count) {
                            let idx = cfg.device_index as i32;
                            drv.probe_device_info(idx).ok().map(|(_, m)| (idx, m))
                        } else {
                            None
                        };

                        if let Some((idx, meta)) = matched_meta {
                            cuda_device_index = Some(idx);
                            cuda_meta = Some(meta.clone());
                            profiles = build_profiles_from_meta(&meta);

                            if let Some(ref mut caps) = capabilities {
                                if caps.total_compute_units == 0 {
                                    caps.total_compute_units =
                                        meta.sm_info.total_sms.max(0) as u32;
                                    caps.min_partition_size =
                                        meta.sm_info.min_partition_size.max(0) as u32;
                                    caps.partition_alignment =
                                        meta.sm_info.coscheduled_alignment.max(0) as u32;
                                    caps.compute_capability =
                                        Some(meta.sm_info.compute_capability.clone());
                                    caps.l2_cache_bytes = (meta.sm_info.l2_cache_mb
                                        * 1024.0
                                        * 1024.0)
                                        .round()
                                        .max(0.0)
                                        as u64;
                                    if caps.total_memory_bytes == 0 {
                                        caps.total_memory_bytes = (meta.sm_info.total_memory_mb
                                            * 1024.0
                                            * 1024.0)
                                            .round()
                                            .max(0.0)
                                            as u64;
                                    }
                                    if caps.pci_bus_id.is_none() && !meta.pci_bus_id.is_empty() {
                                        caps.pci_bus_id = Some(meta.pci_bus_id.clone());
                                    }
                                    caps.partition_capability = if meta.supports_green_ctx {
                                        PartitionCapability::HardwareGreenContext
                                    } else {
                                        PartitionCapability::StreamPriority
                                    };
                                    caps.supports_balanced_wq =
                                        meta.supports_green_ctx && meta.supports_balanced_wq;
                                }
                            } else {
                                capabilities = Some(DeviceCapabilities {
                                    device_index: cfg.device_index,
                                    name: meta.sm_info.device_name.clone(),
                                    vendor: GpuVendor::Nvidia,
                                    compute_capability: Some(
                                        meta.sm_info.compute_capability.clone(),
                                    ),
                                    total_compute_units: meta.sm_info.total_sms.max(0) as u32,
                                    min_partition_size: meta.sm_info.min_partition_size.max(0)
                                        as u32,
                                    partition_alignment: meta.sm_info.coscheduled_alignment.max(0)
                                        as u32,
                                    l2_cache_bytes: (meta.sm_info.l2_cache_mb * 1024.0 * 1024.0)
                                        .round()
                                        .max(0.0)
                                        as u64,
                                    total_memory_bytes: (meta.sm_info.total_memory_mb
                                        * 1024.0
                                        * 1024.0)
                                        .round()
                                        .max(0.0)
                                        as u64,
                                    pci_bus_id: (!meta.pci_bus_id.is_empty())
                                        .then_some(meta.pci_bus_id.clone()),
                                    partition_capability: if meta.supports_green_ctx {
                                        PartitionCapability::HardwareGreenContext
                                    } else {
                                        PartitionCapability::StreamPriority
                                    },
                                    supports_balanced_wq: meta.supports_green_ctx
                                        && meta.supports_balanced_wq,
                                    supports_power_cap: false,
                                    supports_hw_energy: false,
                                    power_bounds_w: None,
                                    power_default_limit_w: None,
                                });
                            }
                        }
                    }
                }
            }
        }
        #[cfg(not(feature = "driver"))]
        let _ = nvml_out_of_range;

        let availability = match capabilities.clone() {
            Some(caps) => GpuAvailability::Available(caps),
            None => GpuAvailability::Unavailable(diagnostics.clone()),
        };

        let sla_ms = if cfg.sla_ms.is_finite() && cfg.sla_ms > 0.0 {
            cfg.sla_ms
        } else {
            2.0
        };
        let roofline = RooflineEtaController::new(
            sla_ms,
            RooflineConfig {
                history_cap: DECISION_LOG_CAP,
                enable_power_cap_advisor: cfg.power_tailor_enabled,
                ..RooflineConfig::default()
            },
        )
        .expect("valid default RooflineConfig");

        let cbf = if profiles.len() >= 2 {
            let fallback_idx = profiles.len() - 1;
            let return_idx = 1.min(fallback_idx);
            CbfAdmissionGate::new(sla_ms, profiles.len(), fallback_idx, return_idx, 0.35, 3).ok()
        } else {
            None
        };

        Self {
            mode: cfg.initial_mode,
            target_sm_choice: cfg.initial_target_sms,
            power_tailor_enabled: cfg.power_tailor_enabled,
            shared_snapshot,
            #[cfg(any(feature = "cuda", feature = "driver"))]
            coop_handles,
            origin,
            last_tick: origin,
            diagnostics,
            availability,
            capabilities,
            os_provider,
            #[cfg(feature = "nvml")]
            nvml_monitor,
            #[cfg(any(feature = "cuda", feature = "driver"))]
            cuda_device_index,
            #[cfg(feature = "driver")]
            cuda_meta,
            #[cfg(any(feature = "cuda", feature = "driver"))]
            cuda_exec: None,
            roofline,
            cbf,
            profiles,
            active_profile_idx: 0,
            misuse: MisuseDetector::new(),
            probe_guard: ProbeGuard::default(),
            power_tailor: PowerTailorAdvisor::new(),
            baseline_power_limit_w,
            power_tailor_notice: None,
            recommended_power_cap_w: None,
            applied_power_cap_w: None,
            latest_gpu: None,
            latest_os: None,
            proc_rss_bytes: None,
            soh_score: None,
            thermal_headroom_c: None,
            regime: None,
            history: RingBuffer::new(),
            decisions: VecDeque::with_capacity(DECISION_LOG_CAP),
            processes: Vec::with_capacity(PROCESS_TABLE_CAP),
            cached_raw_procs: Vec::with_capacity(PROCESS_TABLE_CAP),
            #[cfg(feature = "nvml")]
            last_process_poll: None,
            pid_name_cache: HashMap::with_capacity(PROCESS_TABLE_CAP),
            alerts: Vec::with_capacity(8),
            last_smid_probe: None,
            last_continuity: None,
            savings: SavingsSummary {
                baseline_power_limit_w,
                ..SavingsSummary::default()
            },
            background_running: false,
            tick_count: 0,
            decision_seq: 0,
            last_error: None,
        }
    }

    #[cfg(any(feature = "cuda", feature = "driver"))]
    fn has_open_coop_handles(&self) -> bool {
        self.coop_handles.strong_count() > 1
    }

    #[cfg(any(feature = "cuda", feature = "driver"))]
    fn ensure_cuda_exec(&mut self) -> Result<()> {
        if self.cuda_exec.is_some() {
            return Ok(());
        }
        let dev_idx = self.cuda_device_index.ok_or_else(|| CoreWeirError::Cuda {
            code: -5,
            message: "No CUDA SiliconController available for continuity check".to_string(),
        })?;
        let ctrl = SiliconController::new(dev_idx)?;
        let meta = ctrl.query_meta()?;

        let mut green_pool: Option<GreenContextPool> = None;
        let mut prio_backend: Option<CudaStreamPriorityBackend> = None;

        if meta.supports_green_ctx {
            let total = meta.sm_info.total_sms;
            let min_p = meta.sm_info.min_partition_size.max(1);
            let targets: Vec<i32> = [8, 16, 24]
                .into_iter()
                .filter(|&u| u >= min_p && total - u >= min_p)
                .collect();
            if let Ok(pool) =
                GreenContextPool::new_with_options(&ctrl, &targets, meta.supports_balanced_wq)
            {
                self.profiles = pool
                    .pairs()
                    .iter()
                    .enumerate()
                    .map(|(idx, pair)| PartitionProfile {
                        index: idx,
                        label: pair.label.clone(),
                        compute_units_per_class: vec![
                            pair.urgent_sms.max(0) as u32,
                            pair.background_sms.max(0) as u32,
                        ],
                        urgent_units: pair.urgent_sms.max(0) as u32,
                        background_units: pair.background_sms.max(0) as u32,
                        is_partitioned: pair.is_partitioned,
                        capability: PartitionCapability::HardwareGreenContext,
                        urgent_stream: pair.urgent_stream,
                        background_stream: pair.background_stream,
                    })
                    .collect();
                green_pool = Some(pool);
            }
        }

        if green_pool.is_none() {
            if let Ok(mut pb) =
                CudaStreamPriorityBackend::new_with_telemetry(ctrl.device_index(), None)
            {
                self.profiles = pb.profiles().to_vec();
                if self.active_profile_idx < self.profiles.len() {
                    let _ = pb.select_profile(self.active_profile_idx);
                }
                prio_backend = Some(pb);
            }
        }

        if self.active_profile_idx >= self.profiles.len() {
            self.active_profile_idx = 0;
        }
        self.cuda_exec = Some(CudaExecutionState {
            silicon: ctrl,
            green_pool,
            prio_backend,
        });
        Ok(())
    }

    #[cfg(any(feature = "cuda", feature = "driver"))]
    fn release_cuda_exec(&mut self) {
        if let Some(mut exec) = self.cuda_exec.take() {
            if let Some(ref mut pool) = exec.green_pool {
                let _ = pool.close();
            }
            drop(exec);
        }
        #[cfg(feature = "driver")]
        if let Some(ref meta) = self.cuda_meta {
            self.profiles = build_profiles_from_meta(meta);
        }
        if self.active_profile_idx >= self.profiles.len() {
            self.active_profile_idx = 0;
        }
    }

    fn run_loop(&mut self, shared: Arc<(Mutex<WorkerShared>, Condvar)>) {
        loop {
            let mut next_cmd: Option<QueuedCommand> = None;
            let mut should_tick = false;

            {
                let (lock, cv) = &*shared;
                let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
                loop {
                    if let Some(cmd) = st.queue.pop_front() {
                        next_cmd = Some(cmd);
                        break;
                    }
                    if st.shutdown {
                        break;
                    }
                    self.background_running = st.background_enabled;
                    if st.background_enabled {
                        let interval = st.poll_interval;
                        let (guard, timeout) = cv
                            .wait_timeout(st, interval)
                            .unwrap_or_else(|e| e.into_inner());
                        st = guard;
                        if let Some(cmd) = st.queue.pop_front() {
                            next_cmd = Some(cmd);
                            break;
                        }
                        if st.shutdown {
                            break;
                        }
                        if timeout.timed_out() {
                            should_tick = true;
                            break;
                        }
                    } else {
                        st = cv.wait(st).unwrap_or_else(|e| e.into_inner());
                    }
                }
                self.background_running = st.background_enabled;
                if st.shutdown && next_cmd.is_none() {
                    break;
                }
            }

            if let Some(queued) = next_cmd {
                let is_shutdown = matches!(queued.cmd, EngineCommand::Shutdown);
                let reply = self.handle_command(queued.cmd);
                self.publish_snapshot();
                if let Some(r) = queued.reply {
                    r.complete(reply);
                }
                if is_shutdown {
                    break;
                }
            } else if should_tick {
                self.do_tick();
                self.publish_snapshot();
            }
        }

        // Clean shutdown: restore any modified power cap before dropping NVML/CUDA handles.
        self.restore_power_limit_if_modified();
        #[cfg(any(feature = "cuda", feature = "driver"))]
        self.release_cuda_exec();
        self.background_running = false;
        self.publish_snapshot();
    }

    fn handle_command(&mut self, cmd: EngineCommand) -> CommandReply {
        match cmd {
            EngineCommand::SetMode(mode) => {
                self.mode = mode;
                self.push_decision(
                    "mode_change",
                    format!("Mode set to {mode:?}"),
                    None,
                );
                CommandReply::Ack(Ok(()))
            }
            EngineCommand::SetTargetSms(target) => {
                self.target_sm_choice = target;
                let res = self.apply_target_sm_choice();
                CommandReply::Ack(res)
            }
            EngineCommand::SetPowerTailor(enabled) => {
                self.power_tailor_enabled = enabled;
                self.roofline.set_power_cap_advisor_enabled(enabled);
                if !enabled {
                    self.restore_power_limit_if_modified();
                    self.applied_power_cap_w = None;
                    self.recommended_power_cap_w = None;
                    self.power_tailor_notice = None;
                    self.savings.update_power_tailor(
                        PowerTailorMode::Off,
                        self.baseline_power_limit_w,
                        None,
                        None,
                        self.latest_gpu.as_ref(),
                        0.0,
                    );
                    self.push_decision(
                        "power_tailor_off",
                        "Power Tailor disabled; baseline limit restored".to_string(),
                        None,
                    );
                } else {
                    self.evaluate_power_tailor(None);
                    self.savings.update_power_tailor(
                        self.power_tailor.mode(),
                        self.baseline_power_limit_w,
                        self.applied_power_cap_w,
                        self.recommended_power_cap_w,
                        self.latest_gpu.as_ref(),
                        0.0,
                    );
                }
                CommandReply::Ack(Ok(()))
            }
            EngineCommand::ProbeSmid => {
                self.run_minimal_smid_probe();
                CommandReply::Ack(Ok(()))
            }
            EngineCommand::RunContinuityCheck { duration_ms } => {
                let res = self.run_continuity_check_inner(duration_ms);
                if let Ok(ref rep) = res {
                    self.last_continuity = Some(rep.clone());
                    if let Some(ref ab) = rep.savings {
                        self.savings.last_ab = Some(ab.clone());
                        if let Some(reclaimed) = ab.cuda_vram_reclaimed_bytes {
                            self.savings.lazy_cuda_vram_reclaimed_bytes = Some(reclaimed);
                        }
                    }
                    let summary = if let Some(ref ab) = rep.savings {
                        format!(
                            "A/B savings ({}): p99 {:.2}->{:.2} ms ({:+.1}%), bg {:.0}% retained, crc_ok={}",
                            ab.optimized_profile,
                            ab.baseline_urgent_p99_ms,
                            ab.optimized_urgent_p99_ms,
                            -ab.p99_latency_saved_pct,
                            ab.bg_throughput_retained_pct.unwrap_or(0.0),
                            rep.output_crc_verified,
                        )
                    } else {
                        format!(
                            "Continuity check: {} urgent ops, p99={:.3} ms, switches={}, crc_ok={}",
                            rep.urgent_ops, rep.urgent_p99_ms, rep.switch_count, rep.output_crc_verified
                        )
                    };
                    self.push_decision("savings_benchmark", summary, None);
                }
                CommandReply::Continuity(res)
            }
            EngineCommand::ApplyCooperativeObservation {
                latencies_ms,
                urgent_ops_completed,
                bg_progress,
                energy_j,
                duration_s,
            } => {
                let res = self.apply_cooperative_observation(
                    &latencies_ms,
                    urgent_ops_completed,
                    bg_progress,
                    energy_j,
                    duration_s,
                );
                CommandReply::Ack(res)
            }
            EngineCommand::AdmitUrgentLaunch {
                q_waiting,
                queue_delay_ms,
            } => {
                if let Some(ref mut cbf) = self.cbf {
                    let dec = cbf.evaluate(self.active_profile_idx, q_waiting, queue_delay_ms);
                    if dec.next_idx != self.active_profile_idx
                        && dec.next_idx < self.profiles.len()
                        && self.mode == OptimizerMode::AutoOptimize
                        && matches!(self.target_sm_choice, TargetSmChoice::Auto)
                    {
                        self.select_profile_idx(dec.next_idx, "cbf_admission");
                    }
                    CommandReply::Cbf(Ok(Some(dec)))
                } else {
                    CommandReply::Cbf(Ok(None))
                }
            }
            EngineCommand::TickNow => {
                self.do_tick();
                CommandReply::Ack(Ok(()))
            }
            EngineCommand::Shutdown => {
                self.restore_power_limit_if_modified();
                CommandReply::Ack(Ok(()))
            }
        }
    }

    fn do_tick(&mut self) {
        self.tick_count = self.tick_count.saturating_add(1);
        let now = Instant::now();
        let dt_s = now
            .saturating_duration_since(self.last_tick)
            .as_secs_f64()
            .clamp(0.001, 10.0);
        self.last_tick = now;

        if self.mode == OptimizerMode::Paused {
            return;
        }

        // 1. Lightweight OS telemetry (skipping NIC enumeration unused by desktop UI).
        if let Some(ref os_prov) = self.os_provider {
            match os_prov.snapshot_basic() {
                Ok(snap) => {
                    self.proc_rss_bytes = Some(snap.proc_rss_bytes);
                    self.latest_os = Some(snap);
                }
                Err(err) => {
                    self.last_error = Some(err.to_string());
                }
            }
        } else {
            self.proc_rss_bytes = read_current_proc_rss_bytes().ok();
        }

        // 2. Live NVML telemetry & rate-limited process table (NVML advances its utilization
        //    sampling cursor on every `running_processes()` call, so poll at <= 1 Hz).
        #[cfg(feature = "nvml")]
        let procs_refreshed = if let Some(ref mon) = self.nvml_monitor {
            match mon.snapshot() {
                Ok(gpu_snap) => {
                    if self.baseline_power_limit_w.is_none() {
                        self.baseline_power_limit_w = gpu_snap
                            .power_management_limit_w
                            .or(gpu_snap.power_limit_w)
                            .or(gpu_snap.power_default_limit_w);
                    }
                    self.soh_score = gpu_snap.soh_score();
                    self.thermal_headroom_c = gpu_snap.thermal_headroom_c();
                    self.latest_gpu = Some(gpu_snap);
                    self.last_error = None;
                }
                Err(err) => {
                    self.last_error = Some(err.to_string());
                }
            }

            let due_proc_poll = self
                .last_process_poll
                .is_none_or(|t| t.elapsed() >= PROCESS_QUERY_MIN_INTERVAL);
            if due_proc_poll {
                self.last_process_poll = Some(now);
                if let Ok(procs) = mon.running_processes() {
                    self.cached_raw_procs.clear();
                    self.cached_raw_procs
                        .extend(procs.into_iter().take(PROCESS_TABLE_CAP));
                    true
                } else {
                    false
                }
            } else {
                false
            }
        } else {
            false
        };
        #[cfg(not(feature = "nvml"))]
        let procs_refreshed = false;

        // Rebuild resolved process table only when fresh NVML process data arrived (or on first tick).
        if procs_refreshed || self.tick_count == 1 {
            self.processes.clear();
            let refresh_names = self.tick_count % 50 == 1;
            if self.pid_name_cache.len() >= PROCESS_TABLE_CAP {
                self.pid_name_cache.clear();
            }
            for p in self.cached_raw_procs.iter().take(PROCESS_TABLE_CAP) {
                let name = if refresh_names || !self.pid_name_cache.contains_key(&p.pid) {
                    let resolved = resolve_process_name(p.pid);
                    self.pid_name_cache.insert(p.pid, resolved.clone());
                    resolved
                } else {
                    self.pid_name_cache.get(&p.pid).cloned().flatten()
                };
                self.processes.push(ObservedGpuProcess {
                    pid: p.pid,
                    name,
                    kind: p.kind,
                    used_gpu_memory_bytes: p.used_gpu_memory_bytes,
                    sm_util_pct: p.sm_util_pct,
                    mem_util_pct: p.mem_util_pct,
                    enc_util_pct: p.enc_util_pct,
                    dec_util_pct: p.dec_util_pct,
                });
            }
        }

        // 3. ProbeGuard + 5-signal MisuseDetector + Roofline/PowerTailor evaluation.
        let gpu_util_pct = self.latest_gpu.as_ref().and_then(|g| g.gpu_util_pct);
        self.probe_guard
            .evaluate(gpu_util_pct, &self.cached_raw_procs, std::process::id());

        let active_prof = self.profiles.get(self.active_profile_idx).cloned();
        let supports_power_cap = self
            .capabilities
            .as_ref()
            .is_some_and(|c| c.supports_power_cap);
        if let Some(ref gpu_snap) = self.latest_gpu {
            self.misuse.evaluate_into(
                gpu_snap,
                self.capabilities.as_ref(),
                active_prof.as_ref(),
                &self.cached_raw_procs,
                &mut self.alerts,
            );

            // Feed passive Roofline step when AutoOptimize is active (empty latencies keep
            // regime classification current without skewing dual_lambda or trimming power caps).
            if self.mode == OptimizerMode::AutoOptimize && !self.profiles.is_empty() {
                let energy_j = gpu_snap.power_w.unwrap_or(0.0).max(0.0) * dt_s;
                let obs = RooflineObservation {
                    latencies_ms: &[],
                    urgent_ops_completed: 0,
                    bg_progress: 0.0,
                    energy_j,
                    duration_s: dt_s,
                    snapshot: gpu_snap,
                };
                if let Ok((next_idx, dec)) = self.roofline.observe_profiles_with_power_cap(
                    &self.profiles,
                    &obs,
                    supports_power_cap,
                ) {
                    let rec_cap = dec.recommended_power_cap_w;
                    let dec_regime = dec.regime;
                    let dec_action = dec.action.clone();
                    let dec_reason = dec.reason.clone();

                    self.regime = Some(dec_regime);
                    self.recommended_power_cap_w = rec_cap;

                    if matches!(self.target_sm_choice, TargetSmChoice::Auto)
                        && next_idx != self.active_profile_idx
                    {
                        self.select_profile_idx_with_reason(
                            next_idx,
                            &dec_action,
                            dec_reason,
                            rec_cap,
                        );
                    }
                }
            }

            if self.power_tailor_enabled {
                let rec = self.recommended_power_cap_w;
                self.evaluate_power_tailor(rec);
            }
            let self_pid = std::process::id();
            self.savings.app_gpu_vram_bytes = match self
                .cached_raw_procs
                .iter()
                .find(|p| p.pid == self_pid)
            {
                Some(p) => p.used_gpu_memory_bytes,
                None => Some(0),
            };
            self.savings.update_power_tailor(
                self.power_tailor.mode(),
                self.baseline_power_limit_w,
                self.applied_power_cap_w,
                self.recommended_power_cap_w,
                self.latest_gpu.as_ref(),
                dt_s,
            );
        } else {
            self.alerts.clear();
            self.savings.app_gpu_vram_bytes = None;
            self.savings.update_power_tailor(
                PowerTailorMode::Off,
                None,
                None,
                None,
                None,
                0.0,
            );
        }

        // 4. Push bounded sample into the 240-entry TelemetrySample RingBuffer.
        let sample = TelemetrySample {
            timestamp_s: self.origin.elapsed().as_secs_f64(),
            gpu_util_pct: self.latest_gpu.as_ref().and_then(|g| g.gpu_util_pct),
            mem_util_pct: self.latest_gpu.as_ref().and_then(|g| g.mem_util_pct),
            power_w: self.latest_gpu.as_ref().and_then(|g| g.power_w),
            power_limit_w: self.latest_gpu.as_ref().and_then(|g| g.power_limit_w),
            temp_c: self.latest_gpu.as_ref().and_then(|g| g.temp_c),
            sm_clock_mhz: self.latest_gpu.as_ref().and_then(|g| g.sm_clock_mhz),
            urgent_sms: active_prof.as_ref().map(|p| p.urgent_units),
            background_sms: active_prof.as_ref().map(|p| p.background_units),
            soh_score: self.soh_score,
            host_cpu_util_pct: self.latest_os.as_ref().map(|o| o.cpu_util_pct),
            proc_rss_bytes: self.proc_rss_bytes,
        };
        self.history.push(sample);
    }

    fn apply_cooperative_observation(
        &mut self,
        latencies_ms: &[f64],
        urgent_ops_completed: u64,
        bg_progress: f64,
        energy_j: f64,
        duration_s: f64,
    ) -> Result<()> {
        if self.profiles.is_empty() {
            return Ok(());
        }
        let fallback_snap = GpuSnapshot::default();
        let snap_ref = self.latest_gpu.as_ref().unwrap_or(&fallback_snap);
        let obs = RooflineObservation {
            latencies_ms,
            urgent_ops_completed,
            bg_progress,
            energy_j: energy_j.max(0.0),
            duration_s: duration_s.max(1e-4),
            snapshot: snap_ref,
        };
        let supports_power_cap = self
            .capabilities
            .as_ref()
            .is_some_and(|c| c.supports_power_cap);
        let (next_idx, dec) = self.roofline.observe_profiles_with_power_cap(
            &self.profiles,
            &obs,
            supports_power_cap,
        )?;
        let dec_action = dec.action.clone();
        let dec_reason = dec.reason.clone();
        let dec_regime = dec.regime;
        let rec_cap = dec.recommended_power_cap_w;

        self.regime = Some(dec_regime);
        self.recommended_power_cap_w = rec_cap;

        if self.mode == OptimizerMode::AutoOptimize
            && matches!(self.target_sm_choice, TargetSmChoice::Auto)
            && next_idx != self.active_profile_idx
        {
            self.select_profile_idx_with_reason(next_idx, &dec_action, dec_reason, rec_cap);
        }
        Ok(())
    }

    fn apply_target_sm_choice(&mut self) -> Result<()> {
        if self.profiles.is_empty() {
            return Ok(());
        }
        let idx = match self.target_sm_choice {
            TargetSmChoice::Unpartitioned => 0,
            TargetSmChoice::Auto => return Ok(()),
            TargetSmChoice::Fixed(target) => {
                let mut best_idx = 0usize;
                let mut best_diff = u32::MAX;
                for (i, prof) in self.profiles.iter().enumerate() {
                    if !prof.is_partitioned {
                        continue;
                    }
                    let diff = prof.urgent_units.abs_diff(target);
                    if diff < best_diff {
                        best_diff = diff;
                        best_idx = i;
                    }
                }
                best_idx
            }
        };
        self.select_profile_idx(idx, "user_target_sm");
        Ok(())
    }

    fn select_profile_idx(&mut self, next_idx: usize, source: &str) {
        if next_idx >= self.profiles.len() {
            return;
        }
        let label = self.profiles[next_idx].label.clone();
        self.select_profile_idx_with_reason(
            next_idx,
            source,
            format!("Active profile switched to `{label}`"),
            self.applied_power_cap_w,
        );
    }

    fn select_profile_idx_with_reason(
        &mut self,
        next_idx: usize,
        source: &str,
        reason: String,
        power_cap_w: Option<f64>,
    ) {
        if next_idx >= self.profiles.len() {
            return;
        }
        #[cfg(any(feature = "cuda", feature = "driver"))]
        if let Some(ref mut exec) = self.cuda_exec {
            if let Some(ref mut pb) = exec.prio_backend {
                let _ = pb.select_profile(next_idx);
            }
        }
        self.active_profile_idx = next_idx;
        self.roofline.sync_active_index(next_idx);
        let label = self.profiles[next_idx].label.clone();
        self.push_decision_with_label(source, &label, self.regime, reason, power_cap_w);
    }

    fn evaluate_power_tailor(&mut self, roofline_rec_w: Option<f64>) {
        let Some(ref gpu_snap) = self.latest_gpu else {
            return;
        };
        let prev_denied = self.power_tailor.permission_denied();
        let prev_mode = self.power_tailor.mode();
        let prev_applied = self.applied_power_cap_w;
        #[cfg(feature = "nvml")]
        let advice = {
            let mon_ref = self.nvml_monitor.as_ref();
            self.power_tailor.evaluate_and_apply(
                self.power_tailor_enabled,
                self.capabilities.as_ref(),
                gpu_snap,
                roofline_rec_w,
                |watts| match mon_ref {
                    Some(mon) => mon.set_power_limit_w(watts),
                    None => Ok(false),
                },
            )
        };
        #[cfg(not(feature = "nvml"))]
        let advice = self.power_tailor.evaluate_and_apply(
            self.power_tailor_enabled,
            self.capabilities.as_ref(),
            gpu_snap,
            roofline_rec_w,
            |_| Ok(false),
        );

        self.recommended_power_cap_w = advice.target_watts;
        self.applied_power_cap_w = advice.applied_watts;
        self.power_tailor_notice = advice.notice.clone();

        // Log advisory or applied power-cap transitions once on state change (never flood every tick).
        if advice.permission_denied && !prev_denied {
            self.push_decision(
                "power_tailor_advisory",
                advice.reason,
                advice.target_watts,
            );
        } else if advice.mode == PowerTailorMode::Advisory
            && prev_mode != PowerTailorMode::Advisory
            && !advice.permission_denied
        {
            self.push_decision(
                "power_tailor_advisory",
                advice.reason,
                advice.target_watts,
            );
        } else if advice.mode == PowerTailorMode::AutoCap {
            let cap_changed = match (prev_applied, advice.applied_watts) {
                (Some(old), Some(new)) => (old - new).abs() >= 0.5,
                (None, Some(_)) => true,
                _ => false,
            };
            if cap_changed {
                self.push_decision("power_tailor_cap", advice.reason, advice.applied_watts);
            }
        }
    }

    fn restore_power_limit_if_modified(&mut self) {
        #[cfg(feature = "nvml")]
        if self.power_tailor.last_applied_watts().is_some() {
            if let (Some(ref mon), Some(base_w)) = (&self.nvml_monitor, self.baseline_power_limit_w) {
                let _ = mon.set_power_limit_w(base_w);
            }
        }
        let _ = self.power_tailor.evaluate_and_apply(
            false,
            self.capabilities.as_ref(),
            &GpuSnapshot::default(),
            None,
            |_| Ok(true),
        );
    }

    fn run_minimal_smid_probe(&mut self) {
        let gpu_util_pct = self.latest_gpu.as_ref().and_then(|g| g.gpu_util_pct);
        let policy = self.probe_guard.policy();
        let active_prof = self.profiles.get(self.active_profile_idx).cloned();
        let total_sms = self
            .capabilities
            .as_ref()
            .map_or(0, |c| c.total_compute_units as i32);

        if policy == ProbePolicy::PauseBusy || gpu_util_pct.is_some_and(|u| u > 15) {
            self.last_smid_probe = Some(SmidProbeSnapshot {
                timestamp_ms: epoch_ms(),
                slice_enabled: active_prof.as_ref().is_some_and(|p| p.is_partitioned),
                urgent_sms_target: active_prof
                    .as_ref()
                    .map_or(total_sms, |p| p.urgent_units as i32),
                total_sms,
                urgent_smids: Vec::new(),
                bg_smids: Vec::new(),
                disjoint: false,
                paused_by_guard: true,
                note: format!(
                    "ProbeGuard paused %smid spin-probe (gpu_util={}%)",
                    gpu_util_pct.map_or_else(|| "N/A".to_string(), |u| u.to_string())
                ),
            });
            return;
        }

        #[cfg(any(feature = "cuda", feature = "driver"))]
        if self.cuda_device_index.is_some() {
            let was_loaded = self.cuda_exec.is_some();
            if self.ensure_cuda_exec().is_ok() {
                let probed = if let Some(ref exec) = self.cuda_exec {
                    if let Some(ref pool) = exec.green_pool {
                        let idx = self.active_profile_idx.min(pool.len().saturating_sub(1));
                        if let Ok((u_ref, b_ref)) = pool.stream_refs(idx) {
                            let blocks = total_sms.clamp(16, 256);
                            let u_res =
                                exec.silicon
                                    .probe_sm_ids(u_ref, blocks, MAX_PROBE_SPIN_CYCLES);
                            let b_res =
                                exec.silicon
                                    .probe_sm_ids(b_ref, blocks, MAX_PROBE_SPIN_CYCLES);
                            if let (Ok(u_set), Ok(b_set)) = (u_res, b_res) {
                                let disjoint = !u_set.is_empty()
                                    && !b_set.is_empty()
                                    && u_set.is_disjoint(&b_set);
                                Some(SmidProbeSnapshot {
                                    timestamp_ms: epoch_ms(),
                                    slice_enabled: pool.pair(idx).is_partitioned,
                                    urgent_sms_target: pool.pair(idx).urgent_sms,
                                    total_sms,
                                    urgent_smids: u_set.into_iter().collect(),
                                    bg_smids: b_set.into_iter().collect(),
                                    disjoint,
                                    paused_by_guard: false,
                                    note: "Minimal <=50k-cycle %smid verification complete"
                                        .to_string(),
                                })
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                } else {
                    None
                };

                if !was_loaded && !self.has_open_coop_handles() {
                    self.release_cuda_exec();
                }

                if let Some(snap) = probed {
                    self.last_smid_probe = Some(snap);
                    return;
                }
            }
        }

        self.last_smid_probe = Some(SmidProbeSnapshot {
            timestamp_ms: epoch_ms(),
            slice_enabled: false,
            urgent_sms_target: total_sms,
            total_sms,
            urgent_smids: Vec::new(),
            bg_smids: Vec::new(),
            disjoint: false,
            paused_by_guard: false,
            note: "CUDA %smid probe unavailable on this host/configuration".to_string(),
        });
    }

    #[cfg(not(any(feature = "cuda", feature = "driver")))]
    fn run_continuity_check_inner(&mut self, _duration_ms: u64) -> Result<ContinuityReport> {
        Err(CoreWeirError::Backend(
            "Continuity integrity check requires CUDA (`driver` or `cuda` feature)".to_string(),
        ))
    }

    #[cfg(any(feature = "cuda", feature = "driver"))]
    fn sample_vram_usage(&self) -> (Option<u64>, Option<u64>) {
        #[cfg(feature = "nvml")]
        if let Some(ref mon) = self.nvml_monitor {
            let self_pid = std::process::id();
            let self_vram = mon.running_processes().ok().and_then(|procs| {
                match procs.iter().find(|p| p.pid == self_pid) {
                    Some(p) => p.used_gpu_memory_bytes,
                    None => Some(0),
                }
            });
            let total_vram = mon.snapshot().ok().and_then(|s| s.mem_used_bytes);
            return (self_vram, total_vram);
        }
        (None, None)
    }

    #[cfg(any(feature = "cuda", feature = "driver"))]
    fn run_continuity_check_inner(&mut self, duration_ms: u64) -> Result<ContinuityReport> {
        let _vram_before = self.sample_vram_usage();
        self.ensure_cuda_exec()?;
        let body_res = self.run_continuity_check_body(duration_ms);

        let mut released = false;
        if !self.has_open_coop_handles() {
            self.release_cuda_exec();
            released = true;
        }

        let (mut report, vram_peak) = body_res?;
        if released {
            let vram_after = self.sample_vram_usage();
            let reclaimed = match (vram_peak.0, vram_after.0) {
                (Some(loaded), Some(after)) if loaded > after => Some(loaded - after),
                _ => match (vram_peak.1, vram_after.1) {
                    (Some(loaded), Some(after)) if loaded > after => Some(loaded - after),
                    _ => None,
                },
            };
            if let Some(ref mut ab) = report.savings {
                ab.cuda_vram_reclaimed_bytes = reclaimed;
            }
            if let Some(after_self) = vram_after.0 {
                self.savings.app_gpu_vram_bytes = Some(after_self);
            }
        }
        Ok(report)
    }

    #[cfg(any(feature = "cuda", feature = "driver"))]
    fn choose_ab_optimized_profile_idx(&self) -> usize {
        if self.profiles.len() < 2 {
            return 0;
        }
        if let TargetSmChoice::Fixed(target) = self.target_sm_choice {
            let mut best_idx = 1usize;
            let mut best_diff = u32::MAX;
            for (i, prof) in self.profiles.iter().enumerate() {
                if !prof.is_partitioned {
                    continue;
                }
                let diff = prof.urgent_units.abs_diff(target);
                if diff < best_diff {
                    best_diff = diff;
                    best_idx = i;
                }
            }
            return best_idx;
        }
        self.profiles
            .iter()
            .position(|p| p.is_partitioned)
            .unwrap_or(1)
    }

    #[cfg(any(feature = "cuda", feature = "driver"))]
    fn run_continuity_check_body(
        &mut self,
        duration_ms: u64,
    ) -> Result<(ContinuityReport, (Option<u64>, Option<u64>))> {
        let (supports_green_ctx, has_prio) = {
            let exec = self.cuda_exec.as_ref().ok_or_else(|| CoreWeirError::Cuda {
                code: -5,
                message: "No CUDA SiliconController available for continuity check".to_string(),
            })?;
            exec.silicon.bind_device()?;
            (exec.green_pool.is_some(), exec.prio_backend.is_some())
        };

        let duration_ms = duration_ms.clamp(250, 10_000);
        let partition_mechanism = if supports_green_ctx {
            "HardwareGreenContext"
        } else if has_prio {
            "StreamPriority"
        } else {
            "DefaultStream"
        }
        .to_string();

        // Urgent reduction workload setup (small bounded elements so f32 reduction stays < 1e-4 vs CPU).
        let n_red: usize = 4096;
        let red_blocks: i32 = 16;
        let fma_steps: i32 = 16;
        let h_u_in: Vec<f32> = (0..n_red)
            .map(|i| ((i % 64) as f32 - 31.5) * 0.002)
            .collect();
        let cpu_u_sum: f64 = h_u_in
            .iter()
            .map(|&v0| {
                let mut v = v0;
                for _ in 0..fma_steps {
                    v = v.mul_add(0.99999_f32, 0.00001_f32);
                }
                f64::from(v)
            })
            .sum();

        let mut d_u_in = CudaBuffer::alloc_f32(n_red)?;
        let mut d_u_out = CudaBuffer::alloc_f32(red_blocks as usize)?;
        d_u_in.copy_from_slice_h2d(&h_u_in)?;
        let mut h_u_out = vec![0.0_f32; red_blocks as usize];

        // Saturating compute-bound FMA wave (matches CoreWeir benchmark kernel geometry).
        let fma_blocks: i32 = 240;
        let fma_n: usize = (fma_blocks as usize) * 256;
        let fma_iters: i32 = 8_000;
        let mut d_fma_out = CudaBuffer::alloc_f32(fma_n)?;
        let mut h_fma_out = vec![0.0_f32; fma_n];
        let mut cpu_fma_table = [0.0_f32; 256];
        for (slot, val) in cpu_fma_table.iter_mut().enumerate() {
            let mut x0 = (slot as f32) * 0.001_f32 + 0.1_f32;
            let mut x1 = x0 + 0.25_f32;
            let mut x2 = x0 + 0.50_f32;
            let mut x3 = x0 + 0.75_f32;
            let a = 1.000001_f32;
            let b = 0.000001_f32;
            for _ in 0..fma_iters {
                x0 = x0.mul_add(a, b);
                x1 = x1.mul_add(a, b);
                x2 = x2.mul_add(a, b);
                x3 = x3.mul_add(a, b);
            }
            *val = x0 + x1 + x2 + x3;
        }

        // Background streaming Triad setup (4 MiB per vector) for memory-bound CRC verification.
        let triad_n_vec4: usize = 256 * 1024;
        let triad_n_f32 = triad_n_vec4 * 4;
        let triad_blocks: i32 = 256;
        let alpha = 1.75_f32;
        let h_triad_a: Vec<f32> = (0..triad_n_f32)
            .map(|i| ((i % 97) as f32 - 48.0) * 0.01)
            .collect();
        let h_triad_b: Vec<f32> = (0..triad_n_f32)
            .map(|i| ((i % 53) as f32 - 26.0) * 0.02)
            .collect();
        let mut d_triad_a = CudaBuffer::alloc_f32(triad_n_f32)?;
        let mut d_triad_b = CudaBuffer::alloc_f32(triad_n_f32)?;
        let mut d_triad_c = CudaBuffer::alloc_f32(triad_n_f32)?;
        d_triad_a.copy_from_slice_h2d(&h_triad_a)?;
        d_triad_b.copy_from_slice_h2d(&h_triad_b)?;
        let mut h_triad_c = vec![0.0_f32; triad_n_f32];

        let fallback_u = CudaStream::new()?;
        let fallback_b = CudaStream::new()?;
        let ev_u_start = CudaEvent::new(true)?;
        let ev_u_end = CudaEvent::new(true)?;
        let bg_events = [CudaEvent::new(false)?, CudaEvent::new(false)?];

        let total_sms = self
            .capabilities
            .as_ref()
            .map_or(0, |c| c.total_compute_units);
        let orig_sla = self.roofline.sla_ms();
        let total_start = Instant::now();

        // Candidate partitioned profiles to sweep (all partitioned slices in Auto mode, or selected Fixed).
        let candidate_indices: Vec<usize> = match self.target_sm_choice {
            TargetSmChoice::Unpartitioned => Vec::new(),
            TargetSmChoice::Fixed(_) => {
                let idx = self.choose_ab_optimized_profile_idx();
                if idx > 0 && idx < self.profiles.len() {
                    vec![idx]
                } else {
                    Vec::new()
                }
            }
            TargetSmChoice::Auto => self
                .profiles
                .iter()
                .enumerate()
                .filter(|(i, p)| *i > 0 && p.is_partitioned)
                .map(|(i, _)| i)
                .collect(),
        };

        // 1. Clock-ramp warmup + solo urgent SLA calibration (identical SLA shared by all arms).
        let sla_ms = {
            let exec = self.cuda_exec.as_ref().expect("cuda_exec initialized");
            let (u_ref, b_ref) = if let Some(ref pool) = exec.green_pool {
                pool.stream_refs(0)?
            } else if let Some(ref pb) = exec.prio_backend {
                pb.active_stream_refs()?
            } else {
                (fallback_u.stream_ref(), fallback_b.stream_ref())
            };
            for _ in 0..4 {
                exec.silicon.launch_fma_compute(
                    b_ref,
                    &mut d_fma_out,
                    fma_n as i32,
                    fma_iters / 2,
                    fma_blocks,
                )?;
            }
            for _ in 0..8 {
                exec.silicon.launch_urgent_reduce(
                    u_ref,
                    &d_u_in,
                    &mut d_u_out,
                    n_red as i32,
                    fma_steps,
                    red_blocks,
                )?;
            }
            exec.silicon.stream_synchronize(b_ref)?;
            exec.silicon.stream_synchronize(u_ref)?;

            let mut solo_lats = Vec::with_capacity(24);
            for _ in 0..24 {
                ev_u_start.record(u_ref)?;
                exec.silicon.launch_urgent_reduce(
                    u_ref,
                    &d_u_in,
                    &mut d_u_out,
                    n_red as i32,
                    fma_steps,
                    red_blocks,
                )?;
                ev_u_end.record(u_ref)?;
                ev_u_end.synchronize()?;
                solo_lats.push(f64::from(ev_u_start.elapsed_ms(&ev_u_end)?));
            }
            let (solo_p50, solo_p95, _) = quantiles_p50_p95_p99(&solo_lats);
            (2.5 * solo_p50).max(1.5 * solo_p95).max(0.08)
        };
        let _ = self.roofline.set_sla_ms(sla_ms);

        // 2. Duration-matched drift-balanced bookend sweep:
        //    unpart_pre (0.5x) -> candidate slices (1.0x each)... -> unpart_post (0.5x).
        //    Summing the two half-length unpartitioned bookends yields the exact same wall
        //    duration as each candidate arm while canceling linear thermal/clock drift.
        let mut arm_plan: Vec<(usize, bool)> = Vec::with_capacity(candidate_indices.len() + 2);
        if candidate_indices.is_empty() {
            arm_plan.push((0, false));
        } else {
            arm_plan.push((0, true));
            for &idx in &candidate_indices {
                arm_plan.push((idx, false));
            }
            arm_plan.push((0, true));
        }
        let equiv_arms = (1 + candidate_indices.len()) as u64;
        let full_arm_ms = ((duration_ms * 70) / (100 * equiv_arms)).clamp(60, 1_500);
        let half_arm_ms = (full_arm_ms / 2).max(35);

        let mut all_urgent_lats = Vec::with_capacity(512);
        let mut baseline_pooled_lats = Vec::with_capacity(256);
        let mut baseline_elapsed_s_total: f64 = 0.0;
        let mut baseline_bg_ops_total: u64 = 0;
        let mut urgent_ops: u64 = 0;
        let mut bg_ops: u64 = 0;
        let mut switch_count: usize = 0;
        let mut profiles_used: Vec<String> = Vec::with_capacity(arm_plan.len());
        let mut urgent_max_abs_err: f64 = 0.0;
        let mut bg_max_abs_err: f64 = 0.0;
        let mut saw_guard_pause = false;
        let mut spin_probes_during_busy: u64 = 0;
        let mut arm_inputs: Vec<(usize, PairedArmInput)> = Vec::with_capacity(arm_plan.len());
        let mut energy_discrepancies_pct: Vec<f64> = Vec::with_capacity(arm_plan.len());
        #[allow(unused_mut)]
        let mut cached_sweep_procs: Vec<GpuProcessInfo> = Vec::new();
        #[cfg(feature = "nvml")]
        let mut queried_sweep_procs = false;

        for (arm_ord, &(prof_idx, is_half_bookend)) in arm_plan.iter().enumerate() {
            let this_arm_dur = Duration::from_millis(if is_half_bookend {
                half_arm_ms
            } else {
                full_arm_ms
            });
            if !self.profiles.is_empty() && self.active_profile_idx != prof_idx {
                let tag = if arm_ord == 0 {
                    "ab_baseline_select"
                } else if prof_idx == 0 {
                    "ab_baseline_bookend"
                } else {
                    "ab_optimize_switch"
                };
                self.select_profile_idx(prof_idx, tag);
                if arm_ord > 0 {
                    switch_count += 1;
                }
            } else if arm_ord > 0 && prof_idx < self.profiles.len() {
                if let Some(ref mut exec) = self.cuda_exec {
                    if let Some(ref mut pb) = exec.prio_backend {
                        let _ = pb.select_profile(prof_idx);
                    }
                }
                self.active_profile_idx = prof_idx;
                switch_count += 1;
            }

            let prof_label = self
                .profiles
                .get(prof_idx)
                .map_or_else(|| "default".to_string(), |p| p.label.clone());
            if !profiles_used.contains(&prof_label) {
                profiles_used.push(prof_label.clone());
            }

            #[cfg(feature = "nvml")]
            let energy_start_mj = self
                .nvml_monitor
                .as_ref()
                .and_then(|m| m.read_energy_mj().ok().flatten());
            #[cfg(not(feature = "nvml"))]
            let energy_start_mj: Option<u64> = None;

            let arm_start = Instant::now();
            let mut arm_lats = Vec::with_capacity(256);
            let mut arm_bg_ops: u64 = 0;
            #[allow(unused_mut)]
            let mut arm_snap = GpuSnapshot::default();
            #[allow(unused_mut)]
            let mut power_samples_w: Vec<f64> = Vec::with_capacity(8);
            let mut sampled_mid_arm = false;

            {
                let exec = self.cuda_exec.as_ref().expect("cuda_exec initialized");
                let (u_ref, b_ref) = if let Some(ref pool) = exec.green_pool {
                    pool.stream_refs(prof_idx.min(pool.len().saturating_sub(1)))?
                } else if let Some(ref pb) = exec.prio_backend {
                    pb.active_stream_refs()?
                } else {
                    (fallback_u.stream_ref(), fallback_b.stream_ref())
                };

                // Prime 2-deep saturating background FMA wave so all assigned SMs stay loaded.
                for ev in &bg_events {
                    exec.silicon.launch_fma_compute(
                        b_ref,
                        &mut d_fma_out,
                        fma_n as i32,
                        fma_iters,
                        fma_blocks,
                    )?;
                    ev.record(b_ref)?;
                }

                let mut urgent_in_flight = false;
                let mut idle_spins: u32 = 0;

                loop {
                    let elapsed = arm_start.elapsed();
                    let time_up = elapsed >= this_arm_dur && !arm_lats.is_empty() && arm_bg_ops > 0;
                    if time_up && !urgent_in_flight {
                        break;
                    }

                    let mut progressed = false;

                    if !time_up {
                        for ev in &bg_events {
                            if ev.query()? {
                                arm_bg_ops += 1;
                                exec.silicon.launch_fma_compute(
                                    b_ref,
                                    &mut d_fma_out,
                                    fma_n as i32,
                                    fma_iters,
                                    fma_blocks,
                                )?;
                                ev.record(b_ref)?;
                                progressed = true;
                            }
                        }
                    }

                    if urgent_in_flight {
                        if ev_u_end.query()? {
                            let ms = f64::from(ev_u_start.elapsed_ms(&ev_u_end)?);
                            arm_lats.push(ms);
                            all_urgent_lats.push(ms);
                            urgent_ops += 1;
                            urgent_in_flight = false;
                            progressed = true;
                        }
                    } else if !time_up {
                        ev_u_start.record(u_ref)?;
                        exec.silicon.launch_urgent_reduce(
                            u_ref,
                            &d_u_in,
                            &mut d_u_out,
                            n_red as i32,
                            fma_steps,
                            red_blocks,
                        )?;
                        ev_u_end.record(u_ref)?;
                        urgent_in_flight = true;
                        progressed = true;
                    }

                    if !sampled_mid_arm && elapsed >= this_arm_dur / 2 {
                        sampled_mid_arm = true;
                        #[cfg(feature = "nvml")]
                        if let Some(ref mon) = self.nvml_monitor {
                            if let Ok(s) = mon.snapshot() {
                                if let Some(pw) = s.power_w.filter(|w| w.is_finite() && *w > 0.0) {
                                    power_samples_w.push(pw);
                                }
                                arm_snap = s;
                            }
                            if !queried_sweep_procs {
                                queried_sweep_procs = true;
                                if let Ok(p) = mon.running_processes() {
                                    cached_sweep_procs = p;
                                }
                            }
                        }
                    }

                    if progressed {
                        idle_spins = 0;
                    } else {
                        idle_spins = idle_spins.saturating_add(1);
                        if idle_spins < 32 {
                            std::hint::spin_loop();
                        } else {
                            thread::yield_now();
                        }
                    }
                }

                // Drain both streams before closing energy counter and reading D2H outputs.
                exec.silicon.stream_synchronize(u_ref)?;
                exec.silicon.stream_synchronize(b_ref)?;
                // Account for the 2 primed in-flight background waves that drained cleanly.
                arm_bg_ops = arm_bg_ops.saturating_add(bg_events.len() as u64);
            }

            let arm_elapsed_s = arm_start.elapsed().as_secs_f64().max(1e-4);
            bg_ops += arm_bg_ops;

            #[cfg(feature = "nvml")]
            let energy_end_mj = self
                .nvml_monitor
                .as_ref()
                .and_then(|m| m.read_energy_mj().ok().flatten());
            #[cfg(not(feature = "nvml"))]
            let energy_end_mj: Option<u64> = None;

            #[cfg(feature = "nvml")]
            if let Some(ref mon) = self.nvml_monitor {
                if let Ok(s) = mon.snapshot() {
                    if let Some(pw) = s.power_w.filter(|w| w.is_finite() && *w > 0.0) {
                        power_samples_w.push(pw);
                    }
                    if !sampled_mid_arm {
                        arm_snap = s;
                    }
                }
                if !queried_sweep_procs {
                    queried_sweep_procs = true;
                    if let Ok(p) = mon.running_processes() {
                        cached_sweep_procs = p;
                    }
                }
            }

            // Verify ProbeGuard pauses automatic spin-probing during busy execution.
            let active_burst_in_flight = arm_bg_ops > 0;
            let effective_gpu_util_pct = if active_burst_in_flight {
                Some(arm_snap.gpu_util_pct.unwrap_or(0).max(25))
            } else {
                arm_snap.gpu_util_pct
            };
            let guard_policy = self.probe_guard.evaluate(
                effective_gpu_util_pct,
                &cached_sweep_procs,
                std::process::id(),
            );
            if guard_policy == ProbePolicy::PauseBusy
                || effective_gpu_util_pct.is_some_and(|u| u > 15)
            {
                saw_guard_pause = true;
            }
            if active_burst_in_flight
                || guard_policy == ProbePolicy::PauseBusy
                || effective_gpu_util_pct.is_some_and(|u| u > 15)
            {
                self.latest_gpu = Some(arm_snap.clone());
                self.run_minimal_smid_probe();
                if self
                    .last_smid_probe
                    .as_ref()
                    .is_some_and(|p| !p.paused_by_guard)
                {
                    spin_probes_during_busy = spin_probes_during_busy.saturating_add(1);
                }
            }

            // CPU-referenced CRC verification for both urgent reduce and background FMA outputs.
            d_u_out.copy_to_slice_d2h(&mut h_u_out)?;
            let gpu_u_sum: f64 = h_u_out.iter().map(|&v| f64::from(v)).sum();
            urgent_max_abs_err = urgent_max_abs_err.max((gpu_u_sum - cpu_u_sum).abs());

            d_fma_out.copy_to_slice_d2h(&mut h_fma_out)?;
            for (i, &got) in h_fma_out.iter().enumerate() {
                let expected = cpu_fma_table[i & 255];
                bg_max_abs_err = bg_max_abs_err.max(f64::from((got - expected).abs()));
            }

            let mean_power_w = if power_samples_w.is_empty() {
                arm_snap.power_w.filter(|w| w.is_finite() && *w > 0.0)
            } else {
                Some(power_samples_w.iter().sum::<f64>() / power_samples_w.len() as f64)
            };
            let sampled_energy_j = mean_power_w.map(|pw| pw * arm_elapsed_s);
            let hw_energy_j = match (energy_start_mj, energy_end_mj) {
                (Some(e0), Some(e1)) if e1 > e0 => Some(((e1 - e0) as f64) / 1000.0),
                _ => None,
            };
            if let (Some(hw), Some(samp)) = (hw_energy_j, sampled_energy_j) {
                if hw > 1e-6 && samp > 1e-6 {
                    energy_discrepancies_pct.push(((hw - samp).abs() / hw.max(samp)) * 100.0);
                }
            }
            let energy_j = hw_energy_j.or(sampled_energy_j);
            let power_w_reported = energy_j
                .map(|ej| ej / arm_elapsed_s)
                .or(mean_power_w);

            let (arm_p50, _, arm_p99) = quantiles_p50_p95_p99(&arm_lats);
            let sla_hits = arm_lats.iter().filter(|&&ms| ms <= sla_ms).count() as u64;
            let arm_bg_rate = (arm_bg_ops as f64) / arm_elapsed_s;
            if prof_idx == 0 {
                baseline_pooled_lats.extend_from_slice(&arm_lats);
                baseline_elapsed_s_total += arm_elapsed_s;
                baseline_bg_ops_total = baseline_bg_ops_total.saturating_add(arm_bg_ops);
            }

            arm_inputs.push((
                prof_idx,
                PairedArmInput {
                    profile_label: prof_label,
                    urgent_p50_ms: arm_p50,
                    urgent_p99_ms: arm_p99,
                    urgent_ops: arm_lats.len() as u64,
                    sla_compliant_ops: sla_hits,
                    bg_ops_per_s: arm_bg_rate,
                    power_w: power_w_reported,
                    energy_j,
                },
            ));
        }

        // 3. Aggregate duration-matched unpartitioned bookends with exact pooled quantiles
        //    and pick best partitioned profile by eta_CW / SLA / p99.
        let baseline_arms: Vec<&PairedArmInput> = arm_inputs
            .iter()
            .filter(|(idx, _)| *idx == 0)
            .map(|(_, arm)| arm)
            .collect();
        let combined_baseline = if baseline_arms.len() >= 2 {
            let total_u: u64 = baseline_arms.iter().map(|a| a.urgent_ops).sum();
            let total_sla: u64 = baseline_arms.iter().map(|a| a.sla_compliant_ops).sum();
            let (pooled_p50, _, pooled_p99) = quantiles_p50_p95_p99(&baseline_pooled_lats);
            let pooled_bg = if baseline_elapsed_s_total > 1e-6 {
                (baseline_bg_ops_total as f64) / baseline_elapsed_s_total
            } else {
                baseline_arms.iter().map(|a| a.bg_ops_per_s).sum::<f64>()
                    / (baseline_arms.len() as f64)
            };
            let energy_vals: Vec<f64> = baseline_arms.iter().filter_map(|a| a.energy_j).collect();
            let power_vals: Vec<f64> = baseline_arms.iter().filter_map(|a| a.power_w).collect();
            let mean_power = (!power_vals.is_empty())
                .then(|| power_vals.iter().sum::<f64>() / (power_vals.len() as f64));
            // Only sum bookend energy counters when every bookend half-arm reported a valid reading;
            // otherwise reconstruct duration-matched energy from mean power so missing half-arms
            // never halve baseline power or inflate baseline eta_CW.
            let (total_energy, pooled_power) = if energy_vals.len() == baseline_arms.len() {
                let sum_j: f64 = energy_vals.iter().sum();
                let p_w = if baseline_elapsed_s_total > 1e-6 {
                    Some(sum_j / baseline_elapsed_s_total)
                } else {
                    mean_power
                };
                (Some(sum_j), p_w)
            } else {
                let est_j = mean_power
                    .filter(|_| baseline_elapsed_s_total > 1e-6)
                    .map(|pw| pw * baseline_elapsed_s_total);
                (est_j, mean_power)
            };
            PairedArmInput {
                profile_label: baseline_arms[0].profile_label.clone(),
                urgent_p50_ms: pooled_p50,
                urgent_p99_ms: pooled_p99,
                urgent_ops: total_u,
                sla_compliant_ops: total_sla,
                bg_ops_per_s: pooled_bg,
                power_w: pooled_power,
                energy_j: total_energy,
            }
        } else {
            baseline_arms[0].clone()
        };

        let best_candidate = arm_inputs
            .iter()
            .filter(|(idx, _)| *idx > 0)
            .max_by(|(_, a), (_, b)| {
                let eta = |x: &PairedArmInput| -> f64 {
                    match x.energy_j.filter(|e| e.is_finite() && *e > 1e-6) {
                        Some(e) => (x.sla_compliant_ops as f64) / e,
                        None if x.urgent_ops > 0 => {
                            (x.sla_compliant_ops as f64) / (x.urgent_ops as f64)
                        }
                        None => 0.0,
                    }
                };
                let ea = eta(a);
                let eb = eta(b);
                if ea > 0.0 || eb > 0.0 {
                    ea.total_cmp(&eb)
                        .then_with(|| b.urgent_p99_ms.total_cmp(&a.urgent_p99_ms))
                        .then_with(|| a.bg_ops_per_s.total_cmp(&b.bg_ops_per_s))
                } else {
                    b.urgent_p99_ms
                        .total_cmp(&a.urgent_p99_ms)
                        .then_with(|| a.bg_ops_per_s.total_cmp(&b.bg_ops_per_s))
                }
            });

        let winning_opt_idx = best_candidate.map(|(idx, _)| *idx).unwrap_or(0);

        // Verify minimal `%smid` disjointness on the winning Green Context partition (<= 50k cycles,
        // after streams drained cleanly so `spin_probes_during_busy` stays 0).
        let mut smid_disjoint_verified = false;
        let mut verified_smid_snap: Option<SmidProbeSnapshot> = None;
        if supports_green_ctx && winning_opt_idx > 0 {
            if let Some(ref exec) = self.cuda_exec {
                if let Some(ref pool) = exec.green_pool {
                    if winning_opt_idx < pool.len() {
                        if let Ok((u_ref, b_ref)) = pool.stream_refs(winning_opt_idx) {
                            let blocks = (total_sms as i32).clamp(16, 256);
                            let u_res =
                                exec.silicon.probe_sm_ids(u_ref, blocks, MAX_PROBE_SPIN_CYCLES);
                            let b_res =
                                exec.silicon.probe_sm_ids(b_ref, blocks, MAX_PROBE_SPIN_CYCLES);
                            if let (Ok(u_set), Ok(b_set)) = (u_res, b_res) {
                                let disjoint = !u_set.is_empty()
                                    && !b_set.is_empty()
                                    && u_set.is_disjoint(&b_set);
                                smid_disjoint_verified = disjoint;
                                verified_smid_snap = Some(SmidProbeSnapshot {
                                    timestamp_ms: epoch_ms(),
                                    slice_enabled: pool.pair(winning_opt_idx).is_partitioned,
                                    urgent_sms_target: pool.pair(winning_opt_idx).urgent_sms,
                                    total_sms: total_sms as i32,
                                    urgent_smids: u_set.into_iter().collect(),
                                    bg_smids: b_set.into_iter().collect(),
                                    disjoint,
                                    paused_by_guard: false,
                                    note: format!(
                                        "Auto-tuned {} %smid disjointness verified ({} slices swept)",
                                        pool.pair(winning_opt_idx).label,
                                        candidate_indices.len()
                                    ),
                                });
                            }
                        }
                    }
                }
            }
        }

        // 4. Short streaming Triad CRC + memory-bound control pass pinned to the winning slice.
        let mut triad_lats = Vec::with_capacity(64);
        {
            let triad_idx = winning_opt_idx.min(self.profiles.len().saturating_sub(1));
            if let Some(ref mut exec) = self.cuda_exec {
                if let Some(ref mut pb) = exec.prio_backend {
                    let _ = pb.select_profile(triad_idx);
                }
            }
            let triad_dur = Duration::from_millis((duration_ms / 8).clamp(50, 200));
            let triad_start = Instant::now();
            {
                let exec = self.cuda_exec.as_ref().expect("cuda_exec initialized");
                let (u_ref, b_ref) = if let Some(ref pool) = exec.green_pool {
                    pool.stream_refs(triad_idx.min(pool.len().saturating_sub(1)))?
                } else if let Some(ref pb) = exec.prio_backend {
                    pb.active_stream_refs()?
                } else {
                    (fallback_u.stream_ref(), fallback_b.stream_ref())
                };
                while triad_start.elapsed() < triad_dur {
                    exec.silicon.launch_stream_triad(
                        b_ref,
                        &d_triad_a,
                        &d_triad_b,
                        &mut d_triad_c,
                        alpha,
                        triad_n_vec4 as i32,
                        triad_blocks,
                    )?;
                    bg_ops += 1;
                    ev_u_start.record(u_ref)?;
                    exec.silicon.launch_urgent_reduce(
                        u_ref,
                        &d_u_in,
                        &mut d_u_out,
                        n_red as i32,
                        fma_steps,
                        red_blocks,
                    )?;
                    ev_u_end.record(u_ref)?;
                    ev_u_end.synchronize()?;
                    let ms = f64::from(ev_u_start.elapsed_ms(&ev_u_end)?);
                    triad_lats.push(ms);
                    all_urgent_lats.push(ms);
                    urgent_ops += 1;
                    exec.silicon.stream_synchronize(b_ref)?;
                }
            }
            d_u_out.copy_to_slice_d2h(&mut h_u_out)?;
            let gpu_u_sum: f64 = h_u_out.iter().map(|&v| f64::from(v)).sum();
            urgent_max_abs_err = urgent_max_abs_err.max((gpu_u_sum - cpu_u_sum).abs());

            d_triad_c.copy_to_slice_d2h(&mut h_triad_c)?;
            for i in (0..triad_n_f32).step_by(64) {
                let expected = alpha.mul_add(h_triad_b[i], h_triad_a[i]);
                bg_max_abs_err = bg_max_abs_err.max(f64::from((h_triad_c[i] - expected).abs()));
            }
        }

        let _ = self.roofline.set_sla_ms(orig_sla);

        self.savings.profiles_swept = candidate_indices.len();
        self.savings.energy_discrepancy_pct = (!energy_discrepancies_pct.is_empty()).then(|| {
            energy_discrepancies_pct.iter().sum::<f64>() / (energy_discrepancies_pct.len() as f64)
        });
        self.savings.triad_control_p99_ms = (!triad_lats.is_empty()).then(|| {
            let (_, _, triad_p99) = quantiles_p50_p95_p99(&triad_lats);
            triad_p99
        });

        let savings = best_candidate.map(|(opt_idx, opt_arm)| {
            let opt_prof = self.profiles.get(*opt_idx);
            let u_sms = opt_prof.map_or(0, |p| p.urgent_units);
            let b_sms = opt_prof.map_or(0, |p| p.background_units);
            AbSavingsMetrics::from_paired_arms(
                &combined_baseline,
                opt_arm,
                sla_ms,
                u_sms,
                b_sms,
                total_sms,
                smid_disjoint_verified,
                None,
            )
        });

        // Keep the winning optimized SM partition selected on the die map when AutoOptimize
        // confirmed positive tail-latency reduction; otherwise return cleanly to unpartitioned.
        if !self.profiles.is_empty() && matches!(self.target_sm_choice, TargetSmChoice::Auto) {
            let keep_optimized = self.mode == OptimizerMode::AutoOptimize
                && winning_opt_idx > 0
                && winning_opt_idx < self.profiles.len()
                && savings
                    .as_ref()
                    .is_some_and(|s| s.p99_latency_saved_pct > 0.0);
            let desired_idx = if keep_optimized { winning_opt_idx } else { 0 };
            if self.active_profile_idx != desired_idx {
                self.select_profile_idx(
                    desired_idx,
                    if keep_optimized {
                        "ab_keep_optimized"
                    } else {
                        "ab_restore_unpart"
                    },
                );
            }
        }

        if let Some(smid_snap) = verified_smid_snap {
            self.last_smid_probe = Some(smid_snap);
        }

        let elapsed_s = total_start.elapsed().as_secs_f64().max(1e-6);
        let (urgent_p50_ms, _, urgent_p99_ms) = quantiles_p50_p95_p99(&all_urgent_lats);
        let output_crc_verified = urgent_max_abs_err < 1e-4 && bg_max_abs_err < 1e-4;
        let stalled = urgent_ops == 0 || bg_ops == 0;
        let probe_paused_during_busy = saw_guard_pause && spin_probes_during_busy == 0;

        // Sample peak VRAM while CUDA buffers and GreenContextPool are still resident.
        let vram_peak = self.sample_vram_usage();

        Ok((
            ContinuityReport {
                duration_ms: (elapsed_s * 1000.0).round() as u64,
                urgent_ops,
                bg_ops,
                urgent_p50_ms,
                urgent_p99_ms,
                bg_ops_per_s: (bg_ops as f64) / elapsed_s,
                switch_count,
                active_profiles_used: profiles_used,
                output_crc_verified,
                urgent_max_abs_err,
                bg_max_abs_err,
                stalled,
                probe_paused_during_busy,
                spin_probes_during_busy,
                partition_mechanism,
                savings,
            },
            vram_peak,
        ))
    }

    fn push_decision(&mut self, action: &str, reason: String, power_cap_w: Option<f64>) {
        let label = self
            .profiles
            .get(self.active_profile_idx)
            .map_or_else(|| "none".to_string(), |p| p.label.clone());
        let regime = self.regime;
        self.push_decision_with_label(action, &label, regime, reason, power_cap_w);
    }

    fn push_decision_with_label(
        &mut self,
        action: &str,
        profile_label: &str,
        regime: Option<WorkloadRegime>,
        reason: String,
        power_cap_w: Option<f64>,
    ) {
        self.decision_seq = self.decision_seq.saturating_add(1);
        if self.decisions.len() >= DECISION_LOG_CAP {
            self.decisions.pop_front();
        }
        self.decisions.push_back(DecisionEntry {
            seq: self.decision_seq,
            timestamp_s: self.origin.elapsed().as_secs_f64(),
            action: action.to_string(),
            profile_label: profile_label.to_string(),
            regime,
            reason,
            power_cap_w,
        });
    }

    fn publish_snapshot(&self) {
        let mut snap = self
            .shared_snapshot
            .write()
            .unwrap_or_else(|e| e.into_inner());
        snap.availability = self.availability.clone();
        snap.diagnostics = self.diagnostics.clone();
        snap.mode = self.mode;
        snap.target_sm_choice = self.target_sm_choice;
        snap.power_tailor_enabled = self.power_tailor_enabled;
        snap.power_tailor_mode = self.power_tailor.mode();
        snap.power_tailor_notice = self.power_tailor_notice.clone();
        snap.recommended_power_cap_w = self.recommended_power_cap_w;
        snap.applied_power_cap_w = self.applied_power_cap_w;
        snap.latest_gpu = self.latest_gpu.clone();
        snap.latest_os = self.latest_os.clone();
        snap.proc_rss_bytes = self.proc_rss_bytes;
        snap.soh_score = self.soh_score;
        snap.thermal_headroom_c = self.thermal_headroom_c;
        snap.active_profile = self.profiles.get(self.active_profile_idx).cloned();
        snap.available_profiles.clear();
        snap.available_profiles.extend(self.profiles.iter().cloned());
        snap.regime = self.regime;
        snap.history.copy_from_ring(&self.history);

        snap.decisions.clear();
        for d in self.decisions.iter().take(DECISION_LOG_CAP) {
            snap.decisions.push_back(d.clone());
        }

        snap.processes.clear();
        for p in self.processes.iter().take(PROCESS_TABLE_CAP) {
            snap.processes.push(p.clone());
        }

        snap.alerts.clear();
        snap.alerts.extend(self.alerts.iter().cloned());
        snap.probe_policy = self.probe_guard.policy();
        snap.last_smid_probe = self.last_smid_probe.clone();
        snap.last_continuity = self.last_continuity.clone();
        snap.savings = self.savings.clone();
        snap.background_running = self.background_running;
        snap.tick_count = self.tick_count;
        snap.last_error = self.last_error.clone();
    }
}

fn epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}
