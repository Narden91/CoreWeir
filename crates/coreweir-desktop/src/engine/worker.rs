//! Single-owner telemetry, misuse, Power Tailor, and profile-control worker loop.

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Condvar, Mutex, RwLock};
#[cfg(any(feature = "cuda", feature = "driver"))]
use std::sync::Weak;
#[cfg(feature = "nvml")]
use std::time::Duration;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use coreweir::backend::{DeviceCapabilities, PartitionProfile};
#[cfg(any(feature = "nvml", feature = "driver"))]
use coreweir::backend::{GpuVendor, PartitionCapability};
#[cfg(any(feature = "cuda", feature = "driver"))]
use coreweir::error::CoreWeirError;
use coreweir::error::Result;
use coreweir::nvml::{GpuProcessInfo, GpuSnapshot};
use coreweir::os_telemetry::{
    read_current_proc_rss_bytes, resolve_process_name, OsHostSnapshot, OsTelemetryProvider,
};
use coreweir::roofline::{
    CbfAdmissionGate, RooflineConfig, RooflineEtaController, RooflineObservation, WorkloadRegime,
};

#[cfg(any(feature = "cuda", feature = "driver"))]
use coreweir::backend::{CudaStreamPriorityBackend, GpuPartitionBackend};
#[cfg(any(feature = "cuda", feature = "driver"))]
use coreweir::controller::GreenContextPool;
#[cfg(feature = "driver")]
use coreweir::cuda_driver::CudaDriver;
#[cfg(any(feature = "cuda", feature = "driver"))]
use coreweir::silicon::SiliconController;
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

use super::{
    CommandReply, ContinuityReport, DecisionEntry, DesktopConfig, DesktopSnapshot, EngineCommand,
    GpuAvailability, ObservedGpuProcess, OptimizerMode, QueuedCommand, SavingsSummary,
    SmidProbeSnapshot, TargetSmChoice, TelemetrySample, WorkerShared, DECISION_LOG_CAP,
    PROCESS_TABLE_CAP, TELEMETRY_HISTORY_CAP,
};

#[cfg(feature = "nvml")]
/// Minimum interval between NVML `running_processes()` queries so NVML's utilization cursor
/// accumulates real samples instead of flickering to `None` on sub-second polls.
const PROCESS_QUERY_MIN_INTERVAL: Duration = Duration::from_millis(1_000);


#[cfg(any(feature = "cuda", feature = "driver"))]
pub(super) struct CudaExecutionState {
    pub(super) silicon: SiliconController,
    pub(super) green_pool: Option<GreenContextPool>,
    pub(super) prio_backend: Option<CudaStreamPriorityBackend>,
}

#[cfg(feature = "driver")]
fn build_profiles_from_meta(meta: &CudaDeviceMeta) -> Vec<PartitionProfile> {
    let total = meta.sm_info.total_sms.max(0);
    let total_u32 = total as u32;
    if !meta.supports_green_ctx {
        return coreweir::types::default_stream_priority_profiles(total_u32, (0, 0), (0, 0));
    }
    let mut profiles = vec![PartitionProfile {
        index: 0,
        label: "unpartitioned".to_string(),
        compute_units_per_class: vec![total_u32, total_u32],
        urgent_units: total_u32,
        background_units: total_u32,
        is_partitioned: false,
        capability: PartitionCapability::HardwareGreenContext,
        urgent_stream: 0,
        background_stream: 0,
    }];
    for snapped in coreweir::types::snapped_green_targets(&meta.sm_info, &[8, 16, 24]) {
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
    profiles
}

pub(super) struct WorkerRuntime {
    pub(super) shared_snapshot: Arc<RwLock<DesktopSnapshot>>,
    #[cfg(any(feature = "cuda", feature = "driver"))]
    pub(super) coop_handles: Weak<()>,
    pub(super) origin: Instant,
    pub(super) last_tick: Instant,
    pub(super) diagnostics: SystemDiagnostics,
    pub(super) availability: GpuAvailability,
    pub(super) capabilities: Option<DeviceCapabilities>,
    pub(super) os_provider: Option<OsTelemetryProvider>,
    #[cfg(feature = "nvml")]
    pub(super) nvml_monitor: Option<NvmlMonitor>,
    #[cfg(any(feature = "cuda", feature = "driver"))]
    pub(super) cuda_device_index: Option<i32>,
    #[cfg(feature = "driver")]
    pub(super) cuda_meta: Option<CudaDeviceMeta>,
    #[cfg(any(feature = "cuda", feature = "driver"))]
    pub(super) cuda_exec: Option<CudaExecutionState>,
    pub(super) roofline: RooflineEtaController,
    pub(super) cbf: Option<CbfAdmissionGate>,
    pub(super) profiles: Vec<PartitionProfile>,
    pub(super) active_profile_idx: usize,
    pub(super) misuse: MisuseDetector,
    pub(super) probe_guard: ProbeGuard,
    pub(super) power_tailor: PowerTailorAdvisor,
    pub(super) mode: OptimizerMode,
    pub(super) target_sm_choice: TargetSmChoice,
    pub(super) power_tailor_enabled: bool,
    pub(super) baseline_power_limit_w: Option<f64>,
    pub(super) power_tailor_notice: Option<String>,
    pub(super) recommended_power_cap_w: Option<f64>,
    pub(super) applied_power_cap_w: Option<f64>,
    pub(super) latest_gpu: Option<GpuSnapshot>,
    pub(super) latest_os: Option<OsHostSnapshot>,
    pub(super) proc_rss_bytes: Option<u64>,
    pub(super) soh_score: Option<f64>,
    pub(super) thermal_headroom_c: Option<f64>,
    pub(super) regime: Option<WorkloadRegime>,
    pub(super) history: RingBuffer<TelemetrySample, TELEMETRY_HISTORY_CAP>,
    pub(super) decisions: VecDeque<DecisionEntry>,
    pub(super) processes: Vec<ObservedGpuProcess>,
    pub(super) cached_raw_procs: Vec<GpuProcessInfo>,
    #[cfg(feature = "nvml")]
    pub(super) last_process_poll: Option<Instant>,
    pub(super) pid_name_cache: HashMap<u32, Option<String>>,
    pub(super) alerts: Vec<MisuseAlert>,
    pub(super) last_smid_probe: Option<SmidProbeSnapshot>,
    pub(super) last_continuity: Option<ContinuityReport>,
    pub(super) savings: SavingsSummary,
    pub(super) background_running: bool,
    pub(super) tick_count: u64,
    pub(super) decision_seq: u64,
    pub(super) last_error: Option<String>,
}


impl WorkerRuntime {
    pub(super) fn new(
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
    pub(super) fn has_open_coop_handles(&self) -> bool {
        self.coop_handles.strong_count() > 1
    }

    #[cfg(any(feature = "cuda", feature = "driver"))]
    pub(super) fn ensure_cuda_exec(&mut self) -> Result<()> {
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

        self.sync_cbf_profile_count();
        self.cuda_exec = Some(CudaExecutionState {
            silicon: ctrl,
            green_pool,
            prio_backend,
        });
        Ok(())
    }

    #[cfg(any(feature = "cuda", feature = "driver"))]
    fn sync_cbf_profile_count(&mut self) {
        if self.active_profile_idx >= self.profiles.len() {
            self.active_profile_idx = 0;
        }
        if self.profiles.len() >= 2 {
            let fallback_idx = self.profiles.len() - 1;
            let return_idx = 1.min(fallback_idx);
            if self
                .cbf
                .as_ref()
                .is_none_or(|g| g.fallback_idx() != fallback_idx)
            {
                let sla_ms = self.roofline.sla_ms();
                self.cbf = CbfAdmissionGate::new(
                    sla_ms,
                    self.profiles.len(),
                    fallback_idx,
                    return_idx,
                    0.35,
                    3,
                )
                .ok();
            }
        } else {
            self.cbf = None;
        }
    }

    #[cfg(any(feature = "cuda", feature = "driver"))]
    pub(super) fn release_cuda_exec(&mut self) {
        if let Some(mut exec) = self.cuda_exec.take() {
            if let Some(ref mut pool) = exec.green_pool {
                let _ = pool.close();
            }
            drop(exec);
        }
        // Drop any cached thread-local CUDA Driver primary contexts on this worker thread
        // so the primary context refcount reaches 0 and GPU VRAM is fully reclaimed while idle.
        coreweir::silicon::release_thread_driver_contexts();
        #[cfg(feature = "driver")]
        if let Some(ref meta) = self.cuda_meta {
            self.profiles = build_profiles_from_meta(meta);
        }
        self.sync_cbf_profile_count();
    }

    pub(super) fn run_loop(&mut self, shared: Arc<(Mutex<WorkerShared>, Condvar)>) {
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

    pub(super) fn select_profile_idx(&mut self, next_idx: usize, source: &str) {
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

    pub(super) fn run_minimal_smid_probe(&mut self) {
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

    pub(super) fn publish_snapshot(&self) {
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


pub(super) fn epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}
