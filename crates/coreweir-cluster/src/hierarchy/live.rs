//! Live 4-tier closed-loop hardware benchmark configuration, aggregation, and execution.

use serde::{Deserialize, Serialize};

use coreweir::error::{CoreWeirError, Result};
use coreweir::os_telemetry::{LoopbackProbeMetrics, OsHostSnapshot};

use crate::impact::SiteImpact;

use super::tiers::SiteBudget;

/// Configuration for the live hardware 4-tier closed-loop benchmark ([`run_live_hierarchy_benchmark`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LiveHierarchyConfig {
    /// Number of concurrent GPU or Green-Context workers (`1..=8`, default `2`).
    pub workers: usize,
    /// Number of paired comparison rounds (`1..=20`, default `2`).
    pub rounds: usize,
    /// Measured execution window duration per arm per round in seconds (`0.1..=30.0`, default `0.8`).
    pub window_s: f64,
    /// Base CUDA device ordinal when running on a single GPU (`0`).
    pub device_index: i32,
}

impl Default for LiveHierarchyConfig {
    fn default() -> Self {
        Self {
            workers: 2,
            rounds: 2,
            window_s: 0.8,
            device_index: 0,
        }
    }
}

impl LiveHierarchyConfig {
    /// Validates live benchmark arguments cleanly.
    pub fn validate(&self) -> Result<()> {
        if !(1..=8).contains(&self.workers) {
            return Err(CoreWeirError::Hierarchy(format!(
                "workers must be in 1..=8, got {}",
                self.workers
            )));
        }
        if !(1..=20).contains(&self.rounds) {
            return Err(CoreWeirError::Hierarchy(format!(
                "rounds must be in 1..=20, got {}",
                self.rounds
            )));
        }
        if !self.window_s.is_finite() || !(0.1..=30.0).contains(&self.window_s) {
            return Err(CoreWeirError::Hierarchy(format!(
                "window_s must be finite and in [0.1, 30.0], got {}",
                self.window_s
            )));
        }
        if self.device_index < 0 {
            return Err(CoreWeirError::Hierarchy(format!(
                "device_index must be >= 0, got {}",
                self.device_index
            )));
        }
        Ok(())
    }
}

/// Metadata summarizing the live hardware configuration executed.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LiveHierarchyConfigSummary {
    /// Actual number of physical GPUs or verified Green Context workers executed.
    pub n_workers: usize,
    /// Number of paired comparison rounds executed.
    pub rounds: usize,
    /// Window duration per arm per round in seconds.
    pub window_s: f64,
    /// Hardware GPU device name reported by CUDA/NVML.
    pub device_name: String,
    /// Execution topology (`"single_gpu_1way"`, `"single_gpu_Nway_green_context"`, `"multi_gpu_N"`).
    pub hardware_mode: String,
}

/// Aggregated live metrics (mean ± 95% Student-$t$ CI) for one control arm.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LiveArmSummary {
    /// Policy identifier (`"static_first_fit_unpartitioned"`, `"ablation_static_split"`,
    /// `"ablation_health_only"`, `"coreweir_4tier"`).
    pub policy_name: String,
    /// Mean per-round SLA-compliant urgent operations completed.
    pub total_useful_ops: u64,
    /// Mean per-round background work units completed.
    pub total_bg_ops: f64,
    /// Mean per-round background shortfall relative to measured baseline throughput.
    pub bg_shortfall: f64,
    /// Mean per-round measured GPU board energy in Joules.
    pub total_energy_j: f64,
    /// Mean $\eta_{\mathrm{CW}}$ (`useful_ops / energy_j`) across rounds.
    pub eta_cw: f64,
    /// Two-sided 95% Student-$t$ CI on `eta_cw`.
    pub eta_cw_ci95: [f64; 2],
    /// Mean urgent SLA compliance fraction in `[0, 1]`.
    pub mean_sla_compliance: f64,
    /// Two-sided 95% Student-$t$ CI on `mean_sla_compliance`.
    pub sla_compliance_ci95: [f64; 2],
    /// Mean cluster `effective_time_loss` in `[0, 1]`.
    pub effective_time_loss: f64,
    /// Two-sided 95% Student-$t$ CI on `effective_time_loss`.
    pub effective_time_loss_ci95: [f64; 2],
    /// Total `L2` cycles rejected by Safety-Twin across rounds.
    pub twin_rejections: usize,
    /// Total unverified / invariant-violating plans executed across rounds (`0` for Safety-Twin arms).
    pub unsafe_plans_executed: usize,
    /// Total `L1` thermal/degradation failover events across rounds.
    pub thermal_failover_events: usize,
    /// Total steps executed in autonomous offline fallback mode across rounds.
    pub offline_fallback_steps: usize,
    /// Total `L0` partition profile switches across rounds.
    pub partition_switches: usize,
    /// Total GPU-steps operating with an active DVFS power-cap trim below baseline limit.
    pub power_cap_trim_steps: usize,
}

/// Live 4-arm paired ablation benchmark report emitted by [`run_live_hierarchy_benchmark`].
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct LiveHierarchyReport {
    /// Hardware & execution summary.
    pub config: LiveHierarchyConfigSummary,
    /// Live host CPU, RAM, process, and active NIC telemetry snapshot.
    pub os_host: OsHostSnapshot,
    /// Live TCP loopback RTT & throughput probe metrics.
    pub loopback_fabric: LoopbackProbeMetrics,
    /// Final `L3` [`SiteBudget`] from the CoreWeir arm.
    pub final_site_budget: SiteBudget,
    /// Arm 1: Static Unpartitioned + Health-Blind First-Fit + Static OSPF.
    pub baseline: LiveArmSummary,
    /// Arm 2: Static Hardware SM Split + Health-Blind First-Fit + Static OSPF.
    pub ablation_static_split: LiveArmSummary,
    /// Arm 3: Unpartitioned + `SoH` `place_min_waste` + LP + Safety-Twin (`L2` only).
    pub ablation_health_only: LiveArmSummary,
    /// Arm 4: Full CoreWeir 4-Tier Hierarchical Controller (`L3 -> L2 -> L1 -> L0`).
    pub coreweir: LiveArmSummary,
    /// Mean paired percentage gain in $\eta_{\mathrm{CW}}$ (`coreweir` vs `baseline`).
    pub eta_cw_gain_pct: f64,
    /// Two-sided 95% Student-$t$ CI on paired $\eta_{\mathrm{CW}}$ percentage gain vs `baseline`.
    pub eta_cw_gain_pct_ci95: [f64; 2],
    /// Mean absolute SLA compliance gain in percentage points (`coreweir` vs `baseline`).
    pub sla_gain_pct_pts: f64,
    /// Mean absolute reduction in cluster `effective_time_loss` (`baseline - coreweir`).
    pub effective_time_loss_reduction: f64,
    /// Mean paired percentage gain in $\eta_{\mathrm{CW}}$ (`coreweir` vs `ablation_static_split`).
    pub eta_cw_vs_static_split_pct: f64,
    /// Annualized site projection grounded in live measured NVML power.
    pub site_impact: SiteImpact,
}

/// Runs a live 4-arm paired ablation (`baseline`, `ablation_static_split`,
/// `ablation_health_only`, `coreweir`) on physical GPU hardware, NVML energy telemetry,
/// and OS/loopback fabric measurements.
///
/// Fails loudly (`Err`) if no live CUDA GPU or NVML/OS telemetry is available.
pub fn run_live_hierarchy_benchmark(cfg: &LiveHierarchyConfig) -> Result<LiveHierarchyReport> {
    cfg.validate()?;

    #[cfg(not(any(feature = "cuda", feature = "driver")))]
    {
        Err(CoreWeirError::TelemetryUnavailable(
            "run_live_hierarchy_benchmark requires the `driver` or `cuda` feature".to_string(),
        ))
    }

    #[cfg(any(feature = "cuda", feature = "driver"))]
    {
        live_impl::execute_live_hierarchy(cfg)
    }
}

#[cfg(any(feature = "cuda", feature = "driver"))]
mod live_impl {
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    use coreweir::_internal::pci::{find_matching_device_index, normalize_pci_bus_id};
    use coreweir::_internal::stats::{linear_percentile, mean_and_t_ci95 as raw_mean_and_t_ci95};
    use coreweir::backend::{
        CudaGreenContextBackend, CudaStreamPriorityBackend, DeviceCapabilities,
        GpuPartitionBackend,
    };
    use coreweir::nvml::GpuSnapshot;
    use coreweir::os_telemetry::{probe_loopback_fabric, OsTelemetryProvider};
    use coreweir::roofline::RooflineConfig;
    use coreweir::silicon::{
        device_count, CudaBuffer, CudaEvent, CudaStream, GreenContextNwaySplit, SiliconController,
        StreamRef,
    };
    use coreweir::telemetry::{discover_telemetry, GenericPowerSampler, TelemetryProvider};

    use crate::impact::{site_impact, SiteAssumptions};
    use crate::placement::{
        evaluate_placement, place_first_fit, DEFAULT_CKPT_MIN, DEFAULT_HOURS, DEFAULT_RESTART_MIN,
    };
    use crate::routing::{network_waste, ospf_route, route_plans_for_graph, Graph, COMM_SHARE};
    use crate::soh::{GpuRecord, RiskModel};
    use crate::twin::{compute_effective_time_loss, run_controller, verify_plan};

    use super::super::tiers::{
        ClusterCoordinator, ClusterTelemetrySummary, LiveGpuWindow, MeasuredGpuObservation,
        NodeSupervisor, SitePolicy,
    };
    use super::*;

    #[derive(Debug, Clone, Copy, Default)]
    struct LiveRoundMetrics {
        useful_ops: u64,
        bg_ops: f64,
        bg_shortfall: f64,
        energy_j: f64,
        eta_cw: f64,
        mean_sla: f64,
        eff_loss: f64,
        twin_rejections: usize,
        unsafe_plans_executed: usize,
        failovers: usize,
        offline_steps: usize,
        switches: usize,
        power_trims: usize,
    }

    fn mean_ci95_pair(vals: &[f64]) -> (f64, [f64; 2]) {
        let (mean, lo, hi) = raw_mean_and_t_ci95(vals);
        (mean, [lo, hi])
    }

    fn aggregate_live_rounds(policy_name: &str, runs: &[LiveRoundMetrics]) -> LiveArmSummary {
        let n_f = (runs.len().max(1)) as f64;
        let total_useful_ops =
            (runs.iter().map(|r| r.useful_ops as f64).sum::<f64>() / n_f).round() as u64;
        let total_bg_ops = runs.iter().map(|r| r.bg_ops).sum::<f64>() / n_f;
        let bg_shortfall = runs.iter().map(|r| r.bg_shortfall).sum::<f64>() / n_f;
        let total_energy_j = runs.iter().map(|r| r.energy_j).sum::<f64>() / n_f;

        let etas: Vec<f64> = runs.iter().map(|r| r.eta_cw).collect();
        let slas: Vec<f64> = runs.iter().map(|r| r.mean_sla).collect();
        let losses: Vec<f64> = runs.iter().map(|r| r.eff_loss).collect();

        let (eta_cw, eta_ci) = mean_ci95_pair(&etas);
        let (mean_sla_compliance, sla_ci_raw) = mean_ci95_pair(&slas);
        let (effective_time_loss, loss_ci_raw) = mean_ci95_pair(&losses);

        LiveArmSummary {
            policy_name: policy_name.to_string(),
            total_useful_ops,
            total_bg_ops,
            bg_shortfall,
            total_energy_j,
            eta_cw,
            eta_cw_ci95: [eta_ci[0].max(0.0), eta_ci[1].max(0.0)],
            mean_sla_compliance,
            sla_compliance_ci95: [sla_ci_raw[0].clamp(0.0, 1.0), sla_ci_raw[1].clamp(0.0, 1.0)],
            effective_time_loss,
            effective_time_loss_ci95: [
                loss_ci_raw[0].clamp(0.0, 1.0),
                loss_ci_raw[1].clamp(0.0, 1.0),
            ],
            twin_rejections: runs.iter().map(|r| r.twin_rejections).sum(),
            unsafe_plans_executed: runs.iter().map(|r| r.unsafe_plans_executed).sum(),
            thermal_failover_events: runs.iter().map(|r| r.failovers).sum(),
            offline_fallback_steps: runs.iter().map(|r| r.offline_steps).sum(),
            partition_switches: runs.iter().map(|r| r.switches).sum(),
            power_cap_trim_steps: runs.iter().map(|r| r.power_trims).sum(),
        }
    }

    fn match_nvml_device(
        telemetry: &dyn TelemetryProvider,
        cuda_pci_bus_id: &str,
        fallback_idx: i32,
    ) -> Result<u32> {
        let count = telemetry.device_count();
        if count == 0 {
            return Err(CoreWeirError::TelemetryUnavailable(
                "Telemetry provider reported 0 devices".to_string(),
            ));
        }
        let fallback = fallback_idx.max(0) as u32;
        let fallback_bounded = if fallback < count { fallback } else { 0 };
        if let Some(idx) = find_matching_device_index(
            Some(cuda_pci_bus_id),
            count,
            Some(fallback_bounded),
            |i| {
                telemetry
                    .device_capabilities(i)
                    .ok()
                    .and_then(|c| c.pci_bus_id)
            },
        ) {
            return Ok(idx);
        }
        if normalize_pci_bus_id(cuda_pci_bus_id).is_some() && count > 1 {
            return Err(CoreWeirError::TelemetryUnavailable(format!(
                "No telemetry device matched CUDA PCI bus ID {cuda_pci_bus_id}"
            )));
        }
        Ok(fallback_bounded)
    }

    struct KernelBuffers {
        u_in: CudaBuffer,
        u_out: CudaBuffer,
        u_n: i32,
        u_blocks: i32,
        bg_fma: CudaBuffer,
        extra_bg_fma: Vec<CudaBuffer>,
        bg_fma_n: i32,
        bg_fma_blocks: i32,
    }

    impl KernelBuffers {
        fn allocate(ctrl: &SiliconController, total_sms: i32) -> Result<Self> {
            ctrl.bind_device()?;
            let init_stream = CudaStream::new()?;
            let u_blocks = 16_i32;
            let u_n = u_blocks * 256 * 4;
            let mut u_in = CudaBuffer::alloc_f32(u_n as usize)?;
            let u_out = CudaBuffer::alloc_f32(u_blocks as usize)?;
            u_in.fill_f32(init_stream.stream_ref(), u_n, 4242)?;

            let bg_fma_n = 2 * 1024 * 1024;
            let bg_fma_blocks = (total_sms * 2).clamp(16, 256);
            let mut bg_fma = CudaBuffer::alloc_f32(bg_fma_n as usize)?;
            bg_fma.fill_f32(init_stream.stream_ref(), bg_fma_n, 9001)?;

            ctrl.stream_synchronize(init_stream.stream_ref())?;
            Ok(Self {
                u_in,
                u_out,
                u_n,
                u_blocks,
                bg_fma,
                extra_bg_fma: Vec::new(),
                bg_fma_n,
                bg_fma_blocks,
            })
        }

        fn ensure_extra_worker_buffers(
            &mut self,
            ctrl: &SiliconController,
            count: usize,
        ) -> Result<()> {
            if self.extra_bg_fma.len() >= count {
                return Ok(());
            }
            ctrl.bind_device()?;
            let init_stream = CudaStream::new()?;
            while self.extra_bg_fma.len() < count {
                let seed = 9100 + self.extra_bg_fma.len() as u64;
                let mut buf = CudaBuffer::alloc_f32(self.bg_fma_n as usize)?;
                buf.fill_f32(init_stream.stream_ref(), self.bg_fma_n, seed)?;
                self.extra_bg_fma.push(buf);
            }
            ctrl.stream_synchronize(init_stream.stream_ref())
        }
    }

    fn linear_p95_ms(latencies_ms: &[f64]) -> Result<f64> {
        if latencies_ms.is_empty() {
            return Ok(0.0);
        }
        let mut sorted = Vec::with_capacity(latencies_ms.len());
        for &v in latencies_ms {
            if !v.is_finite() || v < 0.0 {
                return Err(CoreWeirError::Backend(format!(
                    "Latency sample must be finite and >= 0, got {v}"
                )));
            }
            sorted.push(v);
        }
        sorted.sort_by(f64::total_cmp);
        Ok(linear_percentile(&sorted, 95.0))
    }

    fn measure_solo_p95_ms(ctrl: &SiliconController, bufs: &mut KernelBuffers) -> Result<f64> {
        ctrl.bind_device()?;
        let stream = CudaStream::new()?;
        let ev_s = CudaEvent::new(true)?;
        let ev_e = CudaEvent::new(true)?;

        for _ in 0..8 {
            ctrl.launch_urgent_reduce(
                stream.stream_ref(),
                &bufs.u_in,
                &mut bufs.u_out,
                bufs.u_n,
                128,
                bufs.u_blocks,
            )?;
        }
        ctrl.stream_synchronize(stream.stream_ref())?;

        let mut lats = Vec::with_capacity(24);
        for _ in 0..24 {
            ev_s.record(stream.stream_ref())?;
            ctrl.launch_urgent_reduce(
                stream.stream_ref(),
                &bufs.u_in,
                &mut bufs.u_out,
                bufs.u_n,
                128,
                bufs.u_blocks,
            )?;
            ev_e.record(stream.stream_ref())?;
            ev_e.synchronize()?;
            lats.push(f64::from(ev_s.elapsed_ms(&ev_e)?));
        }
        linear_p95_ms(&lats)
    }

    fn build_nway_partition_plan(
        total_sms: i32,
        min_part: i32,
        align: i32,
        requested_workers: usize,
    ) -> Option<Vec<i32>> {
        if requested_workers < 2 || min_part <= 0 || total_sms < min_part * 2 {
            return None;
        }
        let step = align.max(min_part).max(1);
        let max_parts = (total_sms / step).min(8) as usize;
        let k = requested_workers.min(max_parts);
        if k < 2 {
            return None;
        }
        let per = ((total_sms / (k as i32)) / step).max(1) * step;
        let per = if per * ((k - 1) as i32) + min_part <= total_sms {
            per
        } else {
            step
        };
        let mut parts = vec![per; k - 1];
        let carved: i32 = parts.iter().sum();
        let rem = total_sms - carved;
        if rem < min_part {
            return None;
        }
        parts.push(rem);
        Some(parts)
    }

    struct WindowStreams<'a> {
        urgent: StreamRef<'a>,
        bg: StreamRef<'a>,
        extra_workers: &'a [StreamRef<'a>],
    }

    fn run_gpu_window(
        ctrl: &SiliconController,
        telemetry: &Arc<dyn TelemetryProvider>,
        nvml_idx: u32,
        streams: WindowStreams<'_>,
        bufs: &mut KernelBuffers,
        window_s: f64,
    ) -> Result<(Vec<f64>, u64, f64, f64, f64)> {
        ctrl.bind_device()?;
        bufs.ensure_extra_worker_buffers(ctrl, streams.extra_workers.len())?;

        // Warmup 2 urgent + 1 bg launch before opening sampler window.
        for _ in 0..2 {
            ctrl.launch_urgent_reduce(
                streams.urgent,
                &bufs.u_in,
                &mut bufs.u_out,
                bufs.u_n,
                128,
                bufs.u_blocks,
            )?;
        }
        ctrl.launch_fma_compute(
            streams.bg,
            &mut bufs.bg_fma,
            bufs.bg_fma_n,
            320,
            bufs.bg_fma_blocks,
        )?;
        ctrl.stream_synchronize(streams.urgent)?;
        ctrl.stream_synchronize(streams.bg)?;

        let sampler = GenericPowerSampler::start(
            Arc::clone(telemetry),
            nvml_idx,
            ((window_s * 1000.0).ceil() as u64).max(100),
            25,
        )?;

        let ev_s = CudaEvent::new(true)?;
        let ev_e = CudaEvent::new(true)?;
        // Cap in-flight background launches per stream so work stays bounded inside `target_dur`.
        let bg_events = [CudaEvent::new(false)?, CudaEvent::new(false)?];
        let mut bg_in_flight = [false, false];
        let mut extra_events = Vec::with_capacity(streams.extra_workers.len());
        for _ in streams.extra_workers {
            extra_events.push(CudaEvent::new(false)?);
        }
        let mut extra_in_flight = vec![false; streams.extra_workers.len()];
        let target_dur = Duration::from_secs_f64(window_s);
        let t_start = Instant::now();

        let mut latencies_ms = Vec::with_capacity(256);
        let mut bg_launches = 0u64;
        let mut step_idx = 0usize;

        while t_start.elapsed() < target_dur {
            for (slot, ev) in bg_events.iter().enumerate() {
                let ready = !bg_in_flight[slot] || ev.query()?;
                if ready {
                    ctrl.launch_fma_compute(
                        streams.bg,
                        &mut bufs.bg_fma,
                        bufs.bg_fma_n,
                        320,
                        bufs.bg_fma_blocks,
                    )?;
                    ev.record(streams.bg)?;
                    bg_in_flight[slot] = true;
                    bg_launches += 1;
                    break;
                }
            }

            if !streams.extra_workers.is_empty() {
                let w_idx = step_idx % streams.extra_workers.len();
                let ws = streams.extra_workers[w_idx];
                let ready = !extra_in_flight[w_idx] || extra_events[w_idx].query()?;
                if ready {
                    // Each extra worker writes to its own dedicated buffer (no cross-stream write-write race).
                    ctrl.launch_fma_compute(
                        ws,
                        &mut bufs.extra_bg_fma[w_idx],
                        bufs.bg_fma_n,
                        160,
                        (bufs.bg_fma_blocks / 2).max(8),
                    )?;
                    extra_events[w_idx].record(ws)?;
                    extra_in_flight[w_idx] = true;
                    bg_launches += 1;
                }
            }

            ev_s.record(streams.urgent)?;
            ctrl.launch_urgent_reduce(
                streams.urgent,
                &bufs.u_in,
                &mut bufs.u_out,
                bufs.u_n,
                128,
                bufs.u_blocks,
            )?;
            ev_e.record(streams.urgent)?;
            ev_e.synchronize()?;
            latencies_ms.push(f64::from(ev_s.elapsed_ms(&ev_e)?));
            step_idx += 1;
        }

        // Drain ALL active streams before stopping power sampler so tail energy is captured.
        ctrl.stream_synchronize(streams.urgent)?;
        ctrl.stream_synchronize(streams.bg)?;
        for &ws in streams.extra_workers {
            ctrl.stream_synchronize(ws)?;
        }

        let energy_win = sampler.stop()?;
        let urgent_ops = latencies_ms.len() as u64;
        let bg_progress = bg_launches as f64;
        Ok((
            latencies_ms,
            urgent_ops,
            bg_progress,
            energy_win.energy_j,
            energy_win.duration_s,
        ))
    }

    fn backend_for_device(
        ctrl: &SiliconController,
        telemetry: &Arc<dyn TelemetryProvider>,
    ) -> Result<Box<dyn GpuPartitionBackend>> {
        let meta = ctrl.query_meta()?;
        if meta.supports_green_ctx && meta.sm_info.total_sms >= meta.sm_info.min_partition_size * 2 {
            let align = meta
                .sm_info
                .min_partition_size
                .max(meta.sm_info.coscheduled_alignment)
                .max(1);
            let targets: Vec<i32> = [1, 2, 3]
                .into_iter()
                .map(|m| m * align)
                .filter(|&t| meta.sm_info.total_sms - t >= meta.sm_info.min_partition_size)
                .collect();
            if !targets.is_empty() {
                if let Ok(gc) = CudaGreenContextBackend::new_with_telemetry(
                    ctrl,
                    &targets,
                    Some(telemetry.as_ref()),
                ) {
                    return Ok(Box::new(gc));
                }
            }
        }
        let sp = CudaStreamPriorityBackend::new_with_telemetry(
            ctrl.device_index(),
            Some(telemetry.as_ref()),
        )?;
        Ok(Box::new(sp))
    }

    struct LiveGpuDevice {
        nvml_idx: u32,
        caps: DeviceCapabilities,
        ctrl: SiliconController,
        bufs: KernelBuffers,
        solo_p95_ms: f64,
        base_sla_ms: f64,
        nominal_power_w: f64,
        power_bounds_w: Option<(f64, f64)>,
        initial_power_w: Option<f64>,
    }

    struct ArmGpuOutput {
        latencies_ms: Vec<f64>,
        urgent_ops: u64,
        bg_progress: f64,
        energy_j: f64,
        duration_s: f64,
    }

    fn run_arm_across_devices(
        devices: &mut [LiveGpuDevice],
        stream_pairs: &[(u64, u64)],
        extra_streams_dev0: &[u64],
        telemetry: &Arc<dyn TelemetryProvider>,
        window_s: f64,
    ) -> Result<Vec<ArmGpuOutput>> {
        if devices.len() != stream_pairs.len() {
            return Err(CoreWeirError::Hierarchy(format!(
                "device count ({}) != stream pair count ({})",
                devices.len(),
                stream_pairs.len()
            )));
        }
        if devices.len() == 1 {
            let dev = &mut devices[0];
            let (u_raw, bg_raw) = stream_pairs[0];
            // SAFETY: Streams live inside the active backend for the duration of this window.
            let urgent = unsafe { StreamRef::from_raw_unchecked(u_raw) };
            // SAFETY: Streams live inside the active backend for the duration of this window.
            let bg = unsafe { StreamRef::from_raw_unchecked(bg_raw) };
            let extra_refs: Vec<StreamRef<'_>> = extra_streams_dev0
                .iter()
                // SAFETY: Streams live inside `GreenContextNwaySplit` for the duration of this window.
                .map(|&h| unsafe { StreamRef::from_raw_unchecked(h) })
                .collect();
            let (latencies_ms, urgent_ops, bg_progress, energy_j, duration_s) = run_gpu_window(
                &dev.ctrl,
                telemetry,
                dev.nvml_idx,
                WindowStreams {
                    urgent,
                    bg,
                    extra_workers: &extra_refs,
                },
                &mut dev.bufs,
                window_s,
            )?;
            return Ok(vec![ArmGpuOutput {
                latencies_ms,
                urgent_ops,
                bg_progress,
                energy_j,
                duration_s,
            }]);
        }

        let results: Vec<Result<ArmGpuOutput>> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(devices.len());
            for (dev, &(u_raw, bg_raw)) in devices.iter_mut().zip(stream_pairs.iter()) {
                let tel = Arc::clone(telemetry);
                handles.push(scope.spawn(move || {
                    // SAFETY: Streams live inside the active per-device backend for this window.
                    let urgent = unsafe { StreamRef::from_raw_unchecked(u_raw) };
                    // SAFETY: Streams live inside the active per-device backend for this window.
                    let bg = unsafe { StreamRef::from_raw_unchecked(bg_raw) };
                    let (latencies_ms, urgent_ops, bg_progress, energy_j, duration_s) =
                        run_gpu_window(
                            &dev.ctrl,
                            &tel,
                            dev.nvml_idx,
                            WindowStreams {
                                urgent,
                                bg,
                                extra_workers: &[],
                            },
                            &mut dev.bufs,
                            window_s,
                        )?;
                    Ok(ArmGpuOutput {
                        latencies_ms,
                        urgent_ops,
                        bg_progress,
                        energy_j,
                        duration_s,
                    })
                }));
            }
            handles
                .into_iter()
                .map(|h| {
                    h.join().unwrap_or_else(|_| {
                        Err(CoreWeirError::Hierarchy(
                            "Multi-GPU worker thread panicked during window execution".to_string(),
                        ))
                    })
                })
                .collect()
        });

        results.into_iter().collect()
    }

    struct ArmWindowAggregate {
        useful_ops: u64,
        bg_ops: f64,
        energy_j: f64,
        mean_sla: f64,
        snaps: Vec<GpuSnapshot>,
        p95s: Vec<f64>,
    }

    fn run_arm_and_aggregate(
        devices: &mut [LiveGpuDevice],
        backends: &[Box<dyn GpuPartitionBackend>],
        extra_raw_dev0: &[u64],
        telemetry: &Arc<dyn TelemetryProvider>,
        window_s: f64,
        base_sla_ms: f64,
    ) -> Result<ArmWindowAggregate> {
        let streams: Vec<(u64, u64)> = backends
            .iter()
            .map(|b| {
                let p = b.active_profile();
                (p.urgent_stream, p.background_stream)
            })
            .collect();
        let outs = run_arm_across_devices(
            devices,
            &streams,
            extra_raw_dev0,
            telemetry,
            window_s,
        )?;

        let mut useful_ops = 0u64;
        let mut bg_ops = 0.0_f64;
        let mut energy_j = 0.0_f64;
        let mut sla_sum = 0.0_f64;
        let mut snaps = Vec::with_capacity(devices.len());
        let mut p95s = Vec::with_capacity(devices.len());

        for (dev, out) in devices.iter().zip(outs.iter()) {
            let snap = telemetry.snapshot(dev.nvml_idx)?;
            let p95 = linear_p95_ms(&out.latencies_ms)?;
            let hits = out
                .latencies_ms
                .iter()
                .filter(|&&l| l <= base_sla_ms)
                .count();
            let sla = if out.latencies_ms.is_empty() {
                1.0
            } else {
                (hits as f64) / (out.latencies_ms.len() as f64)
            };
            useful_ops += ((out.urgent_ops as f64) * sla).round() as u64;
            bg_ops += out.bg_progress;
            energy_j += out.energy_j;
            sla_sum += sla;
            snaps.push(snap);
            p95s.push(p95);
        }

        let mean_sla = sla_sum / (devices.len() as f64);
        Ok(ArmWindowAggregate {
            useful_ops,
            bg_ops,
            energy_j,
            mean_sla,
            snaps,
            p95s,
        })
    }

    struct StaticArmContext<'a> {
        os_host: &'a OsHostSnapshot,
        risk_model: &'a RiskModel,
        graph: &'a Graph,
        src: usize,
        dst: usize,
        demand_gbps: f64,
        base_sla_ms: f64,
        job_gpus: usize,
    }

    fn build_static_arm_round(
        devices: &[LiveGpuDevice],
        ctx: &StaticArmContext<'_>,
        agg: &ArmWindowAggregate,
        plan_id: &str,
        plan_label: &str,
        bg_shortfall: f64,
    ) -> Result<LiveRoundMetrics> {
        let mut fleet = Vec::with_capacity(devices.len());
        for (gid, (dev, (snap, &p95))) in devices
            .iter()
            .zip(agg.snaps.iter().zip(agg.p95s.iter()))
            .enumerate()
        {
            fleet.push(GpuRecord::from_measured_telemetry_with_model(
                gid,
                &dev.caps,
                snap,
                ctx.os_host,
                p95,
                ctx.base_sla_ms,
                ctx.risk_model,
            )?);
        }
        let ospf = ospf_route(ctx.graph, ctx.src, ctx.dst, ctx.demand_gbps)?;
        let ff = evaluate_placement(
            &fleet,
            &place_first_fit(&fleet, ctx.job_gpus)?,
            "first_fit",
            "Health-blind first-fit",
            DEFAULT_HOURS,
            DEFAULT_CKPT_MIN,
            DEFAULT_RESTART_MIN,
        )?;
        let check = verify_plan(
            plan_id,
            plan_label,
            ospf,
            ff,
            false,
            false,
            0.35,
            COMM_SHARE,
        )?;
        Ok(LiveRoundMetrics {
            useful_ops: agg.useful_ops,
            bg_ops: agg.bg_ops,
            bg_shortfall,
            energy_j: agg.energy_j,
            eta_cw: (agg.useful_ops as f64) / agg.energy_j.max(1e-6),
            mean_sla: agg.mean_sla,
            eff_loss: check.effective_time_loss,
            twin_rejections: 0,
            unsafe_plans_executed: usize::from(!check.passed()),
            failovers: 0,
            offline_steps: 0,
            switches: 0,
            power_trims: 0,
        })
    }

    pub fn execute_live_hierarchy(cfg: &LiveHierarchyConfig) -> Result<LiveHierarchyReport> {
        let telemetry = discover_telemetry()?;
        let os_prov = OsTelemetryProvider::new()?;
        let cuda_n = device_count()?;
        if cuda_n <= 0 {
            return Err(CoreWeirError::TelemetryUnavailable(
                "No CUDA GPU devices detected".to_string(),
            ));
        }

        let multi_gpu = cuda_n >= 2 && cfg.workers >= 2;
        let device_ordinals: Vec<i32> = if multi_gpu {
            let nw = cfg.workers.min(cuda_n as usize) as i32;
            (0..nw).collect()
        } else {
            if cfg.device_index >= cuda_n {
                return Err(CoreWeirError::TelemetryUnavailable(format!(
                    "Requested device_index {} out of range ({} CUDA devices)",
                    cfg.device_index, cuda_n
                )));
            }
            vec![cfg.device_index]
        };

        let mut devices = Vec::with_capacity(device_ordinals.len());
        for &cuda_idx in &device_ordinals {
            let ctrl = SiliconController::new(cuda_idx)?;
            let meta = ctrl.query_meta()?;
            let nvml_idx = match_nvml_device(telemetry.as_ref(), &meta.pci_bus_id, cuda_idx)?;
            let caps = telemetry.device_capabilities(nvml_idx)?;
            let snap = telemetry.snapshot(nvml_idx)?;
            let power_bounds_w = telemetry.power_limit_bounds_w(nvml_idx).ok().flatten();
            let nominal_power_w = snap
                .power_limit_w
                .or(snap.power_default_limit_w)
                .or(power_bounds_w.map(|(_, hi)| hi))
                .ok_or_else(|| {
                    CoreWeirError::TelemetryUnavailable(format!(
                        "GPU {} ({}) reported no power limit or power bounds",
                        nvml_idx, caps.name
                    ))
                })?;
            let mut bufs = KernelBuffers::allocate(&ctrl, meta.sm_info.total_sms)?;
            let solo_p95_ms = measure_solo_p95_ms(&ctrl, &mut bufs)?;
            let base_sla_ms = (solo_p95_ms * 2.5).max(0.15);
            devices.push(LiveGpuDevice {
                nvml_idx,
                caps,
                ctrl,
                bufs,
                solo_p95_ms,
                base_sla_ms,
                nominal_power_w,
                power_bounds_w,
                initial_power_w: snap.power_w,
            });
        }

        let mut nway_split: Option<GreenContextNwaySplit> = None;
        let (n_workers, hardware_mode) = if multi_gpu {
            let nw = devices.len();
            (nw, format!("multi_gpu_{nw}_devices"))
        } else {
            let meta0 = devices[0].ctrl.query_meta()?;
            if cfg.workers >= 2 && meta0.supports_green_ctx {
                if let Some(parts) = build_nway_partition_plan(
                    meta0.sm_info.total_sms,
                    meta0.sm_info.min_partition_size,
                    meta0.sm_info.coscheduled_alignment,
                    cfg.workers,
                ) {
                    let split = devices[0].ctrl.create_nway_split(
                        &parts,
                        false,
                        meta0.supports_balanced_wq,
                        None,
                        true,
                    )?;
                    let verified_sets = devices[0].ctrl.probe_nway_sm_ids(&split, 16, 50_000)?;
                    let nw = verified_sets.len();
                    nway_split = Some(split);
                    (nw, format!("single_gpu_{nw}way_green_context"))
                } else {
                    (1, "single_gpu_1way".to_string())
                }
            } else {
                (1, "single_gpu_1way".to_string())
            }
        };

        let job_gpus = devices.len();
        let base_sla_ms =
            devices.iter().map(|d| d.base_sla_ms).sum::<f64>() / (devices.len() as f64);
        let nominal_gpu_power_w =
            devices.iter().map(|d| d.nominal_power_w).sum::<f64>() / (devices.len() as f64);
        let agg_bounds = devices.iter().filter_map(|d| d.power_bounds_w).reduce(
            |(lo_a, hi_a), (lo_b, hi_b)| (lo_a.max(lo_b), hi_a.min(hi_b)),
        );
        let mean_init_power_w = {
            let vals: Vec<f64> = devices.iter().filter_map(|d| d.initial_power_w).collect();
            if vals.is_empty() {
                None
            } else {
                Some(vals.iter().sum::<f64>() / (vals.len() as f64))
            }
        };

        let mut backends_base = Vec::with_capacity(devices.len());
        let mut backends_static = Vec::with_capacity(devices.len());
        let mut backends_health = Vec::with_capacity(devices.len());
        let mut backends_cw = Vec::with_capacity(devices.len());
        for dev in &devices {
            backends_base.push(backend_for_device(&dev.ctrl, &telemetry)?);
            let mut b_st = backend_for_device(&dev.ctrl, &telemetry)?;
            let last_idx = b_st.profiles().len().saturating_sub(1);
            b_st.select_profile(last_idx)?;
            backends_static.push(b_st);
            backends_health.push(backend_for_device(&dev.ctrl, &telemetry)?);
            backends_cw.push(backend_for_device(&dev.ctrl, &telemetry)?);
        }

        let mut l0_cfg = RooflineConfig::default();
        if let Some((min_w, max_w)) = agg_bounds {
            if max_w >= min_w {
                l0_cfg.min_power_w = min_w;
                l0_cfg.max_power_w = Some(nominal_gpu_power_w.clamp(min_w, max_w));
            }
        }

        let mut supervisor = NodeSupervisor::new(0, 0, backends_cw, base_sla_ms, l0_cfg)?;
        let risk_model = RiskModel::calibrated_prior();
        let site_assumptions = SiteAssumptions::from_measured_node(mean_init_power_w, 1.2, 1024);
        let site_policy = SitePolicy::new(site_assumptions);
        let mut coordinator = ClusterCoordinator::new(
            risk_model.clone(),
            base_sla_ms,
            nominal_gpu_power_w,
            agg_bounds,
            0.35,
        )?;
        let mut health_coord = ClusterCoordinator::new(
            risk_model.clone(),
            base_sla_ms,
            nominal_gpu_power_w,
            agg_bounds,
            0.35,
        )?;

        let mut base_rounds = Vec::with_capacity(cfg.rounds);
        let mut static_rounds = Vec::with_capacity(cfg.rounds);
        let mut health_rounds = Vec::with_capacity(cfg.rounds);
        let mut cw_rounds = Vec::with_capacity(cfg.rounds);
        let mut paired_gain_base_pct = Vec::with_capacity(cfg.rounds);
        let mut paired_gain_split_pct = Vec::with_capacity(cfg.rounds);

        let mut cum_cw_useful = 0u64;
        let mut cum_cw_energy_j = 0.0_f64;
        let mut cum_cw_rej = 0usize;
        let mut cum_cw_unsafe = 0usize;

        let mut last_os_host = os_prov.snapshot()?;
        let mut last_loopback = probe_loopback_fabric(128 * 1024, 15)?;
        let mut final_site_budget =
            site_policy.compute_budget(&ClusterTelemetrySummary::default(), false);
        let mut last_site_impact: Option<SiteImpact> = None;

        for round in 0..cfg.rounds {
            let os_host = os_prov.snapshot()?;
            let loopback = probe_loopback_fabric(128 * 1024, 15)?;
            let burst = round % 2 == 1;

            let base_graph = Graph::from_measured_host_fabric(&os_host.nics, &loopback, 1.0)?;
            let (src, dst) = base_graph.default_endpoints()?;
            let (graph, demand_gbps) = if burst {
                base_graph.prepare_burst(src)?
            } else {
                let dem = (base_graph.total_egress_capacity_gbps(src) * 0.40).max(0.2);
                (base_graph, dem)
            };

            let extra_raw_dev0: Vec<u64> = match &nway_split {
                Some(sp) => (1..sp.partition_count())
                    .filter_map(|i| sp.stream(i))
                    .collect(),
                None => Vec::new(),
            };

            let static_ctx = StaticArmContext {
                os_host: &os_host,
                risk_model: &risk_model,
                graph: &graph,
                src,
                dst,
                demand_gbps,
                base_sla_ms,
                job_gpus,
            };

            // 1. Baseline arm (profile 0 unpartitioned + OSPF + First-Fit unverified)
            for b in &mut backends_base {
                b.select_profile(0)?;
            }
            let b_agg = run_arm_and_aggregate(
                &mut devices,
                &backends_base,
                &extra_raw_dev0,
                &telemetry,
                cfg.window_s,
                base_sla_ms,
            )?;
            let ref_bg = b_agg.bg_ops.max(1.0);
            base_rounds.push(build_static_arm_round(
                &devices,
                &static_ctx,
                &b_agg,
                "static",
                "Static baseline",
                0.0,
            )?);

            // 2. Static Split arm (widest SM split + OSPF + First-Fit unverified)
            let s_agg = run_arm_and_aggregate(
                &mut devices,
                &backends_static,
                &extra_raw_dev0,
                &telemetry,
                cfg.window_s,
                base_sla_ms,
            )?;
            static_rounds.push(build_static_arm_round(
                &devices,
                &static_ctx,
                &s_agg,
                "static_split",
                "Static split baseline",
                (ref_bg - s_agg.bg_ops).max(0.0),
            )?);

            // 3. Health-Only arm (unpartitioned L0 + L2 LP + SoH + SafetyTwin)
            for b in &mut backends_health {
                b.select_profile(0)?;
            }
            let h_agg = run_arm_and_aggregate(
                &mut devices,
                &backends_health,
                &extra_raw_dev0,
                &telemetry,
                cfg.window_s,
                base_sla_ms,
            )?;
            let h_obs: Vec<MeasuredGpuObservation<'_>> = devices
                .iter()
                .zip(h_agg.snaps.iter().zip(h_agg.p95s.iter()))
                .map(|(dev, (snap, &p95))| MeasuredGpuObservation {
                    capabilities: &dev.caps,
                    snapshot: snap,
                    p95_ms: p95,
                    target_sla_ms: base_sla_ms,
                })
                .collect();
            let h_fleet = health_coord.build_live_fleet(&h_obs, &os_host)?;
            let h_budget = site_policy.compute_budget(&ClusterTelemetrySummary::default(), false);
            let mut h_rej = 0usize;
            let mut h_unsafe = 0usize;
            let h_loss = match health_coord.compute_directive(
                &graph,
                src,
                dst,
                demand_gbps,
                &h_fleet,
                &h_budget,
                job_gpus,
            ) {
                Ok(dir) => {
                    if !dir.verified_by_twin {
                        h_unsafe += 1;
                    }
                    let net_s = network_waste(dir.route.peak_load, COMM_SHARE);
                    compute_effective_time_loss(
                        dir.placement.rollback_share,
                        dir.placement.straggler_slowdown,
                        net_s,
                    )
                }
                Err(_) => {
                    h_rej += 1;
                    0.0
                }
            };
            health_rounds.push(LiveRoundMetrics {
                useful_ops: h_agg.useful_ops,
                bg_ops: h_agg.bg_ops,
                bg_shortfall: (ref_bg - h_agg.bg_ops).max(0.0),
                energy_j: h_agg.energy_j,
                eta_cw: (h_agg.useful_ops as f64) / h_agg.energy_j.max(1e-6),
                mean_sla: h_agg.mean_sla,
                eff_loss: h_loss,
                twin_rejections: h_rej,
                unsafe_plans_executed: h_unsafe,
                failovers: 0,
                offline_steps: 0,
                switches: 0,
                power_trims: 0,
            });

            // 4. Full CoreWeir 4-Tier arm (L3 -> L2 -> L1 -> L0 closed loop across 2 sub-windows)
            let sub_windows = 2usize;
            let sub_s = (cfg.window_s / (sub_windows as f64)).max(0.15);
            let mut cw_useful = 0u64;
            let mut cw_bg = 0.0_f64;
            let mut cw_ej = 0.0_f64;
            let mut cw_sla_sum = 0.0_f64;
            let mut cw_loss_sum = 0.0_f64;
            let mut cw_rej = 0usize;
            let mut cw_unsafe = 0usize;
            let mut cw_failovers = 0usize;
            let mut cw_switches = 0usize;
            let mut cw_trims = 0usize;

            for _sub in 0..sub_windows {
                let cw_streams = supervisor.slot_streams();
                let outs = run_arm_across_devices(
                    &mut devices,
                    &cw_streams,
                    &extra_raw_dev0,
                    &telemetry,
                    sub_s,
                )?;
                let windows: Vec<LiveGpuWindow> = outs
                    .into_iter()
                    .map(|o| LiveGpuWindow {
                        latencies_ms: o.latencies_ms,
                        urgent_ops_completed: o.urgent_ops,
                        bg_progress: o.bg_progress,
                        energy_j: Some(o.energy_j),
                        duration_s: o.duration_s,
                    })
                    .collect();
                let step_rep = supervisor.step_live(&*telemetry, &os_host, &windows, &risk_model)?;

                cw_useful += step_rep.summary.useful_ops;
                cw_bg += step_rep.summary.bg_ops;
                cw_ej += step_rep.summary.energy_j;
                cum_cw_useful += step_rep.summary.useful_ops;
                cum_cw_energy_j += step_rep.summary.energy_j;
                let mean_sub_sla = step_rep.summary.sla_compliance.iter().sum::<f64>()
                    / (step_rep.summary.sla_compliance.len().max(1) as f64);
                cw_sla_sum += mean_sub_sla;
                cw_failovers += step_rep.summary.failover_events;

                for dec in &step_rep.l0_decisions {
                    if dec.previous_label != dec.next_label {
                        cw_switches += 1;
                    }
                }
                for (dev, applied_cap) in devices.iter().zip(supervisor.applied_power_caps()) {
                    if applied_cap.is_some_and(|w| w < dev.nominal_power_w - 0.1) {
                        cw_trims += 1;
                    }
                }

                let mean_soh = step_rep.summary.soh_scores.iter().sum::<f64>()
                    / (step_rep.summary.soh_scores.len().max(1) as f64);
                let c_summary = ClusterTelemetrySummary {
                    total_useful_ops: cum_cw_useful,
                    total_energy_j: cum_cw_energy_j,
                    cluster_eta_cw: (cum_cw_useful as f64) / cum_cw_energy_j.max(1e-6),
                    mean_sla_compliance: mean_sub_sla,
                    active_gpus: devices.len(),
                    degraded_gpus: step_rep.summary.degraded_gpus,
                    mean_soh,
                    twin_rejections: cum_cw_rej,
                    unsafe_plans_executed: cum_cw_unsafe,
                };
                final_site_budget = site_policy.compute_budget(&c_summary, false);

                let cw_obs: Vec<MeasuredGpuObservation<'_>> = devices
                    .iter()
                    .enumerate()
                    .map(|(i, dev)| MeasuredGpuObservation {
                        capabilities: &dev.caps,
                        snapshot: &step_rep.summary.snapshots[i],
                        p95_ms: step_rep
                            .l0_decisions
                            .get(i)
                            .map_or(0.0, |d| d.observed_p95_ms),
                        target_sla_ms: supervisor.slot_sla_ms(i),
                    })
                    .collect();
                let live_fleet = coordinator.build_live_fleet(&cw_obs, &os_host)?;
                match coordinator.compute_directive(
                    &graph,
                    src,
                    dst,
                    demand_gbps,
                    &live_fleet,
                    &final_site_budget,
                    job_gpus,
                ) {
                    Ok(dir) => {
                        if !dir.verified_by_twin {
                            cw_unsafe += 1;
                            cum_cw_unsafe += 1;
                        }
                        supervisor.apply_directive(&dir)?;
                        let net_s = network_waste(dir.route.peak_load, COMM_SHARE);
                        cw_loss_sum += compute_effective_time_loss(
                            dir.placement.rollback_share,
                            dir.placement.straggler_slowdown,
                            net_s,
                        );
                    }
                    Err(_) => {
                        cw_rej += 1;
                        cum_cw_rej += 1;
                    }
                }
            }

            let cw_eta = (cw_useful as f64) / cw_ej.max(1e-6);
            let b_eta = (b_agg.useful_ops as f64) / b_agg.energy_j.max(1e-6);
            let s_eta = (s_agg.useful_ops as f64) / s_agg.energy_j.max(1e-6);
            paired_gain_base_pct.push(100.0 * (cw_eta - b_eta) / b_eta.max(1e-9));
            paired_gain_split_pct.push(100.0 * (cw_eta - s_eta) / s_eta.max(1e-9));

            cw_rounds.push(LiveRoundMetrics {
                useful_ops: cw_useful,
                bg_ops: cw_bg,
                bg_shortfall: (ref_bg - cw_bg).max(0.0),
                energy_j: cw_ej,
                eta_cw: cw_eta,
                mean_sla: cw_sla_sum / (sub_windows as f64),
                eff_loss: cw_loss_sum / (sub_windows as f64),
                twin_rejections: cw_rej,
                unsafe_plans_executed: cw_unsafe,
                failovers: cw_failovers,
                offline_steps: 0,
                switches: cw_switches,
                power_trims: cw_trims,
            });

            if round + 1 == cfg.rounds {
                let g_raw = Graph::from_measured_host_fabric(&os_host.nics, &loopback, 1.0)?;
                let (gs, gd) = g_raw.default_endpoints()?;
                let (g_b, b_dem) = g_raw.prepare_burst(gs)?;
                let burst_routes = route_plans_for_graph(&g_b, gs, gd, b_dem)?;
                let mut snaps_last = Vec::with_capacity(devices.len());
                for dev in &devices {
                    snaps_last.push(telemetry.snapshot(dev.nvml_idx)?);
                }
                let obs_last: Vec<MeasuredGpuObservation<'_>> = devices
                    .iter()
                    .zip(snaps_last.iter())
                    .map(|(dev, snap)| MeasuredGpuObservation {
                        capabilities: &dev.caps,
                        snapshot: snap,
                        p95_ms: dev.solo_p95_ms,
                        target_sla_ms: dev.base_sla_ms,
                    })
                    .collect();
                let fleet_last = coordinator.build_live_fleet(&obs_last, &os_host)?;
                let ctrl_run = run_controller(
                    &g_b,
                    gs,
                    gd,
                    b_dem,
                    &fleet_last,
                    true,
                    false,
                    job_gpus,
                    0.35,
                    DEFAULT_CKPT_MIN,
                    COMM_SHARE,
                )?;
                last_site_impact = Some(site_impact(&ctrl_run, &burst_routes, &site_assumptions)?);
            }

            last_os_host = os_host;
            last_loopback = loopback;
        }

        if let Some(mut sp) = nway_split {
            let _ = sp.close();
        }

        let baseline = aggregate_live_rounds("static_first_fit_unpartitioned", &base_rounds);
        let ablation_static_split =
            aggregate_live_rounds("ablation_static_split", &static_rounds);
        let ablation_health_only =
            aggregate_live_rounds("ablation_health_only", &health_rounds);
        let coreweir = aggregate_live_rounds("coreweir_4tier", &cw_rounds);

        let (eta_cw_gain_pct, eta_cw_gain_pct_ci95) = mean_ci95_pair(&paired_gain_base_pct);
        let (eta_cw_vs_static_split_pct, _) = mean_ci95_pair(&paired_gain_split_pct);
        let sla_gain_pct_pts = 100.0 * (coreweir.mean_sla_compliance - baseline.mean_sla_compliance);
        let effective_time_loss_reduction =
            (baseline.effective_time_loss - coreweir.effective_time_loss).max(0.0);

        let site_impact_res = last_site_impact.ok_or_else(|| {
            CoreWeirError::Hierarchy("missing final site_impact calculation".to_string())
        })?;

        Ok(LiveHierarchyReport {
            config: LiveHierarchyConfigSummary {
                n_workers,
                rounds: cfg.rounds,
                window_s: cfg.window_s,
                device_name: devices[0].caps.name.clone(),
                hardware_mode,
            },
            os_host: last_os_host,
            loopback_fabric: last_loopback,
            final_site_budget,
            baseline,
            ablation_static_split,
            ablation_health_only,
            coreweir,
            eta_cw_gain_pct,
            eta_cw_gain_pct_ci95,
            sla_gain_pct_pts,
            effective_time_loss_reduction,
            eta_cw_vs_static_split_pct,
            site_impact: site_impact_res,
        })
    }
}
