use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::_internal::stats::quantiles_p50_p95_p99;
use crate::backend::{PartitionCapability, PartitionProfile};
use crate::controller::{CanaryPool, GreenContextPool};
use crate::error::{CoreWeirError, Result};
use crate::nvml::{EnergyWindow, NvmlMonitor, PowerSampler};
use crate::roofline::{
    CbfAction, CbfAdmissionGate, RooflineConfig, RooflineEtaController, RooflineObservation,
};
use crate::silicon::{
    evaluate_nway_split_safety, CudaEvent, CudaStream, SiliconController,
};

use super::types::{
    phase_sub_regime, BenchConfig, BenchRegime, NwaySplitProbeReport, SoloBaseline, TrialResult,
    UrgentSample, ADAPTIVE_ROOFLINE_LABEL,
};
use super::workloads::{
    derive_target_period_ms, launch_bg_indexed, launch_canary_probe, launch_urgent_indexed,
    RegimeWorkloads,
};

/// Measures isolated solo urgent kernel latencies in back-to-back GPU bursts after active clock
/// ramp warmup so Dynamic Boost remains in a loaded P-state rather than idling at ~465 MHz.
pub(super) fn measure_single_solo(
    ctrl: &SiliconController,
    workloads: &mut RegimeWorkloads,
    regime: BenchRegime,
    mon: &NvmlMonitor,
) -> Result<SoloBaseline> {
    debug_assert_ne!(regime, BenchRegime::PhaseShiftMixed);
    let stream = CudaStream::new()?;
    let sref = stream.stream_ref();

    // Ramp clocks into an active loaded P-state before timing.
    let ramp_end = Instant::now() + Duration::from_millis(120);
    while Instant::now() < ramp_end {
        ctrl.launch_fma_compute(
            sref,
            &mut workloads.fma_out,
            workloads.fma_n,
            workloads.fma_iters / 2,
            workloads.fma_bg_blocks,
        )?;
    }
    for _ in 0..32 {
        launch_urgent_indexed(ctrl, workloads, regime, sref, None)?;
    }
    stream.synchronize()?;

    let bursts = 4_usize;
    let ops_per_burst = 32_usize;
    let mut ev_starts = Vec::with_capacity(ops_per_burst);
    let mut ev_ends = Vec::with_capacity(ops_per_burst);
    for _ in 0..ops_per_burst {
        ev_starts.push(CudaEvent::new(true)?);
        ev_ends.push(CudaEvent::new(true)?);
    }

    let mut lats = Vec::with_capacity(bursts * ops_per_burst);
    let mut clocks = Vec::with_capacity(bursts * 2);

    for _ in 0..bursts {
        for i in 0..ops_per_burst {
            ev_starts[i].record(sref)?;
            launch_urgent_indexed(ctrl, workloads, regime, sref, None)?;
            ev_ends[i].record(sref)?;
        }
        if let Some(clk) = mon.snapshot()?.sm_clock_mhz {
            clocks.push(f64::from(clk));
        }
        stream.synchronize()?;
        if let Some(clk) = mon.snapshot()?.sm_clock_mhz {
            clocks.push(f64::from(clk));
        }
        for i in 0..ops_per_burst {
            lats.push(f64::from(ev_starts[i].elapsed_ms(&ev_ends[i])?));
        }
    }

    let (p50, p95, p99) = quantiles_p50_p95_p99(&lats);
    let sla_ms = (2.5 * p50).max(1.5 * p95);
    let mean_sm_clock_mhz = if clocks.is_empty() {
        0.0
    } else {
        clocks.iter().sum::<f64>() / (clocks.len() as f64)
    };
    let sla_kcycles = if mean_sm_clock_mhz > 0.0 {
        sla_ms * mean_sm_clock_mhz
    } else {
        0.0
    };
    let target_period_ms = derive_target_period_ms(regime, p50, p95);

    Ok(SoloBaseline {
        regime: regime.as_str().to_string(),
        solo_p50_ms: p50,
        solo_p95_ms: p95,
        solo_p99_ms: p99,
        sla_ms,
        mean_sm_clock_mhz,
        sla_kcycles,
        target_period_ms,
        sub_regime_sla_ms: BTreeMap::new(),
        sub_regime_sla_kcycles: BTreeMap::new(),
        sub_regime_sm_clock_mhz: BTreeMap::new(),
        sub_regime_target_period_ms: BTreeMap::new(),
    })
}

pub(super) fn compose_phase_shift_solo(fma: &SoloBaseline, triad: &SoloBaseline) -> SoloBaseline {
    let fma_key = BenchRegime::ComputeBoundFma.as_str().to_string();
    let triad_key = BenchRegime::MemoryBoundTriad.as_str().to_string();

    let mut sub_ms = BTreeMap::new();
    sub_ms.insert(fma_key.clone(), fma.sla_ms);
    sub_ms.insert(triad_key.clone(), triad.sla_ms);

    let mut sub_kc = BTreeMap::new();
    sub_kc.insert(fma_key.clone(), fma.sla_kcycles);
    sub_kc.insert(triad_key.clone(), triad.sla_kcycles);

    let mut sub_clk = BTreeMap::new();
    sub_clk.insert(fma_key.clone(), fma.mean_sm_clock_mhz);
    sub_clk.insert(triad_key.clone(), triad.mean_sm_clock_mhz);

    // Pre-registered mixed-phase periods: ~0.35 ms during FMA (0-35%, 65-100%), ~2.5 ms during Triad (35-65%).
    let fma_mixed_period_ms = fma.target_period_ms.max(0.35);
    let triad_mixed_period_ms = triad.target_period_ms.max(2.5);
    let mut sub_period = BTreeMap::new();
    sub_period.insert(fma_key, fma_mixed_period_ms);
    sub_period.insert(triad_key, triad_mixed_period_ms);

    let weighted_p50 = 0.70 * fma.solo_p50_ms + 0.30 * triad.solo_p50_ms;
    let weighted_p95 = 0.70 * fma.solo_p95_ms + 0.30 * triad.solo_p95_ms;
    let weighted_p99 = fma.solo_p99_ms.max(triad.solo_p99_ms);
    let weighted_clk = 0.70 * fma.mean_sm_clock_mhz + 0.30 * triad.mean_sm_clock_mhz;
    let mean_rate_per_ms = (0.70 / fma_mixed_period_ms) + (0.30 / triad_mixed_period_ms);
    let effective_period_ms = if mean_rate_per_ms > 0.0 {
        1.0 / mean_rate_per_ms
    } else {
        fma_mixed_period_ms
    };

    SoloBaseline {
        regime: BenchRegime::PhaseShiftMixed.as_str().to_string(),
        solo_p50_ms: weighted_p50,
        solo_p95_ms: weighted_p95,
        solo_p99_ms: weighted_p99,
        sla_ms: fma.sla_ms,
        mean_sm_clock_mhz: weighted_clk,
        sla_kcycles: fma.sla_kcycles,
        target_period_ms: effective_period_ms,
        sub_regime_sla_ms: sub_ms,
        sub_regime_sla_kcycles: sub_kc,
        sub_regime_sm_clock_mhz: sub_clk,
        sub_regime_target_period_ms: sub_period,
    }
}

struct TrialFinalizeMeta {
    regime: BenchRegime,
    condition: String,
    round_idx: usize,
    urgent_sms: i32,
    background_sms: i32,
    ring_depth: usize,
    window_s: f64,
    power_limit_w: Option<f64>,
    adaptive_switches: Option<usize>,
}

fn finalize_trial(
    meta: TrialFinalizeMeta,
    mut completed_raw: Vec<(f64, f64, BenchRegime)>,
    uncompleted_arrivals: &[(f64, BenchRegime)],
    bg_completed: usize,
    ew: EnergyWindow,
    solo: &SoloBaseline,
    workloads: &RegimeWorkloads,
) -> TrialResult {
    let trial_clk = ew.mean_sm_clock_mhz;
    let completed_count = completed_raw.len();
    let total_offered = completed_count + uncompleted_arrivals.len();
    let window_ms = meta.window_s * 1000.0;

    let mut samples = Vec::with_capacity(total_offered);
    let mut resp_lats = Vec::with_capacity(total_offered);
    let mut gpu_lats = Vec::with_capacity(completed_count);
    let mut sla_hits = 0usize;

    for (queue_delay_ms, gpu_exec_ms, sub) in completed_raw.drain(..) {
        let response_ms = queue_delay_ms + gpu_exec_ms;
        let met = solo.sample_meets_sla(sub, queue_delay_ms, gpu_exec_ms, trial_clk);
        if met {
            sla_hits += 1;
        }
        resp_lats.push(response_ms);
        gpu_lats.push(gpu_exec_ms);
        samples.push(UrgentSample {
            response_ms,
            gpu_exec_ms: Some(gpu_exec_ms),
            sub_regime: sub,
            sla_met: met,
            completed: true,
        });
    }

    // Uncensored tail: include in-flight and still-queued arrivals at t_end with lower-bound latency.
    for &(arrival_s, sub) in uncompleted_arrivals {
        let lb_ms = (window_ms - arrival_s * 1000.0).max(0.0);
        resp_lats.push(lb_ms);
        samples.push(UrgentSample {
            response_ms: lb_ms,
            gpu_exec_ms: None,
            sub_regime: sub,
            sla_met: false,
            completed: false,
        });
    }

    let (p50, p95, p99) = quantiles_p50_p95_p99(&resp_lats);
    let (gpu_p50, _, gpu_p99) = quantiles_p50_p95_p99(&gpu_lats);
    let sla_compliance_rate = if total_offered == 0 {
        0.0
    } else {
        (sla_hits as f64) / (total_offered as f64)
    };
    let completion_rate = if total_offered == 0 {
        0.0
    } else {
        (completed_count as f64) / (total_offered as f64)
    };

    let (urgent_work_per_op, bg_work_per_op, throughput_unit, throughput_scale, goodput_unit) =
        workloads.work_spec(meta.regime);

    let dur = ew.duration_s.max(1e-6);
    let energy_j = ew.energy_j.max(1e-6);
    let bg_work = (bg_completed as f64) * bg_work_per_op;
    let raw_u_work = (completed_count as f64) * urgent_work_per_op;
    let sla_u_work = (sla_hits as f64) * urgent_work_per_op;

    TrialResult {
        regime: meta.regime.as_str().to_string(),
        condition: meta.condition,
        round_idx: meta.round_idx,
        urgent_sms: meta.urgent_sms,
        background_sms: meta.background_sms,
        bg_ring_depth: meta.ring_depth,
        n_urgent_samples: completed_count,
        urgent_offered_samples: total_offered,
        urgent_offered_ops_s: (total_offered as f64) / dur,
        completion_rate,
        urgent_p50_ms: p50,
        urgent_p95_ms: p95,
        urgent_p99_ms: p99,
        urgent_gpu_p50_ms: gpu_p50,
        urgent_gpu_p99_ms: gpu_p99,
        urgent_p50_kcycles: p50 * trial_clk,
        urgent_p99_kcycles: p99 * trial_clk,
        sla_ms: solo.sla_ms,
        sla_compliance_rate,
        urgent_ops_s: (completed_count as f64) / dur,
        bg_ops_s: (bg_completed as f64) / dur,
        total_ops_s: ((completed_count + bg_completed) as f64) / dur,
        bg_completed_ops: bg_completed,
        bg_throughput_unit: throughput_unit.to_string(),
        bg_throughput: (bg_work * throughput_scale) / dur,
        duration_s: ew.duration_s,
        energy_j: ew.energy_j,
        hw_energy_j: ew.hw_energy_j,
        hw_energy_valid: ew.hw_energy_valid,
        trap_energy_j: ew.trap_energy_j,
        energy_source: ew.energy_source,
        mean_power_w: ew.mean_power_w,
        power_limit_w: meta.power_limit_w,
        mean_temp_c: ew.mean_temp_c,
        mean_sm_clock_mhz: trial_clk,
        mean_gpu_util_pct: ew.mean_gpu_util_pct,
        mean_mem_util_pct: ew.mean_mem_util_pct,
        thermal_throttle_frac: ew.thermal_throttle_frac,
        power_throttle_frac: ew.power_throttle_frac,
        eta_cw: (sla_hits as f64) / energy_j,
        raw_goodput_per_j: (bg_work + raw_u_work) / energy_j,
        sla_goodput_per_j: (bg_work + sla_u_work) / energy_j,
        goodput_unit: goodput_unit.to_string(),
        adaptive_switches: meta.adaptive_switches,
        samples,
    }
}

#[inline]
fn next_launch_candidate(
    cfg: &BenchConfig,
    schedule: &[(f64, BenchRegime)],
    arrival_idx: usize,
    elapsed_s: f64,
    fallback_regime: BenchRegime,
) -> Option<(f64, f64, BenchRegime)> {
    if cfg.open_loop {
        schedule.get(arrival_idx).and_then(|&(sched_s, u_sub)| {
            if elapsed_s >= sched_s {
                Some((sched_s, (elapsed_s - sched_s) * 1000.0, u_sub))
            } else {
                None
            }
        })
    } else {
        Some((
            elapsed_s,
            0.0,
            phase_sub_regime(fallback_regime, elapsed_s, cfg.window_s),
        ))
    }
}

#[inline]
fn spin_yield_step(progressed: bool, idle_spins: &mut u32) {
    if progressed {
        *idle_spins = 0;
    } else {
        // R3-BENCH-01: spin-poll without Windows 1 ms timer sleep.
        std::hint::spin_loop();
        *idle_spins = idle_spins.wrapping_add(1);
        if idle_spins.is_multiple_of(64) {
            std::thread::yield_now();
        }
    }
}

fn collect_uncompleted_arrivals(
    open_loop: bool,
    schedule: &[(f64, BenchRegime)],
    in_flight_sched: Option<(f64, BenchRegime)>,
    arrival_idx: usize,
    completed_len: usize,
) -> Vec<(f64, BenchRegime)> {
    let mut uncompleted = Vec::new();
    if open_loop {
        if let Some((sched_s, sub)) = in_flight_sched {
            uncompleted.push((sched_s, sub));
        }
        if arrival_idx < schedule.len() {
            uncompleted.extend_from_slice(&schedule[arrival_idx..]);
        }
        debug_assert_eq!(completed_len + uncompleted.len(), schedule.len());
    }
    uncompleted
}

pub(super) struct TrialEnv<'a> {
    pub(super) ctrl: &'a SiliconController,
    pub(super) workloads: &'a mut RegimeWorkloads,
    pub(super) round_idx: usize,
    pub(super) solo: &'a SoloBaseline,
    pub(super) schedule: &'a [(f64, BenchRegime)],
    pub(super) mon: &'a Arc<NvmlMonitor>,
    pub(super) cfg: &'a BenchConfig,
}

pub(super) fn run_steady_state_trial(
    env: &mut TrialEnv<'_>,
    regime: BenchRegime,
    pool: &GreenContextPool,
    cond_idx: usize,
) -> Result<TrialResult> {
    let pair_meta = pool.pair(cond_idx).clone();
    let (urgent_stream, bg_stream) = pool.stream_refs(cond_idx)?;

    for i in 0..env.cfg.warmup_ops {
        let sub = if regime == BenchRegime::PhaseShiftMixed && i % 2 == 1 {
            BenchRegime::MemoryBoundTriad
        } else if regime == BenchRegime::PhaseShiftMixed {
            BenchRegime::ComputeBoundFma
        } else {
            regime
        };
        launch_bg_indexed(env.ctrl, env.workloads, sub, bg_stream, cond_idx)?;
        launch_urgent_indexed(env.ctrl, env.workloads, sub, urgent_stream, Some(cond_idx))?;
    }
    env.ctrl.stream_synchronize(urgent_stream)?;
    env.ctrl.stream_synchronize(bg_stream)?;

    let ring_depth = env.cfg.bg_ring_depth.max(1);
    let mut bg_events = Vec::with_capacity(ring_depth);
    for _ in 0..ring_depth {
        bg_events.push(CudaEvent::new(false)?);
    }
    let u_start = CudaEvent::new(true)?;
    let u_end = CudaEvent::new(true)?;

    let init_sub = phase_sub_regime(regime, 0.0, env.cfg.window_s);
    for ev in &bg_events {
        launch_bg_indexed(env.ctrl, env.workloads, init_sub, bg_stream, cond_idx)?;
        ev.record(bg_stream)?;
    }

    let cap_hint = if env.cfg.open_loop {
        env.schedule.len().max(256)
    } else {
        16_384
    };
    let mut completed_raw: Vec<(f64, f64, BenchRegime)> = Vec::with_capacity(cap_hint);
    let mut bg_completed: usize = 0;
    let power_limit_w = env.mon.snapshot()?.power_limit_w;

    let sampler = PowerSampler::start(
        Arc::clone(env.mon),
        (env.cfg.window_s * 1000.0) as u64 + 100,
        env.cfg.nvml_interval_ms,
    )?;

    let t_start = Instant::now();
    let t_end = t_start + Duration::from_secs_f64(env.cfg.window_s);
    let mut in_flight: Option<(f64, f64, BenchRegime)> = None;
    let mut arrival_idx: usize = 0;

    if let Some((first_s, q_ms, first_sub)) =
        next_launch_candidate(env.cfg, env.schedule, 0, 0.0, regime)
    {
        if first_s <= 0.0 {
            u_start.record(urgent_stream)?;
            launch_urgent_indexed(
                env.ctrl,
                env.workloads,
                first_sub,
                urgent_stream,
                Some(cond_idx),
            )?;
            u_end.record(urgent_stream)?;
            in_flight = Some((first_s, q_ms, first_sub));
            arrival_idx = 1;
        }
    }

    let mut idle_spins: u32 = 0;
    loop {
        let now = Instant::now();
        if now >= t_end {
            break;
        }
        let elapsed_s = now.saturating_duration_since(t_start).as_secs_f64();
        let bg_sub = phase_sub_regime(regime, elapsed_s, env.cfg.window_s);

        let mut progressed = false;
        for ev in &bg_events {
            if ev.query()? {
                bg_completed += 1;
                launch_bg_indexed(env.ctrl, env.workloads, bg_sub, bg_stream, cond_idx)?;
                ev.record(bg_stream)?;
                progressed = true;
            }
        }

        if let Some((_sched_s, queue_delay_ms, launched_sub)) = in_flight {
            if u_end.query()? {
                let gpu_ms = f64::from(u_start.elapsed_ms(&u_end)?);
                completed_raw.push((queue_delay_ms, gpu_ms, launched_sub));
                in_flight = None;
                progressed = true;
            }
        }

        if in_flight.is_none() {
            if let Some((sched_s, q_ms, u_sub)) =
                next_launch_candidate(env.cfg, env.schedule, arrival_idx, elapsed_s, regime)
            {
                u_start.record(urgent_stream)?;
                launch_urgent_indexed(
                    env.ctrl,
                    env.workloads,
                    u_sub,
                    urgent_stream,
                    Some(cond_idx),
                )?;
                u_end.record(urgent_stream)?;
                in_flight = Some((sched_s, q_ms, u_sub));
                arrival_idx += 1;
                progressed = true;
            }
        }

        spin_yield_step(progressed, &mut idle_spins);
    }

    // Drain leftover in-flight work before stopping PowerSampler so trailing kernel energy is captured.
    env.ctrl.stream_synchronize(urgent_stream)?;
    env.ctrl.stream_synchronize(bg_stream)?;
    let ew = sampler.stop()?;

    let uncompleted = collect_uncompleted_arrivals(
        env.cfg.open_loop,
        env.schedule,
        in_flight.map(|(s, _, sub)| (s, sub)),
        arrival_idx,
        completed_raw.len(),
    );

    Ok(finalize_trial(
        TrialFinalizeMeta {
            regime,
            condition: pair_meta.label,
            round_idx: env.round_idx,
            urgent_sms: pair_meta.urgent_sms,
            background_sms: pair_meta.background_sms,
            ring_depth,
            window_s: env.cfg.window_s,
            power_limit_w,
            adaptive_switches: None,
        },
        completed_raw,
        &uncompleted,
        bg_completed,
        ew,
        env.solo,
        env.workloads,
    ))
}

pub(super) fn estimate_sub_window_energy_j(
    prev_energy_mj: Option<u64>,
    cur_energy_mj: Option<u64>,
    prev_power_w: Option<f64>,
    cur_power_w: Option<f64>,
    sub_dur_s: f64,
) -> Result<f64> {
    let dt = sub_dur_s.max(1e-6);
    if let (Some(e0), Some(e1)) = (prev_energy_mj, cur_energy_mj) {
        let delta_mj = e1.wrapping_sub(e0);
        if delta_mj > 0 {
            let hw_j = (delta_mj as f64) / 1000.0;
            // Guard against implausible backward wrap or stale jump using 1200 W ceiling.
            if hw_j <= 1200.0 * dt {
                return Ok(hw_j);
            }
        }
    }
    let avg_w = match (prev_power_w, cur_power_w) {
        (Some(p0), Some(p1)) => 0.5 * (p0 + p1),
        (None, Some(p)) | (Some(p), None) => p,
        (None, None) => {
            return Err(CoreWeirError::Nvml(
                "Cannot estimate sub-window energy: hardware energy counter delta and board power samples are unavailable"
                    .to_string(),
            ));
        }
    };
    Ok((avg_w.max(1.0) * dt).max(1e-6))
}

struct SliceAccumulator {
    active_idx: usize,
    switches: usize,
    used_profiles: Vec<bool>,
    sm_urgent_time_sum: f64,
    sm_bg_time_sum: f64,
    sm_time_total: f64,
    slice_start: Instant,
}

impl SliceAccumulator {
    fn new(n_profiles: usize, start_idx: usize, now: Instant) -> Self {
        let mut used_profiles = vec![false; n_profiles];
        used_profiles[start_idx] = true;
        Self {
            active_idx: start_idx,
            switches: 0,
            used_profiles,
            sm_urgent_time_sum: 0.0,
            sm_bg_time_sum: 0.0,
            sm_time_total: 0.0,
            slice_start: now,
        }
    }

    fn record_interval(&mut self, urgent_sms: i32, bg_sms: i32, now: Instant) {
        let dur = now.saturating_duration_since(self.slice_start).as_secs_f64();
        self.sm_urgent_time_sum += f64::from(urgent_sms) * dur;
        self.sm_bg_time_sum += f64::from(bg_sms) * dur;
        self.sm_time_total += dur;
        self.slice_start = now;
    }

    fn switch_to(&mut self, next_idx: usize, cur_u: i32, cur_b: i32, now: Instant) {
        self.record_interval(cur_u, cur_b, now);
        self.active_idx = next_idx;
        self.switches += 1;
        self.used_profiles[next_idx] = true;
    }

    fn effective_sms(&self, fallback_u: i32, fallback_b: i32) -> (i32, i32) {
        if self.sm_time_total > 0.0 {
            (
                (self.sm_urgent_time_sum / self.sm_time_total).round() as i32,
                (self.sm_bg_time_sum / self.sm_time_total).round() as i32,
            )
        } else {
            (fallback_u, fallback_b)
        }
    }
}

fn default_adaptive_roofline_config() -> RooflineConfig {
    RooflineConfig {
        alpha_ewma: 0.45,
        confirm_steps: 1,
        cooldown_steps: 1,
        mem_bw_threshold_pct: 55,
        mem_block_steps: 4,
        // Keep board power cap unmodified inside ABBA comparison trials for apples-to-apples metering.
        enable_power_cap_advisor: false,
        ..RooflineConfig::default()
    }
}

pub(super) fn run_adaptive_phase_shift_trial(
    env: &mut TrialEnv<'_>,
    pool: &GreenContextPool,
) -> Result<TrialResult> {
    let n_profiles = pool.len();
    let profiles: Vec<PartitionProfile> = (0..n_profiles)
        .map(|idx| {
            let pair = pool.pair(idx);
            let u = pair.urgent_sms.max(0) as u32;
            let b = pair.background_sms.max(0) as u32;
            PartitionProfile {
                index: idx,
                label: pair.label.clone(),
                compute_units_per_class: vec![u, b],
                urgent_units: u,
                background_units: b,
                is_partitioned: pair.is_partitioned,
                capability: PartitionCapability::HardwareGreenContext,
                urgent_stream: pair.urgent_stream,
                background_stream: pair.background_stream,
            }
        })
        .collect();

    // Warm up both FMA and Triad kernels inside every pre-allocated Green Context so
    // mid-window O(1) stream-pair swaps never encounter a cold context.
    let warmup_per_pair = env.cfg.warmup_ops.max(2);
    for idx in 0..n_profiles {
        let (u_ref, b_ref) = pool.stream_refs(idx)?;
        for i in 0..warmup_per_pair {
            let sub = if i % 2 == 1 {
                BenchRegime::MemoryBoundTriad
            } else {
                BenchRegime::ComputeBoundFma
            };
            launch_bg_indexed(env.ctrl, env.workloads, sub, b_ref, idx)?;
            launch_urgent_indexed(env.ctrl, env.workloads, sub, u_ref, Some(idx))?;
        }
        env.ctrl.stream_synchronize(u_ref)?;
        env.ctrl.stream_synchronize(b_ref)?;
    }

    // Controller receives NO oracle sub-regime label; it infers regime solely from latencies + NVML.
    let mut roofline = RooflineEtaController::new(env.solo.sla_ms, default_adaptive_roofline_config())?;
    let sub_window_s = (env.cfg.window_s / 16.0).clamp(0.08, 0.12);

    let ring_depth = env.cfg.bg_ring_depth.max(1);
    let mut bg_events = Vec::with_capacity(ring_depth);
    for _ in 0..ring_depth {
        bg_events.push(CudaEvent::new(false)?);
    }
    let u_start = CudaEvent::new(true)?;
    let u_end = CudaEvent::new(true)?;

    let init_sub = phase_sub_regime(BenchRegime::PhaseShiftMixed, 0.0, env.cfg.window_s);
    let (init_u, init_b) = pool.stream_refs(0)?;
    for ev in &bg_events {
        launch_bg_indexed(env.ctrl, env.workloads, init_sub, init_b, 0)?;
        ev.record(init_b)?;
    }

    let cap_hint = if env.cfg.open_loop {
        env.schedule.len().max(256)
    } else {
        16_384
    };
    let mut completed_raw: Vec<(f64, f64, BenchRegime)> = Vec::with_capacity(cap_hint);
    let mut sub_resp_lats: Vec<f64> = Vec::with_capacity(2048);
    let mut bg_completed: usize = 0;

    let init_snap = env.mon.snapshot()?;
    let power_limit_w = init_snap.power_limit_w;
    let mut prev_energy_mj = init_snap.energy_mj;
    let mut prev_power_w = init_snap.power_w;
    let mut cached_snap = init_snap;

    let sampler = PowerSampler::start(
        Arc::clone(env.mon),
        (env.cfg.window_s * 1000.0) as u64 + 100,
        env.cfg.nvml_interval_ms,
    )?;

    let t_start = Instant::now();
    let t_end = t_start + Duration::from_secs_f64(env.cfg.window_s);
    let mut sub_start = t_start;
    let mut sub_bg_start: usize = 0;
    let mut slices = SliceAccumulator::new(n_profiles, 0, t_start);

    let mut in_flight: Option<(f64, f64, BenchRegime)> = None;
    let mut arrival_idx: usize = 0;
    if let Some((first_s, q_ms, first_sub)) = next_launch_candidate(
        env.cfg,
        env.schedule,
        0,
        0.0,
        BenchRegime::PhaseShiftMixed,
    ) {
        if first_s <= 0.0 {
            u_start.record(init_u)?;
            launch_urgent_indexed(env.ctrl, env.workloads, first_sub, init_u, Some(0))?;
            u_end.record(init_u)?;
            in_flight = Some((first_s, q_ms, first_sub));
            arrival_idx = 1;
        }
    }

    let mut idle_spins: u32 = 0;
    loop {
        let now = Instant::now();
        if now >= t_end {
            break;
        }
        let elapsed_s = now.saturating_duration_since(t_start).as_secs_f64();
        let bg_sub = phase_sub_regime(BenchRegime::PhaseShiftMixed, elapsed_s, env.cfg.window_s);

        let mut progressed = false;
        let cur_bg_stream = pool.background_stream_ref(slices.active_idx)?;
        for ev in &bg_events {
            if ev.query()? {
                bg_completed += 1;
                launch_bg_indexed(
                    env.ctrl,
                    env.workloads,
                    bg_sub,
                    cur_bg_stream,
                    slices.active_idx,
                )?;
                ev.record(cur_bg_stream)?;
                progressed = true;
            }
        }

        if let Some((_sched_s, queue_delay_ms, launched_sub)) = in_flight {
            if u_end.query()? {
                let gpu_ms = f64::from(u_start.elapsed_ms(&u_end)?);
                completed_raw.push((queue_delay_ms, gpu_ms, launched_sub));
                sub_resp_lats.push(queue_delay_ms + gpu_ms);
                in_flight = None;
                progressed = true;
            }
        }

        // Evaluate controller and apply O(1) stream-pair swap only while no urgent op is in flight.
        if in_flight.is_none() {
            let sub_dur = now.saturating_duration_since(sub_start).as_secs_f64();
            if sub_dur >= sub_window_s && !sub_resp_lats.is_empty() {
                if let Some(fresh) = sampler.latest_snapshot() {
                    cached_snap = fresh;
                }
                let sub_energy_j = estimate_sub_window_energy_j(
                    prev_energy_mj,
                    cached_snap.energy_mj,
                    prev_power_w,
                    cached_snap.power_w,
                    sub_dur,
                )?;
                prev_energy_mj = cached_snap.energy_mj;
                prev_power_w = cached_snap.power_w;

                let obs = RooflineObservation {
                    latencies_ms: &sub_resp_lats,
                    urgent_ops_completed: sub_resp_lats.len() as u64,
                    bg_progress: (bg_completed - sub_bg_start) as f64,
                    energy_j: sub_energy_j,
                    duration_s: sub_dur,
                    snapshot: &cached_snap,
                };
                let (next_idx, _dec) = roofline.observe_profiles(&profiles, &obs)?;
                if next_idx != slices.active_idx {
                    let cur_pair = pool.pair(slices.active_idx);
                    slices.switch_to(
                        next_idx,
                        cur_pair.urgent_sms,
                        cur_pair.background_sms,
                        Instant::now(),
                    );
                }
                sub_start = Instant::now();
                sub_resp_lats.clear();
                sub_bg_start = bg_completed;
            }

            let launch_elapsed = Instant::now().saturating_duration_since(t_start).as_secs_f64();
            if let Some((sched_s, q_ms, u_sub)) = next_launch_candidate(
                env.cfg,
                env.schedule,
                arrival_idx,
                launch_elapsed,
                BenchRegime::PhaseShiftMixed,
            ) {
                let cur_u_stream = pool.urgent_stream_ref(slices.active_idx)?;
                u_start.record(cur_u_stream)?;
                launch_urgent_indexed(
                    env.ctrl,
                    env.workloads,
                    u_sub,
                    cur_u_stream,
                    Some(slices.active_idx),
                )?;
                u_end.record(cur_u_stream)?;
                in_flight = Some((sched_s, q_ms, u_sub));
                arrival_idx += 1;
                progressed = true;
            }
        }

        spin_yield_step(progressed, &mut idle_spins);
    }

    let tail_pair = pool.pair(slices.active_idx);
    slices.record_interval(tail_pair.urgent_sms, tail_pair.background_sms, Instant::now());

    for (idx, &used) in slices.used_profiles.iter().enumerate() {
        if used {
            let (u_ref, b_ref) = pool.stream_refs(idx)?;
            env.ctrl.stream_synchronize(u_ref)?;
            env.ctrl.stream_synchronize(b_ref)?;
        }
    }

    let ew = sampler.stop()?;
    let (eff_u_sms, eff_bg_sms) =
        slices.effective_sms(tail_pair.urgent_sms, tail_pair.background_sms);
    let uncompleted = collect_uncompleted_arrivals(
        env.cfg.open_loop,
        env.schedule,
        in_flight.map(|(s, _, sub)| (s, sub)),
        arrival_idx,
        completed_raw.len(),
    );

    Ok(finalize_trial(
        TrialFinalizeMeta {
            regime: BenchRegime::PhaseShiftMixed,
            condition: ADAPTIVE_ROOFLINE_LABEL.to_string(),
            round_idx: env.round_idx,
            urgent_sms: eff_u_sms,
            background_sms: eff_bg_sms,
            ring_depth,
            window_s: env.cfg.window_s,
            power_limit_w,
            adaptive_switches: Some(slices.switches),
        },
        completed_raw,
        &uncompleted,
        bg_completed,
        ew,
        env.solo,
        env.workloads,
    ))
}

struct CanaryBgSlot {
    ev: CudaEvent,
    profile_idx: Option<usize>,
}

fn canary_profiles_and_anchors(canary_pool: &CanaryPool) -> (Vec<PartitionProfile>, usize, usize, usize) {
    let n_profiles = canary_pool.len();
    let profiles: Vec<PartitionProfile> = (0..n_profiles)
        .map(|idx| {
            let p = canary_pool.profile(idx);
            let u = p.urgent_sms.max(0) as u32;
            let b = p.background_sms.max(0) as u32;
            PartitionProfile {
                index: idx,
                label: p.label.clone(),
                compute_units_per_class: vec![u, b],
                urgent_units: u,
                background_units: b,
                is_partitioned: true,
                capability: PartitionCapability::HardwareGreenContext,
                urgent_stream: p.urgent_stream,
                background_stream: p.background_stream,
            }
        })
        .collect();

    let start_idx = canary_pool
        .index_of("canary_8c_8u_44b")
        .or_else(|| {
            canary_pool
                .profiles()
                .iter()
                .position(|p| p.background_sms >= 44)
        })
        .unwrap_or(0);
    let return_idx = start_idx;
    let fallback_idx = canary_pool
        .index_of("green_24u_36b")
        .unwrap_or_else(|| n_profiles.saturating_sub(1));

    (profiles, start_idx, return_idx, fallback_idx)
}

fn warmup_canary_pool(
    ctrl: &SiliconController,
    workloads: &mut RegimeWorkloads,
    canary_pool: &CanaryPool,
    warmup_ops: usize,
) -> Result<()> {
    let warmup_per_pair = warmup_ops.max(2);
    for idx in 0..canary_pool.len() {
        let u_ref = canary_pool.urgent_stream(idx)?;
        let b_ref = canary_pool.bg_stream(idx)?;
        let c_opt = canary_pool.canary_stream(idx)?;
        for i in 0..warmup_per_pair {
            let sub = if i % 2 == 1 {
                BenchRegime::MemoryBoundTriad
            } else {
                BenchRegime::ComputeBoundFma
            };
            launch_bg_indexed(ctrl, workloads, sub, b_ref, idx)?;
            launch_urgent_indexed(ctrl, workloads, sub, u_ref, None)?;
            if let Some(c_ref) = c_opt {
                launch_canary_probe(ctrl, workloads, sub, c_ref)?;
            }
        }
        ctrl.stream_synchronize(u_ref)?;
        ctrl.stream_synchronize(b_ref)?;
        if let Some(c_ref) = c_opt {
            ctrl.stream_synchronize(c_ref)?;
        }
    }
    Ok(())
}

pub(super) fn run_adaptive_canary_phase_shift_trial(
    env: &mut TrialEnv<'_>,
    canary_pool: &CanaryPool,
) -> Result<TrialResult> {
    let (profiles, start_idx, return_idx, fallback_idx) = canary_profiles_and_anchors(canary_pool);
    let n_profiles = profiles.len();

    warmup_canary_pool(env.ctrl, env.workloads, canary_pool, env.cfg.warmup_ops)?;

    let mut roofline = RooflineEtaController::new(env.solo.sla_ms, default_adaptive_roofline_config())?;
    roofline.sync_active_index(start_idx);

    let mut cbf_gate =
        CbfAdmissionGate::new(env.solo.sla_ms, n_profiles, fallback_idx, return_idx, 0.25, 24)?
            .with_hysteresis(16, 3);

    let sub_window_s = (env.cfg.window_s / 16.0).clamp(0.08, 0.12);
    let ring_depth = env.cfg.bg_ring_depth.max(1);
    let mut bg_slots = Vec::with_capacity(ring_depth);
    for _ in 0..ring_depth {
        bg_slots.push(CanaryBgSlot {
            ev: CudaEvent::new(false)?,
            profile_idx: None,
        });
    }
    let u_start = CudaEvent::new(true)?;
    let u_end = CudaEvent::new(true)?;
    let c_start = CudaEvent::new(true)?;
    let c_end = CudaEvent::new(true)?;

    let init_sub = phase_sub_regime(BenchRegime::PhaseShiftMixed, 0.0, env.cfg.window_s);
    let init_b = canary_pool.bg_stream(start_idx)?;
    for slot in &mut bg_slots {
        launch_bg_indexed(env.ctrl, env.workloads, init_sub, init_b, start_idx)?;
        slot.ev.record(init_b)?;
        slot.profile_idx = Some(start_idx);
    }

    let cap_hint = if env.cfg.open_loop {
        env.schedule.len().max(256)
    } else {
        16_384
    };
    let mut completed_raw: Vec<(f64, f64, BenchRegime)> = Vec::with_capacity(cap_hint);
    let mut sub_resp_lats: Vec<f64> = Vec::with_capacity(2048);
    let mut sub_gpu_lats: Vec<f64> = Vec::with_capacity(2048);
    let mut bg_completed: usize = 0;

    let init_snap = env.mon.snapshot()?;
    let power_limit_w = init_snap.power_limit_w;
    let mut prev_energy_mj = init_snap.energy_mj;
    let mut prev_power_w = init_snap.power_w;
    let mut cached_snap = init_snap;

    // Single background NVML sampler shared by energy integration and roofline observations.
    let sampler = PowerSampler::start(
        Arc::clone(env.mon),
        (env.cfg.window_s * 1000.0) as u64 + 100,
        env.cfg.nvml_interval_ms,
    )?;

    let t_start = Instant::now();
    let t_end = t_start + Duration::from_secs_f64(env.cfg.window_s);
    let mut sub_start = t_start;
    let mut slices = SliceAccumulator::new(n_profiles, start_idx, t_start);
    let mut sub_bg_start: usize = 0;

    let mut in_flight: Option<(f64, f64, BenchRegime, usize)> = None;
    let mut canary_in_flight: Option<u32> = None;
    let mut latest_canary: Option<(u32, f64)> = None;
    let mut last_launched_sub = init_sub;
    let mut arrival_idx: usize = 0;
    let mut due_cursor: usize = 0;

    if env.cfg.open_loop {
        while due_cursor < env.schedule.len() && env.schedule[due_cursor].0 <= 0.0 {
            due_cursor += 1;
        }
    }
    if let Some((first_s, _, first_sub)) = next_launch_candidate(
        env.cfg,
        env.schedule,
        0,
        0.0,
        BenchRegime::PhaseShiftMixed,
    ) {
        if first_s <= 0.0 {
            let q_due = due_cursor.saturating_sub(completed_raw.len());
            let dec = cbf_gate.evaluate(slices.active_idx, q_due.saturating_sub(1), 0.0);
            if dec.next_idx != slices.active_idx {
                let cur_p = canary_pool.profile(slices.active_idx);
                slices.switch_to(
                    dec.next_idx,
                    cur_p.urgent_sms,
                    cur_p.background_sms,
                    Instant::now(),
                );
                roofline.sync_active_index(slices.active_idx);
            }
            let cur_u = canary_pool.urgent_stream(slices.active_idx)?;
            u_start.record(cur_u)?;
            launch_urgent_indexed(env.ctrl, env.workloads, first_sub, cur_u, None)?;
            u_end.record(cur_u)?;
            in_flight = Some((first_s, 0.0, first_sub, slices.active_idx));
            last_launched_sub = first_sub;
            arrival_idx = 1;
        }
    }

    let mut idle_spins: u32 = 0;
    loop {
        let now = Instant::now();
        if now >= t_end {
            break;
        }
        let elapsed_s = now.saturating_duration_since(t_start).as_secs_f64();
        let bg_sub = phase_sub_regime(BenchRegime::PhaseShiftMixed, elapsed_s, env.cfg.window_s);

        if env.cfg.open_loop {
            while due_cursor < env.schedule.len() && env.schedule[due_cursor].0 <= elapsed_s {
                due_cursor += 1;
            }
        }

        let mut progressed = false;

        // Asynchronous BG drain across profile switches: finish old-profile BG events via `ev.query()`.
        for slot in &mut bg_slots {
            if slot.profile_idx.is_some() && slot.ev.query()? {
                bg_completed += 1;
                slot.profile_idx = None;
                progressed = true;
            }
        }
        let bg_draining_other = bg_slots
            .iter()
            .any(|slot| slot.profile_idx.is_some_and(|idx| idx != slices.active_idx));
        if !bg_draining_other {
            let cur_bg_stream = canary_pool.bg_stream(slices.active_idx)?;
            for slot in &mut bg_slots {
                if slot.profile_idx.is_none() {
                    launch_bg_indexed(
                        env.ctrl,
                        env.workloads,
                        bg_sub,
                        cur_bg_stream,
                        slices.active_idx,
                    )?;
                    slot.ev.record(cur_bg_stream)?;
                    slot.profile_idx = Some(slices.active_idx);
                    slices.used_profiles[slices.active_idx] = true;
                    progressed = true;
                }
            }
        }

        if let Some(c_sms) = canary_in_flight {
            if c_end.query()? {
                let c_ms = f64::from(c_start.elapsed_ms(&c_end)?);
                latest_canary = Some((c_sms, c_ms));
                canary_in_flight = None;
                progressed = true;
            }
        }

        if let Some((_sched_s, queue_delay_ms, launched_sub, launched_idx)) = in_flight {
            if u_end.query()? {
                let gpu_ms = f64::from(u_start.elapsed_ms(&u_end)?);
                completed_raw.push((queue_delay_ms, gpu_ms, launched_sub));
                sub_resp_lats.push(queue_delay_ms + gpu_ms);
                sub_gpu_lats.push(gpu_ms);
                cbf_gate.observe_exec(launched_idx, gpu_ms);
                in_flight = None;
                progressed = true;
            }
        }

        if in_flight.is_none() {
            // Slow timescale (~100 ms sub-window): sparse canary elasticity + primal-dual update.
            let sub_dur = now.saturating_duration_since(sub_start).as_secs_f64();
            if sub_dur >= sub_window_s && !sub_resp_lats.is_empty() {
                if let Some((c_sms, c_ms)) = latest_canary.take() {
                    let (_, main_gpu_p95, _) = quantiles_p50_p95_p99(&sub_gpu_lats);
                    let main_sms = canary_pool.profile(slices.active_idx).urgent_sms.max(1) as u32;
                    let _ = roofline.observe_canary_probe(c_ms, c_sms, main_gpu_p95, main_sms);
                }
                if canary_in_flight.is_none() {
                    if let Some(c_stream) = canary_pool.canary_stream(slices.active_idx)? {
                        let c_sms =
                            canary_pool.profile(slices.active_idx).canary_sms.max(1) as u32;
                        c_start.record(c_stream)?;
                        launch_canary_probe(env.ctrl, env.workloads, last_launched_sub, c_stream)?;
                        c_end.record(c_stream)?;
                        canary_in_flight = Some(c_sms);
                        slices.used_profiles[slices.active_idx] = true;
                    }
                }

                if let Some(fresh) = sampler.latest_snapshot() {
                    cached_snap = fresh;
                }
                let sub_energy_j = estimate_sub_window_energy_j(
                    prev_energy_mj,
                    cached_snap.energy_mj,
                    prev_power_w,
                    cached_snap.power_w,
                    sub_dur,
                )?;
                prev_energy_mj = cached_snap.energy_mj;
                prev_power_w = cached_snap.power_w;

                let obs = RooflineObservation {
                    latencies_ms: &sub_resp_lats,
                    urgent_ops_completed: sub_resp_lats.len() as u64,
                    bg_progress: (bg_completed - sub_bg_start) as f64,
                    energy_j: sub_energy_j,
                    duration_s: sub_dur,
                    snapshot: &cached_snap,
                };
                let (next_idx, _dec) = roofline.observe_profiles(&profiles, &obs)?;

                let cbf_barrier_active = slices.active_idx == fallback_idx
                    && cbf_gate
                        .ewma_tau_ms(fallback_idx)
                        .is_some_and(|tau| (env.solo.sla_ms - tau) < 0.30 * env.solo.sla_ms);
                if cbf_barrier_active {
                    roofline.sync_active_index(slices.active_idx);
                } else if next_idx != slices.active_idx {
                    if canary_pool.profile(next_idx).background_sms >= 44
                        || next_idx == fallback_idx
                    {
                        let cur_p = canary_pool.profile(slices.active_idx);
                        slices.switch_to(
                            next_idx,
                            cur_p.urgent_sms,
                            cur_p.background_sms,
                            Instant::now(),
                        );
                        if canary_pool.profile(next_idx).background_sms >= 44 {
                            let _ = cbf_gate.set_return_idx(next_idx);
                        }
                    } else {
                        roofline.sync_active_index(slices.active_idx);
                    }
                }
                sub_start = Instant::now();
                sub_resp_lats.clear();
                sub_gpu_lats.clear();
                sub_bg_start = bg_completed;
            }

            // Fast timescale: monotonic `due_cursor` + O(1) CBF admission check (< 1 us).
            let launch_elapsed = Instant::now().saturating_duration_since(t_start).as_secs_f64();
            if env.cfg.open_loop {
                while due_cursor < env.schedule.len()
                    && env.schedule[due_cursor].0 <= launch_elapsed
                {
                    due_cursor += 1;
                }
            }
            if let Some((sched_s, q_ms, u_sub)) = next_launch_candidate(
                env.cfg,
                env.schedule,
                arrival_idx,
                launch_elapsed,
                BenchRegime::PhaseShiftMixed,
            ) {
                let q_due = if env.cfg.open_loop {
                    due_cursor.saturating_sub(completed_raw.len())
                } else {
                    1
                };
                let cbf_dec =
                    cbf_gate.evaluate(slices.active_idx, q_due.saturating_sub(1), q_ms);
                if cbf_dec.next_idx != slices.active_idx
                    && !matches!(cbf_dec.action, CbfAction::Hold)
                {
                    let cur_p = canary_pool.profile(slices.active_idx);
                    slices.switch_to(
                        cbf_dec.next_idx,
                        cur_p.urgent_sms,
                        cur_p.background_sms,
                        Instant::now(),
                    );
                    roofline.sync_active_index(slices.active_idx);
                }

                let cur_u_stream = canary_pool.urgent_stream(slices.active_idx)?;
                u_start.record(cur_u_stream)?;
                launch_urgent_indexed(env.ctrl, env.workloads, u_sub, cur_u_stream, None)?;
                u_end.record(cur_u_stream)?;
                in_flight = Some((sched_s, q_ms, u_sub, slices.active_idx));
                last_launched_sub = u_sub;
                arrival_idx += 1;
                progressed = true;
            }
        }

        spin_yield_step(progressed, &mut idle_spins);
    }

    let tail_pair = canary_pool.profile(slices.active_idx);
    slices.record_interval(tail_pair.urgent_sms, tail_pair.background_sms, Instant::now());

    // Drain every stream touched during the adaptive window before stopping PowerSampler.
    for (idx, &used) in slices.used_profiles.iter().enumerate() {
        if used {
            env.ctrl
                .stream_synchronize(canary_pool.urgent_stream(idx)?)?;
            env.ctrl.stream_synchronize(canary_pool.bg_stream(idx)?)?;
            if let Some(c_ref) = canary_pool.canary_stream(idx)? {
                env.ctrl.stream_synchronize(c_ref)?;
            }
        }
    }

    let ew = sampler.stop()?;
    let (eff_u_sms, eff_bg_sms) =
        slices.effective_sms(tail_pair.urgent_sms, tail_pair.background_sms);
    let uncompleted = collect_uncompleted_arrivals(
        env.cfg.open_loop,
        env.schedule,
        in_flight.map(|(s, _, sub, _)| (s, sub)),
        arrival_idx,
        completed_raw.len(),
    );

    Ok(finalize_trial(
        TrialFinalizeMeta {
            regime: BenchRegime::PhaseShiftMixed,
            condition: ADAPTIVE_ROOFLINE_LABEL.to_string(),
            round_idx: env.round_idx,
            urgent_sms: eff_u_sms,
            background_sms: eff_bg_sms,
            ring_depth,
            window_s: env.cfg.window_s,
            power_limit_w,
            adaptive_switches: Some(slices.switches),
        },
        completed_raw,
        &uncompleted,
        bg_completed,
        ew,
        env.solo,
        env.workloads,
    ))
}

pub(super) fn probe_default_3way_split(
    ctrl: &SiliconController,
) -> Result<Option<NwaySplitProbeReport>> {
    let info = ctrl.sm_info();
    let slice = info.min_partition_size.max(info.coscheduled_alignment);
    if slice <= 0 || info.total_sms < slice * 3 {
        return Ok(None);
    }
    let requested = vec![slice, slice, info.total_sms - 2 * slice];
    let verdict = evaluate_nway_split_safety(info, &requested, None, false, 8.0, true);
    if !verdict.passed {
        return Ok(None);
    }

    let t0 = Instant::now();
    let mut nsplit = ctrl.create_nway_split(&requested, false, true, None, true)?;
    let actual_sms = nsplit.sm_counts().to_vec();
    let sets = ctrl.probe_nway_sm_ids(&nsplit, 256, 3_000_000)?;
    nsplit.close()?;
    let probe_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let mut pairwise_disjoint = true;
    for i in 0..sets.len() {
        for j in (i + 1)..sets.len() {
            if !sets[i].is_disjoint(&sets[j]) {
                pairwise_disjoint = false;
            }
        }
    }
    let observed_smid_counts: Vec<usize> = sets.iter().map(BTreeSet::len).collect();
    let exact_sm_coverage = observed_smid_counts
        .iter()
        .zip(actual_sms.iter())
        .all(|(&obs, &act)| obs == act as usize);

    Ok(Some(NwaySplitProbeReport {
        requested_sms: requested,
        actual_sms,
        observed_smid_counts,
        pairwise_disjoint,
        exact_sm_coverage,
        probe_ms,
    }))
}
