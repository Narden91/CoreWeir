//! Bet #5 (Phase 3): Controlled RTX 5080 A/B experiments for DRAM congestion pricing
//! (`__nanosleep` + `__ldcg` urgent flag) and L2 `CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW`.
//!
//! Runs on `green_16u_44b` (`[16, 44]` SM split) using the exact `memory_bound_triad` open-loop
//! ABBA protocol (`384 MiB` `float4` streaming triad background + `16 MiB` `kernel_urgent_reduce`
//! urgent kernel, `bg_ring_depth = 2`, `cudaEventElapsedTime` + NVML `PowerSampler`).

use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use clap::Parser;
use serde::Serialize;

use coreweir::error::Result;
use coreweir::nvml::{NvmlMonitor, PowerSampler};
use coreweir::silicon::{
    check_cw, query_device_meta, CudaBuffer, CudaEvent, CudaStream, SiliconController, StreamRef,
};

extern "C" {
    fn cw_launch_stream_triad_throttled(
        stream: u64,
        d_a: u64,
        d_b: u64,
        d_c: u64,
        alpha: f32,
        n_vec4: i32,
        num_blocks: i32,
        d_flag: u64,
        throttle_ns: u32,
        check_stride: i32,
    ) -> i32;

    fn cw_launch_set_flag(stream: u64, d_flag: u64, value: i32) -> i32;

    fn cw_query_max_persisting_l2_bytes(
        device_index: i32,
        out_max_persisting_bytes: *mut i32,
        out_max_window_bytes: *mut i32,
    ) -> i32;

    fn cw_set_persisting_l2_limit(bytes: u64) -> i32;

    fn cw_stream_set_l2_access_policy(
        stream: u64,
        base_ptr: u64,
        num_bytes: u64,
        hit_ratio: f32,
        hit_prop: i32,
        miss_prop: i32,
    ) -> i32;
}

const ACCESS_PROP_NORMAL: i32 = 0;
const ACCESS_PROP_STREAMING: i32 = 1;
const ACCESS_PROP_PERSISTING: i32 = 2;

const TRIAD_N: usize = 32 * 1024 * 1024; // 32M f32 x 3 = 384 MiB >> 48 MiB L2
const TRIAD_N_VEC4: i32 = (TRIAD_N / 4) as i32;
const TRIAD_BLOCKS: i32 = 480;
const TRIAD_ALPHA: f32 = 1.5;

const U_MEM_N: i32 = 4 * 1024 * 1024; // 16 MiB
const U_MEM_BLOCKS: i32 = 128;
const U_MEM_FMA_STEPS: i32 = 2;

const BG_RING_DEPTH: usize = 2;
const CHECK_STRIDE: i32 = 16;

#[derive(Debug, Parser)]
#[command(
    name = "exp_dram_l2",
    about = "Bet #5 Phase 3 RTX 5080 A/B experiments: cooperative DRAM throttling & L2 access-policy window"
)]
struct Args {
    /// CUDA device ordinal (default: 0).
    #[arg(long, default_value_t = 0)]
    device: i32,

    /// Number of ABBA rounds per experiment (default: 4).
    #[arg(long, default_value_t = 4)]
    rounds: usize,

    /// Fixed timed window duration in seconds per trial (default: 1.6).
    #[arg(long, default_value_t = 1.6)]
    window_s: f64,

    /// Pre-experiment GPU warmup duration in seconds (default: 1.5).
    #[arg(long, default_value_t = 1.5)]
    warmup_s: f64,

    /// JSON report output path.
    #[arg(long, default_value = "outputs/exp_dram_l2.json")]
    json: PathBuf,
}

#[derive(Debug, Clone, Copy)]
enum ArmKind {
    StandardTriad,
    ThrottledTriad { throttle_ns: u32, check_stride: i32 },
}

#[derive(Debug, Serialize)]
struct SoloMetrics {
    solo_p50_ms: f64,
    solo_p95_ms: f64,
    solo_p99_ms: f64,
    sla_ms: f64,
    target_period_ms: f64,
    mean_sm_clock_mhz: f64,
    offered_ops_per_window: usize,
}

#[derive(Debug, Clone, Serialize)]
struct TrialMetrics {
    experiment: String,
    arm: String,
    round_idx: usize,
    urgent_sms: i32,
    background_sms: i32,
    offered_samples: usize,
    completed_samples: usize,
    completion_rate: f64,
    urgent_p50_ms: f64,
    urgent_p95_ms: f64,
    urgent_p99_ms: f64,
    urgent_gpu_p50_ms: f64,
    urgent_gpu_p99_ms: f64,
    sla_hits: usize,
    sla_compliance_rate: f64,
    bg_completed_ops: usize,
    bg_throughput_gb_s: f64,
    duration_s: f64,
    energy_j: f64,
    energy_source: String,
    mean_power_w: f64,
    mean_sm_clock_mhz: f64,
    mean_mem_util_pct: f64,
    eta_cw: f64,
}

#[derive(Debug, Serialize)]
struct ArmSummary {
    arm: String,
    n_rounds: usize,
    total_offered: usize,
    total_completed: usize,
    completion_rate: f64,
    urgent_p50_ms: f64,
    urgent_p95_ms: f64,
    urgent_p99_ms: f64,
    urgent_gpu_p50_ms: f64,
    urgent_gpu_p99_ms: f64,
    sla_compliance_rate: f64,
    bg_throughput_gb_s: f64,
    bg_retention_pct: f64,
    energy_j_total: f64,
    mean_power_w: f64,
    mean_sm_clock_mhz: f64,
    mean_mem_util_pct: f64,
    eta_cw: f64,
}

#[derive(Debug, Serialize)]
struct PairedStats {
    n_rounds: usize,
    mean: f64,
    median: f64,
    se: f64,
    ci95_low: f64,
    ci95_high: f64,
}

#[derive(Debug, Serialize)]
struct PairedVsArmA {
    arm: String,
    p50_delta_ms: PairedStats,
    p99_delta_ms: PairedStats,
    bg_throughput_delta_gb_s: PairedStats,
    bg_retention_delta_pct: PairedStats,
    sla_compliance_delta: PairedStats,
    energy_delta_j: PairedStats,
}

#[derive(Debug, Serialize)]
struct ExperimentAReport {
    split_label: String,
    urgent_sms: i32,
    background_sms: i32,
    check_stride: i32,
    throttle_ns_levels: Vec<u32>,
    summaries: BTreeMap<String, ArmSummary>,
    paired_vs_arm_a: BTreeMap<String, PairedVsArmA>,
    trials: Vec<TrialMetrics>,
}

#[derive(Debug, Serialize)]
struct ExperimentBReport {
    split_label: String,
    urgent_sms: i32,
    background_sms: i32,
    max_persisting_l2_bytes: i32,
    max_access_policy_window_size: i32,
    reserved_persisting_l2_bytes: u64,
    urgent_window_bytes: u64,
    bg_window_bytes: u64,
    persisting_l2_supported: bool,
    summaries: BTreeMap<String, ArmSummary>,
    paired_vs_arm_a: BTreeMap<String, PairedVsArmA>,
    trials: Vec<TrialMetrics>,
}

#[derive(Debug, Serialize)]
struct ExpDramL2Report {
    is_simulated: bool,
    device_name: String,
    compute_capability: String,
    total_sms: i32,
    l2_cache_mb: f64,
    rounds: usize,
    window_s: f64,
    solo: SoloMetrics,
    experiment_a: ExperimentAReport,
    experiment_b: ExperimentBReport,
}

/// Ensures stream L2 access policy windows and context persisting L2 limit are always reset on drop.
struct L2PolicyGuard {
    urgent_stream_raw: u64,
    bg_stream_raw: u64,
}

impl Drop for L2PolicyGuard {
    fn drop(&mut self) {
        // SAFETY: Streams remain valid for the guard's lifetime; resetting num_bytes=0 restores defaults.
        unsafe {
            let _ = cw_stream_set_l2_access_policy(
                self.urgent_stream_raw,
                0,
                0,
                0.0,
                ACCESS_PROP_NORMAL,
                ACCESS_PROP_NORMAL,
            );
            let _ = cw_stream_set_l2_access_policy(
                self.bg_stream_raw,
                0,
                0,
                0.0,
                ACCESS_PROP_NORMAL,
                ACCESS_PROP_NORMAL,
            );
            let _ = cw_set_persisting_l2_limit(0);
        }
    }
}

fn student_t_975(df: usize) -> f64 {
    const TABLE: [f64; 10] = [
        12.706_205, 4.302_653, 3.182_446, 2.776_445, 2.570_582, 2.446_912, 2.364_624, 2.306_004,
        2.262_157, 2.228_139,
    ];
    if df == 0 {
        0.0
    } else if df <= TABLE.len() {
        TABLE[df - 1]
    } else {
        1.96
    }
}

fn percentile_sorted(sorted: &[f64], q_pct: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let pos = (q_pct / 100.0) * ((sorted.len() - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    if lo == hi {
        sorted[lo]
    } else {
        sorted[lo] + (pos - (lo as f64)) * (sorted[hi] - sorted[lo])
    }
}

fn quantiles(vals: &[f64]) -> (f64, f64, f64) {
    if vals.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    let mut buf = vals.to_vec();
    buf.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
    (
        percentile_sorted(&buf, 50.0),
        percentile_sorted(&buf, 95.0),
        percentile_sorted(&buf, 99.0),
    )
}

fn median(vals: &[f64]) -> f64 {
    quantiles(vals).0
}

fn paired_stats(vals: &[f64]) -> PairedStats {
    let n = vals.len();
    if n == 0 {
        return PairedStats {
            n_rounds: 0,
            mean: 0.0,
            median: 0.0,
            se: 0.0,
            ci95_low: 0.0,
            ci95_high: 0.0,
        };
    }
    let mean = vals.iter().sum::<f64>() / (n as f64);
    let se = if n > 1 {
        let var = vals
            .iter()
            .map(|v| (v - mean) * (v - mean))
            .sum::<f64>()
            / ((n - 1) as f64);
        (var / (n as f64)).sqrt()
    } else {
        0.0
    };
    let hw = if n > 1 {
        student_t_975(n - 1) * se
    } else {
        0.0
    };
    PairedStats {
        n_rounds: n,
        mean,
        median: median(vals),
        se,
        ci95_low: mean - hw,
        ci95_high: mean + hw,
    }
}

struct Workloads {
    triad_all: CudaBuffer,
    triad_b_ptr: u64,
    triad_c_ptr: u64,
    u_mem_in: CudaBuffer,
    u_mem_out: CudaBuffer,
    d_flag: CudaBuffer,
    fma_out: CudaBuffer,
}

impl Workloads {
    fn allocate(seed: u64) -> Result<Self> {
        let init_stream = CudaStream::new()?;
        let s = init_stream.stream_ref();

        // Single contiguous 384 MiB allocation sliced into 3 x 128 MiB aligned buffers so
        // Exp B's access policy window can cover up to MAX_ACCESS_POLICY_WINDOW_SIZE across Triad.
        let mut triad_all = CudaBuffer::alloc_f32(3 * TRIAD_N)?;
        let stride_bytes = (TRIAD_N as u64) * 4;
        let triad_a_ptr = triad_all.ptr();
        let triad_b_ptr = triad_a_ptr + stride_bytes;
        let triad_c_ptr = triad_a_ptr + 2 * stride_bytes;

        // Initialize triad_a and triad_b via fill_f32 on the whole buffer (deterministic PRNG).
        triad_all.fill_f32(s, (2 * TRIAD_N) as i32, seed ^ 0x202)?;

        let mut u_mem_in = CudaBuffer::alloc_f32(U_MEM_N as usize)?;
        u_mem_in.fill_f32(s, U_MEM_N, seed ^ 0x404)?;
        let u_mem_out = CudaBuffer::alloc_f32(U_MEM_BLOCKS as usize)?;

        let mut d_flag = CudaBuffer::alloc_i32(1)?;
        d_flag.memset_i32(0, 1)?;

        let fma_out = CudaBuffer::alloc_f32(240 * 256)?;
        init_stream.synchronize()?;

        Ok(Self {
            triad_all,
            triad_b_ptr,
            triad_c_ptr,
            u_mem_in,
            u_mem_out,
            d_flag,
            fma_out,
        })
    }

    fn launch_bg(
        &mut self,
        stream: StreamRef<'_>,
        arm: ArmKind,
    ) -> Result<()> {
        let a_ptr = self.triad_all.ptr();
        let b_ptr = self.triad_b_ptr;
        let c_ptr = self.triad_c_ptr;
        match arm {
            ArmKind::StandardTriad => {
                // SAFETY: `a_ptr`, `b_ptr`, `c_ptr` are 128 MiB slices inside `triad_all`
                // aligned to 128 MiB (>= 16 B) and `stream` borrows a live stream.
                check_cw(unsafe {
                    coreweir_launch_stream_triad_raw(
                        stream.raw(),
                        a_ptr,
                        b_ptr,
                        c_ptr,
                        TRIAD_ALPHA,
                        TRIAD_N_VEC4,
                        TRIAD_BLOCKS,
                    )
                })
            }
            ArmKind::ThrottledTriad {
                throttle_ns,
                check_stride,
            } => {
                // SAFETY: `d_flag` is a valid 4-byte-aligned `i32` device pointer; pointers are valid.
                check_cw(unsafe {
                    cw_launch_stream_triad_throttled(
                        stream.raw(),
                        a_ptr,
                        b_ptr,
                        c_ptr,
                        TRIAD_ALPHA,
                        TRIAD_N_VEC4,
                        TRIAD_BLOCKS,
                        self.d_flag.ptr(),
                        throttle_ns,
                        check_stride,
                    )
                })
            }
        }
    }
}

extern "C" {
    #[link_name = "cw_launch_stream_triad"]
    fn coreweir_launch_stream_triad_raw(
        stream: u64,
        d_a: u64,
        d_b: u64,
        d_c: u64,
        alpha: f32,
        n_vec4: i32,
        num_blocks: i32,
    ) -> i32;
}

fn warmup_gpu(ctrl: &SiliconController, w: &mut Workloads, seconds: f64) -> Result<()> {
    if seconds <= 0.0 {
        return Ok(());
    }
    let stream = CudaStream::new()?;
    let sref = stream.stream_ref();
    let t_end = Instant::now() + Duration::from_secs_f64(seconds);
    while Instant::now() < t_end {
        ctrl.launch_fma_compute(sref, &mut w.fma_out, 240 * 256, 4_000, 240)?;
        stream.synchronize()?;
    }
    ctrl.device_synchronize()
}

fn measure_solo_triad(
    ctrl: &SiliconController,
    w: &mut Workloads,
    mon: &NvmlMonitor,
    window_s: f64,
) -> Result<(SoloMetrics, Vec<f64>)> {
    let stream = CudaStream::new()?;
    let sref = stream.stream_ref();

    let ramp_end = Instant::now() + Duration::from_millis(120);
    while Instant::now() < ramp_end {
        ctrl.launch_fma_compute(sref, &mut w.fma_out, 240 * 256, 4_000, 240)?;
    }
    for _ in 0..32 {
        ctrl.launch_urgent_reduce(
            sref,
            &w.u_mem_in,
            &mut w.u_mem_out,
            U_MEM_N,
            U_MEM_FMA_STEPS,
            U_MEM_BLOCKS,
        )?;
    }
    stream.synchronize()?;

    let bursts = 4usize;
    let ops_per_burst = 32usize;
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
            ctrl.launch_urgent_reduce(
                sref,
                &w.u_mem_in,
                &mut w.u_mem_out,
                U_MEM_N,
                U_MEM_FMA_STEPS,
                U_MEM_BLOCKS,
            )?;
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

    let (p50, p95, p99) = quantiles(&lats);
    let sla_ms = (2.5 * p50).max(1.5 * p95);
    let target_period_ms = (40.0 * p50).max(20.0 * p95).max(2.5);
    let mean_sm_clock_mhz = if clocks.is_empty() {
        0.0
    } else {
        clocks.iter().sum::<f64>() / (clocks.len() as f64)
    };

    let period_s = (target_period_ms / 1000.0).max(1e-5);
    let mut schedule = Vec::new();
    let mut k = 0usize;
    loop {
        let t_s = (k as f64) * period_s;
        if t_s + 1e-12 >= window_s {
            break;
        }
        schedule.push(t_s);
        k += 1;
    }

    let solo = SoloMetrics {
        solo_p50_ms: p50,
        solo_p95_ms: p95,
        solo_p99_ms: p99,
        sla_ms,
        target_period_ms,
        mean_sm_clock_mhz,
        offered_ops_per_window: schedule.len(),
    };
    Ok((solo, schedule))
}

#[allow(clippy::too_many_arguments)]
fn run_triad_trial(
    ctrl: &SiliconController,
    w: &mut Workloads,
    urgent_stream: StreamRef<'_>,
    bg_stream: StreamRef<'_>,
    urgent_sms: i32,
    background_sms: i32,
    mon: &Arc<NvmlMonitor>,
    experiment: &str,
    arm_name: &str,
    arm_kind: ArmKind,
    round_idx: usize,
    window_s: f64,
    schedule: &[f64],
    sla_ms: f64,
) -> Result<(TrialMetrics, Vec<(f64, bool, bool)>, Vec<f64>)> {
    w.d_flag.memset_i32(0, 1)?;
    let set_flag = matches!(arm_kind, ArmKind::ThrottledTriad { .. });

    for _ in 0..8 {
        w.launch_bg(bg_stream, arm_kind)?;
        ctrl.launch_urgent_reduce(
            urgent_stream,
            &w.u_mem_in,
            &mut w.u_mem_out,
            U_MEM_N,
            U_MEM_FMA_STEPS,
            U_MEM_BLOCKS,
        )?;
    }
    ctrl.stream_synchronize(urgent_stream)?;
    ctrl.stream_synchronize(bg_stream)?;

    let mut bg_events = Vec::with_capacity(BG_RING_DEPTH);
    for _ in 0..BG_RING_DEPTH {
        bg_events.push(CudaEvent::new(false)?);
    }
    let u_start = CudaEvent::new(true)?;
    let u_end = CudaEvent::new(true)?;

    for ev in &bg_events {
        w.launch_bg(bg_stream, arm_kind)?;
        ev.record(bg_stream)?;
    }

    let mut completed_raw: Vec<(f64, f64)> = Vec::with_capacity(schedule.len().max(128));
    let mut bg_completed: usize = 0;

    let sampler = PowerSampler::start(
        Arc::clone(mon),
        (window_s * 1000.0) as u64 + 100,
        10,
    )?;

    let t_start = Instant::now();
    let t_end = t_start + Duration::from_secs_f64(window_s);

    let mut in_flight: Option<(f64, f64)> = None;
    let mut arrival_idx: usize = 0;

    if let Some(&first_s) = schedule.first() {
        if first_s <= 0.0 {
            u_start.record(urgent_stream)?;
            if set_flag {
                // SAFETY: `urgent_stream` is live and `d_flag` is 4-byte aligned.
                check_cw(unsafe { cw_launch_set_flag(urgent_stream.raw(), w.d_flag.ptr(), 1) })?;
            }
            ctrl.launch_urgent_reduce(
                urgent_stream,
                &w.u_mem_in,
                &mut w.u_mem_out,
                U_MEM_N,
                U_MEM_FMA_STEPS,
                U_MEM_BLOCKS,
            )?;
            if set_flag {
                // SAFETY: `urgent_stream` is live and `d_flag` is 4-byte aligned.
                check_cw(unsafe { cw_launch_set_flag(urgent_stream.raw(), w.d_flag.ptr(), 0) })?;
            }
            u_end.record(urgent_stream)?;
            in_flight = Some((first_s, 0.0));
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
        let mut progressed = false;

        for ev in &bg_events {
            if ev.query()? {
                bg_completed += 1;
                w.launch_bg(bg_stream, arm_kind)?;
                ev.record(bg_stream)?;
                progressed = true;
            }
        }

        if let Some((_sched_s, q_ms)) = in_flight {
            if u_end.query()? {
                let gpu_ms = f64::from(u_start.elapsed_ms(&u_end)?);
                completed_raw.push((q_ms, gpu_ms));
                in_flight = None;
                progressed = true;
            }
        }

        if in_flight.is_none() {
            if let Some(&sched_s) = schedule.get(arrival_idx) {
                if elapsed_s >= sched_s {
                    let q_ms = (elapsed_s - sched_s) * 1000.0;
                    u_start.record(urgent_stream)?;
                    if set_flag {
                        // SAFETY: `urgent_stream` is live and `d_flag` is 4-byte aligned.
                        check_cw(unsafe {
                            cw_launch_set_flag(urgent_stream.raw(), w.d_flag.ptr(), 1)
                        })?;
                    }
                    ctrl.launch_urgent_reduce(
                        urgent_stream,
                        &w.u_mem_in,
                        &mut w.u_mem_out,
                        U_MEM_N,
                        U_MEM_FMA_STEPS,
                        U_MEM_BLOCKS,
                    )?;
                    if set_flag {
                        // SAFETY: `urgent_stream` is live and `d_flag` is 4-byte aligned.
                        check_cw(unsafe {
                            cw_launch_set_flag(urgent_stream.raw(), w.d_flag.ptr(), 0)
                        })?;
                    }
                    u_end.record(urgent_stream)?;
                    in_flight = Some((sched_s, q_ms));
                    arrival_idx += 1;
                    progressed = true;
                }
            }
        }

        if progressed {
            idle_spins = 0;
        } else {
            std::hint::spin_loop();
            idle_spins = idle_spins.wrapping_add(1);
            if idle_spins.is_multiple_of(64) {
                std::thread::yield_now();
            }
        }
    }

    let ew = sampler.stop()?;
    ctrl.stream_synchronize(urgent_stream)?;
    ctrl.stream_synchronize(bg_stream)?;
    w.d_flag.memset_i32(0, 1)?;

    let window_ms = window_s * 1000.0;
    let total_offered = schedule.len();
    let completed_count = completed_raw.len();

    let mut resp_lats = Vec::with_capacity(total_offered);
    let mut gpu_lats = Vec::with_capacity(completed_count);
    let mut sample_flags = Vec::with_capacity(total_offered);
    let mut sla_hits = 0usize;

    for (q_ms, gpu_ms) in completed_raw {
        let resp = q_ms + gpu_ms;
        let met = resp <= sla_ms;
        if met {
            sla_hits += 1;
        }
        resp_lats.push(resp);
        gpu_lats.push(gpu_ms);
        sample_flags.push((resp, met, true));
    }

    if let Some((sched_s, _)) = in_flight {
        let lb_ms = (window_ms - sched_s * 1000.0).max(0.0);
        resp_lats.push(lb_ms);
        sample_flags.push((lb_ms, false, false));
    }
    for &sched_s in &schedule[arrival_idx..] {
        let lb_ms = (window_ms - sched_s * 1000.0).max(0.0);
        resp_lats.push(lb_ms);
        sample_flags.push((lb_ms, false, false));
    }

    let (p50, p95, p99) = quantiles(&resp_lats);
    let (gpu_p50, _, gpu_p99) = quantiles(&gpu_lats);
    let dur = ew.duration_s.max(1e-6);
    let energy_j = ew.energy_j.max(1e-6);
    let bg_gb_per_op = ((TRIAD_N as f64) * 12.0) / 1e9;
    let bg_throughput_gb_s = ((bg_completed as f64) * bg_gb_per_op) / dur;

    let trial = TrialMetrics {
        experiment: experiment.to_string(),
        arm: arm_name.to_string(),
        round_idx,
        urgent_sms,
        background_sms,
        offered_samples: total_offered,
        completed_samples: completed_count,
        completion_rate: if total_offered == 0 {
            0.0
        } else {
            (completed_count as f64) / (total_offered as f64)
        },
        urgent_p50_ms: p50,
        urgent_p95_ms: p95,
        urgent_p99_ms: p99,
        urgent_gpu_p50_ms: gpu_p50,
        urgent_gpu_p99_ms: gpu_p99,
        sla_hits,
        sla_compliance_rate: if total_offered == 0 {
            0.0
        } else {
            (sla_hits as f64) / (total_offered as f64)
        },
        bg_completed_ops: bg_completed,
        bg_throughput_gb_s,
        duration_s: ew.duration_s,
        energy_j: ew.energy_j,
        energy_source: ew.energy_source,
        mean_power_w: ew.mean_power_w,
        mean_sm_clock_mhz: ew.mean_sm_clock_mhz,
        mean_mem_util_pct: ew.mean_mem_util_pct,
        eta_cw: (sla_hits as f64) / energy_j,
    };
    Ok((trial, sample_flags, gpu_lats))
}

type TrialWithSamples = (TrialMetrics, Vec<(f64, bool, bool)>, Vec<f64>);

fn summarize_experiment(
    arm_a_name: &str,
    records: &[TrialWithSamples],
) -> (BTreeMap<String, ArmSummary>, BTreeMap<String, PairedVsArmA>) {
    let mut by_arm: BTreeMap<String, Vec<&TrialWithSamples>> = BTreeMap::new();
    for rec in records {
        by_arm.entry(rec.0.arm.clone()).or_default().push(rec);
    }

    let arm_a_bg_median = by_arm.get(arm_a_name).map(|rows| {
        let vals: Vec<f64> = rows.iter().map(|r| r.0.bg_throughput_gb_s).collect();
        median(&vals)
    });

    let mut summaries = BTreeMap::new();
    for (arm, rows) in &by_arm {
        let mut pooled_resp = Vec::new();
        let mut pooled_gpu = Vec::new();
        let mut total_offered = 0usize;
        let mut total_completed = 0usize;
        let mut total_sla_hits = 0usize;
        let mut energy_j_total = 0.0_f64;

        for (t, flags, gpus) in rows {
            total_offered += t.offered_samples;
            total_completed += t.completed_samples;
            total_sla_hits += t.sla_hits;
            energy_j_total += t.energy_j;
            for &(resp, _, _) in flags {
                pooled_resp.push(resp);
            }
            pooled_gpu.extend_from_slice(gpus);
        }

        let (p50, p95, p99) = quantiles(&pooled_resp);
        let (gpu_p50, _, gpu_p99) = quantiles(&pooled_gpu);
        let bg_vals: Vec<f64> = rows.iter().map(|r| r.0.bg_throughput_gb_s).collect();
        let pwr_vals: Vec<f64> = rows.iter().map(|r| r.0.mean_power_w).collect();
        let clk_vals: Vec<f64> = rows.iter().map(|r| r.0.mean_sm_clock_mhz).collect();
        let mem_vals: Vec<f64> = rows.iter().map(|r| r.0.mean_mem_util_pct).collect();

        let bg_med = median(&bg_vals);
        let bg_ret = match arm_a_bg_median {
            Some(base) if base > 0.0 => 100.0 * (bg_med / base),
            _ => 100.0,
        };

        summaries.insert(
            arm.clone(),
            ArmSummary {
                arm: arm.clone(),
                n_rounds: rows.len(),
                total_offered,
                total_completed,
                completion_rate: if total_offered == 0 {
                    0.0
                } else {
                    (total_completed as f64) / (total_offered as f64)
                },
                urgent_p50_ms: p50,
                urgent_p95_ms: p95,
                urgent_p99_ms: p99,
                urgent_gpu_p50_ms: gpu_p50,
                urgent_gpu_p99_ms: gpu_p99,
                sla_compliance_rate: if total_offered == 0 {
                    0.0
                } else {
                    (total_sla_hits as f64) / (total_offered as f64)
                },
                bg_throughput_gb_s: bg_med,
                bg_retention_pct: bg_ret,
                energy_j_total,
                mean_power_w: pwr_vals.iter().sum::<f64>() / (pwr_vals.len().max(1) as f64),
                mean_sm_clock_mhz: clk_vals.iter().sum::<f64>() / (clk_vals.len().max(1) as f64),
                mean_mem_util_pct: mem_vals.iter().sum::<f64>() / (mem_vals.len().max(1) as f64),
                eta_cw: if energy_j_total > 0.0 {
                    (total_sla_hits as f64) / energy_j_total
                } else {
                    0.0
                },
            },
        );
    }

    let mut ref_by_round = BTreeMap::new();
    if let Some(arm_a_rows) = by_arm.get(arm_a_name) {
        for (t, _, _) in arm_a_rows {
            ref_by_round.insert(t.round_idx, t);
        }
    }

    let mut paired = BTreeMap::new();
    for (arm, rows) in &by_arm {
        if arm == arm_a_name {
            continue;
        }
        let mut d_p50 = Vec::new();
        let mut d_p99 = Vec::new();
        let mut d_bg = Vec::new();
        let mut d_bg_ret = Vec::new();
        let mut d_sla = Vec::new();
        let mut d_energy = Vec::new();
        for (t, _, _) in rows {
            if let Some(base) = ref_by_round.get(&t.round_idx) {
                d_p50.push(t.urgent_p50_ms - base.urgent_p50_ms);
                d_p99.push(t.urgent_p99_ms - base.urgent_p99_ms);
                d_bg.push(t.bg_throughput_gb_s - base.bg_throughput_gb_s);
                if base.bg_throughput_gb_s > 0.0 {
                    d_bg_ret.push(
                        100.0 * (t.bg_throughput_gb_s - base.bg_throughput_gb_s)
                            / base.bg_throughput_gb_s,
                    );
                }
                d_sla.push(t.sla_compliance_rate - base.sla_compliance_rate);
                d_energy.push(t.energy_j - base.energy_j);
            }
        }
        paired.insert(
            arm.clone(),
            PairedVsArmA {
                arm: arm.clone(),
                p50_delta_ms: paired_stats(&d_p50),
                p99_delta_ms: paired_stats(&d_p99),
                bg_throughput_delta_gb_s: paired_stats(&d_bg),
                bg_retention_delta_pct: paired_stats(&d_bg_ret),
                sla_compliance_delta: paired_stats(&d_sla),
                energy_delta_j: paired_stats(&d_energy),
            },
        );
    }

    (summaries, paired)
}

fn collect_gpu_lats(
    ctrl: &SiliconController,
    w: &mut Workloads,
    urgent_stream: StreamRef<'_>,
    bg_stream: StreamRef<'_>,
    urgent_sms: i32,
    background_sms: i32,
    mon: &Arc<NvmlMonitor>,
    experiment: &str,
    arm_name: &str,
    arm_kind: ArmKind,
    round_idx: usize,
    window_s: f64,
    schedule: &[f64],
    sla_ms: f64,
) -> Result<TrialWithSamples> {
    run_triad_trial(
        ctrl,
        w,
        urgent_stream,
        bg_stream,
        urgent_sms,
        background_sms,
        mon,
        experiment,
        arm_name,
        arm_kind,
        round_idx,
        window_s,
        schedule,
        sla_ms,
    )
}

fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    let meta = query_device_meta(args.device)?;
    if !meta.supports_green_ctx {
        return Err("CUDA Green Contexts are not supported on this device/driver".into());
    }

    let ctrl = SiliconController::new(args.device)?;
    let mon = NvmlMonitor::new_shared(args.device as u32)?;
    let split = ctrl.create_split(16, false, true, None, true)?;
    let urgent_sms = split.urgent_sms();
    let background_sms = split.background_sms();
    let split_label = format!("green_{urgent_sms}u_{background_sms}b");

    let urgent_stream = split.urgent_stream_ref()?;
    let bg_stream = split.background_stream_ref()?;

    let mut workloads = Workloads::allocate(20_261_207)?;
    warmup_gpu(&ctrl, &mut workloads, args.warmup_s)?;
    let (solo, schedule) = measure_solo_triad(&ctrl, &mut workloads, &mon, args.window_s)?;

    println!(
        "Device: {} (cc={}, total_sms={}, L2={:.1} MiB) | split={} ({}u/{}b)",
        meta.sm_info.device_name,
        meta.sm_info.compute_capability,
        meta.sm_info.total_sms,
        meta.sm_info.l2_cache_mb,
        split_label,
        urgent_sms,
        background_sms
    );
    println!(
        "Solo Triad Urgent: p50={:.4} ms, p95={:.4} ms, p99={:.4} ms, SLA={:.4} ms, period={:.3} ms ({} arrivals / {:.1}s)",
        solo.solo_p50_ms,
        solo.solo_p95_ms,
        solo.solo_p99_ms,
        solo.sla_ms,
        solo.target_period_ms,
        solo.offered_ops_per_window,
        args.window_s
    );

    // -------------------------------------------------------------------------
    // Experiment A: Cooperative __nanosleep DRAM throttling + L2 urgent flag
    // -------------------------------------------------------------------------
    let throttle_levels = [500u32, 1000u32, 2000u32];
    let exp_a_arms: Vec<(&str, ArmKind)> = vec![
        ("arm_a_standard_triad", ArmKind::StandardTriad),
        (
            "arm_b_throttle_500ns",
            ArmKind::ThrottledTriad {
                throttle_ns: 500,
                check_stride: CHECK_STRIDE,
            },
        ),
        (
            "arm_b_throttle_1000ns",
            ArmKind::ThrottledTriad {
                throttle_ns: 1000,
                check_stride: CHECK_STRIDE,
            },
        ),
        (
            "arm_b_throttle_2000ns",
            ArmKind::ThrottledTriad {
                throttle_ns: 2000,
                check_stride: CHECK_STRIDE,
            },
        ),
    ];

    let mut exp_a_records = Vec::with_capacity(args.rounds * exp_a_arms.len());
    for round_idx in 0..args.rounds {
        let mut order: Vec<usize> = (0..exp_a_arms.len()).collect();
        if round_idx % 2 == 1 {
            order.reverse();
        }
        for idx in order {
            let (arm_name, arm_kind) = exp_a_arms[idx];
            let rec = collect_gpu_lats(
                &ctrl,
                &mut workloads,
                urgent_stream,
                bg_stream,
                urgent_sms,
                background_sms,
                &mon,
                "exp_a_dram_throttle",
                arm_name,
                arm_kind,
                round_idx,
                args.window_s,
                &schedule,
                solo.sla_ms,
            )?;
            exp_a_records.push(rec);
        }
    }

    let (exp_a_summaries, exp_a_paired) =
        summarize_experiment("arm_a_standard_triad", &exp_a_records);
    let exp_a_trials: Vec<TrialMetrics> = exp_a_records.into_iter().map(|r| r.0).collect();

    println!("\n=== Experiment A: Cooperative __nanosleep + __ldcg Flag ({split_label}, {rounds} ABBA rounds, {ws:.1}s) ===", rounds = args.rounds, ws = args.window_s);
    println!(
        "{:<24} {:>8} {:>8} {:>8} {:>9} {:>8} {:>8} {:>7}",
        "arm", "p50_ms", "p99_ms", "sla_%", "bg_GB/s", "bg_ret%", "energy_J", "eta_cw"
    );
    for (name, _) in &exp_a_arms {
        if let Some(s) = exp_a_summaries.get(*name) {
            println!(
                "{:<24} {:>8.4} {:>8.4} {:>7.2}% {:>9.2} {:>7.2}% {:>8.2} {:>7.3}",
                s.arm,
                s.urgent_p50_ms,
                s.urgent_p99_ms,
                s.sla_compliance_rate * 100.0,
                s.bg_throughput_gb_s,
                s.bg_retention_pct,
                s.energy_j_total,
                s.eta_cw
            );
        }
    }

    // -------------------------------------------------------------------------
    // Experiment B: CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW
    // -------------------------------------------------------------------------
    let mut max_persisting_l2_bytes = 0i32;
    let mut max_access_policy_window_size = 0i32;
    // SAFETY: Output pointers are valid stack integers.
    check_cw(unsafe {
        cw_query_max_persisting_l2_bytes(
            args.device,
            &mut max_persisting_l2_bytes,
            &mut max_access_policy_window_size,
        )
    })?;

    let target_l2_bytes = (max_persisting_l2_bytes.max(0) as u64).min(16 * 1024 * 1024);
    let max_win_u64 = max_access_policy_window_size.max(0) as u64;
    let urgent_window_bytes = workloads.u_mem_in.bytes().min(max_win_u64);
    let bg_window_bytes = workloads.triad_all.bytes().min(max_win_u64);

    let l2_guard = L2PolicyGuard {
        urgent_stream_raw: urgent_stream.raw(),
        bg_stream_raw: bg_stream.raw(),
    };

    let persisting_l2_supported = target_l2_bytes > 0 && max_win_u64 > 0;
    if persisting_l2_supported {
        // SAFETY: Active primary context is bound; `target_l2_bytes <= max_persisting_l2_bytes`.
        check_cw(unsafe { cw_set_persisting_l2_limit(target_l2_bytes) })?;
    }

    let exp_b_arms = ["arm_a_normal_l2", "arm_b_persisting_u_streaming_bg"];
    let mut exp_b_records = Vec::with_capacity(args.rounds * exp_b_arms.len());

    for round_idx in 0..args.rounds {
        let order: [usize; 2] = if round_idx % 2 == 0 { [0, 1] } else { [1, 0] };
        for idx in order {
            let arm_name = exp_b_arms[idx];
            if idx == 0 || !persisting_l2_supported {
                // SAFETY: `urgent_stream` and `bg_stream` are live; num_bytes=0 resets to NORMAL.
                check_cw(unsafe {
                    cw_stream_set_l2_access_policy(
                        urgent_stream.raw(),
                        0,
                        0,
                        0.0,
                        ACCESS_PROP_NORMAL,
                        ACCESS_PROP_NORMAL,
                    )
                })?;
                check_cw(unsafe {
                    cw_stream_set_l2_access_policy(
                        bg_stream.raw(),
                        0,
                        0,
                        0.0,
                        ACCESS_PROP_NORMAL,
                        ACCESS_PROP_NORMAL,
                    )
                })?;
            } else {
                // SAFETY: `u_mem_in` (16 MiB) and `triad_all` (up to max_win_u64) are live device allocations.
                check_cw(unsafe {
                    cw_stream_set_l2_access_policy(
                        urgent_stream.raw(),
                        workloads.u_mem_in.ptr(),
                        urgent_window_bytes,
                        1.0,
                        ACCESS_PROP_PERSISTING,
                        ACCESS_PROP_NORMAL,
                    )
                })?;
                check_cw(unsafe {
                    cw_stream_set_l2_access_policy(
                        bg_stream.raw(),
                        workloads.triad_all.ptr(),
                        bg_window_bytes,
                        1.0,
                        ACCESS_PROP_STREAMING,
                        ACCESS_PROP_NORMAL,
                    )
                })?;
            }

            let rec = collect_gpu_lats(
                &ctrl,
                &mut workloads,
                urgent_stream,
                bg_stream,
                urgent_sms,
                background_sms,
                &mon,
                "exp_b_l2_policy_window",
                arm_name,
                ArmKind::StandardTriad,
                round_idx,
                args.window_s,
                &schedule,
                solo.sla_ms,
            )?;
            exp_b_records.push(rec);
        }
    }

    drop(l2_guard);

    let (exp_b_summaries, exp_b_paired) = summarize_experiment("arm_a_normal_l2", &exp_b_records);
    let exp_b_trials: Vec<TrialMetrics> = exp_b_records.into_iter().map(|r| r.0).collect();

    println!(
        "\n=== Experiment B: CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW ({split_label}, max_persisting={:.2} MiB, max_window={:.2} MiB, reserved={:.2} MiB) ===",
        f64::from(max_persisting_l2_bytes) / (1024.0 * 1024.0),
        f64::from(max_access_policy_window_size) / (1024.0 * 1024.0),
        (target_l2_bytes as f64) / (1024.0 * 1024.0)
    );
    println!(
        "{:<32} {:>8} {:>8} {:>8} {:>9} {:>8} {:>8} {:>7}",
        "arm", "p50_ms", "p99_ms", "sla_%", "bg_GB/s", "bg_ret%", "energy_J", "eta_cw"
    );
    for name in &exp_b_arms {
        if let Some(s) = exp_b_summaries.get(*name) {
            println!(
                "{:<32} {:>8.4} {:>8.4} {:>7.2}% {:>9.2} {:>7.2}% {:>8.2} {:>7.3}",
                s.arm,
                s.urgent_p50_ms,
                s.urgent_p99_ms,
                s.sla_compliance_rate * 100.0,
                s.bg_throughput_gb_s,
                s.bg_retention_pct,
                s.energy_j_total,
                s.eta_cw
            );
        }
    }

    let report = ExpDramL2Report {
        is_simulated: false,
        device_name: meta.sm_info.device_name,
        compute_capability: meta.sm_info.compute_capability,
        total_sms: meta.sm_info.total_sms,
        l2_cache_mb: meta.sm_info.l2_cache_mb,
        rounds: args.rounds,
        window_s: args.window_s,
        solo,
        experiment_a: ExperimentAReport {
            split_label: split_label.clone(),
            urgent_sms,
            background_sms,
            check_stride: CHECK_STRIDE,
            throttle_ns_levels: throttle_levels.to_vec(),
            summaries: exp_a_summaries,
            paired_vs_arm_a: exp_a_paired,
            trials: exp_a_trials,
        },
        experiment_b: ExperimentBReport {
            split_label,
            urgent_sms,
            background_sms,
            max_persisting_l2_bytes,
            max_access_policy_window_size,
            reserved_persisting_l2_bytes: target_l2_bytes,
            urgent_window_bytes,
            bg_window_bytes,
            persisting_l2_supported,
            summaries: exp_b_summaries,
            paired_vs_arm_a: exp_b_paired,
            trials: exp_b_trials,
        },
    };

    if let Some(parent) = args.json.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    fs::write(&args.json, serde_json::to_string_pretty(&report)?)?;
    println!("\nSaved JSON report to: {}", args.json.display());

    Ok(())
}
