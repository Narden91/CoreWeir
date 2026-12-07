use std::collections::BTreeSet;
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::_internal::stats::{median, quantiles_p50_p95_p99};
use crate::bench::{build_fixed_period_schedule, derive_target_period_ms, BenchRegime};
use crate::cuda_driver::{
    CudaDriver, DriverBuffer, DriverContext, DriverCublasGemm, DriverStreamRef, DynamicCublas,
};
use crate::error::{CoreWeirError, Result};
use crate::nvml::{EnergyWindow, NvmlMonitor, PowerSampler};

use super::{
    sanitize_cublas_source, XrayConditionMetrics, XrayConfig, XrayDeviceSummary, XrayRegimeResult,
    XrayReport, XraySmidProbe,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum XrayRegime {
    ComputeBoundFma,
    MemoryBoundTriad,
    Fp16Gemm,
}

impl XrayRegime {
    fn as_str(self) -> &'static str {
        self.into_bench_regime().as_str()
    }

    fn into_bench_regime(self) -> BenchRegime {
        match self {
            Self::ComputeBoundFma => BenchRegime::ComputeBoundFma,
            Self::MemoryBoundTriad => BenchRegime::MemoryBoundTriad,
            Self::Fp16Gemm => BenchRegime::Fp16Gemm,
        }
    }

    fn uses_sm_clock_normalized_sla(self) -> bool {
        !matches!(self, Self::MemoryBoundTriad)
    }
}

struct XrayGemmWorkloads {
    bg_a: DriverBuffer,
    bg_b: DriverBuffer,
    bg_c: DriverBuffer,
    u_a: DriverBuffer,
    u_b: DriverBuffer,
    u_c: DriverBuffer,
    solo_gemm: DriverCublasGemm,
    unpart_u_gemm: DriverCublasGemm,
    unpart_b_gemm: DriverCublasGemm,
    sliced_u_gemm: DriverCublasGemm,
    sliced_b_gemm: DriverCublasGemm,
}

impl XrayGemmWorkloads {
    fn allocate(
        ctx: &DriverContext,
        init_stream: DriverStreamRef<'_>,
        seed: u64,
        cb: &Arc<DynamicCublas>,
    ) -> Result<Self> {
        let mut bg_a = ctx.alloc_f16(4096 * 4096)?;
        let mut bg_b = ctx.alloc_f16(4096 * 4096)?;
        let bg_c = ctx.alloc_f16(4096 * 4096)?;
        let mut u_a = ctx.alloc_f16(256 * 4096)?;
        let mut u_b = ctx.alloc_f16(4096 * 4096)?;
        let u_c = ctx.alloc_f16(256 * 4096)?;
        ctx.launch_fill_f16(init_stream, &mut bg_a, 4096 * 4096, seed ^ 0x505, 0.025)?;
        ctx.launch_fill_f16(init_stream, &mut bg_b, 4096 * 4096, seed ^ 0x606, 0.025)?;
        ctx.launch_fill_f16(init_stream, &mut u_a, 256 * 4096, seed ^ 0x707, 0.025)?;
        ctx.launch_fill_f16(init_stream, &mut u_b, 4096 * 4096, seed ^ 0x808, 0.025)?;

        let ws = 16 * 1024 * 1024;
        Ok(Self {
            bg_a,
            bg_b,
            bg_c,
            u_a,
            u_b,
            u_c,
            solo_gemm: cb.create_gemm(ctx, ws)?,
            unpart_u_gemm: cb.create_gemm(ctx, ws)?,
            unpart_b_gemm: cb.create_gemm(ctx, ws)?,
            sliced_u_gemm: cb.create_gemm(ctx, ws)?,
            sliced_b_gemm: cb.create_gemm(ctx, ws)?,
        })
    }
}

struct XrayWorkloads {
    fma_out: DriverBuffer,
    fma_n: i32,
    fma_iters: i32,
    fma_bg_blocks: i32,
    u_fma_in: DriverBuffer,
    u_fma_out: DriverBuffer,
    u_fma_n: i32,
    u_fma_steps: i32,
    u_fma_blocks: i32,

    triad_a: DriverBuffer,
    triad_b: DriverBuffer,
    triad_c: DriverBuffer,
    triad_n: usize,
    triad_n_vec4: i32,
    triad_blocks: i32,
    u_mem_in: DriverBuffer,
    u_mem_out: DriverBuffer,
    u_mem_n: i32,
    u_mem_blocks: i32,

    gemm: Option<XrayGemmWorkloads>,
    gemm_init_error: Option<String>,
}

impl XrayWorkloads {
    fn allocate(
        ctx: &DriverContext,
        seed: u64,
        cublas: Option<&Arc<DynamicCublas>>,
    ) -> Result<Self> {
        let init_stream = ctx.create_stream()?;
        let s = init_stream.stream_ref();

        // Exact dimensions matching `crate::bench::workloads::RegimeWorkloads::allocate`.
        let fma_bg_blocks = 240_i32;
        let fma_n = fma_bg_blocks * 256;
        let fma_iters = 8_000_i32;
        let fma_out = ctx.alloc_f32(fma_n as usize)?;

        let u_fma_blocks = 32_i32;
        let u_fma_n = u_fma_blocks * 256 * 4;
        let u_fma_steps = 256_i32;
        let mut u_fma_in = ctx.alloc_f32(u_fma_n as usize)?;
        ctx.launch_fill_f32(s, &mut u_fma_in, u_fma_n, seed ^ 0x101)?;
        let u_fma_out = ctx.alloc_f32(u_fma_blocks as usize)?;

        let triad_n: usize = 32 * 1024 * 1024;
        let triad_n_vec4 = (triad_n / 4) as i32;
        let triad_blocks = 480_i32;
        let mut triad_a = ctx.alloc_f32(triad_n)?;
        let mut triad_b = ctx.alloc_f32(triad_n)?;
        let triad_c = ctx.alloc_f32(triad_n)?;
        ctx.launch_fill_f32(s, &mut triad_a, triad_n as i32, seed ^ 0x202)?;
        ctx.launch_fill_f32(s, &mut triad_b, triad_n as i32, seed ^ 0x303)?;

        let u_mem_n: i32 = 4 * 1024 * 1024;
        let u_mem_blocks = 128_i32;
        let mut u_mem_in = ctx.alloc_f32(u_mem_n as usize)?;
        ctx.launch_fill_f32(s, &mut u_mem_in, u_mem_n, seed ^ 0x404)?;
        let u_mem_out = ctx.alloc_f32(u_mem_blocks as usize)?;

        let (gemm, gemm_init_error) = match cublas {
            Some(cb) => match XrayGemmWorkloads::allocate(ctx, s, seed, cb) {
                Ok(g) => (Some(g), None),
                Err(e) => (None, Some(e.to_string())),
            },
            None => (None, None),
        };

        init_stream.synchronize()?;
        ctx.synchronize()?;

        Ok(Self {
            fma_out,
            fma_n,
            fma_iters,
            fma_bg_blocks,
            u_fma_in,
            u_fma_out,
            u_fma_n,
            u_fma_steps,
            u_fma_blocks,
            triad_a,
            triad_b,
            triad_c,
            triad_n,
            triad_n_vec4,
            triad_blocks,
            u_mem_in,
            u_mem_out,
            u_mem_n,
            u_mem_blocks,
            gemm,
            gemm_init_error,
        })
    }

    fn work_spec(&self, regime: XrayRegime) -> (f64, &'static str) {
        match regime {
            XrayRegime::ComputeBoundFma => (
                (f64::from(self.fma_n) * f64::from(self.fma_iters) * 8.0) / 1e12,
                "TFLOP/s",
            ),
            XrayRegime::MemoryBoundTriad => (((self.triad_n as f64) * 12.0) / 1e9, "GB/s"),
            XrayRegime::Fp16Gemm => ((2.0 * 4096.0 * 4096.0 * 4096.0) / 1e12, "TFLOP/s"),
        }
    }

    fn warmup_gpu(&mut self, ctx: &DriverContext, seconds: f64) -> Result<()> {
        if !seconds.is_finite() || seconds <= 0.0 {
            return Ok(());
        }
        let dur = Duration::try_from_secs_f64(seconds).map_err(|e| CoreWeirError::Cuda {
            code: -1,
            message: format!("Invalid warmup_s ({seconds}): {e}"),
        })?;
        let stream = ctx.create_stream()?;
        let sref = stream.stream_ref();
        let t_end = Instant::now() + dur;
        while Instant::now() < t_end {
            if let Some(gemm) = self.gemm.as_mut() {
                if let Err(e) = gemm.solo_gemm.gemm_f16(
                    sref,
                    4096,
                    4096,
                    4096,
                    &gemm.bg_a,
                    &gemm.bg_b,
                    &mut gemm.bg_c,
                ) {
                    // Fall back to FMA warmup and record error so GEMM skip never aborts X-Ray.
                    self.gemm = None;
                    self.gemm_init_error = Some(e.to_string());
                    ctx.launch_fma_compute(
                        sref,
                        &mut self.fma_out,
                        self.fma_n,
                        self.fma_iters,
                        self.fma_bg_blocks,
                    )?;
                }
            } else {
                ctx.launch_fma_compute(
                    sref,
                    &mut self.fma_out,
                    self.fma_n,
                    self.fma_iters,
                    self.fma_bg_blocks,
                )?;
            }
            stream.synchronize()?;
        }
        ctx.synchronize()
    }
}

fn launch_urgent(
    ctx: &DriverContext,
    w: &mut XrayWorkloads,
    regime: XrayRegime,
    stream: DriverStreamRef<'_>,
    sliced_slot: Option<bool>,
) -> Result<()> {
    match regime {
        XrayRegime::ComputeBoundFma => ctx.launch_urgent_reduce(
            stream,
            &w.u_fma_in,
            &mut w.u_fma_out,
            w.u_fma_n,
            w.u_fma_steps,
            w.u_fma_blocks,
        ),
        XrayRegime::MemoryBoundTriad => ctx.launch_urgent_reduce(
            stream,
            &w.u_mem_in,
            &mut w.u_mem_out,
            w.u_mem_n,
            2,
            w.u_mem_blocks,
        ),
        XrayRegime::Fp16Gemm => {
            let g = w.gemm.as_mut().ok_or_else(|| CoreWeirError::Cuda {
                code: -5,
                message: w
                    .gemm_init_error
                    .clone()
                    .unwrap_or_else(|| "Missing urgent cuBLAS handle".to_string()),
            })?;
            let gemm = match sliced_slot {
                None => &mut g.solo_gemm,
                Some(false) => &mut g.unpart_u_gemm,
                Some(true) => &mut g.sliced_u_gemm,
            };
            gemm.gemm_f16(stream, 256, 4096, 4096, &g.u_a, &g.u_b, &mut g.u_c)
        }
    }
}

fn launch_bg(
    ctx: &DriverContext,
    w: &mut XrayWorkloads,
    regime: XrayRegime,
    stream: DriverStreamRef<'_>,
    is_sliced: bool,
) -> Result<()> {
    match regime {
        XrayRegime::ComputeBoundFma => ctx.launch_fma_compute(
            stream,
            &mut w.fma_out,
            w.fma_n,
            w.fma_iters,
            w.fma_bg_blocks,
        ),
        XrayRegime::MemoryBoundTriad => ctx.launch_stream_triad(
            stream,
            &w.triad_a,
            &w.triad_b,
            &mut w.triad_c,
            1.5,
            w.triad_n_vec4,
            w.triad_blocks,
        ),
        XrayRegime::Fp16Gemm => {
            let g = w.gemm.as_mut().ok_or_else(|| CoreWeirError::Cuda {
                code: -5,
                message: w
                    .gemm_init_error
                    .clone()
                    .unwrap_or_else(|| "Missing bg cuBLAS handle".to_string()),
            })?;
            let gemm = if is_sliced {
                &mut g.sliced_b_gemm
            } else {
                &mut g.unpart_b_gemm
            };
            gemm.gemm_f16(stream, 4096, 4096, 4096, &g.bg_a, &g.bg_b, &mut g.bg_c)
        }
    }
}

struct SoloStats {
    p50_ms: f64,
    sla_ms: f64,
    mean_sm_clock_mhz: f64,
    target_period_ms: f64,
}

fn measure_solo(
    ctx: &DriverContext,
    w: &mut XrayWorkloads,
    regime: XrayRegime,
    mon: &NvmlMonitor,
) -> Result<SoloStats> {
    let stream = ctx.create_stream()?;
    let sref = stream.stream_ref();

    let ramp_end = Instant::now() + Duration::from_millis(120);
    while Instant::now() < ramp_end {
        ctx.launch_fma_compute(sref, &mut w.fma_out, w.fma_n, w.fma_iters / 2, w.fma_bg_blocks)?;
    }
    for _ in 0..32 {
        launch_urgent(ctx, w, regime, sref, None)?;
    }
    stream.synchronize()?;

    let bursts = 4usize;
    let ops_per_burst = 32usize;
    let mut starts = Vec::with_capacity(ops_per_burst);
    let mut ends = Vec::with_capacity(ops_per_burst);
    for _ in 0..ops_per_burst {
        starts.push(ctx.create_event(true)?);
        ends.push(ctx.create_event(true)?);
    }

    let mut lats = Vec::with_capacity(bursts * ops_per_burst);
    let mut clocks = Vec::with_capacity(bursts * 2);
    for _ in 0..bursts {
        for i in 0..ops_per_burst {
            starts[i].record(sref)?;
            launch_urgent(ctx, w, regime, sref, None)?;
            ends[i].record(sref)?;
        }
        if let Some(clk) = mon.snapshot()?.sm_clock_mhz {
            clocks.push(f64::from(clk));
        }
        stream.synchronize()?;
        if let Some(clk) = mon.snapshot()?.sm_clock_mhz {
            clocks.push(f64::from(clk));
        }
        for i in 0..ops_per_burst {
            lats.push(f64::from(starts[i].elapsed_ms(&ends[i])?));
        }
    }

    let (p50, p95, _) = quantiles_p50_p95_p99(&lats);
    let sla_ms = (2.5 * p50).max(1.5 * p95);
    let mean_sm_clock_mhz = if clocks.is_empty() {
        0.0
    } else {
        clocks.iter().sum::<f64>() / (clocks.len() as f64)
    };
    let target_period_ms = derive_target_period_ms(regime.into_bench_regime(), p50, p95);
    Ok(SoloStats {
        p50_ms: p50,
        sla_ms,
        mean_sm_clock_mhz,
        target_period_ms,
    })
}

struct RawTrial {
    responses_ms: Vec<f64>,
    sla_hits: usize,
    offered: usize,
    completed: usize,
    bg_throughput: f64,
    mean_power_w: f64,
    mean_sm_clock_mhz: f64,
    energy_j: f64,
}

struct TrialDispatch<'a> {
    regime: XrayRegime,
    u_stream: DriverStreamRef<'a>,
    b_stream: DriverStreamRef<'a>,
    is_sliced: bool,
    solo: &'a SoloStats,
    schedule: &'a [f64],
    window_s: f64,
}

fn run_trial(
    ctx: &DriverContext,
    w: &mut XrayWorkloads,
    disp: TrialDispatch<'_>,
    mon: &Arc<NvmlMonitor>,
) -> Result<RawTrial> {
    for _ in 0..16 {
        launch_bg(ctx, w, disp.regime, disp.b_stream, disp.is_sliced)?;
        launch_urgent(ctx, w, disp.regime, disp.u_stream, Some(disp.is_sliced))?;
    }
    ctx.stream_synchronize(disp.u_stream)?;
    ctx.stream_synchronize(disp.b_stream)?;

    let ring_depth = 2usize;
    let bg_events = [ctx.create_event(false)?, ctx.create_event(false)?];
    let u_start = ctx.create_event(true)?;
    let u_end = ctx.create_event(true)?;

    for ev in &bg_events {
        launch_bg(ctx, w, disp.regime, disp.b_stream, disp.is_sliced)?;
        ev.record(disp.b_stream)?;
    }

    let mut completed_raw: Vec<(f64, f64)> = Vec::with_capacity(disp.schedule.len().max(128));
    let mut bg_completed: usize = 0;

    let sampler = PowerSampler::start(
        Arc::clone(mon),
        (disp.window_s * 1000.0) as u64 + 100,
        10,
    )?;
    let t_start = Instant::now();
    let t_end = t_start + Duration::from_secs_f64(disp.window_s);

    let mut in_flight: Option<(f64, f64)> = None;
    let mut arrival_idx: usize = 0;

    if let Some(&first_s) = disp.schedule.first() {
        if first_s <= 0.0 {
            u_start.record(disp.u_stream)?;
            launch_urgent(ctx, w, disp.regime, disp.u_stream, Some(disp.is_sliced))?;
            u_end.record(disp.u_stream)?;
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
        for ev in bg_events.iter().take(ring_depth) {
            if ev.query()? {
                bg_completed += 1;
                launch_bg(ctx, w, disp.regime, disp.b_stream, disp.is_sliced)?;
                ev.record(disp.b_stream)?;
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
            if let Some(&sched_s) = disp.schedule.get(arrival_idx) {
                if elapsed_s >= sched_s {
                    let q_ms = (elapsed_s - sched_s) * 1000.0;
                    u_start.record(disp.u_stream)?;
                    launch_urgent(ctx, w, disp.regime, disp.u_stream, Some(disp.is_sliced))?;
                    u_end.record(disp.u_stream)?;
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

    ctx.stream_synchronize(disp.u_stream)?;
    ctx.stream_synchronize(disp.b_stream)?;
    let ew: EnergyWindow = sampler.stop()?;

    let mut uncompleted: Vec<f64> = Vec::new();
    if let Some((sched_s, _)) = in_flight {
        uncompleted.push(sched_s);
    }
    if arrival_idx < disp.schedule.len() {
        uncompleted.extend_from_slice(&disp.schedule[arrival_idx..]);
    }

    let total_offered = completed_raw.len() + uncompleted.len();
    let completed_count = completed_raw.len();
    let window_ms = disp.window_s * 1000.0;
    let trial_clk = ew.mean_sm_clock_mhz;

    let mut responses_ms = Vec::with_capacity(total_offered);
    let mut sla_hits = 0usize;
    for (q_ms, gpu_ms) in completed_raw {
        responses_ms.push(q_ms + gpu_ms);
        let norm_gpu_ms = if disp.regime.uses_sm_clock_normalized_sla()
            && disp.solo.mean_sm_clock_mhz > 0.0
            && trial_clk > 0.0
        {
            gpu_ms * (trial_clk / disp.solo.mean_sm_clock_mhz)
        } else {
            gpu_ms
        };
        if q_ms + norm_gpu_ms <= disp.solo.sla_ms {
            sla_hits += 1;
        }
    }
    for arrival_s in uncompleted {
        responses_ms.push((window_ms - arrival_s * 1000.0).max(0.0));
    }

    let (bg_work_per_op, _) = w.work_spec(disp.regime);
    let dur = ew.duration_s.max(1e-6);
    let bg_throughput = ((bg_completed as f64) * bg_work_per_op) / dur;

    Ok(RawTrial {
        responses_ms,
        sla_hits,
        offered: total_offered,
        completed: completed_count,
        bg_throughput,
        mean_power_w: ew.mean_power_w,
        mean_sm_clock_mhz: trial_clk,
        energy_j: ew.energy_j.max(1e-6),
    })
}

enum RetentionRef {
    BaselineSelf,
    RelativeTo(f64),
}

fn summarize_condition(
    label: String,
    urgent_sms: i32,
    bg_sms: i32,
    unit: &str,
    trials: &[RawTrial],
    retention_ref: RetentionRef,
) -> XrayConditionMetrics {
    let mut pooled_resp = Vec::new();
    let mut sla_hits = 0usize;
    let mut offered = 0usize;
    let mut completed = 0usize;
    let mut energy_j = 0.0f64;
    let mut bgs = Vec::with_capacity(trials.len());
    let mut powers = Vec::with_capacity(trials.len());
    let mut clks = Vec::with_capacity(trials.len());

    for t in trials {
        pooled_resp.extend_from_slice(&t.responses_ms);
        sla_hits += t.sla_hits;
        offered += t.offered;
        completed += t.completed;
        energy_j += t.energy_j;
        bgs.push(t.bg_throughput);
        powers.push(t.mean_power_w);
        clks.push(t.mean_sm_clock_mhz);
    }
    let (p50, _, p99) = quantiles_p50_p95_p99(&pooled_resp);
    let bg_med = median(&bgs);
    let ret = match retention_ref {
        RetentionRef::BaselineSelf => Some(100.0),
        RetentionRef::RelativeTo(u) if u > 0.0 => Some(100.0 * bg_med / u),
        RetentionRef::RelativeTo(_) => None,
    };
    XrayConditionMetrics {
        label,
        urgent_sms,
        bg_sms,
        p50_ms: p50,
        p99_ms: p99,
        sla_compliance_rate: if offered > 0 {
            (sla_hits as f64) / (offered as f64)
        } else {
            0.0
        },
        completion_rate: if offered > 0 {
            (completed as f64) / (offered as f64)
        } else {
            0.0
        },
        bg_throughput: bg_med,
        bg_throughput_unit: unit.to_string(),
        bg_throughput_retention_pct: ret,
        mean_power_w: median(&powers),
        mean_sm_clock_mhz: median(&clks),
        eta_cw: if energy_j > 0.0 {
            (sla_hits as f64) / energy_j
        } else {
            0.0
        },
    }
}

fn run_regime_abba(
    ctx: &DriverContext,
    w: &mut XrayWorkloads,
    regime: XrayRegime,
    urgent_target_sms: i32,
    rounds: usize,
    window_s: f64,
    mon: &Arc<NvmlMonitor>,
) -> Result<XrayRegimeResult> {
    let solo = measure_solo(ctx, w, regime, mon)?;
    let schedule = build_fixed_period_schedule(window_s, solo.target_period_ms);

    let total_sms = ctx.sm_info().total_sms;
    let u_unpart = ctx.create_stream()?;
    let b_unpart = ctx.create_stream()?;
    let split = ctx.create_green_split(
        urgent_target_sms,
        false,
        ctx.meta().supports_balanced_wq,
    )?;

    let mut unpart_trials = Vec::with_capacity(rounds);
    let mut sliced_trials = Vec::with_capacity(rounds);

    for rnd in 0..rounds {
        let u_s = split.urgent_stream_ref()?;
        let b_s = split.background_stream_ref()?;
        if rnd % 2 == 0 {
            unpart_trials.push(run_trial(
                ctx,
                w,
                TrialDispatch {
                    regime,
                    u_stream: u_unpart.stream_ref(),
                    b_stream: b_unpart.stream_ref(),
                    is_sliced: false,
                    solo: &solo,
                    schedule: &schedule,
                    window_s,
                },
                mon,
            )?);
            sliced_trials.push(run_trial(
                ctx,
                w,
                TrialDispatch {
                    regime,
                    u_stream: u_s,
                    b_stream: b_s,
                    is_sliced: true,
                    solo: &solo,
                    schedule: &schedule,
                    window_s,
                },
                mon,
            )?);
        } else {
            sliced_trials.push(run_trial(
                ctx,
                w,
                TrialDispatch {
                    regime,
                    u_stream: u_s,
                    b_stream: b_s,
                    is_sliced: true,
                    solo: &solo,
                    schedule: &schedule,
                    window_s,
                },
                mon,
            )?);
            unpart_trials.push(run_trial(
                ctx,
                w,
                TrialDispatch {
                    regime,
                    u_stream: u_unpart.stream_ref(),
                    b_stream: b_unpart.stream_ref(),
                    is_sliced: false,
                    solo: &solo,
                    schedule: &schedule,
                    window_s,
                },
                mon,
            )?);
        }
    }

    let u_sms = split.urgent_sms();
    let b_sms = split.background_sms();
    let (_, unit) = w.work_spec(regime);

    let unpart_sum = summarize_condition(
        "unpartitioned".to_string(),
        total_sms,
        total_sms,
        unit,
        &unpart_trials,
        RetentionRef::BaselineSelf,
    );

    let sliced_label = format!("green_{u_sms}u_{b_sms}b");
    let sliced_sum = summarize_condition(
        sliced_label,
        u_sms,
        b_sms,
        unit,
        &sliced_trials,
        RetentionRef::RelativeTo(unpart_sum.bg_throughput),
    );
    let p99_speedup = if sliced_sum.p99_ms > 0.0 {
        unpart_sum.p99_ms / sliced_sum.p99_ms
    } else {
        1.0
    };

    Ok(XrayRegimeResult {
        regime: regime.as_str().to_string(),
        solo_p50_ms: solo.p50_ms,
        sla_ms: solo.sla_ms,
        unpartitioned: unpart_sum,
        sliced: sliced_sum,
        p99_speedup,
    })
}

fn run_smid_probe_split(
    ctx: &DriverContext,
    label: String,
    requested: Vec<i32>,
) -> Result<XraySmidProbe> {
    let t0 = Instant::now();
    let mut nsplit =
        ctx.create_green_nway_split(&requested, false, ctx.meta().supports_balanced_wq)?;
    let actual_sms = nsplit.sm_counts().to_vec();
    let sets = ctx.probe_nway_sm_ids(&nsplit, 256, 3_000_000)?;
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
    let smids_per_partition = sets
        .into_iter()
        .map(|s| s.into_iter().collect::<Vec<i32>>())
        .collect();

    Ok(XraySmidProbe {
        label,
        requested_sms: requested,
        actual_sms,
        observed_smid_counts,
        smids_per_partition,
        pairwise_disjoint,
        exact_sm_coverage,
        probe_ms,
    })
}

fn collect_smid_probes(
    ctx: &DriverContext,
    min_part: i32,
    align: i32,
    total_sms: i32,
) -> Result<(Vec<XraySmidProbe>, Option<String>)> {
    let mut smid_probes = Vec::new();
    if min_part > 0 && total_sms >= 2 * min_part {
        let mut two_way_targets = vec![min_part];
        if 16 >= min_part && total_sms - 16 >= min_part && 16 != min_part {
            two_way_targets.push(16);
        }
        if 24 >= min_part && total_sms - 24 >= min_part && 24 != min_part && 24 != 16 {
            two_way_targets.push(24);
        }
        for u in two_way_targets {
            let b = total_sms - u;
            let lbl = format!("2way_{u}_{b}");
            smid_probes.push(run_smid_probe_split(ctx, lbl, vec![u, b])?);
        }
    }

    let mut diagnostic_note = None;
    let slice3 = min_part.max(align);
    if slice3 > 0 && total_sms >= 3 * slice3 {
        let rem = total_sms - 2 * slice3;
        let lbl = format!("3way_{slice3}_{slice3}_{rem}");
        smid_probes.push(run_smid_probe_split(ctx, lbl, vec![slice3, slice3, rem])?);
    } else {
        diagnostic_note = Some(format!(
            "3-way %smid probe skipped: total_sms={total_sms} < 3 * slice ({slice3})"
        ));
    }
    Ok((smid_probes, diagnostic_note))
}

/// Executes the non-destructive ~20-second zero-`nvcc` Silicon X-Ray audit.
pub fn run_xray(cfg: &XrayConfig) -> Result<XrayReport> {
    if cfg.rounds == 0 || !cfg.window_s.is_finite() || cfg.window_s <= 0.0 {
        return Err(CoreWeirError::Cuda {
            code: -1,
            message: "xray requires rounds >= 1 and finite positive window_s".to_string(),
        });
    }
    if !cfg.warmup_s.is_finite() || cfg.warmup_s < 0.0 {
        return Err(CoreWeirError::Cuda {
            code: -1,
            message: "xray requires finite non-negative warmup_s".to_string(),
        });
    }

    let audit_t0 = Instant::now();
    let driver = CudaDriver::load()?;
    let dev_count = driver.device_count()?;
    if dev_count <= 0 {
        return Err(CoreWeirError::Cuda {
            code: -5,
            message: "No NVIDIA CUDA devices detected".to_string(),
        });
    }
    if cfg.device_index < 0 || cfg.device_index >= dev_count {
        return Err(CoreWeirError::Cuda {
            code: -1,
            message: format!(
                "Requested device {} out of range (detected {} device(s))",
                cfg.device_index, dev_count
            ),
        });
    }

    let ctx = driver.open_context(cfg.device_index)?;
    let meta = ctx.meta().clone();
    let info = meta.sm_info.clone();

    let cublas = DynamicCublas::discover().ok();
    let cublas_loaded = cublas.is_some();
    let cublas_source = cublas
        .as_ref()
        .map(|c| sanitize_cublas_source(c.source_path()));

    let device_summary = XrayDeviceSummary {
        device_name: info.device_name.clone(),
        compute_capability: info.compute_capability.clone(),
        total_sms: info.total_sms,
        min_partition_size: info.min_partition_size,
        coscheduled_alignment: info.coscheduled_alignment,
        l2_cache_mb: info.l2_cache_mb,
        total_memory_mb: info.total_memory_mb,
        supports_green_ctx: meta.supports_green_ctx,
        supports_balanced_wq: meta.supports_balanced_wq,
    };

    if !meta.supports_green_ctx {
        return Ok(XrayReport {
            schema_version: "1".to_string(),
            coreweir_version: env!("CARGO_PKG_VERSION").to_string(),
            driver_version: driver.driver_version_string(),
            cublas_loaded,
            cublas_source,
            device: device_summary,
            smid_probes: Vec::new(),
            fma: None,
            gemm: None,
            gemm_status: "unsupported".to_string(),
            gemm_note: Some(
                "Green Context SM partitioning is unsupported on this GPU/driver".to_string(),
            ),
            triad: None,
            diagnostic_note: Some(
                "Capability-only report: CUDA Green Contexts require driver >= 12.4 and Ampere+ SM architecture"
                    .to_string(),
            ),
            audit_duration_s: audit_t0.elapsed().as_secs_f64(),
        });
    }

    let mon = NvmlMonitor::open_matching_pci(&meta.pci_bus_id, ctx.device_index())?;
    let min_part = info.min_partition_size;
    let align = info.coscheduled_alignment.max(min_part);
    let total_sms = info.total_sms;

    let (smid_probes, diagnostic_note) = collect_smid_probes(&ctx, min_part, align, total_sms)?;
    let mut workloads = XrayWorkloads::allocate(&ctx, cfg.seed, cublas.as_ref())?;
    workloads.warmup_gpu(&ctx, cfg.warmup_s)?;

    let snap_split = |desired: i32| -> i32 {
        let step = align.max(1);
        let s = ((desired / step) * step).max(min_part.max(1));
        if total_sms - s >= min_part.max(1) {
            s
        } else {
            min_part.max(1)
        }
    };
    let fma_urgent_sms = snap_split(16);
    let gemm_urgent_sms = snap_split(24);

    let fma = run_regime_abba(
        &ctx,
        &mut workloads,
        XrayRegime::ComputeBoundFma,
        fma_urgent_sms,
        cfg.rounds,
        cfg.window_s,
        &mon,
    )?;

    let (gemm, gemm_status, gemm_note) = if let Some(err) = workloads.gemm_init_error.take() {
        (None, format!("skipped: {err}"), Some(err))
    } else if cublas.is_some() && workloads.gemm.is_some() {
        match run_regime_abba(
            &ctx,
            &mut workloads,
            XrayRegime::Fp16Gemm,
            gemm_urgent_sms,
            cfg.rounds,
            cfg.window_s,
            &mon,
        ) {
            Ok(res) => (Some(res), "ok".to_string(), None),
            Err(e) => (None, format!("skipped: {e}"), Some(e.to_string())),
        }
    } else {
        (
            None,
            "skipped".to_string(),
            Some("cuBLAS shared library not found on system, CUDA_PATH, or PyTorch".to_string()),
        )
    };

    let triad = run_regime_abba(
        &ctx,
        &mut workloads,
        XrayRegime::MemoryBoundTriad,
        fma_urgent_sms,
        cfg.rounds,
        cfg.window_s,
        &mon,
    )?;

    Ok(XrayReport {
        schema_version: "1".to_string(),
        coreweir_version: env!("CARGO_PKG_VERSION").to_string(),
        driver_version: driver.driver_version_string(),
        cublas_loaded,
        cublas_source,
        device: device_summary,
        smid_probes,
        fma: Some(fma),
        gemm,
        gemm_status,
        gemm_note,
        triad: Some(triad),
        diagnostic_note,
        audit_duration_s: audit_t0.elapsed().as_secs_f64(),
    })
}
