use std::time::{Duration, Instant};

use crate::error::{CoreWeirError, Result};
use crate::silicon::{CublasGemm, CudaBuffer, CudaStream, SiliconController, StreamRef};

use super::types::{BenchRegime, SoloBaseline};

struct StreamGemmPair {
    urgent: CublasGemm,
    bg: CublasGemm,
}

struct GemmWorkloads {
    bg_a: CudaBuffer,
    bg_b: CudaBuffer,
    bg_c: CudaBuffer,
    u_a: CudaBuffer,
    u_b: CudaBuffer,
    u_c: CudaBuffer,
    solo_gemm: CublasGemm,
    pool_gemms: Vec<StreamGemmPair>,
}

impl GemmWorkloads {
    fn allocate(init_stream: StreamRef<'_>, pool_len: usize, seed: u64) -> Result<Self> {
        // Bounded half_range = 0.025 avoids FP16 saturation.
        let mut bg_a = CudaBuffer::alloc_f16(4096 * 4096)?;
        let mut bg_b = CudaBuffer::alloc_f16(4096 * 4096)?;
        let bg_c = CudaBuffer::alloc_f16(4096 * 4096)?;
        let mut u_a = CudaBuffer::alloc_f16(256 * 4096)?;
        let mut u_b = CudaBuffer::alloc_f16(4096 * 4096)?;
        let u_c = CudaBuffer::alloc_f16(256 * 4096)?;

        bg_a.fill_f16(init_stream, 4096 * 4096, seed ^ 0x505, 0.025)?;
        bg_b.fill_f16(init_stream, 4096 * 4096, seed ^ 0x606, 0.025)?;
        u_a.fill_f16(init_stream, 256 * 4096, seed ^ 0x707, 0.025)?;
        u_b.fill_f16(init_stream, 4096 * 4096, seed ^ 0x808, 0.025)?;

        let ws_bytes = 16 * 1024 * 1024;
        let solo_gemm = CublasGemm::new(ws_bytes)?;
        let mut pool_gemms = Vec::with_capacity(pool_len);
        for _ in 0..pool_len {
            pool_gemms.push(StreamGemmPair {
                urgent: CublasGemm::new(ws_bytes)?,
                bg: CublasGemm::new(ws_bytes)?,
            });
        }

        Ok(Self {
            bg_a,
            bg_b,
            bg_c,
            u_a,
            u_b,
            u_c,
            solo_gemm,
            pool_gemms,
        })
    }
}

pub(super) struct RegimeWorkloads {
    // Compute-bound FMA
    pub(super) fma_out: CudaBuffer,
    pub(super) fma_n: i32,
    pub(super) fma_iters: i32,
    pub(super) fma_bg_blocks: i32,
    pub(super) u_fma_in: CudaBuffer,
    pub(super) u_fma_out: CudaBuffer,
    pub(super) u_fma_n: i32,
    pub(super) u_fma_steps: i32,
    pub(super) u_fma_blocks: i32,
    // Memory-bound triad
    pub(super) triad_a: CudaBuffer,
    pub(super) triad_b: CudaBuffer,
    pub(super) triad_c: CudaBuffer,
    pub(super) triad_n: usize,
    pub(super) triad_n_vec4: i32,
    pub(super) triad_blocks: i32,
    pub(super) u_mem_in: CudaBuffer,
    pub(super) u_mem_out: CudaBuffer,
    pub(super) u_mem_n: i32,
    pub(super) u_mem_blocks: i32,
    // Isolated canary probe buffers (never shared with urgent_stream or schedule)
    pub(super) canary_fma_in: CudaBuffer,
    pub(super) canary_fma_out: CudaBuffer,
    pub(super) canary_mem_in: CudaBuffer,
    pub(super) canary_mem_out: CudaBuffer,
    // FP16 GEMM (allocated only when Fp16Gemm regime is requested)
    gemm: Option<GemmWorkloads>,
}

impl RegimeWorkloads {
    pub(super) fn allocate(
        ctrl: &SiliconController,
        pool_len: usize,
        seed: u64,
        needs_gemm: bool,
    ) -> Result<Self> {
        let init_stream = CudaStream::new()?;
        let s = init_stream.stream_ref();

        // 1. Compute-bound FMA
        let fma_bg_blocks = 240_i32;
        let fma_n = fma_bg_blocks * 256;
        let fma_iters = 8_000_i32;
        let fma_out = CudaBuffer::alloc_f32(fma_n as usize)?;

        let u_fma_blocks = 32_i32;
        let u_fma_n = u_fma_blocks * 256 * 4;
        let u_fma_steps = 256_i32;
        let mut u_fma_in = CudaBuffer::alloc_f32(u_fma_n as usize)?;
        u_fma_in.fill_f32(s, u_fma_n, seed ^ 0x101)?;
        let u_fma_out = CudaBuffer::alloc_f32(u_fma_blocks as usize)?;

        // 2. Memory-bound float4 triad (32M f32 x 3 = 384 MiB >> 48 MiB L2)
        let triad_n: usize = 32 * 1024 * 1024;
        let triad_n_vec4 = (triad_n / 4) as i32;
        let triad_blocks = 480_i32;
        let mut triad_a = CudaBuffer::alloc_f32(triad_n)?;
        let mut triad_b = CudaBuffer::alloc_f32(triad_n)?;
        let triad_c = CudaBuffer::alloc_f32(triad_n)?;
        triad_a.fill_f32(s, triad_n as i32, seed ^ 0x202)?;
        triad_b.fill_f32(s, triad_n as i32, seed ^ 0x303)?;

        let u_mem_n: i32 = 4 * 1024 * 1024;
        let u_mem_blocks = 128_i32;
        let mut u_mem_in = CudaBuffer::alloc_f32(u_mem_n as usize)?;
        u_mem_in.fill_f32(s, u_mem_n, seed ^ 0x404)?;
        let u_mem_out = CudaBuffer::alloc_f32(u_mem_blocks as usize)?;

        let mut canary_fma_in = CudaBuffer::alloc_f32(u_fma_n as usize)?;
        canary_fma_in.fill_f32(s, u_fma_n, seed ^ 0x414)?;
        let canary_fma_out = CudaBuffer::alloc_f32(u_fma_blocks as usize)?;
        let mut canary_mem_in = CudaBuffer::alloc_f32(u_mem_n as usize)?;
        canary_mem_in.fill_f32(s, u_mem_n, seed ^ 0x424)?;
        let canary_mem_out = CudaBuffer::alloc_f32(u_mem_blocks as usize)?;

        // 3. Skip both FP16 GEMM device buffers (~132 MiB) and CublasGemm creation when !needs_gemm.
        let gemm = if needs_gemm {
            Some(GemmWorkloads::allocate(s, pool_len, seed)?)
        } else {
            None
        };

        init_stream.synchronize()?;
        ctrl.device_synchronize()?;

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
            canary_fma_in,
            canary_fma_out,
            canary_mem_in,
            canary_mem_out,
            gemm,
        })
    }

    pub(super) fn work_spec(
        &self,
        regime: BenchRegime,
    ) -> (f64, f64, &'static str, f64, &'static str) {
        match regime {
            BenchRegime::ComputeBoundFma => (
                (f64::from(self.u_fma_n) * f64::from(self.u_fma_steps) * 2.0) / 1e9,
                (f64::from(self.fma_n) * f64::from(self.fma_iters) * 8.0) / 1e9,
                "TFLOP/s",
                1e-3,
                "GFLOP/J",
            ),
            BenchRegime::MemoryBoundTriad => (
                (f64::from(self.u_mem_n) * 4.0) / 1e9,
                ((self.triad_n as f64) * 12.0) / 1e9,
                "GB/s",
                1.0,
                "GB/J",
            ),
            BenchRegime::Fp16Gemm => (
                (2.0 * 256.0 * 4096.0 * 4096.0) / 1e9,
                (2.0 * 4096.0 * 4096.0 * 4096.0) / 1e9,
                "TFLOP/s",
                1e-3,
                "GFLOP/J",
            ),
            // Heterogeneous FMA + Triad window: report completed ops rather than summing FLOPs and bytes.
            BenchRegime::PhaseShiftMixed => (1.0, 1.0, "ops/s", 1.0, "ops/J"),
        }
    }

    pub(super) fn warmup_gpu(&mut self, ctrl: &SiliconController, seconds: f64) -> Result<()> {
        if !seconds.is_finite() || seconds < 0.0 {
            return Err(CoreWeirError::Cuda {
                code: -1,
                message: format!("warmup_s must be finite and non-negative, got {seconds}"),
            });
        }
        if seconds == 0.0 {
            return Ok(());
        }
        let dur = Duration::try_from_secs_f64(seconds).map_err(|e| CoreWeirError::Cuda {
            code: -1,
            message: format!("Invalid warmup_s ({seconds}): {e}"),
        })?;
        let stream = CudaStream::new()?;
        let sref = stream.stream_ref();
        let t_end = Instant::now() + dur;
        while Instant::now() < t_end {
            if let Some(gemm) = self.gemm.as_mut() {
                gemm.solo_gemm.gemm_f16(
                    sref,
                    4096,
                    4096,
                    4096,
                    &gemm.bg_a,
                    &gemm.bg_b,
                    &mut gemm.bg_c,
                )?;
            } else {
                ctrl.launch_fma_compute(
                    sref,
                    &mut self.fma_out,
                    self.fma_n,
                    self.fma_iters,
                    self.fma_bg_blocks,
                )?;
            }
            stream.synchronize()?;
        }
        ctrl.device_synchronize()
    }
}

pub(super) fn launch_urgent_indexed(
    ctrl: &SiliconController,
    w: &mut RegimeWorkloads,
    regime: BenchRegime,
    stream: StreamRef<'_>,
    gemm_pair_idx: Option<usize>,
) -> Result<()> {
    match regime {
        BenchRegime::ComputeBoundFma | BenchRegime::PhaseShiftMixed => ctrl.launch_urgent_reduce(
            stream,
            &w.u_fma_in,
            &mut w.u_fma_out,
            w.u_fma_n,
            w.u_fma_steps,
            w.u_fma_blocks,
        ),
        BenchRegime::MemoryBoundTriad => ctrl.launch_urgent_reduce(
            stream,
            &w.u_mem_in,
            &mut w.u_mem_out,
            w.u_mem_n,
            2,
            w.u_mem_blocks,
        ),
        BenchRegime::Fp16Gemm => {
            let gemm_wl = w.gemm.as_mut().ok_or_else(|| CoreWeirError::Cuda {
                code: -5,
                message: "FP16 GEMM workloads were not allocated".to_string(),
            })?;
            let gemm = match gemm_pair_idx {
                Some(idx) => &mut gemm_wl.pool_gemms[idx].urgent,
                None => &mut gemm_wl.solo_gemm,
            };
            gemm.gemm_f16(
                stream,
                256,
                4096,
                4096,
                &gemm_wl.u_a,
                &gemm_wl.u_b,
                &mut gemm_wl.u_c,
            )
        }
    }
}

pub(super) fn launch_bg_indexed(
    ctrl: &SiliconController,
    w: &mut RegimeWorkloads,
    regime: BenchRegime,
    stream: StreamRef<'_>,
    gemm_pair_idx: usize,
) -> Result<()> {
    match regime {
        BenchRegime::ComputeBoundFma | BenchRegime::PhaseShiftMixed => ctrl.launch_fma_compute(
            stream,
            &mut w.fma_out,
            w.fma_n,
            w.fma_iters,
            w.fma_bg_blocks,
        ),
        BenchRegime::MemoryBoundTriad => ctrl.launch_stream_triad(
            stream,
            &w.triad_a,
            &w.triad_b,
            &mut w.triad_c,
            1.5,
            w.triad_n_vec4,
            w.triad_blocks,
        ),
        BenchRegime::Fp16Gemm => {
            let gemm_wl = w.gemm.as_mut().ok_or_else(|| CoreWeirError::Cuda {
                code: -5,
                message: "FP16 GEMM workloads were not allocated".to_string(),
            })?;
            gemm_wl.pool_gemms[gemm_pair_idx].bg.gemm_f16(
                stream,
                4096,
                4096,
                4096,
                &gemm_wl.bg_a,
                &gemm_wl.bg_b,
                &mut gemm_wl.bg_c,
            )
        }
    }
}

pub(super) fn launch_canary_probe(
    ctrl: &SiliconController,
    w: &mut RegimeWorkloads,
    sub: BenchRegime,
    stream: StreamRef<'_>,
) -> Result<()> {
    match sub {
        BenchRegime::ComputeBoundFma | BenchRegime::PhaseShiftMixed | BenchRegime::Fp16Gemm => {
            ctrl.launch_urgent_reduce(
                stream,
                &w.canary_fma_in,
                &mut w.canary_fma_out,
                w.u_fma_n,
                w.u_fma_steps,
                w.u_fma_blocks,
            )
        }
        BenchRegime::MemoryBoundTriad => ctrl.launch_urgent_reduce(
            stream,
            &w.canary_mem_in,
            &mut w.canary_mem_out,
            w.u_mem_n,
            2,
            w.u_mem_blocks,
        ),
    }
}

/// Pre-registered sub-capacity inter-arrival period (ms) derived strictly from isolated solo latency.
///
/// Targets ~0.6–0.7x of co-running isolated service capacity so partitioned runs stay in steady state
/// rather than measuring runaway backlog drain across the timed window.
pub(crate) fn derive_target_period_ms(
    regime: BenchRegime,
    solo_p50_ms: f64,
    solo_p95_ms: f64,
) -> f64 {
    match regime {
        BenchRegime::ComputeBoundFma => (6.0 * solo_p50_ms).max(3.0 * solo_p95_ms).max(0.25),
        BenchRegime::Fp16Gemm => (12.0 * solo_p50_ms).max(6.0 * solo_p95_ms).max(3.5),
        BenchRegime::MemoryBoundTriad => (40.0 * solo_p50_ms).max(20.0 * solo_p95_ms).max(2.5),
        BenchRegime::PhaseShiftMixed => (6.0 * solo_p50_ms).max(3.0 * solo_p95_ms).max(0.35),
    }
}

/// Builds a deterministic fixed-period arrival timestamp vector (seconds) inside `[0, window_s)`.
pub(crate) fn build_fixed_period_schedule(window_s: f64, period_ms: f64) -> Vec<f64> {
    if !window_s.is_finite() || window_s <= 0.0 {
        return Vec::new();
    }
    let period_s = (period_ms / 1000.0).max(1e-5);
    let cap = ((window_s / period_s).ceil() as usize).max(1);
    let mut sched = Vec::with_capacity(cap);
    let mut k = 0usize;
    loop {
        let t_s = (k as f64) * period_s;
        if t_s + 1e-12 >= window_s {
            break;
        }
        sched.push(t_s);
        k += 1;
    }
    sched
}

/// Builds the exact deterministic `(arrival_offset_s, sub_regime)` vector shared identically by
/// `unpartitioned`, every static split, and `adaptive_roofline` inside a timed window.
pub(crate) fn build_arrival_schedule(
    regime: BenchRegime,
    window_s: f64,
    solo: &SoloBaseline,
) -> Vec<(f64, BenchRegime)> {
    if !window_s.is_finite() || window_s <= 0.0 {
        return Vec::new();
    }
    if regime != BenchRegime::PhaseShiftMixed {
        return build_fixed_period_schedule(window_s, solo.target_period_ms)
            .into_iter()
            .map(|t_s| (t_s, regime))
            .collect();
    }

    let fma_period_s = (solo
        .sub_regime_target_period_ms
        .get(BenchRegime::ComputeBoundFma.as_str())
        .copied()
        .unwrap_or(0.35)
        / 1000.0)
        .max(1e-5);
    let triad_period_s = (solo
        .sub_regime_target_period_ms
        .get(BenchRegime::MemoryBoundTriad.as_str())
        .copied()
        .unwrap_or(2.5)
        / 1000.0)
        .max(1e-5);

    let p1_end = 0.35 * window_s;
    let p2_end = 0.65 * window_s;
    let phases = [
        (0.0, p1_end, fma_period_s, BenchRegime::ComputeBoundFma),
        (p1_end, p2_end, triad_period_s, BenchRegime::MemoryBoundTriad),
        (p2_end, window_s, fma_period_s, BenchRegime::ComputeBoundFma),
    ];
    let est = ((0.70 * window_s / fma_period_s) + (0.30 * window_s / triad_period_s)).ceil()
        as usize
        + 8;
    let mut sched = Vec::with_capacity(est);
    for (start_s, end_s, period_s, sub) in phases {
        let mut k = 0usize;
        loop {
            let t_s = start_s + (k as f64) * period_s;
            if t_s + 1e-12 >= end_s {
                break;
            }
            sched.push((t_s, sub));
            k += 1;
        }
    }
    sched
}
