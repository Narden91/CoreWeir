//! Steady-state ABBA-interleaved RTX 5080 (`sm_120`) silicon benchmark engine.
//!
//! Controls against laptop GPU measurement confounders:
//! 1. Fixed-duration steady-state co-location with bounded background ring (`bg_ring_depth = 2`)
//!    so urgent and background streams overlap for 100% of the timed window.
//! 2. Tight `CudaEvent::query()` spin-yield polling (`R3-BENCH-01`, no 1 ms OS timer sleep)
//!    with GPU-side `cudaEventElapsedTime` latency measurement.
//! 3. Per-Green-Context warmup (`>= 16` launches on both streams) and dedicated per-stream
//!    `CublasGemm` handles with pre-allocated 16 MiB workspaces.
//! 4. Dual NVML energy window (`hw_energy_j` + `trap_energy_j` + wrap plausibility guard).
//! 5. Clock-normalized cycles (`kcycles = latency_ms * mean_sm_clock_mhz`) and paired ABBA rounds.

use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use rand::rngs::ChaCha8Rng;
use rand::{RngExt, SeedableRng};
use serde::{Deserialize, Serialize};

use crate::controller::{GreenContextPool, StreamPair};
use crate::error::{CoreWeirError, Result};
use crate::nvml::{NvmlMonitor, PowerSampler};
use crate::silicon::{CublasGemm, CudaBuffer, CudaEvent, CudaStream, DeviceSmInfo, SiliconController};

/// Benchmark workload regime selector.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BenchRegime {
    /// SM pipeline limited FP32 FMA background + warp-shuffle urgent reduction.
    ComputeBoundFma,
    /// Shared GDDR7/L2 limited 384 MiB `float4` streaming triad + urgent reduction.
    MemoryBoundTriad,
    /// Native cuBLAS FP16 Tensor Core GEMM co-location (`4096x4096` bg + `256x4096` urgent).
    Fp16Gemm,
}

impl BenchRegime {
    /// Canonical string identifier matching JSON output and CLI `--regimes`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::ComputeBoundFma => "compute_bound_fma",
            Self::MemoryBoundTriad => "memory_bound_triad",
            Self::Fp16Gemm => "fp16_gemm",
        }
    }

    /// Parses a regime identifier (`compute_bound_fma`, `memory_bound_triad`, `fp16_gemm`).
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim() {
            "compute_bound_fma" => Ok(Self::ComputeBoundFma),
            "memory_bound_triad" => Ok(Self::MemoryBoundTriad),
            "fp16_gemm" => Ok(Self::Fp16Gemm),
            other => Err(CoreWeirError::Cuda {
                code: -1,
                message: format!(
                    "Unknown regime '{other}' (expected compute_bound_fma, memory_bound_triad, or fp16_gemm)"
                ),
            }),
        }
    }
}

/// Configuration for [`run_benchmark`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchConfig {
    /// CUDA device ordinal.
    pub device_index: i32,
    /// Number of ABBA-interleaved rounds (default `4`).
    pub rounds: usize,
    /// Fixed measurement window duration in seconds per trial (default `1.6`).
    pub window_s: f64,
    /// Pre-benchmark GPU warmup duration in seconds to stabilize Dynamic Boost clocks (default `2.5`).
    pub warmup_s: f64,
    /// Urgent SM targets to pre-allocate in [`GreenContextPool`] (default `[8, 16, 24]`).
    pub targets: Vec<i32>,
    /// Regimes to execute (default all three).
    pub regimes: Vec<BenchRegime>,
    /// Deterministic RNG seed for bootstrap CIs and device buffer fills.
    pub seed: u64,
    /// Bounded background ring depth (default `2`, per `R3-BENCH-02`).
    pub bg_ring_depth: usize,
    /// Warmup launches per stream inside each Green Context (default `16`).
    pub warmup_ops: usize,
    /// NVML sampling cadence in milliseconds (default `10`).
    pub nvml_interval_ms: u64,
    /// Optional JSON output file path.
    pub output_path: Option<PathBuf>,
}

impl Default for BenchConfig {
    fn default() -> Self {
        Self {
            device_index: 0,
            rounds: 4,
            window_s: 1.6,
            warmup_s: 2.5,
            targets: vec![8, 16, 24],
            regimes: vec![
                BenchRegime::ComputeBoundFma,
                BenchRegime::MemoryBoundTriad,
                BenchRegime::Fp16Gemm,
            ],
            seed: 20_261_204,
            bg_ring_depth: 2,
            warmup_ops: 16,
            nvml_interval_ms: 10,
            output_path: Some(PathBuf::from("outputs/rtx5080_silicon_bench.json")),
        }
    }
}

/// Isolated solo baseline latency and derived regime SLA.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SoloBaseline {
    /// Regime identifier.
    pub regime: String,
    /// Isolated urgent median latency (ms).
    pub solo_p50_ms: f64,
    /// Isolated urgent p95 latency (ms).
    pub solo_p95_ms: f64,
    /// Isolated urgent p99 latency (ms).
    pub solo_p99_ms: f64,
    /// Regime latency SLA (`max(2.5 * solo_p50_ms, 1.5 * solo_p95_ms)`).
    pub sla_ms: f64,
    /// Mean SM clock during solo measurement (MHz).
    pub mean_sm_clock_mhz: f64,
}

/// Metrics for a single steady-state co-location trial.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrialResult {
    /// Regime identifier.
    pub regime: String,
    /// Pool condition label (`"unpartitioned"` or `"green_Xu_Yb"`).
    pub condition: String,
    /// ABBA round index.
    pub round_idx: usize,
    /// Urgent SMs active in this trial.
    pub urgent_sms: i32,
    /// Background SMs active in this trial.
    pub background_sms: i32,
    /// Bounded background ring depth used during the window.
    pub bg_ring_depth: usize,
    /// Number of urgent samples completed inside the window.
    pub n_urgent_samples: usize,
    /// Urgent p50 latency (ms).
    pub urgent_p50_ms: f64,
    /// Urgent p95 latency (ms).
    pub urgent_p95_ms: f64,
    /// Urgent p99 latency (ms).
    pub urgent_p99_ms: f64,
    /// Clock-normalized urgent p50 (`p50_ms * mean_sm_clock_mhz`).
    pub urgent_p50_kcycles: f64,
    /// Clock-normalized urgent p99 (`p99_ms * mean_sm_clock_mhz`).
    pub urgent_p99_kcycles: f64,
    /// Regime latency SLA (ms).
    pub sla_ms: f64,
    /// Fraction of urgent launches meeting `<= sla_ms`.
    pub sla_compliance_rate: f64,
    /// Urgent ops completed per second.
    pub urgent_ops_s: f64,
    /// Background ops completed per second.
    pub bg_ops_s: f64,
    /// Total completed ops (`urgent + bg`) per second.
    pub total_ops_s: f64,
    /// Background ops completed during the timed window.
    pub bg_completed_ops: usize,
    /// Background throughput unit (`"TFLOP/s"` or `"GB/s"`).
    pub bg_throughput_unit: String,
    /// Background throughput in `bg_throughput_unit`.
    pub bg_throughput: f64,
    /// Measured wall-clock window duration (s).
    pub duration_s: f64,
    /// Selected NVML energy (J).
    pub energy_j: f64,
    /// Hardware NVML counter delta (J) if valid.
    pub hw_energy_j: Option<f64>,
    /// Whether the hardware NVML delta passed wraparound & plausibility checks.
    pub hw_energy_valid: bool,
    /// Trapezoidal power integral (J).
    pub trap_energy_j: f64,
    /// Energy source string.
    pub energy_source: String,
    /// Mean power draw (W).
    pub mean_power_w: f64,
    /// Enforced power limit (W) if available.
    pub power_limit_w: Option<f64>,
    /// Time-weighted mean GPU temperature (C).
    pub mean_temp_c: f64,
    /// Time-weighted mean SM clock (MHz).
    pub mean_sm_clock_mhz: f64,
    /// Time-weighted mean GPU utilization (%).
    pub mean_gpu_util_pct: f64,
    /// Time-weighted mean memory controller utilization (%).
    pub mean_mem_util_pct: f64,
    /// Fraction of samples with thermal throttling.
    pub thermal_throttle_frac: f64,
    /// Fraction of samples with power throttling.
    pub power_throttle_frac: f64,
    /// CoreWeir SLA-compliant urgent ops per Joule (`eta_cw = sla_hits / energy_j`).
    pub eta_cw: f64,
    /// Raw total work (`bg_work + raw_urgent_work`) per Joule.
    pub raw_goodput_per_j: f64,
    /// SLA-compliant total work (`bg_work + sla_urgent_work`) per Joule.
    pub sla_goodput_per_j: f64,
    /// Work goodput unit (`"GFLOP/J"` or `"GB/J"`).
    pub goodput_unit: String,
    #[serde(skip_serializing)]
    urgent_latencies_ms: Vec<f64>,
}

/// Summary statistics for a scalar metric across paired ABBA rounds.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PairedDeltaStats {
    /// Number of paired rounds.
    pub n_rounds: usize,
    /// Median paired delta across rounds.
    pub median: f64,
    /// Mean paired delta across rounds.
    pub mean: f64,
    /// Standard error of the mean across rounds (`sample_sd / sqrt(n)`).
    pub se: f64,
}

/// Paired ABBA round comparison of a partitioned condition against `"unpartitioned"`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PairedAbbaSummary {
    /// Partitioned condition label.
    pub condition: String,
    /// `partitioned_p50_ms - unpartitioned_p50_ms` (< 0 means lower latency).
    pub p50_delta_ms: PairedDeltaStats,
    /// `partitioned_p99_ms - unpartitioned_p99_ms` (< 0 means lower tail latency).
    pub p99_delta_ms: PairedDeltaStats,
    /// `partitioned_p50_kcycles / unpartitioned_p50_kcycles` (< 1 means fewer SM cycles).
    pub p50_kcycles_ratio: PairedDeltaStats,
    /// `partitioned_p99_kcycles / unpartitioned_p99_kcycles` (< 1 means fewer tail SM cycles).
    pub p99_kcycles_ratio: PairedDeltaStats,
    /// `partitioned_eta_cw - unpartitioned_eta_cw` (> 0 means higher SLA urgent ops/J).
    pub eta_cw_delta: PairedDeltaStats,
}

/// Aggregated sample-level and trial-level metrics for `(regime, condition)`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConditionSummary {
    /// Number of trials in this cell.
    pub n_trials: usize,
    /// Total urgent samples pooled across rounds.
    pub total_urgent_samples: usize,
    /// Urgent SM count.
    pub urgent_sms: i32,
    /// Background SM count.
    pub background_sms: i32,
    /// Solo p50 latency (ms).
    pub solo_p50_ms: f64,
    /// Regime latency SLA (ms).
    pub sla_ms: f64,
    /// Sample-level empirical p50 across all urgent samples (ms).
    pub urgent_p50_ms: f64,
    /// Sample-level empirical p95 across all urgent samples (ms).
    pub urgent_p95_ms: f64,
    /// Sample-level empirical p99 across all urgent samples (ms).
    pub urgent_p99_ms: f64,
    /// 95% bootstrap CI on sample-level empirical p99 (ms).
    pub urgent_p99_ci95: [f64; 2],
    /// Trial-median p50 clock-normalized kcycles.
    pub urgent_p50_kcycles: f64,
    /// Trial-median p99 clock-normalized kcycles.
    pub urgent_p99_kcycles: f64,
    /// Pooled urgent SLA compliance rate in `[0, 1]`.
    pub sla_compliance_rate: f64,
    /// Trial-median urgent ops/s.
    pub urgent_ops_s: f64,
    /// Trial-median background ops/s.
    pub bg_ops_s: f64,
    /// Trial-median total ops/s.
    pub total_ops_s: f64,
    /// Trial-median background throughput.
    pub bg_throughput: f64,
    /// Background throughput unit.
    pub bg_throughput_unit: String,
    /// Trial-median board power (W).
    pub mean_power_w: f64,
    /// Trial-median GPU temperature (C).
    pub mean_temp_c: f64,
    /// Trial-median SM clock (MHz).
    pub mean_sm_clock_mhz: f64,
    /// Trial-median memory controller utilization (%).
    pub mean_mem_util_pct: f64,
    /// Trial-median power throttle fraction.
    pub power_throttle_frac: f64,
    /// Pooled SLA-compliant urgent ops per Joule (`total_sla_hits / total_energy_j`).
    pub eta_cw: f64,
    /// Two-stage round + sample 95% bootstrap CI on pooled `eta_cw`.
    pub eta_cw_ci95: [f64; 2],
    /// Trial-median raw work goodput per J.
    pub raw_goodput_per_j: f64,
    /// Trial-median SLA work goodput per J.
    pub sla_goodput_per_j: f64,
    /// Work goodput unit.
    pub goodput_unit: String,
    /// Energy source labels observed in this cell.
    pub energy_sources: Vec<String>,
}

/// Complete serializable output of [`run_benchmark`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkReport {
    /// Device SM and memory metadata.
    pub device: DeviceSmInfo,
    /// Number of ABBA rounds executed.
    pub rounds: usize,
    /// Timed window per trial (s).
    pub window_s: f64,
    /// Bounded background ring depth used.
    pub bg_ring_depth: usize,
    /// Pool pre-allocation time (ms).
    pub pool_init_ms: f64,
    /// Pool labels in order.
    pub pool_labels: Vec<String>,
    /// Pool snapping/dedup warnings, if any.
    pub pool_warnings: Vec<String>,
    /// Distinct NVML energy sources observed across all trials.
    pub energy_sources_observed: Vec<String>,
    /// Solo baselines keyed by regime.
    pub solos: BTreeMap<String, SoloBaseline>,
    /// Aggregated condition summaries keyed by `regime -> condition`.
    pub summary: BTreeMap<String, BTreeMap<String, ConditionSummary>>,
    /// Paired ABBA deltas vs `"unpartitioned"` keyed by `regime -> condition`.
    pub paired_abba: BTreeMap<String, BTreeMap<String, PairedAbbaSummary>>,
    /// Raw per-trial records.
    pub raw_trials: Vec<TrialResult>,
}

struct StreamGemmPair {
    urgent: CublasGemm,
    bg: CublasGemm,
}

struct RegimeWorkloads {
    // Compute-bound FMA
    fma_out: CudaBuffer,
    fma_n: i32,
    fma_iters: i32,
    fma_bg_blocks: i32,
    u_fma_in: CudaBuffer,
    u_fma_out: CudaBuffer,
    u_fma_n: i32,
    u_fma_steps: i32,
    u_fma_blocks: i32,
    // Memory-bound triad
    triad_a: CudaBuffer,
    triad_b: CudaBuffer,
    triad_c: CudaBuffer,
    triad_n: usize,
    triad_n_vec4: i32,
    triad_blocks: i32,
    u_mem_in: CudaBuffer,
    u_mem_out: CudaBuffer,
    u_mem_n: i32,
    u_mem_blocks: i32,
    // FP16 GEMM (dedicated per-stream cuBLAS handles per pool condition + solo stream)
    gemm_bg_a: CudaBuffer,
    gemm_bg_b: CudaBuffer,
    gemm_bg_c: CudaBuffer,
    gemm_u_a: CudaBuffer,
    gemm_u_b: CudaBuffer,
    gemm_u_c: CudaBuffer,
    solo_gemm: CublasGemm,
    pool_gemms: Vec<StreamGemmPair>,
}

impl RegimeWorkloads {
    fn allocate(
        ctrl: &SiliconController,
        pool_len: usize,
        seed: u64,
        needs_gemm: bool,
    ) -> Result<Self> {
        let init_stream = CudaStream::new()?;
        let s = init_stream.raw();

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

        // 3. FP16 GEMM (bounded half_range = 0.025 avoids FP16 saturation)
        let mut gemm_bg_a = CudaBuffer::alloc_f16(4096 * 4096)?;
        let mut gemm_bg_b = CudaBuffer::alloc_f16(4096 * 4096)?;
        let gemm_bg_c = CudaBuffer::alloc_f16(4096 * 4096)?;
        let mut gemm_u_a = CudaBuffer::alloc_f16(256 * 4096)?;
        let mut gemm_u_b = CudaBuffer::alloc_f16(4096 * 4096)?;
        let gemm_u_c = CudaBuffer::alloc_f16(256 * 4096)?;
        gemm_bg_a.fill_f16(s, 4096 * 4096, seed ^ 0x505, 0.025)?;
        gemm_bg_b.fill_f16(s, 4096 * 4096, seed ^ 0x606, 0.025)?;
        gemm_u_a.fill_f16(s, 256 * 4096, seed ^ 0x707, 0.025)?;
        gemm_u_b.fill_f16(s, 4096 * 4096, seed ^ 0x808, 0.025)?;

        init_stream.synchronize()?;
        ctrl.device_synchronize()?;

        let ws_bytes = if needs_gemm { 16 * 1024 * 1024 } else { 0 };
        let solo_gemm = CublasGemm::new(ws_bytes)?;
        let mut pool_gemms = Vec::with_capacity(pool_len);
        for _ in 0..pool_len {
            pool_gemms.push(StreamGemmPair {
                urgent: CublasGemm::new(ws_bytes)?,
                bg: CublasGemm::new(ws_bytes)?,
            });
        }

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
            gemm_bg_a,
            gemm_bg_b,
            gemm_bg_c,
            gemm_u_a,
            gemm_u_b,
            gemm_u_c,
            solo_gemm,
            pool_gemms,
        })
    }

    fn work_spec(&self, regime: BenchRegime) -> (f64, f64, &'static str, f64, &'static str) {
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
        }
    }

    fn warmup_gpu(&self, ctrl: &SiliconController, seconds: f64) -> Result<()> {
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
        let t_end = Instant::now() + dur;
        while Instant::now() < t_end {
            self.solo_gemm.gemm_f16(
                stream.raw(),
                4096,
                4096,
                4096,
                &self.gemm_bg_a,
                &self.gemm_bg_b,
                &self.gemm_bg_c,
            )?;
            stream.synchronize()?;
        }
        ctrl.device_synchronize()
    }
}

fn percentile_sorted(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let pos = (q / 100.0) * ((sorted.len() - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    if hi == lo {
        sorted[lo]
    } else {
        let frac = pos - (lo as f64);
        sorted[lo] + frac * (sorted[hi] - sorted[lo])
    }
}

fn quantiles(values: &[f64]) -> (f64, f64, f64) {
    if values.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    let mut buf = values.to_vec();
    buf.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
    (
        percentile_sorted(&buf, 50.0),
        percentile_sorted(&buf, 95.0),
        percentile_sorted(&buf, 99.0),
    )
}

fn median(values: &[f64]) -> f64 {
    quantiles(values).0
}

fn bootstrap_ci95_quantile(values: &[f64], q: f64, seed: u64) -> [f64; 2] {
    if values.is_empty() {
        return [0.0, 0.0];
    }
    if values.len() == 1 {
        return [values[0], values[0]];
    }
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let n = values.len();
    let n_boot = 1000_usize;
    let mut sample = Vec::with_capacity(n);
    let mut stats = Vec::with_capacity(n_boot);

    for _ in 0..n_boot {
        sample.clear();
        for _ in 0..n {
            let idx = rng.random_range(0..n);
            sample.push(values[idx]);
        }
        sample.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
        stats.push(percentile_sorted(&sample, q));
    }
    stats.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
    [
        percentile_sorted(&stats, 2.5),
        percentile_sorted(&stats, 97.5),
    ]
}

fn bootstrap_ci95_sla_eta(
    rows: &[&TrialResult],
    sla_ms: f64,
    seed: u64,
) -> [f64; 2] {
    if rows.is_empty() {
        return [0.0, 0.0];
    }
    let total_energy: f64 = rows.iter().map(|r| r.energy_j).sum();
    let total_samples: usize = rows.iter().map(|r| r.urgent_latencies_ms.len()).sum();
    if total_energy <= 0.0 || total_samples == 0 {
        return [0.0, 0.0];
    }

    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let n_rounds = rows.len();
    let n_boot = 1000_usize;
    let mut stats = Vec::with_capacity(n_boot);

    for _ in 0..n_boot {
        let mut boot_hits = 0usize;
        let mut boot_energy = 0.0_f64;
        for _ in 0..n_rounds {
            let r = rows[rng.random_range(0..n_rounds)];
            boot_energy += r.energy_j;
            let lats = &r.urgent_latencies_ms;
            let m = lats.len();
            for _ in 0..m {
                if lats[rng.random_range(0..m)] <= sla_ms {
                    boot_hits += 1;
                }
            }
        }
        let val = if boot_energy > 0.0 {
            (boot_hits as f64) / boot_energy
        } else {
            0.0
        };
        stats.push(val);
    }

    stats.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
    [
        percentile_sorted(&stats, 2.5),
        percentile_sorted(&stats, 97.5),
    ]
}

fn paired_stats(values: &[f64]) -> PairedDeltaStats {
    if values.is_empty() {
        return PairedDeltaStats {
            n_rounds: 0,
            median: 0.0,
            mean: 0.0,
            se: 0.0,
        };
    }
    let n = values.len();
    let mean = values.iter().sum::<f64>() / (n as f64);
    let se = if n > 1 {
        let var = values
            .iter()
            .map(|v| (v - mean) * (v - mean))
            .sum::<f64>()
            / ((n - 1) as f64);
        (var / (n as f64)).sqrt()
    } else {
        0.0
    };
    PairedDeltaStats {
        n_rounds: n,
        median: median(values),
        mean,
        se,
    }
}

fn measure_solo(
    ctrl: &SiliconController,
    workloads: &mut RegimeWorkloads,
    regime: BenchRegime,
    mon: &NvmlMonitor,
) -> Result<SoloBaseline> {
    let stream = CudaStream::new()?;

    for _ in 0..20 {
        launch_urgent_indexed(ctrl, workloads, regime, stream.raw(), None)?;
    }
    stream.synchronize()?;

    let n_samples = 120_usize;
    let mut lats = Vec::with_capacity(n_samples);
    let mut clocks = Vec::with_capacity(16);
    let ev_start = CudaEvent::new(true)?;
    let ev_end = CudaEvent::new(true)?;

    for i in 0..n_samples {
        ev_start.record(stream.raw())?;
        launch_urgent_indexed(ctrl, workloads, regime, stream.raw(), None)?;
        ev_end.record(stream.raw())?;
        ev_end.synchronize()?;
        lats.push(f64::from(ev_start.elapsed_ms(&ev_end)?));
        if i % 10 == 0 {
            if let Some(clk) = mon.snapshot()?.sm_clock_mhz {
                clocks.push(f64::from(clk));
            }
        }
    }

    let (p50, p95, p99) = quantiles(&lats);
    let sla_ms = (2.5 * p50).max(1.5 * p95);
    let mean_sm_clock_mhz = if clocks.is_empty() {
        0.0
    } else {
        clocks.iter().sum::<f64>() / (clocks.len() as f64)
    };

    Ok(SoloBaseline {
        regime: regime.as_str().to_string(),
        solo_p50_ms: p50,
        solo_p95_ms: p95,
        solo_p99_ms: p99,
        sla_ms,
        mean_sm_clock_mhz,
    })
}

#[allow(clippy::too_many_arguments)]
fn run_steady_state_trial(
    ctrl: &SiliconController,
    workloads: &mut RegimeWorkloads,
    regime: BenchRegime,
    pair: &StreamPair,
    gemm_pair_idx: usize,
    round_idx: usize,
    solo: &SoloBaseline,
    mon: &Arc<NvmlMonitor>,
    cfg: &BenchConfig,
) -> Result<TrialResult> {
    let urgent_stream = pair.urgent_stream;
    let bg_stream = pair.background_stream;

    for _ in 0..cfg.warmup_ops {
        launch_bg_indexed(ctrl, workloads, regime, bg_stream, gemm_pair_idx)?;
        launch_urgent_indexed(ctrl, workloads, regime, urgent_stream, Some(gemm_pair_idx))?;
    }
    ctrl.stream_synchronize(urgent_stream)?;
    ctrl.stream_synchronize(bg_stream)?;

    let ring_depth = cfg.bg_ring_depth.max(1);
    let mut bg_events = Vec::with_capacity(ring_depth);
    for _ in 0..ring_depth {
        bg_events.push(CudaEvent::new(false)?);
    }
    let u_start = CudaEvent::new(true)?;
    let u_end = CudaEvent::new(true)?;

    for ev in &bg_events {
        launch_bg_indexed(ctrl, workloads, regime, bg_stream, gemm_pair_idx)?;
        ev.record(bg_stream)?;
    }

    let mut lat_ms = Vec::with_capacity(16_384);
    let mut bg_completed: usize = 0;
    let power_limit_w = mon.snapshot()?.power_limit_w;

    let sampler = PowerSampler::start(
        Arc::clone(mon),
        (cfg.window_s * 1000.0) as u64 + 100,
        cfg.nvml_interval_ms,
    )?;

    let t_end = Instant::now() + Duration::from_secs_f64(cfg.window_s);
    u_start.record(urgent_stream)?;
    launch_urgent_indexed(ctrl, workloads, regime, urgent_stream, Some(gemm_pair_idx))?;
    u_end.record(urgent_stream)?;

    let mut idle_spins: u32 = 0;
    while Instant::now() < t_end {
        for ev in &bg_events {
            if ev.query()? {
                bg_completed += 1;
                launch_bg_indexed(ctrl, workloads, regime, bg_stream, gemm_pair_idx)?;
                ev.record(bg_stream)?;
            }
        }

        if u_end.query()? {
            lat_ms.push(f64::from(u_start.elapsed_ms(&u_end)?));
            u_start.record(urgent_stream)?;
            launch_urgent_indexed(ctrl, workloads, regime, urgent_stream, Some(gemm_pair_idx))?;
            u_end.record(urgent_stream)?;
            idle_spins = 0;
        } else {
            // R3-BENCH-01: spin-poll without Windows 1 ms timer sleep.
            std::hint::spin_loop();
            idle_spins = idle_spins.wrapping_add(1);
            if idle_spins.is_multiple_of(64) {
                std::thread::yield_now();
            }
        }
    }

    let ew = sampler.stop()?;

    // Drain leftover in-flight work outside PowerSampler.
    ctrl.stream_synchronize(urgent_stream)?;
    ctrl.stream_synchronize(bg_stream)?;

    let (p50, p95, p99) = quantiles(&lat_ms);
    let sla_hits = lat_ms.iter().filter(|&&v| v <= solo.sla_ms).count();
    let sla_compliance_rate = if lat_ms.is_empty() {
        0.0
    } else {
        (sla_hits as f64) / (lat_ms.len() as f64)
    };

    let (urgent_work_per_op, bg_work_per_op, throughput_unit, throughput_scale, goodput_unit) =
        workloads.work_spec(regime);

    let dur = ew.duration_s.max(1e-6);
    let energy_j = ew.energy_j.max(1e-6);
    let bg_work = (bg_completed as f64) * bg_work_per_op;
    let raw_u_work = (lat_ms.len() as f64) * urgent_work_per_op;
    let sla_u_work = (sla_hits as f64) * urgent_work_per_op;

    Ok(TrialResult {
        regime: regime.as_str().to_string(),
        condition: pair.label.clone(),
        round_idx,
        urgent_sms: pair.urgent_sms,
        background_sms: pair.background_sms,
        bg_ring_depth: ring_depth,
        n_urgent_samples: lat_ms.len(),
        urgent_p50_ms: p50,
        urgent_p95_ms: p95,
        urgent_p99_ms: p99,
        urgent_p50_kcycles: p50 * ew.mean_sm_clock_mhz,
        urgent_p99_kcycles: p99 * ew.mean_sm_clock_mhz,
        sla_ms: solo.sla_ms,
        sla_compliance_rate,
        urgent_ops_s: (lat_ms.len() as f64) / dur,
        bg_ops_s: (bg_completed as f64) / dur,
        total_ops_s: ((lat_ms.len() + bg_completed) as f64) / dur,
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
        power_limit_w,
        mean_temp_c: ew.mean_temp_c,
        mean_sm_clock_mhz: ew.mean_sm_clock_mhz,
        mean_gpu_util_pct: ew.mean_gpu_util_pct,
        mean_mem_util_pct: ew.mean_mem_util_pct,
        thermal_throttle_frac: ew.thermal_throttle_frac,
        power_throttle_frac: ew.power_throttle_frac,
        eta_cw: (sla_hits as f64) / energy_j,
        raw_goodput_per_j: (bg_work + raw_u_work) / energy_j,
        sla_goodput_per_j: (bg_work + sla_u_work) / energy_j,
        goodput_unit: goodput_unit.to_string(),
        urgent_latencies_ms: lat_ms,
    })
}

fn launch_urgent_indexed(
    ctrl: &SiliconController,
    w: &mut RegimeWorkloads,
    regime: BenchRegime,
    stream: u64,
    gemm_pair_idx: Option<usize>,
) -> Result<()> {
    match regime {
        BenchRegime::ComputeBoundFma => ctrl.launch_urgent_reduce(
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
            let gemm = match gemm_pair_idx {
                Some(idx) => &w.pool_gemms[idx].urgent,
                None => &w.solo_gemm,
            };
            gemm.gemm_f16(
                stream,
                256,
                4096,
                4096,
                &w.gemm_u_a,
                &w.gemm_u_b,
                &w.gemm_u_c,
            )
        }
    }
}

fn launch_bg_indexed(
    ctrl: &SiliconController,
    w: &mut RegimeWorkloads,
    regime: BenchRegime,
    stream: u64,
    gemm_pair_idx: usize,
) -> Result<()> {
    match regime {
        BenchRegime::ComputeBoundFma => ctrl.launch_fma_compute(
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
        BenchRegime::Fp16Gemm => w.pool_gemms[gemm_pair_idx].bg.gemm_f16(
            stream,
            4096,
            4096,
            4096,
            &w.gemm_bg_a,
            &w.gemm_bg_b,
            &w.gemm_bg_c,
        ),
    }
}

fn aggregate(
    trials: &[TrialResult],
    solos: &BTreeMap<String, SoloBaseline>,
    seed: u64,
) -> (
    BTreeMap<String, BTreeMap<String, ConditionSummary>>,
    BTreeMap<String, BTreeMap<String, PairedAbbaSummary>>,
) {
    let mut grouped: BTreeMap<String, BTreeMap<String, Vec<&TrialResult>>> = BTreeMap::new();
    for t in trials {
        grouped
            .entry(t.regime.clone())
            .or_default()
            .entry(t.condition.clone())
            .or_default()
            .push(t);
    }

    let mut summary: BTreeMap<String, BTreeMap<String, ConditionSummary>> = BTreeMap::new();
    let mut paired_abba: BTreeMap<String, BTreeMap<String, PairedAbbaSummary>> = BTreeMap::new();

    for (r_idx, (regime, conds)) in grouped.iter().enumerate() {
        let solo = &solos[regime];
        let mut cond_map = BTreeMap::new();

        for (c_idx, (cond, rows)) in conds.iter().enumerate() {
            let total_samples: usize = rows.iter().map(|r| r.n_urgent_samples).sum();
            let mut pooled_lats = Vec::with_capacity(total_samples);
            for r in rows {
                pooled_lats.extend_from_slice(&r.urgent_latencies_ms);
            }

            let (p50_ms, p95_ms, p99_ms) = quantiles(&pooled_lats);
            let p99_ci = bootstrap_ci95_quantile(
                &pooled_lats,
                99.0,
                seed ^ ((r_idx as u64) << 16) ^ (c_idx as u64),
            );
            let total_energy_j: f64 = rows.iter().map(|r| r.energy_j).sum();
            let eta_ci = bootstrap_ci95_sla_eta(
                rows,
                solo.sla_ms,
                seed ^ 0x9E37_79B9 ^ ((r_idx as u64) << 16) ^ (c_idx as u64),
            );

            let sla_hits_total: usize = pooled_lats.iter().filter(|&&v| v <= solo.sla_ms).count();
            let sla_compliance_rate = if pooled_lats.is_empty() {
                0.0
            } else {
                (sla_hits_total as f64) / (pooled_lats.len() as f64)
            };
            let pooled_eta_cw = if total_energy_j > 0.0 {
                (sla_hits_total as f64) / total_energy_j
            } else {
                0.0
            };

            let mut sources: Vec<String> =
                rows.iter().map(|r| r.energy_source.clone()).collect();
            sources.sort();
            sources.dedup();

            let collect = |f: fn(&TrialResult) -> f64| -> Vec<f64> {
                rows.iter().map(|r| f(r)).collect()
            };

            cond_map.insert(
                cond.clone(),
                ConditionSummary {
                    n_trials: rows.len(),
                    total_urgent_samples: total_samples,
                    urgent_sms: rows[0].urgent_sms,
                    background_sms: rows[0].background_sms,
                    solo_p50_ms: solo.solo_p50_ms,
                    sla_ms: solo.sla_ms,
                    urgent_p50_ms: p50_ms,
                    urgent_p95_ms: p95_ms,
                    urgent_p99_ms: p99_ms,
                    urgent_p99_ci95: p99_ci,
                    urgent_p50_kcycles: median(&collect(|r| r.urgent_p50_kcycles)),
                    urgent_p99_kcycles: median(&collect(|r| r.urgent_p99_kcycles)),
                    sla_compliance_rate,
                    urgent_ops_s: median(&collect(|r| r.urgent_ops_s)),
                    bg_ops_s: median(&collect(|r| r.bg_ops_s)),
                    total_ops_s: median(&collect(|r| r.total_ops_s)),
                    bg_throughput: median(&collect(|r| r.bg_throughput)),
                    bg_throughput_unit: rows[0].bg_throughput_unit.clone(),
                    mean_power_w: median(&collect(|r| r.mean_power_w)),
                    mean_temp_c: median(&collect(|r| r.mean_temp_c)),
                    mean_sm_clock_mhz: median(&collect(|r| r.mean_sm_clock_mhz)),
                    mean_mem_util_pct: median(&collect(|r| r.mean_mem_util_pct)),
                    power_throttle_frac: median(&collect(|r| r.power_throttle_frac)),
                    eta_cw: pooled_eta_cw,
                    eta_cw_ci95: eta_ci,
                    raw_goodput_per_j: median(&collect(|r| r.raw_goodput_per_j)),
                    sla_goodput_per_j: median(&collect(|r| r.sla_goodput_per_j)),
                    goodput_unit: rows[0].goodput_unit.clone(),
                    energy_sources: sources,
                },
            );
        }
        summary.insert(regime.clone(), cond_map);

        // Paired ABBA deltas against "unpartitioned" matched by round_idx.
        if let Some(base_rows) = conds.get("unpartitioned") {
            let base_by_round: BTreeMap<usize, &TrialResult> =
                base_rows.iter().map(|r| (r.round_idx, *r)).collect();
            let mut regime_paired = BTreeMap::new();
            for (cond, rows) in conds {
                if cond == "unpartitioned" {
                    continue;
                }
                let mut d_p50 = Vec::new();
                let mut d_p99 = Vec::new();
                let mut r_p50_cyc = Vec::new();
                let mut r_p99_cyc = Vec::new();
                let mut d_eta = Vec::new();
                for row in rows {
                    if let Some(base) = base_by_round.get(&row.round_idx) {
                        d_p50.push(row.urgent_p50_ms - base.urgent_p50_ms);
                        d_p99.push(row.urgent_p99_ms - base.urgent_p99_ms);
                        if base.urgent_p50_kcycles > 0.0 {
                            r_p50_cyc.push(row.urgent_p50_kcycles / base.urgent_p50_kcycles);
                        }
                        if base.urgent_p99_kcycles > 0.0 {
                            r_p99_cyc.push(row.urgent_p99_kcycles / base.urgent_p99_kcycles);
                        }
                        d_eta.push(row.eta_cw - base.eta_cw);
                    }
                }
                regime_paired.insert(
                    cond.clone(),
                    PairedAbbaSummary {
                        condition: cond.clone(),
                        p50_delta_ms: paired_stats(&d_p50),
                        p99_delta_ms: paired_stats(&d_p99),
                        p50_kcycles_ratio: paired_stats(&r_p50_cyc),
                        p99_kcycles_ratio: paired_stats(&r_p99_cyc),
                        eta_cw_delta: paired_stats(&d_eta),
                    },
                );
            }
            paired_abba.insert(regime.clone(), regime_paired);
        }
    }

    (summary, paired_abba)
}

/// Runs the full steady-state ABBA-interleaved RTX 5080 benchmark and writes JSON if configured.
pub fn run_benchmark(cfg: &BenchConfig) -> Result<BenchmarkReport> {
    if cfg.rounds == 0 || !cfg.window_s.is_finite() || cfg.window_s <= 0.0 {
        return Err(CoreWeirError::Cuda {
            code: -1,
            message: "rounds must be >= 1 and window_s must be finite and positive".to_string(),
        });
    }
    if Duration::try_from_secs_f64(cfg.window_s).is_err() {
        return Err(CoreWeirError::Cuda {
            code: -1,
            message: format!("window_s out of Duration range: {}", cfg.window_s),
        });
    }
    if !cfg.warmup_s.is_finite()
        || cfg.warmup_s < 0.0
        || Duration::try_from_secs_f64(cfg.warmup_s).is_err()
    {
        return Err(CoreWeirError::Cuda {
            code: -1,
            message: format!(
                "warmup_s must be finite and non-negative, got {}",
                cfg.warmup_s
            ),
        });
    }
    if cfg.regimes.is_empty() {
        return Err(CoreWeirError::Cuda {
            code: -1,
            message: "At least one benchmark regime must be selected".to_string(),
        });
    }

    let ctrl = SiliconController::new(cfg.device_index)?;
    let mon = NvmlMonitor::new_shared(cfg.device_index as u32)?;
    let mut pool = GreenContextPool::new(&ctrl, &cfg.targets)?;

    let needs_gemm = cfg.regimes.contains(&BenchRegime::Fp16Gemm);
    let mut workloads = RegimeWorkloads::allocate(&ctrl, pool.len(), cfg.seed, needs_gemm)?;

    workloads.warmup_gpu(&ctrl, cfg.warmup_s)?;

    let mut solos = BTreeMap::new();
    for &regime in &cfg.regimes {
        let sb = measure_solo(&ctrl, &mut workloads, regime, &mon)?;
        solos.insert(regime.as_str().to_string(), sb);
    }

    let n_conds = pool.len();
    let mut trials = Vec::with_capacity(cfg.rounds * n_conds * cfg.regimes.len());
    for rnd in 0..cfg.rounds {
        let forward = rnd % 2 == 0;
        for step in 0..n_conds {
            let cond_idx = if forward { step } else { n_conds - 1 - step };
            let pair = pool.pair(cond_idx).clone();
            for &regime in &cfg.regimes {
                let solo = &solos[regime.as_str()];
                let tr = run_steady_state_trial(
                    &ctrl,
                    &mut workloads,
                    regime,
                    &pair,
                    cond_idx,
                    rnd,
                    solo,
                    &mon,
                    cfg,
                )?;
                trials.push(tr);
            }
        }
    }

    let (summary, paired_abba) = aggregate(&trials, &solos, cfg.seed);
    let mut sources_all: Vec<String> = trials.iter().map(|t| t.energy_source.clone()).collect();
    sources_all.sort();
    sources_all.dedup();

    let report = BenchmarkReport {
        device: ctrl.sm_info().clone(),
        rounds: cfg.rounds,
        window_s: cfg.window_s,
        bg_ring_depth: cfg.bg_ring_depth.max(1),
        pool_init_ms: pool.init_ms(),
        pool_labels: pool.labels().to_vec(),
        pool_warnings: pool.warnings().to_vec(),
        energy_sources_observed: sources_all,
        solos,
        summary,
        paired_abba,
        raw_trials: trials,
    };

    pool.close()?;

    if let Some(out_path) = &cfg.output_path {
        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let json = serde_json::to_string_pretty(&report)?;
        fs::write(out_path, json)?;
    }

    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_synthetic_trial(
        condition: &str,
        round_idx: usize,
        urgent_sms: i32,
        bg_sms: i32,
        energy_j: f64,
        sla_ms: f64,
        latencies: Vec<f64>,
    ) -> TrialResult {
        let (p50, p95, p99) = quantiles(&latencies);
        let hits = latencies.iter().filter(|&&v| v <= sla_ms).count();
        let n = latencies.len();
        TrialResult {
            regime: "compute_bound_fma".to_string(),
            condition: condition.to_string(),
            round_idx,
            urgent_sms,
            background_sms: bg_sms,
            bg_ring_depth: 2,
            n_urgent_samples: n,
            urgent_p50_ms: p50,
            urgent_p95_ms: p95,
            urgent_p99_ms: p99,
            urgent_p50_kcycles: p50 * 1300.0,
            urgent_p99_kcycles: p99 * 1300.0,
            sla_ms,
            sla_compliance_rate: (hits as f64) / (n as f64),
            urgent_ops_s: (n as f64) / 1.6,
            bg_ops_s: 100.0,
            total_ops_s: (n as f64) / 1.6 + 100.0,
            bg_completed_ops: 160,
            bg_throughput_unit: "TFLOP/s".to_string(),
            bg_throughput: 12.0,
            duration_s: 1.6,
            energy_j,
            hw_energy_j: Some(energy_j),
            hw_energy_valid: true,
            trap_energy_j: energy_j,
            energy_source: "nvml_hardware_counter".to_string(),
            mean_power_w: energy_j / 1.6,
            power_limit_w: Some(55.0),
            mean_temp_c: 62.0,
            mean_sm_clock_mhz: 1300.0,
            mean_gpu_util_pct: 99.0,
            mean_mem_util_pct: 3.0,
            thermal_throttle_frac: 0.0,
            power_throttle_frac: 0.0,
            eta_cw: (hits as f64) / energy_j,
            raw_goodput_per_j: 20.0,
            sla_goodput_per_j: 18.0,
            goodput_unit: "GFLOP/J".to_string(),
            urgent_latencies_ms: latencies,
        }
    }

    #[test]
    fn aggregate_pooled_eta_cw_and_bootstrap_cis_cover_point_estimates() {
        let sla_ms = 0.062;
        let mut solos = BTreeMap::new();
        solos.insert(
            "compute_bound_fma".to_string(),
            SoloBaseline {
                regime: "compute_bound_fma".to_string(),
                solo_p50_ms: 0.020,
                solo_p95_ms: 0.041,
                solo_p99_ms: 0.055,
                sla_ms,
                mean_sm_clock_mhz: 1300.0,
            },
        );

        let energies_base = [74.0, 77.5, 75.2, 79.0];
        let energies_part = [73.5, 76.0, 78.2, 74.8];
        let mut trials = Vec::new();
        let mut total_part_hits = 0usize;
        let mut total_part_energy = 0.0;

        for rnd in 0..4 {
            let base_lats: Vec<f64> = (0..120)
                .map(|i| 0.055 + ((i + rnd * 3) % 40) as f64 * 0.004)
                .collect();
            let part_lats: Vec<f64> = (0..200)
                .map(|i| 0.020 + ((i + rnd * 5) % 50) as f64 * 0.0012)
                .collect();
            total_part_hits += part_lats.iter().filter(|&&v| v <= sla_ms).count();
            total_part_energy += energies_part[rnd];

            trials.push(make_synthetic_trial(
                "unpartitioned",
                rnd,
                60,
                60,
                energies_base[rnd],
                sla_ms,
                base_lats,
            ));
            trials.push(make_synthetic_trial(
                "green_16u_44b",
                rnd,
                16,
                44,
                energies_part[rnd],
                sla_ms,
                part_lats,
            ));
        }

        let (summary, paired) = aggregate(&trials, &solos, 20_261_204);
        let cell_base = &summary["compute_bound_fma"]["unpartitioned"];
        let cell_part = &summary["compute_bound_fma"]["green_16u_44b"];

        let expected_pooled_eta = (total_part_hits as f64) / total_part_energy;
        assert!((cell_part.eta_cw - expected_pooled_eta).abs() < 1e-12);

        for cell in [cell_base, cell_part] {
            assert!(
                cell.eta_cw_ci95[0] <= cell.eta_cw && cell.eta_cw <= cell.eta_cw_ci95[1],
                "eta_cw={} outside ci={:?}",
                cell.eta_cw,
                cell.eta_cw_ci95
            );
            assert!(
                cell.urgent_p99_ci95[0] <= cell.urgent_p99_ms
                    && cell.urgent_p99_ms <= cell.urgent_p99_ci95[1],
                "p99={} outside ci={:?}",
                cell.urgent_p99_ms,
                cell.urgent_p99_ci95
            );
        }

        let p = &paired["compute_bound_fma"]["green_16u_44b"];
        assert_eq!(p.p99_delta_ms.n_rounds, 4);
        assert!(p.p99_delta_ms.median < 0.0);
        assert!(p.eta_cw_delta.median > 0.0);
    }
}
