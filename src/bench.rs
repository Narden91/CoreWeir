//! Steady-state ABBA-interleaved NVIDIA silicon benchmark engine (`sm_120` verified).
//!
//! Controls against laptop GPU measurement confounders and closed-loop metric distortion:
//! 1. **Sub-capacity open-loop fixed-rate urgent arrivals (default):** A deterministic arrival
//!    timestamp vector `(arrival_s, sub_regime)` is pre-registered from the isolated solo baseline
//!    (per sub-regime inside `phase_shift_mixed`) and shared identically across all conditions
//!    (`unpartitioned`, static Green Context splits, and `adaptive_roofline`). Completed urgent
//!    ops record pure GPU-side execution time (`cudaEventElapsedTime`) plus open-loop queueing
//!    delay (`response_ms = queue_delay_ms + gpu_exec_ms`). Uncompleted arrivals still in flight
//!    or queued at `t_end` are NOT censored: they are included with lower-bound latency
//!    `(window_ms - arrival_ms).max(0.0)` in `p50`/`p95`/`p99` and bootstrap CIs, counted as SLA
//!    misses, and reflected in `completion_rate = completed / offered`.
//! 2. **Bounded background ring (`bg_ring_depth = 2`):** Keeps urgent and background streams
//!    overlapping across the full timed window with minimal end-of-window truncation bias.
//! 3. **Tight `CudaEvent::query()` spin-yield polling (`R3-BENCH-01`):** Avoids 1 ms Windows OS
//!    timer sleeps while keeping every kernel timed on the GPU timeline.
//! 4. **Loaded-clock solo baselines & GPU-only clock-normalized SLAs:** Bursts solo kernels
//!    back-to-back after active clock warmup so Dynamic Boost stays in an active P-state.
//!    Compute- and tensor-bound samples clock-normalize ONLY GPU execution time:
//!    `queue_delay_ms + gpu_exec_ms * (trial_sm_clock_mhz / solo_sm_clock_mhz) <= solo_sla_ms`
//!    (never scaling wall-clock `queue_delay_ms` by SM clock). Memory-bandwidth-bound samples
//!    evaluate wall-clock `queue_delay_ms + gpu_exec_ms <= solo_sla_ms` because DRAM latency
//!    tracks memory clock, not SM clock. `phase_shift_mixed` tags every sample with its active
//!    sub-regime and divides sub-regime SLA compliance by offered arrivals in that sub-regime.
//! 5. **Honest reporting & statistical inference:** `eta_cw` (`sla_hits / energy_j`) is always
//!    reported under identical offered arrival rate alongside `bg_throughput`,
//!    `bg_throughput_retention_pct`, and `sla_goodput_per_j` (never interpreted as raw board
//!    power reduction when power stays flat). `urgent_p99_ci95` and `eta_cw_ci95` use a two-stage
//!    round + contiguous-block bootstrap to account for temporal autocorrelation. Paired ABBA
//!    deltas report exact Student-$t_{0.975, n-1}$ 95% confidence intervals vs `"unpartitioned"`
//!    AND (for `phase_shift_mixed`) vs every static Green Context split, highlighting a
//!    pre-registered primary static split (`preregistered_static_split`, widest split in pool).

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use rand::rngs::ChaCha8Rng;
use rand::{RngExt, SeedableRng};
use serde::{Deserialize, Serialize};

use crate::backend::{PartitionCapability, PartitionProfile};
use crate::controller::{CanaryPool, GreenContextPool};
use crate::error::{CoreWeirError, Result};
use crate::nvml::{NvmlMonitor, PowerSampler};
use crate::roofline::{
    CbfAction, CbfAdmissionGate, RooflineConfig, RooflineEtaController, RooflineObservation,
};
use crate::silicon::{
    evaluate_nway_split_safety, CublasGemm, CudaBuffer, CudaEvent, CudaStream, DeviceSmInfo,
    SiliconController, StreamRef,
};

/// Condition label used by the live roofline controller inside `phase_shift_mixed`.
pub const ADAPTIVE_ROOFLINE_LABEL: &str = "adaptive_roofline";

fn default_open_loop() -> bool {
    true
}

/// Two-sided 95% Student-t critical value `t_{0.975, df}` (exact to 6 decimals for `df <= 30`).
fn student_t_975(df: usize) -> f64 {
    const TABLE: [f64; 30] = [
        12.706_205, // df = 1
        4.302_653,  // df = 2
        3.182_446,  // df = 3 (n = 4 rounds)
        2.776_445,  // df = 4
        2.570_582,  // df = 5
        2.446_912,  // df = 6
        2.364_624,  // df = 7
        2.306_004,  // df = 8
        2.262_157,  // df = 9
        2.228_139,  // df = 10
        2.200_985,  // df = 11
        2.178_813,  // df = 12
        2.160_369,  // df = 13
        2.144_787,  // df = 14
        2.131_450,  // df = 15
        2.119_905,  // df = 16
        2.109_816,  // df = 17
        2.100_922,  // df = 18
        2.093_024,  // df = 19
        2.085_963,  // df = 20
        2.079_614,  // df = 21
        2.073_873,  // df = 22
        2.068_658,  // df = 23
        2.063_899,  // df = 24
        2.059_539,  // df = 25
        2.055_529,  // df = 26
        2.051_831,  // df = 27
        2.048_407,  // df = 28
        2.045_230,  // df = 29
        2.042_272,  // df = 30
    ];
    if df == 0 {
        0.0
    } else if df <= TABLE.len() {
        TABLE[df - 1]
    } else {
        // Cornish-Fisher expansion around z_{0.975} = 1.9599639845 (accurate to <1e-6 for df > 30).
        let z = 1.959_963_984_5_f64;
        let v = df as f64;
        let z2 = z * z;
        let z3 = z2 * z;
        let z5 = z3 * z2;
        z + (z3 + z) / (4.0 * v) + (5.0 * z5 + 16.0 * z3 + 3.0 * z) / (96.0 * v * v)
    }
}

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
    /// Deterministic 3-phase steady-state window: 35% FMA -> 30% 384 MiB Triad -> 35% FMA.
    PhaseShiftMixed,
}

impl BenchRegime {
    /// Canonical string identifier matching JSON output and CLI `--regimes`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::ComputeBoundFma => "compute_bound_fma",
            Self::MemoryBoundTriad => "memory_bound_triad",
            Self::Fp16Gemm => "fp16_gemm",
            Self::PhaseShiftMixed => "phase_shift_mixed",
        }
    }

    /// Parses a regime identifier (`compute_bound_fma`, `memory_bound_triad`, `fp16_gemm`, `phase_shift_mixed`).
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim() {
            "compute_bound_fma" => Ok(Self::ComputeBoundFma),
            "memory_bound_triad" => Ok(Self::MemoryBoundTriad),
            "fp16_gemm" => Ok(Self::Fp16Gemm),
            "phase_shift_mixed" => Ok(Self::PhaseShiftMixed),
            other => Err(CoreWeirError::Cuda {
                code: -1,
                message: format!(
                    "Unknown regime '{other}' (expected compute_bound_fma, memory_bound_triad, fp16_gemm, or phase_shift_mixed)"
                ),
            }),
        }
    }

    /// Returns `true` when this regime scales primarily with SM clock (use `sla_kcycles`).
    #[inline]
    fn uses_sm_clock_normalized_sla(self) -> bool {
        !matches!(self, Self::MemoryBoundTriad)
    }
}

/// Resolves the active sub-regime at `elapsed_s` within a window of length `window_s`.
///
/// For [`BenchRegime::PhaseShiftMixed`], runs 35% `ComputeBoundFma`, 30% `MemoryBoundTriad`,
/// and 35% `ComputeBoundFma`.
#[inline]
fn phase_sub_regime(regime: BenchRegime, elapsed_s: f64, window_s: f64) -> BenchRegime {
    if regime != BenchRegime::PhaseShiftMixed {
        return regime;
    }
    let frac = if window_s > 0.0 {
        elapsed_s / window_s
    } else {
        0.0
    };
    if (0.35..0.65).contains(&frac) {
        BenchRegime::MemoryBoundTriad
    } else {
        BenchRegime::ComputeBoundFma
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
    /// Regimes to execute (default the three single-phase regimes for backward compatibility).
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
    /// Use open-loop fixed-rate urgent arrivals identical across all conditions (default `true`).
    #[serde(default = "default_open_loop")]
    pub open_loop: bool,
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
            open_loop: true,
        }
    }
}

/// Isolated loaded-clock solo baseline latency, derived SLA, and open-loop arrival period.
///
/// ### SLA Rule
/// - Nominal `sla_ms = max(2.5 * solo_p50_ms, 1.5 * solo_p95_ms)` measured in back-to-back
///   loaded-clock bursts.
/// - For SM-clock-scaled regimes (`compute_bound_fma`, `fp16_gemm`), each completed sample passes
///   SLA when `queue_delay_ms + gpu_exec_ms * (trial_sm_clock_mhz / solo_sm_clock_mhz) <= sla_ms`,
///   clock-normalizing ONLY GPU execution time (never scaling wall-clock queueing delay).
/// - For `memory_bound_triad`, each completed sample passes SLA when
///   `queue_delay_ms + gpu_exec_ms <= sla_ms`, since DRAM bandwidth tracks memory clock.
/// - For `phase_shift_mixed`, each arrival is tagged with its active sub-regime and checked
///   against that sub-regime's own entry in `sub_regime_sla_ms` / `sub_regime_sm_clock_mhz`.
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
    /// Mean SM clock during loaded-clock solo burst (MHz).
    pub mean_sm_clock_mhz: f64,
    /// Clock-normalized SLA budget (`sla_ms * mean_sm_clock_mhz`).
    #[serde(default)]
    pub sla_kcycles: f64,
    /// Fixed open-loop urgent inter-arrival period derived strictly from solo latency (ms).
    /// For `phase_shift_mixed`, reports the effective mean period across the 3-phase schedule.
    #[serde(default)]
    pub target_period_ms: f64,
    /// Per-sub-regime wall-clock SLA (ms), populated for `phase_shift_mixed`.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub sub_regime_sla_ms: BTreeMap<String, f64>,
    /// Per-sub-regime clock-normalized SLA (kCycles), populated for `phase_shift_mixed`.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub sub_regime_sla_kcycles: BTreeMap<String, f64>,
    /// Per-sub-regime loaded solo SM clock (MHz), populated for `phase_shift_mixed`.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub sub_regime_sm_clock_mhz: BTreeMap<String, f64>,
    /// Per-sub-regime pre-registered inter-arrival period (ms), populated for `phase_shift_mixed`.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub sub_regime_target_period_ms: BTreeMap<String, f64>,
}

impl SoloBaseline {
    /// Evaluates whether a completed urgent sample meets its sub-regime SLA.
    ///
    /// For compute/tensor sub-regimes, scales ONLY `gpu_exec_ms` by
    /// `trial_sm_clock_mhz / solo_sm_clock_mhz`, leaving `queue_delay_ms` in wall-clock ms.
    fn sample_meets_sla(
        &self,
        sub_regime: BenchRegime,
        queue_delay_ms: f64,
        gpu_exec_ms: f64,
        trial_sm_clock_mhz: f64,
    ) -> bool {
        let key = sub_regime.as_str();
        let base_sla_ms = self.sub_regime_sla_ms.get(key).copied().unwrap_or(self.sla_ms);
        let solo_clk = self
            .sub_regime_sm_clock_mhz
            .get(key)
            .copied()
            .unwrap_or(self.mean_sm_clock_mhz);
        let norm_gpu_ms = if sub_regime.uses_sm_clock_normalized_sla()
            && solo_clk > 0.0
            && trial_sm_clock_mhz > 0.0
        {
            gpu_exec_ms * (trial_sm_clock_mhz / solo_clk)
        } else {
            gpu_exec_ms
        };
        queue_delay_ms + norm_gpu_ms <= base_sla_ms
    }
}

#[derive(Debug, Clone, Copy)]
struct UrgentSample {
    /// Total response latency (completed `queue + gpu`, or uncensored lower bound `window_ms - arrival_ms`).
    response_ms: f64,
    /// Pure GPU-side `cudaEventElapsedTime` (`None` for arrivals still in flight or queued at `t_end`).
    gpu_exec_ms: Option<f64>,
    sub_regime: BenchRegime,
    sla_met: bool,
    completed: bool,
}

/// Metrics for a single steady-state co-location trial.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrialResult {
    /// Regime identifier.
    pub regime: String,
    /// Condition label (`"unpartitioned"`, `"green_Xu_Yb"`, or `"adaptive_roofline"`).
    pub condition: String,
    /// ABBA round index.
    pub round_idx: usize,
    /// Urgent SMs active in this trial (duration-weighted mean rounded for adaptive).
    pub urgent_sms: i32,
    /// Background SMs active in this trial (duration-weighted mean rounded for adaptive).
    pub background_sms: i32,
    /// Bounded background ring depth used during the window.
    pub bg_ring_depth: usize,
    /// Number of urgent samples completed inside the window.
    pub n_urgent_samples: usize,
    /// Total urgent requests scheduled inside the window (identical across conditions in open-loop).
    #[serde(default)]
    pub urgent_offered_samples: usize,
    /// Offered urgent arrival rate (`urgent_offered_samples / duration_s`).
    #[serde(default)]
    pub urgent_offered_ops_s: f64,
    /// Fraction of offered urgent arrivals completed before `t_end` (`n_urgent_samples / urgent_offered_samples`).
    #[serde(default)]
    pub completion_rate: f64,
    /// Uncensored urgent total response p50 latency in ms (includes lower-bound `window_ms - arrival_ms` for unserved arrivals).
    pub urgent_p50_ms: f64,
    /// Urgent total response p95 latency in ms.
    pub urgent_p95_ms: f64,
    /// Urgent total response p99 latency in ms.
    pub urgent_p99_ms: f64,
    /// Pure GPU-side `cudaEventElapsedTime` urgent p50 (ms, excluding open-loop queue delay).
    #[serde(default)]
    pub urgent_gpu_p50_ms: f64,
    /// Pure GPU-side `cudaEventElapsedTime` urgent p99 (ms, excluding open-loop queue delay).
    #[serde(default)]
    pub urgent_gpu_p99_ms: f64,
    /// Clock-normalized urgent response p50 (`p50_ms * mean_sm_clock_mhz`).
    pub urgent_p50_kcycles: f64,
    /// Clock-normalized urgent response p99 (`p99_ms * mean_sm_clock_mhz`).
    pub urgent_p99_kcycles: f64,
    /// Nominal regime latency SLA (ms).
    pub sla_ms: f64,
    /// Fraction of offered urgent arrivals meeting SLA (`sla_hits / max(offered, completed)`).
    pub sla_compliance_rate: f64,
    /// Completed urgent ops per second.
    pub urgent_ops_s: f64,
    /// Completed background ops per second.
    pub bg_ops_s: f64,
    /// Total completed ops (`urgent + bg`) per second.
    pub total_ops_s: f64,
    /// Background ops completed during the timed window.
    pub bg_completed_ops: usize,
    /// Background throughput unit (`"TFLOP/s"`, `"GB/s"`, or `"ops/s"`).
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
    /// SLA-compliant urgent completions per Joule under fixed offered arrival rate (`sla_hits / energy_j`).
    /// Always interpret alongside `bg_throughput`, `bg_throughput_retention_pct`, and `mean_power_w`
    /// rather than as raw board-power efficiency when power draw is nearly constant.
    pub eta_cw: f64,
    /// Raw total work (`bg_work + raw_urgent_work`) per Joule.
    pub raw_goodput_per_j: f64,
    /// SLA-compliant total work (`bg_work + sla_urgent_work`) per Joule.
    pub sla_goodput_per_j: f64,
    /// Work goodput unit (`"GFLOP/J"`, `"GB/J"`, or `"ops/J"`).
    pub goodput_unit: String,
    /// Number of mid-window O(1) Green Context switches executed (`Some` for `"adaptive_roofline"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adaptive_switches: Option<usize>,
    #[serde(skip)]
    samples: Vec<UrgentSample>,
}

/// Summary statistics for a scalar metric across paired ABBA rounds with Student-t 95% CI.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PairedDeltaStats {
    /// Number of paired rounds (`n`).
    pub n_rounds: usize,
    /// Median paired delta across rounds.
    pub median: f64,
    /// Mean paired delta across rounds.
    pub mean: f64,
    /// Standard error of the mean across rounds (`sample_sd / sqrt(n)`).
    pub se: f64,
    /// Lower bound of two-sided 95% Student-t CI (`mean - t_{0.975, n-1} * se`).
    #[serde(default)]
    pub ci95_low: f64,
    /// Upper bound of two-sided 95% Student-t CI (`mean + t_{0.975, n-1} * se`).
    #[serde(default)]
    pub ci95_high: f64,
}

/// Paired ABBA round comparison between a candidate condition and a reference condition.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PairedAbbaSummary {
    /// Condition label (for `paired_abba`: partitioned label vs `unpartitioned`;
    /// for `paired_abba_vs_static`: static split label compared under `adaptive - static`).
    pub condition: String,
    /// `candidate_p50_ms - reference_p50_ms` (< 0 means lower latency).
    pub p50_delta_ms: PairedDeltaStats,
    /// `candidate_p99_ms - reference_p99_ms` (< 0 means lower tail latency).
    pub p99_delta_ms: PairedDeltaStats,
    /// `candidate_p50_kcycles / reference_p50_kcycles` (< 1 means fewer SM cycles).
    pub p50_kcycles_ratio: PairedDeltaStats,
    /// `candidate_p99_kcycles / reference_p99_kcycles` (< 1 means fewer tail SM cycles).
    pub p99_kcycles_ratio: PairedDeltaStats,
    /// `candidate_eta_cw - reference_eta_cw` (> 0 means higher SLA-compliant urgent ops/J).
    pub eta_cw_delta: PairedDeltaStats,
    /// `candidate_sla_compliance - reference_sla_compliance` in `[-1, 1]` (> 0 means higher SLA rate).
    #[serde(default)]
    pub sla_compliance_delta: PairedDeltaStats,
    /// `(candidate_bg - reference_bg) / unpartitioned_bg * 100` in percentage points.
    #[serde(default)]
    pub bg_retention_delta: PairedDeltaStats,
}

/// Per-sub-regime tail latency and SLA compliance breakdown for `phase_shift_mixed`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SubRegimeStats {
    /// Completed urgent samples belonging to this sub-regime pooled across rounds (alias of `completed`).
    pub n_samples: usize,
    /// Total offered urgent arrivals scheduled in this sub-regime pooled across rounds.
    #[serde(default)]
    pub offered: usize,
    /// Completed urgent samples in this sub-regime pooled across rounds.
    #[serde(default)]
    pub completed: usize,
    /// Nominal sub-regime solo SLA (ms).
    pub sla_ms: f64,
    /// Sub-regime clock-normalized solo SLA (kCycles).
    pub sla_kcycles: f64,
    /// Uncensored pooled response p50 latency (ms).
    pub p50_ms: f64,
    /// Uncensored pooled response p99 latency (ms).
    pub p99_ms: f64,
    /// Fraction of **offered** sub-regime arrivals meeting that sub-regime's SLA (`sla_hits / offered`).
    pub sla_compliance_rate: f64,
}

/// Aggregated sample-level and trial-level metrics for `(regime, condition)`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConditionSummary {
    /// Number of trials (ABBA rounds) in this cell.
    pub n_trials: usize,
    /// Total completed urgent samples pooled across rounds.
    pub total_urgent_samples: usize,
    /// Urgent SM count (trial-median rounded for adaptive).
    pub urgent_sms: i32,
    /// Background SM count (trial-median rounded for adaptive).
    pub background_sms: i32,
    /// Solo p50 latency (ms).
    pub solo_p50_ms: f64,
    /// Nominal regime latency SLA (ms).
    pub sla_ms: f64,
    /// Trial-median offered urgent arrival rate (ops/s; identical across conditions in open-loop).
    #[serde(default)]
    pub urgent_offered_ops_s: f64,
    /// Pooled fraction of offered urgent arrivals completed before `t_end` (`total_completed / total_offered`).
    #[serde(default)]
    pub completion_rate: f64,
    /// Uncensored sample-level empirical response p50 across all offered arrivals (ms).
    pub urgent_p50_ms: f64,
    /// Sample-level empirical response p95 across all urgent samples (ms).
    pub urgent_p95_ms: f64,
    /// Sample-level empirical response p99 across all urgent samples (ms).
    pub urgent_p99_ms: f64,
    /// Two-stage round + contiguous-block 95% bootstrap CI on pooled response p99 (ms).
    pub urgent_p99_ci95: [f64; 2],
    /// Sample-level pure GPU `cudaEventElapsedTime` p50 (ms).
    #[serde(default)]
    pub urgent_gpu_p50_ms: f64,
    /// Sample-level pure GPU `cudaEventElapsedTime` p99 (ms).
    #[serde(default)]
    pub urgent_gpu_p99_ms: f64,
    /// Trial-median p50 clock-normalized kcycles.
    pub urgent_p50_kcycles: f64,
    /// Trial-median p99 clock-normalized kcycles.
    pub urgent_p99_kcycles: f64,
    /// Pooled urgent SLA compliance rate in `[0, 1]` over offered arrivals.
    pub sla_compliance_rate: f64,
    /// Trial-median completed urgent ops/s.
    pub urgent_ops_s: f64,
    /// Trial-median background ops/s.
    pub bg_ops_s: f64,
    /// Trial-median total ops/s.
    pub total_ops_s: f64,
    /// Trial-median background throughput.
    pub bg_throughput: f64,
    /// Background throughput retention relative to `"unpartitioned"` (%, `100.0` for unpartitioned).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bg_throughput_retention_pct: Option<f64>,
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
    /// Pooled SLA-compliant urgent completions per Joule under fixed offered rate (`total_sla_hits / total_energy_j`).
    pub eta_cw: f64,
    /// Two-stage round + contiguous-block 95% bootstrap CI on pooled `eta_cw`.
    pub eta_cw_ci95: [f64; 2],
    /// Trial-median raw total work goodput per J.
    pub raw_goodput_per_j: f64,
    /// Trial-median SLA total work goodput per J.
    pub sla_goodput_per_j: f64,
    /// Work goodput unit.
    pub goodput_unit: String,
    /// Energy source labels observed in this cell.
    pub energy_sources: Vec<String>,
    /// Trial-median mid-window partition switches (`Some` for `"adaptive_roofline"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adaptive_switches_median: Option<f64>,
    /// Per-sub-regime tail latency and SLA compliance breakdown (populated for `phase_shift_mixed`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub sub_regime_breakdown: BTreeMap<String, SubRegimeStats>,
}

/// Compact live verification report for a 3-way hardware Green Context `%smid` split.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NwaySplitProbeReport {
    /// Requested minimum SM counts per partition (e.g. `[8, 8, 44]`).
    pub requested_sms: Vec<i32>,
    /// Actual hardware SM counts allocated by CUDA for each partition.
    pub actual_sms: Vec<i32>,
    /// Distinct `%smid` counts observed under concurrent probe execution.
    pub observed_smid_counts: Vec<usize>,
    /// `true` iff all partitions reported pairwise disjoint `%smid` sets with zero migration.
    pub pairwise_disjoint: bool,
    /// `true` iff `observed_smid_counts[i] == actual_sms[i]` for every partition.
    pub exact_sm_coverage: bool,
    /// Wall-clock milliseconds spent allocating and probing the N-way split.
    pub probe_ms: f64,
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
    /// Urgent arrival schedule mode (`"open_loop_fixed_rate"` or `"closed_loop"`).
    #[serde(default)]
    pub arrival_mode: String,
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
    /// Pre-registered primary static split label (widest split in `pool_labels`, e.g. `"green_24u_36b"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preregistered_static_split: Option<String>,
    /// Paired ABBA deltas of `"adaptive_roofline"` minus each static split (`regime -> static_label`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub paired_abba_vs_static: BTreeMap<String, BTreeMap<String, PairedAbbaSummary>>,
    /// Raw per-trial records.
    pub raw_trials: Vec<TrialResult>,
    /// Optional live 3-way (`[8, 8, 44]`) Green Context `%smid` disjointness verification probe.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nway_split_probe: Option<NwaySplitProbeReport>,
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
    // Isolated canary probe buffers (never shared with urgent_stream or schedule)
    canary_fma_in: CudaBuffer,
    canary_fma_out: CudaBuffer,
    canary_mem_in: CudaBuffer,
    canary_mem_out: CudaBuffer,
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
            canary_fma_in,
            canary_fma_out,
            canary_mem_in,
            canary_mem_out,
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
            // Heterogeneous FMA + Triad window: report completed ops rather than summing FLOPs and bytes.
            BenchRegime::PhaseShiftMixed => (1.0, 1.0, "ops/s", 1.0, "ops/J"),
        }
    }

    fn warmup_gpu(&mut self, ctrl: &SiliconController, seconds: f64) -> Result<()> {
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
            self.solo_gemm.gemm_f16(
                sref,
                4096,
                4096,
                4096,
                &self.gemm_bg_a,
                &self.gemm_bg_b,
                &mut self.gemm_bg_c,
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

#[inline]
fn contiguous_block_len(series_len: usize) -> usize {
    if series_len <= 16 {
        series_len.max(1)
    } else {
        (series_len / 16).clamp(16, 128)
    }
}

/// Two-stage round + contiguous moving-block 95% bootstrap CI on empirical quantile `q`.
///
/// Resamples entire ABBA rounds in the outer stage and contiguous time blocks inside each round
/// in the inner stage, preserving temporal autocorrelation (Dynamic Boost clocks, phase order,
/// and overlapping background bursts).
fn block_bootstrap_ci95_quantile(rows: &[&TrialResult], q: f64, seed: u64) -> [f64; 2] {
    let total_n: usize = rows.iter().map(|r| r.samples.len()).sum();
    if rows.is_empty() || total_n == 0 {
        return [0.0, 0.0];
    }
    if total_n == 1 {
        let v = rows
            .iter()
            .find_map(|r| r.samples.first().map(|s| s.response_ms))
            .unwrap_or(0.0);
        return [v, v];
    }

    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let n_rounds = rows.len();
    let n_boot = 1000_usize;
    let mut sample = Vec::with_capacity(total_n + 128);
    let mut stats = Vec::with_capacity(n_boot);

    for _ in 0..n_boot {
        sample.clear();
        for _ in 0..n_rounds {
            let r = rows[rng.random_range(0..n_rounds)];
            let m = r.samples.len();
            if m == 0 {
                continue;
            }
            let blk = contiguous_block_len(m);
            let mut copied = 0usize;
            while copied < m {
                let start = if m > blk {
                    rng.random_range(0..=(m - blk))
                } else {
                    0
                };
                let take = blk.min(m - copied);
                for s in &r.samples[start..(start + take)] {
                    sample.push(s.response_ms);
                }
                copied += take;
            }
        }
        if sample.is_empty() {
            continue;
        }
        sample.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
        stats.push(percentile_sorted(&sample, q));
    }

    if stats.is_empty() {
        return [0.0, 0.0];
    }
    stats.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
    [
        percentile_sorted(&stats, 2.5),
        percentile_sorted(&stats, 97.5),
    ]
}

/// Two-stage round + contiguous moving-block 95% bootstrap CI on pooled `eta_cw = sla_hits / J`.
fn block_bootstrap_ci95_sla_eta(rows: &[&TrialResult], seed: u64) -> [f64; 2] {
    if rows.is_empty() {
        return [0.0, 0.0];
    }
    let total_energy: f64 = rows.iter().map(|r| r.energy_j).sum();
    let total_samples: usize = rows.iter().map(|r| r.samples.len()).sum();
    if total_energy <= 0.0 || total_samples == 0 {
        return [0.0, 0.0];
    }

    // Prefix sums of per-sample `sla_met` make each block draw O(1).
    let prefixes: Vec<Vec<usize>> = rows
        .iter()
        .map(|r| {
            let mut p = Vec::with_capacity(r.samples.len() + 1);
            p.push(0);
            let mut acc = 0usize;
            for s in &r.samples {
                if s.sla_met {
                    acc += 1;
                }
                p.push(acc);
            }
            p
        })
        .collect();

    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let n_rounds = rows.len();
    let n_boot = 1000_usize;
    let mut stats = Vec::with_capacity(n_boot);

    for _ in 0..n_boot {
        let mut boot_hits = 0usize;
        let mut boot_energy = 0.0_f64;
        for _ in 0..n_rounds {
            let r_idx = rng.random_range(0..n_rounds);
            let r = rows[r_idx];
            boot_energy += r.energy_j;
            let m = r.samples.len();
            if m == 0 {
                continue;
            }
            let pref = &prefixes[r_idx];
            let blk = contiguous_block_len(m);
            let mut copied = 0usize;
            while copied < m {
                let start = if m > blk {
                    rng.random_range(0..=(m - blk))
                } else {
                    0
                };
                let take = blk.min(m - copied);
                boot_hits += pref[start + take] - pref[start];
                copied += take;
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
            ci95_low: 0.0,
            ci95_high: 0.0,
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
    let half_width = if n > 1 {
        student_t_975(n - 1) * se
    } else {
        0.0
    };
    PairedDeltaStats {
        n_rounds: n,
        median: median(values),
        mean,
        se,
        ci95_low: mean - half_width,
        ci95_high: mean + half_width,
    }
}

/// Pre-registered sub-capacity inter-arrival period (ms) derived strictly from isolated solo latency.
///
/// Targets ~0.6–0.7x of co-running isolated service capacity so partitioned runs stay in steady state
/// rather than measuring runaway backlog drain across the timed window.
fn derive_target_period_ms(regime: BenchRegime, solo_p50_ms: f64, solo_p95_ms: f64) -> f64 {
    match regime {
        BenchRegime::ComputeBoundFma => (6.0 * solo_p50_ms).max(3.0 * solo_p95_ms).max(0.25),
        BenchRegime::Fp16Gemm => (12.0 * solo_p50_ms).max(6.0 * solo_p95_ms).max(3.5),
        BenchRegime::MemoryBoundTriad => (40.0 * solo_p50_ms).max(20.0 * solo_p95_ms).max(2.5),
        BenchRegime::PhaseShiftMixed => (6.0 * solo_p50_ms).max(3.0 * solo_p95_ms).max(0.35),
    }
}

/// Builds the exact deterministic `(arrival_offset_s, sub_regime)` vector shared identically by
/// `unpartitioned`, every static split, and `adaptive_roofline` inside a timed window.
fn build_arrival_schedule(
    regime: BenchRegime,
    window_s: f64,
    solo: &SoloBaseline,
) -> Vec<(f64, BenchRegime)> {
    if !window_s.is_finite() || window_s <= 0.0 {
        return Vec::new();
    }
    if regime != BenchRegime::PhaseShiftMixed {
        let period_s = (solo.target_period_ms / 1000.0).max(1e-5);
        let cap = ((window_s / period_s).ceil() as usize).max(1);
        let mut sched = Vec::with_capacity(cap);
        let mut k = 0usize;
        loop {
            let t_s = (k as f64) * period_s;
            if t_s + 1e-12 >= window_s {
                break;
            }
            sched.push((t_s, regime));
            k += 1;
        }
        return sched;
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

/// Measures isolated solo urgent kernel latencies in back-to-back GPU bursts after active clock
/// ramp warmup so Dynamic Boost remains in a loaded P-state rather than idling at ~465 MHz.
fn measure_single_solo(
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

    let (p50, p95, p99) = quantiles(&lats);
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

fn compose_phase_shift_solo(fma: &SoloBaseline, triad: &SoloBaseline) -> SoloBaseline {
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

#[allow(clippy::too_many_arguments)]
fn finalize_trial(
    regime: BenchRegime,
    condition: String,
    round_idx: usize,
    urgent_sms: i32,
    background_sms: i32,
    ring_depth: usize,
    window_s: f64,
    mut completed_raw: Vec<(f64, f64, BenchRegime)>,
    uncompleted_arrivals: &[(f64, BenchRegime)],
    bg_completed: usize,
    ew: crate::nvml::EnergyWindow,
    power_limit_w: Option<f64>,
    solo: &SoloBaseline,
    workloads: &RegimeWorkloads,
    adaptive_switches: Option<usize>,
) -> TrialResult {
    let trial_clk = ew.mean_sm_clock_mhz;
    let completed_count = completed_raw.len();
    let total_offered = completed_count + uncompleted_arrivals.len();
    let window_ms = window_s * 1000.0;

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

    let (p50, p95, p99) = quantiles(&resp_lats);
    let (gpu_p50, _, gpu_p99) = quantiles(&gpu_lats);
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
        workloads.work_spec(regime);

    let dur = ew.duration_s.max(1e-6);
    let energy_j = ew.energy_j.max(1e-6);
    let bg_work = (bg_completed as f64) * bg_work_per_op;
    let raw_u_work = (completed_count as f64) * urgent_work_per_op;
    let sla_u_work = (sla_hits as f64) * urgent_work_per_op;

    TrialResult {
        regime: regime.as_str().to_string(),
        condition,
        round_idx,
        urgent_sms,
        background_sms,
        bg_ring_depth: ring_depth,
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
        power_limit_w,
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
        adaptive_switches,
        samples,
    }
}

#[allow(clippy::too_many_arguments)]
fn run_steady_state_trial(
    ctrl: &SiliconController,
    workloads: &mut RegimeWorkloads,
    regime: BenchRegime,
    pool: &GreenContextPool,
    cond_idx: usize,
    round_idx: usize,
    solo: &SoloBaseline,
    schedule: &[(f64, BenchRegime)],
    mon: &Arc<NvmlMonitor>,
    cfg: &BenchConfig,
) -> Result<TrialResult> {
    let pair_meta = pool.pair(cond_idx).clone();
    let (urgent_stream, bg_stream) = pool.stream_refs(cond_idx)?;

    for i in 0..cfg.warmup_ops {
        let sub = if regime == BenchRegime::PhaseShiftMixed && i % 2 == 1 {
            BenchRegime::MemoryBoundTriad
        } else if regime == BenchRegime::PhaseShiftMixed {
            BenchRegime::ComputeBoundFma
        } else {
            regime
        };
        launch_bg_indexed(ctrl, workloads, sub, bg_stream, cond_idx)?;
        launch_urgent_indexed(ctrl, workloads, sub, urgent_stream, Some(cond_idx))?;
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

    let init_sub = phase_sub_regime(regime, 0.0, cfg.window_s);
    for ev in &bg_events {
        launch_bg_indexed(ctrl, workloads, init_sub, bg_stream, cond_idx)?;
        ev.record(bg_stream)?;
    }

    let cap_hint = if cfg.open_loop {
        schedule.len().max(256)
    } else {
        16_384
    };
    // Stores `(queue_delay_ms, gpu_exec_ms, sub_regime)` for each completed arrival.
    let mut completed_raw: Vec<(f64, f64, BenchRegime)> = Vec::with_capacity(cap_hint);
    let mut bg_completed: usize = 0;
    let power_limit_w = mon.snapshot()?.power_limit_w;

    let sampler = PowerSampler::start(
        Arc::clone(mon),
        (cfg.window_s * 1000.0) as u64 + 100,
        cfg.nvml_interval_ms,
    )?;

    let t_start = Instant::now();
    let t_end = t_start + Duration::from_secs_f64(cfg.window_s);

    // `(arrival_s, queue_delay_ms, launched_sub)` for the single active urgent launch.
    let mut in_flight: Option<(f64, f64, BenchRegime)> = None;
    let mut arrival_idx: usize = 0;

    if !cfg.open_loop || !schedule.is_empty() {
        let (first_s, first_sub) = if cfg.open_loop {
            schedule[0]
        } else {
            (0.0, init_sub)
        };
        if first_s <= 0.0 {
            u_start.record(urgent_stream)?;
            launch_urgent_indexed(ctrl, workloads, first_sub, urgent_stream, Some(cond_idx))?;
            u_end.record(urgent_stream)?;
            in_flight = Some((first_s, 0.0, first_sub));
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
        let bg_sub = phase_sub_regime(regime, elapsed_s, cfg.window_s);

        let mut progressed = false;
        for ev in &bg_events {
            if ev.query()? {
                bg_completed += 1;
                launch_bg_indexed(ctrl, workloads, bg_sub, bg_stream, cond_idx)?;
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
            let launch_info = if cfg.open_loop {
                schedule.get(arrival_idx).and_then(|&(sched_s, u_sub)| {
                    if elapsed_s >= sched_s {
                        Some((sched_s, (elapsed_s - sched_s) * 1000.0, u_sub))
                    } else {
                        None
                    }
                })
            } else {
                Some((elapsed_s, 0.0, bg_sub))
            };
            if let Some((sched_s, q_ms, u_sub)) = launch_info {
                u_start.record(urgent_stream)?;
                launch_urgent_indexed(ctrl, workloads, u_sub, urgent_stream, Some(cond_idx))?;
                u_end.record(urgent_stream)?;
                in_flight = Some((sched_s, q_ms, u_sub));
                arrival_idx += 1;
                progressed = true;
            }
        }

        if progressed {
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

    // Drain leftover in-flight work before stopping PowerSampler so trailing kernel energy is captured.
    ctrl.stream_synchronize(urgent_stream)?;
    ctrl.stream_synchronize(bg_stream)?;
    let ew = sampler.stop()?;

    let mut uncompleted = Vec::new();
    if cfg.open_loop {
        if let Some((sched_s, _q_ms, sub)) = in_flight {
            uncompleted.push((sched_s, sub));
        }
        if arrival_idx < schedule.len() {
            uncompleted.extend_from_slice(&schedule[arrival_idx..]);
        }
        debug_assert_eq!(completed_raw.len() + uncompleted.len(), schedule.len());
    }

    Ok(finalize_trial(
        regime,
        pair_meta.label,
        round_idx,
        pair_meta.urgent_sms,
        pair_meta.background_sms,
        ring_depth,
        cfg.window_s,
        completed_raw,
        &uncompleted,
        bg_completed,
        ew,
        power_limit_w,
        solo,
        workloads,
        None,
    ))
}

fn estimate_sub_window_energy_j(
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

#[allow(clippy::too_many_arguments)]
fn run_adaptive_phase_shift_trial(
    ctrl: &SiliconController,
    workloads: &mut RegimeWorkloads,
    pool: &GreenContextPool,
    round_idx: usize,
    solo: &SoloBaseline,
    schedule: &[(f64, BenchRegime)],
    mon: &Arc<NvmlMonitor>,
    cfg: &BenchConfig,
) -> Result<TrialResult> {
    let n_profiles = pool.len();
    let mut profiles = Vec::with_capacity(n_profiles);
    for idx in 0..n_profiles {
        let pair = pool.pair(idx);
        let u = pair.urgent_sms.max(0) as u32;
        let b = pair.background_sms.max(0) as u32;
        profiles.push(PartitionProfile {
            index: idx,
            label: pair.label.clone(),
            compute_units_per_class: vec![u, b],
            urgent_units: u,
            background_units: b,
            is_partitioned: pair.is_partitioned,
            capability: PartitionCapability::HardwareGreenContext,
            urgent_stream: pair.urgent_stream,
            background_stream: pair.background_stream,
        });
    }

    // Warm up both FMA and Triad kernels inside every pre-allocated Green Context so
    // mid-window O(1) stream-pair swaps never encounter a cold context.
    let warmup_per_pair = cfg.warmup_ops.max(2);
    for idx in 0..n_profiles {
        let (u_ref, b_ref) = pool.stream_refs(idx)?;
        for i in 0..warmup_per_pair {
            let sub = if i % 2 == 1 {
                BenchRegime::MemoryBoundTriad
            } else {
                BenchRegime::ComputeBoundFma
            };
            launch_bg_indexed(ctrl, workloads, sub, b_ref, idx)?;
            launch_urgent_indexed(ctrl, workloads, sub, u_ref, Some(idx))?;
        }
        ctrl.stream_synchronize(u_ref)?;
        ctrl.stream_synchronize(b_ref)?;
    }

    let roofline_cfg = RooflineConfig {
        alpha_ewma: 0.45,
        confirm_steps: 1,
        cooldown_steps: 1,
        mem_bw_threshold_pct: 55,
        mem_block_steps: 4,
        // Keep board power cap unmodified inside ABBA comparison trials for apples-to-apples metering.
        enable_power_cap_advisor: false,
        ..RooflineConfig::default()
    };
    // Controller receives NO oracle sub-regime label; it infers regime solely from latencies + NVML.
    let mut roofline = RooflineEtaController::new(solo.sla_ms, roofline_cfg)?;

    let sub_window_s = (cfg.window_s / 16.0).clamp(0.08, 0.12);
    let mut active_idx: usize = 0;
    let mut adaptive_switches: usize = 0;
    let mut used_profiles = vec![false; n_profiles];
    used_profiles[0] = true;
    let mut sm_urgent_time_sum = 0.0_f64;
    let mut sm_bg_time_sum = 0.0_f64;
    let mut sm_time_total = 0.0_f64;

    let ring_depth = cfg.bg_ring_depth.max(1);
    let mut bg_events = Vec::with_capacity(ring_depth);
    for _ in 0..ring_depth {
        bg_events.push(CudaEvent::new(false)?);
    }
    let u_start = CudaEvent::new(true)?;
    let u_end = CudaEvent::new(true)?;

    let init_sub = phase_sub_regime(BenchRegime::PhaseShiftMixed, 0.0, cfg.window_s);
    let (init_u, init_b) = pool.stream_refs(active_idx)?;
    for ev in &bg_events {
        launch_bg_indexed(ctrl, workloads, init_sub, init_b, active_idx)?;
        ev.record(init_b)?;
    }

    let cap_hint = if cfg.open_loop {
        schedule.len().max(256)
    } else {
        16_384
    };
    let mut completed_raw: Vec<(f64, f64, BenchRegime)> = Vec::with_capacity(cap_hint);
    let mut sub_resp_lats: Vec<f64> = Vec::with_capacity(2048);
    let mut bg_completed: usize = 0;

    let init_snap = mon.snapshot()?;
    let power_limit_w = init_snap.power_limit_w;
    let mut prev_energy_mj = init_snap.energy_mj;
    let mut prev_power_w = init_snap.power_w;

    let sampler = PowerSampler::start(
        Arc::clone(mon),
        (cfg.window_s * 1000.0) as u64 + 100,
        cfg.nvml_interval_ms,
    )?;

    let t_start = Instant::now();
    let t_end = t_start + Duration::from_secs_f64(cfg.window_s);
    let mut sub_start = t_start;
    let mut sub_bg_start: usize = 0;

    let mut in_flight: Option<(f64, f64, BenchRegime)> = None;
    let mut arrival_idx: usize = 0;
    if !cfg.open_loop || !schedule.is_empty() {
        let (first_s, first_sub) = if cfg.open_loop {
            schedule[0]
        } else {
            (0.0, init_sub)
        };
        if first_s <= 0.0 {
            u_start.record(init_u)?;
            launch_urgent_indexed(ctrl, workloads, first_sub, init_u, Some(active_idx))?;
            u_end.record(init_u)?;
            in_flight = Some((first_s, 0.0, first_sub));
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
        let bg_sub = phase_sub_regime(BenchRegime::PhaseShiftMixed, elapsed_s, cfg.window_s);

        let mut progressed = false;
        let cur_bg_stream = pool.background_stream_ref(active_idx)?;
        for ev in &bg_events {
            if ev.query()? {
                bg_completed += 1;
                launch_bg_indexed(ctrl, workloads, bg_sub, cur_bg_stream, active_idx)?;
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
                let cur_pair = pool.pair(active_idx);
                sm_urgent_time_sum += f64::from(cur_pair.urgent_sms) * sub_dur;
                sm_bg_time_sum += f64::from(cur_pair.background_sms) * sub_dur;
                sm_time_total += sub_dur;

                let snap = mon.snapshot()?;
                let sub_energy_j = estimate_sub_window_energy_j(
                    prev_energy_mj,
                    snap.energy_mj,
                    prev_power_w,
                    snap.power_w,
                    sub_dur,
                )?;
                prev_energy_mj = snap.energy_mj;
                prev_power_w = snap.power_w;

                let obs = RooflineObservation {
                    latencies_ms: &sub_resp_lats,
                    urgent_ops_completed: sub_resp_lats.len() as u64,
                    bg_progress: (bg_completed - sub_bg_start) as f64,
                    energy_j: sub_energy_j,
                    duration_s: sub_dur,
                    snapshot: &snap,
                };
                let (next_idx, _dec) = roofline.observe_profiles(&profiles, &obs)?;
                if next_idx != active_idx {
                    active_idx = next_idx;
                    adaptive_switches += 1;
                    used_profiles[next_idx] = true;
                }
                sub_start = Instant::now();
                sub_resp_lats.clear();
                sub_bg_start = bg_completed;
            }

            // Re-read elapsed time so NVML snapshot & switch cost are faithfully included in queue delay.
            let launch_elapsed = Instant::now().saturating_duration_since(t_start).as_secs_f64();
            let launch_info = if cfg.open_loop {
                schedule.get(arrival_idx).and_then(|&(sched_s, u_sub)| {
                    if launch_elapsed >= sched_s {
                        Some((sched_s, (launch_elapsed - sched_s) * 1000.0, u_sub))
                    } else {
                        None
                    }
                })
            } else {
                Some((
                    launch_elapsed,
                    0.0,
                    phase_sub_regime(BenchRegime::PhaseShiftMixed, launch_elapsed, cfg.window_s),
                ))
            };
            if let Some((sched_s, q_ms, u_sub)) = launch_info {
                let cur_u_stream = pool.urgent_stream_ref(active_idx)?;
                u_start.record(cur_u_stream)?;
                launch_urgent_indexed(ctrl, workloads, u_sub, cur_u_stream, Some(active_idx))?;
                u_end.record(cur_u_stream)?;
                in_flight = Some((sched_s, q_ms, u_sub));
                arrival_idx += 1;
                progressed = true;
            }
        }

        if progressed {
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

    // Freeze SM-slice accumulator at loop end, drain every stream pair, then stop PowerSampler.
    let tail_dur = Instant::now().saturating_duration_since(sub_start).as_secs_f64();
    let tail_pair = pool.pair(active_idx);
    sm_urgent_time_sum += f64::from(tail_pair.urgent_sms) * tail_dur;
    sm_bg_time_sum += f64::from(tail_pair.background_sms) * tail_dur;
    sm_time_total += tail_dur;

    for (idx, &used) in used_profiles.iter().enumerate() {
        if used {
            let (u_ref, b_ref) = pool.stream_refs(idx)?;
            ctrl.stream_synchronize(u_ref)?;
            ctrl.stream_synchronize(b_ref)?;
        }
    }

    let ew = sampler.stop()?;

    let (eff_u_sms, eff_bg_sms) = if sm_time_total > 0.0 {
        (
            (sm_urgent_time_sum / sm_time_total).round() as i32,
            (sm_bg_time_sum / sm_time_total).round() as i32,
        )
    } else {
        (tail_pair.urgent_sms, tail_pair.background_sms)
    };

    let mut uncompleted = Vec::new();
    if cfg.open_loop {
        if let Some((sched_s, _q_ms, sub)) = in_flight {
            uncompleted.push((sched_s, sub));
        }
        if arrival_idx < schedule.len() {
            uncompleted.extend_from_slice(&schedule[arrival_idx..]);
        }
        debug_assert_eq!(completed_raw.len() + uncompleted.len(), schedule.len());
    }

    Ok(finalize_trial(
        BenchRegime::PhaseShiftMixed,
        ADAPTIVE_ROOFLINE_LABEL.to_string(),
        round_idx,
        eff_u_sms,
        eff_bg_sms,
        ring_depth,
        cfg.window_s,
        completed_raw,
        &uncompleted,
        bg_completed,
        ew,
        power_limit_w,
        solo,
        workloads,
        Some(adaptive_switches),
    ))
}

struct CanaryBgSlot {
    ev: CudaEvent,
    profile_idx: Option<usize>,
}

fn launch_canary_probe(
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

#[allow(clippy::too_many_arguments)]
fn run_adaptive_canary_phase_shift_trial(
    ctrl: &SiliconController,
    workloads: &mut RegimeWorkloads,
    canary_pool: &CanaryPool,
    round_idx: usize,
    solo: &SoloBaseline,
    schedule: &[(f64, BenchRegime)],
    mon: &Arc<NvmlMonitor>,
    cfg: &BenchConfig,
) -> Result<TrialResult> {
    let n_profiles = canary_pool.len();
    let mut profiles = Vec::with_capacity(n_profiles);
    for idx in 0..n_profiles {
        let p = canary_pool.profile(idx);
        let u = p.urgent_sms.max(0) as u32;
        let b = p.background_sms.max(0) as u32;
        profiles.push(PartitionProfile {
            index: idx,
            label: p.label.clone(),
            compute_units_per_class: vec![u, b],
            urgent_units: u,
            background_units: b,
            is_partitioned: true,
            capability: PartitionCapability::HardwareGreenContext,
            urgent_stream: p.urgent_stream,
            background_stream: p.background_stream,
        });
    }

    let start_idx = canary_pool
        .index_of("canary_8c_8u_44b")
        .or_else(|| {
            canary_pool
                .profiles()
                .iter()
                .position(|p| p.background_sms >= 44)
        })
        .unwrap_or(0);
    let return_idx = canary_pool
        .index_of("canary_8c_8u_44b")
        .or_else(|| {
            canary_pool
                .profiles()
                .iter()
                .position(|p| p.background_sms >= 44)
        })
        .unwrap_or(start_idx);
    let fallback_idx = canary_pool
        .index_of("green_24u_36b")
        .unwrap_or_else(|| n_profiles.saturating_sub(1));

    // Warm up every Green Context stream (including canary probe streams) before timing.
    let warmup_per_pair = cfg.warmup_ops.max(2);
    for idx in 0..n_profiles {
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

    let roofline_cfg = RooflineConfig {
        alpha_ewma: 0.45,
        confirm_steps: 1,
        cooldown_steps: 1,
        mem_bw_threshold_pct: 55,
        mem_block_steps: 4,
        enable_power_cap_advisor: false,
        ..RooflineConfig::default()
    };
    let mut roofline = RooflineEtaController::new(solo.sla_ms, roofline_cfg)?;
    roofline.sync_active_index(start_idx);

    let mut cbf_gate = CbfAdmissionGate::new(solo.sla_ms, n_profiles, fallback_idx, return_idx, 0.25, 8)?;

    let sub_window_s = (cfg.window_s / 16.0).clamp(0.08, 0.12);
    let mut active_idx: usize = start_idx;
    let mut adaptive_switches: usize = 0;
    let mut used_profiles = vec![false; n_profiles];
    used_profiles[start_idx] = true;
    let mut sm_urgent_time_sum = 0.0_f64;
    let mut sm_bg_time_sum = 0.0_f64;
    let mut sm_time_total = 0.0_f64;

    let ring_depth = cfg.bg_ring_depth.max(1);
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

    let init_sub = phase_sub_regime(BenchRegime::PhaseShiftMixed, 0.0, cfg.window_s);
    let init_u = canary_pool.urgent_stream(active_idx)?;
    let init_b = canary_pool.bg_stream(active_idx)?;
    for slot in &mut bg_slots {
        launch_bg_indexed(ctrl, workloads, init_sub, init_b, active_idx)?;
        slot.ev.record(init_b)?;
        slot.profile_idx = Some(active_idx);
    }

    let cap_hint = if cfg.open_loop {
        schedule.len().max(256)
    } else {
        16_384
    };
    let mut completed_raw: Vec<(f64, f64, BenchRegime)> = Vec::with_capacity(cap_hint);
    let mut sub_resp_lats: Vec<f64> = Vec::with_capacity(2048);
    let mut sub_gpu_lats: Vec<f64> = Vec::with_capacity(2048);
    let mut bg_completed: usize = 0;

    let init_snap = mon.snapshot()?;
    let power_limit_w = init_snap.power_limit_w;
    let mut prev_energy_mj = init_snap.energy_mj;
    let mut prev_power_w = init_snap.power_w;
    let mut cached_snap = init_snap.clone();

    struct StopNvmlGuard<'a> {
        flag: &'a AtomicBool,
        pair: &'a (Mutex<bool>, Condvar),
    }
    impl Drop for StopNvmlGuard<'_> {
        fn drop(&mut self) {
            self.flag.store(true, AtomicOrdering::Relaxed);
            if let Ok(mut stopped) = self.pair.0.lock() {
                *stopped = true;
                self.pair.1.notify_all();
            }
        }
    }
    let stop_nvml = AtomicBool::new(false);
    let stop_cv = (Mutex::new(false), Condvar::new());
    let latest_snap = Mutex::new(init_snap);

    let loop_out = std::thread::scope(|scope| -> Result<(Vec<(f64, f64, BenchRegime)>, usize, Option<(f64, f64, BenchRegime, usize)>, usize, usize, f64, f64, f64, usize, crate::nvml::EnergyWindow)> {
        let _stop_guard = StopNvmlGuard {
            flag: &stop_nvml,
            pair: &stop_cv,
        };
        scope.spawn(|| {
            while !stop_nvml.load(AtomicOrdering::Relaxed) {
                if let Ok(snap) = mon.snapshot() {
                    if let Ok(mut g) = latest_snap.lock() {
                        *g = snap;
                    }
                }
                if let Ok(guard) = stop_cv.0.lock() {
                    if *guard {
                        break;
                    }
                    let _ = stop_cv.1.wait_timeout(guard, Duration::from_millis(25));
                }
            }
        });

        let sampler = PowerSampler::start(
            Arc::clone(mon),
            (cfg.window_s * 1000.0) as u64 + 100,
            cfg.nvml_interval_ms,
        )?;

        let t_start = Instant::now();
        let t_end = t_start + Duration::from_secs_f64(cfg.window_s);
        let mut sub_start = t_start;
        let mut sm_slice_start = t_start;
        let mut sub_bg_start: usize = 0;

        // `(arrival_s, queue_delay_ms, launched_sub, launched_profile_idx)`
        let mut in_flight: Option<(f64, f64, BenchRegime, usize)> = None;
        let mut canary_in_flight: Option<u32> = None;
        let mut latest_canary: Option<(u32, f64)> = None;
        let mut last_launched_sub = init_sub;
        let mut arrival_idx: usize = 0;
        let mut due_cursor: usize = 0;

        if cfg.open_loop {
            while due_cursor < schedule.len() && schedule[due_cursor].0 <= 0.0 {
                due_cursor += 1;
            }
        }
        if !cfg.open_loop || !schedule.is_empty() {
            let (first_s, first_sub) = if cfg.open_loop {
                schedule[0]
            } else {
                (0.0, init_sub)
            };
            if first_s <= 0.0 {
                let q_due = due_cursor.saturating_sub(completed_raw.len());
                let q_waiting = q_due.saturating_sub(1);
                let dec = cbf_gate.evaluate(active_idx, q_waiting, 0.0);
                if dec.next_idx != active_idx {
                    active_idx = dec.next_idx;
                    adaptive_switches += 1;
                    used_profiles[active_idx] = true;
                    roofline.sync_active_index(active_idx);
                }
                let cur_u = canary_pool.urgent_stream(active_idx)?;
                u_start.record(cur_u)?;
                launch_urgent_indexed(ctrl, workloads, first_sub, cur_u, None)?;
                u_end.record(cur_u)?;
                in_flight = Some((first_s, 0.0, first_sub, active_idx));
                last_launched_sub = first_sub;
                arrival_idx = 1;
                let _ = init_u;
            }
        }

        let mut idle_spins: u32 = 0;
        loop {
            let now = Instant::now();
            if now >= t_end {
                break;
            }
            let elapsed_s = now.saturating_duration_since(t_start).as_secs_f64();
            let bg_sub = phase_sub_regime(BenchRegime::PhaseShiftMixed, elapsed_s, cfg.window_s);

            if cfg.open_loop {
                while due_cursor < schedule.len() && schedule[due_cursor].0 <= elapsed_s {
                    due_cursor += 1;
                }
            }

            let mut progressed = false;

            // Asynchronous BG drain across profile switches: finish old-profile BG events via
            // `ev.query()` before launching new BG work on `new_bg_stream` (zero urgent stall).
            for slot in &mut bg_slots {
                if slot.profile_idx.is_some() && slot.ev.query()? {
                    bg_completed += 1;
                    slot.profile_idx = None;
                    progressed = true;
                }
            }
            let bg_draining_other = bg_slots
                .iter()
                .any(|slot| slot.profile_idx.is_some_and(|idx| idx != active_idx));
            if !bg_draining_other {
                let cur_bg_stream = canary_pool.bg_stream(active_idx)?;
                for slot in &mut bg_slots {
                    if slot.profile_idx.is_none() {
                        launch_bg_indexed(ctrl, workloads, bg_sub, cur_bg_stream, active_idx)?;
                        slot.ev.record(cur_bg_stream)?;
                        slot.profile_idx = Some(active_idx);
                        used_profiles[active_idx] = true;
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
                        let (_, main_gpu_p95, _) = quantiles(&sub_gpu_lats);
                        let main_sms = canary_pool.profile(active_idx).urgent_sms.max(1) as u32;
                        let _ = roofline.observe_canary_probe(c_ms, c_sms, main_gpu_p95, main_sms);
                    }
                    if canary_in_flight.is_none() {
                        if let Some(c_stream) = canary_pool.canary_stream(active_idx)? {
                            let c_sms = canary_pool.profile(active_idx).canary_sms.max(1) as u32;
                            c_start.record(c_stream)?;
                            launch_canary_probe(ctrl, workloads, last_launched_sub, c_stream)?;
                            c_end.record(c_stream)?;
                            canary_in_flight = Some(c_sms);
                            used_profiles[active_idx] = true;
                        }
                    }

                    if let Ok(guard) = latest_snap.try_lock() {
                        cached_snap = guard.clone();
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

                    // CBF barrier takes priority while fallback is protecting active SLA violations.
                    let cbf_barrier_active = active_idx == fallback_idx
                        && cbf_gate
                            .ewma_tau_ms(fallback_idx)
                            .is_some_and(|tau| (solo.sla_ms - tau) < 0.30 * solo.sla_ms);
                    if cbf_barrier_active {
                        roofline.sync_active_index(active_idx);
                    } else if next_idx != active_idx {
                        if canary_pool.profile(next_idx).background_sms >= 44
                            || next_idx == fallback_idx
                        {
                            let sw_now = Instant::now();
                            let slice_dur = sw_now.saturating_duration_since(sm_slice_start).as_secs_f64();
                            let cur_p = canary_pool.profile(active_idx);
                            sm_urgent_time_sum += f64::from(cur_p.urgent_sms) * slice_dur;
                            sm_bg_time_sum += f64::from(cur_p.background_sms) * slice_dur;
                            sm_time_total += slice_dur;
                            sm_slice_start = sw_now;

                            active_idx = next_idx;
                            adaptive_switches += 1;
                            used_profiles[next_idx] = true;
                            if canary_pool.profile(next_idx).background_sms >= 44 {
                                let _ = cbf_gate.set_return_idx(next_idx);
                            }
                        } else {
                            roofline.sync_active_index(active_idx);
                        }
                    }
                    sub_start = Instant::now();
                    sub_resp_lats.clear();
                    sub_gpu_lats.clear();
                    sub_bg_start = bg_completed;
                }

                // Fast timescale: monotonic `due_cursor` + O(1) CBF admission check (< 1 us).
                let launch_elapsed = Instant::now().saturating_duration_since(t_start).as_secs_f64();
                if cfg.open_loop {
                    while due_cursor < schedule.len() && schedule[due_cursor].0 <= launch_elapsed {
                        due_cursor += 1;
                    }
                }
                let launch_info = if cfg.open_loop {
                    schedule.get(arrival_idx).and_then(|&(sched_s, u_sub)| {
                        if launch_elapsed >= sched_s {
                            Some((sched_s, (launch_elapsed - sched_s) * 1000.0, u_sub))
                        } else {
                            None
                        }
                    })
                } else {
                    Some((
                        launch_elapsed,
                        0.0,
                        phase_sub_regime(BenchRegime::PhaseShiftMixed, launch_elapsed, cfg.window_s),
                    ))
                };
                if let Some((sched_s, q_ms, u_sub)) = launch_info {
                    let q_due = if cfg.open_loop {
                        due_cursor.saturating_sub(completed_raw.len())
                    } else {
                        1
                    };
                    let q_waiting = q_due.saturating_sub(1);
                    let cbf_dec = cbf_gate.evaluate(active_idx, q_waiting, q_ms);
                    if cbf_dec.next_idx != active_idx
                        && !matches!(cbf_dec.action, CbfAction::Hold)
                    {
                        let sw_now = Instant::now();
                        let slice_dur = sw_now.saturating_duration_since(sm_slice_start).as_secs_f64();
                        let cur_p = canary_pool.profile(active_idx);
                        sm_urgent_time_sum += f64::from(cur_p.urgent_sms) * slice_dur;
                        sm_bg_time_sum += f64::from(cur_p.background_sms) * slice_dur;
                        sm_time_total += slice_dur;
                        sm_slice_start = sw_now;

                        active_idx = cbf_dec.next_idx;
                        adaptive_switches += 1;
                        used_profiles[active_idx] = true;
                        roofline.sync_active_index(active_idx);
                    }

                    let cur_u_stream = canary_pool.urgent_stream(active_idx)?;
                    u_start.record(cur_u_stream)?;
                    launch_urgent_indexed(ctrl, workloads, u_sub, cur_u_stream, None)?;
                    u_end.record(cur_u_stream)?;
                    in_flight = Some((sched_s, q_ms, u_sub, active_idx));
                    last_launched_sub = u_sub;
                    arrival_idx += 1;
                    progressed = true;
                }
            }

            if progressed {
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

        let tail_dur = Instant::now().saturating_duration_since(sm_slice_start).as_secs_f64();
        let tail_pair = canary_pool.profile(active_idx);
        sm_urgent_time_sum += f64::from(tail_pair.urgent_sms) * tail_dur;
        sm_bg_time_sum += f64::from(tail_pair.background_sms) * tail_dur;
        sm_time_total += tail_dur;

        // Drain every stream touched during the adaptive window before stopping PowerSampler.
        for (idx, &used) in used_profiles.iter().enumerate() {
            if used {
                ctrl.stream_synchronize(canary_pool.urgent_stream(idx)?)?;
                ctrl.stream_synchronize(canary_pool.bg_stream(idx)?)?;
                if let Some(c_ref) = canary_pool.canary_stream(idx)? {
                    ctrl.stream_synchronize(c_ref)?;
                }
            }
        }

        let ew = sampler.stop()?;

        Ok((
            completed_raw,
            bg_completed,
            in_flight,
            arrival_idx,
            active_idx,
            sm_urgent_time_sum,
            sm_bg_time_sum,
            sm_time_total,
            adaptive_switches,
            ew,
        ))
    })?;

    let (
        completed_raw,
        bg_completed,
        in_flight,
        arrival_idx,
        active_idx,
        sm_urgent_time_sum,
        sm_bg_time_sum,
        sm_time_total,
        adaptive_switches,
        ew,
    ) = loop_out;
    let tail_pair = canary_pool.profile(active_idx);

    let (eff_u_sms, eff_bg_sms) = if sm_time_total > 0.0 {
        (
            (sm_urgent_time_sum / sm_time_total).round() as i32,
            (sm_bg_time_sum / sm_time_total).round() as i32,
        )
    } else {
        (tail_pair.urgent_sms, tail_pair.background_sms)
    };

    let mut uncompleted = Vec::new();
    if cfg.open_loop {
        if let Some((sched_s, _q_ms, sub, _idx)) = in_flight {
            uncompleted.push((sched_s, sub));
        }
        if arrival_idx < schedule.len() {
            uncompleted.extend_from_slice(&schedule[arrival_idx..]);
        }
        debug_assert_eq!(completed_raw.len() + uncompleted.len(), schedule.len());
    }

    Ok(finalize_trial(
        BenchRegime::PhaseShiftMixed,
        ADAPTIVE_ROOFLINE_LABEL.to_string(),
        round_idx,
        eff_u_sms,
        eff_bg_sms,
        ring_depth,
        cfg.window_s,
        completed_raw,
        &uncompleted,
        bg_completed,
        ew,
        power_limit_w,
        solo,
        workloads,
        Some(adaptive_switches),
    ))
}

fn probe_default_3way_split(ctrl: &SiliconController) -> Result<Option<NwaySplitProbeReport>> {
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

fn launch_urgent_indexed(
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
            let gemm = match gemm_pair_idx {
                Some(idx) => &mut w.pool_gemms[idx].urgent,
                None => &mut w.solo_gemm,
            };
            gemm.gemm_f16(
                stream,
                256,
                4096,
                4096,
                &w.gemm_u_a,
                &w.gemm_u_b,
                &mut w.gemm_u_c,
            )
        }
    }
}

fn launch_bg_indexed(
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
        BenchRegime::Fp16Gemm => w.pool_gemms[gemm_pair_idx].bg.gemm_f16(
            stream,
            4096,
            4096,
            4096,
            &w.gemm_bg_a,
            &w.gemm_bg_b,
            &mut w.gemm_bg_c,
        ),
    }
}

fn compute_paired_summary(
    label: &str,
    cand_rows: &[&TrialResult],
    ref_by_round: &BTreeMap<usize, &TrialResult>,
    unpart_by_round: Option<&BTreeMap<usize, &TrialResult>>,
) -> PairedAbbaSummary {
    let mut d_p50 = Vec::new();
    let mut d_p99 = Vec::new();
    let mut r_p50_cyc = Vec::new();
    let mut r_p99_cyc = Vec::new();
    let mut d_eta = Vec::new();
    let mut d_sla = Vec::new();
    let mut d_bg_ret = Vec::new();
    for row in cand_rows {
        if let Some(base) = ref_by_round.get(&row.round_idx) {
            d_p50.push(row.urgent_p50_ms - base.urgent_p50_ms);
            d_p99.push(row.urgent_p99_ms - base.urgent_p99_ms);
            if base.urgent_p50_kcycles > 0.0 {
                r_p50_cyc.push(row.urgent_p50_kcycles / base.urgent_p50_kcycles);
            }
            if base.urgent_p99_kcycles > 0.0 {
                r_p99_cyc.push(row.urgent_p99_kcycles / base.urgent_p99_kcycles);
            }
            d_eta.push(row.eta_cw - base.eta_cw);
            d_sla.push(row.sla_compliance_rate - base.sla_compliance_rate);
            let denom_bg = unpart_by_round
                .and_then(|m| m.get(&row.round_idx).map(|u| u.bg_throughput))
                .unwrap_or(base.bg_throughput);
            if denom_bg > 0.0 {
                d_bg_ret.push(100.0 * (row.bg_throughput - base.bg_throughput) / denom_bg);
            }
        }
    }
    PairedAbbaSummary {
        condition: label.to_string(),
        p50_delta_ms: paired_stats(&d_p50),
        p99_delta_ms: paired_stats(&d_p99),
        p50_kcycles_ratio: paired_stats(&r_p50_cyc),
        p99_kcycles_ratio: paired_stats(&r_p99_cyc),
        eta_cw_delta: paired_stats(&d_eta),
        sla_compliance_delta: paired_stats(&d_sla),
        bg_retention_delta: paired_stats(&d_bg_ret),
    }
}

#[allow(clippy::type_complexity)]
fn aggregate(
    trials: &[TrialResult],
    solos: &BTreeMap<String, SoloBaseline>,
    seed: u64,
) -> (
    BTreeMap<String, BTreeMap<String, ConditionSummary>>,
    BTreeMap<String, BTreeMap<String, PairedAbbaSummary>>,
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
    let mut paired_vs_static: BTreeMap<String, BTreeMap<String, PairedAbbaSummary>> =
        BTreeMap::new();

    for (r_idx, (regime, conds)) in grouped.iter().enumerate() {
        let solo = &solos[regime];
        let is_mixed = regime == BenchRegime::PhaseShiftMixed.as_str();
        let unpart_bg_median = conds.get("unpartitioned").map(|rows| {
            let vals: Vec<f64> = rows.iter().map(|r| r.bg_throughput).collect();
            median(&vals)
        });
        let mut cond_map = BTreeMap::new();

        for (c_idx, (cond, rows)) in conds.iter().enumerate() {
            let total_entries: usize = rows.iter().map(|r| r.samples.len()).sum();
            let mut total_completed = 0usize;
            let mut pooled_resp = Vec::with_capacity(total_entries);
            let mut pooled_gpu = Vec::with_capacity(total_entries);
            let mut sla_hits_total = 0usize;
            // `(uncensored_resp_lats, completed_count, sla_hits)` per sub-regime.
            let mut sub_buckets: BTreeMap<&'static str, (Vec<f64>, usize, usize)> = BTreeMap::new();

            for r in rows {
                for s in &r.samples {
                    pooled_resp.push(s.response_ms);
                    if let Some(g) = s.gpu_exec_ms {
                        pooled_gpu.push(g);
                    }
                    if s.completed {
                        total_completed += 1;
                    }
                    if s.sla_met {
                        sla_hits_total += 1;
                    }
                    if is_mixed {
                        let entry = sub_buckets
                            .entry(s.sub_regime.as_str())
                            .or_insert_with(|| (Vec::new(), 0, 0));
                        entry.0.push(s.response_ms);
                        if s.completed {
                            entry.1 += 1;
                        }
                        if s.sla_met {
                            entry.2 += 1;
                        }
                    }
                }
            }
            let total_offered: usize = rows
                .iter()
                .map(|r| r.urgent_offered_samples.max(r.samples.len()))
                .sum();

            let (p50_ms, p95_ms, p99_ms) = quantiles(&pooled_resp);
            let (gpu_p50_ms, _, gpu_p99_ms) = quantiles(&pooled_gpu);
            let p99_ci = block_bootstrap_ci95_quantile(
                rows,
                99.0,
                seed ^ ((r_idx as u64) << 16) ^ (c_idx as u64),
            );
            let total_energy_j: f64 = rows.iter().map(|r| r.energy_j).sum();
            let eta_ci = block_bootstrap_ci95_sla_eta(
                rows,
                seed ^ 0x9E37_79B9 ^ ((r_idx as u64) << 16) ^ (c_idx as u64),
            );

            let sla_compliance_rate = if total_offered == 0 {
                0.0
            } else {
                (sla_hits_total as f64) / (total_offered as f64)
            };
            let completion_rate = if total_offered == 0 {
                0.0
            } else {
                (total_completed as f64) / (total_offered as f64)
            };
            let pooled_eta_cw = if total_energy_j > 0.0 {
                (sla_hits_total as f64) / total_energy_j
            } else {
                0.0
            };

            let mut sources: Vec<String> = rows.iter().map(|r| r.energy_source.clone()).collect();
            sources.sort();
            sources.dedup();

            let collect = |f: fn(&TrialResult) -> f64| -> Vec<f64> {
                rows.iter().map(|r| f(r)).collect()
            };
            let switch_vals: Vec<f64> = rows
                .iter()
                .filter_map(|r| r.adaptive_switches.map(|s| s as f64))
                .collect();
            let adaptive_switches_median = if switch_vals.is_empty() {
                None
            } else {
                Some(median(&switch_vals))
            };
            let rep_urgent_sms = median(&collect(|r| f64::from(r.urgent_sms))).round() as i32;
            let rep_bg_sms = median(&collect(|r| f64::from(r.background_sms))).round() as i32;
            let bg_med = median(&collect(|r| r.bg_throughput));
            let bg_retention_pct = unpart_bg_median.and_then(|u_bg| {
                if u_bg > 0.0 {
                    Some(100.0 * bg_med / u_bg)
                } else {
                    None
                }
            });

            let mut sub_regime_breakdown = BTreeMap::new();
            for (sub_key, (lats, sub_completed, hits)) in sub_buckets {
                let (sp50, _, sp99) = quantiles(&lats);
                let sub_offered = lats.len();
                let sub_sla_ms = solo
                    .sub_regime_sla_ms
                    .get(sub_key)
                    .copied()
                    .unwrap_or(solo.sla_ms);
                let sub_sla_kc = solo
                    .sub_regime_sla_kcycles
                    .get(sub_key)
                    .copied()
                    .unwrap_or(solo.sla_kcycles);
                sub_regime_breakdown.insert(
                    sub_key.to_string(),
                    SubRegimeStats {
                        n_samples: sub_completed,
                        offered: sub_offered,
                        completed: sub_completed,
                        sla_ms: sub_sla_ms,
                        sla_kcycles: sub_sla_kc,
                        p50_ms: sp50,
                        p99_ms: sp99,
                        sla_compliance_rate: if sub_offered > 0 {
                            (hits as f64) / (sub_offered as f64)
                        } else {
                            0.0
                        },
                    },
                );
            }

            cond_map.insert(
                cond.clone(),
                ConditionSummary {
                    n_trials: rows.len(),
                    total_urgent_samples: total_completed,
                    urgent_sms: rep_urgent_sms,
                    background_sms: rep_bg_sms,
                    solo_p50_ms: solo.solo_p50_ms,
                    sla_ms: solo.sla_ms,
                    urgent_offered_ops_s: median(&collect(|r| r.urgent_offered_ops_s)),
                    completion_rate,
                    urgent_p50_ms: p50_ms,
                    urgent_p95_ms: p95_ms,
                    urgent_p99_ms: p99_ms,
                    urgent_p99_ci95: p99_ci,
                    urgent_gpu_p50_ms: gpu_p50_ms,
                    urgent_gpu_p99_ms: gpu_p99_ms,
                    urgent_p50_kcycles: median(&collect(|r| r.urgent_p50_kcycles)),
                    urgent_p99_kcycles: median(&collect(|r| r.urgent_p99_kcycles)),
                    sla_compliance_rate,
                    urgent_ops_s: median(&collect(|r| r.urgent_ops_s)),
                    bg_ops_s: median(&collect(|r| r.bg_ops_s)),
                    total_ops_s: median(&collect(|r| r.total_ops_s)),
                    bg_throughput: bg_med,
                    bg_throughput_retention_pct: bg_retention_pct,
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
                    adaptive_switches_median,
                    sub_regime_breakdown,
                },
            );
        }
        summary.insert(regime.clone(), cond_map);

        // Paired ABBA deltas against "unpartitioned" matched by round_idx.
        let unpart_by_round: Option<BTreeMap<usize, &TrialResult>> = conds
            .get("unpartitioned")
            .map(|base_rows| base_rows.iter().map(|r| (r.round_idx, *r)).collect());
        if let Some(base_by_round) = &unpart_by_round {
            let mut regime_paired = BTreeMap::new();
            for (cond, rows) in conds {
                if cond == "unpartitioned" {
                    continue;
                }
                regime_paired.insert(
                    cond.clone(),
                    compute_paired_summary(cond, rows, base_by_round, Some(base_by_round)),
                );
            }
            paired_abba.insert(regime.clone(), regime_paired);
        }

        // Paired ABBA deltas comparing "adaptive_roofline" against every static Green Context split.
        if let Some(adapt_rows) = conds.get(ADAPTIVE_ROOFLINE_LABEL) {
            let mut vs_static = BTreeMap::new();
            for (cond, static_rows) in conds {
                if cond == "unpartitioned" || cond == ADAPTIVE_ROOFLINE_LABEL {
                    continue;
                }
                let ref_by_round: BTreeMap<usize, &TrialResult> =
                    static_rows.iter().map(|r| (r.round_idx, *r)).collect();
                vs_static.insert(
                    cond.clone(),
                    compute_paired_summary(cond, adapt_rows, &ref_by_round, unpart_by_round.as_ref()),
                );
            }
            if !vs_static.is_empty() {
                paired_vs_static.insert(regime.clone(), vs_static);
            }
        }
    }

    (summary, paired_abba, paired_vs_static)
}

/// Runs the full steady-state ABBA-interleaved NVIDIA benchmark and writes JSON if configured.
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
    let meta = ctrl.query_meta()?;
    let mon = NvmlMonitor::open_matching_pci(&meta.pci_bus_id, cfg.device_index)?;
    let mut pool = GreenContextPool::new(&ctrl, &cfg.targets)?;

    let needs_gemm = cfg.regimes.contains(&BenchRegime::Fp16Gemm);
    let has_phase_shift = cfg.regimes.contains(&BenchRegime::PhaseShiftMixed);
    let mut canary_pool = if has_phase_shift
        && ctrl.sm_info().min_partition_size > 0
        && ctrl.sm_info().total_sms >= 48
    {
        Some(CanaryPool::new(&ctrl)?)
    } else {
        None
    };
    let mut workloads = RegimeWorkloads::allocate(&ctrl, pool.len(), cfg.seed, needs_gemm)?;

    workloads.warmup_gpu(&ctrl, cfg.warmup_s)?;

    // Measure isolated loaded-clock solo baselines for each required single-phase regime.
    let mut single_solos: BTreeMap<BenchRegime, SoloBaseline> = BTreeMap::new();
    let mut need_single = BTreeSet::new();
    for &regime in &cfg.regimes {
        if regime == BenchRegime::PhaseShiftMixed {
            need_single.insert(BenchRegime::ComputeBoundFma);
            need_single.insert(BenchRegime::MemoryBoundTriad);
        } else {
            need_single.insert(regime);
        }
    }
    for regime in need_single {
        let sb = measure_single_solo(&ctrl, &mut workloads, regime, &mon)?;
        single_solos.insert(regime, sb);
    }

    let mut solos = BTreeMap::new();
    let mut schedules: BTreeMap<BenchRegime, Vec<(f64, BenchRegime)>> = BTreeMap::new();
    for &regime in &cfg.regimes {
        let sb = if regime == BenchRegime::PhaseShiftMixed {
            let fma = &single_solos[&BenchRegime::ComputeBoundFma];
            let triad = &single_solos[&BenchRegime::MemoryBoundTriad];
            compose_phase_shift_solo(fma, triad)
        } else {
            single_solos[&regime].clone()
        };
        let sched = if cfg.open_loop {
            build_arrival_schedule(regime, cfg.window_s, &sb)
        } else {
            Vec::new()
        };
        schedules.insert(regime, sched);
        solos.insert(regime.as_str().to_string(), sb);
    }

    let n_pool = pool.len();
    let n_slots = n_pool + usize::from(has_phase_shift);
    let extra_trials = if has_phase_shift { cfg.rounds } else { 0 };
    let mut trials = Vec::with_capacity(cfg.rounds * n_pool * cfg.regimes.len() + extra_trials);

    for rnd in 0..cfg.rounds {
        let forward = rnd % 2 == 0;
        for step in 0..n_slots {
            let slot_idx = if forward { step } else { n_slots - 1 - step };
            if slot_idx == n_pool {
                let solo = &solos[BenchRegime::PhaseShiftMixed.as_str()];
                let sched = &schedules[&BenchRegime::PhaseShiftMixed];
                let tr = if let Some(cpool) = canary_pool.as_ref() {
                    run_adaptive_canary_phase_shift_trial(
                        &ctrl,
                        &mut workloads,
                        cpool,
                        rnd,
                        solo,
                        sched,
                        &mon,
                        cfg,
                    )?
                } else {
                    run_adaptive_phase_shift_trial(
                        &ctrl,
                        &mut workloads,
                        &pool,
                        rnd,
                        solo,
                        sched,
                        &mon,
                        cfg,
                    )?
                };
                trials.push(tr);
            } else {
                for &regime in &cfg.regimes {
                    let solo = &solos[regime.as_str()];
                    let sched = &schedules[&regime];
                    let tr = run_steady_state_trial(
                        &ctrl,
                        &mut workloads,
                        regime,
                        &pool,
                        slot_idx,
                        rnd,
                        solo,
                        sched,
                        &mon,
                        cfg,
                    )?;
                    trials.push(tr);
                }
            }
        }
    }

    let (summary, paired_abba, paired_abba_vs_static) = aggregate(&trials, &solos, cfg.seed);
    let mut sources_all: Vec<String> = trials.iter().map(|t| t.energy_source.clone()).collect();
    sources_all.sort();
    sources_all.dedup();

    let pool_init_ms = pool.init_ms();
    let pool_labels = pool.labels().to_vec();
    let pool_warnings = pool.warnings().to_vec();
    // Pre-registered static split comparator: widest static Green Context split in the pool.
    let preregistered_static_split = pool_labels
        .iter()
        .rev()
        .find(|l| l.as_str() != "unpartitioned")
        .cloned();
    pool.close()?;
    if let Some(mut cpool) = canary_pool.take() {
        cpool.close()?;
    }

    let nway_split_probe = probe_default_3way_split(&ctrl)?;

    let report = BenchmarkReport {
        device: ctrl.sm_info().clone(),
        rounds: cfg.rounds,
        window_s: cfg.window_s,
        bg_ring_depth: cfg.bg_ring_depth.max(1),
        arrival_mode: if cfg.open_loop {
            "open_loop_fixed_rate".to_string()
        } else {
            "closed_loop".to_string()
        },
        pool_init_ms,
        pool_labels,
        pool_warnings,
        energy_sources_observed: sources_all,
        solos,
        summary,
        paired_abba,
        preregistered_static_split,
        paired_abba_vs_static,
        raw_trials: trials,
        nway_split_probe,
    };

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

/// Formats a [`BenchmarkReport`] as an aligned plain-text CLI summary shared by
/// `coreweir bench` and `bench_rtx5080`.
pub fn format_benchmark_report(report: &BenchmarkReport) -> String {
    use std::fmt::Write as _;

    let mut out = String::with_capacity(4096);
    let _ = writeln!(
        out,
        "Device: {} (sm_{}, {} SMs, {:.0} MB L2, {:.0} MB VRAM)",
        report.device.device_name,
        report.device.compute_capability.replace('.', ""),
        report.device.total_sms,
        report.device.l2_cache_mb,
        report.device.total_memory_mb
    );
    let _ = writeln!(
        out,
        "SM Partition Constraints: min={} SMs, coscheduled_alignment={} SMs | bg_ring_depth={} | arrivals={}",
        report.device.min_partition_size,
        report.device.coscheduled_alignment,
        report.bg_ring_depth,
        report.arrival_mode
    );
    let _ = writeln!(
        out,
        "Pre-allocated GreenContextPool ({} states) in {:.2} ms | Energy meters ({} trials): {:?}",
        report.pool_labels.len(),
        report.pool_init_ms,
        report.raw_trials.len(),
        report.energy_sources_observed
    );
    if let Some(p) = &report.nway_split_probe {
        let _ = writeln!(
            out,
            "3-way Green Context probe {:?} -> actual={:?}, observed_smids={:?}, disjoint={}, exact={} ({:.2} ms)",
            p.requested_sms,
            p.actual_sms,
            p.observed_smid_counts,
            p.pairwise_disjoint,
            p.exact_sm_coverage,
            p.probe_ms
        );
    }

    let _ = writeln!(
        out,
        "\n=== CoreWeir Steady-State Silicon Benchmark (ABBA rounds = {}) ===",
        report.rounds
    );
    for (regime, conds) in &report.summary {
        let sb = &report.solos[regime];
        let _ = writeln!(
            out,
            "\n[{regime}] (solo p50={:.3} ms, solo p99={:.3} ms, SLA={:.3} ms / {:.0} kCyc, SM={:.0} MHz, period={:.3} ms)",
            sb.solo_p50_ms,
            sb.solo_p99_ms,
            sb.sla_ms,
            sb.sla_kcycles,
            sb.mean_sm_clock_mhz,
            sb.target_period_ms
        );
        if !sb.sub_regime_sla_ms.is_empty() {
            let parts: Vec<String> = sb
                .sub_regime_sla_ms
                .iter()
                .map(|(k, v)| {
                    let kc = sb.sub_regime_sla_kcycles.get(k).copied().unwrap_or(0.0);
                    let per = sb
                        .sub_regime_target_period_ms
                        .get(k)
                        .copied()
                        .unwrap_or(sb.target_period_ms);
                    format!("{k}={v:.3} ms ({kc:.0} kCyc, period={per:.2} ms)")
                })
                .collect();
            let _ = writeln!(out, "  Per-sub-regime solo SLAs: {}", parts.join(" | "));
        }

        let mut ordered_labels: Vec<&str> = report
            .pool_labels
            .iter()
            .map(String::as_str)
            .filter(|l| conds.contains_key(*l))
            .collect();
        for key in conds.keys() {
            if !ordered_labels.contains(&key.as_str()) {
                ordered_labels.push(key.as_str());
            }
        }

        let header = format!(
            "{:<18} {:>7} {:>6} {:>8} {:>8} {:>6} {:>9} {:>9} {:>6} {:>9} {:>14} {:>6} {:>6} {:>5} {:>5} {:>10}",
            "Condition",
            "SM(U/B)",
            "N",
            "p50(ms)",
            "p99(ms)",
            "Comp%",
            "p50kCyc",
            "p99kCyc",
            "SLA%",
            "Off op/s",
            "BG Rate",
            "BG%",
            "P(W)",
            "SM",
            "Mem%",
            "Eta_CW(U/J)"
        );
        let _ = writeln!(out, "{header}");
        let _ = writeln!(out, "{}", "-".repeat(header.len()));
        for label in &ordered_labels {
            if let Some(m) = conds.get(*label) {
                let sm_str = format!("{}/{}", m.urgent_sms, m.background_sms);
                let bg_str = format!("{:.2} {}", m.bg_throughput, m.bg_throughput_unit);
                let bg_ret = m
                    .bg_throughput_retention_pct
                    .map_or_else(|| "   -".to_string(), |r| format!("{r:5.1}%"));
                let sw_note = match m.adaptive_switches_median {
                    Some(sw) => format!("  [sw={sw:.1}]"),
                    None => String::new(),
                };
                let _ = writeln!(
                    out,
                    "{:<18} {:>7} {:>6} {:>8.3} {:>8.3} {:>5.1}% {:>9.0} {:>9.0} {:>5.1}% {:>9.1} {:>14} {:>6} {:>6.1} {:>5.0} {:>4.0}% {:>10.2}{}",
                    label,
                    sm_str,
                    m.total_urgent_samples,
                    m.urgent_p50_ms,
                    m.urgent_p99_ms,
                    100.0 * m.completion_rate,
                    m.urgent_p50_kcycles,
                    m.urgent_p99_kcycles,
                    100.0 * m.sla_compliance_rate,
                    m.urgent_offered_ops_s,
                    bg_str,
                    bg_ret,
                    m.mean_power_w,
                    m.mean_sm_clock_mhz,
                    m.mean_mem_util_pct,
                    m.eta_cw,
                    sw_note
                );
            }
        }
        let _ = writeln!(
            out,
            "  Note: p50/p99 are uncensored (uncompleted arrivals enter with lower bound window_ms - arrival_ms). Eta_CW = SLA hits / J at fixed offered rate."
        );

        let has_breakdown = ordered_labels
            .iter()
            .filter_map(|l| conds.get(*l))
            .any(|m| !m.sub_regime_breakdown.is_empty());
        if has_breakdown {
            let _ = writeln!(
                out,
                "  Sub-regime breakdown (SLA% over offered arrivals in each sub-regime):"
            );
            for label in &ordered_labels {
                if let Some(m) = conds.get(*label) {
                    if !m.sub_regime_breakdown.is_empty() {
                        let bits: Vec<String> = m
                            .sub_regime_breakdown
                            .iter()
                            .map(|(k, s)| {
                                format!(
                                    "{k}: {}/{} p50={:.3}ms p99={:.3}ms SLA={:.1}%",
                                    s.completed,
                                    s.offered,
                                    s.p50_ms,
                                    s.p99_ms,
                                    100.0 * s.sla_compliance_rate
                                )
                            })
                            .collect();
                        let _ = writeln!(out, "    {:<17} {}", label, bits.join(" | "));
                    }
                }
            }
        }

        if let Some(paired) = report.paired_abba.get(regime) {
            let _ = writeln!(
                out,
                "  Paired ABBA deltas vs unpartitioned (n={} rounds, median [Student-t 95% CI]):",
                report.rounds
            );
            for label in &ordered_labels {
                if let Some(p) = paired.get(*label) {
                    let _ = writeln!(
                        out,
                        "    {:<17} dp99={:+.3} ms [{:+.3}, {:+.3}] | dSLA={:+.1}pp [{:+.1}, {:+.1}] | dBG={:+.1}pp [{:+.1}, {:+.1}] | d_eta={:+.2} [{:+.2}, {:+.2}] U/J",
                        p.condition,
                        p.p99_delta_ms.median,
                        p.p99_delta_ms.ci95_low,
                        p.p99_delta_ms.ci95_high,
                        100.0 * p.sla_compliance_delta.median,
                        100.0 * p.sla_compliance_delta.ci95_low,
                        100.0 * p.sla_compliance_delta.ci95_high,
                        p.bg_retention_delta.median,
                        p.bg_retention_delta.ci95_low,
                        p.bg_retention_delta.ci95_high,
                        p.eta_cw_delta.median,
                        p.eta_cw_delta.ci95_low,
                        p.eta_cw_delta.ci95_high
                    );
                }
            }
        }

        if let Some(vs_static) = report.paired_abba_vs_static.get(regime) {
            let prereg = report.preregistered_static_split.as_deref().unwrap_or("");
            let _ = writeln!(
                out,
                "  Paired ABBA deltas: adaptive_roofline minus static splits (* = pre-registered primary comparator, n={} rounds):",
                report.rounds
            );
            for label in &ordered_labels {
                if let Some(p) = vs_static.get(*label) {
                    let star = if p.condition == prereg { "*" } else { " " };
                    let _ = writeln!(
                        out,
                        "   {star}{:<17} dp99={:+.3} ms [{:+.3}, {:+.3}] | dSLA={:+.1}pp [{:+.1}, {:+.1}] | dBG={:+.1}pp [{:+.1}, {:+.1}] | d_eta={:+.2} [{:+.2}, {:+.2}] U/J",
                        p.condition,
                        p.p99_delta_ms.median,
                        p.p99_delta_ms.ci95_low,
                        p.p99_delta_ms.ci95_high,
                        100.0 * p.sla_compliance_delta.median,
                        100.0 * p.sla_compliance_delta.ci95_low,
                        100.0 * p.sla_compliance_delta.ci95_high,
                        p.bg_retention_delta.median,
                        p.bg_retention_delta.ci95_low,
                        p.bg_retention_delta.ci95_high,
                        p.eta_cw_delta.median,
                        p.eta_cw_delta.ci95_low,
                        p.eta_cw_delta.ci95_high
                    );
                }
            }
        }
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[allow(clippy::too_many_arguments)]
    fn make_synthetic_trial(
        regime: BenchRegime,
        condition: &str,
        round_idx: usize,
        urgent_sms: i32,
        bg_sms: i32,
        energy_j: f64,
        sla_ms: f64,
        latencies: Vec<f64>,
        bg_throughput: f64,
    ) -> TrialResult {
        let (p50, p95, p99) = quantiles(&latencies);
        let n = latencies.len();
        let samples: Vec<UrgentSample> = latencies
            .iter()
            .map(|&v| UrgentSample {
                response_ms: v,
                gpu_exec_ms: Some(v),
                sub_regime: if regime == BenchRegime::PhaseShiftMixed {
                    BenchRegime::ComputeBoundFma
                } else {
                    regime
                },
                sla_met: v <= sla_ms,
                completed: true,
            })
            .collect();
        let hits = samples.iter().filter(|s| s.sla_met).count();
        TrialResult {
            regime: regime.as_str().to_string(),
            condition: condition.to_string(),
            round_idx,
            urgent_sms,
            background_sms: bg_sms,
            bg_ring_depth: 2,
            n_urgent_samples: n,
            urgent_offered_samples: n,
            urgent_offered_ops_s: (n as f64) / 1.6,
            completion_rate: 1.0,
            urgent_p50_ms: p50,
            urgent_p95_ms: p95,
            urgent_p99_ms: p99,
            urgent_gpu_p50_ms: p50,
            urgent_gpu_p99_ms: p99,
            urgent_p50_kcycles: p50 * 1300.0,
            urgent_p99_kcycles: p99 * 1300.0,
            sla_ms,
            sla_compliance_rate: (hits as f64) / (n as f64),
            urgent_ops_s: (n as f64) / 1.6,
            bg_ops_s: 100.0,
            total_ops_s: (n as f64) / 1.6 + 100.0,
            bg_completed_ops: 160,
            bg_throughput_unit: "TFLOP/s".to_string(),
            bg_throughput,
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
            adaptive_switches: None,
            samples,
        }
    }

    #[test]
    fn aggregate_pooled_eta_cw_block_bootstrap_cis_and_student_t_intervals() {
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
                sla_kcycles: sla_ms * 1300.0,
                target_period_ms: 0.25,
                sub_regime_sla_ms: BTreeMap::new(),
                sub_regime_sla_kcycles: BTreeMap::new(),
                sub_regime_sm_clock_mhz: BTreeMap::new(),
                sub_regime_target_period_ms: BTreeMap::new(),
            },
        );

        let energies_base = [74.0, 77.5, 75.2, 79.0];
        let energies_part = [73.5, 76.0, 78.2, 74.8];
        let mut trials = Vec::new();
        let mut total_part_hits = 0usize;
        let mut total_part_energy = 0.0;

        for rnd in 0..4 {
            let base_lats: Vec<f64> = (0..160)
                .map(|i| 0.055 + ((i + rnd * 3) % 40) as f64 * 0.004)
                .collect();
            let part_lats: Vec<f64> = (0..160)
                .map(|i| 0.020 + ((i + rnd * 5) % 50) as f64 * 0.0012)
                .collect();
            total_part_hits += part_lats.iter().filter(|&&v| v <= sla_ms).count();
            total_part_energy += energies_part[rnd];

            trials.push(make_synthetic_trial(
                BenchRegime::ComputeBoundFma,
                "unpartitioned",
                rnd,
                60,
                60,
                energies_base[rnd],
                sla_ms,
                base_lats,
                12.0,
            ));
            trials.push(make_synthetic_trial(
                BenchRegime::ComputeBoundFma,
                "green_16u_44b",
                rnd,
                16,
                44,
                energies_part[rnd],
                sla_ms,
                part_lats,
                9.6,
            ));
        }

        let (summary, paired, _vs_static) = aggregate(&trials, &solos, 20_261_204);
        let cell_base = &summary["compute_bound_fma"]["unpartitioned"];
        let cell_part = &summary["compute_bound_fma"]["green_16u_44b"];

        let expected_pooled_eta = (total_part_hits as f64) / total_part_energy;
        assert!((cell_part.eta_cw - expected_pooled_eta).abs() < 1e-12);
        assert!((cell_base.bg_throughput_retention_pct.unwrap() - 100.0).abs() < 1e-9);
        assert!((cell_part.bg_throughput_retention_pct.unwrap() - 80.0).abs() < 1e-9);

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
        assert!(p.sla_compliance_delta.median > 0.0);
        assert!((p.bg_retention_delta.median - (-20.0)).abs() < 1e-9);
        assert!((cell_base.completion_rate - 1.0).abs() < 1e-12);
        let expected_hw = 3.182_446 * p.eta_cw_delta.se;
        assert!((p.eta_cw_delta.ci95_low - (p.eta_cw_delta.mean - expected_hw)).abs() < 1e-9);
        assert!((p.eta_cw_delta.ci95_high - (p.eta_cw_delta.mean + expected_hw)).abs() < 1e-9);
        // Verify Cornish-Fisher tail for df > 30 stays strictly above normal 1.959964.
        assert!(student_t_975(60) > 1.999 && student_t_975(60) < 2.002);
    }

    #[test]
    fn phase_shift_sub_regime_sla_static_pairing_and_nway_probe_serde() {
        assert_eq!(
            BenchRegime::parse("phase_shift_mixed").unwrap(),
            BenchRegime::PhaseShiftMixed
        );
        assert_eq!(BenchRegime::PhaseShiftMixed.as_str(), "phase_shift_mixed");

        assert_eq!(
            phase_sub_regime(BenchRegime::PhaseShiftMixed, 0.0, 1.0),
            BenchRegime::ComputeBoundFma
        );
        assert_eq!(
            phase_sub_regime(BenchRegime::PhaseShiftMixed, 0.349, 1.0),
            BenchRegime::ComputeBoundFma
        );
        assert_eq!(
            phase_sub_regime(BenchRegime::PhaseShiftMixed, 0.35, 1.0),
            BenchRegime::MemoryBoundTriad
        );
        assert_eq!(
            phase_sub_regime(BenchRegime::PhaseShiftMixed, 0.649, 1.0),
            BenchRegime::MemoryBoundTriad
        );
        assert_eq!(
            phase_sub_regime(BenchRegime::PhaseShiftMixed, 0.65, 1.0),
            BenchRegime::ComputeBoundFma
        );

        let fma_solo = SoloBaseline {
            regime: "compute_bound_fma".to_string(),
            solo_p50_ms: 0.025,
            solo_p95_ms: 0.040,
            solo_p99_ms: 0.050,
            sla_ms: 0.080,
            mean_sm_clock_mhz: 1500.0,
            sla_kcycles: 120.0,
            target_period_ms: derive_target_period_ms(BenchRegime::ComputeBoundFma, 0.025, 0.040),
            sub_regime_sla_ms: BTreeMap::new(),
            sub_regime_sla_kcycles: BTreeMap::new(),
            sub_regime_sm_clock_mhz: BTreeMap::new(),
            sub_regime_target_period_ms: BTreeMap::new(),
        };
        let triad_solo = SoloBaseline {
            regime: "memory_bound_triad".to_string(),
            solo_p50_ms: 0.040,
            solo_p95_ms: 0.060,
            solo_p99_ms: 0.075,
            sla_ms: 0.100,
            mean_sm_clock_mhz: 1500.0,
            sla_kcycles: 150.0,
            target_period_ms: derive_target_period_ms(BenchRegime::MemoryBoundTriad, 0.040, 0.060),
            sub_regime_sla_ms: BTreeMap::new(),
            sub_regime_sla_kcycles: BTreeMap::new(),
            sub_regime_sm_clock_mhz: BTreeMap::new(),
            sub_regime_target_period_ms: BTreeMap::new(),
        };
        assert!((fma_solo.target_period_ms - 0.25).abs() < 1e-12);
        assert!((triad_solo.target_period_ms - 2.5).abs() < 1e-12);
        assert!((derive_target_period_ms(BenchRegime::Fp16Gemm, 0.2, 0.3) - 3.5).abs() < 1e-12);

        let mixed_solo = compose_phase_shift_solo(&fma_solo, &triad_solo);
        // Per-sub-regime pre-registered schedule: 0.35 ms FMA, 2.5 ms Triad, strictly ordered.
        let sched = build_arrival_schedule(BenchRegime::PhaseShiftMixed, 1.0, &mixed_solo);
        assert!(sched.windows(2).all(|w| w[0].0 < w[1].0));
        let n_fma_sched = sched
            .iter()
            .filter(|&&(_, r)| r == BenchRegime::ComputeBoundFma)
            .count();
        let n_triad_sched = sched
            .iter()
            .filter(|&&(_, r)| r == BenchRegime::MemoryBoundTriad)
            .count();
        assert_eq!(n_fma_sched, 2000); // 2 * 350ms / 0.35ms
        assert_eq!(n_triad_sched, 120); // 300ms / 2.5ms

        // Clock normalization scales ONLY gpu_exec_ms (never queue_delay_ms):
        // At trial 1000 MHz vs solo 1500 MHz, gpu=0.120 ms normalizes to 0.080 ms == sla_ms (passes at queue=0),
        // while adding queue=0.010 ms pushes effective_ms to 0.090 ms > 0.080 ms (fails!).
        assert!(mixed_solo.sample_meets_sla(BenchRegime::ComputeBoundFma, 0.0, 0.120, 1000.0));
        assert!(!mixed_solo.sample_meets_sla(BenchRegime::ComputeBoundFma, 0.010, 0.120, 1000.0));
        // Higher trial clock (1800 vs 1500) must NOT penalize wall-clock queue_delay_ms:
        // queue=0.050 + gpu=0.025 * (1800/1500) = 0.050 + 0.030 = 0.080 <= 0.080 (passes!).
        assert!(mixed_solo.sample_meets_sla(BenchRegime::ComputeBoundFma, 0.050, 0.025, 1800.0));
        // Memory-BW sub-regime uses pure wall-clock SLA (invariant to SM clock drift).
        assert!(!mixed_solo.sample_meets_sla(BenchRegime::MemoryBoundTriad, 0.0, 0.120, 1000.0));
        assert!(mixed_solo.sample_meets_sla(BenchRegime::MemoryBoundTriad, 0.020, 0.080, 1800.0));

        let mut solos = BTreeMap::new();
        solos.insert("phase_shift_mixed".to_string(), mixed_solo);
        let mut trials = Vec::new();
        for rnd in 0..3 {
            let mut base = make_synthetic_trial(
                BenchRegime::PhaseShiftMixed,
                "unpartitioned",
                rnd,
                60,
                60,
                80.0,
                0.080,
                vec![0.10, 0.12, 0.07, 0.11],
                2000.0,
            );
            // Add 1 uncensored uncompleted FMA arrival (lower-bound 500 ms) to verify tail & offered denominator.
            base.samples.push(UrgentSample {
                response_ms: 500.0,
                gpu_exec_ms: None,
                sub_regime: BenchRegime::ComputeBoundFma,
                sla_met: false,
                completed: false,
            });
            base.urgent_offered_samples = 5;
            base.completion_rate = 0.8;
            base.sla_compliance_rate = 0.2; // 1 hit / 5 offered
            base.urgent_p99_ms = 500.0;
            trials.push(base);

            trials.push(make_synthetic_trial(
                BenchRegime::PhaseShiftMixed,
                "green_24u_36b",
                rnd,
                24,
                36,
                79.0,
                0.080,
                vec![0.05, 0.06, 0.07, 0.06],
                1500.0,
            ));
            let mut adapt = make_synthetic_trial(
                BenchRegime::PhaseShiftMixed,
                ADAPTIVE_ROOFLINE_LABEL,
                rnd,
                20,
                40,
                78.0,
                0.080,
                vec![0.04, 0.05, 0.06, 0.05],
                1750.0,
            );
            adapt.samples[2].sub_regime = BenchRegime::MemoryBoundTriad;
            adapt.adaptive_switches = Some(2 + rnd);
            trials.push(adapt);
        }

        let (summary, paired, vs_static) = aggregate(&trials, &solos, 42);
        let base_cell = &summary["phase_shift_mixed"]["unpartitioned"];
        assert!((base_cell.completion_rate - 0.8).abs() < 1e-12);
        assert_eq!(base_cell.total_urgent_samples, 12); // completed across 3 rounds
        assert!(base_cell.urgent_p99_ms > 400.0, "uncensored tail must enter p99");
        let base_fma = &base_cell.sub_regime_breakdown["compute_bound_fma"];
        assert_eq!(base_fma.offered, 15);
        assert_eq!(base_fma.completed, 12);
        assert!((base_fma.sla_compliance_rate - 0.2).abs() < 1e-12); // 3 hits / 15 offered (NOT / 12!)

        let adapt_cell = &summary["phase_shift_mixed"][ADAPTIVE_ROOFLINE_LABEL];
        assert_eq!(adapt_cell.adaptive_switches_median, Some(3.0));
        assert!(adapt_cell
            .sub_regime_breakdown
            .contains_key("compute_bound_fma"));
        assert!(adapt_cell
            .sub_regime_breakdown
            .contains_key("memory_bound_triad"));
        assert!(paired["phase_shift_mixed"].contains_key(ADAPTIVE_ROOFLINE_LABEL));
        assert!(vs_static["phase_shift_mixed"].contains_key("green_24u_36b"));
        let p_vs = &vs_static["phase_shift_mixed"]["green_24u_36b"];
        assert_eq!(p_vs.p99_delta_ms.n_rounds, 3);
        assert!(p_vs.p99_delta_ms.ci95_low <= p_vs.p99_delta_ms.mean);
        assert!(p_vs.p99_delta_ms.mean <= p_vs.p99_delta_ms.ci95_high);
        assert!((p_vs.bg_retention_delta.median - 12.5).abs() < 1e-9); // (1750 - 1500) / 2000 * 100
        assert!((p_vs.sla_compliance_delta.median - 0.0).abs() < 1e-9);

        // Sub-window energy estimation handles NVML wraparound, trapezoid fallback, and error when absent.
        assert!(
            (estimate_sub_window_energy_j(
                Some(u64::MAX - 499),
                Some(500),
                Some(50.0),
                Some(50.0),
                0.1
            )
            .unwrap()
                - 1.0)
                .abs()
                < 1e-6
        );
        assert!(
            (estimate_sub_window_energy_j(Some(10_000), Some(10_000), Some(60.0), Some(80.0), 0.1)
                .unwrap()
                - 7.0)
                .abs()
                < 1e-9
        );
        assert!(matches!(
            estimate_sub_window_energy_j(None, None, None, None, 0.1),
            Err(CoreWeirError::Nvml(_))
        ));

        let probe = NwaySplitProbeReport {
            requested_sms: vec![8, 8, 44],
            actual_sms: vec![8, 8, 44],
            observed_smid_counts: vec![8, 8, 44],
            pairwise_disjoint: true,
            exact_sm_coverage: true,
            probe_ms: 4.2,
        };
        let encoded = serde_json::to_string(&probe).unwrap();
        let decoded: NwaySplitProbeReport = serde_json::from_str(&encoded).unwrap();
        assert_eq!(probe, decoded);
    }
}
