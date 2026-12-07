use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Duration;

use serde::{Deserialize, Serialize};

use crate::error::{CoreWeirError, Result};
use crate::silicon::DeviceSmInfo;

/// Condition label used by the live roofline controller inside `phase_shift_mixed`.
pub const ADAPTIVE_ROOFLINE_LABEL: &str = "adaptive_roofline";

fn default_open_loop() -> bool {
    true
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
    pub(super) fn uses_sm_clock_normalized_sla(self) -> bool {
        !matches!(self, Self::MemoryBoundTriad)
    }
}

/// Resolves the active sub-regime at `elapsed_s` within a window of length `window_s`.
///
/// For [`BenchRegime::PhaseShiftMixed`], runs 35% `ComputeBoundFma`, 30% `MemoryBoundTriad`,
/// and 35% `ComputeBoundFma`.
#[inline]
pub(super) fn phase_sub_regime(regime: BenchRegime, elapsed_s: f64, window_s: f64) -> BenchRegime {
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

/// Configuration for [`crate::bench::run_benchmark`].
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
    /// Urgent SM targets to pre-allocate in `GreenContextPool` (default `[8, 16, 24]`).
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

impl BenchConfig {
    /// Validates core runtime parameters (`rounds`, `window_s`, `warmup_s`, `regimes`).
    pub(super) fn validate_runtime(&self) -> Result<()> {
        if self.rounds == 0 || !self.window_s.is_finite() || self.window_s <= 0.0 {
            return Err(CoreWeirError::Cuda {
                code: -1,
                message: "rounds must be >= 1 and window_s must be finite and positive".to_string(),
            });
        }
        if Duration::try_from_secs_f64(self.window_s).is_err() {
            return Err(CoreWeirError::Cuda {
                code: -1,
                message: format!("window_s out of Duration range: {}", self.window_s),
            });
        }
        if !self.warmup_s.is_finite()
            || self.warmup_s < 0.0
            || Duration::try_from_secs_f64(self.warmup_s).is_err()
        {
            return Err(CoreWeirError::Cuda {
                code: -1,
                message: format!(
                    "warmup_s must be finite and non-negative, got {}",
                    self.warmup_s
                ),
            });
        }
        if self.regimes.is_empty() {
            return Err(CoreWeirError::Cuda {
                code: -1,
                message: "At least one benchmark regime must be selected".to_string(),
            });
        }
        Ok(())
    }

    /// Validates full benchmark configuration including non-empty positive SM `targets`.
    pub fn validate(&self) -> Result<()> {
        self.validate_runtime()?;
        if self.targets.is_empty() || self.targets.iter().any(|&t| t <= 0) {
            return Err(CoreWeirError::Cuda {
                code: -1,
                message: "targets must be non-empty with all values > 0".to_string(),
            });
        }
        Ok(())
    }

    /// Parses CLI strings and returns a validated [`BenchConfig`].
    pub fn from_cli_args(
        rounds: usize,
        window_s: f64,
        warmup_s: f64,
        targets: Vec<i32>,
        regimes: &[String],
        seed: u64,
        output_path: Option<PathBuf>,
    ) -> Result<Self> {
        let parsed_regimes = regimes
            .iter()
            .map(|s| BenchRegime::parse(s))
            .collect::<Result<Vec<_>>>()?;
        let cfg = Self {
            rounds,
            window_s,
            warmup_s,
            targets,
            regimes: parsed_regimes,
            seed,
            output_path,
            ..Self::default()
        };
        cfg.validate()?;
        Ok(cfg)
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
    pub(super) fn sample_meets_sla(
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
pub(super) struct UrgentSample {
    /// Total response latency (completed `queue + gpu`, or uncensored lower bound `window_ms - arrival_ms`).
    pub(super) response_ms: f64,
    /// Pure GPU-side `cudaEventElapsedTime` (`None` for arrivals still in flight or queued at `t_end`).
    pub(super) gpu_exec_ms: Option<f64>,
    pub(super) sub_regime: BenchRegime,
    pub(super) sla_met: bool,
    pub(super) completed: bool,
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
    pub(super) samples: Vec<UrgentSample>,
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

/// Complete serializable output of [`crate::bench::run_benchmark`].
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
