//! Online roofline workload regime classifier and primal-dual $\eta_{\mathrm{CW}}$ controller.
//!
//! Operates over any [`GpuPartitionBackend`] (native CUDA Green Contexts or CUDA Stream
//! Priorities) and also exposes a pure-Rust slice interface
//! ([`RooflineEtaController::observe_profiles`]) with $O(1)$ profile switching, a reusable
//! `p95`/`p99` quantile scratch buffer, and a bounded decision ring.
//!
//! ### Mathematical Formulation
//! At each control window $t$, given urgent tail latency $p95_t$, target $\mathrm{SLA}$,
//! SLA-compliant urgent completions $U_t^{\mathrm{ok}}$, and window energy $E_t \ge 10^{-3}\,\mathrm{J}$:
//!
//! $$\eta_{\mathrm{CW},t} = \frac{U_t^{\mathrm{ok}}}{E_t}$$
//!
//! The controller updates the dual SLA shadow price $\lambda_t \ge 0$ via projected subgradient
//! ascent:
//!
//! $$\lambda_{t+1} = \mathrm{clip}\!\left(\lambda_t + \alpha_{\mathrm{dual}} \cdot \frac{p95_t - \mathrm{SLA}}{\mathrm{SLA}},\; 0,\; \lambda_{\max}\right)$$
//!
//! and evaluates each candidate partition profile $i$ observed in the current `regime_epoch` via
//! its empirical EWMA Lagrangian utility
//!
//! $$J_i = \widehat{\eta}_{\mathrm{CW}}(i) - \lambda_t \cdot S_{\eta,t} \cdot \max\!\left(0,\; \frac{\widehat{p95}_i}{\mathrm{SLA}} - 1\right) + \beta_{\mathrm{ucb},i}$$
//!
//! where $S_{\eta,t}$ is a decaying scale reference ($\max(1, 0.98 S_{\eta,t-1}, \eta_{\mathrm{CW},t})$)
//! ensuring dimensional homogeneity across micro-kernels and large GEMM batches, and
//! $\beta_{\mathrm{ucb},i}$ is a bounded staleness exploration bonus applied to SLA-safe profiles.
//!
//! ### Cross-Regime Epoch Isolation & Safety Guards
//! - **Regime epochs:** Confirmed transitions in [`WorkloadRegime`] increment `regime_epoch`,
//!   invalidating stale cross-regime `ProfileStats` and resetting classifier baselines and SM
//!   elasticity so high-contention compute baselines never mask memory-bandwidth regressions.
//! - **Active unpartitioned probe (`probe_unpart`):** When `MemoryBandwidthBound` is confirmed while
//!   operating on a partitioned slice and profile `0` is stale in the current epoch, the controller
//!   executes a one-window probe of profile `0` to measure the true unpartitioned baseline directly.
//! - **Thermal safety barrier:** Immediate fallback to profile `0` when thermally throttled or
//!   below `min_thermal_headroom_c`.
//! - **Memory-bandwidth contention rollback:** Immediate rollback to profile `0` and blocking
//!   narrow slices for `mem_block_steps` when `MemoryBandwidthBound` regresses normalized cycles.
//! - **Hysteresis + severe-breach bypass:** `p95 > severe_breach_mult * sla_ms` bypasses cooldown.
//! - **Dynamic power-cap advisor:** Trims board power cap by `5-10%` above `min_power_w` on
//!   sustained latency slack and restores nominal cap immediately on `p95 > 0.90 * sla_ms`.

use std::cmp::Ordering;
use std::collections::VecDeque;
use std::fmt::{self, Write as _};
use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::backend::{GpuPartitionBackend, PartitionProfile};
use crate::error::{CoreWeirError, Result};
use crate::nvml::GpuSnapshot;

/// Minimum window energy (1 mJ) required to update empirical `eta_cw` statistics.
const MIN_VALID_ENERGY_J: f64 = 1e-3;

/// Per-step decay factor on `max_observed_eta_cw` so transient spikes decay smoothly.
const ETA_SCALE_DECAY: f64 = 0.98;

/// Online-inferred GPU execution regime on the compute/tensor/memory roofline.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum WorkloadRegime {
    /// SM ALU/FMA pipeline limited; strong positive SM scaling elasticity, low DRAM bus load.
    ComputeBound,
    /// Matrix/Tensor Core limited; strong positive SM elasticity with high power/L2 feed.
    TensorBound,
    /// Shared DRAM/L2 bandwidth saturated (`mem_util >= threshold`) with low SM elasticity
    /// or narrow-slice tail latency regression.
    MemoryBandwidthBound,
    /// Intermediate memory utilization or fluctuating compute/memory sensitivity.
    Mixed,
    /// Low GPU utilization (`< 10%`) and low request arrival rate.
    Idle,
}

impl WorkloadRegime {
    /// Canonical snake_case identifier for logs and CLI output.
    #[inline]
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::ComputeBound => "compute_bound",
            Self::TensorBound => "tensor_bound",
            Self::MemoryBandwidthBound => "memory_bandwidth_bound",
            Self::Mixed => "mixed",
            Self::Idle => "idle",
        }
    }
}

impl fmt::Display for WorkloadRegime {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Online EWMA classifier estimating SM scaling elasticity and roofline bottleneck regime.
#[derive(Debug, Clone)]
pub struct RegimeClassifier {
    alpha: f64,
    ewma_kcycles: f64,
    ewma_mem_util_pct: Option<f64>,
    ewma_gpu_util_pct: Option<f64>,
    ewma_power_ratio: f64,
    ewma_elasticity: f64,
    elasticity_samples: usize,
    unpart_baseline_kcycles: Option<f64>,
    prev_partitioned_obs: Option<(u32, f64)>,
    prev_any_obs: Option<(u32, bool, f64)>,
    was_high_mem: bool,
    regression_ttl: usize,
    initialized: bool,
    regime: WorkloadRegime,
}

impl RegimeClassifier {
    /// Creates a new online regime classifier with EWMA smoothing factor `alpha` in `(0, 1]`.
    #[must_use]
    pub fn new(alpha: f64) -> Self {
        let alpha = if alpha.is_finite() {
            alpha.clamp(0.05, 1.0)
        } else {
            0.35
        };
        Self {
            alpha,
            ewma_kcycles: 0.0,
            ewma_mem_util_pct: None,
            ewma_gpu_util_pct: None,
            ewma_power_ratio: 0.70,
            ewma_elasticity: 0.50,
            elasticity_samples: 0,
            unpart_baseline_kcycles: None,
            prev_partitioned_obs: None,
            prev_any_obs: None,
            was_high_mem: false,
            regression_ttl: 0,
            initialized: false,
            regime: WorkloadRegime::Idle,
        }
    }

    /// Resets regime-dependent baseline cycles and elasticity estimates upon a confirmed
    /// regime epoch transition.
    pub fn reset_for_new_epoch(&mut self, next_regime: WorkloadRegime) {
        self.unpart_baseline_kcycles = None;
        self.prev_partitioned_obs = None;
        self.prev_any_obs = None;
        self.elasticity_samples = 0;
        self.ewma_elasticity = match next_regime {
            WorkloadRegime::MemoryBandwidthBound => 0.0,
            WorkloadRegime::Idle => 0.0,
            _ => 0.50,
        };
        if next_regime != WorkloadRegime::MemoryBandwidthBound {
            self.regression_ttl = 0;
        }
    }

    /// Marks narrow-slice regression active for `ttl_steps` windows (e.g. after `probe_unpart`
    /// confirms unpartitioned strictly outperforms the partitioned slice in `MemoryBandwidthBound`).
    pub fn flag_narrow_regression(&mut self, ttl_steps: usize) {
        self.regression_ttl = self.regression_ttl.max(ttl_steps.max(2));
    }

    /// Smoothed clock-normalized p95 latency (`kcycles`).
    #[inline]
    #[must_use]
    pub fn ewma_kcycles(&self) -> f64 {
        self.ewma_kcycles
    }

    /// Smoothed memory controller utilization percentage in `[0, 100]` (`0.0` until observed).
    #[inline]
    #[must_use]
    pub fn ewma_mem_util_pct(&self) -> f64 {
        self.ewma_mem_util_pct.unwrap_or(0.0)
    }

    /// Smoothed GPU compute utilization percentage in `[0, 100]` (`0.0` until observed).
    #[inline]
    #[must_use]
    pub fn ewma_gpu_util_pct(&self) -> f64 {
        self.ewma_gpu_util_pct.unwrap_or(0.0)
    }

    /// Empirical SM elasticity $\hat{\epsilon} = -\Delta \ln(\mathrm{kCycles}) / \Delta \ln(\mathrm{SM}_{\mathrm{urgent}})$.
    #[inline]
    #[must_use]
    pub fn sm_elasticity(&self) -> f64 {
        self.ewma_elasticity
    }

    /// Whether narrow-slice tail latency regression relative to unpartitioned baseline is active.
    #[inline]
    #[must_use]
    pub fn narrow_slice_regression(&self) -> bool {
        self.regression_ttl > 0
    }

    /// Latest classified [`WorkloadRegime`].
    #[inline]
    #[must_use]
    pub fn regime(&self) -> WorkloadRegime {
        self.regime
    }

    /// Updates empirical SM scaling elasticity directly from a canary slice vs main slice
    /// latency pair (`canary_sms` != `main_sms`), avoiding any fallback to `unpartitioned`.
    pub fn observe_canary_pair(
        &mut self,
        canary_p95_ms: f64,
        canary_sms: u32,
        main_p95_ms: f64,
        main_sms: u32,
    ) -> Option<f64> {
        if !canary_p95_ms.is_finite()
            || canary_p95_ms <= 0.0
            || !main_p95_ms.is_finite()
            || main_p95_ms <= 0.0
            || canary_sms == 0
            || main_sms == 0
            || canary_sms == main_sms
        {
            return None;
        }
        let d_ln_sm = (f64::from(main_sms) / f64::from(canary_sms)).ln();
        if d_ln_sm.abs() <= 1e-6 {
            return None;
        }
        let d_ln_lat = (main_p95_ms / canary_p95_ms).ln();
        let eps = (-d_ln_lat / d_ln_sm).clamp(-2.0, 3.0);
        if self.elasticity_samples == 0 {
            self.ewma_elasticity = eps;
        } else {
            self.ewma_elasticity = (1.0 - self.alpha) * self.ewma_elasticity + self.alpha * eps;
        }
        self.elasticity_samples += 1;
        Some(eps)
    }

    /// Updates EWMA telemetry, empirical SM elasticity, and regime classification.
    #[allow(clippy::too_many_arguments)]
    pub fn observe(
        &mut self,
        urgent_units: u32,
        is_partitioned: bool,
        p95_kcycles: f64,
        sample_rate_hz: f64,
        snapshot: &GpuSnapshot,
        mem_bw_threshold_pct: u32,
        idle_sample_rate_hz: f64,
        mem_block_steps: usize,
    ) -> WorkloadRegime {
        let a = self.alpha;
        let pwr_ratio = match (snapshot.power_w, snapshot.power_limit_w) {
            (Some(p), Some(lim)) if lim > 1.0 => (p / lim).clamp(0.0, 1.5),
            _ => self.ewma_power_ratio,
        };

        if let Some(raw_gpu_u) = snapshot.gpu_util_pct {
            let gpu_u = f64::from(raw_gpu_u).clamp(0.0, 100.0);
            self.ewma_gpu_util_pct = Some(match self.ewma_gpu_util_pct {
                Some(prev) => (1.0 - a) * prev + a * gpu_u,
                None => gpu_u,
            });
        }
        if let Some(raw_mem_u) = snapshot.mem_util_pct {
            let mem_u = f64::from(raw_mem_u).clamp(0.0, 100.0);
            self.ewma_mem_util_pct = Some(match self.ewma_mem_util_pct {
                Some(prev) => {
                    // Step-change phase shifts (> 25 percentage points jump in DRAM utilization)
                    // adapt faster so 300-400 ms phase windows are not masked by old-regime lag.
                    let a_mem = if (mem_u - prev).abs() > 25.0 {
                        a.max(0.68)
                    } else {
                        a
                    };
                    (1.0 - a_mem) * prev + a_mem * mem_u
                }
                None => mem_u,
            });
        }

        if !self.initialized {
            self.ewma_kcycles = p95_kcycles.max(0.0);
            self.ewma_power_ratio = pwr_ratio;
            self.initialized = true;
        } else {
            self.ewma_kcycles = (1.0 - a) * self.ewma_kcycles + a * p95_kcycles.max(0.0);
            if snapshot.power_w.is_some() && snapshot.power_limit_w.is_some() {
                self.ewma_power_ratio = (1.0 - a) * self.ewma_power_ratio + a * pwr_ratio;
            }
        }

        let mem_thresh = f64::from(mem_bw_threshold_pct);
        let now_high_mem = self.ewma_mem_util_pct.is_some_and(|m| m >= mem_thresh);
        if now_high_mem != self.was_high_mem {
            // Crossing the DRAM saturation boundary invalidates SM elasticity measured in the
            // opposite memory regime.
            self.was_high_mem = now_high_mem;
            self.prev_partitioned_obs = None;
            self.prev_any_obs = None;
            self.elasticity_samples = 0;
            self.ewma_elasticity = if now_high_mem { 0.0 } else { 0.50 };
        }

        if self.regression_ttl > 0 {
            self.regression_ttl -= 1;
        }

        if !is_partitioned && p95_kcycles > 0.0 {
            self.unpart_baseline_kcycles = Some(match self.unpart_baseline_kcycles {
                Some(prev) => (1.0 - a) * prev + a * p95_kcycles,
                None => p95_kcycles,
            });
        }

        // Detect narrow-slice tail regression against current-epoch unpartitioned baseline.
        if is_partitioned && p95_kcycles > 0.0 {
            if let Some(base_kc) = self.unpart_baseline_kcycles {
                if base_kc > 1e-6 && p95_kcycles > base_kc * 1.05 {
                    self.regression_ttl = mem_block_steps.max(2);
                } else if base_kc > 1e-6 && p95_kcycles < base_kc * 0.90 && !now_high_mem {
                    self.regression_ttl = 0;
                    if self.elasticity_samples == 0 {
                        self.ewma_elasticity = 0.65;
                        self.elasticity_samples = 1;
                    }
                }
            }
        }

        // Empirical SM elasticity across distinct isolated urgent SM counts within same memory band:
        // \hat{\epsilon} = -\Delta \ln(kCycles) / \Delta \ln(SM_urgent)
        let u_cur = urgent_units.max(1);
        if is_partitioned && p95_kcycles > 1e-9 {
            if let Some((u_prev, kc_prev)) = self.prev_partitioned_obs {
                if u_prev != u_cur && kc_prev > 1e-9 {
                    let d_ln_sm = (f64::from(u_cur) / f64::from(u_prev)).ln();
                    let d_ln_kc = (p95_kcycles / kc_prev).ln();
                    if d_ln_sm.abs() > 1e-6 {
                        let eps = (-d_ln_kc / d_ln_sm).clamp(-2.0, 3.0);
                        if self.elasticity_samples == 0 {
                            self.ewma_elasticity = eps;
                        } else {
                            self.ewma_elasticity = (1.0 - a) * self.ewma_elasticity + a * eps;
                        }
                        self.elasticity_samples += 1;
                    }
                }
            }
            self.prev_partitioned_obs = Some((u_cur, p95_kcycles));
        } else if let Some((u_prev, prev_part, kc_prev)) = self.prev_any_obs {
            if !prev_part && !is_partitioned && u_prev != u_cur && kc_prev > 1e-9 && p95_kcycles > 1e-9
            {
                let d_ln_sm = (f64::from(u_cur) / f64::from(u_prev)).ln();
                let d_ln_kc = (p95_kcycles / kc_prev).ln();
                if d_ln_sm.abs() > 1e-6 {
                    let eps = (-d_ln_kc / d_ln_sm).clamp(-2.0, 3.0);
                    self.ewma_elasticity = if self.elasticity_samples == 0 {
                        eps
                    } else {
                        (1.0 - a) * self.ewma_elasticity + a * eps
                    };
                    self.elasticity_samples += 1;
                }
            }
        }
        self.prev_any_obs = Some((u_cur, is_partitioned, p95_kcycles));

        let unproven_or_low_elasticity =
            self.elasticity_samples == 0 || self.ewma_elasticity < 0.15;

        self.regime = if self.ewma_gpu_util_pct.is_some_and(|g| g < 10.0)
            && sample_rate_hz < idle_sample_rate_hz
        {
            WorkloadRegime::Idle
        } else if now_high_mem && (unproven_or_low_elasticity || self.regression_ttl > 0) {
            WorkloadRegime::MemoryBandwidthBound
        } else if self.ewma_gpu_util_pct.is_some_and(|g| g >= 55.0)
            && self.ewma_elasticity >= 0.15
            && self.ewma_mem_util_pct.is_none_or(|m| m < mem_thresh * 0.88)
        {
            if self.ewma_mem_util_pct.is_some_and(|m| m >= 30.0) && self.ewma_power_ratio >= 0.86 {
                WorkloadRegime::TensorBound
            } else {
                WorkloadRegime::ComputeBound
            }
        } else {
            WorkloadRegime::Mixed
        };

        self.regime
    }
}

/// Configuration for [`RooflineEtaController`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RooflineConfig {
    /// EWMA smoothing factor in `(0, 1]` for per-profile utility, latency, and telemetry.
    pub alpha_ewma: f64,
    /// Primal-dual step size $\alpha_{\mathrm{dual}}$ updating shadow price $\lambda_t$.
    pub alpha_dual: f64,
    /// Upper clamp bound $\lambda_{\max}$ on the SLA shadow price.
    pub lambda_max: f64,
    /// Bounded UCB exploration weight applied to stale SLA-safe profiles.
    pub ucb_explore_bonus: f64,
    /// Control steps without visiting a safe profile before UCB staleness bonus activates.
    pub stale_profile_steps: usize,
    /// Consecutive windows required to confirm regime transitions, mild switches, or power trims.
    pub confirm_steps: usize,
    /// Cooldown windows held after a partition switch (bypassed by severe breaches).
    pub cooldown_steps: usize,
    /// Severe SLA breach multiplier (`p95 > severe_breach_mult * sla_ms` bypasses cooldown).
    pub severe_breach_mult: f64,
    /// Latency fraction below `sla_ms` triggering SM reclamation consideration.
    pub down_margin: f64,
    /// Minimum required thermal headroom in °C before triggering thermal fallback to profile `0`.
    pub min_thermal_headroom_c: f64,
    /// Memory controller utilization threshold (%) indicating DRAM bandwidth contention.
    pub mem_bw_threshold_pct: u32,
    /// Number of windows to block narrow slices after a memory-bandwidth rollback.
    pub mem_block_steps: usize,
    /// Enables the dynamic DVFS power-cap advisor when supported by the device.
    pub enable_power_cap_advisor: bool,
    /// Urgent latency ratio (`p95 < power_slack_ratio * sla_ms`) required to trim power cap.
    pub power_slack_ratio: f64,
    /// Urgent latency ratio (`p95 > power_restore_ratio * sla_ms`) restoring nominal power cap.
    pub power_restore_ratio: f64,
    /// Fractional power-cap trim step in `[0.05, 0.10]` (default `0.075` = 7.5%).
    pub power_trim_step_frac: f64,
    /// Minimum recommended board power cap in Watts (default `85.0` W near static/dynamic knee).
    pub min_power_w: f64,
    /// Optional nominal/ceiling board power budget in Watts (overrides snapshot limit if set).
    pub max_power_w: Option<f64>,
    /// Arrival sample rate (Hz) below which `< 10%` GPU utilization classifies as `Idle`.
    pub idle_sample_rate_hz: f64,
    /// Bounded ring capacity for `history`.
    pub history_cap: usize,
}

impl Default for RooflineConfig {
    fn default() -> Self {
        Self {
            alpha_ewma: 0.35,
            alpha_dual: 2.5,
            lambda_max: 50.0,
            ucb_explore_bonus: 0.12,
            stale_profile_steps: 10,
            confirm_steps: 2,
            cooldown_steps: 1,
            severe_breach_mult: 1.5,
            down_margin: 0.58,
            min_thermal_headroom_c: 8.0,
            mem_bw_threshold_pct: 60,
            mem_block_steps: 6,
            enable_power_cap_advisor: true,
            power_slack_ratio: 0.65,
            power_restore_ratio: 0.90,
            power_trim_step_frac: 0.075,
            min_power_w: 85.0,
            max_power_w: None,
            idle_sample_rate_hz: 5.0,
            history_cap: 4096,
        }
    }
}

/// Borrowed observation window passed into [`RooflineEtaController`].
#[derive(Debug, Clone, Copy)]
pub struct RooflineObservation<'a> {
    /// Per-launch urgent kernel latencies in milliseconds for this window.
    pub latencies_ms: &'a [f64],
    /// Total urgent operations completed during `duration_s`.
    pub urgent_ops_completed: u64,
    /// Background throughput progress completed during `duration_s`.
    pub bg_progress: f64,
    /// Window energy consumed in Joules.
    pub energy_j: f64,
    /// Window duration in seconds (`> 0`).
    pub duration_s: f64,
    /// Telemetry snapshot captured for this window.
    pub snapshot: &'a GpuSnapshot,
}

/// Control decision and telemetry diagnostics emitted by [`RooflineEtaController`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RooflineDecision {
    /// Monotonic 1-based control step index.
    pub step: usize,
    /// Active partition label prior to this step.
    pub previous_label: String,
    /// Active partition label selected for the next step.
    pub next_label: String,
    /// Control action (`"hold"`, `"step_up"`, `"step_down"`, `"explore"`, `"probe_unpart"`,
    /// `"rollback_mem_bound"`, `"rollback_regression"`, `"thermal_fallback"`).
    pub action: String,
    /// Concise physical/mathematical explanation for the action.
    pub reason: String,
    /// Classified roofline workload regime.
    pub regime: WorkloadRegime,
    /// Empirical urgent p95 latency in milliseconds.
    pub observed_p95_ms: f64,
    /// Empirical urgent p99 latency in milliseconds.
    pub observed_p99_ms: f64,
    /// Regime-appropriate clock-normalized urgent p95 (`sm_clock_mhz` in compute/tensor regimes;
    /// `mem_clock_mhz` or `1000 * p95_ms` in `MemoryBandwidthBound`).
    pub p95_kcycles: f64,
    /// Active urgent latency SLA target in milliseconds.
    pub sla_ms: f64,
    /// Empirical SLA-compliant urgent operations per Joule in this window.
    pub eta_cw: f64,
    /// Updated Lagrange multiplier (SLA shadow price $\lambda_{t+1}$).
    pub dual_lambda: f64,
    /// Optional DVFS board power cap recommendation in Watts.
    pub recommended_power_cap_w: Option<f64>,
    /// Host-side profile switch cost in milliseconds (`0.0` on hold).
    pub switch_cost_ms: f64,
}

#[derive(Debug, Clone, Copy, Default)]
struct ProfileStats {
    regime_epoch: u64,
    visits: usize,
    energy_visits: usize,
    last_visit_step: usize,
    ewma_eta_cw: f64,
    ewma_p95_ms: f64,
    ewma_p95_kcycles: f64,
    ewma_bg_rate: f64,
}

impl ProfileStats {
    #[inline]
    fn is_valid_in(&self, epoch: u64) -> bool {
        self.regime_epoch == epoch && self.visits > 0
    }
}

#[derive(Debug, Clone, Copy)]
struct TransitionRecord {
    epoch: u64,
    to_idx: usize,
    prev_kcycles: f64,
    prev_urgent_units: u32,
}

#[derive(Debug, Clone, Copy)]
struct PendingUnpartProbe {
    epoch: u64,
    from_idx: usize,
    part_urgent_units: u32,
    part_p95_ms: f64,
}

/// Primal-dual $\eta_{\mathrm{CW}}$ roofline controller with $O(1)$ profile switching, reusable
/// `p95`/`p99` quantile scratch buffer, regime-epoch baseline isolation, active unpartitioned
/// memory-bandwidth probing (`probe_unpart`), and thermal barrier override.
pub struct RooflineEtaController {
    sla_ms: f64,
    cfg: RooflineConfig,
    classifier: RegimeClassifier,
    active_idx: usize,
    step: usize,
    regime_epoch: u64,
    confirmed_regime: Option<WorkloadRegime>,
    candidate_regime: Option<(WorkloadRegime, usize)>,
    pending_probe: Option<PendingUnpartProbe>,
    dual_lambda: f64,
    max_observed_eta_cw: f64,
    breach_streak: usize,
    slack_streak: usize,
    power_slack_streak: usize,
    cooldown_left: usize,
    blocked_narrow_steps: usize,
    blocked_max_urgent_units: u32,
    last_transition: Option<TransitionRecord>,
    last_epoch_sm_clock_mhz: Option<u32>,
    epoch_uses_clock_kc: Option<bool>,
    nominal_power_w: Option<f64>,
    current_power_cap_w: Option<f64>,
    profile_stats: Vec<ProfileStats>,
    scratch: Vec<f64>,
    history: VecDeque<RooflineDecision>,
}

impl RooflineEtaController {
    /// Creates a new primal-dual roofline controller initialized at profile `0` (`"unpartitioned"`).
    pub fn new(sla_ms: f64, cfg: RooflineConfig) -> Result<Self> {
        if !sla_ms.is_finite() || sla_ms <= 0.0 {
            return Err(CoreWeirError::Backend(format!(
                "sla_ms must be finite and > 0, got {sla_ms}"
            )));
        }
        if !cfg.alpha_dual.is_finite() || cfg.alpha_dual < 0.0 {
            return Err(CoreWeirError::Backend(format!(
                "alpha_dual must be finite and >= 0, got {}",
                cfg.alpha_dual
            )));
        }
        if !cfg.lambda_max.is_finite() || cfg.lambda_max <= 0.0 {
            return Err(CoreWeirError::Backend(format!(
                "lambda_max must be finite and > 0, got {}",
                cfg.lambda_max
            )));
        }

        let history_cap = cfg.history_cap.max(1);
        let alpha_ewma = if cfg.alpha_ewma.is_finite() {
            cfg.alpha_ewma.clamp(0.05, 1.0)
        } else {
            0.35
        };
        let trim = if cfg.power_trim_step_frac.is_finite() {
            cfg.power_trim_step_frac.clamp(0.05, 0.10)
        } else {
            0.075
        };

        let clean_cfg = RooflineConfig {
            alpha_ewma,
            confirm_steps: cfg.confirm_steps.max(1),
            severe_breach_mult: cfg.severe_breach_mult.max(1.05),
            power_trim_step_frac: trim,
            history_cap,
            ..cfg
        };

        Ok(Self {
            sla_ms,
            classifier: RegimeClassifier::new(alpha_ewma),
            nominal_power_w: clean_cfg.max_power_w,
            current_power_cap_w: clean_cfg.max_power_w,
            cfg: clean_cfg,
            active_idx: 0,
            step: 0,
            regime_epoch: 1,
            confirmed_regime: None,
            candidate_regime: None,
            pending_probe: None,
            dual_lambda: 0.0,
            max_observed_eta_cw: 1.0,
            breach_streak: 0,
            slack_streak: 0,
            power_slack_streak: 0,
            cooldown_left: 0,
            blocked_narrow_steps: 0,
            blocked_max_urgent_units: 0,
            last_transition: None,
            last_epoch_sm_clock_mhz: None,
            epoch_uses_clock_kc: None,
            profile_stats: Vec::with_capacity(16),
            scratch: Vec::with_capacity(4096),
            history: VecDeque::with_capacity(history_cap.min(4096)),
        })
    }

    /// Current urgent latency SLA target in milliseconds.
    #[inline]
    #[must_use]
    pub fn sla_ms(&self) -> f64 {
        self.sla_ms
    }

    /// Monotonic regime epoch counter (increments on every confirmed regime transition).
    #[inline]
    #[must_use]
    pub fn regime_epoch(&self) -> u64 {
        self.regime_epoch
    }

    /// Updates the urgent latency SLA target dynamically (e.g. downward from L1/L2).
    pub fn set_sla_ms(&mut self, sla_ms: f64) -> Result<()> {
        if !sla_ms.is_finite() || sla_ms <= 0.0 {
            return Err(CoreWeirError::Backend(format!(
                "sla_ms must be finite and > 0, got {sla_ms}"
            )));
        }
        self.sla_ms = sla_ms;
        Ok(())
    }

    /// Enables or disables the dynamic DVFS power-cap advisor (e.g. disabled by `L1` if OS/driver
    /// denies `set_power_limit_w` permissions).
    pub fn set_power_cap_advisor_enabled(&mut self, enabled: bool) {
        self.cfg.enable_power_cap_advisor = enabled;
        if !enabled {
            self.current_power_cap_w = None;
            self.power_slack_streak = 0;
        }
    }

    /// Updates the ceiling board power budget dynamically (e.g. downward from L1/L2/L3).
    pub fn set_power_budget_w(&mut self, max_power_w: Option<f64>) {
        let valid = max_power_w.filter(|w| w.is_finite() && *w > 0.0);
        self.cfg.max_power_w = valid;
        if let Some(cap) = valid {
            let bounded = cap.max(self.cfg.min_power_w);
            self.nominal_power_w = Some(bounded);
            if let Some(cur) = self.current_power_cap_w {
                if cur > bounded {
                    self.current_power_cap_w = Some(bounded);
                }
            } else if self.cfg.enable_power_cap_advisor {
                self.current_power_cap_w = Some(bounded);
            }
        }
    }

    /// Currently active partition profile index.
    #[inline]
    #[must_use]
    pub fn active_index(&self) -> usize {
        self.active_idx
    }

    /// Synchronizes the controller's active profile index after a fast-timescale CBF switch.
    #[inline]
    pub fn sync_active_index(&mut self, idx: usize) {
        self.active_idx = idx;
    }

    /// Records a sparse canary-slice probe latency alongside the concurrent main-slice latency
    /// to update SM scaling elasticity without dropping main traffic to `unpartitioned`.
    pub fn observe_canary_probe(
        &mut self,
        canary_p95_ms: f64,
        canary_sms: u32,
        main_p95_ms: f64,
        main_sms: u32,
    ) -> Option<f64> {
        self.classifier
            .observe_canary_pair(canary_p95_ms, canary_sms, main_p95_ms, main_sms)
    }

    /// Current SLA shadow price (Lagrange multiplier $\lambda_t$).
    #[inline]
    #[must_use]
    pub fn dual_lambda(&self) -> f64 {
        self.dual_lambda
    }

    /// Reference to the embedded online [`RegimeClassifier`].
    #[inline]
    #[must_use]
    pub fn classifier(&self) -> &RegimeClassifier {
        &self.classifier
    }

    /// Latest recommended board power cap in Watts, if active.
    #[inline]
    #[must_use]
    pub fn recommended_power_cap_w(&self) -> Option<f64> {
        self.current_power_cap_w
    }

    /// Bounded history of [`RooflineDecision`] records (newest at back).
    #[inline]
    #[must_use]
    pub fn history(&self) -> &VecDeque<RooflineDecision> {
        &self.history
    }

    /// Linear-interpolated `(p95_ms, p99_ms)` quantile computation reusing `self.scratch`
    /// and `select_nth_unstable_by`.
    pub fn compute_p95_p99(&mut self, latencies_ms: &[f64]) -> Result<(f64, f64)> {
        let (p95, p99, _) = self.compute_quantiles_and_hits(latencies_ms)?;
        Ok((p95, p99))
    }

    fn compute_quantiles_and_hits(&mut self, latencies_ms: &[f64]) -> Result<(f64, f64, usize)> {
        if latencies_ms.is_empty() {
            return Ok((0.0, 0.0, 0));
        }
        self.scratch.clear();
        let sla = self.sla_ms;
        let mut hits = 0usize;
        for &v in latencies_ms {
            if !v.is_finite() || v < 0.0 {
                return Err(CoreWeirError::Backend(format!(
                    "Latency sample must be finite and >= 0, got {v}"
                )));
            }
            if v <= sla {
                hits += 1;
            }
            self.scratch.push(v);
        }

        let n = self.scratch.len();
        if n == 1 {
            let v = self.scratch[0];
            return Ok((v, v, hits));
        }

        let cmp = |a: &f64, b: &f64| a.partial_cmp(b).unwrap_or(Ordering::Equal);

        let pos95 = 0.95 * ((n - 1) as f64);
        let lo95 = pos95.floor() as usize;
        let hi95 = pos95.ceil() as usize;

        let (_, lo95_ref, tail95) = self.scratch.select_nth_unstable_by(lo95, cmp);
        let v_lo95 = *lo95_ref;
        let p95 = if hi95 == lo95 {
            v_lo95
        } else {
            let v_hi95 = tail95.iter().copied().fold(f64::INFINITY, f64::min);
            v_lo95 + (pos95 - (lo95 as f64)) * (v_hi95 - v_lo95)
        };

        let pos99 = 0.99 * ((n - 1) as f64);
        let lo99 = pos99.floor() as usize;
        let hi99 = pos99.ceil() as usize;

        let p99 = if lo99 == lo95 {
            if hi99 == lo95 {
                v_lo95
            } else {
                let v_hi99 = tail95.iter().copied().fold(f64::INFINITY, f64::min);
                v_lo95 + (pos99 - (lo99 as f64)) * (v_hi99 - v_lo95)
            }
        } else {
            let rel_lo = lo99 - (lo95 + 1);
            let (_, lo99_ref, tail99) = tail95.select_nth_unstable_by(rel_lo, cmp);
            let v_lo99 = *lo99_ref;
            if hi99 == lo99 {
                v_lo99
            } else {
                let v_hi99 = tail99.iter().copied().fold(f64::INFINITY, f64::min);
                v_lo99 + (pos99 - (lo99 as f64)) * (v_hi99 - v_lo99)
            }
        };

        Ok((p95, p99, hits))
    }

    /// Evaluates one observation window and applies the selected partition directly on `backend`.
    pub fn observe_and_control(
        &mut self,
        backend: &mut dyn GpuPartitionBackend,
        obs: &RooflineObservation<'_>,
    ) -> Result<&RooflineDecision> {
        let n_profiles = backend.profiles().len();
        if n_profiles == 0 {
            return Err(CoreWeirError::Backend(
                "GpuPartitionBackend must expose at least one PartitionProfile".to_string(),
            ));
        }
        let prev_idx = backend.active_index().min(n_profiles - 1);
        self.active_idx = prev_idx;
        let supports_power_cap = backend.capabilities().supports_power_cap;

        let plan = self.decide_core(backend.profiles(), obs, supports_power_cap)?;
        let sw_ms = if plan.next_idx != prev_idx {
            let cost = backend.select_profile(plan.next_idx)?;
            self.active_idx = plan.next_idx;
            cost
        } else {
            0.0
        };

        Ok(self.push_decision(backend.profiles(), prev_idx, plan, sw_ms))
    }

    /// Slice-based evaluation for low-overhead integration with live CUDA `GreenContextPool`
    /// benchmark loops, returning `(selected_profile_idx, &RooflineDecision)`.
    pub fn observe_profiles(
        &mut self,
        profiles: &[PartitionProfile],
        obs: &RooflineObservation<'_>,
    ) -> Result<(usize, &RooflineDecision)> {
        if profiles.is_empty() {
            return Err(CoreWeirError::Backend(
                "profiles slice must contain at least one PartitionProfile".to_string(),
            ));
        }
        let prev_idx = self.active_idx.min(profiles.len() - 1);
        self.active_idx = prev_idx;
        let supports_power_cap =
            self.cfg.max_power_w.is_some() || obs.snapshot.power_limit_w.is_some();

        let t0 = Instant::now();
        let plan = self.decide_core(profiles, obs, supports_power_cap)?;
        let sw_ms = if plan.next_idx != prev_idx {
            self.active_idx = plan.next_idx;
            t0.elapsed().as_secs_f64() * 1000.0
        } else {
            0.0
        };

        let next_idx = plan.next_idx;
        let dec = self.push_decision(profiles, prev_idx, plan, sw_ms);
        Ok((next_idx, dec))
    }

    /// Selects a single consistent latency-normalization unit per confirmed `regime_epoch`:
    /// `p95_ms * 1000.0` (microseconds, invariant to SM DVFS trims) in `MemoryBandwidthBound`,
    /// and `p95_ms * sm_clock_mhz` (`kCycles`) in all other regimes when an SM clock has been
    /// observed in the current epoch (reusing `last_epoch_sm_clock_mhz` on transient `None`).
    /// Never injects a fake `1000` MHz clock, and resets epoch cycle baselines if the unit
    /// mode ever changes cleanly.
    #[inline]
    fn normalized_kcycles_and_sync_unit(
        &mut self,
        regime: Option<WorkloadRegime>,
        p95_ms: f64,
        snap: &GpuSnapshot,
    ) -> (f64, bool) {
        if regime == Some(WorkloadRegime::MemoryBandwidthBound) {
            (p95_ms * 1000.0, false)
        } else {
            if let Some(clk) = snap.sm_clock_mhz.filter(|&c| c > 0) {
                self.last_epoch_sm_clock_mhz = Some(clk);
            }
            if let Some(clk) = self.last_epoch_sm_clock_mhz {
                (p95_ms * f64::from(clk), true)
            } else {
                // No SM clock observed yet in this epoch: normalize in microseconds rather than
                // inventing a synthetic 1000 MHz clock.
                (p95_ms * 1000.0, false)
            }
        }
    }

    fn update_regime_epoch(&mut self, raw_regime: WorkloadRegime) -> WorkloadRegime {
        match self.confirmed_regime {
            None => {
                self.confirmed_regime = Some(raw_regime);
                self.candidate_regime = None;
                raw_regime
            }
            Some(cur) if cur == raw_regime => {
                self.candidate_regime = None;
                cur
            }
            Some(cur) => {
                let streak = match self.candidate_regime {
                    Some((cand, n)) if cand == raw_regime => n + 1,
                    _ => 1,
                };
                if streak >= self.cfg.confirm_steps {
                    self.regime_epoch += 1;
                    self.confirmed_regime = Some(raw_regime);
                    self.candidate_regime = None;
                    self.last_transition = None;
                    self.pending_probe = None;
                    self.breach_streak = 0;
                    self.slack_streak = 0;
                    self.last_epoch_sm_clock_mhz = None;
                    self.epoch_uses_clock_kc = None;
                    if raw_regime != WorkloadRegime::MemoryBandwidthBound {
                        self.blocked_narrow_steps = 0;
                        self.blocked_max_urgent_units = 0;
                    }
                    // Mark all old-epoch profile stats as unvisited cleanly.
                    for st in &mut self.profile_stats {
                        if st.regime_epoch != self.regime_epoch {
                            *st = ProfileStats::default();
                        }
                    }
                    self.classifier.reset_for_new_epoch(raw_regime);
                    raw_regime
                } else {
                    self.candidate_regime = Some((raw_regime, streak));
                    cur
                }
            }
        }
    }

    fn decide_core(
        &mut self,
        profiles: &[PartitionProfile],
        obs: &RooflineObservation<'_>,
        supports_power_cap: bool,
    ) -> Result<CorePlan> {
        if !obs.energy_j.is_finite() || obs.energy_j < 0.0 {
            return Err(CoreWeirError::Backend(format!(
                "energy_j must be finite and >= 0, got {}",
                obs.energy_j
            )));
        }
        if !obs.duration_s.is_finite() || obs.duration_s <= 0.0 {
            return Err(CoreWeirError::Backend(format!(
                "duration_s must be finite and > 0, got {}",
                obs.duration_s
            )));
        }
        if !obs.bg_progress.is_finite() || obs.bg_progress < 0.0 {
            return Err(CoreWeirError::Backend(format!(
                "bg_progress must be finite and >= 0, got {}",
                obs.bg_progress
            )));
        }
        if obs.urgent_ops_completed > 0 && obs.latencies_ms.is_empty() {
            return Err(CoreWeirError::Backend(
                "latencies_ms cannot be empty when urgent_ops_completed > 0".to_string(),
            ));
        }

        let (p95_ms, p99_ms, sample_hits) = self.compute_quantiles_and_hits(obs.latencies_ms)?;
        self.step += 1;

        if self.profile_stats.len() < profiles.len() {
            self.profile_stats
                .resize(profiles.len(), ProfileStats::default());
        }

        let prev_idx = self.active_idx;
        let cur_profile = &profiles[prev_idx];

        let sla_compliant_ops = if obs.latencies_ms.is_empty() {
            0.0
        } else if obs.urgent_ops_completed == obs.latencies_ms.len() as u64 {
            sample_hits as f64
        } else {
            let hit_rate = (sample_hits as f64) / (obs.latencies_ms.len() as f64);
            (obs.urgent_ops_completed as f64) * hit_rate
        };

        let energy_valid = obs.energy_j >= MIN_VALID_ENERGY_J;
        let eta_cw = if energy_valid {
            let val = sla_compliant_ops / obs.energy_j;
            self.max_observed_eta_cw = (self.max_observed_eta_cw * ETA_SCALE_DECAY)
                .max(val)
                .max(1e-6);
            val
        } else {
            self.max_observed_eta_cw = (self.max_observed_eta_cw * ETA_SCALE_DECAY).max(1e-6);
            let st = &self.profile_stats[prev_idx];
            if st.is_valid_in(self.regime_epoch) && st.energy_visits > 0 {
                st.ewma_eta_cw
            } else {
                0.0
            }
        };

        let first_epoch_init = self.confirmed_regime.is_none();
        let (pre_kc, _) =
            self.normalized_kcycles_and_sync_unit(self.confirmed_regime, p95_ms, obs.snapshot);
        let sample_rate_hz = if obs.urgent_ops_completed > 0 {
            (obs.urgent_ops_completed as f64) / obs.duration_s
        } else {
            (obs.latencies_ms.len() as f64) / obs.duration_s
        };

        let raw_regime = self.classifier.observe(
            cur_profile.urgent_units,
            cur_profile.is_partitioned,
            pre_kc,
            sample_rate_hz,
            obs.snapshot,
            self.cfg.mem_bw_threshold_pct,
            self.cfg.idle_sample_rate_hz,
            self.cfg.mem_block_steps,
        );
        let regime = self.update_regime_epoch(raw_regime);
        let (p95_kcycles, uses_clock_kc) =
            self.normalized_kcycles_and_sync_unit(Some(regime), p95_ms, obs.snapshot);
        let unit_mode_changed = self
            .epoch_uses_clock_kc
            .is_some_and(|prev| prev != uses_clock_kc);
        self.epoch_uses_clock_kc = Some(uses_clock_kc);

        if (first_epoch_init && regime == WorkloadRegime::MemoryBandwidthBound) || unit_mode_changed
        {
            // Keep epoch classifier baselines in a consistent unit without cross-unit regression jumps.
            self.classifier.ewma_kcycles = p95_kcycles;
            self.classifier.unpart_baseline_kcycles =
                if !cur_profile.is_partitioned && p95_kcycles > 0.0 {
                    Some(p95_kcycles)
                } else {
                    None
                };
            self.classifier.prev_partitioned_obs =
                if cur_profile.is_partitioned && p95_kcycles > 1e-9 {
                    Some((cur_profile.urgent_units.max(1), p95_kcycles))
                } else {
                    None
                };
            self.classifier.prev_any_obs = Some((
                cur_profile.urgent_units.max(1),
                cur_profile.is_partitioned,
                p95_kcycles,
            ));
            if unit_mode_changed {
                self.last_transition = None;
                for st in &mut self.profile_stats {
                    if st.is_valid_in(self.regime_epoch) {
                        st.ewma_p95_kcycles = p95_kcycles;
                    }
                }
            }
        }

        // Update current-epoch empirical EWMA statistics for `prev_idx`.
        {
            let a = self.cfg.alpha_ewma;
            let bg_rate = obs.bg_progress / obs.duration_s;
            let st = &mut self.profile_stats[prev_idx];
            if !st.is_valid_in(self.regime_epoch) {
                st.regime_epoch = self.regime_epoch;
                st.visits = 1;
                st.last_visit_step = self.step;
                st.ewma_p95_ms = p95_ms;
                st.ewma_p95_kcycles = p95_kcycles;
                st.ewma_bg_rate = bg_rate;
                if energy_valid {
                    st.ewma_eta_cw = eta_cw;
                    st.energy_visits = 1;
                } else {
                    st.ewma_eta_cw = 0.0;
                    st.energy_visits = 0;
                }
            } else {
                st.visits += 1;
                st.last_visit_step = self.step;
                st.ewma_p95_ms = (1.0 - a) * st.ewma_p95_ms + a * p95_ms;
                st.ewma_p95_kcycles = (1.0 - a) * st.ewma_p95_kcycles + a * p95_kcycles;
                st.ewma_bg_rate = (1.0 - a) * st.ewma_bg_rate + a * bg_rate;
                if energy_valid {
                    if st.energy_visits == 0 {
                        st.ewma_eta_cw = eta_cw;
                    } else {
                        st.ewma_eta_cw = (1.0 - a) * st.ewma_eta_cw + a * eta_cw;
                    }
                    st.energy_visits += 1;
                }
            }
        }

        // Complete pending unpartitioned probe evaluation if we just measured profile 0.
        if let Some(probe) = self.pending_probe.take() {
            if probe.epoch == self.regime_epoch
                && prev_idx == 0
                && regime == WorkloadRegime::MemoryBandwidthBound
                && p95_ms > 1e-6
                && probe.part_p95_ms > p95_ms * 1.05
            {
                // Profile 0 strictly beat the partitioned slice under MemoryBandwidthBound:
                // lock narrow slices for `mem_block_steps` so we hold unpartitioned cleanly.
                self.blocked_narrow_steps = self.cfg.mem_block_steps;
                self.blocked_max_urgent_units = probe.part_urgent_units;
                self.classifier.flag_narrow_regression(self.cfg.mem_block_steps);
                let _ = probe.from_idx;
            }
        }

        // Dual shadow price projected subgradient update:
        // \lambda_{t+1} = clip(\lambda_t + \alpha_dual * (p95_t - SLA) / SLA, 0, \lambda_max)
        if regime == WorkloadRegime::Idle && obs.latencies_ms.is_empty() {
            self.dual_lambda = (self.dual_lambda * 0.85).clamp(0.0, self.cfg.lambda_max);
        } else {
            let rel_err = (p95_ms - self.sla_ms) / self.sla_ms;
            self.dual_lambda =
                (self.dual_lambda + self.cfg.alpha_dual * rel_err).clamp(0.0, self.cfg.lambda_max);
        }

        if self.blocked_narrow_steps > 0 {
            self.blocked_narrow_steps -= 1;
            if self.blocked_narrow_steps == 0 {
                self.blocked_max_urgent_units = 0;
            }
        }

        let headroom = obs.snapshot.thermal_headroom_c();
        let low_headroom = headroom.is_some_and(|h| h < self.cfg.min_thermal_headroom_c);
        let thermal_unsafe = obs.snapshot.is_thermal_throttled() || low_headroom;

        let recommended_power_cap_w = self.update_power_cap_advisor(
            p95_ms,
            regime,
            obs.snapshot,
            thermal_unsafe,
            supports_power_cap,
        );

        // 1. Hard thermal safety barrier: revert immediately to profile 0 (unpartitioned).
        if thermal_unsafe {
            self.breach_streak = 0;
            self.slack_streak = 0;
            self.last_transition = None;
            self.pending_probe = None;
            let action = if prev_idx != 0 {
                "thermal_fallback"
            } else {
                "hold"
            };
            return Ok(CorePlan {
                next_idx: 0,
                action,
                reason_kind: ReasonKind::Thermal {
                    headroom_c: headroom,
                    throttled: obs.snapshot.is_thermal_throttled(),
                    reverted: prev_idx != 0,
                },
                regime,
                p95_ms,
                p99_ms,
                p95_kcycles,
                eta_cw,
                recommended_power_cap_w,
            });
        }

        // 2a. Active unpartitioned probe when `MemoryBandwidthBound` is confirmed while
        // partitioned and profile 0 is unpartitioned and has not yet been measured in the
        // current regime_epoch. Suppressed when profile 0 is partitioned (e.g. `CanaryPool`).
        if regime == WorkloadRegime::MemoryBandwidthBound
            && prev_idx > 0
            && !profiles[0].is_partitioned
            && !self.profile_stats[0].is_valid_in(self.regime_epoch)
        {
            self.breach_streak = 0;
            self.slack_streak = 0;
            self.cooldown_left = self.cfg.cooldown_steps;
            self.pending_probe = Some(PendingUnpartProbe {
                epoch: self.regime_epoch,
                from_idx: prev_idx,
                part_urgent_units: cur_profile.urgent_units,
                part_p95_ms: p95_ms,
            });
            return Ok(CorePlan {
                next_idx: 0,
                action: "probe_unpart",
                reason_kind: ReasonKind::ProbeUnpart {
                    epoch: self.regime_epoch,
                },
                regime,
                p95_ms,
                p99_ms,
                p95_kcycles,
                eta_cw,
                recommended_power_cap_w,
            });
        }

        // 2b. Memory-bandwidth contention rollback & same-epoch regression guard.
        let unpart_kc = if self.profile_stats[0].is_valid_in(self.regime_epoch) {
            Some(self.profile_stats[0].ewma_p95_kcycles)
        } else {
            None
        };
        let transition_check = self
            .last_transition
            .take()
            .filter(|tr| tr.epoch == self.regime_epoch);

        if cur_profile.is_partitioned {
            let narrowed_vs_prev = transition_check.is_some_and(|tr| {
                tr.to_idx == prev_idx && cur_profile.urgent_units < tr.prev_urgent_units
            });
            let regressed_vs_prev = transition_check.is_some_and(|tr| {
                tr.to_idx == prev_idx
                    && tr.prev_kcycles > 1e-6
                    && p95_kcycles > tr.prev_kcycles * 1.04
            });
            let regressed_vs_unpart =
                unpart_kc.is_some_and(|base| base > 1e-6 && p95_kcycles > base * 1.05);
            let severe_same_epoch_regression = transition_check.is_some_and(|tr| {
                tr.to_idx == prev_idx
                    && tr.prev_kcycles > 1e-6
                    && p95_kcycles > tr.prev_kcycles * 1.30
            });

            if regime == WorkloadRegime::MemoryBandwidthBound
                && ((narrowed_vs_prev && regressed_vs_prev)
                    || regressed_vs_unpart
                    || severe_same_epoch_regression)
            {
                self.breach_streak = 0;
                self.slack_streak = 0;
                self.cooldown_left = self.cfg.cooldown_steps;
                self.blocked_narrow_steps = self.cfg.mem_block_steps;
                self.blocked_max_urgent_units = cur_profile.urgent_units;
                self.classifier.flag_narrow_regression(self.cfg.mem_block_steps);
                let ref_kc = transition_check
                    .map(|tr| tr.prev_kcycles)
                    .or(unpart_kc)
                    .unwrap_or(p95_kcycles);
                return Ok(CorePlan {
                    next_idx: 0,
                    action: "rollback_mem_bound",
                    reason_kind: ReasonKind::MemBoundRollback {
                        prev_kcycles: ref_kc,
                        cur_kcycles: p95_kcycles,
                        mem_util_pct: obs.snapshot.mem_util_pct,
                        mem_bound: true,
                    },
                    regime,
                    p95_ms,
                    p99_ms,
                    p95_kcycles,
                    eta_cw,
                    recommended_power_cap_w,
                });
            } else if severe_same_epoch_regression {
                // Non-MemBW severe regression within the same epoch: roll back without blocking
                // narrow slices.
                self.breach_streak = 0;
                self.slack_streak = 0;
                self.cooldown_left = self.cfg.cooldown_steps;
                let ref_kc = transition_check
                    .map(|tr| tr.prev_kcycles)
                    .unwrap_or(p95_kcycles);
                return Ok(CorePlan {
                    next_idx: 0,
                    action: "rollback_regression",
                    reason_kind: ReasonKind::MemBoundRollback {
                        prev_kcycles: ref_kc,
                        cur_kcycles: p95_kcycles,
                        mem_util_pct: obs.snapshot.mem_util_pct,
                        mem_bound: false,
                    },
                    regime,
                    p95_ms,
                    p99_ms,
                    p95_kcycles,
                    eta_cw,
                    recommended_power_cap_w,
                });
            }
        }

        // Update hysteresis counters.
        if p95_ms > self.sla_ms {
            self.breach_streak += 1;
            self.slack_streak = 0;
        } else if p95_ms < self.sla_ms * self.cfg.down_margin {
            self.slack_streak += 1;
            self.breach_streak = 0;
        } else {
            self.breach_streak = 0;
            self.slack_streak = 0;
        }

        let severe_breach = p95_ms > self.sla_ms * self.cfg.severe_breach_mult;

        // 3. Cooldown gate: holds mild transitions, bypassed immediately on severe SLA breach.
        if self.cooldown_left > 0 {
            self.cooldown_left -= 1;
            let can_step_up = self.find_step_up_target(profiles, prev_idx, regime).is_some();
            if !(severe_breach && can_step_up) {
                return Ok(CorePlan {
                    next_idx: prev_idx,
                    action: "hold",
                    reason_kind: ReasonKind::CooldownHold,
                    regime,
                    p95_ms,
                    p99_ms,
                    p95_kcycles,
                    eta_cw,
                    recommended_power_cap_w,
                });
            }
        }

        // 4. SLA breach resolution (confirmed mild breach or immediate severe breach).
        if self.breach_streak >= self.cfg.confirm_steps || severe_breach {
            if let Some(target_idx) = self.find_step_up_target(profiles, prev_idx, regime) {
                self.breach_streak = 0;
                self.slack_streak = 0;
                self.cooldown_left = self.cfg.cooldown_steps;
                self.last_transition = Some(TransitionRecord {
                    epoch: self.regime_epoch,
                    to_idx: target_idx,
                    prev_kcycles: p95_kcycles,
                    prev_urgent_units: cur_profile.urgent_units,
                });
                return Ok(CorePlan {
                    next_idx: target_idx,
                    action: "step_up",
                    reason_kind: ReasonKind::BreachStepUp {
                        severe: severe_breach,
                    },
                    regime,
                    p95_ms,
                    p99_ms,
                    p95_kcycles,
                    eta_cw,
                    recommended_power_cap_w,
                });
            }
        }

        // 5. Primal-dual Lagrangian optimization + safe UCB exploration when SLA-compliant.
        if p95_ms <= self.sla_ms && profiles.len() > 1 {
            let cur_score = self.profile_lagrangian_score(prev_idx, false);
            let mut best_idx = prev_idx;
            let mut best_score = cur_score;
            let mut is_explore = false;

            for (idx, prof) in profiles.iter().enumerate() {
                if idx == prev_idx || self.is_profile_blocked(idx, prof, regime) {
                    continue;
                }
                let st = &self.profile_stats[idx];
                if st.is_valid_in(self.regime_epoch) {
                    let stale =
                        self.step.saturating_sub(st.last_visit_step) >= self.cfg.stale_profile_steps;
                    let cand_score = self.profile_lagrangian_score(idx, stale);
                    let rel_margin =
                        if idx < prev_idx && self.slack_streak >= self.cfg.confirm_steps {
                            0.01
                        } else {
                            0.04
                        };
                    // Sign-invariant relative hysteresis margin (`best + m * |best|`).
                    let threshold = best_score + rel_margin * best_score.abs().max(1e-9);
                    if cand_score > threshold {
                        best_score = cand_score;
                        best_idx = idx;
                        is_explore =
                            stale && st.ewma_eta_cw <= self.profile_stats[prev_idx].ewma_eta_cw;
                    }
                } else if self.slack_streak >= self.cfg.confirm_steps
                    && idx + 1 == prev_idx
                    && (idx > 0 || regime == WorkloadRegime::Idle)
                {
                    // Reclaim compute units onto an unvisited smaller isolated slice on sustained slack.
                    best_idx = idx;
                    is_explore = false;
                    break;
                }
            }

            if best_idx != prev_idx
                && (self.slack_streak >= self.cfg.confirm_steps
                    || is_explore
                    || regime == WorkloadRegime::Idle)
            {
                self.breach_streak = 0;
                self.slack_streak = 0;
                self.cooldown_left = self.cfg.cooldown_steps;
                self.last_transition = Some(TransitionRecord {
                    epoch: self.regime_epoch,
                    to_idx: best_idx,
                    prev_kcycles: p95_kcycles,
                    prev_urgent_units: cur_profile.urgent_units,
                });
                let action = if is_explore {
                    "explore"
                } else if best_idx < prev_idx {
                    "step_down"
                } else {
                    "step_up"
                };
                return Ok(CorePlan {
                    next_idx: best_idx,
                    action,
                    reason_kind: ReasonKind::PrimalDualSelect {
                        score: best_score,
                        explore: is_explore,
                    },
                    regime,
                    p95_ms,
                    p99_ms,
                    p95_kcycles,
                    eta_cw,
                    recommended_power_cap_w,
                });
            }
        }

        Ok(CorePlan {
            next_idx: prev_idx,
            action: "hold",
            reason_kind: ReasonKind::SteadyHold,
            regime,
            p95_ms,
            p99_ms,
            p95_kcycles,
            eta_cw,
            recommended_power_cap_w,
        })
    }

    #[inline]
    fn is_profile_blocked(
        &self,
        idx: usize,
        prof: &PartitionProfile,
        regime: WorkloadRegime,
    ) -> bool {
        if idx == 0 {
            return false;
        }
        if self.blocked_narrow_steps > 0 && prof.urgent_units <= self.blocked_max_urgent_units {
            return true;
        }
        if regime == WorkloadRegime::MemoryBandwidthBound && self.classifier.narrow_slice_regression()
        {
            return true;
        }
        false
    }

    fn find_step_up_target(
        &self,
        profiles: &[PartitionProfile],
        prev_idx: usize,
        regime: WorkloadRegime,
    ) -> Option<usize> {
        if regime == WorkloadRegime::MemoryBandwidthBound
            && prev_idx == 0
            && (self.blocked_narrow_steps > 0 || self.classifier.narrow_slice_regression())
        {
            return None;
        }

        // First prefer any current-epoch SLA-compliant higher-isolation profile maximizing J_i.
        let mut best_known: Option<(usize, f64)> = None;
        for (idx, prof) in profiles.iter().enumerate().skip(prev_idx + 1) {
            if self.is_profile_blocked(idx, prof, regime) {
                continue;
            }
            let st = &self.profile_stats[idx];
            if st.is_valid_in(self.regime_epoch) && st.ewma_p95_ms <= self.sla_ms {
                let score = self.profile_lagrangian_score(idx, false);
                if best_known.is_none_or(|(_, b)| score > b) {
                    best_known = Some((idx, score));
                }
            }
        }
        if let Some((idx, _)) = best_known {
            return Some(idx);
        }

        // Otherwise step to the next unblocked higher-isolation profile.
        for (idx, prof) in profiles.iter().enumerate().skip(prev_idx + 1) {
            if !self.is_profile_blocked(idx, prof, regime) {
                return Some(idx);
            }
        }
        None
    }

    /// Computes $J_i = \widehat{\eta}_{\mathrm{CW}}(i) - \lambda_t S_\eta \max(0, \widehat{p95}_i / \mathrm{SLA} - 1) + \beta_{\mathrm{ucb},i}$
    /// driven genuinely by the primal-dual shadow price $\lambda_t$.
    ///
    /// Note: Under dual subgradient dynamics, $\lambda_t$ enforces **time-average** SLA
    /// compliance: if sustained latency slack drives $\lambda_t \to 0$ and a mildly violating
    /// profile wins on raw $\widehat{\eta}_{\mathrm{CW}}$, the subsequent `p95 > sla_ms` window
    /// immediately raises $\lambda_{t+1} > 0$ to re-penalize the violation toward the saddle point.
    fn profile_lagrangian_score(&self, idx: usize, allow_ucb: bool) -> f64 {
        let st = &self.profile_stats[idx];
        let eta_scale = self.max_observed_eta_cw.max(1.0);
        let violation = (st.ewma_p95_ms / self.sla_ms - 1.0).max(0.0);

        let bg_tiebreak = 0.015 * eta_scale * (st.ewma_bg_rate / (st.ewma_bg_rate + 100.0));

        // UCB staleness bonus applies strictly to SLA-safe profiles (`violation == 0.0`).
        let ucb = if allow_ucb && violation == 0.0 && self.cfg.ucb_explore_bonus > 0.0 {
            let numer = ((self.step.max(1) as f64) + 1.0).ln();
            let denom = (st.visits as f64) + 1.0;
            (self.cfg.ucb_explore_bonus * (numer / denom).sqrt().min(1.5)) * eta_scale
        } else {
            0.0
        };

        st.ewma_eta_cw + bg_tiebreak - self.dual_lambda * eta_scale * violation + ucb
    }

    fn update_power_cap_advisor(
        &mut self,
        p95_ms: f64,
        regime: WorkloadRegime,
        snapshot: &GpuSnapshot,
        thermal_unsafe: bool,
        supports_power_cap: bool,
    ) -> Option<f64> {
        if !self.cfg.enable_power_cap_advisor || !supports_power_cap {
            return None;
        }

        if let Some(lim) = self.cfg.max_power_w {
            self.nominal_power_w = Some(lim.max(self.cfg.min_power_w));
        } else if let Some(obs_lim) = snapshot.power_limit_w.filter(|w| w.is_finite() && *w > 0.0) {
            self.nominal_power_w = Some(match self.nominal_power_w {
                Some(prev) => prev.max(obs_lim),
                None => obs_lim,
            });
        }

        let nom_w = self.nominal_power_w?;
        let min_w = self.cfg.min_power_w.min(nom_w);

        if thermal_unsafe || p95_ms > self.cfg.power_restore_ratio * self.sla_ms {
            self.power_slack_streak = 0;
            self.current_power_cap_w = Some(nom_w);
            return self.current_power_cap_w;
        }

        if p95_ms < self.cfg.power_slack_ratio * self.sla_ms && regime != WorkloadRegime::Idle {
            self.power_slack_streak += 1;
            if self.power_slack_streak >= self.cfg.confirm_steps {
                let base_w = self.current_power_cap_w.unwrap_or(nom_w);
                let trimmed = (base_w * (1.0 - self.cfg.power_trim_step_frac)).max(min_w);
                self.current_power_cap_w = Some(trimmed);
                self.power_slack_streak = 0;
            }
        } else {
            self.power_slack_streak = 0;
        }

        self.current_power_cap_w
    }

    fn push_decision(
        &mut self,
        profiles: &[PartitionProfile],
        prev_idx: usize,
        plan: CorePlan,
        switch_cost_ms: f64,
    ) -> &RooflineDecision {
        let prev_label = &profiles[prev_idx].label;
        let next_label = &profiles[plan.next_idx].label;

        let mut reused = if self.history.len() >= self.cfg.history_cap {
            self.history.pop_front()
        } else {
            None
        };

        let mut rec = reused.take().unwrap_or_else(|| RooflineDecision {
            step: 0,
            previous_label: String::with_capacity(24),
            next_label: String::with_capacity(24),
            action: String::with_capacity(24),
            reason: String::with_capacity(128),
            regime: WorkloadRegime::Idle,
            observed_p95_ms: 0.0,
            observed_p99_ms: 0.0,
            p95_kcycles: 0.0,
            sla_ms: 0.0,
            eta_cw: 0.0,
            dual_lambda: 0.0,
            recommended_power_cap_w: None,
            switch_cost_ms: 0.0,
        });

        rec.step = self.step;
        rec.previous_label.clear();
        rec.previous_label.push_str(prev_label);
        rec.next_label.clear();
        rec.next_label.push_str(next_label);
        rec.action.clear();
        rec.action.push_str(plan.action);
        rec.reason.clear();
        plan.reason_kind.write_into(
            &mut rec.reason,
            prev_label,
            next_label,
            plan.p95_ms,
            self.sla_ms,
            self.dual_lambda,
        );
        rec.regime = plan.regime;
        rec.observed_p95_ms = plan.p95_ms;
        rec.observed_p99_ms = plan.p99_ms;
        rec.p95_kcycles = plan.p95_kcycles;
        rec.sla_ms = self.sla_ms;
        rec.eta_cw = plan.eta_cw;
        rec.dual_lambda = self.dual_lambda;
        rec.recommended_power_cap_w = plan.recommended_power_cap_w;
        rec.switch_cost_ms = switch_cost_ms;

        self.history.push_back(rec);
        self.history
            .back()
            .expect("history is non-empty immediately after push_back")
    }
}

#[derive(Debug, Clone, Copy)]
enum ReasonKind {
    Thermal {
        headroom_c: Option<f64>,
        throttled: bool,
        reverted: bool,
    },
    ProbeUnpart {
        epoch: u64,
    },
    MemBoundRollback {
        prev_kcycles: f64,
        cur_kcycles: f64,
        mem_util_pct: Option<u32>,
        mem_bound: bool,
    },
    CooldownHold,
    BreachStepUp {
        severe: bool,
    },
    PrimalDualSelect {
        score: f64,
        explore: bool,
    },
    SteadyHold,
}

impl ReasonKind {
    fn write_into(
        self,
        buf: &mut String,
        prev_label: &str,
        next_label: &str,
        p95_ms: f64,
        sla_ms: f64,
        dual_lambda: f64,
    ) {
        match self {
            Self::Thermal {
                headroom_c,
                throttled,
                reverted,
            } => {
                if let Some(h) = headroom_c {
                    if reverted {
                        let _ = write!(
                            buf,
                            "Thermal barrier triggered (headroom={h:.1} C, throttled={throttled}); reverted to {next_label}"
                        );
                    } else {
                        let _ = write!(
                            buf,
                            "Thermal barrier active (headroom={h:.1} C, throttled={throttled}); holding {next_label}"
                        );
                    }
                } else {
                    let _ = write!(
                        buf,
                        "Thermal barrier active (throttled={throttled}); holding {next_label}"
                    );
                }
            }
            Self::ProbeUnpart { epoch } => {
                let _ = write!(
                    buf,
                    "Confirmed MemoryBandwidthBound (epoch={epoch}) with stale unpartitioned baseline; probing {next_label}"
                );
            }
            Self::MemBoundRollback {
                prev_kcycles,
                cur_kcycles,
                mem_util_pct,
                mem_bound,
            } => {
                if mem_bound {
                    if let Some(m) = mem_util_pct {
                        let _ = write!(
                            buf,
                            "Memory-bandwidth slice regressed normalized cycles ({prev_kcycles:.1} -> {cur_kcycles:.1}, mem={m}%); rolled back to {next_label}"
                        );
                    } else {
                        let _ = write!(
                            buf,
                            "Memory-bandwidth slice regressed normalized cycles ({prev_kcycles:.1} -> {cur_kcycles:.1}); rolled back to {next_label}"
                        );
                    }
                } else {
                    let _ = write!(
                        buf,
                        "Partition {prev_label} severely regressed cycles ({prev_kcycles:.1} -> {cur_kcycles:.1}); rolled back to {next_label}"
                    );
                }
            }
            Self::CooldownHold => {
                let _ = write!(
                    buf,
                    "Cooldown hold on {prev_label} (p95={p95_ms:.3} ms, lambda={dual_lambda:.2})"
                );
            }
            Self::BreachStepUp { severe } => {
                let tag = if severe {
                    "Severe SLA breach"
                } else {
                    "Confirmed SLA breach"
                };
                let _ = write!(
                    buf,
                    "{tag} (p95={p95_ms:.3} ms > SLA={sla_ms:.3} ms, lambda={dual_lambda:.2}); switched to {next_label}"
                );
            }
            Self::PrimalDualSelect { score, explore } => {
                if explore {
                    let _ = write!(
                        buf,
                        "UCB stale-safe exploration selected {next_label} (J={score:.2}, lambda={dual_lambda:.2})"
                    );
                } else {
                    let _ = write!(
                        buf,
                        "Primal-dual utility selected {next_label} (J={score:.2}, p95={p95_ms:.3} ms)"
                    );
                }
            }
            Self::SteadyHold => {
                let _ = write!(
                    buf,
                    "Holding {prev_label} (p95={p95_ms:.3} ms vs SLA={sla_ms:.3} ms, lambda={dual_lambda:.2})"
                );
            }
        }
    }
}

struct CorePlan {
    next_idx: usize,
    action: &'static str,
    reason_kind: ReasonKind,
    regime: WorkloadRegime,
    p95_ms: f64,
    p99_ms: f64,
    p95_kcycles: f64,
    eta_cw: f64,
    recommended_power_cap_w: Option<f64>,
}

/// Fast-timescale action emitted by [`CbfAdmissionGate`] before an urgent enqueue.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CbfAction {
    /// Barrier satisfied (`h >= 0` and slack OK); keep current partition profile.
    Hold,
    /// Barrier violated (`h < 0` or queue slack dropped); switch O(1) to `fallback_idx` (`green_24u_36b`).
    FallbackSwitch,
    /// Sustained safe slack (`q_waiting == 0` and `h(0) >= 0.30 * SLA`); return to `>= 44`-BG-SM profile.
    SafeReturnSwitch,
}

/// Output of a single O(1) [`CbfAdmissionGate::evaluate`] check.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbfDecision {
    /// Selected profile index for the upcoming urgent enqueue.
    pub next_idx: usize,
    /// Action taken (`Hold`, `FallbackSwitch`, or `SafeReturnSwitch`).
    pub action: CbfAction,
    /// Discrete Control Barrier value $h(q_{\text{waiting}}) = \mathrm{SLA} - (q_{\text{waiting}} + 1)\hat{\tau}(U)$ (ms).
    pub barrier_h_ms: f64,
    /// Active profile EWMA GPU execution time $\hat{\tau}(U)$ (ms).
    pub ewma_tau_ms: f64,
    /// Current hysteresis streak toward returning to `return_idx`.
    pub safe_return_streak: usize,
}

/// Fast-timescale discrete Control Barrier Function (CBF) admission gate.
///
/// Evaluates $h(q_{\text{waiting}}) = \mathrm{SLA} - (q_{\text{waiting}} + 1) \cdot \hat{\tau}(U)$
/// and queue-delay slack `queue_delay_ms + ewma_tau_ms > 0.85 * SLA` in O(1) before every
/// urgent kernel enqueue, switching immediately to `fallback_idx` (`green_24u_36b`) on violation
/// and returning via `safe_return_streak` hysteresis (`q_waiting == 0`, $h(0) \ge 0.30 \cdot \mathrm{SLA}$)
/// to preserve `>= 80%` aggregate background throughput retention.
#[derive(Debug, Clone)]
pub struct CbfAdmissionGate {
    sla_ms: f64,
    alpha: f64,
    fallback_idx: usize,
    return_idx: usize,
    return_confirm_steps: usize,
    slack_ratio: f64,
    return_margin_ratio: f64,
    min_dwell_evals: usize,
    mild_breach_confirm: usize,
    dwell_remaining: usize,
    mild_breach_streak: usize,
    ewma_tau_ms: Vec<Option<f64>>,
    safe_return_streak: usize,
}

impl CbfAdmissionGate {
    /// Creates a new CBF admission gate over `num_profiles` pool states.
    pub fn new(
        sla_ms: f64,
        num_profiles: usize,
        fallback_idx: usize,
        return_idx: usize,
        alpha: f64,
        return_confirm_steps: usize,
    ) -> Result<Self> {
        if !sla_ms.is_finite() || sla_ms <= 0.0 {
            return Err(CoreWeirError::Backend(format!(
                "CbfAdmissionGate sla_ms must be finite and > 0, got {sla_ms}"
            )));
        }
        if num_profiles == 0 || fallback_idx >= num_profiles || return_idx >= num_profiles {
            return Err(CoreWeirError::Backend(format!(
                "CbfAdmissionGate indices out of bounds (num_profiles={num_profiles}, fallback={fallback_idx}, return={return_idx})"
            )));
        }
        let alpha = if alpha.is_finite() {
            alpha.clamp(0.05, 1.0)
        } else {
            0.35
        };
        Ok(Self {
            sla_ms,
            alpha,
            fallback_idx,
            return_idx,
            return_confirm_steps: return_confirm_steps.max(1),
            slack_ratio: 0.85,
            return_margin_ratio: 0.30,
            min_dwell_evals: 0,
            mild_breach_confirm: 1,
            dwell_remaining: 0,
            mild_breach_streak: 0,
            ewma_tau_ms: vec![None; num_profiles],
            safe_return_streak: 0,
        })
    }

    /// Configures post-switch dwell evaluations and consecutive confirmation count for mild
    /// queue-slack breaches while keeping immediate 1-step fallback on hard barrier violations
    /// (`h < 0` or `queue_delay_ms >= sla_ms`).
    #[must_use]
    pub fn with_hysteresis(mut self, min_dwell_evals: usize, mild_breach_confirm: usize) -> Self {
        self.min_dwell_evals = min_dwell_evals;
        self.mild_breach_confirm = mild_breach_confirm.max(1);
        self
    }

    /// Current urgent SLA threshold in milliseconds.
    #[inline]
    #[must_use]
    pub fn sla_ms(&self) -> f64 {
        self.sla_ms
    }

    /// Updates the urgent SLA threshold in milliseconds.
    pub fn set_sla_ms(&mut self, sla_ms: f64) -> Result<()> {
        if !sla_ms.is_finite() || sla_ms <= 0.0 {
            return Err(CoreWeirError::Backend(format!(
                "CbfAdmissionGate sla_ms must be finite and > 0, got {sla_ms}"
            )));
        }
        self.sla_ms = sla_ms;
        Ok(())
    }

    /// Fallback profile index (`green_24u_36b`).
    #[inline]
    #[must_use]
    pub fn fallback_idx(&self) -> usize {
        self.fallback_idx
    }

    /// Return profile index (`>= 44` BG SMs).
    #[inline]
    #[must_use]
    pub fn return_idx(&self) -> usize {
        self.return_idx
    }

    /// Updates the target `>= 44`-BG-SM return profile index.
    pub fn set_return_idx(&mut self, return_idx: usize) -> Result<()> {
        if return_idx >= self.ewma_tau_ms.len() {
            return Err(CoreWeirError::Backend(format!(
                "CbfAdmissionGate return_idx {return_idx} out of bounds (0..{})",
                self.ewma_tau_ms.len()
            )));
        }
        self.return_idx = return_idx;
        Ok(())
    }

    /// Current consecutive safe-return streak while on `fallback_idx`.
    #[inline]
    #[must_use]
    pub fn safe_return_streak(&self) -> usize {
        self.safe_return_streak
    }

    /// Current EWMA GPU execution time $\hat{\tau}(U)$ (ms) for `profile_idx`, if observed.
    #[inline]
    #[must_use]
    pub fn ewma_tau_ms(&self, profile_idx: usize) -> Option<f64> {
        self.ewma_tau_ms.get(profile_idx).copied().flatten()
    }

    /// Records a completed urgent GPU kernel execution time (`gpu_exec_ms`) on `profile_idx`.
    #[inline]
    pub fn observe_exec(&mut self, profile_idx: usize, gpu_exec_ms: f64) {
        if !gpu_exec_ms.is_finite() || gpu_exec_ms < 0.0 {
            return;
        }
        if let Some(slot) = self.ewma_tau_ms.get_mut(profile_idx) {
            *slot = Some(match *slot {
                Some(prev) => (1.0 - self.alpha) * prev + self.alpha * gpu_exec_ms,
                None => gpu_exec_ms,
            });
        }
    }

    /// Evaluates the discrete Control Barrier Function in O(1) before an urgent enqueue.
    #[inline]
    pub fn evaluate(
        &mut self,
        current_idx: usize,
        q_waiting: usize,
        queue_delay_ms: f64,
    ) -> CbfDecision {
        let tau = self
            .ewma_tau_ms
            .get(current_idx)
            .copied()
            .flatten()
            .unwrap_or(0.0);
        let h = self.sla_ms - (q_waiting.saturating_add(1) as f64) * tau;
        let q_delay = if queue_delay_ms.is_finite() {
            queue_delay_ms.max(0.0)
        } else {
            0.0
        };
        let slack_exceeded = (q_delay + tau) > (self.slack_ratio * self.sla_ms);
        let hard_violation = h < 0.0;
        let mild_violation = !hard_violation && slack_exceeded;

        let in_dwell = self.dwell_remaining > 0;
        if in_dwell {
            self.dwell_remaining -= 1;
        }

        if current_idx != self.fallback_idx {
            self.safe_return_streak = 0;
            if hard_violation {
                self.mild_breach_streak = 0;
                self.dwell_remaining = self.min_dwell_evals;
                return CbfDecision {
                    next_idx: self.fallback_idx,
                    action: CbfAction::FallbackSwitch,
                    barrier_h_ms: h,
                    ewma_tau_ms: tau,
                    safe_return_streak: 0,
                };
            }
            if mild_violation {
                self.mild_breach_streak = self.mild_breach_streak.saturating_add(1);
                if self.mild_breach_streak >= self.mild_breach_confirm && !in_dwell {
                    self.mild_breach_streak = 0;
                    self.dwell_remaining = self.min_dwell_evals;
                    return CbfDecision {
                        next_idx: self.fallback_idx,
                        action: CbfAction::FallbackSwitch,
                        barrier_h_ms: h,
                        ewma_tau_ms: tau,
                        safe_return_streak: 0,
                    };
                }
            } else {
                self.mild_breach_streak = 0;
            }
            return CbfDecision {
                next_idx: current_idx,
                action: CbfAction::Hold,
                barrier_h_ms: h,
                ewma_tau_ms: tau,
                safe_return_streak: 0,
            };
        }

        self.mild_breach_streak = 0;
        let has_fallback_obs = self
            .ewma_tau_ms
            .get(self.fallback_idx)
            .copied()
            .flatten()
            .is_some();
        let h0 = self.sla_ms - tau;
        if !in_dwell
            && has_fallback_obs
            && q_waiting == 0
            && !slack_exceeded
            && h0 >= self.return_margin_ratio * self.sla_ms
        {
            self.safe_return_streak += 1;
            if self.safe_return_streak >= self.return_confirm_steps
                && self.return_idx != self.fallback_idx
            {
                self.safe_return_streak = 0;
                self.dwell_remaining = self.min_dwell_evals;
                // Invalidate stale pre-fallback tau on return_idx so the returning profile
                // measures its fresh post-phase execution latency instead of bouncing back.
                if let Some(slot) = self.ewma_tau_ms.get_mut(self.return_idx) {
                    *slot = None;
                }
                return CbfDecision {
                    next_idx: self.return_idx,
                    action: CbfAction::SafeReturnSwitch,
                    barrier_h_ms: h,
                    ewma_tau_ms: tau,
                    safe_return_streak: 0,
                };
            }
        } else {
            self.safe_return_streak = 0;
        }

        CbfDecision {
            next_idx: current_idx,
            action: CbfAction::Hold,
            barrier_h_ms: h,
            ewma_tau_ms: tau,
            safe_return_streak: self.safe_return_streak,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::PartitionCapability;
    use crate::nvml::{decode_throttle_reasons, THERMAL_THROTTLE_MASK};

    fn test_profiles() -> Vec<PartitionProfile> {
        vec![
            PartitionProfile {
                index: 0,
                label: "unpartitioned".to_string(),
                compute_units_per_class: vec![60, 60],
                urgent_units: 60,
                background_units: 60,
                is_partitioned: false,
                capability: PartitionCapability::HardwareGreenContext,
                urgent_stream: 0,
                background_stream: 0,
            },
            PartitionProfile {
                index: 1,
                label: "green_8u_52b".to_string(),
                compute_units_per_class: vec![8, 52],
                urgent_units: 8,
                background_units: 52,
                is_partitioned: true,
                capability: PartitionCapability::HardwareGreenContext,
                urgent_stream: 0,
                background_stream: 0,
            },
            PartitionProfile {
                index: 2,
                label: "green_16u_44b".to_string(),
                compute_units_per_class: vec![16, 44],
                urgent_units: 16,
                background_units: 44,
                is_partitioned: true,
                capability: PartitionCapability::HardwareGreenContext,
                urgent_stream: 0,
                background_stream: 0,
            },
            PartitionProfile {
                index: 3,
                label: "green_24u_36b".to_string(),
                compute_units_per_class: vec![24, 36],
                urgent_units: 24,
                background_units: 36,
                is_partitioned: true,
                capability: PartitionCapability::HardwareGreenContext,
                urgent_stream: 0,
                background_stream: 0,
            },
        ]
    }

    fn snap_with(
        temp_c: u32,
        temp_slowdown_c: Option<u32>,
        gpu_util_pct: Option<u32>,
        mem_util_pct: Option<u32>,
        power_w: Option<f64>,
        power_limit_w: Option<f64>,
        sm_clock_mhz: Option<u32>,
        throttle_mask: u64,
    ) -> GpuSnapshot {
        GpuSnapshot {
            power_w,
            power_limit_w,
            temp_c: Some(temp_c),
            temp_slowdown_c,
            sm_clock_mhz,
            mem_clock_mhz: Some(14001),
            gpu_util_pct,
            mem_util_pct,
            throttle_mask: Some(throttle_mask),
            throttle_labels: decode_throttle_reasons(throttle_mask),
            ..GpuSnapshot::default()
        }
    }

    #[test]
    fn regime_classifier_separates_compute_tensor_membw_and_idle() {
        let mut clf = RegimeClassifier::new(0.6);
        let idle_snap = snap_with(48, Some(87), Some(3), Some(2), Some(20.0), Some(150.0), Some(1000), 0);
        assert_eq!(
            clf.observe(60, false, 0.0, 0.5, &idle_snap, 60, 5.0, 6),
            WorkloadRegime::Idle
        );

        let mut clf_comp = RegimeClassifier::new(0.8);
        let comp_snap = snap_with(
            62,
            Some(87),
            Some(94),
            Some(18),
            Some(115.0),
            Some(150.0),
            Some(2100),
            0,
        );
        let _ = clf_comp.observe(8, true, 2000.0, 500.0, &comp_snap, 60, 5.0, 6);
        let reg = clf_comp.observe(16, true, 1100.0, 900.0, &comp_snap, 60, 5.0, 6);
        assert_eq!(reg, WorkloadRegime::ComputeBound);
        assert!(clf_comp.sm_elasticity() > 0.5);

        let mut clf_tensor = RegimeClassifier::new(0.8);
        let tensor_snap = snap_with(
            66,
            Some(87),
            Some(96),
            Some(39),
            Some(144.0),
            Some(150.0),
            Some(2100),
            0,
        );
        let _ = clf_tensor.observe(8, true, 3000.0, 400.0, &tensor_snap, 60, 5.0, 6);
        let reg_t = clf_tensor.observe(16, true, 1750.0, 700.0, &tensor_snap, 60, 5.0, 6);
        assert_eq!(reg_t, WorkloadRegime::TensorBound);

        let mut clf_mem = RegimeClassifier::new(0.8);
        let mem_snap = snap_with(
            64,
            Some(87),
            Some(80),
            Some(78),
            Some(110.0),
            Some(150.0),
            Some(2100),
            0,
        );
        let _ = clf_mem.observe(8, true, 3200.0, 300.0, &mem_snap, 60, 5.0, 6);
        let reg_m = clf_mem.observe(16, true, 3150.0, 305.0, &mem_snap, 60, 5.0, 6);
        assert_eq!(reg_m, WorkloadRegime::MemoryBandwidthBound);
        assert!(clf_mem.sm_elasticity() < 0.15);
    }

    #[test]
    fn missing_util_and_clock_sensors_do_not_inject_magic_constants() {
        let mut clf = RegimeClassifier::new(0.5);
        let first_missing = GpuSnapshot {
            power_w: Some(45.0),
            power_limit_w: Some(80.0),
            temp_c: Some(58),
            ..GpuSnapshot::default()
        };
        let r0 = clf.observe(60, false, 500.0, 200.0, &first_missing, 60, 5.0, 6);
        // Must NOT inject fake gpu_util=50 or mem_util=0 into EWMA state.
        assert_eq!(clf.ewma_gpu_util_pct(), 0.0);
        assert_eq!(clf.ewma_mem_util_pct(), 0.0);
        assert_eq!(r0, WorkloadRegime::Mixed);

        // Once real util is observed, a transient None must retain the prior EWMA instead of 50.
        let real_snap = snap_with(60, Some(87), Some(92), Some(30), Some(65.0), Some(80.0), Some(2200), 0);
        let _ = clf.observe(16, true, 1000.0, 400.0, &real_snap, 60, 5.0, 6);
        assert!((clf.ewma_gpu_util_pct() - 92.0).abs() < 1e-9);
        assert!((clf.ewma_mem_util_pct() - 30.0).abs() < 1e-9);

        let _ = clf.observe(16, true, 1000.0, 400.0, &first_missing, 60, 5.0, 6);
        assert!((clf.ewma_gpu_util_pct() - 92.0).abs() < 1e-9);
        assert!((clf.ewma_mem_util_pct() - 30.0).abs() < 1e-9);

        // Epoch clock reuse on transient None without falling back to magic 1000 MHz.
        let profiles = test_profiles();
        let mut ctrl = RooflineEtaController::new(2.0, RooflineConfig::default()).unwrap();
        let lats = [1.0, 1.0, 1.0];
        let obs_clk = RooflineObservation {
            latencies_ms: &lats,
            urgent_ops_completed: 3,
            bg_progress: 10.0,
            energy_j: 10.0,
            duration_s: 0.2,
            snapshot: &real_snap, // sm_clock_mhz = 2200
        };
        let (_, d1) = ctrl.observe_profiles(&profiles, &obs_clk).unwrap();
        assert!((d1.p95_kcycles - 2200.0).abs() < 1e-6);

        let obs_none_clk = RooflineObservation {
            latencies_ms: &lats,
            urgent_ops_completed: 3,
            bg_progress: 10.0,
            energy_j: 10.0,
            duration_s: 0.2,
            snapshot: &first_missing, // sm_clock_mhz = None
        };
        let (_, d2) = ctrl.observe_profiles(&profiles, &obs_none_clk).unwrap();
        assert!((d2.p95_kcycles - 2200.0).abs() < 1e-6);
    }

    #[test]
    fn compute_to_memory_bw_phase_shift_probes_unpart_and_rolls_back() {
        let profiles = test_profiles();
        let mut ctrl = RooflineEtaController::new(1.55, RooflineConfig::default()).unwrap();

        let comp_snap = snap_with(
            60,
            Some(87),
            Some(94),
            Some(20),
            Some(115.0),
            Some(150.0),
            Some(2100),
            0,
        );
        let mem_snap = snap_with(
            64,
            Some(87),
            Some(84),
            Some(78),
            Some(110.0),
            Some(150.0),
            Some(2100),
            0,
        );

        // Phase 1: ComputeBound breaches SLA on unpartitioned, steps up, then thrives isolated.
        for _ in 0..4 {
            let lats = if ctrl.active_index() == 0 {
                [2.0, 2.2, 2.5, 2.7]
            } else {
                [0.65, 0.70, 0.72, 0.75]
            };
            let obs = RooflineObservation {
                latencies_ms: &lats,
                urgent_ops_completed: 50,
                bg_progress: 25.0,
                energy_j: 28.0,
                duration_s: 0.25,
                snapshot: &comp_snap,
            };
            let _ = ctrl.observe_profiles(&profiles, &obs).unwrap();
        }
        let epoch_compute = ctrl.regime_epoch();
        assert!(ctrl.active_index() > 0, "must be partitioned after ComputeBound");

        // Phase 2: Transition directly into MemoryBandwidthBound while partitioned.
        // Must advance regime_epoch, emit `probe_unpart` or `rollback_mem_bound`, and return to 0.
        let mut saw_probe_or_rollback = false;
        for _ in 0..6 {
            let lats = if ctrl.active_index() == 0 {
                [1.35, 1.38, 1.40, 1.42]
            } else {
                [1.75, 1.80, 1.85, 1.90]
            };
            let obs = RooflineObservation {
                latencies_ms: &lats,
                urgent_ops_completed: 45,
                bg_progress: 20.0,
                energy_j: 27.0,
                duration_s: 0.25,
                snapshot: &mem_snap,
            };
            let (_, dec) = ctrl.observe_profiles(&profiles, &obs).unwrap();
            if dec.action == "probe_unpart" || dec.action == "rollback_mem_bound" {
                saw_probe_or_rollback = true;
            }
        }
        assert!(
            ctrl.regime_epoch() > epoch_compute,
            "confirmed regime shift must advance regime_epoch"
        );
        assert!(
            saw_probe_or_rollback,
            "expected probe_unpart or rollback_mem_bound on ComputeBound -> MemoryBandwidthBound shift"
        );
        assert_eq!(
            ctrl.active_index(),
            0,
            "controller must return to unpartitioned (index 0) during MemoryBandwidthBound"
        );
    }

    #[test]
    fn primal_dual_controller_isolates_compute_and_trims_power_on_slack() {
        let profiles = test_profiles();
        let mut ctrl = RooflineEtaController::new(1.80, RooflineConfig::default()).unwrap();
        let snap = snap_with(
            62,
            Some(87),
            Some(92),
            Some(20),
            Some(120.0),
            Some(150.0),
            Some(2100),
            0,
        );

        let mut initial_eta = 0.0;
        let mut final_eta = 0.0;
        let mut trimmed_cap = None;

        for step in 0..10 {
            let (lats, ops, energy) = if ctrl.active_index() == 0 {
                ([2.5, 2.7, 2.8, 3.0], 10, 32.0)
            } else {
                ([0.75, 0.80, 0.82, 0.85], 50, 26.0)
            };
            let obs = RooflineObservation {
                latencies_ms: &lats,
                urgent_ops_completed: ops,
                bg_progress: 25.0,
                energy_j: energy,
                duration_s: 0.25,
                snapshot: &snap,
            };
            let (_, dec) = ctrl.observe_profiles(&profiles, &obs).unwrap();
            if step == 0 {
                initial_eta = dec.eta_cw;
                assert_eq!(dec.action, "step_up");
            }
            if step == 9 {
                final_eta = dec.eta_cw;
                trimmed_cap = dec.recommended_power_cap_w;
            }
        }

        assert!(ctrl.active_index() > 0, "expected isolated partition");
        assert!(final_eta > initial_eta * 1.2);
        assert!(
            trimmed_cap.is_some_and(|w| w < 150.0 && w >= 85.0),
            "expected power cap trim below 150 W, got {trimmed_cap:?}"
        );

        let high_lats = [1.68, 1.70, 1.72, 1.74];
        let restore_obs = RooflineObservation {
            latencies_ms: &high_lats,
            urgent_ops_completed: 4,
            bg_progress: 20.0,
            energy_j: 30.0,
            duration_s: 0.25,
            snapshot: &snap,
        };
        let (_, restore_dec) = ctrl.observe_profiles(&profiles, &restore_obs).unwrap();
        assert_eq!(restore_dec.recommended_power_cap_w, Some(150.0));
    }

    #[test]
    fn memory_bandwidth_rollback_and_thermal_barrier_override() {
        let profiles = test_profiles();
        let mut ctrl = RooflineEtaController::new(1.30, RooflineConfig::default()).unwrap();
        let mem_snap = snap_with(
            64,
            Some(87),
            Some(82),
            Some(80),
            Some(110.0),
            Some(150.0),
            Some(2100),
            0,
        );

        // Establish unpartitioned baseline, step up on breach, then observe narrow regression -> rollback.
        let base_lats = [1.35, 1.38, 1.40, 1.42];
        let narrow_lats = [1.80, 1.85, 1.90, 1.95];
        let mut saw_rollback = false;
        for _ in 0..6 {
            let lats = if ctrl.active_index() == 0 {
                &base_lats
            } else {
                &narrow_lats
            };
            let obs = RooflineObservation {
                latencies_ms: lats,
                urgent_ops_completed: 4,
                bg_progress: 10.0,
                energy_j: 25.0,
                duration_s: 0.25,
                snapshot: &mem_snap,
            };
            let (_, dec) = ctrl.observe_profiles(&profiles, &obs).unwrap();
            if dec.action == "rollback_mem_bound" {
                saw_rollback = true;
                assert_eq!(ctrl.active_index(), 0);
                break;
            }
        }
        assert!(saw_rollback, "expected rollback_mem_bound on MemoryBandwidthBound");

        ctrl.sync_active_index(2);
        let hot_snap = snap_with(
            85,
            Some(87),
            Some(80),
            Some(20),
            Some(120.0),
            Some(150.0),
            Some(1800),
            THERMAL_THROTTLE_MASK,
        );
        let lats = [0.55, 0.58, 0.60, 0.62];
        let obs = RooflineObservation {
            latencies_ms: &lats,
            urgent_ops_completed: 4,
            bg_progress: 10.0,
            energy_j: 25.0,
            duration_s: 0.25,
            snapshot: &hot_snap,
        };
        let (_, dec) = ctrl.observe_profiles(&profiles, &obs).unwrap();
        assert_eq!(dec.action, "thermal_fallback");
        assert_eq!(dec.recommended_power_cap_w, Some(150.0));
        assert_eq!(ctrl.active_index(), 0);
    }

    #[test]
    fn near_zero_energy_skips_scale_blowup_and_reuses_scratch() {
        let profiles = test_profiles();
        let cfg = RooflineConfig {
            history_cap: 8,
            ..RooflineConfig::default()
        };
        let mut ctrl = RooflineEtaController::new(1.50, cfg).unwrap();

        let samples: Vec<f64> = (1..=101).map(|i| (i as f64) * 0.01).collect();
        let (p95, p99) = ctrl.compute_p95_p99(&samples).unwrap();
        assert!((p95 - 0.96).abs() < 1e-12);
        assert!((p99 - 1.00).abs() < 1e-12);

        let snap = snap_with(60, Some(87), Some(90), Some(20), Some(100.0), Some(150.0), Some(2000), 0);
        let scratch_cap_before = ctrl.scratch.capacity();

        // Feed a near-zero energy glitch (1e-9 J): must NOT blow up max_observed_eta_cw!
        let glitch_obs = RooflineObservation {
            latencies_ms: &samples,
            urgent_ops_completed: samples.len() as u64,
            bg_progress: 30.0,
            energy_j: 1e-9,
            duration_s: 0.25,
            snapshot: &snap,
        };
        let _ = ctrl.observe_profiles(&profiles, &glitch_obs).unwrap();
        assert!(ctrl.max_observed_eta_cw <= 1.0);

        for _ in 0..24 {
            let obs = RooflineObservation {
                latencies_ms: &samples,
                urgent_ops_completed: samples.len() as u64,
                bg_progress: 30.0,
                energy_j: 25.0,
                duration_s: 0.25,
                snapshot: &snap,
            };
            let _ = ctrl.observe_profiles(&profiles, &obs).unwrap();
        }
        assert_eq!(ctrl.scratch.capacity(), scratch_cap_before);
        assert_eq!(ctrl.history().len(), 8);
    }

    #[test]
    fn mid_epoch_mem_util_crossing_keeps_consistent_normalization_unit() {
        let profiles = test_profiles();
        let cfg = RooflineConfig {
            confirm_steps: 3,
            ..RooflineConfig::default()
        };
        let mut ctrl = RooflineEtaController::new(2.0, cfg).unwrap();

        let lats_breach = [3.1, 3.2, 3.3, 3.4];
        let snap_low_mem = snap_with(
            60,
            Some(87),
            Some(92),
            Some(25),
            Some(100.0),
            Some(150.0),
            Some(2000),
            0,
        );
        // Step up onto isolated slice 1 in ComputeBound epoch 1.
        let obs0 = RooflineObservation {
            latencies_ms: &lats_breach,
            urgent_ops_completed: 40,
            bg_progress: 30.0,
            energy_j: 25.0,
            duration_s: 0.25,
            snapshot: &snap_low_mem,
        };
        let (_, dec0) = ctrl.observe_profiles(&profiles, &obs0).unwrap();
        assert_eq!(dec0.action, "step_up");
        let epoch0 = ctrl.regime_epoch();

        // Single transient window with mem_util_pct = 65% (< confirm_steps=3, so still epoch0):
        // must keep SM-clock kCycles (~1.0 * 2000 = 2000) rather than jumping 7x to mem_clock,
        // and must NOT trigger a false `rollback_regression`.
        let lats_ok = [0.95, 0.98, 1.00, 1.00];
        let snap_transient_mem = GpuSnapshot {
            mem_util_pct: Some(65),
            ..snap_low_mem
        };
        let obs1 = RooflineObservation {
            latencies_ms: &lats_ok,
            urgent_ops_completed: 40,
            bg_progress: 30.0,
            energy_j: 25.0,
            duration_s: 0.25,
            snapshot: &snap_transient_mem,
        };
        let (_, dec1) = ctrl.observe_profiles(&profiles, &obs1).unwrap();
        let action1 = dec1.action.clone();
        let kc1 = dec1.p95_kcycles;
        assert_eq!(ctrl.regime_epoch(), epoch0);
        assert_ne!(action1, "rollback_regression");
        assert!((kc1 - 2000.0).abs() < 20.0);
    }

    #[test]
    fn cbf_admission_gate_triggers_barrier_and_hysteresis_return() {
        let sla_ms = 0.100;
        // Profiles: 0 = canary_8c_8u_44b, 1 = green_16u_44b, 2 = green_24u_36b (fallback)
        let mut gate = CbfAdmissionGate::new(sla_ms, 3, 2, 0, 0.5, 4).unwrap();

        // Warm FMA execution on profile 0: tau = 0.025 ms -> h(0) = 0.075 ms >= 0
        gate.observe_exec(0, 0.025);
        assert!((gate.ewma_tau_ms(0).unwrap() - 0.025).abs() < 1e-12);
        let d_ok = gate.evaluate(0, 0, 0.0);
        assert_eq!(d_ok.action, CbfAction::Hold);
        assert_eq!(d_ok.next_idx, 0);
        assert!((d_ok.barrier_h_ms - 0.075).abs() < 1e-12);

        // Queue slack check: queue_delay_ms (0.070) + tau (0.025) = 0.095 > 0.85 * 0.100 (0.085) -> fallback!
        let d_slack = gate.evaluate(0, 0, 0.070);
        assert_eq!(d_slack.action, CbfAction::FallbackSwitch);
        assert_eq!(d_slack.next_idx, 2);

        // Queue backlog barrier check: q_waiting = 4 -> h(4) = 0.100 - 5 * 0.025 = -0.025 < 0 -> fallback!
        let d_q = gate.evaluate(0, 4, 0.0);
        assert_eq!(d_q.action, CbfAction::FallbackSwitch);
        assert_eq!(d_q.next_idx, 2);
        assert!(d_q.barrier_h_ms < 0.0);

        // Execution spike (Triad: 0.40 ms) drives EWMA tau = 0.5*0.025 + 0.5*0.40 = 0.2125 > SLA -> fallback!
        gate.observe_exec(0, 0.40);
        let d_spike = gate.evaluate(0, 0, 0.0);
        assert_eq!(d_spike.action, CbfAction::FallbackSwitch);
        assert_eq!(d_spike.next_idx, 2);

        // On fallback profile 2 during Triad (tau = 0.30 ms): h(0) < 0, streak stays 0.
        gate.observe_exec(2, 0.30);
        let d_fb_hold = gate.evaluate(2, 0, 0.0);
        assert_eq!(d_fb_hold.action, CbfAction::Hold);
        assert_eq!(d_fb_hold.next_idx, 2);
        assert_eq!(gate.safe_return_streak(), 0);

        // Phase returns to FMA (0.020 ms on fallback): tau decays below 0.070 ms so h(0) >= 0.30 * SLA.
        for _ in 0..4 {
            gate.observe_exec(2, 0.020);
        }
        assert!(gate.ewma_tau_ms(2).unwrap() <= 0.070);

        // Hysteresis requires 4 consecutive q_waiting == 0 safe evaluations; q_waiting > 0 resets streak.
        assert_eq!(gate.evaluate(2, 0, 0.0).action, CbfAction::Hold);
        assert_eq!(gate.safe_return_streak(), 1);
        assert_eq!(gate.evaluate(2, 1, 0.0).action, CbfAction::Hold);
        assert_eq!(gate.safe_return_streak(), 0);

        for step in 1..=3 {
            let d = gate.evaluate(2, 0, 0.0);
            assert_eq!(d.action, CbfAction::Hold);
            assert_eq!(d.safe_return_streak, step);
        }
        let d_ret = gate.evaluate(2, 0, 0.0);
        assert_eq!(d_ret.action, CbfAction::SafeReturnSwitch);
        assert_eq!(d_ret.next_idx, 0);
        assert_eq!(gate.safe_return_streak(), 0);
        // Stale pre-fallback tau on return_idx is cleared so profile 0 won't ping-pong immediately.
        assert!(gate.ewma_tau_ms(0).is_none());
        assert_eq!(gate.evaluate(0, 0, 0.0).action, CbfAction::Hold);
    }

    #[test]
    fn observe_canary_probe_tracks_sm_elasticity_without_unpart_drop() {
        let mut ctrl = RooflineEtaController::new(0.15, RooflineConfig::default()).unwrap();

        // Partitioned profiles only (like CanaryPool): profiles[0] is_partitioned = true.
        let profiles = vec![
            PartitionProfile {
                index: 0,
                label: "canary_8c_8u_44b".to_string(),
                compute_units_per_class: vec![8, 44],
                urgent_units: 8,
                background_units: 44,
                is_partitioned: true,
                capability: PartitionCapability::HardwareGreenContext,
                urgent_stream: 1,
                background_stream: 2,
            },
            PartitionProfile {
                index: 1,
                label: "canary_8c_16u_36b".to_string(),
                compute_units_per_class: vec![16, 36],
                urgent_units: 16,
                background_units: 36,
                is_partitioned: true,
                capability: PartitionCapability::HardwareGreenContext,
                urgent_stream: 3,
                background_stream: 4,
            },
        ];

        // Compute scaling: 8-SM canary = 0.040 ms, 16-SM main = 0.022 ms -> positive elasticity (~0.86).
        let eps_comp = ctrl.observe_canary_probe(0.040, 8, 0.022, 16).unwrap();
        assert!(eps_comp > 0.7, "expected positive compute elasticity, got {eps_comp}");
        assert!(ctrl.classifier().sm_elasticity() > 0.7);

        // Same SM count returns None without polluting elasticity.
        assert!(ctrl.observe_canary_probe(0.040, 8, 0.040, 8).is_none());

        // Memory-BW flat scaling: 8-SM canary = 0.85 ms, 16-SM main = 0.83 ms -> near-zero elasticity.
        for _ in 0..8 {
            let eps_mem = ctrl.observe_canary_probe(0.85, 8, 0.83, 16).unwrap();
            assert!(eps_mem < 0.15);
        }
        assert!(ctrl.classifier().sm_elasticity() < 0.15);

        // Under MemoryBandwidthBound on partitioned index 1 with partitioned profile 0,
        // `probe_unpart` must NEVER fire (main traffic never drops to unpartitioned).
        ctrl.sync_active_index(1);
        let mem_snap = snap_with(
            64,
            Some(87),
            Some(85),
            Some(80),
            Some(90.0),
            Some(150.0),
            Some(2000),
            0,
        );
        let lats = [0.75, 0.80, 0.85, 0.90];
        for _ in 0..4 {
            let obs = RooflineObservation {
                latencies_ms: &lats,
                urgent_ops_completed: 4,
                bg_progress: 10.0,
                energy_j: 10.0,
                duration_s: 0.1,
                snapshot: &mem_snap,
            };
            let (_, dec) = ctrl.observe_profiles(&profiles, &obs).unwrap();
            assert_ne!(dec.action, "probe_unpart");
        }
    }
}
