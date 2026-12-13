//! Primal-dual $\eta_{\mathrm{CW}}$ roofline controller with zero-alloc quantile scratch buffer.

use std::cmp::Ordering;
use std::collections::VecDeque;
use std::fmt::Write as _;
use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::backend::{GpuPartitionBackend, PartitionProfile};
use crate::error::{CoreWeirError, Result};
use crate::nvml::GpuSnapshot;

use super::classifier::{RegimeClassifier, WorkloadRegime};

/// Minimum window energy (1 mJ) required to update empirical `eta_cw` statistics.
const MIN_VALID_ENERGY_J: f64 = 1e-3;

/// Per-step decay factor on `max_observed_eta_cw` so transient spikes decay smoothly.
const ETA_SCALE_DECAY: f64 = 0.98;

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

#[derive(Debug, Clone, Copy)]
struct WindowMetrics {
    p95_ms: f64,
    p99_ms: f64,
    p95_kcycles: f64,
    eta_cw: f64,
    recommended_power_cap_w: Option<f64>,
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
    pub(super) max_observed_eta_cw: f64,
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
    pub(super) scratch: Vec<f64>,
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
        // Distinguish writable management limits from read-only enforced laptop limits
        // (where NVML reports `power_default_limit_w` while `power_management_limit_w` is `None`).
        let supports_power_cap = self.cfg.max_power_w.is_some()
            || obs.snapshot.power_management_limit_w.is_some()
            || (obs.snapshot.power_limit_w.is_some()
                && obs.snapshot.power_default_limit_w.is_none());
        self.observe_profiles_with_power_cap(profiles, obs, supports_power_cap)
    }

    /// Slice-based evaluation with an explicit hardware `supports_power_cap` capability flag.
    pub fn observe_profiles_with_power_cap(
        &mut self,
        profiles: &[PartitionProfile],
        obs: &RooflineObservation<'_>,
        supports_power_cap: bool,
    ) -> Result<(usize, &RooflineDecision)> {
        if profiles.is_empty() {
            return Err(CoreWeirError::Backend(
                "profiles slice must contain at least one PartitionProfile".to_string(),
            ));
        }
        let prev_idx = self.active_idx.min(profiles.len() - 1);
        self.active_idx = prev_idx;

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

    /// Selects a single consistent latency-normalization unit per confirmed `regime_epoch`.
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

    fn validate_observation(obs: &RooflineObservation<'_>) -> Result<()> {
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
        Ok(())
    }

    fn compute_eta_cw(
        &mut self,
        obs: &RooflineObservation<'_>,
        sample_hits: usize,
        prev_idx: usize,
    ) -> (f64, bool) {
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
        (eta_cw, energy_valid)
    }

    fn classify_and_sync_epoch(
        &mut self,
        cur_profile: &PartitionProfile,
        p95_ms: f64,
        obs: &RooflineObservation<'_>,
    ) -> (WorkloadRegime, f64) {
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
            self.classifier.sync_epoch_kcycles(
                cur_profile.urgent_units,
                cur_profile.is_partitioned,
                p95_kcycles,
            );
            if unit_mode_changed {
                self.last_transition = None;
                for st in &mut self.profile_stats {
                    if st.is_valid_in(self.regime_epoch) {
                        st.ewma_p95_kcycles = p95_kcycles;
                    }
                }
            }
        }
        (regime, p95_kcycles)
    }

    #[allow(clippy::too_many_arguments)]
    fn update_profile_stats(
        &mut self,
        prev_idx: usize,
        p95_ms: f64,
        p95_kcycles: f64,
        bg_rate: f64,
        eta_cw: f64,
        energy_valid: bool,
        empty_lats: bool,
    ) {
        let a = self.cfg.alpha_ewma;
        let st = &mut self.profile_stats[prev_idx];
        if empty_lats {
            // Passive telemetry ticks without latency observations must not increment visit
            // counts or decay `ewma_bg_rate` toward 0.
            return;
        }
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
            return;
        }
        st.visits += 1;
        st.last_visit_step = self.step;
        st.ewma_p95_ms = (1.0 - a) * st.ewma_p95_ms + a * p95_ms;
        st.ewma_p95_kcycles = (1.0 - a) * st.ewma_p95_kcycles + a * p95_kcycles;
        st.ewma_bg_rate = (1.0 - a) * st.ewma_bg_rate + a * bg_rate;
        if energy_valid {
            st.ewma_eta_cw = if st.energy_visits == 0 {
                eta_cw
            } else {
                (1.0 - a) * st.ewma_eta_cw + a * eta_cw
            };
            st.energy_visits += 1;
        }
    }

    fn resolve_pending_probe(&mut self, prev_idx: usize, regime: WorkloadRegime, p95_ms: f64) {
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
                self.classifier
                    .flag_narrow_regression(self.cfg.mem_block_steps);
                let _ = probe.from_idx;
            }
        }
    }

    fn update_dual_and_blocks(&mut self, regime: WorkloadRegime, p95_ms: f64, empty_lats: bool) {
        if empty_lats {
            if regime == WorkloadRegime::Idle {
                self.dual_lambda = (self.dual_lambda * 0.85).clamp(0.0, self.cfg.lambda_max);
            }
            // Hold `dual_lambda` steady on non-Idle windows that have no latency samples yet.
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
    }

    fn decide_core(
        &mut self,
        profiles: &[PartitionProfile],
        obs: &RooflineObservation<'_>,
        supports_power_cap: bool,
    ) -> Result<CorePlan> {
        Self::validate_observation(obs)?;
        let (p95_ms, p99_ms, sample_hits) = self.compute_quantiles_and_hits(obs.latencies_ms)?;
        self.step += 1;

        if self.profile_stats.len() < profiles.len() {
            self.profile_stats
                .resize(profiles.len(), ProfileStats::default());
        }

        let prev_idx = self.active_idx;
        let cur_profile = &profiles[prev_idx];
        let (eta_cw, energy_valid) = self.compute_eta_cw(obs, sample_hits, prev_idx);
        let (regime, p95_kcycles) = self.classify_and_sync_epoch(cur_profile, p95_ms, obs);

        let empty_lats = obs.latencies_ms.is_empty();
        self.update_profile_stats(
            prev_idx,
            p95_ms,
            p95_kcycles,
            obs.bg_progress / obs.duration_s,
            eta_cw,
            energy_valid,
            empty_lats,
        );
        if !empty_lats {
            self.resolve_pending_probe(prev_idx, regime, p95_ms);
        }
        self.update_dual_and_blocks(regime, p95_ms, empty_lats);

        let headroom = obs.snapshot.thermal_headroom_c();
        let low_headroom = headroom.is_some_and(|h| h < self.cfg.min_thermal_headroom_c);
        let thermal_unsafe = obs.snapshot.is_thermal_throttled() || low_headroom;
        let recommended_power_cap_w = self.update_power_cap_advisor(
            p95_ms,
            regime,
            obs.snapshot,
            thermal_unsafe,
            supports_power_cap,
            empty_lats,
        );

        let metrics = WindowMetrics {
            p95_ms,
            p99_ms,
            p95_kcycles,
            eta_cw,
            recommended_power_cap_w,
        };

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
            return Ok(CorePlan::from_metrics(
                0,
                action,
                ReasonKind::Thermal {
                    headroom_c: headroom,
                    throttled: obs.snapshot.is_thermal_throttled(),
                    reverted: prev_idx != 0,
                },
                regime,
                metrics,
            ));
        }

        if !empty_lats {
            if let Some(plan) =
                self.check_unpart_probe(profiles, prev_idx, cur_profile, regime, metrics)
            {
                return Ok(plan);
            }

            if let Some(plan) =
                self.check_mem_bw_rollback(prev_idx, cur_profile, regime, obs.snapshot, metrics)
            {
                return Ok(plan);
            }
        }

        self.update_hysteresis_streaks(p95_ms, empty_lats, regime);
        let severe_breach = !empty_lats && p95_ms > self.sla_ms * self.cfg.severe_breach_mult;

        if self.cooldown_left > 0 {
            self.cooldown_left -= 1;
            let can_step_up = self.find_step_up_target(profiles, prev_idx, regime).is_some();
            if !(severe_breach && can_step_up) {
                return Ok(CorePlan::from_metrics(
                    prev_idx,
                    "hold",
                    ReasonKind::CooldownHold,
                    regime,
                    metrics,
                ));
            }
        }

        if self.breach_streak >= self.cfg.confirm_steps || severe_breach {
            if let Some(plan) =
                self.try_breach_step_up(profiles, prev_idx, cur_profile, regime, severe_breach, metrics)
            {
                return Ok(plan);
            }
        }

        if ((!empty_lats && p95_ms <= self.sla_ms) || regime == WorkloadRegime::Idle)
            && profiles.len() > 1
        {
            if let Some(plan) =
                self.select_primal_dual_profile(profiles, prev_idx, cur_profile, regime, metrics)
            {
                return Ok(plan);
            }
        }

        Ok(CorePlan::from_metrics(
            prev_idx,
            "hold",
            ReasonKind::SteadyHold,
            regime,
            metrics,
        ))
    }

    fn check_unpart_probe(
        &mut self,
        profiles: &[PartitionProfile],
        prev_idx: usize,
        cur_profile: &PartitionProfile,
        regime: WorkloadRegime,
        metrics: WindowMetrics,
    ) -> Option<CorePlan> {
        if !(regime == WorkloadRegime::MemoryBandwidthBound
            && prev_idx > 0
            && !profiles[0].is_partitioned
            && !self.profile_stats[0].is_valid_in(self.regime_epoch))
        {
            return None;
        }
        self.breach_streak = 0;
        self.slack_streak = 0;
        self.cooldown_left = self.cfg.cooldown_steps;
        self.pending_probe = Some(PendingUnpartProbe {
            epoch: self.regime_epoch,
            from_idx: prev_idx,
            part_urgent_units: cur_profile.urgent_units,
            part_p95_ms: metrics.p95_ms,
        });
        Some(CorePlan::from_metrics(
            0,
            "probe_unpart",
            ReasonKind::ProbeUnpart {
                epoch: self.regime_epoch,
            },
            regime,
            metrics,
        ))
    }

    fn check_mem_bw_rollback(
        &mut self,
        prev_idx: usize,
        cur_profile: &PartitionProfile,
        regime: WorkloadRegime,
        snapshot: &GpuSnapshot,
        metrics: WindowMetrics,
    ) -> Option<CorePlan> {
        let unpart_kc = if self.profile_stats[0].is_valid_in(self.regime_epoch) {
            Some(self.profile_stats[0].ewma_p95_kcycles)
        } else {
            None
        };
        let transition_check = self
            .last_transition
            .take()
            .filter(|tr| tr.epoch == self.regime_epoch);

        if !cur_profile.is_partitioned {
            return None;
        }
        let p95_kcycles = metrics.p95_kcycles;
        let narrowed_vs_prev = transition_check
            .is_some_and(|tr| tr.to_idx == prev_idx && cur_profile.urgent_units < tr.prev_urgent_units);
        let regressed_vs_prev = transition_check.is_some_and(|tr| {
            tr.to_idx == prev_idx && tr.prev_kcycles > 1e-6 && p95_kcycles > tr.prev_kcycles * 1.04
        });
        let regressed_vs_unpart =
            unpart_kc.is_some_and(|base| base > 1e-6 && p95_kcycles > base * 1.05);
        let severe_same_epoch_regression = transition_check.is_some_and(|tr| {
            tr.to_idx == prev_idx && tr.prev_kcycles > 1e-6 && p95_kcycles > tr.prev_kcycles * 1.30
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
            self.classifier
                .flag_narrow_regression(self.cfg.mem_block_steps);
            let ref_kc = transition_check
                .map(|tr| tr.prev_kcycles)
                .or(unpart_kc)
                .unwrap_or(p95_kcycles);
            return Some(CorePlan::from_metrics(
                0,
                "rollback_mem_bound",
                ReasonKind::MemBoundRollback {
                    prev_kcycles: ref_kc,
                    cur_kcycles: p95_kcycles,
                    mem_util_pct: snapshot.mem_util_pct,
                    mem_bound: true,
                },
                regime,
                metrics,
            ));
        }
        if severe_same_epoch_regression {
            self.breach_streak = 0;
            self.slack_streak = 0;
            self.cooldown_left = self.cfg.cooldown_steps;
            let ref_kc = transition_check
                .map(|tr| tr.prev_kcycles)
                .unwrap_or(p95_kcycles);
            return Some(CorePlan::from_metrics(
                0,
                "rollback_regression",
                ReasonKind::MemBoundRollback {
                    prev_kcycles: ref_kc,
                    cur_kcycles: p95_kcycles,
                    mem_util_pct: snapshot.mem_util_pct,
                    mem_bound: false,
                },
                regime,
                metrics,
            ));
        }
        None
    }

    fn update_hysteresis_streaks(
        &mut self,
        p95_ms: f64,
        empty_lats: bool,
        regime: WorkloadRegime,
    ) {
        if empty_lats {
            if regime == WorkloadRegime::Idle {
                self.slack_streak += 1;
                self.breach_streak = 0;
            }
            return;
        }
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
    }

    fn try_breach_step_up(
        &mut self,
        profiles: &[PartitionProfile],
        prev_idx: usize,
        cur_profile: &PartitionProfile,
        regime: WorkloadRegime,
        severe_breach: bool,
        metrics: WindowMetrics,
    ) -> Option<CorePlan> {
        let target_idx = self.find_step_up_target(profiles, prev_idx, regime)?;
        self.breach_streak = 0;
        self.slack_streak = 0;
        self.cooldown_left = self.cfg.cooldown_steps;
        self.last_transition = Some(TransitionRecord {
            epoch: self.regime_epoch,
            to_idx: target_idx,
            prev_kcycles: metrics.p95_kcycles,
            prev_urgent_units: cur_profile.urgent_units,
        });
        Some(CorePlan::from_metrics(
            target_idx,
            "step_up",
            ReasonKind::BreachStepUp {
                severe: severe_breach,
            },
            regime,
            metrics,
        ))
    }

    fn select_primal_dual_profile(
        &mut self,
        profiles: &[PartitionProfile],
        prev_idx: usize,
        cur_profile: &PartitionProfile,
        regime: WorkloadRegime,
        metrics: WindowMetrics,
    ) -> Option<CorePlan> {
        let cur_score = self.profile_lagrangian_score(prev_idx, false);
        let mut best_idx = prev_idx;
        let mut best_score = cur_score;
        let mut is_explore = false;
        let mut unvisited_step_down: Option<usize> = None;

        for (idx, prof) in profiles.iter().enumerate() {
            if idx == prev_idx || self.is_profile_blocked(idx, prof, regime) {
                continue;
            }
            let st = &self.profile_stats[idx];
            if st.is_valid_in(self.regime_epoch) {
                let stale =
                    self.step.saturating_sub(st.last_visit_step) >= self.cfg.stale_profile_steps;
                let cand_score = self.profile_lagrangian_score(idx, stale);
                let rel_margin = if idx < prev_idx && self.slack_streak >= self.cfg.confirm_steps {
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
                // Record unvisited smaller slice as fallback without skipping higher-scoring visited profiles.
                unvisited_step_down = Some(idx);
            }
        }

        if best_idx == prev_idx {
            if let Some(down_idx) = unvisited_step_down {
                best_idx = down_idx;
                is_explore = false;
            }
        }

        if best_idx == prev_idx
            || !(self.slack_streak >= self.cfg.confirm_steps
                || is_explore
                || regime == WorkloadRegime::Idle)
        {
            return None;
        }

        self.breach_streak = 0;
        self.slack_streak = 0;
        self.cooldown_left = self.cfg.cooldown_steps;
        self.last_transition = Some(TransitionRecord {
            epoch: self.regime_epoch,
            to_idx: best_idx,
            prev_kcycles: metrics.p95_kcycles,
            prev_urgent_units: cur_profile.urgent_units,
        });
        let action = if is_explore {
            "explore"
        } else if best_idx < prev_idx {
            "step_down"
        } else {
            "step_up"
        };
        Some(CorePlan::from_metrics(
            best_idx,
            action,
            ReasonKind::PrimalDualSelect {
                score: best_score,
                explore: is_explore,
            },
            regime,
            metrics,
        ))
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
        empty_lats: bool,
    ) -> Option<f64> {
        if !self.cfg.enable_power_cap_advisor || !supports_power_cap {
            return None;
        }

        if let Some(lim) = self.cfg.max_power_w {
            self.nominal_power_w = Some(lim.max(self.cfg.min_power_w));
        } else if let Some(obs_lim) = snapshot
            .power_management_limit_w
            .or(snapshot.power_limit_w)
            .filter(|w| w.is_finite() && *w > 0.0)
        {
            self.nominal_power_w = Some(match self.nominal_power_w {
                Some(prev) => prev.max(obs_lim),
                None => obs_lim,
            });
        }

        let nom_w = self.nominal_power_w?;
        let min_w = self.cfg.min_power_w.min(nom_w);

        if thermal_unsafe || (!empty_lats && p95_ms > self.cfg.power_restore_ratio * self.sla_ms) {
            self.power_slack_streak = 0;
            self.current_power_cap_w = Some(nom_w);
            return self.current_power_cap_w;
        }

        if !empty_lats
            && p95_ms < self.cfg.power_slack_ratio * self.sla_ms
            && regime != WorkloadRegime::Idle
        {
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

impl CorePlan {
    #[inline]
    fn from_metrics(
        next_idx: usize,
        action: &'static str,
        reason_kind: ReasonKind,
        regime: WorkloadRegime,
        m: WindowMetrics,
    ) -> Self {
        Self {
            next_idx,
            action,
            reason_kind,
            regime,
            p95_ms: m.p95_ms,
            p99_ms: m.p99_ms,
            p95_kcycles: m.p95_kcycles,
            eta_cw: m.eta_cw,
            recommended_power_cap_w: m.recommended_power_cap_w,
        }
    }
}
