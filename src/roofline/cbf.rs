//! Fast-timescale discrete Control Barrier Function (CBF) admission gate.

use serde::{Deserialize, Serialize};

use crate::error::{CoreWeirError, Result};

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
    // Tracks post-return stability to damp rapid fallback/return oscillation.
    post_return_watch: usize,
    bounce_backoff_shift: u32,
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
            post_return_watch: 0,
            bounce_backoff_shift: 0,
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
        // When `current_idx` has not been measured yet (e.g. right after SafeReturnSwitch),
        // use `fallback_idx`'s observed tau as a conservative lower bound instead of 0.0.
        let fallback_tau = self
            .ewma_tau_ms
            .get(self.fallback_idx)
            .copied()
            .flatten()
            .unwrap_or(0.0);
        let tau = self
            .ewma_tau_ms
            .get(current_idx)
            .copied()
            .flatten()
            .unwrap_or(fallback_tau);
        let h = self.sla_ms - (q_waiting.saturating_add(1) as f64) * tau;
        let q_delay = if queue_delay_ms.is_finite() {
            queue_delay_ms.max(0.0)
        } else {
            0.0
        };
        let slack_exceeded = (q_delay + tau) > (self.slack_ratio * self.sla_ms);
        // Honor the 1-step hard barrier contract for both h < 0 and queue_delay_ms >= sla_ms.
        let hard_violation = h < 0.0 || q_delay >= self.sla_ms;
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
                if self.post_return_watch > 0 {
                    self.bounce_backoff_shift = (self.bounce_backoff_shift + 1).min(4);
                    self.post_return_watch = 0;
                }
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
                    if self.post_return_watch > 0 {
                        self.bounce_backoff_shift = (self.bounce_backoff_shift + 1).min(4);
                        self.post_return_watch = 0;
                    }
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
                if self.post_return_watch > 0 {
                    self.post_return_watch -= 1;
                    if self.post_return_watch == 0 {
                        self.bounce_backoff_shift = 0;
                    }
                }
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
        let required_confirm = self
            .return_confirm_steps
            .saturating_mul(1usize << self.bounce_backoff_shift);
        if !in_dwell
            && has_fallback_obs
            && q_waiting == 0
            && !slack_exceeded
            && h0 >= self.return_margin_ratio * self.sla_ms
        {
            self.safe_return_streak += 1;
            if self.safe_return_streak >= required_confirm
                && self.return_idx != self.fallback_idx
            {
                self.safe_return_streak = 0;
                self.dwell_remaining = self.min_dwell_evals;
                self.post_return_watch = self.return_confirm_steps.max(2);
                // Invalidate stale pre-fallback tau on return_idx so the returning profile
                // measures its fresh post-phase execution latency while evaluate() falls back
                // conservatively to fallback_tau until the first new observation arrives.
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
