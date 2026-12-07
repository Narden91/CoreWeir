//! Closed-loop adaptive SM partition controller with zero-alloc p95 scratch buffer.

#![cfg(any(feature = "cuda", feature = "driver"))]

use std::cmp::Ordering;
use std::collections::VecDeque;
use std::time::Instant;

use crate::error::{CoreWeirError, Result};
use crate::nvml::GpuSnapshot;
use crate::silicon::{evaluate_split_safety, StreamRef};

use super::pools::GreenContextPool;
use super::{AdaptiveConfig, ControlDecision, StreamPair};

#[derive(Debug, Clone, Copy)]
struct LastTransition {
    from_idx: usize,
    to_idx: usize,
    prev_p95_ms: f64,
    baseline_unpart_p95_ms: f64,
}

struct PlannedSwitch {
    action: &'static str,
    reason: String,
    switch_cost_ms: f64,
}

/// Closed-loop SM partition controller driven by CUDA Event latency and live NVML telemetry.
///
/// Performs O(1) pool index switching and computes sample p95 over a reusable scratch buffer,
/// appending structured [`ControlDecision`] audit records to a bounded `VecDeque`.
pub struct AdaptiveSiliconController<'pool> {
    pool: &'pool GreenContextPool,
    sla_ms: f64,
    cfg: AdaptiveConfig,
    state_idx: usize,
    step: usize,
    breach_streak: usize,
    slack_streak: usize,
    cooldown_left: usize,
    last_transition: Option<LastTransition>,
    blocked_small_slice_steps: usize,
    scratch_p95: Vec<f64>,
    history: VecDeque<ControlDecision>,
}

impl<'pool> AdaptiveSiliconController<'pool> {
    /// Creates a new controller initialized at `"unpartitioned"` (index `0`).
    pub fn new(
        pool: &'pool GreenContextPool,
        sla_ms: f64,
        cfg: AdaptiveConfig,
    ) -> Result<Self> {
        if !sla_ms.is_finite() || sla_ms <= 0.0 {
            return Err(CoreWeirError::Cuda {
                code: -1,
                message: format!("sla_ms must be finite and positive, got {sla_ms}"),
            });
        }
        if pool.is_empty() || pool.is_closed() {
            return Err(CoreWeirError::Cuda {
                code: -1,
                message:
                    "GreenContextPool must be open and contain at least the unpartitioned state"
                        .to_string(),
            });
        }
        let history_cap = cfg.history_cap.max(1);
        let cfg = AdaptiveConfig {
            confirm_steps: cfg.confirm_steps.max(1),
            history_cap,
            ..cfg
        };
        Ok(Self {
            pool,
            sla_ms,
            cfg,
            state_idx: 0,
            step: 0,
            breach_streak: 0,
            slack_streak: 0,
            cooldown_left: 0,
            last_transition: None,
            blocked_small_slice_steps: 0,
            scratch_p95: Vec::with_capacity(512),
            history: VecDeque::with_capacity(history_cap.min(4096)),
        })
    }

    /// Target urgent SLA in milliseconds.
    pub fn sla_ms(&self) -> f64 {
        self.sla_ms
    }

    /// Index of the active [`StreamPair`] in the pool.
    pub fn active_idx(&self) -> usize {
        self.state_idx
    }

    /// Label of the active partition.
    pub fn active_label(&self) -> &str {
        &self.pool.labels()[self.state_idx]
    }

    /// Active [`StreamPair`] for submitting urgent and background CUDA work.
    pub fn active_pair(&self) -> &StreamPair {
        self.pool.pair(self.state_idx)
    }

    /// Lifetime-bound `(urgent_stream, background_stream)` borrows for the active profile.
    pub fn active_stream_refs(&self) -> Result<(StreamRef<'pool>, StreamRef<'pool>)> {
        self.pool.stream_refs(self.state_idx)
    }

    /// Bounded decision history (newest at back, capped at `history_cap`).
    pub fn history(&self) -> &VecDeque<ControlDecision> {
        &self.history
    }

    fn switch_to(&mut self, target_idx: usize) -> f64 {
        let t0 = Instant::now();
        self.state_idx = target_idx;
        let _ = self.pool.pair(target_idx);
        t0.elapsed().as_secs_f64() * 1000.0
    }

    fn compute_p95_in_scratch(&mut self, latencies_ms: &[f64]) -> Result<f64> {
        if latencies_ms.is_empty() {
            return Err(CoreWeirError::Cuda {
                code: -1,
                message: "latencies_ms must contain at least one timing sample".to_string(),
            });
        }
        self.scratch_p95.clear();
        if self.scratch_p95.capacity() < latencies_ms.len() {
            self.scratch_p95
                .reserve(latencies_ms.len() - self.scratch_p95.capacity());
        }
        for &v in latencies_ms {
            if !v.is_finite() {
                return Err(CoreWeirError::Cuda {
                    code: -1,
                    message: format!("Non-finite latency sample: {v}"),
                });
            }
            self.scratch_p95.push(v);
        }
        let n = self.scratch_p95.len();
        if n == 1 {
            return Ok(self.scratch_p95[0]);
        }
        let pos = 0.95 * ((n - 1) as f64);
        let lo = pos.floor() as usize;
        let hi = pos.ceil() as usize;
        let cmp = |a: &f64, b: &f64| a.partial_cmp(b).unwrap_or(Ordering::Equal);
        let (_, lo_val, tail) = self.scratch_p95.select_nth_unstable_by(lo, cmp);
        let v_lo = *lo_val;
        if hi == lo {
            return Ok(v_lo);
        }
        let v_hi = tail.iter().copied().fold(f64::INFINITY, f64::min);
        let frac = pos - (lo as f64);
        Ok(v_lo + frac * (v_hi - v_lo))
    }

    /// Evaluates one control window of CUDA Event latencies and live NVML telemetry.
    pub fn observe_and_decide(
        &mut self,
        latencies_ms: &[f64],
        snapshot: &GpuSnapshot,
    ) -> Result<&ControlDecision> {
        let p95 = self.compute_p95_in_scratch(latencies_ms)?;
        self.step += 1;
        let prev_idx = self.state_idx;

        if self.blocked_small_slice_steps > 0 {
            self.blocked_small_slice_steps -= 1;
        }

        if let Some(plan) = self.check_thermal_guard(prev_idx, snapshot) {
            return Ok(self.record(prev_idx, plan.action, plan.reason, p95, snapshot, plan.switch_cost_ms));
        }

        if let Some(plan) = self.check_mem_bw_rollback(prev_idx, p95, snapshot) {
            return Ok(self.record(prev_idx, plan.action, plan.reason, p95, snapshot, plan.switch_cost_ms));
        }

        self.update_hysteresis_streaks(p95);
        let severe_breach = p95 > self.sla_ms * 1.5;

        if self.cooldown_left > 0 {
            self.cooldown_left -= 1;
            if !(severe_breach && prev_idx + 1 < self.pool.len()) {
                return Ok(self.record(
                    prev_idx,
                    "hold",
                    "Cooldown active after recent partition switch".to_string(),
                    p95,
                    snapshot,
                    0.0,
                ));
            }
        }

        if let Some(plan) = self.try_step_up(prev_idx, p95, severe_breach, snapshot) {
            return Ok(self.record(prev_idx, plan.action, plan.reason, p95, snapshot, plan.switch_cost_ms));
        }

        if let Some(plan) = self.try_step_down(prev_idx, p95) {
            return Ok(self.record(prev_idx, plan.action, plan.reason, p95, snapshot, plan.switch_cost_ms));
        }

        let reason = format!(
            "Holding {} (p95={p95:.3} ms vs SLA={:.3} ms)",
            self.pool.labels()[prev_idx],
            self.sla_ms
        );
        Ok(self.record(prev_idx, "hold", reason, p95, snapshot, 0.0))
    }

    fn check_thermal_guard(
        &mut self,
        prev_idx: usize,
        snapshot: &GpuSnapshot,
    ) -> Option<PlannedSwitch> {
        let headroom = snapshot.thermal_headroom_c();
        let low_headroom = headroom.is_some_and(|h| h < self.cfg.min_thermal_headroom_c);
        if !(snapshot.is_thermal_throttled() || low_headroom) {
            return None;
        }
        self.breach_streak = 0;
        self.slack_streak = 0;
        self.last_transition = None;
        let headroom_str = headroom.map_or_else(|| "N/A".to_string(), |h| format!("{h:.1}"));
        if prev_idx != 0 {
            let sw_ms = self.switch_to(0);
            return Some(PlannedSwitch {
                action: "thermal_fallback",
                reason: format!(
                    "Thermal guard triggered (headroom={headroom_str} C, throttled={}); reverted to unpartitioned",
                    snapshot.is_thermal_throttled()
                ),
                switch_cost_ms: sw_ms,
            });
        }
        Some(PlannedSwitch {
            action: "hold",
            reason: format!("Thermal guard active (headroom={headroom_str} C); holding unpartitioned"),
            switch_cost_ms: 0.0,
        })
    }

    fn check_mem_bw_rollback(
        &mut self,
        prev_idx: usize,
        p95: f64,
        snapshot: &GpuSnapshot,
    ) -> Option<PlannedSwitch> {
        let tr = self.last_transition.take()?;
        if !(prev_idx == tr.to_idx && tr.to_idx > tr.from_idx) {
            return None;
        }
        let worsened_ratio = p95 / tr.prev_p95_ms.max(1e-6);
        let high_mem = snapshot
            .mem_util_pct
            .is_some_and(|m| m >= self.cfg.mem_bw_threshold_pct);
        if !((worsened_ratio > 1.05 && high_mem) || worsened_ratio > 1.20) {
            return None;
        }

        self.breach_streak = 0;
        self.slack_streak = 0;
        self.cooldown_left = self.cfg.cooldown_steps;

        let mem_str = snapshot
            .mem_util_pct
            .map_or_else(|| "N/A".to_string(), |m| format!("{m}%"));

        if tr.from_idx == 0 && tr.to_idx == 1 {
            self.blocked_small_slice_steps = 4;
            if tr.prev_p95_ms <= self.sla_ms || self.pool.len() <= 2 {
                let sw_ms = self.switch_to(0);
                return Some(PlannedSwitch {
                    action: "rollback_mem_bound",
                    reason: format!(
                        "Small slice degraded p95 ({:.3} -> {:.3} ms, mem={mem_str}); rolled back to unpartitioned",
                        tr.prev_p95_ms, p95
                    ),
                    switch_cost_ms: sw_ms,
                });
            }

            let target_sms = self.pool.pair(2).urgent_sms;
            let verdict = evaluate_split_safety(
                self.pool.sm_info(),
                target_sms,
                Some(snapshot),
                false,
                self.cfg.min_thermal_headroom_c,
                true,
            );
            if verdict.passed {
                self.last_transition = Some(LastTransition {
                    from_idx: 0,
                    to_idx: 2,
                    prev_p95_ms: tr.baseline_unpart_p95_ms,
                    baseline_unpart_p95_ms: tr.baseline_unpart_p95_ms,
                });
                let sw_ms = self.switch_to(2);
                return Some(PlannedSwitch {
                    action: "rollback_mem_bound",
                    reason: format!(
                        "Small slice degraded memory-bound p95 ({:.3} -> {:.3} ms, mem={mem_str}); widened to {}",
                        tr.prev_p95_ms,
                        p95,
                        self.pool.labels()[2]
                    ),
                    switch_cost_ms: sw_ms,
                });
            }
            let sw_ms = self.switch_to(0);
            return Some(PlannedSwitch {
                action: "rollback_mem_bound",
                reason: format!(
                    "Small slice degraded p95 ({:.3} -> {:.3} ms, mem={mem_str}) and wider split failed safety ({}); reverted to unpartitioned",
                    tr.prev_p95_ms,
                    p95,
                    verdict.reasons.join("; ")
                ),
                switch_cost_ms: sw_ms,
            });
        }

        let sw_ms = self.switch_to(0);
        Some(PlannedSwitch {
            action: "rollback_mem_bound",
            reason: format!(
                "Partition {} degraded p95 ({:.3} -> {:.3} ms vs baseline {:.3} ms, mem={mem_str}); rolled back to unpartitioned",
                self.pool.labels()[tr.to_idx],
                tr.prev_p95_ms,
                p95,
                tr.baseline_unpart_p95_ms
            ),
            switch_cost_ms: sw_ms,
        })
    }

    fn update_hysteresis_streaks(&mut self, p95: f64) {
        if p95 > self.sla_ms * self.cfg.up_margin {
            self.breach_streak += 1;
            self.slack_streak = 0;
        } else if p95 < self.sla_ms * self.cfg.down_margin {
            self.slack_streak += 1;
            self.breach_streak = 0;
        } else {
            self.breach_streak = 0;
            self.slack_streak = 0;
        }
    }

    fn try_step_up(
        &mut self,
        prev_idx: usize,
        p95: f64,
        severe_breach: bool,
        snapshot: &GpuSnapshot,
    ) -> Option<PlannedSwitch> {
        if !((self.breach_streak >= self.cfg.confirm_steps || severe_breach)
            && prev_idx + 1 < self.pool.len())
        {
            return None;
        }
        let mut next_idx = prev_idx + 1;
        if next_idx == 1 && self.blocked_small_slice_steps > 0 && self.pool.len() > 2 {
            next_idx = 2;
        }
        let urgent_sms = self.pool.pair(next_idx).urgent_sms;
        let verdict = evaluate_split_safety(
            self.pool.sm_info(),
            urgent_sms,
            Some(snapshot),
            false,
            self.cfg.min_thermal_headroom_c,
            true,
        );
        if !verdict.passed {
            return None;
        }
        self.breach_streak = 0;
        self.slack_streak = 0;
        self.cooldown_left = self.cfg.cooldown_steps;
        self.last_transition = Some(LastTransition {
            from_idx: prev_idx,
            to_idx: next_idx,
            prev_p95_ms: p95,
            baseline_unpart_p95_ms: if prev_idx == 0 { p95 } else { self.sla_ms },
        });
        let sw_ms = self.switch_to(next_idx);
        Some(PlannedSwitch {
            action: "step_up",
            reason: format!(
                "Urgent p95 {p95:.3} ms > SLA {:.3} ms; switched to {}",
                self.sla_ms,
                self.pool.labels()[next_idx]
            ),
            switch_cost_ms: sw_ms,
        })
    }

    fn try_step_down(&mut self, prev_idx: usize, p95: f64) -> Option<PlannedSwitch> {
        if !(self.slack_streak >= self.cfg.confirm_steps && prev_idx > 0) {
            return None;
        }
        let mut next_idx = prev_idx - 1;
        if next_idx == 1 && self.blocked_small_slice_steps > 0 {
            next_idx = 0;
        }
        self.breach_streak = 0;
        self.slack_streak = 0;
        self.cooldown_left = self.cfg.cooldown_steps;
        let sw_ms = self.switch_to(next_idx);
        Some(PlannedSwitch {
            action: "step_down",
            reason: format!(
                "Urgent p95 {p95:.3} ms < {:.0}% of SLA; reclaimed SMs -> {}",
                self.cfg.down_margin * 100.0,
                self.pool.labels()[next_idx]
            ),
            switch_cost_ms: sw_ms,
        })
    }

    fn record(
        &mut self,
        prev_idx: usize,
        action: &'static str,
        reason: String,
        p95_ms: f64,
        snapshot: &GpuSnapshot,
        switch_cost_ms: f64,
    ) -> &ControlDecision {
        let prev_label = self.pool.labels()[prev_idx].as_str();
        let next_label = self.pool.labels()[self.state_idx].as_str();
        let mem_util_pct = snapshot.mem_util_pct;
        let thermal_headroom_c = snapshot.thermal_headroom_c();

        if self.history.len() >= self.cfg.history_cap {
            if let Some(mut slot) = self.history.pop_front() {
                slot.step = self.step;
                slot.previous_label.clear();
                slot.previous_label.push_str(prev_label);
                slot.next_label.clear();
                slot.next_label.push_str(next_label);
                slot.action.clear();
                slot.action.push_str(action);
                slot.reason = reason;
                slot.observed_p95_ms = p95_ms;
                slot.sla_ms = self.sla_ms;
                slot.mem_util_pct = mem_util_pct;
                slot.thermal_headroom_c = thermal_headroom_c;
                slot.switch_cost_ms = switch_cost_ms;
                self.history.push_back(slot);
                return self
                    .history
                    .back()
                    .expect("history is non-empty immediately after push_back");
            }
        }

        self.history.push_back(ControlDecision {
            step: self.step,
            previous_label: prev_label.to_string(),
            next_label: next_label.to_string(),
            action: action.to_string(),
            reason,
            observed_p95_ms: p95_ms,
            sla_ms: self.sla_ms,
            mem_util_pct,
            thermal_headroom_c,
            switch_cost_ms,
        });
        self.history
            .back()
            .expect("history is non-empty immediately after push_back")
    }
}
