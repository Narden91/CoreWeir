//! Pre-allocated Green Context pool for O(1) stream-pair switching and adaptive SM controller
//! with a reusable p95 quantile scratch buffer.
//!
//! Pure-Rust configuration and decision records ([`StreamPair`], [`ControlDecision`],
//! [`AdaptiveConfig`]) are always compiled. Live CUDA pool management ([`GreenContextPool`])
//! and closed-loop CUDA controller execution ([`AdaptiveSiliconController`]) are gated behind
//! `--features cuda`.

use serde::{Deserialize, Serialize};

/// Pair of CUDA streams corresponding to one SM partition configuration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StreamPair {
    /// Human-readable partition label (e.g. `"unpartitioned"`, `"green_8u_52b"`).
    pub label: String,
    /// Number of SMs available to urgent work.
    pub urgent_sms: i32,
    /// Number of SMs available to background work.
    pub background_sms: i32,
    /// Raw urgent CUDA stream handle (`uint64_t`).
    pub urgent_stream: u64,
    /// Raw background CUDA stream handle (`uint64_t`).
    pub background_stream: u64,
    /// `true` for hardware Green Context splits; `false` for unpartitioned baseline streams.
    pub is_partitioned: bool,
}

/// Recorded state transition or hold decision emitted by `AdaptiveSiliconController`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ControlDecision {
    /// Monotonic control-step index (1-based).
    pub step: usize,
    /// Active partition label prior to this decision.
    pub previous_label: String,
    /// Active partition label after this decision.
    pub next_label: String,
    /// Decision action (`"hold"`, `"step_up"`, `"step_down"`, `"rollback_mem_bound"`, `"thermal_fallback"`).
    pub action: String,
    /// Diagnostic explanation for the transition or hold.
    pub reason: String,
    /// Observed urgent p95 latency (ms) in this window.
    pub observed_p95_ms: f64,
    /// Target urgent SLA (ms).
    pub sla_ms: f64,
    /// Observed memory controller utilization percentage (`None` if unsupported).
    pub mem_util_pct: Option<u32>,
    /// Observed thermal headroom in degrees Celsius (`None` if unsupported).
    pub thermal_headroom_c: Option<f64>,
    /// Host-side O(1) stream-swap cost in milliseconds.
    pub switch_cost_ms: f64,
}

/// Configuration for `AdaptiveSiliconController`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AdaptiveConfig {
    /// Multiplier above `sla_ms` triggering a breach streak (default `1.0`).
    pub up_margin: f64,
    /// Multiplier below `sla_ms` triggering a slack streak (default `0.55`).
    pub down_margin: f64,
    /// Consecutive steps required to confirm mild step-up or step-down (default `2`).
    pub confirm_steps: usize,
    /// Cooldown windows after a partition switch (default `1`).
    pub cooldown_steps: usize,
    /// Minimum required thermal headroom in degrees Celsius (default `8.0`).
    pub min_thermal_headroom_c: f64,
    /// Memory utilization threshold (%) indicating bandwidth-sensitive contention (default `50`).
    pub mem_bw_threshold_pct: u32,
    /// Bounded ring capacity for `history` (default `4096`).
    pub history_cap: usize,
}

impl Default for AdaptiveConfig {
    fn default() -> Self {
        Self {
            up_margin: 1.0,
            down_margin: 0.55,
            confirm_steps: 2,
            cooldown_steps: 1,
            min_thermal_headroom_c: 8.0,
            mem_bw_threshold_pct: 50,
            history_cap: 4096,
        }
    }
}

#[cfg(feature = "cuda")]
mod cuda_ctrl {
    use std::cmp::Ordering;
    use std::collections::{BTreeSet, VecDeque};
    use std::time::Instant;

    use crate::error::{CoreWeirError, Result};
    use crate::nvml::GpuSnapshot;
    use crate::silicon::{
        evaluate_split_safety, evaluate_split_safety_default, CudaStream, DeviceSmInfo,
        GreenContextSplit, SiliconController, StreamRef,
    };

    use super::{AdaptiveConfig, ControlDecision, StreamPair};

    /// Pre-allocates hardware-aligned Green Context splits once so runtime switching is an O(1) swap.
    ///
    /// `GreenContextPool` is `Send + !Sync` (via its owned [`CudaStream`] and [`GreenContextSplit`] handles).
    pub struct GreenContextPool {
        sm_info: DeviceSmInfo,
        unpart_urgent: Option<CudaStream>,
        unpart_bg: Option<CudaStream>,
        splits: Vec<GreenContextSplit>,
        pairs: Vec<StreamPair>,
        labels: Vec<String>,
        warnings: Vec<String>,
        init_ms: f64,
        closed: bool,
    }

    impl GreenContextPool {
        /// Pre-allocates the unpartitioned baseline plus aligned splits for `urgent_targets`
        /// with balanced workqueues enabled.
        pub fn new(controller: &SiliconController, urgent_targets: &[i32]) -> Result<Self> {
            Self::new_with_options(controller, urgent_targets, true)
        }

        /// Pre-allocates splits with explicit control over `enable_balanced_wq`.
        pub fn new_with_options(
            controller: &SiliconController,
            urgent_targets: &[i32],
            enable_balanced_wq: bool,
        ) -> Result<Self> {
            let t0 = Instant::now();
            controller.bind_device()?;
            let sm_info = controller.sm_info().clone();

            let unpart_urgent = CudaStream::new()?;
            let unpart_bg = CudaStream::new()?;

            let mut pairs = Vec::with_capacity(1 + urgent_targets.len());
            let mut labels = Vec::with_capacity(1 + urgent_targets.len());
            pairs.push(StreamPair {
                label: "unpartitioned".to_string(),
                urgent_sms: sm_info.total_sms,
                background_sms: sm_info.total_sms,
                urgent_stream: unpart_urgent.raw(),
                background_stream: unpart_bg.raw(),
                is_partitioned: false,
            });
            labels.push("unpartitioned".to_string());

            let align = sm_info
                .min_partition_size
                .max(sm_info.coscheduled_alignment)
                .max(1);
            let mut sorted_targets: Vec<i32> = urgent_targets.to_vec();
            sorted_targets.sort_unstable();

            let mut seen_snapped = BTreeSet::new();
            let mut seen_actual = BTreeSet::new();
            let mut splits = Vec::new();
            let mut warnings = Vec::new();

            for target in sorted_targets {
                let aligned = (target / align) * align;
                let snapped = sm_info.min_partition_size.max(aligned);
                if !seen_snapped.insert(snapped) {
                    warnings.push(format!(
                        "Target urgent_sms={target} snapped to {snapped} SMs (align={align}) and collapsed onto an existing split"
                    ));
                    continue;
                }
                let verdict = evaluate_split_safety_default(&sm_info, snapped, None);
                if !verdict.passed {
                    warnings.push(format!(
                        "Skipped target urgent_sms={target} (snapped={snapped}): {}",
                        verdict.reasons.join("; ")
                    ));
                    continue;
                }
                let sp = controller.create_split(snapped, false, enable_balanced_wq, None, true)?;
                if !seen_actual.insert(sp.urgent_sms()) {
                    let actual = sp.urgent_sms();
                    let mut dup = sp;
                    dup.close()?;
                    warnings.push(format!(
                        "Hardware rounded snapped target {snapped} to {actual} SMs, collapsing onto existing split"
                    ));
                    continue;
                }

                let label = format!("green_{}u_{}b", sp.urgent_sms(), sp.background_sms());
                pairs.push(StreamPair {
                    label: label.clone(),
                    urgent_sms: sp.urgent_sms(),
                    background_sms: sp.background_sms(),
                    urgent_stream: sp.urgent_stream(),
                    background_stream: sp.background_stream(),
                    is_partitioned: true,
                });
                labels.push(label);
                splits.push(sp);
            }

            let init_ms = t0.elapsed().as_secs_f64() * 1000.0;
            Ok(Self {
                sm_info,
                unpart_urgent: Some(unpart_urgent),
                unpart_bg: Some(unpart_bg),
                splits,
                pairs,
                labels,
                warnings,
                init_ms,
                closed: false,
            })
        }

        /// Returns `true` if [`Self::close`] has already been called.
        pub fn is_closed(&self) -> bool {
            self.closed
        }

        /// Cached device SM capabilities.
        pub fn sm_info(&self) -> &DeviceSmInfo {
            &self.sm_info
        }

        /// Partition labels in ascending urgent-SM order (`labels[0] == "unpartitioned"`).
        pub fn labels(&self) -> &[String] {
            &self.labels
        }

        /// All pre-allocated [`StreamPair`] profiles (`empty` after [`Self::close`]).
        pub fn pairs(&self) -> &[StreamPair] {
            &self.pairs
        }

        /// Number of states in the pool (including `"unpartitioned"` at index `0`, or `0` if closed).
        pub fn len(&self) -> usize {
            self.pairs.len()
        }

        /// Returns `true` if the pool has no entries (or has been closed).
        pub fn is_empty(&self) -> bool {
            self.pairs.is_empty()
        }

        /// Direct O(1) lookup by index.
        pub fn pair(&self, idx: usize) -> &StreamPair {
            &self.pairs[idx]
        }

        /// Lifetime-bound borrow of profile `idx`'s urgent stream (`Err` if closed or out of bounds).
        pub fn urgent_stream_ref(&self, idx: usize) -> Result<StreamRef<'_>> {
            if self.closed {
                return Err(CoreWeirError::Cuda {
                    code: -1,
                    message: "GreenContextPool is closed".to_string(),
                });
            }
            if idx == 0 {
                return self
                    .unpart_urgent
                    .as_ref()
                    .map(CudaStream::stream_ref)
                    .ok_or_else(|| CoreWeirError::Cuda {
                        code: -1,
                        message: "Unpartitioned urgent stream unavailable".to_string(),
                    });
            }
            self.splits
                .get(idx - 1)
                .ok_or_else(|| CoreWeirError::Cuda {
                    code: -1,
                    message: format!(
                        "GreenContextPool index {idx} out of bounds (0..{})",
                        self.pairs.len()
                    ),
                })?
                .urgent_stream_ref()
        }

        /// Lifetime-bound borrow of profile `idx`'s background stream (`Err` if closed or out of bounds).
        pub fn background_stream_ref(&self, idx: usize) -> Result<StreamRef<'_>> {
            if self.closed {
                return Err(CoreWeirError::Cuda {
                    code: -1,
                    message: "GreenContextPool is closed".to_string(),
                });
            }
            if idx == 0 {
                return self
                    .unpart_bg
                    .as_ref()
                    .map(CudaStream::stream_ref)
                    .ok_or_else(|| CoreWeirError::Cuda {
                        code: -1,
                        message: "Unpartitioned background stream unavailable".to_string(),
                    });
            }
            self.splits
                .get(idx - 1)
                .ok_or_else(|| CoreWeirError::Cuda {
                    code: -1,
                    message: format!(
                        "GreenContextPool index {idx} out of bounds (0..{})",
                        self.pairs.len()
                    ),
                })?
                .background_stream_ref()
        }

        /// Lifetime-bound `(urgent_stream, background_stream)` borrow for profile `idx`.
        pub fn stream_refs(&self, idx: usize) -> Result<(StreamRef<'_>, StreamRef<'_>)> {
            Ok((self.urgent_stream_ref(idx)?, self.background_stream_ref(idx)?))
        }

        /// Looks up a [`StreamPair`] by label.
        pub fn get(&self, label: &str) -> Option<&StreamPair> {
            self.pairs.iter().find(|p| p.label == label)
        }

        /// Returns the pool index for `label`, if present.
        pub fn index_of(&self, label: &str) -> Option<usize> {
            self.labels.iter().position(|l| l == label)
        }

        /// Deduplication or safety-skip warnings collected during pool construction.
        pub fn warnings(&self) -> &[String] {
            &self.warnings
        }

        /// Pool pre-allocation latency in milliseconds.
        pub fn init_ms(&self) -> f64 {
            self.init_ms
        }

        /// Synchronizes and destroys all owned streams and Green Context splits, clearing all raw handles.
        pub fn close(&mut self) -> Result<()> {
            if self.closed {
                return Ok(());
            }
            self.closed = true;
            for p in &mut self.pairs {
                p.urgent_stream = 0;
                p.background_stream = 0;
            }
            self.pairs.clear();
            self.labels.clear();

            let mut first_err: Option<CoreWeirError> = None;
            for sp in &mut self.splits {
                if let Err(e) = sp.close() {
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
            }
            self.splits.clear();
            drop(self.unpart_urgent.take());
            drop(self.unpart_bg.take());

            if let Some(err) = first_err {
                return Err(err);
            }
            Ok(())
        }
    }

    #[derive(Debug, Clone, Copy)]
    struct LastTransition {
        from_idx: usize,
        to_idx: usize,
        prev_p95_ms: f64,
        baseline_unpart_p95_ms: f64,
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

            // 1. Thermal safety guard always overrides performance optimization.
            let headroom = snapshot.thermal_headroom_c();
            let low_headroom = headroom.is_some_and(|h| h < self.cfg.min_thermal_headroom_c);
            if snapshot.is_thermal_throttled() || low_headroom {
                self.breach_streak = 0;
                self.slack_streak = 0;
                self.last_transition = None;
                if prev_idx != 0 {
                    let sw_ms = self.switch_to(0);
                    let reason = format!(
                        "Thermal guard triggered (headroom={} C, throttled={}); reverted to unpartitioned",
                        headroom.map_or_else(|| "N/A".to_string(), |h| format!("{h:.1}")),
                        snapshot.is_thermal_throttled()
                    );
                    return Ok(self.record(
                        prev_idx,
                        "thermal_fallback",
                        reason,
                        p95,
                        snapshot,
                        sw_ms,
                    ));
                }
                let reason = format!(
                    "Thermal guard active (headroom={} C); holding unpartitioned",
                    headroom.map_or_else(|| "N/A".to_string(), |h| format!("{h:.1}"))
                );
                return Ok(self.record(prev_idx, "hold", reason, p95, snapshot, 0.0));
            }

            // 2. Generalized memory-bandwidth regime guard across any step-up transition.
            if let Some(tr) = self.last_transition.take() {
                if prev_idx == tr.to_idx && tr.to_idx > tr.from_idx {
                    let worsened_ratio = p95 / tr.prev_p95_ms.max(1e-6);
                    let high_mem = snapshot
                        .mem_util_pct
                        .is_some_and(|m| m >= self.cfg.mem_bw_threshold_pct);
                    if (worsened_ratio > 1.05 && high_mem) || worsened_ratio > 1.20 {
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
                                let reason = format!(
                                    "Small slice degraded p95 ({:.3} -> {:.3} ms, mem={mem_str}); rolled back to unpartitioned",
                                    tr.prev_p95_ms, p95
                                );
                                return Ok(self.record(
                                    prev_idx,
                                    "rollback_mem_bound",
                                    reason,
                                    p95,
                                    snapshot,
                                    sw_ms,
                                ));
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
                                let reason = format!(
                                    "Small slice degraded memory-bound p95 ({:.3} -> {:.3} ms, mem={mem_str}); widened to {}",
                                    tr.prev_p95_ms,
                                    p95,
                                    self.pool.labels()[2]
                                );
                                return Ok(self.record(
                                    prev_idx,
                                    "rollback_mem_bound",
                                    reason,
                                    p95,
                                    snapshot,
                                    sw_ms,
                                ));
                            } else {
                                let sw_ms = self.switch_to(0);
                                let reason = format!(
                                    "Small slice degraded p95 ({:.3} -> {:.3} ms, mem={mem_str}) and wider split failed safety ({}); reverted to unpartitioned",
                                    tr.prev_p95_ms,
                                    p95,
                                    verdict.reasons.join("; ")
                                );
                                return Ok(self.record(
                                    prev_idx,
                                    "rollback_mem_bound",
                                    reason,
                                    p95,
                                    snapshot,
                                    sw_ms,
                                ));
                            }
                        } else {
                            let sw_ms = self.switch_to(0);
                            let reason = format!(
                                "Partition {} degraded p95 ({:.3} -> {:.3} ms vs baseline {:.3} ms, mem={mem_str}); rolled back to unpartitioned",
                                self.pool.labels()[tr.to_idx],
                                tr.prev_p95_ms,
                                p95,
                                tr.baseline_unpart_p95_ms
                            );
                            return Ok(self.record(
                                prev_idx,
                                "rollback_mem_bound",
                                reason,
                                p95,
                                snapshot,
                                sw_ms,
                            ));
                        }
                    }
                }
            }

            // Track hysteresis streaks.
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

            // 3. Step up on confirmed SLA breach or severe breach.
            if (self.breach_streak >= self.cfg.confirm_steps || severe_breach)
                && prev_idx + 1 < self.pool.len()
            {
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
                if verdict.passed {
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
                    let reason = format!(
                        "Urgent p95 {p95:.3} ms > SLA {:.3} ms; switched to {}",
                        self.sla_ms,
                        self.pool.labels()[next_idx]
                    );
                    return Ok(self.record(prev_idx, "step_up", reason, p95, snapshot, sw_ms));
                }
            }

            // 4. Step down when latency has ample slack to reclaim SMs for background work.
            if self.slack_streak >= self.cfg.confirm_steps && prev_idx > 0 {
                let mut next_idx = prev_idx - 1;
                if next_idx == 1 && self.blocked_small_slice_steps > 0 {
                    next_idx = 0;
                }
                self.breach_streak = 0;
                self.slack_streak = 0;
                self.cooldown_left = self.cfg.cooldown_steps;
                let sw_ms = self.switch_to(next_idx);
                let reason = format!(
                    "Urgent p95 {p95:.3} ms < {:.0}% of SLA; reclaimed SMs -> {}",
                    self.cfg.down_margin * 100.0,
                    self.pool.labels()[next_idx]
                );
                return Ok(self.record(prev_idx, "step_down", reason, p95, snapshot, sw_ms));
            }

            let reason = format!(
                "Holding {} (p95={p95:.3} ms vs SLA={:.3} ms)",
                self.pool.labels()[prev_idx],
                self.sla_ms
            );
            Ok(self.record(prev_idx, "hold", reason, p95, snapshot, 0.0))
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
}

#[cfg(feature = "cuda")]
pub use cuda_ctrl::*;

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use super::*;
    use crate::silicon::{device_count, SiliconController};

    #[test]
    fn pool_close_clears_pairs_and_rejects_post_close_stream_borrows() {
        if device_count().unwrap_or(0) <= 0 {
            return;
        }
        let ctrl = SiliconController::new(0).expect("SiliconController");
        let mut pool = GreenContextPool::new(&ctrl, &[8, 16]).expect("GreenContextPool");
        assert!(!pool.is_closed());
        assert!(pool.urgent_stream_ref(0).is_ok());
        assert!(pool.background_stream_ref(0).is_ok());

        pool.close().expect("pool close");
        assert!(pool.is_closed());
        assert!(pool.is_empty());
        assert!(pool.pairs().is_empty());
        assert!(pool.labels().is_empty());
        assert!(pool.urgent_stream_ref(0).is_err());
        assert!(pool.background_stream_ref(0).is_err());
        assert!(AdaptiveSiliconController::new(&pool, 2.0, AdaptiveConfig::default()).is_err());
    }
}
