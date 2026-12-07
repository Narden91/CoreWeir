//! Online EWMA workload regime classifier estimating SM scaling elasticity.

use std::fmt;

use serde::{Deserialize, Serialize};

use crate::nvml::GpuSnapshot;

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

    /// Keeps epoch classifier baselines in a consistent unit when the normalization mode changes.
    pub(super) fn sync_epoch_kcycles(
        &mut self,
        urgent_units: u32,
        is_partitioned: bool,
        p95_kcycles: f64,
    ) {
        let u = urgent_units.max(1);
        self.ewma_kcycles = p95_kcycles;
        self.unpart_baseline_kcycles = if !is_partitioned && p95_kcycles > 0.0 {
            Some(p95_kcycles)
        } else {
            None
        };
        self.prev_partitioned_obs = if is_partitioned && p95_kcycles > 1e-9 {
            Some((u, p95_kcycles))
        } else {
            None
        };
        self.prev_any_obs = Some((u, is_partitioned, p95_kcycles));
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
        self.record_elasticity_sample(eps);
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
        self.update_ewma_telemetry(p95_kcycles, snapshot);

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

        self.update_baseline_and_regression(
            is_partitioned,
            p95_kcycles,
            now_high_mem,
            mem_block_steps,
        );
        self.update_sm_elasticity(urgent_units, is_partitioned, p95_kcycles);

        self.regime = self.classify_regime(sample_rate_hz, idle_sample_rate_hz, now_high_mem, mem_thresh);
        self.regime
    }

    fn update_ewma_telemetry(&mut self, p95_kcycles: f64, snapshot: &GpuSnapshot) {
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
    }

    fn update_baseline_and_regression(
        &mut self,
        is_partitioned: bool,
        p95_kcycles: f64,
        now_high_mem: bool,
        mem_block_steps: usize,
    ) {
        let a = self.alpha;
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
    }

    fn update_sm_elasticity(&mut self, urgent_units: u32, is_partitioned: bool, p95_kcycles: f64) {
        let u_cur = urgent_units.max(1);
        if is_partitioned && p95_kcycles > 1e-9 {
            if let Some((u_prev, kc_prev)) = self.prev_partitioned_obs {
                self.try_accumulate_elasticity(u_prev, kc_prev, u_cur, p95_kcycles);
            }
            self.prev_partitioned_obs = Some((u_cur, p95_kcycles));
        } else if let Some((u_prev, prev_part, kc_prev)) = self.prev_any_obs {
            if !prev_part && !is_partitioned {
                self.try_accumulate_elasticity(u_prev, kc_prev, u_cur, p95_kcycles);
            }
        }
        self.prev_any_obs = Some((u_cur, is_partitioned, p95_kcycles));
    }

    fn try_accumulate_elasticity(
        &mut self,
        u_prev: u32,
        kc_prev: f64,
        u_cur: u32,
        kc_cur: f64,
    ) {
        if u_prev == u_cur || kc_prev <= 1e-9 || kc_cur <= 1e-9 {
            return;
        }
        let d_ln_sm = (f64::from(u_cur) / f64::from(u_prev)).ln();
        if d_ln_sm.abs() <= 1e-6 {
            return;
        }
        let d_ln_kc = (kc_cur / kc_prev).ln();
        let eps = (-d_ln_kc / d_ln_sm).clamp(-2.0, 3.0);
        self.record_elasticity_sample(eps);
    }

    fn record_elasticity_sample(&mut self, eps: f64) {
        if self.elasticity_samples == 0 {
            self.ewma_elasticity = eps;
        } else {
            self.ewma_elasticity = (1.0 - self.alpha) * self.ewma_elasticity + self.alpha * eps;
        }
        self.elasticity_samples += 1;
    }

    fn classify_regime(
        &self,
        sample_rate_hz: f64,
        idle_sample_rate_hz: f64,
        now_high_mem: bool,
        mem_thresh: f64,
    ) -> WorkloadRegime {
        let unproven_or_low_elasticity =
            self.elasticity_samples == 0 || self.ewma_elasticity < 0.15;

        if self.ewma_gpu_util_pct.is_some_and(|g| g < 10.0) && sample_rate_hz < idle_sample_rate_hz {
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
        }
    }
}
