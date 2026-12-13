//! Paired A/B hardware savings and honest Power Tailor session accounting.

use serde::{Deserialize, Serialize};

use coreweir::nvml::GpuSnapshot;

use crate::misuse::PowerTailorMode;

/// Hardware-measured paired A/B optimization savings comparing unpartitioned baseline vs.
/// SM-partitioned execution on the live GPU (never fabricated; negative values report regression).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AbSavingsMetrics {
    pub baseline_profile: String,
    pub optimized_profile: String,
    pub baseline_urgent_p50_ms: f64,
    pub baseline_urgent_p99_ms: f64,
    pub optimized_urgent_p50_ms: f64,
    pub optimized_urgent_p99_ms: f64,
    /// `(baseline_p99 - optimized_p99) / baseline_p99 * 100.0`; negative means regression.
    pub p99_latency_saved_pct: f64,
    /// `baseline_p99 / optimized_p99` (`None` when optimized latency is non-positive).
    pub p99_speedup_x: Option<f64>,
    /// Urgent latency SLA target (ms) calibrated from solo GPU execution and shared by both arms.
    pub sla_ms: f64,
    pub baseline_sla_pct: f64,
    pub optimized_sla_pct: f64,
    pub baseline_bg_ops_per_s: f64,
    pub optimized_bg_ops_per_s: f64,
    /// `optimized_bg_ops_per_s / baseline_bg_ops_per_s * 100.0`.
    pub bg_throughput_retained_pct: Option<f64>,
    pub baseline_power_w: Option<f64>,
    pub optimized_power_w: Option<f64>,
    pub baseline_energy_j: Option<f64>,
    pub optimized_energy_j: Option<f64>,
    /// SLA-compliant urgent completions per Joule ($\eta_{\mathrm{CW}}$) on unpartitioned baseline.
    pub baseline_eta_cw: Option<f64>,
    /// SLA-compliant urgent completions per Joule ($\eta_{\mathrm{CW}}$) on optimized SM slice.
    pub optimized_eta_cw: Option<f64>,
    /// Relative $\eta_{\mathrm{CW}}$ improvement `(opt - base) / base * 100.0` (when `base > 0`).
    pub eta_cw_gain_pct: Option<f64>,
    /// Energy per SLA-compliant op saved `(1 - base_eta / opt_eta) * 100.0` (when `opt > 0`).
    pub energy_per_op_saved_pct: Option<f64>,
    pub urgent_sms_isolated: u32,
    pub background_sms_isolated: u32,
    pub total_sms: u32,
    pub smid_disjoint_verified: bool,
    /// Measured GPU VRAM reclaimed (bytes) when the lazy CUDA context releases after the check.
    pub cuda_vram_reclaimed_bytes: Option<u64>,
}

/// Pure input pair for [`AbSavingsMetrics::from_paired_arms`].
#[derive(Debug, Clone)]
pub struct PairedArmInput {
    pub profile_label: String,
    pub urgent_p50_ms: f64,
    pub urgent_p99_ms: f64,
    pub urgent_ops: u64,
    pub sla_compliant_ops: u64,
    pub bg_ops_per_s: f64,
    pub power_w: Option<f64>,
    pub energy_j: Option<f64>,
}

impl AbSavingsMetrics {
    /// Computes honest paired A/B savings from baseline (unpartitioned) and optimized arms.
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn from_paired_arms(
        baseline: &PairedArmInput,
        optimized: &PairedArmInput,
        sla_ms: f64,
        urgent_sms_isolated: u32,
        background_sms_isolated: u32,
        total_sms: u32,
        smid_disjoint_verified: bool,
        cuda_vram_reclaimed_bytes: Option<u64>,
    ) -> Self {
        let p99_latency_saved_pct =
            if baseline.urgent_p99_ms.is_finite() && baseline.urgent_p99_ms > 1e-9 {
                ((baseline.urgent_p99_ms - optimized.urgent_p99_ms) / baseline.urgent_p99_ms)
                    * 100.0
            } else {
                0.0
            };
        let p99_speedup_x = (baseline.urgent_p99_ms.is_finite()
            && optimized.urgent_p99_ms.is_finite()
            && baseline.urgent_p99_ms > 0.0
            && optimized.urgent_p99_ms > 1e-9)
            .then_some(baseline.urgent_p99_ms / optimized.urgent_p99_ms);

        let baseline_sla_pct = if baseline.urgent_ops > 0 {
            (baseline.sla_compliant_ops as f64 / baseline.urgent_ops as f64) * 100.0
        } else {
            0.0
        };
        let optimized_sla_pct = if optimized.urgent_ops > 0 {
            (optimized.sla_compliant_ops as f64 / optimized.urgent_ops as f64) * 100.0
        } else {
            0.0
        };

        let bg_throughput_retained_pct =
            (baseline.bg_ops_per_s.is_finite() && baseline.bg_ops_per_s > 1e-9)
                .then_some((optimized.bg_ops_per_s / baseline.bg_ops_per_s) * 100.0);

        let baseline_eta_cw = baseline
            .energy_j
            .filter(|e| e.is_finite() && *e > 1e-6)
            .map(|e| (baseline.sla_compliant_ops as f64) / e);
        let optimized_eta_cw = optimized
            .energy_j
            .filter(|e| e.is_finite() && *e > 1e-6)
            .map(|e| (optimized.sla_compliant_ops as f64) / e);

        let (eta_cw_gain_pct, energy_per_op_saved_pct) =
            match (baseline_eta_cw, optimized_eta_cw) {
                (Some(b), Some(o)) if b > 1e-9 && o > 1e-9 => (
                    Some(((o - b) / b) * 100.0),
                    Some((1.0 - (b / o)) * 100.0),
                ),
                (Some(b), Some(o)) if b <= 1e-9 && o > 1e-9 => (None, Some(100.0)),
                _ => (None, None),
            };

        Self {
            baseline_profile: baseline.profile_label.clone(),
            optimized_profile: optimized.profile_label.clone(),
            baseline_urgent_p50_ms: baseline.urgent_p50_ms,
            baseline_urgent_p99_ms: baseline.urgent_p99_ms,
            optimized_urgent_p50_ms: optimized.urgent_p50_ms,
            optimized_urgent_p99_ms: optimized.urgent_p99_ms,
            p99_latency_saved_pct,
            p99_speedup_x,
            sla_ms,
            baseline_sla_pct,
            optimized_sla_pct,
            baseline_bg_ops_per_s: baseline.bg_ops_per_s,
            optimized_bg_ops_per_s: optimized.bg_ops_per_s,
            bg_throughput_retained_pct,
            baseline_power_w: baseline.power_w,
            optimized_power_w: optimized.power_w,
            baseline_energy_j: baseline.energy_j,
            optimized_energy_j: optimized.energy_j,
            baseline_eta_cw,
            optimized_eta_cw,
            eta_cw_gain_pct,
            energy_per_op_saved_pct,
            urgent_sms_isolated,
            background_sms_isolated,
            total_sms,
            smid_disjoint_verified,
            cuda_vram_reclaimed_bytes,
        }
    }
}

/// Live session and paired A/B optimization savings tracked without fabricated baselines.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SavingsSummary {
    /// Hardware baseline power management limit recorded at startup (Watts).
    pub baseline_power_limit_w: Option<f64>,
    /// Active power-cap reduction `baseline_limit - applied_cap` in Watts (only under `AutoCap`).
    pub active_power_cap_delta_w: Option<f64>,
    /// Active power-cap reduction percentage vs. baseline limit (only under `AutoCap`).
    pub active_power_cap_delta_pct: Option<f64>,
    /// Read-only advisory cap delta `baseline_limit - recommended_cap` in Watts (`Advisory`).
    pub advisory_power_cap_delta_w: Option<f64>,
    /// Cumulative energy headroom saved while `AutoCap` actively caps a loaded GPU (Wh).
    pub cumulative_power_cap_saved_wh: f64,
    /// Seconds spent actively capping a loaded GPU under `AutoCap`.
    pub active_cap_seconds: f64,
    /// This desktop app's own live GPU VRAM allocation reported by NVML (`Some(0)` while idle).
    pub app_gpu_vram_bytes: Option<u64>,
    /// Measured GPU VRAM reclaimed (bytes) when lazy CUDA context released after probing/benchmarking.
    pub lazy_cuda_vram_reclaimed_bytes: Option<u64>,
    /// Number of partitioned SM profiles swept in the latest paired auto-tune run.
    #[serde(default)]
    pub profiles_swept: usize,
    /// Relative discrepancy (%) between NVML hardware energy counter and sampled power integral in the latest sweep.
    #[serde(default)]
    pub energy_discrepancy_pct: Option<f64>,
    /// Memory-bound Triad control `p99` latency (ms) measured during the latest continuity check.
    #[serde(default)]
    pub triad_control_p99_ms: Option<f64>,
    /// Latest paired A/B SM optimization savings from a live hardware check.
    pub last_ab: Option<AbSavingsMetrics>,
}

impl SavingsSummary {
    /// Updates live Power Tailor savings metrics honestly without claiming idle Watt savings.
    ///
    /// Cumulative `Wh` only integrates when `AutoCap` is active, `applied_cap_w < baseline_limit_w`,
    /// and the GPU is actively loaded near its applied cap (`power_w >= applied_cap_w * 0.92` or
    /// `sw_power_cap` throttle active).
    pub fn update_power_tailor(
        &mut self,
        mode: PowerTailorMode,
        baseline_limit_w: Option<f64>,
        applied_cap_w: Option<f64>,
        recommended_cap_w: Option<f64>,
        gpu_snap: Option<&GpuSnapshot>,
        dt_s: f64,
    ) {
        self.baseline_power_limit_w = baseline_limit_w;
        self.active_power_cap_delta_w = None;
        self.active_power_cap_delta_pct = None;
        self.advisory_power_cap_delta_w = None;

        let Some(base_w) = baseline_limit_w.filter(|w| w.is_finite() && *w > 0.0) else {
            return;
        };

        match mode {
            PowerTailorMode::AutoCap => {
                if let Some(app_w) = applied_cap_w.filter(|w| w.is_finite() && *w > 0.0) {
                    let delta_w = (base_w - app_w).max(0.0);
                    self.active_power_cap_delta_w = Some(delta_w);
                    self.active_power_cap_delta_pct = Some((delta_w / base_w) * 100.0);
                    if delta_w > 0.1 && dt_s.is_finite() && dt_s > 0.0 {
                        let cap_engaged = gpu_snap.is_some_and(|g| {
                            let near_cap = g
                                .power_w
                                .is_some_and(|p| p.is_finite() && p >= app_w * 0.92);
                            let sw_cap_bit = g
                                .throttle_labels
                                .iter()
                                .any(|l| l.eq_ignore_ascii_case("sw_power_cap"));
                            near_cap || sw_cap_bit
                        });
                        if cap_engaged {
                            self.active_cap_seconds += dt_s;
                            self.cumulative_power_cap_saved_wh += (delta_w * dt_s) / 3600.0;
                        }
                    }
                }
            }
            PowerTailorMode::Advisory => {
                if let Some(rec_w) = recommended_cap_w.filter(|w| w.is_finite() && *w > 0.0) {
                    self.advisory_power_cap_delta_w = Some((base_w - rec_w).max(0.0));
                }
            }
            PowerTailorMode::Off => {}
        }
    }
}
