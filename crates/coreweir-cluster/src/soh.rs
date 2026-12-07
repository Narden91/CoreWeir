//! GPU State-of-Health (`SoH`) modeling from measured NVML/OS telemetry, L2 logistic
//! risk regression, and calibration metrics.
//!
//! - Uses real measured hardware & OS telemetry via [`GpuRecord::from_measured_telemetry`]
//!   (core thermal/power sensors required; optional datacenter counters like ECC, PCIe replays,
//!   violation durations, and max SM clock default neutrally on GeForce GPUs).
//! - Fits `StandardScaler` (`ddof = 0`, zero-variance guard) + L2-regularized `LogisticRegression`
//!   (`C = 1.0`, unpenalized intercept) via exact Newton-IRLS to `< 1e-12` gradient norm.
//! - Evaluates deterministic group-disjoint 75/25 holdout splits and 5-fold `GroupKFold`
//!   cross-validation on real labeled records ([`RiskModel::fit_from_records`] /
//!   [`RiskModel::fit_from_jsonl`]), or supplies an explicit prior ([`RiskModel::calibrated_prior`])
//!   with `auroc_holdout = None` and `ece_holdout = None` when no labeled history is loaded.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::ops::Deref;
use std::path::Path;

use serde::{Deserialize, Serialize};

use coreweir::backend::DeviceCapabilities;
use coreweir::error::{CoreWeirError, Result};
use coreweir::nvml::GpuSnapshot;
use coreweir::os_telemetry::OsHostSnapshot;

/// Minimum State-of-Health score (`100 * (1 - p7)`) required by the safety twin.
pub const SOH_MIN: f64 = 85.0;

/// Canonical feature ordering for the 5-dimensional measured SoH telemetry vector.
pub const FEATURE_NAMES: [&str; 5] = [
    "thermal_margin_norm",
    "util_load",
    "ecc_or_replay_log",
    "throttle_events",
    "clock_health_ratio",
];

/// Five-feature measured GPU health telemetry vector.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GpuFeatures {
    /// Normalized thermal margin below slowdown threshold (`headroom_c / 30.0`, `>= 0.0`).
    pub thermal_margin_norm: f64,
    /// Composite utilization & SLA load pressure (`>= 0.0`).
    pub util_load: f64,
    /// `ln(1 + pcie_replays + ecc_corrected + 10 * ecc_uncorrected)` (`>= 0.0`).
    pub ecc_or_replay_log: f64,
    /// Active throttle flag + violation duration severity (`>= 0.0`).
    pub throttle_events: f64,
    /// Ratio of observed SM clock to max SM clock under load (`1.0` when idle/absent, `>= 0.0`).
    pub clock_health_ratio: f64,
}

impl GpuFeatures {
    /// Returns the 5 features in canonical [`FEATURE_NAMES`] order.
    #[inline]
    #[must_use]
    pub fn as_array(&self) -> [f64; 5] {
        [
            self.thermal_margin_norm,
            self.util_load,
            self.ecc_or_replay_log,
            self.throttle_events,
            self.clock_health_ratio,
        ]
    }

    /// Validates that every telemetry feature is finite and non-negative.
    pub fn validate(&self) -> Result<()> {
        for (name, val) in FEATURE_NAMES.iter().zip(self.as_array()) {
            if !val.is_finite() || val < 0.0 {
                return Err(CoreWeirError::Model(format!(
                    "telemetry feature '{name}' must be finite and >= 0.0, got {val}"
                )));
            }
        }
        Ok(())
    }
}

/// Labeled historical GPU observation for fitting [`RiskModel::fit_from_records`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LabeledGpuRecord {
    /// Unique physical GPU identifier for group-disjoint train/test splitting.
    pub gpu_id: usize,
    /// Measured 5-element telemetry vector.
    pub features: GpuFeatures,
    /// Observed binary fault outcome (`1` = fault within 7 days, `0` = healthy).
    pub fault_within_7d: u8,
}

/// Measured or caller-provided GPU record in a [`Fleet`].
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct GpuRecord {
    /// Zero-based GPU index in the fleet.
    pub gpu_id: usize,
    /// Physical hardware ordinal within the local telemetry provider.
    pub device_index: u32,
    /// Normalized PCI bus ID (`""` if unknown).
    pub pci_bus_id: String,
    /// Node index.
    pub node: usize,
    /// Slot index within the node.
    pub slot: usize,
    /// Human-readable GPU identifier.
    pub name: String,
    /// Provenance label (`"nvml_os_measured"` or `"caller_provided"`).
    pub soh_source: &'static str,
    /// Non-negative telemetry features.
    pub features: GpuFeatures,
    /// Model-predicted 7-day fault probability.
    pub p7: f64,
    /// State-of-Health percentage `100.0 * (1.0 - p7)`.
    pub soh: f64,
    /// Thermal straggler slowdown factor `>= 1.0`.
    pub slowdown: f64,
}

impl GpuRecord {
    /// Constructs a [`GpuRecord`] from live NVML/sysfs [`GpuSnapshot`], [`DeviceCapabilities`],
    /// and host [`OsHostSnapshot`] using [`RiskModel::calibrated_prior`].
    ///
    /// Requires `snap.temp_c` and at least one of `snap.temp_slowdown_c` or `snap.power_w`.
    /// Optional datacenter counters (`ecc_*`, `pcie_replay_count`, `power_violation_ns`,
    /// `thermal_violation_ns`, `max_sm_clock_mhz`) default neutrally when `None`.
    pub fn from_measured_telemetry(
        gpu_id: usize,
        caps: &DeviceCapabilities,
        snap: &GpuSnapshot,
        os: &OsHostSnapshot,
        p95_ms: f64,
        target_sla_ms: f64,
    ) -> Result<Self> {
        let prior = RiskModel::calibrated_prior();
        Self::from_measured_telemetry_with_model(
            gpu_id,
            caps,
            snap,
            os,
            p95_ms,
            target_sla_ms,
            &prior,
        )
    }

    /// Constructs a [`GpuRecord`] from live telemetry using an explicit [`RiskModel`].
    pub fn from_measured_telemetry_with_model(
        gpu_id: usize,
        caps: &DeviceCapabilities,
        snap: &GpuSnapshot,
        os: &OsHostSnapshot,
        p95_ms: f64,
        target_sla_ms: f64,
        model: &RiskModel,
    ) -> Result<Self> {
        let temp_c = snap.temp_c.ok_or_else(|| {
            CoreWeirError::TelemetryUnavailable(format!(
                "GPU {} ({}) missing required core temperature sensor (temp_c)",
                caps.device_index, caps.name
            ))
        })?;
        if snap.temp_slowdown_c.is_none() && snap.power_w.is_none() {
            return Err(CoreWeirError::TelemetryUnavailable(format!(
                "GPU {} ({}) missing both temp_slowdown_c and power_w core sensors",
                caps.device_index, caps.name
            )));
        }
        if !p95_ms.is_finite() || p95_ms < 0.0 {
            return Err(CoreWeirError::Model(format!(
                "p95_ms must be finite and >= 0, got {p95_ms}"
            )));
        }
        if !target_sla_ms.is_finite() || target_sla_ms <= 0.0 {
            return Err(CoreWeirError::Model(format!(
                "target_sla_ms must be finite and > 0, got {target_sla_ms}"
            )));
        }
        if !os.cpu_util_pct.is_finite() || os.cpu_util_pct < 0.0 {
            return Err(CoreWeirError::Model(format!(
                "os.cpu_util_pct must be finite and >= 0, got {}",
                os.cpu_util_pct
            )));
        }

        let headroom_opt = snap.thermal_headroom_c();
        let thermal_margin_norm = match headroom_opt {
            Some(h) => (h.max(0.0) / 30.0).clamp(0.0, 2.0),
            None => match snap.temp_shutdown_c {
                Some(shut) => {
                    let est_slow = shut.saturating_sub(10);
                    let margin = (f64::from(est_slow) - f64::from(temp_c)).max(0.0);
                    (margin / 30.0).clamp(0.0, 2.0)
                }
                None => 0.5,
            },
        };

        let gpu_util = f64::from(snap.gpu_util_pct.unwrap_or(0)) / 100.0;
        let power_ratio = match (snap.power_w, snap.power_limit_w) {
            (Some(p), Some(lim)) if p.is_finite() && lim.is_finite() && lim > 0.0 => {
                (p / lim).clamp(0.0, 1.5)
            }
            _ => 0.0,
        };
        let sla_excess = ((p95_ms / target_sla_ms) - 1.0).clamp(0.0, 2.0);
        let host_cpu = (os.cpu_util_pct / 100.0).clamp(0.0, 1.0);
        let util_load =
            (0.45 * gpu_util + 0.35 * power_ratio + 0.15 * sla_excess + 0.05 * host_cpu).max(0.0);

        let ecc_total = snap
            .ecc_corrected_total
            .unwrap_or(0)
            .saturating_add(snap.ecc_uncorrected_total.unwrap_or(0).saturating_mul(10));
        let replays = snap.pcie_replay_count.unwrap_or(0);
        let ecc_or_replay_log = (replays.saturating_add(ecc_total) as f64).ln_1p();

        let active_th = f64::from(u8::from(snap.is_thermal_throttled())) * 2.0
            + f64::from(u8::from(snap.is_power_throttled())) * 0.3;
        let p_viol_ms = (snap.power_violation_ns.unwrap_or(0) as f64) / 1_000_000.0;
        let t_viol_ms = (snap.thermal_violation_ns.unwrap_or(0) as f64) / 1_000_000.0;
        let viol_term =
            (0.15 * p_viol_ms.ln_1p()).clamp(0.0, 1.5) + (0.50 * t_viol_ms.ln_1p()).clamp(0.0, 4.0);
        let throttle_events = (active_th + viol_term).max(0.0);

        let clock_health_ratio = match (snap.sm_clock_mhz, snap.max_sm_clock_mhz) {
            (Some(cur), Some(max)) if max > 0 && snap.gpu_util_pct.unwrap_or(0) >= 30 => {
                (f64::from(cur) / f64::from(max)).clamp(0.0, 1.2)
            }
            _ => 1.0,
        };

        let features = GpuFeatures {
            thermal_margin_norm,
            util_load,
            ecc_or_replay_log,
            throttle_events,
            clock_health_ratio,
        };
        let p7 = model.predict_proba(&features)?;
        let soh = 100.0 * (1.0 - p7);
        let slowdown = match headroom_opt {
            Some(h) => throttle_slowdown(h),
            None if snap.is_thermal_throttled() => 1.25,
            None => 1.0,
        };

        Ok(Self {
            gpu_id,
            device_index: caps.device_index,
            pci_bus_id: caps.pci_bus_id.clone().unwrap_or_default(),
            node: 0,
            slot: gpu_id % 8,
            name: caps.name.clone(),
            soh_source: "nvml_os_measured",
            features,
            p7,
            soh,
            slowdown,
        })
    }
}

/// Collection of GPU records representing a training/inference cluster.
#[derive(Debug, Clone, Default, Serialize)]
pub struct Fleet {
    /// Ordered GPU records.
    pub gpus: Vec<GpuRecord>,
}

impl Deref for Fleet {
    type Target = [GpuRecord];

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.gpus
    }
}

/// Computes the linear clock-throttle slowdown factor from thermal headroom (°C).
///
/// Up to `25%` slower (`1.25`) at `0 °C` headroom, `1.0` at `>= 6 °C` headroom.
#[inline]
#[must_use]
pub fn throttle_slowdown(headroom_c: f64) -> f64 {
    1.0 + 0.25 * ((6.0 - headroom_c) / 6.0).clamp(0.0, 1.0)
}

#[inline]
fn sigmoid(z: f64) -> f64 {
    if z >= 0.0 {
        let e = (-z).exp();
        1.0 / (1.0 + e)
    } else {
        let e = z.exp();
        e / (1.0 + e)
    }
}

/// Population standard scaler (`ddof = 0`) with zero-variance clamping (`std == 0.0 -> 1.0`).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct StandardScaler {
    /// Per-feature training mean.
    pub mean: [f64; 5],
    /// Per-feature population standard deviation (`1.0` when constant).
    pub std: [f64; 5],
}

impl StandardScaler {
    /// Fits the scaler on a non-empty slice of 5-element feature vectors.
    pub fn fit(x: &[[f64; 5]]) -> Result<Self> {
        if x.is_empty() {
            return Err(CoreWeirError::Model(
                "cannot fit StandardScaler on empty dataset".to_string(),
            ));
        }
        let n = x.len() as f64;
        let mut mean = [0.0_f64; 5];
        for row in x {
            for (j, &v) in row.iter().enumerate() {
                if !v.is_finite() || v < 0.0 {
                    return Err(CoreWeirError::Model(format!(
                        "training feature '{name}' must be finite and >= 0.0, got {v}",
                        name = FEATURE_NAMES[j]
                    )));
                }
                mean[j] += v;
            }
        }
        for m in &mut mean {
            *m /= n;
        }

        let mut var = [0.0_f64; 5];
        for row in x {
            for (j, &v) in row.iter().enumerate() {
                let d = v - mean[j];
                var[j] += d * d;
            }
        }
        let mut std = [0.0_f64; 5];
        for j in 0..5 {
            let s = (var[j] / n).sqrt();
            if !mean[j].is_finite() || !s.is_finite() {
                return Err(CoreWeirError::Model(format!(
                    "non-finite summary statistic while fitting StandardScaler on '{}'",
                    FEATURE_NAMES[j]
                )));
            }
            std[j] = if s == 0.0 { 1.0 } else { s };
        }
        Ok(Self { mean, std })
    }

    /// Standardizes a single 5-element feature vector.
    #[inline]
    #[must_use]
    pub fn transform(&self, row: &[f64; 5]) -> [f64; 5] {
        [
            (row[0] - self.mean[0]) / self.std[0],
            (row[1] - self.mean[1]) / self.std[1],
            (row[2] - self.mean[2]) / self.std[2],
            (row[3] - self.mean[3]) / self.std[3],
            (row[4] - self.mean[4]) / self.std[4],
        ]
    }
}

/// L2-regularized binary logistic regression trained via exact Newton-IRLS (`C = 1.0`).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct LogisticRegression {
    /// Inverse regularization strength (`lambda = 1.0 / c`).
    pub c: f64,
    /// Standardized feature weights `[w_0..w_4]`.
    pub weights: [f64; 5],
    /// Unpenalized intercept `b`.
    pub intercept: f64,
    /// Final L2 gradient norm at convergence.
    pub grad_norm: f64,
    /// Newton-IRLS iterations executed.
    pub iterations: usize,
}

impl LogisticRegression {
    /// Fits L2 logistic regression minimizing
    /// `sum(-y_i ln p_i - (1 - y_i) ln(1 - p_i)) + (1 / (2 C)) ||w||_2^2`
    /// using damped Newton-IRLS to `< 1e-12` gradient norm.
    pub fn fit(x_scaled: &[[f64; 5]], y: &[u8], c: f64) -> Result<Self> {
        if x_scaled.is_empty() || x_scaled.len() != y.len() {
            return Err(CoreWeirError::Model(
                "mismatched or empty design matrix and target vector".to_string(),
            ));
        }
        if !c.is_finite() || c <= 0.0 {
            return Err(CoreWeirError::Model(format!(
                "regularization parameter C must be finite and > 0, got {c}"
            )));
        }
        let mut has_pos = false;
        let mut has_neg = false;
        for (i, (row, &label)) in x_scaled.iter().zip(y.iter()).enumerate() {
            for (j, &v) in row.iter().enumerate() {
                if !v.is_finite() {
                    return Err(CoreWeirError::Model(format!(
                        "feature row {i} col {j} must be finite, got {v}"
                    )));
                }
            }
            match label {
                0 => has_neg = true,
                1 => has_pos = true,
                other => {
                    return Err(CoreWeirError::Model(format!(
                        "training target at index {i} must be 0 or 1, got {other}"
                    )));
                }
            }
        }
        if !has_pos || !has_neg {
            return Err(CoreWeirError::Model(
                "training targets must contain both positive and negative classes".to_string(),
            ));
        }

        let reg = 1.0 / c;
        let mut theta = [0.0_f64; 6];
        let mut grad = [0.0_f64; 6];
        let mut hess = [[0.0_f64; 6]; 6];
        let mut grad_norm = f64::INFINITY;
        let mut iterations = 0;

        let loss_fn = |th: &[f64; 6]| -> f64 {
            let mut loss = 0.0_f64;
            for (row, &label) in x_scaled.iter().zip(y.iter()) {
                let z = th[0] * row[0]
                    + th[1] * row[1]
                    + th[2] * row[2]
                    + th[3] * row[3]
                    + th[4] * row[4]
                    + th[5];
                let log1p_exp = if z > 0.0 {
                    z + (-z).exp().ln_1p()
                } else {
                    z.exp().ln_1p()
                };
                loss += log1p_exp - f64::from(label) * z;
            }
            let w_sq: f64 = th[..5].iter().map(|w| w * w).sum();
            loss + 0.5 * reg * w_sq
        };

        for iter in 0..100 {
            iterations = iter + 1;
            grad.fill(0.0);
            for row in &mut hess {
                row.fill(0.0);
            }

            for (row, &label) in x_scaled.iter().zip(y.iter()) {
                let z = theta[0] * row[0]
                    + theta[1] * row[1]
                    + theta[2] * row[2]
                    + theta[3] * row[3]
                    + theta[4] * row[4]
                    + theta[5];
                let p = sigmoid(z);
                let r = p - f64::from(label);
                let w = (p * (1.0 - p)).max(1e-16);
                let aug = [row[0], row[1], row[2], row[3], row[4], 1.0];

                for j in 0..6 {
                    grad[j] += aug[j] * r;
                    let w_aj = w * aug[j];
                    for k in j..6 {
                        hess[j][k] += w_aj * aug[k];
                    }
                }
            }

            for j in 0..5 {
                grad[j] += reg * theta[j];
                hess[j][j] += reg;
            }
            for j in 0..6 {
                for k in 0..j {
                    hess[j][k] = hess[k][j];
                }
            }

            grad_norm = grad.iter().map(|g| g * g).sum::<f64>().sqrt();
            if !grad_norm.is_finite() {
                return Err(CoreWeirError::Model(format!(
                    "non-finite gradient norm in Newton-IRLS at iteration {iterations}"
                )));
            }
            if grad_norm < 1e-12 {
                break;
            }

            let mut rhs = [0.0_f64; 6];
            for j in 0..6 {
                rhs[j] = -grad[j];
            }
            let step = solve_6x6(&mut hess, &mut rhs)?;
            let dir_deriv: f64 = grad.iter().zip(step.iter()).map(|(g, d)| g * d).sum();
            let cur_loss = loss_fn(&theta);

            let grad_norm_at = |th: &[f64; 6]| -> f64 {
                let mut g = [0.0_f64; 6];
                for (row, &label) in x_scaled.iter().zip(y.iter()) {
                    let z = th[0] * row[0]
                        + th[1] * row[1]
                        + th[2] * row[2]
                        + th[3] * row[3]
                        + th[4] * row[4]
                        + th[5];
                    let r = sigmoid(z) - f64::from(label);
                    g[0] += row[0] * r;
                    g[1] += row[1] * r;
                    g[2] += row[2] * r;
                    g[3] += row[3] * r;
                    g[4] += row[4] * r;
                    g[5] += r;
                }
                for j in 0..5 {
                    g[j] += reg * th[j];
                }
                g.iter().map(|v| v * v).sum::<f64>().sqrt()
            };

            let mut alpha = 1.0_f64;
            loop {
                let mut cand = [0.0_f64; 6];
                for j in 0..6 {
                    cand[j] = theta[j] + alpha * step[j];
                }
                if (alpha == 1.0 && grad_norm_at(&cand) < grad_norm)
                    || loss_fn(&cand) <= cur_loss + 1e-4 * alpha * dir_deriv
                    || alpha < 1e-12
                {
                    theta = cand;
                    break;
                }
                alpha *= 0.5;
            }
        }

        if !grad_norm.is_finite() || grad_norm >= 1e-12 || theta.iter().any(|v| !v.is_finite()) {
            return Err(CoreWeirError::Model(format!(
                "Newton-IRLS failed to converge within 100 steps (grad_norm={grad_norm:.3e})"
            )));
        }

        Ok(Self {
            c,
            weights: [theta[0], theta[1], theta[2], theta[3], theta[4]],
            intercept: theta[5],
            grad_norm,
            iterations,
        })
    }

    /// Predicts positive class probability `P(y = 1 | x_scaled)`.
    #[inline]
    #[must_use]
    pub fn predict_proba(&self, x_scaled: &[f64; 5]) -> f64 {
        let z = self.weights[0] * x_scaled[0]
            + self.weights[1] * x_scaled[1]
            + self.weights[2] * x_scaled[2]
            + self.weights[3] * x_scaled[3]
            + self.weights[4] * x_scaled[4]
            + self.intercept;
        sigmoid(z)
    }
}

fn solve_6x6(a: &mut [[f64; 6]; 6], b: &mut [f64; 6]) -> Result<[f64; 6]> {
    for col in 0..6 {
        let mut pivot_row = col;
        let mut pivot_val = a[col][col].abs();
        for (row, a_row) in a.iter().enumerate().skip(col + 1) {
            let v = a_row[col].abs();
            if v > pivot_val {
                pivot_val = v;
                pivot_row = row;
            }
        }
        if !pivot_val.is_finite() || pivot_val < 1e-15 {
            return Err(CoreWeirError::Model(
                "singular or non-finite Hessian encountered in Newton-IRLS".to_string(),
            ));
        }
        if pivot_row != col {
            a.swap(col, pivot_row);
            b.swap(col, pivot_row);
        }
        let diag = a[col][col];
        for row in (col + 1)..6 {
            let factor = a[row][col] / diag;
            if factor == 0.0 {
                continue;
            }
            a[row][col] = 0.0;
            for k in (col + 1)..6 {
                a[row][k] -= factor * a[col][k];
            }
            b[row] -= factor * b[col];
        }
    }

    let mut x = [0.0_f64; 6];
    for i in (0..6).rev() {
        let mut s = b[i];
        for k in (i + 1)..6 {
            s -= a[i][k] * x[k];
        }
        let val = s / a[i][i];
        if !val.is_finite() {
            return Err(CoreWeirError::Model(
                "non-finite Newton step in solve_6x6".to_string(),
            ));
        }
        x[i] = val;
    }
    Ok(x)
}

/// Computes exact Area Under the ROC Curve with tie-averaged Wilcoxon/Mann-Whitney ranks.
pub fn auroc(y_true: &[u8], y_prob: &[f64]) -> Result<f64> {
    if y_true.is_empty() || y_true.len() != y_prob.len() {
        return Err(CoreWeirError::Model(
            "auroc requires non-empty slices of equal length".to_string(),
        ));
    }
    let mut pairs: Vec<(f64, u8)> = Vec::with_capacity(y_true.len());
    let mut n_pos = 0_usize;
    let mut n_neg = 0_usize;
    for (&y, &p) in y_true.iter().zip(y_prob.iter()) {
        if !p.is_finite() {
            return Err(CoreWeirError::Model("non-finite probability in auroc".into()));
        }
        if y == 1 {
            n_pos += 1;
        } else if y == 0 {
            n_neg += 1;
        } else {
            return Err(CoreWeirError::Model(format!(
                "binary label must be 0 or 1 in auroc, got {y}"
            )));
        }
        pairs.push((p, y));
    }
    if n_pos == 0 || n_neg == 0 {
        return Err(CoreWeirError::Model(
            "auroc undefined when only one class is present".to_string(),
        ));
    }

    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut rank_sum_pos = 0.0_f64;
    let mut i = 0_usize;
    while i < pairs.len() {
        let mut j = i + 1;
        while j < pairs.len() && (pairs[j].0 - pairs[i].0).abs() <= 1e-15 {
            j += 1;
        }
        let avg_rank = 0.5 * ((i + 1 + j) as f64);
        let pos_in_tie = pairs[i..j].iter().filter(|&&(_, y)| y == 1).count();
        rank_sum_pos += (pos_in_tie as f64) * avg_rank;
        i = j;
    }

    let n_pos_f = n_pos as f64;
    let n_neg_f = n_neg as f64;
    Ok((rank_sum_pos - 0.5 * n_pos_f * (n_pos_f + 1.0)) / (n_pos_f * n_neg_f))
}

/// Computes Brier score `mean((p - y)^2)`.
pub fn brier_score(y_true: &[u8], y_prob: &[f64]) -> Result<f64> {
    if y_true.is_empty() || y_true.len() != y_prob.len() {
        return Err(CoreWeirError::Model(
            "brier_score requires non-empty slices of equal length".to_string(),
        ));
    }
    let mut sum = 0.0_f64;
    for (&y, &p) in y_true.iter().zip(y_prob.iter()) {
        if !p.is_finite() {
            return Err(CoreWeirError::Model(
                "non-finite probability in brier_score".into(),
            ));
        }
        if y > 1 {
            return Err(CoreWeirError::Model(format!(
                "binary label must be 0 or 1 in brier_score, got {y}"
            )));
        }
        let d = p - f64::from(y);
        sum += d * d;
    }
    Ok(sum / (y_true.len() as f64))
}

/// Computes binary cross-entropy / log-loss with probability clamping `[1e-15, 1 - 1e-15]`.
pub fn log_loss(y_true: &[u8], y_prob: &[f64]) -> Result<f64> {
    if y_true.is_empty() || y_true.len() != y_prob.len() {
        return Err(CoreWeirError::Model(
            "log_loss requires non-empty slices of equal length".to_string(),
        ));
    }
    let mut sum = 0.0_f64;
    for (&y, &p) in y_true.iter().zip(y_prob.iter()) {
        if !p.is_finite() {
            return Err(CoreWeirError::Model(
                "non-finite probability in log_loss".into(),
            ));
        }
        let pc = p.clamp(1e-15, 1.0 - 1e-15);
        match y {
            1 => sum -= pc.ln(),
            0 => sum -= (1.0 - pc).ln(),
            other => {
                return Err(CoreWeirError::Model(format!(
                    "binary label must be 0 or 1 in log_loss, got {other}"
                )));
            }
        }
    }
    Ok(sum / (y_true.len() as f64))
}

/// Computes Expected Calibration Error (ECE) over `n_bins` uniform bins on `[0, 1]`.
pub fn expected_calibration_error(y_true: &[u8], y_prob: &[f64], n_bins: usize) -> Result<f64> {
    if y_true.is_empty() || y_true.len() != y_prob.len() || n_bins == 0 {
        return Err(CoreWeirError::Model(
            "expected_calibration_error requires non-empty inputs and n_bins > 0".to_string(),
        ));
    }
    let mut counts = vec![0_usize; n_bins];
    let mut sum_prob = vec![0.0_f64; n_bins];
    let mut sum_pos = vec![0.0_f64; n_bins];

    for (&y, &p) in y_true.iter().zip(y_prob.iter()) {
        if !p.is_finite() {
            return Err(CoreWeirError::Model(
                "non-finite probability in expected_calibration_error".into(),
            ));
        }
        if y > 1 {
            return Err(CoreWeirError::Model(format!(
                "binary label must be 0 or 1 in expected_calibration_error, got {y}"
            )));
        }
        let pc = p.clamp(0.0, 1.0);
        let idx = ((pc * (n_bins as f64)).floor() as usize).min(n_bins - 1);
        counts[idx] += 1;
        sum_prob[idx] += pc;
        sum_pos[idx] += f64::from(y);
    }

    let n = y_true.len() as f64;
    let mut ece = 0.0_f64;
    for b in 0..n_bins {
        if counts[b] > 0 {
            let cnt = counts[b] as f64;
            let acc = sum_pos[b] / cnt;
            let conf = sum_prob[b] / cnt;
            ece += (cnt / n) * (acc - conf).abs();
        }
    }
    Ok(ece)
}

/// Summary statistics across group-disjoint cross-validation folds.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct GroupCvSummary {
    /// Number of folds.
    pub n_folds: usize,
    /// Mean out-of-fold AUROC.
    pub auroc_mean: f64,
    /// Population SD of out-of-fold AUROC.
    pub auroc_std: f64,
    /// Mean out-of-fold Brier score.
    pub brier_mean: f64,
    /// SD of out-of-fold Brier score.
    pub brier_std: f64,
    /// Mean out-of-fold log-loss.
    pub log_loss_mean: f64,
    /// SD of out-of-fold log-loss.
    pub log_loss_std: f64,
    /// Mean out-of-fold 10-bin ECE.
    pub ece_mean: f64,
    /// SD of out-of-fold 10-bin ECE.
    pub ece_std: f64,
}

fn mean_std(vals: &[f64]) -> (f64, f64) {
    let n = vals.len() as f64;
    let mean = vals.iter().sum::<f64>() / n;
    let var = vals.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n;
    (mean, var.sqrt())
}

/// GPU 7-day fault risk model (`calibrated_prior` or fitted on labeled telemetry records).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RiskModel {
    /// Standardization transform applied before logistic inference.
    pub scaler: StandardScaler,
    /// L2 logistic regression parameters.
    pub classifier: LogisticRegression,
    /// Model provenance (`"calibrated_prior"` or `"fitted_labeled_records"`).
    pub source: &'static str,
    /// Held-out GPU test AUROC (`None` for [`RiskModel::calibrated_prior`]).
    pub auroc_holdout: Option<f64>,
    /// Held-out GPU test Brier score (`None` for [`RiskModel::calibrated_prior`]).
    pub brier_holdout: Option<f64>,
    /// Held-out GPU test log-loss (`None` for [`RiskModel::calibrated_prior`]).
    pub log_loss_holdout: Option<f64>,
    /// Held-out GPU test 10-bin ECE (`None` for [`RiskModel::calibrated_prior`]).
    pub ece_holdout: Option<f64>,
    /// Positive fault label rate in the held-out test set (`None` for [`RiskModel::calibrated_prior`]).
    pub base_rate: Option<f64>,
    /// Number of unique GPUs in the training split (`0` for prior).
    pub n_train_gpus: usize,
    /// Number of unique GPUs in the test split (`0` for prior).
    pub n_test_gpus: usize,
    /// Group-disjoint CV evaluation (`None` for prior or when folds lack both classes).
    pub cv: Option<GroupCvSummary>,
    /// Standardized feature coefficients keyed by [`FEATURE_NAMES`].
    pub coefficients: BTreeMap<String, f64>,
}

impl RiskModel {
    /// Explicit documented logistic risk prior used when no labeled fault history is provided.
    ///
    /// Returns `auroc_holdout = None` and `ece_holdout = None` so callers never mistake prior
    /// coefficients for empirical holdout validation.
    #[must_use]
    pub fn calibrated_prior() -> Self {
        let scaler = StandardScaler {
            mean: [0.60, 0.40, 0.0, 0.30, 1.0],
            std: [0.25, 0.30, 1.0, 1.0, 0.25],
        };
        let weights = [-1.20, 0.30, 1.60, 0.90, -0.80];
        let classifier = LogisticRegression {
            c: 1.0,
            weights,
            intercept: -4.50,
            grad_norm: 0.0,
            iterations: 0,
        };
        let mut coefficients = BTreeMap::new();
        for (&name, &w) in FEATURE_NAMES.iter().zip(weights.iter()) {
            coefficients.insert(name.to_string(), w);
        }
        Self {
            scaler,
            classifier,
            source: "calibrated_prior",
            auroc_holdout: None,
            brier_holdout: None,
            log_loss_holdout: None,
            ece_holdout: None,
            base_rate: None,
            n_train_gpus: 0,
            n_test_gpus: 0,
            cv: None,
            coefficients,
        }
    }

    /// Fits an L2 logistic risk model on real labeled GPU records using deterministic
    /// GPU-group-disjoint 75/25 holdout evaluation and optional 5-fold `GroupKFold` CV.
    pub fn fit_from_records(records: &[LabeledGpuRecord]) -> Result<Self> {
        if records.is_empty() {
            return Err(CoreWeirError::Model(
                "cannot fit RiskModel on empty LabeledGpuRecord slice".to_string(),
            ));
        }

        let mut unique_gpus: Vec<usize> = records
            .iter()
            .map(|r| r.gpu_id)
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        unique_gpus.sort_unstable();
        if unique_gpus.len() < 4 {
            return Err(CoreWeirError::Model(format!(
                "fit_from_records requires at least 4 distinct GPU IDs for group-disjoint split, got {}",
                unique_gpus.len()
            )));
        }

        for (i, rec) in records.iter().enumerate() {
            rec.features.validate()?;
            if rec.fault_within_7d > 1 {
                return Err(CoreWeirError::Model(format!(
                    "record {i} fault_within_7d must be 0 or 1, got {}",
                    rec.fault_within_7d
                )));
            }
        }

        // Deterministic stratified group-disjoint 75/25 split: partition GPUs that ever had
        // a positive label and always-healthy GPUs separately so both splits contain both classes.
        let mut pos_gpus = Vec::new();
        let mut neg_gpus = Vec::new();
        for &gid in &unique_gpus {
            let has_pos = records
                .iter()
                .any(|r| r.gpu_id == gid && r.fault_within_7d == 1);
            if has_pos {
                pos_gpus.push(gid);
            } else {
                neg_gpus.push(gid);
            }
        }

        let mut test_gpus = BTreeSet::new();
        let mut train_gpus = BTreeSet::new();
        for group in [&pos_gpus, &neg_gpus] {
            if group.len() >= 2 {
                let n_test = ((group.len() as f64) * 0.25).round().max(1.0) as usize;
                let n_test = n_test.min(group.len() - 1);
                for (pos, &gid) in group.iter().enumerate() {
                    if pos < n_test {
                        test_gpus.insert(gid);
                    } else {
                        train_gpus.insert(gid);
                    }
                }
            } else {
                for &gid in group {
                    train_gpus.insert(gid);
                }
            }
        }

        let (scaler, classifier, auc, brier, ll, ece, base_rate) =
            fit_and_eval_group_split(records, &train_gpus, &test_gpus)?;

        let k_folds = 5.min(pos_gpus.len()).min(neg_gpus.len());
        let mut fold_aucs = Vec::with_capacity(k_folds);
        let mut fold_briers = Vec::with_capacity(k_folds);
        let mut fold_lls = Vec::with_capacity(k_folds);
        let mut fold_eces = Vec::with_capacity(k_folds);
        let mut cv_valid = k_folds >= 2;
        for fold in 0..k_folds {
            let mut f_test = BTreeSet::new();
            let mut f_train = BTreeSet::new();
            for group in [&pos_gpus, &neg_gpus] {
                for (pos, &gid) in group.iter().enumerate() {
                    if pos % k_folds == fold {
                        f_test.insert(gid);
                    } else {
                        f_train.insert(gid);
                    }
                }
            }
            match fit_and_eval_group_split(records, &f_train, &f_test) {
                Ok((_, _, fa, fb, fl, fe, _)) => {
                    fold_aucs.push(fa);
                    fold_briers.push(fb);
                    fold_lls.push(fl);
                    fold_eces.push(fe);
                }
                Err(_) => {
                    cv_valid = false;
                    break;
                }
            }
        }

        let cv = if cv_valid {
            let (auroc_mean, auroc_std) = mean_std(&fold_aucs);
            let (brier_mean, brier_std) = mean_std(&fold_briers);
            let (log_loss_mean, log_loss_std) = mean_std(&fold_lls);
            let (ece_mean, ece_std) = mean_std(&fold_eces);
            Some(GroupCvSummary {
                n_folds: k_folds,
                auroc_mean,
                auroc_std,
                brier_mean,
                brier_std,
                log_loss_mean,
                log_loss_std,
                ece_mean,
                ece_std,
            })
        } else {
            None
        };

        let mut coefficients = BTreeMap::new();
        for (&name, &w) in FEATURE_NAMES.iter().zip(classifier.weights.iter()) {
            coefficients.insert(name.to_string(), w);
        }

        Ok(Self {
            scaler,
            classifier,
            source: "fitted_labeled_records",
            auroc_holdout: Some(auc),
            brier_holdout: Some(brier),
            log_loss_holdout: Some(ll),
            ece_holdout: Some(ece),
            base_rate: Some(base_rate),
            n_train_gpus: train_gpus.len(),
            n_test_gpus: test_gpus.len(),
            cv,
            coefficients,
        })
    }

    /// Loads labeled JSON-lines (`LabeledGpuRecord` per line) and fits a [`RiskModel`].
    pub fn fit_from_jsonl(path: impl AsRef<Path>) -> Result<Self> {
        let file = File::open(path.as_ref())?;
        let reader = BufReader::new(file);
        let mut records = Vec::new();
        for (line_no, line_res) in reader.lines().enumerate() {
            let line = line_res?;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let rec: LabeledGpuRecord = serde_json::from_str(trimmed).map_err(|e| {
                CoreWeirError::Model(format!(
                    "invalid LabeledGpuRecord JSON on line {}: {e}",
                    line_no + 1
                ))
            })?;
            records.push(rec);
        }
        Self::fit_from_records(&records)
    }

    /// Predicts 7-day fault probability after validating finite non-negative features.
    pub fn predict_proba(&self, features: &GpuFeatures) -> Result<f64> {
        features.validate()?;
        let scaled = self.scaler.transform(&features.as_array());
        Ok(self.classifier.predict_proba(&scaled))
    }
}

fn fit_and_eval_group_split(
    records: &[LabeledGpuRecord],
    train_gpus: &BTreeSet<usize>,
    test_gpus: &BTreeSet<usize>,
) -> Result<(StandardScaler, LogisticRegression, f64, f64, f64, f64, f64)> {
    if !train_gpus.is_disjoint(test_gpus) {
        return Err(CoreWeirError::Model(
            "GPU leaked across train/test group split".to_string(),
        ));
    }

    let mut x_train = Vec::new();
    let mut y_train = Vec::new();
    let mut x_test = Vec::new();
    let mut y_test = Vec::new();

    for rec in records {
        if train_gpus.contains(&rec.gpu_id) {
            x_train.push(rec.features.as_array());
            y_train.push(rec.fault_within_7d);
        } else if test_gpus.contains(&rec.gpu_id) {
            x_test.push(rec.features.as_array());
            y_test.push(rec.fault_within_7d);
        }
    }

    let scaler = StandardScaler::fit(&x_train)?;
    let x_train_scaled: Vec<[f64; 5]> = x_train.iter().map(|r| scaler.transform(r)).collect();
    let clf = LogisticRegression::fit(&x_train_scaled, &y_train, 1.0)?;

    let mut probs = Vec::with_capacity(x_test.len());
    for row in &x_test {
        probs.push(clf.predict_proba(&scaler.transform(row)));
    }

    let auc = auroc(&y_test, &probs)?;
    let brier = brier_score(&y_test, &probs)?;
    let ll = log_loss(&y_test, &probs)?;
    let ece = expected_calibration_error(&y_test, &probs, 10)?;
    let pos_count = y_test.iter().filter(|&&y| y == 1).count();
    let base_rate = (pos_count as f64) / (y_test.len() as f64);

    Ok((scaler, clf, auc, brier, ll, ece, base_rate))
}

#[cfg(test)]
mod tests {
    use super::*;
    use coreweir::backend::{GpuVendor, PartitionCapability};

    fn test_caps() -> DeviceCapabilities {
        DeviceCapabilities {
            device_index: 0,
            name: "NVIDIA GeForce RTX 5080 Laptop GPU".to_string(),
            vendor: GpuVendor::Nvidia,
            compute_capability: Some("12.0".to_string()),
            total_compute_units: 60,
            min_partition_size: 8,
            partition_alignment: 8,
            l2_cache_bytes: 48 * 1024 * 1024,
            total_memory_bytes: 16 * 1024 * 1024 * 1024,
            pci_bus_id: Some("00000000:01:00.0".to_string()),
            partition_capability: PartitionCapability::HardwareGreenContext,
            supports_balanced_wq: true,
            supports_power_cap: true,
            supports_hw_energy: true,
            power_bounds_w: Some((5.0, 130.0)),
            power_default_limit_w: Some(80.0),
        }
    }

    fn test_os() -> OsHostSnapshot {
        OsHostSnapshot {
            timestamp_s: 1.0,
            cpu_util_pct: 12.0,
            logical_cpus: 16,
            ram_total_bytes: 32 * 1024 * 1024 * 1024,
            ram_avail_bytes: 16 * 1024 * 1024 * 1024,
            ram_used_pct: 50.0,
            proc_rss_bytes: 64 * 1024 * 1024,
            proc_cpu_pct: 1.0,
            nics: Vec::new(),
        }
    }

    #[test]
    fn calibrated_prior_and_measured_telemetry_geforce_optional_sensors() {
        let prior = RiskModel::calibrated_prior();
        assert_eq!(prior.source, "calibrated_prior");
        assert!(prior.auroc_holdout.is_none());
        assert!(prior.ece_holdout.is_none());

        let caps = test_caps();
        let os = test_os();

        // GeForce GPU without ECC, PCIe replay, violation counters, or max_sm_clock_mhz.
        let cool_geforce = GpuSnapshot {
            temp_c: Some(58),
            temp_slowdown_c: Some(87),
            power_w: Some(45.0),
            power_limit_w: Some(55.0),
            gpu_util_pct: Some(85),
            sm_clock_mhz: Some(2100),
            ..GpuSnapshot::default()
        };
        let rec = GpuRecord::from_measured_telemetry(0, &caps, &cool_geforce, &os, 0.15, 0.25)
            .expect("optional GeForce sensors should default neutrally");
        assert_eq!(rec.soh_source, "nvml_os_measured");
        assert_eq!(rec.pci_bus_id, "00000000:01:00.0");
        assert_eq!(rec.features.ecc_or_replay_log, 0.0);
        assert_eq!(rec.features.clock_health_ratio, 1.0);
        assert!(rec.soh > SOH_MIN, "expected healthy SoH > 85, got {}", rec.soh);
        assert_eq!(rec.slowdown, 1.0);

        // Missing core temp_c must return Err.
        let mut missing_temp = cool_geforce.clone();
        missing_temp.temp_c = None;
        assert!(matches!(
            GpuRecord::from_measured_telemetry(0, &caps, &missing_temp, &os, 0.15, 0.25),
            Err(CoreWeirError::TelemetryUnavailable(_))
        ));

        // Missing both temp_slowdown_c and power_w must return Err.
        let mut missing_both = cool_geforce;
        missing_both.temp_slowdown_c = None;
        missing_both.power_w = None;
        assert!(matches!(
            GpuRecord::from_measured_telemetry(0, &caps, &missing_both, &os, 0.15, 0.25),
            Err(CoreWeirError::TelemetryUnavailable(_))
        ));
    }

    #[test]
    fn fit_from_records_produces_group_disjoint_holdout_metrics() {
        let mut records = Vec::new();
        for gpu_id in 0..20 {
            let high_risk = gpu_id % 2 == 1;
            for step in 0..4 {
                let s = f64::from(step) * 0.02;
                let features = if high_risk {
                    GpuFeatures {
                        thermal_margin_norm: (0.12 - s).max(0.01),
                        util_load: 0.90 + s,
                        ecc_or_replay_log: 2.2 + s,
                        throttle_events: 2.5 + s,
                        clock_health_ratio: 0.65,
                    }
                } else {
                    GpuFeatures {
                        thermal_margin_norm: 0.85 + s,
                        util_load: 0.35 + s,
                        ecc_or_replay_log: 0.0,
                        throttle_events: 0.0,
                        clock_health_ratio: 1.0,
                    }
                };
                records.push(LabeledGpuRecord {
                    gpu_id,
                    features,
                    fault_within_7d: u8::from(high_risk),
                });
            }
        }

        let model = RiskModel::fit_from_records(&records).expect("fit_from_records");
        assert_eq!(model.source, "fitted_labeled_records");
        assert!(model.classifier.grad_norm < 1e-12);
        assert!(model.auroc_holdout.unwrap() > 0.90);
        assert!(model.ece_holdout.unwrap() < 0.25);
        assert!(model.cv.is_some());
    }
}
