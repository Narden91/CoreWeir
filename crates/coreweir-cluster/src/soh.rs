//! GPU State-of-Health (`SoH`) fault simulator, L2 logistic risk model, and calibration metrics.
//!
//! Fixes audit findings R3-ML-01 and R3-ML-02:
//! - Clamps `thermal_cycles_k >= 0.0` and `ecc_rate_log >= 0.0` to enforce physically valid
//!   non-negative telemetry domains, and validates finite non-negative features at inference.
//! - Uses deterministic `ChaCha8Rng` with pure-`rand` Box-Muller (Normal), Marsaglia-Tsang
//!   Gamma-ratio (Beta), and Knuth/Atkinson (Poisson) samplers.
//! - Fits `StandardScaler` (`ddof = 0`, zero-variance guard) + L2-regularized `LogisticRegression`
//!   (`C = 1.0`, unpenalized intercept) via exact Newton-IRLS to `< 1e-12` gradient norm.
//! - Evaluates both the 75/25 `GroupShuffleSplit` and 5-fold `GroupKFold` (reporting mean ± SD
//!   AUROC, Brier score, log-loss, and 10-bin ECE) with explicit GPU group-disjointness checks.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Deref;

use rand::rngs::ChaCha8Rng;
use rand::{RngExt, SeedableRng};
use serde::Serialize;

use coreweir::error::{CoreWeirError, Result};

/// Default deterministic seed for fleet simulation and train/test splitting.
pub const SEED: u64 = 20261204;

/// Minimum State-of-Health score (`100 * (1 - p7)`) required by the safety twin.
pub const SOH_MIN: f64 = 85.0;

/// Number of nodes in the reference 128-GPU fleet.
pub const N_NODES: usize = 16;

/// Number of GPUs per node in the reference 128-GPU fleet.
pub const GPUS_PER_NODE: usize = 8;

/// Canonical feature ordering for the 5-dimensional SoH telemetry vector.
pub const FEATURE_NAMES: [&str; 5] = [
    "thermal_cycles_k",
    "temp_headroom_c",
    "ecc_rate_log",
    "throttle_events_7d",
    "age_months",
];

/// Five-feature GPU health telemetry vector.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct GpuFeatures {
    /// Cumulative thermal cycles (thousands, `>= 0.0`).
    pub thermal_cycles_k: f64,
    /// Thermal headroom below NVML slowdown temperature in °C (`>= 0.0`).
    pub temp_headroom_c: f64,
    /// `ln(1 + corrected ECC errors / day)` (`>= 0.0`).
    pub ecc_rate_log: f64,
    /// Thermal/power throttle event count over the past 7 days (`>= 0.0`).
    pub throttle_events_7d: f64,
    /// Active deployment age in months (`>= 0.0`).
    pub age_months: f64,
}

impl GpuFeatures {
    /// Returns the 5 features in canonical [`FEATURE_NAMES`] order.
    #[inline]
    #[must_use]
    pub fn as_array(&self) -> [f64; 5] {
        [
            self.thermal_cycles_k,
            self.temp_headroom_c,
            self.ecc_rate_log,
            self.throttle_events_7d,
            self.age_months,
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

/// A single simulated or observed GPU record in a [`Fleet`].
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct GpuRecord {
    /// Zero-based GPU index in the fleet.
    pub gpu_id: usize,
    /// Node index (`0..N_NODES`).
    pub node: usize,
    /// Slot index within the node (`0..GPUS_PER_NODE`).
    pub slot: usize,
    /// Human-readable identifier (e.g. `"A-n00-g0"`).
    pub name: String,
    /// Non-negative telemetry features.
    pub features: GpuFeatures,
    /// Latent ground-truth 7-day fault probability from hidden wear.
    pub true_fault_p7: f64,
    /// Model-predicted 7-day fault probability.
    pub p7: f64,
    /// State-of-Health percentage `100.0 * (1.0 - p7)`.
    pub soh: f64,
    /// Thermal straggler slowdown factor `>= 1.0`.
    pub slowdown: f64,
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

#[inline]
fn sample_unit_open01(rng: &mut ChaCha8Rng) -> f64 {
    loop {
        let u: f64 = rng.random();
        if u > 0.0 && u < 1.0 {
            return u;
        }
    }
}

/// Box-Muller transform for standard normal N(mean, std^2).
#[inline]
fn sample_normal(rng: &mut ChaCha8Rng, mean: f64, std: f64) -> f64 {
    let u1 = sample_unit_open01(rng);
    let u2: f64 = rng.random();
    let z = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
    mean + std * z
}

/// Marsaglia-Tsang (2000) sampler for Gamma(shape, scale = 1.0).
fn sample_gamma(rng: &mut ChaCha8Rng, shape: f64) -> f64 {
    if shape < 1.0 {
        let g = sample_gamma(rng, shape + 1.0);
        return g * sample_unit_open01(rng).powf(1.0 / shape);
    }
    let d = shape - 1.0 / 3.0;
    let c = 1.0 / (9.0 * d).sqrt();
    loop {
        let z = sample_normal(rng, 0.0, 1.0);
        let v_root = 1.0 + c * z;
        if v_root <= 0.0 {
            continue;
        }
        let v = v_root * v_root * v_root;
        let u = sample_unit_open01(rng);
        let z2 = z * z;
        if u < 1.0 - 0.0331 * z2 * z2 || u.ln() < 0.5 * z2 + d * (1.0 - v + v.ln()) {
            return d * v;
        }
    }
}

/// Beta(alpha, beta) via ratio of two independent Gamma variates.
#[inline]
fn sample_beta(rng: &mut ChaCha8Rng, alpha: f64, beta: f64) -> f64 {
    let x = sample_gamma(rng, alpha);
    let y = sample_gamma(rng, beta);
    x / (x + y)
}

/// Knuth (lambda < 30) / Atkinson PA (lambda >= 30) Poisson sampler.
fn sample_poisson(rng: &mut ChaCha8Rng, lambda: f64) -> u64 {
    if lambda <= 0.0 {
        return 0;
    }
    if lambda < 30.0 {
        let l = (-lambda).exp();
        let mut k = 0_u64;
        let mut p = 1.0_f64;
        loop {
            k += 1;
            p *= sample_unit_open01(rng);
            if p <= l {
                return k - 1;
            }
        }
    } else {
        // Atkinson (1979) PA algorithm for large lambda.
        let c = 0.767 - 3.36 / lambda;
        let beta = std::f64::consts::PI / (3.0 * lambda).sqrt();
        let alpha = beta * lambda;
        let k = c.ln() - lambda - beta.ln();
        let log_lambda = lambda.ln();
        loop {
            let u = sample_unit_open01(rng);
            let x = (alpha - ((1.0 - u) / u).ln()) / beta;
            if x < -0.5 {
                continue;
            }
            let n = (x + 0.5).floor();
            let v = sample_unit_open01(rng);
            let y = alpha - beta * x;
            let lhs = y + (v / (1.0 + y.exp()).powi(2)).ln();
            let rhs = k + n * log_lambda - lgamma_int(n as u64 + 1);
            if lhs <= rhs {
                return n as u64;
            }
        }
    }
}

#[inline]
fn lgamma_int(n: u64) -> f64 {
    // Stirling + exact prefix for Atkinson acceptance check.
    if n <= 1 {
        return 0.0;
    }
    if n <= 20 {
        let mut s = 0.0;
        for i in 2..n {
            s += (i as f64).ln();
        }
        return s;
    }
    let z = n as f64;
    (z - 0.5) * z.ln() - z + 0.5 * (2.0 * std::f64::consts::PI).ln() + 1.0 / (12.0 * z)
}

fn draw_wear(rng: &mut ChaCha8Rng, n: usize, degraded_share: f64) -> Vec<f64> {
    let mut wear = Vec::with_capacity(n);
    for _ in 0..n {
        let u: f64 = rng.random();
        if u < degraded_share {
            wear.push(sample_beta(rng, 6.0, 3.0));
        } else {
            wear.push(sample_beta(rng, 2.0, 7.0));
        }
    }
    wear
}

fn simulate_gpu_row(rng: &mut ChaCha8Rng, wear: f64) -> (GpuFeatures, f64) {
    // R3-ML-02: enforce physically non-negative telemetry domain on thermal cycles and ECC log rate.
    let thermal_cycles_k = (2.0 + 18.0 * wear + sample_normal(rng, 0.0, 1.5)).max(0.0);
    let temp_headroom_c = (24.0 - 22.0 * wear + sample_normal(rng, 0.0, 2.0)).max(0.0);
    let ecc_rate_log = (0.5 + 4.0 * wear + sample_normal(rng, 0.0, 0.6)).max(0.0);
    let throttle_events_7d = sample_poisson(rng, 1.0 + 14.0 * wear) as f64;
    let age_months = (6.0 + 36.0 * wear + sample_normal(rng, 0.0, 6.0)).max(1.0);
    let true_fault_p7 = sigmoid(-5.5 + 7.0 * wear);
    (
        GpuFeatures {
            thermal_cycles_k,
            temp_headroom_c,
            ecc_rate_log,
            throttle_events_7d,
            age_months,
        },
        true_fault_p7,
    )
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
        let mut theta = [0.0_f64; 6]; // [w0, w1, w2, w3, w4, intercept]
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
                // Stable log(1 + exp(z)) - y * z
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

            // Accept full Newton step immediately if it strictly reduces gradient norm
            // (avoids f64 ULP cancellation in Armijo loss difference near convergence),
            // otherwise backtrack via Armijo rule.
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
        // 1-based average rank over tied block [i..j).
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

/// Summary statistics across 5-fold group-disjoint cross-validation.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct GroupCvSummary {
    /// Number of folds (`5`).
    pub n_folds: usize,
    /// Mean out-of-fold AUROC.
    pub auroc_mean: f64,
    /// Sample/population SD of out-of-fold AUROC.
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

/// Fitted 7-day GPU fault risk model plus single-split and 5-fold group-CV diagnostics.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RiskModel {
    /// Standardization transform fitted on the training GPUs.
    pub scaler: StandardScaler,
    /// Fitted L2 logistic regression model (`C = 1.0`).
    pub classifier: LogisticRegression,
    /// Held-out 25% GPU test AUROC.
    pub auroc: f64,
    /// Held-out 25% GPU test Brier score.
    pub brier: f64,
    /// Held-out 25% GPU test binary log-loss.
    pub log_loss: f64,
    /// Held-out 25% GPU test 10-bin Expected Calibration Error.
    pub ece: f64,
    /// Positive fault label rate in the held-out test set.
    pub base_rate: f64,
    /// Number of unique GPUs in the training split.
    pub n_train_gpus: usize,
    /// Number of unique GPUs in the test split.
    pub n_test_gpus: usize,
    /// 5-fold `GroupKFold` evaluation across all GPUs.
    pub cv: GroupCvSummary,
    /// Standardized feature coefficients keyed by [`FEATURE_NAMES`].
    pub coefficients: BTreeMap<String, f64>,
}

impl RiskModel {
    /// Predicts 7-day fault probability after validating finite non-negative features.
    pub fn predict_proba(&self, features: &GpuFeatures) -> Result<f64> {
        features.validate()?;
        let scaled = self.scaler.transform(&features.as_array());
        Ok(self.classifier.predict_proba(&scaled))
    }
}

struct SimHistory {
    features: Vec<[f64; 5]>,
    gpu_ids: Vec<usize>,
    labels: Vec<u8>,
}

fn simulate_fleet_history(seed: u64, n_gpus: usize, weeks: usize) -> SimHistory {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let wear0 = draw_wear(&mut rng, n_gpus, 0.15);
    let total_rows = n_gpus * weeks;
    let mut features = Vec::with_capacity(total_rows);
    let mut gpu_ids = Vec::with_capacity(total_rows);
    let mut labels = Vec::with_capacity(total_rows);

    for week in 0..weeks {
        let drift = 0.01 * (week as f64);
        for (gpu_id, &w0) in wear0.iter().enumerate() {
            let wear = (w0 + drift).clamp(0.0, 1.0);
            let (feat, p7_true) = simulate_gpu_row(&mut rng, wear);
            let u: f64 = rng.random();
            features.push(feat.as_array());
            gpu_ids.push(gpu_id);
            labels.push(u8::from(u < p7_true));
        }
    }

    SimHistory {
        features,
        gpu_ids,
        labels,
    }
}

fn fit_and_eval_split(
    hist: &SimHistory,
    train_gpus: &BTreeSet<usize>,
    test_gpus: &BTreeSet<usize>,
) -> Result<(StandardScaler, LogisticRegression, f64, f64, f64, f64, f64)> {
    assert!(
        train_gpus.is_disjoint(test_gpus),
        "GPU leaked across train/test split"
    );

    let mut x_train = Vec::new();
    let mut y_train = Vec::new();
    let mut x_test = Vec::new();
    let mut y_test = Vec::new();

    for ((&feat, &gid), &label) in hist
        .features
        .iter()
        .zip(hist.gpu_ids.iter())
        .zip(hist.labels.iter())
    {
        if train_gpus.contains(&gid) {
            x_train.push(feat);
            y_train.push(label);
        } else if test_gpus.contains(&gid) {
            x_test.push(feat);
            y_test.push(label);
        }
    }

    let scaler = StandardScaler::fit(&x_train)?;
    let x_train_scaled: Vec<[f64; 5]> = x_train.iter().map(|r| scaler.transform(r)).collect();
    let clf = LogisticRegression::fit(&x_train_scaled, &y_train, 1.0)?;

    let mut probs = Vec::with_capacity(x_test.len());
    for row in &x_test {
        let scaled = scaler.transform(row);
        probs.push(clf.predict_proba(&scaled));
    }

    let auc = auroc(&y_test, &probs)?;
    let brier = brier_score(&y_test, &probs)?;
    let ll = log_loss(&y_test, &probs)?;
    let ece = expected_calibration_error(&y_test, &probs, 10)?;
    let pos_count = y_test.iter().filter(|&&y| y == 1).count();
    let base_rate = (pos_count as f64) / (y_test.len() as f64);

    Ok((scaler, clf, auc, brier, ll, ece, base_rate))
}

/// Deterministic Fisher-Yates shuffle using `ChaCha8Rng`.
fn shuffle_slice<T>(slice: &mut [T], rng: &mut ChaCha8Rng) {
    let n = slice.len();
    for i in (1..n).rev() {
        let j = rng.random_range(0..=i);
        slice.swap(i, j);
    }
}

/// Trains a 7-day GPU fault risk classifier on seeded fleet history with
/// 75/25 `GroupShuffleSplit` and 5-fold `GroupKFold` evaluation.
pub fn fit_risk_model(seed: u64, n_gpus: usize, weeks: usize) -> Result<RiskModel> {
    if n_gpus < 5 || weeks == 0 {
        return Err(CoreWeirError::Model(format!(
            "need n_gpus >= 5 and weeks >= 1, got n_gpus={n_gpus}, weeks={weeks}"
        )));
    }
    let hist = simulate_fleet_history(seed, n_gpus, weeks);

    // 75/25 GroupShuffleSplit over unique GPUs.
    let mut gpus: Vec<usize> = (0..n_gpus).collect();
    let mut split_rng = ChaCha8Rng::seed_from_u64(seed);
    shuffle_slice(&mut gpus, &mut split_rng);

    let n_test = ((n_gpus as f64) * 0.25).round() as usize;
    let n_test = n_test.clamp(1, n_gpus - 1);
    let test_gpus: BTreeSet<usize> = gpus[..n_test].iter().copied().collect();
    let train_gpus: BTreeSet<usize> = gpus[n_test..].iter().copied().collect();

    let (scaler, classifier, auc, brier, ll, ece, base_rate) =
        fit_and_eval_split(&hist, &train_gpus, &test_gpus)?;

    // 5-fold GroupKFold over unique GPUs (round-robin on shuffled GPU order for balanced strata).
    const K_FOLDS: usize = 5;
    let mut fold_aucs = Vec::with_capacity(K_FOLDS);
    let mut fold_briers = Vec::with_capacity(K_FOLDS);
    let mut fold_lls = Vec::with_capacity(K_FOLDS);
    let mut fold_eces = Vec::with_capacity(K_FOLDS);

    for fold in 0..K_FOLDS {
        let mut fold_test = BTreeSet::new();
        let mut fold_train = BTreeSet::new();
        for (pos, &gid) in gpus.iter().enumerate() {
            if pos % K_FOLDS == fold {
                fold_test.insert(gid);
            } else {
                fold_train.insert(gid);
            }
        }
        let (_, _, f_auc, f_brier, f_ll, f_ece, _) =
            fit_and_eval_split(&hist, &fold_train, &fold_test)?;
        fold_aucs.push(f_auc);
        fold_briers.push(f_brier);
        fold_lls.push(f_ll);
        fold_eces.push(f_ece);
    }

    let (auroc_mean, auroc_std) = mean_std(&fold_aucs);
    let (brier_mean, brier_std) = mean_std(&fold_briers);
    let (log_loss_mean, log_loss_std) = mean_std(&fold_lls);
    let (ece_mean, ece_std) = mean_std(&fold_eces);

    let mut coefficients = BTreeMap::new();
    for (&name, &w) in FEATURE_NAMES.iter().zip(classifier.weights.iter()) {
        coefficients.insert(name.to_string(), w);
    }

    Ok(RiskModel {
        scaler,
        classifier,
        auroc: auc,
        brier,
        log_loss: ll,
        ece,
        base_rate,
        n_train_gpus: train_gpus.len(),
        n_test_gpus: test_gpus.len(),
        cv: GroupCvSummary {
            n_folds: K_FOLDS,
            auroc_mean,
            auroc_std,
            brier_mean,
            brier_std,
            log_loss_mean,
            log_loss_std,
            ece_mean,
            ece_std,
        },
        coefficients,
    })
}

/// Trains the reference `RiskModel` with `SEED = 20261204`, `500` GPUs, `12` weeks.
pub fn fit_default_risk_model() -> Result<RiskModel> {
    fit_risk_model(SEED, 500, 12)
}

/// Generates the 128-GPU reference fleet (`16` nodes x `8` GPUs) scored by `risk`.
pub fn build_fleet(risk: &RiskModel, seed: u64, degraded_share: f64) -> Result<Fleet> {
    if !degraded_share.is_finite() || !(0.0..=1.0).contains(&degraded_share) {
        return Err(CoreWeirError::Model(format!(
            "degraded_share must be in [0, 1], got {degraded_share}"
        )));
    }
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let n = N_NODES * GPUS_PER_NODE;
    let wear = draw_wear(&mut rng, n, degraded_share);

    let mut gpus = Vec::with_capacity(n);
    for (gpu_id, &w) in wear.iter().enumerate() {
        let node = gpu_id / GPUS_PER_NODE;
        let slot = gpu_id % GPUS_PER_NODE;
        let pod = if node < 8 { 'A' } else { 'B' };
        let name = format!("{pod}-n{node:02}-g{slot}");
        let (features, true_fault_p7) = simulate_gpu_row(&mut rng, w);
        let p7 = risk.predict_proba(&features)?;
        let soh = 100.0 * (1.0 - p7);
        let slowdown = throttle_slowdown(features.temp_headroom_c);
        gpus.push(GpuRecord {
            gpu_id,
            node,
            slot,
            name,
            features,
            true_fault_p7,
            p7,
            soh,
            slowdown,
        });
    }
    Ok(Fleet { gpus })
}

/// Generates the reference 128-GPU fleet with `seed = SEED + 1` and `degraded_share = 0.12`.
pub fn build_default_fleet(risk: &RiskModel) -> Result<Fleet> {
    build_fleet(risk, SEED + 1, 0.12)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_risk_model_and_fleet_metrics() {
        let risk = fit_default_risk_model().expect("fit_default_risk_model");
        assert_eq!(risk.n_train_gpus, 375);
        assert_eq!(risk.n_test_gpus, 125);
        assert!(risk.classifier.grad_norm < 1e-12);
        assert!(risk.auroc >= 0.80, "auroc={}", risk.auroc);
        assert!(risk.brier <= 0.10, "brier={}", risk.brier);
        assert!(risk.ece <= 0.05, "ece={}", risk.ece);
        assert!(risk.cv.auroc_mean >= 0.80, "cv_auroc={}", risk.cv.auroc_mean);
        assert!(risk.coefficients["thermal_cycles_k"] > 0.0);
        assert!(risk.coefficients["temp_headroom_c"] < 0.0);

        let fleet = build_default_fleet(&risk).expect("build_default_fleet");
        assert_eq!(fleet.len(), 128);
        for gpu in fleet.iter() {
            assert!(gpu.features.thermal_cycles_k >= 0.0);
            assert!(gpu.features.ecc_rate_log >= 0.0);
            assert!(gpu.features.temp_headroom_c >= 0.0);
            assert!(gpu.features.age_months >= 1.0);
        }

        let bad = GpuFeatures {
            thermal_cycles_k: -0.1,
            temp_headroom_c: 10.0,
            ecc_rate_log: 0.5,
            throttle_events_7d: 1.0,
            age_months: 12.0,
        };
        assert!(risk.predict_proba(&bad).is_err());
    }
}
