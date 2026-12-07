//! Feature standardization and Newton-IRLS L2 logistic regression.

use serde::Serialize;

use coreweir::error::{CoreWeirError, Result};

use super::FEATURE_NAMES;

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
fn linear_logit(theta: &[f64; 6], row: &[f64; 5]) -> f64 {
    theta[0] * row[0]
        + theta[1] * row[1]
        + theta[2] * row[2]
        + theta[3] * row[3]
        + theta[4] * row[4]
        + theta[5]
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
                let z = linear_logit(th, row);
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

        let grad_norm_at = |th: &[f64; 6]| -> f64 {
            let mut g = [0.0_f64; 6];
            for (row, &label) in x_scaled.iter().zip(y.iter()) {
                let r = sigmoid(linear_logit(th, row)) - f64::from(label);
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

        for iter in 0..100 {
            iterations = iter + 1;
            grad.fill(0.0);
            for row in &mut hess {
                row.fill(0.0);
            }

            for (row, &label) in x_scaled.iter().zip(y.iter()) {
                let p = sigmoid(linear_logit(&theta, row));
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
