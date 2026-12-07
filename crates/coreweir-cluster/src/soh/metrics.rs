//! Binary classification discrimination and calibration metrics for SoH models.

use serde::Serialize;

use coreweir::error::{CoreWeirError, Result};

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

pub(crate) fn mean_std(vals: &[f64]) -> (f64, f64) {
    let n = vals.len() as f64;
    let mean = vals.iter().sum::<f64>() / n;
    let var = vals.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n;
    (mean, var.sqrt())
}
