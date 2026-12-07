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

pub mod features;
pub mod logreg;
pub mod metrics;

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

use serde::Serialize;

use coreweir::error::{CoreWeirError, Result};

pub use features::{throttle_slowdown, Fleet, GpuFeatures, GpuRecord, LabeledGpuRecord};
pub use logreg::{LogisticRegression, StandardScaler};
pub use metrics::{auroc, brier_score, expected_calibration_error, log_loss, GroupCvSummary};

use metrics::mean_std;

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

        if pos_gpus.len() < 2 || neg_gpus.len() < 2 {
            return Err(CoreWeirError::Model(format!(
                "fit_from_records requires at least 2 positive and 2 negative GPU groups for stratified 75/25 holdout evaluation (got {} positive, {} negative)",
                pos_gpus.len(),
                neg_gpus.len()
            )));
        }

        let mut test_gpus = BTreeSet::new();
        let mut train_gpus = BTreeSet::new();
        for group in [&pos_gpus, &neg_gpus] {
            let n_test = ((group.len() as f64) * 0.25).round().max(1.0) as usize;
            let n_test = n_test.min(group.len() - 1);
            for (pos, &gid) in group.iter().enumerate() {
                if pos < n_test {
                    test_gpus.insert(gid);
                } else {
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
    use coreweir::backend::{DeviceCapabilities, GpuVendor, PartitionCapability};
    use coreweir::nvml::GpuSnapshot;
    use coreweir::os_telemetry::OsHostSnapshot;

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

        let mut missing_temp = cool_geforce.clone();
        missing_temp.temp_c = None;
        assert!(matches!(
            GpuRecord::from_measured_telemetry(0, &caps, &missing_temp, &os, 0.15, 0.25),
            Err(CoreWeirError::TelemetryUnavailable(_))
        ));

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

    #[test]
    fn fit_from_records_rejects_single_positive_group_with_clear_error() {
        let mut records = Vec::new();
        for gpu_id in 0..5 {
            let faulty = gpu_id == 0;
            records.push(LabeledGpuRecord {
                gpu_id,
                features: GpuFeatures {
                    thermal_margin_norm: if faulty { 0.1 } else { 0.8 },
                    util_load: 0.5,
                    ecc_or_replay_log: if faulty { 2.0 } else { 0.0 },
                    throttle_events: if faulty { 2.0 } else { 0.0 },
                    clock_health_ratio: 1.0,
                },
                fault_within_7d: u8::from(faulty),
            });
        }
        let err = RiskModel::fit_from_records(&records).expect_err("single positive group must fail");
        assert!(matches!(err, CoreWeirError::Model(_)));
        assert!(err.to_string().contains("at least 2 positive"));
    }
}
