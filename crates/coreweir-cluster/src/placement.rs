//! GPU job placement algorithms and waste/reliability evaluation.
//!
//! Fixes audit findings R3-ML-03 and R3-ML-04:
//! - Validates `1 <= k <= fleet.len()` and clamps `p7` to `[0.0, 1.0 - 1e-12]` to prevent
//!   `ln(0)` singularities in continuous-time hazard conversion.
//! - Provides both [`place_min_crash_risk`] (exact `prod(1 - p_i)` optimum) and
//!   [`place_min_waste`] (exact $O(N^2)$ threshold sweep over unique `slowdown_i` minimizing
//!   joint `rollback_share + straggler_share`).
//! - Exposes both `additive_wasted_share` (reference parity) and multiplicative
//!   `effective_time_loss` in [`PlacementPlan`].

use serde::Serialize;

use coreweir::error::{CoreWeirError, Result};
use crate::soh::{GpuRecord, SOH_MIN};

/// Upper clamp bound for `p7` so `-ln(1 - p7)` stays finite.
pub const MAX_P7_CLAMP: f64 = 1.0 - 1e-12;

/// Default job evaluation window in hours.
pub const DEFAULT_HOURS: f64 = 24.0;

/// Default checkpoint interval in minutes.
pub const DEFAULT_CKPT_MIN: f64 = 60.0;

/// Default job restart overhead in minutes.
pub const DEFAULT_RESTART_MIN: f64 = 10.0;

#[inline]
fn validate_and_clamp_p7(p7: f64, idx: usize) -> Result<f64> {
    if !p7.is_finite() {
        return Err(CoreWeirError::Placement(format!(
            "GPU {idx} has non-finite fault probability p7={p7}"
        )));
    }
    Ok(p7.clamp(0.0, MAX_P7_CLAMP))
}

#[inline]
fn validate_k(fleet: &[GpuRecord], k: usize) -> Result<()> {
    if k == 0 || k > fleet.len() {
        return Err(CoreWeirError::Placement(format!(
            "placement size k={k} out of valid range 1..={}",
            fleet.len()
        )));
    }
    Ok(())
}

/// Health-blind baseline placement: fills nodes sequentially in rack order `0..k`.
pub fn place_first_fit(fleet: &[GpuRecord], k: usize) -> Result<Vec<usize>> {
    validate_k(fleet, k)?;
    Ok((0..k).collect())
}

/// Exact minimum-crash-risk placement maximizing `prod(1 - p_i)` across `k` GPUs.
///
/// Ignores thermal straggler slowdowns (`slowdown`); use [`place_min_waste`] when joint
/// crash-rollback and straggler waste minimization is required.
pub fn place_min_crash_risk(fleet: &[GpuRecord], k: usize) -> Result<Vec<usize>> {
    validate_k(fleet, k)?;
    let mut ranked: Vec<(usize, f64)> = Vec::with_capacity(fleet.len());
    for (idx, gpu) in fleet.iter().enumerate() {
        let p7 = validate_and_clamp_p7(gpu.p7, idx)?;
        ranked.push((idx, p7));
    }
    ranked.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));

    let mut selected: Vec<usize> = ranked.into_iter().take(k).map(|(idx, _)| idx).collect();
    selected.sort_unstable();
    Ok(selected)
}

/// Exact $O(N^2)$ joint waste-minimizing placement over unique `slowdown` thresholds.
///
/// For every unique GPU `slowdown` threshold `s_max`, selects the `k` lowest-hazard GPUs
/// satisfying `slowdown <= s_max` and chooses the subset minimizing
/// `rollback_share + straggler_share`. Because `rollback_share` is strictly additive in
/// `-ln(1 - p_i)` and `straggler_share = 1 - 1 / max(slowdown)` depends solely on `s_max`,
/// this sweep is provably globally optimal across all $\binom{N}{k}$ subsets.
pub fn place_min_waste(
    fleet: &[GpuRecord],
    k: usize,
    ckpt_min: f64,
    restart_min: f64,
) -> Result<Vec<usize>> {
    validate_k(fleet, k)?;
    if !ckpt_min.is_finite() || ckpt_min < 0.0 {
        return Err(CoreWeirError::Placement(format!(
            "ckpt_min must be finite and >= 0, got {ckpt_min}"
        )));
    }
    if !restart_min.is_finite() || restart_min < 0.0 {
        return Err(CoreWeirError::Placement(format!(
            "restart_min must be finite and >= 0, got {restart_min}"
        )));
    }

    let n = fleet.len();
    let mut by_hazard: Vec<(usize, f64, f64)> = Vec::with_capacity(n);
    let mut thresholds: Vec<f64> = Vec::with_capacity(n);

    for (idx, gpu) in fleet.iter().enumerate() {
        let p7 = validate_and_clamp_p7(gpu.p7, idx)?;
        if !gpu.slowdown.is_finite() || gpu.slowdown < 1.0 {
            return Err(CoreWeirError::Placement(format!(
                "GPU {idx} slowdown must be finite and >= 1.0, got {}",
                gpu.slowdown
            )));
        }
        let hazard_per_h = -(-p7).ln_1p() / 168.0;
        by_hazard.push((idx, hazard_per_h, gpu.slowdown));
        thresholds.push(gpu.slowdown);
    }

    by_hazard.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
    thresholds.sort_by(f64::total_cmp);
    thresholds.dedup();

    let lost_per_crash_h = (ckpt_min * 0.5 + restart_min) / 60.0;
    let mut candidate: Vec<usize> = Vec::with_capacity(k);
    let mut best_idx: Vec<usize> = Vec::with_capacity(k);
    let mut best_key: Option<(f64, f64, f64)> = None;

    for s_max in thresholds {
        candidate.clear();
        let mut sum_hazard = 0.0_f64;
        let mut actual_s_max = 1.0_f64;

        for &(idx, hazard, slowdown) in &by_hazard {
            if slowdown <= s_max {
                candidate.push(idx);
                sum_hazard += hazard;
                if slowdown > actual_s_max {
                    actual_s_max = slowdown;
                }
                if candidate.len() == k {
                    break;
                }
            }
        }

        if candidate.len() < k {
            continue;
        }

        let rollback_share = lost_per_crash_h * sum_hazard;
        let straggler_share = 1.0 - 1.0 / actual_s_max;
        let uncapped_waste = rollback_share + straggler_share;
        let wasted_share = uncapped_waste.min(1.0);
        let key = (wasted_share, uncapped_waste, sum_hazard);

        let is_better = match best_key {
            None => true,
            Some(prev) => {
                key.0.total_cmp(&prev.0)
                    .then_with(|| key.1.total_cmp(&prev.1))
                    .then_with(|| key.2.total_cmp(&prev.2))
                    .is_lt()
            }
        };

        if is_better {
            best_key = Some(key);
            best_idx.clear();
            best_idx.extend_from_slice(&candidate);
        }
    }

    if best_idx.len() != k {
        return Err(CoreWeirError::Placement(
            "failed to select k GPUs in place_min_waste".to_string(),
        ));
    }
    best_idx.sort_unstable();
    Ok(best_idx)
}

/// Evaluates a selected GPU subset for crash probability, rollback loss, and straggler drag.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct PlacementPlan {
    /// Short identifier (e.g. `"first_fit"`, `"health"`).
    pub plan_id: String,
    /// Human-readable label.
    pub label: String,
    /// Selected GPU indices in `fleet`.
    pub gpu_idx: Vec<usize>,
    /// Minimum SoH percentage among selected GPUs.
    pub min_soh: f64,
    /// Number of selected GPUs below [`SOH_MIN`].
    pub n_below_soh: usize,
    /// Probability of at least one GPU fault during `hours`: `1 - exp(-lambda)`.
    pub crash_prob: f64,
    /// Expected number of crashes `lambda` over `hours`.
    pub expected_crashes: f64,
    /// Expected lost GPU-hours to checkpoint rollback and restarts.
    pub lost_gpu_h: f64,
    /// Bottleneck straggler slowdown factor `max(slowdown)`.
    pub straggler_slowdown: f64,
    /// Fraction of job GPU-hours lost to crash rollbacks and restarts.
    pub rollback_share: f64,
    /// Fraction of throughput lost waiting for the slowest throttled GPU (`1 - 1 / slowdown`).
    pub straggler_share: f64,
    /// Reference additive waste share `min(1.0, rollback_share + straggler_share)`.
    pub additive_wasted_share: f64,
    /// Alias for `additive_wasted_share`.
    pub wasted_share: f64,
    /// Multiplicative effective time loss `1 - max(0, 1 - rollback_share) / straggler_slowdown`.
    pub effective_time_loss: f64,
}

/// Evaluates `idx` against `fleet` over `hours` with checkpoint/restart overheads.
pub fn evaluate_placement(
    fleet: &[GpuRecord],
    idx: &[usize],
    plan_id: impl Into<String>,
    label: impl Into<String>,
    hours: f64,
    ckpt_min: f64,
    restart_min: f64,
) -> Result<PlacementPlan> {
    let k = idx.len();
    validate_k(fleet, k)?;
    if !hours.is_finite() || hours <= 0.0 {
        return Err(CoreWeirError::Placement(format!(
            "hours must be finite and > 0, got {hours}"
        )));
    }
    if !ckpt_min.is_finite() || ckpt_min < 0.0 {
        return Err(CoreWeirError::Placement(format!(
            "ckpt_min must be finite and >= 0, got {ckpt_min}"
        )));
    }
    if !restart_min.is_finite() || restart_min < 0.0 {
        return Err(CoreWeirError::Placement(format!(
            "restart_min must be finite and >= 0, got {restart_min}"
        )));
    }

    let mut seen = vec![false; fleet.len()];
    let mut sum_hazard_per_h = 0.0_f64;
    let mut min_soh = f64::INFINITY;
    let mut n_below_soh = 0_usize;
    let mut straggler_slowdown = 1.0_f64;

    for &gpu_idx in idx {
        if gpu_idx >= fleet.len() {
            return Err(CoreWeirError::Placement(format!(
                "GPU index {gpu_idx} out of bounds for fleet of size {}",
                fleet.len()
            )));
        }
        if seen[gpu_idx] {
            return Err(CoreWeirError::Placement(format!(
                "duplicate GPU index {gpu_idx} in placement"
            )));
        }
        seen[gpu_idx] = true;

        let gpu = &fleet[gpu_idx];
        let p7 = validate_and_clamp_p7(gpu.p7, gpu_idx)?;
        if !gpu.slowdown.is_finite() || gpu.slowdown < 1.0 {
            return Err(CoreWeirError::Placement(format!(
                "GPU {gpu_idx} slowdown must be finite and >= 1.0, got {}",
                gpu.slowdown
            )));
        }
        sum_hazard_per_h += -(-p7).ln_1p() / 168.0;
        if gpu.soh < min_soh {
            min_soh = gpu.soh;
        }
        if gpu.soh < SOH_MIN {
            n_below_soh += 1;
        }
        if gpu.slowdown > straggler_slowdown {
            straggler_slowdown = gpu.slowdown;
        }
    }

    let k_f = k as f64;
    let expected_crashes = sum_hazard_per_h * hours;
    let crash_prob = 1.0 - (-expected_crashes).exp();
    let lost_per_crash_h = (ckpt_min * 0.5 + restart_min) / 60.0;
    let lost_gpu_h = expected_crashes * k_f * lost_per_crash_h;
    let rollback_share = lost_gpu_h / (k_f * hours);
    let straggler_share = 1.0 - 1.0 / straggler_slowdown;
    let additive_wasted_share = (rollback_share + straggler_share).min(1.0);
    let effective_time_loss =
        (1.0 - (1.0 - rollback_share).max(0.0) / straggler_slowdown).clamp(0.0, 1.0);

    Ok(PlacementPlan {
        plan_id: plan_id.into(),
        label: label.into(),
        gpu_idx: idx.to_vec(),
        min_soh,
        n_below_soh,
        crash_prob,
        expected_crashes,
        lost_gpu_h,
        straggler_slowdown,
        rollback_share,
        straggler_share,
        additive_wasted_share,
        wasted_share: additive_wasted_share,
        effective_time_loss,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::soh::{throttle_slowdown, GpuFeatures};

    fn fixture_gpu(gpu_id: usize, p7: f64, headroom_c: f64) -> GpuRecord {
        GpuRecord {
            gpu_id,
            device_index: gpu_id as u32,
            pci_bus_id: format!("00000000:{:02x}:00.0", gpu_id + 1),
            node: gpu_id / 8,
            slot: gpu_id % 8,
            name: format!("Fixture-GPU-{gpu_id}"),
            soh_source: "caller_provided",
            features: GpuFeatures {
                thermal_margin_norm: headroom_c / 30.0,
                util_load: 0.5,
                ecc_or_replay_log: 0.0,
                throttle_events: 0.0,
                clock_health_ratio: 1.0,
            },
            p7,
            soh: 100.0 * (1.0 - p7),
            slowdown: throttle_slowdown(headroom_c),
        }
    }

    #[test]
    fn placement_bounds_and_min_waste_dominance() {
        let fleet: Vec<GpuRecord> = (0..16)
            .map(|i| {
                let p7 = 0.005 + (i as f64) * 0.004;
                let headroom = if i == 0 { 0.5 } else { 18.0 };
                fixture_gpu(i, p7, headroom)
            })
            .collect();

        assert!(place_first_fit(&fleet, 0).is_err());
        assert!(place_first_fit(&fleet, fleet.len() + 1).is_err());

        let crash_idx = place_min_crash_risk(&fleet, 8).unwrap();
        let waste_idx =
            place_min_waste(&fleet, 8, DEFAULT_CKPT_MIN, DEFAULT_RESTART_MIN).unwrap();

        let crash_plan = evaluate_placement(
            &fleet,
            &crash_idx,
            "crash",
            "crash",
            DEFAULT_HOURS,
            DEFAULT_CKPT_MIN,
            DEFAULT_RESTART_MIN,
        )
        .unwrap();
        let waste_plan = evaluate_placement(
            &fleet,
            &waste_idx,
            "waste",
            "waste",
            DEFAULT_HOURS,
            DEFAULT_CKPT_MIN,
            DEFAULT_RESTART_MIN,
        )
        .unwrap();

        assert!(waste_plan.wasted_share <= crash_plan.wasted_share + 1e-12);
    }
}
