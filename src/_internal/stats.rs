//! Canonical statistical helpers shared across benchmarks, telemetry, and cluster reports.

use std::cmp::Ordering;

/// Two-sided 95% Student-t critical value `t_{0.975, df}` (exact to 6 decimals for `df <= 30`,
/// with a 2nd-order Cornish-Fisher expansion around `z_{0.975}` for `df > 30`).
pub fn student_t_975(df: usize) -> f64 {
    const TABLE: [f64; 30] = [
        12.706_205, // df = 1
        4.302_653,  // df = 2
        3.182_446,  // df = 3 (n = 4 rounds)
        2.776_445,  // df = 4
        2.570_582,  // df = 5
        2.446_912,  // df = 6
        2.364_624,  // df = 7
        2.306_004,  // df = 8
        2.262_157,  // df = 9
        2.228_139,  // df = 10
        2.200_985,  // df = 11
        2.178_813,  // df = 12
        2.160_369,  // df = 13
        2.144_787,  // df = 14
        2.131_450,  // df = 15
        2.119_905,  // df = 16
        2.109_816,  // df = 17
        2.100_922,  // df = 18
        2.093_024,  // df = 19
        2.085_963,  // df = 20
        2.079_614,  // df = 21
        2.073_873,  // df = 22
        2.068_658,  // df = 23
        2.063_899,  // df = 24
        2.059_539,  // df = 25
        2.055_529,  // df = 26
        2.051_831,  // df = 27
        2.048_407,  // df = 28
        2.045_230,  // df = 29
        2.042_272,  // df = 30
    ];
    if df == 0 {
        0.0
    } else if df <= TABLE.len() {
        TABLE[df - 1]
    } else {
        let z = 1.959_963_984_5_f64;
        let v = df as f64;
        let z2 = z * z;
        let z3 = z2 * z;
        let z5 = z3 * z2;
        z + (z3 + z) / (4.0 * v) + (5.0 * z5 + 16.0 * z3 + 3.0 * z) / (96.0 * v * v)
    }
}

/// Computes `(mean, ci95_low, ci95_high)` using the two-sided 95% Student-t interval.
pub fn mean_and_t_ci95(values: &[f64]) -> (f64, f64, f64) {
    if values.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    let n = values.len();
    let mean = values.iter().sum::<f64>() / (n as f64);
    if n == 1 {
        return (mean, mean, mean);
    }
    let var = values.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / ((n - 1) as f64);
    let se = (var / (n as f64)).sqrt();
    let half = student_t_975(n - 1) * se;
    (mean, mean - half, mean + half)
}

/// Linear-interpolated quantile at `q` in `[0.0, 1.0]` over an already-sorted slice.
pub fn linear_quantile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let pos = q.clamp(0.0, 1.0) * ((sorted.len() - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    if hi == lo {
        sorted[lo]
    } else {
        sorted[lo] + (pos - (lo as f64)) * (sorted[hi] - sorted[lo])
    }
}

/// Linear-interpolated percentile at `pct` in `[0.0, 100.0]` over an already-sorted slice.
pub fn linear_percentile(sorted: &[f64], pct: f64) -> f64 {
    linear_quantile(sorted, (pct / 100.0).clamp(0.0, 1.0))
}

/// Median of an already-sorted slice (`0.0` when empty).
pub fn median_sorted(sorted: &[f64]) -> f64 {
    linear_quantile(sorted, 0.5)
}

/// Sorts a copy of `values` and returns `(p50, p95, p99)`.
pub fn quantiles_p50_p95_p99(values: &[f64]) -> (f64, f64, f64) {
    if values.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    let mut buf = values.to_vec();
    buf.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
    (
        linear_percentile(&buf, 50.0),
        linear_percentile(&buf, 95.0),
        linear_percentile(&buf, 99.0),
    )
}

/// Sorts a copy of `values` and returns its median (`0.0` when empty).
pub fn median(values: &[f64]) -> f64 {
    quantiles_p50_p95_p99(values).0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn student_t_table_and_cornish_fisher_tail_are_accurate() {
        assert_eq!(student_t_975(0), 0.0);
        assert!((student_t_975(1) - 12.706_205).abs() < 1e-9);
        assert!((student_t_975(3) - 3.182_446).abs() < 1e-9);
        assert!((student_t_975(30) - 2.042_272).abs() < 1e-9);
        let t60 = student_t_975(60);
        assert!(t60 > 1.999 && t60 < 2.002);
    }

    #[test]
    fn mean_and_ci95_handles_empty_singleton_and_sample() {
        assert_eq!(mean_and_t_ci95(&[]), (0.0, 0.0, 0.0));
        assert_eq!(mean_and_t_ci95(&[4.5]), (4.5, 4.5, 4.5));
        let (mean, lo, hi) = mean_and_t_ci95(&[2.0, 4.0, 6.0, 8.0]);
        assert!((mean - 5.0).abs() < 1e-12);
        let se = (20.0_f64 / 3.0 / 4.0).sqrt();
        let hw = student_t_975(3) * se;
        assert!((lo - (5.0 - hw)).abs() < 1e-12);
        assert!((hi - (5.0 + hw)).abs() < 1e-12);
    }

    #[test]
    fn quantiles_percentiles_and_medians_match_linear_interpolation() {
        assert_eq!(linear_quantile(&[], 0.5), 0.0);
        assert_eq!(linear_quantile(&[7.0], 0.95), 7.0);
        let sorted = [10.0, 20.0, 30.0, 40.0];
        assert!((median_sorted(&sorted) - 25.0).abs() < 1e-12);
        assert!((linear_percentile(&sorted, 50.0) - 25.0).abs() < 1e-12);
        assert!((linear_quantile(&sorted, 0.95) - 38.5).abs() < 1e-12);

        let unsorted = [40.0, 10.0, 30.0, 20.0];
        let (p50, p95, p99) = quantiles_p50_p95_p99(&unsorted);
        assert!((p50 - 25.0).abs() < 1e-12);
        assert!((p95 - 38.5).abs() < 1e-12);
        assert!((p99 - 39.7).abs() < 1e-12);
        assert!((median(&unsorted) - 25.0).abs() < 1e-12);
    }
}
