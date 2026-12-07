use std::cmp::Ordering;
use std::collections::BTreeMap;

use rand::rngs::ChaCha8Rng;
use rand::{RngExt, SeedableRng};

use crate::_internal::stats::{linear_percentile, median, quantiles_p50_p95_p99, student_t_975};

use super::types::{
    BenchRegime, ConditionSummary, PairedAbbaSummary, PairedDeltaStats, SoloBaseline,
    SubRegimeStats, TrialResult, ADAPTIVE_ROOFLINE_LABEL,
};

#[inline]
fn contiguous_block_len(series_len: usize) -> usize {
    if series_len <= 16 {
        series_len.max(1)
    } else {
        (series_len / 16).clamp(16, 128)
    }
}

/// Two-stage round + contiguous moving-block 95% bootstrap CI on empirical quantile `q`.
///
/// Resamples entire ABBA rounds in the outer stage and contiguous time blocks inside each round
/// in the inner stage, preserving temporal autocorrelation (Dynamic Boost clocks, phase order,
/// and overlapping background bursts).
fn block_bootstrap_ci95_quantile(rows: &[&TrialResult], q: f64, seed: u64) -> [f64; 2] {
    let total_n: usize = rows.iter().map(|r| r.samples.len()).sum();
    if rows.is_empty() || total_n == 0 {
        return [0.0, 0.0];
    }
    if total_n == 1 {
        let v = rows
            .iter()
            .find_map(|r| r.samples.first().map(|s| s.response_ms))
            .unwrap_or(0.0);
        return [v, v];
    }

    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let n_rounds = rows.len();
    let n_boot = 1000_usize;
    let mut sample = Vec::with_capacity(total_n + 128);
    let mut stats = Vec::with_capacity(n_boot);

    for _ in 0..n_boot {
        sample.clear();
        for _ in 0..n_rounds {
            let r = rows[rng.random_range(0..n_rounds)];
            let m = r.samples.len();
            if m == 0 {
                continue;
            }
            let blk = contiguous_block_len(m);
            let mut copied = 0usize;
            while copied < m {
                let start = if m > blk {
                    rng.random_range(0..=(m - blk))
                } else {
                    0
                };
                let take = blk.min(m - copied);
                for s in &r.samples[start..(start + take)] {
                    sample.push(s.response_ms);
                }
                copied += take;
            }
        }
        if sample.is_empty() {
            continue;
        }
        sample.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
        stats.push(linear_percentile(&sample, q));
    }

    if stats.is_empty() {
        return [0.0, 0.0];
    }
    stats.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
    [
        linear_percentile(&stats, 2.5),
        linear_percentile(&stats, 97.5),
    ]
}

/// Two-stage round + contiguous moving-block 95% bootstrap CI on pooled `eta_cw = sla_hits / J`.
fn block_bootstrap_ci95_sla_eta(rows: &[&TrialResult], seed: u64) -> [f64; 2] {
    if rows.is_empty() {
        return [0.0, 0.0];
    }
    let total_energy: f64 = rows.iter().map(|r| r.energy_j).sum();
    let total_samples: usize = rows.iter().map(|r| r.samples.len()).sum();
    if total_energy <= 0.0 || total_samples == 0 {
        return [0.0, 0.0];
    }

    // Prefix sums of per-sample `sla_met` make each block draw O(1).
    let prefixes: Vec<Vec<usize>> = rows
        .iter()
        .map(|r| {
            let mut p = Vec::with_capacity(r.samples.len() + 1);
            p.push(0);
            let mut acc = 0usize;
            for s in &r.samples {
                if s.sla_met {
                    acc += 1;
                }
                p.push(acc);
            }
            p
        })
        .collect();

    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let n_rounds = rows.len();
    let n_boot = 1000_usize;
    let mut stats = Vec::with_capacity(n_boot);

    for _ in 0..n_boot {
        let mut boot_hits = 0usize;
        let mut boot_energy = 0.0_f64;
        for _ in 0..n_rounds {
            let r_idx = rng.random_range(0..n_rounds);
            let r = rows[r_idx];
            boot_energy += r.energy_j;
            let m = r.samples.len();
            if m == 0 {
                continue;
            }
            let pref = &prefixes[r_idx];
            let blk = contiguous_block_len(m);
            let mut copied = 0usize;
            while copied < m {
                let start = if m > blk {
                    rng.random_range(0..=(m - blk))
                } else {
                    0
                };
                let take = blk.min(m - copied);
                boot_hits += pref[start + take] - pref[start];
                copied += take;
            }
        }
        let val = if boot_energy > 0.0 {
            (boot_hits as f64) / boot_energy
        } else {
            0.0
        };
        stats.push(val);
    }

    stats.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
    [
        linear_percentile(&stats, 2.5),
        linear_percentile(&stats, 97.5),
    ]
}

pub(super) fn paired_stats(values: &[f64]) -> PairedDeltaStats {
    if values.is_empty() {
        return PairedDeltaStats {
            n_rounds: 0,
            median: 0.0,
            mean: 0.0,
            se: 0.0,
            ci95_low: 0.0,
            ci95_high: 0.0,
        };
    }
    let n = values.len();
    let mean = values.iter().sum::<f64>() / (n as f64);
    let se = if n > 1 {
        let var = values
            .iter()
            .map(|v| (v - mean) * (v - mean))
            .sum::<f64>()
            / ((n - 1) as f64);
        (var / (n as f64)).sqrt()
    } else {
        0.0
    };
    let half_width = if n > 1 {
        student_t_975(n - 1) * se
    } else {
        0.0
    };
    PairedDeltaStats {
        n_rounds: n,
        median: median(values),
        mean,
        se,
        ci95_low: mean - half_width,
        ci95_high: mean + half_width,
    }
}

fn compute_paired_summary(
    label: &str,
    cand_rows: &[&TrialResult],
    ref_by_round: &BTreeMap<usize, &TrialResult>,
    unpart_by_round: Option<&BTreeMap<usize, &TrialResult>>,
) -> PairedAbbaSummary {
    let mut d_p50 = Vec::new();
    let mut d_p99 = Vec::new();
    let mut r_p50_cyc = Vec::new();
    let mut r_p99_cyc = Vec::new();
    let mut d_eta = Vec::new();
    let mut d_sla = Vec::new();
    let mut d_bg_ret = Vec::new();
    for row in cand_rows {
        if let Some(base) = ref_by_round.get(&row.round_idx) {
            d_p50.push(row.urgent_p50_ms - base.urgent_p50_ms);
            d_p99.push(row.urgent_p99_ms - base.urgent_p99_ms);
            if base.urgent_p50_kcycles > 0.0 {
                r_p50_cyc.push(row.urgent_p50_kcycles / base.urgent_p50_kcycles);
            }
            if base.urgent_p99_kcycles > 0.0 {
                r_p99_cyc.push(row.urgent_p99_kcycles / base.urgent_p99_kcycles);
            }
            d_eta.push(row.eta_cw - base.eta_cw);
            d_sla.push(row.sla_compliance_rate - base.sla_compliance_rate);
            let denom_bg = unpart_by_round
                .and_then(|m| m.get(&row.round_idx).map(|u| u.bg_throughput))
                .unwrap_or(base.bg_throughput);
            if denom_bg > 0.0 {
                d_bg_ret.push(100.0 * (row.bg_throughput - base.bg_throughput) / denom_bg);
            }
        }
    }
    PairedAbbaSummary {
        condition: label.to_string(),
        p50_delta_ms: paired_stats(&d_p50),
        p99_delta_ms: paired_stats(&d_p99),
        p50_kcycles_ratio: paired_stats(&r_p50_cyc),
        p99_kcycles_ratio: paired_stats(&r_p99_cyc),
        eta_cw_delta: paired_stats(&d_eta),
        sla_compliance_delta: paired_stats(&d_sla),
        bg_retention_delta: paired_stats(&d_bg_ret),
    }
}

fn build_sub_regime_breakdown(
    sub_buckets: BTreeMap<&'static str, (Vec<f64>, usize, usize)>,
    solo: &SoloBaseline,
) -> BTreeMap<String, SubRegimeStats> {
    let mut sub_regime_breakdown = BTreeMap::new();
    for (sub_key, (lats, sub_completed, hits)) in sub_buckets {
        let (sp50, _, sp99) = quantiles_p50_p95_p99(&lats);
        let sub_offered = lats.len();
        let sub_sla_ms = solo
            .sub_regime_sla_ms
            .get(sub_key)
            .copied()
            .unwrap_or(solo.sla_ms);
        let sub_sla_kc = solo
            .sub_regime_sla_kcycles
            .get(sub_key)
            .copied()
            .unwrap_or(solo.sla_kcycles);
        sub_regime_breakdown.insert(
            sub_key.to_string(),
            SubRegimeStats {
                n_samples: sub_completed,
                offered: sub_offered,
                completed: sub_completed,
                sla_ms: sub_sla_ms,
                sla_kcycles: sub_sla_kc,
                p50_ms: sp50,
                p99_ms: sp99,
                sla_compliance_rate: if sub_offered > 0 {
                    (hits as f64) / (sub_offered as f64)
                } else {
                    0.0
                },
            },
        );
    }
    sub_regime_breakdown
}

fn aggregate_condition_cell(
    rows: &[&TrialResult],
    solo: &SoloBaseline,
    is_mixed: bool,
    unpart_bg_median: Option<f64>,
    r_idx: usize,
    c_idx: usize,
    seed: u64,
) -> ConditionSummary {
    let total_entries: usize = rows.iter().map(|r| r.samples.len()).sum();
    let mut total_completed = 0usize;
    let mut pooled_resp = Vec::with_capacity(total_entries);
    let mut pooled_gpu = Vec::with_capacity(total_entries);
    let mut sla_hits_total = 0usize;
    let mut sub_buckets: BTreeMap<&'static str, (Vec<f64>, usize, usize)> = BTreeMap::new();

    for r in rows {
        for s in &r.samples {
            pooled_resp.push(s.response_ms);
            if let Some(g) = s.gpu_exec_ms {
                pooled_gpu.push(g);
            }
            if s.completed {
                total_completed += 1;
            }
            if s.sla_met {
                sla_hits_total += 1;
            }
            if is_mixed {
                let entry = sub_buckets
                    .entry(s.sub_regime.as_str())
                    .or_insert_with(|| (Vec::new(), 0, 0));
                entry.0.push(s.response_ms);
                if s.completed {
                    entry.1 += 1;
                }
                if s.sla_met {
                    entry.2 += 1;
                }
            }
        }
    }
    let total_offered: usize = rows
        .iter()
        .map(|r| r.urgent_offered_samples.max(r.samples.len()))
        .sum();

    let (p50_ms, p95_ms, p99_ms) = quantiles_p50_p95_p99(&pooled_resp);
    let (gpu_p50_ms, _, gpu_p99_ms) = quantiles_p50_p95_p99(&pooled_gpu);
    let p99_ci = block_bootstrap_ci95_quantile(
        rows,
        99.0,
        seed ^ ((r_idx as u64) << 16) ^ (c_idx as u64),
    );
    let total_energy_j: f64 = rows.iter().map(|r| r.energy_j).sum();
    let eta_ci = block_bootstrap_ci95_sla_eta(
        rows,
        seed ^ 0x9E37_79B9 ^ ((r_idx as u64) << 16) ^ (c_idx as u64),
    );

    let sla_compliance_rate = if total_offered == 0 {
        0.0
    } else {
        (sla_hits_total as f64) / (total_offered as f64)
    };
    let completion_rate = if total_offered == 0 {
        0.0
    } else {
        (total_completed as f64) / (total_offered as f64)
    };
    let pooled_eta_cw = if total_energy_j > 0.0 {
        (sla_hits_total as f64) / total_energy_j
    } else {
        0.0
    };

    let mut sources: Vec<String> = rows.iter().map(|r| r.energy_source.clone()).collect();
    sources.sort();
    sources.dedup();

    let collect = |f: fn(&TrialResult) -> f64| -> Vec<f64> { rows.iter().map(|r| f(r)).collect() };
    let switch_vals: Vec<f64> = rows
        .iter()
        .filter_map(|r| r.adaptive_switches.map(|s| s as f64))
        .collect();
    let adaptive_switches_median = if switch_vals.is_empty() {
        None
    } else {
        Some(median(&switch_vals))
    };
    let rep_urgent_sms = median(&collect(|r| f64::from(r.urgent_sms))).round() as i32;
    let rep_bg_sms = median(&collect(|r| f64::from(r.background_sms))).round() as i32;
    let bg_med = median(&collect(|r| r.bg_throughput));
    let bg_retention_pct = unpart_bg_median.and_then(|u_bg| {
        if u_bg > 0.0 {
            Some(100.0 * bg_med / u_bg)
        } else {
            None
        }
    });

    ConditionSummary {
        n_trials: rows.len(),
        total_urgent_samples: total_completed,
        urgent_sms: rep_urgent_sms,
        background_sms: rep_bg_sms,
        solo_p50_ms: solo.solo_p50_ms,
        sla_ms: solo.sla_ms,
        urgent_offered_ops_s: median(&collect(|r| r.urgent_offered_ops_s)),
        completion_rate,
        urgent_p50_ms: p50_ms,
        urgent_p95_ms: p95_ms,
        urgent_p99_ms: p99_ms,
        urgent_p99_ci95: p99_ci,
        urgent_gpu_p50_ms: gpu_p50_ms,
        urgent_gpu_p99_ms: gpu_p99_ms,
        urgent_p50_kcycles: median(&collect(|r| r.urgent_p50_kcycles)),
        urgent_p99_kcycles: median(&collect(|r| r.urgent_p99_kcycles)),
        sla_compliance_rate,
        urgent_ops_s: median(&collect(|r| r.urgent_ops_s)),
        bg_ops_s: median(&collect(|r| r.bg_ops_s)),
        total_ops_s: median(&collect(|r| r.total_ops_s)),
        bg_throughput: bg_med,
        bg_throughput_retention_pct: bg_retention_pct,
        bg_throughput_unit: rows[0].bg_throughput_unit.clone(),
        mean_power_w: median(&collect(|r| r.mean_power_w)),
        mean_temp_c: median(&collect(|r| r.mean_temp_c)),
        mean_sm_clock_mhz: median(&collect(|r| r.mean_sm_clock_mhz)),
        mean_mem_util_pct: median(&collect(|r| r.mean_mem_util_pct)),
        power_throttle_frac: median(&collect(|r| r.power_throttle_frac)),
        eta_cw: pooled_eta_cw,
        eta_cw_ci95: eta_ci,
        raw_goodput_per_j: median(&collect(|r| r.raw_goodput_per_j)),
        sla_goodput_per_j: median(&collect(|r| r.sla_goodput_per_j)),
        goodput_unit: rows[0].goodput_unit.clone(),
        energy_sources: sources,
        adaptive_switches_median,
        sub_regime_breakdown: build_sub_regime_breakdown(sub_buckets, solo),
    }
}

pub(super) type AggregatedMaps = (
    BTreeMap<String, BTreeMap<String, ConditionSummary>>,
    BTreeMap<String, BTreeMap<String, PairedAbbaSummary>>,
    BTreeMap<String, BTreeMap<String, PairedAbbaSummary>>,
);

pub(super) fn aggregate(
    trials: &[TrialResult],
    solos: &BTreeMap<String, SoloBaseline>,
    seed: u64,
) -> AggregatedMaps {
    let mut grouped: BTreeMap<String, BTreeMap<String, Vec<&TrialResult>>> = BTreeMap::new();
    for t in trials {
        grouped
            .entry(t.regime.clone())
            .or_default()
            .entry(t.condition.clone())
            .or_default()
            .push(t);
    }

    let mut summary: BTreeMap<String, BTreeMap<String, ConditionSummary>> = BTreeMap::new();
    let mut paired_abba: BTreeMap<String, BTreeMap<String, PairedAbbaSummary>> = BTreeMap::new();
    let mut paired_vs_static: BTreeMap<String, BTreeMap<String, PairedAbbaSummary>> =
        BTreeMap::new();

    for (r_idx, (regime, conds)) in grouped.iter().enumerate() {
        let solo = &solos[regime];
        let is_mixed = regime == BenchRegime::PhaseShiftMixed.as_str();
        let unpart_bg_median = conds.get("unpartitioned").map(|rows| {
            let vals: Vec<f64> = rows.iter().map(|r| r.bg_throughput).collect();
            median(&vals)
        });

        let mut cond_map = BTreeMap::new();
        for (c_idx, (cond, rows)) in conds.iter().enumerate() {
            cond_map.insert(
                cond.clone(),
                aggregate_condition_cell(rows, solo, is_mixed, unpart_bg_median, r_idx, c_idx, seed),
            );
        }
        summary.insert(regime.clone(), cond_map);

        let unpart_by_round: Option<BTreeMap<usize, &TrialResult>> = conds
            .get("unpartitioned")
            .map(|base_rows| base_rows.iter().map(|r| (r.round_idx, *r)).collect());
        if let Some(base_by_round) = &unpart_by_round {
            let mut regime_paired = BTreeMap::new();
            for (cond, rows) in conds {
                if cond == "unpartitioned" {
                    continue;
                }
                regime_paired.insert(
                    cond.clone(),
                    compute_paired_summary(cond, rows, base_by_round, Some(base_by_round)),
                );
            }
            paired_abba.insert(regime.clone(), regime_paired);
        }

        if let Some(adapt_rows) = conds.get(ADAPTIVE_ROOFLINE_LABEL) {
            let mut vs_static = BTreeMap::new();
            for (cond, static_rows) in conds {
                if cond == "unpartitioned" || cond == ADAPTIVE_ROOFLINE_LABEL {
                    continue;
                }
                let ref_by_round: BTreeMap<usize, &TrialResult> =
                    static_rows.iter().map(|r| (r.round_idx, *r)).collect();
                vs_static.insert(
                    cond.clone(),
                    compute_paired_summary(
                        cond,
                        adapt_rows,
                        &ref_by_round,
                        unpart_by_round.as_ref(),
                    ),
                );
            }
            if !vs_static.is_empty() {
                paired_vs_static.insert(regime.clone(), vs_static);
            }
        }
    }

    (summary, paired_abba, paired_vs_static)
}
