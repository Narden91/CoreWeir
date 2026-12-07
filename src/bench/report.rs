use std::collections::BTreeMap;
use std::fmt::Write as _;

use super::types::{BenchmarkReport, ConditionSummary, PairedAbbaSummary};

fn write_report_header(out: &mut String, report: &BenchmarkReport) {
    let _ = writeln!(
        out,
        "Device: {} (sm_{}, {} SMs, {:.0} MB L2, {:.0} MB VRAM)",
        report.device.device_name,
        report.device.compute_capability.replace('.', ""),
        report.device.total_sms,
        report.device.l2_cache_mb,
        report.device.total_memory_mb
    );
    let _ = writeln!(
        out,
        "SM Partition Constraints: min={} SMs, coscheduled_alignment={} SMs | bg_ring_depth={} | arrivals={}",
        report.device.min_partition_size,
        report.device.coscheduled_alignment,
        report.bg_ring_depth,
        report.arrival_mode
    );
    let _ = writeln!(
        out,
        "Pre-allocated GreenContextPool ({} states) in {:.2} ms | Energy meters ({} trials): {:?}",
        report.pool_labels.len(),
        report.pool_init_ms,
        report.raw_trials.len(),
        report.energy_sources_observed
    );
    if let Some(p) = &report.nway_split_probe {
        let _ = writeln!(
            out,
            "3-way Green Context probe {:?} -> actual={:?}, observed_smids={:?}, disjoint={}, exact={} ({:.2} ms)",
            p.requested_sms,
            p.actual_sms,
            p.observed_smid_counts,
            p.pairwise_disjoint,
            p.exact_sm_coverage,
            p.probe_ms
        );
    }
    let _ = writeln!(
        out,
        "\n=== CoreWeir Steady-State Silicon Benchmark (ABBA rounds = {}) ===",
        report.rounds
    );
}

fn write_paired_rows(
    out: &mut String,
    ordered_labels: &[&str],
    paired: &BTreeMap<String, PairedAbbaSummary>,
    prereg: Option<&str>,
) {
    for label in ordered_labels {
        if let Some(p) = paired.get(*label) {
            let prefix = match prereg {
                Some(primary) => {
                    let star = if p.condition == primary { "*" } else { " " };
                    format!("   {star}")
                }
                None => "    ".to_string(),
            };
            let _ = writeln!(
                out,
                "{prefix}{:<17} dp99={:+.3} ms [{:+.3}, {:+.3}] | dSLA={:+.1}pp [{:+.1}, {:+.1}] | dBG={:+.1}pp [{:+.1}, {:+.1}] | d_eta={:+.2} [{:+.2}, {:+.2}] U/J",
                p.condition,
                p.p99_delta_ms.median,
                p.p99_delta_ms.ci95_low,
                p.p99_delta_ms.ci95_high,
                100.0 * p.sla_compliance_delta.median,
                100.0 * p.sla_compliance_delta.ci95_low,
                100.0 * p.sla_compliance_delta.ci95_high,
                p.bg_retention_delta.median,
                p.bg_retention_delta.ci95_low,
                p.bg_retention_delta.ci95_high,
                p.eta_cw_delta.median,
                p.eta_cw_delta.ci95_low,
                p.eta_cw_delta.ci95_high
            );
        }
    }
}

fn write_regime_section(
    out: &mut String,
    report: &BenchmarkReport,
    regime: &str,
    conds: &BTreeMap<String, ConditionSummary>,
) {
    let sb = &report.solos[regime];
    let _ = writeln!(
        out,
        "\n[{regime}] (solo p50={:.3} ms, solo p99={:.3} ms, SLA={:.3} ms / {:.0} kCyc, SM={:.0} MHz, period={:.3} ms)",
        sb.solo_p50_ms,
        sb.solo_p99_ms,
        sb.sla_ms,
        sb.sla_kcycles,
        sb.mean_sm_clock_mhz,
        sb.target_period_ms
    );
    if !sb.sub_regime_sla_ms.is_empty() {
        let parts: Vec<String> = sb
            .sub_regime_sla_ms
            .iter()
            .map(|(k, v)| {
                let kc = sb.sub_regime_sla_kcycles.get(k).copied().unwrap_or(0.0);
                let per = sb
                    .sub_regime_target_period_ms
                    .get(k)
                    .copied()
                    .unwrap_or(sb.target_period_ms);
                format!("{k}={v:.3} ms ({kc:.0} kCyc, period={per:.2} ms)")
            })
            .collect();
        let _ = writeln!(out, "  Per-sub-regime solo SLAs: {}", parts.join(" | "));
    }

    let mut ordered_labels: Vec<&str> = report
        .pool_labels
        .iter()
        .map(String::as_str)
        .filter(|l| conds.contains_key(*l))
        .collect();
    for key in conds.keys() {
        if !ordered_labels.contains(&key.as_str()) {
            ordered_labels.push(key.as_str());
        }
    }

    let header = format!(
        "{:<18} {:>7} {:>6} {:>8} {:>8} {:>6} {:>9} {:>9} {:>6} {:>9} {:>14} {:>6} {:>6} {:>5} {:>5} {:>10}",
        "Condition",
        "SM(U/B)",
        "N",
        "p50(ms)",
        "p99(ms)",
        "Comp%",
        "p50kCyc",
        "p99kCyc",
        "SLA%",
        "Off op/s",
        "BG Rate",
        "BG%",
        "P(W)",
        "SM",
        "Mem%",
        "Eta_CW(U/J)"
    );
    let _ = writeln!(out, "{header}");
    let _ = writeln!(out, "{}", "-".repeat(header.len()));
    for label in &ordered_labels {
        if let Some(m) = conds.get(*label) {
            let sm_str = format!("{}/{}", m.urgent_sms, m.background_sms);
            let bg_str = format!("{:.2} {}", m.bg_throughput, m.bg_throughput_unit);
            let bg_ret = m
                .bg_throughput_retention_pct
                .map_or_else(|| "   -".to_string(), |r| format!("{r:5.1}%"));
            let sw_note = match m.adaptive_switches_median {
                Some(sw) => format!("  [sw={sw:.1}]"),
                None => String::new(),
            };
            let _ = writeln!(
                out,
                "{:<18} {:>7} {:>6} {:>8.3} {:>8.3} {:>5.1}% {:>9.0} {:>9.0} {:>5.1}% {:>9.1} {:>14} {:>6} {:>6.1} {:>5.0} {:>4.0}% {:>10.2}{}",
                label,
                sm_str,
                m.total_urgent_samples,
                m.urgent_p50_ms,
                m.urgent_p99_ms,
                100.0 * m.completion_rate,
                m.urgent_p50_kcycles,
                m.urgent_p99_kcycles,
                100.0 * m.sla_compliance_rate,
                m.urgent_offered_ops_s,
                bg_str,
                bg_ret,
                m.mean_power_w,
                m.mean_sm_clock_mhz,
                m.mean_mem_util_pct,
                m.eta_cw,
                sw_note
            );
        }
    }
    let _ = writeln!(
        out,
        "  Note: p50/p99 are uncensored (uncompleted arrivals enter with lower bound window_ms - arrival_ms). Eta_CW = SLA hits / J at fixed offered rate."
    );

    let has_breakdown = ordered_labels
        .iter()
        .filter_map(|l| conds.get(*l))
        .any(|m| !m.sub_regime_breakdown.is_empty());
    if has_breakdown {
        let _ = writeln!(
            out,
            "  Sub-regime breakdown (SLA% over offered arrivals in each sub-regime):"
        );
        for label in &ordered_labels {
            if let Some(m) = conds.get(*label) {
                if !m.sub_regime_breakdown.is_empty() {
                    let bits: Vec<String> = m
                        .sub_regime_breakdown
                        .iter()
                        .map(|(k, s)| {
                            format!(
                                "{k}: {}/{} p50={:.3}ms p99={:.3}ms SLA={:.1}%",
                                s.completed,
                                s.offered,
                                s.p50_ms,
                                s.p99_ms,
                                100.0 * s.sla_compliance_rate
                            )
                        })
                        .collect();
                    let _ = writeln!(out, "    {:<17} {}", label, bits.join(" | "));
                }
            }
        }
    }

    if let Some(paired) = report.paired_abba.get(regime) {
        let _ = writeln!(
            out,
            "  Paired ABBA deltas vs unpartitioned (n={} rounds, median [Student-t 95% CI]):",
            report.rounds
        );
        write_paired_rows(out, &ordered_labels, paired, None);
    }

    if let Some(vs_static) = report.paired_abba_vs_static.get(regime) {
        let prereg = report.preregistered_static_split.as_deref().unwrap_or("");
        let _ = writeln!(
            out,
            "  Paired ABBA deltas: adaptive_roofline minus static splits (* = pre-registered primary comparator, n={} rounds):",
            report.rounds
        );
        write_paired_rows(out, &ordered_labels, vs_static, Some(prereg));
    }
}

/// Formats a [`BenchmarkReport`] as an aligned plain-text CLI summary shared by
/// `coreweir bench` and `bench_rtx5080`.
pub fn format_benchmark_report(report: &BenchmarkReport) -> String {
    let mut out = String::with_capacity(4096);
    write_report_header(&mut out, report);
    for (regime, conds) in &report.summary {
        write_regime_section(&mut out, report, regime, conds);
    }
    out
}
