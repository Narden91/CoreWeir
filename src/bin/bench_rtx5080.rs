//! CLI runner for the steady-state ABBA-interleaved RTX 5080 (`sm_120`) silicon benchmark.

use std::path::PathBuf;

use clap::Parser;
use coreweir::bench::{run_benchmark, BenchConfig, BenchRegime};

#[derive(Debug, Parser)]
#[command(
    name = "bench_rtx5080",
    about = "RTX 5080 (sm_120) steady-state CoreWeir silicon benchmark"
)]
struct Args {
    /// Number of ABBA-interleaved rounds (default: 4).
    #[arg(long, default_value_t = 4)]
    rounds: usize,

    /// Fixed measurement window per trial in seconds (default: 1.6).
    #[arg(long, default_value_t = 1.6)]
    window_s: f64,

    /// Pre-benchmark GPU warmup duration in seconds (default: 2.5).
    #[arg(long, default_value_t = 2.5)]
    warmup_s: f64,

    /// JSON output path (default: outputs/rtx5080_silicon_bench.json).
    #[arg(long, default_value = "outputs/rtx5080_silicon_bench.json")]
    output: PathBuf,

    /// Deterministic PRNG seed for fills and bootstrap CIs (default: 20261204).
    #[arg(long, default_value_t = 20_261_204)]
    seed: u64,

    /// Urgent SM partition targets (comma-separated, default: 8,16,24).
    #[arg(long, value_delimiter = ',', default_values_t = vec![8, 16, 24])]
    targets: Vec<i32>,

    /// Benchmark regimes (comma-separated: compute_bound_fma,memory_bound_triad,fp16_gemm,phase_shift_mixed).
    #[arg(
        long,
        value_delimiter = ',',
        default_values_t = vec![
            "compute_bound_fma".to_string(),
            "memory_bound_triad".to_string(),
            "fp16_gemm".to_string(),
            "phase_shift_mixed".to_string()
        ]
    )]
    regimes: Vec<String>,
}

fn main() {
    let args = Args::parse();
    let regimes = args
        .regimes
        .iter()
        .map(|s| BenchRegime::parse(s))
        .collect::<Result<Vec<_>, _>>()
        .unwrap_or_else(|e| {
            eprintln!("Argument error: {e}");
            std::process::exit(2);
        });

    let cfg = BenchConfig {
        rounds: args.rounds,
        window_s: args.window_s,
        warmup_s: args.warmup_s,
        targets: args.targets,
        regimes,
        seed: args.seed,
        output_path: Some(args.output.clone()),
        ..BenchConfig::default()
    };

    let report = run_benchmark(&cfg).unwrap_or_else(|e| {
        eprintln!("Benchmark failed: {e}");
        std::process::exit(1);
    });

    println!(
        "Device: {} (sm_{}, {} SMs, {:.0} MB L2, {:.0} MB VRAM)",
        report.device.device_name,
        report.device.compute_capability.replace('.', ""),
        report.device.total_sms,
        report.device.l2_cache_mb,
        report.device.total_memory_mb
    );
    println!(
        "SM Partition Constraints: min={} SMs, coscheduled_alignment={} SMs | bg_ring_depth={} | arrivals={}",
        report.device.min_partition_size,
        report.device.coscheduled_alignment,
        report.bg_ring_depth,
        report.arrival_mode
    );
    println!(
        "Pre-allocated GreenContextPool ({} states) in {:.2} ms",
        report.pool_labels.len(),
        report.pool_init_ms
    );
    println!(
        "Energy meter(s) observed across {} trials: {:?}",
        report.raw_trials.len(),
        report.energy_sources_observed
    );
    if let Some(p) = &report.nway_split_probe {
        println!(
            "3-way Green Context probe {:?} -> actual={:?}, observed_smids={:?}, disjoint={}, exact={} ({:.2} ms)",
            p.requested_sms,
            p.actual_sms,
            p.observed_smid_counts,
            p.pairwise_disjoint,
            p.exact_sm_coverage,
            p.probe_ms
        );
    }

    println!("\n=== RTX 5080 Steady-State Silicon Benchmark (ABBA rounds = {}) ===", report.rounds);
    for (regime, conds) in &report.summary {
        let sb = &report.solos[regime];
        println!(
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
            println!("  Per-sub-regime solo SLAs: {}", parts.join(" | "));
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
        println!("{header}");
        println!("{}", "-".repeat(header.len()));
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
                println!(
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
        println!("  Note: p50/p99 are uncensored (uncompleted arrivals enter with lower bound window_ms - arrival_ms). Eta_CW = SLA hits / J at fixed offered rate.");

        // Print compact per-sub-regime breakdown when populated (phase_shift_mixed).
        let has_breakdown = ordered_labels
            .iter()
            .filter_map(|l| conds.get(*l))
            .any(|m| !m.sub_regime_breakdown.is_empty());
        if has_breakdown {
            println!("  Sub-regime breakdown (SLA% over offered arrivals in each sub-regime):");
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
                        println!("    {:<17} {}", label, bits.join(" | "));
                    }
                }
            }
        }

        if let Some(paired) = report.paired_abba.get(regime) {
            println!(
                "  Paired ABBA deltas vs unpartitioned (n={} rounds, median [Student-t 95% CI]):",
                report.rounds
            );
            for label in &ordered_labels {
                if let Some(p) = paired.get(*label) {
                    println!(
                        "    {:<17} dp99={:+.3} ms [{:+.3}, {:+.3}] | dSLA={:+.1}pp [{:+.1}, {:+.1}] | dBG={:+.1}pp [{:+.1}, {:+.1}] | d_eta={:+.2} [{:+.2}, {:+.2}] U/J",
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

        if let Some(vs_static) = report.paired_abba_vs_static.get(regime) {
            let prereg = report.preregistered_static_split.as_deref().unwrap_or("");
            println!(
                "  Paired ABBA deltas: adaptive_roofline minus static splits (* = pre-registered primary comparator, n={} rounds):",
                report.rounds
            );
            for label in &ordered_labels {
                if let Some(p) = vs_static.get(*label) {
                    let star = if p.condition == prereg { "*" } else { " " };
                    println!(
                        "   {star}{:<17} dp99={:+.3} ms [{:+.3}, {:+.3}] | dSLA={:+.1}pp [{:+.1}, {:+.1}] | dBG={:+.1}pp [{:+.1}, {:+.1}] | d_eta={:+.2} [{:+.2}, {:+.2}] U/J",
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
    }

    println!("\nSaved full JSON results to: {}", args.output.display());
}
