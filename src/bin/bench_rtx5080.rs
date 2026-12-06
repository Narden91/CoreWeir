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

    /// Benchmark regimes (comma-separated: compute_bound_fma,memory_bound_triad,fp16_gemm).
    #[arg(
        long,
        value_delimiter = ',',
        default_values_t = vec![
            "compute_bound_fma".to_string(),
            "memory_bound_triad".to_string(),
            "fp16_gemm".to_string()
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
        "SM Partition Constraints: min={} SMs, coscheduled_alignment={} SMs | bg_ring_depth={}",
        report.device.min_partition_size,
        report.device.coscheduled_alignment,
        report.bg_ring_depth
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

    println!("\n=== RTX 5080 Steady-State Silicon Benchmark (ABBA rounds = {}) ===", report.rounds);
    for (regime, conds) in &report.summary {
        let sb = &report.solos[regime];
        println!(
            "\n[{regime}] (solo p50={:.3} ms, solo p99={:.3} ms, SLA={:.3} ms, SM={:.0} MHz)",
            sb.solo_p50_ms, sb.solo_p99_ms, sb.sla_ms, sb.mean_sm_clock_mhz
        );
        let header = format!(
            "{:<16} {:>7} {:>6} {:>8} {:>8} {:>9} {:>9} {:>6} {:>9} {:>12} {:>6} {:>5} {:>5} {:>10}",
            "Condition",
            "SM(U/B)",
            "N",
            "p50(ms)",
            "p99(ms)",
            "p50kCyc",
            "p99kCyc",
            "SLA%",
            "U op/s",
            "BG Rate",
            "P(W)",
            "SM",
            "Mem%",
            "Eta_CW(U/J)"
        );
        println!("{header}");
        println!("{}", "-".repeat(header.len()));
        for label in &report.pool_labels {
            if let Some(m) = conds.get(label) {
                let sm_str = format!("{}/{}", m.urgent_sms, m.background_sms);
                let bg_str = format!("{:.2} {}", m.bg_throughput, m.bg_throughput_unit);
                println!(
                    "{:<16} {:>7} {:>6} {:>8.3} {:>8.3} {:>9.0} {:>9.0} {:>5.1}% {:>9.1} {:>12} {:>6.1} {:>5.0} {:>4.0}% {:>10.2}",
                    label,
                    sm_str,
                    m.total_urgent_samples,
                    m.urgent_p50_ms,
                    m.urgent_p99_ms,
                    m.urgent_p50_kcycles,
                    m.urgent_p99_kcycles,
                    100.0 * m.sla_compliance_rate,
                    m.urgent_ops_s,
                    bg_str,
                    m.mean_power_w,
                    m.mean_sm_clock_mhz,
                    m.mean_mem_util_pct,
                    m.eta_cw
                );
            }
        }

        if let Some(paired) = report.paired_abba.get(regime) {
            println!("  Paired ABBA deltas vs unpartitioned (median / mean +/- SE across rounds):");
            for label in &report.pool_labels {
                if let Some(p) = paired.get(label) {
                    println!(
                        "    {:<15} dp50={:+.3} ms ({:+.3}+/-{:.3}) | dp99={:+.3} ms ({:+.3}+/-{:.3}) | p99_cyc_ratio={:.3}x | d_eta={:+.2} U/J",
                        p.condition,
                        p.p50_delta_ms.median,
                        p.p50_delta_ms.mean,
                        p.p50_delta_ms.se,
                        p.p99_delta_ms.median,
                        p.p99_delta_ms.mean,
                        p.p99_delta_ms.se,
                        p.p99_kcycles_ratio.median,
                        p.eta_cw_delta.median
                    );
                }
            }
        }
    }

    println!("\nSaved full JSON results to: {}", args.output.display());
}
