//! CLI runner for the steady-state ABBA-interleaved silicon benchmark.

use std::path::PathBuf;

use clap::Parser;
use coreweir::bench::{format_benchmark_report, run_benchmark, BenchConfig, BenchRegime};

#[derive(Debug, Parser)]
#[command(
    name = "bench_rtx5080",
    about = "Steady-state open-loop ABBA silicon benchmark"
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

    print!("{}", format_benchmark_report(&report));
    println!("\nSaved full JSON results to: {}", args.output.display());
}
