//! CLI runner for the steady-state ABBA-interleaved silicon benchmark.

use std::path::PathBuf;
use std::process::ExitCode;

use clap::Parser;
use coreweir::bench::{format_benchmark_report, run_benchmark, BenchConfig, BenchRegime};

#[derive(Debug, Parser)]
#[command(
    name = "bench_rtx5080",
    version,
    about = "Steady-state open-loop ABBA silicon benchmark (standalone equivalent of `coreweir bench`)",
    long_about = "Standalone runner for the steady-state open-loop ABBA-interleaved silicon\nbenchmark (equivalent to `coreweir bench`; runs under default zero-nvcc driver or `--features full`).\nCompares unpartitioned execution, static Green Context SM splits, and the\nadaptive roofline controller across compute, memory, GEMM, and phase-shift regimes.",
    after_help = "Examples:\n  cargo run --release --bin bench_rtx5080 -- --rounds 4 --window-s 1.6\n  cargo run --release --features full --bin bench_rtx5080 -- --targets 8,16,24 --regimes phase_shift_mixed"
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

fn validate_args(args: &Args) -> Result<(), String> {
    if args.rounds == 0 {
        return Err("--rounds must be >= 1 (got 0)".to_string());
    }
    if !args.window_s.is_finite() || args.window_s <= 0.0 {
        return Err(format!(
            "--window-s must be a finite number > 0 (got {})",
            args.window_s
        ));
    }
    if !args.warmup_s.is_finite() || args.warmup_s < 0.0 {
        return Err(format!(
            "--warmup-s must be a finite number >= 0 (got {})",
            args.warmup_s
        ));
    }
    if args.targets.is_empty() || args.targets.iter().any(|&t| t <= 0) {
        return Err("--targets must be non-empty with all values > 0".to_string());
    }
    if args.regimes.is_empty() {
        return Err("--regimes must contain at least one regime".to_string());
    }
    Ok(())
}

fn main() -> ExitCode {
    let args = Args::parse();
    if let Err(msg) = validate_args(&args) {
        eprintln!("Argument error: {msg}");
        return ExitCode::from(2);
    }
    let regimes = match args
        .regimes
        .iter()
        .map(|s| BenchRegime::parse(s))
        .collect::<Result<Vec<_>, _>>()
    {
        Ok(r) => r,
        Err(e) => {
            eprintln!("Argument error: {e}");
            return ExitCode::from(2);
        }
    };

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

    let report = match run_benchmark(&cfg) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("Benchmark failed: {e}");
            return ExitCode::FAILURE;
        }
    };

    print!("{}", format_benchmark_report(&report));
    println!("\nSaved full JSON results to: {}", args.output.display());
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_and_validate_defaults() {
        let args = Args::try_parse_from(["bench_rtx5080"]).unwrap();
        assert_eq!(args.rounds, 4);
        assert!(validate_args(&args).is_ok());

        let bad_rounds = Args::try_parse_from(["bench_rtx5080", "--rounds", "0"]).unwrap();
        assert!(validate_args(&bad_rounds).is_err());

        let bad_targets = Args::try_parse_from(["bench_rtx5080", "--targets", "0,8"]).unwrap();
        assert!(validate_args(&bad_targets).is_err());

        let bad_win = Args::try_parse_from(["bench_rtx5080", "--window-s=-1.0"]).unwrap();
        assert!(validate_args(&bad_win).is_err());

        let bad_warm = Args::try_parse_from(["bench_rtx5080", "--warmup-s=-0.5"]).unwrap();
        assert!(validate_args(&bad_warm).is_err());

        assert!(validate_args(&Args {
            targets: vec![],
            ..Args::try_parse_from(["bench_rtx5080"]).unwrap()
        })
        .is_err());
        assert!(validate_args(&Args {
            regimes: vec![],
            ..Args::try_parse_from(["bench_rtx5080"]).unwrap()
        })
        .is_err());
    }
}
