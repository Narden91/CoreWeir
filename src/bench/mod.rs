//! Steady-state ABBA-interleaved NVIDIA silicon benchmark engine (`sm_120` verified).
//!
//! Controls against laptop GPU measurement confounders and closed-loop metric distortion:
//! 1. **Sub-capacity open-loop fixed-rate urgent arrivals (default):** A deterministic arrival
//!    timestamp vector `(arrival_s, sub_regime)` is pre-registered from the isolated solo baseline
//!    (per sub-regime inside `phase_shift_mixed`) and shared identically across all conditions
//!    (`unpartitioned`, static Green Context splits, and `adaptive_roofline`). Completed urgent
//!    ops record pure GPU-side execution time (`cudaEventElapsedTime`) plus open-loop queueing
//!    delay (`response_ms = queue_delay_ms + gpu_exec_ms`). Uncompleted arrivals still in flight
//!    or queued at `t_end` are NOT censored: they are included with lower-bound latency
//!    `(window_ms - arrival_ms).max(0.0)` in `p50`/`p95`/`p99` and bootstrap CIs, counted as SLA
//!    misses, and reflected in `completion_rate = completed / offered`.
//! 2. **Bounded background ring (`bg_ring_depth = 2`):** Keeps urgent and background streams
//!    overlapping across the full timed window with minimal end-of-window truncation bias.
//! 3. **Tight `CudaEvent::query()` spin-yield polling (`R3-BENCH-01`):** Avoids 1 ms Windows OS
//!    timer sleeps while keeping every kernel timed on the GPU timeline.
//! 4. **Loaded-clock solo baselines & GPU-only clock-normalized SLAs:** Bursts solo kernels
//!    back-to-back after active clock warmup so Dynamic Boost stays in an active P-state.
//!    Compute- and tensor-bound samples clock-normalize ONLY GPU execution time:
//!    `queue_delay_ms + gpu_exec_ms * (trial_sm_clock_mhz / solo_sm_clock_mhz) <= solo_sla_ms`
//!    (never scaling wall-clock `queue_delay_ms` by SM clock). Memory-bandwidth-bound samples
//!    evaluate wall-clock `queue_delay_ms + gpu_exec_ms <= solo_sla_ms` because DRAM latency
//!    tracks memory clock, not SM clock. `phase_shift_mixed` tags every sample with its active
//!    sub-regime and divides sub-regime SLA compliance by offered arrivals in that sub-regime.
//! 5. **Honest reporting & statistical inference:** `eta_cw` (`sla_hits / energy_j`) is always
//!    reported under identical offered arrival rate alongside `bg_throughput`,
//!    `bg_throughput_retention_pct`, and `sla_goodput_per_j` (never interpreted as raw board
//!    power reduction when power stays flat). `urgent_p99_ci95` and `eta_cw_ci95` use a two-stage
//!    round + contiguous-block bootstrap to account for temporal autocorrelation. Paired ABBA
//!    deltas report exact Student-$t_{0.975, n-1}$ 95% confidence intervals vs `"unpartitioned"`
//!    AND (for `phase_shift_mixed`) vs every static Green Context split, highlighting a
//!    pre-registered primary static split (`preregistered_static_split`, widest split in pool).

mod report;
mod stats;
mod trials;
mod types;
mod workloads;

use std::collections::{BTreeMap, BTreeSet};
use std::fs;

use crate::controller::{CanaryPool, GreenContextPool};
use crate::error::Result;
use crate::nvml::NvmlMonitor;
use crate::silicon::SiliconController;

pub use report::format_benchmark_report;
pub use types::{
    BenchConfig, BenchRegime, BenchmarkReport, ConditionSummary, NwaySplitProbeReport,
    PairedAbbaSummary, PairedDeltaStats, SoloBaseline, SubRegimeStats, TrialResult,
    ADAPTIVE_ROOFLINE_LABEL,
};

pub(crate) use workloads::{
    build_arrival_schedule, build_fixed_period_schedule, derive_target_period_ms,
};

use stats::aggregate;
use trials::{
    compose_phase_shift_solo, measure_single_solo, probe_default_3way_split,
    run_adaptive_canary_phase_shift_trial, run_adaptive_phase_shift_trial,
    run_steady_state_trial, TrialEnv,
};
use workloads::RegimeWorkloads;

fn collect_single_solos(
    ctrl: &SiliconController,
    workloads: &mut RegimeWorkloads,
    regimes: &[BenchRegime],
    mon: &NvmlMonitor,
) -> Result<BTreeMap<BenchRegime, SoloBaseline>> {
    let mut need_single = BTreeSet::new();
    for &regime in regimes {
        if regime == BenchRegime::PhaseShiftMixed {
            need_single.insert(BenchRegime::ComputeBoundFma);
            need_single.insert(BenchRegime::MemoryBoundTriad);
        } else {
            need_single.insert(regime);
        }
    }
    let mut single_solos = BTreeMap::new();
    for regime in need_single {
        let sb = measure_single_solo(ctrl, workloads, regime, mon)?;
        single_solos.insert(regime, sb);
    }
    Ok(single_solos)
}

fn build_solos_and_schedules(
    cfg: &BenchConfig,
    single_solos: &BTreeMap<BenchRegime, SoloBaseline>,
) -> (
    BTreeMap<String, SoloBaseline>,
    BTreeMap<BenchRegime, Vec<(f64, BenchRegime)>>,
) {
    let mut solos = BTreeMap::new();
    let mut schedules = BTreeMap::new();
    for &regime in &cfg.regimes {
        let sb = if regime == BenchRegime::PhaseShiftMixed {
            let fma = &single_solos[&BenchRegime::ComputeBoundFma];
            let triad = &single_solos[&BenchRegime::MemoryBoundTriad];
            compose_phase_shift_solo(fma, triad)
        } else {
            single_solos[&regime].clone()
        };
        let sched = if cfg.open_loop {
            build_arrival_schedule(regime, cfg.window_s, &sb)
        } else {
            Vec::new()
        };
        schedules.insert(regime, sched);
        solos.insert(regime.as_str().to_string(), sb);
    }
    (solos, schedules)
}

/// Runs the full steady-state ABBA-interleaved NVIDIA benchmark and writes JSON if configured.
pub fn run_benchmark(cfg: &BenchConfig) -> Result<BenchmarkReport> {
    cfg.validate_runtime()?;

    let ctrl = SiliconController::new(cfg.device_index)?;
    let meta = ctrl.query_meta()?;
    let mon = NvmlMonitor::open_matching_pci(&meta.pci_bus_id, cfg.device_index)?;
    let mut pool = GreenContextPool::new(&ctrl, &cfg.targets)?;

    let needs_gemm = cfg.regimes.contains(&BenchRegime::Fp16Gemm);
    let has_phase_shift = cfg.regimes.contains(&BenchRegime::PhaseShiftMixed);
    let mut canary_pool = if has_phase_shift
        && ctrl.sm_info().min_partition_size > 0
        && ctrl.sm_info().total_sms >= 48
    {
        Some(CanaryPool::new(&ctrl)?)
    } else {
        None
    };

    let mut workloads = RegimeWorkloads::allocate(&ctrl, pool.len(), cfg.seed, needs_gemm)?;
    workloads.warmup_gpu(&ctrl, cfg.warmup_s)?;

    let single_solos = collect_single_solos(&ctrl, &mut workloads, &cfg.regimes, &mon)?;
    let (solos, schedules) = build_solos_and_schedules(cfg, &single_solos);

    let n_pool = pool.len();
    let n_slots = n_pool + usize::from(has_phase_shift);
    let extra_trials = if has_phase_shift { cfg.rounds } else { 0 };
    let mut trials = Vec::with_capacity(cfg.rounds * n_pool * cfg.regimes.len() + extra_trials);

    for rnd in 0..cfg.rounds {
        let forward = rnd % 2 == 0;
        for step in 0..n_slots {
            let slot_idx = if forward { step } else { n_slots - 1 - step };
            if slot_idx == n_pool {
                let solo = &solos[BenchRegime::PhaseShiftMixed.as_str()];
                let sched = &schedules[&BenchRegime::PhaseShiftMixed];
                let mut env = TrialEnv {
                    ctrl: &ctrl,
                    workloads: &mut workloads,
                    round_idx: rnd,
                    solo,
                    schedule: sched,
                    mon: &mon,
                    cfg,
                };
                let tr = if let Some(cpool) = canary_pool.as_ref() {
                    run_adaptive_canary_phase_shift_trial(&mut env, cpool)?
                } else {
                    run_adaptive_phase_shift_trial(&mut env, &pool)?
                };
                trials.push(tr);
            } else {
                for &regime in &cfg.regimes {
                    let solo = &solos[regime.as_str()];
                    let sched = &schedules[&regime];
                    let mut env = TrialEnv {
                        ctrl: &ctrl,
                        workloads: &mut workloads,
                        round_idx: rnd,
                        solo,
                        schedule: sched,
                        mon: &mon,
                        cfg,
                    };
                    trials.push(run_steady_state_trial(&mut env, regime, &pool, slot_idx)?);
                }
            }
        }
    }

    let (summary, paired_abba, paired_abba_vs_static) = aggregate(&trials, &solos, cfg.seed);
    let mut sources_all: Vec<String> = trials.iter().map(|t| t.energy_source.clone()).collect();
    sources_all.sort();
    sources_all.dedup();

    let pool_init_ms = pool.init_ms();
    let pool_labels = pool.labels().to_vec();
    let pool_warnings = pool.warnings().to_vec();
    let preregistered_static_split = pool_labels
        .iter()
        .rev()
        .find(|l| l.as_str() != "unpartitioned")
        .cloned();
    pool.close()?;
    if let Some(mut cpool) = canary_pool.take() {
        cpool.close()?;
    }

    let nway_split_probe = probe_default_3way_split(&ctrl)?;

    let report = BenchmarkReport {
        device: ctrl.sm_info().clone(),
        rounds: cfg.rounds,
        window_s: cfg.window_s,
        bg_ring_depth: cfg.bg_ring_depth.max(1),
        arrival_mode: if cfg.open_loop {
            "open_loop_fixed_rate".to_string()
        } else {
            "closed_loop".to_string()
        },
        pool_init_ms,
        pool_labels,
        pool_warnings,
        energy_sources_observed: sources_all,
        solos,
        summary,
        paired_abba,
        preregistered_static_split,
        paired_abba_vs_static,
        raw_trials: trials,
        nway_split_probe,
    };

    if let Some(out_path) = &cfg.output_path {
        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let json = serde_json::to_string_pretty(&report)?;
        fs::write(out_path, json)?;
    }

    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::_internal::stats::{quantiles_p50_p95_p99, student_t_975};
    use crate::error::CoreWeirError;
    use trials::estimate_sub_window_energy_j;
    use types::{phase_sub_regime, UrgentSample};

    #[allow(clippy::too_many_arguments)]
    fn make_synthetic_trial(
        regime: BenchRegime,
        condition: &str,
        round_idx: usize,
        urgent_sms: i32,
        bg_sms: i32,
        energy_j: f64,
        sla_ms: f64,
        latencies: Vec<f64>,
        bg_throughput: f64,
    ) -> TrialResult {
        let (p50, p95, p99) = quantiles_p50_p95_p99(&latencies);
        let n = latencies.len();
        let samples: Vec<UrgentSample> = latencies
            .iter()
            .map(|&v| UrgentSample {
                response_ms: v,
                gpu_exec_ms: Some(v),
                sub_regime: if regime == BenchRegime::PhaseShiftMixed {
                    BenchRegime::ComputeBoundFma
                } else {
                    regime
                },
                sla_met: v <= sla_ms,
                completed: true,
            })
            .collect();
        let hits = samples.iter().filter(|s| s.sla_met).count();
        TrialResult {
            regime: regime.as_str().to_string(),
            condition: condition.to_string(),
            round_idx,
            urgent_sms,
            background_sms: bg_sms,
            bg_ring_depth: 2,
            n_urgent_samples: n,
            urgent_offered_samples: n,
            urgent_offered_ops_s: (n as f64) / 1.6,
            completion_rate: 1.0,
            urgent_p50_ms: p50,
            urgent_p95_ms: p95,
            urgent_p99_ms: p99,
            urgent_gpu_p50_ms: p50,
            urgent_gpu_p99_ms: p99,
            urgent_p50_kcycles: p50 * 1300.0,
            urgent_p99_kcycles: p99 * 1300.0,
            sla_ms,
            sla_compliance_rate: (hits as f64) / (n as f64),
            urgent_ops_s: (n as f64) / 1.6,
            bg_ops_s: 100.0,
            total_ops_s: (n as f64) / 1.6 + 100.0,
            bg_completed_ops: 160,
            bg_throughput_unit: "TFLOP/s".to_string(),
            bg_throughput,
            duration_s: 1.6,
            energy_j,
            hw_energy_j: Some(energy_j),
            hw_energy_valid: true,
            trap_energy_j: energy_j,
            energy_source: "nvml_hardware_counter".to_string(),
            mean_power_w: energy_j / 1.6,
            power_limit_w: Some(55.0),
            mean_temp_c: 62.0,
            mean_sm_clock_mhz: 1300.0,
            mean_gpu_util_pct: 99.0,
            mean_mem_util_pct: 3.0,
            thermal_throttle_frac: 0.0,
            power_throttle_frac: 0.0,
            eta_cw: (hits as f64) / energy_j,
            raw_goodput_per_j: 20.0,
            sla_goodput_per_j: 18.0,
            goodput_unit: "GFLOP/J".to_string(),
            adaptive_switches: None,
            samples,
        }
    }

    #[test]
    fn bench_config_validate_and_from_cli_args_reject_invalid_inputs() {
        let base = BenchConfig::default();
        assert!(base.validate().is_ok());
        assert!(BenchConfig {
            rounds: 0,
            ..base.clone()
        }
        .validate()
        .is_err());
        assert!(BenchConfig {
            window_s: 0.0,
            ..base.clone()
        }
        .validate()
        .is_err());
        assert!(BenchConfig {
            warmup_s: -0.1,
            ..base.clone()
        }
        .validate()
        .is_err());
        assert!(BenchConfig {
            targets: vec![],
            ..base.clone()
        }
        .validate()
        .is_err());
        assert!(BenchConfig {
            targets: vec![8, 0],
            ..base.clone()
        }
        .validate()
        .is_err());
        assert!(BenchConfig {
            regimes: vec![],
            ..base
        }
        .validate()
        .is_err());
        assert!(BenchConfig::from_cli_args(
            2,
            1.0,
            0.5,
            vec![8, 16],
            &["compute_bound_fma".to_string()],
            42,
            None,
        )
        .is_ok());
        assert!(BenchConfig::from_cli_args(
            2,
            1.0,
            0.5,
            vec![8],
            &["bad_regime".to_string()],
            42,
            None,
        )
        .is_err());
    }

    #[test]
    fn aggregate_pooled_eta_cw_block_bootstrap_cis_and_student_t_intervals() {
        let sla_ms = 0.062;
        let mut solos = BTreeMap::new();
        solos.insert(
            "compute_bound_fma".to_string(),
            SoloBaseline {
                regime: "compute_bound_fma".to_string(),
                solo_p50_ms: 0.020,
                solo_p95_ms: 0.041,
                solo_p99_ms: 0.055,
                sla_ms,
                mean_sm_clock_mhz: 1300.0,
                sla_kcycles: sla_ms * 1300.0,
                target_period_ms: 0.25,
                sub_regime_sla_ms: BTreeMap::new(),
                sub_regime_sla_kcycles: BTreeMap::new(),
                sub_regime_sm_clock_mhz: BTreeMap::new(),
                sub_regime_target_period_ms: BTreeMap::new(),
            },
        );

        let energies_base = [74.0, 77.5, 75.2, 79.0];
        let energies_part = [73.5, 76.0, 78.2, 74.8];
        let mut trials = Vec::new();
        let mut total_part_hits = 0usize;
        let mut total_part_energy = 0.0;

        for rnd in 0..4 {
            let base_lats: Vec<f64> = (0..160)
                .map(|i| 0.055 + ((i + rnd * 3) % 40) as f64 * 0.004)
                .collect();
            let part_lats: Vec<f64> = (0..160)
                .map(|i| 0.020 + ((i + rnd * 5) % 50) as f64 * 0.0012)
                .collect();
            total_part_hits += part_lats.iter().filter(|&&v| v <= sla_ms).count();
            total_part_energy += energies_part[rnd];

            trials.push(make_synthetic_trial(
                BenchRegime::ComputeBoundFma,
                "unpartitioned",
                rnd,
                60,
                60,
                energies_base[rnd],
                sla_ms,
                base_lats,
                12.0,
            ));
            trials.push(make_synthetic_trial(
                BenchRegime::ComputeBoundFma,
                "green_16u_44b",
                rnd,
                16,
                44,
                energies_part[rnd],
                sla_ms,
                part_lats,
                9.6,
            ));
        }

        let (summary, paired, _vs_static) = aggregate(&trials, &solos, 20_261_204);
        let cell_base = &summary["compute_bound_fma"]["unpartitioned"];
        let cell_part = &summary["compute_bound_fma"]["green_16u_44b"];

        let expected_pooled_eta = (total_part_hits as f64) / total_part_energy;
        assert!((cell_part.eta_cw - expected_pooled_eta).abs() < 1e-12);
        assert!((cell_base.bg_throughput_retention_pct.unwrap() - 100.0).abs() < 1e-9);
        assert!((cell_part.bg_throughput_retention_pct.unwrap() - 80.0).abs() < 1e-9);

        for cell in [cell_base, cell_part] {
            assert!(
                cell.eta_cw_ci95[0] <= cell.eta_cw && cell.eta_cw <= cell.eta_cw_ci95[1],
                "eta_cw={} outside ci={:?}",
                cell.eta_cw,
                cell.eta_cw_ci95
            );
            assert!(
                cell.urgent_p99_ci95[0] <= cell.urgent_p99_ms
                    && cell.urgent_p99_ms <= cell.urgent_p99_ci95[1],
                "p99={} outside ci={:?}",
                cell.urgent_p99_ms,
                cell.urgent_p99_ci95
            );
        }

        let p = &paired["compute_bound_fma"]["green_16u_44b"];
        assert_eq!(p.p99_delta_ms.n_rounds, 4);
        assert!(p.p99_delta_ms.median < 0.0);
        assert!(p.eta_cw_delta.median > 0.0);
        assert!(p.sla_compliance_delta.median > 0.0);
        assert!((p.bg_retention_delta.median - (-20.0)).abs() < 1e-9);
        assert!((cell_base.completion_rate - 1.0).abs() < 1e-12);
        let expected_hw = 3.182_446 * p.eta_cw_delta.se;
        assert!((p.eta_cw_delta.ci95_low - (p.eta_cw_delta.mean - expected_hw)).abs() < 1e-9);
        assert!((p.eta_cw_delta.ci95_high - (p.eta_cw_delta.mean + expected_hw)).abs() < 1e-9);
        assert!(student_t_975(60) > 1.999 && student_t_975(60) < 2.002);
    }

    #[test]
    fn phase_shift_sub_regime_sla_static_pairing_and_nway_probe_serde() {
        assert_eq!(
            BenchRegime::parse("phase_shift_mixed").unwrap(),
            BenchRegime::PhaseShiftMixed
        );
        assert_eq!(BenchRegime::PhaseShiftMixed.as_str(), "phase_shift_mixed");

        assert_eq!(
            phase_sub_regime(BenchRegime::PhaseShiftMixed, 0.0, 1.0),
            BenchRegime::ComputeBoundFma
        );
        assert_eq!(
            phase_sub_regime(BenchRegime::PhaseShiftMixed, 0.349, 1.0),
            BenchRegime::ComputeBoundFma
        );
        assert_eq!(
            phase_sub_regime(BenchRegime::PhaseShiftMixed, 0.35, 1.0),
            BenchRegime::MemoryBoundTriad
        );
        assert_eq!(
            phase_sub_regime(BenchRegime::PhaseShiftMixed, 0.649, 1.0),
            BenchRegime::MemoryBoundTriad
        );
        assert_eq!(
            phase_sub_regime(BenchRegime::PhaseShiftMixed, 0.65, 1.0),
            BenchRegime::ComputeBoundFma
        );

        let fma_solo = SoloBaseline {
            regime: "compute_bound_fma".to_string(),
            solo_p50_ms: 0.025,
            solo_p95_ms: 0.040,
            solo_p99_ms: 0.050,
            sla_ms: 0.080,
            mean_sm_clock_mhz: 1500.0,
            sla_kcycles: 120.0,
            target_period_ms: derive_target_period_ms(BenchRegime::ComputeBoundFma, 0.025, 0.040),
            sub_regime_sla_ms: BTreeMap::new(),
            sub_regime_sla_kcycles: BTreeMap::new(),
            sub_regime_sm_clock_mhz: BTreeMap::new(),
            sub_regime_target_period_ms: BTreeMap::new(),
        };
        let triad_solo = SoloBaseline {
            regime: "memory_bound_triad".to_string(),
            solo_p50_ms: 0.040,
            solo_p95_ms: 0.060,
            solo_p99_ms: 0.075,
            sla_ms: 0.100,
            mean_sm_clock_mhz: 1500.0,
            sla_kcycles: 150.0,
            target_period_ms: derive_target_period_ms(BenchRegime::MemoryBoundTriad, 0.040, 0.060),
            sub_regime_sla_ms: BTreeMap::new(),
            sub_regime_sla_kcycles: BTreeMap::new(),
            sub_regime_sm_clock_mhz: BTreeMap::new(),
            sub_regime_target_period_ms: BTreeMap::new(),
        };
        assert!((fma_solo.target_period_ms - 0.25).abs() < 1e-12);
        assert!((triad_solo.target_period_ms - 2.5).abs() < 1e-12);
        assert!((derive_target_period_ms(BenchRegime::Fp16Gemm, 0.2, 0.3) - 3.5).abs() < 1e-12);

        let mixed_solo = compose_phase_shift_solo(&fma_solo, &triad_solo);
        let sched = build_arrival_schedule(BenchRegime::PhaseShiftMixed, 1.0, &mixed_solo);
        assert!(sched.windows(2).all(|w| w[0].0 < w[1].0));
        let n_fma_sched = sched
            .iter()
            .filter(|&&(_, r)| r == BenchRegime::ComputeBoundFma)
            .count();
        let n_triad_sched = sched
            .iter()
            .filter(|&&(_, r)| r == BenchRegime::MemoryBoundTriad)
            .count();
        assert_eq!(n_fma_sched, 2000);
        assert_eq!(n_triad_sched, 120);

        assert!(mixed_solo.sample_meets_sla(BenchRegime::ComputeBoundFma, 0.0, 0.120, 1000.0));
        assert!(!mixed_solo.sample_meets_sla(BenchRegime::ComputeBoundFma, 0.010, 0.120, 1000.0));
        assert!(mixed_solo.sample_meets_sla(BenchRegime::ComputeBoundFma, 0.050, 0.025, 1800.0));
        assert!(!mixed_solo.sample_meets_sla(BenchRegime::MemoryBoundTriad, 0.0, 0.120, 1000.0));
        assert!(mixed_solo.sample_meets_sla(BenchRegime::MemoryBoundTriad, 0.020, 0.080, 1800.0));

        let mut solos = BTreeMap::new();
        solos.insert("phase_shift_mixed".to_string(), mixed_solo);
        let mut trials = Vec::new();
        for rnd in 0..3 {
            let mut base = make_synthetic_trial(
                BenchRegime::PhaseShiftMixed,
                "unpartitioned",
                rnd,
                60,
                60,
                80.0,
                0.080,
                vec![0.10, 0.12, 0.07, 0.11],
                2000.0,
            );
            base.samples.push(UrgentSample {
                response_ms: 500.0,
                gpu_exec_ms: None,
                sub_regime: BenchRegime::ComputeBoundFma,
                sla_met: false,
                completed: false,
            });
            base.urgent_offered_samples = 5;
            base.completion_rate = 0.8;
            base.sla_compliance_rate = 0.2;
            base.urgent_p99_ms = 500.0;
            trials.push(base);

            trials.push(make_synthetic_trial(
                BenchRegime::PhaseShiftMixed,
                "green_24u_36b",
                rnd,
                24,
                36,
                79.0,
                0.080,
                vec![0.05, 0.06, 0.07, 0.06],
                1500.0,
            ));
            let mut adapt = make_synthetic_trial(
                BenchRegime::PhaseShiftMixed,
                ADAPTIVE_ROOFLINE_LABEL,
                rnd,
                20,
                40,
                78.0,
                0.080,
                vec![0.04, 0.05, 0.06, 0.05],
                1750.0,
            );
            adapt.samples[2].sub_regime = BenchRegime::MemoryBoundTriad;
            adapt.adaptive_switches = Some(2 + rnd);
            trials.push(adapt);
        }

        let (summary, paired, vs_static) = aggregate(&trials, &solos, 42);
        let base_cell = &summary["phase_shift_mixed"]["unpartitioned"];
        assert!((base_cell.completion_rate - 0.8).abs() < 1e-12);
        assert_eq!(base_cell.total_urgent_samples, 12);
        assert!(base_cell.urgent_p99_ms > 400.0, "uncensored tail must enter p99");
        let base_fma = &base_cell.sub_regime_breakdown["compute_bound_fma"];
        assert_eq!(base_fma.offered, 15);
        assert_eq!(base_fma.completed, 12);
        assert!((base_fma.sla_compliance_rate - 0.2).abs() < 1e-12);

        let adapt_cell = &summary["phase_shift_mixed"][ADAPTIVE_ROOFLINE_LABEL];
        assert_eq!(adapt_cell.adaptive_switches_median, Some(3.0));
        assert!(adapt_cell
            .sub_regime_breakdown
            .contains_key("compute_bound_fma"));
        assert!(adapt_cell
            .sub_regime_breakdown
            .contains_key("memory_bound_triad"));
        assert!(paired["phase_shift_mixed"].contains_key(ADAPTIVE_ROOFLINE_LABEL));
        assert!(vs_static["phase_shift_mixed"].contains_key("green_24u_36b"));
        let p_vs = &vs_static["phase_shift_mixed"]["green_24u_36b"];
        assert_eq!(p_vs.p99_delta_ms.n_rounds, 3);
        assert!(p_vs.p99_delta_ms.ci95_low <= p_vs.p99_delta_ms.mean);
        assert!(p_vs.p99_delta_ms.mean <= p_vs.p99_delta_ms.ci95_high);
        assert!((p_vs.bg_retention_delta.median - 12.5).abs() < 1e-9);
        assert!((p_vs.sla_compliance_delta.median - 0.0).abs() < 1e-9);

        assert!(
            (estimate_sub_window_energy_j(
                Some(u64::MAX - 499),
                Some(500),
                Some(50.0),
                Some(50.0),
                0.1
            )
            .unwrap()
                - 1.0)
                .abs()
                < 1e-6
        );
        assert!(
            (estimate_sub_window_energy_j(Some(10_000), Some(10_000), Some(60.0), Some(80.0), 0.1)
                .unwrap()
                - 7.0)
                .abs()
                < 1e-9
        );
        assert!(matches!(
            estimate_sub_window_energy_j(None, None, None, None, 0.1),
            Err(CoreWeirError::Nvml(_))
        ));

        let probe = NwaySplitProbeReport {
            requested_sms: vec![8, 8, 44],
            actual_sms: vec![8, 8, 44],
            observed_smid_counts: vec![8, 8, 44],
            pairwise_disjoint: true,
            exact_sm_coverage: true,
            probe_ms: 4.2,
        };
        let encoded = serde_json::to_string(&probe).unwrap();
        let decoded: NwaySplitProbeReport = serde_json::from_str(&encoded).unwrap();
        assert_eq!(probe, decoded);
    }
}
