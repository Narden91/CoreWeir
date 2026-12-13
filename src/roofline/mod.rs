//! Online roofline workload regime classifier and primal-dual $\eta_{\mathrm{CW}}$ controller.
//!
//! Operates over any [`GpuPartitionBackend`](crate::backend::GpuPartitionBackend)
//! (native CUDA Green Contexts or CUDA Stream Priorities) and also exposes a pure-Rust slice
//! interface ([`RooflineEtaController::observe_profiles`]) with $O(1)$ profile switching, a
//! reusable `p95`/`p99` quantile scratch buffer, and a bounded decision ring.
//!
//! ### Mathematical Formulation
//! At each control window $t$, given urgent tail latency $p95_t$, target $\mathrm{SLA}$,
//! SLA-compliant urgent completions $U_t^{\mathrm{ok}}$, and window energy $E_t \ge 10^{-3}\,\mathrm{J}$:
//!
//! $$\eta_{\mathrm{CW},t} = \frac{U_t^{\mathrm{ok}}}{E_t}$$
//!
//! The controller updates the dual SLA shadow price $\lambda_t \ge 0$ via projected subgradient
//! ascent:
//!
//! $$\lambda_{t+1} = \mathrm{clip}\!\left(\lambda_t + \alpha_{\mathrm{dual}} \cdot \frac{p95_t - \mathrm{SLA}}{\mathrm{SLA}},\; 0,\; \lambda_{\max}\right)$$
//!
//! and evaluates each candidate partition profile $i$ observed in the current `regime_epoch` via
//! its empirical EWMA Lagrangian utility
//!
//! $$J_i = \widehat{\eta}_{\mathrm{CW}}(i) - \lambda_t \cdot S_{\eta,t} \cdot \max\!\left(0,\; \frac{\widehat{p95}_i}{\mathrm{SLA}} - 1\right) + \beta_{\mathrm{ucb},i}$$
//!
//! where $S_{\eta,t}$ is a decaying scale reference ($\max(1, 0.98 S_{\eta,t-1}, \eta_{\mathrm{CW},t})$)
//! ensuring dimensional homogeneity across micro-kernels and large GEMM batches, and
//! $\beta_{\mathrm{ucb},i}$ is a bounded staleness exploration bonus applied to SLA-safe profiles.
//!
//! ### Cross-Regime Epoch Isolation & Safety Guards
//! - **Regime epochs:** Confirmed transitions in [`WorkloadRegime`] increment `regime_epoch`,
//!   invalidating stale cross-regime `ProfileStats` and resetting classifier baselines and SM
//!   elasticity so high-contention compute baselines never mask memory-bandwidth regressions.
//! - **Active unpartitioned probe (`probe_unpart`):** When `MemoryBandwidthBound` is confirmed while
//!   operating on a partitioned slice and profile `0` is stale in the current epoch, the controller
//!   executes a one-window probe of profile `0` to measure the true unpartitioned baseline directly.
//! - **Thermal safety barrier:** Immediate fallback to profile `0` when thermally throttled or
//!   below `min_thermal_headroom_c`.
//! - **Memory-bandwidth contention rollback:** Immediate rollback to profile `0` and blocking
//!   narrow slices for `mem_block_steps` when `MemoryBandwidthBound` regresses normalized cycles.
//! - **Hysteresis + severe-breach bypass:** `p95 > severe_breach_mult * sla_ms` bypasses cooldown.
//! - **Dynamic power-cap advisor:** Trims board power cap by `5-10%` above `min_power_w` on
//!   sustained latency slack and restores nominal cap immediately on `p95 > 0.90 * sla_ms`.

mod cbf;
mod classifier;
mod controller;

pub use cbf::{CbfAction, CbfAdmissionGate, CbfDecision};
pub use classifier::{RegimeClassifier, WorkloadRegime};
pub use controller::{
    RooflineConfig, RooflineDecision, RooflineEtaController, RooflineObservation,
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{PartitionCapability, PartitionProfile};
    use crate::nvml::{decode_throttle_reasons, GpuSnapshot, THERMAL_THROTTLE_MASK};

    fn test_profiles() -> Vec<PartitionProfile> {
        vec![
            PartitionProfile {
                index: 0,
                label: "unpartitioned".to_string(),
                compute_units_per_class: vec![60, 60],
                urgent_units: 60,
                background_units: 60,
                is_partitioned: false,
                capability: PartitionCapability::HardwareGreenContext,
                urgent_stream: 0,
                background_stream: 0,
            },
            PartitionProfile {
                index: 1,
                label: "green_8u_52b".to_string(),
                compute_units_per_class: vec![8, 52],
                urgent_units: 8,
                background_units: 52,
                is_partitioned: true,
                capability: PartitionCapability::HardwareGreenContext,
                urgent_stream: 0,
                background_stream: 0,
            },
            PartitionProfile {
                index: 2,
                label: "green_16u_44b".to_string(),
                compute_units_per_class: vec![16, 44],
                urgent_units: 16,
                background_units: 44,
                is_partitioned: true,
                capability: PartitionCapability::HardwareGreenContext,
                urgent_stream: 0,
                background_stream: 0,
            },
            PartitionProfile {
                index: 3,
                label: "green_24u_36b".to_string(),
                compute_units_per_class: vec![24, 36],
                urgent_units: 24,
                background_units: 36,
                is_partitioned: true,
                capability: PartitionCapability::HardwareGreenContext,
                urgent_stream: 0,
                background_stream: 0,
            },
        ]
    }

    fn snap_with(
        temp_c: u32,
        temp_slowdown_c: Option<u32>,
        gpu_util_pct: Option<u32>,
        mem_util_pct: Option<u32>,
        power_w: Option<f64>,
        power_limit_w: Option<f64>,
        sm_clock_mhz: Option<u32>,
        throttle_mask: u64,
    ) -> GpuSnapshot {
        GpuSnapshot {
            power_w,
            power_limit_w,
            temp_c: Some(temp_c),
            temp_slowdown_c,
            sm_clock_mhz,
            mem_clock_mhz: Some(14001),
            gpu_util_pct,
            mem_util_pct,
            throttle_mask: Some(throttle_mask),
            throttle_labels: decode_throttle_reasons(throttle_mask),
            ..GpuSnapshot::default()
        }
    }

    #[test]
    fn regime_classifier_separates_compute_tensor_membw_and_idle() {
        let mut clf = RegimeClassifier::new(0.6);
        let idle_snap =
            snap_with(48, Some(87), Some(3), Some(2), Some(20.0), Some(150.0), Some(1000), 0);
        assert_eq!(
            clf.observe(60, false, 0.0, 0.5, &idle_snap, 60, 5.0, 6),
            WorkloadRegime::Idle
        );

        let mut clf_comp = RegimeClassifier::new(0.8);
        let comp_snap = snap_with(
            62,
            Some(87),
            Some(94),
            Some(18),
            Some(115.0),
            Some(150.0),
            Some(2100),
            0,
        );
        let _ = clf_comp.observe(8, true, 2000.0, 500.0, &comp_snap, 60, 5.0, 6);
        let reg = clf_comp.observe(16, true, 1100.0, 900.0, &comp_snap, 60, 5.0, 6);
        assert_eq!(reg, WorkloadRegime::ComputeBound);
        assert!(clf_comp.sm_elasticity() > 0.5);

        let mut clf_tensor = RegimeClassifier::new(0.8);
        let tensor_snap = snap_with(
            66,
            Some(87),
            Some(96),
            Some(39),
            Some(144.0),
            Some(150.0),
            Some(2100),
            0,
        );
        let _ = clf_tensor.observe(8, true, 3000.0, 400.0, &tensor_snap, 60, 5.0, 6);
        let reg_t = clf_tensor.observe(16, true, 1750.0, 700.0, &tensor_snap, 60, 5.0, 6);
        assert_eq!(reg_t, WorkloadRegime::TensorBound);

        let mut clf_mem = RegimeClassifier::new(0.8);
        let mem_snap = snap_with(
            64,
            Some(87),
            Some(80),
            Some(78),
            Some(110.0),
            Some(150.0),
            Some(2100),
            0,
        );
        let _ = clf_mem.observe(8, true, 3200.0, 300.0, &mem_snap, 60, 5.0, 6);
        let reg_m = clf_mem.observe(16, true, 3150.0, 305.0, &mem_snap, 60, 5.0, 6);
        assert_eq!(reg_m, WorkloadRegime::MemoryBandwidthBound);
        assert!(clf_mem.sm_elasticity() < 0.15);
    }

    #[test]
    fn missing_util_and_clock_sensors_do_not_inject_magic_constants() {
        let mut clf = RegimeClassifier::new(0.5);
        let first_missing = GpuSnapshot {
            power_w: Some(45.0),
            power_limit_w: Some(80.0),
            temp_c: Some(58),
            ..GpuSnapshot::default()
        };
        let r0 = clf.observe(60, false, 500.0, 200.0, &first_missing, 60, 5.0, 6);
        assert_eq!(clf.ewma_gpu_util_pct(), 0.0);
        assert_eq!(clf.ewma_mem_util_pct(), 0.0);
        assert_eq!(r0, WorkloadRegime::Mixed);

        let real_snap =
            snap_with(60, Some(87), Some(92), Some(30), Some(65.0), Some(80.0), Some(2200), 0);
        let _ = clf.observe(16, true, 1000.0, 400.0, &real_snap, 60, 5.0, 6);
        assert!((clf.ewma_gpu_util_pct() - 92.0).abs() < 1e-9);
        assert!((clf.ewma_mem_util_pct() - 30.0).abs() < 1e-9);

        let _ = clf.observe(16, true, 1000.0, 400.0, &first_missing, 60, 5.0, 6);
        assert!((clf.ewma_gpu_util_pct() - 92.0).abs() < 1e-9);
        assert!((clf.ewma_mem_util_pct() - 30.0).abs() < 1e-9);

        let profiles = test_profiles();
        let mut ctrl = RooflineEtaController::new(2.0, RooflineConfig::default()).unwrap();
        let lats = [1.0, 1.0, 1.0];
        let obs_clk = RooflineObservation {
            latencies_ms: &lats,
            urgent_ops_completed: 3,
            bg_progress: 10.0,
            energy_j: 10.0,
            duration_s: 0.2,
            snapshot: &real_snap,
        };
        let (_, d1) = ctrl.observe_profiles(&profiles, &obs_clk).unwrap();
        assert!((d1.p95_kcycles - 2200.0).abs() < 1e-6);

        let obs_none_clk = RooflineObservation {
            latencies_ms: &lats,
            urgent_ops_completed: 3,
            bg_progress: 10.0,
            energy_j: 10.0,
            duration_s: 0.2,
            snapshot: &first_missing,
        };
        let (_, d2) = ctrl.observe_profiles(&profiles, &obs_none_clk).unwrap();
        assert!((d2.p95_kcycles - 2200.0).abs() < 1e-6);
    }

    #[test]
    fn compute_to_memory_bw_phase_shift_probes_unpart_and_rolls_back() {
        let profiles = test_profiles();
        let mut ctrl = RooflineEtaController::new(1.55, RooflineConfig::default()).unwrap();

        let comp_snap = snap_with(
            60,
            Some(87),
            Some(94),
            Some(20),
            Some(115.0),
            Some(150.0),
            Some(2100),
            0,
        );
        let mem_snap = snap_with(
            64,
            Some(87),
            Some(84),
            Some(78),
            Some(110.0),
            Some(150.0),
            Some(2100),
            0,
        );

        for _ in 0..4 {
            let lats = if ctrl.active_index() == 0 {
                [2.0, 2.2, 2.5, 2.7]
            } else {
                [0.65, 0.70, 0.72, 0.75]
            };
            let obs = RooflineObservation {
                latencies_ms: &lats,
                urgent_ops_completed: 50,
                bg_progress: 25.0,
                energy_j: 28.0,
                duration_s: 0.25,
                snapshot: &comp_snap,
            };
            let _ = ctrl.observe_profiles(&profiles, &obs).unwrap();
        }
        let epoch_compute = ctrl.regime_epoch();
        assert!(ctrl.active_index() > 0, "must be partitioned after ComputeBound");

        let mut saw_probe_or_rollback = false;
        for _ in 0..6 {
            let lats = if ctrl.active_index() == 0 {
                [1.35, 1.38, 1.40, 1.42]
            } else {
                [1.75, 1.80, 1.85, 1.90]
            };
            let obs = RooflineObservation {
                latencies_ms: &lats,
                urgent_ops_completed: 45,
                bg_progress: 20.0,
                energy_j: 27.0,
                duration_s: 0.25,
                snapshot: &mem_snap,
            };
            let (_, dec) = ctrl.observe_profiles(&profiles, &obs).unwrap();
            if dec.action == "probe_unpart" || dec.action == "rollback_mem_bound" {
                saw_probe_or_rollback = true;
            }
        }
        assert!(
            ctrl.regime_epoch() > epoch_compute,
            "confirmed regime shift must advance regime_epoch"
        );
        assert!(
            saw_probe_or_rollback,
            "expected probe_unpart or rollback_mem_bound on ComputeBound -> MemoryBandwidthBound shift"
        );
        assert_eq!(
            ctrl.active_index(),
            0,
            "controller must return to unpartitioned (index 0) during MemoryBandwidthBound"
        );
    }

    #[test]
    fn primal_dual_controller_isolates_compute_and_trims_power_on_slack() {
        let profiles = test_profiles();
        let mut ctrl = RooflineEtaController::new(1.80, RooflineConfig::default()).unwrap();
        let snap = snap_with(
            62,
            Some(87),
            Some(92),
            Some(20),
            Some(120.0),
            Some(150.0),
            Some(2100),
            0,
        );

        let mut initial_eta = 0.0;
        let mut final_eta = 0.0;
        let mut trimmed_cap = None;

        for step in 0..10 {
            let (lats, ops, energy) = if ctrl.active_index() == 0 {
                ([2.5, 2.7, 2.8, 3.0], 10, 32.0)
            } else {
                ([0.75, 0.80, 0.82, 0.85], 50, 26.0)
            };
            let obs = RooflineObservation {
                latencies_ms: &lats,
                urgent_ops_completed: ops,
                bg_progress: 25.0,
                energy_j: energy,
                duration_s: 0.25,
                snapshot: &snap,
            };
            let (_, dec) = ctrl.observe_profiles(&profiles, &obs).unwrap();
            if step == 0 {
                initial_eta = dec.eta_cw;
                assert_eq!(dec.action, "step_up");
            }
            if step == 9 {
                final_eta = dec.eta_cw;
                trimmed_cap = dec.recommended_power_cap_w;
            }
        }

        assert!(ctrl.active_index() > 0, "expected isolated partition");
        assert!(final_eta > initial_eta * 1.2);
        assert!(
            trimmed_cap.is_some_and(|w| w < 150.0 && w >= 85.0),
            "expected power cap trim below 150 W, got {trimmed_cap:?}"
        );

        let high_lats = [1.68, 1.70, 1.72, 1.74];
        let restore_obs = RooflineObservation {
            latencies_ms: &high_lats,
            urgent_ops_completed: 4,
            bg_progress: 20.0,
            energy_j: 30.0,
            duration_s: 0.25,
            snapshot: &snap,
        };
        let (_, restore_dec) = ctrl.observe_profiles(&profiles, &restore_obs).unwrap();
        assert_eq!(restore_dec.recommended_power_cap_w, Some(150.0));
    }

    #[test]
    fn memory_bandwidth_rollback_and_thermal_barrier_override() {
        let profiles = test_profiles();
        let mut ctrl = RooflineEtaController::new(1.30, RooflineConfig::default()).unwrap();
        let mem_snap = snap_with(
            64,
            Some(87),
            Some(82),
            Some(80),
            Some(110.0),
            Some(150.0),
            Some(2100),
            0,
        );

        let base_lats = [1.35, 1.38, 1.40, 1.42];
        let narrow_lats = [1.80, 1.85, 1.90, 1.95];
        let mut saw_rollback = false;
        for _ in 0..6 {
            let lats = if ctrl.active_index() == 0 {
                &base_lats
            } else {
                &narrow_lats
            };
            let obs = RooflineObservation {
                latencies_ms: lats,
                urgent_ops_completed: 4,
                bg_progress: 10.0,
                energy_j: 25.0,
                duration_s: 0.25,
                snapshot: &mem_snap,
            };
            let (_, dec) = ctrl.observe_profiles(&profiles, &obs).unwrap();
            if dec.action == "rollback_mem_bound" {
                saw_rollback = true;
                assert_eq!(ctrl.active_index(), 0);
                break;
            }
        }
        assert!(saw_rollback, "expected rollback_mem_bound on MemoryBandwidthBound");

        ctrl.sync_active_index(2);
        let hot_snap = snap_with(
            85,
            Some(87),
            Some(80),
            Some(20),
            Some(120.0),
            Some(150.0),
            Some(1800),
            THERMAL_THROTTLE_MASK,
        );
        let lats = [0.55, 0.58, 0.60, 0.62];
        let obs = RooflineObservation {
            latencies_ms: &lats,
            urgent_ops_completed: 4,
            bg_progress: 10.0,
            energy_j: 25.0,
            duration_s: 0.25,
            snapshot: &hot_snap,
        };
        let (_, dec) = ctrl.observe_profiles(&profiles, &obs).unwrap();
        assert_eq!(dec.action, "thermal_fallback");
        assert_eq!(dec.recommended_power_cap_w, Some(150.0));
        assert_eq!(ctrl.active_index(), 0);
    }

    #[test]
    fn near_zero_energy_skips_scale_blowup_and_reuses_scratch() {
        let profiles = test_profiles();
        let cfg = RooflineConfig {
            history_cap: 8,
            ..RooflineConfig::default()
        };
        let mut ctrl = RooflineEtaController::new(1.50, cfg).unwrap();

        let samples: Vec<f64> = (1..=101).map(|i| (i as f64) * 0.01).collect();
        let (p95, p99) = ctrl.compute_p95_p99(&samples).unwrap();
        assert!((p95 - 0.96).abs() < 1e-12);
        assert!((p99 - 1.00).abs() < 1e-12);

        let snap =
            snap_with(60, Some(87), Some(90), Some(20), Some(100.0), Some(150.0), Some(2000), 0);
        let scratch_cap_before = ctrl.scratch.capacity();

        let glitch_obs = RooflineObservation {
            latencies_ms: &samples,
            urgent_ops_completed: samples.len() as u64,
            bg_progress: 30.0,
            energy_j: 1e-9,
            duration_s: 0.25,
            snapshot: &snap,
        };
        let _ = ctrl.observe_profiles(&profiles, &glitch_obs).unwrap();
        assert!(ctrl.max_observed_eta_cw <= 1.0);

        for _ in 0..24 {
            let obs = RooflineObservation {
                latencies_ms: &samples,
                urgent_ops_completed: samples.len() as u64,
                bg_progress: 30.0,
                energy_j: 25.0,
                duration_s: 0.25,
                snapshot: &snap,
            };
            let _ = ctrl.observe_profiles(&profiles, &obs).unwrap();
        }
        assert_eq!(ctrl.scratch.capacity(), scratch_cap_before);
        assert_eq!(ctrl.history().len(), 8);
    }

    #[test]
    fn mid_epoch_mem_util_crossing_keeps_consistent_normalization_unit() {
        let profiles = test_profiles();
        let cfg = RooflineConfig {
            confirm_steps: 3,
            ..RooflineConfig::default()
        };
        let mut ctrl = RooflineEtaController::new(2.0, cfg).unwrap();

        let lats_breach = [3.1, 3.2, 3.3, 3.4];
        let snap_low_mem = snap_with(
            60,
            Some(87),
            Some(92),
            Some(25),
            Some(100.0),
            Some(150.0),
            Some(2000),
            0,
        );
        let obs0 = RooflineObservation {
            latencies_ms: &lats_breach,
            urgent_ops_completed: 40,
            bg_progress: 30.0,
            energy_j: 25.0,
            duration_s: 0.25,
            snapshot: &snap_low_mem,
        };
        let (_, dec0) = ctrl.observe_profiles(&profiles, &obs0).unwrap();
        assert_eq!(dec0.action, "step_up");
        let epoch0 = ctrl.regime_epoch();

        let lats_ok = [0.95, 0.98, 1.00, 1.00];
        let snap_transient_mem = GpuSnapshot {
            mem_util_pct: Some(65),
            ..snap_low_mem
        };
        let obs1 = RooflineObservation {
            latencies_ms: &lats_ok,
            urgent_ops_completed: 40,
            bg_progress: 30.0,
            energy_j: 25.0,
            duration_s: 0.25,
            snapshot: &snap_transient_mem,
        };
        let (_, dec1) = ctrl.observe_profiles(&profiles, &obs1).unwrap();
        let action1 = dec1.action.clone();
        let kc1 = dec1.p95_kcycles;
        assert_eq!(ctrl.regime_epoch(), epoch0);
        assert_ne!(action1, "rollback_regression");
        assert!((kc1 - 2000.0).abs() < 20.0);
    }

    #[test]
    fn cbf_admission_gate_triggers_barrier_and_hysteresis_return() {
        let sla_ms = 0.100;
        let mut gate = CbfAdmissionGate::new(sla_ms, 3, 2, 0, 0.5, 4).unwrap();

        gate.observe_exec(0, 0.025);
        assert!((gate.ewma_tau_ms(0).unwrap() - 0.025).abs() < 1e-12);
        let d_ok = gate.evaluate(0, 0, 0.0);
        assert_eq!(d_ok.action, CbfAction::Hold);
        assert_eq!(d_ok.next_idx, 0);
        assert!((d_ok.barrier_h_ms - 0.075).abs() < 1e-12);

        let d_slack = gate.evaluate(0, 0, 0.070);
        assert_eq!(d_slack.action, CbfAction::FallbackSwitch);
        assert_eq!(d_slack.next_idx, 2);

        let d_q = gate.evaluate(0, 4, 0.0);
        assert_eq!(d_q.action, CbfAction::FallbackSwitch);
        assert_eq!(d_q.next_idx, 2);
        assert!(d_q.barrier_h_ms < 0.0);

        gate.observe_exec(0, 0.40);
        let d_spike = gate.evaluate(0, 0, 0.0);
        assert_eq!(d_spike.action, CbfAction::FallbackSwitch);
        assert_eq!(d_spike.next_idx, 2);

        gate.observe_exec(2, 0.30);
        let d_fb_hold = gate.evaluate(2, 0, 0.0);
        assert_eq!(d_fb_hold.action, CbfAction::Hold);
        assert_eq!(d_fb_hold.next_idx, 2);
        assert_eq!(gate.safe_return_streak(), 0);

        for _ in 0..4 {
            gate.observe_exec(2, 0.020);
        }
        assert!(gate.ewma_tau_ms(2).unwrap() <= 0.070);

        assert_eq!(gate.evaluate(2, 0, 0.0).action, CbfAction::Hold);
        assert_eq!(gate.safe_return_streak(), 1);
        assert_eq!(gate.evaluate(2, 1, 0.0).action, CbfAction::Hold);
        assert_eq!(gate.safe_return_streak(), 0);

        for step in 1..=3 {
            let d = gate.evaluate(2, 0, 0.0);
            assert_eq!(d.action, CbfAction::Hold);
            assert_eq!(d.safe_return_streak, step);
        }
        let d_ret = gate.evaluate(2, 0, 0.0);
        assert_eq!(d_ret.action, CbfAction::SafeReturnSwitch);
        assert_eq!(d_ret.next_idx, 0);
        assert_eq!(gate.safe_return_streak(), 0);
        assert!(gate.ewma_tau_ms(0).is_none());
        assert_eq!(gate.evaluate(0, 0, 0.0).action, CbfAction::Hold);
    }

    #[test]
    fn observe_canary_probe_tracks_sm_elasticity_without_unpart_drop() {
        let mut ctrl = RooflineEtaController::new(0.15, RooflineConfig::default()).unwrap();

        let profiles = vec![
            PartitionProfile {
                index: 0,
                label: "canary_8c_8u_44b".to_string(),
                compute_units_per_class: vec![8, 44],
                urgent_units: 8,
                background_units: 44,
                is_partitioned: true,
                capability: PartitionCapability::HardwareGreenContext,
                urgent_stream: 1,
                background_stream: 2,
            },
            PartitionProfile {
                index: 1,
                label: "canary_8c_16u_36b".to_string(),
                compute_units_per_class: vec![16, 36],
                urgent_units: 16,
                background_units: 36,
                is_partitioned: true,
                capability: PartitionCapability::HardwareGreenContext,
                urgent_stream: 3,
                background_stream: 4,
            },
        ];

        let eps_comp = ctrl.observe_canary_probe(0.040, 8, 0.022, 16).unwrap();
        assert!(eps_comp > 0.7, "expected positive compute elasticity, got {eps_comp}");
        assert!(ctrl.classifier().sm_elasticity() > 0.7);

        assert!(ctrl.observe_canary_probe(0.040, 8, 0.040, 8).is_none());

        for _ in 0..8 {
            let eps_mem = ctrl.observe_canary_probe(0.85, 8, 0.83, 16).unwrap();
            assert!(eps_mem < 0.15);
        }
        assert!(ctrl.classifier().sm_elasticity() < 0.15);

        ctrl.sync_active_index(1);
        let mem_snap = snap_with(
            64,
            Some(87),
            Some(85),
            Some(80),
            Some(90.0),
            Some(150.0),
            Some(2000),
            0,
        );
        let lats = [0.75, 0.80, 0.85, 0.90];
        for _ in 0..4 {
            let obs = RooflineObservation {
                latencies_ms: &lats,
                urgent_ops_completed: 4,
                bg_progress: 10.0,
                energy_j: 10.0,
                duration_s: 0.1,
                snapshot: &mem_snap,
            };
            let (_, dec) = ctrl.observe_profiles(&profiles, &obs).unwrap();
            assert_ne!(dec.action, "probe_unpart");
        }
    }

    #[test]
    fn cbf_hard_barrier_fires_on_queue_delay_during_dwell_and_damps_bounce_back() {
        let sla_ms = 1.0;
        let mut gate = CbfAdmissionGate::new(sla_ms, 3, 2, 0, 0.5, 2)
            .unwrap()
            .with_hysteresis(5, 3);

        // Observe healthy fallback latency and trigger SafeReturnSwitch to profile 0 (arming dwell=5).
        gate.observe_exec(2, 0.20);
        assert_eq!(gate.evaluate(2, 0, 0.0).action, CbfAction::Hold);
        let ret = gate.evaluate(2, 0, 0.0);
        assert_eq!(ret.action, CbfAction::SafeReturnSwitch);
        assert_eq!(ret.next_idx, 0);
        assert!(gate.ewma_tau_ms(0).is_none());

        // Immediately after SafeReturnSwitch (dwell active + profile 0 tau None),
        // queue_delay_ms >= sla_ms must still fire 1-step FallbackSwitch (hard barrier).
        let hard = gate.evaluate(0, 0, 1.05);
        assert_eq!(hard.action, CbfAction::FallbackSwitch);
        assert_eq!(hard.next_idx, 2);

        // Bounce-back backoff doubles required confirmations (2 -> 4) after immediate fallback.
        for _ in 0..5 {
            // Drain dwell=5 on fallback profile
            let _ = gate.evaluate(2, 0, 0.0);
        }
        // Now 2 confirmations alone should NOT return (backoff requires 4).
        assert_eq!(gate.evaluate(2, 0, 0.0).action, CbfAction::Hold);
        assert_eq!(gate.evaluate(2, 0, 0.0).action, CbfAction::Hold);
        assert_eq!(gate.evaluate(2, 0, 0.0).action, CbfAction::Hold);
        assert_eq!(gate.evaluate(2, 0, 0.0).action, CbfAction::SafeReturnSwitch);
    }

    #[test]
    fn roofline_empty_latency_windows_do_not_corrupt_dual_or_trim_readonly_laptop_cap() {
        let profiles = test_profiles();
        let mut ctrl = RooflineEtaController::new(1.5, RooflineConfig::default()).unwrap();

        // Locked laptop snapshot: enforced power_limit_w=55 W, default=80 W, management=None.
        let mut laptop_snap = snap_with(
            62,
            Some(87),
            Some(88),
            Some(22),
            Some(48.0),
            Some(55.0),
            Some(2100),
            0,
        );
        laptop_snap.power_default_limit_w = Some(80.0);
        laptop_snap.power_management_limit_w = None;

        // First observe a real breach so dual_lambda rises above 0.
        let breach = [2.2, 2.4, 2.5];
        let obs_breach = RooflineObservation {
            latencies_ms: &breach,
            urgent_ops_completed: 10,
            bg_progress: 10.0,
            energy_j: 12.0,
            duration_s: 0.25,
            snapshot: &laptop_snap,
        };
        let (_, dec0) = ctrl.observe_profiles(&profiles, &obs_breach).unwrap();
        let lambda_after_breach = dec0.dual_lambda;
        assert!(lambda_after_breach > 0.0);
        assert_eq!(
            dec0.recommended_power_cap_w, None,
            "locked laptop VBIOS must not receive power cap writes from observe_profiles"
        );

        // Empty latency windows under active GPU load must NOT decay dual_lambda or trim power cap.
        let empty_obs = RooflineObservation {
            latencies_ms: &[],
            urgent_ops_completed: 0,
            bg_progress: 10.0,
            energy_j: 12.0,
            duration_s: 0.25,
            snapshot: &laptop_snap,
        };
        for _ in 0..4 {
            let (_, dec) = ctrl.observe_profiles(&profiles, &empty_obs).unwrap();
            assert!((dec.dual_lambda - lambda_after_breach).abs() < 1e-9);
            assert_eq!(dec.recommended_power_cap_w, None);
        }
    }
}
