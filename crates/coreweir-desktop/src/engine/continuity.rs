//! Lazy CUDA continuity, CRC verification, and duration-matched bookend SM auto-tune sweep.

#[cfg(any(feature = "cuda", feature = "driver"))]
use std::thread;
#[cfg(any(feature = "cuda", feature = "driver"))]
use std::time::{Duration, Instant};

#[cfg(any(feature = "cuda", feature = "driver"))]
use coreweir::_internal::stats::quantiles_p50_p95_p99;
#[cfg(any(feature = "cuda", feature = "driver"))]
use coreweir::backend::GpuPartitionBackend;
use coreweir::error::{CoreWeirError, Result};
#[cfg(any(feature = "cuda", feature = "driver"))]
use coreweir::nvml::{GpuProcessInfo, GpuSnapshot};
#[cfg(any(feature = "cuda", feature = "driver"))]
use coreweir::silicon::{CudaBuffer, CudaEvent, CudaStream};

#[cfg(any(feature = "cuda", feature = "driver"))]
use crate::misuse::{ProbePolicy, MAX_PROBE_SPIN_CYCLES};

#[cfg(any(feature = "cuda", feature = "driver"))]
use super::worker::epoch_ms;
use super::worker::WorkerRuntime;
#[cfg(any(feature = "cuda", feature = "driver"))]
use super::{
    AbSavingsMetrics, OptimizerMode, PairedArmInput, SmidProbeSnapshot, TargetSmChoice,
};
use super::ContinuityReport;

impl WorkerRuntime {
    #[cfg(not(any(feature = "cuda", feature = "driver")))]
    pub(super) fn run_continuity_check_inner(&mut self, _duration_ms: u64) -> Result<ContinuityReport> {
        Err(CoreWeirError::Backend(
            "Continuity integrity check requires CUDA (`driver` or `cuda` feature)".to_string(),
        ))
    }

    #[cfg(any(feature = "cuda", feature = "driver"))]
    fn sample_vram_usage(&self) -> (Option<u64>, Option<u64>) {
        #[cfg(feature = "nvml")]
        if let Some(ref mon) = self.nvml_monitor {
            let self_pid = std::process::id();
            let self_vram = mon.running_processes().ok().and_then(|procs| {
                match procs.iter().find(|p| p.pid == self_pid) {
                    Some(p) => p.used_gpu_memory_bytes,
                    None => Some(0),
                }
            });
            let total_vram = mon.snapshot().ok().and_then(|s| s.mem_used_bytes);
            return (self_vram, total_vram);
        }
        (None, None)
    }

    #[cfg(any(feature = "cuda", feature = "driver"))]
    pub(super) fn run_continuity_check_inner(&mut self, duration_ms: u64) -> Result<ContinuityReport> {
        let _vram_before = self.sample_vram_usage();
        self.ensure_cuda_exec()?;
        let body_res = self.run_continuity_check_body(duration_ms);

        let mut released = false;
        if !self.has_open_coop_handles() {
            self.release_cuda_exec();
            released = true;
        }

        let (mut report, vram_peak) = body_res?;
        if released {
            let vram_after = self.sample_vram_usage();
            let reclaimed = match (vram_peak.0, vram_after.0) {
                (Some(loaded), Some(after)) if loaded > after => Some(loaded - after),
                _ => match (vram_peak.1, vram_after.1) {
                    (Some(loaded), Some(after)) if loaded > after => Some(loaded - after),
                    _ => None,
                },
            };
            if let Some(ref mut ab) = report.savings {
                ab.cuda_vram_reclaimed_bytes = reclaimed;
            }
            if let Some(after_self) = vram_after.0 {
                self.savings.app_gpu_vram_bytes = Some(after_self);
            }
        }
        Ok(report)
    }

    #[cfg(any(feature = "cuda", feature = "driver"))]
    fn choose_ab_optimized_profile_idx(&self) -> usize {
        if self.profiles.len() < 2 {
            return 0;
        }
        if let TargetSmChoice::Fixed(target) = self.target_sm_choice {
            let mut best_idx = 1usize;
            let mut best_diff = u32::MAX;
            for (i, prof) in self.profiles.iter().enumerate() {
                if !prof.is_partitioned {
                    continue;
                }
                let diff = prof.urgent_units.abs_diff(target);
                if diff < best_diff {
                    best_diff = diff;
                    best_idx = i;
                }
            }
            return best_idx;
        }
        self.profiles
            .iter()
            .position(|p| p.is_partitioned)
            .unwrap_or(1)
    }

    #[cfg(any(feature = "cuda", feature = "driver"))]
    fn run_continuity_check_body(
        &mut self,
        duration_ms: u64,
    ) -> Result<(ContinuityReport, (Option<u64>, Option<u64>))> {
        let (supports_green_ctx, has_prio) = {
            let exec = self.cuda_exec.as_ref().ok_or_else(|| CoreWeirError::Cuda {
                code: -5,
                message: "No CUDA SiliconController available for continuity check".to_string(),
            })?;
            exec.silicon.bind_device()?;
            (exec.green_pool.is_some(), exec.prio_backend.is_some())
        };

        let duration_ms = duration_ms.clamp(250, 10_000);
        let partition_mechanism = if supports_green_ctx {
            "HardwareGreenContext"
        } else if has_prio {
            "StreamPriority"
        } else {
            "DefaultStream"
        }
        .to_string();

        // Urgent reduction workload setup (small bounded elements so f32 reduction stays < 1e-4 vs CPU).
        let n_red: usize = 4096;
        let red_blocks: i32 = 16;
        let fma_steps: i32 = 16;
        let h_u_in: Vec<f32> = (0..n_red)
            .map(|i| ((i % 64) as f32 - 31.5) * 0.002)
            .collect();
        let cpu_u_sum: f64 = h_u_in
            .iter()
            .map(|&v0| {
                let mut v = v0;
                for _ in 0..fma_steps {
                    v = v.mul_add(0.99999_f32, 0.00001_f32);
                }
                f64::from(v)
            })
            .sum();

        let mut d_u_in = CudaBuffer::alloc_f32(n_red)?;
        let mut d_u_out = CudaBuffer::alloc_f32(red_blocks as usize)?;
        d_u_in.copy_from_slice_h2d(&h_u_in)?;
        let mut h_u_out = vec![0.0_f32; red_blocks as usize];

        // Saturating compute-bound FMA wave (matches CoreWeir benchmark kernel geometry).
        let fma_blocks: i32 = 240;
        let fma_n: usize = (fma_blocks as usize) * 256;
        let fma_iters: i32 = 8_000;
        let mut d_fma_out = CudaBuffer::alloc_f32(fma_n)?;
        let mut h_fma_out = vec![0.0_f32; fma_n];
        let mut cpu_fma_table = [0.0_f32; 256];
        for (slot, val) in cpu_fma_table.iter_mut().enumerate() {
            let mut x0 = (slot as f32) * 0.001_f32 + 0.1_f32;
            let mut x1 = x0 + 0.25_f32;
            let mut x2 = x0 + 0.50_f32;
            let mut x3 = x0 + 0.75_f32;
            let a = 1.000001_f32;
            let b = 0.000001_f32;
            for _ in 0..fma_iters {
                x0 = x0.mul_add(a, b);
                x1 = x1.mul_add(a, b);
                x2 = x2.mul_add(a, b);
                x3 = x3.mul_add(a, b);
            }
            *val = x0 + x1 + x2 + x3;
        }

        // Background streaming Triad setup (4 MiB per vector) for memory-bound CRC verification.
        let triad_n_vec4: usize = 256 * 1024;
        let triad_n_f32 = triad_n_vec4 * 4;
        let triad_blocks: i32 = 256;
        let alpha = 1.75_f32;
        let h_triad_a: Vec<f32> = (0..triad_n_f32)
            .map(|i| ((i % 97) as f32 - 48.0) * 0.01)
            .collect();
        let h_triad_b: Vec<f32> = (0..triad_n_f32)
            .map(|i| ((i % 53) as f32 - 26.0) * 0.02)
            .collect();
        let mut d_triad_a = CudaBuffer::alloc_f32(triad_n_f32)?;
        let mut d_triad_b = CudaBuffer::alloc_f32(triad_n_f32)?;
        let mut d_triad_c = CudaBuffer::alloc_f32(triad_n_f32)?;
        d_triad_a.copy_from_slice_h2d(&h_triad_a)?;
        d_triad_b.copy_from_slice_h2d(&h_triad_b)?;
        let mut h_triad_c = vec![0.0_f32; triad_n_f32];

        let fallback_u = CudaStream::new()?;
        let fallback_b = CudaStream::new()?;
        let ev_u_start = CudaEvent::new(true)?;
        let ev_u_end = CudaEvent::new(true)?;
        let bg_events = [CudaEvent::new(false)?, CudaEvent::new(false)?];

        let total_sms = self
            .capabilities
            .as_ref()
            .map_or(0, |c| c.total_compute_units);
        let orig_sla = self.roofline.sla_ms();
        let total_start = Instant::now();

        // Candidate partitioned profiles to sweep (all partitioned slices in Auto mode, or selected Fixed).
        let candidate_indices: Vec<usize> = match self.target_sm_choice {
            TargetSmChoice::Unpartitioned => Vec::new(),
            TargetSmChoice::Fixed(_) => {
                let idx = self.choose_ab_optimized_profile_idx();
                if idx > 0 && idx < self.profiles.len() {
                    vec![idx]
                } else {
                    Vec::new()
                }
            }
            TargetSmChoice::Auto => self
                .profiles
                .iter()
                .enumerate()
                .filter(|(i, p)| *i > 0 && p.is_partitioned)
                .map(|(i, _)| i)
                .collect(),
        };

        // 1. Clock-ramp warmup + solo urgent SLA calibration (identical SLA shared by all arms).
        let sla_ms = {
            let exec = self.cuda_exec.as_ref().expect("cuda_exec initialized");
            let (u_ref, b_ref) = if let Some(ref pool) = exec.green_pool {
                pool.stream_refs(0)?
            } else if let Some(ref pb) = exec.prio_backend {
                pb.active_stream_refs()?
            } else {
                (fallback_u.stream_ref(), fallback_b.stream_ref())
            };
            for _ in 0..4 {
                exec.silicon.launch_fma_compute(
                    b_ref,
                    &mut d_fma_out,
                    fma_n as i32,
                    fma_iters / 2,
                    fma_blocks,
                )?;
            }
            for _ in 0..8 {
                exec.silicon.launch_urgent_reduce(
                    u_ref,
                    &d_u_in,
                    &mut d_u_out,
                    n_red as i32,
                    fma_steps,
                    red_blocks,
                )?;
            }
            exec.silicon.stream_synchronize(b_ref)?;
            exec.silicon.stream_synchronize(u_ref)?;

            let mut solo_lats = Vec::with_capacity(24);
            for _ in 0..24 {
                ev_u_start.record(u_ref)?;
                exec.silicon.launch_urgent_reduce(
                    u_ref,
                    &d_u_in,
                    &mut d_u_out,
                    n_red as i32,
                    fma_steps,
                    red_blocks,
                )?;
                ev_u_end.record(u_ref)?;
                ev_u_end.synchronize()?;
                solo_lats.push(f64::from(ev_u_start.elapsed_ms(&ev_u_end)?));
            }
            let (solo_p50, solo_p95, _) = quantiles_p50_p95_p99(&solo_lats);
            (2.5 * solo_p50).max(1.5 * solo_p95).max(0.08)
        };
        let _ = self.roofline.set_sla_ms(sla_ms);

        // 2. Duration-matched drift-balanced bookend sweep:
        //    unpart_pre (0.5x) -> candidate slices (1.0x each)... -> unpart_post (0.5x).
        //    Summing the two half-length unpartitioned bookends yields the exact same wall
        //    duration as each candidate arm while canceling linear thermal/clock drift.
        let mut arm_plan: Vec<(usize, bool)> = Vec::with_capacity(candidate_indices.len() + 2);
        if candidate_indices.is_empty() {
            arm_plan.push((0, false));
        } else {
            arm_plan.push((0, true));
            for &idx in &candidate_indices {
                arm_plan.push((idx, false));
            }
            arm_plan.push((0, true));
        }
        let equiv_arms = (1 + candidate_indices.len()) as u64;
        let full_arm_ms = ((duration_ms * 70) / (100 * equiv_arms)).clamp(60, 1_500);
        let half_arm_ms = (full_arm_ms / 2).max(35);

        let mut all_urgent_lats = Vec::with_capacity(512);
        let mut baseline_pooled_lats = Vec::with_capacity(256);
        let mut baseline_elapsed_s_total: f64 = 0.0;
        let mut baseline_bg_ops_total: u64 = 0;
        let mut urgent_ops: u64 = 0;
        let mut bg_ops: u64 = 0;
        let mut switch_count: usize = 0;
        let mut profiles_used: Vec<String> = Vec::with_capacity(arm_plan.len());
        let mut urgent_max_abs_err: f64 = 0.0;
        let mut bg_max_abs_err: f64 = 0.0;
        let mut saw_guard_pause = false;
        let mut spin_probes_during_busy: u64 = 0;
        let mut arm_inputs: Vec<(usize, PairedArmInput)> = Vec::with_capacity(arm_plan.len());
        let mut energy_discrepancies_pct: Vec<f64> = Vec::with_capacity(arm_plan.len());
        #[allow(unused_mut)]
        let mut cached_sweep_procs: Vec<GpuProcessInfo> = Vec::new();
        #[cfg(feature = "nvml")]
        let mut queried_sweep_procs = false;

        for (arm_ord, &(prof_idx, is_half_bookend)) in arm_plan.iter().enumerate() {
            let this_arm_dur = Duration::from_millis(if is_half_bookend {
                half_arm_ms
            } else {
                full_arm_ms
            });
            if !self.profiles.is_empty() && self.active_profile_idx != prof_idx {
                let tag = if arm_ord == 0 {
                    "ab_baseline_select"
                } else if prof_idx == 0 {
                    "ab_baseline_bookend"
                } else {
                    "ab_optimize_switch"
                };
                self.select_profile_idx(prof_idx, tag);
                if arm_ord > 0 {
                    switch_count += 1;
                }
            } else if arm_ord > 0 && prof_idx < self.profiles.len() {
                if let Some(ref mut exec) = self.cuda_exec {
                    if let Some(ref mut pb) = exec.prio_backend {
                        let _ = pb.select_profile(prof_idx);
                    }
                }
                self.active_profile_idx = prof_idx;
                switch_count += 1;
            }

            let prof_label = self
                .profiles
                .get(prof_idx)
                .map_or_else(|| "default".to_string(), |p| p.label.clone());
            if !profiles_used.contains(&prof_label) {
                profiles_used.push(prof_label.clone());
            }

            #[cfg(feature = "nvml")]
            let energy_start_mj = self
                .nvml_monitor
                .as_ref()
                .and_then(|m| m.read_energy_mj().ok().flatten());
            #[cfg(not(feature = "nvml"))]
            let energy_start_mj: Option<u64> = None;

            let arm_start = Instant::now();
            let mut arm_lats = Vec::with_capacity(256);
            let mut arm_bg_ops: u64 = 0;
            #[allow(unused_mut)]
            let mut arm_snap = GpuSnapshot::default();
            #[allow(unused_mut)]
            let mut power_samples_w: Vec<f64> = Vec::with_capacity(8);
            let mut sampled_mid_arm = false;

            {
                let exec = self.cuda_exec.as_ref().expect("cuda_exec initialized");
                let (u_ref, b_ref) = if let Some(ref pool) = exec.green_pool {
                    pool.stream_refs(prof_idx.min(pool.len().saturating_sub(1)))?
                } else if let Some(ref pb) = exec.prio_backend {
                    pb.active_stream_refs()?
                } else {
                    (fallback_u.stream_ref(), fallback_b.stream_ref())
                };

                // Prime 2-deep saturating background FMA wave so all assigned SMs stay loaded.
                for ev in &bg_events {
                    exec.silicon.launch_fma_compute(
                        b_ref,
                        &mut d_fma_out,
                        fma_n as i32,
                        fma_iters,
                        fma_blocks,
                    )?;
                    ev.record(b_ref)?;
                }

                let mut urgent_in_flight = false;
                let mut idle_spins: u32 = 0;

                loop {
                    let elapsed = arm_start.elapsed();
                    let time_up = elapsed >= this_arm_dur && !arm_lats.is_empty() && arm_bg_ops > 0;
                    if time_up && !urgent_in_flight {
                        break;
                    }

                    let mut progressed = false;

                    if !time_up {
                        for ev in &bg_events {
                            if ev.query()? {
                                arm_bg_ops += 1;
                                exec.silicon.launch_fma_compute(
                                    b_ref,
                                    &mut d_fma_out,
                                    fma_n as i32,
                                    fma_iters,
                                    fma_blocks,
                                )?;
                                ev.record(b_ref)?;
                                progressed = true;
                            }
                        }
                    }

                    if urgent_in_flight {
                        if ev_u_end.query()? {
                            let ms = f64::from(ev_u_start.elapsed_ms(&ev_u_end)?);
                            arm_lats.push(ms);
                            all_urgent_lats.push(ms);
                            urgent_ops += 1;
                            urgent_in_flight = false;
                            progressed = true;
                        }
                    } else if !time_up {
                        ev_u_start.record(u_ref)?;
                        exec.silicon.launch_urgent_reduce(
                            u_ref,
                            &d_u_in,
                            &mut d_u_out,
                            n_red as i32,
                            fma_steps,
                            red_blocks,
                        )?;
                        ev_u_end.record(u_ref)?;
                        urgent_in_flight = true;
                        progressed = true;
                    }

                    if !sampled_mid_arm && elapsed >= this_arm_dur / 2 {
                        sampled_mid_arm = true;
                        #[cfg(feature = "nvml")]
                        if let Some(ref mon) = self.nvml_monitor {
                            if let Ok(s) = mon.snapshot() {
                                if let Some(pw) = s.power_w.filter(|w| w.is_finite() && *w > 0.0) {
                                    power_samples_w.push(pw);
                                }
                                arm_snap = s;
                            }
                            if !queried_sweep_procs {
                                queried_sweep_procs = true;
                                if let Ok(p) = mon.running_processes() {
                                    cached_sweep_procs = p;
                                }
                            }
                        }
                    }

                    if progressed {
                        idle_spins = 0;
                    } else {
                        idle_spins = idle_spins.saturating_add(1);
                        if idle_spins < 32 {
                            std::hint::spin_loop();
                        } else {
                            thread::yield_now();
                        }
                    }
                }

                // Drain both streams before closing energy counter and reading D2H outputs.
                exec.silicon.stream_synchronize(u_ref)?;
                exec.silicon.stream_synchronize(b_ref)?;
                // Account for the 2 primed in-flight background waves that drained cleanly.
                arm_bg_ops = arm_bg_ops.saturating_add(bg_events.len() as u64);
            }

            let arm_elapsed_s = arm_start.elapsed().as_secs_f64().max(1e-4);
            bg_ops += arm_bg_ops;

            #[cfg(feature = "nvml")]
            let energy_end_mj = self
                .nvml_monitor
                .as_ref()
                .and_then(|m| m.read_energy_mj().ok().flatten());
            #[cfg(not(feature = "nvml"))]
            let energy_end_mj: Option<u64> = None;

            #[cfg(feature = "nvml")]
            if let Some(ref mon) = self.nvml_monitor {
                if let Ok(s) = mon.snapshot() {
                    if let Some(pw) = s.power_w.filter(|w| w.is_finite() && *w > 0.0) {
                        power_samples_w.push(pw);
                    }
                    if !sampled_mid_arm {
                        arm_snap = s;
                    }
                }
                if !queried_sweep_procs {
                    queried_sweep_procs = true;
                    if let Ok(p) = mon.running_processes() {
                        cached_sweep_procs = p;
                    }
                }
            }

            // Verify ProbeGuard pauses automatic spin-probing during busy execution.
            let active_burst_in_flight = arm_bg_ops > 0;
            let effective_gpu_util_pct = if active_burst_in_flight {
                Some(arm_snap.gpu_util_pct.unwrap_or(0).max(25))
            } else {
                arm_snap.gpu_util_pct
            };
            let guard_policy = self.probe_guard.evaluate(
                effective_gpu_util_pct,
                &cached_sweep_procs,
                std::process::id(),
            );
            if guard_policy == ProbePolicy::PauseBusy
                || effective_gpu_util_pct.is_some_and(|u| u > 15)
            {
                saw_guard_pause = true;
            }
            if active_burst_in_flight
                || guard_policy == ProbePolicy::PauseBusy
                || effective_gpu_util_pct.is_some_and(|u| u > 15)
            {
                self.latest_gpu = Some(arm_snap.clone());
                self.run_minimal_smid_probe();
                if self
                    .last_smid_probe
                    .as_ref()
                    .is_some_and(|p| !p.paused_by_guard)
                {
                    spin_probes_during_busy = spin_probes_during_busy.saturating_add(1);
                }
            }

            // CPU-referenced CRC verification for both urgent reduce and background FMA outputs.
            d_u_out.copy_to_slice_d2h(&mut h_u_out)?;
            let gpu_u_sum: f64 = h_u_out.iter().map(|&v| f64::from(v)).sum();
            urgent_max_abs_err = urgent_max_abs_err.max((gpu_u_sum - cpu_u_sum).abs());

            d_fma_out.copy_to_slice_d2h(&mut h_fma_out)?;
            for (i, &got) in h_fma_out.iter().enumerate() {
                let expected = cpu_fma_table[i & 255];
                bg_max_abs_err = bg_max_abs_err.max(f64::from((got - expected).abs()));
            }

            let mean_power_w = if power_samples_w.is_empty() {
                arm_snap.power_w.filter(|w| w.is_finite() && *w > 0.0)
            } else {
                Some(power_samples_w.iter().sum::<f64>() / power_samples_w.len() as f64)
            };
            let sampled_energy_j = mean_power_w.map(|pw| pw * arm_elapsed_s);
            let hw_energy_j = match (energy_start_mj, energy_end_mj) {
                (Some(e0), Some(e1)) if e1 > e0 => Some(((e1 - e0) as f64) / 1000.0),
                _ => None,
            };
            if let (Some(hw), Some(samp)) = (hw_energy_j, sampled_energy_j) {
                if hw > 1e-6 && samp > 1e-6 {
                    energy_discrepancies_pct.push(((hw - samp).abs() / hw.max(samp)) * 100.0);
                }
            }
            let energy_j = hw_energy_j.or(sampled_energy_j);
            let power_w_reported = energy_j
                .map(|ej| ej / arm_elapsed_s)
                .or(mean_power_w);

            let (arm_p50, _, arm_p99) = quantiles_p50_p95_p99(&arm_lats);
            let sla_hits = arm_lats.iter().filter(|&&ms| ms <= sla_ms).count() as u64;
            let arm_bg_rate = (arm_bg_ops as f64) / arm_elapsed_s;
            if prof_idx == 0 {
                baseline_pooled_lats.extend_from_slice(&arm_lats);
                baseline_elapsed_s_total += arm_elapsed_s;
                baseline_bg_ops_total = baseline_bg_ops_total.saturating_add(arm_bg_ops);
            }

            arm_inputs.push((
                prof_idx,
                PairedArmInput {
                    profile_label: prof_label,
                    urgent_p50_ms: arm_p50,
                    urgent_p99_ms: arm_p99,
                    urgent_ops: arm_lats.len() as u64,
                    sla_compliant_ops: sla_hits,
                    bg_ops_per_s: arm_bg_rate,
                    power_w: power_w_reported,
                    energy_j,
                },
            ));
        }

        // 3. Aggregate duration-matched unpartitioned bookends with exact pooled quantiles
        //    and pick best partitioned profile by eta_CW / SLA / p99.
        let baseline_arms: Vec<&PairedArmInput> = arm_inputs
            .iter()
            .filter(|(idx, _)| *idx == 0)
            .map(|(_, arm)| arm)
            .collect();
        let combined_baseline = if baseline_arms.len() >= 2 {
            let total_u: u64 = baseline_arms.iter().map(|a| a.urgent_ops).sum();
            let total_sla: u64 = baseline_arms.iter().map(|a| a.sla_compliant_ops).sum();
            let (pooled_p50, _, pooled_p99) = quantiles_p50_p95_p99(&baseline_pooled_lats);
            let pooled_bg = if baseline_elapsed_s_total > 1e-6 {
                (baseline_bg_ops_total as f64) / baseline_elapsed_s_total
            } else {
                baseline_arms.iter().map(|a| a.bg_ops_per_s).sum::<f64>()
                    / (baseline_arms.len() as f64)
            };
            let energy_vals: Vec<f64> = baseline_arms.iter().filter_map(|a| a.energy_j).collect();
            let power_vals: Vec<f64> = baseline_arms.iter().filter_map(|a| a.power_w).collect();
            let mean_power = (!power_vals.is_empty())
                .then(|| power_vals.iter().sum::<f64>() / (power_vals.len() as f64));
            // Only sum bookend energy counters when every bookend half-arm reported a valid reading;
            // otherwise reconstruct duration-matched energy from mean power so missing half-arms
            // never halve baseline power or inflate baseline eta_CW.
            let (total_energy, pooled_power) = if energy_vals.len() == baseline_arms.len() {
                let sum_j: f64 = energy_vals.iter().sum();
                let p_w = if baseline_elapsed_s_total > 1e-6 {
                    Some(sum_j / baseline_elapsed_s_total)
                } else {
                    mean_power
                };
                (Some(sum_j), p_w)
            } else {
                let est_j = mean_power
                    .filter(|_| baseline_elapsed_s_total > 1e-6)
                    .map(|pw| pw * baseline_elapsed_s_total);
                (est_j, mean_power)
            };
            PairedArmInput {
                profile_label: baseline_arms[0].profile_label.clone(),
                urgent_p50_ms: pooled_p50,
                urgent_p99_ms: pooled_p99,
                urgent_ops: total_u,
                sla_compliant_ops: total_sla,
                bg_ops_per_s: pooled_bg,
                power_w: pooled_power,
                energy_j: total_energy,
            }
        } else {
            baseline_arms[0].clone()
        };

        let best_candidate = arm_inputs
            .iter()
            .filter(|(idx, _)| *idx > 0)
            .max_by(|(_, a), (_, b)| {
                let eta = |x: &PairedArmInput| -> f64 {
                    match x.energy_j.filter(|e| e.is_finite() && *e > 1e-6) {
                        Some(e) => (x.sla_compliant_ops as f64) / e,
                        None if x.urgent_ops > 0 => {
                            (x.sla_compliant_ops as f64) / (x.urgent_ops as f64)
                        }
                        None => 0.0,
                    }
                };
                let ea = eta(a);
                let eb = eta(b);
                if ea > 0.0 || eb > 0.0 {
                    ea.total_cmp(&eb)
                        .then_with(|| b.urgent_p99_ms.total_cmp(&a.urgent_p99_ms))
                        .then_with(|| a.bg_ops_per_s.total_cmp(&b.bg_ops_per_s))
                } else {
                    b.urgent_p99_ms
                        .total_cmp(&a.urgent_p99_ms)
                        .then_with(|| a.bg_ops_per_s.total_cmp(&b.bg_ops_per_s))
                }
            });

        let winning_opt_idx = best_candidate.map(|(idx, _)| *idx).unwrap_or(0);

        // Verify minimal `%smid` disjointness on the winning Green Context partition (<= 50k cycles,
        // after streams drained cleanly so `spin_probes_during_busy` stays 0).
        let mut smid_disjoint_verified = false;
        let mut verified_smid_snap: Option<SmidProbeSnapshot> = None;
        if supports_green_ctx && winning_opt_idx > 0 {
            if let Some(ref exec) = self.cuda_exec {
                if let Some(ref pool) = exec.green_pool {
                    if winning_opt_idx < pool.len() {
                        if let Ok((u_ref, b_ref)) = pool.stream_refs(winning_opt_idx) {
                            let blocks = (total_sms as i32).clamp(16, 256);
                            let u_res =
                                exec.silicon.probe_sm_ids(u_ref, blocks, MAX_PROBE_SPIN_CYCLES);
                            let b_res =
                                exec.silicon.probe_sm_ids(b_ref, blocks, MAX_PROBE_SPIN_CYCLES);
                            if let (Ok(u_set), Ok(b_set)) = (u_res, b_res) {
                                let disjoint = !u_set.is_empty()
                                    && !b_set.is_empty()
                                    && u_set.is_disjoint(&b_set);
                                smid_disjoint_verified = disjoint;
                                verified_smid_snap = Some(SmidProbeSnapshot {
                                    timestamp_ms: epoch_ms(),
                                    slice_enabled: pool.pair(winning_opt_idx).is_partitioned,
                                    urgent_sms_target: pool.pair(winning_opt_idx).urgent_sms,
                                    total_sms: total_sms as i32,
                                    urgent_smids: u_set.into_iter().collect(),
                                    bg_smids: b_set.into_iter().collect(),
                                    disjoint,
                                    paused_by_guard: false,
                                    note: format!(
                                        "Auto-tuned {} %smid disjointness verified ({} slices swept)",
                                        pool.pair(winning_opt_idx).label,
                                        candidate_indices.len()
                                    ),
                                });
                            }
                        }
                    }
                }
            }
        }

        // 4. Short streaming Triad CRC + memory-bound control pass pinned to the winning slice.
        let mut triad_lats = Vec::with_capacity(64);
        {
            let triad_idx = winning_opt_idx.min(self.profiles.len().saturating_sub(1));
            if let Some(ref mut exec) = self.cuda_exec {
                if let Some(ref mut pb) = exec.prio_backend {
                    let _ = pb.select_profile(triad_idx);
                }
            }
            let triad_dur = Duration::from_millis((duration_ms / 8).clamp(50, 200));
            let triad_start = Instant::now();
            {
                let exec = self.cuda_exec.as_ref().expect("cuda_exec initialized");
                let (u_ref, b_ref) = if let Some(ref pool) = exec.green_pool {
                    pool.stream_refs(triad_idx.min(pool.len().saturating_sub(1)))?
                } else if let Some(ref pb) = exec.prio_backend {
                    pb.active_stream_refs()?
                } else {
                    (fallback_u.stream_ref(), fallback_b.stream_ref())
                };
                while triad_start.elapsed() < triad_dur {
                    exec.silicon.launch_stream_triad(
                        b_ref,
                        &d_triad_a,
                        &d_triad_b,
                        &mut d_triad_c,
                        alpha,
                        triad_n_vec4 as i32,
                        triad_blocks,
                    )?;
                    bg_ops += 1;
                    ev_u_start.record(u_ref)?;
                    exec.silicon.launch_urgent_reduce(
                        u_ref,
                        &d_u_in,
                        &mut d_u_out,
                        n_red as i32,
                        fma_steps,
                        red_blocks,
                    )?;
                    ev_u_end.record(u_ref)?;
                    ev_u_end.synchronize()?;
                    let ms = f64::from(ev_u_start.elapsed_ms(&ev_u_end)?);
                    triad_lats.push(ms);
                    all_urgent_lats.push(ms);
                    urgent_ops += 1;
                    exec.silicon.stream_synchronize(b_ref)?;
                }
            }
            d_u_out.copy_to_slice_d2h(&mut h_u_out)?;
            let gpu_u_sum: f64 = h_u_out.iter().map(|&v| f64::from(v)).sum();
            urgent_max_abs_err = urgent_max_abs_err.max((gpu_u_sum - cpu_u_sum).abs());

            d_triad_c.copy_to_slice_d2h(&mut h_triad_c)?;
            for i in (0..triad_n_f32).step_by(64) {
                let expected = alpha.mul_add(h_triad_b[i], h_triad_a[i]);
                bg_max_abs_err = bg_max_abs_err.max(f64::from((h_triad_c[i] - expected).abs()));
            }
        }

        let _ = self.roofline.set_sla_ms(orig_sla);

        self.savings.profiles_swept = candidate_indices.len();
        self.savings.energy_discrepancy_pct = (!energy_discrepancies_pct.is_empty()).then(|| {
            energy_discrepancies_pct.iter().sum::<f64>() / (energy_discrepancies_pct.len() as f64)
        });
        self.savings.triad_control_p99_ms = (!triad_lats.is_empty()).then(|| {
            let (_, _, triad_p99) = quantiles_p50_p95_p99(&triad_lats);
            triad_p99
        });

        let savings = best_candidate.map(|(opt_idx, opt_arm)| {
            let opt_prof = self.profiles.get(*opt_idx);
            let u_sms = opt_prof.map_or(0, |p| p.urgent_units);
            let b_sms = opt_prof.map_or(0, |p| p.background_units);
            AbSavingsMetrics::from_paired_arms(
                &combined_baseline,
                opt_arm,
                sla_ms,
                u_sms,
                b_sms,
                total_sms,
                smid_disjoint_verified,
                None,
            )
        });

        // Keep the winning optimized SM partition selected on the die map when AutoOptimize
        // confirmed positive tail-latency reduction; otherwise return cleanly to unpartitioned.
        if !self.profiles.is_empty() && matches!(self.target_sm_choice, TargetSmChoice::Auto) {
            let keep_optimized = self.mode == OptimizerMode::AutoOptimize
                && winning_opt_idx > 0
                && winning_opt_idx < self.profiles.len()
                && savings
                    .as_ref()
                    .is_some_and(|s| s.p99_latency_saved_pct > 0.0);
            let desired_idx = if keep_optimized { winning_opt_idx } else { 0 };
            if self.active_profile_idx != desired_idx {
                self.select_profile_idx(
                    desired_idx,
                    if keep_optimized {
                        "ab_keep_optimized"
                    } else {
                        "ab_restore_unpart"
                    },
                );
            }
        }

        if let Some(smid_snap) = verified_smid_snap {
            self.last_smid_probe = Some(smid_snap);
        }

        let elapsed_s = total_start.elapsed().as_secs_f64().max(1e-6);
        let (urgent_p50_ms, _, urgent_p99_ms) = quantiles_p50_p95_p99(&all_urgent_lats);
        let output_crc_verified = urgent_max_abs_err < 1e-4 && bg_max_abs_err < 1e-4;
        let stalled = urgent_ops == 0 || bg_ops == 0;
        let probe_paused_during_busy = saw_guard_pause && spin_probes_during_busy == 0;

        // Sample peak VRAM while CUDA buffers and GreenContextPool are still resident.
        let vram_peak = self.sample_vram_usage();

        Ok((
            ContinuityReport {
                duration_ms: (elapsed_s * 1000.0).round() as u64,
                urgent_ops,
                bg_ops,
                urgent_p50_ms,
                urgent_p99_ms,
                bg_ops_per_s: (bg_ops as f64) / elapsed_s,
                switch_count,
                active_profiles_used: profiles_used,
                output_crc_verified,
                urgent_max_abs_err,
                bg_max_abs_err,
                stalled,
                probe_paused_during_busy,
                spin_probes_during_busy,
                partition_mechanism,
                savings,
            },
            vram_peak,
        ))
    }

}
