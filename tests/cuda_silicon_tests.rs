#![cfg(all(feature = "cuda", feature = "nvml"))]
//! Black-box GPU acceptance and regression tests for CoreWeir on RTX 5080 (`sm_120`):
//! NVML telemetry + dual energy window + wraparound guard, `CUgreenCtx` SM partitioning
//! via `%smid` (2-way, 3-way, and 4-way), CUDA kernel & non-square cuBLAS FP16 GEMM accuracy
//! vs CPU reference, `GreenContextPool`, `AdaptiveSiliconController`, `CudaStreamPriorityBackend`,
//! `RooflineEtaController`, and live `L1` `NodeSupervisor` telemetry integration.

use std::collections::BTreeSet;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

static GPU_TEST_LOCK: Mutex<()> = Mutex::new(());

use coreweir::backend::{
    CudaGreenContextBackend, CudaStreamPriorityBackend, GpuPartitionBackend, GpuVendor,
    PartitionCapability, SimWorkloadKind,
};
use coreweir::bench::{run_benchmark, BenchConfig, BenchRegime};
use coreweir::controller::{AdaptiveConfig, AdaptiveSiliconController, GreenContextPool};
use coreweir::error::CoreWeirError;
use coreweir::hierarchy::{
    ClusterCoordinator, ClusterTelemetrySummary, LiveGpuWindow, NodeSupervisor, SitePolicy,
};
use coreweir::impact::SiteAssumptions;
use coreweir::nvml::{compute_energy_window, GpuSnapshot, NvmlMonitor, PowerSampler};
use coreweir::roofline::{RooflineConfig, RooflineEtaController, RooflineObservation};
use coreweir::silicon::{
    evaluate_split_safety, evaluate_split_safety_default, CublasGemm, CudaBuffer, CudaEvent,
    CudaPod, CudaStream, SiliconController, StreamRef,
};
use coreweir::soh::fit_default_risk_model;
use coreweir::telemetry::{NvmlTelemetryProvider, TelemetryProvider};

extern "C" {
    fn cw_launch_stream_triad(
        stream: u64,
        d_a: u64,
        d_b: u64,
        d_c: u64,
        alpha: f32,
        n_vec4: i32,
        num_blocks: i32,
    ) -> i32;
}

fn assert_send_sync<T: Send + Sync>() {}
fn assert_cuda_pod<T: CudaPod>() {}

/// Converts `f32` to IEEE-754 binary16 bit pattern (round-to-nearest-even for normal values).
fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x007f_ffff;

    if exp == 0xff {
        if frac != 0 {
            return sign | 0x7e00;
        }
        return sign | 0x7c00;
    }

    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7c00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let mant = (frac | 0x0080_0000) >> (1 - new_exp);
        let rounded = (mant + 0x0000_1000) >> 13;
        return sign | (rounded as u16);
    }

    let half_exp = (new_exp as u16) << 10;
    let mant_rounded = (frac + 0x0000_0fff + ((frac >> 13) & 1)) >> 13;
    if mant_rounded >= 0x0400 {
        return sign | ((new_exp as u16 + 1) << 10);
    }
    sign | half_exp | (mant_rounded as u16)
}

/// Converts IEEE-754 binary16 bit pattern back to `f32`.
fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = u32::from(h & 0x8000) << 16;
    let exp = u32::from((h >> 10) & 0x1f);
    let frac = u32::from(h & 0x03ff);

    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        let mut e = 127 - 14;
        let mut f = frac;
        while (f & 0x0400) == 0 {
            f <<= 1;
            e -= 1;
        }
        f &= 0x03ff;
        return f32::from_bits(sign | ((e as u32) << 23) | (f << 13));
    }
    if exp == 31 {
        let nan_frac = if frac != 0 { 0x0040_0000 } else { 0 };
        return f32::from_bits(sign | 0x7f80_0000 | nan_frac);
    }

    let e = exp + (127 - 15);
    f32::from_bits(sign | (e << 23) | (frac << 13))
}

#[test]
fn device_sm_info_and_cached_metadata_on_rtx5080() {
    let _gpu_guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let ctrl = SiliconController::new(0).expect("init RTX 5080 device 0");
    let info = ctrl.sm_info();

    assert_eq!(info.device_index, 0);
    assert_eq!(info.compute_capability, "12.0");
    assert_eq!(info.total_sms, 60);
    assert_eq!(info.min_partition_size, 8);
    assert_eq!(info.coscheduled_alignment, 8);
    assert!((info.l2_cache_mb - 48.0).abs() < 1.0, "l2_cache_mb={}", info.l2_cache_mb);
    assert!(info.total_memory_mb > 15_000.0);
    assert!(info.device_name.contains("5080"));
}

#[test]
fn nvml_send_sync_snapshot_dual_energy_window_condvar_and_wrap_guard() {
    let _gpu_guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    assert_send_sync::<NvmlMonitor>();

    let mon = NvmlMonitor::new_shared(0).expect("open NVML monitor");
    let snap = mon.snapshot().expect("live NVML snapshot");
    let pwr = snap.power_w.expect("power_w supported");
    let temp = snap.temp_c.expect("temp_c supported");
    let clk = snap.sm_clock_mhz.expect("sm_clock_mhz supported");
    let soh = snap.soh_score().expect("soh_score available");

    assert!(pwr > 0.5 && pwr < 600.0, "power_w={pwr}");
    assert!((15..=105).contains(&temp), "temp_c={temp}");
    assert!(clk > 0, "sm_clock_mhz={clk}");
    assert!((0.0..=100.0).contains(&soh), "soh={soh}");

    // Cross-thread Send + Sync usage
    let mon_thread = Arc::clone(&mon);
    let bg_snap = std::thread::spawn(move || mon_thread.snapshot())
        .join()
        .expect("thread join")
        .expect("cross-thread snapshot");
    assert!(bg_snap.power_w.is_some());

    // Condvar immediate teardown test (2000ms poll interval must stop in < 250ms)
    let quick_sampler = PowerSampler::start(Arc::clone(&mon), 2000, 2000).unwrap();
    std::thread::sleep(Duration::from_millis(20));
    let t_stop = Instant::now();
    let quick_win = quick_sampler.stop().unwrap();
    let stop_elapsed_ms = t_stop.elapsed().as_secs_f64() * 1000.0;
    assert!(
        stop_elapsed_ms < 250.0,
        "Condvar stop took {stop_elapsed_ms:.1} ms (expected immediate wakeup)"
    );
    assert!(quick_win.samples >= 2);

    // Dual energy window (>= 1.1 s active CUDA GEMM load so hw_energy_j & trap_energy_j > 0)
    let _ctrl = SiliconController::new(0).unwrap();
    let stream = CudaStream::new().unwrap();
    let mut gemm = CublasGemm::new(32 * 1024 * 1024).unwrap();
    let mut d_a = CudaBuffer::alloc_f16(2048 * 2048).unwrap();
    let mut d_b = CudaBuffer::alloc_f16(2048 * 2048).unwrap();
    let mut d_c = CudaBuffer::alloc_f16(2048 * 2048).unwrap();
    d_a.fill_f16(stream.stream_ref(), 2048 * 2048, 11, 0.02).unwrap();
    d_b.fill_f16(stream.stream_ref(), 2048 * 2048, 22, 0.02).unwrap();
    stream.synchronize().unwrap();

    let sampler = PowerSampler::start(Arc::clone(&mon), 1500, 10).unwrap();
    let t0 = Instant::now();
    while t0.elapsed() < Duration::from_millis(1150) {
        gemm.gemm_f16(stream.stream_ref(), 2048, 2048, 2048, &d_a, &d_b, &mut d_c)
            .unwrap();
    }
    stream.synchronize().unwrap();
    let win = sampler.stop().unwrap();

    assert!(win.duration_s >= 1.0, "duration_s={}", win.duration_s);
    assert!(win.energy_j > 0.0);
    assert!(win.trap_energy_j > 0.0);
    assert!(win.samples >= 10, "samples={}", win.samples);
    assert!(win.mean_power_w > 0.0);
    assert!(win.mean_sm_clock_mhz > 0.0);
    if win.hw_energy_valid {
        assert_eq!(win.energy_source, "nvml_hardware_counter");
        assert!(win.hw_energy_j.unwrap() > 0.0);
    } else {
        assert_eq!(win.energy_source, "nvml_power_trapezoid");
    }

    // Wraparound guard helper tests on compute_energy_window
    let mut s0 = GpuSnapshot::synthetic(58, 97, 20, 0);
    s0.timestamp_s = 0.0;
    s0.power_w = Some(50.0);
    s0.energy_mj = Some(u64::MAX - 49_999);

    let mut s1 = GpuSnapshot::synthetic(59, 97, 20, 0);
    s1.timestamp_s = 2.0;
    s1.power_w = Some(50.0);
    s1.energy_mj = Some(50_000); // wraps across u64::MAX -> delta = 100_000 mJ = 100.0 J

    let wrapped_ok = compute_energy_window(&[s0.clone(), s1], 2.0, s0.energy_mj);
    assert!(wrapped_ok.hw_energy_valid);
    assert_eq!(wrapped_ok.hw_energy_j, Some(100.0));
    assert_eq!(wrapped_ok.energy_source, "nvml_hardware_counter");
    assert!((wrapped_ok.trap_energy_j - 100.0).abs() < 1e-9);

    // Implausible negative-delta wraparound (e1 = e0 - 1 => delta = u64::MAX >> cap) must reject hw_energy
    let mut s_bad = GpuSnapshot::synthetic(59, 97, 20, 0);
    s_bad.timestamp_s = 2.0;
    s_bad.power_w = Some(50.0);
    s_bad.energy_mj = Some(999_999);
    let mut s_start = s0;
    s_start.energy_mj = Some(1_000_000);
    let wrapped_bad = compute_energy_window(&[s_start.clone(), s_bad], 2.0, s_start.energy_mj);
    assert!(!wrapped_bad.hw_energy_valid);
    assert_eq!(wrapped_bad.hw_energy_j, None);
    assert_eq!(wrapped_bad.energy_source, "nvml_power_trapezoid");
    assert!((wrapped_bad.energy_j - wrapped_bad.trap_energy_j).abs() < 1e-12);
}

#[test]
fn split_safety_gate_validates_geometry_headroom_and_throttling() {
    let _gpu_guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let ctrl = SiliconController::new(0).unwrap();
    let info = ctrl.sm_info();

    assert!(!evaluate_split_safety_default(info, 1, None).passed);
    assert!(!evaluate_split_safety_default(info, info.total_sms, None).passed);
    assert!(!evaluate_split_safety_default(info, info.total_sms - 4, None).passed);
    assert!(!evaluate_split_safety_default(info, info.min_partition_size + 1, None).passed);

    let cool = GpuSnapshot::synthetic(55, 97, 25, 0);
    let ok_verdict = evaluate_split_safety_default(info, 16, Some(&cool));
    assert!(ok_verdict.passed);
    assert_eq!(ok_verdict.urgent_sms, 16);
    assert_eq!(ok_verdict.background_sms, 44);

    // Low thermal headroom (< 8 C) rejected even without throttle bit
    let low_headroom = GpuSnapshot::synthetic(91, 97, 25, 0);
    let low_v = evaluate_split_safety_default(info, 16, Some(&low_headroom));
    assert!(!low_v.passed);
    assert!(low_v.reasons.iter().any(|r| r.contains("Thermal headroom")));

    // Active thermal throttle flag rejected
    let throttled = GpuSnapshot::synthetic(70, 97, 25, 0x20);
    let th_v = evaluate_split_safety_default(info, 16, Some(&throttled));
    assert!(!th_v.passed);
    assert!(th_v.reasons.iter().any(|r| r.contains("thermal-throttled")));

    // Custom relaxed headroom still rejects thermal throttle bit when block_on_thermal_throttle=true
    let strict_v = evaluate_split_safety(info, 16, Some(&throttled), false, 5.0, true);
    assert!(!strict_v.passed);
}

#[test]
fn green_context_splits_probe_smids_disjointness_and_no_migration() {
    let _gpu_guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let ctrl = SiliconController::new(0).unwrap();
    let info = ctrl.sm_info();

    for req in [8, 16, 24] {
        let mut split = ctrl
            .create_split(req, false, true, None, true)
            .expect("create_split");
        assert_eq!(split.urgent_sms(), req);
        assert!(split.background_sms() > 0);
        assert_eq!(split.urgent_sms() + split.background_sms(), info.total_sms);

        // probe_sm_ids fails on any -1 SM migration or incomplete slot (R3-CUDA-03)
        let u_smids = ctrl
            .probe_sm_ids(split.urgent_stream_ref().unwrap(), 256, 3_000_000)
            .expect("urgent SMID probe");
        let b_smids = ctrl
            .probe_sm_ids(split.background_stream_ref().unwrap(), 256, 3_000_000)
            .expect("background SMID probe");

        assert!(
            u_smids.is_disjoint(&b_smids),
            "urgent SMs {u_smids:?} overlapped bg SMs {b_smids:?}"
        );
        assert!(u_smids.len() <= split.urgent_sms() as usize);
        assert_eq!(u_smids.len(), split.urgent_sms() as usize);
        assert!(b_smids.len() <= split.background_sms() as usize);
        assert_eq!(b_smids.len(), split.background_sms() as usize);

        split.close().expect("synchronized green split close");
        assert_eq!(split.urgent_stream(), 0, "close() must zero urgent handle");
        assert_eq!(split.background_stream(), 0, "close() must zero background handle");
        assert!(split.urgent_stream_ref().is_err());
        assert!(split.background_stream_ref().is_err());
    }

    // Invalid SM split request rejected by safety check
    let bad = ctrl.create_split(1, false, true, None, true);
    assert!(matches!(bad, Err(CoreWeirError::Cuda { code: -3, .. })));
}

#[test]
fn cuda_kernels_and_nonsquare_cublas_gemm_match_cpu_reference() {
    let _gpu_guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    assert_cuda_pod::<f32>();
    assert_cuda_pod::<u16>();
    assert_cuda_pod::<i32>();
    assert_cuda_pod::<[f32; 4]>();

    let ctrl = SiliconController::new(0).unwrap();
    let stream = CudaStream::new().unwrap();
    let sref = stream.stream_ref();

    // 1. kernel_stream_triad_vec4 accuracy + invalid arg & unaligned pointer rejection
    let n_vec4: i32 = 1024;
    let n_f32 = (n_vec4 as usize) * 4;
    let alpha = 2.25_f32;
    let h_a: Vec<f32> = (0..n_f32)
        .map(|i| ((i % 73) as f32 - 36.0) * 0.03125)
        .collect();
    let h_b: Vec<f32> = (0..n_f32)
        .map(|i| ((i % 59) as f32 - 29.0) * 0.0625)
        .collect();

    let mut d_a = CudaBuffer::alloc_f32(n_f32).unwrap();
    let mut d_b = CudaBuffer::alloc_f32(n_f32).unwrap();
    let mut d_c = CudaBuffer::alloc_f32(n_f32).unwrap();
    d_a.copy_from_slice_h2d(&h_a).unwrap();
    d_b.copy_from_slice_h2d(&h_b).unwrap();

    ctrl.launch_stream_triad(sref, &d_a, &d_b, &mut d_c, alpha, n_vec4, 32)
        .unwrap();
    stream.synchronize().unwrap();

    let mut h_c = vec![0.0_f32; n_f32];
    d_c.copy_to_slice_d2h(&mut h_c).unwrap();
    for i in 0..n_f32 {
        let expected = alpha * h_b[i] + h_a[i];
        assert!(
            (h_c[i] - expected).abs() < 1e-5,
            "triad mismatch at {i}: got {}, expected {expected}",
            h_c[i]
        );
    }

    // Invalid dimension and unaligned pointer checks (R3-CUDA-04)
    assert!(matches!(
        ctrl.launch_stream_triad(sref, &d_a, &d_b, &mut d_c, alpha, 0, 32),
        Err(CoreWeirError::Cuda { code: -4, .. })
    ));
    assert!(matches!(
        ctrl.launch_stream_triad(sref, &d_a, &d_b, &mut d_c, alpha, n_vec4, 0),
        Err(CoreWeirError::Cuda { code: -1, .. })
    ));
    let unaligned_rc = unsafe {
        cw_launch_stream_triad(
            stream.raw(),
            d_a.ptr() + 4,
            d_b.ptr(),
            d_c.ptr(),
            alpha,
            n_vec4 - 1,
            32,
        )
    };
    assert_eq!(unaligned_rc, -2, "expected CW_ERR_UNALIGNED_PTR (-2)");

    // 2. kernel_urgent_reduce accuracy vs CPU reference (R3-CUDA-05)
    let n_red: usize = 8192;
    let red_blocks: i32 = 16;
    let h_in: Vec<f32> = (0..n_red)
        .map(|i| ((i % 97) as f32 - 48.0) * 0.01)
        .collect();
    let mut d_in = CudaBuffer::alloc_f32(n_red).unwrap();
    let mut d_out = CudaBuffer::alloc_f32(red_blocks as usize).unwrap();
    d_in.copy_from_slice_h2d(&h_in).unwrap();

    for fma_steps in [0_i32, 8_i32] {
        ctrl.launch_urgent_reduce(
            sref,
            &d_in,
            &mut d_out,
            n_red as i32,
            fma_steps,
            red_blocks,
        )
        .unwrap();
        stream.synchronize().unwrap();

        let mut h_out = vec![0.0_f32; red_blocks as usize];
        d_out.copy_to_slice_d2h(&mut h_out).unwrap();
        let gpu_sum: f64 = h_out.iter().map(|&v| f64::from(v)).sum();

        let cpu_sum: f64 = h_in
            .iter()
            .map(|&v0| {
                let mut v = v0;
                for _ in 0..fma_steps {
                    v = v.mul_add(0.99999_f32, 0.00001_f32);
                }
                f64::from(v)
            })
            .sum();

        assert!(
            (gpu_sum - cpu_sum).abs() < 1e-2,
            "urgent_reduce fma_steps={fma_steps}: gpu={gpu_sum}, cpu={cpu_sum}"
        );
    }

    // 3. Non-square FP16 Tensor Core GEMM (m=37, k=53, n=29) across separate Green Context streams (R3-CUDA-05, R3-CUDA-06)
    let (m, k, n) = (37_usize, 53_usize, 29_usize);
    let h_a_bits: Vec<u16> = (0..(m * k))
        .map(|i| f32_to_f16_bits((((i * 17 + 3) % 41) as f32 - 20.0) * 0.025))
        .collect();
    let h_b_bits: Vec<u16> = (0..(k * n))
        .map(|i| f32_to_f16_bits((((i * 13 + 7) % 37) as f32 - 18.0) * 0.025))
        .collect();

    let a_f32: Vec<f32> = h_a_bits.iter().map(|&b| f16_bits_to_f32(b)).collect();
    let b_f32: Vec<f32> = h_b_bits.iter().map(|&b| f16_bits_to_f32(b)).collect();
    let mut cpu_ref = vec![0.0_f32; m * n];
    for row in 0..m {
        for col in 0..n {
            let mut acc = 0.0_f32;
            for p in 0..k {
                acc += a_f32[row * k + p] * b_f32[p * n + col];
            }
            cpu_ref[row * n + col] = f16_bits_to_f32(f32_to_f16_bits(acc));
        }
    }

    let mut d_ga = CudaBuffer::alloc_f16(m * k).unwrap();
    let mut d_gb = CudaBuffer::alloc_f16(k * n).unwrap();
    let mut d_gc_u = CudaBuffer::alloc_f16(m * n).unwrap();
    let mut d_gc_b = CudaBuffer::alloc_f16(m * n).unwrap();
    d_ga.copy_from_slice_h2d(&h_a_bits).unwrap();
    d_gb.copy_from_slice_h2d(&h_b_bits).unwrap();

    let mut split = ctrl.create_split(16, false, true, None, true).unwrap();
    let u_ref = split.urgent_stream_ref().unwrap();
    let b_ref = split.background_stream_ref().unwrap();
    let mut gemm_u = CublasGemm::new(32 * 1024 * 1024).unwrap();
    let mut gemm_b = CublasGemm::new(32 * 1024 * 1024).unwrap();

    let ev_start = CudaEvent::new(true).unwrap();
    let ev_end = CudaEvent::new(true).unwrap();
    // Warm up once so cold cuBLAS kernel loading doesn't dominate event timing.
    gemm_u
        .gemm_f16(
            u_ref,
            m as i32,
            n as i32,
            k as i32,
            &d_ga,
            &d_gb,
            &mut d_gc_u,
        )
        .unwrap();
    ctrl.stream_synchronize(u_ref).unwrap();

    ev_start.record(u_ref).unwrap();
    gemm_u
        .gemm_f16(
            u_ref,
            m as i32,
            n as i32,
            k as i32,
            &d_ga,
            &d_gb,
            &mut d_gc_u,
        )
        .unwrap();
    ev_end.record(u_ref).unwrap();

    gemm_b
        .gemm_f16(
            b_ref,
            m as i32,
            n as i32,
            k as i32,
            &d_ga,
            &d_gb,
            &mut d_gc_b,
        )
        .unwrap();

    ev_end.synchronize().unwrap();
    ctrl.stream_synchronize(b_ref).unwrap();
    let gemm_ms = ev_start.elapsed_ms(&ev_end).unwrap();
    assert!(gemm_ms > 0.0 && gemm_ms < 500.0, "gemm_ms={gemm_ms}");

    let mut gpu_u_bits = vec![0_u16; m * n];
    let mut gpu_b_bits = vec![0_u16; m * n];
    d_gc_u.copy_to_slice_d2h(&mut gpu_u_bits).unwrap();
    d_gc_b.copy_to_slice_d2h(&mut gpu_b_bits).unwrap();

    for idx in 0..(m * n) {
        let u_val = f16_bits_to_f32(gpu_u_bits[idx]);
        let b_val = f16_bits_to_f32(gpu_b_bits[idx]);
        assert!(
            (u_val - cpu_ref[idx]).abs() < 2e-2,
            "urgent GEMM mismatch at {idx}: gpu={u_val}, cpu={}",
            cpu_ref[idx]
        );
        assert!(
            (b_val - cpu_ref[idx]).abs() < 2e-2,
            "bg GEMM mismatch at {idx}: gpu={b_val}, cpu={}",
            cpu_ref[idx]
        );
        assert!((u_val - b_val).abs() < 5e-3);
    }

    // Invalid dimension & buffer bounds rejection on CublasGemm
    assert!(matches!(
        gemm_u.gemm_f16(u_ref, 0, n as i32, k as i32, &d_ga, &d_gb, &mut d_gc_u),
        Err(CoreWeirError::Cuda { code: -1, .. })
    ));
    let mut small_c = CudaBuffer::alloc_f16(4).unwrap();
    assert!(matches!(
        gemm_u.gemm_f16(
            u_ref,
            m as i32,
            n as i32,
            k as i32,
            &d_ga,
            &d_gb,
            &mut small_c
        ),
        Err(CoreWeirError::Cuda { code: -4, .. })
    ));

    split.close().unwrap();
}

#[test]
fn green_context_pool_and_adaptive_controller_transitions() {
    let _gpu_guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let ctrl = SiliconController::new(0).unwrap();

    // Snapping & deduplication warnings (R3-CTRL-01)
    let mut pool = GreenContextPool::new(&ctrl, &[24, 10, 8, 16, 8]).expect("pool init");
    assert_eq!(pool.labels()[0], "unpartitioned");
    assert_eq!(pool.labels(), &["unpartitioned", "green_8u_52b", "green_16u_44b", "green_24u_36b"]);
    assert!(!pool.warnings().is_empty(), "expected snapping/dedup warnings");
    assert!(pool.init_ms() < 500.0);

    let cool = GpuSnapshot::synthetic(58, 97, 20, 0);

    // 1. Hysteresis step-up 0 -> 1 -> 2, hold, step-down, severe breach cooldown bypass, thermal fallback
    let cfg = AdaptiveConfig {
        confirm_steps: 2,
        cooldown_steps: 1,
        ..AdaptiveConfig::default()
    };
    let mut ac = AdaptiveSiliconController::new(&pool, 3.0, cfg).unwrap();

    // 1st mild breach -> hold
    let d1 = ac.observe_and_decide(&[3.4, 3.5, 3.6], &cool).unwrap();
    assert_eq!(d1.action, "hold");
    assert_eq!(ac.active_idx(), 0);

    // 2nd mild breach -> step_up 0 -> 1
    let d2 = ac.observe_and_decide(&[3.4, 3.5, 3.6], &cool).unwrap();
    assert_eq!(d2.action, "step_up");
    assert_eq!(d2.next_label, "green_8u_52b");
    assert!(d2.switch_cost_ms < 1.0);
    assert_eq!(ac.active_idx(), 1);

    // Cooldown=1 holds mild breach immediately after switch (breach_streak reaches 1)
    let d3 = ac.observe_and_decide(&[3.4, 3.5, 3.6], &cool).unwrap();
    assert_eq!(d3.action, "hold");
    assert_eq!(ac.active_idx(), 1);

    // 2nd mild breach (after cooldown cleared) -> step_up 1 -> 2
    let d4 = ac.observe_and_decide(&[3.4, 3.5, 3.6], &cool).unwrap();
    assert_eq!(d4.action, "step_up");
    assert_eq!(d4.next_label, "green_16u_44b");
    assert_eq!(ac.active_idx(), 2);

    // Cooldown clears on neutral window inside [0.55*SLA, SLA]
    assert_eq!(ac.observe_and_decide(&[2.2, 2.3, 2.4], &cool).unwrap().action, "hold");

    // Slack (< 0.55 * 3.0 = 1.65) for 2 consecutive steps -> step_down 2 -> 1
    assert_eq!(ac.observe_and_decide(&[1.0, 1.1, 1.2], &cool).unwrap().action, "hold");
    let d_down = ac.observe_and_decide(&[1.0, 1.1, 1.2], &cool).unwrap();
    assert_eq!(d_down.action, "step_down");
    assert_eq!(d_down.next_label, "green_8u_52b");

    // Severe breach (> 1.5 * 3.0 = 4.5) bypasses cooldown=1 immediately on step-up 1 -> 2
    let d_sev = ac.observe_and_decide(&[5.0, 5.2, 5.5], &cool).unwrap();
    assert_eq!(d_sev.action, "step_up");
    assert_eq!(d_sev.next_label, "green_16u_44b");

    // Thermal throttle immediately forces fallback to unpartitioned (index 0)
    let hot = GpuSnapshot::synthetic(92, 97, 20, 0x20);
    let d_th = ac.observe_and_decide(&[2.0, 2.1, 2.2], &hot).unwrap();
    assert_eq!(d_th.action, "thermal_fallback");
    assert_eq!(d_th.next_label, "unpartitioned");
    assert_eq!(ac.active_idx(), 0);

    // Explicit cooldown=2 bypass check: mild breach is held, severe breach bypasses immediately
    let cd_cfg = AdaptiveConfig {
        confirm_steps: 2,
        cooldown_steps: 2,
        ..AdaptiveConfig::default()
    };
    let mut cd_ctrl = AdaptiveSiliconController::new(&pool, 3.0, cd_cfg).unwrap();
    assert_eq!(cd_ctrl.observe_and_decide(&[5.0, 5.2, 5.5], &cool).unwrap().action, "step_up");
    assert_eq!(cd_ctrl.active_idx(), 1);
    assert_eq!(cd_ctrl.observe_and_decide(&[3.4, 3.5, 3.6], &cool).unwrap().action, "hold");
    let cd_bypass = cd_ctrl.observe_and_decide(&[5.0, 5.2, 5.5], &cool).unwrap();
    assert_eq!(cd_bypass.action, "step_up");
    assert_eq!(cd_bypass.next_label, "green_16u_44b");

    // 2. Generalized memory-bound rollback guard: 0 -> 1 widens to 2, then 2 degrading reverts to 0
    let mem_cfg = AdaptiveConfig {
        confirm_steps: 1,
        cooldown_steps: 0,
        ..AdaptiveConfig::default()
    };
    let mut mem_ctrl = AdaptiveSiliconController::new(&pool, 1.0, mem_cfg).unwrap();
    let mem_snap = GpuSnapshot::synthetic(58, 97, 85, 0);

    let m1 = mem_ctrl.observe_and_decide(&[1.2, 1.25, 1.3], &mem_snap).unwrap();
    assert_eq!(m1.action, "step_up");
    assert_eq!(m1.next_label, "green_8u_52b");

    // Small slice worsened latency under mem_util=85% -> widens to index 2
    let m2 = mem_ctrl.observe_and_decide(&[1.5, 1.55, 1.6], &mem_snap).unwrap();
    assert_eq!(m2.action, "rollback_mem_bound");
    assert_eq!(m2.next_label, "green_16u_44b");

    // Widened index 2 also degrades vs baseline 1.3 -> generalized guard reverts cleanly to unpartitioned
    let m3 = mem_ctrl.observe_and_decide(&[1.7, 1.75, 1.8], &mem_snap).unwrap();
    assert_eq!(m3.action, "rollback_mem_bound");
    assert_eq!(m3.next_label, "unpartitioned");
    assert_eq!(mem_ctrl.active_idx(), 0);

    pool.close().unwrap();
    assert!(pool.is_empty(), "close() must clear pool pairs");
    assert!(pool.labels().is_empty(), "close() must clear pool labels");
    assert!(pool.stream_refs(0).is_err());
    pool.close().unwrap();
}

#[test]
fn benchmark_rejects_invalid_warmup_s_without_panicking() {
    let _gpu_guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    for bad_warmup in [f64::NAN, f64::INFINITY, -1.0] {
        let cfg = BenchConfig {
            rounds: 1,
            window_s: 0.1,
            warmup_s: bad_warmup,
            regimes: vec![BenchRegime::ComputeBoundFma],
            output_path: None,
            ..BenchConfig::default()
        };
        assert!(
            matches!(run_benchmark(&cfg), Err(CoreWeirError::Cuda { code: -1, .. })),
            "run_benchmark must return CoreWeirError::Cuda(-1) for warmup_s={bad_warmup}"
        );
    }
}

#[test]
fn nway_green_context_3way_and_4way_smid_disjointness() {
    let _gpu_guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let ctrl = SiliconController::new(0).expect("init RTX 5080 device 0");
    let total_sms = ctrl.sm_info().total_sms;

    for spec in [&[8, 8, 44][..], &[8, 8, 16, 28][..]] {
        let mut split = ctrl
            .create_nway_split(spec, false, true, None, true)
            .unwrap_or_else(|e| panic!("create_nway_split({spec:?}) failed: {e}"));
        assert_eq!(split.partition_count(), spec.len());
        assert_eq!(split.sm_counts(), spec);
        assert_eq!(split.sm_counts().iter().sum::<i32>(), total_sms);

        let sets = ctrl
            .probe_nway_sm_ids(&split, 256, 3_000_000)
            .unwrap_or_else(|e| panic!("probe_nway_sm_ids({spec:?}) failed: {e}"));
        assert_eq!(sets.len(), spec.len());

        let mut union = BTreeSet::new();
        for (i, set_i) in sets.iter().enumerate() {
            assert_eq!(
                set_i.len(),
                spec[i] as usize,
                "partition {i} of {spec:?} observed {} distinct SMs (expected {})",
                set_i.len(),
                spec[i]
            );
            for (j, set_j) in sets.iter().enumerate().skip(i + 1) {
                assert!(
                    set_i.is_disjoint(set_j),
                    "partitions {i} and {j} of {spec:?} overlapped: {set_i:?} vs {set_j:?}"
                );
            }
            union.extend(set_i.iter().copied());
        }
        assert_eq!(
            union.len(),
            total_sms as usize,
            "union of {spec:?} SMs covered {} of {total_sms}",
            union.len()
        );

        split.close().expect("close nway split");
        assert!(
            split.streams().iter().all(|&h| h == 0),
            "close() must zero all N-way stream handles"
        );
        assert!(split.stream_ref(0).is_err());
        split.close().expect("idempotent second close");
    }
}

#[test]
fn cuda_stream_priority_backend_switches_and_executes() {
    let _gpu_guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let ctrl = SiliconController::new(0).expect("init RTX 5080 device 0");
    let mut backend =
        CudaStreamPriorityBackend::new(0).expect("init CudaStreamPriorityBackend");

    let caps = backend.capabilities();
    assert_eq!(caps.partition_capability, PartitionCapability::StreamPriority);
    assert_eq!(caps.vendor, GpuVendor::Nvidia);
    assert!(!caps.is_simulated);
    assert!(!backend.is_hardware_isolated());
    assert_eq!(backend.profiles().len(), 4);
    assert_eq!(backend.profiles()[0].label, "unpartitioned");

    for idx in [1, 2, 3, 0, 1] {
        let sw_ms = backend.select_profile(idx).expect("select_profile");
        assert_eq!(backend.active_index(), idx);
        assert!((0.0..5.0).contains(&sw_ms), "unexpected switch cost {sw_ms} ms");
    }
    assert!(backend.select_profile(backend.profiles().len()).is_err());

    let (u_ref, b_ref) = backend.active_stream_refs().expect("active_stream_refs");
    assert!(backend.active_profile().is_partitioned);
    assert_ne!(backend.active_profile().urgent_stream, 0);
    assert_ne!(backend.active_profile().background_stream, 0);

    let n_u = 16_384_i32;
    let u_blocks = 16_i32;
    let mut d_in = CudaBuffer::alloc_f32(n_u as usize).unwrap();
    let mut d_out = CudaBuffer::alloc_f32(u_blocks as usize).unwrap();
    let bg_n = 64 * 256_i32;
    let mut d_bg = CudaBuffer::alloc_f32(bg_n as usize).unwrap();
    d_in.fill_f32(u_ref, n_u, 1337).unwrap();
    ctrl.stream_synchronize(u_ref).unwrap();

    let ev_start = CudaEvent::new(true).unwrap();
    let ev_end = CudaEvent::new(true).unwrap();
    ctrl.launch_fma_compute(b_ref, &mut d_bg, bg_n, 2000, 64)
        .unwrap();
    ev_start.record(u_ref).unwrap();
    ctrl.launch_urgent_reduce(u_ref, &d_in, &mut d_out, n_u, 64, u_blocks)
        .unwrap();
    ev_end.record(u_ref).unwrap();

    ev_end.synchronize().unwrap();
    ctrl.stream_synchronize(b_ref).unwrap();
    let elapsed_ms = ev_start.elapsed_ms(&ev_end).unwrap();
    assert!(elapsed_ms > 0.0 && elapsed_ms < 500.0, "elapsed_ms={elapsed_ms}");

    let mut host_out = vec![0.0_f32; u_blocks as usize];
    d_out.copy_to_slice_d2h(&mut host_out).unwrap();
    let sum: f64 = host_out.iter().map(|&v| f64::from(v)).sum();
    assert!(sum.is_finite(), "non-finite reduction sum: {sum}");
}

#[test]
fn live_roofline_controller_drives_cuda_green_context_backend() {
    let _gpu_guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let ctrl = SiliconController::new(0).expect("init RTX 5080 device 0");
    let mut backend =
        CudaGreenContextBackend::new(&ctrl, &[8, 16, 24]).expect("init CudaGreenContextBackend");
    let telemetry = NvmlTelemetryProvider::discover().expect("discover NVML telemetry");

    assert!(!telemetry.is_simulated());
    assert_eq!(telemetry.backend_name(), "nvml");
    assert!(telemetry.device_count() >= 1);
    assert!(backend.is_hardware_isolated());

    let u_blocks = 32_i32;
    let u_n = u_blocks * 256 * 4;
    let bg_blocks = 240_i32;
    let bg_n = bg_blocks * 256;
    let mut d_in = CudaBuffer::alloc_f32(u_n as usize).unwrap();
    let mut d_out = CudaBuffer::alloc_f32(u_blocks as usize).unwrap();
    let mut d_bg = CudaBuffer::alloc_f32(bg_n as usize).unwrap();
    d_in.fill_f32(backend.pool().urgent_stream_ref(0).unwrap(), u_n, 2026)
        .unwrap();
    ctrl.device_synchronize().unwrap();

    // Warm up profile 0 and profile 1 before timing with CUDA events.
    for idx in 0..2.min(backend.profiles().len()) {
        let u_ref = backend.pool().urgent_stream_ref(idx).unwrap();
        for _ in 0..4 {
            ctrl.launch_urgent_reduce(u_ref, &d_in, &mut d_out, u_n, 256, u_blocks)
                .unwrap();
        }
        ctrl.stream_synchronize(u_ref).unwrap();
    }

    let ev_start = CudaEvent::new(true).unwrap();
    let ev_end = CudaEvent::new(true).unwrap();

    let mut sample_window = |u_stream: StreamRef<'_>, b_stream: StreamRef<'_>, n_ops: usize| -> (Vec<f64>, f64) {
        let t0 = Instant::now();
        ctrl.launch_fma_compute(b_stream, &mut d_bg, bg_n, 4_000, bg_blocks)
            .unwrap();
        let mut lats = Vec::with_capacity(n_ops);
        for _ in 0..n_ops {
            ev_start.record(u_stream).unwrap();
            ctrl.launch_urgent_reduce(u_stream, &d_in, &mut d_out, u_n, 256, u_blocks)
                .unwrap();
            ev_end.record(u_stream).unwrap();
            ev_end.synchronize().unwrap();
            lats.push(f64::from(ev_start.elapsed_ms(&ev_end).unwrap()));
        }
        ctrl.stream_synchronize(b_stream).unwrap();
        (lats, t0.elapsed().as_secs_f64().max(1e-3))
    };

    let r_cfg = RooflineConfig {
        confirm_steps: 1,
        cooldown_steps: 0,
        min_thermal_headroom_c: 2.0,
        ..RooflineConfig::default()
    };
    let mut roofline = RooflineEtaController::new(25.0, r_cfg).unwrap();

    // Step 1: generous SLA keeps unpartitioned profile and records positive eta_CW.
    let (lats1, dur1) = {
        let (u0, b0) = backend.pool().stream_refs(backend.active_index()).unwrap();
        sample_window(u0, b0, 24)
    };
    let snap1 = telemetry.snapshot(0).expect("live NVML snapshot 1");
    let energy1 = (snap1.power_w.unwrap_or(45.0).max(1.0) * dur1).max(1e-4);
    let obs1 = RooflineObservation {
        latencies_ms: &lats1,
        urgent_ops_completed: lats1.len() as u64,
        bg_progress: 1.0,
        energy_j: energy1,
        duration_s: dur1,
        snapshot: &snap1,
    };
    let dec1 = roofline
        .observe_and_control(&mut backend, &obs1)
        .expect("observe_and_control step 1")
        .clone();
    assert!(dec1.observed_p95_ms > 0.0 && dec1.observed_p95_ms.is_finite());
    assert!(dec1.p95_kcycles > 0.0 && dec1.p95_kcycles.is_finite());
    assert!(dec1.eta_cw > 0.0, "expected positive eta_cw, got {}", dec1.eta_cw);
    assert_eq!(backend.active_index(), 0);

    // Step 2: tighten SLA strictly below measured unpartitioned p95 -> controller steps up to Green Context.
    let tight_sla = (dec1.observed_p95_ms * 0.4).max(1e-4);
    roofline.set_sla_ms(tight_sla).unwrap();
    let (lats2, dur2) = {
        let (u0, b0) = backend.pool().stream_refs(backend.active_index()).unwrap();
        sample_window(u0, b0, 24)
    };
    let snap2 = telemetry.snapshot(0).expect("live NVML snapshot 2");
    let energy2 = (snap2.power_w.unwrap_or(45.0).max(1.0) * dur2).max(1e-4);
    let obs2 = RooflineObservation {
        latencies_ms: &lats2,
        urgent_ops_completed: lats2.len() as u64,
        bg_progress: 1.0,
        energy_j: energy2,
        duration_s: dur2,
        snapshot: &snap2,
    };
    let dec2 = roofline
        .observe_and_control(&mut backend, &obs2)
        .expect("observe_and_control step 2")
        .clone();

    let thermally_safe = !snap2.is_thermal_throttled()
        && snap2.thermal_headroom_c().is_none_or(|h| h >= 2.0);
    if thermally_safe && dec2.observed_p95_ms > tight_sla {
        assert_eq!(dec2.action, "step_up", "unexpected decision: {dec2:?}");
        assert!(backend.active_index() > 0);
        assert!(backend.active_profile().is_partitioned);
    }

    // Step 3: verify active Green Context streams execute cleanly after controller switch.
    let (lats3, _dur3) = {
        let (u_next, b_next) = backend.pool().stream_refs(backend.active_index()).unwrap();
        sample_window(u_next, b_next, 12)
    };
    assert!(lats3.iter().all(|&v| v > 0.0 && v.is_finite()));
    assert_eq!(roofline.history().len(), 2);

    backend.pool_mut().close().expect("close pool");
}

#[test]
fn live_l1_node_supervisor_with_rtx5080_telemetry() {
    let _gpu_guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let ctrl = SiliconController::new(0).expect("init RTX 5080 device 0");
    let backend =
        CudaGreenContextBackend::new(&ctrl, &[8, 16, 24]).expect("init CudaGreenContextBackend");
    let telemetry = NvmlTelemetryProvider::discover().expect("discover NVML telemetry");
    let risk_model = fit_default_risk_model().expect("fit_default_risk_model");

    let u_blocks = 16_i32;
    let u_n = u_blocks * 256 * 4;
    let mut d_in = CudaBuffer::alloc_f32(u_n as usize).unwrap();
    let mut d_out = CudaBuffer::alloc_f32(u_blocks as usize).unwrap();
    let (lats, dur_s) = {
        let u_stream = backend.pool().urgent_stream_ref(0).unwrap();
        d_in.fill_f32(u_stream, u_n, 4242).unwrap();
        for _ in 0..4 {
            ctrl.launch_urgent_reduce(u_stream, &d_in, &mut d_out, u_n, 128, u_blocks)
                .unwrap();
        }
        ctrl.stream_synchronize(u_stream).unwrap();

        let ev_start = CudaEvent::new(true).unwrap();
        let ev_end = CudaEvent::new(true).unwrap();
        let t0 = Instant::now();
        let mut lats = Vec::with_capacity(20);
        for _ in 0..20 {
            ev_start.record(u_stream).unwrap();
            ctrl.launch_urgent_reduce(u_stream, &d_in, &mut d_out, u_n, 128, u_blocks)
                .unwrap();
            ev_end.record(u_stream).unwrap();
            ev_end.synchronize().unwrap();
            lats.push(f64::from(ev_start.elapsed_ms(&ev_end).unwrap()));
        }
        (lats, t0.elapsed().as_secs_f64().max(0.01))
    };

    let mut supervisor = NodeSupervisor::new(
        0,
        0,
        vec![Box::new(backend)],
        25.0,
        RooflineConfig::default(),
    )
    .expect("create NodeSupervisor");

    let win = LiveGpuWindow {
        latencies_ms: lats.clone(),
        urgent_ops_completed: lats.len() as u64,
        bg_progress: 12.0,
        energy_j: None,
        duration_s: dur_s,
    };
    let rep1 = supervisor
        .step_live(&telemetry, &[win.clone()], &risk_model)
        .expect("step_live 1");

    assert!(!rep1.is_simulated, "live NVML step_live must report is_simulated == false");
    assert_eq!(rep1.summary.node_id, 0);
    assert_eq!(rep1.summary.gpu_ids, vec![0]);
    assert_eq!(rep1.summary.snapshots.len(), 1);
    assert_eq!(rep1.l0_decisions.len(), 1);
    assert!((0.0..=100.0).contains(&rep1.summary.soh_scores[0]));
    assert!((0.0..=1.0).contains(&rep1.summary.sla_compliance[0]));
    let weight_sum: f64 = rep1.summary.dispatch_weights.iter().sum();
    assert!((weight_sum - 1.0).abs() < 1e-12, "weight_sum={weight_sum}");
    assert!(rep1.summary.energy_j > 0.0);
    assert!(rep1.summary.node_eta_cw > 0.0);

    // Real hardware backends must reject step_simulated so sim physics never drives live silicon.
    assert!(matches!(
        supervisor.step_simulated(SimWorkloadKind::ComputeBound, 0.25, &risk_model, 7),
        Err(CoreWeirError::Hierarchy(_))
    ));

    // Couple L3 -> L2 -> L1 downward verified ClusterDirective built from live NVML snapshot.
    let assumptions = SiteAssumptions::default();
    let site_policy = SitePolicy::new(assumptions);
    let cluster_summary = ClusterTelemetrySummary {
        total_useful_ops: rep1.summary.useful_ops,
        total_energy_j: rep1.summary.energy_j,
        cluster_eta_cw: rep1.summary.node_eta_cw,
        mean_sla_compliance: rep1.summary.sla_compliance[0],
        active_gpus: 1,
        degraded_gpus: rep1.summary.degraded_gpus,
        mean_soh: rep1.summary.soh_scores[0],
        twin_rejections: 0,
        unsafe_plans_executed: 0,
    };
    let site_budget = site_policy.compute_budget(&cluster_summary, false);
    let mut coordinator =
        ClusterCoordinator::new(risk_model.clone(), 4.5, 150.0, 0.35).expect("coordinator");
    let fleet = coordinator
        .build_live_fleet(&[(0, rep1.summary.snapshots[0].clone(), 0.05)])
        .expect("build_live_fleet");
    let directive = coordinator
        .compute_directive(&fleet, &site_budget, assumptions.gpus, false, 1)
        .expect("compute_directive");
    assert!(directive.verified_by_twin);

    // Reject any unverified directive before applying the Safety-Twin-approved one.
    let mut tampered = directive.clone();
    tampered.verified_by_twin = false;
    assert!(matches!(
        supervisor.apply_directive(&tampered),
        Err(CoreWeirError::SafetyTwin(_))
    ));

    supervisor
        .apply_directive(&directive)
        .expect("apply verified ClusterDirective");
    let rep2 = supervisor
        .step_live(&telemetry, &[win], &risk_model)
        .expect("step_live 2 after directive");
    assert!(
        (rep2.l0_decisions[0].sla_ms - directive.per_gpu_sla_ms).abs() < 1e-12,
        "L0 SLA {} did not reflect directive SLA {}",
        rep2.l0_decisions[0].sla_ms,
        directive.per_gpu_sla_ms
    );
}
