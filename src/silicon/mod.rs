//! Silicon safety verification and safe RAII Rust bindings over `cuda/coreweir_cuda.cu`
//! and the zero-`nvcc` dynamic CUDA Driver API (`crate::cuda_driver`).
//!
//! Pure-Rust metadata, Pod markers, and deterministic safety checks ([`CudaPod`],
//! [`DeviceSmInfo`], [`CudaDeviceMeta`], [`SafetyVerdict`], [`evaluate_split_safety`],
//! [`evaluate_split_safety_default`], [`evaluate_nway_split_safety`]) are always compiled
//! on every OS without CUDA dependencies. Native CUDA Green Contexts, N-way SM partitioning,
//! lifetime-bound [`StreamRef`] stream borrows, Tier-2 Stream Priority handles, CUDA Graphs,
//! L2 access policy controls, and cuBLAS FP16 Tensor Core GEMM wrappers are enabled under
//! either `--features driver` (default, zero-`nvcc`) or `--features cuda` (static `nvcc` build).

mod cuda_ffi;
mod driver_backend;
mod safety;

#[cfg(feature = "cuda")]
pub use cuda_ffi::*;
#[cfg(all(feature = "driver", not(feature = "cuda")))]
pub use driver_backend::*;
pub use safety::{
    evaluate_nway_split_safety, evaluate_split_safety, evaluate_split_safety_default,
    CudaDeviceMeta, CudaPod, DeviceSmInfo, SafetyVerdict, MAX_GREEN_PARTITIONS,
};

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(any(feature = "cuda", feature = "driver"))]
    use crate::error::CoreWeirError;

    fn assert_cuda_pod<T: CudaPod>() {}

    #[cfg(any(feature = "cuda", feature = "driver"))]
    fn assert_send<T: Send>() {}

    fn sample_rtx5080_info() -> DeviceSmInfo {
        DeviceSmInfo {
            device_index: 0,
            device_name: "NVIDIA GeForce RTX 5080 Laptop GPU".to_string(),
            compute_capability: "12.0".to_string(),
            total_sms: 60,
            min_partition_size: 8,
            coscheduled_alignment: 8,
            l2_cache_mb: 48.0,
            total_memory_mb: 16303.0,
        }
    }

    #[test]
    fn pure_rust_safety_checks_and_pod_bounds() {
        assert_cuda_pod::<f32>();
        assert_cuda_pod::<f64>();
        assert_cuda_pod::<u16>();
        assert_cuda_pod::<i32>();
        assert_cuda_pod::<[f32; 4]>();

        let info = sample_rtx5080_info();

        let v4 = evaluate_nway_split_safety(&info, &[8, 8, 16, 8], None, false, 8.0, true);
        assert!(v4.passed, "reasons={:?}", v4.reasons);

        let v_unaligned =
            evaluate_nway_split_safety(&info, &[10, 16, 8], None, false, 8.0, true);
        assert!(!v_unaligned.passed);

        let v_over =
            evaluate_nway_split_safety(&info, &[24, 24, 24, 8], None, false, 8.0, true);
        assert!(!v_over.passed);

        let mut legacy = info.clone();
        legacy.min_partition_size = 0;
        legacy.coscheduled_alignment = 0;
        assert!(!evaluate_split_safety_default(&legacy, 8, None).passed);
        assert!(!evaluate_nway_split_safety(&legacy, &[8, 8], None, false, 8.0, true).passed);

        let meta = CudaDeviceMeta {
            device_index: 0,
            sm_info: info,
            pci_bus_id: "0000:01:00.0".to_string(),
            supports_green_ctx: true,
            supports_balanced_wq: true,
            stream_priority_least: 0,
            stream_priority_greatest: -5,
        };
        let json = serde_json::to_string(&meta).expect("serialize CudaDeviceMeta");
        let decoded: CudaDeviceMeta =
            serde_json::from_str(&json).expect("deserialize CudaDeviceMeta");
        assert_eq!(meta, decoded);
    }

    #[cfg(any(feature = "cuda", feature = "driver"))]
    #[test]
    fn cuda_meta_close_zeroing_and_nway_green_contexts_disjoint() {
        assert_send::<CudaStream>();
        assert_send::<CudaEvent>();
        assert_send::<CudaBuffer>();
        assert_send::<CudaGraphExec>();
        assert_send::<CublasGemm>();
        assert_send::<GreenContextSplit>();
        assert_send::<GreenContextNwaySplit>();
        assert_send::<SiliconController>();

        let cnt = match device_count() {
            Ok(c) => c,
            Err(err) => {
                if cfg!(feature = "live-gpu-tests") {
                    panic!("Expected CUDA device_count under live-gpu-tests: {err}");
                }
                return;
            }
        };
        if cnt <= 0 {
            if cfg!(feature = "live-gpu-tests") {
                panic!("Expected >= 1 GPU under live-gpu-tests");
            }
            return;
        }
        assert!(!can_access_peer(0, 0).expect("can_access_peer self"));

        let meta = query_device_meta(0).expect("query_device_meta");
        assert_eq!(meta.device_index, 0);
        assert!(meta.sm_info.total_sms > 0);
        assert!(meta.stream_priority_greatest <= meta.stream_priority_least);

        let (least, greatest) = stream_priority_range(0).expect("stream_priority_range");
        assert_eq!(least, meta.stream_priority_least);
        assert_eq!(greatest, meta.stream_priority_greatest);

        let s_hi = CudaStream::new_with_priority(0, greatest).expect("high-prio stream");
        let s_lo = CudaStream::new_with_priority(0, least).expect("low-prio stream");
        s_hi.synchronize().expect("sync high-prio stream");
        s_lo.synchronize().expect("sync low-prio stream");

        if meta.supports_green_ctx && meta.sm_info.total_sms >= 40 {
            let ctrl = SiliconController::new(0).expect("SiliconController::new");

            // Verify 2-way close() zeroes handles and rejects post-close StreamRef borrows
            let mut sp2 = ctrl
                .create_split(8, false, true, None, true)
                .expect("2-way split");
            assert!(sp2.urgent_stream_ref().is_ok());
            sp2.close().expect("close sp2");
            assert!(sp2.is_closed());
            assert_eq!(sp2.urgent_stream(), 0);
            assert_eq!(sp2.background_stream(), 0);
            assert!(sp2.urgent_stream_ref().is_err());
            assert!(sp2.background_stream_ref().is_err());

            // Verify 4-way split + concurrent %smid disjointness + post-close zeroing
            let mut nsplit = ctrl
                .create_nway_split(&[8, 8, 16, 8], false, true, None, true)
                .expect("4-way Green Context split");
            assert_eq!(nsplit.partition_count(), 4);
            let sum_sms: i32 = nsplit.sm_counts().iter().sum();
            assert_eq!(sum_sms, meta.sm_info.total_sms);

            let sets = ctrl
                .probe_nway_sm_ids(&nsplit, 256, 3_000_000)
                .expect("probe_nway_sm_ids");
            assert_eq!(sets.len(), 4);
            for (idx, sm_set) in sets.iter().enumerate() {
                assert_eq!(sm_set.len(), nsplit.sm_counts()[idx] as usize);
            }
            nsplit.close().expect("close nway split");
            assert!(nsplit.is_closed());
            assert_eq!(nsplit.partition_count(), 0);
            assert!(nsplit.streams().is_empty());
            assert!(nsplit.stream_ref(0).is_err());
        }
    }

    #[cfg(any(feature = "cuda", feature = "driver"))]
    #[test]
    fn silicon_driver_parity_graphs_l2_throttled_triad_and_lazy_ctx() {
        let cnt = match device_count() {
            Ok(c) => c,
            Err(err) => {
                if cfg!(feature = "live-gpu-tests") {
                    panic!("Expected CUDA device_count under live-gpu-tests: {err}");
                }
                return;
            }
        };
        if cnt <= 0 {
            if cfg!(feature = "live-gpu-tests") {
                panic!("Expected >= 1 GPU under live-gpu-tests");
            }
            return;
        }

        // Verify parameterless constructors work on a fresh OS thread without prior SiliconController::new().
        let lazy_handle = std::thread::spawn(|| {
            let s = CudaStream::new().expect("lazy CudaStream::new");
            let ev_start = CudaEvent::new(true).expect("lazy CudaEvent::new");
            let ev_end = CudaEvent::new(true).expect("lazy CudaEvent::new");
            let mut buf = CudaBuffer::alloc_f32(256).expect("lazy CudaBuffer::alloc_f32");
            buf.fill_f32(s.stream_ref(), 256, 77).expect("fill_f32");
            ev_start.record(s.stream_ref()).expect("ev_start");
            ev_end.record(s.stream_ref()).expect("ev_end");
            ev_end.synchronize().expect("ev_end sync");
            assert!(ev_start.elapsed_ms(&ev_end).expect("elapsed_ms") >= 0.0);
            set_device(0).expect("set_device(0)");
        });
        lazy_handle.join().expect("lazy thread panicked");

        let ctrl = SiliconController::new(0).expect("SiliconController::new(0)");
        let stream = CudaStream::new().expect("CudaStream::new");

        // 1. Throttled Triad + Set Flag kernel parity
        let n_vec4: i32 = 256;
        let n_f32: usize = (n_vec4 as usize) * 4;
        let mut a = CudaBuffer::alloc_f32(n_f32).expect("alloc a");
        let mut b = CudaBuffer::alloc_f32(n_f32).expect("alloc b");
        let mut c = CudaBuffer::alloc_f32(n_f32).expect("alloc c");
        let mut flag = CudaBuffer::alloc_i32(1).expect("alloc flag");
        a.copy_from_slice_h2d(&vec![1.5f32; n_f32]).expect("h2d a");
        b.copy_from_slice_h2d(&vec![2.0f32; n_f32]).expect("h2d b");
        flag.memset_i32(0, 1).expect("memset flag 0");

        ctrl.launch_set_flag(stream.stream_ref(), &mut flag, 1)
            .expect("launch_set_flag");
        ctrl.launch_stream_triad_throttled(
            stream.stream_ref(),
            &a,
            &b,
            &mut c,
            2.5,
            n_vec4,
            16,
            &flag,
            100,
            64,
        )
        .expect("launch_stream_triad_throttled");
        ctrl.stream_synchronize(stream.stream_ref())
            .expect("sync throttled triad");

        let mut host_flag = [0i32; 1];
        flag.copy_to_slice_d2h(&mut host_flag).expect("d2h flag");
        assert_eq!(host_flag[0], 1);

        let mut host_c = vec![0.0f32; n_f32];
        c.copy_to_slice_d2h(&mut host_c).expect("d2h c");
        assert!((host_c[0] - 6.5).abs() < 1e-4, "got {}", host_c[0]);

        // Error-code parity checks across driver and cuda backends
        assert!(matches!(
            ctrl.launch_stream_triad(stream.stream_ref(), &a, &b, &mut c, 2.5, n_vec4, 0),
            Err(CoreWeirError::Cuda { code: -1, .. })
        ));
        assert!(matches!(
            ctrl.launch_stream_triad_throttled(
                stream.stream_ref(),
                &a,
                &b,
                &mut c,
                2.5,
                n_vec4,
                0,
                &flag,
                100,
                64,
            ),
            Err(CoreWeirError::Cuda { code: -1, .. })
        ));
        assert!(matches!(
            ctrl.launch_stream_triad_throttled(
                stream.stream_ref(),
                &a,
                &b,
                &mut c,
                2.5,
                n_vec4,
                16,
                &flag,
                100,
                0,
            ),
            Err(CoreWeirError::Cuda { code: -1, .. })
        ));
        assert!(matches!(
            ctrl.launch_fma_compute(stream.stream_ref(), &mut c, n_f32 as i32, 0, 16),
            Err(CoreWeirError::Cuda { code: -1, .. })
        ));

        // 2. L2 persisting cache query / limit / access policy window
        let (max_persist, max_window) = ctrl
            .query_max_persisting_l2_bytes()
            .expect("query_max_persisting_l2_bytes");
        if max_persist > 0 && max_window > 0 {
            let limit = (max_persist as u64).min(1024 * 1024);
            ctrl.set_persisting_l2_limit(limit)
                .expect("set_persisting_l2_limit");
            ctrl.stream_set_l2_access_policy(
                stream.stream_ref(),
                a.ptr(),
                (n_f32 * 4) as u64,
                1.0,
                2,
                0,
            )
            .expect("stream_set_l2_access_policy");
            ctrl.stream_set_l2_access_policy(stream.stream_ref(), 0, 0, 0.0, 0, 0)
                .expect("reset l2 access policy");
            ctrl.set_persisting_l2_limit(0)
                .expect("release persisting l2 limit");
        }

        // 3. CUDA Graph capture + 3-arg instantiate + launch + close
        let mut smids = CudaBuffer::alloc_i32(64).expect("alloc smids");
        smids.memset_i32(-1, 64).expect("memset smids");
        let mut gexec = ctrl
            .graph_capture_probe_smids(stream.stream_ref(), &mut smids, 64, 50_000)
            .expect("graph_capture_probe_smids");
        assert_ne!(gexec.raw(), 0);
        assert!(!gexec.is_closed());
        gexec.launch(stream.stream_ref()).expect("graph launch");
        ctrl.stream_synchronize(stream.stream_ref())
            .expect("sync graph launch");
        let mut host_smids = vec![-1i32; 64];
        smids.copy_to_slice_d2h(&mut host_smids).expect("d2h smids");
        assert!(host_smids.iter().all(|&s| s >= 0));
        gexec.close().expect("graph close");
        assert!(gexec.is_closed());
        assert_eq!(gexec.raw(), 0);
        assert!(gexec.launch(stream.stream_ref()).is_err());
    }
}
