//! Zero-`nvcc` dynamic CUDA Driver (`nvcuda.dll` / `libcuda.so.1`) & cuBLAS loader.
//!
//! Loads precompiled GPU bytecode (`cuda/prebuilt/coreweir_kernels.fatbin` with
//! `coreweir_kernels.ptx` JIT fallback) via `cuModuleLoadData` / `cuModuleLoadDataEx`,
//! drives 2-way and N-way hardware Green Context SM partitions, launches `%smid`
//! probes and compute/memory kernels, and optionally discovers cuBLAS from system
//! or PyTorch libraries at runtime.

#![cfg(feature = "driver")]

mod abi;
mod context;
mod cublas;
mod loader;
mod wrappers;

pub use abi::{
    CuContext, CuDevResourceDesc, CuDevice, CuDevicePtr, CuEvent, CuFunction, CuGraph,
    CuGraphExec, CuGreenCtx, CuModule, CuResult, CuStream,
};
pub use context::DriverContext;
pub use cublas::{DriverCublasGemm, DynamicCublas};
pub use loader::CudaDriver;
pub use wrappers::{
    DriverBuffer, DriverEvent, DriverGraphExec, DriverGreenNwaySplit, DriverGreenSplit,
    DriverStream, DriverStreamRef,
};

#[cfg(test)]
mod tests {
    use super::abi::{CuDevResource, CuDevSmResourceGroupParams};
    use super::*;

    fn assert_send<T: Send>() {}

    #[test]
    fn driver_abi_sizes_and_send_traits() {
        #[cfg(target_pointer_width = "64")]
        assert_eq!(std::mem::size_of::<CuDevResource>(), 144);
        assert_eq!(std::mem::size_of::<CuDevSmResourceGroupParams>(), 64);

        assert_send::<DriverContext>();
        assert_send::<DriverStream>();
        assert_send::<DriverEvent>();
        assert_send::<DriverBuffer>();
        assert_send::<DriverGraphExec>();
        assert_send::<DriverGreenSplit>();
        assert_send::<DriverGreenNwaySplit>();
        assert_send::<DriverCublasGemm>();
    }

    #[test]
    fn live_driver_loads_embedded_kernels_and_verifies_green_ctx_smids() {
        let drv = match CudaDriver::load() {
            Ok(d) => d,
            Err(err) => {
                if cfg!(feature = "live-gpu-tests") {
                    panic!("Expected CUDA driver under live-gpu-tests: {err}");
                }
                return;
            }
        };
        let count = drv.device_count().expect("device_count");
        if count == 0 {
            if cfg!(feature = "live-gpu-tests") {
                panic!("Expected >= 1 GPU under live-gpu-tests");
            }
            return;
        }

        let ctx = drv.open_context(0).expect("open_context(0)");
        assert!(ctx.sm_info().total_sms > 0);
        if ctx.meta().supports_green_ctx && ctx.sm_info().total_sms >= 24 {
            let mut split = ctx.create_green_split(8, false, true).expect("2-way split");
            let mut u_buf = ctx.alloc_i32(256).expect("u_buf");
            let mut b_buf = ctx.alloc_i32(256).expect("b_buf");
            let (u_smids, b_smids) = ctx
                .probe_pair_sm_ids(
                    split.urgent_stream_ref().unwrap(),
                    split.background_stream_ref().unwrap(),
                    &mut u_buf,
                    &mut b_buf,
                    256,
                    2_000_000,
                )
                .expect("probe_pair_sm_ids");
            assert!(u_smids.is_disjoint(&b_smids));
            assert_eq!(u_smids.len(), split.urgent_sms() as usize);
            split.close().expect("close split");
            assert!(split.is_closed());
            assert!(split.urgent_stream_ref().is_err());

            if ctx.sm_info().total_sms >= 40 {
                let mut nsplit = ctx
                    .create_green_nway_split(&[8, 8, ctx.sm_info().total_sms - 16], false, true)
                    .expect("3-way split");
                let sets = ctx
                    .probe_nway_sm_ids(&nsplit, 256, 3_000_000)
                    .expect("probe_nway_sm_ids");
                assert_eq!(sets.len(), 3);
                nsplit.close().expect("close nway split");
                assert!(nsplit.is_closed());
            }
        }
    }

    #[test]
    fn drop_order_safety_and_cross_thread_launch() {
        let drv = match CudaDriver::load() {
            Ok(d) => d,
            Err(err) => {
                if cfg!(feature = "live-gpu-tests") {
                    panic!("Expected CUDA driver under live-gpu-tests: {err}");
                }
                return;
            }
        };
        if drv.device_count().unwrap_or(0) == 0 {
            if cfg!(feature = "live-gpu-tests") {
                panic!("Expected >= 1 GPU under live-gpu-tests");
            }
            return;
        }

        let ctx = drv.open_context(0).expect("open_context(0)");
        let stream = ctx.create_stream().expect("create_stream");
        let ev = ctx.create_event(true).expect("create_event");
        let mut buf = ctx.alloc_i32(64).expect("alloc_i32");

        // Move `DriverContext`, `DriverStream`, and `DriverBuffer` to a fresh OS thread with no
        // prior current CUDA context, and invoke `launch_fill_i32` without calling `make_current()`.
        let handle = std::thread::spawn(move || {
            ctx.launch_fill_i32(stream.stream_ref(), &mut buf, 42, 64)
                .expect("cross-thread launch_fill_i32 without explicit make_current");
            stream.synchronize().expect("stream sync after cross-thread launch");
            let mut host = vec![0i32; 64];
            buf.copy_to_slice_d2h(&mut host).expect("d2h readback");
            assert!(host.iter().all(|&v| v == 42));

            // Drop `DriverContext` BEFORE `DriverBuffer`, `DriverEvent`, and `DriverStream`.
            // `Arc<DriverContextInner>` keeps the primary context alive until all children drop.
            drop(ctx);

            ev.record(stream.stream_ref())
                .expect("record event after DriverContext drop");
            stream.synchronize().expect("stream sync after DriverContext drop");
            buf.memset_i32(7, 64)
                .expect("memset after DriverContext drop");
            buf.copy_to_slice_d2h(&mut host)
                .expect("d2h after DriverContext drop");
            assert!(host.iter().all(|&v| v == 7));

            drop(ev);
            drop(stream);
            drop(buf);
        });
        handle.join().expect("cross-thread drop-order test panicked");
    }
}
