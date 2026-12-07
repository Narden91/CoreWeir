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

use serde::{Deserialize, Serialize};

use crate::nvml::GpuSnapshot;

/// Maximum disjoint hardware Green Context SM partitions supported by `cw_create_green_n_split`.
pub const MAX_GREEN_PARTITIONS: usize = 8;

mod pod_sealed {
    pub trait Sealed {}
}

/// Sealed marker trait for plain-old-data (`Copy`, zero-padding, all-bit-patterns-valid)
/// numeric element types safe for raw host-device `cudaMemcpy` transfers.
///
/// Prevents writing arbitrary GPU bytes into `bool`, `char`, enums, `NonZero*`, or references
/// in safe Rust.
///
/// # Safety
/// Implementing types must be `Copy + 'static`, contain no padding or interior mutability,
/// and accept every bit pattern of `size_of::<Self>()` bytes as a valid initialized value.
pub unsafe trait CudaPod: Copy + 'static + pod_sealed::Sealed {}

macro_rules! impl_cuda_pod {
    ($($t:ty),* $(,)?) => {
        $(
            impl pod_sealed::Sealed for $t {}
            // SAFETY: Primitive numeric type with no padding where every bit pattern is valid.
            unsafe impl CudaPod for $t {}
        )*
    };
}

impl_cuda_pod!(u8, i8, u16, i16, u32, i32, u64, i64, usize, isize, f32, f64);

impl<T: CudaPod, const N: usize> pod_sealed::Sealed for [T; N] {}
// SAFETY: `[T; N]` has layout identical to `N` contiguous `T` values with zero padding.
unsafe impl<T: CudaPod, const N: usize> CudaPod for [T; N] {}

/// Hardware SM partitioning capabilities and memory topology for a CUDA device.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeviceSmInfo {
    /// CUDA device ordinal.
    pub device_index: i32,
    /// Device name reported by the CUDA runtime.
    pub device_name: String,
    /// Compute capability string (e.g. `"12.0"`).
    pub compute_capability: String,
    /// Total streaming multiprocessors on the device.
    pub total_sms: i32,
    /// Minimum SM partition size enforced by the driver (`0` when Green Contexts are unsupported).
    pub min_partition_size: i32,
    /// Co-scheduled SM alignment granularity (`0` when Green Contexts are unsupported).
    pub coscheduled_alignment: i32,
    /// Shared L2 cache capacity in MiB.
    pub l2_cache_mb: f64,
    /// Total GDDR7/HBM device memory in MiB.
    pub total_memory_mb: f64,
}

/// Extended CUDA device capability metadata including Green Context, workqueue,
/// stream-priority range, and PCI topology.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CudaDeviceMeta {
    /// CUDA device ordinal.
    pub device_index: i32,
    /// Hardware SM partitioning geometry and cache/memory sizes.
    pub sm_info: DeviceSmInfo,
    /// PCI domain:bus:device.function identifier (empty on non-PCI/SoC platforms).
    pub pci_bus_id: String,
    /// `true` iff hardware `CUgreenCtx` SM partitioning is empirically supported.
    pub supports_green_ctx: bool,
    /// `true` iff `CU_WORKQUEUE_SCOPE_GREEN_CTX_BALANCED` is empirically supported.
    pub supports_balanced_wq: bool,
    /// Numerically largest value (lowest scheduling priority) for CUDA stream priority.
    pub stream_priority_least: i32,
    /// Numerically smallest value (highest scheduling priority) for CUDA stream priority.
    pub stream_priority_greatest: i32,
}

/// Result of deterministic pre-partition safety validation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SafetyVerdict {
    /// `true` iff all SM alignment and thermal checks passed.
    pub passed: bool,
    /// Human-readable rejection reasons when `passed == false`.
    pub reasons: Vec<String>,
    /// Requested urgent SM count (or primary partition SM count in N-way splits).
    pub urgent_sms: i32,
    /// Remaining background SM count (`max(0, total_sms - urgent_sms)`).
    pub background_sms: i32,
}

/// Deterministic silicon safety check executed before allocating or switching 2-way Green Contexts.
pub fn evaluate_split_safety(
    sm_info: &DeviceSmInfo,
    urgent_sms: i32,
    snapshot: Option<&GpuSnapshot>,
    ignore_coscheduling: bool,
    min_thermal_headroom_c: f64,
    block_on_thermal_throttle: bool,
) -> SafetyVerdict {
    let mut reasons = Vec::new();
    let min_part = sm_info.min_partition_size;
    let align = if ignore_coscheduling {
        2
    } else {
        sm_info.coscheduled_alignment
    };

    if min_part <= 0 {
        reasons.push(
            "Device does not support hardware SM partitioning (min_partition_size <= 0)"
                .to_string(),
        );
    }
    if urgent_sms <= 0 || urgent_sms < min_part {
        reasons.push(format!(
            "Requested urgent SMs ({urgent_sms}) < hardware minimum ({min_part})"
        ));
    }
    if urgent_sms >= sm_info.total_sms {
        reasons.push(format!(
            "Requested urgent SMs ({urgent_sms}) leaves 0 SMs for background work"
        ));
    }

    let bg_sms = sm_info.total_sms - urgent_sms;
    if bg_sms > 0 && bg_sms < min_part {
        reasons.push(format!(
            "Background remainder ({bg_sms} SMs) < hardware minimum ({min_part})"
        ));
    }
    if align > 0 && (urgent_sms % align != 0) {
        reasons.push(format!(
            "Urgent SMs ({urgent_sms}) is not a multiple of alignment ({align} SMs)"
        ));
    }

    if let Some(snap) = snapshot {
        if let Some(headroom) = snap.thermal_headroom_c() {
            if headroom < min_thermal_headroom_c {
                reasons.push(format!(
                    "Thermal headroom {headroom:.1} C < {min_thermal_headroom_c:.1} C floor"
                ));
            }
        }
        if block_on_thermal_throttle && snap.is_thermal_throttled() {
            reasons.push(format!(
                "GPU actively thermal-throttled ({})",
                snap.throttle_labels.join(", ")
            ));
        }
    }

    SafetyVerdict {
        passed: reasons.is_empty(),
        reasons,
        urgent_sms,
        background_sms: bg_sms.max(0),
    }
}

/// Convenience safety check using CoreWeir defaults (`ignore_coscheduling = false`,
/// `min_thermal_headroom_c = 8.0`, `block_on_thermal_throttle = true`).
pub fn evaluate_split_safety_default(
    sm_info: &DeviceSmInfo,
    urgent_sms: i32,
    snapshot: Option<&GpuSnapshot>,
) -> SafetyVerdict {
    evaluate_split_safety(sm_info, urgent_sms, snapshot, false, 8.0, true)
}

/// Deterministic safety check for N-way (`2 <= k <= 8`) hardware Green Context SM splits.
///
/// Validates partition count bounds, minimum SM counts, co-scheduled alignment on the `k - 1`
/// explicitly carved partitions, remainder capacity for the final partition, and thermal headroom.
pub fn evaluate_nway_split_safety(
    sm_info: &DeviceSmInfo,
    min_sms_per_partition: &[i32],
    snapshot: Option<&GpuSnapshot>,
    ignore_coscheduling: bool,
    min_thermal_headroom_c: f64,
    block_on_thermal_throttle: bool,
) -> SafetyVerdict {
    let mut reasons = Vec::new();
    let k = min_sms_per_partition.len();
    let min_part = sm_info.min_partition_size;
    let align = if ignore_coscheduling {
        2
    } else {
        sm_info.coscheduled_alignment
    };

    if !(2..=MAX_GREEN_PARTITIONS).contains(&k) {
        reasons.push(format!(
            "Partition count ({k}) must be within 2..={MAX_GREEN_PARTITIONS}"
        ));
    }
    if min_part <= 0 {
        reasons.push(
            "Device does not support hardware SM partitioning (min_partition_size <= 0)"
                .to_string(),
        );
    }
    let eff_min = if min_part <= 0 {
        0
    } else if ignore_coscheduling {
        2
    } else {
        min_part
    };

    let mut carved_sum = 0i64;
    let mut total_requested = 0i64;
    for (idx, &req) in min_sms_per_partition.iter().enumerate() {
        if req <= 0 || (eff_min > 0 && req < eff_min) {
            reasons.push(format!(
                "Partition {idx} requested SMs ({req}) < hardware minimum ({eff_min})"
            ));
        }
        if k >= 2 && idx + 1 < k {
            if align > 0 && (req % align != 0) {
                reasons.push(format!(
                    "Partition {idx} SMs ({req}) is not a multiple of alignment ({align} SMs)"
                ));
            }
            carved_sum += i64::from(req.max(0));
        }
        total_requested += i64::from(req.max(0));
    }

    if total_requested > i64::from(sm_info.total_sms) {
        reasons.push(format!(
            "Requested SM sum ({total_requested}) exceeds total device SMs ({})",
            sm_info.total_sms
        ));
    } else if k >= 2 {
        let remainder = i64::from(sm_info.total_sms) - carved_sum;
        let final_req = i64::from(*min_sms_per_partition.last().unwrap_or(&0));
        if remainder <= 0 || remainder < i64::from(eff_min) || remainder < final_req {
            reasons.push(format!(
                "Final partition remainder ({remainder} SMs) < required floor ({})",
                final_req.max(i64::from(eff_min))
            ));
        }
    }

    if let Some(snap) = snapshot {
        if let Some(headroom) = snap.thermal_headroom_c() {
            if headroom < min_thermal_headroom_c {
                reasons.push(format!(
                    "Thermal headroom {headroom:.1} C < {min_thermal_headroom_c:.1} C floor"
                ));
            }
        }
        if block_on_thermal_throttle && snap.is_thermal_throttled() {
            reasons.push(format!(
                "GPU actively thermal-throttled ({})",
                snap.throttle_labels.join(", ")
            ));
        }
    }

    let primary = min_sms_per_partition.first().copied().unwrap_or(0);
    let bg = (sm_info.total_sms - primary).max(0);
    SafetyVerdict {
        passed: reasons.is_empty(),
        reasons,
        urgent_sms: primary,
        background_sms: bg,
    }
}

#[cfg(feature = "cuda")]
mod cuda_ffi {
    use std::cell::Cell;
    use std::collections::BTreeSet;
    use std::ffi::CStr;
    use std::marker::PhantomData;
    use std::os::raw::c_char;

    use crate::error::{CoreWeirError, Result};
    use crate::nvml::GpuSnapshot;

    use super::{
        evaluate_nway_split_safety, evaluate_split_safety, CudaDeviceMeta, CudaPod, DeviceSmInfo,
        MAX_GREEN_PARTITIONS,
    };

    // Marker making CUDA RAII wrappers `Send + !Sync` so handles owning mutable
    // C/driver state cannot race across concurrent `&T` references in safe Rust.
    type NotSync = PhantomData<Cell<()>>;

    extern "C" {
        fn cw_error_string(code: i32, buf: *mut c_char, cap: i32) -> i32;
        fn cw_device_count(out_count: *mut i32) -> i32;
        fn cw_can_access_peer(dev_a: i32, dev_b: i32, out_can_access: *mut i32) -> i32;
        fn cw_init_device(device_index: i32) -> i32;
        fn cw_set_device(device_index: i32) -> i32;
        fn cw_current_device(out_device_index: *mut i32) -> i32;
        fn cw_query_sm_info(
            device_index: i32,
            out_total_sms: *mut i32,
            out_min_partition: *mut i32,
            out_cosched_align: *mut i32,
            out_l2_bytes: *mut i32,
            out_total_mem_bytes: *mut u64,
            out_cc_major: *mut i32,
            out_cc_minor: *mut i32,
            out_name: *mut c_char,
            name_cap: i32,
        ) -> i32;
        fn cw_query_capabilities(
            device_index: i32,
            out_supports_green_ctx: *mut i32,
            out_supports_balanced_wq: *mut i32,
            out_prio_least: *mut i32,
            out_prio_greatest: *mut i32,
            out_pci_bus_id: *mut c_char,
            pci_cap: i32,
        ) -> i32;
        fn cw_create_green_split(
            device_index: i32,
            urgent_min_sms: i32,
            ignore_coscheduling: i32,
            enable_balanced_wq: i32,
            out_urgent_sms: *mut i32,
            out_bg_sms: *mut i32,
            out_gctx_urgent: *mut u64,
            out_stream_urgent: *mut u64,
            out_gctx_bg: *mut u64,
            out_stream_bg: *mut u64,
        ) -> i32;
        fn cw_destroy_green_split(
            gctx_urgent: u64,
            stream_urgent: u64,
            gctx_bg: u64,
            stream_bg: u64,
        ) -> i32;
        fn cw_create_green_n_split(
            device_index: i32,
            min_sms_per_partition: *const i32,
            num_partitions: i32,
            ignore_coscheduling: i32,
            enable_balanced_wq: i32,
            out_actual_sms: *mut i32,
            out_gctxs: *mut u64,
            out_streams: *mut u64,
        ) -> i32;
        fn cw_destroy_green_n_split(
            num_partitions: i32,
            gctxs: *const u64,
            streams: *const u64,
        ) -> i32;

        fn cw_stream_priority_range(
            device_index: i32,
            out_least: *mut i32,
            out_greatest: *mut i32,
        ) -> i32;
        fn cw_stream_create_with_priority(
            device_index: i32,
            priority: i32,
            out_stream: *mut u64,
        ) -> i32;
        fn cw_stream_create(out_stream: *mut u64) -> i32;
        fn cw_stream_destroy(stream: u64) -> i32;
        fn cw_stream_synchronize(stream: u64) -> i32;
        fn cw_device_synchronize() -> i32;

        fn cw_event_create(enable_timing: i32, out_event: *mut u64) -> i32;
        fn cw_event_destroy(event: u64) -> i32;
        fn cw_event_record(event: u64, stream: u64) -> i32;
        fn cw_event_query(event: u64, out_ready: *mut i32) -> i32;
        fn cw_event_synchronize(event: u64) -> i32;
        fn cw_event_elapsed_ms(start_ev: u64, end_ev: u64, out_ms: *mut f32) -> i32;

        fn cw_malloc(bytes: u64, out_ptr: *mut u64) -> i32;
        fn cw_free(ptr: u64) -> i32;
        fn cw_memcpy_h2d(dst: u64, src: *const std::ffi::c_void, bytes: u64) -> i32;
        fn cw_memcpy_d2h(dst: *mut std::ffi::c_void, src: u64, bytes: u64) -> i32;
        fn cw_memset_i32(dst: u64, val: i32, count: i32) -> i32;

        fn cw_launch_fill_f32(stream: u64, d_out: u64, n: i32, seed: u64) -> i32;
        fn cw_launch_fill_f16(
            stream: u64,
            d_out: u64,
            n: i32,
            seed: u64,
            half_range: f32,
        ) -> i32;
        fn cw_launch_probe_smids(
            stream: u64,
            d_smids: u64,
            n_blocks: i32,
            out_len: i32,
            spin_cycles: u64,
        ) -> i32;
        fn cw_launch_fma_compute(
            stream: u64,
            d_out: u64,
            n: i32,
            iters: i32,
            num_blocks: i32,
        ) -> i32;
        fn cw_launch_stream_triad(
            stream: u64,
            d_a: u64,
            d_b: u64,
            d_c: u64,
            alpha: f32,
            n_vec4: i32,
            num_blocks: i32,
        ) -> i32;
        fn cw_launch_stream_triad_throttled(
            stream: u64,
            d_a: u64,
            d_b: u64,
            d_c: u64,
            alpha: f32,
            n_vec4: i32,
            num_blocks: i32,
            d_flag: u64,
            throttle_ns: u32,
            check_stride: i32,
        ) -> i32;
        fn cw_launch_set_flag(stream: u64, d_flag: u64, value: i32) -> i32;
        fn cw_query_max_persisting_l2_bytes(
            device_index: i32,
            out_max_persisting_bytes: *mut i32,
            out_max_window_bytes: *mut i32,
        ) -> i32;
        fn cw_set_persisting_l2_limit(bytes: u64) -> i32;
        fn cw_stream_set_l2_access_policy(
            stream: u64,
            base_ptr: u64,
            num_bytes: u64,
            hit_ratio: f32,
            hit_prop: i32,
            miss_prop: i32,
        ) -> i32;
        fn cw_launch_urgent_reduce(
            stream: u64,
            d_in: u64,
            d_out: u64,
            n: i32,
            fma_steps: i32,
            num_blocks: i32,
        ) -> i32;
        fn cw_graph_capture_probe_smids(
            capture_stream: u64,
            d_smids: u64,
            n_blocks: i32,
            out_len: i32,
            spin_cycles: u64,
            out_graph_exec: *mut u64,
        ) -> i32;
        fn cw_graph_launch(graph_exec: u64, stream: u64) -> i32;
        fn cw_graph_exec_destroy(graph_exec: u64) -> i32;

        fn cw_cublas_create(
            workspace_bytes: u64,
            out_handle: *mut u64,
            out_workspace: *mut u64,
        ) -> i32;
        fn cw_cublas_destroy(handle: u64, workspace: u64) -> i32;
        fn cw_cublas_gemm_f16(
            handle: u64,
            stream: u64,
            m: i32,
            n: i32,
            k: i32,
            d_a: u64,
            d_b: u64,
            d_c: u64,
        ) -> i32;
    }

    /// Converts any non-zero CoreWeir/CUDA/cuBLAS status code into [`CoreWeirError::Cuda`].
    pub fn check_cw(code: i32) -> Result<()> {
        if code == 0 {
            return Ok(());
        }
        let mut buf = [0u8; 512];
        // SAFETY: `buf` is a valid writable stack buffer of length `buf.len()`.
        let _ = unsafe { cw_error_string(code, buf.as_mut_ptr().cast::<c_char>(), buf.len() as i32) };
        buf[buf.len() - 1] = 0;
        // SAFETY: `buf` contains a NUL byte.
        let message = unsafe { CStr::from_ptr(buf.as_ptr().cast::<c_char>()) }
            .to_string_lossy()
            .into_owned();
        Err(CoreWeirError::Cuda { code, message })
    }

    /// Zero-cost lifetime-bound borrow of a live non-null CUDA or Green Context stream handle.
    ///
    /// Safe Rust code can only obtain a `StreamRef<'a>` by borrowing an active [`CudaStream`],
    /// [`GreenContextSplit`], [`GreenContextNwaySplit`], or `GreenContextPool`, preventing
    /// arbitrary integer-to-pointer casts and use-after-close stream launches.
    #[derive(Debug, Copy, Clone, PartialEq, Eq)]
    pub struct StreamRef<'a> {
        handle: u64,
        _lt: PhantomData<&'a ()>,
    }

    impl<'a> StreamRef<'a> {
        /// Raw opaque `CUstream` / `cudaStream_t` pointer value (`uint64_t`).
        pub fn raw(self) -> u64 {
            self.handle
        }

        /// Wraps a raw `CUstream` / `cudaStream_t` handle without lifetime tracking.
        ///
        /// # Safety
        /// `handle` must be a valid, live CUDA stream handle on the target device that
        /// remains undestroyed for the entire lifetime `'a` and is not concurrently
        /// mutated/destroyed on another thread.
        pub unsafe fn from_raw_unchecked(handle: u64) -> Self {
            Self {
                handle,
                _lt: PhantomData,
            }
        }
    }

    /// Returns the number of visible CUDA devices (`Ok(0)` when no NVIDIA GPU is present).
    pub fn device_count() -> Result<i32> {
        let mut count = 0i32;
        // SAFETY: `count` is a valid mutable stack integer.
        check_cw(unsafe { cw_device_count(&mut count) })?;
        Ok(count)
    }

    /// Queries whether `dev_a` can directly access peer memory on `dev_b` via NVLink/PCIe P2P.
    pub fn can_access_peer(dev_a: i32, dev_b: i32) -> Result<bool> {
        let mut can = 0i32;
        // SAFETY: `can` is a valid mutable stack integer.
        check_cw(unsafe { cw_can_access_peer(dev_a, dev_b, &mut can) })?;
        Ok(can != 0)
    }

    /// Sets the calling host thread's active CUDA device (`cudaSetDevice`).
    pub fn set_device(device_index: i32) -> Result<()> {
        // SAFETY: Sets thread-local active CUDA device ordinal.
        check_cw(unsafe { cw_set_device(device_index) })
    }

    /// Queries the supported `(least_priority, greatest_priority)` stream priority bounds on `device_index`.
    ///
    /// Note: CUDA defines numerically smaller values as higher scheduling priority (e.g. `(0, -5)`).
    pub fn stream_priority_range(device_index: i32) -> Result<(i32, i32)> {
        let mut least = 0i32;
        let mut greatest = 0i32;
        // SAFETY: Output pointers are valid stack integers.
        check_cw(unsafe { cw_stream_priority_range(device_index, &mut least, &mut greatest) })?;
        Ok((least, greatest))
    }

    /// Queries full [`CudaDeviceMeta`] (SM geometry, Green Context & balanced workqueue support,
    /// stream priority bounds, and PCI bus ID) for `device_index`.
    pub fn query_device_meta(device_index: i32) -> Result<CudaDeviceMeta> {
        let sm_info = query_sm_info_uncached(device_index)?;
        let mut supports_green_ctx = 0i32;
        let mut supports_balanced_wq = 0i32;
        let mut prio_least = 0i32;
        let mut prio_greatest = 0i32;
        let mut pci_buf = [0u8; 64];

        // SAFETY: All output pointers and `pci_buf` are valid stack allocations.
        check_cw(unsafe {
            cw_query_capabilities(
                device_index,
                &mut supports_green_ctx,
                &mut supports_balanced_wq,
                &mut prio_least,
                &mut prio_greatest,
                pci_buf.as_mut_ptr().cast::<c_char>(),
                pci_buf.len() as i32,
            )
        })?;
        pci_buf[pci_buf.len() - 1] = 0;
        // SAFETY: `pci_buf` is NUL-terminated.
        let pci_bus_id = unsafe { CStr::from_ptr(pci_buf.as_ptr().cast::<c_char>()) }
            .to_string_lossy()
            .into_owned();

        Ok(CudaDeviceMeta {
            device_index,
            sm_info,
            pci_bus_id,
            supports_green_ctx: supports_green_ctx != 0,
            supports_balanced_wq: supports_balanced_wq != 0,
            stream_priority_least: prio_least,
            stream_priority_greatest: prio_greatest,
        })
    }

    /// RAII handle for a non-blocking CUDA stream (`Send + !Sync`).
    pub struct CudaStream {
        handle: u64,
        _not_sync: NotSync,
    }

    impl CudaStream {
        /// Creates a `cudaStreamNonBlocking` stream on the active device.
        pub fn new() -> Result<Self> {
            let mut handle = 0u64;
            // SAFETY: `handle` is a valid mutable pointer for the output stream handle.
            check_cw(unsafe { cw_stream_create(&mut handle) })?;
            Ok(Self {
                handle,
                _not_sync: PhantomData,
            })
        }

        /// Creates a `cudaStreamNonBlocking` stream on `device_index` with hardware `priority`
        /// (Tier-2 scheduling fallback for GPUs without Green Contexts).
        pub fn new_with_priority(device_index: i32, priority: i32) -> Result<Self> {
            let mut handle = 0u64;
            // SAFETY: `handle` is a valid mutable pointer for the output stream handle.
            check_cw(unsafe {
                cw_stream_create_with_priority(device_index, priority, &mut handle)
            })?;
            Ok(Self {
                handle,
                _not_sync: PhantomData,
            })
        }

        /// Lifetime-bound [`StreamRef`] for safe kernel launches and event recording.
        pub fn stream_ref(&self) -> StreamRef<'_> {
            StreamRef {
                handle: self.handle,
                _lt: PhantomData,
            }
        }

        /// Raw opaque CUDA stream handle (`uint64_t`) for metadata/FFI inspection.
        pub fn raw(&self) -> u64 {
            self.handle
        }

        /// Synchronizes all work submitted to this stream.
        pub fn synchronize(&self) -> Result<()> {
            // SAFETY: `self.handle` is a live CUDA stream owned by `Self`.
            check_cw(unsafe { cw_stream_synchronize(self.handle) })
        }
    }

    impl<'a> From<&'a CudaStream> for StreamRef<'a> {
        fn from(stream: &'a CudaStream) -> Self {
            stream.stream_ref()
        }
    }

    impl Drop for CudaStream {
        fn drop(&mut self) {
            if self.handle != 0 {
                // SAFETY: Destroys stream once on drop.
                unsafe {
                    let _ = cw_stream_destroy(self.handle);
                }
                self.handle = 0;
            }
        }
    }

    /// RAII handle for a CUDA event (`Send + !Sync`).
    pub struct CudaEvent {
        handle: u64,
        _not_sync: NotSync,
    }

    impl CudaEvent {
        /// Creates a CUDA event (`enable_timing = false` disables timing overhead for ring polling).
        pub fn new(enable_timing: bool) -> Result<Self> {
            let mut handle = 0u64;
            // SAFETY: `handle` is a valid mutable pointer for the output event handle.
            check_cw(unsafe { cw_event_create(i32::from(enable_timing), &mut handle) })?;
            Ok(Self {
                handle,
                _not_sync: PhantomData,
            })
        }

        /// Raw opaque CUDA event handle.
        pub fn raw(&self) -> u64 {
            self.handle
        }

        /// Records the event on `stream`.
        pub fn record(&self, stream: StreamRef<'_>) -> Result<()> {
            // SAFETY: `self.handle` is a live CUDA event and `stream` borrows a live CUDA stream.
            check_cw(unsafe { cw_event_record(self.handle, stream.raw()) })
        }

        /// Non-blocking completion check (`Ok(true)` when completed).
        pub fn query(&self) -> Result<bool> {
            let mut ready = 0i32;
            // SAFETY: `self.handle` is valid and `ready` is writable.
            check_cw(unsafe { cw_event_query(self.handle, &mut ready) })?;
            Ok(ready != 0)
        }

        /// Blocks the calling host thread until the event completes.
        pub fn synchronize(&self) -> Result<()> {
            // SAFETY: `self.handle` is a live CUDA event.
            check_cw(unsafe { cw_event_synchronize(self.handle) })
        }

        /// Computes elapsed GPU time in milliseconds from `self` (start) to `end`.
        pub fn elapsed_ms(&self, end: &CudaEvent) -> Result<f32> {
            let mut ms = 0.0f32;
            // SAFETY: Both event handles are live CUDA events.
            check_cw(unsafe { cw_event_elapsed_ms(self.handle, end.handle, &mut ms) })?;
            Ok(ms)
        }
    }

    impl Drop for CudaEvent {
        fn drop(&mut self) {
            if self.handle != 0 {
                // SAFETY: Destroys event once on drop.
                unsafe {
                    let _ = cw_event_destroy(self.handle);
                }
                self.handle = 0;
            }
        }
    }

    /// RAII device memory buffer allocated via `cudaMalloc` (`Send + !Sync`).
    pub struct CudaBuffer {
        ptr: u64,
        bytes: u64,
        device_index: i32,
        _not_sync: NotSync,
    }

    impl CudaBuffer {
        /// Allocates `bytes` bytes on the active CUDA device (`bytes > 0`).
        pub fn malloc_bytes(bytes: u64) -> Result<Self> {
            let mut dev = 0i32;
            // SAFETY: `dev` is a valid stack integer.
            check_cw(unsafe { cw_current_device(&mut dev) })?;
            let mut ptr = 0u64;
            // SAFETY: `ptr` is a valid output pointer.
            check_cw(unsafe { cw_malloc(bytes, &mut ptr) })?;
            Ok(Self {
                ptr,
                bytes,
                device_index: dev,
                _not_sync: PhantomData,
            })
        }

        /// Allocates device memory for `len` `f32` elements.
        pub fn alloc_f32(len: usize) -> Result<Self> {
            let bytes = (len as u64)
                .checked_mul(std::mem::size_of::<f32>() as u64)
                .ok_or_else(|| CoreWeirError::Cuda {
                    code: -1,
                    message: "alloc_f32 byte count overflow".to_string(),
                })?;
            Self::malloc_bytes(bytes)
        }

        /// Allocates device memory for `len` IEEE-754 `f16` elements (`u16` storage).
        pub fn alloc_f16(len: usize) -> Result<Self> {
            let bytes = (len as u64)
                .checked_mul(2)
                .ok_or_else(|| CoreWeirError::Cuda {
                    code: -1,
                    message: "alloc_f16 byte count overflow".to_string(),
                })?;
            Self::malloc_bytes(bytes)
        }

        /// Allocates device memory for `len` `i32` elements.
        pub fn alloc_i32(len: usize) -> Result<Self> {
            let bytes = (len as u64)
                .checked_mul(std::mem::size_of::<i32>() as u64)
                .ok_or_else(|| CoreWeirError::Cuda {
                    code: -1,
                    message: "alloc_i32 byte count overflow".to_string(),
                })?;
            Self::malloc_bytes(bytes)
        }

        /// Raw CUDA device pointer (`uint64_t`).
        pub fn ptr(&self) -> u64 {
            self.ptr
        }

        /// Allocation size in bytes.
        pub fn bytes(&self) -> u64 {
            self.bytes
        }

        /// Device ordinal on which this buffer was allocated.
        pub fn device_index(&self) -> i32 {
            self.device_index
        }

        /// Copies a plain-old-data (`CudaPod`) host slice to the start of this device buffer.
        pub fn copy_from_slice_h2d<T: CudaPod>(&mut self, src: &[T]) -> Result<()> {
            let copy_bytes = std::mem::size_of_val(src) as u64;
            if copy_bytes > self.bytes {
                return Err(CoreWeirError::Cuda {
                    code: -4,
                    message: format!(
                        "H2D copy of {copy_bytes} bytes exceeds buffer size {} bytes",
                        self.bytes
                    ),
                });
            }
            // SAFETY: Ensures active CUDA device matches buffer owner before H2D copy.
            check_cw(unsafe { cw_set_device(self.device_index) })?;
            // SAFETY: `self.ptr` owns at least `copy_bytes` on device and `src` is a valid Pod slice.
            check_cw(unsafe { cw_memcpy_h2d(self.ptr, src.as_ptr().cast(), copy_bytes) })
        }

        /// Copies device bytes from the start of this buffer into a plain-old-data (`CudaPod`) `dst`.
        pub fn copy_to_slice_d2h<T: CudaPod>(&self, dst: &mut [T]) -> Result<()> {
            let copy_bytes = std::mem::size_of_val(dst) as u64;
            if copy_bytes > self.bytes {
                return Err(CoreWeirError::Cuda {
                    code: -4,
                    message: format!(
                        "D2H copy of {copy_bytes} bytes exceeds buffer size {} bytes",
                        self.bytes
                    ),
                });
            }
            // SAFETY: Ensures active CUDA device matches buffer owner before D2H copy.
            check_cw(unsafe { cw_set_device(self.device_index) })?;
            // SAFETY: `self.ptr` owns at least `copy_bytes` on device and `dst` is a valid writable `CudaPod` slice.
            check_cw(unsafe { cw_memcpy_d2h(dst.as_mut_ptr().cast(), self.ptr, copy_bytes) })
        }

        /// Fills `count` `i32` elements with `val` synchronously.
        pub fn memset_i32(&mut self, val: i32, count: i32) -> Result<()> {
            if count < 0 || (count as u64) * 4 > self.bytes {
                return Err(CoreWeirError::Cuda {
                    code: -1,
                    message: format!(
                        "memset_i32 count {count} out of range for {} bytes",
                        self.bytes
                    ),
                });
            }
            // SAFETY: Ensures active CUDA device matches buffer owner before memset/launch.
            check_cw(unsafe { cw_set_device(self.device_index) })?;
            // SAFETY: `self.ptr` is device-allocated and bounds-checked above.
            check_cw(unsafe { cw_memset_i32(self.ptr, val, count) })
        }

        /// Deterministic zero-mean bounded `f32` fill in `[-0.5, 0.5]` on `stream`.
        pub fn fill_f32(&mut self, stream: StreamRef<'_>, n: i32, seed: u64) -> Result<()> {
            if n <= 0 || (n as u64) * 4 > self.bytes {
                return Err(CoreWeirError::Cuda {
                    code: -1,
                    message: format!("fill_f32 n={n} out of range for {} bytes", self.bytes),
                });
            }
            // SAFETY: Ensures active CUDA device matches buffer owner.
            check_cw(unsafe { cw_set_device(self.device_index) })?;
            // SAFETY: `stream` borrows a live stream and `self.ptr` bounds are checked above.
            check_cw(unsafe { cw_launch_fill_f32(stream.raw(), self.ptr, n, seed) })
        }

        /// Deterministic zero-mean bounded `f16` fill in `[-half_range, half_range]` on `stream`.
        pub fn fill_f16(
            &mut self,
            stream: StreamRef<'_>,
            n: i32,
            seed: u64,
            half_range: f32,
        ) -> Result<()> {
            if n <= 0 || (n as u64) * 2 > self.bytes {
                return Err(CoreWeirError::Cuda {
                    code: -1,
                    message: format!("fill_f16 n={n} out of range for {} bytes", self.bytes),
                });
            }
            // SAFETY: Ensures active CUDA device matches buffer owner.
            check_cw(unsafe { cw_set_device(self.device_index) })?;
            // SAFETY: `stream` borrows a live stream and `self.ptr` bounds are checked above.
            check_cw(unsafe { cw_launch_fill_f16(stream.raw(), self.ptr, n, seed, half_range) })
        }
    }

    impl Drop for CudaBuffer {
        fn drop(&mut self) {
            if self.ptr != 0 {
                // SAFETY: Selects owning device and frees device pointer once on drop.
                unsafe {
                    let _ = cw_set_device(self.device_index);
                    let _ = cw_free(self.ptr);
                }
                self.ptr = 0;
            }
        }
    }

    /// RAII handle for an instantiated CUDA executable graph (`CUgraphExec`, `Send + !Sync`).
    pub struct CudaGraphExec {
        handle: u64,
        device_index: i32,
        closed: bool,
        _not_sync: NotSync,
    }

    impl CudaGraphExec {
        /// Captures `kernel_probe_smids` on `stream` and instantiates a reusable executable graph.
        pub fn capture_probe_smids(
            stream: StreamRef<'_>,
            smids: &mut CudaBuffer,
            num_blocks: i32,
            spin_cycles: u64,
        ) -> Result<Self> {
            if num_blocks <= 0 || (num_blocks as u64) * 4 > smids.bytes() {
                return Err(CoreWeirError::Cuda {
                    code: -4,
                    message: format!(
                        "capture_probe_smids buffer too small or invalid num_blocks={num_blocks} (bytes={})",
                        smids.bytes()
                    ),
                });
            }
            // SAFETY: Ensures active CUDA device matches buffer owner before stream capture.
            check_cw(unsafe { cw_set_device(smids.device_index()) })?;
            let mut handle = 0u64;
            // SAFETY: `stream` borrows a live CUDA stream, `smids` owns at least `num_blocks * 4`
            // bytes on device, and `handle` is a valid mutable stack pointer.
            check_cw(unsafe {
                cw_graph_capture_probe_smids(
                    stream.raw(),
                    smids.ptr(),
                    num_blocks,
                    num_blocks,
                    spin_cycles,
                    &mut handle,
                )
            })?;
            Ok(Self {
                handle,
                device_index: smids.device_index(),
                closed: false,
                _not_sync: PhantomData,
            })
        }

        /// Raw opaque `CUgraphExec` handle (`0` after `close()`).
        pub fn raw(&self) -> u64 {
            self.handle
        }

        /// Returns `true` if [`Self::close`] has already been called.
        pub fn is_closed(&self) -> bool {
            self.closed
        }

        /// Enqueues this executable graph onto `stream`.
        pub fn launch(&self, stream: StreamRef<'_>) -> Result<()> {
            if self.closed || self.handle == 0 {
                return Err(CoreWeirError::Cuda {
                    code: -1,
                    message: "CudaGraphExec is closed".to_string(),
                });
            }
            // SAFETY: `self.handle` is a live `CUgraphExec` and `stream` borrows a live CUDA stream.
            check_cw(unsafe { cw_graph_launch(self.handle, stream.raw()) })
        }

        /// Destroys the underlying `CUgraphExec` handle and zeroes it.
        pub fn close(&mut self) -> Result<()> {
            if self.closed {
                return Ok(());
            }
            self.closed = true;
            let handle = std::mem::replace(&mut self.handle, 0);
            // SAFETY: Ensures owning device is active and destroys `CUgraphExec` once.
            unsafe {
                let _ = cw_set_device(self.device_index);
            }
            check_cw(unsafe { cw_graph_exec_destroy(handle) })
        }
    }

    impl Drop for CudaGraphExec {
        fn drop(&mut self) {
            if !self.closed {
                let _ = self.close();
            }
        }
    }

    /// Dedicated per-stream cuBLAS context + pre-allocated workspace (`Send + !Sync`).
    pub struct CublasGemm {
        handle: u64,
        workspace: u64,
        _not_sync: NotSync,
    }

    impl CublasGemm {
        /// Creates a dedicated cuBLAS context and pre-allocates `workspace_bytes` on the active device.
        pub fn new(workspace_bytes: u64) -> Result<Self> {
            let mut handle = 0u64;
            let mut workspace = 0u64;
            // SAFETY: Output pointers are valid stack references.
            check_cw(unsafe { cw_cublas_create(workspace_bytes, &mut handle, &mut workspace) })?;
            Ok(Self {
                handle,
                workspace,
                _not_sync: PhantomData,
            })
        }

        /// Executes row-major `C[m,n] = A[m,k] * B[k,n]` in FP16 with FP32 Tensor Core accumulation.
        ///
        /// Takes `&mut self` because `cublasSetStream` + `cublasSetWorkspace` mutate the underlying
        /// cuBLAS context, and `c: &mut CudaBuffer` so `C` cannot alias `A` or `B` in safe Rust.
        #[allow(clippy::too_many_arguments)]
        pub fn gemm_f16(
            &mut self,
            stream: StreamRef<'_>,
            m: i32,
            n: i32,
            k: i32,
            a: &CudaBuffer,
            b: &CudaBuffer,
            c: &mut CudaBuffer,
        ) -> Result<()> {
            if m <= 0 || n <= 0 || k <= 0 {
                return Err(CoreWeirError::Cuda {
                    code: -1,
                    message: format!(
                        "gemm_f16 dimensions must be positive (m={m}, n={n}, k={k})"
                    ),
                });
            }
            let need_a = (m as u64) * (k as u64) * 2;
            let need_b = (k as u64) * (n as u64) * 2;
            let need_c = (m as u64) * (n as u64) * 2;
            if a.bytes() < need_a || b.bytes() < need_b || c.bytes() < need_c {
                return Err(CoreWeirError::Cuda {
                    code: -4,
                    message: format!(
                        "gemm_f16 buffer too small (need A={need_a}, B={need_b}, C={need_c}; got {}, {}, {})",
                        a.bytes(),
                        b.bytes(),
                        c.bytes()
                    ),
                });
            }
            // SAFETY: Exclusive `&mut self`, live `stream`, and validated non-aliasing buffer bounds.
            check_cw(unsafe {
                cw_cublas_gemm_f16(
                    self.handle,
                    stream.raw(),
                    m,
                    n,
                    k,
                    a.ptr(),
                    b.ptr(),
                    c.ptr(),
                )
            })
        }
    }

    impl Drop for CublasGemm {
        fn drop(&mut self) {
            if self.handle != 0 || self.workspace != 0 {
                // SAFETY: Destroys context and frees workspace once on drop.
                unsafe {
                    let _ = cw_cublas_destroy(self.handle, self.workspace);
                }
                self.handle = 0;
                self.workspace = 0;
            }
        }
    }

    /// RAII handle for two hardware-isolated CUDA Green Context SM partitions (`Send + !Sync`).
    pub struct GreenContextSplit {
        urgent_sms: i32,
        background_sms: i32,
        gctx_urgent: u64,
        stream_urgent: u64,
        gctx_bg: u64,
        stream_bg: u64,
        closed: bool,
        _not_sync: NotSync,
    }

    impl GreenContextSplit {
        /// Returns `true` if [`Self::close`] has already been called.
        pub fn is_closed(&self) -> bool {
            self.closed
        }

        /// SMs assigned to the urgent partition (`0` after `close()`).
        pub fn urgent_sms(&self) -> i32 {
            self.urgent_sms
        }

        /// Remainder SMs assigned to the background partition (`0` after `close()`).
        pub fn background_sms(&self) -> i32 {
            self.background_sms
        }

        /// Raw urgent CUDA stream handle (`0` after `close()`).
        pub fn urgent_stream(&self) -> u64 {
            self.stream_urgent
        }

        /// Raw background CUDA stream handle (`0` after `close()`).
        pub fn background_stream(&self) -> u64 {
            self.stream_bg
        }

        /// Lifetime-bound borrow of the urgent Green Context stream (`Err` if closed).
        pub fn urgent_stream_ref(&self) -> Result<StreamRef<'_>> {
            if self.closed || self.stream_urgent == 0 {
                return Err(CoreWeirError::Cuda {
                    code: -1,
                    message: "GreenContextSplit is closed; urgent stream unavailable".to_string(),
                });
            }
            Ok(StreamRef {
                handle: self.stream_urgent,
                _lt: PhantomData,
            })
        }

        /// Lifetime-bound borrow of the background Green Context stream (`Err` if closed).
        pub fn background_stream_ref(&self) -> Result<StreamRef<'_>> {
            if self.closed || self.stream_bg == 0 {
                return Err(CoreWeirError::Cuda {
                    code: -1,
                    message: "GreenContextSplit is closed; background stream unavailable"
                        .to_string(),
                });
            }
            Ok(StreamRef {
                handle: self.stream_bg,
                _lt: PhantomData,
            })
        }

        /// Explicitly synchronizes both Green Context streams, destroys handles, and zeroes all fields.
        pub fn close(&mut self) -> Result<()> {
            if self.closed {
                return Ok(());
            }
            self.closed = true;
            let g_u = std::mem::replace(&mut self.gctx_urgent, 0);
            let s_u = std::mem::replace(&mut self.stream_urgent, 0);
            let g_b = std::mem::replace(&mut self.gctx_bg, 0);
            let s_b = std::mem::replace(&mut self.stream_bg, 0);
            self.urgent_sms = 0;
            self.background_sms = 0;

            // SAFETY: Synchronizes both Green Context streams before destroying streams & contexts.
            check_cw(unsafe { cw_destroy_green_split(g_u, s_u, g_b, s_b) })
        }
    }

    impl Drop for GreenContextSplit {
        fn drop(&mut self) {
            if !self.closed {
                let _ = self.close();
            }
        }
    }

    /// RAII handle for `k` (`2 <= k <= 8`) disjoint hardware CUDA Green Context SM partitions (`Send + !Sync`).
    pub struct GreenContextNwaySplit {
        sm_counts: Vec<i32>,
        gctxs: Vec<u64>,
        streams: Vec<u64>,
        closed: bool,
        _not_sync: NotSync,
    }

    impl GreenContextNwaySplit {
        /// Returns `true` if [`Self::close`] has already been called.
        pub fn is_closed(&self) -> bool {
            self.closed
        }

        /// Number of disjoint Green Context partitions in this split (`0` after `close()`).
        pub fn partition_count(&self) -> usize {
            self.sm_counts.len()
        }

        /// Actual hardware SM count assigned to each partition (`len == partition_count()`).
        pub fn sm_counts(&self) -> &[i32] {
            &self.sm_counts
        }

        /// Raw non-blocking CUDA stream handles bound to each partition (`empty` after `close()`).
        pub fn streams(&self) -> &[u64] {
            &self.streams
        }

        /// Returns the raw stream handle for `index`, if open and in bounds.
        pub fn stream(&self, index: usize) -> Option<u64> {
            self.streams.get(index).copied()
        }

        /// Lifetime-bound borrow of partition `index`'s CUDA stream (`Err` if closed or out of bounds).
        pub fn stream_ref(&self, index: usize) -> Result<StreamRef<'_>> {
            if self.closed {
                return Err(CoreWeirError::Cuda {
                    code: -1,
                    message: "GreenContextNwaySplit is closed".to_string(),
                });
            }
            let handle = self
                .streams
                .get(index)
                .copied()
                .filter(|&h| h != 0)
                .ok_or_else(|| CoreWeirError::Cuda {
                    code: -1,
                    message: format!(
                        "Partition stream index {index} out of bounds (0..{})",
                        self.streams.len()
                    ),
                })?;
            Ok(StreamRef {
                handle,
                _lt: PhantomData,
            })
        }

        /// Synchronizes every partition stream, destroys all handles, and clears stored state.
        pub fn close(&mut self) -> Result<()> {
            if self.closed {
                return Ok(());
            }
            self.closed = true;
            let mut gctxs = std::mem::take(&mut self.gctxs);
            let mut streams = std::mem::take(&mut self.streams);
            self.sm_counts.clear();

            // SAFETY: `gctxs` and `streams` have equal length `<= MAX_GREEN_PARTITIONS`.
            let res = check_cw(unsafe {
                cw_destroy_green_n_split(gctxs.len() as i32, gctxs.as_ptr(), streams.as_ptr())
            });
            gctxs.fill(0);
            streams.fill(0);
            res
        }
    }

    impl Drop for GreenContextNwaySplit {
        fn drop(&mut self) {
            if !self.closed {
                let _ = self.close();
            }
        }
    }

    /// Native CUDA silicon controller caching device SM info and launching multi-arch kernels (`Send + !Sync`).
    pub struct SiliconController {
        device_index: i32,
        sm_info: DeviceSmInfo,
        _not_sync: NotSync,
    }

    impl SiliconController {
        /// Initializes CUDA on `device_index` once and caches [`DeviceSmInfo`].
        pub fn new(device_index: i32) -> Result<Self> {
            // SAFETY: Initializes CUDA driver/runtime primary context on `device_index`.
            check_cw(unsafe { cw_init_device(device_index) })?;
            let sm_info = query_sm_info_uncached(device_index)?;
            Ok(Self {
                device_index,
                sm_info,
                _not_sync: PhantomData,
            })
        }

        /// Ensures the calling host thread's active CUDA device is `self.device_index`.
        pub fn bind_device(&self) -> Result<()> {
            // SAFETY: Calls `cudaSetDevice(self.device_index)`.
            check_cw(unsafe { cw_set_device(self.device_index) })
        }

        /// Device index controlled by this instance.
        pub fn device_index(&self) -> i32 {
            self.device_index
        }

        /// Cached device SM partitioning and memory metadata.
        pub fn sm_info(&self) -> &DeviceSmInfo {
            &self.sm_info
        }

        /// Queries full [`CudaDeviceMeta`] for this controller's device.
        pub fn query_meta(&self) -> Result<CudaDeviceMeta> {
            query_device_meta(self.device_index)
        }

        /// Creates a 2-way hardware Green Context SM split with optional balanced workqueue isolation.
        pub fn create_split(
            &self,
            urgent_min_sms: i32,
            ignore_coscheduling: bool,
            enable_balanced_wq: bool,
            snapshot: Option<&GpuSnapshot>,
            enforce_safety: bool,
        ) -> Result<GreenContextSplit> {
            if enforce_safety {
                let verdict = evaluate_split_safety(
                    &self.sm_info,
                    urgent_min_sms,
                    snapshot,
                    ignore_coscheduling,
                    8.0,
                    true,
                );
                if !verdict.passed {
                    return Err(CoreWeirError::Cuda {
                        code: -3,
                        message: format!(
                            "Silicon safety check rejected SM split: {}",
                            verdict.reasons.join("; ")
                        ),
                    });
                }
            }

            let mut u_sms = 0i32;
            let mut b_sms = 0i32;
            let mut g_u = 0u64;
            let mut s_u = 0u64;
            let mut g_b = 0u64;
            let mut s_b = 0u64;

            // SAFETY: All output pointers are valid mutable stack references.
            check_cw(unsafe {
                cw_create_green_split(
                    self.device_index,
                    urgent_min_sms,
                    i32::from(ignore_coscheduling),
                    i32::from(enable_balanced_wq),
                    &mut u_sms,
                    &mut b_sms,
                    &mut g_u,
                    &mut s_u,
                    &mut g_b,
                    &mut s_b,
                )
            })?;

            Ok(GreenContextSplit {
                urgent_sms: u_sms,
                background_sms: b_sms,
                gctx_urgent: g_u,
                stream_urgent: s_u,
                gctx_bg: g_b,
                stream_bg: s_b,
                closed: false,
                _not_sync: PhantomData,
            })
        }

        /// Creates an N-way (`2 <= k <= 8`) hardware Green Context SM split.
        pub fn create_nway_split(
            &self,
            min_sms_per_partition: &[i32],
            ignore_coscheduling: bool,
            enable_balanced_wq: bool,
            snapshot: Option<&GpuSnapshot>,
            enforce_safety: bool,
        ) -> Result<GreenContextNwaySplit> {
            let k = min_sms_per_partition.len();
            if !(2..=MAX_GREEN_PARTITIONS).contains(&k) {
                return Err(CoreWeirError::Cuda {
                    code: -1,
                    message: format!(
                        "create_nway_split requires 2..={MAX_GREEN_PARTITIONS} partitions, got {k}"
                    ),
                });
            }
            if enforce_safety {
                let verdict = evaluate_nway_split_safety(
                    &self.sm_info,
                    min_sms_per_partition,
                    snapshot,
                    ignore_coscheduling,
                    8.0,
                    true,
                );
                if !verdict.passed {
                    return Err(CoreWeirError::Cuda {
                        code: -3,
                        message: format!(
                            "Silicon safety check rejected N-way SM split: {}",
                            verdict.reasons.join("; ")
                        ),
                    });
                }
            }

            let mut actual_sms = vec![0i32; k];
            let mut gctxs = vec![0u64; k];
            let mut streams = vec![0u64; k];

            // SAFETY: Input and output slices all have length `k` (`2 <= k <= MAX_GREEN_PARTITIONS`).
            check_cw(unsafe {
                cw_create_green_n_split(
                    self.device_index,
                    min_sms_per_partition.as_ptr(),
                    k as i32,
                    i32::from(ignore_coscheduling),
                    i32::from(enable_balanced_wq),
                    actual_sms.as_mut_ptr(),
                    gctxs.as_mut_ptr(),
                    streams.as_mut_ptr(),
                )
            })?;

            Ok(GreenContextNwaySplit {
                sm_counts: actual_sms,
                gctxs,
                streams,
                closed: false,
                _not_sync: PhantomData,
            })
        }

        /// Launches `num_blocks` single-warp probes on `stream` and returns observed `%smid`s.
        ///
        /// Returns an error if any block reports `-1` (intra-kernel SM migration or unlaunched slot).
        pub fn probe_sm_ids(
            &self,
            stream: StreamRef<'_>,
            num_blocks: i32,
            spin_cycles: u64,
        ) -> Result<BTreeSet<i32>> {
            if num_blocks <= 0 {
                return Err(CoreWeirError::Cuda {
                    code: -1,
                    message: format!("num_blocks must be positive, got {num_blocks}"),
                });
            }
            self.bind_device()?;
            let mut buf = CudaBuffer::alloc_i32(num_blocks as usize)?;
            buf.memset_i32(-1, num_blocks)?;
            // SAFETY: `stream` borrows a live stream and `buf` holds `num_blocks` `i32` slots.
            check_cw(unsafe {
                cw_launch_probe_smids(
                    stream.raw(),
                    buf.ptr(),
                    num_blocks,
                    num_blocks,
                    spin_cycles,
                )
            })?;
            self.stream_synchronize(stream)?;

            let mut host = vec![-1i32; num_blocks as usize];
            buf.copy_to_slice_d2h(&mut host)?;

            let mut smids = BTreeSet::new();
            for (block_idx, &smid) in host.iter().enumerate() {
                if smid < 0 {
                    return Err(CoreWeirError::Cuda {
                        code: -3,
                        message: format!(
                            "SM probe block {block_idx} reported -1 (intra-kernel SM migration or incomplete execution)"
                        ),
                    });
                }
                smids.insert(smid);
            }
            Ok(smids)
        }

        /// Concurrently launches `%smid` probes across all `k` streams of `split`, verifies
        /// zero intra-kernel SM migration, and enforces pairwise SM disjointness across partitions.
        pub fn probe_nway_sm_ids(
            &self,
            split: &GreenContextNwaySplit,
            num_blocks: i32,
            spin_cycles: u64,
        ) -> Result<Vec<BTreeSet<i32>>> {
            if split.is_closed() {
                return Err(CoreWeirError::Cuda {
                    code: -1,
                    message: "probe_nway_sm_ids rejected closed GreenContextNwaySplit".to_string(),
                });
            }
            let k = split.partition_count();
            if k < 2 {
                return Err(CoreWeirError::Cuda {
                    code: -1,
                    message: "probe_nway_sm_ids requires an active N-way split".to_string(),
                });
            }
            if num_blocks <= 0 {
                return Err(CoreWeirError::Cuda {
                    code: -1,
                    message: format!("num_blocks must be positive, got {num_blocks}"),
                });
            }

            self.bind_device()?;
            let mut bufs = Vec::with_capacity(k);
            for _ in 0..k {
                let mut buf = CudaBuffer::alloc_i32(num_blocks as usize)?;
                buf.memset_i32(-1, num_blocks)?;
                bufs.push(buf);
            }

            // Launch all k partition probes concurrently before synchronizing so active
            // blocks occupy their respective Green Contexts simultaneously on silicon.
            for (i, buf) in bufs.iter().enumerate() {
                let s_ref = split.stream_ref(i)?;
                // SAFETY: `s_ref` borrows `split` and `buf` owns `num_blocks` `i32` slots.
                check_cw(unsafe {
                    cw_launch_probe_smids(
                        s_ref.raw(),
                        buf.ptr(),
                        num_blocks,
                        num_blocks,
                        spin_cycles,
                    )
                })?;
            }
            for i in 0..k {
                self.stream_synchronize(split.stream_ref(i)?)?;
            }

            let mut sets = Vec::with_capacity(k);
            let mut host = vec![-1i32; num_blocks as usize];
            for (part_idx, buf) in bufs.iter().enumerate() {
                buf.copy_to_slice_d2h(&mut host)?;
                let mut smids = BTreeSet::new();
                for (block_idx, &smid) in host.iter().enumerate() {
                    if smid < 0 {
                        return Err(CoreWeirError::Cuda {
                            code: -3,
                            message: format!(
                                "Partition {part_idx} SM probe block {block_idx} reported -1 (SM migration or incomplete execution)"
                            ),
                        });
                    }
                    smids.insert(smid);
                }
                let cap = split.sm_counts()[part_idx] as usize;
                if smids.len() > cap {
                    return Err(CoreWeirError::Cuda {
                        code: -3,
                        message: format!(
                            "Partition {part_idx} observed {} distinct SMs exceeding allocated {} SMs",
                            smids.len(),
                            cap
                        ),
                    });
                }
                sets.push(smids);
            }

            for i in 0..k {
                for j in (i + 1)..k {
                    if !sets[i].is_disjoint(&sets[j]) {
                        return Err(CoreWeirError::Cuda {
                            code: -3,
                            message: format!(
                                "Partitions {i} and {j} share hardware SMs ({:?} vs {:?})",
                                sets[i], sets[j]
                            ),
                        });
                    }
                }
            }

            Ok(sets)
        }

        /// Launches the compute-bound FP32 FMA kernel on `stream`.
        pub fn launch_fma_compute(
            &self,
            stream: StreamRef<'_>,
            out: &mut CudaBuffer,
            n: i32,
            iters: i32,
            num_blocks: i32,
        ) -> Result<()> {
            if n <= 0 || (n as u64) * 4 > out.bytes() {
                return Err(CoreWeirError::Cuda {
                    code: -4,
                    message: format!("fma_compute buffer too small for n={n}"),
                });
            }
            self.bind_device()?;
            // SAFETY: `stream` is live and pointer/bounds are validated above.
            check_cw(unsafe { cw_launch_fma_compute(stream.raw(), out.ptr(), n, iters, num_blocks) })
        }

        /// Launches the `float4` streaming triad kernel (`c = a + alpha * b`) on `stream`.
        #[allow(clippy::too_many_arguments)]
        pub fn launch_stream_triad(
            &self,
            stream: StreamRef<'_>,
            a: &CudaBuffer,
            b: &CudaBuffer,
            c: &mut CudaBuffer,
            alpha: f32,
            n_vec4: i32,
            num_blocks: i32,
        ) -> Result<()> {
            let need_bytes = (n_vec4.max(0) as u64) * 16;
            if n_vec4 <= 0
                || a.bytes() < need_bytes
                || b.bytes() < need_bytes
                || c.bytes() < need_bytes
            {
                return Err(CoreWeirError::Cuda {
                    code: -4,
                    message: format!("stream_triad buffer too small for n_vec4={n_vec4}"),
                });
            }
            self.bind_device()?;
            // SAFETY: `stream` is live; pointers, alignment, and dimensions validated in C ABI and above.
            check_cw(unsafe {
                cw_launch_stream_triad(
                    stream.raw(),
                    a.ptr(),
                    b.ptr(),
                    c.ptr(),
                    alpha,
                    n_vec4,
                    num_blocks,
                )
            })
        }

        /// Launches the cooperative DRAM-throttled `float4` streaming triad kernel on `stream`.
        #[allow(clippy::too_many_arguments)]
        pub fn launch_stream_triad_throttled(
            &self,
            stream: StreamRef<'_>,
            a: &CudaBuffer,
            b: &CudaBuffer,
            c: &mut CudaBuffer,
            alpha: f32,
            n_vec4: i32,
            num_blocks: i32,
            flag: &CudaBuffer,
            throttle_ns: u32,
            check_stride: i32,
        ) -> Result<()> {
            let need_bytes = (n_vec4.max(0) as u64) * 16;
            if n_vec4 <= 0
                || a.bytes() < need_bytes
                || b.bytes() < need_bytes
                || c.bytes() < need_bytes
                || flag.bytes() < 4
            {
                return Err(CoreWeirError::Cuda {
                    code: -4,
                    message: format!(
                        "stream_triad_throttled buffer too small for n_vec4={n_vec4}"
                    ),
                });
            }
            self.bind_device()?;
            // SAFETY: `stream` is live; pointers, alignment, and bounds validated above and in C ABI.
            check_cw(unsafe {
                cw_launch_stream_triad_throttled(
                    stream.raw(),
                    a.ptr(),
                    b.ptr(),
                    c.ptr(),
                    alpha,
                    n_vec4,
                    num_blocks,
                    flag.ptr(),
                    throttle_ns,
                    check_stride,
                )
            })
        }

        /// Writes an `i32` flag on `stream` (L2-visible via `__threadfence`).
        pub fn launch_set_flag(
            &self,
            stream: StreamRef<'_>,
            flag: &mut CudaBuffer,
            value: i32,
        ) -> Result<()> {
            if flag.bytes() < 4 {
                return Err(CoreWeirError::Cuda {
                    code: -4,
                    message: format!("launch_set_flag requires >= 4 bytes, got {}", flag.bytes()),
                });
            }
            self.bind_device()?;
            // SAFETY: `stream` is live and `flag` owns at least 4 bytes on device.
            check_cw(unsafe { cw_launch_set_flag(stream.raw(), flag.ptr(), value) })
        }

        /// Queries `(max_persisting_l2_bytes, max_access_policy_window_bytes)` for this device.
        pub fn query_max_persisting_l2_bytes(&self) -> Result<(i32, i32)> {
            let mut max_persist = 0i32;
            let mut max_window = 0i32;
            // SAFETY: Output pointers are valid stack integers.
            check_cw(unsafe {
                cw_query_max_persisting_l2_bytes(
                    self.device_index,
                    &mut max_persist,
                    &mut max_window,
                )
            })?;
            Ok((max_persist, max_window))
        }

        /// Sets `CU_LIMIT_PERSISTING_L2_CACHE_SIZE` on this controller's active CUDA context (`0` to release).
        pub fn set_persisting_l2_limit(&self, bytes: u64) -> Result<()> {
            self.bind_device()?;
            // SAFETY: Active CUDA context is bound to this thread above.
            check_cw(unsafe { cw_set_persisting_l2_limit(bytes) })
        }

        /// Applies `CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW` to `stream` (`num_bytes == 0` resets).
        pub fn stream_set_l2_access_policy(
            &self,
            stream: StreamRef<'_>,
            base_ptr: u64,
            num_bytes: u64,
            hit_ratio: f32,
            hit_prop: i32,
            miss_prop: i32,
        ) -> Result<()> {
            self.bind_device()?;
            // SAFETY: `stream` borrows a live CUDA stream and arguments are validated in C ABI.
            check_cw(unsafe {
                cw_stream_set_l2_access_policy(
                    stream.raw(),
                    base_ptr,
                    num_bytes,
                    hit_ratio,
                    hit_prop,
                    miss_prop,
                )
            })
        }

        /// Captures `kernel_probe_smids` on `stream` and instantiates a reusable [`CudaGraphExec`].
        pub fn graph_capture_probe_smids(
            &self,
            stream: StreamRef<'_>,
            smids: &mut CudaBuffer,
            num_blocks: i32,
            spin_cycles: u64,
        ) -> Result<CudaGraphExec> {
            self.bind_device()?;
            CudaGraphExec::capture_probe_smids(stream, smids, num_blocks, spin_cycles)
        }

        /// Launches the latency-critical warp-shuffle reduction kernel on `stream`.
        pub fn launch_urgent_reduce(
            &self,
            stream: StreamRef<'_>,
            input: &CudaBuffer,
            out: &mut CudaBuffer,
            n: i32,
            fma_steps: i32,
            num_blocks: i32,
        ) -> Result<()> {
            if n <= 0
                || num_blocks <= 0
                || (n as u64) * 4 > input.bytes()
                || (num_blocks as u64) * 4 > out.bytes()
            {
                return Err(CoreWeirError::Cuda {
                    code: -4,
                    message: format!(
                        "urgent_reduce buffer too small for n={n}, num_blocks={num_blocks}"
                    ),
                });
            }
            self.bind_device()?;
            // SAFETY: `stream` is live and buffer sizes are validated above.
            check_cw(unsafe {
                cw_launch_urgent_reduce(
                    stream.raw(),
                    input.ptr(),
                    out.ptr(),
                    n,
                    fma_steps,
                    num_blocks,
                )
            })
        }

        /// Synchronizes a specific CUDA or Green Context stream.
        pub fn stream_synchronize(&self, stream: StreamRef<'_>) -> Result<()> {
            self.bind_device()?;
            // SAFETY: `stream` borrows a live CUDA stream.
            check_cw(unsafe { cw_stream_synchronize(stream.raw()) })
        }

        /// Synchronizes all work on this controller's CUDA device.
        pub fn device_synchronize(&self) -> Result<()> {
            self.bind_device()?;
            // SAFETY: Calls `cudaDeviceSynchronize`.
            check_cw(unsafe { cw_device_synchronize() })
        }
    }

    fn query_sm_info_uncached(device_index: i32) -> Result<DeviceSmInfo> {
        let mut total_sms = 0i32;
        let mut min_partition = 0i32;
        let mut cosched_align = 0i32;
        let mut l2_bytes = 0i32;
        let mut total_mem_bytes = 0u64;
        let mut cc_major = 0i32;
        let mut cc_minor = 0i32;
        let mut name_buf = [0u8; 256];

        // SAFETY: All output pointers and `name_buf` are valid stack allocations.
        check_cw(unsafe {
            cw_query_sm_info(
                device_index,
                &mut total_sms,
                &mut min_partition,
                &mut cosched_align,
                &mut l2_bytes,
                &mut total_mem_bytes,
                &mut cc_major,
                &mut cc_minor,
                name_buf.as_mut_ptr().cast::<c_char>(),
                name_buf.len() as i32,
            )
        })?;
        name_buf[name_buf.len() - 1] = 0;
        // SAFETY: `name_buf` is NUL-terminated.
        let device_name = unsafe { CStr::from_ptr(name_buf.as_ptr().cast::<c_char>()) }
            .to_string_lossy()
            .into_owned();

        Ok(DeviceSmInfo {
            device_index,
            device_name,
            compute_capability: format!("{cc_major}.{cc_minor}"),
            total_sms,
            min_partition_size: min_partition,
            coscheduled_alignment: cosched_align,
            l2_cache_mb: f64::from(l2_bytes) / (1024.0 * 1024.0),
            total_memory_mb: (total_mem_bytes as f64) / (1024.0 * 1024.0),
        })
    }
}

#[cfg(feature = "cuda")]
pub use cuda_ffi::*;

#[cfg(all(feature = "driver", not(feature = "cuda")))]
mod driver_backend {
    use std::cell::{Cell, RefCell};
    use std::collections::{BTreeSet, HashMap};
    use std::marker::PhantomData;
    use std::sync::{Arc, Mutex};

    use crate::cuda_driver::{
        CudaDriver, DriverBuffer, DriverContext, DriverCublasGemm, DriverEvent, DriverGraphExec,
        DriverGreenNwaySplit, DriverGreenSplit, DriverStream, DriverStreamRef, DynamicCublas,
    };
    use crate::error::{CoreWeirError, Result};
    use crate::nvml::GpuSnapshot;

    use super::{
        evaluate_nway_split_safety, evaluate_split_safety, CudaDeviceMeta, CudaPod, DeviceSmInfo,
        MAX_GREEN_PARTITIONS,
    };

    type NotSync = PhantomData<Cell<()>>;

    struct ThreadDriverState {
        driver: Option<Arc<CudaDriver>>,
        contexts: HashMap<i32, DriverContext>,
        active_device: i32,
    }

    thread_local! {
        static ACTIVE_DRIVER_STATE: RefCell<ThreadDriverState> = RefCell::new(ThreadDriverState {
            driver: None,
            contexts: HashMap::new(),
            active_device: 0,
        });
    }

    static CUBLAS_CACHE: Mutex<Option<Arc<DynamicCublas>>> = Mutex::new(None);

    fn load_driver_in_state(state: &mut ThreadDriverState) -> Result<Arc<CudaDriver>> {
        if let Some(drv) = &state.driver {
            return Ok(Arc::clone(drv));
        }
        let drv = CudaDriver::load()?;
        state.driver = Some(Arc::clone(&drv));
        Ok(drv)
    }

    fn ensure_ctx_in_state<'a>(
        state: &'a mut ThreadDriverState,
        device_index: i32,
    ) -> Result<&'a DriverContext> {
        if device_index < 0 {
            return Err(CoreWeirError::Cuda {
                code: -1,
                message: format!("device_index must be >= 0, got {device_index}"),
            });
        }
        if !state.contexts.contains_key(&device_index) {
            let drv = load_driver_in_state(state)?;
            let ctx = drv.open_context(device_index)?;
            state.contexts.insert(device_index, ctx);
        }
        let ctx = state
            .contexts
            .get(&device_index)
            .expect("context inserted above");
        ctx.make_current()?;
        Ok(ctx)
    }

    fn with_driver<T>(f: impl FnOnce(&Arc<CudaDriver>) -> Result<T>) -> Result<T> {
        ACTIVE_DRIVER_STATE.with(|cell| {
            let mut state = cell.borrow_mut();
            let drv = load_driver_in_state(&mut state)?;
            f(&drv)
        })
    }

    fn with_device_ctx<T>(device_index: i32, f: impl FnOnce(&DriverContext) -> Result<T>) -> Result<T> {
        ACTIVE_DRIVER_STATE.with(|cell| {
            let mut state = cell.borrow_mut();
            let ctx = ensure_ctx_in_state(&mut state, device_index)?;
            f(ctx)
        })
    }

    fn with_active_ctx<T>(f: impl FnOnce(&DriverContext) -> Result<T>) -> Result<T> {
        ACTIVE_DRIVER_STATE.with(|cell| {
            let mut state = cell.borrow_mut();
            let active = state.active_device;
            let ctx = ensure_ctx_in_state(&mut state, active)?;
            f(ctx)
        })
    }

    fn discover_cublas_cached() -> Result<Arc<DynamicCublas>> {
        {
            let guard = CUBLAS_CACHE.lock().map_err(|_| CoreWeirError::Cuda {
                code: -5,
                message: "cuBLAS discovery cache mutex poisoned".to_string(),
            })?;
            if let Some(cublas) = &*guard {
                return Ok(Arc::clone(cublas));
            }
        }
        let discovered = DynamicCublas::discover()?;
        let mut guard = CUBLAS_CACHE.lock().map_err(|_| CoreWeirError::Cuda {
            code: -5,
            message: "cuBLAS discovery cache mutex poisoned".to_string(),
        })?;
        if let Some(existing) = &*guard {
            return Ok(Arc::clone(existing));
        }
        *guard = Some(Arc::clone(&discovered));
        Ok(discovered)
    }

    /// Converts any non-zero CoreWeir/CUDA/cuBLAS status code into [`CoreWeirError::Cuda`].
    pub fn check_cw(code: i32) -> Result<()> {
        if code == 0 {
            return Ok(());
        }
        let message = match code {
            -1 => "CW_ERR_INVALID_ARG: invalid argument, null pointer, or non-positive dimension"
                .to_string(),
            -2 => "CW_ERR_UNALIGNED_PTR: device pointer does not meet required alignment"
                .to_string(),
            -3 => {
                "CW_ERR_INVALID_SPLIT: invalid SM split or insufficient partition remainder"
                    .to_string()
            }
            -4 => "CW_ERR_BUFFER_TOO_SMALL: output buffer capacity is insufficient".to_string(),
            -5 => "CW_ERR_UNSUPPORTED: requested capability or feature is not supported"
                .to_string(),
            _ => format!("CoreWeir/CUDA status error ({code})"),
        };
        Err(CoreWeirError::Cuda { code, message })
    }

    /// Zero-cost lifetime-bound borrow of a live non-null CUDA or Green Context stream handle.
    #[derive(Debug, Copy, Clone, PartialEq, Eq)]
    pub struct StreamRef<'a> {
        handle: u64,
        _lt: PhantomData<&'a ()>,
    }

    impl<'a> StreamRef<'a> {
        /// Raw opaque `CUstream` / `cudaStream_t` pointer value (`uint64_t`).
        pub fn raw(self) -> u64 {
            self.handle
        }

        /// Wraps a raw `CUstream` / `cudaStream_t` handle without lifetime tracking.
        ///
        /// # Safety
        /// `handle` must be a valid, live CUDA stream handle on the target device that
        /// remains undestroyed for the entire lifetime `'a` and is not concurrently
        /// mutated/destroyed on another thread.
        pub unsafe fn from_raw_unchecked(handle: u64) -> Self {
            Self {
                handle,
                _lt: PhantomData,
            }
        }
    }

    /// Returns the number of visible CUDA devices (`Ok(0)` when no NVIDIA GPU is present).
    pub fn device_count() -> Result<i32> {
        with_driver(|drv| drv.device_count())
    }

    /// Queries whether `dev_a` can directly access peer memory on `dev_b` via NVLink/PCIe P2P.
    pub fn can_access_peer(dev_a: i32, dev_b: i32) -> Result<bool> {
        with_driver(|drv| drv.can_access_peer(dev_a, dev_b))
    }

    /// Sets the calling host thread's active CUDA device (`cuCtxSetCurrent` on primary context).
    pub fn set_device(device_index: i32) -> Result<()> {
        ACTIVE_DRIVER_STATE.with(|cell| {
            let mut state = cell.borrow_mut();
            let _ = ensure_ctx_in_state(&mut state, device_index)?;
            state.active_device = device_index;
            Ok(())
        })
    }

    /// Queries the supported `(least_priority, greatest_priority)` stream priority bounds on `device_index`.
    pub fn stream_priority_range(device_index: i32) -> Result<(i32, i32)> {
        with_device_ctx(device_index, |ctx| {
            let meta = ctx.meta();
            Ok((meta.stream_priority_least, meta.stream_priority_greatest))
        })
    }

    /// Queries full [`CudaDeviceMeta`] for `device_index`.
    pub fn query_device_meta(device_index: i32) -> Result<CudaDeviceMeta> {
        with_device_ctx(device_index, |ctx| Ok(ctx.meta().clone()))
    }

    /// RAII handle for a non-blocking CUDA stream (`Send + !Sync`).
    pub struct CudaStream {
        inner: DriverStream,
        _not_sync: NotSync,
    }

    impl CudaStream {
        /// Creates a non-blocking stream on the active device (lazily binding device `0` if unset).
        pub fn new() -> Result<Self> {
            let inner = with_active_ctx(|ctx| ctx.create_stream())?;
            Ok(Self {
                inner,
                _not_sync: PhantomData,
            })
        }

        /// Creates a non-blocking stream on `device_index` with hardware `priority`.
        pub fn new_with_priority(device_index: i32, priority: i32) -> Result<Self> {
            let inner =
                with_device_ctx(device_index, |ctx| ctx.create_stream_with_priority(priority))?;
            Ok(Self {
                inner,
                _not_sync: PhantomData,
            })
        }

        /// Lifetime-bound [`StreamRef`] for safe kernel launches and event recording.
        pub fn stream_ref(&self) -> StreamRef<'_> {
            StreamRef {
                handle: self.inner.raw(),
                _lt: PhantomData,
            }
        }

        /// Raw opaque CUDA stream handle (`uint64_t`) for metadata/FFI inspection.
        pub fn raw(&self) -> u64 {
            self.inner.raw()
        }

        /// Synchronizes all work submitted to this stream.
        pub fn synchronize(&self) -> Result<()> {
            self.inner.synchronize()
        }
    }

    impl<'a> From<&'a CudaStream> for StreamRef<'a> {
        fn from(stream: &'a CudaStream) -> Self {
            stream.stream_ref()
        }
    }

    /// RAII handle for a CUDA event (`Send + !Sync`).
    pub struct CudaEvent {
        inner: DriverEvent,
        _not_sync: NotSync,
    }

    impl CudaEvent {
        /// Creates a CUDA event on the active device (`enable_timing = false` disables timing overhead).
        pub fn new(enable_timing: bool) -> Result<Self> {
            let inner = with_active_ctx(|ctx| ctx.create_event(enable_timing))?;
            Ok(Self {
                inner,
                _not_sync: PhantomData,
            })
        }

        /// Raw opaque CUDA event handle.
        pub fn raw(&self) -> u64 {
            self.inner.raw()
        }

        /// Records the event on `stream`.
        pub fn record(&self, stream: StreamRef<'_>) -> Result<()> {
            // SAFETY: `stream` borrows a live CUDA stream handle.
            let sref = unsafe { DriverStreamRef::from_raw_u64_unchecked(stream.raw()) };
            self.inner.record(sref)
        }

        /// Non-blocking completion check (`Ok(true)` when completed).
        pub fn query(&self) -> Result<bool> {
            self.inner.query()
        }

        /// Blocks the calling host thread until the event completes.
        pub fn synchronize(&self) -> Result<()> {
            self.inner.synchronize()
        }

        /// Computes elapsed GPU time in milliseconds from `self` (start) to `end`.
        pub fn elapsed_ms(&self, end: &CudaEvent) -> Result<f32> {
            self.inner.elapsed_ms(&end.inner)
        }
    }

    /// RAII device memory buffer allocated via `cuMemAlloc` (`Send + !Sync`).
    pub struct CudaBuffer {
        inner: DriverBuffer,
        _not_sync: NotSync,
    }

    impl CudaBuffer {
        /// Allocates `bytes` bytes on the active CUDA device (`bytes > 0`).
        pub fn malloc_bytes(bytes: u64) -> Result<Self> {
            let nbytes = usize::try_from(bytes).map_err(|_| CoreWeirError::Cuda {
                code: -1,
                message: format!("malloc_bytes size {bytes} overflows usize"),
            })?;
            let inner = with_active_ctx(|ctx| ctx.alloc_bytes(nbytes))?;
            Ok(Self {
                inner,
                _not_sync: PhantomData,
            })
        }

        /// Allocates device memory for `len` `f32` elements.
        pub fn alloc_f32(len: usize) -> Result<Self> {
            let bytes = (len as u64)
                .checked_mul(std::mem::size_of::<f32>() as u64)
                .ok_or_else(|| CoreWeirError::Cuda {
                    code: -1,
                    message: "alloc_f32 byte count overflow".to_string(),
                })?;
            Self::malloc_bytes(bytes)
        }

        /// Allocates device memory for `len` IEEE-754 `f16` elements (`u16` storage).
        pub fn alloc_f16(len: usize) -> Result<Self> {
            let bytes = (len as u64)
                .checked_mul(2)
                .ok_or_else(|| CoreWeirError::Cuda {
                    code: -1,
                    message: "alloc_f16 byte count overflow".to_string(),
                })?;
            Self::malloc_bytes(bytes)
        }

        /// Allocates device memory for `len` `i32` elements.
        pub fn alloc_i32(len: usize) -> Result<Self> {
            let bytes = (len as u64)
                .checked_mul(std::mem::size_of::<i32>() as u64)
                .ok_or_else(|| CoreWeirError::Cuda {
                    code: -1,
                    message: "alloc_i32 byte count overflow".to_string(),
                })?;
            Self::malloc_bytes(bytes)
        }

        /// Raw CUDA device pointer (`uint64_t`).
        pub fn ptr(&self) -> u64 {
            self.inner.ptr()
        }

        /// Allocation size in bytes.
        pub fn bytes(&self) -> u64 {
            self.inner.bytes() as u64
        }

        /// Device ordinal on which this buffer was allocated.
        pub fn device_index(&self) -> i32 {
            self.inner.device_index()
        }

        /// Copies a plain-old-data (`CudaPod`) host slice to the start of this device buffer.
        pub fn copy_from_slice_h2d<T: CudaPod>(&mut self, src: &[T]) -> Result<()> {
            self.inner.copy_from_slice_h2d(src)
        }

        /// Copies device bytes from the start of this buffer into a plain-old-data (`CudaPod`) `dst`.
        pub fn copy_to_slice_d2h<T: CudaPod>(&self, dst: &mut [T]) -> Result<()> {
            self.inner.copy_to_slice_d2h(dst)
        }

        /// Fills `count` `i32` elements with `val` synchronously.
        pub fn memset_i32(&mut self, val: i32, count: i32) -> Result<()> {
            self.inner.memset_i32(val, count)
        }

        /// Deterministic zero-mean bounded `f32` fill in `[-0.5, 0.5]` on `stream`.
        pub fn fill_f32(&mut self, stream: StreamRef<'_>, n: i32, seed: u64) -> Result<()> {
            if n <= 0 || (n as u64) * 4 > self.bytes() {
                return Err(CoreWeirError::Cuda {
                    code: -1,
                    message: format!("fill_f32 n={n} out of range for {} bytes", self.bytes()),
                });
            }
            // SAFETY: `stream` borrows a live CUDA stream handle.
            let sref = unsafe { DriverStreamRef::from_raw_u64_unchecked(stream.raw()) };
            with_device_ctx(self.device_index(), |ctx| {
                ctx.launch_fill_f32(sref, &mut self.inner, n, seed)
            })
        }

        /// Deterministic zero-mean bounded `f16` fill in `[-half_range, half_range]` on `stream`.
        pub fn fill_f16(
            &mut self,
            stream: StreamRef<'_>,
            n: i32,
            seed: u64,
            half_range: f32,
        ) -> Result<()> {
            if n <= 0 || (n as u64) * 2 > self.bytes() {
                return Err(CoreWeirError::Cuda {
                    code: -1,
                    message: format!("fill_f16 n={n} out of range for {} bytes", self.bytes()),
                });
            }
            // SAFETY: `stream` borrows a live CUDA stream handle.
            let sref = unsafe { DriverStreamRef::from_raw_u64_unchecked(stream.raw()) };
            with_device_ctx(self.device_index(), |ctx| {
                ctx.launch_fill_f16(sref, &mut self.inner, n, seed, half_range)
            })
        }
    }

    /// RAII handle for an instantiated CUDA executable graph (`CUgraphExec`, `Send + !Sync`).
    pub struct CudaGraphExec {
        inner: DriverGraphExec,
        _not_sync: NotSync,
    }

    impl CudaGraphExec {
        /// Captures `kernel_probe_smids` on `stream` and instantiates a reusable executable graph.
        pub fn capture_probe_smids(
            stream: StreamRef<'_>,
            smids: &mut CudaBuffer,
            num_blocks: i32,
            spin_cycles: u64,
        ) -> Result<Self> {
            if num_blocks <= 0 || (num_blocks as u64) * 4 > smids.bytes() {
                return Err(CoreWeirError::Cuda {
                    code: -4,
                    message: format!(
                        "capture_probe_smids buffer too small or invalid num_blocks={num_blocks} (bytes={})",
                        smids.bytes()
                    ),
                });
            }
            // SAFETY: `stream` borrows a live CUDA stream handle.
            let sref = unsafe { DriverStreamRef::from_raw_u64_unchecked(stream.raw()) };
            let inner = with_device_ctx(smids.device_index(), |ctx| {
                ctx.graph_capture_probe_smids(sref, &mut smids.inner, num_blocks, spin_cycles)
            })?;
            Ok(Self {
                inner,
                _not_sync: PhantomData,
            })
        }

        /// Raw opaque `CUgraphExec` handle (`0` after `close()`).
        pub fn raw(&self) -> u64 {
            self.inner.raw()
        }

        /// Returns `true` if [`Self::close`] has already been called.
        pub fn is_closed(&self) -> bool {
            self.inner.is_closed()
        }

        /// Enqueues this executable graph onto `stream`.
        pub fn launch(&self, stream: StreamRef<'_>) -> Result<()> {
            // SAFETY: `stream` borrows a live CUDA stream handle.
            let sref = unsafe { DriverStreamRef::from_raw_u64_unchecked(stream.raw()) };
            self.inner.launch(sref)
        }

        /// Destroys the underlying `CUgraphExec` handle and zeroes it.
        pub fn close(&mut self) -> Result<()> {
            self.inner.close()
        }
    }

    /// Dedicated per-stream dynamic cuBLAS FP16 GEMM context + pre-allocated workspace (`Send + !Sync`).
    pub struct CublasGemm {
        inner: DriverCublasGemm,
        _not_sync: NotSync,
    }

    impl CublasGemm {
        /// Creates a dedicated cuBLAS context and pre-allocates `workspace_bytes` on the active device.
        pub fn new(workspace_bytes: u64) -> Result<Self> {
            let ws_bytes = usize::try_from(workspace_bytes).map_err(|_| CoreWeirError::Cuda {
                code: -1,
                message: format!("workspace_bytes {workspace_bytes} overflows usize"),
            })?;
            let cublas = discover_cublas_cached()?;
            let inner = with_active_ctx(|ctx| cublas.create_gemm(ctx, ws_bytes))?;
            Ok(Self {
                inner,
                _not_sync: PhantomData,
            })
        }

        /// Executes row-major `C[m,n] = A[m,k] * B[k,n]` in FP16 with FP32 Tensor Core accumulation.
        #[allow(clippy::too_many_arguments)]
        pub fn gemm_f16(
            &mut self,
            stream: StreamRef<'_>,
            m: i32,
            n: i32,
            k: i32,
            a: &CudaBuffer,
            b: &CudaBuffer,
            c: &mut CudaBuffer,
        ) -> Result<()> {
            // SAFETY: `stream` borrows a live CUDA stream handle.
            let sref = unsafe { DriverStreamRef::from_raw_u64_unchecked(stream.raw()) };
            self.inner
                .gemm_f16(sref, m, n, k, &a.inner, &b.inner, &mut c.inner)
        }
    }

    /// RAII handle for two hardware-isolated CUDA Green Context SM partitions (`Send + !Sync`).
    pub struct GreenContextSplit {
        inner: DriverGreenSplit,
        _not_sync: NotSync,
    }

    impl GreenContextSplit {
        /// Returns `true` if [`Self::close`] has already been called.
        pub fn is_closed(&self) -> bool {
            self.inner.is_closed()
        }

        /// SMs assigned to the urgent partition (`0` after `close()`).
        pub fn urgent_sms(&self) -> i32 {
            self.inner.urgent_sms()
        }

        /// Remainder SMs assigned to the background partition (`0` after `close()`).
        pub fn background_sms(&self) -> i32 {
            self.inner.background_sms()
        }

        /// Raw urgent CUDA stream handle (`0` after `close()`).
        pub fn urgent_stream(&self) -> u64 {
            self.inner.urgent_stream_u64()
        }

        /// Raw background CUDA stream handle (`0` after `close()`).
        pub fn background_stream(&self) -> u64 {
            self.inner.background_stream_u64()
        }

        /// Lifetime-bound borrow of the urgent Green Context stream (`Err` if closed).
        pub fn urgent_stream_ref(&self) -> Result<StreamRef<'_>> {
            let sref = self.inner.urgent_stream_ref()?;
            Ok(StreamRef {
                handle: sref.raw_u64(),
                _lt: PhantomData,
            })
        }

        /// Lifetime-bound borrow of the background Green Context stream (`Err` if closed).
        pub fn background_stream_ref(&self) -> Result<StreamRef<'_>> {
            let sref = self.inner.background_stream_ref()?;
            Ok(StreamRef {
                handle: sref.raw_u64(),
                _lt: PhantomData,
            })
        }

        /// Explicitly synchronizes both Green Context streams, destroys handles, and zeroes all fields.
        pub fn close(&mut self) -> Result<()> {
            self.inner.close()
        }
    }

    /// RAII handle for `k` (`2 <= k <= 8`) disjoint hardware CUDA Green Context SM partitions (`Send + !Sync`).
    pub struct GreenContextNwaySplit {
        inner: DriverGreenNwaySplit,
        streams_u64: Vec<u64>,
        _not_sync: NotSync,
    }

    impl GreenContextNwaySplit {
        /// Returns `true` if [`Self::close`] has already been called.
        pub fn is_closed(&self) -> bool {
            self.inner.is_closed()
        }

        /// Number of disjoint Green Context partitions in this split (`0` after `close()`).
        pub fn partition_count(&self) -> usize {
            self.inner.partition_count()
        }

        /// Actual hardware SM count assigned to each partition (`len == partition_count()`).
        pub fn sm_counts(&self) -> &[i32] {
            self.inner.sm_counts()
        }

        /// Raw non-blocking CUDA stream handles bound to each partition (`empty` after `close()`).
        pub fn streams(&self) -> &[u64] {
            &self.streams_u64
        }

        /// Returns the raw stream handle for `index`, if open and in bounds.
        pub fn stream(&self, index: usize) -> Option<u64> {
            self.streams_u64.get(index).copied()
        }

        /// Lifetime-bound borrow of partition `index`'s CUDA stream (`Err` if closed or out of bounds).
        pub fn stream_ref(&self, index: usize) -> Result<StreamRef<'_>> {
            let sref = self.inner.stream_ref(index)?;
            Ok(StreamRef {
                handle: sref.raw_u64(),
                _lt: PhantomData,
            })
        }

        /// Synchronizes every partition stream, destroys all handles, and clears stored state.
        pub fn close(&mut self) -> Result<()> {
            self.streams_u64.clear();
            self.inner.close()
        }
    }

    /// Native CUDA silicon controller caching device SM info and launching multi-arch kernels (`Send + !Sync`).
    pub struct SiliconController {
        ctx: DriverContext,
        _not_sync: NotSync,
    }

    impl SiliconController {
        /// Initializes CUDA Driver primary context on `device_index` and caches [`DeviceSmInfo`].
        pub fn new(device_index: i32) -> Result<Self> {
            set_device(device_index)?;
            let drv = with_driver(|d| Ok(Arc::clone(d)))?;
            let ctx = drv.open_context(device_index)?;
            Ok(Self {
                ctx,
                _not_sync: PhantomData,
            })
        }

        /// Ensures the calling host thread's active CUDA context is bound to `self.device_index()`.
        pub fn bind_device(&self) -> Result<()> {
            self.ctx.make_current()?;
            let dev_idx = self.ctx.device_index();
            ACTIVE_DRIVER_STATE.with(|cell| {
                if let Ok(mut state) = cell.try_borrow_mut() {
                    state.active_device = dev_idx;
                }
            });
            Ok(())
        }

        /// Device index controlled by this instance.
        pub fn device_index(&self) -> i32 {
            self.ctx.device_index()
        }

        /// Cached device SM partitioning and memory metadata.
        pub fn sm_info(&self) -> &DeviceSmInfo {
            self.ctx.sm_info()
        }

        /// Queries full [`CudaDeviceMeta`] for this controller's device.
        pub fn query_meta(&self) -> Result<CudaDeviceMeta> {
            Ok(self.ctx.meta().clone())
        }

        /// Creates a 2-way hardware Green Context SM split with optional balanced workqueue isolation.
        pub fn create_split(
            &self,
            urgent_min_sms: i32,
            ignore_coscheduling: bool,
            enable_balanced_wq: bool,
            snapshot: Option<&GpuSnapshot>,
            enforce_safety: bool,
        ) -> Result<GreenContextSplit> {
            if enforce_safety {
                let verdict = evaluate_split_safety(
                    self.ctx.sm_info(),
                    urgent_min_sms,
                    snapshot,
                    ignore_coscheduling,
                    8.0,
                    true,
                );
                if !verdict.passed {
                    return Err(CoreWeirError::Cuda {
                        code: -3,
                        message: format!(
                            "Silicon safety check rejected SM split: {}",
                            verdict.reasons.join("; ")
                        ),
                    });
                }
            }
            let inner = self.ctx.create_green_split(
                urgent_min_sms,
                ignore_coscheduling,
                enable_balanced_wq,
            )?;
            Ok(GreenContextSplit {
                inner,
                _not_sync: PhantomData,
            })
        }

        /// Creates an N-way (`2 <= k <= 8`) hardware Green Context SM split.
        pub fn create_nway_split(
            &self,
            min_sms_per_partition: &[i32],
            ignore_coscheduling: bool,
            enable_balanced_wq: bool,
            snapshot: Option<&GpuSnapshot>,
            enforce_safety: bool,
        ) -> Result<GreenContextNwaySplit> {
            let k = min_sms_per_partition.len();
            if !(2..=MAX_GREEN_PARTITIONS).contains(&k) {
                return Err(CoreWeirError::Cuda {
                    code: -1,
                    message: format!(
                        "create_nway_split requires 2..={MAX_GREEN_PARTITIONS} partitions, got {k}"
                    ),
                });
            }
            if enforce_safety {
                let verdict = evaluate_nway_split_safety(
                    self.ctx.sm_info(),
                    min_sms_per_partition,
                    snapshot,
                    ignore_coscheduling,
                    8.0,
                    true,
                );
                if !verdict.passed {
                    return Err(CoreWeirError::Cuda {
                        code: -3,
                        message: format!(
                            "Silicon safety check rejected N-way SM split: {}",
                            verdict.reasons.join("; ")
                        ),
                    });
                }
            }
            let inner = self.ctx.create_green_nway_split(
                min_sms_per_partition,
                ignore_coscheduling,
                enable_balanced_wq,
            )?;
            let mut streams_u64 = Vec::with_capacity(inner.partition_count());
            for i in 0..inner.partition_count() {
                streams_u64.push(inner.stream_u64(i).unwrap_or(0));
            }
            Ok(GreenContextNwaySplit {
                inner,
                streams_u64,
                _not_sync: PhantomData,
            })
        }

        /// Launches `num_blocks` single-warp probes on `stream` and returns observed `%smid`s.
        pub fn probe_sm_ids(
            &self,
            stream: StreamRef<'_>,
            num_blocks: i32,
            spin_cycles: u64,
        ) -> Result<BTreeSet<i32>> {
            // SAFETY: `stream` borrows a live CUDA stream handle.
            let sref = unsafe { DriverStreamRef::from_raw_u64_unchecked(stream.raw()) };
            self.ctx.probe_sm_ids(sref, num_blocks, spin_cycles)
        }

        /// Concurrently launches `%smid` probes across all `k` streams of `split`, verifies
        /// zero intra-kernel SM migration, and enforces pairwise SM disjointness across partitions.
        pub fn probe_nway_sm_ids(
            &self,
            split: &GreenContextNwaySplit,
            num_blocks: i32,
            spin_cycles: u64,
        ) -> Result<Vec<BTreeSet<i32>>> {
            self.ctx.probe_nway_sm_ids(&split.inner, num_blocks, spin_cycles)
        }

        /// Launches the compute-bound FP32 FMA kernel on `stream`.
        pub fn launch_fma_compute(
            &self,
            stream: StreamRef<'_>,
            out: &mut CudaBuffer,
            n: i32,
            iters: i32,
            num_blocks: i32,
        ) -> Result<()> {
            // SAFETY: `stream` borrows a live CUDA stream handle.
            let sref = unsafe { DriverStreamRef::from_raw_u64_unchecked(stream.raw()) };
            self.ctx
                .launch_fma_compute(sref, &mut out.inner, n, iters, num_blocks)
        }

        /// Launches the `float4` streaming triad kernel (`c = a + alpha * b`) on `stream`.
        #[allow(clippy::too_many_arguments)]
        pub fn launch_stream_triad(
            &self,
            stream: StreamRef<'_>,
            a: &CudaBuffer,
            b: &CudaBuffer,
            c: &mut CudaBuffer,
            alpha: f32,
            n_vec4: i32,
            num_blocks: i32,
        ) -> Result<()> {
            // SAFETY: `stream` borrows a live CUDA stream handle.
            let sref = unsafe { DriverStreamRef::from_raw_u64_unchecked(stream.raw()) };
            self.ctx
                .launch_stream_triad(sref, &a.inner, &b.inner, &mut c.inner, alpha, n_vec4, num_blocks)
        }

        /// Launches the cooperative DRAM-throttled `float4` streaming triad kernel on `stream`.
        #[allow(clippy::too_many_arguments)]
        pub fn launch_stream_triad_throttled(
            &self,
            stream: StreamRef<'_>,
            a: &CudaBuffer,
            b: &CudaBuffer,
            c: &mut CudaBuffer,
            alpha: f32,
            n_vec4: i32,
            num_blocks: i32,
            flag: &CudaBuffer,
            throttle_ns: u32,
            check_stride: i32,
        ) -> Result<()> {
            // SAFETY: `stream` borrows a live CUDA stream handle.
            let sref = unsafe { DriverStreamRef::from_raw_u64_unchecked(stream.raw()) };
            self.ctx.launch_stream_triad_throttled(
                sref,
                &a.inner,
                &b.inner,
                &mut c.inner,
                alpha,
                n_vec4,
                num_blocks,
                &flag.inner,
                throttle_ns,
                check_stride,
            )
        }

        /// Writes an `i32` flag on `stream` (L2-visible via `__threadfence`).
        pub fn launch_set_flag(
            &self,
            stream: StreamRef<'_>,
            flag: &mut CudaBuffer,
            value: i32,
        ) -> Result<()> {
            // SAFETY: `stream` borrows a live CUDA stream handle.
            let sref = unsafe { DriverStreamRef::from_raw_u64_unchecked(stream.raw()) };
            self.ctx.launch_set_flag(sref, &mut flag.inner, value)
        }

        /// Queries `(max_persisting_l2_bytes, max_access_policy_window_bytes)` for this device.
        pub fn query_max_persisting_l2_bytes(&self) -> Result<(i32, i32)> {
            self.ctx.query_max_persisting_l2_bytes()
        }

        /// Sets `CU_LIMIT_PERSISTING_L2_CACHE_SIZE` on this controller's active CUDA context (`0` to release).
        pub fn set_persisting_l2_limit(&self, bytes: u64) -> Result<()> {
            self.ctx.set_persisting_l2_limit(bytes)
        }

        /// Applies `CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW` to `stream` (`num_bytes == 0` resets).
        pub fn stream_set_l2_access_policy(
            &self,
            stream: StreamRef<'_>,
            base_ptr: u64,
            num_bytes: u64,
            hit_ratio: f32,
            hit_prop: i32,
            miss_prop: i32,
        ) -> Result<()> {
            // SAFETY: `stream` borrows a live CUDA stream handle.
            let sref = unsafe { DriverStreamRef::from_raw_u64_unchecked(stream.raw()) };
            self.ctx.stream_set_l2_access_policy(
                sref,
                base_ptr,
                num_bytes,
                hit_ratio,
                hit_prop,
                miss_prop,
            )
        }

        /// Captures `kernel_probe_smids` on `stream` and instantiates a reusable [`CudaGraphExec`].
        pub fn graph_capture_probe_smids(
            &self,
            stream: StreamRef<'_>,
            smids: &mut CudaBuffer,
            num_blocks: i32,
            spin_cycles: u64,
        ) -> Result<CudaGraphExec> {
            // SAFETY: `stream` borrows a live CUDA stream handle.
            let sref = unsafe { DriverStreamRef::from_raw_u64_unchecked(stream.raw()) };
            let inner = self.ctx.graph_capture_probe_smids(
                sref,
                &mut smids.inner,
                num_blocks,
                spin_cycles,
            )?;
            Ok(CudaGraphExec {
                inner,
                _not_sync: PhantomData,
            })
        }

        /// Launches the latency-critical warp-shuffle reduction kernel on `stream`.
        pub fn launch_urgent_reduce(
            &self,
            stream: StreamRef<'_>,
            input: &CudaBuffer,
            out: &mut CudaBuffer,
            n: i32,
            fma_steps: i32,
            num_blocks: i32,
        ) -> Result<()> {
            // SAFETY: `stream` borrows a live CUDA stream handle.
            let sref = unsafe { DriverStreamRef::from_raw_u64_unchecked(stream.raw()) };
            self.ctx
                .launch_urgent_reduce(sref, &input.inner, &mut out.inner, n, fma_steps, num_blocks)
        }

        /// Synchronizes a specific CUDA or Green Context stream.
        pub fn stream_synchronize(&self, stream: StreamRef<'_>) -> Result<()> {
            // SAFETY: `stream` borrows a live CUDA stream handle.
            let sref = unsafe { DriverStreamRef::from_raw_u64_unchecked(stream.raw()) };
            self.ctx.stream_synchronize(sref)
        }

        /// Synchronizes all work on this controller's CUDA device.
        pub fn device_synchronize(&self) -> Result<()> {
            self.ctx.synchronize()
        }
    }
}

#[cfg(all(feature = "driver", not(feature = "cuda")))]
pub use driver_backend::*;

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
