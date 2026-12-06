//! Safe RAII Rust bindings over the native `sm_120` CUDA C library (`cuda/coreweir_cuda.cu`).
//!
//! # Hardware Isolation Boundaries (`sm_120`, RTX 5080 Laptop GPU)
//! - `CUgreenCtx` partitions SMs (minimum 8 SMs, 8-SM co-scheduling alignment on
//!   60 total SMs, leaving 52/44/36 remainder SMs) and, when supported by the
//!   driver, isolates submission workqueues via `CU_WORKQUEUE_SCOPE_GREEN_CTX_BALANCED`.
//! - Green Contexts do **not** partition the shared 48 MB L2 cache, GDDR7 memory
//!   controllers, or PCIe bus. Memory-bandwidth-bound kernels saturate shared
//!   memory channels regardless of SM slicing.
//! - `cuDevSmResourceSplitByCount` guarantees structured co-scheduling for the
//!   urgent partition; the remainder (`bg_res`) is unstructured and subject to
//!   wave quantization on fixed-grid launches.

use std::collections::BTreeSet;
use std::ffi::CStr;
use std::os::raw::c_char;

use serde::{Deserialize, Serialize};

use crate::error::{CoreWeirError, Result};
use crate::nvml::GpuSnapshot;

extern "C" {
    fn cw_error_string(code: i32, buf: *mut c_char, cap: i32) -> i32;
    fn cw_init_device(device_index: i32) -> i32;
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
    fn cw_launch_urgent_reduce(
        stream: u64,
        d_in: u64,
        d_out: u64,
        n: i32,
        fma_steps: i32,
        num_blocks: i32,
    ) -> i32;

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
    // Ensure NUL-termination before reading via `CStr`.
    buf[buf.len() - 1] = 0;
    // SAFETY: `buf` contains a NUL byte.
    let message = unsafe { CStr::from_ptr(buf.as_ptr().cast::<c_char>()) }
        .to_string_lossy()
        .into_owned();
    Err(CoreWeirError::Cuda { code, message })
}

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
    /// Minimum SM partition size enforced by the driver.
    pub min_partition_size: i32,
    /// Co-scheduled SM alignment granularity.
    pub coscheduled_alignment: i32,
    /// Shared L2 cache capacity in MiB.
    pub l2_cache_mb: f64,
    /// Total GDDR7/HBM device memory in MiB.
    pub total_memory_mb: f64,
}

/// Result of deterministic pre-partition safety validation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SafetyVerdict {
    /// `true` iff all SM alignment and thermal checks passed.
    pub passed: bool,
    /// Human-readable rejection reasons when `passed == false`.
    pub reasons: Vec<String>,
    /// Requested urgent SM count.
    pub urgent_sms: i32,
    /// Remaining background SM count (`max(0, total_sms - urgent_sms)`).
    pub background_sms: i32,
}

/// Deterministic silicon safety check executed before allocating or switching Green Contexts.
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

    if urgent_sms < min_part {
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

/// RAII handle for a non-blocking CUDA stream.
pub struct CudaStream {
    handle: u64,
}

impl CudaStream {
    /// Creates a `cudaStreamNonBlocking` stream on the active device.
    pub fn new() -> Result<Self> {
        let mut handle = 0u64;
        // SAFETY: `handle` is a valid mutable pointer for the output stream handle.
        check_cw(unsafe { cw_stream_create(&mut handle) })?;
        Ok(Self { handle })
    }

    /// Raw opaque CUDA stream handle (`uint64_t`) passed to kernel launchers.
    pub fn raw(&self) -> u64 {
        self.handle
    }

    /// Synchronizes all work submitted to this stream.
    pub fn synchronize(&self) -> Result<()> {
        // SAFETY: `self.handle` is a live CUDA stream owned by `Self`.
        check_cw(unsafe { cw_stream_synchronize(self.handle) })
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

/// RAII handle for a CUDA event (timing-enabled or synchronization-only).
pub struct CudaEvent {
    handle: u64,
}

impl CudaEvent {
    /// Creates a CUDA event (`enable_timing = false` disables timing overhead for ring polling).
    pub fn new(enable_timing: bool) -> Result<Self> {
        let mut handle = 0u64;
        // SAFETY: `handle` is a valid mutable pointer for the output event handle.
        check_cw(unsafe { cw_event_create(i32::from(enable_timing), &mut handle) })?;
        Ok(Self { handle })
    }

    /// Raw opaque CUDA event handle.
    pub fn raw(&self) -> u64 {
        self.handle
    }

    /// Records the event on `stream`.
    pub fn record(&self, stream: u64) -> Result<()> {
        // SAFETY: `self.handle` is a live CUDA event.
        check_cw(unsafe { cw_event_record(self.handle, stream) })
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

/// RAII device memory buffer allocated via `cudaMalloc`.
pub struct CudaBuffer {
    ptr: u64,
    bytes: u64,
}

impl CudaBuffer {
    /// Allocates `bytes` bytes on the active CUDA device (`bytes > 0`).
    pub fn malloc_bytes(bytes: u64) -> Result<Self> {
        let mut ptr = 0u64;
        // SAFETY: `ptr` is a valid output pointer.
        check_cw(unsafe { cw_malloc(bytes, &mut ptr) })?;
        Ok(Self { ptr, bytes })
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

    /// Copies a host slice to the start of this device buffer.
    pub fn copy_from_slice_h2d<T: Copy>(&mut self, src: &[T]) -> Result<()> {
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
        // SAFETY: `self.ptr` owns at least `copy_bytes` on device and `src` is a valid host slice.
        check_cw(unsafe { cw_memcpy_h2d(self.ptr, src.as_ptr().cast(), copy_bytes) })
    }

    /// Copies device bytes from the start of this buffer into `dst`.
    pub fn copy_to_slice_d2h<T: Copy>(&self, dst: &mut [T]) -> Result<()> {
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
        // SAFETY: `self.ptr` owns at least `copy_bytes` on device and `dst` is writable.
        check_cw(unsafe { cw_memcpy_d2h(dst.as_mut_ptr().cast(), self.ptr, copy_bytes) })
    }

    /// Fills `count` `i32` elements with `val` synchronously.
    pub fn memset_i32(&mut self, val: i32, count: i32) -> Result<()> {
        if count < 0 || (count as u64) * 4 > self.bytes {
            return Err(CoreWeirError::Cuda {
                code: -1,
                message: format!("memset_i32 count {count} out of range for {} bytes", self.bytes),
            });
        }
        // SAFETY: `self.ptr` is device-allocated and bounds-checked above.
        check_cw(unsafe { cw_memset_i32(self.ptr, val, count) })
    }

    /// Deterministic zero-mean bounded `f32` fill in `[-0.5, 0.5]` on `stream`.
    pub fn fill_f32(&mut self, stream: u64, n: i32, seed: u64) -> Result<()> {
        if n <= 0 || (n as u64) * 4 > self.bytes {
            return Err(CoreWeirError::Cuda {
                code: -1,
                message: format!("fill_f32 n={n} out of range for {} bytes", self.bytes),
            });
        }
        // SAFETY: Bounds checked above.
        check_cw(unsafe { cw_launch_fill_f32(stream, self.ptr, n, seed) })
    }

    /// Deterministic zero-mean bounded `f16` fill in `[-half_range, half_range]` on `stream`.
    pub fn fill_f16(&mut self, stream: u64, n: i32, seed: u64, half_range: f32) -> Result<()> {
        if n <= 0 || (n as u64) * 2 > self.bytes {
            return Err(CoreWeirError::Cuda {
                code: -1,
                message: format!("fill_f16 n={n} out of range for {} bytes", self.bytes),
            });
        }
        // SAFETY: Bounds checked above.
        check_cw(unsafe { cw_launch_fill_f16(stream, self.ptr, n, seed, half_range) })
    }
}

impl Drop for CudaBuffer {
    fn drop(&mut self) {
        if self.ptr != 0 {
            // SAFETY: Frees device pointer once on drop.
            unsafe {
                let _ = cw_free(self.ptr);
            }
            self.ptr = 0;
        }
    }
}

/// Dedicated per-stream cuBLAS handle + pre-allocated workspace for FP16 Tensor Core GEMM.
pub struct CublasGemm {
    handle: u64,
    workspace: u64,
}

impl CublasGemm {
    /// Creates a dedicated cuBLAS handle and pre-allocates `workspace_bytes` on the device.
    pub fn new(workspace_bytes: u64) -> Result<Self> {
        let mut handle = 0u64;
        let mut workspace = 0u64;
        // SAFETY: Output pointers are valid stack references.
        check_cw(unsafe { cw_cublas_create(workspace_bytes, &mut handle, &mut workspace) })?;
        Ok(Self { handle, workspace })
    }

    /// Executes row-major `C[m,n] = A[m,k] * B[k,n]` in FP16 with FP32 Tensor Core accumulation.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_f16(
        &self,
        stream: u64,
        m: i32,
        n: i32,
        k: i32,
        a: &CudaBuffer,
        b: &CudaBuffer,
        c: &CudaBuffer,
    ) -> Result<()> {
        if m <= 0 || n <= 0 || k <= 0 {
            return Err(CoreWeirError::Cuda {
                code: -1,
                message: format!("gemm_f16 dimensions must be positive (m={m}, n={n}, k={k})"),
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
        // SAFETY: Handle, workspace, and all buffer bounds are validated.
        check_cw(unsafe {
            cw_cublas_gemm_f16(
                self.handle,
                stream,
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
            // SAFETY: Destroys handle and frees workspace once on drop.
            unsafe {
                let _ = cw_cublas_destroy(self.handle, self.workspace);
            }
            self.handle = 0;
            self.workspace = 0;
        }
    }
}

/// RAII handle for two hardware-isolated CUDA Green Context SM partitions.
pub struct GreenContextSplit {
    urgent_sms: i32,
    background_sms: i32,
    gctx_urgent: u64,
    stream_urgent: u64,
    gctx_bg: u64,
    stream_bg: u64,
    closed: bool,
}

impl GreenContextSplit {
    /// SMs assigned to the urgent partition.
    pub fn urgent_sms(&self) -> i32 {
        self.urgent_sms
    }

    /// Remainder SMs assigned to the background partition.
    pub fn background_sms(&self) -> i32 {
        self.background_sms
    }

    /// Raw CUDA stream handle bound to the urgent Green Context.
    pub fn urgent_stream(&self) -> u64 {
        self.stream_urgent
    }

    /// Raw CUDA stream handle bound to the background Green Context.
    pub fn background_stream(&self) -> u64 {
        self.stream_bg
    }

    /// Explicitly synchronizes both Green Context streams and destroys handles.
    pub fn close(&mut self) -> Result<()> {
        if self.closed {
            return Ok(());
        }
        self.closed = true;
        // SAFETY: Synchronizes both Green Context streams before destroying streams & contexts.
        check_cw(unsafe {
            cw_destroy_green_split(
                self.gctx_urgent,
                self.stream_urgent,
                self.gctx_bg,
                self.stream_bg,
            )
        })
    }
}

impl Drop for GreenContextSplit {
    fn drop(&mut self) {
        if !self.closed {
            self.closed = true;
            // SAFETY: Best-effort synchronized teardown on drop.
            unsafe {
                let _ = cw_destroy_green_split(
                    self.gctx_urgent,
                    self.stream_urgent,
                    self.gctx_bg,
                    self.stream_bg,
                );
            }
        }
    }
}

/// Native CUDA silicon controller caching device SM info and launching `sm_120` kernels.
pub struct SiliconController {
    device_index: i32,
    sm_info: DeviceSmInfo,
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
        })
    }

    /// Device index controlled by this instance.
    pub fn device_index(&self) -> i32 {
        self.device_index
    }

    /// Cached device SM partitioning and memory metadata.
    pub fn sm_info(&self) -> &DeviceSmInfo {
        &self.sm_info
    }

    /// Creates a hardware Green Context SM split with optional balanced workqueue isolation.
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
        })
    }

    /// Launches `num_blocks` single-warp probes on `stream` and returns observed `%smid`s.
    ///
    /// Returns an error if any block reports `-1` (intra-kernel SM migration or unlaunched slot).
    pub fn probe_sm_ids(
        &self,
        stream: u64,
        num_blocks: i32,
        spin_cycles: u64,
    ) -> Result<BTreeSet<i32>> {
        if num_blocks <= 0 {
            return Err(CoreWeirError::Cuda {
                code: -1,
                message: format!("num_blocks must be positive, got {num_blocks}"),
            });
        }
        let mut buf = CudaBuffer::alloc_i32(num_blocks as usize)?;
        buf.memset_i32(-1, num_blocks)?;
        // SAFETY: `buf` holds `num_blocks` `i32` slots.
        check_cw(unsafe {
            cw_launch_probe_smids(stream, buf.ptr(), num_blocks, num_blocks, spin_cycles)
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

    /// Launches the compute-bound FP32 FMA kernel on `stream`.
    pub fn launch_fma_compute(
        &self,
        stream: u64,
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
        // SAFETY: Pointer and bounds validated above.
        check_cw(unsafe { cw_launch_fma_compute(stream, out.ptr(), n, iters, num_blocks) })
    }

    /// Launches the `float4` streaming triad kernel (`c = a + alpha * b`) on `stream`.
    pub fn launch_stream_triad(
        &self,
        stream: u64,
        a: &CudaBuffer,
        b: &CudaBuffer,
        c: &mut CudaBuffer,
        alpha: f32,
        n_vec4: i32,
        num_blocks: i32,
    ) -> Result<()> {
        let need_bytes = (n_vec4.max(0) as u64) * 16;
        if n_vec4 <= 0 || a.bytes() < need_bytes || b.bytes() < need_bytes || c.bytes() < need_bytes
        {
            return Err(CoreWeirError::Cuda {
                code: -4,
                message: format!("stream_triad buffer too small for n_vec4={n_vec4}"),
            });
        }
        // SAFETY: Pointers, alignment, and dimensions validated in C ABI and above.
        check_cw(unsafe {
            cw_launch_stream_triad(stream, a.ptr(), b.ptr(), c.ptr(), alpha, n_vec4, num_blocks)
        })
    }

    /// Launches the latency-critical warp-shuffle reduction kernel on `stream`.
    pub fn launch_urgent_reduce(
        &self,
        stream: u64,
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
        // SAFETY: Pointers and buffer sizes validated above.
        check_cw(unsafe {
            cw_launch_urgent_reduce(stream, input.ptr(), out.ptr(), n, fma_steps, num_blocks)
        })
    }

    /// Synchronizes a specific CUDA or Green Context stream.
    pub fn stream_synchronize(&self, stream: u64) -> Result<()> {
        // SAFETY: Calls `cudaStreamSynchronize`.
        check_cw(unsafe { cw_stream_synchronize(stream) })
    }

    /// Synchronizes all work on the current CUDA device.
    pub fn device_synchronize(&self) -> Result<()> {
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
