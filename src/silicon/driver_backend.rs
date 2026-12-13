//! Zero-`nvcc` dynamic CUDA Driver backend (`--features driver`, without `cuda`).

#![cfg(all(feature = "driver", not(feature = "cuda")))]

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

use super::safety::{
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

/// Converts any non-zero CoreWeir/CUDA/cuBLAS status code into [`CoreWeirError::Cuda`],
/// aligned with `cw_error_string` in `cuda/coreweir_cuda.cu`.
pub fn check_cw(code: i32) -> Result<()> {
    if code == 0 {
        return Ok(());
    }
    let message = match code {
        -1 => "CW_ERR_INVALID_ARG: invalid argument, null pointer, or non-positive dimension"
            .to_string(),
        -2 => "CW_ERR_UNALIGNED_PTR: device pointer does not meet required alignment".to_string(),
        -3 => {
            "CW_ERR_INVALID_SPLIT: invalid SM split or insufficient partition remainder"
                .to_string()
        }
        -4 => "CW_ERR_BUFFER_TOO_SMALL: output buffer capacity is insufficient".to_string(),
        -5 => {
            "CW_ERR_UNSUPPORTED: requested capability or feature is not supported on this device/driver"
                .to_string()
        }
        c if c < 0 => format!("CoreWeir error {c}"),
        10_000..=19_999 => format!("CUDA Driver ({})", code - 10_000),
        20_000..=29_999 => format!("CUDA Runtime ({})", code - 20_000),
        c if c >= 30_000 => format!("cuBLAS ({})", c - 30_000),
        c => format!("Unknown CoreWeir status {c}"),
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

/// Releases any cached thread-local CUDA Driver primary contexts held by this thread so
/// idle processes (such as `coreweir-desktop`) drop primary-context refcounts to 0 and
/// reclaim GPU VRAM cleanly.
pub fn release_thread_driver_contexts() {
    ACTIVE_DRIVER_STATE.with(|cell| {
        if let Ok(mut state) = cell.try_borrow_mut() {
            state.contexts.clear();
        }
    });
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
        self.inner.streams()
    }

    /// Returns the raw stream handle for `index`, if open and in bounds.
    pub fn stream(&self, index: usize) -> Option<u64> {
        self.inner.stream_u64(index)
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
        let drv = with_driver(|d| Ok(Arc::clone(d)))?;
        let ctx = drv.open_context(device_index)?;
        ctx.make_current()?;
        ACTIVE_DRIVER_STATE.with(|cell| {
            if let Ok(mut state) = cell.try_borrow_mut() {
                state.active_device = device_index;
            }
        });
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
        Ok(GreenContextNwaySplit {
            inner,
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
        self.ctx
            .probe_nway_sm_ids(&split.inner, num_blocks, spin_cycles)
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
