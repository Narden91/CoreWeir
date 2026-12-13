//! RAII CUDA Driver handles (`Send + !Sync`) and checked pointer/integer conversions.

use std::ffi::{c_uint, c_void};
use std::marker::PhantomData;
use std::sync::Arc;

use crate::error::{CoreWeirError, Result};
use crate::silicon::CudaPod;

use super::abi::{
    CuDevicePtr, CuEvent, CuGraphExec, CuGreenCtx, CuResult, CuStream, CUDA_ERROR_NOT_READY,
    CUDA_SUCCESS,
};
use super::loader::{format_cu_err, DriverContextInner, NotSync};

/// Converts an opaque driver handle pointer to `u64` without truncation on 64-bit targets.
#[inline]
pub(super) fn handle_to_u64(ptr: *const c_void) -> u64 {
    ptr as usize as u64
}

/// Converts a `u64` handle/device address into `*mut c_void`, rejecting 32-bit truncation.
#[inline]
pub(super) fn u64_to_void_ptr(addr: u64, op: &str) -> Result<*mut c_void> {
    let raw = usize::try_from(addr).map_err(|_| CoreWeirError::Cuda {
        code: -1,
        message: format!("{op}: 64-bit address {addr:#x} overflows host pointer width"),
    })?;
    Ok(std::ptr::with_exposed_provenance_mut(raw))
}

/// Converts a raw `u64` CUDA stream handle to `CuStream`.
///
/// # Safety
/// `addr` must be a valid exposed opaque `CUstream` pointer (or `0` for the null stream)
/// fitting within `usize`.
#[inline]
pub(super) unsafe fn u64_to_cu_stream_unchecked(addr: u64) -> CuStream {
    std::ptr::with_exposed_provenance_mut(addr as usize)
}

/// Lifetime-bound borrow of a live driver `CUstream`.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct DriverStreamRef<'a> {
    handle: CuStream,
    _lt: PhantomData<&'a ()>,
}

impl<'a> DriverStreamRef<'a> {
    pub(super) fn new(handle: CuStream) -> Self {
        Self {
            handle,
            _lt: PhantomData,
        }
    }

    /// Raw opaque `CUstream` pointer.
    pub fn raw(self) -> CuStream {
        self.handle
    }

    /// Raw opaque `CUstream` pointer cast as `u64`.
    pub fn raw_u64(self) -> u64 {
        handle_to_u64(self.handle)
    }

    /// Wraps a raw `CUstream` handle encoded as `u64` without lifetime tracking.
    ///
    /// # Safety
    /// `handle` must be a valid, live `CUstream` on the owning device that remains
    /// undestroyed for `'a` and is not concurrently mutated or destroyed on another thread.
    pub unsafe fn from_raw_u64_unchecked(handle: u64) -> Self {
        Self {
            // SAFETY: Caller guarantees `handle` is a live `CUstream` pointer valid on this platform.
            handle: unsafe { u64_to_cu_stream_unchecked(handle) },
            _lt: PhantomData,
        }
    }
}

/// RAII CUDA driver stream (`Send + !Sync`).
pub struct DriverStream {
    inner: Arc<DriverContextInner>,
    handle: CuStream,
    _not_sync: NotSync,
}

// SAFETY: `CUstream` can be moved to another thread; `!Sync` forbids concurrent `&self` sharing.
unsafe impl Send for DriverStream {}

impl DriverStream {
    pub(super) fn from_raw(inner: Arc<DriverContextInner>, handle: CuStream) -> Self {
        Self {
            inner,
            handle,
            _not_sync: PhantomData,
        }
    }

    /// Lifetime-bound borrow for kernel launches and event recording.
    pub fn stream_ref(&self) -> DriverStreamRef<'_> {
        DriverStreamRef {
            handle: self.handle,
            _lt: PhantomData,
        }
    }

    /// Raw opaque `CUstream` handle encoded as `u64`.
    pub fn raw(&self) -> u64 {
        handle_to_u64(self.handle)
    }

    /// Synchronizes all work on this stream.
    pub fn synchronize(&self) -> Result<()> {
        if self.handle.is_null() {
            return Ok(());
        }
        // SAFETY: Bind owning CUDA context so `Send` streams work on any host thread.
        self.inner.driver.check(
            unsafe { (self.inner.driver.syms.ctx_set_current)(self.inner.ctx) },
            "cuCtxSetCurrent",
        )?;
        // SAFETY: `self.handle` is a live owned `CUstream`.
        self.inner.driver.check(
            unsafe { (self.inner.driver.syms.stream_synchronize)(self.handle) },
            "cuStreamSynchronize",
        )
    }

    /// Synchronizes and destroys the stream early, zeroing its handle.
    pub fn close(&mut self) -> Result<()> {
        let h = std::mem::replace(&mut self.handle, std::ptr::null_mut());
        if h.is_null() {
            return Ok(());
        }
        // SAFETY: Bind owning CUDA context before synchronizing and destroying stream once.
        let r_ctx = unsafe { (self.inner.driver.syms.ctx_set_current)(self.inner.ctx) };
        let r_sync = unsafe { (self.inner.driver.syms.stream_synchronize)(h) };
        let r_dest = unsafe { (self.inner.driver.syms.stream_destroy)(h) };
        self.inner.driver.check(r_ctx, "cuCtxSetCurrent")?;
        self.inner.driver.check(r_sync, "cuStreamSynchronize")?;
        self.inner.driver.check(r_dest, "cuStreamDestroy_v2")
    }
}

impl Drop for DriverStream {
    fn drop(&mut self) {
        let _ = self.close();
    }
}

/// RAII CUDA driver event (`Send + !Sync`).
pub struct DriverEvent {
    inner: Arc<DriverContextInner>,
    handle: CuEvent,
    _not_sync: NotSync,
}

// SAFETY: `CUevent` can be moved across threads; `!Sync` forbids concurrent `&self` sharing.
unsafe impl Send for DriverEvent {}

impl DriverEvent {
    pub(super) fn from_raw(inner: Arc<DriverContextInner>, handle: CuEvent) -> Self {
        Self {
            inner,
            handle,
            _not_sync: PhantomData,
        }
    }

    /// Raw opaque `CUevent` handle encoded as `u64`.
    pub fn raw(&self) -> u64 {
        handle_to_u64(self.handle)
    }

    /// Records this event onto `stream`.
    pub fn record(&self, stream: DriverStreamRef<'_>) -> Result<()> {
        // SAFETY: Bind owning context for `Send` event safety across threads.
        self.inner.driver.check(
            unsafe { (self.inner.driver.syms.ctx_set_current)(self.inner.ctx) },
            "cuCtxSetCurrent",
        )?;
        // SAFETY: `self.handle` and `stream.raw()` are live CUDA handles.
        self.inner.driver.check(
            unsafe { (self.inner.driver.syms.event_record)(self.handle, stream.raw()) },
            "cuEventRecord",
        )
    }

    /// Non-blocking completion check (`Ok(true)` when completed).
    pub fn query(&self) -> Result<bool> {
        // SAFETY: Bind owning context for `Send` event safety across threads.
        self.inner.driver.check(
            unsafe { (self.inner.driver.syms.ctx_set_current)(self.inner.ctx) },
            "cuCtxSetCurrent",
        )?;
        // SAFETY: `self.handle` is a live CUDA event.
        let rc = unsafe { (self.inner.driver.syms.event_query)(self.handle) };
        if rc == CUDA_SUCCESS {
            Ok(true)
        } else if rc == CUDA_ERROR_NOT_READY {
            Ok(false)
        } else {
            Err(format_cu_err(&self.inner.driver.syms, rc, "cuEventQuery"))
        }
    }

    /// Blocks until this event completes.
    pub fn synchronize(&self) -> Result<()> {
        // SAFETY: Bind owning context for `Send` event safety across threads.
        self.inner.driver.check(
            unsafe { (self.inner.driver.syms.ctx_set_current)(self.inner.ctx) },
            "cuCtxSetCurrent",
        )?;
        // SAFETY: `self.handle` is a live CUDA event.
        self.inner.driver.check(
            unsafe { (self.inner.driver.syms.event_synchronize)(self.handle) },
            "cuEventSynchronize",
        )
    }

    /// Computes elapsed GPU milliseconds between `self` (start) and `end`.
    pub fn elapsed_ms(&self, end: &DriverEvent) -> Result<f32> {
        // SAFETY: Bind owning context for `Send` event safety across threads.
        self.inner.driver.check(
            unsafe { (self.inner.driver.syms.ctx_set_current)(self.inner.ctx) },
            "cuCtxSetCurrent",
        )?;
        let mut ms = 0.0f32;
        // SAFETY: Both events are live timing-enabled CUDA events.
        self.inner.driver.check(
            unsafe {
                (self.inner.driver.syms.event_elapsed_time)(&mut ms, self.handle, end.handle)
            },
            "cuEventElapsedTime_v2",
        )?;
        Ok(ms)
    }
}

impl Drop for DriverEvent {
    fn drop(&mut self) {
        let h = std::mem::replace(&mut self.handle, std::ptr::null_mut());
        if !h.is_null() {
            // SAFETY: Bind owning context and destroy event once on drop.
            unsafe {
                let _ = (self.inner.driver.syms.ctx_set_current)(self.inner.ctx);
                let _ = (self.inner.driver.syms.event_destroy)(h);
            }
        }
    }
}

/// Ref-counted device allocation backing [`DriverBuffer`] and retained by captured [`DriverGraphExec`].
pub(super) struct DriverBufferAlloc {
    inner: Arc<DriverContextInner>,
    ptr: CuDevicePtr,
    bytes: usize,
}

// SAFETY: Device memory handle is freed once when the final `Arc` reference drops.
unsafe impl Send for DriverBufferAlloc {}
// SAFETY: Shared references only read immutable `ptr`/`bytes`/`inner`; mutation stays gated by `&mut DriverBuffer`.
unsafe impl Sync for DriverBufferAlloc {}

impl Drop for DriverBufferAlloc {
    fn drop(&mut self) {
        let ptr = std::mem::replace(&mut self.ptr, 0);
        if ptr != 0 {
            // SAFETY: Bind context and free device pointer once when no buffer or captured graph retains it.
            unsafe {
                let _ = (self.inner.driver.syms.ctx_set_current)(self.inner.ctx);
                let _ = (self.inner.driver.syms.mem_free)(ptr);
            }
        }
    }
}

/// RAII CUDA driver device buffer (`Send + !Sync`).
pub struct DriverBuffer {
    alloc: Arc<DriverBufferAlloc>,
    _not_sync: NotSync,
}

// SAFETY: Device memory handle owned exclusively; `!Sync` forbids unsynchronized `&self` aliasing.
unsafe impl Send for DriverBuffer {}

impl DriverBuffer {
    pub(super) fn from_raw(
        inner: Arc<DriverContextInner>,
        ptr: CuDevicePtr,
        bytes: usize,
    ) -> Self {
        Self {
            alloc: Arc::new(DriverBufferAlloc { inner, ptr, bytes }),
            _not_sync: PhantomData,
        }
    }

    pub(super) fn retain_alloc(&self) -> Arc<DriverBufferAlloc> {
        Arc::clone(&self.alloc)
    }

    /// Raw device pointer (`CUdeviceptr`).
    pub fn ptr(&self) -> CuDevicePtr {
        self.alloc.ptr
    }

    /// Allocation size in bytes.
    pub fn bytes(&self) -> usize {
        self.alloc.bytes
    }

    /// CUDA device ordinal on which this buffer was allocated.
    pub fn device_index(&self) -> i32 {
        self.alloc.inner.device_index
    }

    /// Sets `count` 32-bit words to `val` and synchronizes the default stream.
    pub fn memset_i32(&mut self, val: i32, count: i32) -> Result<()> {
        if count < 0 || (count as usize) * 4 > self.alloc.bytes {
            return Err(CoreWeirError::Cuda {
                code: -1,
                message: format!(
                    "memset_i32 count={count} out of range for {} bytes",
                    self.alloc.bytes
                ),
            });
        }
        if count == 0 {
            return Ok(());
        }
        // SAFETY: Bind owning context before memset.
        self.alloc.inner.driver.check(
            unsafe { (self.alloc.inner.driver.syms.ctx_set_current)(self.alloc.inner.ctx) },
            "cuCtxSetCurrent",
        )?;
        // SAFETY: `self.alloc.ptr` owns at least `count * 4` bytes on device.
        self.alloc.inner.driver.check(
            unsafe {
                (self.alloc.inner.driver.syms.memset_d32)(
                    self.alloc.ptr,
                    val as c_uint,
                    count as usize,
                )
            },
            "cuMemsetD32_v2",
        )?;
        // Synchronize legacy default stream so non-blocking stream probes never race with memset.
        // SAFETY: Null stream synchronizes default-stream memset.
        self.alloc.inner.driver.check(
            unsafe { (self.alloc.inner.driver.syms.stream_synchronize)(std::ptr::null_mut()) },
            "cuStreamSynchronize(null)",
        )
    }

    /// Copies a host slice (`CudaPod`) to device memory.
    pub fn copy_from_slice_h2d<T: CudaPod>(&mut self, src: &[T]) -> Result<()> {
        let copy_bytes = std::mem::size_of_val(src);
        if copy_bytes > self.alloc.bytes {
            return Err(CoreWeirError::Cuda {
                code: -4,
                message: format!("H2D copy {copy_bytes} > buffer {}", self.alloc.bytes),
            });
        }
        if copy_bytes == 0 {
            return Ok(());
        }
        // SAFETY: Bind owning context before transfer.
        self.alloc.inner.driver.check(
            unsafe { (self.alloc.inner.driver.syms.ctx_set_current)(self.alloc.inner.ctx) },
            "cuCtxSetCurrent",
        )?;
        // SAFETY: Valid host slice and device allocation.
        self.alloc.inner.driver.check(
            unsafe {
                (self.alloc.inner.driver.syms.memcpy_htod)(
                    self.alloc.ptr,
                    src.as_ptr().cast(),
                    copy_bytes,
                )
            },
            "cuMemcpyHtoD_v2",
        )
    }

    /// Copies device memory into a host slice (`CudaPod`).
    pub fn copy_to_slice_d2h<T: CudaPod>(&self, dst: &mut [T]) -> Result<()> {
        let copy_bytes = std::mem::size_of_val(dst);
        if copy_bytes > self.alloc.bytes {
            return Err(CoreWeirError::Cuda {
                code: -4,
                message: format!("D2H copy {copy_bytes} > buffer {}", self.alloc.bytes),
            });
        }
        if copy_bytes == 0 {
            return Ok(());
        }
        // SAFETY: Bind owning context before transfer.
        self.alloc.inner.driver.check(
            unsafe { (self.alloc.inner.driver.syms.ctx_set_current)(self.alloc.inner.ctx) },
            "cuCtxSetCurrent",
        )?;
        // SAFETY: Valid host slice and device allocation.
        self.alloc.inner.driver.check(
            unsafe {
                (self.alloc.inner.driver.syms.memcpy_dtoh)(
                    dst.as_mut_ptr().cast(),
                    self.alloc.ptr,
                    copy_bytes,
                )
            },
            "cuMemcpyDtoH_v2",
        )
    }
}

/// RAII 2-way Green Context partition (`Send + !Sync`).
pub struct DriverGreenSplit {
    inner: Arc<DriverContextInner>,
    urgent_sms: i32,
    background_sms: i32,
    gctx_urgent: CuGreenCtx,
    stream_urgent: CuStream,
    gctx_bg: CuGreenCtx,
    stream_bg: CuStream,
    closed: bool,
    _not_sync: NotSync,
}

// SAFETY: `CUgreenCtx` and `CUstream` handles can be moved across threads; `!Sync` prevents data races.
unsafe impl Send for DriverGreenSplit {}

impl DriverGreenSplit {
    pub(super) fn new(
        inner: Arc<DriverContextInner>,
        urgent_sms: i32,
        background_sms: i32,
        gctx_urgent: CuGreenCtx,
        stream_urgent: CuStream,
        gctx_bg: CuGreenCtx,
        stream_bg: CuStream,
    ) -> Self {
        Self {
            inner,
            urgent_sms,
            background_sms,
            gctx_urgent,
            stream_urgent,
            gctx_bg,
            stream_bg,
            closed: false,
            _not_sync: PhantomData,
        }
    }

    /// Returns `true` if `close` has already run.
    pub fn is_closed(&self) -> bool {
        self.closed
    }

    /// SMs assigned to the urgent partition.
    pub fn urgent_sms(&self) -> i32 {
        self.urgent_sms
    }

    /// SMs assigned to the background remainder partition.
    pub fn background_sms(&self) -> i32 {
        self.background_sms
    }

    /// Raw urgent `CUstream` handle encoded as `u64` (`0` after `close()`).
    pub fn urgent_stream_u64(&self) -> u64 {
        handle_to_u64(self.stream_urgent)
    }

    /// Raw background `CUstream` handle encoded as `u64` (`0` after `close()`).
    pub fn background_stream_u64(&self) -> u64 {
        handle_to_u64(self.stream_bg)
    }

    /// Lifetime-bound urgent Green Context stream reference.
    pub fn urgent_stream_ref(&self) -> Result<DriverStreamRef<'_>> {
        if self.closed || self.stream_urgent.is_null() {
            return Err(CoreWeirError::Cuda {
                code: -1,
                message: "DriverGreenSplit is closed; urgent stream unavailable".to_string(),
            });
        }
        Ok(DriverStreamRef::new(self.stream_urgent))
    }

    /// Lifetime-bound background Green Context stream reference.
    pub fn background_stream_ref(&self) -> Result<DriverStreamRef<'_>> {
        if self.closed || self.stream_bg.is_null() {
            return Err(CoreWeirError::Cuda {
                code: -1,
                message: "DriverGreenSplit is closed; background stream unavailable".to_string(),
            });
        }
        Ok(DriverStreamRef::new(self.stream_bg))
    }

    /// Synchronizes both streams, destroys streams & Green Contexts, and zeroes all handles.
    pub fn close(&mut self) -> Result<()> {
        if self.closed {
            return Ok(());
        }
        self.closed = true;
        let g_u = std::mem::replace(&mut self.gctx_urgent, std::ptr::null_mut());
        let s_u = std::mem::replace(&mut self.stream_urgent, std::ptr::null_mut());
        let g_b = std::mem::replace(&mut self.gctx_bg, std::ptr::null_mut());
        let s_b = std::mem::replace(&mut self.stream_bg, std::ptr::null_mut());
        self.urgent_sms = 0;
        self.background_sms = 0;

        let mut first_err: Result<()> = Ok(());
        let mut record = |rc: CuResult, op: &str| {
            if rc != CUDA_SUCCESS && first_err.is_ok() {
                first_err = Err(format_cu_err(&self.inner.driver.syms, rc, op));
            }
        };

        // SAFETY: Bind owning context and synchronize before destroying streams & Green Contexts.
        unsafe {
            record(
                (self.inner.driver.syms.ctx_set_current)(self.inner.ctx),
                "cuCtxSetCurrent",
            );
            if !s_u.is_null() {
                record(
                    (self.inner.driver.syms.stream_synchronize)(s_u),
                    "cuStreamSynchronize(u)",
                );
            }
            if !s_b.is_null() {
                record(
                    (self.inner.driver.syms.stream_synchronize)(s_b),
                    "cuStreamSynchronize(b)",
                );
            }
            if !s_u.is_null() {
                record(
                    (self.inner.driver.syms.stream_destroy)(s_u),
                    "cuStreamDestroy_v2(u)",
                );
            }
            if !s_b.is_null() {
                record(
                    (self.inner.driver.syms.stream_destroy)(s_b),
                    "cuStreamDestroy_v2(b)",
                );
            }
            if let Some(gc) = &self.inner.driver.syms.green_ctx {
                if !g_u.is_null() {
                    record((gc.green_ctx_destroy)(g_u), "cuGreenCtxDestroy(u)");
                }
                if !g_b.is_null() {
                    record((gc.green_ctx_destroy)(g_b), "cuGreenCtxDestroy(b)");
                }
            }
        }
        first_err
    }
}

impl Drop for DriverGreenSplit {
    fn drop(&mut self) {
        if !self.closed {
            let _ = self.close();
        }
    }
}

/// RAII N-way (`2 <= k <= 8`) Green Context partition (`Send + !Sync`).
pub struct DriverGreenNwaySplit {
    inner: Arc<DriverContextInner>,
    sm_counts: Vec<i32>,
    gctxs: Vec<CuGreenCtx>,
    streams: Vec<u64>,
    closed: bool,
    _not_sync: NotSync,
}

// SAFETY: `CUgreenCtx` and `CUstream` handles can be moved across threads; `!Sync` forbids data races.
unsafe impl Send for DriverGreenNwaySplit {}

impl DriverGreenNwaySplit {
    pub(super) fn new(
        inner: Arc<DriverContextInner>,
        sm_counts: Vec<i32>,
        gctxs: Vec<CuGreenCtx>,
        streams: Vec<CuStream>,
    ) -> Self {
        let streams = streams.into_iter().map(|s| handle_to_u64(s)).collect();
        Self {
            inner,
            sm_counts,
            gctxs,
            streams,
            closed: false,
            _not_sync: PhantomData,
        }
    }

    /// Returns `true` if `close` has already run.
    pub fn is_closed(&self) -> bool {
        self.closed
    }

    /// Number of partitions (`0` after close).
    pub fn partition_count(&self) -> usize {
        self.sm_counts.len()
    }

    /// Actual SM counts per partition.
    pub fn sm_counts(&self) -> &[i32] {
        &self.sm_counts
    }

    /// Raw `CUstream` handles encoded as `u64` (`empty` after `close()`).
    pub fn streams(&self) -> &[u64] {
        &self.streams
    }

    /// Raw `CUstream` handle encoded as `u64` for partition `index`, if open and in bounds.
    pub fn stream_u64(&self, index: usize) -> Option<u64> {
        if self.closed {
            return None;
        }
        self.streams.get(index).copied()
    }

    /// Lifetime-bound stream reference for partition `index`.
    pub fn stream_ref(&self, index: usize) -> Result<DriverStreamRef<'_>> {
        if self.closed {
            return Err(CoreWeirError::Cuda {
                code: -1,
                message: "DriverGreenNwaySplit is closed".to_string(),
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
                    "Partition index {index} out of bounds (0..{})",
                    self.streams.len()
                ),
            })?;
        // SAFETY: `handle` is an open owned `CUstream` stored by this live `DriverGreenNwaySplit`.
        Ok(DriverStreamRef::new(unsafe {
            u64_to_cu_stream_unchecked(handle)
        }))
    }

    /// Synchronizes all partition streams, destroys handles, and zeroes state.
    pub fn close(&mut self) -> Result<()> {
        if self.closed {
            return Ok(());
        }
        self.closed = true;
        let mut gctxs = std::mem::take(&mut self.gctxs);
        let mut streams = std::mem::take(&mut self.streams);
        self.sm_counts.clear();

        let mut first_err: Result<()> = Ok(());
        let mut record = |rc: CuResult, op: &str| {
            if rc != CUDA_SUCCESS && first_err.is_ok() {
                first_err = Err(format_cu_err(&self.inner.driver.syms, rc, op));
            }
        };

        // SAFETY: Bind owning context and synchronize all partition streams before destroying streams & Green Contexts.
        unsafe {
            record(
                (self.inner.driver.syms.ctx_set_current)(self.inner.ctx),
                "cuCtxSetCurrent",
            );
            for &raw_s in &streams {
                if raw_s != 0 {
                    let s = u64_to_cu_stream_unchecked(raw_s);
                    record(
                        (self.inner.driver.syms.stream_synchronize)(s),
                        "cuStreamSynchronize(nway)",
                    );
                }
            }
            for raw_s in &mut streams {
                if *raw_s != 0 {
                    let s = u64_to_cu_stream_unchecked(*raw_s);
                    record(
                        (self.inner.driver.syms.stream_destroy)(s),
                        "cuStreamDestroy_v2(nway)",
                    );
                    *raw_s = 0;
                }
            }
            if let Some(gc) = &self.inner.driver.syms.green_ctx {
                for g in &mut gctxs {
                    if !g.is_null() {
                        record((gc.green_ctx_destroy)(*g), "cuGreenCtxDestroy(nway)");
                        *g = std::ptr::null_mut();
                    }
                }
            }
        }
        first_err
    }
}

impl Drop for DriverGreenNwaySplit {
    fn drop(&mut self) {
        if !self.closed {
            let _ = self.close();
        }
    }
}

/// RAII CUDA driver executable graph (`CUgraphExec`, `Send + !Sync`).
pub struct DriverGraphExec {
    inner: Arc<DriverContextInner>,
    handle: CuGraphExec,
    // Keep captured device buffers allocated until the executable graph is destroyed.
    retained_buffers: Vec<Arc<DriverBufferAlloc>>,
    closed: bool,
    _not_sync: NotSync,
}

// SAFETY: `CUgraphExec` can be moved across threads; `!Sync` prevents concurrent `&self` sharing.
unsafe impl Send for DriverGraphExec {}

impl DriverGraphExec {
    pub(super) fn new_with_buffers(
        inner: Arc<DriverContextInner>,
        handle: CuGraphExec,
        retained_buffers: Vec<Arc<DriverBufferAlloc>>,
    ) -> Self {
        Self {
            inner,
            handle,
            retained_buffers,
            closed: false,
            _not_sync: PhantomData,
        }
    }

    /// Raw opaque `CUgraphExec` handle encoded as `u64` (`0` after `close()`).
    pub fn raw(&self) -> u64 {
        handle_to_u64(self.handle)
    }

    /// Returns `true` if [`Self::close`] has already been called.
    pub fn is_closed(&self) -> bool {
        self.closed
    }

    /// Launches this executable graph onto `stream`.
    pub fn launch(&self, stream: DriverStreamRef<'_>) -> Result<()> {
        if self.closed || self.handle.is_null() {
            return Err(CoreWeirError::Cuda {
                code: -1,
                message: "DriverGraphExec is closed".to_string(),
            });
        }
        let g = self
            .inner
            .driver
            .syms
            .graph
            .as_ref()
            .ok_or_else(|| CoreWeirError::Cuda {
                code: -5,
                message: "Driver does not export CUDA Graph API symbols".to_string(),
            })?;
        // SAFETY: Bind owning context for `Send` graph safety across threads.
        self.inner.driver.check(
            unsafe { (self.inner.driver.syms.ctx_set_current)(self.inner.ctx) },
            "cuCtxSetCurrent",
        )?;
        // SAFETY: `self.handle` is a live `CUgraphExec`, `retained_buffers` keeps captured device pointers valid,
        // and `stream` borrows a live `CUstream`.
        self.inner.driver.check(
            unsafe { (g.graph_launch)(self.handle, stream.raw()) },
            "cuGraphLaunch",
        )
    }

    /// Destroys the underlying `CUgraphExec` handle, zeroes it, and releases retained buffer refs.
    pub fn close(&mut self) -> Result<()> {
        if self.closed {
            return Ok(());
        }
        self.closed = true;
        let handle = std::mem::replace(&mut self.handle, std::ptr::null_mut());
        if handle.is_null() {
            self.retained_buffers.clear();
            return Ok(());
        }
        let g = self
            .inner
            .driver
            .syms
            .graph
            .as_ref()
            .ok_or_else(|| CoreWeirError::Cuda {
                code: -5,
                message: "Driver does not export CUDA Graph API symbols".to_string(),
            })?;
        // SAFETY: Bind owning context and destroy `CUgraphExec` before releasing captured buffer allocations.
        unsafe {
            let _ = (self.inner.driver.syms.ctx_set_current)(self.inner.ctx);
        }
        let res = self.inner.driver.check(
            unsafe { (g.graph_exec_destroy)(handle) },
            "cuGraphExecDestroy",
        );
        self.retained_buffers.clear();
        res
    }
}

impl Drop for DriverGraphExec {
    fn drop(&mut self) {
        if !self.closed {
            let _ = self.close();
        }
    }
}
