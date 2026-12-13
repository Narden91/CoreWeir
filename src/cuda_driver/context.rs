//! Retained CUDA primary context (`DriverContext`) and kernel/partition operations.

use std::collections::BTreeSet;
use std::ffi::{c_int, c_uint, c_void};
use std::marker::PhantomData;
use std::sync::Arc;

use crate::error::{CoreWeirError, Result};
use crate::types::{CudaDeviceMeta, DeviceSmInfo, MAX_GREEN_PARTITIONS};

use super::abi::{
    CuAccessPolicyWindow, CuContext, CuDevResource, CuDevResourceDesc, CuDevSmResourceGroupParams,
    CuDevicePtr, CuEvent, CuFunction, CuGraph, CuGraphExec, CuGreenCtx, CuStream,
    CuStreamAttrValue, GreenCtxSymbols, CUDA_ERROR_INVALID_HANDLE,
    CUDA_ERROR_INVALID_RESOURCE_CONFIGURATION, CUDA_ERROR_INVALID_VALUE, CUDA_ERROR_NOT_SUPPORTED,
    CUDA_SUCCESS, CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE,
    CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE, CU_DEV_RESOURCE_TYPE_SM,
    CU_DEV_SM_RESOURCE_GROUP_DEFAULT, CU_DEV_SM_RESOURCE_SPLIT_IGNORE_SM_COSCHEDULING,
    CU_EVENT_DEFAULT, CU_EVENT_DISABLE_TIMING, CU_GREEN_CTX_DEFAULT_STREAM,
    CU_LIMIT_PERSISTING_L2_CACHE_SIZE, CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW,
    CU_STREAM_CAPTURE_MODE_THREAD_LOCAL, CU_STREAM_NON_BLOCKING,
};
use super::loader::{
    format_cu_err, load_embedded_module, query_meta_on_ctx, query_wq_template, resolve_kernels,
    CudaDriver, DriverContextInner, KernelFunctions, NotSync,
};
use super::wrappers::{
    u64_to_void_ptr, DriverBuffer, DriverEvent, DriverGraphExec, DriverGreenNwaySplit,
    DriverGreenSplit, DriverStream, DriverStreamRef,
};

/// Retained CUDA primary context + loaded `coreweir_kernels` module (`Send + !Sync`).
pub struct DriverContext {
    pub(super) inner: Arc<DriverContextInner>,
    device_index: i32,
    kernels: KernelFunctions,
    sm_info: DeviceSmInfo,
    meta: CudaDeviceMeta,
    _not_sync: NotSync,
}

// SAFETY: `DriverContext` owns a retained primary `CUcontext` and `CUmodule`; `!Sync` prevents
// concurrent `&self` races while `Send` allows transferring ownership to a dedicated worker thread.
unsafe impl Send for DriverContext {}

impl DriverContext {
    pub(super) fn new(driver: Arc<CudaDriver>, device_index: i32) -> Result<Self> {
        if device_index < 0 {
            return Err(CoreWeirError::Cuda {
                code: -1,
                message: format!("device_index must be >= 0, got {device_index}"),
            });
        }
        let mut cu_device = 0;
        // SAFETY: `cu_device` is a valid stack integer.
        driver.check(
            unsafe { (driver.syms.device_get)(&mut cu_device, device_index) },
            "cuDeviceGet",
        )?;

        let mut prev_ctx: CuContext = std::ptr::null_mut();
        // SAFETY: Record prior thread context so error paths restore it cleanly before releasing `ctx`.
        unsafe {
            let _ = (driver.syms.ctx_get_current)(&mut prev_ctx);
        }

        let mut ctx: CuContext = std::ptr::null_mut();
        // SAFETY: `ctx` receives the retained primary context handle.
        driver.check(
            unsafe { (driver.syms.primary_ctx_retain)(&mut ctx, cu_device) },
            "cuDevicePrimaryCtxRetain",
        )?;

        let restore_on_err = if prev_ctx == ctx {
            std::ptr::null_mut()
        } else {
            prev_ctx
        };
        let cleanup_on_err = |module: Option<super::abi::CuModule>| {
            // SAFETY: Unload optional module, unbind/restore prior context, then release primary ctx.
            unsafe {
                if let Some(m) = module {
                    let _ = (driver.syms.module_unload)(m);
                }
                let _ = (driver.syms.ctx_set_current)(restore_on_err);
                let _ = (driver.syms.primary_ctx_release)(cu_device);
            }
        };

        if let Err(err) = driver.check(
            // SAFETY: Binds retained primary context to current thread.
            unsafe { (driver.syms.ctx_set_current)(ctx) },
            "cuCtxSetCurrent",
        ) {
            cleanup_on_err(None);
            return Err(err);
        }

        let module = match load_embedded_module(&driver) {
            Ok(m) => m,
            Err(err) => {
                cleanup_on_err(None);
                return Err(err);
            }
        };

        let kernels = match resolve_kernels(&driver, module) {
            Ok(k) => k,
            Err(err) => {
                cleanup_on_err(Some(module));
                return Err(err);
            }
        };

        let (sm_info, meta) = match query_meta_on_ctx(&driver, device_index, cu_device, ctx) {
            Ok(pair) => pair,
            Err(err) => {
                cleanup_on_err(Some(module));
                return Err(err);
            }
        };

        Ok(Self {
            inner: Arc::new(DriverContextInner {
                driver,
                device_index,
                cu_device,
                ctx,
                module,
            }),
            device_index,
            kernels,
            sm_info,
            meta,
            _not_sync: PhantomData,
        })
    }

    /// Reference to the underlying [`CudaDriver`].
    pub fn driver(&self) -> &Arc<CudaDriver> {
        &self.inner.driver
    }

    /// Device ordinal.
    pub fn device_index(&self) -> i32 {
        self.device_index
    }

    /// Hardware SM geometry and memory metadata.
    pub fn sm_info(&self) -> &DeviceSmInfo {
        &self.sm_info
    }

    /// Full capability metadata including Green Context, balanced workqueue, and priority range.
    pub fn meta(&self) -> &CudaDeviceMeta {
        &self.meta
    }

    /// Binds this context as the current CUDA context on the calling OS thread.
    pub fn make_current(&self) -> Result<()> {
        // SAFETY: `self.inner.ctx` is a retained live primary `CUcontext`.
        self.inner.driver.check(
            unsafe { (self.inner.driver.syms.ctx_set_current)(self.inner.ctx) },
            "cuCtxSetCurrent",
        )
    }

    /// Returns `true` if this context is currently bound to the calling OS thread.
    pub fn is_current(&self) -> bool {
        let mut cur: CuContext = std::ptr::null_mut();
        // SAFETY: `cur` is a valid stack pointer.
        let rc = unsafe { (self.inner.driver.syms.ctx_get_current)(&mut cur) };
        rc == CUDA_SUCCESS && cur == self.inner.ctx
    }

    /// Synchronizes all work on this device's context.
    pub fn synchronize(&self) -> Result<()> {
        self.make_current()?;
        // SAFETY: Synchronizes active current context.
        self.inner.driver.check(
            unsafe { (self.inner.driver.syms.ctx_synchronize)() },
            "cuCtxSynchronize",
        )
    }

    /// Synchronizes a specific stream handle.
    pub fn stream_synchronize(&self, stream: DriverStreamRef<'_>) -> Result<()> {
        self.make_current()?;
        // SAFETY: `stream` borrows a live `CUstream` under the bound owning context.
        self.inner.driver.check(
            unsafe { (self.inner.driver.syms.stream_synchronize)(stream.raw()) },
            "cuStreamSynchronize",
        )
    }

    /// Creates a non-blocking CUDA stream on this context.
    pub fn create_stream(&self) -> Result<DriverStream> {
        self.make_current()?;
        let mut handle: CuStream = std::ptr::null_mut();
        // SAFETY: `handle` is a valid stack pointer.
        self.inner.driver.check(
            unsafe { (self.inner.driver.syms.stream_create)(&mut handle, CU_STREAM_NON_BLOCKING) },
            "cuStreamCreate",
        )?;
        Ok(DriverStream::from_raw(Arc::clone(&self.inner), handle))
    }

    /// Creates a non-blocking CUDA stream with explicit priority on this context.
    pub fn create_stream_with_priority(&self, priority: i32) -> Result<DriverStream> {
        self.make_current()?;
        let mut handle: CuStream = std::ptr::null_mut();
        // SAFETY: `handle` is a valid stack pointer.
        self.inner.driver.check(
            unsafe {
                (self.inner.driver.syms.stream_create_with_priority)(
                    &mut handle,
                    CU_STREAM_NON_BLOCKING,
                    priority,
                )
            },
            "cuStreamCreateWithPriority",
        )?;
        Ok(DriverStream::from_raw(Arc::clone(&self.inner), handle))
    }

    /// Creates a CUDA event (`enable_timing = false` sets `CU_EVENT_DISABLE_TIMING`).
    pub fn create_event(&self, enable_timing: bool) -> Result<DriverEvent> {
        self.make_current()?;
        let flags = if enable_timing {
            CU_EVENT_DEFAULT
        } else {
            CU_EVENT_DISABLE_TIMING
        };
        let mut handle: CuEvent = std::ptr::null_mut();
        // SAFETY: `handle` is a valid stack pointer.
        self.inner.driver.check(
            unsafe { (self.inner.driver.syms.event_create)(&mut handle, flags) },
            "cuEventCreate",
        )?;
        Ok(DriverEvent::from_raw(Arc::clone(&self.inner), handle))
    }

    /// Allocates `bytes` bytes of device memory (`bytes > 0`).
    pub fn alloc_bytes(&self, bytes: usize) -> Result<DriverBuffer> {
        if bytes == 0 {
            return Err(CoreWeirError::Cuda {
                code: -1,
                message: "alloc_bytes requires bytes > 0".to_string(),
            });
        }
        self.make_current()?;
        let mut ptr: CuDevicePtr = 0;
        // SAFETY: `ptr` is a valid stack pointer.
        self.inner.driver.check(
            unsafe { (self.inner.driver.syms.mem_alloc)(&mut ptr, bytes) },
            "cuMemAlloc_v2",
        )?;
        Ok(DriverBuffer::from_raw(Arc::clone(&self.inner), ptr, bytes))
    }

    /// Allocates device memory for `len` `f32` elements.
    pub fn alloc_f32(&self, len: usize) -> Result<DriverBuffer> {
        let bytes = len
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| CoreWeirError::Cuda {
                code: -1,
                message: "alloc_f32 byte count overflow".to_string(),
            })?;
        self.alloc_bytes(bytes)
    }

    /// Allocates device memory for `len` `f16` elements.
    pub fn alloc_f16(&self, len: usize) -> Result<DriverBuffer> {
        let bytes = len.checked_mul(2).ok_or_else(|| CoreWeirError::Cuda {
            code: -1,
            message: "alloc_f16 byte count overflow".to_string(),
        })?;
        self.alloc_bytes(bytes)
    }

    /// Allocates device memory for `len` `i32` elements.
    pub fn alloc_i32(&self, len: usize) -> Result<DriverBuffer> {
        let bytes = len
            .checked_mul(std::mem::size_of::<i32>())
            .ok_or_else(|| CoreWeirError::Cuda {
                code: -1,
                message: "alloc_i32 byte count overflow".to_string(),
            })?;
        self.alloc_bytes(bytes)
    }

    /// Creates a 2-way hardware Green Context SM split.
    pub fn create_green_split(
        &self,
        urgent_min_sms: i32,
        ignore_coscheduling: bool,
        enable_balanced_wq: bool,
    ) -> Result<DriverGreenSplit> {
        self.make_current()?;
        let gc = self
            .inner
            .driver
            .syms
            .green_ctx
            .as_ref()
            .ok_or_else(|| CoreWeirError::Cuda {
                code: -5,
                message: "Driver does not export CUDA 12.4+ Green Context symbols".to_string(),
            })?;
        if urgent_min_sms <= 0 {
            return Err(CoreWeirError::Cuda {
                code: -1,
                message: format!("urgent_min_sms must be > 0, got {urgent_min_sms}"),
            });
        }

        let mut full_sm = CuDevResource::default();
        let mut urgent_res = CuDevResource::default();
        let mut bg_res = CuDevResource::default();
        // SAFETY: Queries SM resource descriptor for `self.inner.cu_device`.
        self.inner.driver.check(
            unsafe {
                (gc.device_get_dev_resource)(
                    self.inner.cu_device,
                    &mut full_sm,
                    CU_DEV_RESOURCE_TYPE_SM,
                )
            },
            "cuDeviceGetDevResource",
        )?;

        let mut nb_groups: c_uint = 1;
        let split_flags = if ignore_coscheduling {
            CU_DEV_SM_RESOURCE_SPLIT_IGNORE_SM_COSCHEDULING
        } else {
            0
        };
        // SAFETY: All `CuDevResource` structs are stack-allocated and zero-initialized.
        self.inner.driver.check(
            unsafe {
                (gc.sm_resource_split_by_count)(
                    &mut urgent_res,
                    &mut nb_groups,
                    &full_sm,
                    &mut bg_res,
                    split_flags,
                    urgent_min_sms as c_uint,
                )
            },
            "cuDevSmResourceSplitByCount",
        )?;

        let u_sm = urgent_res.as_sm();
        let b_sm = bg_res.as_sm();
        if nb_groups < 1
            || urgent_res.type_ != CU_DEV_RESOURCE_TYPE_SM
            || u_sm.sm_count == 0
            || bg_res.type_ != CU_DEV_RESOURCE_TYPE_SM
            || b_sm.sm_count == 0
        {
            return Err(CoreWeirError::Cuda {
                code: -3,
                message: "Invalid 2-way Green Context SM split result".to_string(),
            });
        }

        let (gctx_u, gctx_b) =
            self.create_two_way_green_ctxs(gc, &mut urgent_res, &mut bg_res, enable_balanced_wq)?;

        let mut stream_u: CuStream = std::ptr::null_mut();
        let mut stream_b: CuStream = std::ptr::null_mut();
        // SAFETY: Create non-blocking stream inside urgent Green Context.
        if let Err(err) = self.inner.driver.check(
            unsafe { (gc.green_ctx_stream_create)(&mut stream_u, gctx_u, CU_STREAM_NON_BLOCKING, 0) },
            "cuGreenCtxStreamCreate(urgent)",
        ) {
            unsafe {
                let _ = (gc.green_ctx_destroy)(gctx_b);
                let _ = (gc.green_ctx_destroy)(gctx_u);
            }
            return Err(err);
        }
        // SAFETY: Create non-blocking stream inside bg Green Context.
        if let Err(err) = self.inner.driver.check(
            unsafe { (gc.green_ctx_stream_create)(&mut stream_b, gctx_b, CU_STREAM_NON_BLOCKING, 0) },
            "cuGreenCtxStreamCreate(bg)",
        ) {
            unsafe {
                let _ = (self.inner.driver.syms.stream_destroy)(stream_u);
                let _ = (gc.green_ctx_destroy)(gctx_b);
                let _ = (gc.green_ctx_destroy)(gctx_u);
            }
            return Err(err);
        }

        Ok(DriverGreenSplit::new(
            Arc::clone(&self.inner),
            u_sm.sm_count as i32,
            b_sm.sm_count as i32,
            gctx_u,
            stream_u,
            gctx_b,
            stream_b,
        ))
    }

    fn create_two_way_green_ctxs(
        &self,
        gc: &GreenCtxSymbols,
        urgent_res: &mut CuDevResource,
        bg_res: &mut CuDevResource,
        enable_balanced_wq: bool,
    ) -> Result<(CuGreenCtx, CuGreenCtx)> {
        let mut gctx_u: CuGreenCtx = std::ptr::null_mut();
        let mut gctx_b: CuGreenCtx = std::ptr::null_mut();

        if enable_balanced_wq {
            if let Some(wq_template) =
                query_wq_template(&self.inner.driver, gc, self.inner.cu_device, self.inner.ctx)
            {
                let mut u_pair = [*urgent_res, wq_template];
                let mut b_pair = [*bg_res, wq_template];
                let mut desc_u: CuDevResourceDesc = std::ptr::null_mut();
                let mut desc_b: CuDevResourceDesc = std::ptr::null_mut();
                // SAFETY: `u_pair` and `b_pair` hold valid 2-element resource arrays.
                unsafe {
                    if (gc.resource_generate_desc)(&mut desc_u, u_pair.as_mut_ptr(), 2)
                        == CUDA_SUCCESS
                        && (gc.resource_generate_desc)(&mut desc_b, b_pair.as_mut_ptr(), 2)
                            == CUDA_SUCCESS
                        && (gc.green_ctx_create)(
                            &mut gctx_u,
                            desc_u,
                            self.inner.cu_device,
                            CU_GREEN_CTX_DEFAULT_STREAM,
                        ) == CUDA_SUCCESS
                        && (gc.green_ctx_create)(
                            &mut gctx_b,
                            desc_b,
                            self.inner.cu_device,
                            CU_GREEN_CTX_DEFAULT_STREAM,
                        ) == CUDA_SUCCESS
                    {
                        return Ok((gctx_u, gctx_b));
                    }
                    if !gctx_b.is_null() {
                        let _ = (gc.green_ctx_destroy)(gctx_b);
                    }
                    if !gctx_u.is_null() {
                        let _ = (gc.green_ctx_destroy)(gctx_u);
                    }
                }
            }
        }

        let mut desc_u: CuDevResourceDesc = std::ptr::null_mut();
        let mut desc_b: CuDevResourceDesc = std::ptr::null_mut();
        // SAFETY: Single SM resource descriptors.
        self.inner.driver.check(
            unsafe { (gc.resource_generate_desc)(&mut desc_u, urgent_res, 1) },
            "cuDevResourceGenerateDesc(urgent)",
        )?;
        // SAFETY: Single SM resource descriptors.
        self.inner.driver.check(
            unsafe { (gc.resource_generate_desc)(&mut desc_b, bg_res, 1) },
            "cuDevResourceGenerateDesc(bg)",
        )?;
        let mut gctx_u: CuGreenCtx = std::ptr::null_mut();
        let mut gctx_b: CuGreenCtx = std::ptr::null_mut();
        // SAFETY: Create urgent Green Context.
        self.inner.driver.check(
            unsafe {
                (gc.green_ctx_create)(
                    &mut gctx_u,
                    desc_u,
                    self.inner.cu_device,
                    CU_GREEN_CTX_DEFAULT_STREAM,
                )
            },
            "cuGreenCtxCreate(urgent)",
        )?;
        // SAFETY: Create background Green Context; clean up urgent on failure.
        if let Err(err) = self.inner.driver.check(
            unsafe {
                (gc.green_ctx_create)(
                    &mut gctx_b,
                    desc_b,
                    self.inner.cu_device,
                    CU_GREEN_CTX_DEFAULT_STREAM,
                )
            },
            "cuGreenCtxCreate(bg)",
        ) {
            unsafe {
                let _ = (gc.green_ctx_destroy)(gctx_u);
            }
            return Err(err);
        }
        Ok((gctx_u, gctx_b))
    }

    /// Creates an N-way (`2 <= k <= 8`) disjoint hardware Green Context SM split.
    pub fn create_green_nway_split(
        &self,
        min_sms_per_partition: &[i32],
        ignore_coscheduling: bool,
        enable_balanced_wq: bool,
    ) -> Result<DriverGreenNwaySplit> {
        self.make_current()?;
        let k = min_sms_per_partition.len();
        if !(2..=MAX_GREEN_PARTITIONS).contains(&k) {
            return Err(CoreWeirError::Cuda {
                code: -1,
                message: format!(
                    "create_green_nway_split requires 2..={MAX_GREEN_PARTITIONS} partitions, got {k}"
                ),
            });
        }
        let mut req_sum = 0i64;
        for &s in min_sms_per_partition {
            if s <= 0 {
                return Err(CoreWeirError::Cuda {
                    code: -1,
                    message: format!("Partition SM request must be > 0, got {s}"),
                });
            }
            req_sum += i64::from(s);
        }

        let gc = self
            .inner
            .driver
            .syms
            .green_ctx
            .as_ref()
            .ok_or_else(|| CoreWeirError::Cuda {
                code: -5,
                message: "Driver does not export CUDA 12.4+ Green Context symbols".to_string(),
            })?;

        let mut full_sm = CuDevResource::default();
        // SAFETY: Queries SM resource descriptor for `self.inner.cu_device`.
        self.inner.driver.check(
            unsafe {
                (gc.device_get_dev_resource)(
                    self.inner.cu_device,
                    &mut full_sm,
                    CU_DEV_RESOURCE_TYPE_SM,
                )
            },
            "cuDeviceGetDevResource",
        )?;

        let full_info = full_sm.as_sm();
        if full_sm.type_ != CU_DEV_RESOURCE_TYPE_SM || full_info.min_sm_partition_size == 0 {
            return Err(CoreWeirError::Cuda {
                code: -5,
                message: "Device does not support Green Context SM partitioning".to_string(),
            });
        }
        if req_sum > i64::from(full_info.sm_count) {
            return Err(CoreWeirError::Cuda {
                code: -3,
                message: format!(
                    "Requested SM sum {req_sum} exceeds device SMs {}",
                    full_info.sm_count
                ),
            });
        }

        let mut part_res = [CuDevResource::default(); MAX_GREEN_PARTITIONS];
        let mut temp_rem_gctxs: Vec<CuGreenCtx> = Vec::new();
        self.split_nway_resources(
            gc,
            &full_sm,
            min_sms_per_partition,
            ignore_coscheduling,
            &mut part_res,
            &mut temp_rem_gctxs,
        )?;

        let mut gctxs: Vec<CuGreenCtx> = vec![std::ptr::null_mut(); k];
        let mut streams: Vec<CuStream> = vec![std::ptr::null_mut(); k];
        let sm_counts: Vec<i32> = part_res
            .iter()
            .take(k)
            .map(|item| item.as_sm().sm_count as i32)
            .collect();

        if let Err(err) = self.materialize_nway_partitions(
            gc,
            &mut part_res[..k],
            enable_balanced_wq,
            &mut gctxs,
            &mut streams,
        ) {
            cleanup_nway_partial(
                &self.inner.driver,
                gc,
                &mut gctxs,
                &mut streams,
                &mut temp_rem_gctxs,
            );
            return Err(err);
        }

        cleanup_rem_gctxs(gc, &mut temp_rem_gctxs);

        Ok(DriverGreenNwaySplit::new(
            Arc::clone(&self.inner),
            sm_counts,
            gctxs,
            streams,
        ))
    }

    fn split_nway_resources(
        &self,
        gc: &GreenCtxSymbols,
        full_sm: &CuDevResource,
        min_sms_per_partition: &[i32],
        ignore_coscheduling: bool,
        part_res: &mut [CuDevResource; MAX_GREEN_PARTITIONS],
        temp_rem_gctxs: &mut Vec<CuGreenCtx>,
    ) -> Result<()> {
        let k = min_sms_per_partition.len();
        let full_info = full_sm.as_sm();

        if let Some(split_fn) = gc.sm_resource_split {
            let cosched = if ignore_coscheduling {
                2
            } else {
                full_info.sm_coscheduled_alignment.max(2)
            };
            let min_floor = if ignore_coscheduling {
                2
            } else {
                full_info.min_sm_partition_size.max(2)
            };
            let mut group_params = [CuDevSmResourceGroupParams::default(); MAX_GREEN_PARTITIONS];
            let nb_carved = k - 1;
            let mut carved_total = 0u64;
            for i in 0..nb_carved {
                let raw_req = min_sms_per_partition[i] as u32;
                let floored = raw_req.max(min_floor);
                let aligned = floored.div_ceil(cosched) * cosched;
                group_params[i] = CuDevSmResourceGroupParams {
                    sm_count: aligned,
                    coscheduled_sm_count: cosched,
                    preferred_coscheduled_sm_count: 0,
                    flags: CU_DEV_SM_RESOURCE_GROUP_DEFAULT,
                    reserved: [0; 12],
                };
                carved_total += u64::from(aligned);
            }
            let final_min = (min_sms_per_partition[k - 1] as u32).max(min_floor);
            if carved_total + u64::from(final_min) > u64::from(full_info.sm_count) {
                return Err(CoreWeirError::Cuda {
                    code: -3,
                    message: "Carved SM groups + remainder exceed total SMs".to_string(),
                });
            }
            let mut rem_res = CuDevResource::default();
            // SAFETY: `part_res` and `group_params` hold `>= nb_carved` valid elements.
            let rc = unsafe {
                split_fn(
                    part_res.as_mut_ptr(),
                    nb_carved as c_uint,
                    full_sm,
                    &mut rem_res,
                    0,
                    group_params.as_mut_ptr(),
                )
            };
            if rc == CUDA_ERROR_INVALID_VALUE || rc == CUDA_ERROR_INVALID_RESOURCE_CONFIGURATION {
                return Err(CoreWeirError::Cuda {
                    code: -3,
                    message: format!("Invalid N-way SM split configuration (CUresult {rc})"),
                });
            }
            self.inner.driver.check(rc, "cuDevSmResourceSplit")?;
            for (i, item) in part_res.iter().take(nb_carved).enumerate() {
                let sm = item.as_sm();
                if item.type_ != CU_DEV_RESOURCE_TYPE_SM
                    || sm.sm_count < min_sms_per_partition[i] as u32
                {
                    return Err(CoreWeirError::Cuda {
                        code: -3,
                        message: format!("Partition {i} got fewer SMs than requested"),
                    });
                }
            }
            let rem_sm = rem_res.as_sm();
            if rem_res.type_ != CU_DEV_RESOURCE_TYPE_SM || rem_sm.sm_count < final_min {
                return Err(CoreWeirError::Cuda {
                    code: -3,
                    message: "Remainder partition got fewer SMs than minimum floor".to_string(),
                });
            }
            part_res[k - 1] = rem_res;
            return Ok(());
        }

        // CUDA 12.4..13.0 iterative split fallback
        temp_rem_gctxs.reserve(k);
        let mut remaining = *full_sm;
        let split_flags = if ignore_coscheduling {
            CU_DEV_SM_RESOURCE_SPLIT_IGNORE_SM_COSCHEDULING
        } else {
            0
        };

        for (i, &req_raw) in min_sms_per_partition.iter().take(k - 1).enumerate() {
            let req_i = req_raw as c_uint;
            let rem_sm = remaining.as_sm();
            if remaining.type_ != CU_DEV_RESOURCE_TYPE_SM || rem_sm.sm_count <= req_i {
                cleanup_rem_gctxs(gc, temp_rem_gctxs);
                return Err(CoreWeirError::Cuda {
                    code: -3,
                    message: "Insufficient remaining SMs for iterative N-way split".to_string(),
                });
            }
            let mut nb_groups: c_uint = 1;
            let mut next_rem = CuDevResource::default();
            // SAFETY: Iterative 2-way split from `remaining`.
            let rc = unsafe {
                (gc.sm_resource_split_by_count)(
                    &mut part_res[i],
                    &mut nb_groups,
                    &remaining,
                    &mut next_rem,
                    split_flags,
                    req_i,
                )
            };
            if rc != CUDA_SUCCESS {
                cleanup_rem_gctxs(gc, temp_rem_gctxs);
                if matches!(
                    rc,
                    CUDA_ERROR_INVALID_VALUE | CUDA_ERROR_INVALID_RESOURCE_CONFIGURATION
                ) {
                    return Err(CoreWeirError::Cuda {
                        code: -3,
                        message: format!(
                            "cuDevSmResourceSplitByCount(nway) rejected partition {i} (req={req_i}, rc={rc})"
                        ),
                    });
                }
                return Err(format_cu_err(
                    &self.inner.driver.syms,
                    rc,
                    "cuDevSmResourceSplitByCount(nway)",
                ));
            }
            if nb_groups < 1
                || part_res[i].as_sm().sm_count < req_i
                || next_rem.as_sm().sm_count == 0
            {
                cleanup_rem_gctxs(gc, temp_rem_gctxs);
                return Err(CoreWeirError::Cuda {
                    code: -3,
                    message: format!(
                        "Iterative N-way split partition {i} failed SM validation (groups={nb_groups}, got={}, req={req_i}, rem={})",
                        part_res[i].as_sm().sm_count,
                        next_rem.as_sm().sm_count
                    ),
                });
            }
            if i + 1 < k - 1 {
                let get_gctx_res = match gc.green_ctx_get_dev_resource {
                    Some(f) => f,
                    None => {
                        cleanup_rem_gctxs(gc, temp_rem_gctxs);
                        return Err(CoreWeirError::Cuda {
                            code: -5,
                            message: "cuGreenCtxGetDevResource missing for CUDA 12.x N-way split"
                                .to_string(),
                        });
                    }
                };
                let mut rem_desc: CuDevResourceDesc = std::ptr::null_mut();
                let mut tmp_gctx: CuGreenCtx = std::ptr::null_mut();
                // SAFETY: Materialize intermediate remainder Green Context.
                let rc_desc =
                    unsafe { (gc.resource_generate_desc)(&mut rem_desc, &mut next_rem, 1) };
                if rc_desc != CUDA_SUCCESS {
                    cleanup_rem_gctxs(gc, temp_rem_gctxs);
                    return Err(format_cu_err(
                        &self.inner.driver.syms,
                        rc_desc,
                        "cuDevResourceGenerateDesc(rem)",
                    ));
                }
                // SAFETY: Create intermediate Green Context.
                let rc_gc = unsafe {
                    (gc.green_ctx_create)(
                        &mut tmp_gctx,
                        rem_desc,
                        self.inner.cu_device,
                        CU_GREEN_CTX_DEFAULT_STREAM,
                    )
                };
                if rc_gc != CUDA_SUCCESS {
                    cleanup_rem_gctxs(gc, temp_rem_gctxs);
                    return Err(format_cu_err(
                        &self.inner.driver.syms,
                        rc_gc,
                        "cuGreenCtxCreate(rem)",
                    ));
                }
                temp_rem_gctxs.push(tmp_gctx);
                remaining = CuDevResource::default();
                // SAFETY: Query splittable SM resource from intermediate Green Context.
                let rc_get =
                    unsafe { get_gctx_res(tmp_gctx, &mut remaining, CU_DEV_RESOURCE_TYPE_SM) };
                if rc_get != CUDA_SUCCESS {
                    cleanup_rem_gctxs(gc, temp_rem_gctxs);
                    return Err(format_cu_err(
                        &self.inner.driver.syms,
                        rc_get,
                        "cuGreenCtxGetDevResource",
                    ));
                }
            } else {
                remaining = next_rem;
            }
        }
        let last_req = min_sms_per_partition[k - 1] as c_uint;
        if remaining.type_ != CU_DEV_RESOURCE_TYPE_SM || remaining.as_sm().sm_count < last_req {
            cleanup_rem_gctxs(gc, temp_rem_gctxs);
            return Err(CoreWeirError::Cuda {
                code: -3,
                message: format!(
                    "Final iterative N-way remainder has {} SMs < requested {last_req}",
                    remaining.as_sm().sm_count
                ),
            });
        }
        part_res[k - 1] = remaining;
        Ok(())
    }

    fn materialize_nway_partitions(
        &self,
        gc: &GreenCtxSymbols,
        part_res: &mut [CuDevResource],
        enable_balanced_wq: bool,
        gctxs: &mut [CuGreenCtx],
        streams: &mut [CuStream],
    ) -> Result<()> {
        let k = part_res.len();
        let mut created_bwq = false;

        if enable_balanced_wq {
            if let Some(wq_template) =
                query_wq_template(&self.inner.driver, gc, self.inner.cu_device, self.inner.ctx)
            {
                let mut ok = true;
                for i in 0..k {
                    let mut pair = [part_res[i], wq_template];
                    let mut desc: CuDevResourceDesc = std::ptr::null_mut();
                    // SAFETY: Generate descriptor with SM + balanced workqueue config.
                    let rc_d =
                        unsafe { (gc.resource_generate_desc)(&mut desc, pair.as_mut_ptr(), 2) };
                    if rc_d != CUDA_SUCCESS {
                        ok = false;
                        break;
                    }
                    // SAFETY: Create partition Green Context.
                    let rc_g = unsafe {
                        (gc.green_ctx_create)(
                            &mut gctxs[i],
                            desc,
                            self.inner.cu_device,
                            CU_GREEN_CTX_DEFAULT_STREAM,
                        )
                    };
                    if rc_g != CUDA_SUCCESS {
                        gctxs[i] = std::ptr::null_mut();
                        ok = false;
                        break;
                    }
                }
                if ok {
                    created_bwq = true;
                } else {
                    cleanup_gctxs_streams(&self.inner.driver, gc, gctxs, streams);
                }
            }
        }

        if !created_bwq {
            for i in 0..k {
                let mut desc: CuDevResourceDesc = std::ptr::null_mut();
                // SAFETY: Generate SM-only descriptor.
                self.inner.driver.check(
                    unsafe { (gc.resource_generate_desc)(&mut desc, &mut part_res[i], 1) },
                    "cuDevResourceGenerateDesc(nway)",
                )?;
                // SAFETY: Create partition Green Context.
                if let Err(err) = self.inner.driver.check(
                    unsafe {
                        (gc.green_ctx_create)(
                            &mut gctxs[i],
                            desc,
                            self.inner.cu_device,
                            CU_GREEN_CTX_DEFAULT_STREAM,
                        )
                    },
                    "cuGreenCtxCreate(nway)",
                ) {
                    gctxs[i] = std::ptr::null_mut();
                    return Err(err);
                }
            }
        }

        for i in 0..k {
            // SAFETY: Create non-blocking stream in partition `i`.
            if let Err(err) = self.inner.driver.check(
                unsafe {
                    (gc.green_ctx_stream_create)(
                        &mut streams[i],
                        gctxs[i],
                        CU_STREAM_NON_BLOCKING,
                        0,
                    )
                },
                "cuGreenCtxStreamCreate(nway)",
            ) {
                streams[i] = std::ptr::null_mut();
                return Err(err);
            }
        }
        Ok(())
    }

    /// Launches `kernel_fill_f32` (`[-0.5, 0.5]`) on `stream`.
    pub fn launch_fill_f32(
        &self,
        stream: DriverStreamRef<'_>,
        buf: &mut DriverBuffer,
        n: i32,
        seed: u64,
    ) -> Result<()> {
        if n <= 0 || (n as usize) * 4 > buf.bytes() {
            return Err(CoreWeirError::Cuda {
                code: -1,
                message: format!("launch_fill_f32 n={n} out of range for {} bytes", buf.bytes()),
            });
        }
        if (buf.ptr() & 0x3) != 0 {
            return Err(CoreWeirError::Cuda {
                code: -2,
                message: "launch_fill_f32 requires 4-byte aligned pointer".to_string(),
            });
        }
        let blocks = ((n as i64 + 255) / 256).clamp(1, 1024) as c_uint;
        let mut d_out = buf.ptr();
        let mut n_arg = n;
        let mut seed_arg = seed;
        let mut params: [*mut c_void; 3] = [
            (&mut d_out as *mut CuDevicePtr).cast(),
            (&mut n_arg as *mut i32).cast(),
            (&mut seed_arg as *mut u64).cast(),
        ];
        // SAFETY: `params` matches `kernel_fill_f32(float*, int32_t, uint64_t)`.
        self.launch(self.kernels.fill_f32, blocks, 256, stream, &mut params)
    }

    /// Launches `kernel_fill_f16` (`[-half_range, half_range]`) on `stream`.
    pub fn launch_fill_f16(
        &self,
        stream: DriverStreamRef<'_>,
        buf: &mut DriverBuffer,
        n: i32,
        seed: u64,
        half_range: f32,
    ) -> Result<()> {
        if n <= 0 || (n as usize) * 2 > buf.bytes() || !half_range.is_finite() || half_range < 0.0
        {
            return Err(CoreWeirError::Cuda {
                code: -1,
                message: format!("launch_fill_f16 invalid args n={n}, bytes={}", buf.bytes()),
            });
        }
        if (buf.ptr() & 0x1) != 0 {
            return Err(CoreWeirError::Cuda {
                code: -2,
                message: "launch_fill_f16 requires 2-byte aligned pointer".to_string(),
            });
        }
        let blocks = ((n as i64 + 255) / 256).clamp(1, 1024) as c_uint;
        let mut d_out = buf.ptr();
        let mut n_arg = n;
        let mut seed_arg = seed;
        let mut hr_arg = half_range;
        let mut params: [*mut c_void; 4] = [
            (&mut d_out as *mut CuDevicePtr).cast(),
            (&mut n_arg as *mut i32).cast(),
            (&mut seed_arg as *mut u64).cast(),
            (&mut hr_arg as *mut f32).cast(),
        ];
        // SAFETY: `params` matches `kernel_fill_f16(__half*, int32_t, uint64_t, float)`.
        self.launch(self.kernels.fill_f16, blocks, 256, stream, &mut params)
    }

    /// Launches `kernel_fill_i32` synchronously or on `stream`.
    pub fn launch_fill_i32(
        &self,
        stream: DriverStreamRef<'_>,
        buf: &mut DriverBuffer,
        val: i32,
        count: i32,
    ) -> Result<()> {
        if count <= 0 || (count as usize) * 4 > buf.bytes() {
            return Err(CoreWeirError::Cuda {
                code: -1,
                message: format!("launch_fill_i32 count={count} out of range"),
            });
        }
        if (buf.ptr() & 0x3) != 0 {
            return Err(CoreWeirError::Cuda {
                code: -2,
                message: "launch_fill_i32 requires 4-byte aligned pointer".to_string(),
            });
        }
        let blocks = ((count as i64 + 255) / 256).clamp(1, 1024) as c_uint;
        let mut d_out = buf.ptr();
        let mut val_arg = val;
        let mut cnt_arg = count;
        let mut params: [*mut c_void; 3] = [
            (&mut d_out as *mut CuDevicePtr).cast(),
            (&mut val_arg as *mut i32).cast(),
            (&mut cnt_arg as *mut i32).cast(),
        ];
        // SAFETY: `params` matches `kernel_fill_i32(int32_t*, int32_t, int32_t)`.
        self.launch(self.kernels.fill_i32, blocks, 256, stream, &mut params)
    }

    /// Launches `kernel_probe_smids` on `stream` without synchronizing.
    pub fn launch_probe_smids(
        &self,
        stream: DriverStreamRef<'_>,
        buf: &mut DriverBuffer,
        n_blocks: i32,
        spin_cycles: u64,
    ) -> Result<()> {
        if n_blocks <= 0 || n_blocks > (1 << 20) {
            return Err(CoreWeirError::Cuda {
                code: -1,
                message: format!("launch_probe_smids invalid n_blocks={n_blocks}"),
            });
        }
        if (n_blocks as usize) * 4 > buf.bytes() {
            return Err(CoreWeirError::Cuda {
                code: -4,
                message: format!(
                    "launch_probe_smids n_blocks={n_blocks} exceeds {} bytes",
                    buf.bytes()
                ),
            });
        }
        if (buf.ptr() & 0x3) != 0 {
            return Err(CoreWeirError::Cuda {
                code: -2,
                message: "launch_probe_smids requires 4-byte aligned pointer".to_string(),
            });
        }
        let mut d_smids = buf.ptr();
        let mut spin = spin_cycles;
        let mut params: [*mut c_void; 2] = [
            (&mut d_smids as *mut CuDevicePtr).cast(),
            (&mut spin as *mut u64).cast(),
        ];
        // SAFETY: `params` matches `kernel_probe_smids(int32_t*, unsigned long long)`.
        self.launch(
            self.kernels.probe_smids,
            n_blocks as c_uint,
            32,
            stream,
            &mut params,
        )
    }

    /// Probes `%smid`s on a single `stream` and rejects `-1` migration.
    pub fn probe_sm_ids(
        &self,
        stream: DriverStreamRef<'_>,
        num_blocks: i32,
        spin_cycles: u64,
    ) -> Result<BTreeSet<i32>> {
        if num_blocks <= 0 {
            return Err(CoreWeirError::Cuda {
                code: -1,
                message: format!("num_blocks must be > 0, got {num_blocks}"),
            });
        }
        let mut buf = self.alloc_i32(num_blocks as usize)?;
        buf.memset_i32(-1, num_blocks)?;
        self.launch_probe_smids(stream, &mut buf, num_blocks, spin_cycles)?;
        self.stream_synchronize(stream)?;
        let mut host = vec![-1i32; num_blocks as usize];
        buf.copy_to_slice_d2h(&mut host)?;
        collect_smid_set(&host, 0)
    }

    /// Concurrently launches `%smid` probes across two streams (`urgent`, `bg`), returning both sets.
    pub fn probe_pair_sm_ids(
        &self,
        urgent_stream: DriverStreamRef<'_>,
        bg_stream: DriverStreamRef<'_>,
        urgent_buf: &mut DriverBuffer,
        bg_buf: &mut DriverBuffer,
        num_blocks: i32,
        spin_cycles: u64,
    ) -> Result<(BTreeSet<i32>, BTreeSet<i32>)> {
        urgent_buf.memset_i32(-1, num_blocks)?;
        bg_buf.memset_i32(-1, num_blocks)?;
        self.launch_probe_smids(urgent_stream, urgent_buf, num_blocks, spin_cycles)?;
        self.launch_probe_smids(bg_stream, bg_buf, num_blocks, spin_cycles)?;
        self.stream_synchronize(urgent_stream)?;
        self.stream_synchronize(bg_stream)?;
        let mut host_u = vec![-1i32; num_blocks as usize];
        let mut host_b = vec![-1i32; num_blocks as usize];
        urgent_buf.copy_to_slice_d2h(&mut host_u)?;
        bg_buf.copy_to_slice_d2h(&mut host_b)?;
        Ok((collect_smid_set(&host_u, 0)?, collect_smid_set(&host_b, 1)?))
    }

    /// Concurrently launches `%smid` probes across all `k` partitions of `split` and verifies disjointness.
    pub fn probe_nway_sm_ids(
        &self,
        split: &DriverGreenNwaySplit,
        num_blocks: i32,
        spin_cycles: u64,
    ) -> Result<Vec<BTreeSet<i32>>> {
        if split.is_closed() {
            return Err(CoreWeirError::Cuda {
                code: -1,
                message: "probe_nway_sm_ids rejected closed DriverGreenNwaySplit".to_string(),
            });
        }
        let k = split.partition_count();
        let mut bufs = Vec::with_capacity(k);
        for _ in 0..k {
            let mut b = self.alloc_i32(num_blocks as usize)?;
            b.memset_i32(-1, num_blocks)?;
            bufs.push(b);
        }
        for (i, buf) in bufs.iter_mut().enumerate() {
            let s = split.stream_ref(i)?;
            self.launch_probe_smids(s, buf, num_blocks, spin_cycles)?;
        }
        for i in 0..k {
            self.stream_synchronize(split.stream_ref(i)?)?;
        }
        let mut sets = Vec::with_capacity(k);
        let mut host = vec![-1i32; num_blocks as usize];
        for (i, buf) in bufs.iter().enumerate() {
            buf.copy_to_slice_d2h(&mut host)?;
            let set = collect_smid_set(&host, i)?;
            let cap = split.sm_counts()[i] as usize;
            if set.len() > cap {
                return Err(CoreWeirError::Cuda {
                    code: -3,
                    message: format!(
                        "Partition {i} observed {} distinct SMs exceeding allocated {cap} SMs",
                        set.len()
                    ),
                });
            }
            sets.push(set);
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

    /// Launches `kernel_fma_compute` on `stream`.
    pub fn launch_fma_compute(
        &self,
        stream: DriverStreamRef<'_>,
        out: &mut DriverBuffer,
        n: i32,
        iters: i32,
        num_blocks: i32,
    ) -> Result<()> {
        if n <= 0 || (n as usize) * 4 > out.bytes() {
            return Err(CoreWeirError::Cuda {
                code: -4,
                message: format!("launch_fma_compute buffer too small for n={n}"),
            });
        }
        if iters <= 0 || num_blocks <= 0 {
            return Err(CoreWeirError::Cuda {
                code: -1,
                message: format!(
                    "launch_fma_compute invalid iters={iters} or num_blocks={num_blocks}"
                ),
            });
        }
        if (out.ptr() & 0x3) != 0 {
            return Err(CoreWeirError::Cuda {
                code: -2,
                message: "launch_fma_compute requires 4-byte aligned pointer".to_string(),
            });
        }
        let max_blocks = ((n as i64) + 255) / 256;
        let blocks = (i64::from(num_blocks).min(max_blocks)).max(1) as c_uint;
        let mut d_out = out.ptr();
        let mut n_arg = n;
        let mut iters_arg = iters;
        let mut params: [*mut c_void; 3] = [
            (&mut d_out as *mut CuDevicePtr).cast(),
            (&mut n_arg as *mut i32).cast(),
            (&mut iters_arg as *mut i32).cast(),
        ];
        // SAFETY: `params` matches `kernel_fma_compute(float*, int32_t, int32_t)`.
        self.launch(self.kernels.fma_compute, blocks, 256, stream, &mut params)
    }

    /// Launches `kernel_stream_triad_vec4` on `stream`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_stream_triad(
        &self,
        stream: DriverStreamRef<'_>,
        a: &DriverBuffer,
        b: &DriverBuffer,
        c: &mut DriverBuffer,
        alpha: f32,
        n_vec4: i32,
        num_blocks: i32,
    ) -> Result<()> {
        let need_bytes = (n_vec4.max(0) as usize) * 16;
        if n_vec4 <= 0
            || a.bytes() < need_bytes
            || b.bytes() < need_bytes
            || c.bytes() < need_bytes
        {
            return Err(CoreWeirError::Cuda {
                code: -4,
                message: format!("launch_stream_triad buffer too small for n_vec4={n_vec4}"),
            });
        }
        if num_blocks <= 0 || !alpha.is_finite() {
            return Err(CoreWeirError::Cuda {
                code: -1,
                message: format!(
                    "launch_stream_triad invalid num_blocks={num_blocks} or alpha={alpha}"
                ),
            });
        }
        if ((a.ptr() | b.ptr() | c.ptr()) & 0xF) != 0 {
            return Err(CoreWeirError::Cuda {
                code: -2,
                message: "launch_stream_triad requires 16-byte aligned pointers".to_string(),
            });
        }
        let max_blocks = ((n_vec4 as i64) + 255) / 256;
        let blocks = (i64::from(num_blocks).min(max_blocks)).max(1) as c_uint;
        let mut d_a = a.ptr();
        let mut d_b = b.ptr();
        let mut d_c = c.ptr();
        let mut alpha_arg = alpha;
        let mut n_arg = n_vec4;
        let mut params: [*mut c_void; 5] = [
            (&mut d_a as *mut CuDevicePtr).cast(),
            (&mut d_b as *mut CuDevicePtr).cast(),
            (&mut d_c as *mut CuDevicePtr).cast(),
            (&mut alpha_arg as *mut f32).cast(),
            (&mut n_arg as *mut i32).cast(),
        ];
        // SAFETY: `params` matches `kernel_stream_triad_vec4(const float4*, const float4*, float4*, float, int32_t)`.
        self.launch(
            self.kernels.stream_triad_vec4,
            blocks,
            256,
            stream,
            &mut params,
        )
    }

    /// Launches cooperative DRAM-throttled `kernel_stream_triad_throttled_vec4` on `stream`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_stream_triad_throttled(
        &self,
        stream: DriverStreamRef<'_>,
        a: &DriverBuffer,
        b: &DriverBuffer,
        c: &mut DriverBuffer,
        alpha: f32,
        n_vec4: i32,
        num_blocks: i32,
        flag: &DriverBuffer,
        throttle_ns: u32,
        check_stride: i32,
    ) -> Result<()> {
        let need_bytes = (n_vec4.max(0) as usize) * 16;
        if n_vec4 <= 0
            || a.bytes() < need_bytes
            || b.bytes() < need_bytes
            || c.bytes() < need_bytes
            || flag.bytes() < 4
        {
            return Err(CoreWeirError::Cuda {
                code: -4,
                message: format!(
                    "launch_stream_triad_throttled buffer too small for n_vec4={n_vec4}"
                ),
            });
        }
        if num_blocks <= 0 || check_stride <= 0 || !alpha.is_finite() {
            return Err(CoreWeirError::Cuda {
                code: -1,
                message: format!(
                    "launch_stream_triad_throttled invalid num_blocks={num_blocks}, check_stride={check_stride}, alpha={alpha}"
                ),
            });
        }
        if ((a.ptr() | b.ptr() | c.ptr()) & 0xF) != 0 || (flag.ptr() & 0x3) != 0 {
            return Err(CoreWeirError::Cuda {
                code: -2,
                message:
                    "launch_stream_triad_throttled requires 16B-aligned vectors and 4B-aligned flag"
                        .to_string(),
            });
        }
        let max_blocks = ((n_vec4 as i64) + 255) / 256;
        let blocks = (i64::from(num_blocks).min(max_blocks)).max(1) as c_uint;
        let mut d_a = a.ptr();
        let mut d_b = b.ptr();
        let mut d_c = c.ptr();
        let mut alpha_arg = alpha;
        let mut n_arg = n_vec4;
        let mut d_flag = flag.ptr();
        let mut throttle_arg = throttle_ns;
        let mut stride_arg = check_stride;
        let mut params: [*mut c_void; 8] = [
            (&mut d_a as *mut CuDevicePtr).cast(),
            (&mut d_b as *mut CuDevicePtr).cast(),
            (&mut d_c as *mut CuDevicePtr).cast(),
            (&mut alpha_arg as *mut f32).cast(),
            (&mut n_arg as *mut i32).cast(),
            (&mut d_flag as *mut CuDevicePtr).cast(),
            (&mut throttle_arg as *mut u32).cast(),
            (&mut stride_arg as *mut i32).cast(),
        ];
        // SAFETY: `params` matches `kernel_stream_triad_throttled_vec4(const float4*, const float4*, float4*, float, int32_t, const int32_t*, uint32_t, int32_t)`.
        self.launch(
            self.kernels.stream_triad_throttled_vec4,
            blocks,
            256,
            stream,
            &mut params,
        )
    }

    /// Launches `kernel_set_i32_flag` on `stream` (L2-visible via `__threadfence`).
    pub fn launch_set_flag(
        &self,
        stream: DriverStreamRef<'_>,
        flag: &mut DriverBuffer,
        value: i32,
    ) -> Result<()> {
        if flag.bytes() < 4 {
            return Err(CoreWeirError::Cuda {
                code: -4,
                message: format!("launch_set_flag requires >= 4 bytes, got {}", flag.bytes()),
            });
        }
        if (flag.ptr() & 0x3) != 0 {
            return Err(CoreWeirError::Cuda {
                code: -2,
                message: "launch_set_flag requires 4-byte aligned pointer".to_string(),
            });
        }
        let mut d_flag = flag.ptr();
        let mut val_arg = value;
        let mut params: [*mut c_void; 2] = [
            (&mut d_flag as *mut CuDevicePtr).cast(),
            (&mut val_arg as *mut i32).cast(),
        ];
        // SAFETY: `params` matches `kernel_set_i32_flag(int32_t*, int32_t)`.
        self.launch(self.kernels.set_i32_flag, 1, 1, stream, &mut params)
    }

    /// Queries `(MAX_PERSISTING_L2_CACHE_SIZE, MAX_ACCESS_POLICY_WINDOW_SIZE)` in bytes.
    pub fn query_max_persisting_l2_bytes(&self) -> Result<(i32, i32)> {
        let query_opt = |attr: c_int| -> Result<i32> {
            let mut val: c_int = 0;
            // SAFETY: `val` is a valid stack integer and `self.inner.cu_device` is valid.
            let rc = unsafe {
                (self.inner.driver.syms.device_get_attribute)(
                    &mut val,
                    attr,
                    self.inner.cu_device,
                )
            };
            if rc == CUDA_ERROR_NOT_SUPPORTED || rc == CUDA_ERROR_INVALID_VALUE {
                return Ok(0);
            }
            self.inner.driver.check(rc, "cuDeviceGetAttribute(L2)")?;
            Ok(val.max(0))
        };
        let max_persist = query_opt(CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE)?;
        let max_window = query_opt(CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE)?;
        Ok((max_persist, max_window))
    }

    /// Configures `CU_LIMIT_PERSISTING_L2_CACHE_SIZE` on this context (`0` to release).
    pub fn set_persisting_l2_limit(&self, bytes: u64) -> Result<()> {
        let limit_bytes = usize::try_from(bytes).map_err(|_| CoreWeirError::Cuda {
            code: -1,
            message: format!("set_persisting_l2_limit bytes={bytes} overflows usize"),
        })?;
        self.make_current()?;
        // SAFETY: Context is active on this thread and `CU_LIMIT_PERSISTING_L2_CACHE_SIZE` takes `size_t`.
        self.inner.driver.check(
            unsafe {
                (self.inner.driver.syms.ctx_set_limit)(
                    CU_LIMIT_PERSISTING_L2_CACHE_SIZE,
                    limit_bytes,
                )
            },
            "cuCtxSetLimit(CU_LIMIT_PERSISTING_L2_CACHE_SIZE)",
        )
    }

    /// Applies `CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW` to `stream` (`num_bytes == 0` resets).
    pub fn stream_set_l2_access_policy(
        &self,
        stream: DriverStreamRef<'_>,
        base_ptr: u64,
        num_bytes: u64,
        hit_ratio: f32,
        hit_prop: i32,
        miss_prop: i32,
    ) -> Result<()> {
        if stream.raw().is_null()
            || !hit_ratio.is_finite()
            || !(0.0..=1.0).contains(&hit_ratio)
            || !(0..=2).contains(&hit_prop)
            || !(0..=1).contains(&miss_prop)
            || (num_bytes > 0 && base_ptr == 0)
        {
            return Err(CoreWeirError::Cuda {
                code: -1,
                message: "stream_set_l2_access_policy invalid arguments".to_string(),
            });
        }
        let base_void = u64_to_void_ptr(base_ptr, "stream_set_l2_access_policy")?;
        let window_bytes = usize::try_from(num_bytes).map_err(|_| CoreWeirError::Cuda {
            code: -1,
            message: format!("stream_set_l2_access_policy num_bytes={num_bytes} overflows usize"),
        })?;
        let set_attr = self
            .inner
            .driver
            .syms
            .stream_set_attribute
            .ok_or_else(|| CoreWeirError::Cuda {
                code: -5,
                message: "Driver does not export cuStreamSetAttribute".to_string(),
            })?;
        self.make_current()?;
        // Zero-initialize all 64 bytes of `CUstreamAttrValue` (including tail padding `28..64`).
        let mut attr_val = CuStreamAttrValue::default();
        attr_val.access_policy_window = CuAccessPolicyWindow {
            base_ptr: base_void,
            num_bytes: window_bytes,
            hit_ratio,
            hit_prop,
            miss_prop,
        };
        // SAFETY: `stream` is live and `attr_val` is a 64-byte `CUstreamAttrValue` union.
        self.inner.driver.check(
            unsafe {
                set_attr(
                    stream.raw(),
                    CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW,
                    &attr_val,
                )
            },
            "cuStreamSetAttribute(ACCESS_POLICY_WINDOW)",
        )
    }

    /// Captures `kernel_probe_smids` on `capture_stream` and instantiates a reusable [`DriverGraphExec`].
    pub fn graph_capture_probe_smids(
        &self,
        capture_stream: DriverStreamRef<'_>,
        smids: &mut DriverBuffer,
        num_blocks: i32,
        spin_cycles: u64,
    ) -> Result<DriverGraphExec> {
        if capture_stream.raw().is_null() || num_blocks <= 0 || num_blocks > (1 << 20) {
            return Err(CoreWeirError::Cuda {
                code: -1,
                message: format!(
                    "graph_capture_probe_smids invalid stream or num_blocks={num_blocks}"
                ),
            });
        }
        if (num_blocks as usize) * 4 > smids.bytes() {
            return Err(CoreWeirError::Cuda {
                code: -4,
                message: format!(
                    "graph_capture_probe_smids buffer too small ({} < {})",
                    smids.bytes(),
                    (num_blocks as usize) * 4
                ),
            });
        }
        if (smids.ptr() & 0x3) != 0 {
            return Err(CoreWeirError::Cuda {
                code: -2,
                message: "graph_capture_probe_smids requires 4-byte aligned buffer".to_string(),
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
                message: "Driver does not export CUDA 12.0+ Graph API symbols".to_string(),
            })?;

        self.make_current()?;
        // SAFETY: `capture_stream` is a live non-blocking `CUstream`.
        self.inner.driver.check(
            unsafe {
                (g.stream_begin_capture)(capture_stream.raw(), CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
            },
            "cuStreamBeginCapture_v2",
        )?;

        let mut d_smids = smids.ptr();
        let mut spin = spin_cycles;
        let mut params: [*mut c_void; 2] = [
            (&mut d_smids as *mut CuDevicePtr).cast(),
            (&mut spin as *mut u64).cast(),
        ];
        // SAFETY: `params` matches `kernel_probe_smids(int32_t*, unsigned long long)`.
        let rc_launch = unsafe {
            (self.inner.driver.syms.launch_kernel)(
                self.kernels.probe_smids,
                num_blocks as c_uint,
                1,
                1,
                32,
                1,
                1,
                0,
                capture_stream.raw(),
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        if rc_launch != CUDA_SUCCESS {
            let mut cleanup_graph: CuGraph = std::ptr::null_mut();
            // SAFETY: End failed capture cleanly and destroy any partial graph.
            unsafe {
                let _ = (g.stream_end_capture)(capture_stream.raw(), &mut cleanup_graph);
                if !cleanup_graph.is_null() {
                    let _ = (g.graph_destroy)(cleanup_graph);
                }
            }
            return Err(format_cu_err(
                &self.inner.driver.syms,
                rc_launch,
                "cuLaunchKernel(graph_capture_probe_smids)",
            ));
        }

        let mut graph: CuGraph = std::ptr::null_mut();
        // SAFETY: `graph` receives the captured `CUgraph`.
        let rc_end = unsafe { (g.stream_end_capture)(capture_stream.raw(), &mut graph) };
        if rc_end != CUDA_SUCCESS {
            if !graph.is_null() {
                // SAFETY: Clean up partial graph on end-capture failure.
                unsafe {
                    let _ = (g.graph_destroy)(graph);
                }
            }
            return Err(format_cu_err(
                &self.inner.driver.syms,
                rc_end,
                "cuStreamEndCapture",
            ));
        }
        if graph.is_null() {
            return Err(format_cu_err(
                &self.inner.driver.syms,
                CUDA_ERROR_INVALID_HANDLE,
                "cuStreamEndCapture(null)",
            ));
        }

        let mut graph_exec: CuGraphExec = std::ptr::null_mut();
        // SAFETY: CUDA 12.0+ 3-argument `cuGraphInstantiateWithFlags` (matching `cuGraphInstantiate` macro).
        let rc_inst = unsafe { (g.graph_instantiate_with_flags)(&mut graph_exec, graph, 0u64) };
        // SAFETY: Destroy captured template graph immediately after instantiation.
        unsafe {
            let _ = (g.graph_destroy)(graph);
        }
        if rc_inst != CUDA_SUCCESS {
            if !graph_exec.is_null() {
                // SAFETY: Clean up partial graph exec handle on error.
                unsafe {
                    let _ = (g.graph_exec_destroy)(graph_exec);
                }
            }
            return Err(format_cu_err(
                &self.inner.driver.syms,
                rc_inst,
                "cuGraphInstantiateWithFlags",
            ));
        }

        Ok(DriverGraphExec::new_with_buffers(
            Arc::clone(&self.inner),
            graph_exec,
            vec![smids.retain_alloc()],
        ))
    }

    /// Launches `kernel_urgent_reduce` on `stream`.
    pub fn launch_urgent_reduce(
        &self,
        stream: DriverStreamRef<'_>,
        input: &DriverBuffer,
        out: &mut DriverBuffer,
        n: i32,
        fma_steps: i32,
        num_blocks: i32,
    ) -> Result<()> {
        if n <= 0
            || num_blocks <= 0
            || (n as usize) * 4 > input.bytes()
            || (num_blocks as usize) * 4 > out.bytes()
        {
            return Err(CoreWeirError::Cuda {
                code: -4,
                message: format!(
                    "launch_urgent_reduce buffer too small for n={n}, num_blocks={num_blocks}"
                ),
            });
        }
        if fma_steps < 0 || num_blocks > (1 << 22) {
            return Err(CoreWeirError::Cuda {
                code: -1,
                message: format!(
                    "launch_urgent_reduce invalid fma_steps={fma_steps} or num_blocks={num_blocks}"
                ),
            });
        }
        if ((input.ptr() | out.ptr()) & 0x3) != 0 {
            return Err(CoreWeirError::Cuda {
                code: -2,
                message: "launch_urgent_reduce requires 4-byte aligned pointers".to_string(),
            });
        }
        let mut d_in = input.ptr();
        let mut d_out = out.ptr();
        let mut n_arg = n;
        let mut steps_arg = fma_steps;
        let mut params: [*mut c_void; 4] = [
            (&mut d_in as *mut CuDevicePtr).cast(),
            (&mut d_out as *mut CuDevicePtr).cast(),
            (&mut n_arg as *mut i32).cast(),
            (&mut steps_arg as *mut i32).cast(),
        ];
        // SAFETY: `params` matches `kernel_urgent_reduce(const float*, float*, int32_t, int32_t)`.
        self.launch(
            self.kernels.urgent_reduce,
            num_blocks as c_uint,
            256,
            stream,
            &mut params,
        )
    }

    fn launch(
        &self,
        func: CuFunction,
        grid_x: c_uint,
        block_x: c_uint,
        stream: DriverStreamRef<'_>,
        params: &mut [*mut c_void],
    ) -> Result<()> {
        self.make_current()?;
        // SAFETY: Caller verified kernel signature and argument pointer types.
        self.inner.driver.check(
            unsafe {
                (self.inner.driver.syms.launch_kernel)(
                    func,
                    grid_x,
                    1,
                    1,
                    block_x,
                    1,
                    1,
                    0,
                    stream.raw(),
                    params.as_mut_ptr(),
                    std::ptr::null_mut(),
                )
            },
            "cuLaunchKernel",
        )
    }
}

fn cleanup_rem_gctxs(gc: &GreenCtxSymbols, rems: &mut Vec<CuGreenCtx>) {
    for g in rems.drain(..).rev() {
        if !g.is_null() {
            // SAFETY: Destroys temporary intermediate Green Contexts after child creation/error.
            unsafe {
                let _ = (gc.green_ctx_destroy)(g);
            }
        }
    }
}

fn cleanup_gctxs_streams(
    driver: &CudaDriver,
    gc: &GreenCtxSymbols,
    gctxs: &mut [CuGreenCtx],
    streams: &mut [CuStream],
) {
    for s in streams.iter_mut() {
        if !s.is_null() {
            // SAFETY: Destroy partial stream.
            unsafe {
                let _ = (driver.syms.stream_destroy)(*s);
            }
            *s = std::ptr::null_mut();
        }
    }
    for g in gctxs.iter_mut() {
        if !g.is_null() {
            // SAFETY: Destroy partial Green Context.
            unsafe {
                let _ = (gc.green_ctx_destroy)(*g);
            }
            *g = std::ptr::null_mut();
        }
    }
}

fn cleanup_nway_partial(
    driver: &CudaDriver,
    gc: &GreenCtxSymbols,
    gctxs: &mut [CuGreenCtx],
    streams: &mut [CuStream],
    rems: &mut Vec<CuGreenCtx>,
) {
    cleanup_gctxs_streams(driver, gc, gctxs, streams);
    cleanup_rem_gctxs(gc, rems);
}

fn collect_smid_set(host: &[i32], part_idx: usize) -> Result<BTreeSet<i32>> {
    let mut set = BTreeSet::new();
    for (block_idx, &smid) in host.iter().enumerate() {
        if smid < 0 {
            return Err(CoreWeirError::Cuda {
                code: -3,
                message: format!(
                    "Partition {part_idx} SM probe block {block_idx} reported -1 (intra-kernel migration or incomplete execution)"
                ),
            });
        }
        set.insert(smid);
    }
    Ok(set)
}
