//! CUDA Driver ABI types, constants, and dynamically resolved symbol tables.
//!
//! Verified against CUDA 13.1 `cuda.h`.

use std::ffi::{c_char, c_int, c_uint, c_void};

pub type CuResult = c_int;
pub type CuDevice = c_int;
pub type CuContext = *mut c_void;
pub type CuModule = *mut c_void;
pub type CuFunction = *mut c_void;
pub type CuStream = *mut c_void;
pub type CuEvent = *mut c_void;
pub type CuGraph = *mut c_void;
pub type CuGraphExec = *mut c_void;
pub type CuGreenCtx = *mut c_void;
pub type CuDevResourceDesc = *mut c_void;
pub type CuDevicePtr = u64;

pub(super) const CUDA_SUCCESS: CuResult = 0;
pub(super) const CUDA_ERROR_INVALID_VALUE: CuResult = 1;
pub(super) const CUDA_ERROR_NO_DEVICE: CuResult = 100;
pub(super) const CUDA_ERROR_INVALID_CONTEXT: CuResult = 201;
pub(super) const CUDA_ERROR_INVALID_HANDLE: CuResult = 400;
pub(super) const CUDA_ERROR_NOT_READY: CuResult = 600;
pub(super) const CUDA_ERROR_NOT_SUPPORTED: CuResult = 801;
pub(super) const CUDA_ERROR_INVALID_RESOURCE_CONFIGURATION: CuResult = 915;

pub(super) const CU_EVENT_DEFAULT: c_uint = 0x0;
pub(super) const CU_EVENT_DISABLE_TIMING: c_uint = 0x2;
pub(super) const CU_STREAM_NON_BLOCKING: c_uint = 0x1;
pub(super) const CU_GREEN_CTX_DEFAULT_STREAM: c_uint = 0x1;
pub(super) const CU_STREAM_CAPTURE_MODE_THREAD_LOCAL: c_uint = 1;

pub(super) const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: c_int = 16;
pub(super) const CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE: c_int = 38;
pub(super) const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
pub(super) const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;
pub(super) const CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE: c_int = 108;
pub(super) const CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE: c_int = 109;

pub(super) const CU_LIMIT_PERSISTING_L2_CACHE_SIZE: c_int = 0x06;
pub(super) const CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW: c_int = 1;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct CuAccessPolicyWindow {
    pub(super) base_ptr: *mut c_void,
    pub(super) num_bytes: usize,
    pub(super) hit_ratio: f32,
    pub(super) hit_prop: c_int,
    pub(super) miss_prop: c_int,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) union CuStreamAttrValue {
    pub(super) pad: [u8; 64],
    pub(super) access_policy_window: CuAccessPolicyWindow,
}

impl Default for CuStreamAttrValue {
    fn default() -> Self {
        Self { pad: [0u8; 64] }
    }
}

const _: () = assert!(std::mem::size_of::<CuStreamAttrValue>() == 64);

pub(super) const CU_DEV_RESOURCE_TYPE_SM: u32 = 1;
pub(super) const CU_DEV_RESOURCE_TYPE_WORKQUEUE_CONFIG: u32 = 1000;
pub(super) const CU_WORKQUEUE_SCOPE_GREEN_CTX_BALANCED: u32 = 1;
pub(super) const CU_DEV_SM_RESOURCE_SPLIT_IGNORE_SM_COSCHEDULING: c_uint = 0x1;
pub(super) const CU_DEV_SM_RESOURCE_GROUP_DEFAULT: u32 = 0;

pub(super) const CU_JIT_INFO_LOG_BUFFER: c_uint = 3;
pub(super) const CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES: c_uint = 4;
pub(super) const CU_JIT_ERROR_LOG_BUFFER: c_uint = 5;
pub(super) const CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES: c_uint = 6;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct CuDevSmResource {
    pub(super) sm_count: u32,
    pub(super) min_sm_partition_size: u32,
    pub(super) sm_coscheduled_alignment: u32,
    pub(super) flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct CuDevWorkqueueConfigResource {
    pub(super) device: CuDevice,
    pub(super) wq_concurrency_limit: u32,
    pub(super) sharing_scope: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct CuDevResource {
    pub(super) type_: u32,
    _internal_padding: [u8; 92],
    union_bytes: [u8; 40],
    next_resource: *mut CuDevResource,
}

impl Default for CuDevResource {
    fn default() -> Self {
        Self {
            type_: 0,
            _internal_padding: [0u8; 92],
            union_bytes: [0u8; 40],
            next_resource: std::ptr::null_mut(),
        }
    }
}

impl CuDevResource {
    pub(super) fn as_sm(&self) -> CuDevSmResource {
        let mut sm = CuDevSmResource::default();
        // SAFETY: `union_bytes` is 40 bytes >= size_of::<CuDevSmResource>() (16 bytes) and `CuDevSmResource` is POD.
        unsafe {
            std::ptr::copy_nonoverlapping(
                self.union_bytes.as_ptr(),
                (&mut sm as *mut CuDevSmResource).cast::<u8>(),
                std::mem::size_of::<CuDevSmResource>(),
            );
        }
        sm
    }

    pub(super) fn as_wq_config(&self) -> CuDevWorkqueueConfigResource {
        let mut wq = CuDevWorkqueueConfigResource::default();
        // SAFETY: `union_bytes` is 40 bytes >= size_of::<CuDevWorkqueueConfigResource>() (12 bytes) and POD.
        unsafe {
            std::ptr::copy_nonoverlapping(
                self.union_bytes.as_ptr(),
                (&mut wq as *mut CuDevWorkqueueConfigResource).cast::<u8>(),
                std::mem::size_of::<CuDevWorkqueueConfigResource>(),
            );
        }
        wq
    }

    pub(super) fn set_wq_config(&mut self, wq: CuDevWorkqueueConfigResource) {
        self.type_ = CU_DEV_RESOURCE_TYPE_WORKQUEUE_CONFIG;
        self.union_bytes = [0u8; 40];
        // SAFETY: `union_bytes` is 40 bytes >= size_of::<CuDevWorkqueueConfigResource>() (12 bytes).
        unsafe {
            std::ptr::copy_nonoverlapping(
                (&wq as *const CuDevWorkqueueConfigResource).cast::<u8>(),
                self.union_bytes.as_mut_ptr(),
                std::mem::size_of::<CuDevWorkqueueConfigResource>(),
            );
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct CuDevSmResourceGroupParams {
    pub(super) sm_count: u32,
    pub(super) coscheduled_sm_count: u32,
    pub(super) preferred_coscheduled_sm_count: u32,
    pub(super) flags: u32,
    pub(super) reserved: [u32; 12],
}

#[cfg(target_pointer_width = "64")]
const _: () = assert!(std::mem::size_of::<CuDevResource>() == 144);
const _: () = assert!(std::mem::size_of::<CuDevSmResourceGroupParams>() == 64);

// Driver function pointer types
pub(super) type FnCuInit = unsafe extern "C" fn(c_uint) -> CuResult;
pub(super) type FnCuDriverGetVersion = unsafe extern "C" fn(*mut c_int) -> CuResult;
pub(super) type FnCuDeviceGetCount = unsafe extern "C" fn(*mut c_int) -> CuResult;
pub(super) type FnCuDeviceGet = unsafe extern "C" fn(*mut CuDevice, c_int) -> CuResult;
pub(super) type FnCuDeviceGetName = unsafe extern "C" fn(*mut c_char, c_int, CuDevice) -> CuResult;
pub(super) type FnCuDeviceTotalMem = unsafe extern "C" fn(*mut usize, CuDevice) -> CuResult;
pub(super) type FnCuDeviceGetAttribute =
    unsafe extern "C" fn(*mut c_int, c_int, CuDevice) -> CuResult;
pub(super) type FnCuDeviceGetPCIBusId =
    unsafe extern "C" fn(*mut c_char, c_int, CuDevice) -> CuResult;
pub(super) type FnCuDeviceCanAccessPeer =
    unsafe extern "C" fn(*mut c_int, CuDevice, CuDevice) -> CuResult;
pub(super) type FnCuDevicePrimaryCtxRetain =
    unsafe extern "C" fn(*mut CuContext, CuDevice) -> CuResult;
pub(super) type FnCuDevicePrimaryCtxRelease = unsafe extern "C" fn(CuDevice) -> CuResult;
pub(super) type FnCuCtxSetCurrent = unsafe extern "C" fn(CuContext) -> CuResult;
pub(super) type FnCuCtxGetCurrent = unsafe extern "C" fn(*mut CuContext) -> CuResult;
pub(super) type FnCuCtxSynchronize = unsafe extern "C" fn() -> CuResult;
pub(super) type FnCuCtxSetLimit = unsafe extern "C" fn(c_int, usize) -> CuResult;
pub(super) type FnCuGetErrorName = unsafe extern "C" fn(CuResult, *mut *const c_char) -> CuResult;
pub(super) type FnCuGetErrorString = unsafe extern "C" fn(CuResult, *mut *const c_char) -> CuResult;
pub(super) type FnCuModuleLoadData =
    unsafe extern "C" fn(*mut CuModule, *const c_void) -> CuResult;
pub(super) type FnCuModuleLoadDataEx = unsafe extern "C" fn(
    *mut CuModule,
    *const c_void,
    c_uint,
    *mut c_uint,
    *mut *mut c_void,
) -> CuResult;
pub(super) type FnCuModuleUnload = unsafe extern "C" fn(CuModule) -> CuResult;
pub(super) type FnCuModuleGetFunction =
    unsafe extern "C" fn(*mut CuFunction, CuModule, *const c_char) -> CuResult;
pub(super) type FnCuLaunchKernel = unsafe extern "C" fn(
    CuFunction,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    CuStream,
    *mut *mut c_void,
    *mut *mut c_void,
) -> CuResult;
pub(super) type FnCuMemAlloc = unsafe extern "C" fn(*mut CuDevicePtr, usize) -> CuResult;
pub(super) type FnCuMemFree = unsafe extern "C" fn(CuDevicePtr) -> CuResult;
pub(super) type FnCuMemcpyHtoD =
    unsafe extern "C" fn(CuDevicePtr, *const c_void, usize) -> CuResult;
pub(super) type FnCuMemcpyDtoH =
    unsafe extern "C" fn(*mut c_void, CuDevicePtr, usize) -> CuResult;
pub(super) type FnCuMemsetD32 = unsafe extern "C" fn(CuDevicePtr, c_uint, usize) -> CuResult;
pub(super) type FnCuStreamCreate = unsafe extern "C" fn(*mut CuStream, c_uint) -> CuResult;
pub(super) type FnCuStreamCreateWithPriority =
    unsafe extern "C" fn(*mut CuStream, c_uint, c_int) -> CuResult;
pub(super) type FnCuCtxGetStreamPriorityRange =
    unsafe extern "C" fn(*mut c_int, *mut c_int) -> CuResult;
pub(super) type FnCuStreamDestroy = unsafe extern "C" fn(CuStream) -> CuResult;
pub(super) type FnCuStreamSynchronize = unsafe extern "C" fn(CuStream) -> CuResult;
pub(super) type FnCuStreamSetAttribute =
    unsafe extern "C" fn(CuStream, c_int, *const CuStreamAttrValue) -> CuResult;
pub(super) type FnCuStreamBeginCapture = unsafe extern "C" fn(CuStream, c_uint) -> CuResult;
pub(super) type FnCuStreamEndCapture = unsafe extern "C" fn(CuStream, *mut CuGraph) -> CuResult;
pub(super) type FnCuGraphInstantiateWithFlags =
    unsafe extern "C" fn(*mut CuGraphExec, CuGraph, u64) -> CuResult;
pub(super) type FnCuGraphLaunch = unsafe extern "C" fn(CuGraphExec, CuStream) -> CuResult;
pub(super) type FnCuGraphDestroy = unsafe extern "C" fn(CuGraph) -> CuResult;
pub(super) type FnCuGraphExecDestroy = unsafe extern "C" fn(CuGraphExec) -> CuResult;
pub(super) type FnCuEventCreate = unsafe extern "C" fn(*mut CuEvent, c_uint) -> CuResult;
pub(super) type FnCuEventDestroy = unsafe extern "C" fn(CuEvent) -> CuResult;
pub(super) type FnCuEventRecord = unsafe extern "C" fn(CuEvent, CuStream) -> CuResult;
pub(super) type FnCuEventQuery = unsafe extern "C" fn(CuEvent) -> CuResult;
pub(super) type FnCuEventSynchronize = unsafe extern "C" fn(CuEvent) -> CuResult;
pub(super) type FnCuEventElapsedTime =
    unsafe extern "C" fn(*mut f32, CuEvent, CuEvent) -> CuResult;

// Optional Green Context symbols (CUDA 12.4+ / 13.1+)
pub(super) type FnCuDeviceGetDevResource =
    unsafe extern "C" fn(CuDevice, *mut CuDevResource, u32) -> CuResult;
pub(super) type FnCuCtxGetDevResource =
    unsafe extern "C" fn(CuContext, *mut CuDevResource, u32) -> CuResult;
pub(super) type FnCuDevSmResourceSplitByCount = unsafe extern "C" fn(
    *mut CuDevResource,
    *mut c_uint,
    *const CuDevResource,
    *mut CuDevResource,
    c_uint,
    c_uint,
) -> CuResult;
pub(super) type FnCuDevSmResourceSplit = unsafe extern "C" fn(
    *mut CuDevResource,
    c_uint,
    *const CuDevResource,
    *mut CuDevResource,
    c_uint,
    *mut CuDevSmResourceGroupParams,
) -> CuResult;
pub(super) type FnCuDevResourceGenerateDesc =
    unsafe extern "C" fn(*mut CuDevResourceDesc, *mut CuDevResource, c_uint) -> CuResult;
pub(super) type FnCuGreenCtxCreate =
    unsafe extern "C" fn(*mut CuGreenCtx, CuDevResourceDesc, CuDevice, c_uint) -> CuResult;
pub(super) type FnCuGreenCtxDestroy = unsafe extern "C" fn(CuGreenCtx) -> CuResult;
pub(super) type FnCuGreenCtxStreamCreate =
    unsafe extern "C" fn(*mut CuStream, CuGreenCtx, c_uint, c_int) -> CuResult;
pub(super) type FnCuGreenCtxGetDevResource =
    unsafe extern "C" fn(CuGreenCtx, *mut CuDevResource, u32) -> CuResult;

pub(super) struct GreenCtxSymbols {
    pub(super) device_get_dev_resource: FnCuDeviceGetDevResource,
    pub(super) ctx_get_dev_resource: Option<FnCuCtxGetDevResource>,
    pub(super) sm_resource_split_by_count: FnCuDevSmResourceSplitByCount,
    pub(super) sm_resource_split: Option<FnCuDevSmResourceSplit>,
    pub(super) resource_generate_desc: FnCuDevResourceGenerateDesc,
    pub(super) green_ctx_create: FnCuGreenCtxCreate,
    pub(super) green_ctx_destroy: FnCuGreenCtxDestroy,
    pub(super) green_ctx_stream_create: FnCuGreenCtxStreamCreate,
    pub(super) green_ctx_get_dev_resource: Option<FnCuGreenCtxGetDevResource>,
}

pub(super) struct GraphSymbols {
    pub(super) stream_begin_capture: FnCuStreamBeginCapture,
    pub(super) stream_end_capture: FnCuStreamEndCapture,
    pub(super) graph_instantiate_with_flags: FnCuGraphInstantiateWithFlags,
    pub(super) graph_launch: FnCuGraphLaunch,
    pub(super) graph_destroy: FnCuGraphDestroy,
    pub(super) graph_exec_destroy: FnCuGraphExecDestroy,
}

pub(super) struct DriverSymbols {
    pub(super) driver_get_version: FnCuDriverGetVersion,
    pub(super) device_get_count: FnCuDeviceGetCount,
    pub(super) device_get: FnCuDeviceGet,
    pub(super) device_get_name: FnCuDeviceGetName,
    pub(super) device_total_mem: FnCuDeviceTotalMem,
    pub(super) device_get_attribute: FnCuDeviceGetAttribute,
    pub(super) device_get_pci_bus_id: FnCuDeviceGetPCIBusId,
    pub(super) device_can_access_peer: FnCuDeviceCanAccessPeer,
    pub(super) primary_ctx_retain: FnCuDevicePrimaryCtxRetain,
    pub(super) primary_ctx_release: FnCuDevicePrimaryCtxRelease,
    pub(super) ctx_set_current: FnCuCtxSetCurrent,
    pub(super) ctx_get_current: FnCuCtxGetCurrent,
    pub(super) ctx_synchronize: FnCuCtxSynchronize,
    pub(super) ctx_set_limit: FnCuCtxSetLimit,
    pub(super) get_error_name: Option<FnCuGetErrorName>,
    pub(super) get_error_string: Option<FnCuGetErrorString>,
    pub(super) module_load_data: FnCuModuleLoadData,
    pub(super) module_load_data_ex: FnCuModuleLoadDataEx,
    pub(super) module_unload: FnCuModuleUnload,
    pub(super) module_get_function: FnCuModuleGetFunction,
    pub(super) launch_kernel: FnCuLaunchKernel,
    pub(super) mem_alloc: FnCuMemAlloc,
    pub(super) mem_free: FnCuMemFree,
    pub(super) memcpy_htod: FnCuMemcpyHtoD,
    pub(super) memcpy_dtoh: FnCuMemcpyDtoH,
    pub(super) memset_d32: FnCuMemsetD32,
    pub(super) stream_create: FnCuStreamCreate,
    pub(super) stream_create_with_priority: FnCuStreamCreateWithPriority,
    pub(super) ctx_get_stream_priority_range: FnCuCtxGetStreamPriorityRange,
    pub(super) stream_destroy: FnCuStreamDestroy,
    pub(super) stream_synchronize: FnCuStreamSynchronize,
    pub(super) stream_set_attribute: Option<FnCuStreamSetAttribute>,
    pub(super) event_create: FnCuEventCreate,
    pub(super) event_destroy: FnCuEventDestroy,
    pub(super) event_record: FnCuEventRecord,
    pub(super) event_query: FnCuEventQuery,
    pub(super) event_synchronize: FnCuEventSynchronize,
    pub(super) event_elapsed_time: FnCuEventElapsedTime,
    pub(super) graph: Option<GraphSymbols>,
    pub(super) green_ctx: Option<GreenCtxSymbols>,
}

// SAFETY: CUDA Driver library handle and resolved immutable entry points are thread-safe.
unsafe impl Send for DriverSymbols {}
// SAFETY: DriverSymbols holds immutable C function pointers safe to share across threads.
unsafe impl Sync for DriverSymbols {}
