//! Zero-`nvcc` dynamic CUDA Driver (`nvcuda.dll` / `libcuda.so.1`) & cuBLAS loader.
//!
//! Loads precompiled GPU bytecode (`cuda/prebuilt/coreweir_kernels.fatbin` with
//! `coreweir_kernels.ptx` JIT fallback) via `cuModuleLoadData` / `cuModuleLoadDataEx`,
//! drives 2-way and N-way hardware Green Context SM partitions, launches `%smid`
//! probes and compute/memory kernels, and optionally discovers cuBLAS from system
//! or PyTorch libraries at runtime.

#![cfg(feature = "driver")]

use std::cell::Cell;
use std::collections::BTreeSet;
use std::ffi::{c_char, c_int, c_uint, c_void, CStr};
use std::marker::PhantomData;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use libloading::{Library, Symbol};

use crate::error::{CoreWeirError, Result};
use crate::silicon::{CudaDeviceMeta, CudaPod, DeviceSmInfo, MAX_GREEN_PARTITIONS};

const FATBIN_BYTES: &[u8] = include_bytes!("../cuda/prebuilt/coreweir_kernels.fatbin");
const PTX_BYTES: &[u8] = include_bytes!("../cuda/prebuilt/coreweir_kernels.ptx");

type NotSync = PhantomData<Cell<()>>;

// ---------------------------------------------------------------------------
// CUDA Driver ABI types & constants (verified against CUDA 13.1 cuda.h)
// ---------------------------------------------------------------------------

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

const CUDA_SUCCESS: CuResult = 0;
const CUDA_ERROR_INVALID_VALUE: CuResult = 1;
const CUDA_ERROR_NO_DEVICE: CuResult = 100;
const CUDA_ERROR_INVALID_CONTEXT: CuResult = 201;
const CUDA_ERROR_INVALID_HANDLE: CuResult = 400;
const CUDA_ERROR_NOT_READY: CuResult = 600;
const CUDA_ERROR_NOT_SUPPORTED: CuResult = 801;
const CUDA_ERROR_INVALID_RESOURCE_CONFIGURATION: CuResult = 915;

const CU_EVENT_DEFAULT: c_uint = 0x0;
const CU_EVENT_DISABLE_TIMING: c_uint = 0x2;
const CU_STREAM_NON_BLOCKING: c_uint = 0x1;
const CU_GREEN_CTX_DEFAULT_STREAM: c_uint = 0x1;
const CU_STREAM_CAPTURE_MODE_THREAD_LOCAL: c_uint = 1;

const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: c_int = 16;
const CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE: c_int = 38;
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;
const CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE: c_int = 108;
const CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE: c_int = 109;

const CU_LIMIT_PERSISTING_L2_CACHE_SIZE: c_int = 0x06;
const CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW: c_int = 1;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct CuAccessPolicyWindow {
    base_ptr: *mut c_void,
    num_bytes: usize,
    hit_ratio: f32,
    hit_prop: c_int,
    miss_prop: c_int,
}

#[repr(C)]
#[derive(Clone, Copy)]
union CuStreamAttrValue {
    pad: [u8; 64],
    access_policy_window: CuAccessPolicyWindow,
}

impl Default for CuStreamAttrValue {
    fn default() -> Self {
        Self { pad: [0u8; 64] }
    }
}

const _: () = assert!(std::mem::size_of::<CuStreamAttrValue>() == 64);

const CU_DEV_RESOURCE_TYPE_SM: u32 = 1;
const CU_DEV_RESOURCE_TYPE_WORKQUEUE_CONFIG: u32 = 1000;
const CU_WORKQUEUE_SCOPE_GREEN_CTX_BALANCED: u32 = 1;
const CU_DEV_SM_RESOURCE_SPLIT_IGNORE_SM_COSCHEDULING: c_uint = 0x1;
const CU_DEV_SM_RESOURCE_GROUP_DEFAULT: u32 = 0;

const CU_JIT_INFO_LOG_BUFFER: c_uint = 3;
const CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES: c_uint = 4;
const CU_JIT_ERROR_LOG_BUFFER: c_uint = 5;
const CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES: c_uint = 6;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct CuDevSmResource {
    sm_count: u32,
    min_sm_partition_size: u32,
    sm_coscheduled_alignment: u32,
    flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct CuDevWorkqueueConfigResource {
    device: CuDevice,
    wq_concurrency_limit: u32,
    sharing_scope: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CuDevResource {
    type_: u32,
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
    fn as_sm(&self) -> CuDevSmResource {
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

    fn as_wq_config(&self) -> CuDevWorkqueueConfigResource {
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

    fn set_wq_config(&mut self, wq: CuDevWorkqueueConfigResource) {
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
struct CuDevSmResourceGroupParams {
    sm_count: u32,
    coscheduled_sm_count: u32,
    preferred_coscheduled_sm_count: u32,
    flags: u32,
    reserved: [u32; 12],
}

#[cfg(target_pointer_width = "64")]
const _: () = assert!(std::mem::size_of::<CuDevResource>() == 144);
const _: () = assert!(std::mem::size_of::<CuDevSmResourceGroupParams>() == 64);

// Driver function pointer types
type FnCuInit = unsafe extern "C" fn(c_uint) -> CuResult;
type FnCuDriverGetVersion = unsafe extern "C" fn(*mut c_int) -> CuResult;
type FnCuDeviceGetCount = unsafe extern "C" fn(*mut c_int) -> CuResult;
type FnCuDeviceGet = unsafe extern "C" fn(*mut CuDevice, c_int) -> CuResult;
type FnCuDeviceGetName = unsafe extern "C" fn(*mut c_char, c_int, CuDevice) -> CuResult;
type FnCuDeviceTotalMem = unsafe extern "C" fn(*mut usize, CuDevice) -> CuResult;
type FnCuDeviceGetAttribute = unsafe extern "C" fn(*mut c_int, c_int, CuDevice) -> CuResult;
type FnCuDeviceGetPCIBusId = unsafe extern "C" fn(*mut c_char, c_int, CuDevice) -> CuResult;
type FnCuDeviceCanAccessPeer = unsafe extern "C" fn(*mut c_int, CuDevice, CuDevice) -> CuResult;
type FnCuDevicePrimaryCtxRetain = unsafe extern "C" fn(*mut CuContext, CuDevice) -> CuResult;
type FnCuDevicePrimaryCtxRelease = unsafe extern "C" fn(CuDevice) -> CuResult;
type FnCuCtxSetCurrent = unsafe extern "C" fn(CuContext) -> CuResult;
type FnCuCtxGetCurrent = unsafe extern "C" fn(*mut CuContext) -> CuResult;
type FnCuCtxSynchronize = unsafe extern "C" fn() -> CuResult;
type FnCuCtxSetLimit = unsafe extern "C" fn(c_int, usize) -> CuResult;
type FnCuGetErrorName = unsafe extern "C" fn(CuResult, *mut *const c_char) -> CuResult;
type FnCuGetErrorString = unsafe extern "C" fn(CuResult, *mut *const c_char) -> CuResult;
type FnCuModuleLoadData = unsafe extern "C" fn(*mut CuModule, *const c_void) -> CuResult;
type FnCuModuleLoadDataEx = unsafe extern "C" fn(
    *mut CuModule,
    *const c_void,
    c_uint,
    *mut c_uint,
    *mut *mut c_void,
) -> CuResult;
type FnCuModuleUnload = unsafe extern "C" fn(CuModule) -> CuResult;
type FnCuModuleGetFunction =
    unsafe extern "C" fn(*mut CuFunction, CuModule, *const c_char) -> CuResult;
type FnCuLaunchKernel = unsafe extern "C" fn(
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
type FnCuMemAlloc = unsafe extern "C" fn(*mut CuDevicePtr, usize) -> CuResult;
type FnCuMemFree = unsafe extern "C" fn(CuDevicePtr) -> CuResult;
type FnCuMemcpyHtoD = unsafe extern "C" fn(CuDevicePtr, *const c_void, usize) -> CuResult;
type FnCuMemcpyDtoH = unsafe extern "C" fn(*mut c_void, CuDevicePtr, usize) -> CuResult;
type FnCuMemsetD32 = unsafe extern "C" fn(CuDevicePtr, c_uint, usize) -> CuResult;
type FnCuStreamCreate = unsafe extern "C" fn(*mut CuStream, c_uint) -> CuResult;
type FnCuStreamCreateWithPriority =
    unsafe extern "C" fn(*mut CuStream, c_uint, c_int) -> CuResult;
type FnCuCtxGetStreamPriorityRange = unsafe extern "C" fn(*mut c_int, *mut c_int) -> CuResult;
type FnCuStreamDestroy = unsafe extern "C" fn(CuStream) -> CuResult;
type FnCuStreamSynchronize = unsafe extern "C" fn(CuStream) -> CuResult;
type FnCuStreamSetAttribute =
    unsafe extern "C" fn(CuStream, c_int, *const CuStreamAttrValue) -> CuResult;
type FnCuStreamBeginCapture = unsafe extern "C" fn(CuStream, c_uint) -> CuResult;
type FnCuStreamEndCapture = unsafe extern "C" fn(CuStream, *mut CuGraph) -> CuResult;
type FnCuGraphInstantiateWithFlags =
    unsafe extern "C" fn(*mut CuGraphExec, CuGraph, u64) -> CuResult;
type FnCuGraphLaunch = unsafe extern "C" fn(CuGraphExec, CuStream) -> CuResult;
type FnCuGraphDestroy = unsafe extern "C" fn(CuGraph) -> CuResult;
type FnCuGraphExecDestroy = unsafe extern "C" fn(CuGraphExec) -> CuResult;
type FnCuEventCreate = unsafe extern "C" fn(*mut CuEvent, c_uint) -> CuResult;
type FnCuEventDestroy = unsafe extern "C" fn(CuEvent) -> CuResult;
type FnCuEventRecord = unsafe extern "C" fn(CuEvent, CuStream) -> CuResult;
type FnCuEventQuery = unsafe extern "C" fn(CuEvent) -> CuResult;
type FnCuEventSynchronize = unsafe extern "C" fn(CuEvent) -> CuResult;
type FnCuEventElapsedTime = unsafe extern "C" fn(*mut f32, CuEvent, CuEvent) -> CuResult;

// Optional Green Context symbols (CUDA 12.4+ / 13.1+)
type FnCuDeviceGetDevResource =
    unsafe extern "C" fn(CuDevice, *mut CuDevResource, u32) -> CuResult;
type FnCuCtxGetDevResource =
    unsafe extern "C" fn(CuContext, *mut CuDevResource, u32) -> CuResult;
type FnCuDevSmResourceSplitByCount = unsafe extern "C" fn(
    *mut CuDevResource,
    *mut c_uint,
    *const CuDevResource,
    *mut CuDevResource,
    c_uint,
    c_uint,
) -> CuResult;
type FnCuDevSmResourceSplit = unsafe extern "C" fn(
    *mut CuDevResource,
    c_uint,
    *const CuDevResource,
    *mut CuDevResource,
    c_uint,
    *mut CuDevSmResourceGroupParams,
) -> CuResult;
type FnCuDevResourceGenerateDesc =
    unsafe extern "C" fn(*mut CuDevResourceDesc, *mut CuDevResource, c_uint) -> CuResult;
type FnCuGreenCtxCreate =
    unsafe extern "C" fn(*mut CuGreenCtx, CuDevResourceDesc, CuDevice, c_uint) -> CuResult;
type FnCuGreenCtxDestroy = unsafe extern "C" fn(CuGreenCtx) -> CuResult;
type FnCuGreenCtxStreamCreate =
    unsafe extern "C" fn(*mut CuStream, CuGreenCtx, c_uint, c_int) -> CuResult;
type FnCuGreenCtxGetDevResource =
    unsafe extern "C" fn(CuGreenCtx, *mut CuDevResource, u32) -> CuResult;

struct GreenCtxSymbols {
    device_get_dev_resource: FnCuDeviceGetDevResource,
    ctx_get_dev_resource: Option<FnCuCtxGetDevResource>,
    sm_resource_split_by_count: FnCuDevSmResourceSplitByCount,
    sm_resource_split: Option<FnCuDevSmResourceSplit>,
    resource_generate_desc: FnCuDevResourceGenerateDesc,
    green_ctx_create: FnCuGreenCtxCreate,
    green_ctx_destroy: FnCuGreenCtxDestroy,
    green_ctx_stream_create: FnCuGreenCtxStreamCreate,
    green_ctx_get_dev_resource: Option<FnCuGreenCtxGetDevResource>,
}

struct GraphSymbols {
    stream_begin_capture: FnCuStreamBeginCapture,
    stream_end_capture: FnCuStreamEndCapture,
    graph_instantiate_with_flags: FnCuGraphInstantiateWithFlags,
    graph_launch: FnCuGraphLaunch,
    graph_destroy: FnCuGraphDestroy,
    graph_exec_destroy: FnCuGraphExecDestroy,
}

struct DriverSymbols {
    driver_get_version: FnCuDriverGetVersion,
    device_get_count: FnCuDeviceGetCount,
    device_get: FnCuDeviceGet,
    device_get_name: FnCuDeviceGetName,
    device_total_mem: FnCuDeviceTotalMem,
    device_get_attribute: FnCuDeviceGetAttribute,
    device_get_pci_bus_id: FnCuDeviceGetPCIBusId,
    device_can_access_peer: FnCuDeviceCanAccessPeer,
    primary_ctx_retain: FnCuDevicePrimaryCtxRetain,
    primary_ctx_release: FnCuDevicePrimaryCtxRelease,
    ctx_set_current: FnCuCtxSetCurrent,
    ctx_get_current: FnCuCtxGetCurrent,
    ctx_synchronize: FnCuCtxSynchronize,
    ctx_set_limit: FnCuCtxSetLimit,
    get_error_name: Option<FnCuGetErrorName>,
    get_error_string: Option<FnCuGetErrorString>,
    module_load_data: FnCuModuleLoadData,
    module_load_data_ex: FnCuModuleLoadDataEx,
    module_unload: FnCuModuleUnload,
    module_get_function: FnCuModuleGetFunction,
    launch_kernel: FnCuLaunchKernel,
    mem_alloc: FnCuMemAlloc,
    mem_free: FnCuMemFree,
    memcpy_htod: FnCuMemcpyHtoD,
    memcpy_dtoh: FnCuMemcpyDtoH,
    memset_d32: FnCuMemsetD32,
    stream_create: FnCuStreamCreate,
    stream_create_with_priority: FnCuStreamCreateWithPriority,
    ctx_get_stream_priority_range: FnCuCtxGetStreamPriorityRange,
    stream_destroy: FnCuStreamDestroy,
    stream_synchronize: FnCuStreamSynchronize,
    stream_set_attribute: Option<FnCuStreamSetAttribute>,
    event_create: FnCuEventCreate,
    event_destroy: FnCuEventDestroy,
    event_record: FnCuEventRecord,
    event_query: FnCuEventQuery,
    event_synchronize: FnCuEventSynchronize,
    event_elapsed_time: FnCuEventElapsedTime,
    graph: Option<GraphSymbols>,
    green_ctx: Option<GreenCtxSymbols>,
}

// SAFETY: CUDA Driver library handle and resolved immutable entry points are thread-safe.
unsafe impl Send for DriverSymbols {}
// SAFETY: DriverSymbols holds immutable C function pointers safe to share across threads.
unsafe impl Sync for DriverSymbols {}

#[cfg(target_os = "windows")]
fn load_cuda_driver_library() -> Result<Library> {
    const CANDIDATES: &[&str] = &[r"C:\Windows\System32\nvcuda.dll", "nvcuda.dll"];
    load_library_candidates(CANDIDATES, "nvcuda.dll")
}

#[cfg(target_os = "linux")]
fn load_cuda_driver_library() -> Result<Library> {
    const CANDIDATES: &[&str] = &[
        "libcuda.so.1",
        "libcuda.so",
        "/usr/lib/x86_64-linux-gnu/libcuda.so.1",
        "/usr/lib64/libcuda.so.1",
        "/usr/lib/aarch64-linux-gnu/libcuda.so.1",
    ];
    load_library_candidates(CANDIDATES, "libcuda.so.1")
}

#[cfg(not(any(target_os = "windows", target_os = "linux")))]
fn load_cuda_driver_library() -> Result<Library> {
    Err(CoreWeirError::Cuda {
        code: -5,
        message: "CUDA Driver API (nvcuda / libcuda.so.1) is not supported on this OS".to_string(),
    })
}

#[cfg(any(target_os = "windows", target_os = "linux"))]
fn load_library_candidates(candidates: &[&str], label: &str) -> Result<Library> {
    let mut last_err = String::new();
    for path in candidates {
        // SAFETY: Loading NVIDIA's user-mode CUDA driver library from known standard paths.
        match unsafe { Library::new(*path) } {
            Ok(lib) => return Ok(lib),
            Err(err) => last_err = err.to_string(),
        }
    }
    Err(CoreWeirError::Cuda {
        code: -5,
        message: format!("{label} not found or failed to load: {last_err}"),
    })
}

unsafe fn load_sym<T: Copy>(lib: &Library, name: &[u8]) -> Result<T> {
    let sym: Symbol<'_, T> = lib.get(name).map_err(|e| CoreWeirError::Cuda {
        code: -5,
        message: format!(
            "Missing CUDA driver symbol {}: {e}",
            String::from_utf8_lossy(name).trim_end_matches('\0')
        ),
    })?;
    Ok(*sym)
}

unsafe fn load_opt_sym<T: Copy>(lib: &Library, name: &[u8]) -> Option<T> {
    lib.get::<T>(name).ok().map(|s| *s)
}

/// Dynamically loaded CUDA Driver API (`nvcuda.dll` / `libcuda.so.1`) without `nvcc`.
pub struct CudaDriver {
    _lib: Library,
    syms: DriverSymbols,
    driver_version: i32,
}

impl CudaDriver {
    /// Loads `nvcuda.dll` / `libcuda.so.1`, calls `cuInit(0)`, and resolves all entry points.
    pub fn load() -> Result<Arc<Self>> {
        let lib = load_cuda_driver_library()?;

        // SAFETY: Resolving standard CUDA Driver C ABI entry points from `lib`.
        let (cu_init, syms) = unsafe {
            let cu_init: FnCuInit = load_sym(&lib, b"cuInit\0")?;
            let green_ctx = (|| -> Option<GreenCtxSymbols> {
                Some(GreenCtxSymbols {
                    device_get_dev_resource: load_opt_sym(&lib, b"cuDeviceGetDevResource\0")?,
                    ctx_get_dev_resource: load_opt_sym(&lib, b"cuCtxGetDevResource\0"),
                    sm_resource_split_by_count: load_opt_sym(
                        &lib,
                        b"cuDevSmResourceSplitByCount\0",
                    )?,
                    sm_resource_split: load_opt_sym(&lib, b"cuDevSmResourceSplit\0"),
                    resource_generate_desc: load_opt_sym(&lib, b"cuDevResourceGenerateDesc\0")?,
                    green_ctx_create: load_opt_sym(&lib, b"cuGreenCtxCreate\0")?,
                    green_ctx_destroy: load_opt_sym(&lib, b"cuGreenCtxDestroy\0")?,
                    green_ctx_stream_create: load_opt_sym(&lib, b"cuGreenCtxStreamCreate\0")?,
                    green_ctx_get_dev_resource: load_opt_sym(&lib, b"cuGreenCtxGetDevResource\0"),
                })
            })();
            let graph = (|| -> Option<GraphSymbols> {
                Some(GraphSymbols {
                    stream_begin_capture: load_opt_sym(&lib, b"cuStreamBeginCapture_v2\0")?,
                    stream_end_capture: load_opt_sym(&lib, b"cuStreamEndCapture\0")?,
                    graph_instantiate_with_flags: load_opt_sym(
                        &lib,
                        b"cuGraphInstantiateWithFlags\0",
                    )?,
                    graph_launch: load_opt_sym(&lib, b"cuGraphLaunch\0")?,
                    graph_destroy: load_opt_sym(&lib, b"cuGraphDestroy\0")?,
                    graph_exec_destroy: load_opt_sym(&lib, b"cuGraphExecDestroy\0")?,
                })
            })();
            let syms = DriverSymbols {
                driver_get_version: load_sym(&lib, b"cuDriverGetVersion\0")?,
                device_get_count: load_sym(&lib, b"cuDeviceGetCount\0")?,
                device_get: load_sym(&lib, b"cuDeviceGet\0")?,
                device_get_name: load_sym(&lib, b"cuDeviceGetName\0")?,
                device_total_mem: load_sym(&lib, b"cuDeviceTotalMem_v2\0")?,
                device_get_attribute: load_sym(&lib, b"cuDeviceGetAttribute\0")?,
                device_get_pci_bus_id: load_sym(&lib, b"cuDeviceGetPCIBusId\0")?,
                device_can_access_peer: load_sym(&lib, b"cuDeviceCanAccessPeer\0")?,
                primary_ctx_retain: load_sym(&lib, b"cuDevicePrimaryCtxRetain\0")?,
                primary_ctx_release: load_sym(&lib, b"cuDevicePrimaryCtxRelease_v2\0")?,
                ctx_set_current: load_sym(&lib, b"cuCtxSetCurrent\0")?,
                ctx_get_current: load_sym(&lib, b"cuCtxGetCurrent\0")?,
                ctx_synchronize: load_sym(&lib, b"cuCtxSynchronize\0")?,
                ctx_set_limit: load_sym(&lib, b"cuCtxSetLimit\0")?,
                get_error_name: load_opt_sym(&lib, b"cuGetErrorName\0"),
                get_error_string: load_opt_sym(&lib, b"cuGetErrorString\0"),
                module_load_data: load_sym(&lib, b"cuModuleLoadData\0")?,
                module_load_data_ex: load_sym(&lib, b"cuModuleLoadDataEx\0")?,
                module_unload: load_sym(&lib, b"cuModuleUnload\0")?,
                module_get_function: load_sym(&lib, b"cuModuleGetFunction\0")?,
                launch_kernel: load_sym(&lib, b"cuLaunchKernel\0")?,
                mem_alloc: load_sym(&lib, b"cuMemAlloc_v2\0")?,
                mem_free: load_sym(&lib, b"cuMemFree_v2\0")?,
                memcpy_htod: load_sym(&lib, b"cuMemcpyHtoD_v2\0")?,
                memcpy_dtoh: load_sym(&lib, b"cuMemcpyDtoH_v2\0")?,
                memset_d32: load_sym(&lib, b"cuMemsetD32_v2\0")?,
                stream_create: load_sym(&lib, b"cuStreamCreate\0")?,
                stream_create_with_priority: load_sym(&lib, b"cuStreamCreateWithPriority\0")?,
                ctx_get_stream_priority_range: load_sym(&lib, b"cuCtxGetStreamPriorityRange\0")?,
                stream_destroy: load_sym(&lib, b"cuStreamDestroy_v2\0")?,
                stream_synchronize: load_sym(&lib, b"cuStreamSynchronize\0")?,
                stream_set_attribute: load_opt_sym(&lib, b"cuStreamSetAttribute\0"),
                event_create: load_sym(&lib, b"cuEventCreate\0")?,
                event_destroy: load_sym(&lib, b"cuEventDestroy_v2\0")?,
                event_record: load_sym(&lib, b"cuEventRecord\0")?,
                event_query: load_sym(&lib, b"cuEventQuery\0")?,
                event_synchronize: load_sym(&lib, b"cuEventSynchronize\0")?,
                event_elapsed_time: load_sym(&lib, b"cuEventElapsedTime_v2\0")?,
                graph,
                green_ctx,
            };
            (cu_init, syms)
        };

        // SAFETY: `cuInit(0)` initializes the CUDA driver API once per process.
        let r_init = unsafe { cu_init(0) };
        if r_init != CUDA_SUCCESS && r_init != CUDA_ERROR_NO_DEVICE {
            return Err(format_cu_err(&syms, r_init, "cuInit"));
        }

        let mut driver_version: c_int = 0;
        // SAFETY: `driver_version` is a valid stack integer.
        let r_ver = unsafe { (syms.driver_get_version)(&mut driver_version) };
        if r_ver != CUDA_SUCCESS {
            driver_version = 0;
        }

        Ok(Arc::new(Self {
            _lib: lib,
            syms,
            driver_version,
        }))
    }

    /// Raw CUDA driver version integer (e.g. `13010` for CUDA 13.1).
    pub fn driver_version_raw(&self) -> i32 {
        self.driver_version
    }

    /// Formatted CUDA driver version string (e.g. `"13.1"`).
    pub fn driver_version_string(&self) -> String {
        if self.driver_version <= 0 {
            return "unknown".to_string();
        }
        let major = self.driver_version / 1000;
        let minor = (self.driver_version % 1000) / 10;
        format!("{major}.{minor}")
    }

    /// Number of visible CUDA devices (`Ok(0)` when no GPU is attached).
    pub fn device_count(&self) -> Result<i32> {
        let mut count: c_int = 0;
        // SAFETY: `count` is a valid stack integer.
        let rc = unsafe { (self.syms.device_get_count)(&mut count) };
        if rc == CUDA_ERROR_NO_DEVICE {
            return Ok(0);
        }
        self.check(rc, "cuDeviceGetCount")?;
        Ok(count.max(0))
    }

    /// Retains the primary context on `device_index`, loads precompiled kernels, and queries metadata.
    pub fn open_context(self: &Arc<Self>, device_index: i32) -> Result<DriverContext> {
        DriverContext::new(Arc::clone(self), device_index)
    }

    /// Queries whether `dev_a` can directly access peer memory on `dev_b` via NVLink/PCIe P2P.
    pub fn can_access_peer(&self, dev_a: i32, dev_b: i32) -> Result<bool> {
        if dev_a < 0 || dev_b < 0 {
            return Err(CoreWeirError::Cuda {
                code: -1,
                message: format!("can_access_peer requires device indices >= 0 (got {dev_a}, {dev_b})"),
            });
        }
        let mut cu_a: CuDevice = 0;
        let mut cu_b: CuDevice = 0;
        // SAFETY: `cu_a` and `cu_b` are valid stack integers.
        self.check(
            unsafe { (self.syms.device_get)(&mut cu_a, dev_a) },
            "cuDeviceGet(a)",
        )?;
        // SAFETY: `cu_b` is a valid stack integer.
        self.check(
            unsafe { (self.syms.device_get)(&mut cu_b, dev_b) },
            "cuDeviceGet(b)",
        )?;
        if dev_a == dev_b {
            return Ok(false);
        }
        let mut can_access: c_int = 0;
        // SAFETY: `can_access` is a valid stack integer and `cu_a`/`cu_b` are valid `CUdevice`s.
        self.check(
            unsafe { (self.syms.device_can_access_peer)(&mut can_access, cu_a, cu_b) },
            "cuDeviceCanAccessPeer",
        )?;
        Ok(can_access != 0)
    }

    fn check(&self, rc: CuResult, op: &str) -> Result<()> {
        if rc == CUDA_SUCCESS {
            return Ok(());
        }
        Err(format_cu_err(&self.syms, rc, op))
    }
}

fn format_cu_err(syms: &DriverSymbols, rc: CuResult, op: &str) -> CoreWeirError {
    let name = syms
        .get_error_name
        .and_then(|f| {
            let mut ptr: *const c_char = std::ptr::null();
            // SAFETY: `ptr` is valid; `cuGetErrorName` writes a static C string pointer.
            if unsafe { f(rc, &mut ptr) } == CUDA_SUCCESS && !ptr.is_null() {
                // SAFETY: Driver returns static NUL-terminated error name.
                Some(unsafe { CStr::from_ptr(ptr) }.to_string_lossy().into_owned())
            } else {
                None
            }
        })
        .unwrap_or_else(|| "CUDA_ERROR_UNKNOWN".to_string());

    let desc = syms
        .get_error_string
        .and_then(|f| {
            let mut ptr: *const c_char = std::ptr::null();
            // SAFETY: `ptr` is valid; `cuGetErrorString` writes a static C string pointer.
            if unsafe { f(rc, &mut ptr) } == CUDA_SUCCESS && !ptr.is_null() {
                // SAFETY: Driver returns static NUL-terminated error string.
                Some(unsafe { CStr::from_ptr(ptr) }.to_string_lossy().into_owned())
            } else {
                None
            }
        })
        .unwrap_or_else(|| "unknown CUDA driver error".to_string());

    CoreWeirError::Cuda {
        code: 10_000 + rc,
        message: format!("{op} failed: CUDA Driver ({rc}): {name} - {desc}"),
    }
}

// ---------------------------------------------------------------------------
// Precompiled Kernel Module & Context (`Send + !Sync`)
// ---------------------------------------------------------------------------

struct KernelFunctions {
    fill_i32: CuFunction,
    fill_f32: CuFunction,
    fill_f16: CuFunction,
    probe_smids: CuFunction,
    fma_compute: CuFunction,
    stream_triad_vec4: CuFunction,
    stream_triad_throttled_vec4: CuFunction,
    set_i32_flag: CuFunction,
    urgent_reduce: CuFunction,
}

struct DriverContextInner {
    driver: Arc<CudaDriver>,
    device_index: i32,
    cu_device: CuDevice,
    ctx: CuContext,
    module: CuModule,
}

// SAFETY: `DriverContextInner` owns immutable CUDA driver/context/module handles shared via `Arc`.
// Public wrapper handles keep `!Sync` (`Send + !Sync`), and `Drop` unloads/releases once when the
// final `Arc` reference (from context or any child resource) drops.
unsafe impl Send for DriverContextInner {}
unsafe impl Sync for DriverContextInner {}

impl Drop for DriverContextInner {
    fn drop(&mut self) {
        if !self.module.is_null() {
            // SAFETY: Bind context if possible and unload module once before releasing primary ctx.
            unsafe {
                let _ = (self.driver.syms.ctx_set_current)(self.ctx);
                let _ = (self.driver.syms.module_unload)(self.module);
            }
            self.module = std::ptr::null_mut();
        }
        if !self.ctx.is_null() {
            // SAFETY: Release retained primary context once after all child handles have dropped.
            unsafe {
                let _ = (self.driver.syms.primary_ctx_release)(self.cu_device);
            }
            self.ctx = std::ptr::null_mut();
        }
    }
}

/// Retained CUDA primary context + loaded `coreweir_kernels` module (`Send + !Sync`).
pub struct DriverContext {
    inner: Arc<DriverContextInner>,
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
    fn new(driver: Arc<CudaDriver>, device_index: i32) -> Result<Self> {
        if device_index < 0 {
            return Err(CoreWeirError::Cuda {
                code: -1,
                message: format!("device_index must be >= 0, got {device_index}"),
            });
        }
        let mut cu_device: CuDevice = 0;
        // SAFETY: `cu_device` is a valid stack integer.
        driver.check(
            unsafe { (driver.syms.device_get)(&mut cu_device, device_index) },
            "cuDeviceGet",
        )?;

        let mut ctx: CuContext = std::ptr::null_mut();
        // SAFETY: `ctx` receives the retained primary context handle.
        driver.check(
            unsafe { (driver.syms.primary_ctx_retain)(&mut ctx, cu_device) },
            "cuDevicePrimaryCtxRetain",
        )?;

        if let Err(err) = driver.check(
            // SAFETY: Binds retained primary context to current thread.
            unsafe { (driver.syms.ctx_set_current)(ctx) },
            "cuCtxSetCurrent",
        ) {
            // SAFETY: Release primary context if binding fails.
            unsafe {
                let _ = (driver.syms.primary_ctx_release)(cu_device);
            }
            return Err(err);
        }

        let module = match load_embedded_module(&driver) {
            Ok(m) => m,
            Err(err) => {
                // SAFETY: Release primary context if module loading fails.
                unsafe {
                    let _ = (driver.syms.primary_ctx_release)(cu_device);
                }
                return Err(err);
            }
        };

        let kernels = match resolve_kernels(&driver, module) {
            Ok(k) => k,
            Err(err) => {
                // SAFETY: Unload module and release context on resolution failure.
                unsafe {
                    let _ = (driver.syms.module_unload)(module);
                    let _ = (driver.syms.primary_ctx_release)(cu_device);
                }
                return Err(err);
            }
        };

        let (sm_info, meta) = match query_meta_on_ctx(&driver, device_index, cu_device, ctx) {
            Ok(pair) => pair,
            Err(err) => {
                // SAFETY: Clean up module and retained primary context on query failure.
                unsafe {
                    let _ = (driver.syms.module_unload)(module);
                    let _ = (driver.syms.primary_ctx_release)(cu_device);
                }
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
        // SAFETY: `stream` borrows a live `CUstream`.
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
        Ok(DriverStream {
            inner: Arc::clone(&self.inner),
            handle,
            _not_sync: PhantomData,
        })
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
        Ok(DriverStream {
            inner: Arc::clone(&self.inner),
            handle,
            _not_sync: PhantomData,
        })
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
        Ok(DriverEvent {
            inner: Arc::clone(&self.inner),
            handle,
            _not_sync: PhantomData,
        })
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
        Ok(DriverBuffer {
            inner: Arc::clone(&self.inner),
            ptr,
            bytes,
            _not_sync: PhantomData,
        })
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

        let mut gctx_u: CuGreenCtx = std::ptr::null_mut();
        let mut gctx_b: CuGreenCtx = std::ptr::null_mut();
        let mut created = false;

        if enable_balanced_wq {
            if let Some(wq_template) =
                query_wq_template(&self.inner.driver, gc, self.inner.cu_device, self.inner.ctx)
            {
                let mut u_pair = [urgent_res, wq_template];
                let mut b_pair = [bg_res, wq_template];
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
                        created = true;
                    } else {
                        if !gctx_b.is_null() {
                            let _ = (gc.green_ctx_destroy)(gctx_b);
                            gctx_b = std::ptr::null_mut();
                        }
                        if !gctx_u.is_null() {
                            let _ = (gc.green_ctx_destroy)(gctx_u);
                            gctx_u = std::ptr::null_mut();
                        }
                    }
                }
            }
        }

        if !created {
            let mut desc_u: CuDevResourceDesc = std::ptr::null_mut();
            let mut desc_b: CuDevResourceDesc = std::ptr::null_mut();
            // SAFETY: Single SM resource descriptors.
            self.inner.driver.check(
                unsafe { (gc.resource_generate_desc)(&mut desc_u, &mut urgent_res, 1) },
                "cuDevResourceGenerateDesc(urgent)",
            )?;
            // SAFETY: Single SM resource descriptors.
            self.inner.driver.check(
                unsafe { (gc.resource_generate_desc)(&mut desc_b, &mut bg_res, 1) },
                "cuDevResourceGenerateDesc(bg)",
            )?;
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
        }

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

        Ok(DriverGreenSplit {
            inner: Arc::clone(&self.inner),
            urgent_sms: u_sm.sm_count as i32,
            background_sms: b_sm.sm_count as i32,
            gctx_urgent: gctx_u,
            stream_urgent: stream_u,
            gctx_bg: gctx_b,
            stream_bg: stream_b,
            closed: false,
            _not_sync: PhantomData,
        })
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
                message: format!("create_green_nway_split requires 2..={MAX_GREEN_PARTITIONS} partitions, got {k}"),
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
        // CUDA 12.4..13.0 iterative split keeps intermediate remainder Green Contexts alive
        // across `cuDevResourceGenerateDesc`, `cuGreenCtxCreate`, and `cuGreenCtxStreamCreate`.
        let mut temp_rem_gctxs: Vec<CuGreenCtx> = Vec::new();
        let cleanup_rems = |rems: &mut Vec<CuGreenCtx>| {
            for g in rems.drain(..).rev() {
                if !g.is_null() {
                    // SAFETY: Destroys temporary intermediate Green Contexts after child creation/error.
                    unsafe {
                        let _ = (gc.green_ctx_destroy)(g);
                    }
                }
            }
        };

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
                    &full_sm,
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
        } else {
            // CUDA 12.4..13.0 iterative split fallback
            temp_rem_gctxs.reserve(k);
            let mut remaining = full_sm;
            let split_flags = if ignore_coscheduling {
                CU_DEV_SM_RESOURCE_SPLIT_IGNORE_SM_COSCHEDULING
            } else {
                0
            };

            for (i, &req_raw) in min_sms_per_partition.iter().take(k - 1).enumerate() {
                let req_i = req_raw as c_uint;
                let rem_sm = remaining.as_sm();
                if remaining.type_ != CU_DEV_RESOURCE_TYPE_SM || rem_sm.sm_count <= req_i {
                    cleanup_rems(&mut temp_rem_gctxs);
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
                    cleanup_rems(&mut temp_rem_gctxs);
                    return Err(format_cu_err(
                        &self.inner.driver.syms,
                        rc,
                        "cuDevSmResourceSplitByCount(nway)",
                    ));
                }
                if i + 1 < k - 1 {
                    let get_gctx_res = match gc.green_ctx_get_dev_resource {
                        Some(f) => f,
                        None => {
                            cleanup_rems(&mut temp_rem_gctxs);
                            return Err(CoreWeirError::Cuda {
                                code: -5,
                                message: "cuGreenCtxGetDevResource missing for CUDA 12.x N-way split".to_string(),
                            });
                        }
                    };
                    let mut rem_desc: CuDevResourceDesc = std::ptr::null_mut();
                    let mut tmp_gctx: CuGreenCtx = std::ptr::null_mut();
                    // SAFETY: Materialize intermediate remainder Green Context.
                    let rc_desc = unsafe { (gc.resource_generate_desc)(&mut rem_desc, &mut next_rem, 1) };
                    if rc_desc != CUDA_SUCCESS {
                        cleanup_rems(&mut temp_rem_gctxs);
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
                        cleanup_rems(&mut temp_rem_gctxs);
                        return Err(format_cu_err(
                            &self.inner.driver.syms,
                            rc_gc,
                            "cuGreenCtxCreate(rem)",
                        ));
                    }
                    temp_rem_gctxs.push(tmp_gctx);
                    remaining = CuDevResource::default();
                    // SAFETY: Query splittable SM resource from intermediate Green Context.
                    let rc_get = unsafe { get_gctx_res(tmp_gctx, &mut remaining, CU_DEV_RESOURCE_TYPE_SM) };
                    if rc_get != CUDA_SUCCESS {
                        cleanup_rems(&mut temp_rem_gctxs);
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
            part_res[k - 1] = remaining;
        }

        let mut gctxs: Vec<CuGreenCtx> = vec![std::ptr::null_mut(); k];
        let mut streams: Vec<CuStream> = vec![std::ptr::null_mut(); k];
        let mut sm_counts: Vec<i32> = Vec::with_capacity(k);
        for item in part_res.iter().take(k) {
            sm_counts.push(item.as_sm().sm_count as i32);
        }

        let cleanup_gctxs_streams =
            |driver: &CudaDriver, gctxs: &mut [CuGreenCtx], streams: &mut [CuStream]| {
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
            };
        let cleanup_partial = |driver: &CudaDriver,
                               gctxs: &mut [CuGreenCtx],
                               streams: &mut [CuStream],
                               rems: &mut Vec<CuGreenCtx>| {
            cleanup_gctxs_streams(driver, gctxs, streams);
            cleanup_rems(rems);
        };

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
                    let rc_d = unsafe { (gc.resource_generate_desc)(&mut desc, pair.as_mut_ptr(), 2) };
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
                    cleanup_gctxs_streams(&self.inner.driver, &mut gctxs, &mut streams);
                }
            }
        }

        if !created_bwq {
            for i in 0..k {
                let mut desc: CuDevResourceDesc = std::ptr::null_mut();
                // SAFETY: Generate SM-only descriptor.
                if let Err(err) = self.inner.driver.check(
                    unsafe { (gc.resource_generate_desc)(&mut desc, &mut part_res[i], 1) },
                    "cuDevResourceGenerateDesc(nway)",
                ) {
                    cleanup_partial(
                        &self.inner.driver,
                        &mut gctxs,
                        &mut streams,
                        &mut temp_rem_gctxs,
                    );
                    return Err(err);
                }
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
                    cleanup_partial(
                        &self.inner.driver,
                        &mut gctxs,
                        &mut streams,
                        &mut temp_rem_gctxs,
                    );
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
                cleanup_partial(
                    &self.inner.driver,
                    &mut gctxs,
                    &mut streams,
                    &mut temp_rem_gctxs,
                );
                return Err(err);
            }
        }

        cleanup_rems(&mut temp_rem_gctxs);

        Ok(DriverGreenNwaySplit {
            inner: Arc::clone(&self.inner),
            sm_counts,
            gctxs,
            streams,
            closed: false,
            _not_sync: PhantomData,
        })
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
                message: "launch_stream_triad_throttled requires 16B-aligned vectors and 4B-aligned flag"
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
        self.make_current()?;
        // SAFETY: Context is active on this thread and `CU_LIMIT_PERSISTING_L2_CACHE_SIZE` takes `size_t`.
        self.inner.driver.check(
            unsafe {
                (self.inner.driver.syms.ctx_set_limit)(
                    CU_LIMIT_PERSISTING_L2_CACHE_SIZE,
                    bytes as usize,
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
        let attr_val = CuStreamAttrValue {
            access_policy_window: CuAccessPolicyWindow {
                base_ptr: base_ptr as usize as *mut c_void,
                num_bytes: num_bytes as usize,
                hit_ratio,
                hit_prop,
                miss_prop,
            },
        };
        // SAFETY: `stream` is live and `attr_val` is a 64-byte `CUstreamAttrValue` union.
        self.inner.driver.check(
            unsafe { set_attr(stream.raw(), CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW, &attr_val) },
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
            unsafe { (g.stream_begin_capture)(capture_stream.raw(), CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) },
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

        Ok(DriverGraphExec {
            inner: Arc::clone(&self.inner),
            handle: graph_exec,
            closed: false,
            _not_sync: PhantomData,
        })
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

fn load_embedded_module(driver: &CudaDriver) -> Result<CuModule> {
    let mut module: CuModule = std::ptr::null_mut();
    // SAFETY: `FATBIN_BYTES` is static embedded CUDA fatbin bytecode.
    let rc_fat = unsafe {
        (driver.syms.module_load_data)(&mut module, FATBIN_BYTES.as_ptr().cast())
    };
    if rc_fat == CUDA_SUCCESS && !module.is_null() {
        return Ok(module);
    }

    // Fallback to PTX JIT compilation via `cuModuleLoadDataEx` (NUL-terminated).
    let mut ptx_nul = Vec::with_capacity(PTX_BYTES.len() + 1);
    ptx_nul.extend_from_slice(PTX_BYTES);
    ptx_nul.push(0);

    let mut info_log = vec![0u8; 4096];
    let mut err_log = vec![0u8; 4096];
    let mut options = [
        CU_JIT_INFO_LOG_BUFFER,
        CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES,
        CU_JIT_ERROR_LOG_BUFFER,
        CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES,
    ];
    let mut option_vals: [*mut c_void; 4] = [
        info_log.as_mut_ptr().cast(),
        info_log.len() as *mut c_void,
        err_log.as_mut_ptr().cast(),
        err_log.len() as *mut c_void,
    ];

    // SAFETY: `ptx_nul` is NUL-terminated; `options` and `option_vals` have length 4.
    let rc_ptx = unsafe {
        (driver.syms.module_load_data_ex)(
            &mut module,
            ptx_nul.as_ptr().cast(),
            options.len() as c_uint,
            options.as_mut_ptr(),
            option_vals.as_mut_ptr(),
        )
    };
    if rc_ptx == CUDA_SUCCESS && !module.is_null() {
        return Ok(module);
    }

    if let Some(last) = err_log.last_mut() {
        *last = 0;
    }
    let jit_err = CStr::from_bytes_until_nul(&err_log)
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    let base_err = format_cu_err(&driver.syms, rc_ptx, "cuModuleLoadDataEx(PTX)");
    if jit_err.is_empty() {
        Err(base_err)
    } else {
        Err(CoreWeirError::Cuda {
            code: 10_000 + rc_ptx,
            message: format!("{base_err} | JIT log: {jit_err}"),
        })
    }
}

fn resolve_kernels(driver: &CudaDriver, module: CuModule) -> Result<KernelFunctions> {
    let get_fn = |name: &'static [u8]| -> Result<CuFunction> {
        let mut f: CuFunction = std::ptr::null_mut();
        // SAFETY: `name` is a static NUL-terminated `extern "C"` kernel symbol.
        driver.check(
            unsafe { (driver.syms.module_get_function)(&mut f, module, name.as_ptr().cast()) },
            "cuModuleGetFunction",
        )?;
        Ok(f)
    };
    Ok(KernelFunctions {
        fill_i32: get_fn(b"kernel_fill_i32\0")?,
        fill_f32: get_fn(b"kernel_fill_f32\0")?,
        fill_f16: get_fn(b"kernel_fill_f16\0")?,
        probe_smids: get_fn(b"kernel_probe_smids\0")?,
        fma_compute: get_fn(b"kernel_fma_compute\0")?,
        stream_triad_vec4: get_fn(b"kernel_stream_triad_vec4\0")?,
        stream_triad_throttled_vec4: get_fn(b"kernel_stream_triad_throttled_vec4\0")?,
        set_i32_flag: get_fn(b"kernel_set_i32_flag\0")?,
        urgent_reduce: get_fn(b"kernel_urgent_reduce\0")?,
    })
}

fn query_wq_template(
    driver: &CudaDriver,
    gc: &GreenCtxSymbols,
    cu_device: CuDevice,
    ctx: CuContext,
) -> Option<CuDevResource> {
    // Balanced workqueue support requires CUDA 13.1+ (`cuDevSmResourceSplit`).
    gc.sm_resource_split?;
    if driver.driver_version < 13_010 {
        return None;
    }

    let mut wq = CuDevResource::default();
    let mut rc = CUDA_ERROR_INVALID_CONTEXT;
    if let Some(ctx_get) = gc.ctx_get_dev_resource {
        if !ctx.is_null() {
            // SAFETY: Query workqueue config template from active primary context.
            rc = unsafe { ctx_get(ctx, &mut wq, CU_DEV_RESOURCE_TYPE_WORKQUEUE_CONFIG) };
        }
    }
    if rc != CUDA_SUCCESS {
        wq = CuDevResource::default();
        // SAFETY: Fallback to device-level workqueue config template query.
        rc = unsafe {
            (gc.device_get_dev_resource)(cu_device, &mut wq, CU_DEV_RESOURCE_TYPE_WORKQUEUE_CONFIG)
        };
    }
    if rc != CUDA_SUCCESS || wq.type_ != CU_DEV_RESOURCE_TYPE_WORKQUEUE_CONFIG {
        return None;
    }
    let cfg = wq.as_wq_config();
    if cfg.wq_concurrency_limit < 1 {
        return None;
    }
    let clamped_limit = cfg.wq_concurrency_limit.clamp(1, 4);
    wq.set_wq_config(CuDevWorkqueueConfigResource {
        device: cu_device,
        wq_concurrency_limit: clamped_limit,
        sharing_scope: CU_WORKQUEUE_SCOPE_GREEN_CTX_BALANCED,
    });
    Some(wq)
}

fn query_meta_on_ctx(
    driver: &CudaDriver,
    device_index: i32,
    cu_device: CuDevice,
    ctx: CuContext,
) -> Result<(DeviceSmInfo, CudaDeviceMeta)> {
    let mut name_buf = [0u8; 256];
    // SAFETY: `name_buf` is a writable stack buffer.
    driver.check(
        unsafe {
            (driver.syms.device_get_name)(
                name_buf.as_mut_ptr().cast(),
                name_buf.len() as c_int,
                cu_device,
            )
        },
        "cuDeviceGetName",
    )?;
    name_buf[name_buf.len() - 1] = 0;
    // SAFETY: `name_buf` is NUL-terminated.
    let device_name = unsafe { CStr::from_ptr(name_buf.as_ptr().cast()) }
        .to_string_lossy()
        .into_owned();

    let mut total_mem_bytes: usize = 0;
    // SAFETY: `total_mem_bytes` is a valid stack `usize`.
    driver.check(
        unsafe { (driver.syms.device_total_mem)(&mut total_mem_bytes, cu_device) },
        "cuDeviceTotalMem_v2",
    )?;

    let get_attr = |attr: c_int| -> Result<i32> {
        let mut val: c_int = 0;
        // SAFETY: `val` is a valid stack integer.
        driver.check(
            unsafe { (driver.syms.device_get_attribute)(&mut val, attr, cu_device) },
            "cuDeviceGetAttribute",
        )?;
        Ok(val)
    };

    let attr_sms = get_attr(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?;
    let l2_bytes = get_attr(CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE)?;
    let cc_major = get_attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)?;
    let cc_minor = get_attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)?;

    let mut prio_least: c_int = 0;
    let mut prio_greatest: c_int = 0;
    // SAFETY: `prio_least` and `prio_greatest` are valid stack integers.
    driver.check(
        unsafe { (driver.syms.ctx_get_stream_priority_range)(&mut prio_least, &mut prio_greatest) },
        "cuCtxGetStreamPriorityRange",
    )?;

    let mut pci_buf = [0u8; 64];
    // SAFETY: `pci_buf` is a writable stack buffer.
    let rc_pci = unsafe {
        (driver.syms.device_get_pci_bus_id)(
            pci_buf.as_mut_ptr().cast(),
            pci_buf.len() as c_int,
            cu_device,
        )
    };
    let pci_bus_id = if rc_pci == CUDA_SUCCESS {
        pci_buf[pci_buf.len() - 1] = 0;
        // SAFETY: `pci_buf` is NUL-terminated.
        unsafe { CStr::from_ptr(pci_buf.as_ptr().cast()) }
            .to_string_lossy()
            .into_owned()
    } else {
        String::new()
    };

    let mut total_sms = attr_sms;
    let mut min_partition = 0i32;
    let mut cosched_align = 0i32;
    let mut supports_green_ctx = false;
    let mut supports_balanced_wq = false;

    if let Some(gc) = &driver.syms.green_ctx {
        let mut full_sm = CuDevResource::default();
        // SAFETY: Queries SM resource geometry on `cu_device`.
        let r_sm = unsafe {
            (gc.device_get_dev_resource)(cu_device, &mut full_sm, CU_DEV_RESOURCE_TYPE_SM)
        };
        if r_sm == CUDA_SUCCESS && full_sm.type_ == CU_DEV_RESOURCE_TYPE_SM {
            let sm = full_sm.as_sm();
            if sm.sm_count > 0 {
                total_sms = sm.sm_count as i32;
                min_partition = sm.min_sm_partition_size as i32;
                cosched_align = sm.sm_coscheduled_alignment as i32;
            }
            if sm.min_sm_partition_size > 0 && sm.sm_count > sm.min_sm_partition_size {
                let mut u_res = CuDevResource::default();
                let mut b_res = CuDevResource::default();
                let mut nb_groups: c_uint = 1;
                let min_req = sm.min_sm_partition_size.max(sm.sm_coscheduled_alignment);
                let mut r_sp = if min_req > 0 && min_req < sm.sm_count {
                    // SAFETY: Probe 2-way split with co-scheduling alignment.
                    unsafe {
                        (gc.sm_resource_split_by_count)(
                            &mut u_res,
                            &mut nb_groups,
                            &full_sm,
                            &mut b_res,
                            0,
                            min_req,
                        )
                    }
                } else {
                    CUDA_ERROR_INVALID_VALUE
                };
                if r_sp != CUDA_SUCCESS {
                    nb_groups = 1;
                    // SAFETY: Fallback probe ignoring SM co-scheduling.
                    r_sp = unsafe {
                        (gc.sm_resource_split_by_count)(
                            &mut u_res,
                            &mut nb_groups,
                            &full_sm,
                            &mut b_res,
                            CU_DEV_SM_RESOURCE_SPLIT_IGNORE_SM_COSCHEDULING,
                            sm.min_sm_partition_size,
                        )
                    };
                }
                if r_sp == CUDA_SUCCESS
                    && nb_groups >= 1
                    && u_res.type_ == CU_DEV_RESOURCE_TYPE_SM
                    && u_res.as_sm().sm_count > 0
                    && b_res.type_ == CU_DEV_RESOURCE_TYPE_SM
                    && b_res.as_sm().sm_count > 0
                {
                    let mut desc_sm: CuDevResourceDesc = std::ptr::null_mut();
                    let mut probe_gctx: CuGreenCtx = std::ptr::null_mut();
                    // SAFETY: Empirically verify `cuGreenCtxCreate` succeeds on this GPU/driver.
                    unsafe {
                        if (gc.resource_generate_desc)(&mut desc_sm, &mut u_res, 1) == CUDA_SUCCESS
                            && (gc.green_ctx_create)(
                                &mut probe_gctx,
                                desc_sm,
                                cu_device,
                                CU_GREEN_CTX_DEFAULT_STREAM,
                            ) == CUDA_SUCCESS
                        {
                            supports_green_ctx = true;
                            let _ = (gc.green_ctx_destroy)(probe_gctx);
                        }
                    }

                    if supports_green_ctx {
                        if let Some(wq_res) = query_wq_template(driver, gc, cu_device, ctx) {
                            let mut pair_res = [u_res, wq_res];
                            let mut desc_wq: CuDevResourceDesc = std::ptr::null_mut();
                            let mut probe_wq: CuGreenCtx = std::ptr::null_mut();
                            // SAFETY: Empirically probe balanced workqueue Green Context creation.
                            unsafe {
                                if (gc.resource_generate_desc)(
                                    &mut desc_wq,
                                    pair_res.as_mut_ptr(),
                                    2,
                                ) == CUDA_SUCCESS
                                    && (gc.green_ctx_create)(
                                        &mut probe_wq,
                                        desc_wq,
                                        cu_device,
                                        CU_GREEN_CTX_DEFAULT_STREAM,
                                    ) == CUDA_SUCCESS
                                {
                                    supports_balanced_wq = true;
                                    let _ = (gc.green_ctx_destroy)(probe_wq);
                                }
                            }
                        }
                    }
                }
            }
        } else if r_sm != CUDA_ERROR_NOT_SUPPORTED && r_sm != CUDA_ERROR_INVALID_VALUE {
            driver.check(r_sm, "cuDeviceGetDevResource")?;
        }
    }

    let sm_info = DeviceSmInfo {
        device_index,
        device_name,
        compute_capability: format!("{cc_major}.{cc_minor}"),
        total_sms,
        min_partition_size: min_partition,
        coscheduled_alignment: cosched_align,
        l2_cache_mb: f64::from(l2_bytes) / (1024.0 * 1024.0),
        total_memory_mb: (total_mem_bytes as f64) / (1024.0 * 1024.0),
    };

    let meta = CudaDeviceMeta {
        device_index,
        sm_info: sm_info.clone(),
        pci_bus_id,
        supports_green_ctx,
        supports_balanced_wq,
        stream_priority_least: prio_least,
        stream_priority_greatest: prio_greatest,
    };

    Ok((sm_info, meta))
}

// ---------------------------------------------------------------------------
// Send + !Sync RAII Stream / Event / Buffer / GreenSplit Wrappers
// ---------------------------------------------------------------------------

/// Lifetime-bound borrow of a live driver `CUstream`.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct DriverStreamRef<'a> {
    handle: CuStream,
    _lt: PhantomData<&'a ()>,
}

impl<'a> DriverStreamRef<'a> {
    /// Raw opaque `CUstream` pointer.
    pub fn raw(self) -> CuStream {
        self.handle
    }

    /// Raw opaque `CUstream` pointer cast as `u64`.
    pub fn raw_u64(self) -> u64 {
        self.handle as u64
    }

    /// Wraps a raw `CUstream` handle encoded as `u64` without lifetime tracking.
    ///
    /// # Safety
    /// `handle` must be a valid, live `CUstream` on the owning device that remains
    /// undestroyed for `'a` and is not concurrently mutated or destroyed on another thread.
    pub unsafe fn from_raw_u64_unchecked(handle: u64) -> Self {
        Self {
            handle: handle as usize as CuStream,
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
    /// Lifetime-bound borrow for kernel launches and event recording.
    pub fn stream_ref(&self) -> DriverStreamRef<'_> {
        DriverStreamRef {
            handle: self.handle,
            _lt: PhantomData,
        }
    }

    /// Raw opaque `CUstream` handle encoded as `u64`.
    pub fn raw(&self) -> u64 {
        self.handle as u64
    }

    /// Synchronizes all work on this stream.
    pub fn synchronize(&self) -> Result<()> {
        if self.handle.is_null() {
            return Ok(());
        }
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
        // SAFETY: Synchronizes before destroying stream once.
        let r_sync = unsafe { (self.inner.driver.syms.stream_synchronize)(h) };
        let r_dest = unsafe { (self.inner.driver.syms.stream_destroy)(h) };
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
    /// Raw opaque `CUevent` handle encoded as `u64`.
    pub fn raw(&self) -> u64 {
        self.handle as u64
    }

    /// Records this event onto `stream`.
    pub fn record(&self, stream: DriverStreamRef<'_>) -> Result<()> {
        // SAFETY: `self.handle` and `stream.raw()` are live CUDA handles.
        self.inner.driver.check(
            unsafe { (self.inner.driver.syms.event_record)(self.handle, stream.raw()) },
            "cuEventRecord",
        )
    }

    /// Non-blocking completion check (`Ok(true)` when completed).
    pub fn query(&self) -> Result<bool> {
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
        // SAFETY: `self.handle` is a live CUDA event.
        self.inner.driver.check(
            unsafe { (self.inner.driver.syms.event_synchronize)(self.handle) },
            "cuEventSynchronize",
        )
    }

    /// Computes elapsed GPU milliseconds between `self` (start) and `end`.
    pub fn elapsed_ms(&self, end: &DriverEvent) -> Result<f32> {
        let mut ms = 0.0f32;
        // SAFETY: Both events are live timing-enabled CUDA events.
        self.inner.driver.check(
            unsafe { (self.inner.driver.syms.event_elapsed_time)(&mut ms, self.handle, end.handle) },
            "cuEventElapsedTime_v2",
        )?;
        Ok(ms)
    }
}

impl Drop for DriverEvent {
    fn drop(&mut self) {
        let h = std::mem::replace(&mut self.handle, std::ptr::null_mut());
        if !h.is_null() {
            // SAFETY: Destroys event once on drop.
            unsafe {
                let _ = (self.inner.driver.syms.event_destroy)(h);
            }
        }
    }
}

/// RAII CUDA driver device buffer (`Send + !Sync`).
pub struct DriverBuffer {
    inner: Arc<DriverContextInner>,
    ptr: CuDevicePtr,
    bytes: usize,
    _not_sync: NotSync,
}

// SAFETY: Device memory handle owned exclusively; `!Sync` forbids unsynchronized `&self` aliasing.
unsafe impl Send for DriverBuffer {}

impl DriverBuffer {
    /// Raw device pointer (`CUdeviceptr`).
    pub fn ptr(&self) -> CuDevicePtr {
        self.ptr
    }

    /// Allocation size in bytes.
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// CUDA device ordinal on which this buffer was allocated.
    pub fn device_index(&self) -> i32 {
        self.inner.device_index
    }

    /// Sets `count` 32-bit words to `val` and synchronizes the default stream.
    pub fn memset_i32(&mut self, val: i32, count: i32) -> Result<()> {
        if count < 0 || (count as usize) * 4 > self.bytes {
            return Err(CoreWeirError::Cuda {
                code: -1,
                message: format!("memset_i32 count={count} out of range for {} bytes", self.bytes),
            });
        }
        if count == 0 {
            return Ok(());
        }
        // SAFETY: Ensure owning context is active before memset.
        self.inner.driver.check(
            unsafe { (self.inner.driver.syms.ctx_set_current)(self.inner.ctx) },
            "cuCtxSetCurrent",
        )?;
        // SAFETY: `self.ptr` owns at least `count * 4` bytes on device.
        self.inner.driver.check(
            unsafe { (self.inner.driver.syms.memset_d32)(self.ptr, val as c_uint, count as usize) },
            "cuMemsetD32_v2",
        )?;
        // Synchronize legacy default stream so non-blocking stream probes never race with memset.
        // SAFETY: Null stream synchronizes default-stream memset.
        self.inner.driver.check(
            unsafe { (self.inner.driver.syms.stream_synchronize)(std::ptr::null_mut()) },
            "cuStreamSynchronize(null)",
        )
    }

    /// Copies a host slice (`CudaPod`) to device memory.
    pub fn copy_from_slice_h2d<T: CudaPod>(&mut self, src: &[T]) -> Result<()> {
        let copy_bytes = std::mem::size_of_val(src);
        if copy_bytes > self.bytes {
            return Err(CoreWeirError::Cuda {
                code: -4,
                message: format!("H2D copy {copy_bytes} > buffer {}", self.bytes),
            });
        }
        if copy_bytes == 0 {
            return Ok(());
        }
        // SAFETY: Bind owning context before transfer.
        self.inner.driver.check(
            unsafe { (self.inner.driver.syms.ctx_set_current)(self.inner.ctx) },
            "cuCtxSetCurrent",
        )?;
        // SAFETY: Valid host slice and device allocation.
        self.inner.driver.check(
            unsafe {
                (self.inner.driver.syms.memcpy_htod)(self.ptr, src.as_ptr().cast(), copy_bytes)
            },
            "cuMemcpyHtoD_v2",
        )
    }

    /// Copies device memory into a host slice (`CudaPod`).
    pub fn copy_to_slice_d2h<T: CudaPod>(&self, dst: &mut [T]) -> Result<()> {
        let copy_bytes = std::mem::size_of_val(dst);
        if copy_bytes > self.bytes {
            return Err(CoreWeirError::Cuda {
                code: -4,
                message: format!("D2H copy {copy_bytes} > buffer {}", self.bytes),
            });
        }
        if copy_bytes == 0 {
            return Ok(());
        }
        // SAFETY: Bind owning context before transfer.
        self.inner.driver.check(
            unsafe { (self.inner.driver.syms.ctx_set_current)(self.inner.ctx) },
            "cuCtxSetCurrent",
        )?;
        // SAFETY: Valid host slice and device allocation.
        self.inner.driver.check(
            unsafe {
                (self.inner.driver.syms.memcpy_dtoh)(dst.as_mut_ptr().cast(), self.ptr, copy_bytes)
            },
            "cuMemcpyDtoH_v2",
        )
    }
}

impl Drop for DriverBuffer {
    fn drop(&mut self) {
        let ptr = std::mem::replace(&mut self.ptr, 0);
        if ptr != 0 {
            // SAFETY: Bind context and free device pointer once on drop.
            unsafe {
                let _ = (self.inner.driver.syms.ctx_set_current)(self.inner.ctx);
                let _ = (self.inner.driver.syms.mem_free)(ptr);
            }
        }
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
        self.stream_urgent as u64
    }

    /// Raw background `CUstream` handle encoded as `u64` (`0` after `close()`).
    pub fn background_stream_u64(&self) -> u64 {
        self.stream_bg as u64
    }

    /// Lifetime-bound urgent Green Context stream reference.
    pub fn urgent_stream_ref(&self) -> Result<DriverStreamRef<'_>> {
        if self.closed || self.stream_urgent.is_null() {
            return Err(CoreWeirError::Cuda {
                code: -1,
                message: "DriverGreenSplit is closed; urgent stream unavailable".to_string(),
            });
        }
        Ok(DriverStreamRef {
            handle: self.stream_urgent,
            _lt: PhantomData,
        })
    }

    /// Lifetime-bound background Green Context stream reference.
    pub fn background_stream_ref(&self) -> Result<DriverStreamRef<'_>> {
        if self.closed || self.stream_bg.is_null() {
            return Err(CoreWeirError::Cuda {
                code: -1,
                message: "DriverGreenSplit is closed; background stream unavailable".to_string(),
            });
        }
        Ok(DriverStreamRef {
            handle: self.stream_bg,
            _lt: PhantomData,
        })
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

        // SAFETY: Synchronize before destroying streams & Green Contexts.
        unsafe {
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
    streams: Vec<CuStream>,
    closed: bool,
    _not_sync: NotSync,
}

// SAFETY: `CUgreenCtx` and `CUstream` handles can be moved across threads; `!Sync` forbids data races.
unsafe impl Send for DriverGreenNwaySplit {}

impl DriverGreenNwaySplit {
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

    /// Raw `CUstream` handle encoded as `u64` for partition `index`, if open and in bounds.
    pub fn stream_u64(&self, index: usize) -> Option<u64> {
        if self.closed {
            return None;
        }
        self.streams.get(index).map(|&s| s as u64)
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
            .filter(|h| !h.is_null())
            .ok_or_else(|| CoreWeirError::Cuda {
                code: -1,
                message: format!("Partition index {index} out of bounds (0..{})", self.streams.len()),
            })?;
        Ok(DriverStreamRef {
            handle,
            _lt: PhantomData,
        })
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

        // SAFETY: Synchronize all partition streams before destroying streams & Green Contexts.
        unsafe {
            for &s in &streams {
                if !s.is_null() {
                    record(
                        (self.inner.driver.syms.stream_synchronize)(s),
                        "cuStreamSynchronize(nway)",
                    );
                }
            }
            for s in &mut streams {
                if !s.is_null() {
                    record(
                        (self.inner.driver.syms.stream_destroy)(*s),
                        "cuStreamDestroy_v2(nway)",
                    );
                    *s = std::ptr::null_mut();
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
    closed: bool,
    _not_sync: NotSync,
}

// SAFETY: `CUgraphExec` can be moved across threads; `!Sync` prevents concurrent `&self` sharing.
unsafe impl Send for DriverGraphExec {}

impl DriverGraphExec {
    /// Raw opaque `CUgraphExec` handle encoded as `u64` (`0` after `close()`).
    pub fn raw(&self) -> u64 {
        self.handle as u64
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
        // SAFETY: `self.handle` is a live `CUgraphExec` and `stream` borrows a live `CUstream`.
        self.inner.driver.check(
            unsafe { (g.graph_launch)(self.handle, stream.raw()) },
            "cuGraphLaunch",
        )
    }

    /// Destroys the underlying `CUgraphExec` handle and zeroes it.
    pub fn close(&mut self) -> Result<()> {
        if self.closed {
            return Ok(());
        }
        self.closed = true;
        let handle = std::mem::replace(&mut self.handle, std::ptr::null_mut());
        if handle.is_null() {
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
        // SAFETY: Bind owning context and destroy `CUgraphExec` once.
        unsafe {
            let _ = (self.inner.driver.syms.ctx_set_current)(self.inner.ctx);
        }
        self.inner.driver.check(
            unsafe { (g.graph_exec_destroy)(handle) },
            "cuGraphExecDestroy",
        )
    }
}

impl Drop for DriverGraphExec {
    fn drop(&mut self) {
        if !self.closed {
            let _ = self.close();
        }
    }
}

// ---------------------------------------------------------------------------
// Dynamic cuBLAS Loader (Optional — never blocks CudaDriver init)
// ---------------------------------------------------------------------------

type CublasHandle = *mut c_void;
type CublasStatus = c_int;

const CUBLAS_STATUS_SUCCESS: CublasStatus = 0;
const CUBLAS_OP_N: c_int = 0;
const CUDA_R_16F: c_int = 2;
const CUBLAS_COMPUTE_32F: c_int = 68;
const CUBLAS_GEMM_DEFAULT_TENSOR_OP: c_int = 99;

type FnCublasCreate = unsafe extern "C" fn(*mut CublasHandle) -> CublasStatus;
type FnCublasDestroy = unsafe extern "C" fn(CublasHandle) -> CublasStatus;
type FnCublasSetStream = unsafe extern "C" fn(CublasHandle, CuStream) -> CublasStatus;
type FnCublasSetWorkspace = unsafe extern "C" fn(CublasHandle, *mut c_void, usize) -> CublasStatus;
type FnCublasGetStatusString = unsafe extern "C" fn(CublasStatus) -> *const c_char;
type FnCublasGemmEx = unsafe extern "C" fn(
    CublasHandle,
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
    *const c_void,
    *const c_void,
    c_int,
    c_int,
    *const c_void,
    c_int,
    c_int,
    *const c_void,
    *mut c_void,
    c_int,
    c_int,
    c_int,
    c_int,
) -> CublasStatus;

struct CublasSymbols {
    create: FnCublasCreate,
    destroy: FnCublasDestroy,
    set_stream: FnCublasSetStream,
    set_workspace: FnCublasSetWorkspace,
    gemm_ex: FnCublasGemmEx,
    get_status_string: Option<FnCublasGetStatusString>,
}

/// Optional dynamically loaded cuBLAS shared library (`cublas64_{13,12}.dll` / `libcublas.so.{13,12}`).
pub struct DynamicCublas {
    _lt_lib: Option<Library>,
    _lib: Library,
    syms: CublasSymbols,
    source_path: String,
}

// SAFETY: Shared library handle and immutable resolved cuBLAS C ABI function pointers.
unsafe impl Send for DynamicCublas {}
// SAFETY: Shared library handle and immutable resolved cuBLAS C ABI function pointers.
unsafe impl Sync for DynamicCublas {}

impl DynamicCublas {
    /// Discovers and loads a cuBLAS library from `COREWEIR_CUBLAS_PATH`, system paths,
    /// `%CUDA_PATH%`, or PyTorch's `torch/lib` without modifying `PATH`.
    pub fn discover() -> Result<Arc<Self>> {
        let mut errors = Vec::new();
        for cand in discover_cublas_candidates() {
            match try_load_cublas_candidate(&cand) {
                Ok(cublas) => return Ok(Arc::new(cublas)),
                Err(msg) => errors.push(format!("{cand}: {msg}")),
            }
        }
        Err(CoreWeirError::Cuda {
            code: -5,
            message: format!(
                "Dynamic cuBLAS unavailable (tried {} candidates; last: {})",
                errors.len(),
                errors.last().map(String::as_str).unwrap_or("none")
            ),
        })
    }

    /// Discovered library path or soname used to load cuBLAS.
    pub fn source_path(&self) -> &str {
        &self.source_path
    }

    /// Creates a dedicated cuBLAS handle + pre-allocated device workspace.
    ///
    /// Calls `ctx.make_current()` before `cublasCreate_v2` per `R4-CUDA-02` / M2 spec.
    pub fn create_gemm(
        self: &Arc<Self>,
        ctx: &DriverContext,
        workspace_bytes: usize,
    ) -> Result<DriverCublasGemm> {
        ctx.make_current()?;
        let mut handle: CublasHandle = std::ptr::null_mut();
        // SAFETY: `ctx` is current on this thread and `handle` is a valid stack pointer.
        let st = unsafe { (self.syms.create)(&mut handle) };
        if st != CUBLAS_STATUS_SUCCESS || handle.is_null() {
            return Err(format_cublas_err(&self.syms, st, "cublasCreate_v2"));
        }

        let workspace = if workspace_bytes > 0 {
            match ctx.alloc_bytes(workspace_bytes) {
                Ok(ws) => {
                    // SAFETY: `ws.ptr()` is a valid device allocation of `workspace_bytes`.
                    let st_ws = unsafe {
                        (self.syms.set_workspace)(
                            handle,
                            ws.ptr() as usize as *mut c_void,
                            workspace_bytes,
                        )
                    };
                    if st_ws != CUBLAS_STATUS_SUCCESS {
                        unsafe {
                            let _ = (self.syms.destroy)(handle);
                        }
                        return Err(format_cublas_err(&self.syms, st_ws, "cublasSetWorkspace_v2"));
                    }
                    Some(ws)
                }
                Err(err) => {
                    unsafe {
                        let _ = (self.syms.destroy)(handle);
                    }
                    return Err(err);
                }
            }
        } else {
            None
        };

        Ok(DriverCublasGemm {
            cublas: Arc::clone(self),
            inner: Arc::clone(&ctx.inner),
            handle,
            workspace,
            _not_sync: PhantomData,
        })
    }
}

/// Dedicated per-stream dynamic cuBLAS FP16 GEMM context (`Send + !Sync`).
pub struct DriverCublasGemm {
    cublas: Arc<DynamicCublas>,
    inner: Arc<DriverContextInner>,
    handle: CublasHandle,
    workspace: Option<DriverBuffer>,
    _not_sync: NotSync,
}

// SAFETY: `cublasHandle_t` owned exclusively by one thread at a time (`!Sync`).
unsafe impl Send for DriverCublasGemm {}

impl DriverCublasGemm {
    /// Executes row-major FP16 GEMM `C[m,n] = A[m,k] * B[k,n]` with FP32 Tensor Core accumulation.
    ///
    /// Re-binds the pre-allocated workspace after every `cublasSetStream_v2` call.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_f16(
        &mut self,
        stream: DriverStreamRef<'_>,
        m: i32,
        n: i32,
        k: i32,
        a: &DriverBuffer,
        b: &DriverBuffer,
        c: &mut DriverBuffer,
    ) -> Result<()> {
        if m <= 0 || n <= 0 || k <= 0 {
            return Err(CoreWeirError::Cuda {
                code: -1,
                message: format!("gemm_f16 dimensions must be > 0 (m={m}, n={n}, k={k})"),
            });
        }
        let need_a = (m as usize) * (k as usize) * 2;
        let need_b = (k as usize) * (n as usize) * 2;
        let need_c = (m as usize) * (n as usize) * 2;
        if a.bytes() < need_a || b.bytes() < need_b || c.bytes() < need_c {
            return Err(CoreWeirError::Cuda {
                code: -4,
                message: format!(
                    "gemm_f16 buffer too small (need {need_a},{need_b},{need_c}; got {},{},{})",
                    a.bytes(),
                    b.bytes(),
                    c.bytes()
                ),
            });
        }
        if ((a.ptr() | b.ptr() | c.ptr()) & 0x1) != 0 {
            return Err(CoreWeirError::Cuda {
                code: -2,
                message: "gemm_f16 requires 2-byte aligned pointers".to_string(),
            });
        }

        // SAFETY: Ensure owning primary context is active before cuBLAS calls.
        self.inner.driver.check(
            unsafe { (self.inner.driver.syms.ctx_set_current)(self.inner.ctx) },
            "cuCtxSetCurrent(cublas)",
        )?;

        // SAFETY: Exclusive `&mut self` protects handle mutation across stream switches.
        let st_stream = unsafe { (self.cublas.syms.set_stream)(self.handle, stream.raw()) };
        if st_stream != CUBLAS_STATUS_SUCCESS {
            return Err(format_cublas_err(
                &self.cublas.syms,
                st_stream,
                "cublasSetStream_v2",
            ));
        }

        // Re-bind workspace after every `cublasSetStream_v2` call (`R4-CUDA-02` invariant).
        if let Some(ws) = &self.workspace {
            // SAFETY: `ws` holds a live device allocation of `ws.bytes()`.
            let st_ws = unsafe {
                (self.cublas.syms.set_workspace)(
                    self.handle,
                    ws.ptr() as usize as *mut c_void,
                    ws.bytes(),
                )
            };
            if st_ws != CUBLAS_STATUS_SUCCESS {
                return Err(format_cublas_err(
                    &self.cublas.syms,
                    st_ws,
                    "cublasSetWorkspace_v2",
                ));
            }
        }

        let alpha = 1.0f32;
        let beta = 0.0f32;
        // SAFETY: Validated matrix dimensions and device pointers; row-major via swapped A/B in column-major cuBLAS.
        let st_gemm = unsafe {
            (self.cublas.syms.gemm_ex)(
                self.handle,
                CUBLAS_OP_N,
                CUBLAS_OP_N,
                n,
                m,
                k,
                (&alpha as *const f32).cast(),
                b.ptr() as usize as *const c_void,
                CUDA_R_16F,
                n,
                a.ptr() as usize as *const c_void,
                CUDA_R_16F,
                k,
                (&beta as *const f32).cast(),
                c.ptr() as usize as *mut c_void,
                CUDA_R_16F,
                n,
                CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP,
            )
        };
        if st_gemm != CUBLAS_STATUS_SUCCESS {
            return Err(format_cublas_err(&self.cublas.syms, st_gemm, "cublasGemmEx"));
        }
        Ok(())
    }
}

impl Drop for DriverCublasGemm {
    fn drop(&mut self) {
        let h = std::mem::replace(&mut self.handle, std::ptr::null_mut());
        if !h.is_null() {
            // SAFETY: Bind context and destroy cuBLAS handle before workspace buffer drops.
            unsafe {
                let _ = (self.inner.driver.syms.ctx_set_current)(self.inner.ctx);
                let _ = (self.cublas.syms.destroy)(h);
            }
        }
        self.workspace = None;
    }
}

fn format_cublas_err(syms: &CublasSymbols, st: CublasStatus, op: &str) -> CoreWeirError {
    let desc = syms
        .get_status_string
        .and_then(|f| {
            // SAFETY: `cublasGetStatusString` returns a static NUL-terminated string.
            let p = unsafe { f(st) };
            if p.is_null() {
                None
            } else {
                // SAFETY: Pointer is non-null static C string.
                Some(unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned())
            }
        })
        .unwrap_or_else(|| "unknown cuBLAS error".to_string());
    CoreWeirError::Cuda {
        code: 30_000 + st,
        message: format!("{op} failed: cuBLAS ({st}): {desc}"),
    }
}

fn discover_cublas_candidates() -> Vec<String> {
    let mut out = Vec::new();
    let mut push_unique = |s: String| {
        if !s.is_empty() && !out.contains(&s) {
            out.push(s);
        }
    };

    if let Ok(explicit) = std::env::var("COREWEIR_CUBLAS_PATH") {
        push_unique(explicit);
    }

    #[cfg(target_os = "windows")]
    {
        for name in ["cublas64_13.dll", "cublas64_12.dll"] {
            push_unique(name.to_string());
        }
        if let Ok(cuda_path) = std::env::var("CUDA_PATH") {
            let p = PathBuf::from(cuda_path);
            push_unique(p.join("bin").join("x64").join("cublas64_13.dll").display().to_string());
            push_unique(p.join("bin").join("cublas64_12.dll").display().to_string());
            push_unique(p.join("bin").join("cublas64_13.dll").display().to_string());
        }
        for ver in ["v13.1", "v13.0", "v12.8", "v12.6", "v12.4"] {
            let base = PathBuf::from(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA").join(ver);
            push_unique(base.join("bin").join("x64").join("cublas64_13.dll").display().to_string());
            push_unique(base.join("bin").join("cublas64_12.dll").display().to_string());
        }

        let mut py_roots = Vec::new();
        for env_key in ["VIRTUAL_ENV", "CONDA_PREFIX"] {
            if let Ok(v) = std::env::var(env_key) {
                py_roots.push(PathBuf::from(v));
            }
        }
        if let Ok(path_var) = std::env::var("PATH") {
            for dir in std::env::split_paths(&path_var) {
                if dir.join("python.exe").is_file() {
                    py_roots.push(dir);
                }
            }
        }
        if let Ok(local_app) = std::env::var("LOCALAPPDATA") {
            let py_base = PathBuf::from(local_app).join("Programs").join("Python");
            if let Ok(entries) = std::fs::read_dir(py_base) {
                for entry in entries.flatten() {
                    py_roots.push(entry.path());
                }
            }
        }
        for root in py_roots {
            let torch_lib = root.join("Lib").join("site-packages").join("torch").join("lib");
            for dll in ["cublas64_13.dll", "cublas64_12.dll"] {
                let cand = torch_lib.join(dll);
                if cand.is_file() {
                    push_unique(cand.display().to_string());
                }
            }
        }
    }

    #[cfg(target_os = "linux")]
    {
        for name in ["libcublas.so.13", "libcublas.so.12", "libcublas.so"] {
            push_unique(name.to_string());
        }
        if let Ok(cuda_home) = std::env::var("CUDA_HOME").or_else(|_| std::env::var("CUDA_PATH")) {
            let p = PathBuf::from(cuda_home).join("lib64");
            for so in ["libcublas.so.13", "libcublas.so.12"] {
                push_unique(p.join(so).display().to_string());
            }
        }
        for so in [
            "/usr/local/cuda/lib64/libcublas.so.13",
            "/usr/local/cuda/lib64/libcublas.so.12",
            "/usr/lib/x86_64-linux-gnu/libcublas.so.13",
            "/usr/lib/x86_64-linux-gnu/libcublas.so.12",
        ] {
            push_unique(so.to_string());
        }
        let mut py_roots = Vec::new();
        for env_key in ["VIRTUAL_ENV", "CONDA_PREFIX"] {
            if let Ok(v) = std::env::var(env_key) {
                py_roots.push(PathBuf::from(v));
            }
        }
        if let Ok(path_var) = std::env::var("PATH") {
            for dir in std::env::split_paths(&path_var) {
                if dir.join("python3").is_file() || dir.join("python").is_file() {
                    if let Some(parent) = dir.parent() {
                        py_roots.push(parent.to_path_buf());
                    }
                }
            }
        }
        for root in py_roots {
            let lib_dir = root.join("lib");
            if let Ok(entries) = std::fs::read_dir(lib_dir) {
                for entry in entries.flatten() {
                    let sp = entry.path().join("site-packages");
                    for rel in [
                        "nvidia/cublas/lib/libcublas.so.12",
                        "nvidia/cublas/lib/libcublas.so.13",
                        "torch/lib/libcublas.so.12",
                        "torch/lib/libcublas.so.13",
                    ] {
                        let cand = sp.join(rel);
                        if cand.is_file() {
                            push_unique(cand.display().to_string());
                        }
                    }
                }
            }
        }
    }

    out
}

fn try_load_cublas_candidate(cand: &str) -> std::result::Result<DynamicCublas, String> {
    let path = Path::new(cand);
    let mut lt_lib: Option<Library> = None;

    #[cfg(target_os = "windows")]
    let lib: Library = {
        const LOAD_LIBRARY_FLAGS: u32 = 0x0000_1100; // LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS
        if path.is_absolute() {
            if !path.is_file() {
                return Err("file not found".to_string());
            }
            if let Some(dir) = path.parent() {
                for lt_name in ["cublasLt64_13.dll", "cublasLt64_12.dll"] {
                    let lt_path = dir.join(lt_name);
                    if lt_path.is_file() {
                        // SAFETY: Preloading sibling `cublasLt64_*.dll` with safe search flags.
                        if let Ok(loaded_lt) = unsafe {
                            libloading::os::windows::Library::load_with_flags(
                                &lt_path,
                                LOAD_LIBRARY_FLAGS,
                            )
                        } {
                            lt_lib = Some(loaded_lt.into());
                            break;
                        }
                    }
                }
            }
            // SAFETY: Loading explicit cuBLAS DLL path with `LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | DEFAULT_DIRS`.
            unsafe { libloading::os::windows::Library::load_with_flags(path, LOAD_LIBRARY_FLAGS) }
                .map(Into::into)
                .map_err(|e| e.to_string())?
        } else {
            // SAFETY: Loading system cuBLAS DLL by standard name.
            unsafe { Library::new(cand) }.map_err(|e| e.to_string())?
        }
    };

    #[cfg(not(target_os = "windows"))]
    let lib: Library = {
        if path.is_absolute() && !path.is_file() {
            return Err("file not found".to_string());
        }
        if let Some(dir) = path.parent().filter(|_| path.is_absolute()) {
            for lt_name in ["libcublasLt.so.13", "libcublasLt.so.12"] {
                let lt_path = dir.join(lt_name);
                if lt_path.is_file() {
                    // SAFETY: Preloading sibling `libcublasLt` if co-located.
                    if let Ok(loaded_lt) = unsafe { Library::new(&lt_path) } {
                        lt_lib = Some(loaded_lt);
                        break;
                    }
                }
            }
        }
        // SAFETY: Loading cuBLAS shared object.
        unsafe { Library::new(cand) }.map_err(|e| e.to_string())?
    };

    // SAFETY: Resolving standard cuBLAS C ABI symbols from loaded `lib`.
    let syms = unsafe {
        CublasSymbols {
            create: load_cublas_sym(&lib, b"cublasCreate_v2\0")?,
            destroy: load_cublas_sym(&lib, b"cublasDestroy_v2\0")?,
            set_stream: load_cublas_sym(&lib, b"cublasSetStream_v2\0")?,
            set_workspace: load_cublas_sym(&lib, b"cublasSetWorkspace_v2\0")?,
            gemm_ex: load_cublas_sym(&lib, b"cublasGemmEx\0")?,
            get_status_string: lib
                .get::<FnCublasGetStatusString>(b"cublasGetStatusString\0")
                .ok()
                .map(|s| *s),
        }
    };

    Ok(DynamicCublas {
        _lt_lib: lt_lib,
        _lib: lib,
        syms,
        source_path: cand.to_string(),
    })
}

unsafe fn load_cublas_sym<T: Copy>(lib: &Library, name: &[u8]) -> std::result::Result<T, String> {
    let sym: Symbol<'_, T> = lib.get(name).map_err(|e| {
        format!(
            "missing {}: {e}",
            String::from_utf8_lossy(name).trim_end_matches('\0')
        )
    })?;
    Ok(*sym)
}

#[cfg(test)]
mod tests {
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
