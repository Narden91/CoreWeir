//! Dynamic CUDA Driver library loading, embedded kernel module loading, and capability probing.

use std::cell::Cell;
use std::ffi::{c_char, c_int, c_uint, c_void, CStr};
use std::marker::PhantomData;
use std::sync::Arc;

use libloading::Library;

use crate::_internal::lib_loader::{load_library_candidates, load_opt_sym, load_sym};
use crate::error::{CoreWeirError, Result};
use crate::types::{CudaDeviceMeta, DeviceSmInfo};

use super::abi::{
    CuContext, CuDevResource, CuDevResourceDesc, CuDevWorkqueueConfigResource, CuDevice,
    CuFunction, CuGreenCtx, CuModule, CuResult, DriverSymbols, FnCuInit, GraphSymbols,
    GreenCtxSymbols, CUDA_ERROR_INVALID_CONTEXT, CUDA_ERROR_INVALID_VALUE, CUDA_ERROR_NOT_SUPPORTED,
    CUDA_ERROR_NO_DEVICE, CUDA_SUCCESS, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE,
    CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, CU_DEV_RESOURCE_TYPE_SM,
    CU_DEV_RESOURCE_TYPE_WORKQUEUE_CONFIG, CU_DEV_SM_RESOURCE_SPLIT_IGNORE_SM_COSCHEDULING,
    CU_GREEN_CTX_DEFAULT_STREAM, CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES,
    CU_JIT_INFO_LOG_BUFFER, CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES,
    CU_WORKQUEUE_SCOPE_GREEN_CTX_BALANCED,
};
use super::context::DriverContext;

const FATBIN_BYTES: &[u8] = include_bytes!("../../cuda/prebuilt/coreweir_kernels.fatbin");
const PTX_BYTES: &[u8] = include_bytes!("../../cuda/prebuilt/coreweir_kernels.ptx");

pub(super) type NotSync = PhantomData<Cell<()>>;

#[cfg(target_os = "windows")]
fn load_cuda_driver_library() -> Result<Library> {
    const CANDIDATES: &[&str] = &[r"C:\Windows\System32\nvcuda.dll", "nvcuda.dll"];
    load_library_candidates(CANDIDATES, "nvcuda.dll")
        .map_err(|message| CoreWeirError::Cuda { code: -5, message })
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
        .map_err(|message| CoreWeirError::Cuda { code: -5, message })
}

#[cfg(not(any(target_os = "windows", target_os = "linux")))]
fn load_cuda_driver_library() -> Result<Library> {
    Err(CoreWeirError::Cuda {
        code: -5,
        message: "CUDA Driver API (nvcuda / libcuda.so.1) is not supported on this OS".to_string(),
    })
}

unsafe fn load_driver_sym<T: Copy>(lib: &Library, name: &[u8]) -> Result<T> {
    load_sym(lib, name).map_err(|err| CoreWeirError::Cuda {
        code: -5,
        message: format!("Missing CUDA driver symbol {err}"),
    })
}

/// Dynamically loaded CUDA Driver API (`nvcuda.dll` / `libcuda.so.1`) without `nvcc`.
pub struct CudaDriver {
    _lib: Library,
    pub(super) syms: DriverSymbols,
    pub(super) driver_version: i32,
}

impl CudaDriver {
    /// Loads `nvcuda.dll` / `libcuda.so.1`, calls `cuInit(0)`, and resolves all entry points.
    pub fn load() -> Result<Arc<Self>> {
        let lib = load_cuda_driver_library()?;

        // SAFETY: Resolving standard CUDA Driver C ABI entry points from `lib`.
        let (cu_init, syms) = unsafe {
            let cu_init: FnCuInit = load_driver_sym(&lib, b"cuInit\0")?;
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
                driver_get_version: load_driver_sym(&lib, b"cuDriverGetVersion\0")?,
                device_get_count: load_driver_sym(&lib, b"cuDeviceGetCount\0")?,
                device_get: load_driver_sym(&lib, b"cuDeviceGet\0")?,
                device_get_name: load_driver_sym(&lib, b"cuDeviceGetName\0")?,
                device_total_mem: load_driver_sym(&lib, b"cuDeviceTotalMem_v2\0")?,
                device_get_attribute: load_driver_sym(&lib, b"cuDeviceGetAttribute\0")?,
                device_get_pci_bus_id: load_driver_sym(&lib, b"cuDeviceGetPCIBusId\0")?,
                device_can_access_peer: load_driver_sym(&lib, b"cuDeviceCanAccessPeer\0")?,
                primary_ctx_retain: load_driver_sym(&lib, b"cuDevicePrimaryCtxRetain\0")?,
                primary_ctx_release: load_driver_sym(&lib, b"cuDevicePrimaryCtxRelease_v2\0")?,
                ctx_set_current: load_driver_sym(&lib, b"cuCtxSetCurrent\0")?,
                ctx_get_current: load_driver_sym(&lib, b"cuCtxGetCurrent\0")?,
                ctx_synchronize: load_driver_sym(&lib, b"cuCtxSynchronize\0")?,
                ctx_set_limit: load_driver_sym(&lib, b"cuCtxSetLimit\0")?,
                get_error_name: load_opt_sym(&lib, b"cuGetErrorName\0"),
                get_error_string: load_opt_sym(&lib, b"cuGetErrorString\0"),
                module_load_data: load_driver_sym(&lib, b"cuModuleLoadData\0")?,
                module_load_data_ex: load_driver_sym(&lib, b"cuModuleLoadDataEx\0")?,
                module_unload: load_driver_sym(&lib, b"cuModuleUnload\0")?,
                module_get_function: load_driver_sym(&lib, b"cuModuleGetFunction\0")?,
                launch_kernel: load_driver_sym(&lib, b"cuLaunchKernel\0")?,
                mem_alloc: load_driver_sym(&lib, b"cuMemAlloc_v2\0")?,
                mem_free: load_driver_sym(&lib, b"cuMemFree_v2\0")?,
                memcpy_htod: load_driver_sym(&lib, b"cuMemcpyHtoD_v2\0")?,
                memcpy_dtoh: load_driver_sym(&lib, b"cuMemcpyDtoH_v2\0")?,
                memset_d32: load_driver_sym(&lib, b"cuMemsetD32_v2\0")?,
                stream_create: load_driver_sym(&lib, b"cuStreamCreate\0")?,
                stream_create_with_priority: load_driver_sym(
                    &lib,
                    b"cuStreamCreateWithPriority\0",
                )?,
                ctx_get_stream_priority_range: load_driver_sym(
                    &lib,
                    b"cuCtxGetStreamPriorityRange\0",
                )?,
                stream_destroy: load_driver_sym(&lib, b"cuStreamDestroy_v2\0")?,
                stream_synchronize: load_driver_sym(&lib, b"cuStreamSynchronize\0")?,
                stream_set_attribute: load_opt_sym(&lib, b"cuStreamSetAttribute\0"),
                event_create: load_driver_sym(&lib, b"cuEventCreate\0")?,
                event_destroy: load_driver_sym(&lib, b"cuEventDestroy_v2\0")?,
                event_record: load_driver_sym(&lib, b"cuEventRecord\0")?,
                event_query: load_driver_sym(&lib, b"cuEventQuery\0")?,
                event_synchronize: load_driver_sym(&lib, b"cuEventSynchronize\0")?,
                event_elapsed_time: load_driver_sym(&lib, b"cuEventElapsedTime_v2\0")?,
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

    /// Probes CUDA device SM geometry and Green Context capability via pure device-handle queries
    /// without retaining a primary CUDA context, loading any kernel module, or creating a `CUgreenCtx`.
    pub fn probe_device_info(&self, device_index: i32) -> Result<(DeviceSmInfo, CudaDeviceMeta)> {
        if device_index < 0 {
            return Err(CoreWeirError::Cuda {
                code: -1,
                message: format!("device_index must be >= 0, got {device_index}"),
            });
        }
        let mut cu_device: CuDevice = 0;
        // SAFETY: `cu_device` is a valid stack integer.
        self.check(
            unsafe { (self.syms.device_get)(&mut cu_device, device_index) },
            "cuDeviceGet",
        )?;

        let props = query_device_props(self, device_index, cu_device)?;
        let supports_green_ctx = self.syms.green_ctx.is_some() && props.split_res.is_some();
        let supports_balanced_wq = supports_green_ctx
            && self.driver_version >= 13_010
            && self
                .syms
                .green_ctx
                .as_ref()
                .and_then(|g| g.ctx_get_dev_resource)
                .is_some();

        let meta = CudaDeviceMeta {
            device_index,
            sm_info: props.sm_info.clone(),
            pci_bus_id: props.pci_bus_id,
            supports_green_ctx,
            supports_balanced_wq,
            stream_priority_least: 0,
            stream_priority_greatest: 0,
        };
        Ok((props.sm_info, meta))
    }

    /// Queries whether `dev_a` can directly access peer memory on `dev_b` via NVLink/PCIe P2P.
    pub fn can_access_peer(&self, dev_a: i32, dev_b: i32) -> Result<bool> {
        if dev_a < 0 || dev_b < 0 {
            return Err(CoreWeirError::Cuda {
                code: -1,
                message: format!(
                    "can_access_peer requires device indices >= 0 (got {dev_a}, {dev_b})"
                ),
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

    pub(super) fn check(&self, rc: CuResult, op: &str) -> Result<()> {
        if rc == CUDA_SUCCESS {
            return Ok(());
        }
        Err(format_cu_err(&self.syms, rc, op))
    }
}

pub(super) fn format_cu_err(syms: &DriverSymbols, rc: CuResult, op: &str) -> CoreWeirError {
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

pub(super) struct KernelFunctions {
    pub(super) fill_i32: CuFunction,
    pub(super) fill_f32: CuFunction,
    pub(super) fill_f16: CuFunction,
    pub(super) probe_smids: CuFunction,
    pub(super) fma_compute: CuFunction,
    pub(super) stream_triad_vec4: CuFunction,
    pub(super) stream_triad_throttled_vec4: CuFunction,
    pub(super) set_i32_flag: CuFunction,
    pub(super) urgent_reduce: CuFunction,
}

pub(super) struct DriverContextInner {
    pub(super) driver: Arc<CudaDriver>,
    pub(super) device_index: i32,
    pub(super) cu_device: CuDevice,
    pub(super) ctx: CuContext,
    pub(super) module: CuModule,
}

// SAFETY: `DriverContextInner` owns immutable CUDA driver/context/module handles shared via `Arc`.
// Public wrapper handles keep `!Sync` (`Send + !Sync`), and `Drop` unloads/releases once when the
// final `Arc` reference (from context or any child resource) drops.
unsafe impl Send for DriverContextInner {}
unsafe impl Sync for DriverContextInner {}

/// Temporarily binds `inner.ctx` on the calling thread and restores the previous
/// `CUcontext` on drop when different, preventing cleanup/drop paths from silently
/// switching active devices on multi-GPU host threads.
pub(super) struct ScopedContextGuard<'a> {
    inner: &'a DriverContextInner,
    prev: CuContext,
    switched: bool,
}

impl<'a> ScopedContextGuard<'a> {
    pub(super) fn enter(inner: &'a DriverContextInner) -> (Self, CuResult) {
        let mut prev: CuContext = std::ptr::null_mut();
        // SAFETY: Query thread-current CUDA context (may be null on fresh threads).
        let _ = unsafe { (inner.driver.syms.ctx_get_current)(&mut prev) };
        if prev == inner.ctx {
            return (
                Self {
                    inner,
                    prev,
                    switched: false,
                },
                CUDA_SUCCESS,
            );
        }
        // SAFETY: Bind owning primary context on this thread.
        let rc = unsafe { (inner.driver.syms.ctx_set_current)(inner.ctx) };
        (
            Self {
                inner,
                prev,
                switched: rc == CUDA_SUCCESS,
            },
            rc,
        )
    }
}

impl Drop for ScopedContextGuard<'_> {
    fn drop(&mut self) {
        if self.switched {
            // SAFETY: Restore previous context (including null) on this thread.
            unsafe {
                let _ = (self.inner.driver.syms.ctx_set_current)(self.prev);
            }
        }
    }
}

impl Drop for DriverContextInner {
    fn drop(&mut self) {
        let mut prev: CuContext = std::ptr::null_mut();
        // SAFETY: Capture current context so releasing this primary context never leaves
        // a dangling context bound or silently clobbers another GPU's context on this thread.
        unsafe {
            let _ = (self.driver.syms.ctx_get_current)(&mut prev);
        }
        let restore_ctx = if prev == self.ctx {
            std::ptr::null_mut()
        } else {
            prev
        };

        if !self.module.is_null() {
            // SAFETY: Bind owning context and unload module once before releasing primary ctx.
            unsafe {
                let _ = (self.driver.syms.ctx_set_current)(self.ctx);
                let _ = (self.driver.syms.module_unload)(self.module);
            }
            self.module = std::ptr::null_mut();
        }
        if !self.ctx.is_null() {
            // SAFETY: Unbind released context (restoring prior context if another GPU was active)
            // before calling `cuDevicePrimaryCtxRelease`.
            unsafe {
                let _ = (self.driver.syms.ctx_set_current)(restore_ctx);
                let _ = (self.driver.syms.primary_ctx_release)(self.cu_device);
            }
            self.ctx = std::ptr::null_mut();
        }
    }
}

pub(super) fn load_embedded_module(driver: &CudaDriver) -> Result<CuModule> {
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
        std::ptr::without_provenance_mut(info_log.len()),
        err_log.as_mut_ptr().cast(),
        std::ptr::without_provenance_mut(err_log.len()),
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

pub(super) fn resolve_kernels(driver: &CudaDriver, module: CuModule) -> Result<KernelFunctions> {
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

pub(super) fn query_wq_template(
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

struct DevicePropsProbe {
    sm_info: DeviceSmInfo,
    pci_bus_id: String,
    split_res: Option<CuDevResource>,
}

fn query_device_props(
    driver: &CudaDriver,
    device_index: i32,
    cu_device: CuDevice,
) -> Result<DevicePropsProbe> {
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
    let mut split_res: Option<CuDevResource> = None;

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
                    split_res = Some(u_res);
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

    Ok(DevicePropsProbe {
        sm_info,
        pci_bus_id,
        split_res,
    })
}

pub(super) fn query_meta_on_ctx(
    driver: &CudaDriver,
    device_index: i32,
    cu_device: CuDevice,
    ctx: CuContext,
) -> Result<(DeviceSmInfo, CudaDeviceMeta)> {
    let props = query_device_props(driver, device_index, cu_device)?;

    let mut prio_least: c_int = 0;
    let mut prio_greatest: c_int = 0;
    // SAFETY: `prio_least` and `prio_greatest` are valid stack integers.
    driver.check(
        unsafe { (driver.syms.ctx_get_stream_priority_range)(&mut prio_least, &mut prio_greatest) },
        "cuCtxGetStreamPriorityRange",
    )?;

    let mut supports_green_ctx = false;
    let mut supports_balanced_wq = false;

    if let (Some(gc), Some(mut u_res)) = (&driver.syms.green_ctx, props.split_res) {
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
                    if (gc.resource_generate_desc)(&mut desc_wq, pair_res.as_mut_ptr(), 2)
                        == CUDA_SUCCESS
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

    let meta = CudaDeviceMeta {
        device_index,
        sm_info: props.sm_info.clone(),
        pci_bus_id: props.pci_bus_id,
        supports_green_ctx,
        supports_balanced_wq,
        stream_priority_least: prio_least,
        stream_priority_greatest: prio_greatest,
    };

    Ok((props.sm_info, meta))
}
