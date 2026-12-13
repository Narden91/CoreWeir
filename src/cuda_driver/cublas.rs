//! Optional dynamically loaded cuBLAS shared library (`cublas64_{13,12}.dll` / `libcublas.so.{13,12}`).

use std::collections::HashSet;
use std::ffi::{c_char, c_int, c_void, CStr};
use std::marker::PhantomData;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use libloading::Library;

use crate::_internal::lib_loader::{load_opt_sym, load_sym};
use crate::error::{CoreWeirError, Result};

use super::abi::CuStream;
use super::context::DriverContext;
use super::loader::{DriverContextInner, NotSync, ScopedContextGuard};
use super::wrappers::{u64_to_void_ptr, DriverBuffer, DriverStreamRef};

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
                    let ws_ptr = match u64_to_void_ptr(ws.ptr(), "cublasSetWorkspace_v2") {
                        Ok(p) => p,
                        Err(err) => {
                            unsafe {
                                let _ = (self.syms.destroy)(handle);
                            }
                            return Err(err);
                        }
                    };
                    // SAFETY: `ws_ptr` is a valid device allocation of `workspace_bytes`.
                    let st_ws =
                        unsafe { (self.syms.set_workspace)(handle, ws_ptr, workspace_bytes) };
                    if st_ws != CUBLAS_STATUS_SUCCESS {
                        unsafe {
                            let _ = (self.syms.destroy)(handle);
                        }
                        return Err(format_cublas_err(
                            &self.syms,
                            st_ws,
                            "cublasSetWorkspace_v2",
                        ));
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

        let ptr_a = u64_to_void_ptr(a.ptr(), "gemm_f16(A)")?;
        let ptr_b = u64_to_void_ptr(b.ptr(), "gemm_f16(B)")?;
        let ptr_c = u64_to_void_ptr(c.ptr(), "gemm_f16(C)")?;

        // SAFETY: Ensure owning primary context is active before cuBLAS calls.
        self.inner.driver.check(
            unsafe { (self.inner.driver.syms.ctx_set_current)(self.inner.ctx) },
            "cuCtxSetCurrent(cublas)",
        )?;

        // Re-bind stream and workspace unconditionally; avoids stream-pointer ABA reuse
        // and partial-failure desync between `cublasSetStream_v2` and `cublasSetWorkspace_v2`.
        // SAFETY: Exclusive `&mut self` protects handle mutation across stream switches.
        let st_stream = unsafe { (self.cublas.syms.set_stream)(self.handle, stream.raw()) };
        if st_stream != CUBLAS_STATUS_SUCCESS {
            return Err(format_cublas_err(
                &self.cublas.syms,
                st_stream,
                "cublasSetStream_v2",
            ));
        }
        if let Some(ws) = &self.workspace {
            let ws_ptr = u64_to_void_ptr(ws.ptr(), "cublasSetWorkspace_v2")?;
            // SAFETY: `ws` holds a live device allocation of `ws.bytes()`.
            let st_ws =
                unsafe { (self.cublas.syms.set_workspace)(self.handle, ws_ptr, ws.bytes()) };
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
                ptr_b.cast_const(),
                CUDA_R_16F,
                n,
                ptr_a.cast_const(),
                CUDA_R_16F,
                k,
                (&beta as *const f32).cast(),
                ptr_c,
                CUDA_R_16F,
                n,
                CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP,
            )
        };
        if st_gemm != CUBLAS_STATUS_SUCCESS {
            return Err(format_cublas_err(
                &self.cublas.syms,
                st_gemm,
                "cublasGemmEx",
            ));
        }
        Ok(())
    }
}

impl Drop for DriverCublasGemm {
    fn drop(&mut self) {
        let h = std::mem::replace(&mut self.handle, std::ptr::null_mut());
        if !h.is_null() {
            let (_ctx_guard, _) = ScopedContextGuard::enter(&self.inner);
            // SAFETY: Owning context is active; destroy cuBLAS handle before workspace buffer drops.
            unsafe {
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
    let mut seen = HashSet::new();
    let mut push_unique = |s: String| {
        let trimmed = s.trim();
        if trimmed.is_empty() {
            return;
        }
        #[cfg(target_os = "windows")]
        let key = trimmed.to_ascii_lowercase();
        #[cfg(not(target_os = "windows"))]
        let key = trimmed.to_string();
        if seen.insert(key) {
            out.push(trimmed.to_string());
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
            for subdir in ["x64", ""] {
                let bin_dir = if subdir.is_empty() {
                    p.join("bin")
                } else {
                    p.join("bin").join(subdir)
                };
                for dll in ["cublas64_13.dll", "cublas64_12.dll"] {
                    push_unique(bin_dir.join(dll).display().to_string());
                }
            }
        }
        for ver in ["v13.1", "v13.0", "v12.8", "v12.6", "v12.4"] {
            let base = PathBuf::from(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA").join(ver);
            for subdir in ["x64", ""] {
                let bin_dir = if subdir.is_empty() {
                    base.join("bin")
                } else {
                    base.join("bin").join(subdir)
                };
                for dll in ["cublas64_13.dll", "cublas64_12.dll"] {
                    push_unique(bin_dir.join(dll).display().to_string());
                }
            }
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
            let torch_lib = root
                .join("Lib")
                .join("site-packages")
                .join("torch")
                .join("lib");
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
                let is_cuda_12 = path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.contains("_12"));
                let lt_candidates: &[&str] = if is_cuda_12 {
                    &["cublasLt64_12.dll", "cublasLt64_13.dll"]
                } else {
                    &["cublasLt64_13.dll", "cublasLt64_12.dll"]
                };
                for lt_name in lt_candidates {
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
            let is_cuda_12 = path
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.contains(".so.12"));
            let lt_candidates: &[&str] = if is_cuda_12 {
                &["libcublasLt.so.12", "libcublasLt.so.13"]
            } else {
                &["libcublasLt.so.13", "libcublasLt.so.12"]
            };
            for lt_name in lt_candidates {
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
            get_status_string: load_opt_sym(&lib, b"cublasGetStatusString\0"),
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
    load_sym(lib, name).map_err(|err| format!("missing {err}"))
}
