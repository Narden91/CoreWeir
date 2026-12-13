//! Live NVIDIA NVML dynamic library bindings and RAII [`NvmlMonitor`].

use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_longlong, c_uint, c_ulong, c_ulonglong, c_void, CStr};
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use libloading::Library;

use crate::_internal::lib_loader::{load_library_candidates, load_opt_sym, load_sym};
use crate::_internal::pci::{normalize_pci_bus_id, pci_bus_ids_match};
use crate::error::{CoreWeirError, Result};
use crate::nvml::snapshot::{
    decode_nvml_used_memory, decode_throttle_reasons, merge_gpu_processes, GpuProcessInfo,
    GpuSnapshot, NvmlSystemInfo, RawProcessUtil,
};

const NVML_SUCCESS: c_uint = 0;
const NVML_ERROR_NOT_SUPPORTED: c_uint = 3;
const NVML_ERROR_NO_PERMISSION: c_uint = 4;
const NVML_ERROR_NOT_FOUND: c_uint = 6;
const NVML_ERROR_INSUFFICIENT_SIZE: c_uint = 7;
const NVML_ERROR_FUNCTION_NOT_FOUND: c_uint = 13;

const MAX_PROCESS_QUERY_ENTRIES: usize = 64;
const MAX_PROCESS_UTIL_SAMPLES: usize = 4096;
const NVML_SYSTEM_VERSION_BUFFER_SIZE: usize = 80;

const NVML_FI_DEV_POWER_INSTANT: c_uint = 186;
const NVML_VALUE_TYPE_DOUBLE: c_uint = 0;
const NVML_VALUE_TYPE_UNSIGNED_INT: c_uint = 1;
const NVML_VALUE_TYPE_UNSIGNED_LONG: c_uint = 2;
const NVML_VALUE_TYPE_UNSIGNED_LONG_LONG: c_uint = 3;

const NVML_TEMPERATURE_GPU: c_uint = 0;
const NVML_TEMPERATURE_THRESHOLD_SHUTDOWN: c_uint = 0;
const NVML_TEMPERATURE_THRESHOLD_SLOWDOWN: c_uint = 1;
const NVML_CLOCK_SM: c_uint = 1;
const NVML_CLOCK_MEM: c_uint = 2;

const NVML_PCIE_UTIL_TX_BYTES: c_uint = 0;
const NVML_PCIE_UTIL_RX_BYTES: c_uint = 1;

const NVML_MEMORY_ERROR_TYPE_CORRECTED: c_uint = 0;
const NVML_MEMORY_ERROR_TYPE_UNCORRECTED: c_uint = 1;
const NVML_AGGREGATE_ECC: c_uint = 1;

const NVML_PERF_POLICY_POWER: c_uint = 0;
const NVML_PERF_POLICY_THERMAL: c_uint = 1;

const NVML_DEVICE_PCI_BUS_ID_BUFFER_SIZE: usize = 32;
const NVML_DEVICE_PCI_BUS_ID_BUFFER_V2_SIZE: usize = 16;

#[repr(C)]
#[derive(Default, Copy, Clone)]
struct NvmlUtilization {
    gpu: c_uint,
    memory: c_uint,
}

#[repr(C)]
#[derive(Default, Copy, Clone)]
struct NvmlMemory {
    total: c_ulonglong,
    free: c_ulonglong,
    used: c_ulonglong,
}

#[repr(C)]
#[derive(Default, Copy, Clone)]
struct NvmlViolationTime {
    reference_time: c_ulonglong,
    violation_time: c_ulonglong,
}

#[repr(C)]
#[derive(Default, Copy, Clone)]
struct NvmlProcessInfoV1 {
    pid: c_uint,
    used_gpu_memory: c_ulonglong,
}

#[repr(C)]
#[derive(Default, Copy, Clone)]
struct NvmlProcessInfoV2 {
    pid: c_uint,
    used_gpu_memory: c_ulonglong,
    gpu_instance_id: c_uint,
    compute_instance_id: c_uint,
}

#[repr(C)]
#[derive(Default, Copy, Clone)]
struct NvmlProcessUtilizationSample {
    pid: c_uint,
    time_stamp: c_ulonglong,
    sm_util: c_uint,
    mem_util: c_uint,
    enc_util: c_uint,
    dec_util: c_uint,
}

#[repr(C)]
#[derive(Copy, Clone)]
union NvmlValue {
    d_val: f64,
    si_val: c_int,
    ui_val: c_uint,
    ul_val: c_ulong,
    ull_val: c_ulonglong,
    sll_val: c_longlong,
}

impl Default for NvmlValue {
    fn default() -> Self {
        Self { ull_val: 0 }
    }
}

#[repr(C)]
#[derive(Default, Copy, Clone)]
struct NvmlFieldValue {
    field_id: c_uint,
    scope_id: c_uint,
    timestamp: c_longlong,
    latency_usec: c_longlong,
    value_type: c_uint,
    nvml_return: NvmlReturn,
    value: NvmlValue,
}

#[cfg(target_pointer_width = "64")]
const _: () = assert!(std::mem::size_of::<NvmlProcessInfoV1>() == 16);
#[cfg(target_pointer_width = "64")]
const _: () = assert!(std::mem::size_of::<NvmlProcessInfoV2>() == 24);
#[cfg(target_pointer_width = "64")]
const _: () = assert!(std::mem::size_of::<NvmlFieldValue>() == 40);

#[repr(C)]
#[derive(Copy, Clone)]
struct NvmlPciInfo {
    bus_id_legacy: [c_char; NVML_DEVICE_PCI_BUS_ID_BUFFER_V2_SIZE],
    domain: c_uint,
    bus: c_uint,
    device: c_uint,
    pci_device_id: c_uint,
    pci_sub_system_id: c_uint,
    bus_id: [c_char; NVML_DEVICE_PCI_BUS_ID_BUFFER_SIZE],
}

impl Default for NvmlPciInfo {
    fn default() -> Self {
        Self {
            bus_id_legacy: [0; NVML_DEVICE_PCI_BUS_ID_BUFFER_V2_SIZE],
            domain: 0,
            bus: 0,
            device: 0,
            pci_device_id: 0,
            pci_sub_system_id: 0,
            bus_id: [0; NVML_DEVICE_PCI_BUS_ID_BUFFER_SIZE],
        }
    }
}

type NvmlDevice = *mut c_void;
type NvmlReturn = c_uint;

type FnInitV2 = unsafe extern "C" fn() -> NvmlReturn;
type FnShutdown = unsafe extern "C" fn() -> NvmlReturn;
type FnErrorString = unsafe extern "C" fn(NvmlReturn) -> *const c_char;
type FnDeviceGetCountV2 = unsafe extern "C" fn(*mut c_uint) -> NvmlReturn;
type FnDeviceGetHandleByIndexV2 = unsafe extern "C" fn(c_uint, *mut NvmlDevice) -> NvmlReturn;
type FnDeviceGetName = unsafe extern "C" fn(NvmlDevice, *mut c_char, c_uint) -> NvmlReturn;
type FnDeviceGetPciInfo = unsafe extern "C" fn(NvmlDevice, *mut NvmlPciInfo) -> NvmlReturn;
type FnDeviceGetMemoryInfo = unsafe extern "C" fn(NvmlDevice, *mut NvmlMemory) -> NvmlReturn;
type FnDeviceGetPowerUsage = unsafe extern "C" fn(NvmlDevice, *mut c_uint) -> NvmlReturn;
type FnDeviceGetPowerLimit = unsafe extern "C" fn(NvmlDevice, *mut c_uint) -> NvmlReturn;
type FnDeviceGetPowerLimitConstraints =
    unsafe extern "C" fn(NvmlDevice, *mut c_uint, *mut c_uint) -> NvmlReturn;
type FnDeviceSetPowerLimit = unsafe extern "C" fn(NvmlDevice, c_uint) -> NvmlReturn;
type FnDeviceGetTemperature = unsafe extern "C" fn(NvmlDevice, c_uint, *mut c_uint) -> NvmlReturn;
type FnDeviceGetTemperatureThreshold =
    unsafe extern "C" fn(NvmlDevice, c_uint, *mut c_uint) -> NvmlReturn;
type FnDeviceGetClockInfo = unsafe extern "C" fn(NvmlDevice, c_uint, *mut c_uint) -> NvmlReturn;
type FnDeviceGetUtilizationRates =
    unsafe extern "C" fn(NvmlDevice, *mut NvmlUtilization) -> NvmlReturn;
type FnDeviceGetThrottleReasons =
    unsafe extern "C" fn(NvmlDevice, *mut c_ulonglong) -> NvmlReturn;
type FnDeviceGetTotalEnergy = unsafe extern "C" fn(NvmlDevice, *mut c_ulonglong) -> NvmlReturn;
type FnDeviceGetPerformanceState = unsafe extern "C" fn(NvmlDevice, *mut c_uint) -> NvmlReturn;
type FnDeviceGetUintQuery = unsafe extern "C" fn(NvmlDevice, *mut c_uint) -> NvmlReturn;
type FnDeviceGetPcieThroughput =
    unsafe extern "C" fn(NvmlDevice, c_uint, *mut c_uint) -> NvmlReturn;
type FnDeviceGetTotalEccErrors =
    unsafe extern "C" fn(NvmlDevice, c_uint, c_uint, *mut c_ulonglong) -> NvmlReturn;
type FnDeviceGetViolationStatus =
    unsafe extern "C" fn(NvmlDevice, c_uint, *mut NvmlViolationTime) -> NvmlReturn;
type FnDeviceGetRunningProcessesV2 =
    unsafe extern "C" fn(NvmlDevice, *mut c_uint, *mut NvmlProcessInfoV2) -> NvmlReturn;
type FnDeviceGetRunningProcessesV1 =
    unsafe extern "C" fn(NvmlDevice, *mut c_uint, *mut NvmlProcessInfoV1) -> NvmlReturn;
type FnDeviceGetProcessUtilization = unsafe extern "C" fn(
    NvmlDevice,
    *mut NvmlProcessUtilizationSample,
    *mut c_uint,
    c_ulonglong,
) -> NvmlReturn;
type FnSystemGetVersion = unsafe extern "C" fn(*mut c_char, c_uint) -> NvmlReturn;
type FnDeviceGetComputeMode = unsafe extern "C" fn(NvmlDevice, *mut c_uint) -> NvmlReturn;
type FnDeviceGetFieldValues =
    unsafe extern "C" fn(NvmlDevice, c_int, *mut NvmlFieldValue) -> NvmlReturn;

#[derive(Copy, Clone)]
enum ProcessQuerySym {
    V2(FnDeviceGetRunningProcessesV2),
    V1(FnDeviceGetRunningProcessesV1),
}

/// Ensures `nvmlShutdown()` runs on every early-return error path after `nvmlInit_v2()`.
struct NvmlInitGuard {
    shutdown: FnShutdown,
    armed: bool,
}

impl NvmlInitGuard {
    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for NvmlInitGuard {
    fn drop(&mut self) {
        if self.armed {
            // SAFETY: Paired once with a successful `nvmlInit_v2` call.
            unsafe {
                let _ = (self.shutdown)();
            }
        }
    }
}

struct NvmlSymbols {
    shutdown: FnShutdown,
    error_string: Option<FnErrorString>,
    get_name: Option<FnDeviceGetName>,
    get_pci_info: Option<FnDeviceGetPciInfo>,
    get_memory_info: Option<FnDeviceGetMemoryInfo>,
    get_power_usage: FnDeviceGetPowerUsage,
    get_enforced_power_limit: Option<FnDeviceGetPowerLimit>,
    get_management_power_limit: Option<FnDeviceGetPowerLimit>,
    get_default_power_limit: Option<FnDeviceGetPowerLimit>,
    get_power_limit_constraints: Option<FnDeviceGetPowerLimitConstraints>,
    set_power_limit: Option<FnDeviceSetPowerLimit>,
    get_temperature: FnDeviceGetTemperature,
    get_clock_info: FnDeviceGetClockInfo,
    get_max_clock: Option<FnDeviceGetClockInfo>,
    get_util_rates: FnDeviceGetUtilizationRates,
    get_throttle_reasons: Option<FnDeviceGetThrottleReasons>,
    get_total_energy: Option<FnDeviceGetTotalEnergy>,
    get_performance_state: Option<FnDeviceGetPerformanceState>,
    get_pcie_link_gen: Option<FnDeviceGetUintQuery>,
    get_pcie_link_width: Option<FnDeviceGetUintQuery>,
    get_pcie_throughput: Option<FnDeviceGetPcieThroughput>,
    get_pcie_replay_counter: Option<FnDeviceGetUintQuery>,
    get_total_ecc_errors: Option<FnDeviceGetTotalEccErrors>,
    get_violation_status: Option<FnDeviceGetViolationStatus>,
    get_compute_running_processes: Option<ProcessQuerySym>,
    get_graphics_running_processes: Option<ProcessQuerySym>,
    get_process_utilization: Option<FnDeviceGetProcessUtilization>,
    system_get_driver_version: Option<FnSystemGetVersion>,
    system_get_nvml_version: Option<FnSystemGetVersion>,
    get_compute_mode: Option<FnDeviceGetComputeMode>,
    get_field_values: Option<FnDeviceGetFieldValues>,
}

/// Thread-safe RAII NVML reader for a single NVIDIA GPU via `nvml.dll` or `libnvidia-ml.so.1`.
///
/// If [`Self::set_power_limit_w`] successfully changes the device power limit,
/// the original management limit is automatically restored on [`Drop`].
pub struct NvmlMonitor {
    _lib: Library,
    syms: NvmlSymbols,
    device: NvmlDevice,
    device_index: u32,
    temp_slowdown_c: Option<u32>,
    temp_shutdown_c: Option<u32>,
    max_sm_clock_mhz: Option<u32>,
    max_mem_clock_mhz: Option<u32>,
    origin: Instant,
    original_power_limit_mw: Mutex<Option<c_uint>>,
    last_seen_process_util_ts: Mutex<u64>,
}

// SAFETY: NVML device handles and query functions are thread-safe after `nvmlInit_v2`.
unsafe impl Send for NvmlMonitor {}
// SAFETY: Shared immutable access to `NvmlMonitor` issues thread-safe NVML device queries,
// and `original_power_limit_mw` is synchronized via `Mutex`.
unsafe impl Sync for NvmlMonitor {}

#[cfg(target_os = "windows")]
fn load_nvml_library() -> Result<Library> {
    // Check absolute system directories first to avoid current-directory DLL planting.
    const CANDIDATES: &[&str] = &[
        r"C:\Windows\System32\nvml.dll",
        r"C:\Program Files\NVIDIA Corporation\NVSMI\nvml.dll",
        "nvml.dll",
    ];
    load_library_candidates(CANDIDATES, "nvml.dll").map_err(CoreWeirError::Nvml)
}

#[cfg(target_os = "linux")]
fn load_nvml_library() -> Result<Library> {
    const CANDIDATES: &[&str] = &[
        "libnvidia-ml.so.1",
        "libnvidia-ml.so",
        "/usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1",
        "/usr/lib64/libnvidia-ml.so.1",
    ];
    load_library_candidates(CANDIDATES, "libnvidia-ml.so.1").map_err(CoreWeirError::Nvml)
}

#[cfg(not(any(target_os = "windows", target_os = "linux")))]
fn load_nvml_library() -> Result<Library> {
    Err(CoreWeirError::Nvml(
        "NVML is not supported on this operating system".to_string(),
    ))
}

unsafe fn load_nvml_sym<T: Copy>(lib: &Library, name: &[u8]) -> Result<T> {
    load_sym(lib, name).map_err(|e| CoreWeirError::Nvml(format!("Missing NVML symbol {e}")))
}

impl NvmlMonitor {
    /// Queries the number of NVIDIA GPUs visible to NVML and shuts down cleanly.
    pub fn device_count() -> Result<u32> {
        let lib = load_nvml_library()?;

        // SAFETY: Resolving standard NVML C ABI symbols from the loaded library.
        let (init_v2, shutdown, error_string, get_count): (
            FnInitV2,
            FnShutdown,
            Option<FnErrorString>,
            FnDeviceGetCountV2,
        ) = unsafe {
            (
                load_nvml_sym(&lib, b"nvmlInit_v2\0")?,
                load_nvml_sym(&lib, b"nvmlShutdown\0")?,
                load_opt_sym(&lib, b"nvmlErrorString\0"),
                load_nvml_sym(&lib, b"nvmlDeviceGetCount_v2\0")?,
            )
        };

        // SAFETY: `nvmlInit_v2` initializes reference-counted NVML state.
        let rc = unsafe { init_v2() };
        if rc != NVML_SUCCESS {
            return Err(CoreWeirError::Nvml(format!(
                "nvmlInit_v2 failed ({rc}): {}",
                format_nvml_err(error_string, rc)
            )));
        }
        let _guard = NvmlInitGuard {
            shutdown,
            armed: true,
        };

        let mut count: c_uint = 0;
        // SAFETY: `count` is a valid mutable pointer for the device count output.
        let rc_count = unsafe { get_count(&mut count) };
        if rc_count != NVML_SUCCESS {
            return Err(CoreWeirError::Nvml(format!(
                "nvmlDeviceGetCount_v2 failed ({rc_count}): {}",
                format_nvml_err(error_string, rc_count)
            )));
        }
        Ok(count)
    }

    /// Initializes NVML and opens a handle for `device_index`.
    pub fn new(device_index: u32) -> Result<Self> {
        let lib = load_nvml_library()?;

        // SAFETY: Resolving standard NVML C ABI entry points from loaded NVML library.
        let (init_v2, shutdown, error_string, get_handle): (
            FnInitV2,
            FnShutdown,
            Option<FnErrorString>,
            FnDeviceGetHandleByIndexV2,
        ) = unsafe {
            (
                load_nvml_sym(&lib, b"nvmlInit_v2\0")?,
                load_nvml_sym(&lib, b"nvmlShutdown\0")?,
                load_opt_sym(&lib, b"nvmlErrorString\0"),
                load_nvml_sym(&lib, b"nvmlDeviceGetHandleByIndex_v2\0")?,
            )
        };

        // SAFETY: `nvmlInit_v2` takes no arguments and initializes global NVML state.
        let rc = unsafe { init_v2() };
        if rc != NVML_SUCCESS {
            return Err(CoreWeirError::Nvml(format!(
                "nvmlInit_v2 failed ({rc}): {}",
                format_nvml_err(error_string, rc)
            )));
        }
        let mut init_guard = NvmlInitGuard {
            shutdown,
            armed: true,
        };

        let mut device: NvmlDevice = std::ptr::null_mut();
        // SAFETY: `device` is a valid mutable pointer for the output NVML handle.
        let rc_handle = unsafe { get_handle(device_index, &mut device) };
        if rc_handle != NVML_SUCCESS || device.is_null() {
            return Err(CoreWeirError::Nvml(format!(
                "nvmlDeviceGetHandleByIndex_v2({device_index}) failed ({rc_handle}): {}",
                format_nvml_err(error_string, rc_handle)
            )));
        }

        // SAFETY: Resolving telemetry query symbols from the same loaded `lib`.
        let syms = unsafe {
            let get_throttle_reasons = load_opt_sym(
                &lib,
                b"nvmlDeviceGetCurrentClocksEventReasons\0",
            )
            .or_else(|| {
                load_opt_sym(&lib, b"nvmlDeviceGetCurrentClocksThrottleReasons\0")
            });
            let get_pci_info = load_opt_sym(&lib, b"nvmlDeviceGetPciInfo_v3\0")
                .or_else(|| load_opt_sym(&lib, b"nvmlDeviceGetPciInfo_v2\0"));
            let get_compute_running_processes =
                load_opt_sym::<FnDeviceGetRunningProcessesV2>(
                    &lib,
                    b"nvmlDeviceGetComputeRunningProcesses_v3\0",
                )
                .or_else(|| {
                    load_opt_sym::<FnDeviceGetRunningProcessesV2>(
                        &lib,
                        b"nvmlDeviceGetComputeRunningProcesses_v2\0",
                    )
                })
                .map(ProcessQuerySym::V2)
                .or_else(|| {
                    load_opt_sym::<FnDeviceGetRunningProcessesV1>(
                        &lib,
                        b"nvmlDeviceGetComputeRunningProcesses\0",
                    )
                    .map(ProcessQuerySym::V1)
                });
            let get_graphics_running_processes =
                load_opt_sym::<FnDeviceGetRunningProcessesV2>(
                    &lib,
                    b"nvmlDeviceGetGraphicsRunningProcesses_v3\0",
                )
                .or_else(|| {
                    load_opt_sym::<FnDeviceGetRunningProcessesV2>(
                        &lib,
                        b"nvmlDeviceGetGraphicsRunningProcesses_v2\0",
                    )
                })
                .map(ProcessQuerySym::V2)
                .or_else(|| {
                    load_opt_sym::<FnDeviceGetRunningProcessesV1>(
                        &lib,
                        b"nvmlDeviceGetGraphicsRunningProcesses\0",
                    )
                    .map(ProcessQuerySym::V1)
                });
            NvmlSymbols {
                shutdown,
                error_string,
                get_name: load_opt_sym(&lib, b"nvmlDeviceGetName\0"),
                get_pci_info,
                get_memory_info: load_opt_sym(&lib, b"nvmlDeviceGetMemoryInfo\0"),
                get_power_usage: load_nvml_sym(&lib, b"nvmlDeviceGetPowerUsage\0")?,
                get_enforced_power_limit: load_opt_sym(
                    &lib,
                    b"nvmlDeviceGetEnforcedPowerLimit\0",
                ),
                get_management_power_limit: load_opt_sym(
                    &lib,
                    b"nvmlDeviceGetPowerManagementLimit\0",
                ),
                get_default_power_limit: load_opt_sym(
                    &lib,
                    b"nvmlDeviceGetPowerManagementDefaultLimit\0",
                ),
                get_power_limit_constraints: load_opt_sym(
                    &lib,
                    b"nvmlDeviceGetPowerManagementLimitConstraints\0",
                ),
                set_power_limit: load_opt_sym(&lib, b"nvmlDeviceSetPowerManagementLimit\0"),
                get_temperature: load_nvml_sym(&lib, b"nvmlDeviceGetTemperature\0")?,
                get_clock_info: load_nvml_sym(&lib, b"nvmlDeviceGetClockInfo\0")?,
                get_max_clock: load_opt_sym(&lib, b"nvmlDeviceGetMaxClockInfo\0"),
                get_util_rates: load_nvml_sym(&lib, b"nvmlDeviceGetUtilizationRates\0")?,
                get_throttle_reasons,
                get_total_energy: load_opt_sym(&lib, b"nvmlDeviceGetTotalEnergyConsumption\0"),
                get_performance_state: load_opt_sym(&lib, b"nvmlDeviceGetPerformanceState\0"),
                get_pcie_link_gen: load_opt_sym(&lib, b"nvmlDeviceGetCurrPcieLinkGeneration\0"),
                get_pcie_link_width: load_opt_sym(&lib, b"nvmlDeviceGetCurrPcieLinkWidth\0"),
                get_pcie_throughput: load_opt_sym(&lib, b"nvmlDeviceGetPcieThroughput\0"),
                get_pcie_replay_counter: load_opt_sym(
                    &lib,
                    b"nvmlDeviceGetPcieReplayCounter\0",
                ),
                get_total_ecc_errors: load_opt_sym(&lib, b"nvmlDeviceGetTotalEccErrors\0"),
                get_violation_status: load_opt_sym(&lib, b"nvmlDeviceGetViolationStatus\0"),
                get_compute_running_processes,
                get_graphics_running_processes,
                get_process_utilization: load_opt_sym(
                    &lib,
                    b"nvmlDeviceGetProcessUtilization\0",
                ),
                system_get_driver_version: load_opt_sym(&lib, b"nvmlSystemGetDriverVersion\0"),
                system_get_nvml_version: load_opt_sym(&lib, b"nvmlSystemGetNVMLVersion\0"),
                get_compute_mode: load_opt_sym(&lib, b"nvmlDeviceGetComputeMode\0"),
                get_field_values: load_opt_sym(&lib, b"nvmlDeviceGetFieldValues\0"),
            }
        };

        let mut temp_slowdown_c = None;
        let mut temp_shutdown_c = None;
        // SAFETY: Optional queries for GPU slowdown and shutdown temperature thresholds.
        if let Some(get_thresh) = unsafe {
            load_opt_sym::<FnDeviceGetTemperatureThreshold>(
                &lib,
                b"nvmlDeviceGetTemperatureThreshold\0",
            )
        } {
            let mut slow: c_uint = 0;
            // SAFETY: `device` is valid and `slow` is writable.
            let rc_th =
                unsafe { get_thresh(device, NVML_TEMPERATURE_THRESHOLD_SLOWDOWN, &mut slow) };
            if rc_th == NVML_SUCCESS && (40..=125).contains(&slow) {
                temp_slowdown_c = Some(slow);
            }
            let mut shut: c_uint = 0;
            // SAFETY: `device` is valid and `shut` is writable.
            let rc_sh =
                unsafe { get_thresh(device, NVML_TEMPERATURE_THRESHOLD_SHUTDOWN, &mut shut) };
            if rc_sh == NVML_SUCCESS && (40..=135).contains(&shut) {
                temp_shutdown_c = Some(shut);
            }
        }

        let mut max_sm_clock_mhz = None;
        let mut max_mem_clock_mhz = None;
        if let Some(get_max_clk) = syms.get_max_clock {
            let mut sm_max: c_uint = 0;
            // SAFETY: `device` is valid and `sm_max` is writable.
            if unsafe { get_max_clk(device, NVML_CLOCK_SM, &mut sm_max) } == NVML_SUCCESS
                && sm_max > 0
            {
                max_sm_clock_mhz = Some(sm_max);
            }
            let mut mem_max: c_uint = 0;
            // SAFETY: `device` is valid and `mem_max` is writable.
            if unsafe { get_max_clk(device, NVML_CLOCK_MEM, &mut mem_max) } == NVML_SUCCESS
                && mem_max > 0
            {
                max_mem_clock_mhz = Some(mem_max);
            }
        }

        // Ownership of the `nvmlInit_v2` reference now transfers to `Self::drop`.
        init_guard.disarm();
        Ok(Self {
            _lib: lib,
            syms,
            device,
            device_index,
            temp_slowdown_c,
            temp_shutdown_c,
            max_sm_clock_mhz,
            max_mem_clock_mhz,
            origin: Instant::now(),
            original_power_limit_mw: Mutex::new(None),
            last_seen_process_util_ts: Mutex::new(0),
        })
    }

    /// Convenience constructor returning an `Arc<NvmlMonitor>` for [`super::PowerSampler`].
    pub fn new_shared(device_index: u32) -> Result<Arc<Self>> {
        Self::new(device_index).map(Arc::new)
    }

    /// Opens the NVML monitor matching `cuda_pci_bus_id` via [`normalize_pci_bus_id`].
    ///
    /// Falls back to `fallback_index` **only** when `cuda_pci_bus_id.trim().is_empty()`
    /// on a single-GPU/SoC host (`device_count == 1`). If `cuda_pci_bus_id` is non-empty and
    /// fails to match any NVML device, or if `cuda_pci_bus_id` is empty on a multi-GPU host,
    /// returns `Err(CoreWeirError::Nvml)` rather than attaching to the wrong physical GPU.
    pub fn open_matching_pci(cuda_pci_bus_id: &str, fallback_index: i32) -> Result<Arc<Self>> {
        let count = Self::device_count()?;
        if count == 0 {
            return Err(CoreWeirError::Nvml(
                "NVML initialized but reported 0 NVIDIA GPUs".to_string(),
            ));
        }

        let trimmed = cuda_pci_bus_id.trim();
        if trimmed.is_empty() {
            if count == 1 && fallback_index >= 0 && (fallback_index as u32) < count {
                return Self::new_shared(fallback_index as u32);
            }
            return Err(CoreWeirError::Nvml(format!(
                "Cannot resolve NVML device with empty PCI bus ID (nvml_count={count}, fallback_index={fallback_index})"
            )));
        }

        let target = normalize_pci_bus_id(trimmed).ok_or_else(|| {
            CoreWeirError::Nvml(format!(
                "Invalid CUDA PCI bus ID '{cuda_pci_bus_id}' for NVML matching"
            ))
        })?;

        for idx in 0..count {
            if let Ok(mon) = Self::new(idx) {
                if mon
                    .pci_bus_id()
                    .as_deref()
                    .is_some_and(|p| pci_bus_ids_match(p, &target))
                {
                    return Ok(Arc::new(mon));
                }
            }
        }

        Err(CoreWeirError::Nvml(format!(
            "No NVML GPU matched CUDA PCI bus ID '{cuda_pci_bus_id}' (normalized '{target}') across {count} NVML device(s)"
        )))
    }

    /// Device index this monitor is bound to.
    pub fn device_index(&self) -> u32 {
        self.device_index
    }

    /// Slowdown temperature threshold in degrees Celsius (`None` if unsupported).
    pub fn temp_slowdown_c(&self) -> Option<u32> {
        self.temp_slowdown_c
    }

    /// Shutdown temperature threshold in degrees Celsius (`None` if unsupported).
    pub fn temp_shutdown_c(&self) -> Option<u32> {
        self.temp_shutdown_c
    }

    /// Product name reported by `nvmlDeviceGetName`, if available.
    pub fn device_name(&self) -> Option<String> {
        let f = self.syms.get_name?;
        let mut buf = [0u8; 128];
        // SAFETY: `self.device` is valid and `buf` is a writable stack buffer of length 128.
        let rc = unsafe { f(self.device, buf.as_mut_ptr().cast::<c_char>(), buf.len() as c_uint) };
        if rc != NVML_SUCCESS {
            return None;
        }
        buf[buf.len() - 1] = 0;
        // SAFETY: `buf` is guaranteed NUL-terminated.
        let name = unsafe { CStr::from_ptr(buf.as_ptr().cast::<c_char>()) }
            .to_string_lossy()
            .trim()
            .to_string();
        if name.is_empty() {
            None
        } else {
            Some(name)
        }
    }

    /// PCI bus identifier reported by `nvmlDeviceGetPciInfo_v3` / `_v2`, if available.
    pub fn pci_bus_id(&self) -> Option<String> {
        let f = self.syms.get_pci_info?;
        let mut info = NvmlPciInfo::default();
        // SAFETY: `self.device` is valid and `info` matches `nvmlPciInfo_t`.
        let rc = unsafe { f(self.device, &mut info) };
        if rc != NVML_SUCCESS {
            return None;
        }
        info.bus_id[NVML_DEVICE_PCI_BUS_ID_BUFFER_SIZE - 1] = 0;
        if info.bus_id[0] != 0 {
            // SAFETY: `bus_id` is NUL-terminated above.
            let s = unsafe { CStr::from_ptr(info.bus_id.as_ptr()) }
                .to_string_lossy()
                .trim()
                .to_string();
            if !s.is_empty() {
                return Some(s);
            }
        }
        info.bus_id_legacy[NVML_DEVICE_PCI_BUS_ID_BUFFER_V2_SIZE - 1] = 0;
        if info.bus_id_legacy[0] != 0 {
            // SAFETY: `bus_id_legacy` is NUL-terminated above.
            let s = unsafe { CStr::from_ptr(info.bus_id_legacy.as_ptr()) }
                .to_string_lossy()
                .trim()
                .to_string();
            if !s.is_empty() {
                return Some(s);
            }
        }
        Some(format!(
            "{:08x}:{:02x}:{:02x}.0",
            info.domain, info.bus, info.device
        ))
    }

    fn read_memory_info(&self) -> Result<Option<NvmlMemory>> {
        let Some(f) = self.syms.get_memory_info else {
            return Ok(None);
        };
        let mut mem = NvmlMemory::default();
        // SAFETY: `self.device` is valid and `mem` matches `nvmlMemory_t`.
        let rc = unsafe { f(self.device, &mut mem) };
        self.classify_field_rc("nvmlDeviceGetMemoryInfo", rc, mem)
    }

    /// Total device memory in bytes reported by `nvmlDeviceGetMemoryInfo`, if available.
    pub fn memory_total_bytes(&self) -> Option<u64> {
        self.read_memory_info()
            .ok()
            .flatten()
            .filter(|m| m.total > 0)
            .map(|m| m.total)
    }

    fn read_power_mw_opt(&self, op: &str, sym: Option<FnDeviceGetPowerLimit>) -> Result<Option<c_uint>> {
        let Some(f) = sym else {
            return Ok(None);
        };
        let mut limit_mw: c_uint = 0;
        // SAFETY: `self.device` is valid and `limit_mw` is writable.
        let rc = unsafe { f(self.device, &mut limit_mw) };
        Ok(self.classify_field_rc(op, rc, limit_mw)?.filter(|&v| v > 0))
    }

    fn read_management_power_limit_mw(&self) -> Option<c_uint> {
        self.read_power_mw_opt(
            "nvmlDeviceGetPowerManagementLimit",
            self.syms.get_management_power_limit,
        )
        .ok()
        .flatten()
    }

    /// Current configured power management limit in Watts from
    /// `nvmlDeviceGetPowerManagementLimit` (distinct from the enforced limit), if available.
    pub fn power_management_limit_w(&self) -> Option<f64> {
        self.read_management_power_limit_mw()
            .map(|mw| f64::from(mw) / 1000.0)
    }

    /// Current enforced power limit in Watts from `nvmlDeviceGetEnforcedPowerLimit`, if available.
    pub fn enforced_power_limit_w(&self) -> Option<f64> {
        self.read_power_mw_opt(
            "nvmlDeviceGetEnforcedPowerLimit",
            self.syms.get_enforced_power_limit,
        )
        .ok()
        .flatten()
        .map(|mw| f64::from(mw) / 1000.0)
    }

    /// VBIOS default power management limit in Watts from
    /// `nvmlDeviceGetPowerManagementDefaultLimit`, if available.
    pub fn power_default_limit_w(&self) -> Option<f64> {
        self.read_power_mw_opt(
            "nvmlDeviceGetPowerManagementDefaultLimit",
            self.syms.get_default_power_limit,
        )
        .ok()
        .flatten()
        .map(|mw| f64::from(mw) / 1000.0)
    }

    /// Supported `(min_w, max_w)` power management limit bounds in Watts, if available.
    pub fn power_limit_bounds_w(&self) -> Result<Option<(f64, f64)>> {
        let Some(f) = self.syms.get_power_limit_constraints else {
            return Ok(None);
        };
        let mut min_mw: c_uint = 0;
        let mut max_mw: c_uint = 0;
        // SAFETY: `self.device` is valid and output pointers are writable.
        let rc = unsafe { f(self.device, &mut min_mw, &mut max_mw) };
        match self.classify_field_rc(
            "nvmlDeviceGetPowerManagementLimitConstraints",
            rc,
            (min_mw, max_mw),
        )? {
            Some((lo, hi)) if hi >= lo && hi > 0 => {
                Ok(Some((f64::from(lo) / 1000.0, f64::from(hi) / 1000.0)))
            }
            _ => Ok(None),
        }
    }

    /// Returns `true` iff dynamic NVML power limit setting is supported and has a verified
    /// management limit restore point.
    pub fn supports_power_cap(&self) -> bool {
        self.syms.set_power_limit.is_some()
            && self.power_limit_bounds_w().ok().flatten().is_some()
            && self.read_management_power_limit_mw().is_some()
    }

    /// Sets the NVML power management limit in Watts after validating hardware bounds.
    ///
    /// On the first successful change, records the prior `nvmlDeviceGetPowerManagementLimit`
    /// value and automatically restores it when `self` is dropped.
    ///
    /// Returns `Ok(true)` if the new limit was applied, `Ok(false)` cleanly when the
    /// driver lacks permission, does not support power capping, or omits the symbol,
    /// and `Err(CoreWeirError::Nvml)` on invalid arguments or unexpected NVML failures.
    pub fn set_power_limit_w(&self, watts: f64) -> Result<bool> {
        if !watts.is_finite() || watts <= 0.0 {
            return Err(CoreWeirError::Nvml(format!(
                "Power limit must be finite and positive, got {watts}"
            )));
        }
        if let Some((min_w, max_w)) = self.power_limit_bounds_w()? {
            if watts < min_w || watts > max_w {
                return Err(CoreWeirError::Nvml(format!(
                    "Requested power limit {watts:.2} W outside hardware bounds [{min_w:.2}, {max_w:.2}] W"
                )));
            }
        }
        let Some(f) = self.syms.set_power_limit else {
            return Ok(false);
        };
        let mw_f = (watts * 1000.0).round();
        if mw_f <= 0.0 || mw_f > f64::from(c_uint::MAX) {
            return Err(CoreWeirError::Nvml(format!(
                "Power limit {watts:.2} W out of milliwatt integer range"
            )));
        }
        let limit_mw = mw_f as c_uint;

        let mut orig_guard = self
            .original_power_limit_mw
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let pre_limit_mw = if orig_guard.is_none() {
            match self.read_management_power_limit_mw() {
                Some(orig) => Some(orig),
                // Never mutate hardware power limits without a verified restore point.
                None => return Ok(false),
            }
        } else {
            None
        };

        // SAFETY: `self.device` is a valid NVML handle and `limit_mw` is bounds-checked.
        let rc = unsafe { f(self.device, limit_mw) };
        if rc == NVML_SUCCESS {
            if orig_guard.is_none() {
                if let Some(orig) = pre_limit_mw {
                    *orig_guard = Some(orig);
                }
            }
            Ok(true)
        } else if matches!(
            rc,
            NVML_ERROR_NO_PERMISSION | NVML_ERROR_NOT_SUPPORTED | NVML_ERROR_FUNCTION_NOT_FOUND
        ) {
            Ok(false)
        } else {
            Err(CoreWeirError::Nvml(format!(
                "nvmlDeviceSetPowerManagementLimit({limit_mw} mW) failed ({rc}): {}",
                format_nvml_err(self.syms.error_string, rc)
            )))
        }
    }

    fn classify_field_rc<T>(&self, op: &str, rc: NvmlReturn, val: T) -> Result<Option<T>> {
        if rc == NVML_SUCCESS {
            Ok(Some(val))
        } else if matches!(
            rc,
            NVML_ERROR_NOT_SUPPORTED | NVML_ERROR_NO_PERMISSION | NVML_ERROR_FUNCTION_NOT_FOUND
        ) {
            Ok(None)
        } else {
            Err(CoreWeirError::Nvml(format!(
                "{op} failed ({rc}): {}",
                format_nvml_err(self.syms.error_string, rc)
            )))
        }
    }

    /// Reads the cumulative hardware energy counter in millijoules (`None` if unsupported).
    pub fn read_energy_mj(&self) -> Result<Option<u64>> {
        let Some(f) = self.syms.get_total_energy else {
            return Ok(None);
        };
        let mut energy: c_ulonglong = 0;
        // SAFETY: `self.device` is a valid NVML device handle.
        let rc = unsafe { f(self.device, &mut energy) };
        self.classify_field_rc("nvmlDeviceGetTotalEnergyConsumption", rc, energy)
    }

    fn query_process_list(
        &self,
        op: &str,
        sym: Option<ProcessQuerySym>,
    ) -> Result<Vec<(u32, Option<u64>)>> {
        let Some(sym) = sym else {
            return Ok(Vec::new());
        };

        let mut cap = 16usize;
        for _ in 0..4 {
            let mut count: c_uint = cap as c_uint;
            match sym {
                ProcessQuerySym::V2(f) => {
                    let mut buf = vec![NvmlProcessInfoV2::default(); cap];
                    // SAFETY: `self.device` is valid and `buf` has length `count`.
                    let rc = unsafe { f(self.device, &mut count, buf.as_mut_ptr()) };
                    if rc == NVML_SUCCESS {
                        let n = (count as usize).min(buf.len());
                        return Ok(buf[..n]
                            .iter()
                            .map(|p| (p.pid, decode_nvml_used_memory(p.used_gpu_memory)))
                            .collect());
                    } else if rc == NVML_ERROR_INSUFFICIENT_SIZE {
                        let needed = (count as usize)
                            .max(cap.saturating_mul(2))
                            .min(MAX_PROCESS_QUERY_ENTRIES);
                        if needed <= cap {
                            return Err(CoreWeirError::Nvml(format!(
                                "{op} requires >{MAX_PROCESS_QUERY_ENTRIES} entries (count={count})"
                            )));
                        }
                        cap = needed;
                    } else if matches!(
                        rc,
                        NVML_ERROR_NOT_SUPPORTED
                            | NVML_ERROR_NO_PERMISSION
                            | NVML_ERROR_FUNCTION_NOT_FOUND
                    ) {
                        return Ok(Vec::new());
                    } else {
                        return Err(CoreWeirError::Nvml(format!(
                            "{op} failed ({rc}): {}",
                            format_nvml_err(self.syms.error_string, rc)
                        )));
                    }
                }
                ProcessQuerySym::V1(f) => {
                    let mut buf = vec![NvmlProcessInfoV1::default(); cap];
                    // SAFETY: `self.device` is valid and `buf` has length `count`.
                    let rc = unsafe { f(self.device, &mut count, buf.as_mut_ptr()) };
                    if rc == NVML_SUCCESS {
                        let n = (count as usize).min(buf.len());
                        return Ok(buf[..n]
                            .iter()
                            .map(|p| (p.pid, decode_nvml_used_memory(p.used_gpu_memory)))
                            .collect());
                    } else if rc == NVML_ERROR_INSUFFICIENT_SIZE {
                        let needed = (count as usize)
                            .max(cap.saturating_mul(2))
                            .min(MAX_PROCESS_QUERY_ENTRIES);
                        if needed <= cap {
                            return Err(CoreWeirError::Nvml(format!(
                                "{op} requires >{MAX_PROCESS_QUERY_ENTRIES} entries (count={count})"
                            )));
                        }
                        cap = needed;
                    } else if matches!(
                        rc,
                        NVML_ERROR_NOT_SUPPORTED
                            | NVML_ERROR_NO_PERMISSION
                            | NVML_ERROR_FUNCTION_NOT_FOUND
                    ) {
                        return Ok(Vec::new());
                    } else {
                        return Err(CoreWeirError::Nvml(format!(
                            "{op} failed ({rc}): {}",
                            format_nvml_err(self.syms.error_string, rc)
                        )));
                    }
                }
            }
        }

        Err(CoreWeirError::Nvml(format!(
            "{op} failed after bounded retries (cap={MAX_PROCESS_QUERY_ENTRIES})"
        )))
    }

    fn read_instant_power_w(&self) -> Option<f64> {
        let f = self.syms.get_field_values?;
        let mut fv = NvmlFieldValue {
            field_id: NVML_FI_DEV_POWER_INSTANT,
            scope_id: 0, // GPU-only scope
            ..NvmlFieldValue::default()
        };
        // SAFETY: `self.device` is valid and `fv` is a 1-element writable `nvmlFieldValue_t`.
        let rc = unsafe { f(self.device, 1, &mut fv) };
        if rc != NVML_SUCCESS || fv.nvml_return != NVML_SUCCESS {
            return None;
        }
        // SAFETY: Reading union field matching NVML's reported `value_type`.
        let mw = unsafe {
            match fv.value_type {
                NVML_VALUE_TYPE_UNSIGNED_INT => f64::from(fv.value.ui_val),
                NVML_VALUE_TYPE_UNSIGNED_LONG => fv.value.ul_val as f64,
                NVML_VALUE_TYPE_UNSIGNED_LONG_LONG => fv.value.ull_val as f64,
                NVML_VALUE_TYPE_DOUBLE => fv.value.d_val,
                _ => return None,
            }
        };
        if mw.is_finite() && mw > 0.0 {
            Some(mw / 1000.0)
        } else {
            None
        }
    }

    fn query_process_utilization(&self) -> HashMap<u32, RawProcessUtil> {
        let mut out = HashMap::new();
        let Some(f) = self.syms.get_process_utilization else {
            return out;
        };

        let mut cursor = self
            .last_seen_process_util_ts
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let last_seen = *cursor;

        // Per `nvml.h`, query required sample count with NULL buffer first so large driver rings
        // never permanently wedge at a fixed small buffer size.
        let mut cap = 16usize;
        let mut probe_count: c_uint = 0;
        // SAFETY: NULL `utilization` with `probe_count == 0` queries required buffer capacity.
        let rc_probe = unsafe { f(self.device, std::ptr::null_mut(), &mut probe_count, last_seen) };
        if rc_probe == NVML_ERROR_INSUFFICIENT_SIZE && probe_count > 0 {
            cap = (probe_count as usize).min(MAX_PROCESS_UTIL_SAMPLES);
        } else if matches!(
            rc_probe,
            NVML_ERROR_NOT_FOUND
                | NVML_ERROR_NOT_SUPPORTED
                | NVML_ERROR_NO_PERMISSION
                | NVML_ERROR_FUNCTION_NOT_FOUND
        ) {
            return out;
        }

        for _ in 0..4 {
            let mut buf = vec![NvmlProcessUtilizationSample::default(); cap];
            let mut count: c_uint = cap as c_uint;
            // SAFETY: `self.device` is valid and `buf` has length `count`.
            let rc = unsafe { f(self.device, buf.as_mut_ptr(), &mut count, last_seen) };
            if rc == NVML_SUCCESS {
                let n = (count as usize).min(buf.len());
                let mut max_ts = last_seen;
                for sample in &buf[..n] {
                    max_ts = max_ts.max(sample.time_stamp);
                    let entry = RawProcessUtil {
                        time_stamp: sample.time_stamp,
                        sm_util_pct: (sample.sm_util <= 100).then_some(sample.sm_util),
                        mem_util_pct: (sample.mem_util <= 100).then_some(sample.mem_util),
                        enc_util_pct: (sample.enc_util <= 100).then_some(sample.enc_util),
                        dec_util_pct: (sample.dec_util <= 100).then_some(sample.dec_util),
                    };
                    out.entry(sample.pid)
                        .and_modify(|prev: &mut RawProcessUtil| {
                            if entry.time_stamp >= prev.time_stamp {
                                *prev = entry;
                            }
                        })
                        .or_insert(entry);
                }
                *cursor = (*cursor).max(max_ts);
                return out;
            } else if rc == NVML_ERROR_INSUFFICIENT_SIZE {
                let needed = (count as usize)
                    .max(cap.saturating_mul(2))
                    .min(MAX_PROCESS_UTIL_SAMPLES);
                if needed <= cap {
                    // Advance cursor past an overflowing initial backlog so subsequent polls recover.
                    if let Ok(dur) = SystemTime::now().duration_since(UNIX_EPOCH) {
                        *cursor = (*cursor).max(dur.as_micros() as u64);
                    }
                    return out;
                }
                cap = needed;
            } else {
                return out;
            }
        }

        out
    }

    /// Queries active compute and graphics GPU processes and enriches them with recent NVML
    /// per-process SM/memory/encoder/decoder utilization when available.
    pub fn running_processes(&self) -> Result<Vec<GpuProcessInfo>> {
        let compute = self.query_process_list(
            "nvmlDeviceGetComputeRunningProcesses",
            self.syms.get_compute_running_processes,
        )?;
        let graphics = self.query_process_list(
            "nvmlDeviceGetGraphicsRunningProcesses",
            self.syms.get_graphics_running_processes,
        )?;
        let util = self.query_process_utilization();
        Ok(merge_gpu_processes(&compute, &graphics, &util))
    }

    /// Queries NVML driver version, NVML library version, and device compute mode.
    pub fn system_info(&self) -> NvmlSystemInfo {
        let read_version_str = |sym: Option<FnSystemGetVersion>| -> Option<String> {
            let f = sym?;
            let mut buf = [0u8; NVML_SYSTEM_VERSION_BUFFER_SIZE];
            // SAFETY: `buf` is a stack-allocated writable buffer of length 80.
            let rc = unsafe { f(buf.as_mut_ptr().cast::<c_char>(), buf.len() as c_uint) };
            if rc != NVML_SUCCESS {
                return None;
            }
            buf[buf.len() - 1] = 0;
            // SAFETY: `buf` is guaranteed NUL-terminated.
            let s = unsafe { CStr::from_ptr(buf.as_ptr().cast::<c_char>()) }
                .to_string_lossy()
                .trim()
                .to_string();
            if s.is_empty() {
                None
            } else {
                Some(s)
            }
        };

        let driver_version = read_version_str(self.syms.system_get_driver_version);
        let nvml_version = read_version_str(self.syms.system_get_nvml_version);
        let compute_mode = self.syms.get_compute_mode.and_then(|f| {
            let mut mode: c_uint = 0;
            // SAFETY: `self.device` is valid and `mode` is writable.
            let rc = unsafe { f(self.device, &mut mode) };
            if rc != NVML_SUCCESS {
                return None;
            }
            Some(match mode {
                0 => "Default".to_string(),
                1 => "ExclusiveThread".to_string(),
                2 => "Prohibited".to_string(),
                3 => "ExclusiveProcess".to_string(),
                other => format!("Unknown({other})"),
            })
        });

        NvmlSystemInfo {
            driver_version,
            nvml_version,
            compute_mode,
        }
    }

    /// Captures a single live NVML [`GpuSnapshot`].
    pub fn snapshot(&self) -> Result<GpuSnapshot> {
        // Read instantaneous power (preferred over 1-second sliding average on Ampere+/Ada/Blackwell),
        // hardware energy counter, and sample timestamp together to avoid multi-ioctl skew.
        let power_w = match self.read_instant_power_w() {
            Some(w) => Some(w),
            None => {
                let mut pwr_mw: c_uint = 0;
                // SAFETY: Valid NVML device handle and output pointer.
                let rc_pwr = unsafe { (self.syms.get_power_usage)(self.device, &mut pwr_mw) };
                self.classify_field_rc(
                    "nvmlDeviceGetPowerUsage",
                    rc_pwr,
                    f64::from(pwr_mw) / 1000.0,
                )?
            }
        };
        let energy_mj = self.read_energy_mj()?;
        let timestamp_s = self.origin.elapsed().as_secs_f64();

        let mgmt_mw = self.read_power_mw_opt(
            "nvmlDeviceGetPowerManagementLimit",
            self.syms.get_management_power_limit,
        )?;
        let enforced_mw = self.read_power_mw_opt(
            "nvmlDeviceGetEnforcedPowerLimit",
            self.syms.get_enforced_power_limit,
        )?;
        let default_mw = self.read_power_mw_opt(
            "nvmlDeviceGetPowerManagementDefaultLimit",
            self.syms.get_default_power_limit,
        )?;
        let power_management_limit_w = mgmt_mw.map(|mw| f64::from(mw) / 1000.0);
        let power_default_limit_w = default_mw.map(|mw| f64::from(mw) / 1000.0);
        let power_limit_w = power_management_limit_w
            .or_else(|| enforced_mw.map(|mw| f64::from(mw) / 1000.0));

        let mut temp_raw: c_uint = 0;
        // SAFETY: Valid NVML device handle and output pointer.
        let rc_temp = unsafe {
            (self.syms.get_temperature)(self.device, NVML_TEMPERATURE_GPU, &mut temp_raw)
        };
        let temp_c = self.classify_field_rc("nvmlDeviceGetTemperature", rc_temp, temp_raw)?;

        let mut sm_raw: c_uint = 0;
        // SAFETY: Valid NVML device handle and output pointer.
        let rc_sm =
            unsafe { (self.syms.get_clock_info)(self.device, NVML_CLOCK_SM, &mut sm_raw) };
        let sm_clock_mhz =
            self.classify_field_rc("nvmlDeviceGetClockInfo(SM)", rc_sm, sm_raw)?;

        let mut mem_raw: c_uint = 0;
        // SAFETY: Valid NVML device handle and output pointer.
        let rc_mem =
            unsafe { (self.syms.get_clock_info)(self.device, NVML_CLOCK_MEM, &mut mem_raw) };
        let mem_clock_mhz =
            self.classify_field_rc("nvmlDeviceGetClockInfo(MEM)", rc_mem, mem_raw)?;

        let mut util = NvmlUtilization::default();
        // SAFETY: Valid NVML device handle and output struct pointer.
        let rc_util = unsafe { (self.syms.get_util_rates)(self.device, &mut util) };
        let util_opt =
            self.classify_field_rc("nvmlDeviceGetUtilizationRates", rc_util, util)?;

        let mem_info = self.read_memory_info()?;

        let pstate = if let Some(f) = self.syms.get_performance_state {
            let mut ps: c_uint = 0;
            // SAFETY: Valid NVML device handle and output pointer.
            let rc = unsafe { f(self.device, &mut ps) };
            self.classify_field_rc("nvmlDeviceGetPerformanceState", rc, ps)?
        } else {
            None
        };

        let pcie_link_gen = if let Some(f) = self.syms.get_pcie_link_gen {
            let mut gen: c_uint = 0;
            // SAFETY: Valid NVML device handle and output pointer.
            let rc = unsafe { f(self.device, &mut gen) };
            self.classify_field_rc("nvmlDeviceGetCurrPcieLinkGeneration", rc, gen)?
        } else {
            None
        };

        let pcie_link_width = if let Some(f) = self.syms.get_pcie_link_width {
            let mut width: c_uint = 0;
            // SAFETY: Valid NVML device handle and output pointer.
            let rc = unsafe { f(self.device, &mut width) };
            self.classify_field_rc("nvmlDeviceGetCurrPcieLinkWidth", rc, width)?
        } else {
            None
        };

        let pcie_tx_kbps = if let Some(f) = self.syms.get_pcie_throughput {
            let mut tx: c_uint = 0;
            // SAFETY: Valid NVML device handle and output pointer.
            let rc = unsafe { f(self.device, NVML_PCIE_UTIL_TX_BYTES, &mut tx) };
            self.classify_field_rc("nvmlDeviceGetPcieThroughput(TX)", rc, tx)?
        } else {
            None
        };

        let pcie_rx_kbps = if let Some(f) = self.syms.get_pcie_throughput {
            let mut rx: c_uint = 0;
            // SAFETY: Valid NVML device handle and output pointer.
            let rc = unsafe { f(self.device, NVML_PCIE_UTIL_RX_BYTES, &mut rx) };
            self.classify_field_rc("nvmlDeviceGetPcieThroughput(RX)", rc, rx)?
        } else {
            None
        };

        let pcie_replay_count = if let Some(f) = self.syms.get_pcie_replay_counter {
            let mut replays: c_uint = 0;
            // SAFETY: Valid NVML device handle and output pointer.
            let rc = unsafe { f(self.device, &mut replays) };
            self.classify_field_rc("nvmlDeviceGetPcieReplayCounter", rc, u64::from(replays))?
        } else {
            None
        };

        let ecc_corrected_total = if let Some(f) = self.syms.get_total_ecc_errors {
            let mut ecc: c_ulonglong = 0;
            // SAFETY: Valid NVML device handle and output pointer.
            let rc = unsafe {
                f(
                    self.device,
                    NVML_MEMORY_ERROR_TYPE_CORRECTED,
                    NVML_AGGREGATE_ECC,
                    &mut ecc,
                )
            };
            self.classify_field_rc("nvmlDeviceGetTotalEccErrors(CORRECTED)", rc, ecc)?
        } else {
            None
        };

        let ecc_uncorrected_total = if let Some(f) = self.syms.get_total_ecc_errors {
            let mut ecc: c_ulonglong = 0;
            // SAFETY: Valid NVML device handle and output pointer.
            let rc = unsafe {
                f(
                    self.device,
                    NVML_MEMORY_ERROR_TYPE_UNCORRECTED,
                    NVML_AGGREGATE_ECC,
                    &mut ecc,
                )
            };
            self.classify_field_rc("nvmlDeviceGetTotalEccErrors(UNCORRECTED)", rc, ecc)?
        } else {
            None
        };

        let power_violation_ns = if let Some(f) = self.syms.get_violation_status {
            let mut viol = NvmlViolationTime::default();
            // SAFETY: Valid NVML device handle and output struct pointer.
            let rc = unsafe { f(self.device, NVML_PERF_POLICY_POWER, &mut viol) };
            self.classify_field_rc(
                "nvmlDeviceGetViolationStatus(POWER)",
                rc,
                viol.violation_time,
            )?
        } else {
            None
        };

        let thermal_violation_ns = if let Some(f) = self.syms.get_violation_status {
            let mut viol = NvmlViolationTime::default();
            // SAFETY: Valid NVML device handle and output struct pointer.
            let rc = unsafe { f(self.device, NVML_PERF_POLICY_THERMAL, &mut viol) };
            self.classify_field_rc(
                "nvmlDeviceGetViolationStatus(THERMAL)",
                rc,
                viol.violation_time,
            )?
        } else {
            None
        };

        let throttle_mask = if let Some(f) = self.syms.get_throttle_reasons {
            let mut reasons: c_ulonglong = 0;
            // SAFETY: Valid NVML device handle and output pointer.
            let rc = unsafe { f(self.device, &mut reasons) };
            self.classify_field_rc("nvmlDeviceGetCurrentClocksEventReasons", rc, reasons)?
        } else {
            None
        };

        let throttle_labels = throttle_mask
            .map(decode_throttle_reasons)
            .unwrap_or_default();

        Ok(GpuSnapshot {
            timestamp_s,
            power_w,
            power_limit_w,
            power_management_limit_w,
            power_default_limit_w,
            temp_c,
            temp_slowdown_c: self.temp_slowdown_c,
            temp_shutdown_c: self.temp_shutdown_c,
            sm_clock_mhz,
            mem_clock_mhz,
            max_sm_clock_mhz: self.max_sm_clock_mhz,
            max_mem_clock_mhz: self.max_mem_clock_mhz,
            gpu_util_pct: util_opt.map(|u| u.gpu),
            mem_util_pct: util_opt.map(|u| u.memory),
            mem_used_bytes: mem_info.map(|m| m.used),
            mem_free_bytes: mem_info.map(|m| m.free),
            pstate,
            pcie_link_gen,
            pcie_link_width,
            pcie_tx_kbps,
            pcie_rx_kbps,
            pcie_replay_count,
            ecc_corrected_total,
            ecc_uncorrected_total,
            power_violation_ns,
            thermal_violation_ns,
            throttle_mask,
            throttle_labels,
            energy_mj,
        })
    }
}

impl Drop for NvmlMonitor {
    fn drop(&mut self) {
        if let Some(orig_mw) = *self
            .original_power_limit_mw
            .lock()
            .unwrap_or_else(|e| e.into_inner())
        {
            if let Some(set_fn) = self.syms.set_power_limit {
                // SAFETY: Restores the original management power limit before NVML teardown.
                unsafe {
                    let _ = set_fn(self.device, orig_mw);
                }
            }
        }
        // SAFETY: Paired once with successful `nvmlInit_v2` in `NvmlMonitor::new`.
        unsafe {
            let _ = (self.syms.shutdown)();
        }
    }
}

fn format_nvml_err(error_string: Option<FnErrorString>, rc: NvmlReturn) -> String {
    if let Some(f) = error_string {
        // SAFETY: `nvmlErrorString` returns a static NUL-terminated string.
        let ptr = unsafe { f(rc) };
        if !ptr.is_null() {
            // SAFETY: Pointer returned by NVML is valid and NUL-terminated.
            return unsafe { CStr::from_ptr(ptr) }
                .to_string_lossy()
                .into_owned();
        }
    }
    format!("NVML error code {rc}")
}
