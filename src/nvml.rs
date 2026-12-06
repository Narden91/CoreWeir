//! Live NVIDIA NVML telemetry via `libloading` (`nvml.dll`).
//!
//! Explicitly checks every NVML return code: fatal initialization and handle
//! errors propagate as [`CoreWeirError::Nvml`], while unsupported per-field
//! queries (`NVML_ERROR_NOT_SUPPORTED`) yield `None` rather than silent zeros.
//! `PowerSampler` uses a pre-allocated sample buffer, a `Condvar` wakeup for
//! immediate teardown, `Instant`-weighted trapezoidal integration, and a
//! `wrapping_sub` plausibility guard for the hardware energy counter.

use std::ffi::{c_char, c_uint, c_ulonglong, c_void, CStr};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use libloading::{Library, Symbol};
use serde::{Deserialize, Serialize};

use crate::error::{CoreWeirError, Result};

const NVML_SUCCESS: c_uint = 0;
const NVML_ERROR_NOT_SUPPORTED: c_uint = 3;
const NVML_ERROR_NO_PERMISSION: c_uint = 4;
const NVML_ERROR_FUNCTION_NOT_FOUND: c_uint = 13;

const NVML_TEMPERATURE_GPU: c_uint = 0;
const NVML_TEMPERATURE_THRESHOLD_SLOWDOWN: c_uint = 1;
const NVML_CLOCK_SM: c_uint = 1;
const NVML_CLOCK_MEM: c_uint = 2;

/// Bitmask for software or hardware thermal slowdown.
pub const THERMAL_THROTTLE_MASK: u64 = 0x20 | 0x40;
/// Bitmask for software power cap or hardware power brake.
pub const POWER_THROTTLE_MASK: u64 = 0x04 | 0x80;
/// Bitmask for hardware slowdown.
pub const HW_SLOWDOWN_MASK: u64 = 0x08;

const THROTTLE_REASONS: &[(u64, &str)] = &[
    (0x0000_0000_0000_0001, "gpu_idle"),
    (0x0000_0000_0000_0002, "app_clocks"),
    (0x0000_0000_0000_0004, "sw_power_cap"),
    (0x0000_0000_0000_0008, "hw_slowdown"),
    (0x0000_0000_0000_0010, "sync_boost"),
    (0x0000_0000_0000_0020, "sw_thermal_slowdown"),
    (0x0000_0000_0000_0040, "hw_thermal_slowdown"),
    (0x0000_0000_0000_0080, "hw_power_brake"),
    (0x0000_0000_0000_0100, "display_clock"),
];

#[repr(C)]
#[derive(Default, Copy, Clone)]
struct NvmlUtilization {
    gpu: c_uint,
    memory: c_uint,
}

type NvmlDevice = *mut c_void;
type NvmlReturn = c_uint;

type FnInitV2 = unsafe extern "C" fn() -> NvmlReturn;
type FnShutdown = unsafe extern "C" fn() -> NvmlReturn;
type FnErrorString = unsafe extern "C" fn(NvmlReturn) -> *const c_char;
type FnDeviceGetHandleByIndexV2 = unsafe extern "C" fn(c_uint, *mut NvmlDevice) -> NvmlReturn;
type FnDeviceGetPowerUsage = unsafe extern "C" fn(NvmlDevice, *mut c_uint) -> NvmlReturn;
type FnDeviceGetPowerLimit = unsafe extern "C" fn(NvmlDevice, *mut c_uint) -> NvmlReturn;
type FnDeviceGetTemperature = unsafe extern "C" fn(NvmlDevice, c_uint, *mut c_uint) -> NvmlReturn;
type FnDeviceGetTemperatureThreshold =
    unsafe extern "C" fn(NvmlDevice, c_uint, *mut c_uint) -> NvmlReturn;
type FnDeviceGetClockInfo = unsafe extern "C" fn(NvmlDevice, c_uint, *mut c_uint) -> NvmlReturn;
type FnDeviceGetUtilizationRates =
    unsafe extern "C" fn(NvmlDevice, *mut NvmlUtilization) -> NvmlReturn;
type FnDeviceGetThrottleReasons =
    unsafe extern "C" fn(NvmlDevice, *mut c_ulonglong) -> NvmlReturn;
type FnDeviceGetTotalEnergy = unsafe extern "C" fn(NvmlDevice, *mut c_ulonglong) -> NvmlReturn;

/// Decodes an NVML clock event / throttle bitmask into human-readable labels.
pub fn decode_throttle_reasons(mask: u64) -> Vec<String> {
    THROTTLE_REASONS
        .iter()
        .filter(|(bit, _)| (mask & *bit) != 0)
        .map(|(_, label)| (*label).to_string())
        .collect()
}

/// Instantaneous GPU telemetry sample from NVML.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GpuSnapshot {
    /// Seconds elapsed since monitor creation (or synthetic origin).
    pub timestamp_s: f64,
    /// Instantaneous board power draw in Watts (`None` if unsupported).
    pub power_w: Option<f64>,
    /// Enforced or management power limit in Watts (`None` if unsupported).
    pub power_limit_w: Option<f64>,
    /// Core GPU temperature in degrees Celsius (`None` if unsupported).
    pub temp_c: Option<u32>,
    /// Thermal slowdown threshold in degrees Celsius.
    pub temp_slowdown_c: u32,
    /// Current SM clock in MHz (`None` if unsupported).
    pub sm_clock_mhz: Option<u32>,
    /// Current memory clock in MHz (`None` if unsupported).
    pub mem_clock_mhz: Option<u32>,
    /// GPU compute utilization percentage (`None` if unsupported).
    pub gpu_util_pct: Option<u32>,
    /// Memory controller utilization percentage (`None` if unsupported).
    pub mem_util_pct: Option<u32>,
    /// Raw NVML clock throttle / event bitmask (`None` if unsupported).
    pub throttle_mask: Option<u64>,
    /// Decoded throttle labels.
    pub throttle_labels: Vec<String>,
    /// Cumulative hardware energy counter in millijoules (`None` if unsupported).
    pub energy_mj: Option<u64>,
}

impl GpuSnapshot {
    /// Constructs a deterministic synthetic snapshot for unit tests and offline policy verification.
    pub fn synthetic(
        temp_c: u32,
        temp_slowdown_c: u32,
        mem_util_pct: u32,
        throttle_mask: u64,
    ) -> Self {
        Self {
            timestamp_s: 0.0,
            power_w: Some(50.0),
            power_limit_w: Some(55.0),
            temp_c: Some(temp_c),
            temp_slowdown_c,
            sm_clock_mhz: Some(1000),
            mem_clock_mhz: Some(10000),
            gpu_util_pct: Some(95),
            mem_util_pct: Some(mem_util_pct),
            throttle_mask: Some(throttle_mask),
            throttle_labels: decode_throttle_reasons(throttle_mask),
            energy_mj: None,
        }
    }

    /// Degrees Celsius below the thermal slowdown threshold.
    pub fn thermal_headroom_c(&self) -> Option<f64> {
        self.temp_c
            .map(|t| f64::from(self.temp_slowdown_c.saturating_sub(t)))
    }

    /// Returns `true` if either software or hardware thermal slowdown is active.
    pub fn is_thermal_throttled(&self) -> bool {
        self.throttle_mask
            .is_some_and(|m| (m & THERMAL_THROTTLE_MASK) != 0)
    }

    /// Returns `true` if either software power cap or hardware power brake is active.
    pub fn is_power_throttled(&self) -> bool {
        self.throttle_mask
            .is_some_and(|m| (m & POWER_THROTTLE_MASK) != 0)
    }

    /// Instantaneous thermal/clock health score in `[0, 100]` (`None` if temperature unavailable).
    pub fn soh_score(&self) -> Option<f64> {
        let headroom = self.thermal_headroom_c()?;
        let headroom_frac = (headroom / 15.0).min(1.0);
        let mut score = 60.0 + 40.0 * headroom_frac;
        if self.is_thermal_throttled() {
            score -= 20.0;
        }
        if self
            .throttle_mask
            .is_some_and(|m| (m & HW_SLOWDOWN_MASK) != 0)
        {
            score -= 15.0;
        }
        Some(score.clamp(0.0, 100.0))
    }
}

/// Aggregated telemetry and energy metrics over a timed [`PowerSampler`] window.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EnergyWindow {
    /// Elapsed wall-clock duration in seconds.
    pub duration_s: f64,
    /// Selected energy measurement in Joules (`hw_energy_j` when valid and `>= 1.0 s`, else `trap_energy_j`).
    pub energy_j: f64,
    /// Hardware NVML energy counter delta in Joules if valid and plausible.
    pub hw_energy_j: Option<f64>,
    /// Whether the hardware energy delta passed wraparound and plausibility checks.
    pub hw_energy_valid: bool,
    /// `Instant`-weighted trapezoidal power integral in Joules.
    pub trap_energy_j: f64,
    /// Mean power draw in Watts (`energy_j / duration_s`).
    pub mean_power_w: f64,
    /// Peak observed power sample in Watts.
    pub peak_power_w: f64,
    /// Time-weighted mean GPU temperature in degrees Celsius.
    pub mean_temp_c: f64,
    /// Maximum observed GPU temperature in degrees Celsius.
    pub max_temp_c: u32,
    /// Time-weighted mean SM clock in MHz.
    pub mean_sm_clock_mhz: f64,
    /// Time-weighted mean GPU utilization percentage.
    pub mean_gpu_util_pct: f64,
    /// Time-weighted mean memory controller utilization percentage.
    pub mean_mem_util_pct: f64,
    /// Fraction of samples exhibiting thermal throttling.
    pub thermal_throttle_frac: f64,
    /// Fraction of samples exhibiting power throttling.
    pub power_throttle_frac: f64,
    /// Total NVML snapshots collected in the window.
    pub samples: usize,
    /// Energy source identifier (`"nvml_hardware_counter"` or `"nvml_power_trapezoid"`).
    pub energy_source: String,
}

struct NvmlSymbols {
    shutdown: FnShutdown,
    error_string: Option<FnErrorString>,
    get_power_usage: FnDeviceGetPowerUsage,
    get_power_limit: Option<FnDeviceGetPowerLimit>,
    get_temperature: FnDeviceGetTemperature,
    get_sm_clock: FnDeviceGetClockInfo,
    get_mem_clock: FnDeviceGetClockInfo,
    get_util_rates: FnDeviceGetUtilizationRates,
    get_throttle_reasons: Option<FnDeviceGetThrottleReasons>,
    get_total_energy: Option<FnDeviceGetTotalEnergy>,
}

/// Thread-safe RAII NVML reader for a single NVIDIA GPU via `nvml.dll`.
pub struct NvmlMonitor {
    _lib: Library,
    syms: NvmlSymbols,
    device: NvmlDevice,
    device_index: u32,
    temp_slowdown_c: u32,
    origin: Instant,
}

// SAFETY: NVML device handles and read-only query functions are thread-safe after `nvmlInit_v2`.
unsafe impl Send for NvmlMonitor {}
// SAFETY: Shared immutable access to `NvmlMonitor` issues thread-safe NVML device queries.
unsafe impl Sync for NvmlMonitor {}

fn load_nvml_library() -> Result<Library> {
    const CANDIDATES: &[&str] = &[
        "nvml.dll",
        r"C:\Windows\System32\nvml.dll",
        r"C:\Program Files\NVIDIA Corporation\NVSMI\nvml.dll",
    ];
    let mut last_err = String::new();
    for path in CANDIDATES {
        // SAFETY: Loading the system NVIDIA Management Library DLL from known paths.
        match unsafe { Library::new(*path) } {
            Ok(lib) => return Ok(lib),
            Err(err) => {
                last_err = err.to_string();
            }
        }
    }
    Err(CoreWeirError::Nvml(format!(
        "nvml.dll not found or failed to load: {last_err}"
    )))
}

unsafe fn load_sym<T: Copy>(lib: &Library, name: &[u8]) -> Result<T> {
    let sym: Symbol<'_, T> = lib.get(name).map_err(|e| {
        CoreWeirError::Nvml(format!(
            "Missing NVML symbol {}: {e}",
            String::from_utf8_lossy(name)
        ))
    })?;
    Ok(*sym)
}

unsafe fn load_opt_sym<T: Copy>(lib: &Library, name: &[u8]) -> Option<T> {
    lib.get::<T>(name).ok().map(|s| *s)
}

impl NvmlMonitor {
    /// Initializes NVML and opens a handle for `device_index`.
    pub fn new(device_index: u32) -> Result<Self> {
        let lib = load_nvml_library()?;

        // SAFETY: Resolving standard NVML C ABI entry points from loaded nvml.dll.
        let (init_v2, shutdown, error_string, get_handle): (
            FnInitV2,
            FnShutdown,
            Option<FnErrorString>,
            FnDeviceGetHandleByIndexV2,
        ) = unsafe {
            (
                load_sym(&lib, b"nvmlInit_v2\0")?,
                load_sym(&lib, b"nvmlShutdown\0")?,
                load_opt_sym(&lib, b"nvmlErrorString\0"),
                load_sym(&lib, b"nvmlDeviceGetHandleByIndex_v2\0")?,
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

        let mut device: NvmlDevice = std::ptr::null_mut();
        // SAFETY: `device` is a valid mutable pointer for the output NVML handle.
        let rc_handle = unsafe { get_handle(device_index, &mut device) };
        if rc_handle != NVML_SUCCESS || device.is_null() {
            // SAFETY: Balance successful `nvmlInit_v2` before returning error.
            unsafe {
                let _ = shutdown();
            }
            return Err(CoreWeirError::Nvml(format!(
                "nvmlDeviceGetHandleByIndex_v2({device_index}) failed ({rc_handle}): {}",
                format_nvml_err(error_string, rc_handle)
            )));
        }

        // SAFETY: Resolving telemetry query symbols from the same loaded `lib`.
        let syms = unsafe {
            let get_power_limit = load_opt_sym(&lib, b"nvmlDeviceGetEnforcedPowerLimit\0")
                .or_else(|| load_opt_sym(&lib, b"nvmlDeviceGetPowerManagementLimit\0"));
            let get_throttle_reasons =
                load_opt_sym(&lib, b"nvmlDeviceGetCurrentClocksEventReasons\0")
                    .or_else(|| load_opt_sym(&lib, b"nvmlDeviceGetCurrentClocksThrottleReasons\0"));
            NvmlSymbols {
                shutdown,
                error_string,
                get_power_usage: load_sym(&lib, b"nvmlDeviceGetPowerUsage\0")?,
                get_power_limit,
                get_temperature: load_sym(&lib, b"nvmlDeviceGetTemperature\0")?,
                get_sm_clock: load_sym(&lib, b"nvmlDeviceGetClockInfo\0")?,
                get_mem_clock: load_sym(&lib, b"nvmlDeviceGetClockInfo\0")?,
                get_util_rates: load_sym(&lib, b"nvmlDeviceGetUtilizationRates\0")?,
                get_throttle_reasons,
                get_total_energy: load_opt_sym(&lib, b"nvmlDeviceGetTotalEnergyConsumption\0"),
            }
        };

        let mut temp_slowdown_c = 87u32;
        // SAFETY: Optional query for GPU slowdown temperature threshold.
        if let Some(get_thresh) =
            unsafe { load_opt_sym::<FnDeviceGetTemperatureThreshold>(&lib, b"nvmlDeviceGetTemperatureThreshold\0") }
        {
            let mut thresh: c_uint = 0;
            // SAFETY: `device` is valid and `thresh` is writable.
            let rc_th = unsafe { get_thresh(device, NVML_TEMPERATURE_THRESHOLD_SLOWDOWN, &mut thresh) };
            if rc_th == NVML_SUCCESS && (50..=115).contains(&thresh) {
                temp_slowdown_c = thresh;
            }
        }

        Ok(Self {
            _lib: lib,
            syms,
            device,
            device_index,
            temp_slowdown_c,
            origin: Instant::now(),
        })
    }

    /// Convenience constructor returning an `Arc<NvmlMonitor>` for [`PowerSampler`].
    pub fn new_shared(device_index: u32) -> Result<Arc<Self>> {
        Self::new(device_index).map(Arc::new)
    }

    /// Device index this monitor is bound to.
    pub fn device_index(&self) -> u32 {
        self.device_index
    }

    /// Slowdown temperature threshold in degrees Celsius.
    pub fn temp_slowdown_c(&self) -> u32 {
        self.temp_slowdown_c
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

    /// Captures a single live NVML [`GpuSnapshot`].
    pub fn snapshot(&self) -> Result<GpuSnapshot> {
        let mut pwr_mw: c_uint = 0;
        // SAFETY: Valid NVML device handle and output pointer.
        let rc_pwr = unsafe { (self.syms.get_power_usage)(self.device, &mut pwr_mw) };
        let power_w = self
            .classify_field_rc("nvmlDeviceGetPowerUsage", rc_pwr, f64::from(pwr_mw) / 1000.0)?;

        let power_limit_w = if let Some(f) = self.syms.get_power_limit {
            let mut limit_mw: c_uint = 0;
            // SAFETY: Valid NVML device handle and output pointer.
            let rc = unsafe { f(self.device, &mut limit_mw) };
            self.classify_field_rc("nvmlDeviceGetPowerLimit", rc, f64::from(limit_mw) / 1000.0)?
        } else {
            None
        };

        let mut temp_raw: c_uint = 0;
        // SAFETY: Valid NVML device handle and output pointer.
        let rc_temp =
            unsafe { (self.syms.get_temperature)(self.device, NVML_TEMPERATURE_GPU, &mut temp_raw) };
        let temp_c = self.classify_field_rc("nvmlDeviceGetTemperature", rc_temp, temp_raw)?;

        let mut sm_raw: c_uint = 0;
        // SAFETY: Valid NVML device handle and output pointer.
        let rc_sm = unsafe { (self.syms.get_sm_clock)(self.device, NVML_CLOCK_SM, &mut sm_raw) };
        let sm_clock_mhz =
            self.classify_field_rc("nvmlDeviceGetClockInfo(SM)", rc_sm, sm_raw)?;

        let mut mem_raw: c_uint = 0;
        // SAFETY: Valid NVML device handle and output pointer.
        let rc_mem =
            unsafe { (self.syms.get_mem_clock)(self.device, NVML_CLOCK_MEM, &mut mem_raw) };
        let mem_clock_mhz =
            self.classify_field_rc("nvmlDeviceGetClockInfo(MEM)", rc_mem, mem_raw)?;

        let mut util = NvmlUtilization::default();
        // SAFETY: Valid NVML device handle and output struct pointer.
        let rc_util = unsafe { (self.syms.get_util_rates)(self.device, &mut util) };
        let util_opt = self.classify_field_rc("nvmlDeviceGetUtilizationRates", rc_util, util)?;

        let throttle_mask = if let Some(f) = self.syms.get_throttle_reasons {
            let mut reasons: c_ulonglong = 0;
            // SAFETY: Valid NVML device handle and output pointer.
            let rc = unsafe { f(self.device, &mut reasons) };
            self.classify_field_rc("nvmlDeviceGetCurrentClocksEventReasons", rc, reasons)?
        } else {
            None
        };

        let energy_mj = self.read_energy_mj()?;
        let throttle_labels = throttle_mask
            .map(decode_throttle_reasons)
            .unwrap_or_default();

        Ok(GpuSnapshot {
            timestamp_s: self.origin.elapsed().as_secs_f64(),
            power_w,
            power_limit_w,
            temp_c,
            temp_slowdown_c: self.temp_slowdown_c,
            sm_clock_mhz,
            mem_clock_mhz,
            gpu_util_pct: util_opt.map(|u| u.gpu),
            mem_util_pct: util_opt.map(|u| u.memory),
            throttle_mask,
            throttle_labels,
            energy_mj,
        })
    }
}

impl Drop for NvmlMonitor {
    fn drop(&mut self) {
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

struct SamplerState {
    samples: Vec<GpuSnapshot>,
    first_error: Option<CoreWeirError>,
}

/// Background telemetry sampler with pre-allocated storage and `Condvar` teardown.
pub struct PowerSampler {
    monitor: Arc<NvmlMonitor>,
    stop_signal: Arc<(Mutex<bool>, Condvar)>,
    state: Arc<Mutex<SamplerState>>,
    thread: Option<JoinHandle<()>>,
    start_instant: Instant,
    start_energy_mj: Option<u64>,
}

impl PowerSampler {
    /// Starts sampling `monitor` every `interval_ms` with pre-allocated capacity for `expected_window_ms`.
    pub fn start(
        monitor: Arc<NvmlMonitor>,
        expected_window_ms: u64,
        interval_ms: u64,
    ) -> Result<Self> {
        let interval = Duration::from_millis(interval_ms.max(1));
        let cap = (expected_window_ms / interval_ms.max(1)) as usize + 32;

        let s0 = monitor.snapshot()?;
        let start_instant = Instant::now();
        let start_energy_mj = s0.energy_mj;

        let mut samples = Vec::with_capacity(cap);
        samples.push(s0);

        let stop_signal = Arc::new((Mutex::new(false), Condvar::new()));
        let state = Arc::new(Mutex::new(SamplerState {
            samples,
            first_error: None,
        }));

        let mon_bg = Arc::clone(&monitor);
        let stop_bg = Arc::clone(&stop_signal);
        let state_bg = Arc::clone(&state);

        let thread = thread::spawn(move || {
            let (lock, cvar) = &*stop_bg;
            let mut stopped = lock.lock().unwrap_or_else(|e| e.into_inner());
            while !*stopped {
                let (next_guard, wait_res) = cvar
                    .wait_timeout(stopped, interval)
                    .unwrap_or_else(|e| e.into_inner());
                stopped = next_guard;
                if *stopped {
                    break;
                }
                if wait_res.timed_out() {
                    drop(stopped);
                    match mon_bg.snapshot() {
                        Ok(snap) => {
                            let mut st = state_bg.lock().unwrap_or_else(|e| e.into_inner());
                            st.samples.push(snap);
                        }
                        Err(err) => {
                            let mut st = state_bg.lock().unwrap_or_else(|e| e.into_inner());
                            if st.first_error.is_none() {
                                st.first_error = Some(err);
                            }
                            break;
                        }
                    }
                    stopped = lock.lock().unwrap_or_else(|e| e.into_inner());
                }
            }
        });

        Ok(Self {
            monitor,
            stop_signal,
            state,
            thread: Some(thread),
            start_instant,
            start_energy_mj,
        })
    }

    /// Signals immediate sampler stop via `Condvar`, joins the thread, and computes [`EnergyWindow`].
    pub fn stop(mut self) -> Result<EnergyWindow> {
        self.finish_internal()
    }

    fn finish_internal(&mut self) -> Result<EnergyWindow> {
        {
            let (lock, cvar) = &*self.stop_signal;
            let mut stopped = lock.lock().unwrap_or_else(|e| e.into_inner());
            *stopped = true;
            cvar.notify_all();
        }
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }

        let s_end = self.monitor.snapshot()?;
        let duration_s = self.start_instant.elapsed().as_secs_f64().max(1e-6);

        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(err) = guard.first_error.take() {
            return Err(err);
        }
        guard.samples.push(s_end);

        Ok(compute_energy_window(
            &guard.samples,
            duration_s,
            self.start_energy_mj,
        ))
    }
}

impl Drop for PowerSampler {
    fn drop(&mut self) {
        if self.thread.is_some() {
            let (lock, cvar) = &*self.stop_signal;
            let mut stopped = lock.lock().unwrap_or_else(|e| e.into_inner());
            *stopped = true;
            cvar.notify_all();
            drop(stopped);
            if let Some(handle) = self.thread.take() {
                let _ = handle.join();
            }
        }
    }
}

/// Computes time-weighted telemetry metrics and wrap-guarded energy over `samples`.
pub fn compute_energy_window(
    samples: &[GpuSnapshot],
    duration_s: f64,
    start_energy_mj: Option<u64>,
) -> EnergyWindow {
    let dur = duration_s.max(1e-6);
    if samples.is_empty() {
        return EnergyWindow {
            duration_s: dur,
            energy_j: 0.0,
            hw_energy_j: None,
            hw_energy_valid: false,
            trap_energy_j: 0.0,
            mean_power_w: 0.0,
            peak_power_w: 0.0,
            mean_temp_c: 0.0,
            max_temp_c: 0,
            mean_sm_clock_mhz: 0.0,
            mean_gpu_util_pct: 0.0,
            mean_mem_util_pct: 0.0,
            thermal_throttle_frac: 0.0,
            power_throttle_frac: 0.0,
            samples: 0,
            energy_source: "nvml_power_trapezoid".to_string(),
        };
    }

    let mut trap_j = 0.0;
    let mut temp_dt_sum = 0.0;
    let mut temp_w_sum = 0.0;
    let mut clk_dt_sum = 0.0;
    let mut clk_w_sum = 0.0;
    let mut gpu_u_dt_sum = 0.0;
    let mut gpu_u_w_sum = 0.0;
    let mut mem_u_dt_sum = 0.0;
    let mut mem_u_w_sum = 0.0;

    for pair in samples.windows(2) {
        let a = &pair[0];
        let b = &pair[1];
        let dt = (b.timestamp_s - a.timestamp_s).max(0.0);
        if let (Some(pa), Some(pb)) = (a.power_w, b.power_w) {
            trap_j += 0.5 * (pa + pb) * dt;
        }
        if let (Some(ta), Some(tb)) = (a.temp_c, b.temp_c) {
            temp_dt_sum += 0.5 * (f64::from(ta) + f64::from(tb)) * dt;
            temp_w_sum += dt;
        }
        if let (Some(ca), Some(cb)) = (a.sm_clock_mhz, b.sm_clock_mhz) {
            clk_dt_sum += 0.5 * (f64::from(ca) + f64::from(cb)) * dt;
            clk_w_sum += dt;
        }
        if let (Some(ga), Some(gb)) = (a.gpu_util_pct, b.gpu_util_pct) {
            gpu_u_dt_sum += 0.5 * (f64::from(ga) + f64::from(gb)) * dt;
            gpu_u_w_sum += dt;
        }
        if let (Some(ma), Some(mb)) = (a.mem_util_pct, b.mem_util_pct) {
            mem_u_dt_sum += 0.5 * (f64::from(ma) + f64::from(mb)) * dt;
            mem_u_w_sum += dt;
        }
    }

    let peak_power_w = samples
        .iter()
        .filter_map(|s| s.power_w)
        .fold(0.0_f64, f64::max);
    let max_temp_c = samples.iter().filter_map(|s| s.temp_c).max().unwrap_or(0);
    let max_limit_w = samples
        .iter()
        .filter_map(|s| s.power_limit_w)
        .fold(0.0_f64, f64::max);

    let mean_temp_c = if temp_w_sum > 0.0 {
        temp_dt_sum / temp_w_sum
    } else {
        avg_opt(samples.iter().filter_map(|s| s.temp_c.map(f64::from)))
    };
    let mean_sm_clock_mhz = if clk_w_sum > 0.0 {
        clk_dt_sum / clk_w_sum
    } else {
        avg_opt(samples.iter().filter_map(|s| s.sm_clock_mhz.map(f64::from)))
    };
    let mean_gpu_util_pct = if gpu_u_w_sum > 0.0 {
        gpu_u_dt_sum / gpu_u_w_sum
    } else {
        avg_opt(samples.iter().filter_map(|s| s.gpu_util_pct.map(f64::from)))
    };
    let mean_mem_util_pct = if mem_u_w_sum > 0.0 {
        mem_u_dt_sum / mem_u_w_sum
    } else {
        avg_opt(samples.iter().filter_map(|s| s.mem_util_pct.map(f64::from)))
    };

    let n_f = samples.len() as f64;
    let thermal_throttle_frac = samples
        .iter()
        .filter(|s| s.is_thermal_throttled())
        .count() as f64
        / n_f;
    let power_throttle_frac = samples
        .iter()
        .filter(|s| s.is_power_throttled())
        .count() as f64
        / n_f;

    let end_energy_mj = samples.last().and_then(|s| s.energy_mj);
    let max_plausible_power_w = max_limit_w.max(peak_power_w).max(150.0);
    let plausibility_cap_j = max_plausible_power_w * dur * 2.0;

    let (hw_energy_j, hw_energy_valid) = match (start_energy_mj, end_energy_mj) {
        (Some(e0), Some(e1)) => {
            let delta_mj = e1.wrapping_sub(e0);
            let candidate_j = (delta_mj as f64) / 1000.0;
            if delta_mj > 0 && candidate_j <= plausibility_cap_j {
                (Some(candidate_j), true)
            } else {
                (None, false)
            }
        }
        _ => (None, false),
    };

    let (energy_j, energy_source) = if hw_energy_valid && dur >= 1.0 {
        (
            hw_energy_j.expect("hw_energy_j is Some when valid"),
            "nvml_hardware_counter".to_string(),
        )
    } else {
        (trap_j, "nvml_power_trapezoid".to_string())
    };

    EnergyWindow {
        duration_s: dur,
        energy_j,
        hw_energy_j,
        hw_energy_valid,
        trap_energy_j: trap_j,
        mean_power_w: energy_j / dur,
        peak_power_w,
        mean_temp_c,
        max_temp_c,
        mean_sm_clock_mhz,
        mean_gpu_util_pct,
        mean_mem_util_pct,
        thermal_throttle_frac,
        power_throttle_frac,
        samples: samples.len(),
        energy_source,
    }
}

fn avg_opt(iter: impl Iterator<Item = f64>) -> f64 {
    let mut sum = 0.0;
    let mut count = 0usize;
    for v in iter {
        sum += v;
        count += 1;
    }
    if count == 0 {
        0.0
    } else {
        sum / (count as f64)
    }
}
