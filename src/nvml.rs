//! Cross-platform NVIDIA NVML telemetry via `libloading` (`nvml.dll` / `libnvidia-ml.so.1`)
//! plus zero-dependency telemetry snapshot and energy-window primitives.
//!
//! Pure-Rust types ([`GpuSnapshot`], [`EnergyWindow`], [`compute_energy_window`],
//! [`compute_energy_window_with_source`], [`decode_throttle_reasons`], [`normalize_pci_bus_id`],
//! and throttle bitmask constants) are always compiled without external dependencies. Live NVML
//! bindings ([`NvmlMonitor`] and [`PowerSampler`]) are enabled via
//! `#[cfg(feature = "nvml")]`.
//!
//! Explicitly checks every NVML return code: fatal initialization and handle
//! errors propagate as [`CoreWeirError::Nvml`], while unsupported per-field
//! queries (`NVML_ERROR_NOT_SUPPORTED`) yield `None` rather than silent zeros.
//! Any power management limit changed via [`NvmlMonitor::set_power_limit_w`] is
//! automatically restored to its pre-modification management limit on [`Drop`].
//! [`PowerSampler`] uses a pre-allocated sample buffer, a `Condvar` wakeup for
//! immediate teardown, `Instant`-weighted trapezoidal integration, and a
//! `wrapping_sub` plausibility guard for the hardware energy counter.

use serde::{Deserialize, Serialize};

use crate::error::{CoreWeirError, Result};

#[cfg(feature = "nvml")]
use std::ffi::{c_char, c_uint, c_ulonglong, c_void, CStr};
#[cfg(feature = "nvml")]
use std::sync::{Arc, Condvar, Mutex};
#[cfg(feature = "nvml")]
use std::thread::{self, JoinHandle};
#[cfg(feature = "nvml")]
use std::time::{Duration, Instant};

#[cfg(feature = "nvml")]
use libloading::{Library, Symbol};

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

/// Decodes an NVML clock event / throttle bitmask into human-readable labels.
pub fn decode_throttle_reasons(mask: u64) -> Vec<String> {
    THROTTLE_REASONS
        .iter()
        .filter(|(bit, _)| (mask & *bit) != 0)
        .map(|(_, label)| (*label).to_string())
        .collect()
}

/// Normalizes a PCI bus ID (`"0000:01:00.0"` or `"00000000:01:00.0"`, any case) to
/// canonical lowercase 8-hex-digit domain form `"dddddddd:bb:dd.f"`.
pub fn normalize_pci_bus_id(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let mut parts = trimmed.split(':');
    let domain_str = parts.next()?;
    let bus_str = parts.next()?;
    let dev_func_str = parts.next()?;
    if parts.next().is_some() {
        return None;
    }
    let (dev_str, func_str) = match dev_func_str.split_once('.') {
        Some((d, f)) => (d, f),
        None => (dev_func_str, "0"),
    };
    if [domain_str, bus_str, dev_str, func_str]
        .iter()
        .any(|s| s.is_empty() || !s.bytes().all(|b| b.is_ascii_hexdigit()))
    {
        return None;
    }
    let domain = u32::from_str_radix(domain_str, 16).ok()?;
    let bus = u32::from_str_radix(bus_str, 16).ok()?;
    let dev = u32::from_str_radix(dev_str, 16).ok()?;
    let func = u32::from_str_radix(func_str, 16).ok()?;
    if bus > 0xff || dev > 0x1f || func > 7 {
        return None;
    }
    Some(format!("{domain:08x}:{bus:02x}:{dev:02x}.{func:x}"))
}

/// Instantaneous GPU telemetry sample from NVML or AMDGPU sysfs.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct GpuSnapshot {
    /// Seconds elapsed since monitor creation.
    pub timestamp_s: f64,
    /// Instantaneous board power draw in Watts (`None` if unsupported).
    pub power_w: Option<f64>,
    /// Active power limit in Watts (management limit, falling back to enforced limit; `None` if unsupported).
    pub power_limit_w: Option<f64>,
    /// Configured power management limit in Watts (`None` if `[N/A]` / unsupported).
    #[serde(default)]
    pub power_management_limit_w: Option<f64>,
    /// VBIOS default power limit in Watts (`None` if unsupported).
    #[serde(default)]
    pub power_default_limit_w: Option<f64>,
    /// Core GPU temperature in degrees Celsius (`None` if unsupported).
    pub temp_c: Option<u32>,
    /// Thermal slowdown threshold in degrees Celsius (`None` if unsupported).
    pub temp_slowdown_c: Option<u32>,
    /// Thermal shutdown threshold in degrees Celsius (`None` if unsupported).
    #[serde(default)]
    pub temp_shutdown_c: Option<u32>,
    /// Current SM / shader clock in MHz (`None` if unsupported).
    pub sm_clock_mhz: Option<u32>,
    /// Current memory clock in MHz (`None` if unsupported).
    pub mem_clock_mhz: Option<u32>,
    /// Maximum supported SM clock in MHz (`None` if unsupported).
    #[serde(default)]
    pub max_sm_clock_mhz: Option<u32>,
    /// Maximum supported memory clock in MHz (`None` if unsupported).
    #[serde(default)]
    pub max_mem_clock_mhz: Option<u32>,
    /// GPU compute utilization percentage (`None` if unsupported).
    pub gpu_util_pct: Option<u32>,
    /// Memory controller utilization percentage (`None` if unsupported).
    pub mem_util_pct: Option<u32>,
    /// Used VRAM in bytes (`None` if unsupported).
    #[serde(default)]
    pub mem_used_bytes: Option<u64>,
    /// Free VRAM in bytes (`None` if unsupported).
    #[serde(default)]
    pub mem_free_bytes: Option<u64>,
    /// Current NVML performance state (`P0` = `0` .. `P15` = `15`, `None` if unsupported).
    #[serde(default)]
    pub pstate: Option<u32>,
    /// Current PCIe link generation (`None` if unsupported).
    #[serde(default)]
    pub pcie_link_gen: Option<u32>,
    /// Current PCIe link width (`None` if unsupported).
    #[serde(default)]
    pub pcie_link_width: Option<u32>,
    /// PCIe transmit throughput in KiB/s (`None` if unsupported).
    #[serde(default)]
    pub pcie_tx_kbps: Option<u32>,
    /// PCIe receive throughput in KiB/s (`None` if unsupported).
    #[serde(default)]
    pub pcie_rx_kbps: Option<u32>,
    /// Cumulative PCIe replay counter (`None` if unsupported).
    #[serde(default)]
    pub pcie_replay_count: Option<u64>,
    /// Aggregate corrected ECC errors (`None` if unsupported / ECC disabled).
    #[serde(default)]
    pub ecc_corrected_total: Option<u64>,
    /// Aggregate uncorrected ECC errors (`None` if unsupported / ECC disabled).
    #[serde(default)]
    pub ecc_uncorrected_total: Option<u64>,
    /// Cumulative power policy violation duration in nanoseconds (`None` if unsupported).
    #[serde(default)]
    pub power_violation_ns: Option<u64>,
    /// Cumulative thermal policy violation duration in nanoseconds (`None` if unsupported).
    #[serde(default)]
    pub thermal_violation_ns: Option<u64>,
    /// Raw clock throttle / event bitmask (`None` if unsupported).
    pub throttle_mask: Option<u64>,
    /// Decoded throttle labels.
    pub throttle_labels: Vec<String>,
    /// Cumulative hardware energy counter in millijoules (`None` if unsupported).
    pub energy_mj: Option<u64>,
}

impl GpuSnapshot {
    /// Degrees Celsius below the thermal slowdown threshold (`None` if either temperature or
    /// slowdown threshold is unavailable).
    pub fn thermal_headroom_c(&self) -> Option<f64> {
        match (self.temp_c, self.temp_slowdown_c) {
            (Some(t), Some(slow)) => Some(f64::from(slow) - f64::from(t)),
            _ => None,
        }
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

    /// Multi-signal hardware health score in `[0, 100]` (`None` if core temperature or power
    /// sensors are unavailable).
    ///
    /// Incorporates thermal margin below slowdown threshold, active thermal/power/hardware
    /// throttle flags, cumulative power/thermal violation counters, PCIe replay and ECC error
    /// rates, and active-load SM clock ratio (`sm_clock_mhz / max_sm_clock_mhz`).
    pub fn soh_score(&self) -> Option<f64> {
        let temp = self.temp_c?;
        let _power = self.power_w?;

        let mut score = 100.0;

        // 1. Thermal margin penalty (only when real slowdown threshold is known, else gentle high-temp guard).
        if let Some(headroom) = self.thermal_headroom_c() {
            let deficit = (20.0 - headroom).clamp(0.0, 25.0);
            score -= 35.0 * (deficit / 25.0);
        } else if temp > 75 {
            score -= f64::from((temp - 75).min(25)) * 1.2;
        }

        // 2. Active clock-event throttle penalties.
        if self.is_thermal_throttled() {
            score -= 20.0;
        }
        if self.is_power_throttled() {
            score -= 8.0;
        }
        if self
            .throttle_mask
            .is_some_and(|m| (m & HW_SLOWDOWN_MASK) != 0)
        {
            score -= 15.0;
        }

        // 3. Cumulative thermal/power violation durations (in ms).
        if let Some(p_viol_ns) = self.power_violation_ns.filter(|&v| v > 0) {
            let ms = (p_viol_ns as f64) / 1_000_000.0;
            score -= (1.5 * ms.ln_1p()).clamp(0.0, 8.0);
        }
        if let Some(t_viol_ns) = self.thermal_violation_ns.filter(|&v| v > 0) {
            let ms = (t_viol_ns as f64) / 1_000_000.0;
            score -= (2.5 * ms.ln_1p()).clamp(0.0, 12.0);
        }

        // 4. PCIe replay & ECC error counters.
        if let Some(replays) = self.pcie_replay_count.filter(|&v| v > 0) {
            score -= (4.0 * (replays as f64).ln_1p()).clamp(0.0, 15.0);
        }
        if let Some(corr) = self.ecc_corrected_total.filter(|&v| v > 0) {
            score -= (2.0 * (corr as f64).ln_1p()).clamp(0.0, 10.0);
        }
        if let Some(uncorr) = self.ecc_uncorrected_total.filter(|&v| v > 0) {
            score -= (25.0 * (uncorr as f64).ln_1p()).clamp(0.0, 40.0);
        }

        // 5. Active-load SM clock degradation (`sm_clock_mhz / max_sm_clock_mhz`).
        // Guarded by `gpu_util_pct >= 50` so idle P8 clocks never penalize healthy GPUs.
        if self.gpu_util_pct.unwrap_or(0) >= 50 {
            if let (Some(sm), Some(max_sm)) = (self.sm_clock_mhz, self.max_sm_clock_mhz) {
                if max_sm > 0 {
                    let ratio = (f64::from(sm) / f64::from(max_sm)).clamp(0.0, 1.2);
                    if ratio < 0.70 {
                        score -= ((0.70 - ratio) / 0.70 * 20.0).clamp(0.0, 20.0);
                    }
                }
            }
        }

        Some(score.clamp(0.0, 100.0))
    }
}

/// Aggregated telemetry and energy metrics over a timed power sampling window.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EnergyWindow {
    /// Elapsed wall-clock duration in seconds.
    pub duration_s: f64,
    /// Selected energy measurement in Joules (`hw_energy_j` when valid and `>= 1.0 s`, else `trap_energy_j`).
    pub energy_j: f64,
    /// Hardware counter delta in Joules if valid and plausible.
    pub hw_energy_j: Option<f64>,
    /// Whether the cumulative energy counter delta passed wraparound and plausibility checks.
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
    /// Total snapshots collected in the window.
    pub samples: usize,
    /// Number of snapshots containing a valid `power_w` sensor reading.
    #[serde(default)]
    pub power_samples: usize,
    /// Honest energy source identifier (`"nvml_hardware_counter"`,
    /// `"nvml_power_trapezoid"`, or `"amd_sysfs_trapezoid"`).
    pub energy_source: String,
}

fn format_energy_source(source_prefix: &str, use_counter: bool) -> String {
    if matches!(source_prefix, "amdgpu_sysfs" | "amd_sysfs") {
        if use_counter {
            "amd_sysfs_counter".to_string()
        } else {
            "amd_sysfs_trapezoid".to_string()
        }
    } else if source_prefix == "nvml" {
        if use_counter {
            "nvml_hardware_counter".to_string()
        } else {
            "nvml_power_trapezoid".to_string()
        }
    } else if use_counter {
        format!("{source_prefix}_hardware_counter")
    } else {
        format!("{source_prefix}_power_trapezoid")
    }
}

fn compute_energy_window_inner(
    samples: &[GpuSnapshot],
    duration_s: f64,
    start_energy_mj: Option<u64>,
    source_prefix: &str,
    max_power_bound_w: Option<f64>,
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
            power_samples: 0,
            energy_source: format_energy_source(source_prefix, false),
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

    let power_samples = samples.iter().filter(|s| s.power_w.is_some()).count();
    let peak_power_w = samples
        .iter()
        .filter_map(|s| s.power_w)
        .fold(0.0_f64, f64::max);
    let max_temp_c = samples.iter().filter_map(|s| s.temp_c).max().unwrap_or(0);
    let max_limit_w = samples
        .iter()
        .flat_map(|s| [s.power_limit_w, s.power_management_limit_w, s.power_default_limit_w])
        .flatten()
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
    let bound_w = max_power_bound_w
        .filter(|w| w.is_finite() && *w > 0.0)
        .unwrap_or(0.0);
    let max_plausible_power_w = bound_w.max(max_limit_w).max(peak_power_w).max(1000.0);
    let plausibility_cap_j = max_plausible_power_w * dur * 2.0;

    let (hw_energy_j, hw_energy_valid) = match (start_energy_mj, end_energy_mj) {
        (Some(e0), Some(e1)) => {
            let delta_mj = e1.wrapping_sub(e0);
            if delta_mj == 0 {
                // Zero counter delta (e.g. sub-second window or coarse counter update):
                // fall back cleanly to trapezoidal integration rather than flagging overflow.
                (None, false)
            } else {
                let candidate_j = (delta_mj as f64) / 1000.0;
                if candidate_j <= plausibility_cap_j {
                    (Some(candidate_j), true)
                } else {
                    (None, false)
                }
            }
        }
        _ => (None, false),
    };

    let use_counter = hw_energy_valid && (dur >= 1.0 || power_samples == 0);
    let energy_j = if use_counter {
        hw_energy_j.expect("hw_energy_j is Some when valid")
    } else {
        trap_j
    };
    let energy_source = format_energy_source(source_prefix, use_counter);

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
        power_samples,
        energy_source,
    }
}

/// Computes time-weighted NVML telemetry metrics and wrap-guarded energy over `samples`.
///
/// For provider-aware labeling and zero-power window rejection, prefer
/// [`compute_energy_window_with_source`].
pub fn compute_energy_window(
    samples: &[GpuSnapshot],
    duration_s: f64,
    start_energy_mj: Option<u64>,
) -> EnergyWindow {
    compute_energy_window_inner(samples, duration_s, start_energy_mj, "nvml", None)
}

/// Computes time-weighted telemetry metrics with honest provider source labeling,
/// rejecting windows that contain neither valid power readings nor a valid energy counter.
pub fn compute_energy_window_with_source(
    samples: &[GpuSnapshot],
    duration_s: f64,
    start_energy_mj: Option<u64>,
    source_prefix: &str,
) -> Result<EnergyWindow> {
    compute_energy_window_with_bounds(samples, duration_s, start_energy_mj, source_prefix, None)
}

/// Computes time-weighted telemetry metrics using an optional device max power bound (`bounds.1`)
/// for hardware energy-counter plausibility validation.
pub fn compute_energy_window_with_bounds(
    samples: &[GpuSnapshot],
    duration_s: f64,
    start_energy_mj: Option<u64>,
    source_prefix: &str,
    max_power_bound_w: Option<f64>,
) -> Result<EnergyWindow> {
    let win = compute_energy_window_inner(
        samples,
        duration_s,
        start_energy_mj,
        source_prefix,
        max_power_bound_w,
    );
    if win.samples == 0 || (win.power_samples == 0 && !win.hw_energy_valid) {
        return Err(CoreWeirError::Backend(format!(
            "No valid power or hardware energy readings collected in window (source={source_prefix}, samples={})",
            win.samples
        )));
    }
    Ok(win)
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

#[cfg(feature = "nvml")]
mod live {
    use super::*;

    const NVML_SUCCESS: c_uint = 0;
    const NVML_ERROR_NOT_SUPPORTED: c_uint = 3;
    const NVML_ERROR_NO_PERMISSION: c_uint = 4;
    const NVML_ERROR_FUNCTION_NOT_FOUND: c_uint = 13;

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
    type FnDeviceGetTemperature =
        unsafe extern "C" fn(NvmlDevice, c_uint, *mut c_uint) -> NvmlReturn;
    type FnDeviceGetTemperatureThreshold =
        unsafe extern "C" fn(NvmlDevice, c_uint, *mut c_uint) -> NvmlReturn;
    type FnDeviceGetClockInfo =
        unsafe extern "C" fn(NvmlDevice, c_uint, *mut c_uint) -> NvmlReturn;
    type FnDeviceGetUtilizationRates =
        unsafe extern "C" fn(NvmlDevice, *mut NvmlUtilization) -> NvmlReturn;
    type FnDeviceGetThrottleReasons =
        unsafe extern "C" fn(NvmlDevice, *mut c_ulonglong) -> NvmlReturn;
    type FnDeviceGetTotalEnergy =
        unsafe extern "C" fn(NvmlDevice, *mut c_ulonglong) -> NvmlReturn;
    type FnDeviceGetPerformanceState = unsafe extern "C" fn(NvmlDevice, *mut c_uint) -> NvmlReturn;
    type FnDeviceGetUintQuery = unsafe extern "C" fn(NvmlDevice, *mut c_uint) -> NvmlReturn;
    type FnDeviceGetPcieThroughput =
        unsafe extern "C" fn(NvmlDevice, c_uint, *mut c_uint) -> NvmlReturn;
    type FnDeviceGetTotalEccErrors =
        unsafe extern "C" fn(NvmlDevice, c_uint, c_uint, *mut c_ulonglong) -> NvmlReturn;
    type FnDeviceGetViolationStatus =
        unsafe extern "C" fn(NvmlDevice, c_uint, *mut NvmlViolationTime) -> NvmlReturn;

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
        get_sm_clock: FnDeviceGetClockInfo,
        get_mem_clock: FnDeviceGetClockInfo,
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
        load_library_candidates(CANDIDATES, "nvml.dll")
    }

    #[cfg(target_os = "linux")]
    fn load_nvml_library() -> Result<Library> {
        const CANDIDATES: &[&str] = &[
            "libnvidia-ml.so.1",
            "libnvidia-ml.so",
            "/usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1",
            "/usr/lib64/libnvidia-ml.so.1",
        ];
        load_library_candidates(CANDIDATES, "libnvidia-ml.so.1")
    }

    #[cfg(not(any(target_os = "windows", target_os = "linux")))]
    fn load_nvml_library() -> Result<Library> {
        Err(CoreWeirError::Nvml(
            "NVML is not supported on this operating system".to_string(),
        ))
    }

    #[cfg(any(target_os = "windows", target_os = "linux"))]
    fn load_library_candidates(candidates: &[&str], label: &str) -> Result<Library> {
        let mut last_err = String::new();
        for path in candidates {
            // SAFETY: Loading the system NVIDIA Management Library from known standard paths.
            match unsafe { Library::new(*path) } {
                Ok(lib) => return Ok(lib),
                Err(err) => {
                    last_err = err.to_string();
                }
            }
        }
        Err(CoreWeirError::Nvml(format!(
            "{label} not found or failed to load: {last_err}"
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
                    load_sym(&lib, b"nvmlInit_v2\0")?,
                    load_sym(&lib, b"nvmlShutdown\0")?,
                    load_opt_sym(&lib, b"nvmlErrorString\0"),
                    load_sym(&lib, b"nvmlDeviceGetCount_v2\0")?,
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
                NvmlSymbols {
                    shutdown,
                    error_string,
                    get_name: load_opt_sym(&lib, b"nvmlDeviceGetName\0"),
                    get_pci_info,
                    get_memory_info: load_opt_sym(&lib, b"nvmlDeviceGetMemoryInfo\0"),
                    get_power_usage: load_sym(&lib, b"nvmlDeviceGetPowerUsage\0")?,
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
                    get_temperature: load_sym(&lib, b"nvmlDeviceGetTemperature\0")?,
                    get_sm_clock: load_sym(&lib, b"nvmlDeviceGetClockInfo\0")?,
                    get_mem_clock: load_sym(&lib, b"nvmlDeviceGetClockInfo\0")?,
                    get_max_clock: load_opt_sym(&lib, b"nvmlDeviceGetMaxClockInfo\0"),
                    get_util_rates: load_sym(&lib, b"nvmlDeviceGetUtilizationRates\0")?,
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
            })
        }

        /// Convenience constructor returning an `Arc<NvmlMonitor>` for [`PowerSampler`].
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
                        .and_then(normalize_pci_bus_id)
                        .as_deref()
                        == Some(target.as_str())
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
                NVML_ERROR_NOT_SUPPORTED
                    | NVML_ERROR_NO_PERMISSION
                    | NVML_ERROR_FUNCTION_NOT_FOUND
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
            let power_w = self.classify_field_rc(
                "nvmlDeviceGetPowerUsage",
                rc_pwr,
                f64::from(pwr_mw) / 1000.0,
            )?;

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
                unsafe { (self.syms.get_sm_clock)(self.device, NVML_CLOCK_SM, &mut sm_raw) };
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
                self.classify_field_rc(
                    "nvmlDeviceGetCurrentClocksEventReasons",
                    rc,
                    reasons,
                )?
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

            let start_instant = Instant::now();
            let s0 = monitor.snapshot()?;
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

        /// Returns the most recent live [`GpuSnapshot`] already captured by the background
        /// sampling thread without blocking or issuing an extra NVML ioctl.
        #[must_use]
        pub fn latest_snapshot(&self) -> Option<GpuSnapshot> {
            self.state
                .try_lock()
                .ok()
                .and_then(|st| st.samples.last().cloned())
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
                if let Err(payload) = handle.join() {
                    let msg = if let Some(s) = payload.downcast_ref::<&str>() {
                        (*s).to_string()
                    } else if let Some(s) = payload.downcast_ref::<String>() {
                        s.clone()
                    } else {
                        "unknown panic".to_string()
                    };
                    return Err(CoreWeirError::Nvml(format!(
                        "PowerSampler background thread panicked: {msg}"
                    )));
                }
            }

            let s_end = self.monitor.snapshot()?;
            let duration_s = self.start_instant.elapsed().as_secs_f64().max(1e-6);

            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(err) = guard.first_error.take() {
                return Err(err);
            }
            guard.samples.push(s_end);

            let max_bound_w = self
                .monitor
                .power_limit_bounds_w()
                .ok()
                .flatten()
                .map(|(_, hi)| hi);
            compute_energy_window_with_bounds(
                &guard.samples,
                duration_s,
                self.start_energy_mj,
                "nvml",
                max_bound_w,
            )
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
}

#[cfg(feature = "nvml")]
pub use live::{NvmlMonitor, PowerSampler};

#[cfg(test)]
mod tests {
    use super::*;

    fn test_snapshot(temp_c: u32, temp_slowdown_c: Option<u32>, throttle_mask: u64) -> GpuSnapshot {
        GpuSnapshot {
            power_w: Some(50.0),
            power_limit_w: Some(80.0),
            temp_c: Some(temp_c),
            temp_slowdown_c,
            sm_clock_mhz: Some(2100),
            max_sm_clock_mhz: Some(3000),
            mem_clock_mhz: Some(14001),
            gpu_util_pct: Some(90),
            mem_util_pct: Some(20),
            throttle_mask: Some(throttle_mask),
            throttle_labels: decode_throttle_reasons(throttle_mask),
            ..GpuSnapshot::default()
        }
    }

    #[test]
    fn normalize_pci_bus_id_validates_hex_and_pci_ranges() {
        assert_eq!(
            normalize_pci_bus_id("0000:01:00.0"),
            Some("00000000:01:00.0".to_string())
        );
        assert_eq!(
            normalize_pci_bus_id("00000000:ff:1f.7"),
            Some("00000000:ff:1f.7".to_string())
        );
        assert_eq!(
            normalize_pci_bus_id("0000:AB:0C"),
            Some("00000000:ab:0c.0".to_string())
        );

        // Reject signed/non-hex tokens and out-of-range PCI bus/dev/func numbers.
        assert_eq!(normalize_pci_bus_id("0000:+1:00.0"), None);
        assert_eq!(normalize_pci_bus_id("+000:01:00.0"), None);
        assert_eq!(normalize_pci_bus_id("0000:100:00.0"), None);
        assert_eq!(normalize_pci_bus_id("0000:01:20.0"), None);
        assert_eq!(normalize_pci_bus_id("0000:01:00.8"), None);
        assert_eq!(normalize_pci_bus_id("0000:01:00."), None);
        assert_eq!(normalize_pci_bus_id(""), None);
    }

    #[test]
    fn throttle_decode_headroom_and_soh_score_work_without_nvml_feature() {
        let labels = decode_throttle_reasons(THERMAL_THROTTLE_MASK | POWER_THROTTLE_MASK);
        assert!(labels.contains(&"sw_thermal_slowdown".to_string()));
        assert!(labels.contains(&"hw_thermal_slowdown".to_string()));
        assert!(labels.contains(&"sw_power_cap".to_string()));
        assert!(labels.contains(&"hw_power_brake".to_string()));

        let healthy = test_snapshot(60, Some(87), 0);
        assert_eq!(healthy.thermal_headroom_c(), Some(27.0));
        assert_eq!(healthy.soh_score(), Some(100.0));
        assert!(!healthy.is_thermal_throttled());

        // Missing slowdown threshold yields None rather than assuming 87 C.
        let no_thresh = test_snapshot(60, None, 0);
        assert_eq!(no_thresh.thermal_headroom_c(), None);

        // Missing core temp or power sensors yields None from soh_score.
        let mut missing_pwr = healthy.clone();
        missing_pwr.power_w = None;
        assert_eq!(missing_pwr.soh_score(), None);

        let mut hot = test_snapshot(86, Some(87), THERMAL_THROTTLE_MASK | HW_SLOWDOWN_MASK);
        hot.pcie_replay_count = Some(12);
        assert!(hot.is_thermal_throttled());
        assert!(hot.soh_score().unwrap() < 40.0);
    }

    #[test]
    fn energy_window_handles_wraparound_zero_delta_bounds_and_rejects_zero_power() {
        let mut s0 = test_snapshot(65, Some(87), 0);
        s0.timestamp_s = 0.0;
        s0.power_w = Some(100.0);
        s0.power_limit_w = Some(150.0);
        s0.energy_mj = Some(u64::MAX - 50_000);

        let mut s1 = s0.clone();
        s1.timestamp_s = 1.5;
        s1.energy_mj = Some(100_000);

        let win = compute_energy_window(&[s0.clone(), s1.clone()], 1.5, Some(u64::MAX - 50_000));
        assert!(win.hw_energy_valid);
        assert_eq!(win.power_samples, 2);
        assert_eq!(win.energy_source, "nvml_hardware_counter");
        assert!((win.energy_j - 150.001).abs() < 0.01);
        assert!((win.trap_energy_j - 150.0).abs() < 1e-6);

        // delta_mj == 0 falls back cleanly to trapezoid integration without error.
        let mut s0_same = s0.clone();
        s0_same.energy_mj = Some(500_000);
        let mut s1_same = s1.clone();
        s1_same.energy_mj = Some(500_000);
        let zero_delta_win =
            compute_energy_window_with_source(&[s0_same, s1_same], 1.5, Some(500_000), "nvml")
                .unwrap();
        assert!(!zero_delta_win.hw_energy_valid);
        assert_eq!(zero_delta_win.hw_energy_j, None);
        assert_eq!(zero_delta_win.energy_source, "nvml_power_trapezoid");
        assert!((zero_delta_win.energy_j - 150.0).abs() < 1e-6);

        // Plausibility cap honors >150 W hardware bounds cleanly (e.g. 600 W H100/RTX5090).
        let mut s0_hi = s0.clone();
        s0_hi.power_w = Some(550.0);
        s0_hi.power_limit_w = Some(600.0);
        s0_hi.energy_mj = Some(1_000_000);
        let mut s1_hi = s1.clone();
        s1_hi.power_w = Some(550.0);
        s1_hi.power_limit_w = Some(600.0);
        s1_hi.energy_mj = Some(1_825_000); // 825 J over 1.5 s = 550 W
        let hi_win = compute_energy_window_with_bounds(
            &[s0_hi, s1_hi],
            1.5,
            Some(1_000_000),
            "nvml",
            Some(600.0),
        )
        .unwrap();
        assert!(hi_win.hw_energy_valid);
        assert!((hi_win.hw_energy_j.unwrap() - 825.0).abs() < 1e-6);

        // AMD sysfs provider keeps honest AMD source label.
        let amd_win =
            compute_energy_window_with_source(&[s0.clone(), s1.clone()], 0.5, None, "amdgpu_sysfs")
                .unwrap();
        assert_eq!(amd_win.energy_source, "amd_sysfs_trapezoid");

        // Silent zero-power windows must return Err instead of 0 J.
        let mut no_pwr0 = s0;
        no_pwr0.power_w = None;
        no_pwr0.energy_mj = None;
        let mut no_pwr1 = s1;
        no_pwr1.power_w = None;
        no_pwr1.energy_mj = None;
        let err = compute_energy_window_with_source(&[no_pwr0, no_pwr1], 1.0, None, "amdgpu_sysfs");
        assert!(err.is_err());
    }

    #[cfg(feature = "nvml")]
    #[test]
    fn nvml_live_device_metadata_pci_match_and_bounds_check() {
        let count = match NvmlMonitor::device_count() {
            Ok(c) if c >= 1 => c,
            Ok(_) | Err(_) if !cfg!(feature = "live-gpu-tests") => return,
            Ok(_) => panic!("live-gpu-tests enabled, expected at least one NVIDIA GPU"),
            Err(e) => panic!("live-gpu-tests enabled, NVML device_count failed: {e}"),
        };
        assert!(count >= 1, "expected at least one NVIDIA GPU");

        let mon = NvmlMonitor::new(0).expect("open NVML device 0");
        let name = mon.device_name().expect("device_name available");
        assert!(!name.is_empty());
        let pci = mon.pci_bus_id().expect("pci_bus_id available");
        assert!(pci.contains(':'), "unexpected pci_bus_id: {pci}");
        let mem = mon.memory_total_bytes().expect("memory_total_bytes available");
        assert!(mem > 1024 * 1024 * 1024, "expected > 1 GiB VRAM, got {mem}");

        // PCI bus ID matching works across 4-digit and 8-digit domain formats, and rejects bogus PCI.
        let matched = NvmlMonitor::open_matching_pci(&pci, 0).expect("open_matching_pci exact");
        assert_eq!(matched.device_index(), 0);
        assert!(NvmlMonitor::open_matching_pci("0000:ff:1f.7", 0).is_err());

        let snap = mon.snapshot().expect("live NVML snapshot");
        assert!(snap.power_w.is_some());
        assert!(snap.temp_c.is_some());
        assert!(snap.power_limit_w.is_some());
        assert!(snap.soh_score().is_some());

        // Invalid power limits must be rejected cleanly before FFI call.
        assert!(mon.set_power_limit_w(f64::NAN).is_err());
        assert!(mon.set_power_limit_w(-10.0).is_err());
        if let Some((min_w, max_w)) = mon.power_limit_bounds_w().expect("power_limit_bounds_w") {
            assert!(min_w > 0.0 && max_w >= min_w);
            assert!(mon.set_power_limit_w(max_w + 500.0).is_err());
            if let Some(cur_mgmt_w) = mon.power_management_limit_w() {
                if cur_mgmt_w >= min_w && cur_mgmt_w <= max_w {
                    let _ = mon
                        .set_power_limit_w(cur_mgmt_w)
                        .expect("safe no-op power cap call");
                }
            }
        }
    }
}
