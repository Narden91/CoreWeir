//! Zero-dependency GPU telemetry snapshot, throttle decoding, and energy-window math.

use serde::{Deserialize, Serialize};

use crate::error::{CoreWeirError, Result};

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

/// Execution context classification for an active GPU process reported by NVML.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum GpuProcessKind {
    Compute,
    Graphics,
    ComputeAndGraphics,
}

/// Per-process GPU memory and engine utilization metrics reported by NVML.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuProcessInfo {
    pub pid: u32,
    pub kind: GpuProcessKind,
    /// Used GPU memory in bytes (`None` when NVML reports `NVML_VALUE_NOT_AVAILABLE`, e.g. under WDDM).
    pub used_gpu_memory_bytes: Option<u64>,
    pub sm_util_pct: Option<u32>,
    pub mem_util_pct: Option<u32>,
    pub enc_util_pct: Option<u32>,
    pub dec_util_pct: Option<u32>,
}

/// Driver, NVML library, and device compute-mode metadata.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct NvmlSystemInfo {
    pub driver_version: Option<String>,
    pub nvml_version: Option<String>,
    pub compute_mode: Option<String>,
}

#[cfg(any(feature = "nvml", test))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RawProcessUtil {
    pub time_stamp: u64,
    pub sm_util_pct: Option<u32>,
    pub mem_util_pct: Option<u32>,
    pub enc_util_pct: Option<u32>,
    pub dec_util_pct: Option<u32>,
}

/// Converts NVML `usedGpuMemory` to `Option<u64>`, mapping `NVML_VALUE_NOT_AVAILABLE` (`u64::MAX`) to `None`.
#[cfg(any(feature = "nvml", test))]
pub(crate) fn decode_nvml_used_memory(raw_bytes: u64) -> Option<u64> {
    if raw_bytes == u64::MAX {
        None
    } else {
        Some(raw_bytes)
    }
}

#[cfg(any(feature = "nvml", test))]
fn merge_opt_max_u64(a: Option<u64>, b: Option<u64>) -> Option<u64> {
    match (a, b) {
        (Some(x), Some(y)) => Some(x.max(y)),
        (Some(x), None) | (None, Some(x)) => Some(x),
        (None, None) => None,
    }
}

/// Merges compute and graphics process lists by PID and attaches optional per-process utilization.
#[cfg(any(feature = "nvml", test))]
pub(crate) fn merge_gpu_processes(
    compute: &[(u32, Option<u64>)],
    graphics: &[(u32, Option<u64>)],
    utilization: &std::collections::HashMap<u32, RawProcessUtil>,
) -> Vec<GpuProcessInfo> {
    use std::collections::BTreeMap;

    let mut by_pid: BTreeMap<u32, (GpuProcessKind, Option<u64>)> = BTreeMap::new();

    for &(pid, mem) in compute {
        by_pid
            .entry(pid)
            .and_modify(|(_, existing_mem)| {
                *existing_mem = merge_opt_max_u64(*existing_mem, mem);
            })
            .or_insert((GpuProcessKind::Compute, mem));
    }

    for &(pid, mem) in graphics {
        by_pid
            .entry(pid)
            .and_modify(|(kind, existing_mem)| {
                if *kind == GpuProcessKind::Compute {
                    *kind = GpuProcessKind::ComputeAndGraphics;
                }
                *existing_mem = merge_opt_max_u64(*existing_mem, mem);
            })
            .or_insert((GpuProcessKind::Graphics, mem));
    }

    by_pid
        .into_iter()
        .map(|(pid, (kind, used_gpu_memory_bytes))| {
            let util = utilization.get(&pid);
            GpuProcessInfo {
                pid,
                kind,
                used_gpu_memory_bytes,
                sm_util_pct: util.and_then(|u| u.sm_util_pct),
                mem_util_pct: util.and_then(|u| u.mem_util_pct),
                enc_util_pct: util.and_then(|u| u.enc_util_pct),
                dec_util_pct: util.and_then(|u| u.dec_util_pct),
            }
        })
        .collect()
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
    /// Relative percentage discrepancy `|hw - trap| / max(hw, trap) * 100` when both hardware
    /// counter and trapezoidal power integral are available and positive (`None` otherwise).
    #[serde(default)]
    pub energy_discrepancy_pct: Option<f64>,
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
            energy_discrepancy_pct: None,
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
    let max_plausible_power_w = bound_w.max(max_limit_w).max(peak_power_w).max(250.0);
    let plausibility_cap_j = max_plausible_power_w * dur * 2.0;

    let (hw_energy_j, hw_energy_valid) = match (start_energy_mj, end_energy_mj) {
        (Some(e0), Some(e1)) => {
            let delta_mj = e1.wrapping_sub(e0);
            if delta_mj == 0 {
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
    let energy_discrepancy_pct = match (hw_energy_j, trap_j) {
        (Some(hw), trap) if hw > 1e-6 && trap > 1e-6 => {
            Some(((hw - trap).abs() / hw.max(trap)) * 100.0)
        }
        _ => None,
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
        power_samples,
        energy_source,
        energy_discrepancy_pct,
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

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;

    #[test]
    fn decode_nvml_used_memory_maps_not_available_to_none() {
        assert_eq!(decode_nvml_used_memory(u64::MAX), None);
        assert_eq!(decode_nvml_used_memory(0), Some(0));
        assert_eq!(decode_nvml_used_memory(128 * 1024 * 1024), Some(128 * 1024 * 1024));
    }

    #[test]
    fn merge_gpu_processes_combines_compute_and_graphics_by_pid() {
        let compute = vec![
            (101, None),
            (202, Some(512 * 1024 * 1024)),
            (303, Some(256 * 1024 * 1024)),
            (404, None),
        ];
        let graphics = vec![
            (101, Some(128 * 1024 * 1024)),
            (202, Some(1024 * 1024 * 1024)),
            (404, None),
            (505, Some(64 * 1024 * 1024)),
        ];
        let mut util = HashMap::new();
        util.insert(
            202,
            RawProcessUtil {
                time_stamp: 1_000_000,
                sm_util_pct: Some(42),
                mem_util_pct: Some(15),
                enc_util_pct: Some(0),
                dec_util_pct: None,
            },
        );

        let merged = merge_gpu_processes(&compute, &graphics, &util);
        assert_eq!(merged.len(), 5);

        assert_eq!(
            merged[0],
            GpuProcessInfo {
                pid: 101,
                kind: GpuProcessKind::ComputeAndGraphics,
                used_gpu_memory_bytes: Some(128 * 1024 * 1024),
                sm_util_pct: None,
                mem_util_pct: None,
                enc_util_pct: None,
                dec_util_pct: None,
            }
        );
        assert_eq!(
            merged[1],
            GpuProcessInfo {
                pid: 202,
                kind: GpuProcessKind::ComputeAndGraphics,
                used_gpu_memory_bytes: Some(1024 * 1024 * 1024),
                sm_util_pct: Some(42),
                mem_util_pct: Some(15),
                enc_util_pct: Some(0),
                dec_util_pct: None,
            }
        );
        assert_eq!(
            merged[2],
            GpuProcessInfo {
                pid: 303,
                kind: GpuProcessKind::Compute,
                used_gpu_memory_bytes: Some(256 * 1024 * 1024),
                sm_util_pct: None,
                mem_util_pct: None,
                enc_util_pct: None,
                dec_util_pct: None,
            }
        );
        assert_eq!(
            merged[3],
            GpuProcessInfo {
                pid: 404,
                kind: GpuProcessKind::ComputeAndGraphics,
                used_gpu_memory_bytes: None,
                sm_util_pct: None,
                mem_util_pct: None,
                enc_util_pct: None,
                dec_util_pct: None,
            }
        );
        assert_eq!(
            merged[4],
            GpuProcessInfo {
                pid: 505,
                kind: GpuProcessKind::Graphics,
                used_gpu_memory_bytes: Some(64 * 1024 * 1024),
                sm_util_pct: None,
                mem_util_pct: None,
                enc_util_pct: None,
                dec_util_pct: None,
            }
        );
    }
}
