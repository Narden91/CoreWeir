//! Portable multi-vendor GPU telemetry discovery and generic `Condvar` power sampling.
//!
//! Provides a unified [`TelemetryProvider`] trait across:
//! - [`NvmlTelemetryProvider`] (`#[cfg(feature = "nvml")]`): live NVIDIA telemetry and
//!   power-limit control via NVML across all visible NVIDIA GPUs, matching optional CUDA
//!   device metadata strictly by normalized PCI bus ID (never assuming CUDA ordinal == NVML index).
//! - [`AmdSysfsTelemetryProvider`]: Linux AMDGPU sysfs (`/sys/class/drm/card*/device`)
//!   reader preferring junction temperature (`temp2_input`/`temp2_crit` with `temp1` fallback)
//!   and `power1_average`/`power1_input` fallback.
//! - [`SimulatedTelemetryProvider`]: deterministic thread-safe multi-GPU provider for
//!   CI and hierarchical cluster testing (explicitly tagged `is_simulated() == true`).
//! - [`discover_telemetry`]: ordered discovery (NVML -> AMDGPU sysfs -> opt-in simulated),
//!   preserving underlying error diagnostics if no live backend is available.
//! - [`GenericPowerSampler`]: `Condvar`-driven dual energy sampler over any
//!   `Arc<dyn TelemetryProvider>` with honest provider-labeled energy sources and
//!   zero-power window rejection.

use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crate::backend::{DeviceCapabilities, GpuPartitionBackend, GpuVendor, SimulatedGpuBackend};
use crate::error::{CoreWeirError, Result};
use crate::nvml::{
    compute_energy_window_with_source, decode_throttle_reasons, EnergyWindow, GpuSnapshot,
    THERMAL_THROTTLE_MASK,
};

/// Thread-safe telemetry and power-control interface across GPU vendors.
pub trait TelemetryProvider: Send + Sync {
    /// Short identifier for the telemetry backend (`"nvml"`, `"amdgpu_sysfs"`, `"simulated"`).
    fn backend_name(&self) -> &'static str;

    /// Number of GPUs visible through this provider.
    fn device_count(&self) -> u32;

    /// Hardware or simulated capability descriptor for `device_index`.
    fn device_capabilities(&self, device_index: u32) -> Result<DeviceCapabilities>;

    /// Captures a live or simulated [`GpuSnapshot`] for `device_index`.
    fn snapshot(&self, device_index: u32) -> Result<GpuSnapshot>;

    /// Reads the cumulative hardware energy counter in millijoules (`None` if unsupported).
    fn read_energy_mj(&self, device_index: u32) -> Result<Option<u64>> {
        Ok(self.snapshot(device_index)?.energy_mj)
    }

    /// Attempts to set the power management cap in Watts (`Ok(false)` if unsupported/unprivileged).
    fn set_power_limit_w(&self, _device_index: u32, _watts: f64) -> Result<bool> {
        Ok(false)
    }

    /// Returns `true` iff this provider emits simulated telemetry rather than physical sensor readings.
    fn is_simulated(&self) -> bool {
        false
    }
}

/// Normalizes a PCI bus ID (`"0000:01:00.0"` or `"00000000:01:00.0"`, any case) to
/// canonical lowercase 8-hex-digit domain form `"dddddddd:bb:dd.f"`.
#[cfg(any(all(feature = "cuda", feature = "nvml"), test))]
fn normalize_pci_bus_id(raw: &str) -> Option<String> {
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
    let domain = u32::from_str_radix(domain_str, 16).ok()?;
    let bus = u32::from_str_radix(bus_str, 16).ok()?;
    let dev = u32::from_str_radix(dev_str, 16).ok()?;
    let func = u32::from_str_radix(func_str, 16).ok()?;
    Some(format!("{domain:08x}:{bus:02x}:{dev:02x}.{func:x}"))
}

/// Live NVIDIA multi-GPU telemetry provider backed by [`crate::nvml::NvmlMonitor`].
#[cfg(feature = "nvml")]
pub struct NvmlTelemetryProvider {
    monitors: Vec<crate::nvml::NvmlMonitor>,
    capabilities: Vec<DeviceCapabilities>,
}

#[cfg(feature = "nvml")]
impl NvmlTelemetryProvider {
    /// Discovers and opens NVML handles for every reachable NVIDIA GPU (`0..device_count`).
    ///
    /// If one GPU handle fails to open, skips that GPU and continues opening remaining GPUs.
    /// When compiled with `feature = "cuda"`, attaches CUDA SM/Green-Context metadata strictly
    /// by matching normalized PCI bus IDs rather than assuming CUDA ordinal == NVML index.
    pub fn discover() -> Result<Self> {
        let count = crate::nvml::NvmlMonitor::device_count()?;
        if count == 0 {
            return Err(CoreWeirError::Nvml(
                "NVML initialized but reported 0 NVIDIA GPUs".to_string(),
            ));
        }

        #[cfg(feature = "cuda")]
        let cuda_by_pci: std::collections::HashMap<String, crate::silicon::CudaDeviceMeta> = {
            let mut map = std::collections::HashMap::new();
            if let Ok(cuda_count) = crate::silicon::device_count() {
                for cuda_idx in 0..cuda_count {
                    if let Ok(meta) = crate::silicon::query_device_meta(cuda_idx) {
                        if let Some(norm) = normalize_pci_bus_id(&meta.pci_bus_id) {
                            map.insert(norm, meta);
                        }
                    }
                }
            }
            map
        };

        let mut monitors = Vec::with_capacity(count as usize);
        let mut capabilities = Vec::with_capacity(count as usize);
        let mut skipped_errors = Vec::new();

        for idx in 0..count {
            let mon = match crate::nvml::NvmlMonitor::new(idx) {
                Ok(m) => m,
                Err(err) => {
                    skipped_errors.push(format!("gpu[{idx}]: {err}"));
                    continue;
                }
            };
            let pci_bus_id = mon.pci_bus_id();
            #[cfg_attr(not(feature = "cuda"), allow(unused_mut))]
            let mut cap = DeviceCapabilities {
                device_index: monitors.len() as u32,
                name: mon
                    .device_name()
                    .unwrap_or_else(|| format!("NVIDIA GPU {idx}")),
                vendor: GpuVendor::Nvidia,
                compute_capability: None,
                total_compute_units: 0,
                min_partition_size: 0,
                partition_alignment: 0,
                l2_cache_bytes: 0,
                total_memory_bytes: mon.memory_total_bytes().unwrap_or(0),
                pci_bus_id: pci_bus_id.clone(),
                partition_capability: crate::backend::PartitionCapability::None,
                supports_balanced_wq: false,
                supports_power_cap: mon.power_limit_bounds_w().is_some(),
                supports_hw_energy: mon.read_energy_mj().ok().flatten().is_some(),
                is_simulated: false,
            };

            #[cfg(feature = "cuda")]
            if let Some(norm_pci) = pci_bus_id.as_deref().and_then(normalize_pci_bus_id) {
                if let Some(meta) = cuda_by_pci.get(&norm_pci) {
                    cap.name = meta.sm_info.device_name.clone();
                    cap.compute_capability = Some(meta.sm_info.compute_capability.clone());
                    cap.total_compute_units = meta.sm_info.total_sms.max(0) as u32;
                    cap.min_partition_size = meta.sm_info.min_partition_size.max(0) as u32;
                    cap.partition_alignment = meta.sm_info.coscheduled_alignment.max(0) as u32;
                    cap.l2_cache_bytes = (meta.sm_info.l2_cache_mb * 1024.0 * 1024.0)
                        .round()
                        .max(0.0) as u64;
                    if cap.total_memory_bytes == 0 {
                        cap.total_memory_bytes = (meta.sm_info.total_memory_mb * 1024.0 * 1024.0)
                            .round()
                            .max(0.0) as u64;
                    }
                    cap.partition_capability = if meta.supports_green_ctx {
                        crate::backend::PartitionCapability::HardwareGreenContext
                    } else {
                        crate::backend::PartitionCapability::StreamPriority
                    };
                    cap.supports_balanced_wq = meta.supports_green_ctx && meta.supports_balanced_wq;
                }
            }

            monitors.push(mon);
            capabilities.push(cap);
        }

        if monitors.is_empty() {
            return Err(CoreWeirError::Nvml(format!(
                "Failed to open any NVML GPU handle: {}",
                skipped_errors.join("; ")
            )));
        }

        Ok(Self {
            monitors,
            capabilities,
        })
    }

    fn monitor(&self, device_index: u32) -> Result<&crate::nvml::NvmlMonitor> {
        self.monitors
            .get(device_index as usize)
            .ok_or_else(|| {
                CoreWeirError::Backend(format!(
                    "NVML device_index {device_index} out of bounds (count={})",
                    self.monitors.len()
                ))
            })
    }
}

#[cfg(feature = "nvml")]
impl TelemetryProvider for NvmlTelemetryProvider {
    fn backend_name(&self) -> &'static str {
        "nvml"
    }

    fn device_count(&self) -> u32 {
        self.monitors.len() as u32
    }

    fn device_capabilities(&self, device_index: u32) -> Result<DeviceCapabilities> {
        self.capabilities
            .get(device_index as usize)
            .cloned()
            .ok_or_else(|| {
                CoreWeirError::Backend(format!(
                    "NVML device_index {device_index} out of bounds (count={})",
                    self.capabilities.len()
                ))
            })
    }

    fn snapshot(&self, device_index: u32) -> Result<GpuSnapshot> {
        self.monitor(device_index)?.snapshot()
    }

    fn read_energy_mj(&self, device_index: u32) -> Result<Option<u64>> {
        self.monitor(device_index)?.read_energy_mj()
    }

    fn set_power_limit_w(&self, device_index: u32, watts: f64) -> Result<bool> {
        self.monitor(device_index)?.set_power_limit_w(watts)
    }

    fn is_simulated(&self) -> bool {
        false
    }
}

#[cfg(target_os = "linux")]
struct AmdCardEntry {
    device_dir: std::path::PathBuf,
    hwmon_dir: Option<std::path::PathBuf>,
    caps: DeviceCapabilities,
}

/// Linux AMDGPU sysfs telemetry provider reading `/sys/class/drm/card*/device`.
pub struct AmdSysfsTelemetryProvider {
    #[cfg(target_os = "linux")]
    cards: Vec<AmdCardEntry>,
    #[cfg(target_os = "linux")]
    origin: Instant,
}

impl AmdSysfsTelemetryProvider {
    /// Scans `/sys/class/drm/card*/device` on Linux for AMD GPUs (`vendor == 0x1002`).
    ///
    /// Returns `Err(CoreWeirError::Backend)` on non-Linux operating systems or when
    /// no AMD DRM devices are present.
    #[cfg(target_os = "linux")]
    pub fn discover() -> Result<Self> {
        use std::fs;
        use std::path::Path;

        let drm_root = Path::new("/sys/class/drm");
        let entries = fs::read_dir(drm_root).map_err(|err| {
            CoreWeirError::Backend(format!("Failed to scan /sys/class/drm: {err}"))
        })?;

        let mut card_dirs: Vec<std::path::PathBuf> = entries
            .flatten()
            .filter_map(|e| {
                let name = e.file_name().to_string_lossy().into_owned();
                if name.starts_with("card") && !name.contains('-') {
                    Some(e.path().join("device"))
                } else {
                    None
                }
            })
            .collect();
        card_dirs.sort();

        let mut cards = Vec::new();
        for device_dir in card_dirs {
            let vendor_raw = match fs::read_to_string(device_dir.join("vendor")) {
                Ok(v) => v,
                Err(_) => continue,
            };
            if !vendor_raw.trim().eq_ignore_ascii_case("0x1002") {
                continue;
            }

            let hwmon_dir = find_first_hwmon_dir(&device_dir);
            let total_memory_bytes = fs::read_to_string(device_dir.join("mem_info_vram_total"))
                .ok()
                .and_then(|s| parse_sysfs_u64(&s))
                .unwrap_or(0);
            let pci_bus_id = fs::read_to_string(device_dir.join("uevent"))
                .ok()
                .and_then(|s| parse_uevent_field(&s, "PCI_SLOT_NAME"));
            let product_name = fs::read_to_string(device_dir.join("product_name"))
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| {
                    let dev_id = fs::read_to_string(device_dir.join("device"))
                        .ok()
                        .map(|s| s.trim().to_string())
                        .unwrap_or_else(|| "unknown".to_string());
                    format!("AMD GPU ({dev_id})")
                });

            let idx = cards.len() as u32;
            let caps = DeviceCapabilities {
                device_index: idx,
                name: product_name,
                vendor: GpuVendor::Amd,
                compute_capability: None,
                total_compute_units: 0,
                min_partition_size: 0,
                partition_alignment: 0,
                l2_cache_bytes: 0,
                total_memory_bytes,
                pci_bus_id,
                partition_capability: crate::backend::PartitionCapability::None,
                supports_balanced_wq: false,
                supports_power_cap: false,
                supports_hw_energy: false,
                is_simulated: false,
            };
            cards.push(AmdCardEntry {
                device_dir,
                hwmon_dir,
                caps,
            });
        }

        if cards.is_empty() {
            return Err(CoreWeirError::Backend(
                "No AMD GPU devices (vendor 0x1002) found under /sys/class/drm".to_string(),
            ));
        }
        Ok(Self {
            cards,
            origin: Instant::now(),
        })
    }

    /// Always returns `Err(CoreWeirError::Backend)` on non-Linux platforms.
    #[cfg(not(target_os = "linux"))]
    pub fn discover() -> Result<Self> {
        Err(CoreWeirError::Backend(
            "AMDGPU sysfs telemetry is only available on Linux".to_string(),
        ))
    }
}

#[cfg(target_os = "linux")]
fn find_first_hwmon_dir(device_dir: &std::path::Path) -> Option<std::path::PathBuf> {
    let hwmon_root = device_dir.join("hwmon");
    let mut dirs: Vec<std::path::PathBuf> = std::fs::read_dir(hwmon_root)
        .ok()?
        .flatten()
        .filter_map(|e| {
            let name = e.file_name().to_string_lossy().into_owned();
            if name.starts_with("hwmon") {
                Some(e.path())
            } else {
                None
            }
        })
        .collect();
    dirs.sort();
    dirs.into_iter().next()
}

#[cfg(any(target_os = "linux", test))]
fn parse_sysfs_u64(raw: &str) -> Option<u64> {
    raw.trim().parse::<u64>().ok()
}

#[cfg(any(target_os = "linux", test))]
fn parse_amd_millidegrees_to_c(raw: &str) -> Option<u32> {
    let mc = parse_sysfs_u64(raw)?;
    Some((mc / 1000) as u32)
}

#[cfg(any(target_os = "linux", test))]
fn parse_amd_microwatts_to_w(raw: &str) -> Option<f64> {
    let uw = parse_sysfs_u64(raw)?;
    Some((uw as f64) / 1_000_000.0)
}

/// Selects AMD junction temperature (`temp2_input`/`temp2_crit`) first, falling back to
/// edge temperature (`temp1_input`/`temp1_crit`), and defaulting slowdown only if no `*_crit`
/// threshold is exposed.
#[cfg(any(target_os = "linux", test))]
fn select_amd_temp_and_slowdown(
    temp2_input: Option<u32>,
    temp2_crit: Option<u32>,
    temp1_input: Option<u32>,
    temp1_crit: Option<u32>,
) -> (Option<u32>, u32) {
    if let Some(t2) = temp2_input {
        let crit = temp2_crit
            .filter(|&c| (50..=130).contains(&c))
            .or_else(|| temp1_crit.filter(|&c| (50..=130).contains(&c)))
            .unwrap_or(105);
        return (Some(t2), crit);
    }
    let crit = temp1_crit
        .filter(|&c| (50..=130).contains(&c))
        .unwrap_or(95);
    (temp1_input, crit)
}

#[cfg(any(target_os = "linux", test))]
fn parse_uevent_field(raw: &str, key: &str) -> Option<String> {
    for line in raw.lines() {
        if let Some((k, v)) = line.split_once('=') {
            if k.trim() == key {
                let val = v.trim();
                if !val.is_empty() {
                    return Some(val.to_string());
                }
            }
        }
    }
    None
}

impl TelemetryProvider for AmdSysfsTelemetryProvider {
    fn backend_name(&self) -> &'static str {
        "amdgpu_sysfs"
    }

    #[cfg(target_os = "linux")]
    fn device_count(&self) -> u32 {
        self.cards.len() as u32
    }

    #[cfg(not(target_os = "linux"))]
    fn device_count(&self) -> u32 {
        0
    }

    #[cfg(target_os = "linux")]
    fn device_capabilities(&self, device_index: u32) -> Result<DeviceCapabilities> {
        self.cards
            .get(device_index as usize)
            .map(|c| c.caps.clone())
            .ok_or_else(|| {
                CoreWeirError::Backend(format!(
                    "AMDGPU device_index {device_index} out of bounds (count={})",
                    self.cards.len()
                ))
            })
    }

    #[cfg(not(target_os = "linux"))]
    fn device_capabilities(&self, _device_index: u32) -> Result<DeviceCapabilities> {
        Err(CoreWeirError::Backend(
            "AMDGPU sysfs telemetry is only available on Linux".to_string(),
        ))
    }

    #[cfg(target_os = "linux")]
    fn snapshot(&self, device_index: u32) -> Result<GpuSnapshot> {
        use std::fs;

        let card = self.cards.get(device_index as usize).ok_or_else(|| {
            CoreWeirError::Backend(format!(
                "AMDGPU device_index {device_index} out of bounds (count={})",
                self.cards.len()
            ))
        })?;

        let gpu_util_pct = fs::read_to_string(card.device_dir.join("gpu_busy_percent"))
            .ok()
            .and_then(|s| parse_sysfs_u64(&s))
            .map(|v| v.min(100) as u32);
        let mem_util_pct = fs::read_to_string(card.device_dir.join("mem_busy_percent"))
            .ok()
            .and_then(|s| parse_sysfs_u64(&s))
            .map(|v| v.min(100) as u32);

        let (temp_c, temp_slowdown_c, power_w, power_limit_w) = if let Some(hwmon) = &card.hwmon_dir
        {
            let t2 = fs::read_to_string(hwmon.join("temp2_input"))
                .ok()
                .and_then(|s| parse_amd_millidegrees_to_c(&s));
            let t2_crit = fs::read_to_string(hwmon.join("temp2_crit"))
                .ok()
                .and_then(|s| parse_amd_millidegrees_to_c(&s));
            let t1 = fs::read_to_string(hwmon.join("temp1_input"))
                .ok()
                .and_then(|s| parse_amd_millidegrees_to_c(&s));
            let t1_crit = fs::read_to_string(hwmon.join("temp1_crit"))
                .ok()
                .and_then(|s| parse_amd_millidegrees_to_c(&s));
            let (temp_sel, slowdown_sel) = select_amd_temp_and_slowdown(t2, t2_crit, t1, t1_crit);

            let p = fs::read_to_string(hwmon.join("power1_average"))
                .ok()
                .and_then(|s| parse_amd_microwatts_to_w(&s))
                .or_else(|| {
                    fs::read_to_string(hwmon.join("power1_input"))
                        .ok()
                        .and_then(|s| parse_amd_microwatts_to_w(&s))
                });
            let cap = fs::read_to_string(hwmon.join("power1_cap"))
                .ok()
                .and_then(|s| parse_amd_microwatts_to_w(&s));
            (temp_sel, slowdown_sel, p, cap)
        } else {
            (None, 95, None, None)
        };

        Ok(GpuSnapshot {
            timestamp_s: self.origin.elapsed().as_secs_f64(),
            power_w,
            power_limit_w,
            temp_c,
            temp_slowdown_c,
            sm_clock_mhz: None,
            mem_clock_mhz: None,
            gpu_util_pct,
            mem_util_pct,
            throttle_mask: None,
            throttle_labels: Vec::new(),
            energy_mj: None,
        })
    }

    #[cfg(not(target_os = "linux"))]
    fn snapshot(&self, _device_index: u32) -> Result<GpuSnapshot> {
        Err(CoreWeirError::Backend(
            "AMDGPU sysfs telemetry is only available on Linux".to_string(),
        ))
    }

    fn is_simulated(&self) -> bool {
        false
    }
}

struct SimTelemetrySlot {
    caps: DeviceCapabilities,
    snapshot: GpuSnapshot,
    last_sample_s: f64,
}

/// Thread-safe deterministic multi-GPU telemetry provider for CI and cluster simulation.
///
/// Explicitly reports `is_simulated() == true` and enforces `vendor == GpuVendor::Simulated`
/// on every reported [`DeviceCapabilities`].
pub struct SimulatedTelemetryProvider {
    slots: Mutex<Vec<SimTelemetrySlot>>,
    origin: Instant,
}

impl SimulatedTelemetryProvider {
    /// Constructs a simulated telemetry provider from `caps` (enforcing `is_simulated = true`).
    pub fn new(caps: Vec<DeviceCapabilities>) -> Self {
        let slots = caps
            .into_iter()
            .enumerate()
            .map(|(i, mut c)| {
                c.device_index = i as u32;
                c.vendor = GpuVendor::Simulated;
                c.is_simulated = true;
                let snapshot = GpuSnapshot {
                    timestamp_s: 0.0,
                    power_w: Some(48.0),
                    power_limit_w: Some(150.0),
                    temp_c: Some(54),
                    temp_slowdown_c: 87,
                    sm_clock_mhz: Some(1860),
                    mem_clock_mhz: Some(14001),
                    gpu_util_pct: Some(28),
                    mem_util_pct: Some(18),
                    throttle_mask: Some(0),
                    throttle_labels: Vec::new(),
                    energy_mj: Some(0),
                };
                SimTelemetrySlot {
                    caps: c,
                    snapshot,
                    last_sample_s: 0.0,
                }
            })
            .collect();
        Self {
            slots: Mutex::new(slots),
            origin: Instant::now(),
        }
    }

    /// Convenience constructor creating `num_gpus` simulated RTX 5080-like telemetry devices.
    pub fn rtx5080_cluster(num_gpus: u32) -> Self {
        let count = num_gpus.max(1);
        let caps = (0..count)
            .map(|idx| {
                SimulatedGpuBackend::rtx5080_like(idx, &[8, 16, 24])
                    .capabilities()
                    .clone()
            })
            .collect();
        Self::new(caps)
    }

    /// Replaces the stored telemetry snapshot for `device_index`.
    pub fn update_snapshot(&self, device_index: u32, snapshot: GpuSnapshot) -> Result<()> {
        let mut guard = self.slots.lock().unwrap_or_else(|e| e.into_inner());
        let len = guard.len();
        let slot = guard.get_mut(device_index as usize).ok_or_else(|| {
            CoreWeirError::Backend(format!(
                "Simulated device_index {device_index} out of bounds (count={len})"
            ))
        })?;
        slot.snapshot = snapshot;
        slot.last_sample_s = self.origin.elapsed().as_secs_f64();
        Ok(())
    }

    /// Injects a thermal spike (and optional thermal throttle bitmask) on `device_index`.
    pub fn inject_thermal_spike(
        &self,
        device_index: u32,
        temp_c: u32,
        throttled: bool,
    ) -> Result<()> {
        let mut guard = self.slots.lock().unwrap_or_else(|e| e.into_inner());
        let len = guard.len();
        let slot = guard.get_mut(device_index as usize).ok_or_else(|| {
            CoreWeirError::Backend(format!(
                "Simulated device_index {device_index} out of bounds (count={len})"
            ))
        })?;
        slot.snapshot.temp_c = Some(temp_c);
        let mut mask = slot.snapshot.throttle_mask.unwrap_or(0);
        if throttled {
            mask |= THERMAL_THROTTLE_MASK;
        } else {
            mask &= !THERMAL_THROTTLE_MASK;
        }
        slot.snapshot.throttle_mask = Some(mask);
        slot.snapshot.throttle_labels = decode_throttle_reasons(mask);
        Ok(())
    }
}

impl TelemetryProvider for SimulatedTelemetryProvider {
    fn backend_name(&self) -> &'static str {
        "simulated"
    }

    fn device_count(&self) -> u32 {
        self.slots.lock().unwrap_or_else(|e| e.into_inner()).len() as u32
    }

    fn device_capabilities(&self, device_index: u32) -> Result<DeviceCapabilities> {
        let guard = self.slots.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .get(device_index as usize)
            .map(|s| s.caps.clone())
            .ok_or_else(|| {
                CoreWeirError::Backend(format!(
                    "Simulated device_index {device_index} out of bounds (count={})",
                    guard.len()
                ))
            })
    }

    fn snapshot(&self, device_index: u32) -> Result<GpuSnapshot> {
        let mut guard = self.slots.lock().unwrap_or_else(|e| e.into_inner());
        let len = guard.len();
        let slot = guard.get_mut(device_index as usize).ok_or_else(|| {
            CoreWeirError::Backend(format!(
                "Simulated device_index {device_index} out of bounds (count={len})"
            ))
        })?;

        let now_s = self.origin.elapsed().as_secs_f64();
        let dt = (now_s - slot.last_sample_s).max(0.0);
        if let (Some(pwr), Some(e_mj)) = (slot.snapshot.power_w, slot.snapshot.energy_mj) {
            let add_mj = (pwr * dt * 1000.0).round().max(0.0) as u64;
            slot.snapshot.energy_mj = Some(e_mj.wrapping_add(add_mj));
        }
        slot.last_sample_s = now_s;
        let mut snap = slot.snapshot.clone();
        snap.timestamp_s = now_s;
        Ok(snap)
    }

    fn set_power_limit_w(&self, device_index: u32, watts: f64) -> Result<bool> {
        if !watts.is_finite() || !(40.0..=500.0).contains(&watts) {
            return Err(CoreWeirError::Backend(format!(
                "Simulated power limit {watts} W outside valid range [40, 500] W"
            )));
        }
        let mut guard = self.slots.lock().unwrap_or_else(|e| e.into_inner());
        let len = guard.len();
        let slot = guard.get_mut(device_index as usize).ok_or_else(|| {
            CoreWeirError::Backend(format!(
                "Simulated device_index {device_index} out of bounds (count={len})"
            ))
        })?;
        slot.snapshot.power_limit_w = Some(watts);
        if let Some(pwr) = slot.snapshot.power_w {
            if pwr > watts {
                slot.snapshot.power_w = Some(watts);
            }
        }
        Ok(true)
    }

    fn is_simulated(&self) -> bool {
        true
    }
}

/// Discovers the best available GPU telemetry provider in priority order:
///
/// 1. Live NVIDIA NVML (`#[cfg(feature = "nvml")]`)
/// 2. Live Linux AMDGPU sysfs (`/sys/class/drm/card*/device`)
/// 3. [`SimulatedTelemetryProvider`] with `simulated_gpus.max(1)` devices, ONLY when
///    `allow_simulated_fallback` is `true` (explicitly tagged `is_simulated() == true`).
pub fn discover_telemetry(
    allow_simulated_fallback: bool,
    simulated_gpus: u32,
) -> Result<Arc<dyn TelemetryProvider>> {
    let mut diagnostics = Vec::new();

    #[cfg(feature = "nvml")]
    match NvmlTelemetryProvider::discover() {
        Ok(nvml) => return Ok(Arc::new(nvml)),
        Err(err) => diagnostics.push(format!("nvml: {err}")),
    }
    #[cfg(not(feature = "nvml"))]
    diagnostics.push("nvml: disabled at compile time (enable --features nvml)".to_string());

    match AmdSysfsTelemetryProvider::discover() {
        Ok(amd) => return Ok(Arc::new(amd)),
        Err(err) => diagnostics.push(format!("amdgpu_sysfs: {err}")),
    }

    if allow_simulated_fallback {
        let count = simulated_gpus.max(1);
        return Ok(Arc::new(SimulatedTelemetryProvider::rtx5080_cluster(count)));
    }

    Err(CoreWeirError::Backend(format!(
        "No live GPU telemetry provider found ({}); enable simulated fallback explicitly if intended",
        diagnostics.join("; ")
    )))
}

struct GenericSamplerState {
    samples: Vec<GpuSnapshot>,
    first_error: Option<CoreWeirError>,
}

/// Vendor-neutral `Condvar`-driven background power and energy window sampler.
pub struct GenericPowerSampler {
    provider: Arc<dyn TelemetryProvider>,
    device_index: u32,
    stop_signal: Arc<(Mutex<bool>, Condvar)>,
    state: Arc<Mutex<GenericSamplerState>>,
    thread: Option<JoinHandle<()>>,
    start_instant: Instant,
    start_energy_mj: Option<u64>,
}

impl GenericPowerSampler {
    /// Starts sampling `provider` on `device_index` every `interval_ms` with pre-allocated capacity.
    pub fn start(
        provider: Arc<dyn TelemetryProvider>,
        device_index: u32,
        expected_window_ms: u64,
        interval_ms: u64,
    ) -> Result<Self> {
        let interval = Duration::from_millis(interval_ms.max(1));
        let cap = (expected_window_ms / interval_ms.max(1)) as usize + 32;

        let s0 = provider.snapshot(device_index)?;
        let start_instant = Instant::now();
        let start_energy_mj = s0.energy_mj;

        let mut samples = Vec::with_capacity(cap);
        samples.push(s0);

        let stop_signal = Arc::new((Mutex::new(false), Condvar::new()));
        let state = Arc::new(Mutex::new(GenericSamplerState {
            samples,
            first_error: None,
        }));

        let prov_bg = Arc::clone(&provider);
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
                    match prov_bg.snapshot(device_index) {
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
            provider,
            device_index,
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

        let s_end = self.provider.snapshot(self.device_index)?;
        let duration_s = self.start_instant.elapsed().as_secs_f64().max(1e-6);

        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(err) = guard.first_error.take() {
            return Err(err);
        }
        guard.samples.push(s_end);

        compute_energy_window_with_source(
            &guard.samples,
            duration_s,
            self.start_energy_mj,
            self.provider.backend_name(),
            self.provider.is_simulated(),
        )
    }
}

impl Drop for GenericPowerSampler {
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

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn pci_bus_id_normalization_matches_4_and_8_digit_domains() {
        assert_eq!(
            normalize_pci_bus_id("0000:01:00.0"),
            Some("00000000:01:00.0".to_string())
        );
        assert_eq!(
            normalize_pci_bus_id("00000000:01:00.0"),
            Some("00000000:01:00.0".to_string())
        );
        assert_eq!(
            normalize_pci_bus_id("0000:AB:0C.1"),
            Some("00000000:ab:0c.1".to_string())
        );
        assert_eq!(normalize_pci_bus_id("invalid"), None);
    }

    #[test]
    fn simulated_telemetry_provider_and_generic_sampler_work() {
        assert_send_sync::<SimulatedTelemetryProvider>();
        assert_send_sync::<AmdSysfsTelemetryProvider>();

        let prov = Arc::new(SimulatedTelemetryProvider::rtx5080_cluster(2));
        assert!(prov.is_simulated());
        assert_eq!(prov.backend_name(), "simulated");
        assert_eq!(prov.device_count(), 2);

        let caps0 = prov.device_capabilities(0).unwrap();
        assert!(caps0.is_simulated);
        assert_eq!(caps0.vendor, GpuVendor::Simulated);
        assert!(prov.device_capabilities(2).is_err());

        prov.inject_thermal_spike(1, 88, true).unwrap();
        let snap1 = prov.snapshot(1).unwrap();
        assert_eq!(snap1.temp_c, Some(88));
        assert!(snap1.is_thermal_throttled());

        assert!(prov.set_power_limit_w(0, 110.0).unwrap());
        assert!(prov.set_power_limit_w(0, 10.0).is_err());

        // Condvar immediate teardown test (< 250ms despite 2000ms interval) + honest simulated label.
        let sampler = GenericPowerSampler::start(
            Arc::clone(&prov) as Arc<dyn TelemetryProvider>,
            0,
            2000,
            2000,
        )
        .unwrap();
        std::thread::sleep(Duration::from_millis(25));
        let t_stop = Instant::now();
        let win = sampler.stop().unwrap();
        let stop_ms = t_stop.elapsed().as_secs_f64() * 1000.0;
        assert!(stop_ms < 250.0, "Condvar stop took {stop_ms:.1} ms");
        assert!(win.samples >= 2);
        assert!(win.power_samples >= 2);
        assert!(win.is_simulated);
        assert_eq!(win.energy_source, "simulated_trapezoid");
        assert!(win.trap_energy_j > 0.0);

        // Zero-power snapshots must return Err from GenericPowerSampler::stop().
        let mut no_power = GpuSnapshot::synthetic(55, 87, 10, 0);
        no_power.power_w = None;
        no_power.energy_mj = None;
        prov.update_snapshot(1, no_power).unwrap();
        let bad_sampler = GenericPowerSampler::start(
            Arc::clone(&prov) as Arc<dyn TelemetryProvider>,
            1,
            100,
            50,
        )
        .unwrap();
        assert!(bad_sampler.stop().is_err());
    }

    #[test]
    fn amd_sysfs_parsers_and_junction_selection_work() {
        assert_eq!(parse_amd_millidegrees_to_c("62000\n"), Some(62));
        assert!((parse_amd_microwatts_to_w("125500000\n").unwrap() - 125.5).abs() < 1e-6);
        assert_eq!(
            parse_uevent_field("DRIVER=amdgpu\nPCI_SLOT_NAME=0000:03:00.0\n", "PCI_SLOT_NAME"),
            Some("0000:03:00.0".to_string())
        );

        // Prefer junction (temp2) + temp2_crit when present.
        assert_eq!(
            select_amd_temp_and_slowdown(Some(84), Some(110), Some(68), Some(95)),
            (Some(84), 110)
        );
        // Fall back to edge (temp1) + temp1_crit when temp2 is absent.
        assert_eq!(
            select_amd_temp_and_slowdown(None, None, Some(68), Some(92)),
            (Some(68), 92)
        );
        // Default slowdown only when *_crit is absent.
        assert_eq!(
            select_amd_temp_and_slowdown(Some(80), None, Some(65), None),
            (Some(80), 105)
        );
    }

    #[cfg(feature = "nvml")]
    #[test]
    fn nvml_telemetry_provider_and_discovery_live() {
        assert_send_sync::<NvmlTelemetryProvider>();

        match crate::nvml::NvmlMonitor::device_count() {
            Ok(c) if c >= 1 => {}
            Ok(_) | Err(_) if !cfg!(feature = "live-gpu-tests") => return,
            Ok(_) => panic!("live-gpu-tests enabled, expected at least one NVIDIA GPU"),
            Err(e) => panic!("live-gpu-tests enabled, NVML device_count failed: {e}"),
        }

        let prov = discover_telemetry(false, 0).expect("live NVML discovery");
        assert_eq!(prov.backend_name(), "nvml");
        assert!(!prov.is_simulated());
        assert!(prov.device_count() >= 1);

        let caps = prov.device_capabilities(0).expect("device 0 caps");
        assert_eq!(caps.vendor, GpuVendor::Nvidia);
        assert!(!caps.is_simulated);
        assert!(caps.total_memory_bytes > 0);
        assert!(caps.pci_bus_id.is_some());

        let snap = prov.snapshot(0).expect("device 0 snapshot");
        assert!(snap.power_w.is_some());
        assert!(snap.temp_c.is_some());

        let sampler = GenericPowerSampler::start(Arc::clone(&prov), 0, 200, 20)
            .expect("start generic sampler on live NVML");
        std::thread::sleep(Duration::from_millis(60));
        let win = sampler.stop().expect("stop generic sampler");
        assert!(win.samples >= 2);
        assert!(win.power_samples >= 2);
        assert!(!win.is_simulated);
        assert_eq!(win.energy_source, "nvml_power_trapezoid");
        assert!(win.mean_power_w > 0.0);
    }
}
