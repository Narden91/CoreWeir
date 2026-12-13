//! Portable multi-vendor GPU telemetry discovery and generic `Condvar` power sampling.
//!
//! Provides a unified [`TelemetryProvider`] trait across:
//! - [`NvmlTelemetryProvider`] (`#[cfg(feature = "nvml")]`): live NVIDIA telemetry and
//!   power-limit control via NVML across all visible NVIDIA GPUs, matching optional CUDA
//!   device metadata strictly by normalized PCI bus ID (never assuming CUDA ordinal == NVML index).
//! - [`AmdSysfsTelemetryProvider`]: Linux AMDGPU sysfs (`/sys/class/drm/card*/device`)
//!   reader preferring junction temperature (`temp2_input`/`temp2_crit` with `temp1` fallback)
//!   and `power1_average`/`power1_input` fallback.
//! - [`discover_telemetry`]: ordered live hardware discovery (NVML -> AMDGPU sysfs),
//!   returning `Err(CoreWeirError::TelemetryUnavailable)` with underlying diagnostics if no
//!   live provider is found.
//! - [`GenericPowerSampler`]: `Condvar`-driven dual energy sampler over any
//!   `Arc<dyn TelemetryProvider>` with honest provider-labeled energy sources and
//!   zero-power window rejection.

use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crate::backend::DeviceCapabilities;
#[cfg(any(feature = "nvml", target_os = "linux", test))]
use crate::backend::GpuVendor;
use crate::error::{CoreWeirError, Result};
#[cfg(all(feature = "nvml", any(feature = "cuda", feature = "driver")))]
use crate::_internal::pci::normalize_pci_bus_id;
use crate::nvml::{
    compute_energy_window_with_bounds, EnergyWindow, GpuProcessInfo, GpuSnapshot, NvmlSystemInfo,
};

/// Thread-safe telemetry and power-control interface across physical GPU vendors.
pub trait TelemetryProvider: Send + Sync {
    /// Short identifier for the telemetry backend (`"nvml"`, `"amdgpu_sysfs"`).
    fn backend_name(&self) -> &'static str;

    /// Number of GPUs visible through this provider.
    fn device_count(&self) -> u32;

    /// Hardware capability descriptor for `device_index`.
    fn device_capabilities(&self, device_index: u32) -> Result<DeviceCapabilities>;

    /// Captures a live [`GpuSnapshot`] for `device_index`.
    fn snapshot(&self, device_index: u32) -> Result<GpuSnapshot>;

    /// Reads the cumulative hardware energy counter in millijoules (`None` if unsupported).
    fn read_energy_mj(&self, device_index: u32) -> Result<Option<u64>> {
        Ok(self.snapshot(device_index)?.energy_mj)
    }

    /// Supported `(min_w, max_w)` power management limit bounds in Watts (`None` if unsupported).
    fn power_limit_bounds_w(&self, _device_index: u32) -> Result<Option<(f64, f64)>> {
        Ok(None)
    }

    /// Attempts to set the power management cap in Watts (`Ok(false)` if unsupported/unprivileged).
    fn set_power_limit_w(&self, _device_index: u32, _watts: f64) -> Result<bool> {
        Ok(false)
    }

    /// Active compute and graphics GPU processes on `device_index`.
    fn running_processes(&self, _device_index: u32) -> Result<Vec<GpuProcessInfo>> {
        Ok(Vec::new())
    }

    /// Driver, NVML, and device compute-mode metadata for `device_index`.
    fn system_info(&self, _device_index: u32) -> NvmlSystemInfo {
        NvmlSystemInfo::default()
    }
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
    /// When compiled with `feature = "cuda"` or `feature = "driver"`, attaches CUDA SM and
    /// Green-Context metadata strictly by matching normalized PCI bus IDs rather than assuming
    /// CUDA ordinal == NVML index.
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

        #[cfg(all(not(feature = "cuda"), feature = "driver"))]
        let cuda_by_pci: std::collections::HashMap<String, crate::silicon::CudaDeviceMeta> = {
            let mut map = std::collections::HashMap::new();
            if let Ok(drv) = crate::cuda_driver::CudaDriver::load() {
                if let Ok(cuda_count) = drv.device_count() {
                    for cuda_idx in 0..cuda_count {
                        if let Ok(ctx) = drv.open_context(cuda_idx) {
                            let meta = ctx.meta().clone();
                            if let Some(norm) = normalize_pci_bus_id(&meta.pci_bus_id) {
                                map.insert(norm, meta);
                            }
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
            let power_bounds_w = mon.power_limit_bounds_w().ok().flatten();
            let power_default_limit_w = mon.power_default_limit_w();
            #[cfg_attr(not(any(feature = "cuda", feature = "driver")), allow(unused_mut))]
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
                supports_power_cap: mon.supports_power_cap(),
                supports_hw_energy: mon.read_energy_mj().ok().flatten().is_some(),
                power_bounds_w,
                power_default_limit_w,
            };

            #[cfg(any(feature = "cuda", feature = "driver"))]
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

    fn power_limit_bounds_w(&self, device_index: u32) -> Result<Option<(f64, f64)>> {
        self.monitor(device_index)?.power_limit_bounds_w()
    }

    fn set_power_limit_w(&self, device_index: u32, watts: f64) -> Result<bool> {
        self.monitor(device_index)?.set_power_limit_w(watts)
    }

    fn running_processes(&self, device_index: u32) -> Result<Vec<GpuProcessInfo>> {
        self.monitor(device_index)?.running_processes()
    }

    fn system_info(&self, device_index: u32) -> NvmlSystemInfo {
        self.monitors
            .get(device_index as usize)
            .map(crate::nvml::NvmlMonitor::system_info)
            .unwrap_or_default()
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
    /// Returns `Err(CoreWeirError::TelemetryUnavailable)` on non-Linux operating systems or when
    /// no AMD DRM devices are present.
    #[cfg(target_os = "linux")]
    pub fn discover() -> Result<Self> {
        use std::fs;
        use std::path::Path;

        let drm_root = Path::new("/sys/class/drm");
        let entries = fs::read_dir(drm_root).map_err(|err| {
            CoreWeirError::TelemetryUnavailable(format!("Failed to scan /sys/class/drm: {err}"))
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

            let (power_bounds_w, power_default_limit_w) = if let Some(hwmon) = &hwmon_dir {
                let min_w = fs::read_to_string(hwmon.join("power1_cap_min"))
                    .ok()
                    .and_then(|s| parse_amd_microwatts_to_w(&s));
                let max_w = fs::read_to_string(hwmon.join("power1_cap_max"))
                    .ok()
                    .and_then(|s| parse_amd_microwatts_to_w(&s));
                let def_w = fs::read_to_string(hwmon.join("power1_cap_default"))
                    .ok()
                    .and_then(|s| parse_amd_microwatts_to_w(&s));
                let bounds = match (min_w, max_w) {
                    (Some(lo), Some(hi)) if hi >= lo && hi > 0.0 => Some((lo, hi)),
                    _ => None,
                };
                (bounds, def_w)
            } else {
                (None, None)
            };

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
                power_bounds_w,
                power_default_limit_w,
            };
            cards.push(AmdCardEntry {
                device_dir,
                hwmon_dir,
                caps,
            });
        }

        if cards.is_empty() {
            return Err(CoreWeirError::TelemetryUnavailable(
                "No AMD GPU devices (vendor 0x1002) found under /sys/class/drm".to_string(),
            ));
        }
        Ok(Self {
            cards,
            origin: Instant::now(),
        })
    }

    /// Always returns `Err(CoreWeirError::TelemetryUnavailable)` on non-Linux platforms.
    #[cfg(not(target_os = "linux"))]
    pub fn discover() -> Result<Self> {
        Err(CoreWeirError::TelemetryUnavailable(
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
/// edge temperature (`temp1_input`/`temp1_crit`), returning `None` for `temp_slowdown_c`
/// when no valid `*_crit` threshold is exposed.
#[cfg(any(target_os = "linux", test))]
fn select_amd_temp_and_slowdown(
    temp2_input: Option<u32>,
    temp2_crit: Option<u32>,
    temp1_input: Option<u32>,
    temp1_crit: Option<u32>,
) -> (Option<u32>, Option<u32>) {
    if let Some(t2) = temp2_input {
        let crit = temp2_crit
            .filter(|&c| (40..=135).contains(&c))
            .or_else(|| temp1_crit.filter(|&c| (40..=135).contains(&c)));
        return (Some(t2), crit);
    }
    let crit = temp1_crit.filter(|&c| (40..=135).contains(&c));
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
        Err(CoreWeirError::TelemetryUnavailable(
            "AMDGPU sysfs telemetry is only available on Linux".to_string(),
        ))
    }

    #[cfg(target_os = "linux")]
    fn power_limit_bounds_w(&self, device_index: u32) -> Result<Option<(f64, f64)>> {
        self.cards
            .get(device_index as usize)
            .map(|c| c.caps.power_bounds_w)
            .ok_or_else(|| {
                CoreWeirError::Backend(format!(
                    "AMDGPU device_index {device_index} out of bounds (count={})",
                    self.cards.len()
                ))
            })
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
        let mem_used_bytes = fs::read_to_string(card.device_dir.join("mem_info_vram_used"))
            .ok()
            .and_then(|s| parse_sysfs_u64(&s));
        let mem_free_bytes = mem_used_bytes.and_then(|used| {
            let total = card.caps.total_memory_bytes;
            if total >= used && total > 0 {
                Some(total - used)
            } else {
                None
            }
        });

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
            (None, None, None, None)
        };

        Ok(GpuSnapshot {
            timestamp_s: self.origin.elapsed().as_secs_f64(),
            power_w,
            power_limit_w,
            power_default_limit_w: card.caps.power_default_limit_w,
            temp_c,
            temp_slowdown_c,
            gpu_util_pct,
            mem_util_pct,
            mem_used_bytes,
            mem_free_bytes,
            ..GpuSnapshot::default()
        })
    }

    #[cfg(not(target_os = "linux"))]
    fn snapshot(&self, _device_index: u32) -> Result<GpuSnapshot> {
        Err(CoreWeirError::TelemetryUnavailable(
            "AMDGPU sysfs telemetry is only available on Linux".to_string(),
        ))
    }
}

/// Discovers the best available live GPU telemetry provider in priority order:
///
/// 1. Live NVIDIA NVML (`#[cfg(feature = "nvml")]`)
/// 2. Live Linux AMDGPU sysfs (`/sys/class/drm/card*/device`)
///
/// Returns `Err(CoreWeirError::TelemetryUnavailable)` with diagnostics if no live hardware
/// telemetry provider is present.
pub fn discover_telemetry() -> Result<Arc<dyn TelemetryProvider>> {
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

    Err(CoreWeirError::TelemetryUnavailable(format!(
        "No live GPU telemetry provider found ({})",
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

        let start_instant = Instant::now();
        let s0 = provider.snapshot(device_index)?;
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
            if let Err(payload) = handle.join() {
                let msg = if let Some(s) = payload.downcast_ref::<&str>() {
                    (*s).to_string()
                } else if let Some(s) = payload.downcast_ref::<String>() {
                    s.clone()
                } else {
                    "unknown panic".to_string()
                };
                return Err(CoreWeirError::Backend(format!(
                    "GenericPowerSampler background thread panicked: {msg}"
                )));
            }
        }

        let s_end = self.provider.snapshot(self.device_index)?;
        let wall_duration_s = self.start_instant.elapsed().as_secs_f64().max(1e-6);

        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(err) = guard.first_error.take() {
            return Err(err);
        }
        guard.samples.push(s_end);
        let duration_s = guard
            .samples
            .last()
            .zip(guard.samples.first())
            .map(|(b, a)| b.timestamp_s - a.timestamp_s)
            .filter(|dt| dt.is_finite() && *dt > 1e-6)
            .unwrap_or(wall_duration_s);

        let max_bound_w = self
            .provider
            .power_limit_bounds_w(self.device_index)
            .ok()
            .flatten()
            .map(|(_, hi)| hi);
        compute_energy_window_with_bounds(
            &guard.samples,
            duration_s,
            self.start_energy_mj,
            self.provider.backend_name(),
            max_bound_w,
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
    use crate::_internal::pci::normalize_pci_bus_id;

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
    fn amd_sysfs_parsers_and_junction_selection_work() {
        assert_send_sync::<AmdSysfsTelemetryProvider>();
        assert_eq!(parse_amd_millidegrees_to_c("62000\n"), Some(62));
        assert!((parse_amd_microwatts_to_w("125500000\n").unwrap() - 125.5).abs() < 1e-6);
        assert_eq!(
            parse_uevent_field("DRIVER=amdgpu\nPCI_SLOT_NAME=0000:03:00.0\n", "PCI_SLOT_NAME"),
            Some("0000:03:00.0".to_string())
        );

        // Prefer junction (temp2) + temp2_crit when present.
        assert_eq!(
            select_amd_temp_and_slowdown(Some(84), Some(110), Some(68), Some(95)),
            (Some(84), Some(110))
        );
        // Fall back to edge (temp1) + temp1_crit when temp2 is absent.
        assert_eq!(
            select_amd_temp_and_slowdown(None, None, Some(68), Some(92)),
            (Some(68), Some(92))
        );
        // Missing *_crit yields None rather than inventing a magic slowdown threshold.
        assert_eq!(
            select_amd_temp_and_slowdown(Some(80), None, Some(65), None),
            (Some(80), None)
        );
    }

    #[test]
    fn discover_telemetry_never_returns_simulated_and_fails_cleanly_without_hw() {
        #[cfg(all(not(feature = "nvml"), not(target_os = "linux")))]
        assert!(matches!(
            discover_telemetry(),
            Err(CoreWeirError::TelemetryUnavailable(_))
        ));

        match discover_telemetry() {
            Ok(prov) => {
                assert_ne!(prov.backend_name(), "simulated");
                assert!(prov.device_count() >= 1);
                let caps = prov.device_capabilities(0).expect("device 0 capabilities");
                assert!(matches!(caps.vendor, GpuVendor::Nvidia | GpuVendor::Amd));
            }
            Err(err) => {
                assert!(
                    matches!(err, CoreWeirError::TelemetryUnavailable(_)),
                    "expected TelemetryUnavailable, got {err}"
                );
            }
        }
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

        let prov = discover_telemetry().expect("live NVML discovery");
        assert_eq!(prov.backend_name(), "nvml");
        assert!(prov.device_count() >= 1);

        let caps = prov.device_capabilities(0).expect("device 0 caps");
        assert_eq!(caps.vendor, GpuVendor::Nvidia);
        assert!(caps.total_memory_bytes > 0);
        assert!(caps.pci_bus_id.is_some());
        #[cfg(any(feature = "cuda", feature = "driver"))]
        {
            assert!(
                caps.total_compute_units > 0,
                "expected CUDA/driver SM metadata to populate total_compute_units"
            );
            assert!(caps.compute_capability.is_some());
            assert_ne!(
                caps.partition_capability,
                crate::backend::PartitionCapability::None
            );
        }

        let snap = prov.snapshot(0).expect("device 0 snapshot");
        assert!(snap.power_w.is_some());
        assert!(snap.temp_c.is_some());
        assert!(snap.power_limit_w.is_some());

        let sys_info = prov.system_info(0);
        assert!(sys_info.driver_version.is_some());
        let procs = prov.running_processes(0).expect("provider running_processes");
        for proc_info in &procs {
            assert!(proc_info.pid > 0);
        }

        let sampler = GenericPowerSampler::start(Arc::clone(&prov), 0, 200, 20)
            .expect("start generic sampler on live NVML");
        std::thread::sleep(Duration::from_millis(60));
        let t_stop = Instant::now();
        let win = sampler.stop().expect("stop generic sampler");
        let stop_ms = t_stop.elapsed().as_secs_f64() * 1000.0;
        assert!(stop_ms < 250.0, "Condvar stop took {stop_ms:.1} ms");
        assert!(win.samples >= 2);
        assert!(win.power_samples >= 2);
        assert_eq!(win.energy_source, "nvml_power_trapezoid");
        assert!(win.mean_power_w > 0.0);
    }
}
