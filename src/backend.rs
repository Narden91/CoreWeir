//! Portable GPU compute-unit partitioning backend abstraction.
//!
//! Defines vendor-neutral capability metadata ([`DeviceCapabilities`]),
//! partition profiles ([`PartitionProfile`]), and the [`GpuPartitionBackend`]
//! trait implemented across two live CUDA tiers (`#[cfg(any(feature = "cuda", feature = "driver"))]`):
//!
//! 1. **Tier 1:** [`CudaGreenContextBackend`] — true hardware SM partitioning via
//!    CUDA Green Contexts (`CUgreenCtx`) and balanced submission workqueues.
//! 2. **Tier 2:** [`CudaStreamPriorityBackend`] — stream-priority scheduling fallback
//!    for GPUs/drivers without Green Context support (honestly reports
//!    `is_hardware_isolated() == false`).

use serde::{Deserialize, Serialize};

use crate::error::Result;

/// Physical GPU hardware vendor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum GpuVendor {
    /// NVIDIA GPU (CUDA / NVML).
    Nvidia,
    /// AMD GPU (ROCm / AMDGPU sysfs).
    Amd,
    /// Apple Silicon GPU (Metal).
    Apple,
    /// Intel GPU (Level Zero / SYCL).
    Intel,
    /// Unidentified GPU vendor.
    Unknown,
}

/// Hardware or logical execution-partitioning capability exposed by a device.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PartitionCapability {
    /// Hardware SM partitioning via CUDA Green Contexts (`CUgreenCtx`).
    HardwareGreenContext,
    /// Stream-priority queue scheduling without hard SM partitioning.
    StreamPriority,
    /// Software host-side dispatch gating.
    SoftwareQueue,
    /// No partitioning capability detected.
    None,
}

/// Honest hardware capability descriptor for a single physical GPU device.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeviceCapabilities {
    /// Zero-based device ordinal within the active provider/backend.
    pub device_index: u32,
    /// Human-readable GPU product name.
    pub name: String,
    /// GPU hardware vendor.
    pub vendor: GpuVendor,
    /// Optional architecture / compute capability string (e.g. `"12.0"`).
    pub compute_capability: Option<String>,
    /// Total compute units (NVIDIA SMs, AMD CUs, etc.). `0` if unavailable.
    pub total_compute_units: u32,
    /// Minimum hardware compute-unit partition size (`0` if unsupported).
    pub min_partition_size: u32,
    /// Hardware compute-unit alignment granularity (`0` if unsupported).
    pub partition_alignment: u32,
    /// Shared L2 cache capacity in bytes (`0` if unavailable).
    pub l2_cache_bytes: u64,
    /// Total device VRAM capacity in bytes (`0` if unavailable).
    pub total_memory_bytes: u64,
    /// PCI bus address string if discoverable (e.g. `"00000000:01:00.0"`).
    pub pci_bus_id: Option<String>,
    /// Strongest partitioning capability verified on this device.
    pub partition_capability: PartitionCapability,
    /// `true` iff hardware balanced workqueue isolation is supported.
    pub supports_balanced_wq: bool,
    /// `true` iff dynamic power limit capping is supported.
    pub supports_power_cap: bool,
    /// `true` iff a cumulative hardware energy counter is readable.
    pub supports_hw_energy: bool,
    /// Supported `(min_w, max_w)` power management limit bounds in Watts (`None` if unsupported).
    #[serde(default)]
    pub power_bounds_w: Option<(f64, f64)>,
    /// VBIOS default power management limit in Watts (`None` if unsupported).
    #[serde(default)]
    pub power_default_limit_w: Option<f64>,
}

/// Single selectable partition state exposed by a [`GpuPartitionBackend`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PartitionProfile {
    /// Zero-based index inside the backend's profile slice (`0` is unpartitioned).
    pub index: usize,
    /// Human-readable profile label (e.g. `"unpartitioned"`, `"green_16u_44b"`).
    pub label: String,
    /// Compute-unit allocation per workload class (`[urgent, background, ...]`).
    pub compute_units_per_class: Vec<u32>,
    /// Compute units available to urgent latency-sensitive work.
    pub urgent_units: u32,
    /// Compute units available to background throughput work.
    pub background_units: u32,
    /// `true` when partitioned / prioritized relative to the unpartitioned baseline.
    pub is_partitioned: bool,
    /// Isolation mechanism backing this profile.
    pub capability: PartitionCapability,
    /// Opaque raw urgent stream handle (`0` when not bound to a CUDA stream).
    pub urgent_stream: u64,
    /// Opaque raw background stream handle (`0` when not bound to a CUDA stream).
    pub background_stream: u64,
}

/// Portable control-plane interface for switching GPU execution partitions.
pub trait GpuPartitionBackend: Send {
    /// Hardware capabilities of the managed device.
    fn capabilities(&self) -> &DeviceCapabilities;

    /// All pre-allocated or logical partition profiles (`profiles()[0]` is unpartitioned).
    fn profiles(&self) -> &[PartitionProfile];

    /// Currently active profile index.
    fn active_index(&self) -> usize;

    /// Currently active [`PartitionProfile`].
    fn active_profile(&self) -> &PartitionProfile {
        &self.profiles()[self.active_index()]
    }

    /// Switches the active profile to `index`, returning host-side switch cost in milliseconds.
    fn select_profile(&mut self, index: usize) -> Result<f64>;

    /// Returns `true` iff this backend provides true hardware SM isolation.
    fn is_hardware_isolated(&self) -> bool {
        self.capabilities().partition_capability == PartitionCapability::HardwareGreenContext
    }
}

#[cfg(any(feature = "cuda", feature = "driver"))]
mod cuda_backends {
    use std::time::Instant;

    use super::*;
    use crate::controller::GreenContextPool;
    use crate::error::CoreWeirError;
    use crate::nvml::normalize_pci_bus_id;
    use crate::silicon::{query_device_meta, CudaDeviceMeta, CudaEvent, CudaStream, SiliconController};
    use crate::telemetry::TelemetryProvider;

    fn capabilities_from_cuda_meta(
        meta: &CudaDeviceMeta,
        partition_capability: PartitionCapability,
        telemetry: Option<&dyn TelemetryProvider>,
    ) -> DeviceCapabilities {
        let mut caps = DeviceCapabilities {
            device_index: meta.device_index.max(0) as u32,
            name: meta.sm_info.device_name.clone(),
            vendor: GpuVendor::Nvidia,
            compute_capability: Some(meta.sm_info.compute_capability.clone()),
            total_compute_units: meta.sm_info.total_sms.max(0) as u32,
            min_partition_size: meta.sm_info.min_partition_size.max(0) as u32,
            partition_alignment: meta.sm_info.coscheduled_alignment.max(0) as u32,
            l2_cache_bytes: (meta.sm_info.l2_cache_mb * 1024.0 * 1024.0)
                .round()
                .max(0.0) as u64,
            total_memory_bytes: (meta.sm_info.total_memory_mb * 1024.0 * 1024.0)
                .round()
                .max(0.0) as u64,
            pci_bus_id: if meta.pci_bus_id.is_empty() {
                None
            } else {
                Some(meta.pci_bus_id.clone())
            },
            partition_capability,
            supports_balanced_wq: partition_capability == PartitionCapability::HardwareGreenContext
                && meta.supports_balanced_wq,
            supports_power_cap: false,
            supports_hw_energy: false,
            power_bounds_w: None,
            power_default_limit_w: None,
        };

        apply_telemetry_caps(&mut caps, telemetry);
        caps
    }

    fn apply_telemetry_caps(
        caps: &mut DeviceCapabilities,
        telemetry: Option<&dyn TelemetryProvider>,
    ) {
        if let Some(prov) = telemetry {
            let count = prov.device_count();
            let target_pci = caps.pci_bus_id.as_deref().and_then(normalize_pci_bus_id);
            let matched_idx = (0..count).find(|&idx| {
                if let Some(ref want) = target_pci {
                    prov.device_capabilities(idx)
                        .ok()
                        .and_then(|c| c.pci_bus_id)
                        .as_deref()
                        .and_then(normalize_pci_bus_id)
                        .as_deref()
                        == Some(want.as_str())
                } else {
                    count == 1 && idx == caps.device_index
                }
            });
            if let Some(t_idx) = matched_idx {
                if let Ok(tcaps) = prov.device_capabilities(t_idx) {
                    caps.supports_power_cap = tcaps.supports_power_cap;
                    caps.supports_hw_energy = tcaps.supports_hw_energy;
                    caps.power_bounds_w = tcaps.power_bounds_w;
                    caps.power_default_limit_w = tcaps.power_default_limit_w;
                }
                return;
            }
        }

        #[cfg(feature = "nvml")]
        if telemetry.is_none() {
            let pci = caps.pci_bus_id.as_deref().unwrap_or("");
            if let Ok(mon) =
                crate::nvml::NvmlMonitor::open_matching_pci(pci, caps.device_index as i32)
            {
                caps.supports_power_cap = mon.supports_power_cap();
                caps.supports_hw_energy = mon.read_energy_mj().ok().flatten().is_some();
                caps.power_bounds_w = mon.power_limit_bounds_w().ok().flatten();
                caps.power_default_limit_w = mon.power_default_limit_w();
            }
        }
    }

    /// Tier-1 NVIDIA hardware SM partitioning backend backed by [`GreenContextPool`].
    pub struct CudaGreenContextBackend {
        pool: GreenContextPool,
        fence_event: CudaEvent,
        caps: DeviceCapabilities,
        profiles: Vec<PartitionProfile>,
        active_idx: usize,
    }

    impl CudaGreenContextBackend {
        /// Pre-allocates hardware Green Context splits for `urgent_targets` on `controller`'s
        /// device and attaches live NVML telemetry capabilities when available.
        pub fn new(controller: &SiliconController, urgent_targets: &[i32]) -> Result<Self> {
            Self::new_with_telemetry(controller, urgent_targets, None)
        }

        /// Pre-allocates hardware Green Context splits and merges capabilities from `telemetry`
        /// (or auto-discovers PCI-matched NVML when `telemetry` is `None`).
        pub fn new_with_telemetry(
            controller: &SiliconController,
            urgent_targets: &[i32],
            telemetry: Option<&dyn TelemetryProvider>,
        ) -> Result<Self> {
            let meta = query_device_meta(controller.device_index())?;
            if !meta.supports_green_ctx {
                return Err(CoreWeirError::Backend(format!(
                    "CUDA device {} ({}) does not support hardware Green Contexts; use CudaStreamPriorityBackend",
                    meta.device_index, meta.sm_info.device_name
                )));
            }
            let pool = GreenContextPool::new_with_options(
                controller,
                urgent_targets,
                meta.supports_balanced_wq,
            )?;
            let fence_event = CudaEvent::new(false)?;
            let caps = capabilities_from_cuda_meta(
                &meta,
                PartitionCapability::HardwareGreenContext,
                telemetry,
            );
            let mut profiles = Vec::with_capacity(pool.len());
            for idx in 0..pool.len() {
                let pair = pool.pair(idx);
                let urgent_u = pair.urgent_sms.max(0) as u32;
                let bg_u = pair.background_sms.max(0) as u32;
                profiles.push(PartitionProfile {
                    index: idx,
                    label: pair.label.clone(),
                    compute_units_per_class: vec![urgent_u, bg_u],
                    urgent_units: urgent_u,
                    background_units: bg_u,
                    is_partitioned: pair.is_partitioned,
                    capability: PartitionCapability::HardwareGreenContext,
                    urgent_stream: pair.urgent_stream,
                    background_stream: pair.background_stream,
                });
            }
            Ok(Self {
                pool,
                fence_event,
                caps,
                profiles,
                active_idx: 0,
            })
        }

        /// Underlying pre-allocated [`GreenContextPool`].
        pub fn pool(&self) -> &GreenContextPool {
            &self.pool
        }

        /// Mutable reference to the underlying [`GreenContextPool`].
        pub fn pool_mut(&mut self) -> &mut GreenContextPool {
            &mut self.pool
        }

        /// Returns lifetime-bound [`crate::silicon::StreamRef`] handles for the active profile.
        pub fn active_stream_refs(
            &self,
        ) -> Result<(crate::silicon::StreamRef<'_>, crate::silicon::StreamRef<'_>)> {
            self.pool.stream_refs(self.active_idx)
        }

        /// Synchronizes and destroys all owned Green Context splits, clearing cached profile handles.
        pub fn close(&mut self) -> Result<()> {
            self.pool.close()?;
            self.profiles.clear();
            self.active_idx = 0;
            Ok(())
        }
    }

    impl GpuPartitionBackend for CudaGreenContextBackend {
        fn capabilities(&self) -> &DeviceCapabilities {
            &self.caps
        }

        fn profiles(&self) -> &[PartitionProfile] {
            &self.profiles
        }

        fn active_index(&self) -> usize {
            self.active_idx
        }

        fn select_profile(&mut self, index: usize) -> Result<f64> {
            if index >= self.profiles.len() || index >= self.pool.len() {
                return Err(CoreWeirError::Backend(format!(
                    "Profile index {index} out of bounds (available: 0..{})",
                    self.profiles.len().min(self.pool.len())
                )));
            }
            let t0 = Instant::now();
            if index != self.active_idx {
                // Fence pending GPU work on the outgoing partition before switching streams.
                if let Ok((u_ref, b_ref)) = self.pool.stream_refs(self.active_idx) {
                    self.fence_event.record(u_ref)?;
                    self.fence_event.synchronize()?;
                    self.fence_event.record(b_ref)?;
                    self.fence_event.synchronize()?;
                }
                self.active_idx = index;
                let _ = self.pool.pair(index);
            }
            Ok(t0.elapsed().as_secs_f64() * 1000.0)
        }
    }

    /// Tier-2 fallback backend for older NVIDIA GPUs without Green Context support.
    ///
    /// Uses CUDA stream priorities (`least` vs `greatest`) and logical wave-cap
    /// profiles (`unpartitioned`, `prio_25pct`, `prio_50pct`, `prio_75pct`).
    /// Honestly reports `is_hardware_isolated() == false`.
    pub struct CudaStreamPriorityBackend {
        _unpart_urgent: CudaStream,
        _unpart_bg: CudaStream,
        _prio_urgent: CudaStream,
        _prio_bg: CudaStream,
        caps: DeviceCapabilities,
        profiles: Vec<PartitionProfile>,
        active_idx: usize,
    }

    impl CudaStreamPriorityBackend {
        /// Creates a Tier-2 stream-priority backend on CUDA `device_index` and attaches live
        /// NVML telemetry capabilities when available.
        pub fn new(device_index: i32) -> Result<Self> {
            Self::new_with_telemetry(device_index, None)
        }

        /// Creates a Tier-2 stream-priority backend on CUDA `device_index`, merging
        /// capabilities from `telemetry` (or auto-discovering PCI-matched NVML when `None`).
        pub fn new_with_telemetry(
            device_index: i32,
            telemetry: Option<&dyn TelemetryProvider>,
        ) -> Result<Self> {
            let meta = query_device_meta(device_index)?;
            let least = meta.stream_priority_least;
            let greatest = meta.stream_priority_greatest;

            let unpart_urgent = CudaStream::new_with_priority(device_index, least)?;
            let unpart_bg = CudaStream::new_with_priority(device_index, least)?;
            let prio_urgent = CudaStream::new_with_priority(device_index, greatest)?;
            let prio_bg = CudaStream::new_with_priority(device_index, least)?;

            let caps = capabilities_from_cuda_meta(
                &meta,
                PartitionCapability::StreamPriority,
                telemetry,
            );
            let total = caps.total_compute_units.max(1);

            let u25 = (total / 4).max(1).min(total);
            let u50 = (total / 2).max(1).min(total);
            let u75 = ((total * 3) / 4).max(1).min(total);

            let profiles = vec![
                PartitionProfile {
                    index: 0,
                    label: "unpartitioned".to_string(),
                    compute_units_per_class: vec![total, total],
                    urgent_units: total,
                    background_units: total,
                    is_partitioned: false,
                    capability: PartitionCapability::StreamPriority,
                    urgent_stream: unpart_urgent.raw(),
                    background_stream: unpart_bg.raw(),
                },
                PartitionProfile {
                    index: 1,
                    label: "prio_25pct".to_string(),
                    compute_units_per_class: vec![u25, total.saturating_sub(u25).max(1)],
                    urgent_units: u25,
                    background_units: total.saturating_sub(u25).max(1),
                    is_partitioned: true,
                    capability: PartitionCapability::StreamPriority,
                    urgent_stream: prio_urgent.raw(),
                    background_stream: prio_bg.raw(),
                },
                PartitionProfile {
                    index: 2,
                    label: "prio_50pct".to_string(),
                    compute_units_per_class: vec![u50, total.saturating_sub(u50).max(1)],
                    urgent_units: u50,
                    background_units: total.saturating_sub(u50).max(1),
                    is_partitioned: true,
                    capability: PartitionCapability::StreamPriority,
                    urgent_stream: prio_urgent.raw(),
                    background_stream: prio_bg.raw(),
                },
                PartitionProfile {
                    index: 3,
                    label: "prio_75pct".to_string(),
                    compute_units_per_class: vec![u75, total.saturating_sub(u75).max(1)],
                    urgent_units: u75,
                    background_units: total.saturating_sub(u75).max(1),
                    is_partitioned: true,
                    capability: PartitionCapability::StreamPriority,
                    urgent_stream: prio_urgent.raw(),
                    background_stream: prio_bg.raw(),
                },
            ];

            Ok(Self {
                _unpart_urgent: unpart_urgent,
                _unpart_bg: unpart_bg,
                _prio_urgent: prio_urgent,
                _prio_bg: prio_bg,
                caps,
                profiles,
                active_idx: 0,
            })
        }

        /// Returns lifetime-bound [`crate::silicon::StreamRef`] handles for the active profile.
        pub fn active_stream_refs(
            &self,
        ) -> Result<(crate::silicon::StreamRef<'_>, crate::silicon::StreamRef<'_>)> {
            if self.active_idx == 0 {
                Ok((
                    self._unpart_urgent.stream_ref(),
                    self._unpart_bg.stream_ref(),
                ))
            } else {
                Ok((self._prio_urgent.stream_ref(), self._prio_bg.stream_ref()))
            }
        }
    }

    impl GpuPartitionBackend for CudaStreamPriorityBackend {
        fn capabilities(&self) -> &DeviceCapabilities {
            &self.caps
        }

        fn profiles(&self) -> &[PartitionProfile] {
            &self.profiles
        }

        fn active_index(&self) -> usize {
            self.active_idx
        }

        fn select_profile(&mut self, index: usize) -> Result<f64> {
            if index >= self.profiles.len() {
                return Err(CoreWeirError::Backend(format!(
                    "Profile index {index} out of bounds (available: 0..{})",
                    self.profiles.len()
                )));
            }
            let t0 = Instant::now();
            if index != self.active_idx {
                if self.active_idx == 0 {
                    self._unpart_urgent.synchronize()?;
                    self._unpart_bg.synchronize()?;
                } else {
                    self._prio_urgent.synchronize()?;
                    self._prio_bg.synchronize()?;
                }
                self.active_idx = index;
            }
            Ok(t0.elapsed().as_secs_f64() * 1000.0)
        }
    }
}

#[cfg(any(feature = "cuda", feature = "driver"))]
pub use cuda_backends::{CudaGreenContextBackend, CudaStreamPriorityBackend};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn device_capabilities_and_partition_profile_roundtrip_json() {
        let caps = DeviceCapabilities {
            device_index: 0,
            name: "NVIDIA GeForce RTX 5080 Laptop GPU".to_string(),
            vendor: GpuVendor::Nvidia,
            compute_capability: Some("12.0".to_string()),
            total_compute_units: 60,
            min_partition_size: 8,
            partition_alignment: 8,
            l2_cache_bytes: 48 * 1024 * 1024,
            total_memory_bytes: 16 * 1024 * 1024 * 1024,
            pci_bus_id: Some("00000000:01:00.0".to_string()),
            partition_capability: PartitionCapability::HardwareGreenContext,
            supports_balanced_wq: true,
            supports_power_cap: false,
            supports_hw_energy: false,
            power_bounds_w: Some((5.0, 130.0)),
            power_default_limit_w: Some(80.0),
        };
        let encoded = serde_json::to_string(&caps).expect("serialize DeviceCapabilities");
        let decoded: DeviceCapabilities =
            serde_json::from_str(&encoded).expect("deserialize DeviceCapabilities");
        assert_eq!(caps, decoded);

        let prof = PartitionProfile {
            index: 1,
            label: "green_16u_44b".to_string(),
            compute_units_per_class: vec![16, 44],
            urgent_units: 16,
            background_units: 44,
            is_partitioned: true,
            capability: PartitionCapability::HardwareGreenContext,
            urgent_stream: 0,
            background_stream: 0,
        };
        assert_eq!(prof.urgent_units + prof.background_units, 60);
    }

    #[cfg(any(feature = "cuda", feature = "driver"))]
    #[test]
    fn cuda_green_context_and_stream_priority_backends_live() {
        let count = match crate::silicon::device_count() {
            Ok(c) if c >= 1 => c,
            Ok(_) | Err(_) if !cfg!(feature = "live-gpu-tests") => return,
            Ok(_) => panic!("live-gpu-tests enabled, expected at least one CUDA GPU"),
            Err(e) => panic!("live-gpu-tests enabled, CUDA device_count failed: {e}"),
        };
        assert!(count >= 1);

        let ctrl = crate::silicon::SiliconController::new(0).expect("init CUDA device 0");
        let mut green =
            CudaGreenContextBackend::new(&ctrl, &[8, 16]).expect("GreenContext backend");
        assert!(green.is_hardware_isolated());
        assert_eq!(green.capabilities().vendor, GpuVendor::Nvidia);
        assert!(green.profiles().len() >= 3);
        assert_eq!(green.active_index(), 0);
        assert!(green.select_profile(1).expect("select profile 1") >= 0.0);
        assert_eq!(green.active_index(), 1);
        let (u_ref, b_ref) = green.active_stream_refs().expect("active green stream refs");
        assert_ne!(u_ref, b_ref);
        assert!(green.select_profile(99).is_err());
        #[cfg(feature = "nvml")]
        {
            assert!(
                green.capabilities().power_bounds_w.is_some()
                    || green.capabilities().power_default_limit_w.is_some()
                    || green.capabilities().supports_hw_energy,
                "expected NVML telemetry capabilities merged into DeviceCapabilities"
            );
        }
        green.close().expect("close green backend");
        assert!(green.profiles().is_empty());
        assert!(green.select_profile(0).is_err());

        let mut prio = CudaStreamPriorityBackend::new(0).expect("StreamPriority backend");
        assert!(!prio.is_hardware_isolated());
        assert_eq!(
            prio.capabilities().partition_capability,
            PartitionCapability::StreamPriority
        );
        assert_eq!(prio.profiles().len(), 4);
        assert_eq!(prio.profiles()[1].label, "prio_25pct");
        assert_eq!(prio.profiles()[2].label, "prio_50pct");
        assert_eq!(prio.profiles()[3].label, "prio_75pct");
        assert!(prio.select_profile(2).expect("select prio_50pct") >= 0.0);
        assert_eq!(prio.active_index(), 2);
        let (pu_ref, pb_ref) = prio.active_stream_refs().expect("active prio stream refs");
        assert_ne!(pu_ref, pb_ref);
        assert!(prio.select_profile(10).is_err());
    }
}
