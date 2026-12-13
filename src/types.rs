//! Zero-dependency domain value types shared across CoreWeir L0 modules.
//!
//! Keeping POD markers, device geometry descriptors, capability metadata, and
//! partition profile shapes in this leaf module keeps `cuda_driver`, `silicon`,
//! `telemetry`, and `backend` strictly acyclic (lower-triangular).

use serde::{Deserialize, Serialize};

/// Maximum disjoint hardware Green Context SM partitions supported by `cw_create_green_n_split`.
pub const MAX_GREEN_PARTITIONS: usize = 8;

mod pod_sealed {
    pub trait Sealed {}
}

/// Sealed marker trait for plain-old-data (`Copy`, zero-padding, all-bit-patterns-valid)
/// numeric element types safe for raw host-device `cudaMemcpy` transfers.
///
/// Prevents writing arbitrary GPU bytes into `bool`, `char`, enums, `NonZero*`, or references
/// in safe Rust.
///
/// # Safety
/// Implementing types must be `Copy + 'static`, contain no padding or interior mutability,
/// and accept every bit pattern of `size_of::<Self>()` bytes as a valid initialized value.
pub unsafe trait CudaPod: Copy + 'static + pod_sealed::Sealed {}

macro_rules! impl_cuda_pod {
    ($($t:ty),* $(,)?) => {
        $(
            impl pod_sealed::Sealed for $t {}
            // SAFETY: Primitive numeric type with no padding where every bit pattern is valid.
            unsafe impl CudaPod for $t {}
        )*
    };
}

impl_cuda_pod!(u8, i8, u16, i16, u32, i32, u64, i64, usize, isize, f32, f64);

impl<T: CudaPod, const N: usize> pod_sealed::Sealed for [T; N] {}
// SAFETY: `[T; N]` has layout identical to `N` contiguous `T` values with zero padding.
unsafe impl<T: CudaPod, const N: usize> CudaPod for [T; N] {}

/// Hardware SM partitioning capabilities and memory topology for a CUDA device.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeviceSmInfo {
    /// CUDA device ordinal.
    pub device_index: i32,
    /// Device name reported by the CUDA runtime.
    pub device_name: String,
    /// Compute capability string (e.g. `"12.0"`).
    pub compute_capability: String,
    /// Total streaming multiprocessors on the device.
    pub total_sms: i32,
    /// Minimum SM partition size enforced by the driver (`0` when Green Contexts are unsupported).
    pub min_partition_size: i32,
    /// Co-scheduled SM alignment granularity (`0` when Green Contexts are unsupported).
    pub coscheduled_alignment: i32,
    /// Shared L2 cache capacity in MiB.
    pub l2_cache_mb: f64,
    /// Total GDDR7/HBM device memory in MiB.
    pub total_memory_mb: f64,
}

/// Extended CUDA device capability metadata including Green Context, workqueue,
/// stream-priority range, and PCI topology.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CudaDeviceMeta {
    /// CUDA device ordinal.
    pub device_index: i32,
    /// Hardware SM partitioning geometry and cache/memory sizes.
    pub sm_info: DeviceSmInfo,
    /// PCI domain:bus:device.function identifier (empty on non-PCI/SoC platforms).
    pub pci_bus_id: String,
    /// `true` iff hardware `CUgreenCtx` SM partitioning is empirically supported.
    pub supports_green_ctx: bool,
    /// `true` iff `CU_WORKQUEUE_SCOPE_GREEN_CTX_BALANCED` is empirically supported.
    pub supports_balanced_wq: bool,
    /// Numerically largest value (lowest scheduling priority) for CUDA stream priority.
    pub stream_priority_least: i32,
    /// Numerically smallest value (highest scheduling priority) for CUDA stream priority.
    pub stream_priority_greatest: i32,
}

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

/// Single selectable partition state exposed by a `GpuPartitionBackend`.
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

/// Canonical 4-profile Tier-2 `StreamPriority` schedule (`unpartitioned`, `prio_25pct`,
/// `prio_50pct`, `prio_75pct`) shared across backend and desktop callers.
#[must_use]
pub fn default_stream_priority_profiles(
    total_units: u32,
    unpart_streams: (u64, u64),
    prio_streams: (u64, u64),
) -> Vec<PartitionProfile> {
    let total = total_units.max(1);
    let u25 = (total / 4).max(1).min(total);
    let u50 = (total / 2).max(1).min(total);
    let u75 = ((total * 3) / 4).max(1).min(total);

    let prio_entry = |index: usize, label: &str, urgent_units: u32| PartitionProfile {
        index,
        label: label.to_string(),
        compute_units_per_class: vec![urgent_units, total.saturating_sub(urgent_units).max(1)],
        urgent_units,
        background_units: total.saturating_sub(urgent_units).max(1),
        is_partitioned: true,
        capability: PartitionCapability::StreamPriority,
        urgent_stream: prio_streams.0,
        background_stream: prio_streams.1,
    };

    vec![
        PartitionProfile {
            index: 0,
            label: "unpartitioned".to_string(),
            compute_units_per_class: vec![total, total],
            urgent_units: total,
            background_units: total,
            is_partitioned: false,
            capability: PartitionCapability::StreamPriority,
            urgent_stream: unpart_streams.0,
            background_stream: unpart_streams.1,
        },
        prio_entry(1, "prio_25pct", u25),
        prio_entry(2, "prio_50pct", u50),
        prio_entry(3, "prio_75pct", u75),
    ]
}

/// Snaps requested urgent SM targets to hardware alignment/minimum bounds and deduplicates them.
#[must_use]
pub fn snapped_green_targets(sm_info: &DeviceSmInfo, requested: &[i32]) -> Vec<i32> {
    let total = sm_info.total_sms;
    let min_p = sm_info.min_partition_size;
    if total <= 0 || min_p <= 0 {
        return Vec::new();
    }
    let align = sm_info
        .min_partition_size
        .max(sm_info.coscheduled_alignment)
        .max(1);
    let mut out = Vec::with_capacity(requested.len());
    for &target in requested {
        let aligned = (target / align) * align;
        let snapped = min_p.max(aligned);
        if snapped >= min_p && total - snapped >= min_p && !out.contains(&snapped) {
            out.push(snapped);
        }
    }
    out
}
