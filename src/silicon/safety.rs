//! Pure-Rust POD markers, hardware SM geometry metadata, and deterministic split safety checks.

use serde::{Deserialize, Serialize};

use crate::nvml::GpuSnapshot;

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

/// Result of deterministic pre-partition safety validation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SafetyVerdict {
    /// `true` iff all SM alignment and thermal checks passed.
    pub passed: bool,
    /// Human-readable rejection reasons when `passed == false`.
    pub reasons: Vec<String>,
    /// Requested urgent SM count (or primary partition SM count in N-way splits).
    pub urgent_sms: i32,
    /// Remaining background SM count (`max(0, total_sms - urgent_sms)`).
    pub background_sms: i32,
}

fn check_thermal_safety(
    snapshot: Option<&GpuSnapshot>,
    min_thermal_headroom_c: f64,
    block_on_thermal_throttle: bool,
    reasons: &mut Vec<String>,
) {
    if let Some(snap) = snapshot {
        if let Some(headroom) = snap.thermal_headroom_c() {
            if headroom < min_thermal_headroom_c {
                reasons.push(format!(
                    "Thermal headroom {headroom:.1} C < {min_thermal_headroom_c:.1} C floor"
                ));
            }
        }
        if block_on_thermal_throttle && snap.is_thermal_throttled() {
            reasons.push(format!(
                "GPU actively thermal-throttled ({})",
                snap.throttle_labels.join(", ")
            ));
        }
    }
}

/// Deterministic silicon safety check executed before allocating or switching 2-way Green Contexts.
pub fn evaluate_split_safety(
    sm_info: &DeviceSmInfo,
    urgent_sms: i32,
    snapshot: Option<&GpuSnapshot>,
    ignore_coscheduling: bool,
    min_thermal_headroom_c: f64,
    block_on_thermal_throttle: bool,
) -> SafetyVerdict {
    let mut reasons = Vec::new();
    let min_part = sm_info.min_partition_size;
    let align = if ignore_coscheduling {
        2
    } else {
        sm_info.coscheduled_alignment
    };

    if min_part <= 0 {
        reasons.push(
            "Device does not support hardware SM partitioning (min_partition_size <= 0)"
                .to_string(),
        );
    }
    if urgent_sms <= 0 || urgent_sms < min_part {
        reasons.push(format!(
            "Requested urgent SMs ({urgent_sms}) < hardware minimum ({min_part})"
        ));
    }
    if urgent_sms >= sm_info.total_sms {
        reasons.push(format!(
            "Requested urgent SMs ({urgent_sms}) leaves 0 SMs for background work"
        ));
    }

    let bg_sms = sm_info.total_sms - urgent_sms;
    if bg_sms > 0 && bg_sms < min_part {
        reasons.push(format!(
            "Background remainder ({bg_sms} SMs) < hardware minimum ({min_part})"
        ));
    }
    if align > 0 && (urgent_sms % align != 0) {
        reasons.push(format!(
            "Urgent SMs ({urgent_sms}) is not a multiple of alignment ({align} SMs)"
        ));
    }

    check_thermal_safety(
        snapshot,
        min_thermal_headroom_c,
        block_on_thermal_throttle,
        &mut reasons,
    );

    SafetyVerdict {
        passed: reasons.is_empty(),
        reasons,
        urgent_sms,
        background_sms: bg_sms.max(0),
    }
}

/// Convenience safety check using CoreWeir defaults (`ignore_coscheduling = false`,
/// `min_thermal_headroom_c = 8.0`, `block_on_thermal_throttle = true`).
pub fn evaluate_split_safety_default(
    sm_info: &DeviceSmInfo,
    urgent_sms: i32,
    snapshot: Option<&GpuSnapshot>,
) -> SafetyVerdict {
    evaluate_split_safety(sm_info, urgent_sms, snapshot, false, 8.0, true)
}

/// Deterministic safety check for N-way (`2 <= k <= 8`) hardware Green Context SM splits.
///
/// Validates partition count bounds, minimum SM counts, co-scheduled alignment on the `k - 1`
/// explicitly carved partitions, remainder capacity for the final partition, and thermal headroom.
pub fn evaluate_nway_split_safety(
    sm_info: &DeviceSmInfo,
    min_sms_per_partition: &[i32],
    snapshot: Option<&GpuSnapshot>,
    ignore_coscheduling: bool,
    min_thermal_headroom_c: f64,
    block_on_thermal_throttle: bool,
) -> SafetyVerdict {
    let mut reasons = Vec::new();
    let k = min_sms_per_partition.len();
    let min_part = sm_info.min_partition_size;
    let align = if ignore_coscheduling {
        2
    } else {
        sm_info.coscheduled_alignment
    };

    if !(2..=MAX_GREEN_PARTITIONS).contains(&k) {
        reasons.push(format!(
            "Partition count ({k}) must be within 2..={MAX_GREEN_PARTITIONS}"
        ));
    }
    if min_part <= 0 {
        reasons.push(
            "Device does not support hardware SM partitioning (min_partition_size <= 0)"
                .to_string(),
        );
    }
    let eff_min = if min_part <= 0 {
        0
    } else if ignore_coscheduling {
        2
    } else {
        min_part
    };

    let mut carved_sum = 0i64;
    let mut total_requested = 0i64;
    for (idx, &req) in min_sms_per_partition.iter().enumerate() {
        if req <= 0 || (eff_min > 0 && req < eff_min) {
            reasons.push(format!(
                "Partition {idx} requested SMs ({req}) < hardware minimum ({eff_min})"
            ));
        }
        if k >= 2 && idx + 1 < k {
            if align > 0 && (req % align != 0) {
                reasons.push(format!(
                    "Partition {idx} SMs ({req}) is not a multiple of alignment ({align} SMs)"
                ));
            }
            carved_sum += i64::from(req.max(0));
        }
        total_requested += i64::from(req.max(0));
    }

    if total_requested > i64::from(sm_info.total_sms) {
        reasons.push(format!(
            "Requested SM sum ({total_requested}) exceeds total device SMs ({})",
            sm_info.total_sms
        ));
    } else if k >= 2 {
        let remainder = i64::from(sm_info.total_sms) - carved_sum;
        let final_req = i64::from(*min_sms_per_partition.last().unwrap_or(&0));
        if remainder <= 0 || remainder < i64::from(eff_min) || remainder < final_req {
            reasons.push(format!(
                "Final partition remainder ({remainder} SMs) < required floor ({})",
                final_req.max(i64::from(eff_min))
            ));
        }
    }

    check_thermal_safety(
        snapshot,
        min_thermal_headroom_c,
        block_on_thermal_throttle,
        &mut reasons,
    );

    let primary = min_sms_per_partition.first().copied().unwrap_or(0);
    let bg = (sm_info.total_sms - primary).max(0);
    SafetyVerdict {
        passed: reasons.is_empty(),
        reasons,
        urgent_sms: primary,
        background_sms: bg,
    }
}
