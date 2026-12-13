//! Deterministic pre-partition silicon safety checks.

use serde::{Deserialize, Serialize};

use crate::nvml::GpuSnapshot;
pub use crate::types::{CudaDeviceMeta, CudaPod, DeviceSmInfo, MAX_GREEN_PARTITIONS};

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
