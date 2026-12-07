//! Five-feature measured GPU health telemetry extraction and fleet records.

use std::ops::Deref;

use serde::{Deserialize, Serialize};

use coreweir::backend::DeviceCapabilities;
use coreweir::error::{CoreWeirError, Result};
use coreweir::nvml::GpuSnapshot;
use coreweir::os_telemetry::OsHostSnapshot;

use super::{RiskModel, FEATURE_NAMES};

/// Five-feature measured GPU health telemetry vector.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GpuFeatures {
    /// Normalized thermal margin below slowdown threshold (`headroom_c / 30.0`, `>= 0.0`).
    pub thermal_margin_norm: f64,
    /// Composite utilization & SLA load pressure (`>= 0.0`).
    pub util_load: f64,
    /// `ln(1 + pcie_replays + ecc_corrected + 10 * ecc_uncorrected)` (`>= 0.0`).
    pub ecc_or_replay_log: f64,
    /// Active throttle flag + violation duration severity (`>= 0.0`).
    pub throttle_events: f64,
    /// Ratio of observed SM clock to max SM clock under load (`1.0` when idle/absent, `>= 0.0`).
    pub clock_health_ratio: f64,
}

impl GpuFeatures {
    /// Returns the 5 features in canonical [`FEATURE_NAMES`] order.
    #[inline]
    #[must_use]
    pub fn as_array(&self) -> [f64; 5] {
        [
            self.thermal_margin_norm,
            self.util_load,
            self.ecc_or_replay_log,
            self.throttle_events,
            self.clock_health_ratio,
        ]
    }

    /// Validates that every telemetry feature is finite and non-negative.
    pub fn validate(&self) -> Result<()> {
        for (name, val) in FEATURE_NAMES.iter().zip(self.as_array()) {
            if !val.is_finite() || val < 0.0 {
                return Err(CoreWeirError::Model(format!(
                    "telemetry feature '{name}' must be finite and >= 0.0, got {val}"
                )));
            }
        }
        Ok(())
    }
}

/// Labeled historical GPU observation for fitting [`RiskModel::fit_from_records`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LabeledGpuRecord {
    /// Unique physical GPU identifier for group-disjoint train/test splitting.
    pub gpu_id: usize,
    /// Measured 5-element telemetry vector.
    pub features: GpuFeatures,
    /// Observed binary fault outcome (`1` = fault within 7 days, `0` = healthy).
    pub fault_within_7d: u8,
}

/// Measured or caller-provided GPU record in a [`Fleet`].
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct GpuRecord {
    /// Zero-based GPU index in the fleet.
    pub gpu_id: usize,
    /// Physical hardware ordinal within the local telemetry provider.
    pub device_index: u32,
    /// Normalized PCI bus ID (`""` if unknown).
    pub pci_bus_id: String,
    /// Node index.
    pub node: usize,
    /// Slot index within the node.
    pub slot: usize,
    /// Human-readable GPU identifier.
    pub name: String,
    /// Provenance label (`"nvml_os_measured"` or `"caller_provided"`).
    pub soh_source: &'static str,
    /// Non-negative telemetry features.
    pub features: GpuFeatures,
    /// Model-predicted 7-day fault probability.
    pub p7: f64,
    /// State-of-Health percentage `100.0 * (1.0 - p7)`.
    pub soh: f64,
    /// Thermal straggler slowdown factor `>= 1.0`.
    pub slowdown: f64,
}

impl GpuRecord {
    /// Constructs a [`GpuRecord`] from live NVML/sysfs [`GpuSnapshot`], [`DeviceCapabilities`],
    /// and host [`OsHostSnapshot`] using [`RiskModel::calibrated_prior`].
    ///
    /// Requires `snap.temp_c` and at least one of `snap.temp_slowdown_c` or `snap.power_w`.
    /// Optional datacenter counters (`ecc_*`, `pcie_replay_count`, `power_violation_ns`,
    /// `thermal_violation_ns`, `max_sm_clock_mhz`) default neutrally when `None`.
    pub fn from_measured_telemetry(
        gpu_id: usize,
        caps: &DeviceCapabilities,
        snap: &GpuSnapshot,
        os: &OsHostSnapshot,
        p95_ms: f64,
        target_sla_ms: f64,
    ) -> Result<Self> {
        let prior = RiskModel::calibrated_prior();
        Self::from_measured_telemetry_with_model(
            gpu_id,
            caps,
            snap,
            os,
            p95_ms,
            target_sla_ms,
            &prior,
        )
    }

    /// Constructs a [`GpuRecord`] from live telemetry using an explicit [`RiskModel`].
    pub fn from_measured_telemetry_with_model(
        gpu_id: usize,
        caps: &DeviceCapabilities,
        snap: &GpuSnapshot,
        os: &OsHostSnapshot,
        p95_ms: f64,
        target_sla_ms: f64,
        model: &RiskModel,
    ) -> Result<Self> {
        let temp_c = snap.temp_c.ok_or_else(|| {
            CoreWeirError::TelemetryUnavailable(format!(
                "GPU {} ({}) missing required core temperature sensor (temp_c)",
                caps.device_index, caps.name
            ))
        })?;
        if snap.temp_slowdown_c.is_none() && snap.power_w.is_none() {
            return Err(CoreWeirError::TelemetryUnavailable(format!(
                "GPU {} ({}) missing both temp_slowdown_c and power_w core sensors",
                caps.device_index, caps.name
            )));
        }
        if !p95_ms.is_finite() || p95_ms < 0.0 {
            return Err(CoreWeirError::Model(format!(
                "p95_ms must be finite and >= 0, got {p95_ms}"
            )));
        }
        if !target_sla_ms.is_finite() || target_sla_ms <= 0.0 {
            return Err(CoreWeirError::Model(format!(
                "target_sla_ms must be finite and > 0, got {target_sla_ms}"
            )));
        }
        if !os.cpu_util_pct.is_finite() || os.cpu_util_pct < 0.0 {
            return Err(CoreWeirError::Model(format!(
                "os.cpu_util_pct must be finite and >= 0, got {}",
                os.cpu_util_pct
            )));
        }

        let headroom_opt = snap.thermal_headroom_c();
        let thermal_margin_norm = match headroom_opt {
            Some(h) => (h.max(0.0) / 30.0).clamp(0.0, 2.0),
            None => match snap.temp_shutdown_c {
                Some(shut) => {
                    let est_slow = shut.saturating_sub(10);
                    let margin = (f64::from(est_slow) - f64::from(temp_c)).max(0.0);
                    (margin / 30.0).clamp(0.0, 2.0)
                }
                None => 0.5,
            },
        };

        let gpu_util = f64::from(snap.gpu_util_pct.unwrap_or(0)) / 100.0;
        let power_ratio = match (snap.power_w, snap.power_limit_w) {
            (Some(p), Some(lim)) if p.is_finite() && lim.is_finite() && lim > 0.0 => {
                (p / lim).clamp(0.0, 1.5)
            }
            _ => 0.0,
        };
        let sla_excess = ((p95_ms / target_sla_ms) - 1.0).clamp(0.0, 2.0);
        let host_cpu = (os.cpu_util_pct / 100.0).clamp(0.0, 1.0);
        let util_load =
            (0.45 * gpu_util + 0.35 * power_ratio + 0.15 * sla_excess + 0.05 * host_cpu).max(0.0);

        let ecc_total = snap
            .ecc_corrected_total
            .unwrap_or(0)
            .saturating_add(snap.ecc_uncorrected_total.unwrap_or(0).saturating_mul(10));
        let replays = snap.pcie_replay_count.unwrap_or(0);
        let ecc_or_replay_log = (replays.saturating_add(ecc_total) as f64).ln_1p();

        let active_th = f64::from(u8::from(snap.is_thermal_throttled())) * 2.0
            + f64::from(u8::from(snap.is_power_throttled())) * 0.3;
        let p_viol_ms = (snap.power_violation_ns.unwrap_or(0) as f64) / 1_000_000.0;
        let t_viol_ms = (snap.thermal_violation_ns.unwrap_or(0) as f64) / 1_000_000.0;
        let viol_term = (0.15 * p_viol_ms.ln_1p()).clamp(0.0, 1.5)
            + (0.50 * t_viol_ms.ln_1p()).clamp(0.0, 4.0);
        let throttle_events = (active_th + viol_term).max(0.0);

        let clock_health_ratio = match (snap.sm_clock_mhz, snap.max_sm_clock_mhz) {
            (Some(cur), Some(max)) if max > 0 && snap.gpu_util_pct.unwrap_or(0) >= 30 => {
                (f64::from(cur) / f64::from(max)).clamp(0.0, 1.2)
            }
            _ => 1.0,
        };

        let features = GpuFeatures {
            thermal_margin_norm,
            util_load,
            ecc_or_replay_log,
            throttle_events,
            clock_health_ratio,
        };
        let p7 = model.predict_proba(&features)?;
        let soh = 100.0 * (1.0 - p7);
        let slowdown = match headroom_opt {
            Some(h) => throttle_slowdown(h),
            None if snap.is_thermal_throttled() => 1.25,
            None => 1.0,
        };

        Ok(Self {
            gpu_id,
            device_index: caps.device_index,
            pci_bus_id: caps.pci_bus_id.clone().unwrap_or_default(),
            node: 0,
            slot: gpu_id % 8,
            name: caps.name.clone(),
            soh_source: "nvml_os_measured",
            features,
            p7,
            soh,
            slowdown,
        })
    }
}

/// Collection of GPU records representing a training/inference cluster.
#[derive(Debug, Clone, Default, Serialize)]
pub struct Fleet {
    /// Ordered GPU records.
    pub gpus: Vec<GpuRecord>,
}

impl Deref for Fleet {
    type Target = [GpuRecord];

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.gpus
    }
}

/// Computes the linear clock-throttle slowdown factor from thermal headroom (°C).
///
/// Up to `25%` slower (`1.25`) at `0 °C` headroom, `1.0` at `>= 6 °C` headroom.
#[inline]
#[must_use]
pub fn throttle_slowdown(headroom_c: f64) -> f64 {
    1.0 + 0.25 * ((6.0 - headroom_c) / 6.0).clamp(0.0, 1.0)
}
