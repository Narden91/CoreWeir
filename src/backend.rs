//! Portable GPU compute-unit partitioning backend abstraction.
//!
//! Defines vendor-neutral capability metadata ([`DeviceCapabilities`]),
//! partition profiles ([`PartitionProfile`]), and the [`GpuPartitionBackend`]
//! trait implemented across three tiers:
//!
//! 1. **Tier 1 (`#[cfg(feature = "cuda")]`):** [`CudaGreenContextBackend`] — true
//!    hardware SM partitioning via CUDA Green Contexts (`CUgreenCtx`) and balanced
//!    submission workqueues.
//! 2. **Tier 2 (`#[cfg(feature = "cuda")]`):** [`CudaStreamPriorityBackend`] —
//!    stream-priority fallback for GPUs/drivers without Green Context support
//!    (honestly reports `is_hardware_isolated() == false`).
//! 3. **Portable Simulation (always compiled):** [`SimulatedGpuBackend`] —
//!    deterministic `ChaCha8Rng` synthetic calibration model grounded in laptop
//!    RTX 5080 observations, including memory-bandwidth saturation negative
//!    control, thermal RC dynamics, static + cubic dynamic power
//!    ($P(f) = P_{\mathrm{static}} + k (f/f_0)^3$), and load-conserving open-loop
//!    urgent/background simulation ([`SimulatedGpuBackend::simulate_window_with_load`]).
//!    Always reports `is_simulated == true` and `vendor == GpuVendor::Simulated`.

use std::collections::BTreeSet;
use std::time::Instant;

use rand::rngs::ChaCha8Rng;
use rand::{RngExt, SeedableRng};
use serde::{Deserialize, Serialize};

use crate::error::{CoreWeirError, Result};
use crate::nvml::{
    decode_throttle_reasons, GpuSnapshot, HW_SLOWDOWN_MASK, POWER_THROTTLE_MASK,
    THERMAL_THROTTLE_MASK,
};

/// GPU hardware vendor (or explicit simulated marker).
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
    /// Deterministic software physics simulator (never real hardware).
    Simulated,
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

/// Honest hardware capability descriptor for a single GPU device.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeviceCapabilities {
    /// Zero-based device ordinal within the active provider/backend.
    pub device_index: u32,
    /// Human-readable GPU product name.
    pub name: String,
    /// GPU hardware vendor (or [`GpuVendor::Simulated`]).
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
    /// `true` iff this device is backed by simulation rather than physical silicon.
    pub is_simulated: bool,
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
    /// Opaque raw urgent stream handle (`0` for non-CUDA/simulated backends).
    pub urgent_stream: u64,
    /// Opaque raw background stream handle (`0` for non-CUDA/simulated backends).
    pub background_stream: u64,
}

/// Portable control-plane interface for switching GPU execution partitions.
pub trait GpuPartitionBackend: Send {
    /// Hardware or simulated capabilities of the managed device.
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

/// Workload regime simulated by [`SimulatedGpuBackend::simulate_window`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SimWorkloadKind {
    /// SM pipeline limited compute workload (strong positive SM elasticity).
    ComputeBound,
    /// Tensor Core GEMM workload (strong positive SM elasticity, high power).
    TensorBound,
    /// Shared memory-bandwidth limited workload (honest negative control: narrow splits regress).
    MemoryBwBound,
    /// Mixed compute + memory workload with moderate SM elasticity.
    Mixed,
}

/// Output of one deterministic simulation window from [`SimulatedGpuBackend`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SimulatedStepOutcome {
    /// Simulated per-request urgent kernel latencies in milliseconds.
    pub latencies_ms: Vec<f64>,
    /// Count of urgent operations completed during `duration_s` (bounded by offered arrivals).
    pub urgent_ops: u64,
    /// Completed background throughput work units during `duration_s`.
    pub bg_ops: f64,
    /// Telemetry snapshot captured at the end of the window.
    pub snapshot: GpuSnapshot,
    /// Energy consumed during the window in Joules.
    pub energy_j: f64,
    /// Window duration in seconds.
    pub duration_s: f64,
}

/// Default open-loop urgent arrival rate (ops/s) used by [`SimulatedGpuBackend::simulate_window`].
///
/// Calibrated so urgent work stays conserved across unpartitioned and partitioned states
/// (5 ms mean inter-arrival vs ~0.5-1.8 ms kernel service time) while unpartitioned FIFO
/// contention spikes still breach tight SLAs.
pub const DEFAULT_SIM_URGENT_RATE_OPS_S: f64 = 200.0;

/// Synthetic calibration parameters for the laptop RTX 5080-like simulator.
///
/// These constants define an explicit synthetic calibration model (not universal
/// hardware constants):
/// - Board power follows $P(f) = P_{\mathrm{static}} + P_{\mathrm{dyn},0} \cdot (f/f_0)^3$,
///   calibrated around a 55 W balanced-TDP laptop RTX 5080 envelope scaled to a 150 W
///   max-TGP board (`P_static_base = 55 W` for GDDR7/VRM/leakage/PCIe floor,
///   `P_dyn_full = 80-92 W`, cap range `60-150 W`).
/// - Because $\mathrm{ops}/\mathrm{J} \propto (f/f_0) / (P_{\mathrm{static}} + P_{\mathrm{dyn},0}(f/f_0)^3)$
///   peaks at $P^* = 1.5 P_{\mathrm{static}} \approx 82.5\,\mathrm{W}$, aggressive power
///   capping toward `60 W` collapses dynamic headroom and reduces ops/J below uncapped.
/// - Partitioned vs unpartitioned runs share the exact same power equation for equal
///   offered urgent and background load (zero hard-coded power gift to partitioning).
const SIM_STATIC_POWER_W: f64 = 55.0;
const SIM_NOMINAL_POWER_LIMIT_W: f64 = 150.0;
const SIM_MIN_POWER_LIMIT_W: f64 = 60.0;
const SIM_BG_BASE_OPS_PER_S: f64 = 120.0;

/// Deterministic synthetic GPU backend simulator grounded in RTX 5080 measurements.
///
/// Always reports `vendor = GpuVendor::Simulated` and `is_simulated = true` so callers
/// can never confuse simulated telemetry or partitioning with physical silicon.
pub struct SimulatedGpuBackend {
    caps: DeviceCapabilities,
    profiles: Vec<PartitionProfile>,
    active_idx: usize,
    temp_c: f64,
    temp_slowdown_c: u32,
    ambient_c: f64,
    thermal_stress_c: f64,
    wear: f64,
    static_power_w: f64,
    nominal_power_limit_w: f64,
    min_power_limit_w: f64,
    base_sm_clock_mhz: f64,
    elapsed_s: f64,
    cumulative_energy_mj: u64,
    last_snapshot: Option<GpuSnapshot>,
}

impl SimulatedGpuBackend {
    /// Creates an RTX 5080 Laptop-like simulated GPU (60 SMs, 48 MB L2, 16 GB VRAM).
    pub fn rtx5080_like(device_index: u32, targets: &[u32]) -> Self {
        let caps = DeviceCapabilities {
            device_index,
            name: format!("Simulated RTX 5080 Laptop GPU #{device_index}"),
            vendor: GpuVendor::Simulated,
            compute_capability: Some("12.0".to_string()),
            total_compute_units: 60,
            min_partition_size: 8,
            partition_alignment: 8,
            l2_cache_bytes: 48 * 1024 * 1024,
            total_memory_bytes: 16 * 1024 * 1024 * 1024,
            pci_bus_id: Some(format!("0000:{:02x}:00.0", (device_index % 250) + 1)),
            partition_capability: PartitionCapability::HardwareGreenContext,
            supports_balanced_wq: true,
            supports_power_cap: true,
            supports_hw_energy: true,
            is_simulated: true,
        };
        Self::custom(caps, targets)
    }

    /// Creates a simulated GPU backend with custom capabilities and urgent CU targets.
    ///
    /// Enforces `is_simulated = true` and `vendor = GpuVendor::Simulated` regardless of input.
    pub fn custom(mut caps: DeviceCapabilities, targets: &[u32]) -> Self {
        caps.is_simulated = true;
        caps.vendor = GpuVendor::Simulated;
        if caps.total_compute_units == 0 {
            caps.total_compute_units = 60;
        }
        let total_cu = caps.total_compute_units;
        let min_part = caps.min_partition_size.max(1);
        let align = caps.partition_alignment.max(min_part).max(1);

        let mut profiles = Vec::with_capacity(1 + targets.len());
        profiles.push(PartitionProfile {
            index: 0,
            label: "unpartitioned".to_string(),
            compute_units_per_class: vec![total_cu, total_cu],
            urgent_units: total_cu,
            background_units: total_cu,
            is_partitioned: false,
            capability: caps.partition_capability,
            urgent_stream: 0,
            background_stream: 0,
        });

        let mut sorted: Vec<u32> = targets.to_vec();
        sorted.sort_unstable();
        let mut seen = BTreeSet::new();
        for target in sorted {
            let snapped = ((target / align) * align).max(min_part);
            if snapped >= total_cu {
                continue;
            }
            let bg = total_cu - snapped;
            if bg < min_part || !seen.insert(snapped) {
                continue;
            }
            let idx = profiles.len();
            profiles.push(PartitionProfile {
                index: idx,
                label: format!("green_{snapped}u_{bg}b"),
                compute_units_per_class: vec![snapped, bg],
                urgent_units: snapped,
                background_units: bg,
                is_partitioned: true,
                capability: caps.partition_capability,
                urgent_stream: 0,
                background_stream: 0,
            });
        }

        Self {
            caps,
            profiles,
            active_idx: 0,
            temp_c: 58.0,
            temp_slowdown_c: 87,
            ambient_c: 38.0,
            thermal_stress_c: 0.0,
            wear: 0.0,
            static_power_w: SIM_STATIC_POWER_W,
            nominal_power_limit_w: SIM_NOMINAL_POWER_LIMIT_W,
            min_power_limit_w: SIM_MIN_POWER_LIMIT_W,
            base_sm_clock_mhz: 2100.0,
            elapsed_s: 0.0,
            cumulative_energy_mj: 0,
            last_snapshot: None,
        }
    }

    /// Injects additional thermal stress (in °C; negative values relieve stress).
    pub fn inject_thermal_stress(&mut self, extra_temp_c: f64) {
        if !extra_temp_c.is_finite() {
            return;
        }
        self.thermal_stress_c = (self.thermal_stress_c + extra_temp_c).max(0.0);
        self.temp_c = (self.temp_c + extra_temp_c).clamp(self.ambient_c, 105.0);
    }

    /// Sets simulated hardware wear/degradation in `[0.0, 1.0]` for failover testing.
    pub fn set_degradation(&mut self, wear: f64) {
        if wear.is_finite() {
            self.wear = wear.clamp(0.0, 1.0);
        }
    }

    /// Current simulated core temperature in degrees Celsius.
    pub fn current_temp_c(&self) -> f64 {
        self.temp_c
    }

    /// Current simulated wear level in `[0.0, 1.0]`.
    pub fn degradation(&self) -> f64 {
        self.wear
    }

    /// Last telemetry snapshot emitted by [`Self::simulate_window`] or
    /// [`Self::simulate_window_with_load`], if any.
    pub fn last_snapshot(&self) -> Option<&GpuSnapshot> {
        self.last_snapshot.as_ref()
    }

    /// Simulates one steady-state execution window at the nominal open-loop urgent arrival rate
    /// ([`DEFAULT_SIM_URGENT_RATE_OPS_S`]) and nominal full background load (`1.0`).
    pub fn simulate_window(
        &mut self,
        kind: SimWorkloadKind,
        window_s: f64,
        power_cap_w: Option<f64>,
        seed: u64,
    ) -> SimulatedStepOutcome {
        self.simulate_window_with_load(
            kind,
            window_s,
            DEFAULT_SIM_URGENT_RATE_OPS_S,
            1.0,
            power_cap_w,
            seed,
        )
    }

    /// Simulates one steady-state window with explicit offered urgent arrival rate (`ops/s`)
    /// and offered background load (`0.0` = idle, `1.0` = nominal full bg, `> 1.0` = migrated bg).
    ///
    /// Both latency and board power/energy respond physically to the offered loads:
    /// - Static + cubic dynamic power: $P(f) = P_{\mathrm{static}} + P_{\mathrm{dyn}} (f/f_0)^3$,
    ///   with identical base power across unpartitioned and partitioned modes at equal load.
    /// - Urgent work is conserved: `urgent_ops <= round(offered_urgent_rate_ops_s * window_s)`,
    ///   and queueing delay increases smoothly as offered urgent utilization approaches saturation.
    /// - Background work is conserved and capacity-limited by `(background_units / total_units)`
    ///   and SM clock frequency.
    pub fn simulate_window_with_load(
        &mut self,
        kind: SimWorkloadKind,
        window_s: f64,
        offered_urgent_rate_ops_s: f64,
        offered_bg_load: f64,
        power_cap_w: Option<f64>,
        seed: u64,
    ) -> SimulatedStepOutcome {
        let dur = if window_s.is_finite() && window_s > 1e-3 {
            window_s
        } else {
            0.25
        };
        let offered_rate = if offered_urgent_rate_ops_s.is_finite() {
            offered_urgent_rate_ops_s.max(0.0)
        } else {
            0.0
        };
        let bg_load = if offered_bg_load.is_finite() {
            offered_bg_load.clamp(0.0, 3.0)
        } else {
            0.0
        };

        let mixed_seed = seed
            ^ (u64::from(self.caps.device_index).wrapping_mul(0x9E37_79B9_7F4A_7C15))
            ^ (self.elapsed_s.to_bits().rotate_left(13));
        let mut rng = ChaCha8Rng::seed_from_u64(mixed_seed);

        let prof = &self.profiles[self.active_idx];
        let total_cu = self.caps.total_compute_units.max(1) as f64;
        let urgent_cu = prof.urgent_units.max(1) as f64;
        let bg_cu = prof.background_units.max(1) as f64;
        let is_part = prof.is_partitioned;
        let cu_ratio_ref = 16.0 / urgent_cu;

        let cap_w = power_cap_w
            .filter(|w| w.is_finite() && *w > 0.0)
            .unwrap_or(self.nominal_power_limit_w)
            .clamp(self.min_power_limit_w, self.nominal_power_limit_w);

        // Regime-specific service latency parameters at nominal SM clock.
        // Contention scales continuously with `bg_load` so shedding background work
        // (`bg_load -> 0`) removes interference naturally and migrating extra bg load
        // (`bg_load > 1`) increases contention on unpartitioned / shared-memory paths.
        let bg_contention = bg_load.clamp(0.0, 1.8);
        let (base_med_ms, jitter_frac, spike_prob, spike_mult, base_gpu_u, base_mem_u) = match kind
        {
            SimWorkloadKind::ComputeBound => {
                if !is_part {
                    let solo_med = 0.50;
                    let med = solo_med + 1.25 * bg_contention;
                    let sp_prob = (0.01 + 0.17 * bg_contention).clamp(0.01, 0.35);
                    let sp_mult = 1.12 + 1.23 * bg_contention.min(1.4);
                    (med, 0.07 + 0.07 * bg_contention.min(1.2), sp_prob, sp_mult, 95.0, 22.0)
                } else {
                    // Hardware SM isolation shields urgent SMs from background FIFO queue spikes.
                    let med = 0.56 * cu_ratio_ref.powf(0.75);
                    (med, 0.06, 0.01, 1.15, 93.0, 20.0)
                }
            }
            SimWorkloadKind::TensorBound => {
                if !is_part {
                    let solo_med = 0.72;
                    let med = solo_med + 1.58 * bg_contention;
                    let sp_prob = (0.01 + 0.19 * bg_contention).clamp(0.01, 0.38);
                    let sp_mult = 1.12 + 1.28 * bg_contention.min(1.4);
                    (med, 0.07 + 0.08 * bg_contention.min(1.2), sp_prob, sp_mult, 97.0, 40.0)
                } else {
                    let med = 0.80 * cu_ratio_ref.powf(0.70);
                    (med, 0.06, 0.01, 1.15, 95.0, 38.0)
                }
            }
            SimWorkloadKind::MemoryBwBound => {
                // Honest negative control: GDDR7/L2 is shared across Green Contexts.
                // Narrow slices have fewer SMs to hide memory latency and REGRESS vs unpartitioned.
                let mem_load_scale = 0.72 + 0.28 * bg_contention;
                if !is_part {
                    (1.40 * mem_load_scale, 0.08, 0.03, 1.18, 82.0, 78.0)
                } else {
                    let narrow_penalty = (total_cu / urgent_cu).powf(0.28).max(1.05);
                    (
                        1.40 * mem_load_scale * narrow_penalty,
                        0.09,
                        0.04,
                        1.22,
                        80.0,
                        76.0,
                    )
                }
            }
            SimWorkloadKind::Mixed => {
                if !is_part {
                    let solo_med = 0.90;
                    let med = solo_med + 0.75 * bg_contention;
                    let sp_prob = (0.02 + 0.10 * bg_contention).clamp(0.02, 0.25);
                    let sp_mult = 1.15 + 0.70 * bg_contention.min(1.4);
                    (med, 0.08 + 0.04 * bg_contention.min(1.2), sp_prob, sp_mult, 90.0, 52.0)
                } else {
                    let med = 1.15 * cu_ratio_ref.powf(0.42) * (0.86 + 0.14 * bg_contention);
                    (med, 0.08, 0.03, 1.25, 89.0, 50.0)
                }
            }
        };

        // Estimate urgent activity from a mode-independent solo service rate so
        // partitioned and unpartitioned modes draw identical power at equal offered load.
        let solo_urg_med_ms = match kind {
            SimWorkloadKind::ComputeBound => 0.50,
            SimWorkloadKind::TensorBound => 0.72,
            SimWorkloadKind::MemoryBwBound => 1.40,
            SimWorkloadKind::Mixed => 0.90,
        };
        let nominal_urg_cap_ops_s = 1000.0 / solo_urg_med_ms;
        let urg_activity = (offered_rate / nominal_urg_cap_ops_s).clamp(0.0, 1.2);
        let bg_activity = bg_load.clamp(0.0, 1.6);

        // Static + dynamic cubic power model: P(f) = P_static + P_dyn_nominal * (f / f_0)^3.
        // Identical formula for partitioned and unpartitioned modes at equal load.
        let p_static = self.static_power_w * (1.0 + 0.15 * self.wear);
        let base_dyn_w = match kind {
            SimWorkloadKind::ComputeBound => 80.0,
            SimWorkloadKind::TensorBound => 92.0,
            SimWorkloadKind::MemoryBwBound => 76.0,
            SimWorkloadKind::Mixed => 84.0,
        };
        let load_activity = (0.12 + 0.33 * urg_activity.min(1.0) + 0.55 * bg_activity).clamp(0.08, 1.45);
        let p_dyn_nominal = base_dyn_w
            * load_activity
            * (1.0 + 0.10 * self.wear)
            * (0.98 + 0.04 * rng.random::<f64>());
        let raw_power_w = p_static + p_dyn_nominal;

        let mut throttle_mask = 0u64;
        let (actual_power_w, power_clock_factor) = if raw_power_w > cap_w {
            throttle_mask |= POWER_THROTTLE_MASK & 0x04; // sw_power_cap
            // Clamp realized power to at least `p_static + 2.0` so high wear never
            // produces reported power/energy below static floor + minimum dynamic draw.
            let effective_power_w = cap_w.max(p_static + 2.0);
            let avail_dyn_w = (effective_power_w - p_static).max(2.0);
            let x = (avail_dyn_w / p_dyn_nominal.max(1.0))
                .cbrt()
                .clamp(0.28, 1.0);
            (effective_power_w, x)
        } else {
            (raw_power_w, 1.0)
        };

        // First-order thermal RC relaxation toward power + stress equilibrium.
        let t_eq = self.ambient_c + 0.24 * actual_power_w + self.thermal_stress_c + 8.0 * self.wear;
        let alpha = 1.0 - (-dur / 12.0).exp();
        self.temp_c = (self.temp_c + alpha * (t_eq - self.temp_c)).clamp(self.ambient_c, 105.0);

        let slowdown_f = f64::from(self.temp_slowdown_c);
        let thermal_clock_factor = if self.temp_c >= slowdown_f - 1.0 {
            throttle_mask |= THERMAL_THROTTLE_MASK;
            let overheat = (self.temp_c - (slowdown_f - 1.0)).max(0.0);
            (0.84 - 0.02 * overheat).clamp(0.60, 0.84)
        } else {
            1.0
        };
        if self.wear > 0.65 && self.temp_c >= slowdown_f - 2.0 {
            throttle_mask |= HW_SLOWDOWN_MASK;
        }

        let clock_factor = power_clock_factor * thermal_clock_factor * (1.0 - 0.10 * self.wear);
        let sm_clock_mhz = (self.base_sm_clock_mhz * clock_factor).clamp(500.0, 2600.0);
        let clock_latency_scale = (self.base_sm_clock_mhz / sm_clock_mhz) * (1.0 + 0.14 * self.wear);

        // Actual service latency at current SM clock + queueing response under high offered urgent load.
        let service_med_ms = (base_med_ms * clock_latency_scale).max(0.05);
        let effective_urg_cap_ops_s = 1000.0 / (service_med_ms * 1.08);
        let rho_u = (offered_rate / effective_urg_cap_ops_s).clamp(0.0, 1.5);
        let queue_delay_mult = if rho_u > 0.25 {
            1.0 + 0.28 * (rho_u - 0.25) / (1.0 - rho_u.min(0.90))
        } else {
            1.0
        };
        let scaled_med_ms = (service_med_ms * queue_delay_mult).max(0.05);

        // Urgent work conservation: completed ops cannot exceed offered arrivals OR slice capacity.
        let offered_ops_u64 = (offered_rate * dur).round() as u64;
        let capacity_ops_u64 = (effective_urg_cap_ops_s * dur).floor().max(0.0) as u64;
        let completed_urgent_ops = offered_ops_u64.min(capacity_ops_u64);
        let sample_count = if completed_urgent_ops == 0 {
            0
        } else {
            (completed_urgent_ops as usize).clamp(24, 256)
        };

        let mut latencies_ms = Vec::with_capacity(sample_count);
        for _ in 0..sample_count {
            let z = sample_standard_normal(&mut rng);
            let mut lat = scaled_med_ms * (1.0 + jitter_frac * z).max(0.35);
            if rng.random::<f64>() < spike_prob {
                lat *= spike_mult * (0.90 + 0.25 * rng.random::<f64>());
            }
            latencies_ms.push(lat);
        }

        // Background throughput conservation: bounded by offered bg work AND partition capacity.
        let bg_share = if is_part {
            (bg_cu / total_cu).clamp(0.05, 0.95)
        } else {
            (0.92 - 0.20 * urg_activity.min(1.0)).clamp(0.35, 0.95)
        };
        let bg_capacity_ops =
            dur * SIM_BG_BASE_OPS_PER_S * bg_share * (sm_clock_mhz / self.base_sm_clock_mhz);
        let offered_bg_ops = dur * SIM_BG_BASE_OPS_PER_S * bg_load;
        let bg_ops = offered_bg_ops.min(bg_capacity_ops);

        let energy_j = actual_power_w * dur;
        self.cumulative_energy_mj = self
            .cumulative_energy_mj
            .wrapping_add((energy_j * 1000.0).round() as u64);
        self.elapsed_s += dur;

        let util_scale = (0.15 + 0.85 * (0.35 * urg_activity.min(1.0) + 0.65 * bg_activity.min(1.0)))
            .clamp(0.05, 1.0);
        let gpu_util = (base_gpu_u * util_scale + 3.0 * (rng.random::<f64>() - 0.5))
            .round()
            .clamp(1.0, 100.0) as u32;
        let mem_util_floor = if kind == SimWorkloadKind::MemoryBwBound && bg_load >= 0.4 {
            66.0
        } else {
            1.0
        };
        let mem_util = (base_mem_u * (0.30 + 0.70 * bg_activity.min(1.2))
            + 4.0 * (rng.random::<f64>() - 0.5))
            .round()
            .clamp(mem_util_floor, 100.0) as u32;

        let snapshot = GpuSnapshot {
            timestamp_s: self.elapsed_s,
            power_w: Some(actual_power_w),
            power_limit_w: Some(cap_w),
            temp_c: Some(self.temp_c.round() as u32),
            temp_slowdown_c: self.temp_slowdown_c,
            sm_clock_mhz: Some(sm_clock_mhz.round() as u32),
            mem_clock_mhz: Some(14001),
            gpu_util_pct: Some(gpu_util),
            mem_util_pct: Some(mem_util),
            throttle_mask: Some(throttle_mask),
            throttle_labels: decode_throttle_reasons(throttle_mask),
            energy_mj: Some(self.cumulative_energy_mj),
        };
        self.last_snapshot = Some(snapshot.clone());

        SimulatedStepOutcome {
            latencies_ms,
            urgent_ops: completed_urgent_ops,
            bg_ops,
            snapshot,
            energy_j,
            duration_s: dur,
        }
    }
}

impl GpuPartitionBackend for SimulatedGpuBackend {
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
        self.active_idx = index;
        Ok(t0.elapsed().as_secs_f64() * 1000.0)
    }
}

/// Box-Muller standard normal sample using `ChaCha8Rng`.
fn sample_standard_normal(rng: &mut ChaCha8Rng) -> f64 {
    let u1 = rng.random::<f64>().clamp(1e-12, 1.0 - 1e-12);
    let u2 = rng.random::<f64>();
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

#[cfg(feature = "cuda")]
mod cuda_backends {
    use super::*;
    use crate::controller::GreenContextPool;
    use crate::silicon::{query_device_meta, CudaDeviceMeta, CudaStream, SiliconController};

    fn capabilities_from_cuda_meta(
        meta: &CudaDeviceMeta,
        partition_capability: PartitionCapability,
    ) -> DeviceCapabilities {
        DeviceCapabilities {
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
            is_simulated: false,
        }
    }

    /// Tier-1 NVIDIA hardware SM partitioning backend backed by [`GreenContextPool`].
    pub struct CudaGreenContextBackend {
        pool: GreenContextPool,
        caps: DeviceCapabilities,
        profiles: Vec<PartitionProfile>,
        active_idx: usize,
    }

    impl CudaGreenContextBackend {
        /// Pre-allocates hardware Green Context splits for `urgent_targets` on `controller`'s device.
        pub fn new(controller: &SiliconController, urgent_targets: &[i32]) -> Result<Self> {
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
            let caps =
                capabilities_from_cuda_meta(&meta, PartitionCapability::HardwareGreenContext);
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
            self.active_idx = index;
            let _ = self.pool.pair(index);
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
        /// Creates a Tier-2 stream-priority backend on CUDA `device_index`.
        pub fn new(device_index: i32) -> Result<Self> {
            let meta = query_device_meta(device_index)?;
            let least = meta.stream_priority_least;
            let greatest = meta.stream_priority_greatest;

            let unpart_urgent = CudaStream::new_with_priority(device_index, least)?;
            let unpart_bg = CudaStream::new_with_priority(device_index, least)?;
            let prio_urgent = CudaStream::new_with_priority(device_index, greatest)?;
            let prio_bg = CudaStream::new_with_priority(device_index, least)?;

            let caps = capabilities_from_cuda_meta(&meta, PartitionCapability::StreamPriority);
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
            self.active_idx = index;
            Ok(t0.elapsed().as_secs_f64() * 1000.0)
        }
    }
}

#[cfg(feature = "cuda")]
pub use cuda_backends::{CudaGreenContextBackend, CudaStreamPriorityBackend};

#[cfg(test)]
mod tests {
    use super::*;

    fn quantile_p95(xs: &[f64]) -> f64 {
        let mut sorted = xs.to_vec();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let pos = 0.95 * ((sorted.len() - 1) as f64);
        let lo = pos.floor() as usize;
        let hi = pos.ceil() as usize;
        sorted[lo] + (pos - lo as f64) * (sorted[hi] - sorted[lo])
    }

    #[test]
    fn simulated_backend_is_honest_and_deterministic() {
        let custom_caps = DeviceCapabilities {
            device_index: 0,
            name: "Spoofed NVIDIA H100".to_string(),
            vendor: GpuVendor::Nvidia,
            compute_capability: Some("9.0".to_string()),
            total_compute_units: 60,
            min_partition_size: 8,
            partition_alignment: 8,
            l2_cache_bytes: 48 * 1024 * 1024,
            total_memory_bytes: 16 * 1024 * 1024 * 1024,
            pci_bus_id: None,
            partition_capability: PartitionCapability::HardwareGreenContext,
            supports_balanced_wq: true,
            supports_power_cap: true,
            supports_hw_energy: true,
            is_simulated: false,
        };
        let b = SimulatedGpuBackend::custom(custom_caps, &[8, 16, 24]);
        // Honest hardware invariant: simulated backends can never spoof real silicon.
        assert!(b.capabilities().is_simulated);
        assert_eq!(b.capabilities().vendor, GpuVendor::Simulated);
        assert_eq!(b.profiles().len(), 4);
        assert_eq!(b.profiles()[0].label, "unpartitioned");
        assert_eq!(b.profiles()[1].label, "green_8u_52b");
        assert_eq!(b.profiles()[2].label, "green_16u_44b");
        assert_eq!(b.profiles()[3].label, "green_24u_36b");

        let mut b1 = SimulatedGpuBackend::rtx5080_like(0, &[8, 16, 24]);
        let mut b2 = SimulatedGpuBackend::rtx5080_like(0, &[8, 16, 24]);
        assert!(b1.select_profile(99).is_err());

        let o1 = b1.simulate_window(SimWorkloadKind::ComputeBound, 1.0, None, 42);
        let o2 = b2.simulate_window(SimWorkloadKind::ComputeBound, 1.0, None, 42);
        assert_eq!(o1, o2);
    }

    #[test]
    fn simulated_physics_matches_compute_isolation_and_memory_negative_control() {
        let mut b_comp = SimulatedGpuBackend::rtx5080_like(0, &[8, 16, 24]);
        let unpart = b_comp.simulate_window(SimWorkloadKind::ComputeBound, 1.0, None, 7);
        b_comp.select_profile(2).unwrap(); // 16u / 44b
        let part16 = b_comp.simulate_window(SimWorkloadKind::ComputeBound, 1.0, None, 7);
        assert!(
            quantile_p95(&part16.latencies_ms) < quantile_p95(&unpart.latencies_ms) * 0.5,
            "Expected ComputeBound partitioning to strongly cut p95 latency"
        );
        // Urgent ops are conserved under open-loop arrival rate.
        assert_eq!(unpart.urgent_ops, DEFAULT_SIM_URGENT_RATE_OPS_S as u64);
        assert_eq!(part16.urgent_ops, DEFAULT_SIM_URGENT_RATE_OPS_S as u64);

        let mut b_mem = SimulatedGpuBackend::rtx5080_like(1, &[8, 16, 24]);
        let mem_unpart = b_mem.simulate_window(SimWorkloadKind::MemoryBwBound, 1.0, None, 11);
        b_mem.select_profile(1).unwrap(); // narrow 8u slice
        let mem_narrow = b_mem.simulate_window(SimWorkloadKind::MemoryBwBound, 1.0, None, 11);
        assert!(mem_unpart.snapshot.mem_util_pct.unwrap() >= 65);
        assert!(mem_narrow.snapshot.mem_util_pct.unwrap() >= 65);
        assert!(
            quantile_p95(&mem_narrow.latencies_ms) > quantile_p95(&mem_unpart.latencies_ms),
            "Expected MemoryBwBound narrow split to regress p95 vs unpartitioned (negative control)"
        );

        // Thermal stress injection triggers thermal throttling cleanly.
        b_mem.inject_thermal_stress(35.0);
        let hot = b_mem.simulate_window(SimWorkloadKind::TensorBound, 1.0, None, 13);
        assert!(hot.snapshot.is_thermal_throttled());
    }

    #[test]
    fn simulated_power_model_has_interior_efficiency_peak_and_load_response() {
        // Static + cubic dynamic power: efficiency peaks at ~1.5 * P_static (~82.5 W)
        // and drops at the 60 W floor when static power dominates.
        let mut b_hi = SimulatedGpuBackend::rtx5080_like(0, &[8, 16, 24]);
        let mut b_mid = SimulatedGpuBackend::rtx5080_like(0, &[8, 16, 24]);
        let mut b_low = SimulatedGpuBackend::rtx5080_like(0, &[8, 16, 24]);
        b_hi.select_profile(2).unwrap();
        b_mid.select_profile(2).unwrap();
        b_low.select_profile(2).unwrap();

        let o_hi = b_hi.simulate_window_with_load(
            SimWorkloadKind::ComputeBound,
            1.0,
            200.0,
            1.0,
            Some(150.0),
            99,
        );
        let o_mid = b_mid.simulate_window_with_load(
            SimWorkloadKind::ComputeBound,
            1.0,
            200.0,
            1.0,
            Some(85.0),
            99,
        );
        let o_low = b_low.simulate_window_with_load(
            SimWorkloadKind::ComputeBound,
            1.0,
            200.0,
            1.0,
            Some(60.0),
            99,
        );

        let eff_hi = f64::from(o_hi.snapshot.sm_clock_mhz.unwrap()) / o_hi.energy_j;
        let eff_mid = f64::from(o_mid.snapshot.sm_clock_mhz.unwrap()) / o_mid.energy_j;
        let eff_low = f64::from(o_low.snapshot.sm_clock_mhz.unwrap()) / o_low.energy_j;
        assert!(
            eff_mid > eff_hi && eff_mid > eff_low,
            "Expected interior clock/J peak at 85 W (hi={eff_hi:.3}, mid={eff_mid:.3}, low={eff_low:.3})"
        );

        // Background load response: idle bg lowers power and unpartitioned contention;
        // migrated extra bg load increases power and respects capacity conservation.
        let mut b_idle = SimulatedGpuBackend::rtx5080_like(0, &[8, 16, 24]);
        let mut b_nom = SimulatedGpuBackend::rtx5080_like(0, &[8, 16, 24]);
        let mut b_heavy = SimulatedGpuBackend::rtx5080_like(0, &[8, 16, 24]);
        let out_idle =
            b_idle.simulate_window_with_load(SimWorkloadKind::ComputeBound, 1.0, 200.0, 0.0, None, 5);
        let out_nom =
            b_nom.simulate_window_with_load(SimWorkloadKind::ComputeBound, 1.0, 200.0, 1.0, None, 5);
        let out_heavy = b_heavy.simulate_window_with_load(
            SimWorkloadKind::ComputeBound,
            1.0,
            200.0,
            1.5,
            None,
            5,
        );
        assert_eq!(out_idle.bg_ops, 0.0);
        assert!(out_idle.energy_j < out_nom.energy_j);
        assert!(out_heavy.energy_j > out_nom.energy_j);
        assert!(quantile_p95(&out_idle.latencies_ms) < quantile_p95(&out_nom.latencies_ms));

        // Partitioned and unpartitioned must draw identical power at equal offered load.
        let mut b_unpart = SimulatedGpuBackend::rtx5080_like(0, &[8, 16, 24]);
        let mut b_part = SimulatedGpuBackend::rtx5080_like(0, &[8, 16, 24]);
        b_part.select_profile(2).unwrap();
        let o_unpart = b_unpart.simulate_window_with_load(
            SimWorkloadKind::ComputeBound,
            1.0,
            200.0,
            1.0,
            None,
            77,
        );
        let o_part = b_part.simulate_window_with_load(
            SimWorkloadKind::ComputeBound,
            1.0,
            200.0,
            1.0,
            None,
            77,
        );
        assert!(
            (o_unpart.energy_j - o_part.energy_j).abs() < 1e-9,
            "Expected identical board power/energy for equal offered load: unpart={} vs part={}",
            o_unpart.energy_j,
            o_part.energy_j
        );

        // High wear + low cap must clamp realized power to >= p_static + 2.0 W.
        let mut b_worn = SimulatedGpuBackend::rtx5080_like(0, &[8, 16, 24]);
        b_worn.set_degradation(1.0);
        let o_worn = b_worn.simulate_window_with_load(
            SimWorkloadKind::ComputeBound,
            1.0,
            200.0,
            1.0,
            Some(60.0),
            77,
        );
        let expected_floor = SIM_STATIC_POWER_W * 1.15 + 2.0;
        assert!(
            o_worn.snapshot.power_w.unwrap() >= expected_floor - 1e-9,
            "Realized power {} fell below static floor {}",
            o_worn.snapshot.power_w.unwrap(),
            expected_floor
        );
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_green_context_and_stream_priority_backends_live() {
        let ctrl = crate::silicon::SiliconController::new(0).expect("init CUDA device 0");
        let mut green =
            CudaGreenContextBackend::new(&ctrl, &[8, 16]).expect("GreenContext backend");
        assert!(green.is_hardware_isolated());
        assert!(!green.capabilities().is_simulated);
        assert_eq!(green.capabilities().vendor, GpuVendor::Nvidia);
        assert!(green.profiles().len() >= 3);
        assert_eq!(green.active_index(), 0);
        assert!(green.select_profile(1).expect("select profile 1") >= 0.0);
        assert_eq!(green.active_index(), 1);
        let (u_ref, b_ref) = green.active_stream_refs().expect("active green stream refs");
        assert_ne!(u_ref, b_ref);
        assert!(green.select_profile(99).is_err());
        green.close().expect("close green backend");
        assert!(green.profiles().is_empty());
        assert!(green.select_profile(0).is_err());

        let mut prio = CudaStreamPriorityBackend::new(0).expect("StreamPriority backend");
        assert!(!prio.is_hardware_isolated());
        assert!(!prio.capabilities().is_simulated);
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
