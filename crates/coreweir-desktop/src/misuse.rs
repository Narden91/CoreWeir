//! 5-signal GPU misuse detector, zero-interference `%smid` probe guard, and bounded power-cap advisor.

use std::fmt;

use serde::{Deserialize, Serialize};

use coreweir::backend::{DeviceCapabilities, PartitionProfile};
use coreweir::error::Result;
use coreweir::nvml::{GpuProcessInfo, GpuProcessKind, GpuSnapshot};

/// Maximum spin cycles permitted for a minimal `%smid` verification probe.
pub const MAX_PROBE_SPIN_CYCLES: u64 = 50_000;

/// GPU utilization threshold (%) above which automatic `%smid` spin-probes pause.
pub const PROBE_BUSY_GPU_UTIL_PCT: u32 = 15;

/// Hysteresis floor (%) at or below which `%smid` probes may resume after sustained idle.
pub const PROBE_RESUME_GPU_UTIL_PCT: u32 = 10;

/// Classification of the 5 live GPU misuse / contention signals.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MisuseKind {
    /// VRAM usage >= 90% of total capacity (WDDM shared-RAM PCIe spillover risk).
    VramOversubscriptionRisk,
    /// Thermal headroom < 8.0 C or active SW/HW thermal slowdown bit set.
    ThermalSlowdownOrThrottle,
    /// DRAM controller utilization >= 60% while a narrow SM Green Context slice is active.
    DramBandwidthContentionUnderSlicing,
    /// PCIe replay counter increased or PCIe link gen/width degraded under load.
    PcieLinkDegradationOrReplay,
    /// Two or more compute/graphics processes competing without SM isolation.
    UnisolatedMultiProcessContention,
}

impl MisuseKind {
    /// Canonical short label.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::VramOversubscriptionRisk => "vram_oversubscription",
            Self::ThermalSlowdownOrThrottle => "thermal_slowdown",
            Self::DramBandwidthContentionUnderSlicing => "dram_bw_slicing_contention",
            Self::PcieLinkDegradationOrReplay => "pcie_link_degradation",
            Self::UnisolatedMultiProcessContention => "unisolated_multiprocess_contention",
        }
    }
}

impl fmt::Display for MisuseKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Severity level for a detected GPU misuse condition.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum MisuseSeverity {
    Info,
    Warning,
    Critical,
}

/// Structured misuse alert emitted by [`MisuseDetector`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MisuseAlert {
    pub kind: MisuseKind,
    pub severity: MisuseSeverity,
    pub title: String,
    pub detail: String,
    pub recommendation: String,
    pub pids: Vec<u32>,
}

/// Stateful 5-signal GPU misuse and contention detector.
#[derive(Debug, Clone, Default)]
pub struct MisuseDetector {
    prev_pcie_replay_count: Option<u64>,
    baseline_pcie_gen: Option<u32>,
    baseline_pcie_width: Option<u32>,
}

impl MisuseDetector {
    /// Creates a new [`MisuseDetector`] with empty PCIe baseline history.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Evaluates all 5 misuse signals against the current GPU snapshot, capabilities,
    /// active partition profile, and visible processes, populating `out` in-place.
    pub fn evaluate_into(
        &mut self,
        snap: &GpuSnapshot,
        caps: Option<&DeviceCapabilities>,
        active_profile: Option<&PartitionProfile>,
        processes: &[GpuProcessInfo],
        out: &mut Vec<MisuseAlert>,
    ) {
        out.clear();

        // 1. VRAM oversubscription risk (mem_used / mem_total >= 0.90).
        let mem_total = caps
            .and_then(|c| (c.total_memory_bytes > 0).then_some(c.total_memory_bytes))
            .or_else(|| {
                snap.mem_used_bytes
                    .zip(snap.mem_free_bytes)
                    .map(|(u, f)| u.saturating_add(f))
                    .filter(|&t| t > 0)
            });
        if let (Some(used), Some(total)) = (snap.mem_used_bytes, mem_total) {
            let ratio = (used as f64) / (total as f64);
            if ratio >= 0.90 {
                let used_gib = (used as f64) / (1024.0 * 1024.0 * 1024.0);
                let total_gib = (total as f64) / (1024.0 * 1024.0 * 1024.0);
                let severity = if ratio >= 0.96 {
                    MisuseSeverity::Critical
                } else {
                    MisuseSeverity::Warning
                };
                out.push(MisuseAlert {
                    kind: MisuseKind::VramOversubscriptionRisk,
                    severity,
                    title: "VRAM oversubscription risk".to_string(),
                    detail: format!(
                        "{used_gib:.2} / {total_gib:.2} GiB used ({:.1}%); WDDM shared-RAM PCIe spillover risk",
                        ratio * 100.0
                    ),
                    recommendation:
                        "Reduce batch/KV-cache footprint or unload inactive VRAM consumers before spillover degrades latency."
                            .to_string(),
                    pids: Vec::new(),
                });
            }
        }

        // 2. Thermal slowdown or low headroom (< 8.0 C or thermal throttle bit active).
        let headroom_c = snap.thermal_headroom_c();
        let thermal_throttled = snap.is_thermal_throttled();
        if thermal_throttled || headroom_c.is_some_and(|h| h < 8.0) {
            let severity = if thermal_throttled || headroom_c.is_some_and(|h| h < 3.0) {
                MisuseSeverity::Critical
            } else {
                MisuseSeverity::Warning
            };
            let headroom_str = headroom_c
                .map(|h| format!("{h:.1} C headroom"))
                .unwrap_or_else(|| "headroom unknown".to_string());
            let temp_str = snap
                .temp_c
                .map(|t| format!("{t} C"))
                .unwrap_or_else(|| "N/A".to_string());
            let labels = if snap.throttle_labels.is_empty() {
                "none".to_string()
            } else {
                snap.throttle_labels.join(", ")
            };
            out.push(MisuseAlert {
                kind: MisuseKind::ThermalSlowdownOrThrottle,
                severity,
                title: "Thermal slowdown / low headroom".to_string(),
                detail: format!(
                    "Core temp {temp_str} ({headroom_str}); throttle flags: {labels}"
                ),
                recommendation:
                    "Revert narrow SM splits to unpartitioned and enable Power Tailor or improve cooling airflow."
                        .to_string(),
                pids: Vec::new(),
            });
        }

        // 3. DRAM bandwidth contention under narrow SM slicing (mem_util >= 60%).
        if active_profile.is_some_and(|p| p.is_partitioned) {
            if let Some(mem_util) = snap.mem_util_pct {
                if mem_util >= 60 {
                    let label = active_profile
                        .map(|p| p.label.as_str())
                        .unwrap_or("partitioned");
                    out.push(MisuseAlert {
                        kind: MisuseKind::DramBandwidthContentionUnderSlicing,
                        severity: MisuseSeverity::Warning,
                        title: "DRAM bandwidth contention under SM slicing".to_string(),
                        detail: format!(
                            "Memory controller load is {mem_util}% (>= 60%) while `{label}` slice is active"
                        ),
                        recommendation:
                            "Roll back to unpartitioned execution to avoid L2/GDDR bandwidth starvation."
                                .to_string(),
                        pids: Vec::new(),
                    });
                }
            }
        }

        // 4. PCIe replay storm or link gen/width degradation under load.
        let replay_delta = match (self.prev_pcie_replay_count, snap.pcie_replay_count) {
            (Some(prev), Some(cur)) if cur > prev => cur - prev,
            _ => 0,
        };
        if let Some(cur_replays) = snap.pcie_replay_count {
            self.prev_pcie_replay_count = Some(cur_replays);
        }

        let gpu_loaded = snap.gpu_util_pct.unwrap_or(0) >= 35;
        let mut link_degraded_msg: Option<String> = None;

        if let Some(gen) = snap.pcie_link_gen.filter(|&g| g > 0) {
            if gpu_loaded {
                if let Some(base_gen) = self.baseline_pcie_gen {
                    if gen < base_gen {
                        link_degraded_msg = Some(format!("PCIe Gen{gen} < baseline Gen{base_gen}"));
                    }
                }
                self.baseline_pcie_gen = Some(self.baseline_pcie_gen.map_or(gen, |b| b.max(gen)));
            }
        }
        if let Some(width) = snap.pcie_link_width.filter(|&w| w > 0) {
            if gpu_loaded {
                if let Some(base_width) = self.baseline_pcie_width {
                    if width < base_width {
                        let msg = format!("x{width} < baseline x{base_width}");
                        link_degraded_msg = Some(match link_degraded_msg {
                            Some(prev) => format!("{prev}, {msg}"),
                            None => msg,
                        });
                    }
                }
                self.baseline_pcie_width =
                    Some(self.baseline_pcie_width.map_or(width, |b| b.max(width)));
            }
        }

        if replay_delta > 0 || link_degraded_msg.is_some() {
            let mut parts = Vec::new();
            if replay_delta > 0 {
                parts.push(format!("+{replay_delta} PCIe replays"));
            }
            if let Some(ref msg) = link_degraded_msg {
                parts.push(msg.clone());
            }
            let severity = if replay_delta >= 10 || link_degraded_msg.is_some() {
                MisuseSeverity::Critical
            } else {
                MisuseSeverity::Warning
            };
            out.push(MisuseAlert {
                kind: MisuseKind::PcieLinkDegradationOrReplay,
                severity,
                title: "PCIe link degradation / replay activity".to_string(),
                detail: parts.join("; "),
                recommendation:
                    "Inspect PCIe seating, riser/power saving settings (ASPM), and host-device transfer bursts."
                        .to_string(),
                pids: Vec::new(),
            });
        }

        // 5. Unisolated multi-process contention (>= 2 active GPU processes contending).
        // Ignore idle Graphics / ComputeAndGraphics desktop compositor or browser processes
        // when the GPU is idle so we do not emit false warnings at 0% load.
        let agg_gpu_util = snap.gpu_util_pct.unwrap_or(0);
        let active_procs: Vec<&GpuProcessInfo> = processes
            .iter()
            .filter(|p| {
                p.kind == GpuProcessKind::Compute
                    || p.sm_util_pct.is_some_and(|u| u > 5)
                    || p.mem_util_pct.is_some_and(|u| u > 5)
            })
            .collect();
        let contended_procs: &[GpuProcessInfo] = if active_procs.len() >= 2 {
            processes
        } else if agg_gpu_util >= 15 && processes.len() >= 2 {
            // Under Windows WDDM, per-process utilization may be unavailable even during real load.
            processes
        } else {
            &[]
        };

        if contended_procs.len() >= 2 {
            let pids: Vec<u32> = if active_procs.len() >= 2 {
                active_procs.iter().map(|p| p.pid).collect()
            } else {
                contended_procs.iter().map(|p| p.pid).collect()
            };
            let pid_text = pids
                .iter()
                .map(|p| p.to_string())
                .collect::<Vec<_>>()
                .join(", ");
            let partitioned_note = if active_profile.is_some_and(|p| p.is_partitioned) {
                " (in-process Green Context does not isolate external OS processes)"
            } else {
                " unpartitioned"
            };
            out.push(MisuseAlert {
                kind: MisuseKind::UnisolatedMultiProcessContention,
                severity: MisuseSeverity::Warning,
                title: "Unisolated multi-process GPU contention".to_string(),
                detail: format!(
                    "{} active GPU processes{partitioned_note} (PIDs: [{pid_text}])",
                    pids.len()
                ),
                recommendation:
                    "Route cooperative workloads through CoreWeir `ExternalStream` / loopback bridge (or Linux CUDA MPS) to isolate SM slices."
                        .to_string(),
                pids,
            });
        }
    }

    /// Convenience wrapper returning a freshly allocated `Vec<MisuseAlert>`.
    #[must_use]
    pub fn evaluate(
        &mut self,
        snap: &GpuSnapshot,
        caps: Option<&DeviceCapabilities>,
        active_profile: Option<&PartitionProfile>,
        processes: &[GpuProcessInfo],
    ) -> Vec<MisuseAlert> {
        let mut out = Vec::new();
        self.evaluate_into(snap, caps, active_profile, processes, &mut out);
        out
    }
}

/// Probe policy emitted by [`ProbeGuard`] to prevent intrusive spin-probing during busy workloads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ProbePolicy {
    /// GPU is sufficiently idle; minimal (`<= 50_000` spin cycles) verification probes are permitted.
    AllowMinimal,
    /// GPU utilization > 15% or external active compute process detected; automatic spin-probes paused.
    PauseBusy,
}

/// Zero-interference hysteresis guard governing `%smid` spin-probes.
#[derive(Debug, Clone)]
pub struct ProbeGuard {
    policy: ProbePolicy,
    busy_threshold_pct: u32,
    resume_threshold_pct: u32,
    resume_confirm_ticks: usize,
    idle_streak: usize,
}

impl Default for ProbeGuard {
    fn default() -> Self {
        Self::new(PROBE_BUSY_GPU_UTIL_PCT, PROBE_RESUME_GPU_UTIL_PCT, 2)
    }
}

impl ProbeGuard {
    /// Creates a [`ProbeGuard`] with explicit busy threshold, hysteresis resume floor, and streak.
    #[must_use]
    pub fn new(
        busy_threshold_pct: u32,
        resume_threshold_pct: u32,
        resume_confirm_ticks: usize,
    ) -> Self {
        let busy = busy_threshold_pct.min(100);
        let resume = resume_threshold_pct.min(busy);
        Self {
            policy: ProbePolicy::AllowMinimal,
            busy_threshold_pct: busy,
            resume_threshold_pct: resume,
            resume_confirm_ticks: resume_confirm_ticks.max(1),
            idle_streak: 0,
        }
    }

    /// Current policy without mutating state.
    #[inline]
    #[must_use]
    pub fn policy(&self) -> ProbePolicy {
        self.policy
    }

    /// Returns `true` if `processes` contains an external active compute workload or busy GPU PID.
    #[must_use]
    pub fn has_external_active_workload(processes: &[GpuProcessInfo], self_pid: u32) -> bool {
        processes.iter().any(|p| {
            p.pid != self_pid
                && (p.kind == GpuProcessKind::Compute
                    || p.sm_util_pct.is_some_and(|u| u > PROBE_BUSY_GPU_UTIL_PCT)
                    || p.mem_util_pct.is_some_and(|u| u > PROBE_BUSY_GPU_UTIL_PCT))
        })
    }

    /// Evaluates GPU utilization and running processes with hysteresis.
    pub fn evaluate(
        &mut self,
        gpu_util_pct: Option<u32>,
        processes: &[GpuProcessInfo],
        self_pid: u32,
    ) -> ProbePolicy {
        let util_busy = gpu_util_pct.is_some_and(|u| u > self.busy_threshold_pct);
        let ext_busy = Self::has_external_active_workload(processes, self_pid);

        if util_busy || ext_busy {
            self.policy = ProbePolicy::PauseBusy;
            self.idle_streak = 0;
            return self.policy;
        }

        if self.policy == ProbePolicy::PauseBusy {
            let below_resume = gpu_util_pct.is_none_or(|u| u <= self.resume_threshold_pct);
            if below_resume {
                self.idle_streak = self.idle_streak.saturating_add(1);
                if self.idle_streak >= self.resume_confirm_ticks {
                    self.policy = ProbePolicy::AllowMinimal;
                    self.idle_streak = 0;
                }
            } else {
                // Inside hysteresis deadband (11..=15%): keep paused and reset idle streak.
                self.idle_streak = 0;
            }
        }

        self.policy
    }
}

/// Active mode for NVML board power-cap tailoring.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PowerTailorMode {
    /// Disabled; hardware power cap left untouched / restored.
    Off,
    /// Actively applying bounded NVML power limits (restored on normal exit / Drop).
    AutoCap,
    /// Read-only recommendations only (power cap unsupported or OS/driver denied permission).
    Advisory,
}

/// Output of [`PowerTailorAdvisor::evaluate_and_apply`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PowerTailorAdvice {
    pub mode: PowerTailorMode,
    pub target_watts: Option<f64>,
    pub applied_watts: Option<f64>,
    pub permission_denied: bool,
    pub reason: String,
    pub notice: Option<String>,
}

/// Bounded NVML power-cap advisor that degrades cleanly to [`PowerTailorMode::Advisory`]
/// whenever `set_power_limit_w` returns `Ok(false)` (permission denied) or `Err`.
#[derive(Debug, Clone)]
pub struct PowerTailorAdvisor {
    mode: PowerTailorMode,
    permission_denied: bool,
    last_applied_watts: Option<f64>,
    last_target_watts: Option<f64>,
}

impl Default for PowerTailorAdvisor {
    fn default() -> Self {
        Self::new()
    }
}

impl PowerTailorAdvisor {
    /// Creates a new advisor starting in [`PowerTailorMode::Off`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            mode: PowerTailorMode::Off,
            permission_denied: false,
            last_applied_watts: None,
            last_target_watts: None,
        }
    }

    /// Current operating mode.
    #[inline]
    #[must_use]
    pub fn mode(&self) -> PowerTailorMode {
        self.mode
    }

    /// Whether OS/driver previously denied `set_power_limit_w`.
    #[inline]
    #[must_use]
    pub fn permission_denied(&self) -> bool {
        self.permission_denied
    }

    /// Last successfully applied power cap in Watts, if any.
    #[inline]
    #[must_use]
    pub fn last_applied_watts(&self) -> Option<f64> {
        self.last_applied_watts
    }

    /// Computes a bounded target power cap in Watts from hardware bounds, Roofline suggestion,
    /// and thermal headroom, returning `None` if bounds are unavailable.
    #[must_use]
    pub fn compute_bounded_target_w(
        caps: Option<&DeviceCapabilities>,
        snap: &GpuSnapshot,
        roofline_rec_w: Option<f64>,
    ) -> Option<f64> {
        let (min_w, max_w) = caps.and_then(|c| c.power_bounds_w)?;
        if !min_w.is_finite() || !max_w.is_finite() || min_w <= 0.0 || max_w < min_w {
            return None;
        }

        // Anchor on the fixed hardware default limit when management power limits are writable so
        // repeated `AutoCap` writes cannot ratchet the cap down (`0.90^k`). On read-only laptop
        // VBIOSes where `power_management_limit_w` is `None` (e.g. 55 W enforced vs 80 W default),
        // anchor on `min(default_w, enforced_limit_w)` so advisories stay below the active ceiling.
        let default_w = caps
            .and_then(|c| c.power_default_limit_w)
            .or(snap.power_default_limit_w)
            .filter(|w| w.is_finite() && *w > 0.0);
        let readonly_enforced_w = if snap.power_management_limit_w.is_none() {
            snap.power_limit_w.filter(|w| w.is_finite() && *w > 0.0)
        } else {
            None
        };
        let nominal_w = match (default_w, readonly_enforced_w) {
            (Some(def), Some(enf)) => def.min(enf),
            (Some(def), None) => def,
            (None, Some(enf)) => enf,
            (None, None) => snap
                .power_management_limit_w
                .or(snap.power_limit_w)
                .filter(|w| w.is_finite() && *w > 0.0)
                .unwrap_or(max_w),
        }
        .clamp(min_w, max_w);

        let mut candidate = roofline_rec_w
            .filter(|w| w.is_finite() && *w > 0.0)
            .unwrap_or(nominal_w);

        // Apply protective thermal trim when headroom tightens below 14 C.
        if snap.is_thermal_throttled() || snap.thermal_headroom_c().is_some_and(|h| h < 8.0) {
            candidate = candidate.min(nominal_w * 0.90);
        } else if snap.thermal_headroom_c().is_some_and(|h| h < 14.0) {
            candidate = candidate.min(nominal_w * 0.95);
        } else if roofline_rec_w.is_none()
            && snap.mem_util_pct.is_some_and(|m| m >= 55)
            && snap.gpu_util_pct.is_some_and(|g| (15..75).contains(&g))
        {
            // Memory-bandwidth-bound load with spare core headroom: trim core board power slightly
            // to improve Joules/op without starving GDDR7 channels.
            candidate = candidate.min(nominal_w * 0.92);
        }

        Some(candidate.clamp(min_w, max_w))
    }

    /// Evaluates the bounded power-cap recommendation and invokes `apply_fn(target_w)` when armed.
    ///
    /// Explicitly treats `Ok(false)` when `supports_power_cap() == true` as permission denied and
    /// transitions to [`PowerTailorMode::Advisory`].
    pub fn evaluate_and_apply<F>(
        &mut self,
        enabled: bool,
        caps: Option<&DeviceCapabilities>,
        snap: &GpuSnapshot,
        roofline_rec_w: Option<f64>,
        apply_fn: F,
    ) -> PowerTailorAdvice
    where
        F: FnOnce(f64) -> Result<bool>,
    {
        if !enabled {
            self.mode = PowerTailorMode::Off;
            self.last_applied_watts = None;
            self.last_target_watts = None;
            return PowerTailorAdvice {
                mode: PowerTailorMode::Off,
                target_watts: None,
                applied_watts: None,
                permission_denied: self.permission_denied,
                reason: "Power Tailor disabled by user.".to_string(),
                notice: None,
            };
        }

        let target_w = Self::compute_bounded_target_w(caps, snap, roofline_rec_w);
        self.last_target_watts = target_w;
        let supports_cap = caps.is_some_and(|c| c.supports_power_cap);

        if !supports_cap {
            self.mode = PowerTailorMode::Advisory;
            self.last_applied_watts = None;
            return PowerTailorAdvice {
                mode: PowerTailorMode::Advisory,
                target_watts: target_w,
                applied_watts: None,
                permission_denied: false,
                reason: "Hardware/driver does not expose NVML power management limit control."
                    .to_string(),
                notice: Some(
                    "Advisory mode: device does not support programmable NVML power caps."
                        .to_string(),
                ),
            };
        }

        if self.permission_denied {
            self.mode = PowerTailorMode::Advisory;
            self.last_applied_watts = None;
            return PowerTailorAdvice {
                mode: PowerTailorMode::Advisory,
                target_watts: target_w,
                applied_watts: None,
                permission_denied: true,
                reason:
                    "OS/driver denied NVML power limit modification; remaining in Advisory mode."
                        .to_string(),
                notice: Some(
                    "Advisory mode: elevated privileges (Admin/root) required to apply NVML power caps."
                        .to_string(),
                ),
            };
        }

        let Some(target) = target_w else {
            self.mode = PowerTailorMode::Advisory;
            return PowerTailorAdvice {
                mode: PowerTailorMode::Advisory,
                target_watts: None,
                applied_watts: self.last_applied_watts,
                permission_denied: false,
                reason: "Power limit bounds unavailable from NVML; awaiting valid bounds."
                    .to_string(),
                notice: Some("Advisory mode: valid hardware power bounds unavailable.".to_string()),
            };
        };

        // Avoid redundant NVML writes when already within 0.5 W of target.
        if let Some(prev) = self.last_applied_watts {
            if (prev - target).abs() < 0.5 {
                self.mode = PowerTailorMode::AutoCap;
                return PowerTailorAdvice {
                    mode: PowerTailorMode::AutoCap,
                    target_watts: Some(target),
                    applied_watts: Some(prev),
                    permission_denied: false,
                    reason: format!("Holding bounded power cap at {prev:.1} W."),
                    notice: Some(
                        "Auto-Cap active: baseline limit restores on normal exit/window close; SIGKILL/crash skips Drop"
                            .to_string(),
                    ),
                };
            }
        }

        match apply_fn(target) {
            Ok(true) => {
                self.mode = PowerTailorMode::AutoCap;
                self.last_applied_watts = Some(target);
                PowerTailorAdvice {
                    mode: PowerTailorMode::AutoCap,
                    target_watts: Some(target),
                    applied_watts: Some(target),
                    permission_denied: false,
                    reason: format!("Applied bounded NVML power cap: {target:.1} W."),
                    notice: Some(
                        "Auto-Cap active: baseline limit restores on normal exit/window close; SIGKILL/crash skips Drop"
                            .to_string(),
                    ),
                }
            }
            Ok(false) => {
                // `supports_power_cap() == true` + `Ok(false)` => NVML_ERROR_NO_PERMISSION / NOT_SUPPORTED.
                self.permission_denied = true;
                self.mode = PowerTailorMode::Advisory;
                self.last_applied_watts = None;
                PowerTailorAdvice {
                    mode: PowerTailorMode::Advisory,
                    target_watts: Some(target),
                    applied_watts: None,
                    permission_denied: true,
                    reason: format!(
                        "NVML returned Ok(false) (permission denied/unsupported) when applying {target:.1} W; switched to Advisory mode."
                    ),
                    notice: Some(
                        "Advisory mode: NVML denied power-cap permission (run as Admin/root to enable Auto-Cap)."
                            .to_string(),
                    ),
                }
            }
            Err(err) => {
                self.mode = PowerTailorMode::Advisory;
                self.last_applied_watts = None;
                PowerTailorAdvice {
                    mode: PowerTailorMode::Advisory,
                    target_watts: Some(target),
                    applied_watts: None,
                    permission_denied: false,
                    reason: format!("NVML set_power_limit_w failed ({err}); switched to Advisory mode."),
                    notice: Some(format!("Advisory mode: {err}")),
                }
            }
        }
    }
}
