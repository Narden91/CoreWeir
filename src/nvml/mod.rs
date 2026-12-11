//! Cross-platform NVIDIA NVML telemetry via `libloading` (`nvml.dll` / `libnvidia-ml.so.1`)
//! plus zero-dependency telemetry snapshot and energy-window primitives.
//!
//! Pure-Rust types ([`GpuSnapshot`], [`EnergyWindow`], [`compute_energy_window`],
//! [`compute_energy_window_with_source`], [`decode_throttle_reasons`], [`normalize_pci_bus_id`],
//! and throttle bitmask constants) are always compiled without external dependencies. Live NVML
//! bindings ([`NvmlMonitor`] and [`PowerSampler`]) are enabled via
//! `#[cfg(feature = "nvml")]`.
//!
//! Explicitly checks every NVML return code: fatal initialization and handle
//! errors propagate as [`crate::error::CoreWeirError::Nvml`], while unsupported per-field
//! queries (`NVML_ERROR_NOT_SUPPORTED`) yield `None` rather than silent zeros.
//! Any power management limit changed via [`NvmlMonitor::set_power_limit_w`] is
//! automatically restored to its pre-modification management limit on [`Drop`].
//! [`PowerSampler`] uses a pre-allocated sample buffer, a `Condvar` wakeup for
//! immediate teardown, `Instant`-weighted trapezoidal integration, and a
//! `wrapping_sub` plausibility guard for the hardware energy counter.

#[cfg(feature = "nvml")]
mod live;
#[cfg(feature = "nvml")]
mod sampler;
mod snapshot;

pub use crate::_internal::pci::normalize_pci_bus_id;
#[cfg(feature = "nvml")]
pub use live::NvmlMonitor;
#[cfg(feature = "nvml")]
pub use sampler::PowerSampler;
pub use snapshot::{
    compute_energy_window, compute_energy_window_with_bounds, compute_energy_window_with_source,
    decode_throttle_reasons, EnergyWindow, GpuProcessInfo, GpuProcessKind, GpuSnapshot,
    NvmlSystemInfo, HW_SLOWDOWN_MASK, POWER_THROTTLE_MASK, THERMAL_THROTTLE_MASK,
};

#[cfg(test)]
mod tests {
    use super::*;

    fn test_snapshot(temp_c: u32, temp_slowdown_c: Option<u32>, throttle_mask: u64) -> GpuSnapshot {
        GpuSnapshot {
            power_w: Some(50.0),
            power_limit_w: Some(80.0),
            temp_c: Some(temp_c),
            temp_slowdown_c,
            sm_clock_mhz: Some(2100),
            max_sm_clock_mhz: Some(3000),
            mem_clock_mhz: Some(14001),
            gpu_util_pct: Some(90),
            mem_util_pct: Some(20),
            throttle_mask: Some(throttle_mask),
            throttle_labels: decode_throttle_reasons(throttle_mask),
            ..GpuSnapshot::default()
        }
    }

    #[test]
    fn normalize_pci_bus_id_validates_hex_and_pci_ranges() {
        assert_eq!(
            normalize_pci_bus_id("0000:01:00.0"),
            Some("00000000:01:00.0".to_string())
        );
        assert_eq!(
            normalize_pci_bus_id("00000000:ff:1f.7"),
            Some("00000000:ff:1f.7".to_string())
        );
        assert_eq!(
            normalize_pci_bus_id("0000:AB:0C"),
            Some("00000000:ab:0c.0".to_string())
        );

        // Reject signed/non-hex tokens and out-of-range PCI bus/dev/func numbers.
        assert_eq!(normalize_pci_bus_id("0000:+1:00.0"), None);
        assert_eq!(normalize_pci_bus_id("+000:01:00.0"), None);
        assert_eq!(normalize_pci_bus_id("0000:100:00.0"), None);
        assert_eq!(normalize_pci_bus_id("0000:01:20.0"), None);
        assert_eq!(normalize_pci_bus_id("0000:01:00.8"), None);
        assert_eq!(normalize_pci_bus_id("0000:01:00."), None);
        assert_eq!(normalize_pci_bus_id(""), None);
    }

    #[test]
    fn throttle_decode_headroom_and_soh_score_work_without_nvml_feature() {
        let labels = decode_throttle_reasons(THERMAL_THROTTLE_MASK | POWER_THROTTLE_MASK);
        assert!(labels.contains(&"sw_thermal_slowdown".to_string()));
        assert!(labels.contains(&"hw_thermal_slowdown".to_string()));
        assert!(labels.contains(&"sw_power_cap".to_string()));
        assert!(labels.contains(&"hw_power_brake".to_string()));

        let healthy = test_snapshot(60, Some(87), 0);
        assert_eq!(healthy.thermal_headroom_c(), Some(27.0));
        assert_eq!(healthy.soh_score(), Some(100.0));
        assert!(!healthy.is_thermal_throttled());

        // Missing slowdown threshold yields None rather than assuming 87 C.
        let no_thresh = test_snapshot(60, None, 0);
        assert_eq!(no_thresh.thermal_headroom_c(), None);

        // Missing core temp or power sensors yields None from soh_score.
        let mut missing_pwr = healthy.clone();
        missing_pwr.power_w = None;
        assert_eq!(missing_pwr.soh_score(), None);

        let mut hot = test_snapshot(86, Some(87), THERMAL_THROTTLE_MASK | HW_SLOWDOWN_MASK);
        hot.pcie_replay_count = Some(12);
        assert!(hot.is_thermal_throttled());
        assert!(hot.soh_score().unwrap() < 40.0);
    }

    #[test]
    fn energy_window_handles_wraparound_zero_delta_bounds_and_rejects_zero_power() {
        let mut s0 = test_snapshot(65, Some(87), 0);
        s0.timestamp_s = 0.0;
        s0.power_w = Some(100.0);
        s0.power_limit_w = Some(150.0);
        s0.energy_mj = Some(u64::MAX - 50_000);

        let mut s1 = s0.clone();
        s1.timestamp_s = 1.5;
        s1.energy_mj = Some(100_000);

        let win = compute_energy_window(&[s0.clone(), s1.clone()], 1.5, Some(u64::MAX - 50_000));
        assert!(win.hw_energy_valid);
        assert_eq!(win.power_samples, 2);
        assert_eq!(win.energy_source, "nvml_hardware_counter");
        assert!((win.energy_j - 150.001).abs() < 0.01);
        assert!((win.trap_energy_j - 150.0).abs() < 1e-6);

        // delta_mj == 0 falls back cleanly to trapezoid integration without error.
        let mut s0_same = s0.clone();
        s0_same.energy_mj = Some(500_000);
        let mut s1_same = s1.clone();
        s1_same.energy_mj = Some(500_000);
        let zero_delta_win =
            compute_energy_window_with_source(&[s0_same, s1_same], 1.5, Some(500_000), "nvml")
                .unwrap();
        assert!(!zero_delta_win.hw_energy_valid);
        assert_eq!(zero_delta_win.hw_energy_j, None);
        assert_eq!(zero_delta_win.energy_source, "nvml_power_trapezoid");
        assert!((zero_delta_win.energy_j - 150.0).abs() < 1e-6);

        // Plausibility cap honors >150 W hardware bounds cleanly (e.g. 600 W H100/RTX5090).
        let mut s0_hi = s0.clone();
        s0_hi.power_w = Some(550.0);
        s0_hi.power_limit_w = Some(600.0);
        s0_hi.energy_mj = Some(1_000_000);
        let mut s1_hi = s1.clone();
        s1_hi.power_w = Some(550.0);
        s1_hi.power_limit_w = Some(600.0);
        s1_hi.energy_mj = Some(1_825_000); // 825 J over 1.5 s = 550 W
        let hi_win = compute_energy_window_with_bounds(
            &[s0_hi, s1_hi],
            1.5,
            Some(1_000_000),
            "nvml",
            Some(600.0),
        )
        .unwrap();
        assert!(hi_win.hw_energy_valid);
        assert!((hi_win.hw_energy_j.unwrap() - 825.0).abs() < 1e-6);

        // AMD sysfs provider keeps honest AMD source label.
        let amd_win =
            compute_energy_window_with_source(&[s0.clone(), s1.clone()], 0.5, None, "amdgpu_sysfs")
                .unwrap();
        assert_eq!(amd_win.energy_source, "amd_sysfs_trapezoid");

        // Silent zero-power windows must return Err instead of 0 J.
        let mut no_pwr0 = s0;
        no_pwr0.power_w = None;
        no_pwr0.energy_mj = None;
        let mut no_pwr1 = s1;
        no_pwr1.power_w = None;
        no_pwr1.energy_mj = None;
        let err = compute_energy_window_with_source(&[no_pwr0, no_pwr1], 1.0, None, "amdgpu_sysfs");
        assert!(err.is_err());
    }

    #[cfg(feature = "nvml")]
    #[test]
    fn nvml_live_device_metadata_pci_match_and_bounds_check() {
        let count = match NvmlMonitor::device_count() {
            Ok(c) if c >= 1 => c,
            Ok(_) | Err(_) if !cfg!(feature = "live-gpu-tests") => return,
            Ok(_) => panic!("live-gpu-tests enabled, expected at least one NVIDIA GPU"),
            Err(e) => panic!("live-gpu-tests enabled, NVML device_count failed: {e}"),
        };
        assert!(count >= 1, "expected at least one NVIDIA GPU");

        let mon = NvmlMonitor::new(0).expect("open NVML device 0");
        let name = mon.device_name().expect("device_name available");
        assert!(!name.is_empty());
        let pci = mon.pci_bus_id().expect("pci_bus_id available");
        assert!(pci.contains(':'), "unexpected pci_bus_id: {pci}");
        let mem = mon.memory_total_bytes().expect("memory_total_bytes available");
        assert!(mem > 1024 * 1024 * 1024, "expected > 1 GiB VRAM, got {mem}");

        // PCI bus ID matching works across 4-digit and 8-digit domain formats, and rejects bogus PCI.
        let matched = NvmlMonitor::open_matching_pci(&pci, 0).expect("open_matching_pci exact");
        assert_eq!(matched.device_index(), 0);
        assert!(NvmlMonitor::open_matching_pci("0000:ff:1f.7", 0).is_err());

        let snap = mon.snapshot().expect("live NVML snapshot");
        assert!(snap.power_w.is_some());
        assert!(snap.temp_c.is_some());
        assert!(snap.power_limit_w.is_some());
        assert!(snap.soh_score().is_some());

        let sys_info = mon.system_info();
        assert!(
            sys_info.driver_version.as_deref().is_some_and(|s| !s.is_empty()),
            "expected live NVML driver_version, got {sys_info:?}"
        );
        assert!(
            sys_info.nvml_version.as_deref().is_some_and(|s| !s.is_empty()),
            "expected live NVML nvml_version, got {sys_info:?}"
        );
        let procs = mon.running_processes().expect("live running_processes");
        for proc_info in &procs {
            assert!(proc_info.pid > 0);
            assert_ne!(proc_info.used_gpu_memory_bytes, Some(u64::MAX));
        }

        // Invalid power limits must be rejected cleanly before FFI call.
        assert!(mon.set_power_limit_w(f64::NAN).is_err());
        assert!(mon.set_power_limit_w(-10.0).is_err());
        if let Some((min_w, max_w)) = mon.power_limit_bounds_w().expect("power_limit_bounds_w") {
            assert!(min_w > 0.0 && max_w >= min_w);
            assert!(mon.set_power_limit_w(max_w + 500.0).is_err());
            if let Some(cur_mgmt_w) = mon.power_management_limit_w() {
                if cur_mgmt_w >= min_w && cur_mgmt_w <= max_w {
                    let _ = mon
                        .set_power_limit_w(cur_mgmt_w)
                        .expect("safe no-op power cap call");
                }
            }
        }
    }
}
