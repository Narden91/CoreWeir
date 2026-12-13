//! CoreWeir hardware SM-slicing runtime and adaptive roofline controller (`L0`).
//!
//! CoreWeir maximizes **SLA-compliant useful computation per Joule** ($\eta_{\mathrm{CW}}$)
//! on NVIDIA GPUs via hardware SM Green Context partitioning, adaptive roofline control,
//! and live NVML / AMDGPU sysfs telemetry:
//!
//! - **L0 Hardware Runtime & Control:** [`backend`], [`controller`], [`cuda_driver`],
//!   [`nvml`], [`os_telemetry`], [`roofline`], [`silicon`], [`telemetry`], [`xray`], [`monitor`], [`error`]
//! - **RTX 5080 Silicon Benchmark (`--features driver,nvml` or `cuda,nvml`):** `bench`
//!
//! Cluster/fabric routing, `SoH` modeling, Safety-Twin verification, and 4-tier
//! live/solver orchestration live in the companion `coreweir-cluster` crate (`crates/coreweir-cluster`).
//!
//! # Quick Start
//!
//! Run a single step of the pure-Rust adaptive roofline controller over hardware partition
//! profile descriptors:
//!
//! ```
//! use coreweir::backend::{PartitionCapability, PartitionProfile};
//! use coreweir::nvml::GpuSnapshot;
//! use coreweir::roofline::{RooflineConfig, RooflineEtaController, RooflineObservation};
//!
//! let profiles = vec![
//!     PartitionProfile {
//!         index: 0,
//!         label: "unpartitioned".to_string(),
//!         compute_units_per_class: vec![60, 60],
//!         urgent_units: 60,
//!         background_units: 60,
//!         is_partitioned: false,
//!         capability: PartitionCapability::HardwareGreenContext,
//!         urgent_stream: 0,
//!         background_stream: 0,
//!     },
//!     PartitionProfile {
//!         index: 1,
//!         label: "green_16u_44b".to_string(),
//!         compute_units_per_class: vec![16, 44],
//!         urgent_units: 16,
//!         background_units: 44,
//!         is_partitioned: true,
//!         capability: PartitionCapability::HardwareGreenContext,
//!         urgent_stream: 0,
//!         background_stream: 0,
//!     },
//! ];
//! let mut controller = RooflineEtaController::new(1.5, RooflineConfig::default())?;
//! let snap = GpuSnapshot {
//!     power_w: Some(68.0),
//!     power_limit_w: Some(80.0),
//!     temp_c: Some(58),
//!     temp_slowdown_c: Some(87),
//!     sm_clock_mhz: Some(2100),
//!     gpu_util_pct: Some(92),
//!     mem_util_pct: Some(20),
//!     ..GpuSnapshot::default()
//! };
//! let lats = [2.1, 2.2, 2.4];
//! let obs = RooflineObservation {
//!     latencies_ms: &lats,
//!     urgent_ops_completed: 3,
//!     bg_progress: 10.0,
//!     energy_j: 17.0,
//!     duration_s: 0.25,
//!     snapshot: &snap,
//! };
//! let (_idx, decision) = controller.observe_profiles(&profiles, &obs)?;
//! assert!(!decision.next_label.is_empty());
//! # Ok::<(), coreweir::error::CoreWeirError>(())
//! ```

#[doc(hidden)]
pub mod _internal;
pub mod backend;
#[cfg(all(any(feature = "cuda", feature = "driver"), feature = "nvml"))]
pub mod bench;
pub mod controller;
#[cfg(feature = "driver")]
pub mod cuda_driver;
pub mod error;
pub mod monitor;
pub mod nvml;
pub mod os_telemetry;
pub mod roofline;
pub mod silicon;
pub mod telemetry;
pub mod types;
pub mod xray;
