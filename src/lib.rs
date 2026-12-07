//! CoreWeir hardware SM-slicing runtime and adaptive roofline controller (`L0`).
//!
//! CoreWeir maximizes **SLA-compliant useful computation per Joule** ($\eta_{\mathrm{CW}}$)
//! on NVIDIA GPUs via hardware SM Green Context partitioning, adaptive roofline control,
//! and live NVML / AMDGPU sysfs telemetry:
//!
//! - **L0 Hardware Runtime & Control:** [`backend`], [`controller`], [`cuda_driver`],
//!   [`nvml`], [`roofline`], [`silicon`], [`telemetry`], [`xray`], [`monitor`], [`error`]
//! - **RTX 5080 Silicon Benchmark (`--features cuda,nvml`):** [`bench`]
//!
//! Simulated cluster/fabric routing, `SoH` modeling, Safety-Twin verification, and 4-tier
//! fleet simulations live in the companion `coreweir-cluster` crate (`crates/coreweir-cluster`).

pub mod backend;
#[cfg(all(feature = "cuda", feature = "nvml"))]
pub mod bench;
pub mod controller;
#[cfg(feature = "driver")]
pub mod cuda_driver;
pub mod error;
pub mod monitor;
pub mod nvml;
pub mod roofline;
pub mod silicon;
pub mod telemetry;
pub mod xray;
