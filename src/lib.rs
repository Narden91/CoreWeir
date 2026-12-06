//! CoreWeir universal cross-layer GPU and hierarchical AI infrastructure optimizer.
//!
//! CoreWeir maximizes **SLA-compliant useful computation per Joule** ($\eta_{\mathrm{CW}}$)
//! across four tightly coupled control tiers:
//!
//! - **L0 (Silicon & Kernel):** [`backend`], [`telemetry`], [`roofline`], [`silicon`], [`nvml`], [`controller`]
//! - **L1 (Multi-GPU Node):** [`hierarchy::NodeSupervisor`]
//! - **L2 (Cluster, SoH & Fabric):** [`routing`], [`soh`], [`placement`], [`twin`], [`hierarchy::ClusterCoordinator`]
//! - **L3 (Site & Fleet Policy):** [`impact`], [`hierarchy::SitePolicy`]
//!
//! By default (`cargo build`), CoreWeir builds cleanly with zero CUDA toolkit dependencies on
//! Linux, Windows, and macOS. Enable `--features nvml` for live NVIDIA telemetry, `--features cuda`
//! for multi-arch native CUDA Green Contexts + Stream Priority execution, or `--features full`
//! for the complete runtime and benchmark stack.

pub mod backend;
#[cfg(all(feature = "cuda", feature = "nvml"))]
pub mod bench;
pub mod controller;
pub mod error;
pub mod hierarchy;
pub mod impact;
pub mod monitor;
pub mod nvml;
pub mod placement;
pub mod roofline;
pub mod routing;
pub mod silicon;
pub mod soh;
pub mod telemetry;
pub mod twin;
