//! Cross-layer fabric routing, GPU State-of-Health (`SoH`) modeling,
//! joint waste placement, deterministic Safety-Twin verification, and live 4-tier
//! (`L3 -> L2 -> L1 -> L0`) hierarchical cluster control for CoreWeir.
//!
//! This crate pairs pure mathematical optimization solvers (`microlp` LP routing,
//! $O(N^2)$ `place_min_waste`, Newton-IRLS `LogisticRegression`, and `SafetyTwin`
//! verification) with real hardware/OS measurements from `coreweir` (`NvmlTelemetryProvider`,
//! `OsTelemetryProvider`, `probe_loopback_fabric`, `SiliconController`, and
//! `GreenContextNwaySplit`).
//!
//! # Quick Start
//!
//! Run the live 4-tier closed-loop benchmark (`L3 -> L2 -> L1 -> L0`) on physical GPU(s)
//! and verify zero unverified plans execute:
//!
//! ```no_run
//! use coreweir_cluster::hierarchy::{run_live_hierarchy_benchmark, LiveHierarchyConfig};
//!
//! let cfg = LiveHierarchyConfig {
//!     workers: 2,
//!     rounds: 2,
//!     window_s: 0.8,
//!     ..LiveHierarchyConfig::default()
//! };
//! let report = run_live_hierarchy_benchmark(&cfg)?;
//! assert_eq!(report.coreweir.unsafe_plans_executed, 0);
//! # Ok::<(), coreweir::error::CoreWeirError>(())
//! ```

pub mod federation;
pub mod hierarchy;
pub mod impact;
pub mod monitor_service;
pub mod placement;
pub mod routing;
pub mod soh;
pub mod twin;
