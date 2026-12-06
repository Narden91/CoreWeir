//! CoreWeir pure-Rust control plane and RTX 5080 (`sm_120`) silicon runtime.
//!
//! - [`error`]: Unified [`error::CoreWeirError`] and [`error::Result`] types.
//! - [`routing`]: Two-pass lexicographic minimum-congestion multi-path LP (`microlp`),
//!   shortest-latency OSPF, and static-weight WCMP fabric routing.
//! - [`soh`]: GPU State-of-Health (`SoH`) fault simulator, standard scaler, L2-regularized
//!   logistic regression (`Newton-IRLS`), group-disjoint splits, and calibration metrics.
//! - [`placement`]: First-fit, exact minimum crash risk, and exact $O(N^2)$ joint
//!   crash + straggler waste-minimizing placement.
//! - [`twin`]: Deterministic digital safety twin verifying route + placement plans.
//! - [`impact`]: Yearly site energy, water, and cost savings plus Nokia EDA dry-run payload.
//! - [`nvml`]: Thread-safe `libloading` `nvml.dll` monitor and `Condvar` dual energy sampler.
//! - [`silicon`]: RAII wrappers over `cuda/coreweir_cuda.cu` (`CUgreenCtx`, kernels, cuBLAS).
//! - [`controller`]: Pre-allocated [`controller::GreenContextPool`] and closed-loop
//!   [`controller::AdaptiveSiliconController`].
//! - [`bench`]: Steady-state ABBA-interleaved RTX 5080 benchmark engine.

pub mod bench;
pub mod controller;
pub mod error;
pub mod impact;
pub mod nvml;
pub mod placement;
pub mod routing;
pub mod silicon;
pub mod soh;
pub mod twin;
