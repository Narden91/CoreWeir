//! Internal shared utilities across `coreweir` and `coreweir-cluster`.
//!
//! Not part of the public semver API (`#[doc(hidden)]`).

pub mod http_util;
#[cfg(any(feature = "driver", feature = "nvml"))]
pub mod lib_loader;
pub mod pci;
pub mod stats;
