//! Cross-platform, low-RSS desktop GPU & SM optimizer runtime for CoreWeir.
//!
//! Enforces `#![forbid(unsafe_code)]`: all OS, NVML, and CUDA FFI stays isolated
//! inside the root `coreweir` crate.

#![forbid(unsafe_code)]

pub mod control_bridge;
pub mod diagnostics;
pub mod engine;
pub mod font;
pub mod misuse;
pub mod renderer;
pub mod ring;
pub mod theme;
pub mod ui_kit;

#[cfg(feature = "gui")]
pub mod app;
