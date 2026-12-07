//! Error types and `Result` alias for CoreWeir control-plane, CUDA, and NVML operations.

use std::fmt;

/// Unified error type returned by CoreWeir control-plane, CUDA FFI, NVML, and I/O operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CoreWeirError {
    /// Invalid fabric graph topology, demand, or LP routing failure.
    Routing(String),
    /// Invalid telemetry features, degenerate training split, or SoH model failure.
    Model(String),
    /// Invalid GPU job size `k`, probability domain, or placement error.
    Placement(String),
    /// Digital safety twin rejected all candidate execution plans.
    SafetyTwin(String),
    /// Native CUDA driver, runtime, or cuBLAS error returned across the C ABI.
    ///
    /// Status code domains (non-overlapping, matching `include/coreweir.h`):
    /// - `< 0`: CoreWeir validation/contract errors (`-1` invalid arg, `-2` unaligned pointer,
    ///   `-3` invalid SM split, `-4` buffer too small, `-5` unsupported feature)
    /// - `10000+`: CUDA Driver API error (`10000 + CUresult`)
    /// - `20000+`: CUDA Runtime API error (`20000 + cudaError_t`)
    /// - `30000+`: cuBLAS API error (`30000 + cublasStatus_t`)
    Cuda {
        /// Non-overlapping status code (`< 0` CoreWeir, `10000+` Driver, `20000+` Runtime, `30000+` cuBLAS).
        code: i32,
        /// Human-readable error explanation.
        message: String,
    },
    /// NVML library loading or telemetry query failure.
    Nvml(String),
    /// No live GPU or OS telemetry provider is available.
    TelemetryUnavailable(String),
    /// Portable GPU backend or telemetry provider failure.
    Backend(String),
    /// Hierarchical L0-L3 coordinator or policy error.
    Hierarchy(String),
    /// Filesystem or serialization I/O failure.
    Io(String),
}

impl fmt::Display for CoreWeirError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Routing(msg) => write!(f, "Routing error: {msg}"),
            Self::Model(msg) => write!(f, "SoH model error: {msg}"),
            Self::Placement(msg) => write!(f, "Placement error: {msg}"),
            Self::SafetyTwin(msg) => write!(f, "Safety twin error: {msg}"),
            Self::Cuda { code, message } => write!(f, "CUDA error ({code}): {message}"),
            Self::Nvml(msg) => write!(f, "NVML error: {msg}"),
            Self::TelemetryUnavailable(msg) => write!(f, "Telemetry unavailable: {msg}"),
            Self::Backend(msg) => write!(f, "Backend error: {msg}"),
            Self::Hierarchy(msg) => write!(f, "Hierarchy error: {msg}"),
            Self::Io(msg) => write!(f, "I/O error: {msg}"),
        }
    }
}

impl std::error::Error for CoreWeirError {}

impl From<std::io::Error> for CoreWeirError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err.to_string())
    }
}

impl From<serde_json::Error> for CoreWeirError {
    fn from(err: serde_json::Error) -> Self {
        Self::Io(err.to_string())
    }
}

/// Convenience `Result` type using [`CoreWeirError`].
pub type Result<T> = std::result::Result<T, CoreWeirError>;
