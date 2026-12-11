//! Unsupported-environment and live capability diagnostics without fabricated telemetry.

use serde::{Deserialize, Serialize};

use coreweir::error::CoreWeirError;
use coreweir::os_telemetry::read_current_proc_rss_bytes;

/// Actionable capability and error diagnostics for the host system.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SystemDiagnostics {
    /// Host operating system (`std::env::consts::OS` or injected test OS).
    pub os: String,
    /// Host CPU architecture (`std::env::consts::ARCH` or injected test arch).
    pub arch: String,
    /// Compile-time features enabled on `coreweir-desktop`.
    pub compiled_features: Vec<String>,
    /// Whether live NVML telemetry opened successfully.
    pub nvml_available: bool,
    /// Whether live CUDA Driver/Runtime opened successfully.
    pub cuda_driver_available: bool,
    /// Whether hardware CUDA Green Context SM slicing is supported.
    pub green_ctx_supported: bool,
    /// Whether host OS RSS/CPU telemetry is available.
    pub os_telemetry_available: bool,
    /// NVIDIA display driver version reported by NVML (`None` if unavailable).
    pub driver_version: Option<String>,
    /// NVML library version (`None` if unavailable).
    pub nvml_version: Option<String>,
    /// CUDA device compute mode (`None` if unavailable).
    pub compute_mode: Option<String>,
    /// Candidate library/sysfs paths probed for the host OS.
    pub probed_paths: Vec<String>,
    /// Verbatim diagnostic messages (missing drivers, compile flags, or OS limits).
    pub diagnostics: Vec<String>,
    /// Concrete remediation steps for the operator.
    pub remediation_steps: Vec<String>,
    /// Non-empty summary line suitable for CLI or unsupported-view header.
    pub summary: String,
}

impl SystemDiagnostics {
    /// Probes NVML, CUDA Driver, and OS telemetry on the current host for GPU `0` without panicking
    /// and without fabricating placeholder GPU metrics.
    #[must_use]
    pub fn probe_current_system() -> Self {
        Self::probe_device(0)
    }

    /// Probes NVML, CUDA Driver (via pure device-handle metadata queries without opening a
    /// primary CUDA context), and OS telemetry for `device_index` without panicking.
    #[must_use]
    pub fn probe_device(device_index: u32) -> Self {
        let _ = device_index;
        let os = std::env::consts::OS;
        let arch = std::env::consts::ARCH;
        let compiled_features = active_compiled_features();
        let probed_paths = platform_probed_paths(os);

        #[allow(unused_mut)]
        let mut nvml_available = false;
        #[allow(unused_mut)]
        let mut cuda_driver_available = false;
        #[allow(unused_mut)]
        let mut green_ctx_supported = false;
        #[allow(unused_mut)]
        let mut driver_version = None;
        #[allow(unused_mut)]
        let mut nvml_version = None;
        #[allow(unused_mut)]
        let mut compute_mode = None;
        let mut diagnostics = Vec::new();
        let mut remediation_steps = Vec::new();

        #[cfg(feature = "nvml")]
        {
            match coreweir::nvml::NvmlMonitor::device_count() {
                Ok(0) => {
                    diagnostics.push("NVML initialized but reported 0 NVIDIA GPUs.".to_string());
                }
                Ok(count) if device_index >= count => {
                    diagnostics.push(format!(
                        "Requested GPU index {device_index} out of range ({count} visible)"
                    ));
                }
                Ok(_) => match coreweir::nvml::NvmlMonitor::new(device_index) {
                    Ok(mon) => {
                        nvml_available = true;
                        let info = mon.system_info();
                        driver_version = info.driver_version;
                        nvml_version = info.nvml_version;
                        compute_mode = info.compute_mode;
                    }
                    Err(err) => {
                        diagnostics.push(format!("NVML handle open failed: {err}"));
                    }
                },
                Err(err) => {
                    diagnostics.push(format!("NVML probe failed: {err}"));
                }
            }
        }
        #[cfg(not(feature = "nvml"))]
        {
            diagnostics.push(
                "NVML telemetry is disabled at compile time (compiled without `nvml` feature)."
                    .to_string(),
            );
            remediation_steps.push(
                "Rebuild with default features or `--features nvml` to enable live NVIDIA NVML telemetry."
                    .to_string(),
            );
        }

        #[cfg(feature = "driver")]
        {
            match coreweir::cuda_driver::CudaDriver::load() {
                Ok(drv) => match drv.device_count() {
                    Ok(0) => {
                        diagnostics
                            .push("CUDA Driver loaded, but reported 0 CUDA devices.".to_string());
                    }
                    Ok(count) if i64::from(device_index) >= i64::from(count) => {
                        let msg = format!(
                            "Requested GPU index {device_index} out of range ({count} visible)"
                        );
                        if !diagnostics.contains(&msg) {
                            diagnostics.push(msg);
                        }
                    }
                    Ok(_) => match drv.probe_device_info(device_index as i32) {
                        Ok((_, meta)) => {
                            cuda_driver_available = true;
                            green_ctx_supported = meta.supports_green_ctx;
                            if !green_ctx_supported {
                                diagnostics.push(
                                    "CUDA Driver loaded, but hardware Green Contexts (`CUgreenCtx`) are unsupported on this GPU/driver; falling back to CUDA Stream Priorities."
                                        .to_string(),
                                );
                                remediation_steps.push(
                                    "Upgrade to NVIDIA Driver >= R555 / CUDA 12.4+ on Turing/Ampere/Ada/Blackwell for hardware SM Green Context slicing."
                                        .to_string(),
                                );
                            }
                        }
                        Err(err) => {
                            diagnostics.push(format!("CUDA Driver device probe failed: {err}"));
                        }
                    },
                    Err(err) => {
                        diagnostics.push(format!("CUDA Driver device_count failed: {err}"));
                    }
                },
                Err(err) => {
                    diagnostics.push(format!("CUDA Driver probe failed: {err}"));
                }
            }
        }

        #[cfg(not(any(feature = "cuda", feature = "driver")))]
        {
            diagnostics.push(
                "CUDA Driver backend is disabled at compile time (compiled without `driver` or `cuda` feature)."
                    .to_string(),
            );
            remediation_steps.push(
                "Rebuild with default features (`driver,nvml`) to enable zero-nvcc CUDA SM partitioning."
                    .to_string(),
            );
        }

        let os_telemetry_available = match read_current_proc_rss_bytes() {
            Ok(_) => true,
            Err(err) => {
                diagnostics.push(format!("Host OS process telemetry unavailable: {err}"));
                false
            }
        };

        if !nvml_available || !cuda_driver_available {
            append_platform_remediation(
                os,
                nvml_available,
                cuda_driver_available,
                &mut remediation_steps,
            );
        }

        let summary = build_summary(os, arch, nvml_available, cuda_driver_available, green_ctx_supported);

        Self {
            os: os.to_string(),
            arch: arch.to_string(),
            compiled_features,
            nvml_available,
            cuda_driver_available,
            green_ctx_supported,
            os_telemetry_available,
            driver_version,
            nvml_version,
            compute_mode,
            probed_paths,
            diagnostics,
            remediation_steps,
            summary,
        }
    }

    /// Deterministic constructor for testing unsupported-host diagnostics across OS/driver errors.
    #[must_use]
    pub fn from_probe_errors(
        os: &str,
        arch: &str,
        nvml_err: Option<&CoreWeirError>,
        cuda_err: Option<&CoreWeirError>,
    ) -> Self {
        let probed_paths = platform_probed_paths(os);
        let mut diagnostics = Vec::new();
        let mut remediation_steps = Vec::new();

        let nvml_available = nvml_err.is_none();
        let cuda_driver_available = cuda_err.is_none();

        if let Some(err) = nvml_err {
            diagnostics.push(format!("NVML unavailable: {err}"));
        }
        if let Some(err) = cuda_err {
            diagnostics.push(format!("CUDA Driver unavailable: {err}"));
        }
        if diagnostics.is_empty() {
            diagnostics.push(format!(
                "No probe errors recorded on {os}/{arch}; awaiting live device handle."
            ));
        }

        append_platform_remediation(os, nvml_available, cuda_driver_available, &mut remediation_steps);
        if remediation_steps.is_empty() {
            remediation_steps.push(
                "Verify NVIDIA GPU visibility with `nvidia-smi` and rerun `coreweir doctor`."
                    .to_string(),
            );
        }

        let summary = build_summary(os, arch, nvml_available, cuda_driver_available, false);

        Self {
            os: os.to_string(),
            arch: arch.to_string(),
            compiled_features: active_compiled_features(),
            nvml_available,
            cuda_driver_available,
            green_ctx_supported: false,
            os_telemetry_available: matches!(os, "windows" | "linux"),
            driver_version: None,
            nvml_version: None,
            compute_mode: None,
            probed_paths,
            diagnostics,
            remediation_steps,
            summary,
        }
    }
}

fn active_compiled_features() -> Vec<String> {
    let mut feats = Vec::with_capacity(6);
    if cfg!(feature = "cli") {
        feats.push("cli".to_string());
    }
    if cfg!(feature = "gui") {
        feats.push("gui".to_string());
    }
    if cfg!(feature = "driver") {
        feats.push("driver".to_string());
    }
    if cfg!(feature = "nvml") {
        feats.push("nvml".to_string());
    }
    if cfg!(feature = "cuda") {
        feats.push("cuda".to_string());
    }
    if cfg!(feature = "live-gpu-tests") {
        feats.push("live-gpu-tests".to_string());
    }
    feats
}

fn platform_probed_paths(os: &str) -> Vec<String> {
    match os {
        "windows" => vec![
            r"C:\Windows\System32\nvml.dll".to_string(),
            r"C:\Program Files\NVIDIA Corporation\NVSMI\nvml.dll".to_string(),
            r"C:\Windows\System32\nvcuda.dll".to_string(),
        ],
        "linux" => vec![
            "libnvidia-ml.so.1".to_string(),
            "/usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1".to_string(),
            "/usr/lib64/libnvidia-ml.so.1".to_string(),
            "libcuda.so.1".to_string(),
            "/usr/lib/x86_64-linux-gnu/libcuda.so.1".to_string(),
            "/sys/class/drm/card*/device".to_string(),
        ],
        "macos" => vec![
            "macOS host (no NVIDIA NVML/CUDA Driver support on Apple Silicon/modern macOS)"
                .to_string(),
        ],
        other => vec![format!("Host OS `{other}`: standard dynamic NVML/CUDA paths")],
    }
}

fn append_platform_remediation(
    os: &str,
    nvml_available: bool,
    cuda_driver_available: bool,
    steps: &mut Vec<String>,
) {
    if os == "macos" {
        steps.push(
            "macOS hosts do not support NVIDIA CUDA or NVML; run on Windows or Linux with an NVIDIA GPU for live SM partitioning."
                .to_string(),
        );
        return;
    }
    if !nvml_available {
        if os == "windows" {
            steps.push(
                "Install or repair the NVIDIA GeForce/Data Center display driver so `C:\\Windows\\System32\\nvml.dll` is present."
                    .to_string(),
            );
        } else {
            steps.push(
                "Install NVIDIA driver libraries (`libnvidia-ml.so.1`) and verify `nvidia-smi` succeeds."
                    .to_string(),
            );
        }
    }
    if !cuda_driver_available {
        if os == "windows" {
            steps.push(
                "Ensure `nvcuda.dll` is installed by the NVIDIA driver and the GPU is not disabled in Device Manager."
                    .to_string(),
            );
        } else {
            steps.push(
                "Verify `libcuda.so.1` is on the dynamic linker path and `/dev/nvidia*` permissions allow access."
                    .to_string(),
            );
        }
    }
}

fn build_summary(
    os: &str,
    arch: &str,
    nvml_available: bool,
    cuda_driver_available: bool,
    green_ctx_supported: bool,
) -> String {
    if nvml_available && cuda_driver_available && green_ctx_supported {
        format!("Ready on {os}/{arch}: NVML + CUDA Driver + Green Context SM slicing active")
    } else if nvml_available && cuda_driver_available {
        format!(
            "Partial support on {os}/{arch}: NVML + CUDA Driver active; StreamPriority fallback (no Green Context)"
        )
    } else if nvml_available {
        format!("Telemetry-only on {os}/{arch}: NVML active; CUDA Driver unavailable")
    } else {
        format!("Unsupported GPU environment on {os}/{arch}: live NVIDIA NVML/CUDA unavailable")
    }
}
