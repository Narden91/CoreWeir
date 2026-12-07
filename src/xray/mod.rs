//! Non-destructive ~20-second Silicon X-Ray audit (`coreweir xray`).
//!
//! Pure-Rust report schemas ([`XrayReport`], [`XrayDeviceSummary`], [`XraySmidProbe`],
//! [`XrayRegimeResult`], [`XrayConditionMetrics`]) and standalone dark-palette SVG card
//! renderer ([`render_xray_svg`]) are always compiled with zero CUDA/NVML dependencies.
//! The live zero-`nvcc` audit runner ([`run_xray`]) is enabled under
//! `#[cfg(all(feature = "driver", feature = "nvml"))]`.

#[cfg(all(feature = "driver", feature = "nvml"))]
mod live;
mod render;

use serde::{Deserialize, Serialize};

#[cfg(all(feature = "driver", feature = "nvml"))]
pub use live::run_xray;
pub use render::{format_xray_report, render_xray_svg};

/// Configuration for `run_xray`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct XrayConfig {
    /// Target CUDA device ordinal (default `0`).
    pub device_index: i32,
    /// Number of ABBA-interleaved rounds per regime (default `2`).
    pub rounds: usize,
    /// Measurement window duration in seconds per trial (default `1.0`).
    pub window_s: f64,
    /// Pre-audit GPU clock warmup duration in seconds (default `1.5`).
    pub warmup_s: f64,
    /// Deterministic PRNG seed for device buffer fills (default `20_261_204`).
    pub seed: u64,
}

impl Default for XrayConfig {
    fn default() -> Self {
        Self {
            device_index: 0,
            rounds: 2,
            window_s: 1.0,
            warmup_s: 1.5,
            seed: 20_261_204,
        }
    }
}

/// Anonymized device capability summary (never includes hostname, username, UUID, serial, or PCI bus ID).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct XrayDeviceSummary {
    /// GPU product name.
    pub device_name: String,
    /// Compute capability string (e.g. `"12.0"`).
    pub compute_capability: String,
    /// Total streaming multiprocessors.
    pub total_sms: i32,
    /// Minimum SM partition size enforced by the driver (`0` if unsupported).
    pub min_partition_size: i32,
    /// Co-scheduled SM alignment granularity (`0` if unsupported).
    pub coscheduled_alignment: i32,
    /// Shared L2 cache capacity in MiB.
    pub l2_cache_mb: f64,
    /// Total device memory in MiB.
    pub total_memory_mb: f64,
    /// `true` iff hardware Green Context partitioning is supported.
    pub supports_green_ctx: bool,
    /// `true` iff `CU_WORKQUEUE_SCOPE_GREEN_CTX_BALANCED` is supported.
    pub supports_balanced_wq: bool,
}

/// Live `%smid` disjointness verification result for a 2-way or 3-way Green Context split.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct XraySmidProbe {
    /// Human-readable probe label (e.g. `"2way_16_44"`, `"3way_8_8_44"`).
    pub label: String,
    /// Requested minimum SM counts per partition.
    pub requested_sms: Vec<i32>,
    /// Actual hardware SM counts assigned by CUDA.
    pub actual_sms: Vec<i32>,
    /// Distinct `%smid` counts observed per partition under concurrent launch.
    pub observed_smid_counts: Vec<usize>,
    /// Observed sorted `%smid` list per partition.
    pub smids_per_partition: Vec<Vec<i32>>,
    /// `true` iff all partition `%smid` sets are pairwise disjoint with zero `-1` migration.
    pub pairwise_disjoint: bool,
    /// `true` iff `observed_smid_counts[i] == actual_sms[i]` for every partition.
    pub exact_sm_coverage: bool,
    /// Wall-clock milliseconds spent creating, probing, and closing the split.
    pub probe_ms: f64,
}

/// Aggregated metrics for one condition (`unpartitioned` or `green_Xu_Yb`) in `xray`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct XrayConditionMetrics {
    /// Condition label (`"unpartitioned"`, `"green_16u_44b"`, `"green_24u_36b"`, ...).
    pub label: String,
    /// Urgent SMs assigned.
    pub urgent_sms: i32,
    /// Background SMs assigned.
    pub bg_sms: i32,
    /// Uncensored urgent total response p50 latency in ms.
    pub p50_ms: f64,
    /// Uncensored urgent total response p99 latency in ms.
    pub p99_ms: f64,
    /// Fraction of offered urgent arrivals meeting clock-normalized / wall-clock SLA in `[0, 1]`.
    pub sla_compliance_rate: f64,
    /// Fraction of offered urgent arrivals completed within the window in `[0, 1]`.
    pub completion_rate: f64,
    /// Median background throughput across ABBA rounds.
    pub bg_throughput: f64,
    /// Unit for `bg_throughput` (`"TFLOP/s"` or `"GB/s"`).
    pub bg_throughput_unit: String,
    /// Background throughput retention relative to `"unpartitioned"` (%).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bg_throughput_retention_pct: Option<f64>,
    /// Median board power draw (W).
    pub mean_power_w: f64,
    /// Median SM clock frequency (MHz).
    pub mean_sm_clock_mhz: f64,
    /// Pooled SLA-compliant urgent completions per Joule.
    pub eta_cw: f64,
}

/// Single-regime ABBA summary comparing `unpartitioned` against a Green Context slice.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct XrayRegimeResult {
    /// Regime identifier (`"compute_bound_fma"`, `"fp16_gemm"`, or `"memory_bound_triad"`).
    pub regime: String,
    /// Isolated loaded-clock solo median latency (ms).
    pub solo_p50_ms: f64,
    /// Derived latency SLA (ms).
    pub sla_ms: f64,
    /// Unpartitioned baseline metrics.
    pub unpartitioned: XrayConditionMetrics,
    /// Green Context sliced metrics.
    pub sliced: XrayConditionMetrics,
    /// Urgent `p99` latency speedup (`unpartitioned.p99_ms / sliced.p99_ms`).
    pub p99_speedup: f64,
}

/// Complete anonymized X-Ray audit report (`schema_version = "1"`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct XrayReport {
    /// Report schema version (`"1"`).
    pub schema_version: String,
    /// CoreWeir crate version.
    pub coreweir_version: String,
    /// CUDA driver version string (e.g. `"13.1"`).
    pub driver_version: String,
    /// `true` iff a dynamic cuBLAS shared library was discovered and loaded.
    pub cublas_loaded: bool,
    /// Sanitized cuBLAS source description (never contains username/home path).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cublas_source: Option<String>,
    /// Anonymized GPU capability summary.
    pub device: XrayDeviceSummary,
    /// Live 2-way and 3-way `%smid` disjointness probes.
    pub smid_probes: Vec<XraySmidProbe>,
    /// Compute-bound FMA ABBA summary (`None` if Green Contexts unsupported).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fma: Option<XrayRegimeResult>,
    /// Optional FP16 Tensor Core GEMM ABBA summary (`None` if cuBLAS unavailable or unsupported).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gemm: Option<XrayRegimeResult>,
    /// `"ok"`, `"skipped"`, or `"unsupported"` (or `"skipped: <reason>"` on runtime failure).
    pub gemm_status: String,
    /// Optional human-readable note explaining why `gemm` was skipped.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gemm_note: Option<String>,
    /// Shared-DRAM Triad negative-control ABBA summary (`None` if Green Contexts unsupported).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub triad: Option<XrayRegimeResult>,
    /// Optional capability or probe notice (e.g. pre-12.4 driver or low-SM GPU).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub diagnostic_note: Option<String>,
    /// Total wall-clock audit duration in seconds.
    pub audit_duration_s: f64,
}

/// Redacts any user home directory or OS username from a discovered library path before JSON export.
pub fn sanitize_cublas_source(raw: &str) -> String {
    let trimmed = raw.trim();
    if !trimmed.contains('/') && !trimmed.contains('\\') {
        return format!("system:{trimmed}");
    }
    let lower = trimmed.to_ascii_lowercase();
    if let Some(pos) = lower.find("torch\\lib\\").or_else(|| lower.find("torch/lib/")) {
        return format!("pytorch:{}", trimmed[pos..].replace('\\', "/"));
    }
    if let Some(pos) = lower
        .find("nvidia\\cublas\\")
        .or_else(|| lower.find("nvidia/cublas/"))
    {
        return format!("python-nvidia:{}", trimmed[pos..].replace('\\', "/"));
    }
    if let Some(pos) = lower.find("\\cuda\\").or_else(|| lower.find("/cuda/")) {
        return format!("cuda-toolkit:{}", trimmed[pos + 1..].replace('\\', "/"));
    }
    let file_name = trimmed
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or("cublas");
    format!("library:{file_name}")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_report(supports_green_ctx: bool) -> XrayReport {
        XrayReport {
            schema_version: "1".to_string(),
            coreweir_version: "0.4.0".to_string(),
            driver_version: "13.1".to_string(),
            cublas_loaded: supports_green_ctx,
            cublas_source: supports_green_ctx
                .then(|| "pytorch:torch/lib/cublas64_12.dll".to_string()),
            device: XrayDeviceSummary {
                device_name: "NVIDIA GeForce RTX 5080 Laptop GPU".to_string(),
                compute_capability: "12.0".to_string(),
                total_sms: 60,
                min_partition_size: if supports_green_ctx { 8 } else { 0 },
                coscheduled_alignment: if supports_green_ctx { 8 } else { 0 },
                l2_cache_mb: 48.0,
                total_memory_mb: 16302.56,
                supports_green_ctx,
                supports_balanced_wq: supports_green_ctx,
            },
            smid_probes: if supports_green_ctx {
                vec![XraySmidProbe {
                    label: "3way_8_8_44".to_string(),
                    requested_sms: vec![8, 8, 44],
                    actual_sms: vec![8, 8, 44],
                    observed_smid_counts: vec![8, 8, 44],
                    smids_per_partition: vec![
                        (0..8).collect(),
                        (8..16).collect(),
                        (16..60).collect(),
                    ],
                    pairwise_disjoint: true,
                    exact_sm_coverage: true,
                    probe_ms: 4.1,
                }]
            } else {
                Vec::new()
            },
            fma: supports_green_ctx.then(|| XrayRegimeResult {
                regime: "compute_bound_fma".to_string(),
                solo_p50_ms: 0.018,
                sla_ms: 0.108,
                unpartitioned: XrayConditionMetrics {
                    label: "unpartitioned".to_string(),
                    urgent_sms: 60,
                    bg_sms: 60,
                    p50_ms: 0.221,
                    p99_ms: 24.8,
                    sla_compliance_rate: 0.156,
                    completion_rate: 0.998,
                    bg_throughput: 16.7,
                    bg_throughput_unit: "TFLOP/s".to_string(),
                    bg_throughput_retention_pct: Some(100.0),
                    mean_power_w: 45.3,
                    mean_sm_clock_mhz: 1385.0,
                    eta_cw: 13.6,
                },
                sliced: XrayConditionMetrics {
                    label: "green_16u_44b".to_string(),
                    urgent_sms: 16,
                    bg_sms: 44,
                    p50_ms: 0.020,
                    p99_ms: 0.175,
                    sla_compliance_rate: 0.963,
                    completion_rate: 1.0,
                    bg_throughput: 13.3,
                    bg_throughput_unit: "TFLOP/s".to_string(),
                    bg_throughput_retention_pct: Some(79.6),
                    mean_power_w: 44.6,
                    mean_sm_clock_mhz: 1627.0,
                    eta_cw: 86.5,
                },
                p99_speedup: 141.7,
            }),
            gemm: None,
            gemm_status: if supports_green_ctx {
                "skipped".to_string()
            } else {
                "unsupported".to_string()
            },
            gemm_note: Some("test skip".to_string()),
            triad: supports_green_ctx.then(|| XrayRegimeResult {
                regime: "memory_bound_triad".to_string(),
                solo_p50_ms: 0.047,
                sla_ms: 0.117,
                unpartitioned: XrayConditionMetrics {
                    label: "unpartitioned".to_string(),
                    urgent_sms: 60,
                    bg_sms: 60,
                    p50_ms: 1.32,
                    p99_ms: 1.85,
                    sla_compliance_rate: 0.0,
                    completion_rate: 1.0,
                    bg_throughput: 369.1,
                    bg_throughput_unit: "GB/s".to_string(),
                    bg_throughput_retention_pct: Some(100.0),
                    mean_power_w: 46.8,
                    mean_sm_clock_mhz: 465.0,
                    eta_cw: 0.0,
                },
                sliced: XrayConditionMetrics {
                    label: "green_16u_44b".to_string(),
                    urgent_sms: 16,
                    bg_sms: 44,
                    p50_ms: 0.54,
                    p99_ms: 0.72,
                    sla_compliance_rate: 0.0,
                    completion_rate: 1.0,
                    bg_throughput: 295.4,
                    bg_throughput_unit: "GB/s".to_string(),
                    bg_throughput_retention_pct: Some(80.0),
                    mean_power_w: 45.2,
                    mean_sm_clock_mhz: 607.0,
                    eta_cw: 0.0,
                },
                p99_speedup: 2.57,
            }),
            diagnostic_note: None,
            audit_duration_s: 16.4,
        }
    }

    #[test]
    fn xray_svg_and_anonymization_invariants() {
        let rep = sample_report(true);
        let svg = render_xray_svg(&rep);
        assert!(svg.starts_with("<svg "));
        assert!(svg.contains("viewBox=\"0 0 880 540\""));
        assert!(svg.contains("Memory Triad: 0.0% SLA (shared L2/GDDR7)"));
        assert!(svg.trim_end().ends_with("</svg>"));

        // Verify 3-way [canary, urgent, bg] role mapping: SM 0 is Canary (#f59e0b), SM 8 is Urgent (#10b981).
        assert!(svg.contains("stroke=\"#f59e0b\" stroke-width=\"1\"/>\n  <text x="));
        assert!(svg.contains("fill=\"#fde68a\""));
        assert!(svg.contains("fill=\"#a7f3d0\""));

        // Verify 2-way [urgent, bg] role mapping: SM 0 is Urgent (#10b981), SM 16 is Background (#38bdf8).
        let mut two_way = rep.clone();
        two_way.smid_probes = vec![XraySmidProbe {
            label: "2way_16_44".to_string(),
            requested_sms: vec![16, 44],
            actual_sms: vec![16, 44],
            observed_smid_counts: vec![16, 44],
            smids_per_partition: vec![(0..16).collect(), (16..60).collect()],
            pairwise_disjoint: true,
            exact_sm_coverage: true,
            probe_ms: 2.0,
        }];
        let svg2 = render_xray_svg(&two_way);
        assert!(svg2.contains("fill=\"#a7f3d0\""));
        assert!(svg2.contains("fill=\"#bae6fd\""));

        let json = serde_json::to_string_pretty(&rep).unwrap();
        assert!(!json.contains("pci_bus_id"));
        assert!(!json.contains("hostname"));
        assert!(!json.contains("serial"));
        assert!(!json.contains("uuid"));

        let cap_only = sample_report(false);
        let cap_svg = render_xray_svg(&cap_only);
        assert!(cap_svg.contains("GREEN CONTEXTS UNSUPPORTED"));
        assert!(cap_svg.contains("Memory Triad: skipped / unsupported"));
        assert!(cap_svg.contains("source=live_cuda_nvml"));

        assert_eq!(
            sanitize_cublas_source(
                r"C:\Users\alice\AppData\Local\Programs\Python\Python314\Lib\site-packages\torch\lib\cublas64_12.dll"
            ),
            "pytorch:torch/lib/cublas64_12.dll"
        );
        assert_eq!(
            sanitize_cublas_source(r"C:\Users\alice\secret_dir\my_cublas.dll"),
            "library:my_cublas.dll"
        );
    }
}
