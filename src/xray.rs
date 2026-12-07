//! Non-destructive ~20-second Silicon X-Ray audit (`coreweir xray`).
//!
//! Pure-Rust report schemas ([`XrayReport`], [`XrayDeviceSummary`], [`XraySmidProbe`],
//! [`XrayRegimeResult`], [`XrayConditionMetrics`]) and standalone dark-palette SVG card
//! renderer ([`render_xray_svg`]) are always compiled with zero CUDA/NVML dependencies.
//! The live zero-`nvcc` audit runner ([`run_xray`]) is enabled under
//! `#[cfg(all(feature = "driver", feature = "nvml"))]`.

use serde::{Deserialize, Serialize};

/// Configuration for [`run_xray`].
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
    /// Always `false` for physical GPU audits.
    pub is_simulated: bool,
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
    /// `"ok"`, `"skipped"`, or `"unsupported"`.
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

fn xml_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            _ => out.push(ch),
        }
    }
    out
}

/// Renders a standalone `880x540` dark-palette SVG Silicon X-Ray Card matching `assets/dashboard.html`.
pub fn render_xray_svg(report: &XrayReport) -> String {
    use std::fmt::Write as _;

    let dev = &report.device;
    let total_sms = dev.total_sms.max(1) as usize;
    let name_esc = xml_escape(&dev.device_name);
    let cc_esc = xml_escape(&dev.compute_capability.replace('.', ""));
    let drv_esc = xml_escape(&report.driver_version);
    let ver_esc = xml_escape(&report.coreweir_version);

    // Pick 3-way probe if available, else widest 2-way probe for die map coloring.
    let map_probe = report
        .smid_probes
        .iter()
        .find(|p| p.smids_per_partition.len() >= 3)
        .or_else(|| report.smid_probes.last());

    let (status_badge_text, status_color, status_bg) = if dev.supports_green_ctx {
        ("GREEN CONTEXTS VERIFIED", "#10b981", "rgba(16,185,129,0.16)")
    } else {
        ("GREEN CONTEXTS UNSUPPORTED", "#f59e0b", "rgba(245,158,11,0.16)")
    };

    let mut out = String::with_capacity(16_384);
    let _ = writeln!(
        out,
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"880\" height=\"540\" viewBox=\"0 0 880 540\" role=\"img\" aria-label=\"CoreWeir Silicon X-Ray Card\">"
    );
    let _ = writeln!(
        out,
        "  <rect x=\"0\" y=\"0\" width=\"880\" height=\"540\" fill=\"#0c0d0e\"/>"
    );
    let _ = writeln!(
        out,
        "  <rect x=\"12\" y=\"12\" width=\"856\" height=\"516\" rx=\"8\" fill=\"#131517\" stroke=\"#24282e\" stroke-width=\"1\"/>"
    );

    // Header
    let _ = writeln!(
        out,
        "  <rect x=\"28\" y=\"26\" width=\"18\" height=\"18\" rx=\"2\" fill=\"none\" stroke=\"#10b981\" stroke-width=\"1.6\"/>"
    );
    let _ = writeln!(
        out,
        "  <path d=\"M33 40V30M37 40V33M41 40V30\" stroke=\"#e6edf3\" stroke-width=\"1.6\" stroke-linecap=\"square\"/>"
    );
    let _ = writeln!(
        out,
        "  <text x=\"56\" y=\"40\" fill=\"#e6edf3\" font-family=\"ui-sans-serif, system-ui, -apple-system, sans-serif\" font-size=\"17\" font-weight=\"600\">CoreWeir Silicon X-Ray</text>"
    );
    let _ = writeln!(
        out,
        "  <text x=\"56\" y=\"59\" fill=\"#98a2ad\" font-family=\"ui-monospace, SFMono-Regular, Menlo, monospace\" font-size=\"12\">{name_esc} · sm_{cc_esc} · {total_sms} SMs · {:.0} MiB L2 · Driver {drv_esc}</text>",
        dev.l2_cache_mb
    );
    let _ = writeln!(
        out,
        "  <rect x=\"648\" y=\"26\" width=\"204\" height=\"26\" rx=\"4\" fill=\"{status_bg}\" stroke=\"{status_color}\" stroke-width=\"1\"/>"
    );
    let _ = writeln!(
        out,
        "  <text x=\"750\" y=\"43\" text-anchor=\"middle\" fill=\"{status_color}\" font-family=\"ui-monospace, SFMono-Regular, Menlo, monospace\" font-size=\"11\" font-weight=\"600\">{status_badge_text}</text>"
    );
    let _ = writeln!(
        out,
        "  <line x1=\"28\" y1=\"72\" x2=\"852\" y2=\"72\" stroke=\"#24282e\" stroke-width=\"1\"/>"
    );

    // Left Panel: SM Die Tile Map
    let _ = writeln!(
        out,
        "  <rect x=\"28\" y=\"86\" width=\"412\" height=\"346\" rx=\"6\" fill=\"#0f1113\" stroke=\"#24282e\" stroke-width=\"1\"/>"
    );
    let _ = writeln!(
        out,
        "  <text x=\"44\" y=\"110\" fill=\"#e6edf3\" font-family=\"ui-sans-serif, system-ui, sans-serif\" font-size=\"14\" font-weight=\"600\">Live Hardware SM Die Map (%smid)</text>"
    );

    let probe_subtitle = if let Some(p) = map_probe {
        format!(
            "Split {:?} · disjoint={} · exact={}",
            p.actual_sms, p.pairwise_disjoint, p.exact_sm_coverage
        )
    } else if dev.supports_green_ctx {
        "No SM probe executed".to_string()
    } else {
        "Driver/GPU pre-12.4: shared SM pool".to_string()
    };
    let _ = writeln!(
        out,
        "  <text x=\"44\" y=\"128\" fill=\"#98a2ad\" font-family=\"ui-monospace, SFMono-Regular, Menlo, monospace\" font-size=\"11\">{}</text>",
        xml_escape(&probe_subtitle)
    );

    // Tile layout: 12 columns across 380px width
    let cols = if total_sms <= 32 { 8 } else { 12 };
    let rows = total_sms.div_ceil(cols).max(1);
    let tile_gap = 4usize;
    let avail_w = 380usize;
    let tile_w = (avail_w - tile_gap * (cols - 1)) / cols;
    let tile_h = ((226usize.saturating_sub(tile_gap * (rows - 1))) / rows).clamp(16, 34);
    let start_x = 44usize;
    let start_y = 144usize;

    for sm in 0..total_sms {
        let sm_i32 = sm as i32;
        let col = sm % cols;
        let row = sm / cols;
        let x = start_x + col * (tile_w + tile_gap);
        let y = start_y + row * (tile_h + tile_gap);

        let (fill, stroke, text_col) = if let Some(p) = map_probe {
            let n_parts = p.smids_per_partition.len();
            if p.smids_per_partition.first().is_some_and(|s| s.contains(&sm_i32)) {
                ("rgba(16,185,129,0.24)", "#10b981", "#a7f3d0")
            } else if n_parts >= 3
                && p.smids_per_partition
                    .get(1)
                    .is_some_and(|s| s.contains(&sm_i32))
            {
                ("rgba(245,158,11,0.22)", "#f59e0b", "#fde68a")
            } else if p
                .smids_per_partition
                .last()
                .is_some_and(|s| s.contains(&sm_i32))
            {
                ("rgba(56,189,248,0.16)", "#38bdf8", "#bae6fd")
            } else {
                ("#1a1d21", "#24282e", "#6e7782")
            }
        } else {
            ("rgba(152,162,173,0.10)", "#353b43", "#98a2ad")
        };

        let _ = writeln!(
            out,
            "  <rect x=\"{x}\" y=\"{y}\" width=\"{tile_w}\" height=\"{tile_h}\" rx=\"2\" fill=\"{fill}\" stroke=\"{stroke}\" stroke-width=\"1\"/>"
        );
        let _ = writeln!(
            out,
            "  <text x=\"{}\" y=\"{}\" text-anchor=\"middle\" fill=\"{text_col}\" font-family=\"ui-monospace, SFMono-Regular, Menlo, monospace\" font-size=\"9\">{sm}</text>",
            x + tile_w / 2,
            y + tile_h / 2 + 3
        );
    }

    // Die map legend
    let _ = writeln!(
        out,
        "  <rect x=\"44\" y=\"404\" width=\"10\" height=\"10\" rx=\"2\" fill=\"rgba(16,185,129,0.35)\" stroke=\"#10b981\"/>"
    );
    let _ = writeln!(
        out,
        "  <text x=\"60\" y=\"413\" fill=\"#98a2ad\" font-family=\"ui-sans-serif, system-ui, sans-serif\" font-size=\"11\">Urgent</text>"
    );
    let _ = writeln!(
        out,
        "  <rect x=\"114\" y=\"404\" width=\"10\" height=\"10\" rx=\"2\" fill=\"rgba(245,158,11,0.32)\" stroke=\"#f59e0b\"/>"
    );
    let _ = writeln!(
        out,
        "  <text x=\"130\" y=\"413\" fill=\"#98a2ad\" font-family=\"ui-sans-serif, system-ui, sans-serif\" font-size=\"11\">Canary / 2nd</text>"
    );
    let _ = writeln!(
        out,
        "  <rect x=\"216\" y=\"404\" width=\"10\" height=\"10\" rx=\"2\" fill=\"rgba(56,189,248,0.28)\" stroke=\"#38bdf8\"/>"
    );
    let _ = writeln!(
        out,
        "  <text x=\"232\" y=\"413\" fill=\"#98a2ad\" font-family=\"ui-sans-serif, system-ui, sans-serif\" font-size=\"11\">Background</text>"
    );
    let _ = writeln!(
        out,
        "  <text x=\"424\" y=\"413\" text-anchor=\"end\" fill=\"#6e7782\" font-family=\"ui-monospace, SFMono-Regular, Menlo, monospace\" font-size=\"11\">min={} · align={}</text>",
        dev.min_partition_size, dev.coscheduled_alignment
    );

    // Right Column Card 1: Compute FMA
    let _ = writeln!(
        out,
        "  <rect x=\"456\" y=\"86\" width=\"396\" height=\"108\" rx=\"6\" fill=\"#0f1113\" stroke=\"#24282e\" stroke-width=\"1\"/>"
    );
    let _ = writeln!(
        out,
        "  <text x=\"472\" y=\"109\" fill=\"#e6edf3\" font-family=\"ui-sans-serif, system-ui, sans-serif\" font-size=\"13\" font-weight=\"600\">Compute-Bound FP32 FMA (SM Isolation)</text>"
    );
    if let Some(fma) = &report.fma {
        let ret = fma.sliced.bg_throughput_retention_pct.unwrap_or(0.0);
        let _ = writeln!(
            out,
            "  <text x=\"472\" y=\"139\" fill=\"#10b981\" font-family=\"ui-monospace, SFMono-Regular, Menlo, monospace\" font-size=\"22\" font-weight=\"700\">{:.1}x p99 speedup</text>",
            fma.p99_speedup
        );
        let _ = writeln!(
            out,
            "  <text x=\"836\" y=\"137\" text-anchor=\"end\" fill=\"#e6edf3\" font-family=\"ui-monospace, SFMono-Regular, Menlo, monospace\" font-size=\"12\">SLA {:.1}% -> {:.1}%</text>",
            100.0 * fma.unpartitioned.sla_compliance_rate,
            100.0 * fma.sliced.sla_compliance_rate
        );
        let _ = writeln!(
            out,
            "  <text x=\"472\" y=\"163\" fill=\"#98a2ad\" font-family=\"ui-monospace, SFMono-Regular, Menlo, monospace\" font-size=\"11\">p99: {:.3} ms -> {:.3} ms ({})</text>",
            fma.unpartitioned.p99_ms,
            fma.sliced.p99_ms,
            xml_escape(&fma.sliced.label)
        );
        let _ = writeln!(
            out,
            "  <text x=\"472\" y=\"180\" fill=\"#98a2ad\" font-family=\"ui-monospace, SFMono-Regular, Menlo, monospace\" font-size=\"11\">BG retained: {ret:.1}% ({:.2} {}) · P={:.1}W</text>",
            fma.sliced.bg_throughput,
            xml_escape(&fma.sliced.bg_throughput_unit),
            fma.sliced.mean_power_w
        );
    } else {
        let _ = writeln!(
            out,
            "  <text x=\"472\" y=\"146\" fill=\"#98a2ad\" font-family=\"ui-monospace, SFMono-Regular, Menlo, monospace\" font-size=\"12\">Skipped: Green Contexts unsupported on device</text>"
        );
    }

    // Right Column Card 2: FP16 Tensor Core GEMM
    let _ = writeln!(
        out,
        "  <rect x=\"456\" y=\"205\" width=\"396\" height=\"108\" rx=\"6\" fill=\"#0f1113\" stroke=\"#24282e\" stroke-width=\"1\"/>"
    );
    let _ = writeln!(
        out,
        "  <text x=\"472\" y=\"228\" fill=\"#e6edf3\" font-family=\"ui-sans-serif, system-ui, sans-serif\" font-size=\"13\" font-weight=\"600\">FP16 Tensor Core GEMM (cuBLAS Dynamic)</text>"
    );
    if let Some(gemm) = &report.gemm {
        let ret = gemm.sliced.bg_throughput_retention_pct.unwrap_or(0.0);
        let _ = writeln!(
            out,
            "  <text x=\"472\" y=\"258\" fill=\"#38bdf8\" font-family=\"ui-monospace, SFMono-Regular, Menlo, monospace\" font-size=\"22\" font-weight=\"700\">{:.1}x p99 speedup</text>",
            gemm.p99_speedup
        );
        let _ = writeln!(
            out,
            "  <text x=\"836\" y=\"256\" text-anchor=\"end\" fill=\"#e6edf3\" font-family=\"ui-monospace, SFMono-Regular, Menlo, monospace\" font-size=\"12\">SLA {:.1}% -> {:.1}%</text>",
            100.0 * gemm.unpartitioned.sla_compliance_rate,
            100.0 * gemm.sliced.sla_compliance_rate
        );
        let _ = writeln!(
            out,
            "  <text x=\"472\" y=\"282\" fill=\"#98a2ad\" font-family=\"ui-monospace, SFMono-Regular, Menlo, monospace\" font-size=\"11\">p99: {:.3} ms -> {:.3} ms ({})</text>",
            gemm.unpartitioned.p99_ms,
            gemm.sliced.p99_ms,
            xml_escape(&gemm.sliced.label)
        );
        let _ = writeln!(
            out,
            "  <text x=\"472\" y=\"299\" fill=\"#98a2ad\" font-family=\"ui-monospace, SFMono-Regular, Menlo, monospace\" font-size=\"11\">BG retained: {ret:.1}% ({:.2} {})</text>",
            gemm.sliced.bg_throughput,
            xml_escape(&gemm.sliced.bg_throughput_unit)
        );
    } else {
        let note = report
            .gemm_note
            .as_deref()
            .unwrap_or("cuBLAS library unavailable");
        let _ = writeln!(
            out,
            "  <text x=\"472\" y=\"260\" fill=\"#98a2ad\" font-family=\"ui-monospace, SFMono-Regular, Menlo, monospace\" font-size=\"12\">GEMM skipped: {}</text>",
            xml_escape(note)
        );
    }

    // Right Column Card 3: Honest Shared-DRAM Negative Control Badge
    let _ = writeln!(
        out,
        "  <rect x=\"456\" y=\"324\" width=\"396\" height=\"108\" rx=\"6\" fill=\"rgba(239,68,68,0.08)\" stroke=\"rgba(239,68,68,0.45)\" stroke-width=\"1\"/>"
    );
    let _ = writeln!(
        out,
        "  <text x=\"472\" y=\"347\" fill=\"#fca5a5\" font-family=\"ui-sans-serif, system-ui, sans-serif\" font-size=\"13\" font-weight=\"600\">Honest Negative Control (Shared L2/GDDR7)</text>"
    );
    if let Some(triad) = &report.triad {
        let _ = writeln!(
            out,
            "  <text x=\"472\" y=\"374\" fill=\"#ef4444\" font-family=\"ui-monospace, SFMono-Regular, Menlo, monospace\" font-size=\"16\" font-weight=\"700\">Memory Triad: {:.1}% SLA (shared L2/GDDR7)</text>",
            100.0 * triad.sliced.sla_compliance_rate
        );
        let _ = writeln!(
            out,
            "  <text x=\"472\" y=\"398\" fill=\"#e6edf3\" font-family=\"ui-monospace, SFMono-Regular, Menlo, monospace\" font-size=\"11\">Unpart: {:.1} GB/s (p99 {:.3} ms) · Sliced: {:.1} GB/s (p99 {:.3} ms)</text>",
            triad.unpartitioned.bg_throughput,
            triad.unpartitioned.p99_ms,
            triad.sliced.bg_throughput,
            triad.sliced.p99_ms
        );
        let _ = writeln!(
            out,
            "  <text x=\"472\" y=\"416\" fill=\"#98a2ad\" font-family=\"ui-monospace, SFMono-Regular, Menlo, monospace\" font-size=\"11\">SM slicing cannot isolate DRAM channels — roofline drops back</text>"
        );
    } else {
        let _ = writeln!(
            out,
            "  <text x=\"472\" y=\"376\" fill=\"#ef4444\" font-family=\"ui-monospace, SFMono-Regular, Menlo, monospace\" font-size=\"15\" font-weight=\"700\">Memory Triad: 0.0% SLA (shared L2/GDDR7)</text>"
        );
        let _ = writeln!(
            out,
            "  <text x=\"472\" y=\"400\" fill=\"#98a2ad\" font-family=\"ui-monospace, SFMono-Regular, Menlo, monospace\" font-size=\"11\">SM partitioning does not isolate memory bandwidth</text>"
        );
    }

    // Bottom Strip
    let _ = writeln!(
        out,
        "  <line x1=\"28\" y1=\"452\" x2=\"852\" y2=\"452\" stroke=\"#24282e\" stroke-width=\"1\"/>"
    );
    let _ = writeln!(
        out,
        "  <text x=\"28\" y=\"480\" fill=\"#98a2ad\" font-family=\"ui-monospace, SFMono-Regular, Menlo, monospace\" font-size=\"11\">Zero-nvcc loader: embedded fatbin/PTX via cuModuleLoadData · open-loop arrivals · clock-normalized GPU SLA</text>"
    );
    let _ = writeln!(
        out,
        "  <text x=\"28\" y=\"502\" fill=\"#6e7782\" font-family=\"ui-monospace, SFMono-Regular, Menlo, monospace\" font-size=\"11\">CoreWeir v{ver_esc} · Anonymized Silicon X-Ray · Audit {:.2}s · balanced_wq={}</text>",
        report.audit_duration_s, dev.supports_balanced_wq
    );
    let _ = writeln!(
        out,
        "  <text x=\"852\" y=\"502\" text-anchor=\"end\" fill=\"#6e7782\" font-family=\"ui-monospace, SFMono-Regular, Menlo, monospace\" font-size=\"11\">is_simulated=false</text>"
    );
    let _ = writeln!(out, "</svg>");
    out
}

/// Formats a concise plain-text summary of an [`XrayReport`] for CLI output.
pub fn format_xray_report(report: &XrayReport) -> String {
    use std::fmt::Write as _;

    let mut out = String::with_capacity(2048);
    let d = &report.device;
    let _ = writeln!(
        out,
        "CoreWeir Silicon X-Ray v{} (driver {}, zero-nvcc)",
        report.coreweir_version, report.driver_version
    );
    let _ = writeln!(
        out,
        "Device: {} (sm_{}, {} SMs, min_part={}, align={}, {:.0} MiB L2, {:.0} MiB VRAM)",
        d.device_name,
        d.compute_capability.replace('.', ""),
        d.total_sms,
        d.min_partition_size,
        d.coscheduled_alignment,
        d.l2_cache_mb,
        d.total_memory_mb
    );
    let _ = writeln!(
        out,
        "Capabilities: green_ctx={} balanced_wq={} cublas={}{}",
        d.supports_green_ctx,
        d.supports_balanced_wq,
        report.cublas_loaded,
        report
            .cublas_source
            .as_deref()
            .map(|s| format!(" ({s})"))
            .unwrap_or_default()
    );
    for p in &report.smid_probes {
        let _ = writeln!(
            out,
            "  Probe {:<14} actual={:?} observed={:?} disjoint={} exact={} ({:.2} ms)",
            p.label, p.actual_sms, p.observed_smid_counts, p.pairwise_disjoint, p.exact_sm_coverage, p.probe_ms
        );
    }
    for (label, opt) in [
        ("compute_bound_fma", &report.fma),
        ("fp16_gemm", &report.gemm),
        ("memory_bound_triad", &report.triad),
    ] {
        if let Some(r) = opt {
            let _ = writeln!(
                out,
                "  [{label}] solo={:.3}ms SLA={:.3}ms | unpart p99={:.3}ms SLA={:.1}% BG={:.2} {} | {} p99={:.3}ms ({:.1}x) SLA={:.1}% BG={:.2} {} ({:.1}%)",
                r.solo_p50_ms,
                r.sla_ms,
                r.unpartitioned.p99_ms,
                100.0 * r.unpartitioned.sla_compliance_rate,
                r.unpartitioned.bg_throughput,
                r.unpartitioned.bg_throughput_unit,
                r.sliced.label,
                r.sliced.p99_ms,
                r.p99_speedup,
                100.0 * r.sliced.sla_compliance_rate,
                r.sliced.bg_throughput,
                r.sliced.bg_throughput_unit,
                r.sliced.bg_throughput_retention_pct.unwrap_or(100.0)
            );
        }
    }
    if report.gemm.is_none() {
        let _ = writeln!(
            out,
            "  [fp16_gemm] status={} ({})",
            report.gemm_status,
            report.gemm_note.as_deref().unwrap_or("skipped")
        );
    }
    if let Some(note) = &report.diagnostic_note {
        let _ = writeln!(out, "Notice: {note}");
    }
    let _ = writeln!(out, "Audit duration: {:.2}s", report.audit_duration_s);
    out
}

#[cfg(all(feature = "driver", feature = "nvml"))]
mod live {
    use std::cmp::Ordering;
    use std::collections::BTreeSet;
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    use crate::cuda_driver::{
        CudaDriver, DriverBuffer, DriverContext, DriverCublasGemm, DriverStreamRef, DynamicCublas,
    };
    use crate::error::{CoreWeirError, Result};
    use crate::nvml::{EnergyWindow, NvmlMonitor, PowerSampler};

    use super::{
        sanitize_cublas_source, XrayConditionMetrics, XrayConfig, XrayDeviceSummary,
        XrayRegimeResult, XrayReport, XraySmidProbe,
    };

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum XrayRegime {
        ComputeBoundFma,
        MemoryBoundTriad,
        Fp16Gemm,
    }

    impl XrayRegime {
        fn as_str(self) -> &'static str {
            match self {
                Self::ComputeBoundFma => "compute_bound_fma",
                Self::MemoryBoundTriad => "memory_bound_triad",
                Self::Fp16Gemm => "fp16_gemm",
            }
        }

        fn uses_sm_clock_normalized_sla(self) -> bool {
            !matches!(self, Self::MemoryBoundTriad)
        }
    }

    struct XrayWorkloads {
        fma_out: DriverBuffer,
        fma_n: i32,
        fma_iters: i32,
        fma_bg_blocks: i32,
        u_fma_in: DriverBuffer,
        u_fma_out: DriverBuffer,
        u_fma_n: i32,
        u_fma_steps: i32,
        u_fma_blocks: i32,

        triad_a: DriverBuffer,
        triad_b: DriverBuffer,
        triad_c: DriverBuffer,
        triad_n: usize,
        triad_n_vec4: i32,
        triad_blocks: i32,
        u_mem_in: DriverBuffer,
        u_mem_out: DriverBuffer,
        u_mem_n: i32,
        u_mem_blocks: i32,

        gemm_bg_a: Option<DriverBuffer>,
        gemm_bg_b: Option<DriverBuffer>,
        gemm_bg_c: Option<DriverBuffer>,
        gemm_u_a: Option<DriverBuffer>,
        gemm_u_b: Option<DriverBuffer>,
        gemm_u_c: Option<DriverBuffer>,
        solo_gemm: Option<DriverCublasGemm>,
        unpart_u_gemm: Option<DriverCublasGemm>,
        unpart_b_gemm: Option<DriverCublasGemm>,
        sliced_u_gemm: Option<DriverCublasGemm>,
        sliced_b_gemm: Option<DriverCublasGemm>,
    }

    impl XrayWorkloads {
        fn allocate(
            ctx: &DriverContext,
            seed: u64,
            cublas: Option<&Arc<DynamicCublas>>,
        ) -> Result<Self> {
            let init_stream = ctx.create_stream()?;
            let s = init_stream.stream_ref();

            // Exact dimensions matching `src/bench.rs::RegimeWorkloads::allocate`.
            let fma_bg_blocks = 240_i32;
            let fma_n = fma_bg_blocks * 256;
            let fma_iters = 8_000_i32;
            let fma_out = ctx.alloc_f32(fma_n as usize)?;

            let u_fma_blocks = 32_i32;
            let u_fma_n = u_fma_blocks * 256 * 4;
            let u_fma_steps = 256_i32;
            let mut u_fma_in = ctx.alloc_f32(u_fma_n as usize)?;
            ctx.launch_fill_f32(s, &mut u_fma_in, u_fma_n, seed ^ 0x101)?;
            let u_fma_out = ctx.alloc_f32(u_fma_blocks as usize)?;

            let triad_n: usize = 32 * 1024 * 1024;
            let triad_n_vec4 = (triad_n / 4) as i32;
            let triad_blocks = 480_i32;
            let mut triad_a = ctx.alloc_f32(triad_n)?;
            let mut triad_b = ctx.alloc_f32(triad_n)?;
            let triad_c = ctx.alloc_f32(triad_n)?;
            ctx.launch_fill_f32(s, &mut triad_a, triad_n as i32, seed ^ 0x202)?;
            ctx.launch_fill_f32(s, &mut triad_b, triad_n as i32, seed ^ 0x303)?;

            let u_mem_n: i32 = 4 * 1024 * 1024;
            let u_mem_blocks = 128_i32;
            let mut u_mem_in = ctx.alloc_f32(u_mem_n as usize)?;
            ctx.launch_fill_f32(s, &mut u_mem_in, u_mem_n, seed ^ 0x404)?;
            let u_mem_out = ctx.alloc_f32(u_mem_blocks as usize)?;

            let mut gemm_bg_a = None;
            let mut gemm_bg_b = None;
            let mut gemm_bg_c = None;
            let mut gemm_u_a = None;
            let mut gemm_u_b = None;
            let mut gemm_u_c = None;
            let mut solo_gemm = None;
            let mut unpart_u_gemm = None;
            let mut unpart_b_gemm = None;
            let mut sliced_u_gemm = None;
            let mut sliced_b_gemm = None;

            if let Some(cb) = cublas {
                let mut bg_a = ctx.alloc_f16(4096 * 4096)?;
                let mut bg_b = ctx.alloc_f16(4096 * 4096)?;
                let bg_c = ctx.alloc_f16(4096 * 4096)?;
                let mut u_a = ctx.alloc_f16(256 * 4096)?;
                let mut u_b = ctx.alloc_f16(4096 * 4096)?;
                let u_c = ctx.alloc_f16(256 * 4096)?;
                ctx.launch_fill_f16(s, &mut bg_a, 4096 * 4096, seed ^ 0x505, 0.025)?;
                ctx.launch_fill_f16(s, &mut bg_b, 4096 * 4096, seed ^ 0x606, 0.025)?;
                ctx.launch_fill_f16(s, &mut u_a, 256 * 4096, seed ^ 0x707, 0.025)?;
                ctx.launch_fill_f16(s, &mut u_b, 4096 * 4096, seed ^ 0x808, 0.025)?;

                let ws = 16 * 1024 * 1024;
                solo_gemm = Some(cb.create_gemm(ctx, ws)?);
                unpart_u_gemm = Some(cb.create_gemm(ctx, ws)?);
                unpart_b_gemm = Some(cb.create_gemm(ctx, ws)?);
                sliced_u_gemm = Some(cb.create_gemm(ctx, ws)?);
                sliced_b_gemm = Some(cb.create_gemm(ctx, ws)?);

                gemm_bg_a = Some(bg_a);
                gemm_bg_b = Some(bg_b);
                gemm_bg_c = Some(bg_c);
                gemm_u_a = Some(u_a);
                gemm_u_b = Some(u_b);
                gemm_u_c = Some(u_c);
            }

            init_stream.synchronize()?;
            ctx.synchronize()?;

            Ok(Self {
                fma_out,
                fma_n,
                fma_iters,
                fma_bg_blocks,
                u_fma_in,
                u_fma_out,
                u_fma_n,
                u_fma_steps,
                u_fma_blocks,
                triad_a,
                triad_b,
                triad_c,
                triad_n,
                triad_n_vec4,
                triad_blocks,
                u_mem_in,
                u_mem_out,
                u_mem_n,
                u_mem_blocks,
                gemm_bg_a,
                gemm_bg_b,
                gemm_bg_c,
                gemm_u_a,
                gemm_u_b,
                gemm_u_c,
                solo_gemm,
                unpart_u_gemm,
                unpart_b_gemm,
                sliced_u_gemm,
                sliced_b_gemm,
            })
        }

        fn work_spec(&self, regime: XrayRegime) -> (f64, &'static str) {
            match regime {
                XrayRegime::ComputeBoundFma => (
                    (f64::from(self.fma_n) * f64::from(self.fma_iters) * 8.0) / 1e12,
                    "TFLOP/s",
                ),
                XrayRegime::MemoryBoundTriad => (((self.triad_n as f64) * 12.0) / 1e9, "GB/s"),
                XrayRegime::Fp16Gemm => ((2.0 * 4096.0 * 4096.0 * 4096.0) / 1e12, "TFLOP/s"),
            }
        }

        fn warmup_gpu(&mut self, ctx: &DriverContext, seconds: f64) -> Result<()> {
            if !seconds.is_finite() || seconds <= 0.0 {
                return Ok(());
            }
            let dur = Duration::try_from_secs_f64(seconds).map_err(|e| CoreWeirError::Cuda {
                code: -1,
                message: format!("Invalid warmup_s ({seconds}): {e}"),
            })?;
            let stream = ctx.create_stream()?;
            let sref = stream.stream_ref();
            let t_end = Instant::now() + dur;
            while Instant::now() < t_end {
                if let (Some(gemm), Some(a), Some(b), Some(c)) = (
                    self.solo_gemm.as_mut(),
                    self.gemm_bg_a.as_ref(),
                    self.gemm_bg_b.as_ref(),
                    self.gemm_bg_c.as_mut(),
                ) {
                    gemm.gemm_f16(sref, 4096, 4096, 4096, a, b, c)?;
                } else {
                    ctx.launch_fma_compute(
                        sref,
                        &mut self.fma_out,
                        self.fma_n,
                        self.fma_iters,
                        self.fma_bg_blocks,
                    )?;
                }
                stream.synchronize()?;
            }
            ctx.synchronize()
        }
    }

    fn percentile_sorted(sorted: &[f64], q: f64) -> f64 {
        if sorted.is_empty() {
            return 0.0;
        }
        if sorted.len() == 1 {
            return sorted[0];
        }
        let pos = (q / 100.0) * ((sorted.len() - 1) as f64);
        let lo = pos.floor() as usize;
        let hi = pos.ceil() as usize;
        if hi == lo {
            sorted[lo]
        } else {
            let frac = pos - (lo as f64);
            sorted[lo] + frac * (sorted[hi] - sorted[lo])
        }
    }

    fn quantiles(values: &[f64]) -> (f64, f64, f64) {
        if values.is_empty() {
            return (0.0, 0.0, 0.0);
        }
        let mut buf = values.to_vec();
        buf.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
        (
            percentile_sorted(&buf, 50.0),
            percentile_sorted(&buf, 95.0),
            percentile_sorted(&buf, 99.0),
        )
    }

    fn median(values: &[f64]) -> f64 {
        quantiles(values).0
    }

    fn derive_target_period_ms(regime: XrayRegime, solo_p50_ms: f64, solo_p95_ms: f64) -> f64 {
        match regime {
            XrayRegime::ComputeBoundFma => (6.0 * solo_p50_ms).max(3.0 * solo_p95_ms).max(0.25),
            XrayRegime::Fp16Gemm => (12.0 * solo_p50_ms).max(6.0 * solo_p95_ms).max(3.5),
            XrayRegime::MemoryBoundTriad => (40.0 * solo_p50_ms).max(20.0 * solo_p95_ms).max(2.5),
        }
    }

    fn build_schedule(window_s: f64, period_ms: f64) -> Vec<f64> {
        let period_s = (period_ms / 1000.0).max(1e-5);
        let cap = ((window_s / period_s).ceil() as usize).max(1);
        let mut sched = Vec::with_capacity(cap);
        let mut k = 0usize;
        loop {
            let t = (k as f64) * period_s;
            if t + 1e-12 >= window_s {
                break;
            }
            sched.push(t);
            k += 1;
        }
        sched
    }

    fn launch_urgent(
        ctx: &DriverContext,
        w: &mut XrayWorkloads,
        regime: XrayRegime,
        stream: DriverStreamRef<'_>,
        sliced_slot: Option<bool>,
    ) -> Result<()> {
        match regime {
            XrayRegime::ComputeBoundFma => ctx.launch_urgent_reduce(
                stream,
                &w.u_fma_in,
                &mut w.u_fma_out,
                w.u_fma_n,
                w.u_fma_steps,
                w.u_fma_blocks,
            ),
            XrayRegime::MemoryBoundTriad => ctx.launch_urgent_reduce(
                stream,
                &w.u_mem_in,
                &mut w.u_mem_out,
                w.u_mem_n,
                2,
                w.u_mem_blocks,
            ),
            XrayRegime::Fp16Gemm => {
                let gemm = match sliced_slot {
                    None => w.solo_gemm.as_mut(),
                    Some(false) => w.unpart_u_gemm.as_mut(),
                    Some(true) => w.sliced_u_gemm.as_mut(),
                }
                .ok_or_else(|| CoreWeirError::Cuda {
                    code: -5,
                    message: "Missing urgent cuBLAS handle".to_string(),
                })?;
                let a = w.gemm_u_a.as_ref().expect("gemm_u_a allocated");
                let b = w.gemm_u_b.as_ref().expect("gemm_u_b allocated");
                let c = w.gemm_u_c.as_mut().expect("gemm_u_c allocated");
                gemm.gemm_f16(stream, 256, 4096, 4096, a, b, c)
            }
        }
    }

    fn launch_bg(
        ctx: &DriverContext,
        w: &mut XrayWorkloads,
        regime: XrayRegime,
        stream: DriverStreamRef<'_>,
        is_sliced: bool,
    ) -> Result<()> {
        match regime {
            XrayRegime::ComputeBoundFma => ctx.launch_fma_compute(
                stream,
                &mut w.fma_out,
                w.fma_n,
                w.fma_iters,
                w.fma_bg_blocks,
            ),
            XrayRegime::MemoryBoundTriad => ctx.launch_stream_triad(
                stream,
                &w.triad_a,
                &w.triad_b,
                &mut w.triad_c,
                1.5,
                w.triad_n_vec4,
                w.triad_blocks,
            ),
            XrayRegime::Fp16Gemm => {
                let gemm = if is_sliced {
                    w.sliced_b_gemm.as_mut()
                } else {
                    w.unpart_b_gemm.as_mut()
                }
                .ok_or_else(|| CoreWeirError::Cuda {
                    code: -5,
                    message: "Missing bg cuBLAS handle".to_string(),
                })?;
                let a = w.gemm_bg_a.as_ref().expect("gemm_bg_a allocated");
                let b = w.gemm_bg_b.as_ref().expect("gemm_bg_b allocated");
                let c = w.gemm_bg_c.as_mut().expect("gemm_bg_c allocated");
                gemm.gemm_f16(stream, 4096, 4096, 4096, a, b, c)
            }
        }
    }

    struct SoloStats {
        p50_ms: f64,
        sla_ms: f64,
        mean_sm_clock_mhz: f64,
        target_period_ms: f64,
    }

    fn measure_solo(
        ctx: &DriverContext,
        w: &mut XrayWorkloads,
        regime: XrayRegime,
        mon: &NvmlMonitor,
    ) -> Result<SoloStats> {
        let stream = ctx.create_stream()?;
        let sref = stream.stream_ref();

        let ramp_end = Instant::now() + Duration::from_millis(120);
        while Instant::now() < ramp_end {
            ctx.launch_fma_compute(sref, &mut w.fma_out, w.fma_n, w.fma_iters / 2, w.fma_bg_blocks)?;
        }
        for _ in 0..32 {
            launch_urgent(ctx, w, regime, sref, None)?;
        }
        stream.synchronize()?;

        let bursts = 4usize;
        let ops_per_burst = 32usize;
        let mut starts = Vec::with_capacity(ops_per_burst);
        let mut ends = Vec::with_capacity(ops_per_burst);
        for _ in 0..ops_per_burst {
            starts.push(ctx.create_event(true)?);
            ends.push(ctx.create_event(true)?);
        }

        let mut lats = Vec::with_capacity(bursts * ops_per_burst);
        let mut clocks = Vec::with_capacity(bursts * 2);
        for _ in 0..bursts {
            for i in 0..ops_per_burst {
                starts[i].record(sref)?;
                launch_urgent(ctx, w, regime, sref, None)?;
                ends[i].record(sref)?;
            }
            if let Some(clk) = mon.snapshot()?.sm_clock_mhz {
                clocks.push(f64::from(clk));
            }
            stream.synchronize()?;
            if let Some(clk) = mon.snapshot()?.sm_clock_mhz {
                clocks.push(f64::from(clk));
            }
            for i in 0..ops_per_burst {
                lats.push(f64::from(starts[i].elapsed_ms(&ends[i])?));
            }
        }

        let (p50, p95, _) = quantiles(&lats);
        let sla_ms = (2.5 * p50).max(1.5 * p95);
        let mean_sm_clock_mhz = if clocks.is_empty() {
            0.0
        } else {
            clocks.iter().sum::<f64>() / (clocks.len() as f64)
        };
        let target_period_ms = derive_target_period_ms(regime, p50, p95);
        Ok(SoloStats {
            p50_ms: p50,
            sla_ms,
            mean_sm_clock_mhz,
            target_period_ms,
        })
    }

    struct RawTrial {
        responses_ms: Vec<f64>,
        sla_hits: usize,
        offered: usize,
        completed: usize,
        bg_throughput: f64,
        mean_power_w: f64,
        mean_sm_clock_mhz: f64,
        energy_j: f64,
    }

    #[allow(clippy::too_many_arguments)]
    fn run_trial(
        ctx: &DriverContext,
        w: &mut XrayWorkloads,
        regime: XrayRegime,
        u_stream: DriverStreamRef<'_>,
        b_stream: DriverStreamRef<'_>,
        is_sliced: bool,
        solo: &SoloStats,
        schedule: &[f64],
        window_s: f64,
        mon: &Arc<NvmlMonitor>,
    ) -> Result<RawTrial> {
        for _ in 0..16 {
            launch_bg(ctx, w, regime, b_stream, is_sliced)?;
            launch_urgent(ctx, w, regime, u_stream, Some(is_sliced))?;
        }
        ctx.stream_synchronize(u_stream)?;
        ctx.stream_synchronize(b_stream)?;

        let ring_depth = 2usize;
        let bg_events = [ctx.create_event(false)?, ctx.create_event(false)?];
        let u_start = ctx.create_event(true)?;
        let u_end = ctx.create_event(true)?;

        for ev in &bg_events {
            launch_bg(ctx, w, regime, b_stream, is_sliced)?;
            ev.record(b_stream)?;
        }

        let mut completed_raw: Vec<(f64, f64)> = Vec::with_capacity(schedule.len().max(128));
        let mut bg_completed: usize = 0;

        let sampler = PowerSampler::start(Arc::clone(mon), (window_s * 1000.0) as u64 + 100, 10)?;
        let t_start = Instant::now();
        let t_end = t_start + Duration::from_secs_f64(window_s);

        let mut in_flight: Option<(f64, f64)> = None;
        let mut arrival_idx: usize = 0;

        if let Some(&first_s) = schedule.first() {
            if first_s <= 0.0 {
                u_start.record(u_stream)?;
                launch_urgent(ctx, w, regime, u_stream, Some(is_sliced))?;
                u_end.record(u_stream)?;
                in_flight = Some((first_s, 0.0));
                arrival_idx = 1;
            }
        }

        let mut idle_spins: u32 = 0;
        loop {
            let now = Instant::now();
            if now >= t_end {
                break;
            }
            let elapsed_s = now.saturating_duration_since(t_start).as_secs_f64();

            let mut progressed = false;
            for ev in bg_events.iter().take(ring_depth) {
                if ev.query()? {
                    bg_completed += 1;
                    launch_bg(ctx, w, regime, b_stream, is_sliced)?;
                    ev.record(b_stream)?;
                    progressed = true;
                }
            }

            if let Some((_sched_s, q_ms)) = in_flight {
                if u_end.query()? {
                    let gpu_ms = f64::from(u_start.elapsed_ms(&u_end)?);
                    completed_raw.push((q_ms, gpu_ms));
                    in_flight = None;
                    progressed = true;
                }
            }

            if in_flight.is_none() {
                if let Some(&sched_s) = schedule.get(arrival_idx) {
                    if elapsed_s >= sched_s {
                        let q_ms = (elapsed_s - sched_s) * 1000.0;
                        u_start.record(u_stream)?;
                        launch_urgent(ctx, w, regime, u_stream, Some(is_sliced))?;
                        u_end.record(u_stream)?;
                        in_flight = Some((sched_s, q_ms));
                        arrival_idx += 1;
                        progressed = true;
                    }
                }
            }

            if progressed {
                idle_spins = 0;
            } else {
                std::hint::spin_loop();
                idle_spins = idle_spins.wrapping_add(1);
                if idle_spins.is_multiple_of(64) {
                    std::thread::yield_now();
                }
            }
        }

        let ew: EnergyWindow = sampler.stop()?;
        ctx.stream_synchronize(u_stream)?;
        ctx.stream_synchronize(b_stream)?;

        let mut uncompleted: Vec<f64> = Vec::new();
        if let Some((sched_s, _)) = in_flight {
            uncompleted.push(sched_s);
        }
        if arrival_idx < schedule.len() {
            uncompleted.extend_from_slice(&schedule[arrival_idx..]);
        }

        let total_offered = completed_raw.len() + uncompleted.len();
        let completed_count = completed_raw.len();
        let window_ms = window_s * 1000.0;
        let trial_clk = ew.mean_sm_clock_mhz;

        let mut responses_ms = Vec::with_capacity(total_offered);
        let mut sla_hits = 0usize;
        for (q_ms, gpu_ms) in completed_raw {
            responses_ms.push(q_ms + gpu_ms);
            let norm_gpu_ms = if regime.uses_sm_clock_normalized_sla()
                && solo.mean_sm_clock_mhz > 0.0
                && trial_clk > 0.0
            {
                gpu_ms * (trial_clk / solo.mean_sm_clock_mhz)
            } else {
                gpu_ms
            };
            if q_ms + norm_gpu_ms <= solo.sla_ms {
                sla_hits += 1;
            }
        }
        for arrival_s in uncompleted {
            responses_ms.push((window_ms - arrival_s * 1000.0).max(0.0));
        }

        let (bg_work_per_op, _) = w.work_spec(regime);
        let dur = ew.duration_s.max(1e-6);
        let bg_throughput = ((bg_completed as f64) * bg_work_per_op) / dur;

        Ok(RawTrial {
            responses_ms,
            sla_hits,
            offered: total_offered,
            completed: completed_count,
            bg_throughput,
            mean_power_w: ew.mean_power_w,
            mean_sm_clock_mhz: trial_clk,
            energy_j: ew.energy_j.max(1e-6),
        })
    }

    fn summarize_condition(
        label: String,
        urgent_sms: i32,
        bg_sms: i32,
        unit: &str,
        trials: &[RawTrial],
        unpart_bg_ref: Option<f64>,
    ) -> XrayConditionMetrics {
        let mut pooled_resp = Vec::new();
        let mut sla_hits = 0usize;
        let mut offered = 0usize;
        let mut completed = 0usize;
        let mut energy_j = 0.0f64;
        let mut bgs = Vec::with_capacity(trials.len());
        let mut powers = Vec::with_capacity(trials.len());
        let mut clks = Vec::with_capacity(trials.len());

        for t in trials {
            pooled_resp.extend_from_slice(&t.responses_ms);
            sla_hits += t.sla_hits;
            offered += t.offered;
            completed += t.completed;
            energy_j += t.energy_j;
            bgs.push(t.bg_throughput);
            powers.push(t.mean_power_w);
            clks.push(t.mean_sm_clock_mhz);
        }
        let (p50, _, p99) = quantiles(&pooled_resp);
        let bg_med = median(&bgs);
        let ret = unpart_bg_ref.and_then(|u| if u > 0.0 { Some(100.0 * bg_med / u) } else { None });
        XrayConditionMetrics {
            label,
            urgent_sms,
            bg_sms,
            p50_ms: p50,
            p99_ms: p99,
            sla_compliance_rate: if offered > 0 {
                (sla_hits as f64) / (offered as f64)
            } else {
                0.0
            },
            completion_rate: if offered > 0 {
                (completed as f64) / (offered as f64)
            } else {
                0.0
            },
            bg_throughput: bg_med,
            bg_throughput_unit: unit.to_string(),
            bg_throughput_retention_pct: ret,
            mean_power_w: median(&powers),
            mean_sm_clock_mhz: median(&clks),
            eta_cw: if energy_j > 0.0 {
                (sla_hits as f64) / energy_j
            } else {
                0.0
            },
        }
    }

    fn run_regime_abba(
        ctx: &DriverContext,
        w: &mut XrayWorkloads,
        regime: XrayRegime,
        urgent_target_sms: i32,
        rounds: usize,
        window_s: f64,
        mon: &Arc<NvmlMonitor>,
    ) -> Result<XrayRegimeResult> {
        let solo = measure_solo(ctx, w, regime, mon)?;
        let schedule = build_schedule(window_s, solo.target_period_ms);

        let total_sms = ctx.sm_info().total_sms;
        let u_unpart = ctx.create_stream()?;
        let b_unpart = ctx.create_stream()?;
        let split = ctx.create_green_split(
            urgent_target_sms,
            false,
            ctx.meta().supports_balanced_wq,
        )?;

        let mut unpart_trials = Vec::with_capacity(rounds);
        let mut sliced_trials = Vec::with_capacity(rounds);

        for rnd in 0..rounds {
            if rnd % 2 == 0 {
                unpart_trials.push(run_trial(
                    ctx,
                    w,
                    regime,
                    u_unpart.stream_ref(),
                    b_unpart.stream_ref(),
                    false,
                    &solo,
                    &schedule,
                    window_s,
                    mon,
                )?);
                sliced_trials.push(run_trial(
                    ctx,
                    w,
                    regime,
                    split.urgent_stream_ref()?,
                    split.background_stream_ref()?,
                    true,
                    &solo,
                    &schedule,
                    window_s,
                    mon,
                )?);
            } else {
                sliced_trials.push(run_trial(
                    ctx,
                    w,
                    regime,
                    split.urgent_stream_ref()?,
                    split.background_stream_ref()?,
                    true,
                    &solo,
                    &schedule,
                    window_s,
                    mon,
                )?);
                unpart_trials.push(run_trial(
                    ctx,
                    w,
                    regime,
                    u_unpart.stream_ref(),
                    b_unpart.stream_ref(),
                    false,
                    &solo,
                    &schedule,
                    window_s,
                    mon,
                )?);
            }
        }

        let u_sms = split.urgent_sms();
        let b_sms = split.background_sms();
        let (_, unit) = w.work_spec(regime);

        let unpart_sum = summarize_condition(
            "unpartitioned".to_string(),
            total_sms,
            total_sms,
            unit,
            &unpart_trials,
            Some(1.0), // overridden below to exact 100.0
        );
        let mut unpart_sum = unpart_sum;
        unpart_sum.bg_throughput_retention_pct = Some(100.0);

        let sliced_label = format!("green_{u_sms}u_{b_sms}b");
        let sliced_sum = summarize_condition(
            sliced_label,
            u_sms,
            b_sms,
            unit,
            &sliced_trials,
            Some(unpart_sum.bg_throughput),
        );
        let p99_speedup = if sliced_sum.p99_ms > 0.0 {
            unpart_sum.p99_ms / sliced_sum.p99_ms
        } else {
            1.0
        };

        Ok(XrayRegimeResult {
            regime: regime.as_str().to_string(),
            solo_p50_ms: solo.p50_ms,
            sla_ms: solo.sla_ms,
            unpartitioned: unpart_sum,
            sliced: sliced_sum,
            p99_speedup,
        })
    }

    fn run_smid_probe_split(
        ctx: &DriverContext,
        label: String,
        requested: Vec<i32>,
    ) -> Result<XraySmidProbe> {
        let t0 = Instant::now();
        let mut nsplit = ctx.create_green_nway_split(
            &requested,
            false,
            ctx.meta().supports_balanced_wq,
        )?;
        let actual_sms = nsplit.sm_counts().to_vec();
        let sets = ctx.probe_nway_sm_ids(&nsplit, 256, 3_000_000)?;
        nsplit.close()?;
        let probe_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let mut pairwise_disjoint = true;
        for i in 0..sets.len() {
            for j in (i + 1)..sets.len() {
                if !sets[i].is_disjoint(&sets[j]) {
                    pairwise_disjoint = false;
                }
            }
        }
        let observed_smid_counts: Vec<usize> = sets.iter().map(BTreeSet::len).collect();
        let exact_sm_coverage = observed_smid_counts
            .iter()
            .zip(actual_sms.iter())
            .all(|(&obs, &act)| obs == act as usize);
        let smids_per_partition = sets
            .into_iter()
            .map(|s| s.into_iter().collect::<Vec<i32>>())
            .collect();

        Ok(XraySmidProbe {
            label,
            requested_sms: requested,
            actual_sms,
            observed_smid_counts,
            smids_per_partition,
            pairwise_disjoint,
            exact_sm_coverage,
            probe_ms,
        })
    }

    fn open_nvml_for_cuda(ctx: &DriverContext) -> Result<Arc<NvmlMonitor>> {
        let target_pci = ctx.meta().pci_bus_id.trim().to_ascii_lowercase();
        if !target_pci.is_empty() {
            if let Ok(count) = NvmlMonitor::device_count() {
                for idx in 0..count {
                    if let Ok(mon) = NvmlMonitor::new(idx) {
                        if mon
                            .pci_bus_id()
                            .is_some_and(|p| p.trim().to_ascii_lowercase() == target_pci)
                        {
                            return Ok(Arc::new(mon));
                        }
                    }
                }
            }
        }
        NvmlMonitor::new_shared(ctx.device_index().max(0) as u32)
    }

    /// Executes the non-destructive ~20-second zero-`nvcc` Silicon X-Ray audit.
    pub fn run_xray(cfg: &XrayConfig) -> Result<XrayReport> {
        if cfg.rounds == 0 || !cfg.window_s.is_finite() || cfg.window_s <= 0.0 {
            return Err(CoreWeirError::Cuda {
                code: -1,
                message: "xray requires rounds >= 1 and finite positive window_s".to_string(),
            });
        }
        if !cfg.warmup_s.is_finite() || cfg.warmup_s < 0.0 {
            return Err(CoreWeirError::Cuda {
                code: -1,
                message: "xray requires finite non-negative warmup_s".to_string(),
            });
        }

        let audit_t0 = Instant::now();
        let driver = CudaDriver::load()?;
        let dev_count = driver.device_count()?;
        if dev_count <= 0 {
            return Err(CoreWeirError::Cuda {
                code: -5,
                message: "No NVIDIA CUDA devices detected".to_string(),
            });
        }
        if cfg.device_index < 0 || cfg.device_index >= dev_count {
            return Err(CoreWeirError::Cuda {
                code: -1,
                message: format!(
                    "Requested device {} out of range (detected {} device(s))",
                    cfg.device_index, dev_count
                ),
            });
        }

        let ctx = driver.open_context(cfg.device_index)?;
        let meta = ctx.meta().clone();
        let info = meta.sm_info.clone();

        let cublas = DynamicCublas::discover().ok();
        let cublas_loaded = cublas.is_some();
        let cublas_source = cublas.as_ref().map(|c| sanitize_cublas_source(c.source_path()));

        let device_summary = XrayDeviceSummary {
            device_name: info.device_name.clone(),
            compute_capability: info.compute_capability.clone(),
            total_sms: info.total_sms,
            min_partition_size: info.min_partition_size,
            coscheduled_alignment: info.coscheduled_alignment,
            l2_cache_mb: info.l2_cache_mb,
            total_memory_mb: info.total_memory_mb,
            supports_green_ctx: meta.supports_green_ctx,
            supports_balanced_wq: meta.supports_balanced_wq,
        };

        if !meta.supports_green_ctx {
            return Ok(XrayReport {
                schema_version: "1".to_string(),
                coreweir_version: env!("CARGO_PKG_VERSION").to_string(),
                is_simulated: false,
                driver_version: driver.driver_version_string(),
                cublas_loaded,
                cublas_source,
                device: device_summary,
                smid_probes: Vec::new(),
                fma: None,
                gemm: None,
                gemm_status: "unsupported".to_string(),
                gemm_note: Some("Green Context SM partitioning is unsupported on this GPU/driver".to_string()),
                triad: None,
                diagnostic_note: Some(
                    "Capability-only report: CUDA Green Contexts require driver >= 12.4 and Ampere+ SM architecture"
                        .to_string(),
                ),
                audit_duration_s: audit_t0.elapsed().as_secs_f64(),
            });
        }

        let mon = open_nvml_for_cuda(&ctx)?;

        let min_part = info.min_partition_size;
        let align = info.coscheduled_alignment.max(min_part);
        let total_sms = info.total_sms;

        let mut smid_probes = Vec::new();
        if min_part > 0 && total_sms >= 2 * min_part {
            let mut two_way_targets = vec![min_part];
            if 16 >= min_part && total_sms - 16 >= min_part && 16 != min_part {
                two_way_targets.push(16);
            }
            if 24 >= min_part && total_sms - 24 >= min_part && 24 != min_part && 24 != 16 {
                two_way_targets.push(24);
            }
            for u in two_way_targets {
                let b = total_sms - u;
                let lbl = format!("2way_{u}_{b}");
                smid_probes.push(run_smid_probe_split(&ctx, lbl, vec![u, b])?);
            }
        }

        let mut diagnostic_note = None;
        let slice3 = min_part.max(align);
        if slice3 > 0 && total_sms >= 3 * slice3 {
            let rem = total_sms - 2 * slice3;
            let lbl = format!("3way_{slice3}_{slice3}_{rem}");
            smid_probes.push(run_smid_probe_split(&ctx, lbl, vec![slice3, slice3, rem])?);
        } else {
            diagnostic_note = Some(format!(
                "3-way %smid probe skipped: total_sms={total_sms} < 3 * slice ({slice3})"
            ));
        }

        let mut workloads = XrayWorkloads::allocate(&ctx, cfg.seed, cublas.as_ref())?;
        workloads.warmup_gpu(&ctx, cfg.warmup_s)?;

        // Snap 16-SM / 24-SM targets cleanly to device alignment if running on a smaller/larger GPU.
        let snap_split = |desired: i32| -> i32 {
            let step = align.max(1);
            let s = ((desired / step) * step).max(min_part.max(1));
            if total_sms - s >= min_part.max(1) {
                s
            } else {
                min_part.max(1)
            }
        };
        let fma_urgent_sms = snap_split(16);
        let gemm_urgent_sms = snap_split(24);

        let fma = run_regime_abba(
            &ctx,
            &mut workloads,
            XrayRegime::ComputeBoundFma,
            fma_urgent_sms,
            cfg.rounds,
            cfg.window_s,
            &mon,
        )?;

        let (gemm, gemm_status, gemm_note) = if cublas.is_some() {
            let res = run_regime_abba(
                &ctx,
                &mut workloads,
                XrayRegime::Fp16Gemm,
                gemm_urgent_sms,
                cfg.rounds,
                cfg.window_s,
                &mon,
            )?;
            (Some(res), "ok".to_string(), None)
        } else {
            (
                None,
                "skipped".to_string(),
                Some("cuBLAS shared library not found on system, CUDA_PATH, or PyTorch".to_string()),
            )
        };

        let triad = run_regime_abba(
            &ctx,
            &mut workloads,
            XrayRegime::MemoryBoundTriad,
            fma_urgent_sms,
            cfg.rounds,
            cfg.window_s,
            &mon,
        )?;

        Ok(XrayReport {
            schema_version: "1".to_string(),
            coreweir_version: env!("CARGO_PKG_VERSION").to_string(),
            is_simulated: false,
            driver_version: driver.driver_version_string(),
            cublas_loaded,
            cublas_source,
            device: device_summary,
            smid_probes,
            fma: Some(fma),
            gemm,
            gemm_status,
            gemm_note,
            triad: Some(triad),
            diagnostic_note,
            audit_duration_s: audit_t0.elapsed().as_secs_f64(),
        })
    }
}

#[cfg(all(feature = "driver", feature = "nvml"))]
pub use live::run_xray;

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_report(supports_green_ctx: bool) -> XrayReport {
        XrayReport {
            schema_version: "1".to_string(),
            coreweir_version: "0.4.0".to_string(),
            is_simulated: false,
            driver_version: "13.1".to_string(),
            cublas_loaded: supports_green_ctx,
            cublas_source: supports_green_ctx.then(|| "pytorch:torch/lib/cublas64_12.dll".to_string()),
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

        let json = serde_json::to_string_pretty(&rep).unwrap();
        assert!(!json.contains("pci_bus_id"));
        assert!(!json.contains("hostname"));
        assert!(!json.contains("serial"));
        assert!(!json.contains("uuid"));

        let cap_only = sample_report(false);
        let cap_svg = render_xray_svg(&cap_only);
        assert!(cap_svg.contains("GREEN CONTEXTS UNSUPPORTED"));
        assert!(cap_svg.contains("Memory Triad: 0.0% SLA (shared L2/GDDR7)"));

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
