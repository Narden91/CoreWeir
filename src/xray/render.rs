use std::fmt::Write as _;

use super::{XrayDeviceSummary, XrayReport, XraySmidProbe};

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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PartitionRole {
    Urgent,
    Canary,
    Background,
}

impl PartitionRole {
    fn style(self) -> (&'static str, &'static str, &'static str) {
        match self {
            Self::Urgent => ("rgba(16,185,129,0.24)", "#10b981", "#a7f3d0"),
            Self::Canary => ("rgba(245,158,11,0.22)", "#f59e0b", "#fde68a"),
            Self::Background => ("rgba(56,189,248,0.16)", "#38bdf8", "#bae6fd"),
        }
    }
}

/// Maps `[urgent, bg]` for 2-way splits and `[canary, urgent, bg]` for 3+-way splits.
fn partition_role_for_sm(probe: &XraySmidProbe, sm_i32: i32) -> Option<PartitionRole> {
    let n_parts = probe.smids_per_partition.len();
    let part_idx = probe
        .smids_per_partition
        .iter()
        .position(|s| s.contains(&sm_i32))?;
    if n_parts <= 2 {
        Some(if part_idx == 0 {
            PartitionRole::Urgent
        } else {
            PartitionRole::Background
        })
    } else if part_idx == 0 {
        Some(PartitionRole::Canary)
    } else if part_idx + 1 == n_parts {
        Some(PartitionRole::Background)
    } else {
        Some(PartitionRole::Urgent)
    }
}

fn tile_style(map_probe: Option<&XraySmidProbe>, sm_i32: i32) -> (&'static str, &'static str, &'static str) {
    match map_probe {
        Some(p) => match partition_role_for_sm(p, sm_i32) {
            Some(role) => role.style(),
            None => ("#1a1d21", "#24282e", "#6e7782"),
        },
        None => ("rgba(152,162,173,0.10)", "#353b43", "#98a2ad"),
    }
}

fn write_svg_header(out: &mut String, report: &XrayReport, dev: &XrayDeviceSummary, total_sms: usize) {
    let name_esc = xml_escape(&dev.device_name);
    let cc_esc = xml_escape(&dev.compute_capability.replace('.', ""));
    let drv_esc = xml_escape(&report.driver_version);

    let (status_badge_text, status_color, status_bg) = if dev.supports_green_ctx {
        ("GREEN CONTEXTS VERIFIED", "#10b981", "rgba(16,185,129,0.16)")
    } else {
        ("GREEN CONTEXTS UNSUPPORTED", "#f59e0b", "rgba(245,158,11,0.16)")
    };

    let _ = writeln!(
        out,
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"880\" height=\"540\" viewBox=\"0 0 880 540\" role=\"img\" aria-label=\"CoreWeir Silicon X-Ray Card\">"
    );
    let _ = writeln!(out, "  <rect x=\"0\" y=\"0\" width=\"880\" height=\"540\" fill=\"#0c0d0e\"/>");
    let _ = writeln!(
        out,
        "  <rect x=\"12\" y=\"12\" width=\"856\" height=\"516\" rx=\"8\" fill=\"#131517\" stroke=\"#24282e\" stroke-width=\"1\"/>"
    );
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
}

fn write_svg_die_map(
    out: &mut String,
    dev: &XrayDeviceSummary,
    total_sms: usize,
    map_probe: Option<&XraySmidProbe>,
) {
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
        let (fill, stroke, text_col) = tile_style(map_probe, sm_i32);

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
}

fn write_svg_fma_card(out: &mut String, report: &XrayReport) {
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
}

fn write_svg_gemm_card(out: &mut String, report: &XrayReport) {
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
}

fn write_svg_triad_card(out: &mut String, report: &XrayReport) {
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
            "  <text x=\"472\" y=\"376\" fill=\"#ef4444\" font-family=\"ui-monospace, SFMono-Regular, Menlo, monospace\" font-size=\"15\" font-weight=\"700\">Memory Triad: skipped / unsupported</text>"
        );
        let _ = writeln!(
            out,
            "  <text x=\"472\" y=\"400\" fill=\"#98a2ad\" font-family=\"ui-monospace, SFMono-Regular, Menlo, monospace\" font-size=\"11\">SM partitioning does not isolate memory bandwidth</text>"
        );
    }
}

fn write_svg_footer(out: &mut String, report: &XrayReport, dev: &XrayDeviceSummary) {
    let ver_esc = xml_escape(&report.coreweir_version);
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
        "  <text x=\"852\" y=\"502\" text-anchor=\"end\" fill=\"#6e7782\" font-family=\"ui-monospace, SFMono-Regular, Menlo, monospace\" font-size=\"11\">source=live_cuda_nvml</text>"
    );
    let _ = writeln!(out, "</svg>");
}

/// Renders a standalone `880x540` dark-palette SVG Silicon X-Ray Card matching `assets/dashboard.html`.
pub fn render_xray_svg(report: &XrayReport) -> String {
    let dev = &report.device;
    let total_sms = dev.total_sms.max(1) as usize;
    let map_probe = report
        .smid_probes
        .iter()
        .find(|p| p.smids_per_partition.len() >= 3)
        .or_else(|| report.smid_probes.last());

    let mut out = String::with_capacity(16_384);
    write_svg_header(&mut out, report, dev, total_sms);
    write_svg_die_map(&mut out, dev, total_sms, map_probe);
    write_svg_fma_card(&mut out, report);
    write_svg_gemm_card(&mut out, report);
    write_svg_triad_card(&mut out, report);
    write_svg_footer(&mut out, report, dev);
    out
}

/// Formats a concise plain-text summary of an [`XrayReport`] for CLI output.
pub fn format_xray_report(report: &XrayReport) -> String {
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
            p.label,
            p.actual_sms,
            p.observed_smid_counts,
            p.pairwise_disjoint,
            p.exact_sm_coverage,
            p.probe_ms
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
