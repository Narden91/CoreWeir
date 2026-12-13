//! Shared audited text drawing, die-tile blitting, sparkline stroking, and formatting helpers.

use std::fmt::Write as _;

use tiny_skia::{ColorU8, LineCap, LineJoin, Paint, Pixmap, Stroke, Transform};

use crate::font::{FontBank, FontRole};
use crate::theme::{to_color, BG_SURFACE, BORDER_HAIRLINE, RADIUS_PANEL};
use crate::ui_kit::{fill_rounded_rect, stroke_rounded_rect, NodeRole, Rect};

use super::{SoftwareRenderer, TextDrawAudit};

impl SoftwareRenderer {
    // -------------------------------------------------------------------------
    // Shared Drawing Helpers
    // -------------------------------------------------------------------------

    pub(super) fn draw_panel_shell(&mut self, rect: Rect, label: &str) {
        fill_rounded_rect(&mut self.pixmap, rect, RADIUS_PANEL, BG_SURFACE);
        stroke_rounded_rect(&mut self.pixmap, rect, RADIUS_PANEL, 1.0, BORDER_HAIRLINE);
        self.ui_tree.push_static(NodeRole::Panel, label, rect);
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn draw_text(
        &mut self,
        role: FontRole,
        x: f32,
        y: f32,
        size_px: f32,
        text: &str,
        color: ColorU8,
        max_width: f32,
    ) -> f32 {
        draw_text_audited(
            &mut self.pixmap,
            &mut self.fonts,
            &mut self.text_audits,
            &mut self.text_audit_len,
            role,
            x,
            y,
            size_px,
            text,
            color,
            max_width,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn draw_frame_buf(
        &mut self,
        role: FontRole,
        x: f32,
        y: f32,
        size_px: f32,
        color: ColorU8,
        max_width: f32,
    ) -> f32 {
        draw_text_audited(
            &mut self.pixmap,
            &mut self.fonts,
            &mut self.text_audits,
            &mut self.text_audit_len,
            role,
            x,
            y,
            size_px,
            &self.frame_text_buf,
            color,
            max_width,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn draw_aux_buf(
        &mut self,
        role: FontRole,
        x: f32,
        y: f32,
        size_px: f32,
        color: ColorU8,
        max_width: f32,
    ) -> f32 {
        draw_text_audited(
            &mut self.pixmap,
            &mut self.fonts,
            &mut self.text_audits,
            &mut self.text_audit_len,
            role,
            x,
            y,
            size_px,
            &self.aux_text_buf,
            color,
            max_width,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn draw_wrapped_text(
        &mut self,
        role: FontRole,
        x: f32,
        y: f32,
        max_width: f32,
        size_px: f32,
        text: &str,
        color: ColorU8,
        max_lines: usize,
    ) -> f32 {
        draw_wrapped_lines_audited(
            &mut self.pixmap,
            &mut self.fonts,
            &mut self.text_audits,
            &mut self.text_audit_len,
            role,
            x,
            y,
            max_width,
            size_px,
            text,
            color,
            max_lines,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn draw_wrapped_frame_buf(
        &mut self,
        role: FontRole,
        x: f32,
        y: f32,
        max_width: f32,
        size_px: f32,
        color: ColorU8,
        max_lines: usize,
    ) -> f32 {
        draw_wrapped_lines_audited(
            &mut self.pixmap,
            &mut self.fonts,
            &mut self.text_audits,
            &mut self.text_audit_len,
            role,
            x,
            y,
            max_width,
            size_px,
            &self.frame_text_buf,
            color,
            max_lines,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn draw_wrapped_aux_buf(
        &mut self,
        role: FontRole,
        x: f32,
        y: f32,
        max_width: f32,
        size_px: f32,
        color: ColorU8,
        max_lines: usize,
    ) -> f32 {
        draw_wrapped_lines_audited(
            &mut self.pixmap,
            &mut self.fonts,
            &mut self.text_audits,
            &mut self.text_audit_len,
            role,
            x,
            y,
            max_width,
            size_px,
            &self.aux_text_buf,
            color,
            max_lines,
        )
    }
}

#[allow(clippy::too_many_arguments)]

fn draw_text_audited(
    pixmap: &mut Pixmap,
    fonts: &mut FontBank,
    audits: &mut Vec<TextDrawAudit>,
    audit_len: &mut usize,
    role: FontRole,
    x: f32,
    y: f32,
    size_px: f32,
    text: &str,
    color: ColorU8,
    max_width: f32,
) -> f32 {
    let rasterizer = match role {
        FontRole::Ui => &fonts.ui,
        FontRole::Mono => &fonts.mono,
    };
    let measured_width = rasterizer.measure_width(text, size_px);
    let clipped = !text.is_empty() && measured_width > max_width + 0.01;
    record_text_audit(
        audits,
        audit_len,
        text,
        role,
        size_px,
        max_width,
        measured_width,
        clipped,
    );
    rasterizer.draw_text_clipped(
        pixmap,
        x,
        y,
        size_px,
        text,
        color,
        max_width,
        &mut fonts.cache,
        role,
    )
}

#[allow(clippy::too_many_arguments)]
fn record_text_audit(
    audits: &mut Vec<TextDrawAudit>,
    audit_len: &mut usize,
    text: &str,
    role: FontRole,
    size_px: f32,
    max_width: f32,
    measured_width: f32,
    clipped: bool,
) {
    if *audit_len < audits.len() {
        let slot = &mut audits[*audit_len];
        slot.text.clear();
        slot.text.push_str(text);
        slot.role = role;
        slot.size_px = size_px;
        slot.max_width = max_width;
        slot.measured_width = measured_width;
        slot.clipped = clipped;
    } else {
        audits.push(TextDrawAudit {
            text: text.to_string(),
            role,
            size_px,
            max_width,
            measured_width,
            clipped,
        });
    }
    *audit_len += 1;
}

pub(super) fn draw_die_tile_fast(pixmap: &mut Pixmap, tile: Rect, fill: ColorU8, border: ColorU8) {
    if tile.w <= 2.0 || tile.h <= 2.0 {
        if let Some(r) = tiny_skia::Rect::from_xywh(tile.x, tile.y, tile.w, tile.h) {
            let mut paint = Paint::default();
            paint.set_color(to_color(fill));
            paint.anti_alias = false;
            pixmap.fill_rect(r, &paint, Transform::identity(), None);
        }
        return;
    }

    let mut fill_paint = Paint::default();
    fill_paint.set_color(to_color(fill));
    fill_paint.anti_alias = false;
    if let Some(inner) = tiny_skia::Rect::from_xywh(
        tile.x + 1.0,
        tile.y + 1.0,
        tile.w - 2.0,
        tile.h - 2.0,
    ) {
        pixmap.fill_rect(inner, &fill_paint, Transform::identity(), None);
    }

    let mut border_paint = Paint::default();
    border_paint.set_color(to_color(border));
    border_paint.anti_alias = false;
    let edges = [
        tiny_skia::Rect::from_xywh(tile.x, tile.y, tile.w, 1.0),
        tiny_skia::Rect::from_xywh(tile.x, tile.bottom() - 1.0, tile.w, 1.0),
        tiny_skia::Rect::from_xywh(tile.x, tile.y + 1.0, 1.0, tile.h - 2.0),
        tiny_skia::Rect::from_xywh(tile.right() - 1.0, tile.y + 1.0, 1.0, tile.h - 2.0),
    ];
    for edge in edges.into_iter().flatten() {
        pixmap.fill_rect(edge, &border_paint, Transform::identity(), None);
    }
}

pub(super) fn stroke_trace(pixmap: &mut Pixmap, path: &tiny_skia::Path, color: ColorU8, width: f32) {
    let mut paint = Paint::default();
    paint.set_color(to_color(color));
    paint.anti_alias = true;
    let stroke = Stroke {
        width,
        line_cap: LineCap::Round,
        line_join: LineJoin::Round,
        ..Stroke::default()
    };
    pixmap.stroke_path(path, &paint, &stroke, Transform::identity(), None);
}

pub(super) fn choose_die_columns(total_sms: u32, width: f32, height: f32) -> u32 {
    if total_sms <= 8 {
        return total_sms.max(1);
    }
    let aspect = (width / height.max(1.0)).clamp(1.0, 5.0);
    let ideal = ((total_sms as f32) * aspect).sqrt().round() as u32;
    ideal.clamp(6, total_sms.min(20))
}

pub(super) fn regime_label(r: coreweir::roofline::WorkloadRegime) -> &'static str {
    match r {
        coreweir::roofline::WorkloadRegime::ComputeBound => "Compute bound",
        coreweir::roofline::WorkloadRegime::TensorBound => "Tensor bound",
        coreweir::roofline::WorkloadRegime::MemoryBandwidthBound => "Memory BW bound",
        coreweir::roofline::WorkloadRegime::Mixed => "Mixed regime",
        coreweir::roofline::WorkloadRegime::Idle => "Idle",
    }
}

pub(super) fn write_bytes_short(out: &mut String, bytes: u64) {
    const MIB: f64 = 1024.0 * 1024.0;
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    let b = bytes as f64;
    if b >= GIB {
        let _ = write!(out, "{:.1} GiB", b / GIB);
    } else {
        let _ = write!(out, "{:.1} MiB", b / MIB);
    }
}

pub(super) fn fit_font_size(
    rasterizer: &crate::font::TextRasterizer,
    text: &str,
    preferred_px: f32,
    min_px: f32,
    max_width: f32,
) -> f32 {
    let mut sz = preferred_px;
    while sz > min_px {
        if rasterizer.measure_width(text, sz) <= max_width {
            return sz;
        }
        sz = (sz - 0.5).max(min_px);
    }
    min_px
}

pub(super) fn write_compact_gpu_name(
    out: &mut String,
    name: &str,
    rasterizer: &crate::font::TextRasterizer,
    size_px: f32,
    max_width: f32,
) {
    if rasterizer.measure_width(name, size_px) <= max_width {
        out.push_str(name);
        return;
    }
    let stripped = name
        .strip_prefix("NVIDIA GeForce ")
        .or_else(|| name.strip_prefix("NVIDIA "))
        .unwrap_or(name);
    if rasterizer.measure_width(stripped, size_px) <= max_width {
        out.push_str(stripped);
        return;
    }
    let no_laptop = stripped
        .strip_suffix(" Laptop GPU")
        .or_else(|| stripped.strip_suffix(" GPU"))
        .unwrap_or(stripped);
    if rasterizer.measure_width(no_laptop, size_px) <= max_width {
        out.push_str(no_laptop);
        return;
    }
    let ellipsis = "...";
    let ell_w = rasterizer.measure_width(ellipsis, size_px);
    let budget = (max_width - ell_w).max(0.0);
    let mut end = 0;
    for (idx, ch) in no_laptop.char_indices() {
        let cand_end = idx + ch.len_utf8();
        if rasterizer.measure_width(&no_laptop[..cand_end], size_px) <= budget {
            end = cand_end;
        } else {
            break;
        }
    }
    out.push_str(&no_laptop[..end]);
    if max_width >= ell_w {
        out.push_str(ellipsis);
    }
}

#[inline]
pub(super) fn yes_no(v: bool) -> &'static str {
    if v {
        "yes"
    } else {
        "no"
    }
}

const MAX_WRAP_SLOTS: usize = 6;

pub(super) fn wrap_text_ranges(
    rasterizer: &crate::font::TextRasterizer,
    text: &str,
    size_px: f32,
    max_width: f32,
    max_lines: usize,
) -> ([(usize, usize); MAX_WRAP_SLOTS], usize, bool) {
    let mut ranges = [(0_usize, 0_usize); MAX_WRAP_SLOTS];
    let cap = max_lines.clamp(1, MAX_WRAP_SLOTS);
    if text.is_empty() {
        return (ranges, 0, false);
    }

    let mut count = 0_usize;
    let mut start = 0_usize;
    while start < text.len() && count < cap {
        let rest = &text[start..];
        if rasterizer.measure_width(rest, size_px) <= max_width || count + 1 == cap {
            ranges[count] = (start, text.len());
            count += 1;
            start = text.len();
            break;
        }

        let mut last_ws: Option<usize> = None;
        let mut last_fit = 0_usize;
        for (idx, ch) in rest.char_indices() {
            let cand_end = idx + ch.len_utf8();
            let w = rasterizer.measure_width(&rest[..cand_end], size_px);
            if w <= max_width {
                last_fit = cand_end;
                if ch.is_whitespace() {
                    last_ws = Some(idx);
                }
            } else {
                break;
            }
        }

        let split_rel = match last_ws {
            Some(ws) if ws > 0 => ws,
            _ => {
                if last_fit > 0 {
                    last_fit
                } else {
                    rest.chars().next().map_or(rest.len(), char::len_utf8)
                }
            }
        };

        let line_end = start + split_rel;
        ranges[count] = (start, line_end);
        count += 1;

        let mut next_start = line_end;
        while next_start < text.len() {
            let Some(ch) = text[next_start..].chars().next() else {
                break;
            };
            if ch.is_whitespace() {
                next_start += ch.len_utf8();
            } else {
                break;
            }
        }
        start = next_start;
    }

    let truncated = start < text.len();
    (ranges, count, truncated)
}

#[allow(clippy::too_many_arguments)]
fn draw_wrapped_lines_audited(
    pixmap: &mut Pixmap,
    fonts: &mut FontBank,
    audits: &mut Vec<TextDrawAudit>,
    audit_len: &mut usize,
    role: FontRole,
    x: f32,
    y: f32,
    max_width: f32,
    size_px: f32,
    text: &str,
    color: ColorU8,
    max_lines: usize,
) -> f32 {
    let (ranges, count, truncated) = {
        let rasterizer = match role {
            FontRole::Ui => &fonts.ui,
            FontRole::Mono => &fonts.mono,
        };
        wrap_text_ranges(rasterizer, text, size_px, max_width, max_lines)
    };
    if count == 0 {
        return 0.0;
    }
    let line_step = size_px + 3.0;
    for (idx, &(s, e)) in ranges[..count].iter().enumerate() {
        let ly = y + (idx as f32) * line_step;
        let slice = &text[s..e];
        let rasterizer = match role {
            FontRole::Ui => &fonts.ui,
            FontRole::Mono => &fonts.mono,
        };
        let measured = rasterizer.measure_width(slice, size_px);
        let clipped = measured > max_width + 0.01 || (truncated && idx + 1 == count);
        record_text_audit(
            audits,
            audit_len,
            slice,
            role,
            size_px,
            max_width,
            measured,
            clipped,
        );
        rasterizer.draw_text_clipped(
            pixmap,
            x,
            ly,
            size_px,
            slice,
            color,
            max_width,
            &mut fonts.cache,
            role,
        );
    }
    (count as f32) * line_step
}
