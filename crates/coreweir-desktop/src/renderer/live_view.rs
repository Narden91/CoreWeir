//! Live view layout: left SM die map + telemetry sparkline, right guardrails + decision log.

use std::fmt::Write as _;

use tiny_skia::PathBuilder;

use coreweir::backend::DeviceCapabilities;

use crate::engine::DesktopSnapshot;
use crate::font::FontRole;
use crate::misuse::{MisuseSeverity, PowerTailorMode, ProbePolicy};
use crate::theme::{
    resolve_widget_style, rgba, WidgetTone, ACCENT_PRIMARY, BG_CANVAS, BG_ELEVATED,
    BORDER_HAIRLINE, KPI_STRIP_HEIGHT, RADIUS_CONTROL, SPACE_12, SPACE_16, SPACE_8, STATUS_AMBER,
    STATUS_AMBER_SUBTLE, STATUS_CRIMSON, STATUS_CRIMSON_SUBTLE, STATUS_CYAN, STATUS_CYAN_SUBTLE,
    TEXT_MUTED, TEXT_PRIMARY, TEXT_SECONDARY, TOP_BAR_HEIGHT,
};
use crate::ui_kit::{
    draw_control_chrome, draw_icon, fill_rounded_rect, stroke_rounded_rect, ControlId, NodeRole,
    Rect, ToolbarSlot, VectorIcon,
};

use super::primitives::{
    choose_die_columns, draw_die_tile_fast, fit_font_size, regime_label, stroke_trace,
    wrap_text_ranges, write_bytes_short,
};
use super::SoftwareRenderer;

impl SoftwareRenderer {
    // -------------------------------------------------------------------------
    // Live View (62% Left Die Map + Sparkline / 38% Right Guardrails + Log)
    // -------------------------------------------------------------------------

    pub(super) fn draw_live_view(
        &mut self,
        snapshot: &DesktopSnapshot,
        caps: &DeviceCapabilities,
        ui: &crate::ui_kit::UiState,
        vw: f32,
        vh: f32,
    ) {
        let top_y = TOP_BAR_HEIGHT + SPACE_12 + KPI_STRIP_HEIGHT + SPACE_12;
        let body_h = (vh - top_y - SPACE_16).max(160.0);
        let body_w = (vw - 2.0 * SPACE_16 - SPACE_16).max(200.0);
        let left_w = (body_w * 0.62).floor();
        let right_w = (body_w - left_w).max(120.0);

        let left_panel = Rect::new(SPACE_16, top_y, left_w, body_h);
        let right_panel = Rect::new(left_panel.right() + SPACE_16, top_y, right_w, body_h);

        self.draw_panel_shell(left_panel, "SM die map");
        self.draw_panel_shell(right_panel, "Policy & guardrails");

        self.draw_live_left_panel(snapshot, caps, ui, left_panel);
        self.draw_live_right_panel(snapshot, ui, right_panel);
    }

    fn draw_live_left_panel(
        &mut self,
        snapshot: &DesktopSnapshot,
        caps: &DeviceCapabilities,
        ui: &crate::ui_kit::UiState,
        panel: Rect,
    ) {
        let header_y = panel.y + SPACE_12;
        self.draw_text(
            FontRole::Ui,
            panel.x + SPACE_16,
            header_y + 4.0,
            14.5,
            "SM die map",
            TEXT_PRIMARY,
            120.0,
        );

        let regime_str = match snapshot.regime {
            Some(r) => regime_label(r),
            None => "Awaiting telemetry",
        };
        self.draw_text(
            FontRole::Ui,
            panel.x + 124.0,
            header_y + 5.0,
            12.0,
            regime_str,
            TEXT_SECONDARY,
            (panel.w - 280.0).max(60.0),
        );

        // Single Verify %smid action button
        let probe_btn_w = 124.0_f32;
        let probe_btn = Rect::new(
            panel.right() - SPACE_16 - probe_btn_w,
            header_y,
            probe_btn_w,
            28.0,
        );
        let probe_disabled = snapshot.probe_policy == ProbePolicy::PauseBusy;
        let probe_st = ui.resolve_state(ControlId::VerifySmid, probe_disabled);
        let probe_style = resolve_widget_style(WidgetTone::Secondary, probe_st);
        draw_control_chrome(
            &mut self.pixmap,
            probe_btn,
            RADIUS_CONTROL,
            probe_style,
            probe_st,
        );
        let probe_lbl = if probe_disabled {
            "Probe paused"
        } else {
            "Verify %smid"
        };
        self.draw_text(
            FontRole::Ui,
            probe_btn.x + 14.0,
            probe_btn.y + 7.0,
            12.0,
            probe_lbl,
            probe_style.fg,
            probe_btn.w - 20.0,
        );
        self.ui_tree.push_interactive(
            ControlId::VerifySmid,
            NodeRole::Button,
            ToolbarSlot::None,
            probe_lbl,
            probe_btn,
            probe_st,
        );

        // Dynamic N-tile SM die grid
        let die_top = header_y + 38.0;
        let spark_h = (panel.h * 0.34).clamp(110.0, 210.0);
        let die_h = (panel.bottom() - die_top - spark_h - SPACE_16 - 28.0).max(64.0);
        let die_area = Rect::new(
            panel.x + SPACE_16,
            die_top,
            panel.w - 2.0 * SPACE_16,
            die_h,
        );
        fill_rounded_rect(&mut self.pixmap, die_area, RADIUS_CONTROL, BG_CANVAS);
        stroke_rounded_rect(
            &mut self.pixmap,
            die_area,
            RADIUS_CONTROL,
            1.0,
            BORDER_HAIRLINE,
        );

        let total_sms = caps.total_compute_units;
        if total_sms == 0 {
            self.draw_text(
                FontRole::Ui,
                die_area.x + SPACE_12,
                die_area.y + SPACE_12,
                12.5,
                "SM count unavailable from driver/NVML",
                TEXT_MUTED,
                die_area.w - 24.0,
            );
        } else {
            let (urgent_sms, bg_sms, is_part) = match snapshot.active_profile.as_ref() {
                Some(p) if p.is_partitioned => (p.urgent_units, p.background_units, true),
                _ => (total_sms, 0, false),
            };

            let inner = die_area.inset(SPACE_8);
            let cols = choose_die_columns(total_sms, inner.w, inner.h);
            let rows = total_sms.div_ceil(cols);
            let gap = 4.0_f32;
            let tile_w = ((inner.w - gap * ((cols.saturating_sub(1)) as f32)) / cols as f32)
                .max(4.0);
            let tile_h = ((inner.h - gap * ((rows.saturating_sub(1)) as f32)) / rows as f32)
                .clamp(4.0, 44.0);

            let gpu_util = snapshot
                .latest_gpu
                .as_ref()
                .and_then(|g| g.gpu_util_pct)
                .unwrap_or(0);
            let probe = snapshot.last_smid_probe.as_ref();

            for sm_idx in 0..total_sms {
                let col = sm_idx % cols;
                let row = sm_idx / cols;
                let tx = inner.x + (col as f32) * (tile_w + gap);
                let ty = inner.y + (row as f32) * (tile_h + gap);
                let tile = Rect::new(tx, ty, tile_w, tile_h);

                let sm_i32 = sm_idx as i32;
                let in_urgent_probe =
                    probe.is_some_and(|p| p.urgent_smids.contains(&sm_i32));
                let in_bg_probe = probe.is_some_and(|p| p.bg_smids.contains(&sm_i32));

                let (fill, border) = if is_part {
                    if sm_idx < urgent_sms {
                        (
                            rgba(0x38, 0xBD, 0xF8, if in_urgent_probe { 0x88 } else { 0x52 }),
                            STATUS_CYAN,
                        )
                    } else if sm_idx < urgent_sms.saturating_add(bg_sms) {
                        (
                            rgba(0x10, 0xB9, 0x81, if in_bg_probe { 0x7A } else { 0x44 }),
                            ACCENT_PRIMARY,
                        )
                    } else {
                        (BG_ELEVATED, BORDER_HAIRLINE)
                    }
                } else if gpu_util > 15 {
                    (rgba(0x10, 0xB9, 0x81, 0x3A), rgba(0x10, 0xB9, 0x81, 0x99))
                } else {
                    (BG_ELEVATED, BORDER_HAIRLINE)
                };

                draw_die_tile_fast(&mut self.pixmap, tile, fill, border);
            }
        }

        // Compact legend / %smid line below die map
        let legend_y = die_area.bottom() + 6.0;
        let legend_max_w = panel.w - 2.0 * SPACE_16;
        self.frame_text_buf.clear();
        match snapshot.last_smid_probe.as_ref() {
            Some(p) => {
                let u_cnt = snapshot
                    .active_profile
                    .as_ref()
                    .map_or(total_sms, |pr| pr.urgent_units);
                let b_cnt = snapshot
                    .active_profile
                    .as_ref()
                    .map_or(0, |pr| if pr.is_partitioned { pr.background_units } else { 0 });
                let disj = if p.disjoint { "disjoint" } else { "shared" };
                let _ = write!(
                    &mut self.frame_text_buf,
                    "Urgent: {u_cnt} SM (cyan) · Bg: {b_cnt} SM (emerald) · %smid probe: {}u/{}b ({disj})",
                    p.urgent_smids.len(),
                    p.bg_smids.len(),
                );
                if self.fonts.mono.measure_width(&self.frame_text_buf, 11.5) > legend_max_w {
                    self.frame_text_buf.clear();
                    let _ = write!(
                        &mut self.frame_text_buf,
                        "Urgent: {u_cnt}u · Bg: {b_cnt}b · %smid: {}u/{}b ({disj})",
                        p.urgent_smids.len(),
                        p.bg_smids.len(),
                    );
                }
            }
            None => {
                let _ = write!(
                    &mut self.frame_text_buf,
                    "Cyan = urgent SMs · Emerald = background SMs · {total_sms} SMs total",
                );
                if self.fonts.mono.measure_width(&self.frame_text_buf, 11.5) > legend_max_w {
                    self.frame_text_buf.clear();
                    let _ = write!(
                        &mut self.frame_text_buf,
                        "Cyan = urgent · Emerald = background · {total_sms} SMs",
                    );
                }
            }
        }
        let leg_size = fit_font_size(
            &self.fonts.mono,
            &self.frame_text_buf,
            11.5,
            10.0,
            legend_max_w,
        );
        self.draw_frame_buf(
            FontRole::Mono,
            panel.x + SPACE_16,
            legend_y,
            leg_size,
            TEXT_SECONDARY,
            legend_max_w,
        );

        // 240-sample dual-trace sparkline
        let spark_rect = Rect::new(
            panel.x + SPACE_16,
            panel.bottom() - SPACE_12 - spark_h,
            panel.w - 2.0 * SPACE_16,
            spark_h,
        );
        self.draw_sparkline(snapshot, spark_rect);
    }

    fn draw_sparkline(&mut self, snapshot: &DesktopSnapshot, rect: Rect) {
        fill_rounded_rect(&mut self.pixmap, rect, RADIUS_CONTROL, BG_CANVAS);
        stroke_rounded_rect(&mut self.pixmap, rect, RADIUS_CONTROL, 1.0, BORDER_HAIRLINE);

        self.frame_text_buf.clear();
        let _ = write!(
            &mut self.frame_text_buf,
            "Telemetry history ({}/{})",
            snapshot.history.len(),
            snapshot.history.cap()
        );
        self.draw_frame_buf(
            FontRole::Ui,
            rect.x + SPACE_12,
            rect.y + 8.0,
            12.0,
            TEXT_SECONDARY,
            (rect.w - 156.0).max(120.0),
        );
        self.draw_text(
            FontRole::Mono,
            rect.right() - 128.0,
            rect.y + 8.0,
            11.5,
            "GPU %",
            ACCENT_PRIMARY,
            56.0,
        );
        self.draw_text(
            FontRole::Mono,
            rect.right() - 64.0,
            rect.y + 8.0,
            11.5,
            "Mem %",
            STATUS_CYAN,
            56.0,
        );

        let plot = Rect::new(
            rect.x + SPACE_12,
            rect.y + 28.0,
            (rect.w - 2.0 * SPACE_12).max(20.0),
            (rect.h - 38.0).max(20.0),
        );

        // Subtle 25/50/75% reference hairlines
        for frac in [0.25_f32, 0.50, 0.75] {
            let gy = plot.y + plot.h * frac;
            fill_rounded_rect(
                &mut self.pixmap,
                Rect::new(plot.x, gy, plot.w, 1.0),
                0.0,
                rgba(0xFF, 0xFF, 0xFF, 0x0C),
            );
        }

        let n = snapshot.history.len();
        if n < 2 {
            self.draw_text(
                FontRole::Ui,
                plot.x + 4.0,
                plot.y + plot.h * 0.4,
                12.0,
                "Collecting live samples...",
                TEXT_MUTED,
                plot.w - 8.0,
            );
            return;
        }

        let max_samples = snapshot.history.cap().max(2);
        let x_step = plot.w / (max_samples - 1) as f32;
        let x_start = plot.right() - ((n - 1) as f32) * x_step;

        let mut gpu_pb = PathBuilder::new();
        let mut gpu_started = false;
        let mut mem_pb = PathBuilder::new();
        let mut mem_started = false;

        for (i, sample) in snapshot.history.iter().enumerate() {
            let px = x_start + (i as f32) * x_step;
            if let Some(g) = sample.gpu_util_pct {
                let py = plot.bottom() - (g.min(100) as f32 / 100.0) * plot.h;
                if !gpu_started {
                    gpu_pb.move_to(px, py);
                    gpu_started = true;
                } else {
                    gpu_pb.line_to(px, py);
                }
            }
            if let Some(m) = sample.mem_util_pct {
                let py = plot.bottom() - (m.min(100) as f32 / 100.0) * plot.h;
                if !mem_started {
                    mem_pb.move_to(px, py);
                    mem_started = true;
                } else {
                    mem_pb.line_to(px, py);
                }
            }
        }

        if let Some(path) = mem_pb.finish() {
            stroke_trace(&mut self.pixmap, &path, STATUS_CYAN, 1.5);
        }
        if let Some(path) = gpu_pb.finish() {
            stroke_trace(&mut self.pixmap, &path, ACCENT_PRIMARY, 1.75);
        }
    }

    fn draw_live_right_panel(
        &mut self,
        snapshot: &DesktopSnapshot,
        ui: &crate::ui_kit::UiState,
        panel: Rect,
    ) {
        let mut cy = panel.y + SPACE_12;
        self.draw_text(
            FontRole::Ui,
            panel.x + SPACE_16,
            cy + 4.0,
            14.5,
            "Policy & guardrails",
            TEXT_PRIMARY,
            panel.w - 32.0,
        );
        cy += 30.0;

        // Power Tailor status / Auto-Cap restore notice
        let notice_max_w = (panel.w - 32.0 - 2.0 * SPACE_8).max(80.0);
        let (notice_bg, notice_border, notice_fg, notice_text) = match snapshot.power_tailor_mode {
            PowerTailorMode::AutoCap => (
                STATUS_AMBER_SUBTLE,
                STATUS_AMBER,
                TEXT_PRIMARY,
                snapshot.power_tailor_notice.as_deref().unwrap_or(
                    "Auto-Cap active: baseline limit restores on normal exit/window close; SIGKILL/crash skips Drop",
                ),
            ),
            PowerTailorMode::Advisory => (
                STATUS_CYAN_SUBTLE,
                STATUS_CYAN,
                TEXT_PRIMARY,
                snapshot
                    .power_tailor_notice
                    .as_deref()
                    .unwrap_or("Advisory mode: power cap recommendations read-only"),
            ),
            PowerTailorMode::Off => (
                BG_CANVAS,
                BORDER_HAIRLINE,
                TEXT_SECONDARY,
                "Power Tailor off (hardware power limit untouched)",
            ),
        };
        let (_, notice_lines, _) =
            wrap_text_ranges(&self.fonts.ui, notice_text, 11.5, notice_max_w, 4);
        let notice_h = (14.0 + (notice_lines.max(1) as f32) * (11.5 + 3.0)).max(34.0);
        let notice_rect = Rect::new(panel.x + SPACE_16, cy, panel.w - 32.0, notice_h);
        fill_rounded_rect(&mut self.pixmap, notice_rect, RADIUS_CONTROL, notice_bg);
        stroke_rounded_rect(
            &mut self.pixmap,
            notice_rect,
            RADIUS_CONTROL,
            1.0,
            notice_border,
        );
        self.draw_wrapped_text(
            FontRole::Ui,
            notice_rect.x + SPACE_8,
            notice_rect.y + 7.0,
            notice_max_w,
            11.5,
            notice_text,
            notice_fg,
            4,
        );
        cy = notice_rect.bottom() + SPACE_8;

        // 5-signal Misuse Alerts (bounded height so Measured Savings + Decision Log always fit)
        let max_alerts_bottom = panel.y + panel.h * 0.36;
        if snapshot.alerts.is_empty() {
            let ok_rect = Rect::new(panel.x + SPACE_16, cy, panel.w - 32.0, 34.0);
            if ok_rect.bottom() <= max_alerts_bottom {
                fill_rounded_rect(&mut self.pixmap, ok_rect, RADIUS_CONTROL, BG_CANVAS);
                stroke_rounded_rect(
                    &mut self.pixmap,
                    ok_rect,
                    RADIUS_CONTROL,
                    1.0,
                    BORDER_HAIRLINE,
                );
                draw_icon(
                    &mut self.pixmap,
                    VectorIcon::Shield,
                    Rect::new(ok_rect.x + 8.0, ok_rect.y + 9.0, 15.0, 15.0),
                    ACCENT_PRIMARY,
                );
                self.draw_text(
                    FontRole::Ui,
                    ok_rect.x + 28.0,
                    ok_rect.y + 10.0,
                    12.0,
                    "No active GPU misuse signals",
                    TEXT_SECONDARY,
                    ok_rect.w - 36.0,
                );
                cy = ok_rect.bottom() + SPACE_8;
            }
        } else {
            for alert in &snapshot.alerts {
                let alert_w = panel.w - 32.0;
                let alert_text_w = (alert_w - 34.0).max(60.0);
                let (_, t_lines, _) =
                    wrap_text_ranges(&self.fonts.ui, &alert.title, 12.0, alert_text_w, 2);
                let (_, d_lines, _) =
                    wrap_text_ranges(&self.fonts.ui, &alert.detail, 11.0, alert_text_w, 2);
                let title_h = (t_lines as f32) * (12.0 + 3.0);
                let detail_h = (d_lines as f32) * (11.0 + 3.0);
                let row_h = (12.0 + title_h + 2.0 + detail_h).max(42.0);
                let row = Rect::new(panel.x + SPACE_16, cy, alert_w, row_h);
                if row.bottom() > max_alerts_bottom {
                    break;
                }
                let (bg, border, icon_col) = match alert.severity {
                    MisuseSeverity::Critical => {
                        (STATUS_CRIMSON_SUBTLE, STATUS_CRIMSON, STATUS_CRIMSON)
                    }
                    MisuseSeverity::Warning | MisuseSeverity::Info => {
                        (STATUS_AMBER_SUBTLE, STATUS_AMBER, STATUS_AMBER)
                    }
                };
                fill_rounded_rect(&mut self.pixmap, row, RADIUS_CONTROL, bg);
                stroke_rounded_rect(&mut self.pixmap, row, RADIUS_CONTROL, 1.0, border);
                draw_icon(
                    &mut self.pixmap,
                    VectorIcon::Alert,
                    Rect::new(row.x + 8.0, row.y + 7.0, 14.0, 14.0),
                    icon_col,
                );
                let th = self.draw_wrapped_text(
                    FontRole::Ui,
                    row.x + 26.0,
                    row.y + 6.0,
                    alert_text_w,
                    12.0,
                    &alert.title,
                    TEXT_PRIMARY,
                    2,
                );
                self.draw_wrapped_text(
                    FontRole::Ui,
                    row.x + 26.0,
                    row.y + 6.0 + th + 2.0,
                    alert_text_w,
                    11.0,
                    &alert.detail,
                    TEXT_SECONDARY,
                    2,
                );
                cy = row.bottom() + 6.0;
            }
        }

        // Divider + Measured savings header + Measure savings CTA button
        let sav_div_y = cy + 2.0;
        fill_rounded_rect(
            &mut self.pixmap,
            Rect::new(panel.x + SPACE_16, sav_div_y, panel.w - 32.0, 1.0),
            0.0,
            BORDER_HAIRLINE,
        );

        let btn_row_y = sav_div_y + SPACE_8;
        let check_w = 136.0_f32;
        let sav_hdr_max_w = (panel.w - 32.0 - check_w - SPACE_8).max(80.0);
        let sav_hdr_size = fit_font_size(
            &self.fonts.ui,
            "Measured savings",
            13.5,
            11.0,
            sav_hdr_max_w,
        );
        self.draw_text(
            FontRole::Ui,
            panel.x + SPACE_16,
            btn_row_y + 5.0,
            sav_hdr_size,
            "Measured savings",
            TEXT_PRIMARY,
            sav_hdr_max_w,
        );

        let check_btn = Rect::new(
            panel.right() - SPACE_16 - check_w,
            btn_row_y,
            check_w,
            28.0,
        );
        let check_st = ui.resolve_state(ControlId::RunIntegrityCheck, false);
        let check_style = resolve_widget_style(WidgetTone::Secondary, check_st);
        draw_control_chrome(
            &mut self.pixmap,
            check_btn,
            RADIUS_CONTROL,
            check_style,
            check_st,
        );
        let check_lbl = "Measure savings";
        let check_lbl_size = fit_font_size(
            &self.fonts.ui,
            check_lbl,
            12.0,
            10.0,
            check_btn.w - 14.0,
        );
        let check_text_w = self.fonts.ui.measure_width(check_lbl, check_lbl_size);
        let check_lx = check_btn.x + ((check_btn.w - check_text_w) * 0.5).max(7.0);
        self.draw_text(
            FontRole::Ui,
            check_lx,
            check_btn.y + 7.0,
            check_lbl_size,
            check_lbl,
            check_style.fg,
            check_btn.w - 14.0,
        );
        self.ui_tree.push_interactive(
            ControlId::RunIntegrityCheck,
            NodeRole::Button,
            ToolbarSlot::None,
            check_lbl,
            check_btn,
            check_st,
        );

        let mut ly = check_btn.bottom() + SPACE_8;

        // Compact 3-row Measured Savings card (real A/B latency, efficiency/power, VRAM/CRC)
        let sav_card_h = 74.0_f32;
        let sav_card = Rect::new(panel.x + SPACE_16, ly, panel.w - 32.0, sav_card_h);
        if sav_card.bottom() <= panel.bottom() - SPACE_8 {
            let ab_opt = snapshot
                .savings
                .last_ab
                .as_ref()
                .or_else(|| snapshot.last_continuity.as_ref().and_then(|c| c.savings.as_ref()));
            let crc_ok = snapshot
                .last_continuity
                .as_ref()
                .map_or(true, |c| c.output_crc_verified && !c.stalled);

            let (card_bg, card_border) = match ab_opt {
                Some(_) if !crc_ok => (STATUS_CRIMSON_SUBTLE, STATUS_CRIMSON),
                Some(ab) if ab.p99_latency_saved_pct > 0.0 => {
                    (rgba(0x10, 0xB9, 0x81, 0x16), ACCENT_PRIMARY)
                }
                Some(_) => (STATUS_AMBER_SUBTLE, STATUS_AMBER),
                None if snapshot
                    .savings
                    .active_power_cap_delta_w
                    .is_some_and(|w| w > 0.1) =>
                {
                    (rgba(0x10, 0xB9, 0x81, 0x14), ACCENT_PRIMARY)
                }
                None => (BG_CANVAS, BORDER_HAIRLINE),
            };
            fill_rounded_rect(&mut self.pixmap, sav_card, RADIUS_CONTROL, card_bg);
            stroke_rounded_rect(&mut self.pixmap, sav_card, RADIUS_CONTROL, 1.0, card_border);

            let row_max_w = (sav_card.w - 2.0 * SPACE_8).max(80.0);

            // Row 1: Paired A/B urgent p99 tail-latency saving & SM isolation
            self.frame_text_buf.clear();
            let row1_color = match ab_opt {
                Some(ab) => {
                    let disj = if ab.smid_disjoint_verified {
                        "disjoint"
                    } else {
                        "shared"
                    };
                    if ab.p99_latency_saved_pct >= 0.0 {
                        let _ = write!(
                            &mut self.frame_text_buf,
                            "p99 {:.2}->{:.2}ms (-{:.0}%) · {}u/{}b {disj}",
                            ab.baseline_urgent_p99_ms,
                            ab.optimized_urgent_p99_ms,
                            ab.p99_latency_saved_pct,
                            ab.urgent_sms_isolated,
                            ab.background_sms_isolated,
                        );
                        if self.fonts.mono.measure_width(&self.frame_text_buf, 9.0) > row_max_w {
                            self.frame_text_buf.clear();
                            let _ = write!(
                                &mut self.frame_text_buf,
                                "p99 {:.2}->{:.2}ms (-{:.0}%) {}u/{}b",
                                ab.baseline_urgent_p99_ms,
                                ab.optimized_urgent_p99_ms,
                                ab.p99_latency_saved_pct,
                                ab.urgent_sms_isolated,
                                ab.background_sms_isolated,
                            );
                        }
                        ACCENT_PRIMARY
                    } else {
                        let _ = write!(
                            &mut self.frame_text_buf,
                            "p99 {:.2}->{:.2}ms (+{:.0}%) · unpart better",
                            ab.baseline_urgent_p99_ms,
                            ab.optimized_urgent_p99_ms,
                            -ab.p99_latency_saved_pct,
                        );
                        if self.fonts.mono.measure_width(&self.frame_text_buf, 9.0) > row_max_w {
                            self.frame_text_buf.clear();
                            let _ = write!(
                                &mut self.frame_text_buf,
                                "p99 {:.2}->{:.2}ms (+{:.0}%)",
                                ab.baseline_urgent_p99_ms,
                                ab.optimized_urgent_p99_ms,
                                -ab.p99_latency_saved_pct,
                            );
                        }
                        STATUS_AMBER
                    }
                }
                None => {
                    if let Some(rep) = snapshot.last_continuity.as_ref() {
                        let crc_s = if rep.output_crc_verified { "ok" } else { "fail" };
                        let _ = write!(
                            &mut self.frame_text_buf,
                            "p50 {:.2}ms p99 {:.2}ms · {} sw · CRC {crc_s}",
                            rep.urgent_p50_ms, rep.urgent_p99_ms, rep.switch_count,
                        );
                        TEXT_PRIMARY
                    } else {
                        self.frame_text_buf
                            .push_str("Click Measure savings for live A/B SM check");
                        if self.fonts.mono.measure_width(&self.frame_text_buf, 9.0) > row_max_w {
                            self.frame_text_buf.clear();
                            self.frame_text_buf.push_str("Run Measure savings for A/B check");
                        }
                        TEXT_SECONDARY
                    }
                }
            };
            let r1_sz = fit_font_size(
                &self.fonts.mono,
                &self.frame_text_buf,
                11.5,
                9.0,
                row_max_w,
            );
            self.draw_frame_buf(
                FontRole::Mono,
                sav_card.x + SPACE_8,
                sav_card.y + 8.0,
                r1_sz,
                row1_color,
                row_max_w,
            );

            // Row 2: Energy efficiency (eta_CW) & live Power Tailor cap savings
            self.frame_text_buf.clear();
            self.aux_text_buf.clear();
            match snapshot.power_tailor_mode {
                PowerTailorMode::AutoCap => {
                    if let Some(dw) = snapshot.savings.active_power_cap_delta_w {
                        let _ = write!(
                            &mut self.aux_text_buf,
                            "Cap -{dw:.1}W ({:.2}Wh)",
                            snapshot.savings.cumulative_power_cap_saved_wh
                        );
                    } else {
                        self.aux_text_buf.push_str("Auto-Cap active");
                    }
                }
                PowerTailorMode::Advisory => {
                    if let Some(dw) = snapshot.savings.advisory_power_cap_delta_w {
                        let _ = write!(&mut self.aux_text_buf, "Adv -{dw:.1}W");
                    } else {
                        self.aux_text_buf.push_str("Pwr Advisory");
                    }
                }
                PowerTailorMode::Off => {
                    if let Some((bp, op)) =
                        ab_opt.and_then(|ab| ab.baseline_power_w.zip(ab.optimized_power_w))
                    {
                        let delta_w = op - bp;
                        let _ = write!(&mut self.aux_text_buf, "{delta_w:+.1}W");
                    } else {
                        self.aux_text_buf.push_str("Pwr Off");
                    }
                }
            }
            match ab_opt {
                Some(ab) => {
                    match (ab.baseline_eta_cw, ab.optimized_eta_cw, ab.energy_per_op_saved_pct) {
                        (Some(be), Some(oe), Some(esav)) => {
                            if esav >= 0.0 {
                                let _ = write!(
                                    &mut self.frame_text_buf,
                                    "Eff {be:.1}->{oe:.1} U/J (-{esav:.0}% E/op) · {}",
                                    self.aux_text_buf
                                );
                            } else {
                                let _ = write!(
                                    &mut self.frame_text_buf,
                                    "Eff {be:.1}->{oe:.1} U/J (+{:.0}% E/op) · {}",
                                    -esav, self.aux_text_buf
                                );
                            }
                            if self.fonts.mono.measure_width(&self.frame_text_buf, 9.0) > row_max_w
                            {
                                self.frame_text_buf.clear();
                                if esav >= 0.0 {
                                    let _ = write!(
                                        &mut self.frame_text_buf,
                                        "Eff -{esav:.0}% E/op · {}",
                                        self.aux_text_buf
                                    );
                                } else {
                                    let _ = write!(
                                        &mut self.frame_text_buf,
                                        "Eff +{:.0}% E/op · {}",
                                        -esav, self.aux_text_buf
                                    );
                                }
                            }
                        }
                        _ => {
                            let _ = write!(
                                &mut self.frame_text_buf,
                                "SLA {:.0}%->{:.0}% · {}",
                                ab.baseline_sla_pct, ab.optimized_sla_pct, self.aux_text_buf
                            );
                        }
                    }
                }
                None => match snapshot.power_tailor_mode {
                    PowerTailorMode::AutoCap => {
                        if let (Some(dw), Some(pct)) = (
                            snapshot.savings.active_power_cap_delta_w,
                            snapshot.savings.active_power_cap_delta_pct,
                        ) {
                            let _ = write!(
                                &mut self.frame_text_buf,
                                "Power cap: -{dw:.1}W (-{pct:.0}%) · {:.2}Wh saved",
                                snapshot.savings.cumulative_power_cap_saved_wh
                            );
                            if self.fonts.mono.measure_width(&self.frame_text_buf, 9.0) > row_max_w
                            {
                                self.frame_text_buf.clear();
                                let _ = write!(
                                    &mut self.frame_text_buf,
                                    "Cap -{dw:.1}W (-{pct:.0}%) · {:.2}Wh",
                                    snapshot.savings.cumulative_power_cap_saved_wh
                                );
                            }
                        } else {
                            self.frame_text_buf
                                .push_str("Power Tailor: Auto-Cap active (at nominal)");
                        }
                    }
                    PowerTailorMode::Advisory => {
                        if let Some(dw) = snapshot.savings.advisory_power_cap_delta_w {
                            let _ = write!(
                                &mut self.frame_text_buf,
                                "Power cap: Advisory -{dw:.1}W est. (read-only)"
                            );
                            if self.fonts.mono.measure_width(&self.frame_text_buf, 9.0) > row_max_w
                            {
                                self.frame_text_buf.clear();
                                let _ = write!(
                                    &mut self.frame_text_buf,
                                    "Power: Advisory -{dw:.1}W est."
                                );
                            }
                        } else {
                            self.frame_text_buf.push_str("Power Tailor: Advisory (read-only)");
                        }
                    }
                    PowerTailorMode::Off => {
                        self.frame_text_buf.push_str("Power cap: Off (enable to trim TDP)");
                        if self.fonts.mono.measure_width(&self.frame_text_buf, 9.0) > row_max_w {
                            self.frame_text_buf.clear();
                            self.frame_text_buf.push_str("Power cap: Off");
                        }
                    }
                },
            }
            let r2_sz = fit_font_size(
                &self.fonts.mono,
                &self.frame_text_buf,
                11.0,
                9.0,
                row_max_w,
            );
            self.draw_frame_buf(
                FontRole::Mono,
                sav_card.x + SPACE_8,
                sav_card.y + 30.0,
                r2_sz,
                TEXT_PRIMARY,
                row_max_w,
            );

            // Row 3: App GPU VRAM overhead (0 MiB idle + reclaimed) & BG retention / CRC
            self.frame_text_buf.clear();
            self.frame_text_buf.push_str("UI VRAM ");
            match snapshot.savings.app_gpu_vram_bytes {
                Some(0) => self.frame_text_buf.push_str("0 MiB"),
                Some(b) => write_bytes_short(&mut self.frame_text_buf, b),
                None => self.frame_text_buf.push_str("N/A"),
            }
            if let Some(rec_b) = snapshot.savings.lazy_cuda_vram_reclaimed_bytes {
                self.frame_text_buf.push_str(" (+");
                write_bytes_short(&mut self.frame_text_buf, rec_b);
                self.frame_text_buf.push_str(" freed)");
            }
            if let Some(ab) = ab_opt {
                if let Some(bg_ret) = ab.bg_throughput_retained_pct {
                    let _ = write!(&mut self.frame_text_buf, " · BG {bg_ret:.0}%");
                }
                let crc_s = if crc_ok { "CRC ok" } else { "CRC fail" };
                let _ = write!(&mut self.frame_text_buf, " · {crc_s}");
            } else {
                self.frame_text_buf.push_str(" · lazy CUDA idle");
            }
            if self.fonts.mono.measure_width(&self.frame_text_buf, 9.0) > row_max_w {
                self.frame_text_buf.clear();
                self.frame_text_buf.push_str("UI VRAM ");
                match snapshot.savings.app_gpu_vram_bytes {
                    Some(0) => self.frame_text_buf.push_str("0 MiB"),
                    Some(b) => write_bytes_short(&mut self.frame_text_buf, b),
                    None => self.frame_text_buf.push_str("N/A"),
                }
                if let Some(ab) = ab_opt {
                    if let Some(bg_ret) = ab.bg_throughput_retained_pct {
                        let _ = write!(&mut self.frame_text_buf, " · BG {bg_ret:.0}%");
                    }
                    let crc_s = if crc_ok { "ok" } else { "fail" };
                    let _ = write!(&mut self.frame_text_buf, " · CRC {crc_s}");
                } else {
                    self.frame_text_buf.push_str(" · lazy CUDA");
                }
            }
            let r3_sz = fit_font_size(
                &self.fonts.mono,
                &self.frame_text_buf,
                11.0,
                9.0,
                row_max_w,
            );
            self.draw_frame_buf(
                FontRole::Mono,
                sav_card.x + SPACE_8,
                sav_card.y + 51.0,
                r3_sz,
                TEXT_SECONDARY,
                row_max_w,
            );

            ly = sav_card.bottom() + SPACE_8;
        }

        // Decision log heading
        self.draw_text(
            FontRole::Ui,
            panel.x + SPACE_16,
            ly,
            12.5,
            "Decision log",
            TEXT_SECONDARY,
            panel.w - 32.0,
        );
        ly += 19.0;

        let log_area = Rect::new(
            panel.x + SPACE_16,
            ly,
            panel.w - 32.0,
            (panel.bottom() - SPACE_12 - ly).max(0.0),
        );
        if log_area.h < 22.0 {
            return;
        }
        fill_rounded_rect(&mut self.pixmap, log_area, RADIUS_CONTROL, BG_CANVAS);
        stroke_rounded_rect(
            &mut self.pixmap,
            log_area,
            RADIUS_CONTROL,
            1.0,
            BORDER_HAIRLINE,
        );

        if snapshot.decisions.is_empty() {
            self.draw_text(
                FontRole::Ui,
                log_area.x + SPACE_8,
                log_area.y + SPACE_8,
                12.0,
                "No partition transitions recorded yet.",
                TEXT_MUTED,
                log_area.w - 2.0 * SPACE_8,
            );
            return;
        }

        let mut ry = log_area.y + SPACE_8;
        let log_text_w = (log_area.w - 2.0 * SPACE_8).max(40.0);
        for entry in snapshot.decisions.iter().rev() {
            self.frame_text_buf.clear();
            let _ = write!(
                &mut self.frame_text_buf,
                "#{} [{}] {} - {}",
                entry.seq, entry.profile_label, entry.action, entry.reason
            );
            let (_, line_cnt, _) =
                wrap_text_ranges(&self.fonts.mono, &self.frame_text_buf, 11.0, log_text_w, 3);
            let needed_h = (line_cnt.max(1) as f32) * (11.0 + 3.0);
            if ry + needed_h > log_area.bottom() - 4.0 {
                break;
            }
            let drawn_h = self.draw_wrapped_frame_buf(
                FontRole::Mono,
                log_area.x + SPACE_8,
                ry,
                log_text_w,
                11.0,
                TEXT_SECONDARY,
                3,
            );
            ry += drawn_h + 4.0;
        }
    }

}
