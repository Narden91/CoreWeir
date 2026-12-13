//! Zero-churn `tiny-skia` software renderer producing `Pixmap` frames, PNG exports,
//! and laid-out `UiTree` hit-testing metadata across Live, Processes, Diagnostics, and Unsupported views.

mod live_view;
mod primitives;
mod secondary_views;

use std::fmt::Write as _;
use std::path::Path;

use tiny_skia::{IntSize, Pixmap};

use coreweir::backend::{DeviceCapabilities, PartitionCapability};

use crate::engine::{DesktopSnapshot, GpuAvailability, OptimizerMode, TargetSmChoice};
use crate::font::{FontBank, FontRole};
use crate::misuse::{MisuseSeverity, PowerTailorMode};
use crate::theme::{
    nested_radius, resolve_widget_style, to_color, WidgetTone, ACCENT_PRIMARY, BG_CANVAS,
    BG_SURFACE, BORDER_HAIRLINE, KPI_STRIP_HEIGHT, RADIUS_CONTROL, RADIUS_PANEL, SPACE_12,
    SPACE_16, SPACE_8, STATUS_AMBER, STATUS_CRIMSON, STATUS_CYAN, TEXT_MUTED, TEXT_PRIMARY,
    TEXT_SECONDARY, TOP_BAR_HEIGHT,
};
use crate::ui_kit::{
    draw_control_chrome, draw_icon, fill_circle, fill_rounded_rect, stroke_rounded_rect, AppView,
    ControlId, NodeRole, Rect, ToolbarSlot, UiState, UiTree, VectorIcon,
};

use primitives::{fit_font_size, write_bytes_short, write_compact_gpu_name};

/// Recorded text draw measurement used to verify zero unintended clipping across viewports and fonts.
#[derive(Debug, Clone, PartialEq)]
pub struct TextDrawAudit {
    pub text: String,
    pub role: FontRole,
    pub size_px: f32,
    pub max_width: f32,
    pub measured_width: f32,
    pub clipped: bool,
}

/// Rendered CPU framebuffer slice paired with its interactive [`UiTree`].
pub struct RenderedFrame<'a> {
    pixmap: &'a Pixmap,
    ui_tree: &'a UiTree,
    text_audits: &'a [TextDrawAudit],
}

impl<'a> RenderedFrame<'a> {
    /// Premultiplied RGBA8888 pixel buffer (`width * height * 4` bytes).
    #[inline]
    #[must_use]
    pub fn pixels(&self) -> &[u8] {
        self.pixmap.data()
    }

    /// Framebuffer width in pixels.
    #[inline]
    #[must_use]
    pub fn width(&self) -> u32 {
        self.pixmap.width()
    }

    /// Framebuffer height in pixels.
    #[inline]
    #[must_use]
    pub fn height(&self) -> u32 {
        self.pixmap.height()
    }

    /// Interactive layout tree for hit-testing, focus traversal, and structural audits.
    #[inline]
    #[must_use]
    pub fn ui_tree(&self) -> &UiTree {
        self.ui_tree
    }

    /// Text measurements recorded while rendering this frame.
    #[inline]
    #[must_use]
    pub fn text_audits(&self) -> &[TextDrawAudit] {
        self.text_audits
    }

    /// Encodes the rendered frame to a PNG file on disk.
    pub fn save_png(&self, path: impl AsRef<Path>) -> Result<(), String> {
        self.pixmap
            .save_png(path)
            .map_err(|e| format!("Failed to save PNG: {e}"))
    }
}

/// Reusable CPU `tiny-skia` renderer with zero per-frame `Pixmap` or string-buffer churn.
pub struct SoftwareRenderer {
    pub(super) pixmap: Pixmap,
    pub(super) fonts: FontBank,
    pub(super) ui_tree: UiTree,
    pub(super) frame_text_buf: String,
    pub(super) aux_text_buf: String,
    pub(super) text_audits: Vec<TextDrawAudit>,
    pub(super) text_audit_len: usize,
    pub(super) has_rendered: bool,
}

impl Default for SoftwareRenderer {
    fn default() -> Self {
        Self::new()
    }
}

impl SoftwareRenderer {
    /// Creates a new [`SoftwareRenderer`] probing OS system fonts (with `Bitmap8x14` fallback).
    #[must_use]
    pub fn new() -> Self {
        Self::with_fonts(FontBank::probe_system())
    }

    /// Creates a renderer using only the deterministic `Bitmap8x14` rasterizer.
    #[must_use]
    pub fn with_bitmap_fallback() -> Self {
        Self::with_fonts(FontBank::bitmap_only())
    }

    /// Creates a renderer with an explicit [`FontBank`].
    #[must_use]
    pub fn with_fonts(fonts: FontBank) -> Self {
        let mut pixmap = Pixmap::new(1280, 800).expect("1280x800 pixmap");
        pixmap.fill(to_color(BG_CANVAS));
        Self {
            pixmap,
            fonts,
            ui_tree: UiTree::new(),
            frame_text_buf: String::with_capacity(256),
            aux_text_buf: String::with_capacity(128),
            text_audits: Vec::with_capacity(96),
            text_audit_len: 0,
            has_rendered: false,
        }
    }

    /// Most recently rendered [`UiTree`].
    #[inline]
    #[must_use]
    pub fn ui_tree(&self) -> &UiTree {
        &self.ui_tree
    }

    /// Most recently rendered [`RenderedFrame`] without re-rasterizing.
    #[inline]
    #[must_use]
    pub fn last_frame(&self) -> RenderedFrame<'_> {
        RenderedFrame {
            pixmap: &self.pixmap,
            ui_tree: &self.ui_tree,
            text_audits: &self.text_audits[..self.text_audit_len],
        }
    }

    /// Saves the most recently rendered `Pixmap` to a PNG file on disk.
    pub fn save_last_png(&self, path: impl AsRef<Path>) -> Result<(), String> {
        if !self.has_rendered {
            return Err("No rendered frame available to save".to_string());
        }
        self.pixmap
            .save_png(path)
            .map_err(|e| format!("Failed to save PNG: {e}"))
    }

    /// Current glyph coverage cache entry count (always `<= 512`).
    #[inline]
    #[must_use]
    pub fn glyph_cache_len(&self) -> usize {
        self.fonts.cache.len()
    }

    /// Renders `snapshot` + `ui` at `(width, height)`, reallocating `Pixmap` only on resize.
    pub fn render(
        &mut self,
        snapshot: &DesktopSnapshot,
        ui: &UiState,
        width: u32,
        height: u32,
    ) -> Result<RenderedFrame<'_>, String> {
        if width == 0 || height == 0 {
            return Err("Viewport dimensions must be non-zero".to_string());
        }
        if self.pixmap.width() != width || self.pixmap.height() != height {
            let needed = (width as usize)
                .checked_mul(height as usize)
                .and_then(|px| px.checked_mul(4))
                .ok_or_else(|| format!("Viewport {width}x{height} overflows pixel buffer"))?;
            let size = IntSize::from_wh(width, height)
                .ok_or_else(|| format!("Invalid viewport dimensions {width}x{height}"))?;
            let placeholder = Pixmap::new(1, 1)
                .ok_or_else(|| "Failed to allocate placeholder Pixmap".to_string())?;
            let mut buf = std::mem::replace(&mut self.pixmap, placeholder).take();
            if buf.capacity() < needed {
                buf.reserve_exact(needed - buf.len());
            }
            buf.resize(needed, 0);
            self.pixmap = Pixmap::from_vec(buf, size)
                .ok_or_else(|| format!("Failed to allocate {width}x{height} Pixmap"))?;
        }

        self.pixmap.fill(to_color(BG_CANVAS));
        self.ui_tree.clear();
        self.text_audit_len = 0;

        let vw = width as f32;
        let vh = height as f32;

        self.draw_top_bar(snapshot, ui, vw);

        match (&snapshot.availability, ui.view) {
            (GpuAvailability::Unavailable(diag), AppView::Live) => {
                self.draw_unsupported_view(diag, vw, vh);
            }
            (GpuAvailability::Unavailable(diag), AppView::Diagnostics) => {
                self.draw_diagnostics_view(diag, None, vw, vh);
            }
            (GpuAvailability::Unavailable(diag), AppView::Processes) => {
                self.draw_processes_unavailable_view(diag, vw, vh);
            }
            (GpuAvailability::Available(caps), AppView::Live) => {
                self.draw_kpi_strip(snapshot, caps, vw);
                self.draw_live_view(snapshot, caps, ui, vw, vh);
            }
            (GpuAvailability::Available(caps), AppView::Processes) => {
                self.draw_kpi_strip(snapshot, caps, vw);
                self.draw_processes_view(snapshot, caps, vw, vh);
            }
            (GpuAvailability::Available(caps), AppView::Diagnostics) => {
                self.draw_kpi_strip(snapshot, caps, vw);
                self.draw_diagnostics_view(&snapshot.diagnostics, Some(caps), vw, vh);
            }
        }

        self.has_rendered = true;
        Ok(RenderedFrame {
            pixmap: &self.pixmap,
            ui_tree: &self.ui_tree,
            text_audits: &self.text_audits[..self.text_audit_len],
        })
    }

    // -------------------------------------------------------------------------
    // Top Control Bar (56px, 1 Primary + max 3 Secondary Control Groups)
    // -------------------------------------------------------------------------

    fn draw_top_bar(
        &mut self,
        snapshot: &DesktopSnapshot,
        ui: &crate::ui_kit::UiState,
        vw: f32,
    ) {
        let bar_rect = Rect::new(0.0, 0.0, vw, TOP_BAR_HEIGHT);
        fill_rounded_rect(&mut self.pixmap, bar_rect, 0.0, BG_SURFACE);
        fill_rounded_rect(
            &mut self.pixmap,
            Rect::new(0.0, TOP_BAR_HEIGHT - 1.0, vw, 1.0),
            0.0,
            BORDER_HAIRLINE,
        );

        let gpu_available = matches!(snapshot.availability, GpuAvailability::Available(_));
        let ctrl_h = 30.0_f32;
        let ctrl_y = (TOP_BAR_HEIGHT - ctrl_h) * 0.5;
        let mut right_x = vw - SPACE_16;

        // 1. Primary CTA: Auto-Optimize / Pause
        let primary_w = 138.0_f32;
        right_x -= primary_w;
        let primary_rect = Rect::new(right_x, ctrl_y, primary_w, ctrl_h);
        let primary_state = ui.resolve_state(ControlId::ToggleAutoOptimize, !gpu_available);
        let primary_style = resolve_widget_style(WidgetTone::Primary, primary_state);
        draw_control_chrome(
            &mut self.pixmap,
            primary_rect,
            RADIUS_CONTROL,
            primary_style,
            primary_state,
        );
        let primary_icon = if snapshot.mode == OptimizerMode::AutoOptimize {
            VectorIcon::Pause
        } else {
            VectorIcon::Play
        };
        draw_icon(
            &mut self.pixmap,
            primary_icon,
            Rect::new(primary_rect.x + 10.0, primary_rect.y + 7.0, 16.0, 16.0),
            primary_style.fg,
        );
        let primary_label = if snapshot.mode == OptimizerMode::AutoOptimize {
            "Pause"
        } else {
            "Auto-Optimize"
        };
        self.draw_text(
            FontRole::Ui,
            primary_rect.x + 30.0,
            primary_rect.y + 8.0,
            13.0,
            primary_label,
            primary_style.fg,
            primary_rect.w - 36.0,
        );
        self.ui_tree.push_interactive(
            ControlId::ToggleAutoOptimize,
            NodeRole::Button,
            ToolbarSlot::Primary,
            primary_label,
            primary_rect,
            primary_state,
        );

        right_x -= SPACE_8;

        // 2. Secondary Group 3: Segmented View Tabs (Live | Processes | Diagnostics)
        let tab_specs = [
            (AppView::Live, ControlId::ViewLive, 48.0_f32),
            (AppView::Processes, ControlId::ViewProcesses, 80.0_f32),
            (AppView::Diagnostics, ControlId::ViewDiagnostics, 94.0_f32),
        ];
        let tabs_total_w: f32 =
            tab_specs.iter().map(|(_, _, w)| *w).sum::<f32>() + 2.0 * 4.0;
        right_x -= tabs_total_w;
        let tabs_shell = Rect::new(right_x, ctrl_y, tabs_total_w, ctrl_h);
        fill_rounded_rect(&mut self.pixmap, tabs_shell, RADIUS_CONTROL, BG_CANVAS);
        stroke_rounded_rect(
            &mut self.pixmap,
            tabs_shell,
            RADIUS_CONTROL,
            1.0,
            BORDER_HAIRLINE,
        );

        let mut tx = tabs_shell.x + 2.0;
        let ty = tabs_shell.y + 2.0;
        let th = ctrl_h - 4.0;
        for (view, cid, tw) in tab_specs {
            let tab_rect = Rect::new(tx, ty, tw, th);
            let tone = if ui.view == view {
                WidgetTone::Selected
            } else {
                WidgetTone::Secondary
            };
            let st = ui.resolve_state(cid, false);
            let style = resolve_widget_style(tone, st);
            draw_control_chrome(
                &mut self.pixmap,
                tab_rect,
                nested_radius(RADIUS_CONTROL, 1.0),
                style,
                st,
            );
            let label = view.label();
            let text_w = self.fonts.ui.measure_width(label, 12.5);
            let lx = tab_rect.x + ((tab_rect.w - text_w) * 0.5).max(3.0);
            self.draw_text(
                FontRole::Ui,
                lx,
                tab_rect.y + 6.0,
                12.5,
                label,
                style.fg,
                tab_rect.w - 6.0,
            );
            self.ui_tree.push_interactive(
                cid,
                NodeRole::Tab,
                ToolbarSlot::Secondary(3),
                label,
                tab_rect,
                st,
            );
            tx += tw + 2.0;
        }

        right_x -= SPACE_8;

        // 3. Secondary Group 2: Power Tailor toggle
        let power_w = 140.0_f32;
        right_x -= power_w;
        let power_rect = Rect::new(right_x, ctrl_y, power_w, ctrl_h);
        let power_state = ui.resolve_state(ControlId::PowerTailorToggle, !gpu_available);
        let power_tone = if snapshot.power_tailor_mode == PowerTailorMode::AutoCap {
            WidgetTone::Selected
        } else {
            WidgetTone::Secondary
        };
        let power_style = resolve_widget_style(power_tone, power_state);
        draw_control_chrome(
            &mut self.pixmap,
            power_rect,
            RADIUS_CONTROL,
            power_style,
            power_state,
        );
        draw_icon(
            &mut self.pixmap,
            VectorIcon::Bolt,
            Rect::new(power_rect.x + 8.0, power_rect.y + 8.0, 14.0, 14.0),
            power_style.fg,
        );
        let power_label = match snapshot.power_tailor_mode {
            PowerTailorMode::Off => "Power: Off",
            PowerTailorMode::AutoCap => "Power: Auto-Cap",
            PowerTailorMode::Advisory => "Power: Advisory",
        };
        self.draw_text(
            FontRole::Ui,
            power_rect.x + 25.0,
            power_rect.y + 8.0,
            12.0,
            power_label,
            power_style.fg,
            power_rect.w - 30.0,
        );
        self.ui_tree.push_interactive(
            ControlId::PowerTailorToggle,
            NodeRole::Toggle,
            ToolbarSlot::Secondary(2),
            power_label,
            power_rect,
            power_state,
        );

        right_x -= SPACE_8;

        // 4. Secondary Group 1: Target SMs stepper
        let step_btn_w = 24.0_f32;
        let step_mid_w = 76.0_f32;
        let stepper_w = step_btn_w * 2.0 + step_mid_w + 6.0;
        right_x -= stepper_w;
        let stepper_shell = Rect::new(right_x, ctrl_y, stepper_w, ctrl_h);
        fill_rounded_rect(&mut self.pixmap, stepper_shell, RADIUS_CONTROL, BG_CANVAS);
        stroke_rounded_rect(
            &mut self.pixmap,
            stepper_shell,
            RADIUS_CONTROL,
            1.0,
            BORDER_HAIRLINE,
        );

        let prev_rect = Rect::new(stepper_shell.x + 2.0, ctrl_y + 2.0, step_btn_w, ctrl_h - 4.0);
        let prev_st = ui.resolve_state(ControlId::TargetSmPrev, !gpu_available);
        let prev_style = resolve_widget_style(WidgetTone::Secondary, prev_st);
        draw_control_chrome(
            &mut self.pixmap,
            prev_rect,
            nested_radius(RADIUS_CONTROL, 1.0),
            prev_style,
            prev_st,
        );
        self.draw_text(
            FontRole::Mono,
            prev_rect.x + 8.0,
            prev_rect.y + 6.0,
            13.0,
            "-",
            prev_style.fg,
            prev_rect.w - 4.0,
        );
        self.ui_tree.push_interactive(
            ControlId::TargetSmPrev,
            NodeRole::Stepper,
            ToolbarSlot::Secondary(1),
            "Decrease target SMs",
            prev_rect,
            prev_st,
        );

        self.frame_text_buf.clear();
        match snapshot.target_sm_choice {
            TargetSmChoice::Auto => {
                let _ = write!(&mut self.frame_text_buf, "SM: Auto");
            }
            TargetSmChoice::Unpartitioned => {
                let _ = write!(&mut self.frame_text_buf, "SM: Unpart");
            }
            TargetSmChoice::Fixed(n) => {
                let _ = write!(&mut self.frame_text_buf, "SM: {n}");
            }
        }
        let mid_x = prev_rect.right() + 4.0;
        let mid_color = if gpu_available {
            TEXT_PRIMARY
        } else {
            TEXT_MUTED
        };
        self.draw_frame_buf(
            FontRole::Mono,
            mid_x,
            ctrl_y + 8.0,
            12.0,
            mid_color,
            step_mid_w - 4.0,
        );

        let next_rect = Rect::new(
            stepper_shell.right() - step_btn_w - 2.0,
            ctrl_y + 2.0,
            step_btn_w,
            ctrl_h - 4.0,
        );
        let next_st = ui.resolve_state(ControlId::TargetSmNext, !gpu_available);
        let next_style = resolve_widget_style(WidgetTone::Secondary, next_st);
        draw_control_chrome(
            &mut self.pixmap,
            next_rect,
            nested_radius(RADIUS_CONTROL, 1.0),
            next_style,
            next_st,
        );
        self.draw_text(
            FontRole::Mono,
            next_rect.x + 8.0,
            next_rect.y + 6.0,
            13.0,
            "+",
            next_style.fg,
            next_rect.w - 4.0,
        );
        self.ui_tree.push_interactive(
            ControlId::TargetSmNext,
            NodeRole::Stepper,
            ToolbarSlot::Secondary(1),
            "Increase target SMs",
            next_rect,
            next_st,
        );

        // Left side: single brand mark + GPU identifier + status dot
        let brand_x = SPACE_16;
        draw_icon(
            &mut self.pixmap,
            VectorIcon::CoreWeirMark,
            Rect::new(brand_x, 18.0, 20.0, 20.0),
            ACCENT_PRIMARY,
        );
        self.draw_text(
            FontRole::Ui,
            brand_x + 28.0,
            19.0,
            15.0,
            "CoreWeir",
            TEXT_PRIMARY,
            80.0,
        );
        self.ui_tree.push_static(
            NodeRole::Text,
            "CoreWeir",
            Rect::new(brand_x + 28.0, 19.0, 74.0, 18.0),
        );

        let dot_color = match &snapshot.availability {
            GpuAvailability::Unavailable(_) => STATUS_CRIMSON,
            GpuAvailability::Available(_) => {
                if snapshot
                    .alerts
                    .iter()
                    .any(|a| a.severity == MisuseSeverity::Critical)
                {
                    STATUS_CRIMSON
                } else if !snapshot.alerts.is_empty()
                    || snapshot.power_tailor_mode == PowerTailorMode::Advisory
                {
                    STATUS_AMBER
                } else {
                    ACCENT_PRIMARY
                }
            }
        };
        let dot_x = brand_x + 106.0;
        fill_circle(&mut self.pixmap, dot_x, TOP_BAR_HEIGHT * 0.5, 4.0, dot_color);

        let gpu_label_x = dot_x + 10.0;
        let gpu_label_max_w = (right_x - gpu_label_x - SPACE_8).max(24.0);
        let gpu_name = match &snapshot.availability {
            GpuAvailability::Available(caps) => caps.name.as_str(),
            GpuAvailability::Unavailable(_) => "No NVIDIA GPU",
        };
        let gpu_size = if self.fonts.ui.measure_width(gpu_name, 13.0) <= gpu_label_max_w {
            13.0
        } else {
            12.0
        };
        self.frame_text_buf.clear();
        write_compact_gpu_name(
            &mut self.frame_text_buf,
            gpu_name,
            &self.fonts.ui,
            gpu_size,
            gpu_label_max_w,
        );
        self.draw_frame_buf(
            FontRole::Ui,
            gpu_label_x,
            20.0,
            gpu_size,
            TEXT_SECONDARY,
            gpu_label_max_w,
        );
    }

    // -------------------------------------------------------------------------
    // Single-Row Top KPI Strip (4 cells)
    // -------------------------------------------------------------------------

    fn draw_kpi_strip(
        &mut self,
        snapshot: &DesktopSnapshot,
        caps: &DeviceCapabilities,
        vw: f32,
    ) {
        let y = TOP_BAR_HEIGHT + SPACE_12;
        let avail_w = vw - 2.0 * SPACE_16 - 3.0 * SPACE_12;
        let cell_w = (avail_w / 4.0).max(80.0);

        let gpu = snapshot.latest_gpu.as_ref();

        for idx in 0..4 {
            let cx = SPACE_16 + (idx as f32) * (cell_w + SPACE_12);
            let cell = Rect::new(cx, y, cell_w, KPI_STRIP_HEIGHT);
            fill_rounded_rect(&mut self.pixmap, cell, RADIUS_PANEL, BG_SURFACE);
            stroke_rounded_rect(&mut self.pixmap, cell, RADIUS_PANEL, 1.0, BORDER_HAIRLINE);

            let (icon, title, icon_color) = match idx {
                0 => (VectorIcon::GpuChip, "SM allocation", ACCENT_PRIMARY),
                1 => (VectorIcon::Bolt, "GPU & mem load", STATUS_CYAN),
                2 => (VectorIcon::Thermometer, "Power & thermal", STATUS_AMBER),
                _ => (VectorIcon::Shield, "Memory footprint", ACCENT_PRIMARY),
            };

            draw_icon(
                &mut self.pixmap,
                icon,
                Rect::new(cell.x + SPACE_12, cell.y + SPACE_12, 15.0, 15.0),
                icon_color,
            );
            self.draw_text(
                FontRole::Ui,
                cell.x + SPACE_12 + 20.0,
                cell.y + SPACE_12,
                12.0,
                title,
                TEXT_SECONDARY,
                cell.w - 40.0,
            );
            self.ui_tree.push_static(
                NodeRole::KpiCell,
                title,
                cell,
            );

            self.frame_text_buf.clear();
            self.aux_text_buf.clear();
            match idx {
                0 => {
                    if let Some(prof) = snapshot.active_profile.as_ref() {
                        if prof.is_partitioned {
                            let _ = write!(
                                &mut self.frame_text_buf,
                                "{}u / {}b SM",
                                prof.urgent_units, prof.background_units
                            );
                        } else {
                            let _ = write!(
                                &mut self.frame_text_buf,
                                "Unpart ({} SM)",
                                caps.total_compute_units
                            );
                        }
                    } else {
                        let _ = write!(
                            &mut self.frame_text_buf,
                            "{} SM total",
                            caps.total_compute_units
                        );
                    }
                    let cap_str = match caps.partition_capability {
                        PartitionCapability::HardwareGreenContext => "Green Context",
                        PartitionCapability::StreamPriority => "Stream priority",
                        PartitionCapability::SoftwareQueue => "Software queue",
                        PartitionCapability::None => "No slicing",
                    };
                    if caps.supports_balanced_wq {
                        let _ = write!(&mut self.aux_text_buf, "{cap_str} · balanced WQ");
                    } else {
                        let _ = write!(&mut self.aux_text_buf, "{cap_str}");
                    }
                }
                1 => {
                    match gpu.and_then(|g| g.gpu_util_pct) {
                        Some(u) => {
                            let _ = write!(&mut self.frame_text_buf, "{u}%");
                        }
                        None => {
                            let _ = write!(&mut self.frame_text_buf, "N/A");
                        }
                    }
                    let _ = write!(&mut self.frame_text_buf, " / ");
                    match gpu.and_then(|g| g.mem_util_pct) {
                        Some(m) => {
                            let _ = write!(&mut self.frame_text_buf, "{m}%");
                        }
                        None => {
                            let _ = write!(&mut self.frame_text_buf, "N/A");
                        }
                    }
                    match gpu.and_then(|g| g.sm_clock_mhz) {
                        Some(mhz) => {
                            let _ = write!(&mut self.aux_text_buf, "SM clock {mhz} MHz");
                        }
                        None => {
                            let _ = write!(&mut self.aux_text_buf, "SM clock N/A");
                        }
                    }
                }
                2 => {
                    match (
                        gpu.and_then(|g| g.power_w),
                        gpu.and_then(|g| g.power_limit_w),
                    ) {
                        (Some(w), Some(lim)) => {
                            let _ = write!(&mut self.frame_text_buf, "{w:.1}/{lim:.0}W");
                        }
                        (Some(w), None) => {
                            let _ = write!(&mut self.frame_text_buf, "{w:.1} W");
                        }
                        (None, _) => {
                            let _ = write!(&mut self.frame_text_buf, "N/A");
                        }
                    }
                    let _ = write!(&mut self.frame_text_buf, " · ");
                    match gpu.and_then(|g| g.temp_c) {
                        Some(t) => {
                            let _ = write!(&mut self.frame_text_buf, "{t} C");
                        }
                        None => {
                            let _ = write!(&mut self.frame_text_buf, "N/A");
                        }
                    }
                    match snapshot.thermal_headroom_c {
                        Some(h) => {
                            if gpu.is_some_and(|g| g.is_power_throttled()) {
                                let _ = write!(&mut self.aux_text_buf, "Headroom {h:.1} C · PwrCap");
                            } else {
                                let _ = write!(&mut self.aux_text_buf, "Headroom {h:.1} C");
                            }
                        }
                        None => {
                            let _ = write!(&mut self.aux_text_buf, "Headroom N/A");
                        }
                    }
                }
                _ => {
                    let _ = write!(&mut self.frame_text_buf, "RSS ");
                    match snapshot.proc_rss_bytes {
                        Some(b) => write_bytes_short(&mut self.frame_text_buf, b),
                        None => self.frame_text_buf.push_str("N/A"),
                    }
                    self.frame_text_buf.push_str(" · UI ");
                    match snapshot.savings.app_gpu_vram_bytes {
                        Some(0) => self.frame_text_buf.push_str("0 MiB"),
                        Some(b) => write_bytes_short(&mut self.frame_text_buf, b),
                        None => self.frame_text_buf.push_str("N/A"),
                    }

                    match (
                        gpu.and_then(|g| g.mem_used_bytes),
                        caps.total_memory_bytes,
                        snapshot.soh_score,
                    ) {
                        (Some(used), total, Some(soh)) if total > 0 => {
                            self.aux_text_buf.push_str("VRAM ");
                            write_bytes_short(&mut self.aux_text_buf, used);
                            self.aux_text_buf.push('/');
                            write_bytes_short(&mut self.aux_text_buf, total);
                            let _ = write!(&mut self.aux_text_buf, " · SoH {soh:.0}");
                            let max_w = cell.w - 2.0 * SPACE_12;
                            if self.fonts.ui.measure_width(&self.aux_text_buf, 9.0) > max_w {
                                self.aux_text_buf.clear();
                                self.aux_text_buf.push_str("VRAM ");
                                write_bytes_short(&mut self.aux_text_buf, used);
                                let _ = write!(&mut self.aux_text_buf, " · SoH {soh:.0}");
                            }
                        }
                        (Some(used), _, Some(soh)) => {
                            self.aux_text_buf.push_str("VRAM ");
                            write_bytes_short(&mut self.aux_text_buf, used);
                            let _ = write!(&mut self.aux_text_buf, " · SoH {soh:.0}");
                        }
                        (None, total, Some(soh)) if total > 0 => {
                            self.aux_text_buf.push_str("VRAM cap ");
                            write_bytes_short(&mut self.aux_text_buf, total);
                            let _ = write!(&mut self.aux_text_buf, " · SoH {soh:.0}");
                        }
                        (_, _, Some(soh)) => {
                            let _ = write!(&mut self.aux_text_buf, "SoH {soh:.0}/100");
                        }
                        (Some(used), total, None) if total > 0 => {
                            self.aux_text_buf.push_str("VRAM ");
                            write_bytes_short(&mut self.aux_text_buf, used);
                            self.aux_text_buf.push('/');
                            write_bytes_short(&mut self.aux_text_buf, total);
                        }
                        (None, total, None) if total > 0 => {
                            self.aux_text_buf.push_str("VRAM cap ");
                            write_bytes_short(&mut self.aux_text_buf, total);
                            self.aux_text_buf.push_str(" · SoH N/A");
                        }
                        _ => {
                            self.aux_text_buf.push_str("SoH N/A");
                        }
                    }
                }
            }

            let max_cell_text_w = cell.w - 2.0 * SPACE_12;
            let val_size = fit_font_size(
                &self.fonts.mono,
                &self.frame_text_buf,
                16.0,
                10.5,
                max_cell_text_w,
            );
            self.draw_frame_buf(
                FontRole::Mono,
                cell.x + SPACE_12,
                cell.y + 32.0 + (16.0 - val_size) * 0.35,
                val_size,
                TEXT_PRIMARY,
                max_cell_text_w,
            );
            let sub_size = fit_font_size(
                &self.fonts.ui,
                &self.aux_text_buf,
                11.5,
                9.0,
                max_cell_text_w,
            );
            self.draw_aux_buf(
                FontRole::Ui,
                cell.x + SPACE_12,
                cell.y + 54.0,
                sub_size,
                TEXT_MUTED,
                max_cell_text_w,
            );
        }
    }

}
