//! Zero-churn `tiny-skia` software renderer producing `Pixmap` frames, PNG exports,
//! and laid-out `UiTree` hit-testing metadata across Live, Processes, Diagnostics, and Unsupported views.

use std::fmt::Write as _;
use std::path::Path;

use tiny_skia::{ColorU8, IntSize, LineCap, LineJoin, Paint, PathBuilder, Pixmap, Stroke, Transform};

use coreweir::backend::{DeviceCapabilities, PartitionCapability};
use coreweir::nvml::GpuProcessKind;

use crate::diagnostics::SystemDiagnostics;
use crate::engine::{DesktopSnapshot, GpuAvailability, OptimizerMode, TargetSmChoice};
use crate::font::{FontBank, FontRole};
use crate::misuse::{MisuseSeverity, PowerTailorMode, ProbePolicy};
use crate::theme::{
    nested_radius, resolve_widget_style, rgba, to_color, WidgetTone, ACCENT_PRIMARY, BG_ACTIVE,
    BG_CANVAS, BG_ELEVATED, BG_SURFACE, BORDER_HAIRLINE, KPI_STRIP_HEIGHT, RADIUS_CONTROL,
    RADIUS_PANEL, RADIUS_TILE, SPACE_12, SPACE_16, SPACE_8, STATUS_AMBER, STATUS_AMBER_SUBTLE,
    STATUS_CRIMSON, STATUS_CRIMSON_SUBTLE, STATUS_CYAN, STATUS_CYAN_SUBTLE, TEXT_MUTED,
    TEXT_PRIMARY, TEXT_SECONDARY, TOP_BAR_HEIGHT,
};
use crate::ui_kit::{
    draw_control_chrome, draw_icon, fill_circle, fill_rounded_rect, stroke_rounded_rect, AppView,
    ControlId, NodeRole, Rect, ToolbarSlot, UiState, UiTree, VectorIcon,
};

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
    pixmap: Pixmap,
    fonts: FontBank,
    ui_tree: UiTree,
    frame_text_buf: String,
    aux_text_buf: String,
    text_audits: Vec<TextDrawAudit>,
    text_audit_len: usize,
    has_rendered: bool,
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

    // -------------------------------------------------------------------------
    // Live View (62% Left Die Map + Sparkline / 38% Right Guardrails + Log)
    // -------------------------------------------------------------------------

    fn draw_live_view(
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

    // -------------------------------------------------------------------------
    // Processes View (Bounded <= 64 rows)
    // -------------------------------------------------------------------------

    fn draw_processes_view(
        &mut self,
        snapshot: &DesktopSnapshot,
        caps: &DeviceCapabilities,
        vw: f32,
        vh: f32,
    ) {
        let top_y = TOP_BAR_HEIGHT + SPACE_12 + KPI_STRIP_HEIGHT + SPACE_12;
        let panel = Rect::new(
            SPACE_16,
            top_y,
            (vw - 2.0 * SPACE_16).max(200.0),
            (vh - top_y - SPACE_16).max(120.0),
        );
        self.draw_panel_shell(panel, "Active GPU processes");

        self.frame_text_buf.clear();
        let _ = write!(
            &mut self.frame_text_buf,
            "Active GPU processes ({} visible, cap 64) · {}",
            snapshot.processes.len(),
            caps.name
        );
        let hdr_max_w = panel.w - 32.0;
        if self.fonts.ui.measure_width(&self.frame_text_buf, 14.0) > hdr_max_w {
            self.frame_text_buf.clear();
            let _ = write!(
                &mut self.frame_text_buf,
                "Active GPU processes ({} visible, cap 64) · ",
                snapshot.processes.len()
            );
            let used_w = self.fonts.ui.measure_width(&self.frame_text_buf, 14.0);
            write_compact_gpu_name(
                &mut self.frame_text_buf,
                &caps.name,
                &self.fonts.ui,
                14.0,
                (hdr_max_w - used_w).max(60.0),
            );
        }
        self.draw_frame_buf(
            FontRole::Ui,
            panel.x + SPACE_16,
            panel.y + SPACE_12,
            14.0,
            TEXT_PRIMARY,
            hdr_max_w,
        );

        let cols_y = panel.y + 42.0;
        let table = Rect::new(
            panel.x + SPACE_16,
            cols_y,
            panel.w - 32.0,
            (panel.bottom() - SPACE_16 - cols_y).max(40.0),
        );
        fill_rounded_rect(&mut self.pixmap, table, RADIUS_CONTROL, BG_CANVAS);
        stroke_rounded_rect(&mut self.pixmap, table, RADIUS_CONTROL, 1.0, BORDER_HAIRLINE);

        let col_x = [
            table.x + 12.0,
            table.x + 88.0,
            table.x + table.w * 0.34,
            table.x + table.w * 0.49,
            table.x + table.w * 0.63,
            table.x + table.w * 0.73,
            table.x + table.w * 0.83,
        ];
        let headers = ["PID", "Process", "Kind", "VRAM", "SM %", "Mem %", "Isolation"];
        for (i, h) in headers.iter().enumerate() {
            self.draw_text(
                FontRole::Ui,
                col_x[i],
                table.y + 8.0,
                11.5,
                h,
                TEXT_MUTED,
                100.0,
            );
        }
        fill_rounded_rect(
            &mut self.pixmap,
            Rect::new(table.x, table.y + 28.0, table.w, 1.0),
            0.0,
            BORDER_HAIRLINE,
        );

        let mut ry = table.y + 34.0;
        if snapshot.processes.is_empty() {
            self.draw_text(
                FontRole::Ui,
                table.x + 12.0,
                ry + 6.0,
                12.5,
                "No active compute or graphics processes reported by NVML.",
                TEXT_SECONDARY,
                table.w - 24.0,
            );
            return;
        }

        let self_pid = std::process::id();
        let row_h = 24.0_f32;
        for (idx, proc_info) in snapshot.processes.iter().take(64).enumerate() {
            if ry + row_h > table.bottom() - 4.0 {
                break;
            }
            let row_rect = Rect::new(table.x + 4.0, ry, table.w - 8.0, row_h - 2.0);
            if idx % 2 == 1 {
                fill_rounded_rect(&mut self.pixmap, row_rect, RADIUS_TILE, BG_ACTIVE);
            }
            self.ui_tree.push_static(
                NodeRole::TableRow,
                format!("Process {}", proc_info.pid),
                row_rect,
            );

            self.frame_text_buf.clear();
            let _ = write!(&mut self.frame_text_buf, "{}", proc_info.pid);
            self.draw_frame_buf(
                FontRole::Mono,
                col_x[0],
                ry + 4.0,
                12.0,
                TEXT_PRIMARY,
                (col_x[1] - col_x[0] - 8.0).max(40.0),
            );

            let pname = proc_info.name.as_deref().unwrap_or("N/A");
            self.draw_text(
                FontRole::Ui,
                col_x[1],
                ry + 4.0,
                12.0,
                pname,
                TEXT_PRIMARY,
                (col_x[2] - col_x[1] - 8.0).max(40.0),
            );

            let kind_s = match proc_info.kind {
                GpuProcessKind::Compute => "Compute",
                GpuProcessKind::Graphics => "Graphics",
                GpuProcessKind::ComputeAndGraphics => "Compute+Gfx",
            };
            self.draw_text(
                FontRole::Ui,
                col_x[2],
                ry + 4.0,
                12.0,
                kind_s,
                TEXT_SECONDARY,
                (col_x[3] - col_x[2] - 8.0).max(60.0),
            );

            self.frame_text_buf.clear();
            match proc_info.used_gpu_memory_bytes {
                Some(b) => write_bytes_short(&mut self.frame_text_buf, b),
                None => self.frame_text_buf.push_str("N/A"),
            }
            self.draw_frame_buf(
                FontRole::Mono,
                col_x[3],
                ry + 4.0,
                12.0,
                TEXT_PRIMARY,
                (col_x[4] - col_x[3] - 8.0).max(60.0),
            );

            self.frame_text_buf.clear();
            match proc_info.sm_util_pct {
                Some(v) => {
                    let _ = write!(&mut self.frame_text_buf, "{v}%");
                }
                None => self.frame_text_buf.push_str("N/A"),
            }
            self.draw_frame_buf(
                FontRole::Mono,
                col_x[4],
                ry + 4.0,
                12.0,
                TEXT_PRIMARY,
                (col_x[5] - col_x[4] - 8.0).max(40.0),
            );

            self.frame_text_buf.clear();
            match proc_info.mem_util_pct {
                Some(v) => {
                    let _ = write!(&mut self.frame_text_buf, "{v}%");
                }
                None => self.frame_text_buf.push_str("N/A"),
            }
            self.draw_frame_buf(
                FontRole::Mono,
                col_x[5],
                ry + 4.0,
                12.0,
                TEXT_PRIMARY,
                (col_x[6] - col_x[5] - 8.0).max(40.0),
            );

            let iso_s = if proc_info.pid == self_pid {
                "Self"
            } else if snapshot.active_profile.as_ref().is_some_and(|p| p.is_partitioned) {
                "External"
            } else {
                "Unisolated"
            };
            let iso_col = if iso_s == "Unisolated" && snapshot.processes.len() >= 2 {
                STATUS_AMBER
            } else {
                TEXT_SECONDARY
            };
            self.draw_text(
                FontRole::Ui,
                col_x[6],
                ry + 4.0,
                12.0,
                iso_s,
                iso_col,
                (table.right() - col_x[6] - 8.0).max(40.0),
            );
            ry += row_h;
        }
    }

    fn draw_processes_unavailable_view(
        &mut self,
        diag: &SystemDiagnostics,
        vw: f32,
        vh: f32,
    ) {
        let top_y = TOP_BAR_HEIGHT + SPACE_16;
        let panel = Rect::new(
            SPACE_16,
            top_y,
            (vw - 2.0 * SPACE_16).max(200.0),
            (vh - top_y - SPACE_16).max(120.0),
        );
        self.draw_panel_shell(panel, "Active GPU processes unavailable");
        draw_icon(
            &mut self.pixmap,
            VectorIcon::Alert,
            Rect::new(panel.x + SPACE_16, panel.y + SPACE_16, 16.0, 16.0),
            STATUS_AMBER,
        );
        self.draw_text(
            FontRole::Ui,
            panel.x + SPACE_16 + 24.0,
            panel.y + SPACE_16,
            14.0,
            "Active GPU process inspection requires live NVML telemetry",
            TEXT_PRIMARY,
            panel.w - 48.0,
        );
        self.draw_wrapped_text(
            FontRole::Ui,
            panel.x + SPACE_16,
            panel.y + 46.0,
            panel.w - 32.0,
            12.5,
            &diag.summary,
            TEXT_SECONDARY,
            4,
        );
    }

    // -------------------------------------------------------------------------
    // Unsupported & Diagnostics Views
    // -------------------------------------------------------------------------

    fn draw_unsupported_view(&mut self, diag: &SystemDiagnostics, vw: f32, vh: f32) {
        let top_y = TOP_BAR_HEIGHT + SPACE_16;
        let panel = Rect::new(
            SPACE_16,
            top_y,
            (vw - 2.0 * SPACE_16).max(240.0),
            (vh - top_y - SPACE_16).max(200.0),
        );
        self.draw_panel_shell(panel, "Unsupported GPU environment");
        self.draw_diagnostics_body(diag, None, panel, true);
    }

    fn draw_diagnostics_view(
        &mut self,
        diag: &SystemDiagnostics,
        caps: Option<&DeviceCapabilities>,
        vw: f32,
        vh: f32,
    ) {
        let top_y = if caps.is_some() {
            TOP_BAR_HEIGHT + SPACE_12 + KPI_STRIP_HEIGHT + SPACE_12
        } else {
            TOP_BAR_HEIGHT + SPACE_16
        };
        let panel = Rect::new(
            SPACE_16,
            top_y,
            (vw - 2.0 * SPACE_16).max(240.0),
            (vh - top_y - SPACE_16).max(160.0),
        );
        self.draw_panel_shell(panel, "System diagnostics");
        self.draw_diagnostics_body(diag, caps, panel, false);
    }

    fn draw_diagnostics_body(
        &mut self,
        diag: &SystemDiagnostics,
        caps: Option<&DeviceCapabilities>,
        panel: Rect,
        is_unsupported_banner: bool,
    ) {
        let mut cy = panel.y + SPACE_16;
        let icon = if is_unsupported_banner {
            VectorIcon::Alert
        } else {
            VectorIcon::Shield
        };
        let icon_color = if is_unsupported_banner {
            STATUS_CRIMSON
        } else {
            ACCENT_PRIMARY
        };
        draw_icon(
            &mut self.pixmap,
            icon,
            Rect::new(panel.x + SPACE_16, cy, 18.0, 18.0),
            icon_color,
        );
        let heading = if is_unsupported_banner {
            "Unsupported GPU or driver environment"
        } else {
            "System & driver diagnostics"
        };
        self.draw_text(
            FontRole::Ui,
            panel.x + SPACE_16 + 26.0,
            cy + 1.0,
            15.0,
            heading,
            TEXT_PRIMARY,
            panel.w - 56.0,
        );
        cy += 28.0;

        let summary_h = self.draw_wrapped_text(
            FontRole::Ui,
            panel.x + SPACE_16,
            cy,
            panel.w - 32.0,
            12.5,
            &diag.summary,
            TEXT_SECONDARY,
            4,
        );
        cy += summary_h + 8.0;

        // Environment summary strip
        let env_inner_w = (panel.w - 32.0 - 24.0).max(80.0);
        self.frame_text_buf.clear();
        let _ = write!(
            &mut self.frame_text_buf,
            "Host: {}/{} · Features: [",
            diag.os, diag.arch
        );
        if diag.compiled_features.is_empty() {
            self.frame_text_buf.push_str("none");
        } else {
            for (i, feat) in diag.compiled_features.iter().enumerate() {
                if i > 0 {
                    self.frame_text_buf.push_str(", ");
                }
                self.frame_text_buf.push_str(feat);
            }
        }
        let _ = write!(
            &mut self.frame_text_buf,
            "] · NVML: {} · CUDA Driver: {} · GreenCtx: {}",
            yes_no(diag.nvml_available),
            yes_no(diag.cuda_driver_available),
            yes_no(diag.green_ctx_supported)
        );
        self.aux_text_buf.clear();
        let _ = write!(
            &mut self.aux_text_buf,
            "Driver: {} · NVML lib: {} · Compute mode: {} · OS RSS probe: {}",
            diag.driver_version.as_deref().unwrap_or("N/A"),
            diag.nvml_version.as_deref().unwrap_or("N/A"),
            diag.compute_mode.as_deref().unwrap_or("N/A"),
            yes_no(diag.os_telemetry_available),
        );
        if let Some(c) = caps {
            let _ = write!(
                &mut self.aux_text_buf,
                " · Balanced WQ: {}",
                yes_no(c.supports_balanced_wq)
            );
        }

        let (_, l1_cnt, _) =
            wrap_text_ranges(&self.fonts.mono, &self.frame_text_buf, 12.0, env_inner_w, 3);
        let (_, l2_cnt, _) =
            wrap_text_ranges(&self.fonts.mono, &self.aux_text_buf, 12.0, env_inner_w, 3);
        let env_h = (22.0 + ((l1_cnt + l2_cnt).max(2) as f32) * (12.0 + 4.0)).max(62.0);
        let env_box = Rect::new(panel.x + SPACE_16, cy, panel.w - 32.0, env_h);
        if env_box.bottom() <= panel.bottom() - SPACE_12 {
            fill_rounded_rect(&mut self.pixmap, env_box, RADIUS_CONTROL, BG_CANVAS);
            stroke_rounded_rect(
                &mut self.pixmap,
                env_box,
                RADIUS_CONTROL,
                1.0,
                BORDER_HAIRLINE,
            );
            let h1 = self.draw_wrapped_frame_buf(
                FontRole::Mono,
                env_box.x + SPACE_12,
                env_box.y + 10.0,
                env_inner_w,
                12.0,
                TEXT_PRIMARY,
                3,
            );
            self.draw_wrapped_aux_buf(
                FontRole::Mono,
                env_box.x + SPACE_12,
                env_box.y + 10.0 + h1 + 4.0,
                env_inner_w,
                12.0,
                TEXT_SECONDARY,
                3,
            );
            cy = env_box.bottom() + SPACE_12;
        }

        // Two-column details: Left = Probe diagnostics & paths, Right = Remediation steps
        let col_h = (panel.bottom() - SPACE_16 - cy).max(0.0);
        if col_h < 40.0 {
            return;
        }
        let col_w = ((panel.w - 32.0 - SPACE_12) * 0.5).max(100.0);
        let left_box = Rect::new(panel.x + SPACE_16, cy, col_w, col_h);
        let right_box = Rect::new(left_box.right() + SPACE_12, cy, col_w, col_h);

        fill_rounded_rect(&mut self.pixmap, left_box, RADIUS_CONTROL, BG_CANVAS);
        stroke_rounded_rect(
            &mut self.pixmap,
            left_box,
            RADIUS_CONTROL,
            1.0,
            BORDER_HAIRLINE,
        );
        self.draw_text(
            FontRole::Ui,
            left_box.x + SPACE_12,
            left_box.y + 10.0,
            13.0,
            "Probe findings & searched paths",
            TEXT_PRIMARY,
            left_box.w - 24.0,
        );

        let left_inner_w = (left_box.w - 24.0).max(60.0);
        let mut ly = left_box.y + 34.0;
        for msg in &diag.diagnostics {
            let (_, cnt, _) = wrap_text_ranges(&self.fonts.ui, msg, 11.5, left_inner_w, 5);
            let item_h = (cnt.max(1) as f32) * (11.5 + 3.0);
            if ly + item_h > left_box.bottom() - 6.0 {
                break;
            }
            let drawn = self.draw_wrapped_text(
                FontRole::Ui,
                left_box.x + SPACE_12,
                ly,
                left_inner_w,
                11.5,
                msg,
                if is_unsupported_banner {
                    STATUS_AMBER
                } else {
                    TEXT_SECONDARY
                },
                5,
            );
            ly += drawn + 5.0;
        }
        for path in &diag.probed_paths {
            let (_, cnt, _) = wrap_text_ranges(&self.fonts.mono, path, 11.0, left_inner_w, 4);
            let item_h = (cnt.max(1) as f32) * (11.0 + 3.0);
            if ly + item_h > left_box.bottom() - 6.0 {
                break;
            }
            let drawn = self.draw_wrapped_text(
                FontRole::Mono,
                left_box.x + SPACE_12,
                ly,
                left_inner_w,
                11.0,
                path,
                TEXT_MUTED,
                4,
            );
            ly += drawn + 4.0;
        }

        fill_rounded_rect(&mut self.pixmap, right_box, RADIUS_CONTROL, BG_CANVAS);
        stroke_rounded_rect(
            &mut self.pixmap,
            right_box,
            RADIUS_CONTROL,
            1.0,
            BORDER_HAIRLINE,
        );
        self.draw_text(
            FontRole::Ui,
            right_box.x + SPACE_12,
            right_box.y + 10.0,
            13.0,
            "Remediation steps",
            TEXT_PRIMARY,
            right_box.w - 24.0,
        );

        let right_inner_w = (right_box.w - 24.0).max(60.0);
        let mut ry = right_box.y + 34.0;
        if diag.remediation_steps.is_empty() {
            self.draw_text(
                FontRole::Ui,
                right_box.x + SPACE_12,
                ry,
                12.0,
                "All required telemetry and partition probes succeeded.",
                ACCENT_PRIMARY,
                right_inner_w,
            );
        } else {
            for (idx, step) in diag.remediation_steps.iter().enumerate() {
                self.frame_text_buf.clear();
                let _ = write!(&mut self.frame_text_buf, "{}. {step}", idx + 1);
                let (_, cnt, _) = wrap_text_ranges(
                    &self.fonts.ui,
                    &self.frame_text_buf,
                    11.5,
                    right_inner_w,
                    5,
                );
                let item_h = (cnt.max(1) as f32) * (11.5 + 3.0);
                if ry + item_h > right_box.bottom() - 6.0 {
                    break;
                }
                let drawn = self.draw_wrapped_frame_buf(
                    FontRole::Ui,
                    right_box.x + SPACE_12,
                    ry,
                    right_inner_w,
                    11.5,
                    TEXT_SECONDARY,
                    5,
                );
                ry += drawn + 6.0;
            }
        }
    }

    // -------------------------------------------------------------------------
    // Shared Drawing Helpers
    // -------------------------------------------------------------------------

    fn draw_panel_shell(&mut self, rect: Rect, label: &str) {
        fill_rounded_rect(&mut self.pixmap, rect, RADIUS_PANEL, BG_SURFACE);
        stroke_rounded_rect(&mut self.pixmap, rect, RADIUS_PANEL, 1.0, BORDER_HAIRLINE);
        self.ui_tree.push_static(NodeRole::Panel, label, rect);
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_text(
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
    fn draw_frame_buf(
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
    fn draw_aux_buf(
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
    fn draw_wrapped_text(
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
    fn draw_wrapped_frame_buf(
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
    fn draw_wrapped_aux_buf(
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

fn draw_die_tile_fast(pixmap: &mut Pixmap, tile: Rect, fill: ColorU8, border: ColorU8) {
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

fn stroke_trace(pixmap: &mut Pixmap, path: &tiny_skia::Path, color: ColorU8, width: f32) {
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

fn choose_die_columns(total_sms: u32, width: f32, height: f32) -> u32 {
    if total_sms <= 8 {
        return total_sms.max(1);
    }
    let aspect = (width / height.max(1.0)).clamp(1.0, 5.0);
    let ideal = ((total_sms as f32) * aspect).sqrt().round() as u32;
    ideal.clamp(6, total_sms.min(20))
}

fn regime_label(r: coreweir::roofline::WorkloadRegime) -> &'static str {
    match r {
        coreweir::roofline::WorkloadRegime::ComputeBound => "Compute bound",
        coreweir::roofline::WorkloadRegime::TensorBound => "Tensor bound",
        coreweir::roofline::WorkloadRegime::MemoryBandwidthBound => "Memory BW bound",
        coreweir::roofline::WorkloadRegime::Mixed => "Mixed regime",
        coreweir::roofline::WorkloadRegime::Idle => "Idle",
    }
}

fn write_bytes_short(out: &mut String, bytes: u64) {
    const MIB: f64 = 1024.0 * 1024.0;
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    let b = bytes as f64;
    if b >= GIB {
        let _ = write!(out, "{:.1} GiB", b / GIB);
    } else {
        let _ = write!(out, "{:.1} MiB", b / MIB);
    }
}

fn fit_font_size(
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

fn write_compact_gpu_name(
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
fn yes_no(v: bool) -> &'static str {
    if v {
        "yes"
    } else {
        "no"
    }
}

const MAX_WRAP_SLOTS: usize = 6;

fn wrap_text_ranges(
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
