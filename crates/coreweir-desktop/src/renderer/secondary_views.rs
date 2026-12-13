//! Processes table, Diagnostics view, and explicit Unsupported-hardware view.

use std::fmt::Write as _;

use coreweir::backend::DeviceCapabilities;
use coreweir::nvml::GpuProcessKind;

use crate::diagnostics::SystemDiagnostics;
use crate::engine::DesktopSnapshot;
use crate::font::FontRole;
use crate::theme::{
    ACCENT_PRIMARY, BG_ACTIVE, BG_CANVAS, BORDER_HAIRLINE, KPI_STRIP_HEIGHT, RADIUS_CONTROL,
    RADIUS_TILE, SPACE_12, SPACE_16, STATUS_AMBER, STATUS_CRIMSON, TEXT_MUTED, TEXT_PRIMARY,
    TEXT_SECONDARY, TOP_BAR_HEIGHT,
};
use crate::ui_kit::{
    draw_icon, fill_rounded_rect, stroke_rounded_rect, NodeRole, Rect, VectorIcon,
};

use super::primitives::{wrap_text_ranges, write_bytes_short, write_compact_gpu_name, yes_no};
use super::SoftwareRenderer;

impl SoftwareRenderer {
    // -------------------------------------------------------------------------
    // Processes View (Bounded <= 64 rows)
    // -------------------------------------------------------------------------

    pub(super) fn draw_processes_view(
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

    pub(super) fn draw_processes_unavailable_view(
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

    pub(super) fn draw_unsupported_view(&mut self, diag: &SystemDiagnostics, vw: f32, vh: f32) {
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

    pub(super) fn draw_diagnostics_view(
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

}
