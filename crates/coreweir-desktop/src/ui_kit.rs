//! `/anti-slop-design` CPU vector UI kit, `UiTree` layout invariants, 8-state resolution,
//! keyboard `Tab` focus cycling, and crisp `1.5px`-stroke vector icons.

use tiny_skia::{
    ColorU8, FillRule, LineCap, LineJoin, Paint, Path, PathBuilder, Pixmap, Stroke, Transform,
};

use crate::theme::{to_color, WidgetState, WidgetStyle, FOCUS_RING_WIDTH};

/// Active top-level viewport tab.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AppView {
    Live,
    Processes,
    Diagnostics,
}

impl AppView {
    /// Sentence-case tab label.
    #[inline]
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Live => "Live",
            Self::Processes => "Processes",
            Self::Diagnostics => "Diagnostics",
        }
    }
}

/// Typed identifier for every interactive hit-testable and `Tab`-focusable control.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ControlId {
    ToggleAutoOptimize,
    TargetSmPrev,
    TargetSmNext,
    PowerTailorToggle,
    ViewLive,
    ViewProcesses,
    ViewDiagnostics,
    VerifySmid,
    RunIntegrityCheck,
}

/// Axis-aligned floating-point rectangle in logical pixel coordinates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rect {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

impl Rect {
    #[inline]
    #[must_use]
    pub const fn new(x: f32, y: f32, w: f32, h: f32) -> Self {
        Self { x, y, w, h }
    }

    #[inline]
    #[must_use]
    pub fn right(self) -> f32 {
        self.x + self.w
    }

    #[inline]
    #[must_use]
    pub fn bottom(self) -> f32 {
        self.y + self.h
    }

    #[inline]
    #[must_use]
    pub fn contains(self, px: f32, py: f32) -> bool {
        self.w > 0.0
            && self.h > 0.0
            && px >= self.x
            && px < self.right()
            && py >= self.y
            && py < self.bottom()
    }

    #[inline]
    #[must_use]
    pub fn intersects(self, other: Self) -> bool {
        self.w > 0.0
            && self.h > 0.0
            && other.w > 0.0
            && other.h > 0.0
            && self.x < other.right()
            && self.right() > other.x
            && self.y < other.bottom()
            && self.bottom() > other.y
    }

    #[inline]
    #[must_use]
    pub fn inset(self, amount: f32) -> Self {
        let nx = self.x + amount;
        let ny = self.y + amount;
        let nw = (self.w - 2.0 * amount).max(0.0);
        let nh = (self.h - 2.0 * amount).max(0.0);
        Self::new(nx, ny, nw, nh)
    }

    #[inline]
    #[must_use]
    pub fn within(self, viewport_w: f32, viewport_h: f32) -> bool {
        self.w >= 0.0
            && self.h >= 0.0
            && self.x >= -0.01
            && self.y >= -0.01
            && self.right() <= viewport_w + 0.01
            && self.bottom() <= viewport_h + 0.01
    }
}

/// Top-bar 1-to-3 focus classification for structural verification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolbarSlot {
    /// Not part of the top control bar action set.
    None,
    /// Single high-priority primary CTA (`<= 1` allowed).
    Primary,
    /// Secondary logical control group (`<= 3` distinct groups allowed).
    Secondary(u8),
}

/// Semantic widget role stored in [`UiTree`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NodeRole {
    Button,
    Toggle,
    Stepper,
    Tab,
    Panel,
    KpiCell,
    DieTile,
    TableRow,
    Text,
}

/// Single laid-out UI element recorded for hit-testing, focus traversal, and structural audits.
#[derive(Debug, Clone, PartialEq)]
pub struct UiNode {
    pub id: Option<ControlId>,
    pub role: NodeRole,
    pub toolbar_slot: ToolbarSlot,
    pub label: String,
    pub rect: Rect,
    pub state: WidgetState,
    pub interactive: bool,
}

/// Complete laid-out UI tree for a rendered frame.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct UiTree {
    pub nodes: Vec<UiNode>,
    pub focus_order: Vec<ControlId>,
}

impl UiTree {
    /// Creates an empty [`UiTree`] with reusable pre-allocated buffers.
    #[must_use]
    pub fn new() -> Self {
        Self {
            nodes: Vec::with_capacity(128),
            focus_order: Vec::with_capacity(16),
        }
    }

    /// Clears nodes and focus order while keeping backing capacity.
    pub fn clear(&mut self) {
        self.nodes.clear();
        self.focus_order.clear();
    }

    /// Appends a non-interactive structural or text node.
    pub fn push_static(&mut self, role: NodeRole, label: impl Into<String>, rect: Rect) {
        self.nodes.push(UiNode {
            id: None,
            role,
            toolbar_slot: ToolbarSlot::None,
            label: label.into(),
            rect,
            state: WidgetState::Default,
            interactive: false,
        });
    }

    /// Appends an interactive hit-testable control and registers it in `focus_order` if enabled.
    pub fn push_interactive(
        &mut self,
        id: ControlId,
        role: NodeRole,
        toolbar_slot: ToolbarSlot,
        label: impl Into<String>,
        rect: Rect,
        state: WidgetState,
    ) {
        if state != WidgetState::Disabled && !self.focus_order.contains(&id) {
            self.focus_order.push(id);
        }
        self.nodes.push(UiNode {
            id: Some(id),
            role,
            toolbar_slot,
            label: label.into(),
            rect,
            state,
            interactive: true,
        });
    }

    /// Hit-tests `(x, y)` against interactive controls (topmost first).
    #[must_use]
    pub fn hit_test(&self, x: f32, y: f32) -> Option<ControlId> {
        self.nodes
            .iter()
            .rev()
            .find(|n| n.interactive && n.state != WidgetState::Disabled && n.rect.contains(x, y))
            .and_then(|n| n.id)
    }

    /// Looks up a node by [`ControlId`].
    #[must_use]
    pub fn node(&self, id: ControlId) -> Option<&UiNode> {
        self.nodes.iter().find(|n| n.id == Some(id))
    }

    /// Verifies that no two interactive bounding boxes overlap.
    pub fn assert_no_overlaps(&self) -> Result<(), String> {
        let interactive: Vec<&UiNode> = self.nodes.iter().filter(|n| n.interactive).collect();
        for i in 0..interactive.len() {
            for j in (i + 1)..interactive.len() {
                let a = interactive[i];
                let b = interactive[j];
                if a.rect.intersects(b.rect) {
                    return Err(format!(
                        "Interactive overlap between {:?} ({:?}) and {:?} ({:?})",
                        a.id, a.rect, b.id, b.rect
                    ));
                }
            }
        }
        Ok(())
    }

    /// Verifies that every laid-out node stays completely inside `(width, height)`.
    pub fn assert_within_bounds(&self, width: u32, height: u32) -> Result<(), String> {
        let vw = width as f32;
        let vh = height as f32;
        for node in &self.nodes {
            if !node.rect.within(vw, vh) {
                return Err(format!(
                    "Node `{}` ({:?}) escaped viewport {}x{}: {:?}",
                    node.label, node.role, width, height, node.rect
                ));
            }
        }
        Ok(())
    }

    /// Enforces `/anti-slop-design` Axiom 1 (1-to-3 Focus Rule) on the top control bar:
    /// `primary <= 1` and `secondary_groups <= 3`.
    pub fn assert_one_to_three_toolbar(&self) -> Result<(), String> {
        let mut primary_count = 0_usize;
        let mut secondary_groups = Vec::<u8>::with_capacity(4);
        for node in &self.nodes {
            match node.toolbar_slot {
                ToolbarSlot::None => {}
                ToolbarSlot::Primary => primary_count += 1,
                ToolbarSlot::Secondary(group_id) => {
                    if !secondary_groups.contains(&group_id) {
                        secondary_groups.push(group_id);
                    }
                }
            }
        }
        if primary_count > 1 {
            return Err(format!(
                "Toolbar violated 1-to-3 rule: found {primary_count} primary CTAs (max 1)"
            ));
        }
        if secondary_groups.len() > 3 {
            return Err(format!(
                "Toolbar violated 1-to-3 rule: found {} secondary groups (max 3)",
                secondary_groups.len()
            ));
        }
        Ok(())
    }

    /// Audits every node label for zero raw emoji codepoints, zero banned vanity claims,
    /// and zero screaming ALL-CAPS eyebrow labels.
    pub fn assert_no_anti_slop_violations(&self) -> Result<(), String> {
        const BANNED_VANITY: &[&str] = &[
            "99.9% uptime",
            "10x faster",
            "50k+ users",
            "world-class",
            "revolutionary",
        ];
        const BANNED_EYEBROWS: &[&str] = &[
            "OVERVIEW",
            "ANALYTICS",
            "FEATURES",
            "METRICS",
            "SYSTEM STATUS",
            "DASHBOARD",
        ];

        for node in &self.nodes {
            for ch in node.label.chars() {
                if is_emoji_codepoint(ch) {
                    return Err(format!(
                        "Anti-slop violation: raw emoji U+{:X} in `{}`",
                        ch as u32, node.label
                    ));
                }
            }
            let lower = node.label.to_ascii_lowercase();
            for phrase in BANNED_VANITY {
                if lower.contains(phrase) {
                    return Err(format!(
                        "Anti-slop violation: banned vanity phrase `{phrase}` in `{}`",
                        node.label
                    ));
                }
            }
            let trimmed = node.label.trim();
            if BANNED_EYEBROWS.contains(&trimmed) {
                return Err(format!(
                    "Anti-slop violation: screaming ALL-CAPS eyebrow `{trimmed}`"
                ));
            }
        }
        Ok(())
    }
}

/// Interactive UI state tracking current tab, pointer hover/press, keyboard `Tab` focus,
/// and per-control explicit feedback overrides (`Loading`, `Error`, `Success`, `Disabled`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UiState {
    pub view: AppView,
    pub hovered: Option<ControlId>,
    pub focused: Option<ControlId>,
    pub pressed: Option<ControlId>,
    pub overrides: Vec<(ControlId, WidgetState)>,
}

impl Default for UiState {
    fn default() -> Self {
        Self::new()
    }
}

impl UiState {
    #[must_use]
    pub fn new() -> Self {
        Self {
            view: AppView::Live,
            hovered: None,
            focused: None,
            pressed: None,
            overrides: Vec::with_capacity(4),
        }
    }

    /// Sets or clears an explicit per-control override (`Loading`, `Error`, `Success`, `Disabled`).
    pub fn set_override(&mut self, id: ControlId, state: Option<WidgetState>) {
        if let Some(pos) = self.overrides.iter().position(|(k, _)| *k == id) {
            match state {
                Some(s) => self.overrides[pos].1 = s,
                None => {
                    self.overrides.remove(pos);
                }
            }
        } else if let Some(s) = state {
            self.overrides.push((id, s));
        }
    }

    /// Clears all per-control state overrides.
    pub fn clear_overrides(&mut self) {
        self.overrides.clear();
    }

    /// Resolves the active [`WidgetState`] for `id` across all 8 states.
    #[must_use]
    pub fn resolve_state(&self, id: ControlId, base_disabled: bool) -> WidgetState {
        if base_disabled {
            return WidgetState::Disabled;
        }
        if let Some((_, ov)) = self.overrides.iter().find(|(k, _)| *k == id) {
            return *ov;
        }
        if self.pressed == Some(id) {
            return WidgetState::Active;
        }
        if self.focused == Some(id) {
            return WidgetState::FocusVisible;
        }
        if self.hovered == Some(id) {
            return WidgetState::Hover;
        }
        WidgetState::Default
    }

    /// Advances keyboard focus (`Tab`) through `order`.
    pub fn focus_next(&mut self, order: &[ControlId]) {
        if order.is_empty() {
            self.focused = None;
            return;
        }
        self.focused = match self.focused.and_then(|cur| order.iter().position(|&id| id == cur)) {
            Some(idx) => Some(order[(idx + 1) % order.len()]),
            None => Some(order[0]),
        };
    }

    /// Moves keyboard focus backward (`Shift+Tab`) through `order`.
    pub fn focus_prev(&mut self, order: &[ControlId]) {
        if order.is_empty() {
            self.focused = None;
            return;
        }
        self.focused = match self.focused.and_then(|cur| order.iter().position(|&id| id == cur)) {
            Some(0) | None => Some(order[order.len() - 1]),
            Some(idx) => Some(order[idx - 1]),
        };
    }
}

/// Crisp `1.5px`-stroke vector icons replacing all raw emojis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VectorIcon {
    CoreWeirMark,
    GpuChip,
    Shield,
    Bolt,
    Thermometer,
    Play,
    Pause,
    Alert,
}

/// Draws a solid rounded rectangle into `pixmap`.
pub fn fill_rounded_rect(pixmap: &mut Pixmap, rect: Rect, radius: f32, color: ColorU8) {
    if rect.w <= 0.0 || rect.h <= 0.0 || color.alpha() == 0 {
        return;
    }
    if let Some(path) = rounded_rect_path(rect, radius) {
        let mut paint = Paint::default();
        paint.set_color(to_color(color));
        paint.anti_alias = true;
        pixmap.fill_path(&path, &paint, FillRule::Winding, Transform::identity(), None);
    }
}

/// Strokes a rounded rectangle border into `pixmap`.
pub fn stroke_rounded_rect(
    pixmap: &mut Pixmap,
    rect: Rect,
    radius: f32,
    stroke_width: f32,
    color: ColorU8,
) {
    if rect.w <= 0.0 || rect.h <= 0.0 || stroke_width <= 0.0 || color.alpha() == 0 {
        return;
    }
    let inset = stroke_width * 0.5;
    let r = rect.inset(inset);
    if let Some(path) = rounded_rect_path(r, (radius - inset).max(0.0)) {
        let mut paint = Paint::default();
        paint.set_color(to_color(color));
        paint.anti_alias = true;
        let stroke = Stroke {
            width: stroke_width,
            line_cap: LineCap::Round,
            line_join: LineJoin::Round,
            ..Stroke::default()
        };
        pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
    }
}

/// Draws a filled circle into `pixmap`.
pub fn fill_circle(pixmap: &mut Pixmap, cx: f32, cy: f32, radius: f32, color: ColorU8) {
    if radius <= 0.0 || color.alpha() == 0 {
        return;
    }
    if let Some(path) = PathBuilder::from_circle(cx, cy, radius) {
        let mut paint = Paint::default();
        paint.set_color(to_color(color));
        paint.anti_alias = true;
        pixmap.fill_path(&path, &paint, FillRule::Winding, Transform::identity(), None);
    }
}

/// Draws a complete 8-state control shell (background, hairline/accent border, optional 2px
/// keyboard focus ring, and optional loading/error/success status indicator dot).
pub fn draw_control_chrome(
    pixmap: &mut Pixmap,
    rect: Rect,
    radius: f32,
    style: WidgetStyle,
    state: WidgetState,
) {
    let body = if style.inset_px > 0.0 {
        rect.inset(style.inset_px)
    } else {
        rect
    };

    fill_rounded_rect(pixmap, body, radius, style.bg);
    stroke_rounded_rect(pixmap, body, radius, 1.0, style.border);

    if let Some(ring_color) = style.focus_ring {
        let outer = Rect::new(
            rect.x - 2.0,
            rect.y - 2.0,
            rect.w + 4.0,
            rect.h + 4.0,
        );
        stroke_rounded_rect(pixmap, outer, radius + 2.0, FOCUS_RING_WIDTH, ring_color);
    }

    if let Some(dot_color) = style.status_dot {
        if matches!(state, WidgetState::Loading | WidgetState::Error | WidgetState::Success) {
            fill_circle(pixmap, body.x + 8.0, body.y + body.h * 0.5, 3.0, dot_color);
        }
    }
}

/// Draws a crisp `1.5px`-stroke vector icon centered inside `bounds`.
pub fn draw_icon(pixmap: &mut Pixmap, icon: VectorIcon, bounds: Rect, color: ColorU8) {
    let side = bounds.w.min(bounds.h);
    if side < 6.0 || color.alpha() == 0 {
        return;
    }
    let ox = bounds.x + (bounds.w - side) * 0.5;
    let oy = bounds.y + (bounds.h - side) * 0.5;
    let s = side / 16.0;

    let mut pb = PathBuilder::new();
    match icon {
        VectorIcon::CoreWeirMark => {
            // Precision segmented die grid mark
            pb.move_to(ox + 2.0 * s, oy + 2.0 * s);
            pb.line_to(ox + 14.0 * s, oy + 2.0 * s);
            pb.line_to(ox + 14.0 * s, oy + 14.0 * s);
            pb.line_to(ox + 2.0 * s, oy + 14.0 * s);
            pb.close();
            pb.move_to(ox + 7.5 * s, oy + 2.0 * s);
            pb.line_to(ox + 7.5 * s, oy + 14.0 * s);
            pb.move_to(ox + 7.5 * s, oy + 8.0 * s);
            pb.line_to(ox + 14.0 * s, oy + 8.0 * s);
        }
        VectorIcon::GpuChip => {
            pb.move_to(ox + 4.0 * s, oy + 4.0 * s);
            pb.line_to(ox + 12.0 * s, oy + 4.0 * s);
            pb.line_to(ox + 12.0 * s, oy + 12.0 * s);
            pb.line_to(ox + 4.0 * s, oy + 12.0 * s);
            pb.close();
            for pin in [5.5_f32, 8.0, 10.5] {
                pb.move_to(ox + pin * s, oy + 2.0 * s);
                pb.line_to(ox + pin * s, oy + 4.0 * s);
                pb.move_to(ox + pin * s, oy + 12.0 * s);
                pb.line_to(ox + pin * s, oy + 14.0 * s);
                pb.move_to(ox + 2.0 * s, oy + pin * s);
                pb.line_to(ox + 4.0 * s, oy + pin * s);
                pb.move_to(ox + 12.0 * s, oy + pin * s);
                pb.line_to(ox + 14.0 * s, oy + pin * s);
            }
        }
        VectorIcon::Shield => {
            pb.move_to(ox + 8.0 * s, oy + 2.0 * s);
            pb.line_to(ox + 13.5 * s, oy + 4.2 * s);
            pb.line_to(ox + 13.0 * s, oy + 9.2 * s);
            pb.line_to(ox + 8.0 * s, oy + 14.0 * s);
            pb.line_to(ox + 3.0 * s, oy + 9.2 * s);
            pb.line_to(ox + 2.5 * s, oy + 4.2 * s);
            pb.close();
        }
        VectorIcon::Bolt => {
            pb.move_to(ox + 9.2 * s, oy + 1.8 * s);
            pb.line_to(ox + 4.0 * s, oy + 8.8 * s);
            pb.line_to(ox + 8.2 * s, oy + 8.8 * s);
            pb.line_to(ox + 6.8 * s, oy + 14.2 * s);
            pb.line_to(ox + 12.0 * s, oy + 7.2 * s);
            pb.line_to(ox + 7.8 * s, oy + 7.2 * s);
            pb.close();
        }
        VectorIcon::Thermometer => {
            pb.move_to(ox + 8.0 * s, oy + 2.2 * s);
            pb.line_to(ox + 8.0 * s, oy + 10.2 * s);
            pb.move_to(ox + 6.0 * s, oy + 11.8 * s);
            pb.line_to(ox + 8.0 * s, oy + 13.8 * s);
            pb.line_to(ox + 10.0 * s, oy + 11.8 * s);
            pb.line_to(ox + 8.0 * s, oy + 9.8 * s);
            pb.close();
        }
        VectorIcon::Play => {
            pb.move_to(ox + 4.5 * s, oy + 3.0 * s);
            pb.line_to(ox + 12.5 * s, oy + 8.0 * s);
            pb.line_to(ox + 4.5 * s, oy + 13.0 * s);
            pb.close();
        }
        VectorIcon::Pause => {
            pb.move_to(ox + 5.2 * s, oy + 3.2 * s);
            pb.line_to(ox + 5.2 * s, oy + 12.8 * s);
            pb.move_to(ox + 10.8 * s, oy + 3.2 * s);
            pb.line_to(ox + 10.8 * s, oy + 12.8 * s);
        }
        VectorIcon::Alert => {
            pb.move_to(ox + 8.0 * s, oy + 2.2 * s);
            pb.line_to(ox + 14.0 * s, oy + 13.2 * s);
            pb.line_to(ox + 2.0 * s, oy + 13.2 * s);
            pb.close();
            pb.move_to(ox + 8.0 * s, oy + 6.2 * s);
            pb.line_to(ox + 8.0 * s, oy + 9.4 * s);
            pb.move_to(ox + 8.0 * s, oy + 11.2 * s);
            pb.line_to(ox + 8.0 * s, oy + 11.8 * s);
        }
    }

    if let Some(path) = pb.finish() {
        let mut paint = Paint::default();
        paint.set_color(to_color(color));
        paint.anti_alias = true;
        let stroke = Stroke {
            width: 1.5,
            line_cap: LineCap::Round,
            line_join: LineJoin::Round,
            ..Stroke::default()
        };
        pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
    }
}

fn rounded_rect_path(rect: Rect, radius: f32) -> Option<Path> {
    let r = radius.clamp(0.0, (rect.w * 0.5).min(rect.h * 0.5));
    if r <= 0.1 {
        return tiny_skia::Rect::from_xywh(rect.x, rect.y, rect.w, rect.h)
            .map(PathBuilder::from_rect);
    }
    let x0 = rect.x;
    let y0 = rect.y;
    let x1 = rect.right();
    let y1 = rect.bottom();
    let k = r * 0.552_284_8;

    let mut pb = PathBuilder::new();
    pb.move_to(x0 + r, y0);
    pb.line_to(x1 - r, y0);
    pb.cubic_to(x1 - r + k, y0, x1, y0 + r - k, x1, y0 + r);
    pb.line_to(x1, y1 - r);
    pb.cubic_to(x1, y1 - r + k, x1 - r + k, y1, x1 - r, y1);
    pb.line_to(x0 + r, y1);
    pb.cubic_to(x0 + r - k, y1, x0, y1 - r + k, x0, y1 - r);
    pb.line_to(x0, y0 + r);
    pb.cubic_to(x0, y0 + r - k, x0 + r - k, y0, x0 + r, y0);
    pb.close();
    pb.finish()
}

#[inline]
fn is_emoji_codepoint(ch: char) -> bool {
    let cp = ch as u32;
    matches!(
        cp,
        0x1F000..=0x1FAFF | 0x2600..=0x27BF | 0xFE0F
    )
}
