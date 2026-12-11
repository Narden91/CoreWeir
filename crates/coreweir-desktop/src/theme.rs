//! `/anti-slop-design` Archetype B (Obsidian + Precision Emerald) tokens, 8-pt spacing, and 8-state styles.

use tiny_skia::{Color, ColorU8};

/// Helper to construct an opaque `tiny_skia::ColorU8` from 8-bit RGB channels.
#[inline]
#[must_use]
pub const fn rgb(r: u8, g: u8, b: u8) -> ColorU8 {
    ColorU8::from_rgba(r, g, b, 255)
}

/// Helper to construct a translucent `tiny_skia::ColorU8` from 8-bit RGBA channels.
#[inline]
#[must_use]
pub const fn rgba(r: u8, g: u8, b: u8, a: u8) -> ColorU8 {
    ColorU8::from_rgba(r, g, b, a)
}

/// Converts a `ColorU8` token to `tiny_skia::Color`.
#[inline]
#[must_use]
pub fn to_color(c: ColorU8) -> Color {
    Color::from_rgba8(c.red(), c.green(), c.blue(), c.alpha())
}

// -----------------------------------------------------------------------------
// 5 Foundation Tokens — Archetype B: Obsidian + Precision Emerald
// -----------------------------------------------------------------------------

/// Foundation 1: Deep obsidian canvas background (`#0B0D10`).
pub const BG_CANVAS: ColorU8 = rgb(0x0B, 0x0D, 0x10);

/// Foundation 2a: Primary surface panel (`#12151A`).
pub const BG_SURFACE: ColorU8 = rgb(0x12, 0x15, 0x1A);

/// Foundation 2b: Elevated interactive surface (`#181C23`).
pub const BG_ELEVATED: ColorU8 = rgb(0x18, 0x1C, 0x23);

/// Hover elevation tint (`#202630`).
pub const BG_HOVER: ColorU8 = rgb(0x20, 0x26, 0x30);

/// Active/pressed surface (`#0F1318`).
pub const BG_ACTIVE: ColorU8 = rgb(0x0F, 0x13, 0x18);

/// Foundation 3: Primary precision emerald accent (`#10B981`).
pub const ACCENT_PRIMARY: ColorU8 = rgb(0x10, 0xB9, 0x81);
pub const ACCENT_PRIMARY_HOVER: ColorU8 = rgb(0x1E, 0xCE, 0x94);
pub const ACCENT_PRIMARY_ACTIVE: ColorU8 = rgb(0x0A, 0x96, 0x68);
pub const ACCENT_PRIMARY_SUBTLE: ColorU8 = rgba(0x10, 0xB9, 0x81, 0x28);

/// Semantic status tokens (strictly functional, never decorative).
pub const STATUS_CYAN: ColorU8 = rgb(0x38, 0xBD, 0xF8);
pub const STATUS_CYAN_SUBTLE: ColorU8 = rgba(0x38, 0xBD, 0xF8, 0x28);
pub const STATUS_AMBER: ColorU8 = rgb(0xF5, 0x9E, 0x0B);
pub const STATUS_AMBER_SUBTLE: ColorU8 = rgba(0xF5, 0x9E, 0x0B, 0x28);
pub const STATUS_CRIMSON: ColorU8 = rgb(0xEF, 0x44, 0x44);
pub const STATUS_CRIMSON_SUBTLE: ColorU8 = rgba(0xEF, 0x44, 0x44, 0x2C);

/// Foundation 4: Text hierarchy.
pub const TEXT_PRIMARY: ColorU8 = rgb(0xE6, 0xED, 0xF3);
pub const TEXT_SECONDARY: ColorU8 = rgb(0x94, 0xA0, 0xAE);
pub const TEXT_MUTED: ColorU8 = rgb(0x64, 0x70, 0x7D);
/// High-contrast dark ink over `#10B981` primary CTA fills (`> 9:1` WCAG AAA contrast).
pub const TEXT_ON_ACCENT: ColorU8 = rgb(0x08, 0x12, 0x0E);

/// Foundation 5: 1px hairline borders and 2px keyboard focus ring.
pub const BORDER_HAIRLINE: ColorU8 = rgba(0xFF, 0xFF, 0xFF, 0x14);
pub const BORDER_HOVER: ColorU8 = rgba(0xFF, 0xFF, 0xFF, 0x29);
pub const FOCUS_RING: ColorU8 = ACCENT_PRIMARY;
pub const FOCUS_RING_WIDTH: f32 = 2.0;

// -----------------------------------------------------------------------------
// 8-pt / 4-pt Spatial Rhythm & Nested Radii
// -----------------------------------------------------------------------------

pub const SPACE_4: f32 = 4.0;
pub const SPACE_8: f32 = 8.0;
pub const SPACE_12: f32 = 12.0;
pub const SPACE_16: f32 = 16.0;
pub const SPACE_24: f32 = 24.0;
pub const SPACE_32: f32 = 32.0;

pub const TOP_BAR_HEIGHT: f32 = 56.0;
pub const KPI_STRIP_HEIGHT: f32 = 76.0;

pub const RADIUS_PANEL: f32 = 8.0;
pub const RADIUS_CONTROL: f32 = 4.0;
pub const RADIUS_TILE: f32 = 2.0;

/// Nested corner radius formula: `max(0, radius_outer - padding)`.
#[inline]
#[must_use]
pub fn nested_radius(outer_radius: f32, padding: f32) -> f32 {
    (outer_radius - padding).max(0.0)
}

// -----------------------------------------------------------------------------
// 8-State Interactive Feedback System
// -----------------------------------------------------------------------------

/// Complete 8-state interactive primitive states required by `/anti-slop-design`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WidgetState {
    Default,
    Hover,
    FocusVisible,
    Active,
    Disabled,
    Loading,
    Error,
    Success,
}

impl WidgetState {
    /// Canonical list of all 8 interactive states in deterministic order.
    pub const ALL: [Self; 8] = [
        Self::Default,
        Self::Hover,
        Self::FocusVisible,
        Self::Active,
        Self::Disabled,
        Self::Loading,
        Self::Error,
        Self::Success,
    ];
}

/// Visual role of an interactive control.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WidgetTone {
    /// Single high-priority primary CTA (`ACCENT_PRIMARY` fill).
    Primary,
    /// Secondary toolbar/panel action (`BG_ELEVATED` fill, hairline border).
    Secondary,
    /// Selected tab or armed toggle (`ACCENT_PRIMARY_SUBTLE` fill, emerald border).
    Selected,
}

/// Resolved concrete paint properties for rendering a control in one of the 8 [`WidgetState`]s.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WidgetStyle {
    pub bg: ColorU8,
    pub border: ColorU8,
    pub fg: ColorU8,
    pub focus_ring: Option<ColorU8>,
    pub inset_px: f32,
    pub status_dot: Option<ColorU8>,
}

/// Resolves exact Archetype B surface, border, ink, focus ring, and tactile inset for `(tone, state)`.
#[must_use]
pub fn resolve_widget_style(tone: WidgetTone, state: WidgetState) -> WidgetStyle {
    match (tone, state) {
        // Primary CTA
        (WidgetTone::Primary, WidgetState::Default) => WidgetStyle {
            bg: ACCENT_PRIMARY,
            border: ACCENT_PRIMARY,
            fg: TEXT_ON_ACCENT,
            focus_ring: None,
            inset_px: 0.0,
            status_dot: None,
        },
        (WidgetTone::Primary, WidgetState::Hover) => WidgetStyle {
            bg: ACCENT_PRIMARY_HOVER,
            border: rgb(0x6E, 0xE7, 0xB7),
            fg: TEXT_ON_ACCENT,
            focus_ring: None,
            inset_px: 0.0,
            status_dot: None,
        },
        (WidgetTone::Primary, WidgetState::FocusVisible) => WidgetStyle {
            bg: ACCENT_PRIMARY,
            border: TEXT_PRIMARY,
            fg: TEXT_ON_ACCENT,
            focus_ring: Some(FOCUS_RING),
            inset_px: 0.0,
            status_dot: None,
        },
        (WidgetTone::Primary, WidgetState::Active) => WidgetStyle {
            bg: ACCENT_PRIMARY_ACTIVE,
            border: ACCENT_PRIMARY,
            fg: TEXT_ON_ACCENT,
            focus_ring: None,
            inset_px: 1.5,
            status_dot: None,
        },
        (WidgetTone::Primary, WidgetState::Disabled) => WidgetStyle {
            bg: BG_ELEVATED,
            border: BORDER_HAIRLINE,
            fg: TEXT_MUTED,
            focus_ring: None,
            inset_px: 0.0,
            status_dot: None,
        },
        (WidgetTone::Primary, WidgetState::Loading) => WidgetStyle {
            bg: ACCENT_PRIMARY_ACTIVE,
            border: STATUS_CYAN,
            fg: TEXT_ON_ACCENT,
            focus_ring: None,
            inset_px: 0.0,
            status_dot: Some(STATUS_CYAN),
        },
        (WidgetTone::Primary, WidgetState::Error) => WidgetStyle {
            bg: STATUS_CRIMSON,
            border: rgb(0xFC, 0xA5, 0xA5),
            fg: TEXT_PRIMARY,
            focus_ring: None,
            inset_px: 0.0,
            status_dot: Some(TEXT_PRIMARY),
        },
        (WidgetTone::Primary, WidgetState::Success) => WidgetStyle {
            bg: rgb(0x05, 0x96, 0x69),
            border: rgb(0x6E, 0xE7, 0xB7),
            fg: TEXT_PRIMARY,
            focus_ring: None,
            inset_px: 0.0,
            status_dot: Some(rgb(0xA7, 0xF3, 0xD0)),
        },

        // Selected tab / armed toggle
        (WidgetTone::Selected, WidgetState::Default) => WidgetStyle {
            bg: ACCENT_PRIMARY_SUBTLE,
            border: ACCENT_PRIMARY,
            fg: TEXT_PRIMARY,
            focus_ring: None,
            inset_px: 0.0,
            status_dot: Some(ACCENT_PRIMARY),
        },
        (WidgetTone::Selected, WidgetState::Hover) => WidgetStyle {
            bg: rgba(0x10, 0xB9, 0x81, 0x3C),
            border: ACCENT_PRIMARY_HOVER,
            fg: TEXT_PRIMARY,
            focus_ring: None,
            inset_px: 0.0,
            status_dot: Some(ACCENT_PRIMARY_HOVER),
        },
        (WidgetTone::Selected, WidgetState::FocusVisible) => WidgetStyle {
            bg: ACCENT_PRIMARY_SUBTLE,
            border: ACCENT_PRIMARY,
            fg: TEXT_PRIMARY,
            focus_ring: Some(FOCUS_RING),
            inset_px: 0.0,
            status_dot: Some(ACCENT_PRIMARY),
        },
        (WidgetTone::Selected, WidgetState::Active) => WidgetStyle {
            bg: rgba(0x10, 0xB9, 0x81, 0x1E),
            border: ACCENT_PRIMARY_ACTIVE,
            fg: TEXT_PRIMARY,
            focus_ring: None,
            inset_px: 1.5,
            status_dot: Some(ACCENT_PRIMARY),
        },
        (WidgetTone::Selected, WidgetState::Disabled) => WidgetStyle {
            bg: BG_SURFACE,
            border: BORDER_HAIRLINE,
            fg: TEXT_MUTED,
            focus_ring: None,
            inset_px: 0.0,
            status_dot: None,
        },
        (WidgetTone::Selected, WidgetState::Loading) => WidgetStyle {
            bg: STATUS_CYAN_SUBTLE,
            border: STATUS_CYAN,
            fg: TEXT_PRIMARY,
            focus_ring: None,
            inset_px: 0.0,
            status_dot: Some(STATUS_CYAN),
        },
        (WidgetTone::Selected, WidgetState::Error) => WidgetStyle {
            bg: STATUS_CRIMSON_SUBTLE,
            border: STATUS_CRIMSON,
            fg: TEXT_PRIMARY,
            focus_ring: None,
            inset_px: 0.0,
            status_dot: Some(STATUS_CRIMSON),
        },
        (WidgetTone::Selected, WidgetState::Success) => WidgetStyle {
            bg: rgba(0x10, 0xB9, 0x81, 0x42),
            border: rgb(0x6E, 0xE7, 0xB7),
            fg: TEXT_PRIMARY,
            focus_ring: None,
            inset_px: 0.0,
            status_dot: Some(rgb(0x6E, 0xE7, 0xB7)),
        },

        // Secondary control
        (WidgetTone::Secondary, WidgetState::Default) => WidgetStyle {
            bg: BG_ELEVATED,
            border: BORDER_HAIRLINE,
            fg: TEXT_PRIMARY,
            focus_ring: None,
            inset_px: 0.0,
            status_dot: None,
        },
        (WidgetTone::Secondary, WidgetState::Hover) => WidgetStyle {
            bg: BG_HOVER,
            border: BORDER_HOVER,
            fg: TEXT_PRIMARY,
            focus_ring: None,
            inset_px: 0.0,
            status_dot: None,
        },
        (WidgetTone::Secondary, WidgetState::FocusVisible) => WidgetStyle {
            bg: BG_ELEVATED,
            border: ACCENT_PRIMARY,
            fg: TEXT_PRIMARY,
            focus_ring: Some(FOCUS_RING),
            inset_px: 0.0,
            status_dot: None,
        },
        (WidgetTone::Secondary, WidgetState::Active) => WidgetStyle {
            bg: BG_ACTIVE,
            border: BORDER_HOVER,
            fg: TEXT_SECONDARY,
            focus_ring: None,
            inset_px: 1.5,
            status_dot: None,
        },
        (WidgetTone::Secondary, WidgetState::Disabled) => WidgetStyle {
            bg: BG_SURFACE,
            border: rgba(0xFF, 0xFF, 0xFF, 0x0A),
            fg: TEXT_MUTED,
            focus_ring: None,
            inset_px: 0.0,
            status_dot: None,
        },
        (WidgetTone::Secondary, WidgetState::Loading) => WidgetStyle {
            bg: STATUS_CYAN_SUBTLE,
            border: STATUS_CYAN,
            fg: TEXT_PRIMARY,
            focus_ring: None,
            inset_px: 0.0,
            status_dot: Some(STATUS_CYAN),
        },
        (WidgetTone::Secondary, WidgetState::Error) => WidgetStyle {
            bg: STATUS_CRIMSON_SUBTLE,
            border: STATUS_CRIMSON,
            fg: TEXT_PRIMARY,
            focus_ring: None,
            inset_px: 0.0,
            status_dot: Some(STATUS_CRIMSON),
        },
        (WidgetTone::Secondary, WidgetState::Success) => WidgetStyle {
            bg: ACCENT_PRIMARY_SUBTLE,
            border: ACCENT_PRIMARY,
            fg: TEXT_PRIMARY,
            focus_ring: None,
            inset_px: 0.0,
            status_dot: Some(ACCENT_PRIMARY),
        },
    }
}
