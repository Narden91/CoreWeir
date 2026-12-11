//! Safe text rasterization (`AbGlyph` system font probing + deterministic `Bitmap8x14` fallback)
//! with a strictly bounded 512-entry glyph coverage cache.

use std::collections::{HashMap, VecDeque};
use std::path::Path;

use ab_glyph::{Font, FontVec, PxScale, ScaleFont};
use tiny_skia::{ColorU8, Pixmap};

/// Hard cap on cached glyph coverage masks (bounded memory, zero unbounded growth).
pub const MAX_GLYPH_CACHE_ENTRIES: usize = 512;

/// Font family role (`UI Sans` vs `Tabular Mono`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FontRole {
    Ui = 0,
    Mono = 1,
}

/// Unified text rasterizer supporting OS SFNT fonts (`TTF`/`OTF`/`TTC`) and a
/// zero-dependency deterministic 8x14 ASCII bitmap fallback.
#[derive(Debug)]
pub enum TextRasterizer {
    AbGlyph(FontVec),
    Bitmap8x14,
}

impl TextRasterizer {
    /// Parses TTF, OTF, or TTC (face index `0`) font bytes into [`TextRasterizer::AbGlyph`].
    #[must_use]
    pub fn from_font_bytes(bytes: Vec<u8>) -> Option<Self> {
        FontVec::try_from_vec_and_index(bytes, 0)
            .ok()
            .map(Self::AbGlyph)
    }

    /// Probes standard OS font locations for the given [`FontRole`], falling back to [`Self::Bitmap8x14`].
    #[must_use]
    pub fn probe_system(role: FontRole) -> Self {
        for path in candidate_font_paths(std::env::consts::OS, role) {
            if let Ok(bytes) = std::fs::read(Path::new(path)) {
                if let Some(rast) = Self::from_font_bytes(bytes) {
                    return rast;
                }
            }
        }
        Self::Bitmap8x14
    }

    /// Returns `true` when backed by an `ab_glyph::FontVec` system font.
    #[inline]
    #[must_use]
    pub fn is_ab_glyph(&self) -> bool {
        matches!(self, Self::AbGlyph(_))
    }

    /// Measures horizontal advance width in pixels for `text` at `size_px`.
    #[must_use]
    pub fn measure_width(&self, text: &str, size_px: f32) -> f32 {
        let size_px = size_px.max(8.0);
        match self {
            Self::AbGlyph(font) => {
                let scaled = font.as_scaled(PxScale::from(size_px));
                let tab_digit_adv = tabular_digit_advance(&scaled);
                let mut width = 0.0_f32;
                let mut prev = None;
                for ch in text.chars() {
                    let gid = font.glyph_id(ch);
                    if let Some(p) = prev {
                        if !ch.is_ascii_digit() {
                            width += scaled.kern(p, gid);
                        }
                    }
                    let adv = if ch.is_ascii_digit() {
                        tab_digit_adv.max(scaled.h_advance(gid))
                    } else {
                        scaled.h_advance(gid)
                    };
                    width += adv;
                    prev = Some(gid);
                }
                width
            }
            Self::Bitmap8x14 => {
                let scale = bitmap_scale(size_px);
                (text.chars().count() as f32) * (8.0 * scale)
            }
        }
    }

    /// Approximate vertical line height in pixels for `size_px`.
    #[inline]
    #[must_use]
    pub fn line_height(&self, size_px: f32) -> f32 {
        let size_px = size_px.max(8.0);
        match self {
            Self::AbGlyph(font) => {
                let scaled = font.as_scaled(PxScale::from(size_px));
                (scaled.ascent() - scaled.descent()).max(size_px)
            }
            Self::Bitmap8x14 => 14.0 * bitmap_scale(size_px),
        }
    }

    /// Draws `text` with top-left origin `(x, y)` into `pixmap`, returning total horizontal advance.
    #[allow(clippy::too_many_arguments)]
    pub fn draw_text(
        &self,
        pixmap: &mut Pixmap,
        x: f32,
        y: f32,
        size_px: f32,
        text: &str,
        color: ColorU8,
        cache: &mut GlyphCache,
        role: FontRole,
    ) -> f32 {
        self.draw_text_clipped(pixmap, x, y, size_px, text, color, f32::INFINITY, cache, role)
    }

    /// Draws `text` truncated cleanly to `max_width` pixels with top-left origin `(x, y)`.
    #[allow(clippy::too_many_arguments)]
    pub fn draw_text_clipped(
        &self,
        pixmap: &mut Pixmap,
        x: f32,
        y: f32,
        size_px: f32,
        text: &str,
        color: ColorU8,
        max_width: f32,
        cache: &mut GlyphCache,
        role: FontRole,
    ) -> f32 {
        if text.is_empty() || max_width <= 0.0 || color.alpha() == 0 {
            return 0.0;
        }
        let size_px = size_px.max(8.0);

        match self {
            Self::AbGlyph(font) => {
                let scaled = font.as_scaled(PxScale::from(size_px));
                let ascent = scaled.ascent();
                let baseline_y = y + ascent;
                let tab_digit_adv = tabular_digit_advance(&scaled);
                let size_tenths = (size_px * 10.0).round().clamp(80.0, 2000.0) as u16;
                let mut cursor_x = x;
                let mut prev = None;

                for ch in text.chars() {
                    let gid = font.glyph_id(ch);
                    let kern = match prev {
                        Some(p) if !ch.is_ascii_digit() => scaled.kern(p, gid),
                        _ => 0.0,
                    };
                    let adv = if ch.is_ascii_digit() {
                        tab_digit_adv.max(scaled.h_advance(gid))
                    } else {
                        scaled.h_advance(gid)
                    };
                    if (cursor_x - x) + kern + adv > max_width {
                        break;
                    }
                    cursor_x += kern;

                    let key = GlyphCacheKey {
                        role,
                        ch,
                        size_tenths,
                    };
                    let glyph = cache.get_or_insert(key, || {
                        rasterize_ab_glyph(font, size_px, ch)
                    });

                    // Center digit inside tabular advance cell when needed.
                    let pad_x = if ch.is_ascii_digit() {
                        ((adv - glyph.raw_advance) * 0.5).max(0.0)
                    } else {
                        0.0
                    };

                    if glyph.width > 0 && glyph.height > 0 {
                        let gx = (cursor_x + pad_x + glyph.xmin as f32).round() as i32;
                        let gy = (baseline_y + glyph.ymin as f32).round() as i32;
                        blit_alpha_mask(
                            pixmap,
                            gx,
                            gy,
                            glyph.width,
                            glyph.height,
                            &glyph.alpha,
                            color,
                        );
                    }
                    cursor_x += adv;
                    prev = Some(gid);
                }
                cursor_x - x
            }
            Self::Bitmap8x14 => {
                let scale = bitmap_scale(size_px);
                let cell_w = 8.0 * scale;
                let mut cursor_x = x;
                for ch in text.chars() {
                    if (cursor_x - x) + cell_w > max_width {
                        break;
                    }
                    blit_bitmap_char(pixmap, cursor_x, y, scale, ch, color);
                    cursor_x += cell_w;
                }
                cursor_x - x
            }
        }
    }
}

/// Pair of UI sans and tabular monospace rasterizers sharing a bounded glyph cache.
#[derive(Debug)]
pub struct FontBank {
    pub ui: TextRasterizer,
    pub mono: TextRasterizer,
    pub cache: GlyphCache,
}

impl Default for FontBank {
    fn default() -> Self {
        Self::probe_system()
    }
}

impl FontBank {
    /// Probes OS fonts for UI sans and tabular mono, falling back cleanly to `Bitmap8x14`.
    #[must_use]
    pub fn probe_system() -> Self {
        Self {
            ui: TextRasterizer::probe_system(FontRole::Ui),
            mono: TextRasterizer::probe_system(FontRole::Mono),
            cache: GlyphCache::new(),
        }
    }

    /// Deterministic pure-bitmap font bank (useful for testing `Bitmap8x14` directly).
    #[must_use]
    pub fn bitmap_only() -> Self {
        Self {
            ui: TextRasterizer::Bitmap8x14,
            mono: TextRasterizer::Bitmap8x14,
            cache: GlyphCache::new(),
        }
    }

    /// Returns the [`TextRasterizer`] for `role`.
    #[inline]
    #[must_use]
    pub fn for_role(&self, role: FontRole) -> &TextRasterizer {
        match role {
            FontRole::Ui => &self.ui,
            FontRole::Mono => &self.mono,
        }
    }
}

/// Key uniquely identifying a cached rasterized glyph mask.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GlyphCacheKey {
    pub role: FontRole,
    pub ch: char,
    pub size_tenths: u16,
}

/// Cached coverage mask for a single glyph.
#[derive(Debug, Clone)]
pub struct CachedGlyph {
    pub width: u32,
    pub height: u32,
    pub xmin: i32,
    pub ymin: i32,
    pub raw_advance: f32,
    pub alpha: Vec<u8>,
}

/// FIFO-evicting glyph coverage cache hard-capped at [`MAX_GLYPH_CACHE_ENTRIES`] (`512`).
#[derive(Debug, Clone)]
pub struct GlyphCache {
    map: HashMap<GlyphCacheKey, CachedGlyph>,
    order: VecDeque<GlyphCacheKey>,
}

impl Default for GlyphCache {
    fn default() -> Self {
        Self::new()
    }
}

impl GlyphCache {
    /// Creates an empty bounded glyph cache (`capacity = 512`).
    #[must_use]
    pub fn new() -> Self {
        Self {
            map: HashMap::with_capacity(MAX_GLYPH_CACHE_ENTRIES),
            order: VecDeque::with_capacity(MAX_GLYPH_CACHE_ENTRIES),
        }
    }

    /// Current number of cached glyph entries (always `<= 512`).
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.map.len()
    }

    /// Returns `true` if no glyphs are cached.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    /// Retrieves a cached glyph or computes and inserts it while enforcing `len() <= 512`.
    pub fn get_or_insert<F>(&mut self, key: GlyphCacheKey, build: F) -> &CachedGlyph
    where
        F: FnOnce() -> CachedGlyph,
    {
        if !self.map.contains_key(&key) {
            if self.order.len() >= MAX_GLYPH_CACHE_ENTRIES {
                if let Some(evict) = self.order.pop_front() {
                    self.map.remove(&evict);
                }
            }
            let glyph = build();
            self.order.push_back(key);
            self.map.insert(key, glyph);
        }
        &self.map[&key]
    }
}

/// Returns candidate OS font paths for the target OS and font role.
#[must_use]
pub fn candidate_font_paths(os: &str, role: FontRole) -> &'static [&'static str] {
    match (os, role) {
        ("windows", FontRole::Ui) => &[
            r"C:\Windows\Fonts\segoeui.ttf",
            r"C:\Windows\Fonts\arial.ttf",
            r"C:\Windows\Fonts\tahoma.ttf",
        ],
        ("windows", FontRole::Mono) => &[
            r"C:\Windows\Fonts\CascadiaMono.ttf",
            r"C:\Windows\Fonts\cascadiamono.ttf",
            r"C:\Windows\Fonts\consola.ttf",
            r"C:\Windows\Fonts\lucon.ttf",
        ],
        ("linux", FontRole::Ui) => &[
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            "/usr/share/fonts/TTF/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
        ],
        ("linux", FontRole::Mono) => &[
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
            "/usr/share/fonts/truetype/jetbrains-mono/JetBrainsMono-Regular.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
            "/usr/share/fonts/TTF/DejaVuSansMono.ttf",
        ],
        ("macos", FontRole::Ui) => &[
            "/System/Library/Fonts/SFNS.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "/Library/Fonts/Arial.ttf",
        ],
        ("macos", FontRole::Mono) => &[
            "/System/Library/Fonts/Menlo.ttc",
            "/System/Library/Fonts/Monaco.ttf",
            "/Library/Fonts/SF-Mono-Regular.otf",
        ],
        _ => &[],
    }
}

fn tabular_digit_advance(scaled: &ab_glyph::PxScaleFont<&FontVec>) -> f32 {
    let mut max_adv = 0.0_f32;
    for d in '0'..='9' {
        max_adv = max_adv.max(scaled.h_advance(scaled.font().glyph_id(d)));
    }
    max_adv
}

fn rasterize_ab_glyph(font: &FontVec, size_px: f32, ch: char) -> CachedGlyph {
    let scaled = font.as_scaled(PxScale::from(size_px));
    let gid = font.glyph_id(ch);
    let raw_advance = scaled.h_advance(gid);
    let glyph = gid.with_scale_and_position(PxScale::from(size_px), ab_glyph::point(0.0, 0.0));

    if let Some(outlined) = font.outline_glyph(glyph) {
        let bounds = outlined.px_bounds();
        let w = (bounds.max.x - bounds.min.x).ceil().max(0.0) as u32;
        let h = (bounds.max.y - bounds.min.y).ceil().max(0.0) as u32;
        if w == 0 || h == 0 {
            return CachedGlyph {
                width: 0,
                height: 0,
                xmin: 0,
                ymin: 0,
                raw_advance,
                alpha: Vec::new(),
            };
        }
        let mut alpha = vec![0_u8; (w as usize) * (h as usize)];
        outlined.draw(|gx, gy, cov| {
            let idx = (gy as usize) * (w as usize) + (gx as usize);
            if let Some(slot) = alpha.get_mut(idx) {
                *slot = (cov.clamp(0.0, 1.0) * 255.0).round() as u8;
            }
        });
        CachedGlyph {
            width: w,
            height: h,
            xmin: bounds.min.x.floor() as i32,
            ymin: bounds.min.y.floor() as i32,
            raw_advance,
            alpha,
        }
    } else {
        CachedGlyph {
            width: 0,
            height: 0,
            xmin: 0,
            ymin: 0,
            raw_advance,
            alpha: Vec::new(),
        }
    }
}

fn blit_alpha_mask(
    pixmap: &mut Pixmap,
    gx: i32,
    gy: i32,
    w: u32,
    h: u32,
    alpha: &[u8],
    color: ColorU8,
) {
    let pw = pixmap.width() as i32;
    let ph = pixmap.height() as i32;
    let data = pixmap.data_mut();

    let sr = f32::from(color.red()) / 255.0;
    let sg = f32::from(color.green()) / 255.0;
    let sb = f32::from(color.blue()) / 255.0;
    let sa = f32::from(color.alpha()) / 255.0;

    for row in 0..h as i32 {
        let py = gy + row;
        if py < 0 || py >= ph {
            continue;
        }
        for col in 0..w as i32 {
            let px = gx + col;
            if px < 0 || px >= pw {
                continue;
            }
            let cov = alpha[(row as usize) * (w as usize) + (col as usize)];
            if cov == 0 {
                continue;
            }
            let src_a = (f32::from(cov) / 255.0) * sa;
            let inv_a = 1.0 - src_a;
            let offset = ((py as usize) * (pw as usize) + (px as usize)) * 4;

            // `tiny_skia::Pixmap` stores premultiplied RGBA8888.
            let dr = f32::from(data[offset]) / 255.0;
            let dg = f32::from(data[offset + 1]) / 255.0;
            let db = f32::from(data[offset + 2]) / 255.0;
            let da = f32::from(data[offset + 3]) / 255.0;

            let out_r = (sr * src_a + dr * inv_a).clamp(0.0, 1.0);
            let out_g = (sg * src_a + dg * inv_a).clamp(0.0, 1.0);
            let out_b = (sb * src_a + db * inv_a).clamp(0.0, 1.0);
            let out_a = (src_a + da * inv_a).clamp(0.0, 1.0);

            data[offset] = (out_r * 255.0).round() as u8;
            data[offset + 1] = (out_g * 255.0).round() as u8;
            data[offset + 2] = (out_b * 255.0).round() as u8;
            data[offset + 3] = (out_a * 255.0).round() as u8;
        }
    }
}

#[inline]
fn bitmap_scale(size_px: f32) -> f32 {
    (size_px / 14.0).clamp(0.85, 2.5)
}

fn blit_bitmap_char(pixmap: &mut Pixmap, x: f32, y: f32, scale: f32, ch: char, color: ColorU8) {
    let rows = bitmap_glyph_rows(ch);
    let pw = pixmap.width() as i32;
    let ph = pixmap.height() as i32;
    let data = pixmap.data_mut();

    let sr = f32::from(color.red()) / 255.0;
    let sg = f32::from(color.green()) / 255.0;
    let sb = f32::from(color.blue()) / 255.0;
    let sa = f32::from(color.alpha()) / 255.0;

    let dst_w = (8.0 * scale).round().max(1.0) as i32;
    let dst_h = (14.0 * scale).round().max(1.0) as i32;
    let ox = x.round() as i32;
    let oy = y.round() as i32;

    for dy in 0..dst_h {
        let py = oy + dy;
        if py < 0 || py >= ph {
            continue;
        }
        let src_y = ((dy as f32 / dst_h as f32) * 14.0).floor() as usize;
        let bits = rows[src_y.min(13)];
        if bits == 0 {
            continue;
        }
        for dx in 0..dst_w {
            let px = ox + dx;
            if px < 0 || px >= pw {
                continue;
            }
            let src_x = ((dx as f32 / dst_w as f32) * 8.0).floor() as u8;
            if ((bits >> (7 - src_x.min(7))) & 1) == 0 {
                continue;
            }
            let offset = ((py as usize) * (pw as usize) + (px as usize)) * 4;
            let inv_a = 1.0 - sa;
            let dr = f32::from(data[offset]) / 255.0;
            let dg = f32::from(data[offset + 1]) / 255.0;
            let db = f32::from(data[offset + 2]) / 255.0;
            let da = f32::from(data[offset + 3]) / 255.0;

            data[offset] = ((sr * sa + dr * inv_a).clamp(0.0, 1.0) * 255.0).round() as u8;
            data[offset + 1] = ((sg * sa + dg * inv_a).clamp(0.0, 1.0) * 255.0).round() as u8;
            data[offset + 2] = ((sb * sa + db * inv_a).clamp(0.0, 1.0) * 255.0).round() as u8;
            data[offset + 3] = ((sa + da * inv_a).clamp(0.0, 1.0) * 255.0).round() as u8;
        }
    }
}

/// Deterministic 8x14 ASCII bitmap glyphs (`0x20..=0x7E`), MSB = leftmost pixel.
fn bitmap_glyph_rows(ch: char) -> [u8; 14] {
    match ch {
        ' ' => [0x00; 14],
        '!' => [0x00, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x00, 0x18, 0x18, 0x00, 0x00, 0x00],
        '"' => [0x00, 0x66, 0x66, 0x66, 0x24, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00],
        '#' => [0x00, 0x00, 0x24, 0x24, 0x7E, 0x24, 0x24, 0x7E, 0x24, 0x24, 0x00, 0x00, 0x00, 0x00],
        '$' => [0x00, 0x18, 0x3E, 0x58, 0x58, 0x3C, 0x1A, 0x1A, 0x7C, 0x18, 0x18, 0x00, 0x00, 0x00],
        '%' => [0x00, 0x00, 0x62, 0x64, 0x08, 0x10, 0x20, 0x4C, 0x8C, 0x00, 0x00, 0x00, 0x00, 0x00],
        '&' => [0x00, 0x38, 0x44, 0x44, 0x38, 0x50, 0x4A, 0x44, 0x3A, 0x00, 0x00, 0x00, 0x00, 0x00],
        '\'' => [0x00, 0x18, 0x18, 0x10, 0x20, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00],
        '(' => [0x00, 0x0C, 0x18, 0x30, 0x30, 0x30, 0x30, 0x30, 0x18, 0x0C, 0x00, 0x00, 0x00, 0x00],
        ')' => [0x00, 0x30, 0x18, 0x0C, 0x0C, 0x0C, 0x0C, 0x0C, 0x18, 0x30, 0x00, 0x00, 0x00, 0x00],
        '*' => [0x00, 0x00, 0x00, 0x66, 0x3C, 0xFF, 0x3C, 0x66, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00],
        '+' => [0x00, 0x00, 0x00, 0x18, 0x18, 0x7E, 0x18, 0x18, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00],
        ',' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x18, 0x18, 0x10, 0x20, 0x00, 0x00],
        '-' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x7E, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x18, 0x18, 0x00, 0x00, 0x00, 0x00],
        '/' => [0x00, 0x00, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x00, 0x00, 0x00, 0x00, 0x00],
        '0' => [0x00, 0x3C, 0x66, 0x6E, 0x76, 0x66, 0x66, 0x66, 0x66, 0x3C, 0x00, 0x00, 0x00, 0x00],
        '1' => [0x00, 0x18, 0x38, 0x58, 0x18, 0x18, 0x18, 0x18, 0x18, 0x7E, 0x00, 0x00, 0x00, 0x00],
        '2' => [0x00, 0x3C, 0x66, 0x06, 0x0C, 0x18, 0x30, 0x60, 0x66, 0x7E, 0x00, 0x00, 0x00, 0x00],
        '3' => [0x00, 0x3C, 0x66, 0x06, 0x1C, 0x06, 0x06, 0x06, 0x66, 0x3C, 0x00, 0x00, 0x00, 0x00],
        '4' => [0x00, 0x0C, 0x1C, 0x3C, 0x6C, 0x6C, 0x7E, 0x0C, 0x0C, 0x1E, 0x00, 0x00, 0x00, 0x00],
        '5' => [0x00, 0x7E, 0x60, 0x60, 0x7C, 0x06, 0x06, 0x06, 0x66, 0x3C, 0x00, 0x00, 0x00, 0x00],
        '6' => [0x00, 0x3C, 0x66, 0x60, 0x7C, 0x66, 0x66, 0x66, 0x66, 0x3C, 0x00, 0x00, 0x00, 0x00],
        '7' => [0x00, 0x7E, 0x66, 0x06, 0x0C, 0x18, 0x18, 0x18, 0x18, 0x18, 0x00, 0x00, 0x00, 0x00],
        '8' => [0x00, 0x3C, 0x66, 0x66, 0x3C, 0x66, 0x66, 0x66, 0x66, 0x3C, 0x00, 0x00, 0x00, 0x00],
        '9' => [0x00, 0x3C, 0x66, 0x66, 0x66, 0x3E, 0x06, 0x06, 0x66, 0x3C, 0x00, 0x00, 0x00, 0x00],
        ':' => [0x00, 0x00, 0x00, 0x18, 0x18, 0x00, 0x00, 0x18, 0x18, 0x00, 0x00, 0x00, 0x00, 0x00],
        ';' => [0x00, 0x00, 0x00, 0x18, 0x18, 0x00, 0x00, 0x18, 0x18, 0x10, 0x20, 0x00, 0x00, 0x00],
        '<' => [0x00, 0x00, 0x06, 0x0C, 0x18, 0x30, 0x18, 0x0C, 0x06, 0x00, 0x00, 0x00, 0x00, 0x00],
        '=' => [0x00, 0x00, 0x00, 0x00, 0x7E, 0x00, 0x7E, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00],
        '>' => [0x00, 0x00, 0x60, 0x30, 0x18, 0x0C, 0x18, 0x30, 0x60, 0x00, 0x00, 0x00, 0x00, 0x00],
        '?' => [0x00, 0x3C, 0x66, 0x06, 0x0C, 0x18, 0x18, 0x00, 0x18, 0x18, 0x00, 0x00, 0x00, 0x00],
        '@' => [0x00, 0x3C, 0x66, 0x6E, 0x6A, 0x6E, 0x60, 0x62, 0x3C, 0x00, 0x00, 0x00, 0x00, 0x00],
        'A' => [0x00, 0x18, 0x3C, 0x66, 0x66, 0x7E, 0x66, 0x66, 0x66, 0x66, 0x00, 0x00, 0x00, 0x00],
        'B' => [0x00, 0x7C, 0x66, 0x66, 0x7C, 0x66, 0x66, 0x66, 0x66, 0x7C, 0x00, 0x00, 0x00, 0x00],
        'C' => [0x00, 0x3C, 0x66, 0x60, 0x60, 0x60, 0x60, 0x60, 0x66, 0x3C, 0x00, 0x00, 0x00, 0x00],
        'D' => [0x00, 0x78, 0x6C, 0x66, 0x66, 0x66, 0x66, 0x66, 0x6C, 0x78, 0x00, 0x00, 0x00, 0x00],
        'E' => [0x00, 0x7E, 0x60, 0x60, 0x7C, 0x60, 0x60, 0x60, 0x60, 0x7E, 0x00, 0x00, 0x00, 0x00],
        'F' => [0x00, 0x7E, 0x60, 0x60, 0x7C, 0x60, 0x60, 0x60, 0x60, 0x60, 0x00, 0x00, 0x00, 0x00],
        'G' => [0x00, 0x3C, 0x66, 0x60, 0x60, 0x6E, 0x66, 0x66, 0x66, 0x3E, 0x00, 0x00, 0x00, 0x00],
        'H' => [0x00, 0x66, 0x66, 0x66, 0x7E, 0x66, 0x66, 0x66, 0x66, 0x66, 0x00, 0x00, 0x00, 0x00],
        'I' => [0x00, 0x3C, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x3C, 0x00, 0x00, 0x00, 0x00],
        'J' => [0x00, 0x1E, 0x0C, 0x0C, 0x0C, 0x0C, 0x0C, 0x6C, 0x6C, 0x38, 0x00, 0x00, 0x00, 0x00],
        'K' => [0x00, 0x66, 0x6C, 0x78, 0x70, 0x70, 0x78, 0x6C, 0x66, 0x66, 0x00, 0x00, 0x00, 0x00],
        'L' => [0x00, 0x60, 0x60, 0x60, 0x60, 0x60, 0x60, 0x60, 0x60, 0x7E, 0x00, 0x00, 0x00, 0x00],
        'M' => [0x00, 0xC6, 0xEE, 0xFE, 0xD6, 0xC6, 0xC6, 0xC6, 0xC6, 0xC6, 0x00, 0x00, 0x00, 0x00],
        'N' => [0x00, 0x66, 0x76, 0x7E, 0x7E, 0x6E, 0x66, 0x66, 0x66, 0x66, 0x00, 0x00, 0x00, 0x00],
        'O' => [0x00, 0x3C, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x3C, 0x00, 0x00, 0x00, 0x00],
        'P' => [0x00, 0x7C, 0x66, 0x66, 0x66, 0x7C, 0x60, 0x60, 0x60, 0x60, 0x00, 0x00, 0x00, 0x00],
        'Q' => [0x00, 0x3C, 0x66, 0x66, 0x66, 0x66, 0x66, 0x6E, 0x3C, 0x06, 0x00, 0x00, 0x00, 0x00],
        'R' => [0x00, 0x7C, 0x66, 0x66, 0x66, 0x7C, 0x6C, 0x66, 0x66, 0x66, 0x00, 0x00, 0x00, 0x00],
        'S' => [0x00, 0x3C, 0x66, 0x60, 0x30, 0x1C, 0x06, 0x06, 0x66, 0x3C, 0x00, 0x00, 0x00, 0x00],
        'T' => [0x00, 0x7E, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x00, 0x00, 0x00, 0x00],
        'U' => [0x00, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x3C, 0x00, 0x00, 0x00, 0x00],
        'V' => [0x00, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x3C, 0x3C, 0x18, 0x00, 0x00, 0x00, 0x00],
        'W' => [0x00, 0xC6, 0xC6, 0xC6, 0xC6, 0xD6, 0xFE, 0xEE, 0xC6, 0x82, 0x00, 0x00, 0x00, 0x00],
        'X' => [0x00, 0x66, 0x66, 0x3C, 0x18, 0x18, 0x3C, 0x66, 0x66, 0x66, 0x00, 0x00, 0x00, 0x00],
        'Y' => [0x00, 0x66, 0x66, 0x66, 0x3C, 0x18, 0x18, 0x18, 0x18, 0x18, 0x00, 0x00, 0x00, 0x00],
        'Z' => [0x00, 0x7E, 0x06, 0x0C, 0x18, 0x30, 0x60, 0x60, 0x60, 0x7E, 0x00, 0x00, 0x00, 0x00],
        '[' => [0x00, 0x3C, 0x30, 0x30, 0x30, 0x30, 0x30, 0x30, 0x30, 0x3C, 0x00, 0x00, 0x00, 0x00],
        '\\' => [0x00, 0x00, 0x80, 0x40, 0x20, 0x10, 0x08, 0x04, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00],
        ']' => [0x00, 0x3C, 0x0C, 0x0C, 0x0C, 0x0C, 0x0C, 0x0C, 0x0C, 0x3C, 0x00, 0x00, 0x00, 0x00],
        '^' => [0x00, 0x18, 0x3C, 0x66, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00],
        '_' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x7E, 0x00, 0x00, 0x00],
        '`' => [0x00, 0x30, 0x18, 0x0C, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00],
        'a' => [0x00, 0x00, 0x00, 0x3C, 0x06, 0x3E, 0x66, 0x66, 0x66, 0x3E, 0x00, 0x00, 0x00, 0x00],
        'b' => [0x00, 0x60, 0x60, 0x7C, 0x66, 0x66, 0x66, 0x66, 0x66, 0x7C, 0x00, 0x00, 0x00, 0x00],
        'c' => [0x00, 0x00, 0x00, 0x3C, 0x66, 0x60, 0x60, 0x60, 0x66, 0x3C, 0x00, 0x00, 0x00, 0x00],
        'd' => [0x00, 0x06, 0x06, 0x3E, 0x66, 0x66, 0x66, 0x66, 0x66, 0x3E, 0x00, 0x00, 0x00, 0x00],
        'e' => [0x00, 0x00, 0x00, 0x3C, 0x66, 0x7E, 0x60, 0x60, 0x66, 0x3C, 0x00, 0x00, 0x00, 0x00],
        'f' => [0x00, 0x1C, 0x36, 0x30, 0x7C, 0x30, 0x30, 0x30, 0x30, 0x30, 0x00, 0x00, 0x00, 0x00],
        'g' => [0x00, 0x00, 0x00, 0x3E, 0x66, 0x66, 0x66, 0x3E, 0x06, 0x66, 0x3C, 0x00, 0x00, 0x00],
        'h' => [0x00, 0x60, 0x60, 0x7C, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x00, 0x00, 0x00, 0x00],
        'i' => [0x00, 0x18, 0x00, 0x38, 0x18, 0x18, 0x18, 0x18, 0x18, 0x3C, 0x00, 0x00, 0x00, 0x00],
        'j' => [0x00, 0x0C, 0x00, 0x1C, 0x0C, 0x0C, 0x0C, 0x0C, 0x6C, 0x6C, 0x38, 0x00, 0x00, 0x00],
        'k' => [0x00, 0x60, 0x60, 0x66, 0x6C, 0x78, 0x78, 0x6C, 0x66, 0x66, 0x00, 0x00, 0x00, 0x00],
        'l' => [0x00, 0x38, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x3C, 0x00, 0x00, 0x00, 0x00],
        'm' => [0x00, 0x00, 0x00, 0xEC, 0xFE, 0xD6, 0xD6, 0xC6, 0xC6, 0xC6, 0x00, 0x00, 0x00, 0x00],
        'n' => [0x00, 0x00, 0x00, 0x7C, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x00, 0x00, 0x00, 0x00],
        'o' => [0x00, 0x00, 0x00, 0x3C, 0x66, 0x66, 0x66, 0x66, 0x66, 0x3C, 0x00, 0x00, 0x00, 0x00],
        'p' => [0x00, 0x00, 0x00, 0x7C, 0x66, 0x66, 0x66, 0x7C, 0x60, 0x60, 0x60, 0x00, 0x00, 0x00],
        'q' => [0x00, 0x00, 0x00, 0x3E, 0x66, 0x66, 0x66, 0x3E, 0x06, 0x06, 0x06, 0x00, 0x00, 0x00],
        'r' => [0x00, 0x00, 0x00, 0x7C, 0x66, 0x60, 0x60, 0x60, 0x60, 0x60, 0x00, 0x00, 0x00, 0x00],
        's' => [0x00, 0x00, 0x00, 0x3E, 0x60, 0x3C, 0x06, 0x06, 0x66, 0x3C, 0x00, 0x00, 0x00, 0x00],
        't' => [0x00, 0x30, 0x30, 0x7C, 0x30, 0x30, 0x30, 0x30, 0x36, 0x1C, 0x00, 0x00, 0x00, 0x00],
        'u' => [0x00, 0x00, 0x00, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x3E, 0x00, 0x00, 0x00, 0x00],
        'v' => [0x00, 0x00, 0x00, 0x66, 0x66, 0x66, 0x66, 0x3C, 0x3C, 0x18, 0x00, 0x00, 0x00, 0x00],
        'w' => [0x00, 0x00, 0x00, 0xC6, 0xC6, 0xD6, 0xD6, 0xFE, 0x6C, 0x44, 0x00, 0x00, 0x00, 0x00],
        'x' => [0x00, 0x00, 0x00, 0x66, 0x3C, 0x18, 0x18, 0x3C, 0x66, 0x66, 0x00, 0x00, 0x00, 0x00],
        'y' => [0x00, 0x00, 0x00, 0x66, 0x66, 0x66, 0x66, 0x3E, 0x06, 0x66, 0x3C, 0x00, 0x00, 0x00],
        'z' => [0x00, 0x00, 0x00, 0x7E, 0x0C, 0x18, 0x30, 0x60, 0x60, 0x7E, 0x00, 0x00, 0x00, 0x00],
        '{' => [0x00, 0x0E, 0x18, 0x18, 0x70, 0x18, 0x18, 0x18, 0x18, 0x0E, 0x00, 0x00, 0x00, 0x00],
        '|' => [0x00, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x00, 0x00, 0x00, 0x00],
        '}' => [0x00, 0x70, 0x18, 0x18, 0x0E, 0x18, 0x18, 0x18, 0x18, 0x70, 0x00, 0x00, 0x00, 0x00],
        '~' => [0x00, 0x32, 0x4C, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00],
        // Non-ASCII middle dot / degree / bullet fallback
        '·' | '•' => [0x00, 0x00, 0x00, 0x00, 0x18, 0x18, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00],
        '°' => [0x00, 0x1C, 0x22, 0x22, 0x1C, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00],
        _ => [0x00, 0x7E, 0x42, 0x42, 0x42, 0x42, 0x42, 0x42, 0x42, 0x7E, 0x00, 0x00, 0x00, 0x00],
    }
}
