//! Centralized readable font loader, light/soft-dark color palettes, typography scale,
//! and vector status dot helper for `Voice Input Studio`.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use egui::{
    Color32, CornerRadius, FontData, FontDefinitions, FontFamily, FontId, Frame, Margin, Sense,
    Stroke, TextStyle, Ui, Vec2, Visuals,
};

/// Selectable GUI color theme.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ThemeMode {
    #[default]
    Light,
    SoftDark,
}

/// Complete semantic color palette shared by every GUI module.
#[derive(Debug, Clone, Copy)]
pub struct GuiPalette {
    pub canvas_bg: Color32,
    pub bar_bg: Color32,
    pub card_bg: Color32,
    pub transcript_bg: Color32,
    pub input_bg: Color32,
    pub faint_bg: Color32,
    pub widget_inactive: Color32,
    pub widget_hover: Color32,
    pub widget_active: Color32,
    pub border: Color32,
    pub text_primary: Color32,
    pub text_muted: Color32,
    pub accent: Color32,
    pub accent_fg: Color32,
    pub draft_text: Color32,
    pub green: Color32,
    pub amber: Color32,
    pub red: Color32,
    pub error_bg: Color32,
    pub rms_track_bg: Color32,
    pub rms_silence_bar: Color32,
    pub rms_debounce_bar: Color32,
    pub rms_speech_bar: Color32,
    pub rms_peak_tick: Color32,
    pub rms_text_bg: Color32,
    pub record_btn: Color32,
    pub stop_btn: Color32,
    pub disabled_btn: Color32,
}

impl GuiPalette {
    /// Return the palette for `mode`.
    pub fn for_mode(mode: ThemeMode) -> Self {
        match mode {
            ThemeMode::Light => Self::light(),
            ThemeMode::SoftDark => Self::soft_dark(),
        }
    }

    /// Crisp daylight slate light palette (default).
    pub fn light() -> Self {
        Self {
            canvas_bg: Color32::from_rgb(241, 244, 249),     // #F1F4F9
            bar_bg: Color32::from_rgb(229, 234, 242),        // #E5EAF2
            card_bg: Color32::from_rgb(255, 255, 255),       // #FFFFFF
            transcript_bg: Color32::from_rgb(255, 255, 255), // #FFFFFF
            input_bg: Color32::from_rgb(248, 250, 252),      // #F8FAFC
            faint_bg: Color32::from_rgb(236, 240, 246),      // #ECF0F6
            widget_inactive: Color32::from_rgb(226, 232, 240), // #E2E8F0
            widget_hover: Color32::from_rgb(207, 216, 228),  // #CFD8E4
            widget_active: Color32::from_rgb(186, 198, 216), // #BAC6D8
            border: Color32::from_rgb(203, 213, 225),        // #CBD5E1
            text_primary: Color32::from_rgb(17, 24, 39),     // #111827
            text_muted: Color32::from_rgb(71, 85, 105),      // #475569
            accent: Color32::from_rgb(37, 99, 235),          // #2563EB
            accent_fg: Color32::WHITE,
            draft_text: Color32::from_rgb(15, 118, 110),     // #0F766E
            green: Color32::from_rgb(21, 128, 61),           // #15803D
            amber: Color32::from_rgb(180, 83, 9),            // #B45309
            red: Color32::from_rgb(220, 38, 38),             // #DC2626
            error_bg: Color32::from_rgb(254, 242, 242),      // #FEF2F2
            rms_track_bg: Color32::from_rgb(226, 232, 240),  // #E2E8F0
            rms_silence_bar: Color32::from_rgb(148, 163, 184), // #94A3B8
            rms_debounce_bar: Color32::from_rgb(245, 158, 11), // #F59E0B
            rms_speech_bar: Color32::from_rgb(34, 197, 94),  // #22C55E
            rms_peak_tick: Color32::from_rgb(30, 41, 59),    // #1E293B
            rms_text_bg: Color32::from_rgba_unmultiplied(255, 255, 255, 215),
            record_btn: Color32::from_rgb(220, 38, 38),
            stop_btn: Color32::from_rgb(217, 119, 6),
            disabled_btn: Color32::from_rgb(148, 163, 184),
        }
    }

    /// Cleaner, lighter mid-slate dark alternative.
    pub fn soft_dark() -> Self {
        Self {
            canvas_bg: Color32::from_rgb(38, 42, 54),        // #262A36
            bar_bg: Color32::from_rgb(32, 36, 48),           // #202430
            card_bg: Color32::from_rgb(48, 53, 69),          // #303545
            transcript_bg: Color32::from_rgb(36, 40, 52),    // #242834
            input_bg: Color32::from_rgb(32, 36, 48),         // #202430
            faint_bg: Color32::from_rgb(56, 62, 80),         // #383E50
            widget_inactive: Color32::from_rgb(63, 70, 90),  // #3F465A
            widget_hover: Color32::from_rgb(78, 86, 110),    // #4E566E
            widget_active: Color32::from_rgb(94, 104, 132),  // #5E6884
            border: Color32::from_rgb(86, 95, 119),          // #565F77
            text_primary: Color32::from_rgb(241, 245, 249),  // #F1F5F9
            text_muted: Color32::from_rgb(184, 196, 216),    // #B8C4D8
            accent: Color32::from_rgb(96, 165, 250),         // #60A5FA
            accent_fg: Color32::from_rgb(15, 23, 42),
            draft_text: Color32::from_rgb(94, 234, 212),     // #5EEAD4
            green: Color32::from_rgb(134, 239, 172),         // #86EFAC
            amber: Color32::from_rgb(252, 211, 77),          // #FCD34D
            red: Color32::from_rgb(252, 165, 165),           // #FCA5A5
            error_bg: Color32::from_rgb(72, 36, 44),
            rms_track_bg: Color32::from_rgb(28, 32, 44),
            rms_silence_bar: Color32::from_rgb(100, 116, 139),
            rms_debounce_bar: Color32::from_rgb(245, 158, 11),
            rms_speech_bar: Color32::from_rgb(34, 197, 94),
            rms_peak_tick: Color32::from_rgb(241, 245, 249),
            rms_text_bg: Color32::from_rgba_unmultiplied(24, 28, 38, 210),
            record_btn: Color32::from_rgb(220, 38, 38),
            stop_btn: Color32::from_rgb(217, 119, 6),
            disabled_btn: Color32::from_rgb(100, 116, 139),
        }
    }

    /// Standard card container frame.
    pub fn card_frame(&self) -> Frame {
        Frame::new()
            .fill(self.card_bg)
            .stroke(Stroke::new(1.0, self.border))
            .corner_radius(CornerRadius::same(8))
            .inner_margin(Margin::same(12))
    }

    /// High-contrast scrollable transcript surface frame.
    pub fn transcript_frame(&self) -> Frame {
        Frame::new()
            .fill(self.transcript_bg)
            .stroke(Stroke::new(1.0, self.border))
            .corner_radius(CornerRadius::same(8))
            .inner_margin(Margin::same(14))
    }
}

const SANS_QUERIES: &[&str] = &[
    "Inter:style=Regular",
    "Noto Sans:style=Regular",
    "IBM Plex Sans:style=Regular",
    "Cantarell:style=Regular",
    "Adwaita Sans:style=Regular",
    "Liberation Sans:style=Regular",
    "DejaVu Sans:style=Regular",
    "sans-serif:style=Regular",
];

const SANS_FALLBACK_PATHS: &[&str] = &[
    "/usr/share/fonts/TTF/DejaVuSans.ttf",
    "/usr/share/fonts/noto/NotoSans-Regular.ttf",
    "/usr/share/fonts/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
];

const MONO_QUERIES: &[&str] = &[
    "JetBrains Mono:style=Regular",
    "Noto Sans Mono:style=Regular",
    "DejaVu Sans Mono:style=Regular",
    "Liberation Mono:style=Regular",
    "monospace:style=Regular",
];

const MONO_FALLBACK_PATHS: &[&str] = &[
    "/usr/share/fonts/TTF/DejaVuSansMono.ttf",
    "/usr/share/fonts/noto/NotoSansMono-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
];

/// Resolve a crisp Regular-weight `.ttf` or `.otf` font path using `fc-match` or known Linux paths.
pub fn find_system_font_file(queries: &[&str], fallback_paths: &[&str]) -> Option<PathBuf> {
    for query in queries {
        if let Ok(out) = Command::new("fc-match")
            .args(["-f", "%{file}", query])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .output()
            && out.status.success()
        {
            let raw = String::from_utf8_lossy(&out.stdout).trim().to_string();
            let path = PathBuf::from(&raw);
            if is_supported_font_file(&path) {
                return Some(path);
            }
        }
    }
    for candidate in fallback_paths {
        let path = PathBuf::from(candidate);
        if is_supported_font_file(&path) {
            return Some(path);
        }
    }
    None
}

fn is_supported_font_file(path: &Path) -> bool {
    path.is_file()
        && path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("ttf") || ext.eq_ignore_ascii_case("otf"))
}

fn load_system_font_bytes(queries: &[&str], fallback_paths: &[&str]) -> Option<Vec<u8>> {
    let path = find_system_font_file(queries, fallback_paths)?;
    fs::read(path).ok()
}

/// Replace `egui`'s thin default `Ubuntu-Light` primary fonts with crisp Regular system fonts,
/// retaining bundled defaults as fallback.
pub fn install_readable_fonts(ctx: &egui::Context) {
    let mut fonts = FontDefinitions::default();

    if let Some(sans_bytes) = load_system_font_bytes(SANS_QUERIES, SANS_FALLBACK_PATHS) {
        fonts.font_data.insert(
            "system_ui_sans".to_owned(),
            FontData::from_owned(sans_bytes).into(),
        );
        fonts
            .families
            .entry(FontFamily::Proportional)
            .or_default()
            .insert(0, "system_ui_sans".to_owned());
    }

    if let Some(mono_bytes) = load_system_font_bytes(MONO_QUERIES, MONO_FALLBACK_PATHS) {
        fonts.font_data.insert(
            "system_ui_mono".to_owned(),
            FontData::from_owned(mono_bytes).into(),
        );
        fonts
            .families
            .entry(FontFamily::Monospace)
            .or_default()
            .insert(0, "system_ui_mono".to_owned());
    }

    ctx.set_fonts(fonts);
}

/// Apply the chosen color palette, generous typography scale, comfortable spacing, and zoom factor.
pub fn apply_theme(ctx: &egui::Context, mode: ThemeMode, zoom: f32) {
    let p = GuiPalette::for_mode(mode);
    let mut visuals = match mode {
        ThemeMode::Light => Visuals::light(),
        ThemeMode::SoftDark => Visuals::dark(),
    };

    visuals.override_text_color = Some(p.text_primary);
    visuals.panel_fill = p.canvas_bg;
    visuals.window_fill = p.card_bg;
    visuals.window_stroke = Stroke::new(1.0, p.border);
    visuals.extreme_bg_color = p.input_bg;
    visuals.faint_bg_color = p.faint_bg;

    visuals.widgets.noninteractive.bg_fill = p.card_bg;
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0, p.border);
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0, p.text_primary);

    visuals.widgets.inactive.bg_fill = p.widget_inactive;
    visuals.widgets.inactive.weak_bg_fill = p.widget_inactive;
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.0, p.border);
    visuals.widgets.inactive.fg_stroke = Stroke::new(1.0, p.text_primary);
    visuals.widgets.inactive.corner_radius = CornerRadius::same(5);

    visuals.widgets.hovered.bg_fill = p.widget_hover;
    visuals.widgets.hovered.weak_bg_fill = p.widget_hover;
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.0, p.accent);
    visuals.widgets.hovered.fg_stroke = Stroke::new(1.0, p.text_primary);
    visuals.widgets.hovered.corner_radius = CornerRadius::same(5);

    visuals.widgets.active.bg_fill = p.widget_active;
    visuals.widgets.active.weak_bg_fill = p.widget_active;
    visuals.widgets.active.bg_stroke = Stroke::new(1.5, p.accent);
    visuals.widgets.active.fg_stroke = Stroke::new(1.0, p.text_primary);
    visuals.widgets.active.corner_radius = CornerRadius::same(5);

    visuals.selection.bg_fill = p.accent;
    visuals.selection.stroke = Stroke::new(1.0, p.accent_fg);

    ctx.set_visuals(visuals);
    ctx.set_zoom_factor(zoom.clamp(0.85, 1.50));

    ctx.global_style_mut(|style| {
        style
            .text_styles
            .insert(TextStyle::Heading, FontId::new(22.0, FontFamily::Proportional));
        style
            .text_styles
            .insert(TextStyle::Body, FontId::new(15.5, FontFamily::Proportional));
        style
            .text_styles
            .insert(TextStyle::Button, FontId::new(15.0, FontFamily::Proportional));
        style
            .text_styles
            .insert(TextStyle::Monospace, FontId::new(14.5, FontFamily::Monospace));
        style
            .text_styles
            .insert(TextStyle::Small, FontId::new(13.5, FontFamily::Proportional));

        style.spacing.item_spacing = egui::vec2(8.0, 7.0);
        style.spacing.button_padding = egui::vec2(10.0, 5.0);
        style.spacing.interact_size.y = 26.0;
    });
}

/// Paint a crisp vector status indicator dot (avoids missing Unicode dot glyphs).
pub fn paint_status_dot(ui: &mut Ui, color: Color32, filled: bool) {
    let (rect, _resp) = ui.allocate_exact_size(Vec2::splat(10.0), Sense::hover());
    if !ui.is_rect_visible(rect) {
        return;
    }
    let center = rect.center();
    if filled {
        ui.painter().circle_filled(center, 4.5, color);
    } else {
        ui.painter()
            .circle_stroke(center, 4.0, Stroke::new(1.6, color));
    }
}

/// Return the default font search lists for tests and diagnostics.
pub fn sans_font_queries() -> &'static [&'static str] {
    SANS_QUERIES
}

/// Return the default fallback font paths for tests and diagnostics.
pub fn sans_font_fallbacks() -> &'static [&'static str] {
    SANS_FALLBACK_PATHS
}
