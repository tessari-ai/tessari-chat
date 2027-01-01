//! C06 `glass_transparency` tests: alpha curves, WCAG AA floor over scrim and no stale component theme.

use std::sync::Arc;

use gpui::{Rgba, TestAppContext, VisualTestContext};

use super::super::test_store::{self, FakeStore};
use super::super::{ChatStore, RootView};
use crate::app::{Message, NavSection, SettingsScreen};
use crate::theme::glass::{
    alpha_over, panel_alpha, panel_alpha_for, rim_alpha, rim_alpha_for, wcag_contrast, GlassTokens,
};
use crate::theme::{AccentPreset, CodeFontPreset, FontFamilyPreset, Theme, ThemePalette};

fn assert_hsla_close(actual: gpui::Hsla, expected: gpui::Hsla, tol: f32, what: &str) {
    let a: Rgba = actual.into();
    let b: Rgba = expected.into();
    assert!(
        (a.r - b.r).abs() <= tol
            && (a.g - b.g).abs() <= tol
            && (a.b - b.b).abs() <= tol
            && (a.a - b.a).abs() <= tol,
        "{what}: expected rgba({}, {}, {}, {}), got rgba({}, {}, {}, {})",
        b.r,
        b.g,
        b.b,
        b.a,
        a.r,
        a.g,
        a.b,
        a.a
    );
}

fn rgba_alpha(c: gpui::Hsla) -> f32 {
    let r: Rgba = c.into();
    r.a
}

fn draw_now(vtc: &mut VisualTestContext) {
    vtc.update(|window, cx| {
        let _ = window.draw(cx);
    });
}

fn mount_root(
    cx: &mut TestAppContext,
) -> (
    Arc<FakeStore>,
    gpui::Entity<RootView>,
    &mut VisualTestContext,
) {
    let chat = test_store::sample_chat(1);
    let store = Arc::new(FakeStore::with_chat_and_skills(chat, Vec::new()));
    cx.update(gpui_component::init);
    let dyn_store: Arc<dyn ChatStore> = store.clone();
    let (view, vtc) = cx.add_window_view(move |window, cx| RootView::new(dyn_store, window, cx));
    vtc.run_until_parked();
    vtc.simulate_resize(gpui::size(gpui::px(1280.0), gpui::px(900.0)));
    view.update(vtc, |v, cx| {
        v.dispatch(Message::Nav(NavSection::Settings), cx);
        v.dispatch(Message::SetSettingsScreen(SettingsScreen::Appearance), cx);
    });
    vtc.run_until_parked();
    draw_now(vtc);
    (store, view, vtc)
}

fn apply_appearance(
    view: &gpui::Entity<RootView>,
    vtc: &mut VisualTestContext,
    edit: impl FnOnce(&mut crate::app_settings::AppearanceSettings),
) {
    view.update(vtc, |v, cx| {
        let mut updated = v.state.app_settings.clone();
        edit(&mut updated.appearance);
        v.dispatch(Message::AppSettingsChanged(updated), cx);
    });
    vtc.run_until_parked();
    draw_now(vtc);
}

#[test]
fn glass_transparency_alpha_curves_monotonic_bounded_and_rim_inverse() {
    let points = [25u8, 50, 75, 78, 100];
    assert!(
        (panel_alpha(0) - panel_alpha(5)).abs() < 1e-6,
        "below-min opacity must clamp to 5"
    );
    assert!(
        (panel_alpha(200) - panel_alpha(100)).abs() < 1e-6,
        "above-max opacity must clamp to 100"
    );

    let mut prev_panel = 0.0f32;
    let mut prev_rim = 2.0f32;
    for (idx, p) in points.iter().enumerate() {
        let pa = panel_alpha(*p);
        assert!(
            pa.is_finite() && pa > 0.0 && pa < 1.0,
            "panel_alpha({p})={pa} outside (0,1)"
        );
        if idx > 0 {
            assert!(
                pa > prev_panel,
                "panel alpha must strictly increase with opacity: {prev_panel} -> {pa}"
            );
        }
        prev_panel = pa;

        let ra = rim_alpha(*p);
        assert!(
            ra.is_finite() && ra > 0.0 && ra < 1.0,
            "rim_alpha({p})={ra} outside (0,1)"
        );
        assert!(
            ra < prev_rim,
            "rim alpha must increase as glass gets clearer: {prev_rim} -> {ra}"
        );
        prev_rim = ra;

        for palette in [ThemePalette::GlassDark, ThemePalette::GlassLight] {
            let expected_pa = panel_alpha_for(palette, *p);
            let expected_ra = rim_alpha_for(palette, *p);
            let g = GlassTokens::for_params(palette, AccentPreset::LiquidBlue, *p);
            for (name, c) in [
                ("panel", g.panel),
                ("inner_card", g.inner_card),
                ("rail", g.rail),
                ("active_pill", g.active_pill),
                ("hover_pill", g.hover_pill),
                ("rim", g.rim),
                ("specular_rim", g.specular_rim),
            ] {
                let a = rgba_alpha(c);
                assert!(
                    a.is_finite() && (0.0..=1.0).contains(&a),
                    "{palette:?} {name} alpha {a} invalid at {p}%"
                );
            }
            assert!(
                (rgba_alpha(g.panel) - expected_pa).abs() < 1e-6,
                "{palette:?} panel fill alpha must equal panel_alpha_for(palette, p)"
            );
            assert!(
                (rgba_alpha(g.rim) - expected_ra).abs() < 1e-6,
                "{palette:?} rim fill alpha must equal rim_alpha_for(palette, p)"
            );
            assert!(
                rgba_alpha(g.specular_rim) > rgba_alpha(g.rim),
                "specular rim alpha must exceed base rim at {palette:?} {p}%"
            );
            if idx > 0 {
                assert!(
                    rgba_alpha(g.rail)
                        >= rgba_alpha(
                            GlassTokens::for_params(
                                palette,
                                AccentPreset::LiquidBlue,
                                points[idx - 1]
                            )
                            .rail
                        ),
                    "rail alpha non-decreasing"
                );
            }
            assert!(
                wcag_contrast(g.tooltip_text, g.tooltip) >= 4.5,
                "tooltip text must stay legible at {p}%"
            );
        }
    }
}

#[test]
fn glass_transparency_wcag_aa_floor_over_scrim_on_worst_wallpapers() {
    let white: gpui::Hsla = Rgba {
        r: 1.0,
        g: 1.0,
        b: 1.0,
        a: 1.0,
    }
    .into();
    let black: gpui::Hsla = Rgba {
        r: 0.0,
        g: 0.0,
        b: 0.0,
        a: 1.0,
    }
    .into();

    for palette in [ThemePalette::GlassDark, ThemePalette::GlassLight] {
        for p in [25u8, 50, 78, 100] {
            let t = Theme::from_appearance(
                palette,
                AccentPreset::LiquidBlue,
                p,
                FontFamilyPreset::SystemDefault,
                100,
                CodeFontPreset::Menlo,
            );
            for (wname, wall) in [("white", white), ("black", black)] {
                let under = alpha_over(t.glass.scrim, wall);
                for (fname, fill) in [
                    ("glass_panel", t.glass.panel),
                    ("glass_inner_card", t.glass.inner_card),
                    ("glass_rail", t.glass.rail),
                    ("glass_active_pill", t.glass.active_pill),
                    ("glass_hover_pill", t.glass.hover_pill),
                ] {
                    let surface = alpha_over(fill, under);
                    let c_primary = wcag_contrast(t.colors.text_primary, surface);
                    let c_secondary = wcag_contrast(t.colors.text_secondary, surface);
                    assert!(
                        c_primary >= 4.5 && c_secondary >= 4.5,
                        "WCAG AA floor failed: {palette:?} {fname} p={p} over {wname} wallpaper -> primary {c_primary:.2}, secondary {c_secondary:.2} (<4.5)"
                    );
                    if p == 25 && fname == "glass_panel" {
                        if palette == ThemePalette::GlassDark && wname == "white" {
                            assert!((c_primary - 6.71).abs() < 0.06 && (c_secondary - 5.07).abs() < 0.06, "design table anchor GD p25 white mismatch: {c_primary:.3}/{c_secondary:.3}");
                        }
                        if palette == ThemePalette::GlassLight && wname == "black" {
                            assert!((c_primary - 12.2).abs() < 0.06 && (c_secondary - 7.24).abs() < 0.06, "GlassLight P1-F frosted contrast anchor GL p25 black mismatch: {c_primary:.3}/{c_secondary:.3}");
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn glass_transparency_night_mode_and_accent_sync_component_theme_no_stale_tokens() {
    let mut cx = TestAppContext::single();
    let (_store, view, vtc) = mount_root(&mut cx);

    let t0 = view.read_with(vtc, |v, _| v.theme());
    assert!(t0.palette == ThemePalette::GlassDark);
    vtc.update(|_window, cx| {
        let gt = gpui_component::Theme::global(cx);
        assert!(
            gt.mode.is_dark(),
            "component theme must start dark for Glass Dark default, got {:?}",
            gt.mode
        );
        assert_hsla_close(
            gt.colors.foreground,
            t0.colors.text_primary,
            0.03,
            "initial component foreground",
        );
        assert_hsla_close(
            gt.colors.primary,
            t0.colors.accent,
            0.03,
            "initial component primary",
        );
        assert_hsla_close(
            gt.colors.button_primary,
            t0.colors.accent,
            0.03,
            "initial component button_primary",
        );
        assert_hsla_close(
            gt.colors.button_primary_foreground,
            t0.colors.text_on_accent,
            0.03,
            "initial component button_primary_foreground",
        );
    });

    apply_appearance(&view, vtc, |a| a.set_night_mode(false));
    let t1 = view.read_with(vtc, |v, _| v.theme());
    assert_eq!(
        t1.palette,
        ThemePalette::GlassLight,
        "Night mode off must select GlassLight"
    );
    vtc.update(|_window, cx| {
        let gt = gpui_component::Theme::global(cx);
        assert!(
            !gt.mode.is_dark(),
            "component theme must switch to Light on Night mode off without stale dark mode"
        );
        assert_hsla_close(
            gt.colors.foreground,
            t1.colors.text_primary,
            0.03,
            "light component foreground",
        );
        assert_hsla_close(
            gt.colors.background,
            t1.glass.scrim,
            0.03,
            "light component background follows glass scrim window tint",
        );
        assert_hsla_close(
            gt.colors.primary,
            t1.colors.accent,
            0.03,
            "light component primary",
        );
    });

    apply_appearance(&view, vtc, |a| a.accent_preset = AccentPreset::GlassLime);
    let t2 = view.read_with(vtc, |v, _| v.theme());
    assert_eq!(t2.palette, ThemePalette::GlassLight);
    vtc.update(|_window, cx| {
        let gt = gpui_component::Theme::global(cx);
        assert_hsla_close(
            gt.colors.primary,
            t2.colors.accent,
            0.03,
            "accent preset change must update component primary",
        );
        assert_hsla_close(
            gt.colors.button_primary,
            t2.colors.accent,
            0.03,
            "accent preset change must update component button_primary",
        );
    });

    apply_appearance(&view, vtc, |a| a.set_night_mode(true));
    let t3 = view.read_with(vtc, |v, _| v.theme());
    assert_eq!(
        t3.palette,
        ThemePalette::GlassDark,
        "Night mode back on must return to GlassDark"
    );
    vtc.update(|_window, cx| {
        let gt = gpui_component::Theme::global(cx);
        assert!(
            gt.mode.is_dark(),
            "component theme must return to Dark on Night mode on"
        );
        assert_hsla_close(
            gt.colors.foreground,
            t3.colors.text_primary,
            0.03,
            "round-trip component foreground",
        );
        assert_hsla_close(
            gt.colors.button_primary,
            t3.colors.accent,
            0.03,
            "round-trip component button_primary",
        );
    });
}

#[test]
fn glass_transparency_opacity_and_font_scale_changes_rebuild_component_theme_live() {
    let mut cx = TestAppContext::single();
    let (_store, view, vtc) = mount_root(&mut cx);

    apply_appearance(&view, vtc, |a| {
        a.glass_opacity_pct = 25;
        a.ui_font_scale_pct = 115;
    });
    let (t25, base_px25) = view.read_with(vtc, |v, _| (v.theme(), v.ui_base_font_px()));
    assert_eq!(t25.glass.opacity_pct, 25);
    assert!((t25.ui_font_scale - 1.15).abs() < 1e-4);
    assert!(
        (base_px25 - 16.1).abs() < 0.05,
        "base font px at 115% must be 16.1, got {base_px25}"
    );
    let border_a25 = vtc.update(|_window, cx| {
        let gt = gpui_component::Theme::global(cx);
        assert!(
            (f32::from(gt.font_size) - base_px25).abs() < 0.2,
            "component font_size must track UI scale (expected {base_px25}, got {})",
            f32::from(gt.font_size)
        );
        assert_hsla_close(
            gt.colors.border,
            t25.colors.hairline_rim,
            0.03,
            "component border at opacity 25",
        );
        rgba_alpha(gt.colors.border)
    });

    apply_appearance(&view, vtc, |a| {
        a.glass_opacity_pct = 100;
        a.ui_font_scale_pct = 100;
    });
    let (t100, base_px100) = view.read_with(vtc, |v, _| (v.theme(), v.ui_base_font_px()));
    assert_eq!(t100.glass.opacity_pct, 100);
    assert!((rgba_alpha(t100.glass.panel) - panel_alpha(100)).abs() < 1e-6);
    vtc.update(|_window, cx| {
        let gt = gpui_component::Theme::global(cx);
        let border_a100 = rgba_alpha(gt.colors.border);
        assert!(border_a25 > border_a100, "rim alpha must rise as glass gets clearer (25% vs 100%): {border_a25} vs {border_a100}");
        assert_hsla_close(gt.colors.border, t100.colors.hairline_rim, 0.03, "component border at opacity 100");
        assert!((f32::from(gt.font_size) - base_px100).abs() < 0.2, "component font_size must rebuild to 14.0 at 100% scale, got {}", f32::from(gt.font_size));
    });
}

#[test]
fn glass_window_transparency_component_background_translucent_on_glass_opaque_on_classic() {
    let mut cx = TestAppContext::single();
    let (_store, view, vtc) = mount_root(&mut cx);

    let t0 = view.read_with(vtc, |v, _| v.theme());
    assert_eq!(t0.palette, ThemePalette::GlassDark);
    vtc.update(|_window, cx| {
        let gt = gpui_component::Theme::global(cx);
        assert_hsla_close(
            gt.colors.background,
            t0.glass.scrim,
            0.01,
            "Glass Dark component root background must be the single glass scrim tint layer",
        );
        assert!(
            gt.colors.background.a < 1.0,
            "Glass component background must be non-opaque"
        );
    });

    apply_appearance(&view, vtc, |a| a.theme_palette = ThemePalette::ClassicDark);
    let tc = view.read_with(vtc, |v, _| v.theme());
    vtc.update(|_window, cx| {
        let gt = gpui_component::Theme::global(cx);
        assert_hsla_close(
            gt.colors.background,
            tc.colors.surface_base,
            0.001,
            "Classic Dark component background stays opaque surface_base",
        );
        assert!(
            (gt.colors.background.a - 1.0).abs() < 1e-5,
            "Classic background must remain alpha 1.0"
        );
    });

    apply_appearance(&view, vtc, |a| a.theme_palette = ThemePalette::GlassLight);
    let tgl = view.read_with(vtc, |v, _| v.theme());
    vtc.update(|_window, cx| {
        let gt = gpui_component::Theme::global(cx);
        assert_hsla_close(
            gt.colors.background,
            tgl.glass.scrim,
            0.01,
            "Glass Light component root background must be glass scrim tint layer",
        );
        assert!(
            gt.colors.background.a < 1.0,
            "Glass Light component background must be non-opaque"
        );
    });
}

#[test]
fn glass_window_transparency_native_window_titlebar_and_single_tint_contract() {
    let main_src = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../tessari-chat-app/src/main.rs"
    ));
    let opts_start = main_src
        .find("gpui::WindowOptions {")
        .expect("main.rs has gpui::WindowOptions literal");
    let opts_rest = &main_src[opts_start..];
    let opts_end = opts_rest
        .find("..Default::default()")
        .expect("WindowOptions ends with ..Default::default()");
    let opts_block = &opts_rest[..opts_end];
    assert!(
        opts_block.contains("appears_transparent: true"),
        "main window titlebar must set appears_transparent: true so native opaque grey bar is not drawn"
    );
    assert!(
        opts_block.contains("traffic_light_position"),
        "main window titlebar must set explicit traffic_light_position inside reserved top inset"
    );
    assert!(
        opts_block.contains("WindowBackgroundAppearance::Blurred"),
        "main window must create window_background Blurred so NSVisualEffectView blur view is attached from frame 0"
    );

    let rv_src = include_str!("../root/render/root_view.rs");
    let font_pos = rv_src
        .find(".font_family(self.applied_font_family())")
        .expect("root container applies font family directly after background");
    let bg_slice = &rv_src[font_pos.saturating_sub(240)..font_pos];
    assert!(
        bg_slice.contains("transparent_black") && !bg_slice.contains("glass.scrim"),
        "RootView root div on Glass must be transparent_black (single scrim layer lives on component root), got slice: {bg_slice}"
    );
}

#[test]
fn glass_window_transparency_sidebar_brand_clears_macos_window_buttons() {
    let mut cx = TestAppContext::single();
    let (_store, _view, vtc) = mount_root(&mut cx);
    draw_now(vtc);
    let panel = vtc
        .debug_bounds("sidebar-glass-panel")
        .expect("sidebar-glass-panel bounds");
    let logo = vtc
        .debug_bounds("sidebar-brand-logo")
        .expect("sidebar-brand-logo bounds");
    let panel_top = f32::from(panel.origin.y);
    let logo_top = f32::from(logo.origin.y);
    let gap = logo_top - panel_top;
    assert!(
        gap >= 28.0,
        "brand logo must sit below macOS traffic-light band (top gap inside panel {gap} < 28px)"
    );
}

#[test]
fn p1f_glass_light_wallpaper_corpus_readability_and_dark_unchanged() {
    use crate::theme::glass::{light_panel_alpha, light_rim_alpha, panel_alpha_for, rim_alpha_for};

    // 1. Dark glass curves stay byte-identical to classic curves for every opacity value.
    for p in 0u8..=100u8 {
        assert!((panel_alpha_for(ThemePalette::GlassDark, p) - panel_alpha(p)).abs() < 1e-6);
        assert!((rim_alpha_for(ThemePalette::GlassDark, p) - rim_alpha(p)).abs() < 1e-6);
    }

    // 2. Light curves monotonic (panel increases, rim inverse) and bounded with readable floor.
    let pts = [5u8, 25, 50, 78, 100];
    for w in pts.windows(2) {
        assert!(
            light_panel_alpha(w[1]) > light_panel_alpha(w[0]),
            "light panel alpha strictly increasing"
        );
        assert!(
            light_rim_alpha(w[1]) < light_rim_alpha(w[0]),
            "light rim alpha strictly inverse"
        );
    }
    assert!(
        light_panel_alpha(25) >= 0.72,
        "light panel alpha at 25% must be >=0.72 frosted, got {}",
        light_panel_alpha(25)
    );

    // 3. Full wallpaper corpus WCAG AA >=4.5 for primary AND secondary text on all light glass surfaces & composer plate.
    let mut walls: Vec<gpui::Hsla> = Vec::new();
    for i in 0u32..24u32 {
        let v = u8::try_from(255u32.saturating_mul(i) / 23u32).unwrap_or(0);
        walls.push(
            Rgba {
                r: f32::from(v) / 255.0,
                g: f32::from(v) / 255.0,
                b: f32::from(v) / 255.0,
                a: 1.0,
            }
            .into(),
        );
    }
    let hues: [(u8, u8, u8); 12] = [
        (0x1E, 0x3A, 0x8A),
        (0x7C, 0x2D, 0x12),
        (0x14, 0x53, 0x2E),
        (0x6B, 0x52, 0x3A),
        (0x9F, 0x12, 0x39),
        (0x1D, 0x4E, 0x89),
        (0x55, 0x1E, 0x77),
        (0xB4, 0x53, 0x09),
        (0x22, 0x63, 0x64),
        (0x7F, 0x1D, 0x1D),
        (0x33, 0x33, 0x33),
        (0xDD, 0xD6, 0xC8),
    ];
    for (r, g, b) in hues {
        walls.push(
            Rgba {
                r: f32::from(r) / 255.0,
                g: f32::from(g) / 255.0,
                b: f32::from(b) / 255.0,
                a: 1.0,
            }
            .into(),
        );
    }

    for p in pts {
        let base = Theme::from_appearance(
            ThemePalette::GlassLight,
            AccentPreset::LiquidBlue,
            p,
            FontFamilyPreset::SystemDefault,
            100,
            CodeFontPreset::Menlo,
        );
        for main_bg_pct in [30u8, 62, 100] {
            let t = base.with_main_bg_opacity(main_bg_pct);
            for (w_idx, wall) in walls.iter().enumerate() {
                let under = alpha_over(t.glass.scrim, *wall);
                let cp_fill = crate::views::glass::composer_plate_style(&t, false).bg;
                for (fname, fill) in [
                    ("glass_panel", t.glass.panel),
                    ("glass_inner_card", t.glass.inner_card),
                    ("glass_rail", t.glass.rail),
                    ("glass_active_pill", t.glass.active_pill),
                    ("glass_hover_pill", t.glass.hover_pill),
                    ("composer_plate", cp_fill),
                ] {
                    let surface = alpha_over(fill, under);
                    let c_primary = wcag_contrast(t.colors.text_primary, surface);
                    let c_secondary = wcag_contrast(t.colors.text_secondary, surface);
                    assert!(
                        c_primary >= 4.5 && c_secondary >= 4.5,
                        "GlassLight WCAG AA failed on {fname} p={p}% main_bg={main_bg_pct}% wall#{w_idx}: primary {c_primary:.2}, secondary {c_secondary:.2}"
                    );
                }
            }
        }
        let white_bg: gpui::Hsla = Rgba {
            r: 1.0,
            g: 1.0,
            b: 1.0,
            a: 1.0,
        }
        .into();
        let rim_on_white = alpha_over(base.glass.rim, white_bg);
        assert!(
            base.glass.rim.a >= 0.07
                && base.glass.rim.a <= 0.11
                && base.glass.specular_rim.a > base.glass.rim.a
                && wcag_contrast(rim_on_white, white_bg) >= 1.15,
            "GlassLight rim must stay subtle alpha (0.07..0.11) yet form a visible gray-200 hairline on white (contrast >=1.15) at p={p}%"
        );
    }
}
