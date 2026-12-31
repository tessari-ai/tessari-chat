//! C09 `glass_liquid_accents` tests: presets, 60-30-10 tokens, specular material, swatches and persistence.

use std::sync::Arc;

use gpui::{point, px, Rgba, TestAppContext, VisualTestContext};

use super::super::test_store::{self, FakeStore};
use super::super::{ChatStore, RootView};
use super::{glass_card_shadows, glass_card_style};
use crate::app::{Message, NavSection, SettingsScreen};
use crate::app_settings::AppearanceSettings;
use crate::theme::glass::{wcag_contrast, GlassTokens};
use crate::theme::{AccentPreset, CodeFontPreset, FontFamilyPreset, Theme, ThemePalette};
use crate::views::glass::CardStyle;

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

fn preset_hsla(preset: AccentPreset) -> gpui::Hsla {
    let (r, g, b) = preset.rgb();
    Rgba {
        r: f32::from(r) / 255.0,
        g: f32::from(g) / 255.0,
        b: f32::from(b) / 255.0,
        a: 1.0,
    }
    .into()
}

fn draw_now(vtc: &mut VisualTestContext) {
    vtc.update(|window, cx| {
        let _ = window.draw(cx);
    });
}

fn leak_str(s: &str) -> &'static str {
    Box::leak(s.to_string().into_boxed_str())
}

fn mount_appearance(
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
    vtc.simulate_resize(gpui::size(px(1280.0), px(900.0)));
    view.update(vtc, |v, cx| {
        v.dispatch(Message::Nav(NavSection::Settings), cx);
        v.dispatch(Message::SetSettingsScreen(SettingsScreen::Appearance), cx);
    });
    vtc.run_until_parked();
    draw_now(vtc);
    (store, view, vtc)
}

fn scroll_to_selector(view: &gpui::Entity<RootView>, vtc: &mut VisualTestContext, selector: &str) {
    for _ in 0..8 {
        draw_now(vtc);
        let Some(b) = vtc.debug_bounds(leak_str(selector)) else {
            return;
        };
        let cy = f32::from(b.center().y);
        if (120.0..760.0).contains(&cy) {
            return;
        }
        let delta = cy - 440.0;
        view.update(vtc, |v, _| {
            let cur = v.settings_scroll.offset();
            v.settings_scroll
                .set_offset(point(cur.x, cur.y - px(delta)));
        });
        vtc.run_until_parked();
    }
}

fn click_sel(view: &gpui::Entity<RootView>, vtc: &mut VisualTestContext, selector: &str) {
    scroll_to_selector(view, vtc, selector);
    draw_now(vtc);
    let b = vtc
        .debug_bounds(leak_str(selector))
        .unwrap_or_else(|| panic!("selector {selector} must render with debug_bounds"));
    vtc.simulate_click(b.center(), gpui::Modifiers::default());
    vtc.run_until_parked();
    draw_now(vtc);
}

#[test]
fn glass_liquid_accents_presets_distinct_60_30_10_and_text_on_accent_contrast() {
    let all = AccentPreset::all();
    assert_eq!(all.len(), 6);
    assert_eq!(
        AccentPreset::ElectricMint.rgb(),
        (0x48, 0xF5, 0xC4),
        "Electric Mint must be measured #48F5C4"
    );
    assert_eq!(
        AccentPreset::default(),
        AccentPreset::LiquidBlue,
        "default accent preset must be Liquid Blue"
    );
    for i in 0..all.len() {
        for j in (i + 1)..all.len() {
            assert_ne!(
                all[i].rgb(),
                all[j].rgb(),
                "accent presets {} and {} must be visually distinct",
                all[i].label(),
                all[j].label()
            );
        }
    }

    for preset in all {
        for palette in [ThemePalette::GlassDark, ThemePalette::GlassLight] {
            let t = Theme::from_appearance(
                palette,
                preset,
                78,
                FontFamilyPreset::SystemDefault,
                100,
                CodeFontPreset::Menlo,
            );
            let g: GlassTokens = t.glass;
            assert_hsla_close(
                g.accent,
                preset_hsla(preset),
                0.004,
                "GlassTokens.accent matches preset",
            );
            assert_hsla_close(
                t.colors.accent,
                g.accent,
                0.004,
                "semantic colors.accent mirrors preset accent",
            );
            assert_hsla_close(
                t.colors.text_on_accent,
                g.text_on_accent,
                0.004,
                "text_on_accent mirrored",
            );
            let ratio = wcag_contrast(g.text_on_accent, g.accent);
            assert!(
                ratio >= 4.5,
                "text_on_accent on {:?} {:?} contrast {ratio:.2} < 4.5",
                preset.label(),
                palette
            );
            assert!(
                ratio >= 7.5,
                "design bright preset text_on_accent ratio expected >=7.5, got {ratio:.2} on {:?}",
                preset.label()
            );

            assert_eq!(g.base_share_target, 60, "60% base share target");
            assert_eq!(g.slate_share_target, 30, "30% slate glass share target");
            assert_eq!(g.accent_share_target, 10, "10% single accent share target");
            assert_eq!(
                u32::from(g.base_share_target)
                    + u32::from(g.slate_share_target)
                    + u32::from(g.accent_share_target),
                100,
                "60-30-10 shares must sum to 100"
            );

            let base_a: Rgba = t.colors.surface_base.into();
            let panel_a: Rgba = g.panel.into();
            assert!(
                (base_a.a - 1.0).abs() < 1e-6,
                "60% base anchor must be opaque"
            );
            assert!(
                panel_a.a > 0.15 && panel_a.a < 0.95,
                "30% slate glass panel alpha must be non-opaque: {}",
                panel_a.a
            );
            let sa: Rgba = g.specular_rim.into();
            let ra: Rgba = g.rim.into();
            assert!(sa.a > ra.a, "specular rim alpha must exceed base rim alpha");
            assert!(
                g.inner_group_radius < g.composer_backing_radius
                    && g.composer_backing_radius < g.panel_radius
                    && g.panel_radius < g.liquid_outer_radius,
                "concentric card radii must nest with increasing outer radius"
            );
            assert!(
                g.composer_backing_radius >= 18.0 && g.composer_backing_radius <= 22.0,
                "composer backing radius ~20px band"
            );
            assert!(
                g.model_backing_radius >= 14.0 && g.model_backing_radius <= 16.0,
                "model backing radius ~15px band"
            );
            assert!(
                g.pill_radius >= 999.0
                    && g.rail_radius >= 999.0
                    && g.circle_control_radius >= 999.0,
                "pill/rail/circle radii must be full capsule"
            );
        }
    }
}

#[test]
fn glass_liquid_accents_card_specular_shadows_and_inner_group_tokens() {
    for palette in [ThemePalette::GlassDark, ThemePalette::GlassLight] {
        let t = Theme::from_appearance(
            palette,
            AccentPreset::GlassLime,
            78,
            FontFamilyPreset::SystemDefault,
            100,
            CodeFontPreset::Menlo,
        );
        let outer: CardStyle = glass_card_style(&t, false);
        let inner: CardStyle = glass_card_style(&t, true);
        assert_hsla_close(
            outer.bg,
            t.colors.glass_panel,
            0.002,
            "outer card uses glass_panel",
        );
        assert_hsla_close(
            outer.rim,
            t.colors.hairline_rim,
            0.002,
            "outer card uses hairline rim",
        );
        assert_hsla_close(
            inner.bg,
            t.colors.glass_inner_card,
            0.002,
            "inner group uses glass_inner_card",
        );
        assert_hsla_close(
            inner.rim,
            t.colors.hairline_rim,
            0.002,
            "inner group uses hairline rim",
        );
        assert!(
            inner.radius < outer.radius,
            "inner group radius {} must nest inside outer silhouette {}",
            inner.radius,
            outer.radius
        );

        let shadows = glass_card_shadows(&t);
        assert!(shadows.len() >= 2, "Liquid Glass outer card needs soft elevation + inset specular highlight, got {} shadows", shadows.len());
        let inset_spec = shadows.iter().filter(|s| s.inset).collect::<Vec<_>>();
        assert!(
            !inset_spec.is_empty(),
            "Liquid Glass card must carry an inset specular rim highlight shadow"
        );
        let has_matching_spec = inset_spec.iter().any(|s| {
            let sc: Rgba = s.color.into();
            let ec: Rgba = t.colors.specular_rim.into();
            (sc.r - ec.r).abs() < 0.02
                && (sc.g - ec.g).abs() < 0.02
                && (sc.b - ec.b).abs() < 0.02
                && sc.a > 0.1
                && f32::from(s.blur_radius) >= 0.5
        });
        assert!(
            has_matching_spec,
            "inset specular shadow must use semantic specular_rim token, got {inset_spec:?}"
        );
        assert!(
            shadows
                .iter()
                .any(|s| !s.inset && f32::from(s.blur_radius) >= 10.0),
            "outer glass silhouette needs a soft drop elevation shadow with blur >= 10px"
        );
    }

    let classic = Theme::dark();
    assert!(
        glass_card_shadows(&classic).is_empty(),
        "classic dark theme must not gain glass shadows"
    );
    let classic_cs = glass_card_style(&classic, false);
    assert_hsla_close(
        classic_cs.bg,
        classic.colors.surface_raised,
        0.001,
        "classic card bg stays surface_raised",
    );
}

#[test]
fn glass_liquid_accents_appearance_settings_accent_preset_serde_roundtrip_all_six() {
    let base = AppearanceSettings::default();
    assert_eq!(
        base.accent_preset,
        AccentPreset::LiquidBlue,
        "fresh default must be Liquid Blue"
    );
    for preset in AccentPreset::all() {
        let mut s = base.clone();
        s.accent_preset = preset;
        let json = serde_json::to_string(&s)
            .unwrap_or_else(|e| panic!("serialize appearance failed: {e}"));
        let back: AppearanceSettings = serde_json::from_str(&json)
            .unwrap_or_else(|e| panic!("deserialize appearance failed: {e}"));
        assert_eq!(
            back.accent_preset, preset,
            "accent preset {:?} must survive JSON round-trip, json={json}",
            preset
        );
        assert_eq!(
            back,
            s,
            "full AppearanceSettings must round-trip losslessly for {}",
            preset.label()
        );
    }
}

#[test]
fn glass_liquid_accents_window_double_ring_swatches_click_applies_accent_everywhere() {
    let mut cx = TestAppContext::single();
    let (store, view, vtc) = mount_appearance(&mut cx);

    for preset in AccentPreset::all() {
        let slug = preset.slug();
        let sel = format!("appearance-accent-{slug}");
        scroll_to_selector(&view, vtc, &sel);
        draw_now(vtc);
        assert!(
            vtc.debug_bounds(leak_str(&sel)).is_some(),
            "swatch selector {sel} must render"
        );
        let outer_sel = format!("appearance-accent-ring-outer-{slug}");
        let inner_sel = format!("appearance-accent-ring-inner-{slug}");
        let ob = vtc.debug_bounds(leak_str(&outer_sel)).unwrap_or_else(|| {
            panic!("double-ring outer selector {outer_sel} must render on every accent swatch")
        });
        let ib = vtc.debug_bounds(leak_str(&inner_sel)).unwrap_or_else(|| {
            panic!("double-ring inner selector {inner_sel} must render on every accent swatch")
        });
        let ow = f32::from(ob.size.width);
        let iw = f32::from(ib.size.width);
        assert!(ow > iw + 6.0, "double-ring anatomy needs visible concentric ring gap: outer {ow} vs inner {iw} for {slug}");
        assert!(
            (f32::from(ob.center().x) - f32::from(ib.center().x)).abs() <= 1.5,
            "outer and inner rings must be concentric in x"
        );
        assert!(
            (f32::from(ob.center().y) - f32::from(ib.center().y)).abs() <= 1.5,
            "outer and inner rings must be concentric in y"
        );
    }

    assert_present_name(vtc);
    click_sel(&view, vtc, "appearance-accent-violet");
    let accent_violet = view.read_with(vtc, |v, _| v.theme().colors.accent);
    assert_eq!(
        view.read_with(vtc, |v, _| v.state.app_settings.appearance.accent_preset),
        AccentPreset::Violet,
        "clicking Violet swatch must update selected accent preset"
    );
    assert_hsla_close(
        accent_violet,
        preset_hsla(AccentPreset::Violet),
        0.004,
        "rendered theme accent after Violet click",
    );
    vtc.update(|_window, cx| {
        let gt = gpui_component::Theme::global(cx);
        assert_hsla_close(
            gt.colors.button_primary,
            accent_violet,
            0.004,
            "component button_primary after Violet click",
        );
    });

    click_sel(&view, vtc, "appearance-accent-glass_lime");
    let accent_lime = view.read_with(vtc, |v, _| v.theme().colors.accent);
    assert_eq!(
        view.read_with(vtc, |v, _| v.state.app_settings.appearance.accent_preset),
        AccentPreset::GlassLime,
        "clicking Glass Lime swatch must update selected accent preset"
    );
    assert!(
        wcag_contrast(
            view.read_with(vtc, |v, _| v.theme().glass.text_on_accent),
            accent_lime
        ) >= 4.5,
        "text_on_accent on active lime >= 4.5"
    );

    let saved = futures::executor::block_on(store.load_app_settings());
    assert_eq!(
        saved.appearance.accent_preset,
        AccentPreset::GlassLime,
        "clicked accent preset must persist to store and reload"
    );
}

fn assert_present_name(vtc: &mut VisualTestContext) {
    draw_now(vtc);
    assert!(
        vtc.debug_bounds("appearance-accent-name").is_some(),
        "appearance-accent-name label must render"
    );
}
