//! C05 window tests for Appearance settings controls, live theme application and persistence.

use std::sync::Arc;

use gpui::{point, px, size, Entity, Modifiers, TestAppContext, VisualTestContext};

use super::super::test_store::{self, FakeStore};
use super::super::RootView;
use crate::app::{Message, NavSection, SettingsScreen};
use crate::theme::{CodeFontPreset, FontFamilyPreset, Theme, ThemePalette};
use crate::views::ChatStore;

fn leak_str(s: &str) -> &'static str {
    Box::leak(s.to_string().into_boxed_str())
}

fn draw_now(vtc: &mut VisualTestContext) {
    vtc.update(|window, cx| {
        let _ = window.draw(cx);
    });
}

fn mount_appearance(
    cx: &mut TestAppContext,
) -> (Arc<FakeStore>, Entity<RootView>, &mut VisualTestContext) {
    let chat = test_store::sample_chat(1);
    let store = Arc::new(FakeStore::with_chat_and_skills(chat, Vec::new()));
    cx.update(gpui_component::init);
    let dyn_store: Arc<dyn ChatStore> = store.clone();
    let (view, vtc) = cx.add_window_view(move |window, cx| RootView::new(dyn_store, window, cx));
    vtc.run_until_parked();
    vtc.simulate_resize(size(px(1200.0), px(900.0)));
    view.update(vtc, |v, cx| {
        v.dispatch(Message::Nav(NavSection::Settings), cx);
        v.dispatch(Message::SetSettingsScreen(SettingsScreen::Appearance), cx);
    });
    vtc.run_until_parked();
    draw_now(vtc);
    (store, view, vtc)
}

fn scroll_to_selector(view: &Entity<RootView>, vtc: &mut VisualTestContext, selector: &str) {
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

fn click_sel(view: &Entity<RootView>, vtc: &mut VisualTestContext, selector: &str) {
    scroll_to_selector(view, vtc, selector);
    draw_now(vtc);
    let b = vtc
        .debug_bounds(leak_str(selector))
        .unwrap_or_else(|| panic!("selector {selector} must render with debug_bounds"));
    vtc.simulate_click(b.center(), Modifiers::default());
    vtc.run_until_parked();
    draw_now(vtc);
}

fn assert_present(vtc: &mut VisualTestContext, selector: &str) {
    draw_now(vtc);
    assert!(
        vtc.debug_bounds(leak_str(selector)).is_some(),
        "expected selector {selector} rendered on Appearance screen"
    );
}

#[test]
fn appearance_settings_window_controls_present_and_opacity_updates_live_theme_and_store() {
    let mut cx = TestAppContext::single();
    let (store, view, vtc) = mount_appearance(&mut cx);
    for sel in [
        "settings-screen-description",
        "appearance-palette-classic_dark",
        "appearance-palette-classic_light",
        "appearance-palette-glass_dark",
        "appearance-palette-glass_light",
        "appearance-opacity-label",
        "appearance-opacity-25",
        "appearance-opacity-50",
        "appearance-opacity-78",
        "appearance-opacity-100",
        "appearance-opacity-value",
        "appearance-font-normal",
        "appearance-font-large",
    ] {
        assert_present(vtc, sel);
    }
    click_sel(&view, vtc, "appearance-opacity-50");
    assert_eq!(
        view.read_with(vtc, |v, _| v
            .state
            .app_settings
            .appearance
            .glass_opacity_pct),
        50,
        "click opacity 50 updates setting state immediately"
    );
    let panel_a = view.read_with(vtc, |v, _| v.theme().glass.panel.a);
    assert!(
        (panel_a - crate::theme::glass::panel_alpha(50)).abs() < 1e-5,
        "RootView theme rebuilt live with new glass alpha after click, got {panel_a}"
    );
    assert_eq!(
        store
            .app_settings
            .lock()
            .map(|g| g.appearance.glass_opacity_pct)
            .unwrap_or(0),
        50,
        "opacity choice persisted to store app_settings"
    );
}

#[test]
fn appearance_settings_window_font_presets_custom_input_and_live_font_tokens() {
    let mut cx = TestAppContext::single();
    let (store, view, vtc) = mount_appearance(&mut cx);
    assert_present(vtc, "appearance-font-preset-system_default");
    assert_present(vtc, "appearance-font-preset-inter");
    assert_present(vtc, "appearance-font-family-input");
    assert_present(vtc, "appearance-font-family-apply");

    click_sel(&view, vtc, "appearance-font-preset-inter");
    assert_eq!(
        view.read_with(vtc, |v, _| v.state.app_settings.appearance.font_preset),
        FontFamilyPreset::Inter,
        "Inter preset chip updates font_preset"
    );
    assert_eq!(
        view.read_with(vtc, |v, _| v.theme().font_family),
        "Inter",
        "applied Theme carries Inter font family immediately"
    );

    vtc.update(|window, cx| {
        view.update(cx, |v, cx| {
            v.appearance_font_input.update(cx, |i, cx| {
                i.set_value("Custom Sans 42".to_string(), window, cx)
            });
        });
    });
    click_sel(&view, vtc, "appearance-font-family-apply");
    let (preset, resolved) = view.read_with(vtc, |v, _| {
        let a = &v.state.app_settings.appearance;
        (a.font_preset, a.resolved_font_family())
    });
    assert_eq!(
        preset,
        FontFamilyPreset::Custom,
        "free-text apply switches font_preset to Custom"
    );
    assert_eq!(
        resolved, "Custom Sans 42",
        "custom family resolved for root font application"
    );
    assert_eq!(
        store
            .app_settings
            .lock()
            .map(|g| g.appearance.ui_font_family.clone())
            .unwrap_or_default(),
        "Custom Sans 42",
        "custom font family persisted in app_settings"
    );
}

#[test]
fn appearance_settings_window_palette_scale_and_chat_font_non_conflict() {
    let mut cx = TestAppContext::single();
    let (_store, view, vtc) = mount_appearance(&mut cx);
    click_sel(&view, vtc, "appearance-palette-glass_light");
    let is_glass_light = view.read_with(vtc, |v, _| {
        v.theme().is_glass() && v.theme().palette == ThemePalette::GlassLight
    });
    assert!(
        is_glass_light,
        "Glass Light palette applied live to RootView theme"
    );

    click_sel(&view, vtc, "appearance-font-large");
    assert_eq!(
        view.read_with(vtc, |v, _| v.state.app_settings.chat_font_size),
        crate::app_settings::ChatFontSize::Large
    );
    assert_eq!(
        view.read_with(vtc, |v, _| v
            .state
            .app_settings
            .appearance
            .ui_font_scale_pct),
        100,
        "chat text preset does not silently alter UI scale"
    );

    assert_present(vtc, "appearance-scale-115");
    click_sel(&view, vtc, "appearance-scale-115");
    let (scale_pct, chat_size) = view.read_with(vtc, |v, _| {
        (
            v.state.app_settings.appearance.ui_font_scale_pct,
            v.state.app_settings.chat_font_size,
        )
    });
    assert_eq!(scale_pct, 115, "UI scale 115 chip applies UI scale percent");
    assert_eq!(
        chat_size,
        crate::app_settings::ChatFontSize::Large,
        "UI scale leaves chat font size preset untouched"
    );
    let (ui_scale, chat_px) = view.read_with(vtc, |v, _| {
        (
            v.theme().ui_font_scale,
            v.state.app_settings.chat_font_size.px(),
        )
    });
    assert!(
        (ui_scale - 1.15).abs() < 1e-4,
        "Theme carries ui_font_scale 1.15, got {ui_scale}"
    );
    assert!(
        (chat_px - 16.0).abs() < 1e-4,
        "chat font px stays 16.0 for Large, non-conflicting"
    );

    click_sel(&view, vtc, "appearance-palette-classic_dark");
    assert!(
        view.read_with(vtc, |v, _| !v.theme().is_glass()
            && v.theme().colors.surface_base == Theme::dark().colors.surface_base),
        "Classic Dark palette still available and identical"
    );
}

#[test]
fn appearance_settings_window_code_font_and_opacity_bounds_steppers() {
    let mut cx = TestAppContext::single();
    let (_store, view, vtc) = mount_appearance(&mut cx);
    assert_present(vtc, "appearance-code-font-menlo");
    assert_present(vtc, "appearance-code-font-monaco");
    assert_present(vtc, "appearance-code-font-sf_mono");
    click_sel(&view, vtc, "appearance-code-font-monaco");
    assert_eq!(
        view.read_with(vtc, |v, _| v.state.app_settings.appearance.code_font),
        CodeFontPreset::Monaco
    );
    assert_eq!(
        view.read_with(vtc, |v, _| v.theme().code_font_family),
        "Monaco",
        "Theme code_font_family updates to Monaco"
    );

    assert_present(vtc, "appearance-opacity-inc");
    assert_present(vtc, "appearance-opacity-dec");
    for _ in 0..20 {
        click_sel(&view, vtc, "appearance-opacity-inc");
    }
    assert_eq!(
        view.read_with(vtc, |v, _| v
            .state
            .app_settings
            .appearance
            .glass_opacity_pct),
        100,
        "opacity + stepper clamps at 100% upper bound"
    );
    for _ in 0..30 {
        click_sel(&view, vtc, "appearance-opacity-dec");
    }
    assert_eq!(
        view.read_with(vtc, |v, _| v
            .state
            .app_settings
            .appearance
            .glass_opacity_pct),
        5,
        "opacity - stepper clamps at 5% lower bound"
    );
    for _ in 0..20 {
        click_sel(&view, vtc, "appearance-main-bg-opacity-dec");
    }
    assert_eq!(
        view.read_with(vtc, |v, _| v
            .state
            .app_settings
            .appearance
            .main_bg_opacity_pct),
        0,
        "main background opacity stepper clamps at 0% lower bound"
    );
    click_sel(&view, vtc, "appearance-main-bg-opacity-70");
    assert_eq!(
        view.read_with(vtc, |v, _| v
            .state
            .app_settings
            .appearance
            .main_bg_opacity_pct),
        70,
        "main background opacity 70% preset chip applies setting"
    );
}
