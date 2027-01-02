//! C03 `glass_sidebar_ui` window & token tests for expanded Glass sidebar.

use std::sync::Arc;

use gpui::{px, size, Modifiers, TestAppContext, VisualTestContext};
use tessari_chat_types::ChatId;

use super::super::test_store::{self, FakeStore};
use crate::app::{sidebar_primary_nav, NavSection};
use crate::theme::glass::wcag_contrast;
use crate::theme::{AccentPreset, CodeFontPreset, FontFamilyPreset, Theme, ThemePalette};
use crate::views::{ChatStore, RootView};

fn draw_now(vtc: &mut VisualTestContext) {
    vtc.update(|window, cx| {
        window.draw(cx).clear(cx);
    });
}

fn sel(s: &str) -> &'static str {
    Box::leak(s.to_string().into_boxed_str())
}

fn mount(
    cx: &mut TestAppContext,
) -> (
    gpui::Entity<RootView>,
    &mut VisualTestContext,
    ChatId,
    Arc<FakeStore>,
) {
    let chat = test_store::sample_chat(5);
    let chat_id = chat.id();
    let store = Arc::new(FakeStore::with_chat_and_skills(chat, Vec::new()));
    cx.update(gpui_component::init);
    let dyn_store: Arc<dyn ChatStore> = store.clone();
    let (view, vtc) = cx.add_window_view(move |window, cx| RootView::new(dyn_store, window, cx));
    vtc.run_until_parked();
    vtc.simulate_resize(size(px(1280.0), px(900.0)));
    vtc.run_until_parked();
    draw_now(vtc);
    vtc.run_until_parked();
    draw_now(vtc);
    (view, vtc, chat_id, store)
}

fn click_sel(vtc: &mut VisualTestContext, selector: &str) {
    draw_now(vtc);
    let b = vtc
        .debug_bounds(sel(selector))
        .unwrap_or_else(|| panic!("selector {selector} expected rendered for click"));
    vtc.simulate_click(b.center(), Modifiers::default());
    vtc.run_until_parked();
    draw_now(vtc);
}

fn assert_present(vtc: &mut VisualTestContext, selector: &str) {
    draw_now(vtc);
    assert!(
        vtc.debug_bounds(sel(selector)).is_some(),
        "expected selector {selector} rendered on expanded sidebar"
    );
}

#[test]
fn glass_sidebar_ui_expanded_glass_panel_search_and_floating_insets() {
    let mut cx = TestAppContext::single();
    let (_view, vtc, _cid, _store) = mount(&mut cx);

    for s in [
        "sidebar-glass-panel",
        "sidebar-brand-logo",
        "sidebar-brand-name",
        "topbar-left-sidebar-toggle",
        "sidebar-search-pill",
        "sidebar-search-kbd",
        "new-chat",
        "bottom-nav-bar",
        "bottom-nav-more",
        "night-mode-switch",
        "loaded-model-block",
        "chat-list-scroll",
    ] {
        assert_present(vtc, s);
    }

    let panel = vtc
        .debug_bounds("sidebar-glass-panel")
        .expect("sidebar-glass-panel bounds");
    let pill = vtc
        .debug_bounds("sidebar-search-pill")
        .expect("sidebar-search-pill bounds");
    let pill_h = f32::from(pill.size.height);
    assert!(
        (34.0..=38.0).contains(&pill_h),
        "search pill height must be ~36px, got {pill_h}"
    );

    let panel_x = f32::from(panel.origin.x);
    let pill_inset = f32::from(pill.origin.x) - panel_x;
    assert!(
        (9.0..=20.0).contains(&pill_inset),
        "search pill must float inside glass card with ~12px inner margin, got inset {pill_inset}"
    );

    let nav_row = vtc
        .debug_bounds("bottom-nav-row-Library")
        .expect("bottom-nav-row-Library bounds");
    let nav_inset = f32::from(nav_row.origin.x) - panel_x;
    assert!(
        (9.0..=22.0).contains(&nav_inset),
        "nav pill must float inside glass card with inner margin, got inset {nav_inset}"
    );
    assert!(
        (f32::from(nav_row.size.height) - 32.0).abs() < 0.6,
        "nav pill row height stays compact 32px"
    );
}

#[test]
fn glass_sidebar_ui_brand_badge_uses_our_logo_and_alignment() {
    let mut cx = TestAppContext::single();
    let (_view, vtc, _cid, _store) = mount(&mut cx);
    let logo = vtc.debug_bounds("sidebar-brand-logo").expect("logo bounds");
    let name = vtc
        .debug_bounds("sidebar-brand-name")
        .expect("brand name bounds");
    let lw = f32::from(logo.size.width);
    let lh = f32::from(logo.size.height);
    assert!(
        (34.0..=38.0).contains(&lw) && (34.0..=38.0).contains(&lh),
        "brand logo badge must be 36x36 circle, got {lw}x{lh}"
    );

    let logo_right = f32::from(logo.origin.x) + lw;
    assert!(
        logo_right <= f32::from(name.origin.x) + 0.5,
        "logo badge sits left of brand title"
    );
    let logo_cy = f32::from(logo.origin.y) + lh / 2.0;
    let name_cy = f32::from(name.origin.y) + f32::from(name.size.height) / 2.0;
    assert!(
        (logo_cy - name_cy).abs() < 4.0,
        "logo badge vertically centered with title"
    );

    let svg = include_str!("../../../assets/logo-mark.svg");
    assert!(
        svg.contains("x1=\"64\"") && svg.contains("<circle"),
        "our Tessari T + mesh brand mark SVG embedded (not a placeholder tile)"
    );
}

#[test]
fn glass_sidebar_ui_primary_nav_chat_click_and_more_menu_parity() {
    let mut cx = TestAppContext::single();
    let (view, vtc, chat_id, _store) = mount(&mut cx);
    assert_eq!(
        sidebar_primary_nav().len(),
        4,
        "exactly 4 primary bottom nav items"
    );

    for (section, label, _icon) in sidebar_primary_nav() {
        let row_sel = format!("bottom-nav-row-{label}");
        assert_present(vtc, &row_sel);
        click_sel(vtc, &row_sel);
        assert_eq!(
            view.read_with(vtc, |v, _| v.state.nav),
            section,
            "clicking {row_sel} navigates to {section:?}"
        );
    }

    let chat_sel = format!("chat-{chat_id}");
    assert_present(vtc, &chat_sel);
    click_sel(vtc, &chat_sel);
    assert_eq!(
        view.read_with(vtc, |v, _| v.state.current),
        Some(chat_id),
        "clicking sidebar chat selects that chat"
    );

    click_sel(vtc, "bottom-nav-more");
    assert_present(vtc, "sidebar-more-menu");
    assert!(
        vtc.debug_bounds("more-item-Chats").is_none(),
        "More menu never contains Chats"
    );
    for label in ["Engines", "Skills", "Server", "Providers"] {
        assert_present(vtc, &format!("more-item-{label}"));
    }
    click_sel(vtc, "more-item-Engines");
    assert_eq!(
        view.read_with(vtc, |v, _| v.state.nav),
        NavSection::Engines,
        "More item Engines navigates to Engines"
    );
    draw_now(vtc);
    assert!(
        vtc.debug_bounds("sidebar-more-menu").is_none(),
        "More flyout closes after selecting an item"
    );
}

#[test]
fn glass_sidebar_ui_collapse_button_toggles_to_rail_and_expand_back() {
    let mut cx = TestAppContext::single();
    let (_view, vtc, _cid, _store) = mount(&mut cx);
    assert_present(vtc, "topbar-left-sidebar-toggle");
    assert_present(vtc, "sidebar-search-pill");

    click_sel(vtc, "topbar-left-sidebar-toggle");
    assert_present(vtc, "glass-rail-capsule");
    assert!(vtc.debug_bounds("glass-rail-expand").is_none());
    assert!(
        vtc.debug_bounds("sidebar-search-pill").is_none(),
        "expanded search pill hidden in collapsed rail mode"
    );

    click_sel(vtc, "topbar-left-sidebar-toggle");
    assert_present(vtc, "sidebar-search-pill");
    assert!(
        vtc.debug_bounds("glass-rail-capsule").is_none(),
        "rail capsule unmounted after expand back to full sidebar"
    );
}

#[test]
fn glass_sidebar_ui_night_mode_switch_click_toggles_and_persists() {
    let mut cx = TestAppContext::single();
    let (view, vtc, _cid, store) = mount(&mut cx);
    assert_present(vtc, "night-mode-switch");

    let night0 = view.read_with(vtc, |v, _| v.state.app_settings.appearance.night_mode_on());
    assert!(night0, "default appearance starts in Night/Glass Dark mode");

    click_sel(vtc, "night-mode-switch");
    let night1 = view.read_with(vtc, |v, _| v.state.app_settings.appearance.night_mode_on());
    assert!(
        !night1,
        "clicking night-mode-switch turns Night mode OFF (light palette)"
    );
    assert_eq!(
        view.read_with(vtc, |v, _| v.theme().palette),
        ThemePalette::GlassLight
    );
    vtc.update(|_window, cx| {
        assert!(
            !gpui_component::Theme::global(cx).mode.is_dark(),
            "component theme follows Night mode OFF without stale dark"
        );
    });
    let saved1 = futures::executor::block_on(store.load_app_settings());
    assert!(
        !saved1.appearance.night_mode_on(),
        "Night mode OFF persisted to store"
    );

    click_sel(vtc, "night-mode-switch");
    let night2 = view.read_with(vtc, |v, _| v.state.app_settings.appearance.night_mode_on());
    assert!(night2, "second click toggles Night mode back ON");
    let saved2 = futures::executor::block_on(store.load_app_settings());
    assert!(
        saved2.appearance.night_mode_on(),
        "Night mode ON persisted back to store"
    );
}

#[test]
fn glass_sidebar_ui_search_pill_click_opens_message_search_with_kbd_chip() {
    let mut cx = TestAppContext::single();
    let (_view, vtc, _cid, _store) = mount(&mut cx);
    assert_present(vtc, "sidebar-search-pill");
    assert_present(vtc, "sidebar-search-kbd");
    draw_now(vtc);
    assert!(
        vtc.debug_bounds("chat-msg-search-panel").is_none(),
        "message search panel closed before clicking search pill"
    );

    let pill = vtc
        .debug_bounds("sidebar-search-pill")
        .expect("pill bounds");
    let kbd = vtc
        .debug_bounds("sidebar-search-kbd")
        .expect("kbd chip bounds");
    assert!(
        f32::from(kbd.origin.x) >= f32::from(pill.origin.x),
        "kbd chip sits inside search pill"
    );
    assert!(
        f32::from(kbd.origin.x) + f32::from(kbd.size.width)
            <= f32::from(pill.origin.x) + f32::from(pill.size.width) + 0.5,
        "kbd chip right edge inside search pill"
    );

    click_sel(vtc, "sidebar-search-pill");
    assert!(
        vtc.debug_bounds("chat-msg-search-panel").is_none(),
        "user directive P1-E: clicking sidebar search input focuses inline field without opening overlay"
    );
    let wh = vtc.update(|window, _| window.window_handle());
    vtc.cx.simulate_keystrokes(wh, "enter");
    for _ in 0..3 {
        vtc.run_until_parked();
    }
    assert_present(vtc, "chat-msg-search-panel");
    assert_present(vtc, "chat-msg-search-input");
}

#[test]
fn glass_sidebar_ui_active_hover_tokens_and_new_chat_above_list_order() {
    for palette in [ThemePalette::GlassDark, ThemePalette::GlassLight] {
        let t = Theme::from_appearance(
            palette,
            AccentPreset::LiquidBlue,
            78,
            FontFamilyPreset::SystemDefault,
            100,
            CodeFontPreset::Menlo,
        );
        let active_a: gpui::Rgba = t.glass.active_pill.into();
        let hover_a: gpui::Rgba = t.glass.hover_pill.into();
        assert!(
            active_a.a > hover_a.a,
            "active pill fill denser than hover pill on {palette:?}"
        );
        let ar: gpui::Rgba = t.glass.active_pill_rim.into();
        let br: gpui::Rgba = t.glass.rim.into();
        assert!(
            ar.a > br.a
                || wcag_contrast(t.glass.active_pill_rim, t.glass.active_pill)
                    > wcag_contrast(t.glass.rim, t.glass.panel),
            "active pill rim more prominent than base hairline"
        );
    }

    let mut cx = TestAppContext::single();
    let (_view, vtc, _cid, _store) = mount(&mut cx);
    assert_present(vtc, "new-chat");
    assert_present(vtc, "chat-list-scroll");
    assert_present(vtc, "bottom-nav-bar");
    let cta = vtc.debug_bounds("new-chat").expect("new-chat bounds");
    let list = vtc
        .debug_bounds("chat-list-scroll")
        .expect("chat-list-scroll bounds");
    let bar = vtc
        .debug_bounds("bottom-nav-bar")
        .expect("bottom-nav-bar bounds");
    assert!(
        f32::from(cta.origin.y) + f32::from(cta.size.height) <= f32::from(list.origin.y) + 1.0,
        "New chat CTA sits above chat list (R-004)"
    );
    assert!(
        f32::from(list.origin.y) + f32::from(list.size.height) <= f32::from(bar.origin.y) + 1.0,
        "chat list sits above bottom nav bar"
    );
}
