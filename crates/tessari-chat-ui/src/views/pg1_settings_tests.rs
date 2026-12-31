//! PG1 tests: label-only Settings rail, top descriptions, Appearance font size.

use std::collections::BTreeSet;
use std::sync::Arc;

use gpui::{px, size, TestAppContext, VisualTestContext};
use tessari_chat_core::chats::Chat;

use super::root::ChatStore;
use super::settings::{settings_nav_items, settings_screen_description};
use super::RootView;
use gpui::{point, Modifiers};

fn draw_now(vtc: &mut VisualTestContext) {
    vtc.update(|window, cx| {
        window.draw(cx).clear(cx);
    });
}

fn bounds_for(vtc: &mut VisualTestContext, selector: &str) -> gpui::Bounds<gpui::Pixels> {
    vtc.debug_bounds(Box::leak(selector.to_string().into_boxed_str()))
        .unwrap_or_else(|| panic!("missing debug bounds for {selector}"))
}

fn click_selector(vtc: &mut VisualTestContext, selector: &str) {
    let b = bounds_for(vtc, selector);
    let pos = point(
        b.origin.x + b.size.width / 2.0,
        b.origin.y + b.size.height / 2.0,
    );
    vtc.simulate_click(pos, Modifiers::default());
    vtc.run_until_parked();
    draw_now(vtc);
}

fn overlap_area(a: gpui::Bounds<gpui::Pixels>, b: gpui::Bounds<gpui::Pixels>) -> f32 {
    let ax0 = f32::from(a.origin.x);
    let ay0 = f32::from(a.origin.y);
    let bx0 = f32::from(b.origin.x);
    let by0 = f32::from(b.origin.y);
    let w = (ax0 + f32::from(a.size.width)).min(bx0 + f32::from(b.size.width)) - ax0.max(bx0);
    let h = (ay0 + f32::from(a.size.height)).min(by0 + f32::from(b.size.height)) - ay0.max(by0);
    if w > 0.0 && h > 0.0 {
        w * h
    } else {
        0.0
    }
}
use crate::app::{Message, NavSection, SettingsScreen};
use crate::app_settings::{AppSettings, ChatFontSize};
use crate::views::test_store::{self, FakeStore};

// Explicit user directive 2026-12-28 adds Settings -> Downloads screen (10 screens total).
const ALL_SCREENS: [(SettingsScreen, &str); 10] = [
    (SettingsScreen::Context, "Context"),
    (SettingsScreen::SystemPrompt, "System prompt"),
    (SettingsScreen::Defaults, "Defaults"),
    (SettingsScreen::Models, "Models"),
    (SettingsScreen::Mcp, "MCP"),
    (SettingsScreen::Lsp, "LSP"),
    (SettingsScreen::Downloads, "Downloads"),
    (SettingsScreen::Ssh, "SSH"),
    (SettingsScreen::Appearance, "Appearance"),
    (SettingsScreen::Plugins, "Plugins"),
];

#[test]
fn pg1_settings_nav_items_and_descriptions_unique() {
    let items = settings_nav_items();
    assert_eq!(items.len(), 10, "left rail has all 10 settings screens");
    let labels: BTreeSet<&str> = items.iter().map(|(_, label)| *label).collect();
    assert_eq!(labels.len(), 10, "rail labels are unique");
    for (screen, label) in ALL_SCREENS {
        assert!(labels.contains(label), "rail contains label {label}");
        assert!(
            items.iter().any(|(s, _)| *s == screen),
            "rail contains screen {screen:?}"
        );
    }
    let mut descs = BTreeSet::new();
    for (screen, label) in ALL_SCREENS {
        let desc = settings_screen_description(screen);
        assert!(
            !desc.trim().is_empty(),
            "screen {label} has non-empty top description"
        );
        assert!(
            descs.insert(desc),
            "description for {label} is unique: {desc}"
        );
    }
}

#[test]
fn pg1_chat_font_size_mapping_and_serde_defaults() {
    assert_eq!(ChatFontSize::Small.px(), 12.0);
    assert_eq!(ChatFontSize::Normal.px(), 14.0);
    assert_eq!(ChatFontSize::Large.px(), 16.0);
    assert_eq!(ChatFontSize::ExtraLarge.px(), 18.0);
    assert_eq!(
        ChatFontSize::all(),
        [
            ChatFontSize::Small,
            ChatFontSize::Normal,
            ChatFontSize::Large,
            ChatFontSize::ExtraLarge
        ]
    );
    assert_eq!(ChatFontSize::ExtraLarge.label(), "Extra Large");
    assert_eq!(ChatFontSize::ExtraLarge.slug(), "extra_large");

    let defaults = AppSettings::default();
    assert_eq!(defaults.chat_font_size, ChatFontSize::Normal);
    let parsed: AppSettings =
        serde_json::from_str("{}").unwrap_or_else(|e| panic!("parse empty settings: {e}"));
    assert_eq!(parsed.chat_font_size, ChatFontSize::Normal);

    let custom = AppSettings {
        chat_font_size: ChatFontSize::ExtraLarge,
        ..Default::default()
    };
    let json = serde_json::to_string(&custom).unwrap_or_else(|e| panic!("encode: {e}"));
    assert!(
        json.contains("\"extra_large\""),
        "serde snake_case value: {json}"
    );
    let back: AppSettings = serde_json::from_str(&json).unwrap_or_else(|e| panic!("decode: {e}"));
    assert_eq!(back, custom);
}

fn mount_settings(
    cx: &mut TestAppContext,
    store: Arc<FakeStore>,
) -> (gpui::Entity<RootView>, &mut VisualTestContext) {
    cx.update(gpui_component::init);
    let dyn_store: Arc<dyn ChatStore> = store;
    let (view, vtc) = cx.add_window_view(move |window, cx| RootView::new(dyn_store, window, cx));
    vtc.run_until_parked();
    vtc.simulate_resize(size(px(1200.0), px(900.0)));
    view.update(vtc, |v, cx| {
        v.dispatch(Message::Nav(NavSection::Settings), cx);
        v.dispatch(Message::SetSettingsScreen(SettingsScreen::Context), cx);
    });
    vtc.run_until_parked();
    draw_now(vtc);
    (view, vtc)
}

#[test]
fn pg1_window_settings_rail_has_no_subtitles_and_top_description_inside_right_pane() {
    let chat = test_store::sample_chat(2);
    let store = Arc::new(FakeStore::with_chat_and_skills(chat, Vec::new()));
    let mut cx = TestAppContext::single();
    let (view, vtc) = mount_settings(&mut cx, store);

    for (screen, label) in ALL_SCREENS {
        view.update(vtc, |v, cx| {
            v.dispatch(Message::SetSettingsScreen(screen), cx);
        });
        vtc.run_until_parked();
        draw_now(vtc);

        let nav_sel: &'static str = Box::leak(format!("settings-nav-{label}").into_boxed_str());
        let label_sel: &'static str =
            Box::leak(format!("settings-nav-label-{label}").into_boxed_str());
        let nav = vtc
            .debug_bounds(nav_sel)
            .unwrap_or_else(|| panic!("rail item {nav_sel} rendered"));
        let lbl = vtc
            .debug_bounds(label_sel)
            .unwrap_or_else(|| panic!("label-only child {label_sel} rendered"));
        let nav_bottom = f32::from(nav.origin.y) + f32::from(nav.size.height);
        let lbl_bottom = f32::from(lbl.origin.y) + f32::from(lbl.size.height);
        assert!(
            lbl_bottom <= nav_bottom + 0.5,
            "label {label} lies inside its nav row"
        );
        assert!(
            nav_bottom - lbl_bottom < 10.0,
            "rail item {label} must have NO subtitle below label (bottom gap {}px >= 10px)",
            nav_bottom - lbl_bottom
        );
        assert!(
            f32::from(nav.size.height) < 38.0,
            "rail item {label} height {}px must fit a single text line (no subtitle row)",
            f32::from(nav.size.height)
        );

        let desc = vtc
            .debug_bounds("settings-screen-description")
            .unwrap_or_else(|| panic!("top description rendered for {label}"));
        let scroll = vtc
            .debug_bounds("settings-scroll")
            .unwrap_or_else(|| panic!("settings-scroll has debug selector"));
        assert!(
            f32::from(desc.origin.x) >= f32::from(scroll.origin.x) - 1.0,
            "description sits in right content pane for {label}"
        );
        assert!(
            f32::from(desc.origin.y) >= f32::from(scroll.origin.y) - 1.0
                && f32::from(desc.origin.y) <= f32::from(scroll.origin.y) + 60.0,
            "description sits at top of opened pane for {label}: desc_y={} scroll_y={}",
            f32::from(desc.origin.y),
            f32::from(scroll.origin.y)
        );
    }

    let first = bounds_for(vtc, "settings-nav-Context");
    let second = bounds_for(vtc, "settings-nav-System prompt");
    assert_eq!(overlap_area(first, second), 0.0, "rail rows do not overlap");

    view.update(vtc, |v, cx| {
        v.dispatch(Message::SetSettingsScreen(SettingsScreen::Plugins), cx);
    });
    vtc.run_until_parked();
    draw_now(vtc);
    assert!(
        vtc.debug_bounds("plugin-count-label").is_some()
            && vtc.debug_bounds("plugin-empty-state").is_some(),
        "Plugins screen renders real registry count and empty state"
    );
}

#[test]
fn pg1_window_appearance_chips_persist_font_choice_and_change_chat_bubble_size() {
    let chat: Chat = test_store::sample_chat(3);
    let chat_id = chat.id();
    let mids: Vec<_> = chat.messages().iter().map(|m| m.id()).collect();
    assert!(mids.len() >= 3);
    let mid = mids[2];
    let store = Arc::new(FakeStore::with_chat_and_skills(chat, Vec::new()));
    let mut cx = TestAppContext::single();
    cx.update(gpui_component::init);
    let dyn_store: Arc<dyn ChatStore> = store.clone();
    let (view, vtc) = cx.add_window_view(move |window, cx| RootView::new(dyn_store, window, cx));
    vtc.run_until_parked();
    vtc.simulate_resize(size(px(1200.0), px(900.0)));

    let show_chat = |view: &gpui::Entity<RootView>, vtc: &mut VisualTestContext| {
        view.update(vtc, |v, cx| {
            v.dispatch(Message::Nav(NavSection::Chats), cx);
            v.dispatch(Message::SelectChat(chat_id), cx);
            v.state.current = Some(chat_id);
        });
        vtc.run_until_parked();
        draw_now(vtc);
    };

    show_chat(&view, vtc);
    let bubble_sel: &'static str = Box::leak(format!("msg-bubble-{mid}").into_boxed_str());
    let b_normal = vtc
        .debug_bounds(bubble_sel)
        .unwrap_or_else(|| panic!("chat bubble {mid} rendered at Normal size"));
    assert_eq!(
        view.read_with(vtc, |v, _| v.state.app_settings.chat_font_size),
        ChatFontSize::Normal
    );

    view.update(vtc, |v, cx| {
        v.dispatch(Message::Nav(NavSection::Settings), cx);
        v.dispatch(Message::SetSettingsScreen(SettingsScreen::Appearance), cx);
    });
    vtc.run_until_parked();
    draw_now(vtc);
    assert!(
        vtc.debug_bounds("settings-screen-description").is_some(),
        "Appearance screen shows its description at top"
    );
    for slug in ["small", "normal", "large", "extra_large"] {
        assert!(
            vtc.debug_bounds(Box::leak(
                format!("appearance-font-{slug}").into_boxed_str()
            ))
            .is_some(),
            "font chip {slug} rendered"
        );
    }

    click_selector(vtc, "appearance-font-extra_large");
    vtc.run_until_parked();
    assert_eq!(
        store
            .app_settings
            .lock()
            .map(|v| v.chat_font_size)
            .unwrap_or_default(),
        ChatFontSize::ExtraLarge,
        "Extra Large choice persisted to store app_settings"
    );
    assert_eq!(
        view.read_with(vtc, |v, _| v.state.app_settings.chat_font_size),
        ChatFontSize::ExtraLarge
    );

    show_chat(&view, vtc);
    let b_xl = vtc
        .debug_bounds(bubble_sel)
        .unwrap_or_else(|| panic!("chat bubble rendered after Extra Large"));
    assert!(
        f32::from(b_xl.size.height) > f32::from(b_normal.size.height) + 4.0,
        "chat body text grows with Extra Large: normal_h={} xl_h={}",
        f32::from(b_normal.size.height),
        f32::from(b_xl.size.height)
    );

    view.update(vtc, |v, cx| {
        v.dispatch(Message::Nav(NavSection::Settings), cx);
        v.dispatch(Message::SetSettingsScreen(SettingsScreen::Appearance), cx);
    });
    vtc.run_until_parked();
    draw_now(vtc);
    click_selector(vtc, "appearance-font-small");
    show_chat(&view, vtc);
    let b_small = vtc
        .debug_bounds(bubble_sel)
        .unwrap_or_else(|| panic!("chat bubble rendered after Small"));
    assert!(
        f32::from(b_small.size.height) < f32::from(b_xl.size.height),
        "chat body shrinks back with Small: small_h={} xl_h={}",
        f32::from(b_small.size.height),
        f32::from(b_xl.size.height)
    );
}
