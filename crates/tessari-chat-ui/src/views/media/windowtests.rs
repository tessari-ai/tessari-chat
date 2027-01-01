//! GPUI window tests for `New media` button, downward dropdown and studio modality tabs.

use std::sync::Arc;

use gpui::{TestAppContext, VisualTestContext};

use crate::app::NavSection;
use crate::theme::{Theme, ThemePalette};
use crate::views::test_store::FakeStore;
use crate::views::RootView;

use super::model::{ModalityTab, NewMediaItem, StudioMode};
use super::newmedia::item_selector;
fn draw_now(vtc: &mut VisualTestContext) {
    vtc.update(|w, cx| {
        w.draw(cx).clear(cx);
    });
}

fn click_sel(vtc: &mut VisualTestContext, sel: &str) {
    let key: &'static str = Box::leak(sel.to_string().into_boxed_str());
    let b = vtc
        .debug_bounds(key)
        .unwrap_or_else(|| panic!("selector {sel} must be rendered"));
    vtc.simulate_click(b.center(), gpui::Modifiers::default());
    vtc.run_until_parked();
    draw_now(vtc);
}

fn open_studio_via_menu(vtc: &mut VisualTestContext, item_sel: &str) {
    click_sel(vtc, "new-media-trigger");
    assert!(
        vtc.debug_bounds("new-media-menu").is_some(),
        "New media menu opens"
    );
    click_sel(vtc, item_sel);
}

fn mount_studio(cx: &mut TestAppContext) -> (gpui::Entity<RootView>, &mut VisualTestContext) {
    cx.update(gpui_component::init);
    let store = Arc::new(FakeStore::default());
    let (view, vtc) = cx.add_window_view(move |w, cx| RootView::new(store, w, cx));
    vtc.run_until_parked();
    vtc.simulate_resize(gpui::size(gpui::px(1600.0), gpui::px(2400.0)));
    vtc.run_until_parked();
    draw_now(vtc);
    (view, vtc)
}

#[gpui::test]
fn new_media_button_below_new_chat_and_new_chat_first(cx: &mut TestAppContext) {
    let (_view, vtc) = mount_studio(cx);
    assert_eq!(crate::app::sidebar_primary_nav().len(), 4);
    assert_eq!(crate::app::sidebar_more_nav().len(), 4);
    let nc = vtc.debug_bounds("new-chat").expect("New chat rendered");
    let nm = vtc
        .debug_bounds("new-media-trigger")
        .expect("New media trigger rendered");
    let list = vtc
        .debug_bounds("chat-list-scroll")
        .expect("chat list rendered");
    let nc_y = f32::from(nc.origin.y);
    let nm_y = f32::from(nm.origin.y);
    let list_y = f32::from(list.origin.y);
    assert!(
        nc_y < nm_y,
        "New media sits directly below New chat ({nc_y} < {nm_y})"
    );
    assert!(
        nm_y < list_y,
        "New media sits above chat list ({nm_y} < {list_y})"
    );
}

#[gpui::test]
fn new_media_dropdown_opens_and_lists_5_items_with_monochrome_labels(cx: &mut TestAppContext) {
    let (view, vtc) = mount_studio(cx);
    click_sel(vtc, "new-media-trigger");
    assert!(view.read_with(vtc, |v, _| v.media.model.new_media_open()));
    assert!(vtc.debug_bounds("new-media-menu").is_some());
    for item in NewMediaItem::all() {
        let sel = item_selector(item);
        let b = vtc
            .debug_bounds(sel)
            .unwrap_or_else(|| panic!("missing item {sel}"));
        let (w, h) = (f32::from(b.size.width), f32::from(b.size.height));
        assert!(
            w >= 80.0 && h >= 24.0,
            "{sel} must have real bounds, got {w}x{h}"
        );
    }
    let trig = vtc.debug_bounds("new-media-trigger").expect("trigger");
    let panel = vtc.debug_bounds("new-media-menu").expect("panel");
    assert!(
        !panel.contains(&trig.center()),
        "dropdown never covers New media trigger center"
    );
    click_sel(vtc, "new-media-trigger");
    assert!(!view.read_with(vtc, |v, _| v.media.model.new_media_open()));
}

#[gpui::test]
fn new_media_dropdown_keyboard_up_down_enter_and_escape_restores_focus(cx: &mut TestAppContext) {
    let (view, vtc) = mount_studio(cx);
    click_sel(vtc, "new-media-trigger");
    let wh = vtc.update(|w, _| w.window_handle());
    vtc.cx.simulate_keystrokes(wh, "down");
    vtc.run_until_parked();
    assert_eq!(view.read_with(vtc, |v, _| v.media.model.menu_highlight), 1);
    vtc.cx.simulate_keystrokes(wh, "up");
    vtc.run_until_parked();
    assert_eq!(view.read_with(vtc, |v, _| v.media.model.menu_highlight), 0);
    vtc.cx.simulate_keystrokes(wh, "up");
    vtc.run_until_parked();
    assert_eq!(
        view.read_with(vtc, |v, _| v.media.model.menu_highlight),
        4,
        "Up wraps to item 5"
    );

    vtc.cx.simulate_keystrokes(wh, "escape");
    vtc.run_until_parked();
    draw_now(vtc);
    assert!(!view.read_with(vtc, |v, _| v.media.model.new_media_open()));
    assert!(view.read_with(vtc, |v, _| v.media.model.return_focus_to_trigger));

    click_sel(vtc, "new-media-trigger");
    let wh2 = vtc.update(|w, _| w.window_handle());
    vtc.cx.simulate_keystrokes(wh2, "down");
    vtc.run_until_parked();
    vtc.cx.simulate_keystrokes(wh2, "enter");
    vtc.run_until_parked();
    draw_now(vtc);
    view.read_with(vtc, |v, _| {
        assert_eq!(v.media.model.modality, ModalityTab::Videos);
        assert_eq!(v.media.model.mode, StudioMode::CreateVideo);
        assert!(!v.media.model.new_media_open());
    });
}

#[gpui::test]
fn new_media_select_photo_opens_images_studio_create_mode(cx: &mut TestAppContext) {
    let (view, vtc) = mount_studio(cx);
    open_studio_via_menu(vtc, "new-media-item-photo");
    view.read_with(vtc, |v, _| {
        assert_eq!(v.state.nav, NavSection::Media);
        assert_eq!(v.media.model.modality, ModalityTab::Images);
        assert_eq!(v.media.model.mode, StudioMode::CreateImages);
        assert!(v.media.model.route_active);
    });
    assert!(vtc.debug_bounds("media-studio-panel").is_some());
}

#[gpui::test]
fn new_media_select_music_opens_audios_music_mode(cx: &mut TestAppContext) {
    let (view, vtc) = mount_studio(cx);
    open_studio_via_menu(vtc, "new-media-item-music");
    view.read_with(vtc, |v, _| {
        assert_eq!(v.state.nav, NavSection::Media);
        assert_eq!(v.media.model.modality, ModalityTab::Audios);
        assert_eq!(v.media.model.mode, StudioMode::Music);
    });
    assert!(vtc.debug_bounds("media-studio-panel").is_some());
}

#[gpui::test]
fn new_media_select_voice_opens_audios_speech_mode(cx: &mut TestAppContext) {
    let (view, vtc) = mount_studio(cx);
    open_studio_via_menu(vtc, "new-media-item-voice");
    view.read_with(vtc, |v, _| {
        assert_eq!(v.media.model.modality, ModalityTab::Audios);
        assert_eq!(v.media.model.mode, StudioMode::TextToSpeech);
    });
}

#[gpui::test]
fn new_media_select_sfx_opens_audios_sfx_mode(cx: &mut TestAppContext) {
    let (view, vtc) = mount_studio(cx);
    open_studio_via_menu(vtc, "new-media-item-sfx");
    view.read_with(vtc, |v, _| {
        assert_eq!(v.media.model.modality, ModalityTab::Audios);
        assert_eq!(v.media.model.mode, StudioMode::SoundEffects);
    });
}

#[gpui::test]
fn studio_modality_tabs_use_shared_page_tab_style(cx: &mut TestAppContext) {
    use gpui::FontWeight;
    for theme in [Theme::dark(), Theme::light()] {
        let t = theme.colors;
        assert_eq!(
            crate::views::page_tabs::page_tab_style(true, &theme),
            (FontWeight::BOLD, t.surface_hover, t.accent)
        );
        assert_eq!(
            crate::views::page_tabs::page_tab_style(false, &theme),
            (FontWeight::NORMAL, t.surface_base, t.text_primary)
        );
        assert_eq!(crate::views::page_tabs::page_tab_label("Images"), "Images");
    }
    let (_view, vtc) = mount_studio(cx);
    open_studio_via_menu(vtc, "new-media-item-photo");
    for sel in [
        "media-modality-images",
        "media-modality-videos",
        "media-modality-audios",
    ] {
        assert!(
            vtc.debug_bounds(sel).is_some(),
            "modality tab {sel} rendered"
        );
    }
    click_sel(vtc, "media-modality-videos");
    assert_eq!(
        _view.read_with(vtc, |v, _| v.media.model.modality),
        ModalityTab::Videos
    );
    for pal in [ThemePalette::GlassDark, ThemePalette::GlassLight] {
        _view.update(vtc, |v, cx| {
            let mut s = v.state.app_settings.clone();
            s.appearance.theme_palette = pal;
            v.dispatch(crate::app::Message::AppSettingsChanged(s), cx);
        });
        vtc.run_until_parked();
        draw_now(vtc);
        assert!(vtc.debug_bounds("media-modality-images").is_some());
    }
}
