//! GPUI window tests for mode/model pickers, route roundtrip, builder drawer and advanced controls.

use std::sync::Arc;

use gpui::{TestAppContext, VisualTestContext};

use crate::views::test_store::FakeStore;
use crate::views::RootView;

use super::model::{FitBadgeKind, StudioMode};
use super::testsupport as ts;
use tessari_chat_engine::contract::{Modality, TaskKind};
use tessari_chat_engine::fit::FitLevel;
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
fn mode_dropdown_lists_expected_modes_with_selection_label(cx: &mut TestAppContext) {
    let (view, vtc) = mount_studio(cx);
    open_studio_via_menu(vtc, "new-media-item-photo");
    click_sel(vtc, "media-mode-trigger");
    for sel in [
        "media-mode-opt-create-images",
        "media-mode-opt-photoshoot",
        "media-mode-opt-edit-image",
    ] {
        assert!(
            vtc.debug_bounds(sel).is_some(),
            "mode option {sel} rendered"
        );
    }
    click_sel(vtc, "media-mode-opt-photoshoot");
    assert_eq!(
        view.read_with(vtc, |v, _| v.media.model.mode),
        StudioMode::Photoshoot
    );
    assert!(vtc.debug_bounds("media-mode-trigger").is_some());
}

#[gpui::test]
fn fit_badge_shows_text_label(cx: &mut TestAppContext) {
    let (view, vtc) = mount_studio(cx);
    open_studio_via_menu(vtc, "new-media-item-photo");
    let rows = vec![
        ts::make_row(
            "fam-good",
            Modality::Image,
            vec![TaskKind::TextToImage],
            false,
            FitLevel::Good,
            Vec::new(),
        ),
        ts::make_row(
            "fam-maybe",
            Modality::Image,
            vec![TaskKind::TextToImage],
            false,
            FitLevel::Maybe,
            Vec::new(),
        ),
        ts::make_row(
            "fam-no",
            Modality::Image,
            vec![TaskKind::TextToImage],
            false,
            FitLevel::No,
            Vec::new(),
        ),
    ];
    view.update(vtc, |v, cx| v.set_media_catalog(rows, cx));
    vtc.run_until_parked();
    draw_now(vtc);
    for sel in [
        "fit-badge-fam-good",
        "fit-badge-fam-maybe",
        "fit-badge-fam-no",
    ] {
        assert!(vtc.debug_bounds(sel).is_some(), "fit badge {sel} visible");
    }
    let found = view.read_with(vtc, |v, _| {
        v.media
            .model
            .catalog
            .iter()
            .map(|r| r.fit_badge().label())
            .collect::<Vec<_>>()
    });
    assert_eq!(found, vec!["Good fit", "Might fit", "Won't fit"]);
    assert_eq!(FitBadgeKind::from_level(FitLevel::No).label(), "Won't fit");
}

#[gpui::test]
fn local_only_quant_has_no_download_button_in_window(cx: &mut TestAppContext) {
    let (view, vtc) = mount_studio(cx);
    open_studio_via_menu(vtc, "new-media-item-photo");
    let local_row = ts::make_row(
        "local-only-fam",
        Modality::Image,
        vec![TaskKind::TextToImage],
        false,
        FitLevel::Good,
        Vec::new(),
    );
    view.update(vtc, |v, cx| v.set_media_catalog(vec![local_row], cx));
    vtc.run_until_parked();
    draw_now(vtc);
    assert!(
        vtc.debug_bounds("model-download-local-only-fam").is_none(),
        "LocalOnly never renders Download"
    );
    assert!(
        vtc.debug_bounds("model-select-local-only-fam").is_some(),
        "local row has Select action"
    );

    let remote_row = ts::make_row(
        "remote-fam",
        Modality::Image,
        vec![TaskKind::TextToImage],
        true,
        FitLevel::Good,
        Vec::new(),
    );
    view.update(vtc, |v, cx| v.set_media_catalog(vec![remote_row], cx));
    vtc.run_until_parked();
    draw_now(vtc);
    assert!(
        vtc.debug_bounds("model-download-remote-fam").is_some(),
        "Remote uninstalled row shows Download"
    );
}

#[gpui::test]
fn route_roundtrip_preserves_media_drafts_in_window(cx: &mut TestAppContext) {
    let (view, vtc) = mount_studio(cx);
    open_studio_via_menu(vtc, "new-media-item-photo");
    let ent = view.read_with(vtc, |v, _| v.media.inputs.prompt.clone());
    vtc.update(|w, cx| {
        ent.update(cx, |s, cx| s.focus(w, cx));
    });
    vtc.simulate_input("lighthouse");
    vtc.run_until_parked();
    assert_eq!(
        view.read_with(vtc, |v, _| v.media.model.draft().prompt.clone()),
        "lighthouse"
    );

    click_sel(vtc, "new-chat");
    assert_eq!(
        view.read_with(vtc, |v, _| v.state.nav),
        crate::app::NavSection::Chats,
        "New chat navigates to Chats"
    );
    assert!(vtc.debug_bounds("media-studio-panel").is_none());

    open_studio_via_menu(vtc, "new-media-item-photo");
    assert_eq!(
        view.read_with(vtc, |v, _| v.state.nav),
        crate::app::NavSection::Media
    );
    assert_eq!(
        view.read_with(vtc, |v, _| v.media.model.draft().prompt.clone()),
        "lighthouse"
    );
}
