//! GPUI window tests for prompt-builder drawer and advanced memory controls.

use std::sync::Arc;

use gpui::{TestAppContext, VisualTestContext};

use crate::views::test_store::FakeStore;
use crate::views::RootView;

use super::effects::MediaEffect;
use super::messages::MediaMsg;
use super::testsupport as ts;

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

fn open_photo_studio(vtc: &mut VisualTestContext) {
    click_sel(vtc, "new-media-trigger");
    click_sel(vtc, "new-media-item-photo");
}

struct FakePort {
    fx: Arc<std::sync::Mutex<Vec<MediaEffect>>>,
}

impl super::ports::MediaRuntimePort for FakePort {
    fn execute(&self, effect: MediaEffect, _sink: super::ports::MediaEventSink) {
        if let Ok(mut g) = self.fx.lock() {
            g.push(effect);
        }
    }
}

#[gpui::test]
fn builder_drawer_llm_compose_preview_apply_only_on_click(cx: &mut TestAppContext) {
    let recorded: Arc<std::sync::Mutex<Vec<MediaEffect>>> =
        Arc::new(std::sync::Mutex::new(Vec::new()));
    cx.update(gpui_component::init);
    let store = Arc::new(FakeStore::default());
    let (view, vtc) = cx.add_window_view(move |w, cx| RootView::new(store, w, cx));
    vtc.run_until_parked();
    vtc.simulate_resize(gpui::size(gpui::px(1600.0), gpui::px(2400.0)));
    vtc.run_until_parked();
    draw_now(vtc);

    view.update(vtc, |v, cx| {
        v.attach_media_runtime(
            Arc::new(FakePort {
                fx: Arc::clone(&recorded),
            }),
            cx,
        );
    });
    open_photo_studio(vtc);
    click_sel(vtc, "media-builder-toggle");
    assert!(view.read_with(vtc, |v, _| v.media.model.builder_open));
    click_sel(vtc, "media-compose-btn");
    assert!(view.read_with(vtc, |v, _| v.media.model.composing));
    let prompt_ent = view.read_with(vtc, |v, _| v.media.inputs.prompt.clone());
    vtc.update(|w, cx| {
        prompt_ent.update(cx, |s, cx| s.focus(w, cx));
    });
    vtc.simulate_input("user draft before");
    vtc.run_until_parked();
    let compose_op = view.read_with(vtc, |v, _| v.media.model.compose_op_id);
    view.update(vtc, |v, cx| {
        v.apply_media_async(
            MediaMsg::ComposeFinished {
                operation_id: compose_op,
                result: Ok(ts::valid_package_text()),
            },
            cx,
        );
    });
    vtc.run_until_parked();
    draw_now(vtc);
    assert!(vtc.debug_bounds("media-builder-preview").is_some());
    assert_eq!(
        view.read_with(vtc, |v, _| v.media.model.draft().prompt.clone()),
        "user draft before",
        "preview must NOT overwrite draft before Apply click"
    );
    click_sel(vtc, "media-preview-apply");
    assert_eq!(
        view.read_with(vtc, |v, _| v.media.model.draft().prompt.clone()),
        ts::main_block_text()
    );
}

#[gpui::test]
fn builder_manual_templates_scenes_and_anchor_controls_work(cx: &mut TestAppContext) {
    cx.update(gpui_component::init);
    let store = Arc::new(FakeStore::default());
    let (view, vtc) = cx.add_window_view(move |w, cx| RootView::new(store, w, cx));
    vtc.run_until_parked();
    vtc.simulate_resize(gpui::size(gpui::px(1600.0), gpui::px(2400.0)));
    vtc.run_until_parked();
    draw_now(vtc);

    open_photo_studio(vtc);
    click_sel(vtc, "media-builder-toggle");
    click_sel(vtc, "media-builder-tab-manual");
    click_sel(vtc, "media-count-4");
    click_sel(vtc, "media-auto-shots");
    assert_eq!(
        view.read_with(vtc, |v, _| v.media.model.draft().scenes.len()),
        4
    );
    assert!(vtc.debug_bounds("media-scene-box-0").is_some());
    assert!(vtc.debug_bounds("media-scene-box-3").is_some());
    click_sel(vtc, "media-anchor-portrait");
    assert_eq!(
        view.read_with(vtc, |v, _| v.media.model.draft().anchor),
        tessari_chat_engine::prompt::anchor::AnchorMode::PortraitHeadShoulders
    );
}

#[gpui::test]
fn advanced_panel_toggles_emit_persist_and_host_effects(cx: &mut TestAppContext) {
    cx.update(gpui_component::init);
    let store = Arc::new(FakeStore::default());
    let (view, vtc) = cx.add_window_view(move |w, cx| RootView::new(store, w, cx));
    vtc.run_until_parked();
    vtc.simulate_resize(gpui::size(gpui::px(1600.0), gpui::px(2400.0)));
    vtc.run_until_parked();
    draw_now(vtc);

    open_photo_studio(vtc);
    click_sel(vtc, "media-keep-loaded-switch");
    assert!(view.read_with(vtc, |v, _| v.media.model.draft().keep_loaded));
    click_sel(vtc, "media-free-always");
    assert_eq!(
        view.read_with(vtc, |v, _| v.media.model.draft().free_memory),
        super::model::MemoryFreeChoice::Always
    );
    let has_keep = view.read_with(vtc, |v, _| {
        v.media
            .last_effects
            .iter()
            .any(|e| matches!(e, MediaEffect::SetHostKeepLoaded(true)))
    });
    let has_persist = view.read_with(vtc, |v, _| {
        v.media
            .last_effects
            .iter()
            .any(|e| matches!(e, MediaEffect::PersistSettings))
    });
    assert!(
        has_keep && has_persist,
        "memory controls emit host & persist effects"
    );
}
