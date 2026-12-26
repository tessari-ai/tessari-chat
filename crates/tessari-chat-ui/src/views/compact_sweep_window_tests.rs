//! Window tests for `W9-NB-4` (`/compact` Ok(false) non-destructive notice) and `W9-NB-5`
//! (dead/stale `Expand window` action on cloud engine).

use std::sync::Arc;

use gpui::{TestAppContext, VisualTestContext};

use super::RootView;
use crate::app::Message;
use crate::app_settings::ContextFillAction;
use crate::views::strategy_window_store::StrategyWindowStore;
use crate::views::test_store::sample_chat;

fn draw_now(vtc: &mut VisualTestContext) {
    vtc.update(|window, cx| {
        window.draw(cx).clear(cx);
    });
}

#[gpui::test]
fn compact_not_applicable_keeps_attachments_and_shows_notice_not_error(cx: &mut TestAppContext) {
    cx.update(gpui_component::init);
    let chat = sample_chat(2);
    let chat_id = chat.id();
    let mut ws = StrategyWindowStore::new(chat.clone(), false, None, None);
    ws.compact_reply = std::sync::Mutex::new(Some(Ok(false)));
    let store = Arc::new(ws);
    let store_in_view = store.clone();
    let (view, vtc) =
        cx.add_window_view(move |window, cx| RootView::new(store_in_view, window, cx));
    vtc.run_until_parked();
    view.update(vtc, |v, cx| {
        v.state.chats = vec![chat];
        v.state.current = Some(chat_id);
        v.state.pending_attachments = vec!["/tmp/keep-this-attachment.png".to_string()];
        v.state.last_error = None;
        v.run_compact_for_chat(chat_id, cx);
    });
    vtc.run_until_parked();

    assert_eq!(
        view.read_with(vtc, |v, _| v.state.pending_attachments.clone()),
        vec!["/tmp/keep-this-attachment.png".to_string()],
        "non-applicable /compact (Ok(false)) must NOT clear pending user attachments"
    );
    assert_eq!(
        view.read_with(vtc, |v, _| v.state.last_error.clone()),
        None,
        "non-applicable /compact must not raise global error banner last_error"
    );
    assert_eq!(
        view.read_with(vtc, |v, _| v.state.skill_status_notice.clone()),
        Some("nothing to compact in this chat yet".to_string()),
        "non-applicable /compact must surface non-destructive SkillStatusNotice"
    );
    assert!(
        view.read_with(vtc, |v, _| !v.compact_in_flight),
        "compact_in_flight slot released after Ok(false)"
    );
}

#[gpui::test]
fn cloud_engine_label_clears_stale_local_loaded_model_path(cx: &mut TestAppContext) {
    cx.update(gpui_component::init);
    let chat = sample_chat(2);
    let store = Arc::new(StrategyWindowStore::new(chat, false, None, None));
    let store_in_view = store.clone();
    let (view, vtc) =
        cx.add_window_view(move |window, cx| RootView::new(store_in_view, window, cx));
    vtc.run_until_parked();

    view.update(vtc, |v, cx| {
        v.dispatch(
            Message::ModelLoadStarted("/tmp/models/old-local.gguf".to_string()),
            cx,
        );
    });
    assert_eq!(
        view.read_with(vtc, |v, _| v.state.loaded_model_path.clone()),
        Some("/tmp/models/old-local.gguf".to_string()),
        "control arm: local ModelLoadStarted sets loaded_model_path"
    );

    view.update(vtc, |v, cx| {
        v.dispatch(
            Message::EngineLabel("Cloud / provider / model-x".to_string()),
            cx,
        );
    });
    assert_eq!(
        view.read_with(vtc, |v, _| v.state.loaded_model_path.clone()),
        None,
        "cloud/remote engine label connect must clear stale local loaded_model_path"
    );
}

#[gpui::test]
fn expand_window_notice_without_loaded_model_hides_dead_button(cx: &mut TestAppContext) {
    cx.update(gpui_component::init);
    let chat = sample_chat(2);
    let chat_id = chat.id();
    let store = Arc::new(StrategyWindowStore::new(chat, false, None, None));
    let store_in_view = store.clone();
    let (view, vtc) =
        cx.add_window_view(move |window, cx| RootView::new(store_in_view, window, cx));
    vtc.run_until_parked();
    view.update(vtc, |v, cx| {
        v.dispatch(Message::Nav(crate::app::NavSection::Chats), cx);
        v.state.chats = v.state.chats.clone();
        v.state.current = Some(chat_id);
        v.state.loaded_model_path = None;
        v.state.context_notice = Some((85, ContextFillAction::ExpandWindow));
        cx.notify();
    });
    vtc.run_until_parked();
    draw_now(vtc);

    assert!(
        vtc.debug_bounds("context-expand").is_none(),
        "Expand window button must NOT render when no local model path is loaded"
    );
    assert!(
        vtc.debug_bounds("context-notice-text").is_some(),
        "context notice text bar must still render on cloud ExpandWindow notice"
    );

    // Control arm: with a local model path present the button DOES render.
    view.update(vtc, |v, cx| {
        v.state.loaded_model_path = Some("/tmp/models/local.gguf".to_string());
        cx.notify();
    });
    vtc.run_until_parked();
    draw_now(vtc);
    assert!(
        vtc.debug_bounds("context-expand").is_some(),
        "control arm: Expand window button renders when a local model path is present"
    );
}
