use std::sync::atomic::Ordering;

use gpui::TestAppContext;

use crate::views::root::{ChatStore, RootView};
use crate::views::strategy_window_store::StrategyWindowStore;
use crate::views::test_store::sample_chat;

use super::startup_restore_notice;

#[test]
fn startup_restore_notice_pure_matrix() {
    assert_eq!(startup_restore_notice(&Ok(None)), None);
    assert_eq!(
        startup_restore_notice(&Ok(Some(("L".into(), Some(1))))),
        None
    );
    let n = startup_restore_notice(&Err("provider offline".to_string())).expect("error notice");
    assert!(
        n.contains("Could not restore previous cloud connection") && n.contains("provider offline")
    );
}

fn run_until_start_done(vtc: &mut gpui::VisualTestContext) {
    for _ in 0..12 {
        vtc.run_until_parked();
        vtc.update(|window, cx| {
            window.draw(cx).clear(cx);
        });
    }
}

#[gpui::test]
fn root_startup_reconnects_cloud_and_applies_engine_label_and_context_window(
    cx: &mut TestAppContext,
) {
    cx.update(gpui_component::init);
    let ws = StrategyWindowStore::new(sample_chat(1), false, None, None);
    *ws.startup_restore_reply.lock().expect("lock") = Some(Ok(Some((
        "Restored Provider / saved-model-7".to_string(),
        Some(262_144),
    ))));
    *ws.startup_restored_label.lock().expect("lock") =
        Some("Restored Provider / saved-model-7".to_string());
    *ws.startup_restored_window.lock().expect("lock") = Some(Some(262_144));
    let calls = ws.startup_restore_calls.clone();
    let dyn_store: std::sync::Arc<dyn ChatStore> = std::sync::Arc::new(ws);
    let (view, vtc) = cx.add_window_view(move |window, cx| RootView::new(dyn_store, window, cx));
    run_until_start_done(vtc);

    assert_eq!(
        calls.load(Ordering::SeqCst),
        1,
        "startup task invokes restore_startup_engine exactly once"
    );
    view.read_with(vtc, |v, _| {
        assert_eq!(
            v.state.engine_label.as_deref(),
            Some("Restored Provider / saved-model-7")
        );
        assert_eq!(v.state.context_window, Some(262_144));
        assert_eq!(
            v.state.skill_status_notice, None,
            "no error notice on successful reconnect"
        );
    });
}

#[gpui::test]
fn root_startup_without_cloud_selection_keeps_default_engine_and_no_notice(
    cx: &mut TestAppContext,
) {
    cx.update(gpui_component::init);
    let ws = StrategyWindowStore::new(sample_chat(1), false, None, None);
    let calls = ws.startup_restore_calls.clone();
    let dyn_store: std::sync::Arc<dyn ChatStore> = std::sync::Arc::new(ws);
    let (view, vtc) = cx.add_window_view(move |window, cx| RootView::new(dyn_store, window, cx));
    run_until_start_done(vtc);

    assert_eq!(calls.load(Ordering::SeqCst), 1);
    view.read_with(vtc, |v, _| {
        assert_eq!(
            v.state.engine_label.as_deref(),
            Some("Fake engine"),
            "local/default label untouched"
        );
        assert_eq!(v.state.context_window, None);
        assert_eq!(v.state.skill_status_notice, None);
    });
}

#[gpui::test]
fn root_startup_failed_restore_shows_non_destructive_notice_without_fallback_load(
    cx: &mut TestAppContext,
) {
    cx.update(gpui_component::init);
    let ws = StrategyWindowStore::new(sample_chat(1), false, None, None);
    *ws.startup_restore_reply.lock().expect("lock") = Some(Err("provider offline".to_string()));
    let calls = ws.startup_restore_calls.clone();
    let dyn_store: std::sync::Arc<dyn ChatStore> = std::sync::Arc::new(ws);
    let (view, vtc) = cx.add_window_view(move |window, cx| RootView::new(dyn_store, window, cx));
    run_until_start_done(vtc);

    assert_eq!(calls.load(Ordering::SeqCst), 1);
    view.read_with(vtc, |v, _| {
        assert_eq!(
            v.state.engine_label.as_deref(),
            Some("Fake engine"),
            "failed cloud restore never auto-loads another engine"
        );
        let notice = v.state.skill_status_notice.clone().unwrap_or_default();
        assert!(
            notice.contains("provider offline"),
            "non-destructive notice names cause: {notice:?}"
        );
    });
}
