//! GPUI window tests for startup auto-resume and per-tab Library empty hints.

use std::sync::atomic::Ordering;
use std::sync::Arc;

use gpui::{px, TestAppContext};

use super::pack_test_store::PackScriptStore;
use super::pack_test_ui::{draw_now, has_sel, mount_pack_view, ok_pack_script};
use crate::app::{Message, NavSection};
use crate::model_packs::pending::pack_download_key;
use crate::model_packs::qwen4_fast_packs;
use crate::model_tabs::ModelTab;
use crate::views::ModelListItem;

#[gpui::test]
fn test_startup_auto_resumes_persisted_packs_without_user_click_or_modal(cx: &mut TestAppContext) {
    let qpack = qwen4_fast_packs().into_iter().next().expect("q4 pack");
    let store = Arc::new(PackScriptStore::new());
    if let Ok(mut p) = store.pending_ids.lock() {
        p.push(qpack.pack_id.clone());
    }
    store.push_script(ok_pack_script(&qpack), false);

    // Mount calls RootView::new with no subsequent click: resume must self-trigger.
    let (view, vtc) = mount_pack_view(cx, store.clone(), NavSection::Chats);
    for _ in 0..10 {
        vtc.run_until_parked();
    }
    draw_now(vtc);

    assert_eq!(
        store.pack_calls.load(Ordering::SeqCst),
        1,
        "persisted pack auto-resumed on startup without user click"
    );
    let key = pack_download_key(&qpack);
    view.update(vtc, |v, _cx| {
        let row = v
            .state
            .downloads
            .iter()
            .find(|d| d.key == key)
            .expect("auto-resumed pack visible in downloads manager");
        assert_eq!(row.engine, "qwen4_fast");
        assert!(row.done, "auto-resumed pack reached completion");
        assert!(
            !v.state.show_downloads,
            "startup auto-resume does not pop modal unprompted"
        );
    });
    assert!(
        store
            .pending_ids
            .lock()
            .map(|g| g.is_empty())
            .unwrap_or(false),
        "completed auto-resumed pack removed from persisted list"
    );
}

#[gpui::test]
fn test_library_tabs_render_own_empty_hint_element_without_strata_leak_layout(
    cx: &mut TestAppContext,
) {
    let store = Arc::new(PackScriptStore::new());
    let (view, vtc) = mount_pack_view(cx, store, NavSection::Library);
    for tab in [
        ModelTab::Strata,
        ModelTab::Qwen4Fast,
        ModelTab::Basalt,
        ModelTab::TessariAi,
    ] {
        view.update(vtc, |v, cx| {
            v.dispatch(Message::SelectLibraryTab(tab), cx);
        });
        vtc.run_until_parked();
        draw_now(vtc);
        let b = vtc
            .debug_bounds("library-empty-hint")
            .unwrap_or_else(|| panic!("library-empty-hint rendered for {tab:?}"));
        assert!(b.size.width > px(0.0) && b.size.height > px(0.0));
        assert!(
            b.origin.x + b.size.width <= px(1700.0),
            "hint stays inside viewport for {tab:?}"
        );
    }
}

#[gpui::test]
fn test_q4fast_pack_not_listed_on_library_tessari_ai_tab_but_kept_on_own_and_all_tabs(
    cx: &mut TestAppContext,
) {
    let store = Arc::new(PackScriptStore::new());
    let (view, vtc) = mount_pack_view(cx, store, NavSection::Library);
    for _ in 0..6 {
        vtc.run_until_parked();
    }
    draw_now(vtc);

    let pack_path = "/Users/test/.tessari.ai/tessari-chat/models/qwen4-fast/Qwen4-35B-A3B-iq3_xxs";
    view.update(vtc, |v, cx| {
        v.state.models = vec![ModelListItem {
            name: "Qwen4-35B-A3B-iq3_xxs".to_string(),
            path: pack_path.to_string(),
            size_bytes: 27_006_385_534,
            source: "tessari",
            publisher: None,
            engine: "qwen4_fast",
            companions: Vec::new(),
        }];
        v.dispatch(Message::SelectLibraryTab(ModelTab::TessariAi), cx);
    });
    vtc.run_until_parked();
    draw_now(vtc);

    view.update(vtc, |v, _cx| {
        assert_eq!(
            v.state.models.len(),
            1,
            "positive control: pack is in state.models"
        );
    });
    assert!(
        has_sel(vtc, "library-empty-hint"),
        "Library Tessari.AI tab must render its empty hint when only qwen4_fast pack is present"
    );

    for tab in [ModelTab::Qwen4Fast, ModelTab::All] {
        view.update(vtc, |v, cx| {
            v.dispatch(Message::SelectLibraryTab(tab), cx);
        });
        vtc.run_until_parked();
        draw_now(vtc);
        assert!(
            !has_sel(vtc, "library-empty-hint"),
            "pack remains listed on {tab:?} tab"
        );
    }
}
