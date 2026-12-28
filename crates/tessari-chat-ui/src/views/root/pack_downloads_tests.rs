//! GPUI window tests for pack downloads in the shared downloads manager modal.

use std::sync::atomic::Ordering;
use std::sync::Arc;

use gpui::TestAppContext;

use super::pack_test_store::PackScriptStore;
use super::pack_test_ui::{click, draw_now, has_sel, mount_pack_view, ok_pack_script};
use crate::app::{Message, NavSection};
use crate::model_packs::pending::pack_download_key;
use crate::model_packs::qwen4_fast_packs;
use crate::model_tabs::ModelTab;
use crate::views::root::DownloadEvent;

#[gpui::test]
fn test_pack_download_goes_through_manager_modal_and_never_renders_inline_note(
    cx: &mut TestAppContext,
) {
    let qpack = qwen4_fast_packs().into_iter().next().expect("q4 pack");
    let store = Arc::new(PackScriptStore::new());
    store.push_script(ok_pack_script(&qpack), false);
    let (view, vtc) = mount_pack_view(cx, store.clone(), NavSection::ModelSearch);

    view.update(vtc, |v, cx| {
        v.dispatch(Message::SelectCatalogTab(ModelTab::Qwen4Fast), cx);
    });
    for _ in 0..3 {
        vtc.run_until_parked();
    }
    draw_now(vtc);
    click(vtc, &format!("pack-download-{}", qpack.pack_id));
    for _ in 0..8 {
        vtc.run_until_parked();
    }
    draw_now(vtc);

    let key = pack_download_key(&qpack);
    view.update(vtc, |v, _cx| {
        assert!(
            v.state.show_downloads,
            "clicking Download pack opens Downloads modal"
        );
        let row = v
            .state
            .downloads
            .iter()
            .find(|d| d.key == key)
            .expect("pack row in state.downloads manager");
        assert_eq!(row.engine, "qwen4_fast");
        assert_eq!(
            row.total,
            Some(qpack.total_bytes()),
            "manager row total is whole pack bytes"
        );
        assert!(
            row.done,
            "pack row marked done after manager stream Finished"
        );
        assert_eq!(
            row.downloaded,
            qpack.total_bytes(),
            "aggregate pack progress reached full total"
        );
        assert!(
            !v.download_tasks.contains_key(&key),
            "finished pack task removed from download_tasks"
        );
    });
    assert!(
        has_sel(vtc, "downloads-modal-panel"),
        "Downloads modal rendered"
    );
    assert!(
        !has_sel(vtc, "pack-download-note"),
        "inline download note never rendered on qwen4_fast tab"
    );

    // Persisted pending ids cleared after completion; earlier snapshot recorded the active pack.
    if let Ok(saved) = store.saved_packs.lock() {
        assert_eq!(
            saved.last().cloned(),
            Some(Vec::new()),
            "completion persists empty active pack list"
        );
        assert!(
            saved.iter().any(|s| s.contains(&qpack.pack_id)),
            "active pack id was persisted while running: {saved:?}"
        );
    }
    assert_eq!(
        store.pack_calls.load(Ordering::SeqCst),
        1,
        "one multi-file pack stream requested from store seam"
    );

    // Switch to Basalt tab: inline download message must not appear there either.
    click(vtc, "close-downloads");
    view.update(vtc, |v, cx| {
        v.dispatch(Message::SelectCatalogTab(ModelTab::Basalt), cx);
    });
    for _ in 0..3 {
        vtc.run_until_parked();
    }
    draw_now(vtc);
    assert!(
        !has_sel(vtc, "pack-download-note"),
        "q4fast download status never leaks onto Basalt tab"
    );
    assert!(!has_sel(vtc, "downloads-modal-panel"), "modal closed via X");
}

#[gpui::test]
fn test_failed_pack_shows_interrupted_resume_in_modal_and_resume_completes(
    cx: &mut TestAppContext,
) {
    let qpack = qwen4_fast_packs().into_iter().next().expect("q4 pack");
    let store = Arc::new(PackScriptStore::new());
    store.push_script(
        vec![Err("simulated network failure 503".to_string())],
        false,
    );
    store.push_script(ok_pack_script(&qpack), false);
    let (view, vtc) = mount_pack_view(cx, store.clone(), NavSection::ModelSearch);

    view.update(vtc, |v, cx| {
        v.dispatch(Message::SelectCatalogTab(ModelTab::Qwen4Fast), cx);
    });
    for _ in 0..3 {
        vtc.run_until_parked();
    }
    draw_now(vtc);
    click(vtc, &format!("pack-download-{}", qpack.pack_id));
    for _ in 0..10 {
        vtc.run_until_parked();
    }
    draw_now(vtc);

    let key = pack_download_key(&qpack);
    assert!(
        has_sel(vtc, &format!("resume-{key}")),
        "interrupted pack row shows Resume button in modal"
    );
    view.update(vtc, |v, _cx| {
        let row = v
            .state
            .downloads
            .iter()
            .find(|d| d.key == key)
            .expect("interrupted row kept in modal");
        assert!(!row.done, "failed pack is not marked done");
        assert!(
            !v.download_tasks.contains_key(&key),
            "failed pack task no longer running"
        );
    });

    click(vtc, &format!("resume-{key}"));
    for _ in 0..10 {
        vtc.run_until_parked();
    }
    draw_now(vtc);
    assert_eq!(
        store.pack_calls.load(Ordering::SeqCst),
        2,
        "Resume started a second pack stream"
    );
    assert!(
        !has_sel(vtc, &format!("resume-{key}")),
        "Resume button gone once download completed"
    );
    view.update(vtc, |v, _cx| {
        assert!(
            v.state.downloads.iter().any(|d| d.key == key && d.done),
            "resumed pack finished done=true"
        );
    });
}

#[gpui::test]
fn test_cancel_pack_in_modal_drops_stream_and_clears_persisted_resume_state(
    cx: &mut TestAppContext,
) {
    let qpack = qwen4_fast_packs().into_iter().next().expect("q4 pack");
    let store = Arc::new(PackScriptStore::new());
    store.push_script(
        vec![
            Ok(DownloadEvent::Total {
                total: qpack.total_bytes(),
            }),
            Ok(DownloadEvent::Progress {
                downloaded: 1_000_000,
            }),
        ],
        true, // hangs forever until stream dropped (cancelled)
    );
    let (view, vtc) = mount_pack_view(cx, store.clone(), NavSection::ModelSearch);

    view.update(vtc, |v, cx| {
        v.dispatch(Message::SelectCatalogTab(ModelTab::Qwen4Fast), cx);
    });
    for _ in 0..3 {
        vtc.run_until_parked();
    }
    draw_now(vtc);
    click(vtc, &format!("pack-download-{}", qpack.pack_id));
    for _ in 0..6 {
        vtc.run_until_parked();
    }
    draw_now(vtc);

    let key = pack_download_key(&qpack);
    assert!(
        has_sel(vtc, &format!("cancel-{key}")),
        "active pack Cancel button in modal"
    );
    if let Ok(saved) = store.pending_ids.lock() {
        assert_eq!(
            saved.as_slice(),
            std::slice::from_ref(&qpack.pack_id),
            "active pack persisted while downloading"
        );
    }

    click(vtc, &format!("cancel-{key}"));
    for _ in 0..8 {
        vtc.run_until_parked();
    }
    draw_now(vtc);

    view.update(vtc, |v, _cx| {
        assert!(
            !v.state.downloads.iter().any(|d| d.key == key),
            "cancelled row removed from modal list"
        );
        assert!(
            !v.download_tasks.contains_key(&key),
            "cancelled task removed from map"
        );
    });
    assert_eq!(
        store.stream_drops.load(Ordering::SeqCst),
        1,
        "underlying pack stream dropped on Cancel (cancels HTTP)"
    );
    assert!(
        store
            .pending_ids
            .lock()
            .map(|g| g.is_empty())
            .unwrap_or(false),
        "cancelled pack removed from persisted restart list so reopening does NOT auto-resume it"
    );
    assert_eq!(
        store.pack_calls.load(Ordering::SeqCst),
        1,
        "cancel did not spawn replacement download"
    );
}
