//! GPUI window tests for recording download manager outcomes into DB history.

use std::sync::atomic::Ordering;
use std::sync::Arc;

use gpui::TestAppContext;

use super::pack_test_store::PackScriptStore;
use super::pack_test_ui::{click, draw_now, has_sel, mount_settings_view};
use crate::app::{Message, NavSection, SettingsScreen};
use crate::download_history::DownloadHistoryStatus;
use crate::model_packs::qwen4_fast_packs;
use crate::model_tabs::ModelTab;
use crate::views::root::DownloadEvent;

#[gpui::test]
fn test_manager_download_outcomes_record_completed_and_cancelled_history_in_db(
    cx: &mut TestAppContext,
) {
    let qpack = qwen4_fast_packs().into_iter().next().expect("q4 pack");
    let store = Arc::new(PackScriptStore::new());
    let total = qpack.total_bytes();
    store.push_script(vec![Ok(DownloadEvent::Finished)], false);
    store.push_script(
        vec![Ok(DownloadEvent::Progress {
            downloaded: 5_000_000,
        })],
        true,
    );

    let (view, vtc) = mount_settings_view(cx, store.clone());
    view.update(vtc, |v, cx| {
        v.dispatch(Message::Nav(NavSection::ModelSearch), cx);
        v.dispatch(Message::SelectCatalogTab(ModelTab::Qwen4Fast), cx);
    });
    for _ in 0..4 {
        vtc.run_until_parked();
    }
    draw_now(vtc);

    // First pack finishes -> Completed history entry persisted to store DB.
    click(vtc, &format!("pack-download-{}", qpack.pack_id));
    for _ in 0..10 {
        vtc.run_until_parked();
    }
    let hist1 = store.db_history();
    assert_eq!(
        hist1.len(),
        1,
        "completed pack download wrote one history record to DB: {hist1:?}"
    );
    assert_eq!(hist1[0].status, DownloadHistoryStatus::Completed);
    assert!(
        hist1[0].downloaded_bytes >= total.saturating_sub(1),
        "completed history records full pack bytes"
    );
    assert!(
        !hist1[0].id.is_empty() && hist1[0].finished_at_ms > 0 && !hist1[0].dest_path.is_empty()
    );

    // Second download cancelled via modal -> Cancelled entry prepended (newest first).
    click(vtc, "close-downloads");
    draw_now(vtc);
    click(vtc, &format!("pack-download-{}", qpack.pack_id));
    for _ in 0..6 {
        vtc.run_until_parked();
    }
    let key = crate::model_packs::pending::pack_download_key(&qpack);
    click(vtc, &format!("cancel-{key}"));
    for _ in 0..8 {
        vtc.run_until_parked();
    }
    let hist2 = store.db_history();
    assert_eq!(
        hist2.len(),
        2,
        "cancelled pack also recorded in DB history: {hist2:?}"
    );
    assert_eq!(
        hist2[0].status,
        DownloadHistoryStatus::Cancelled,
        "newest cancelled entry first"
    );
    assert_eq!(
        hist2[1].status,
        DownloadHistoryStatus::Completed,
        "earlier completed entry preserved"
    );
    assert_ne!(
        hist1[0].id, hist2[0].id,
        "distinct history records get distinct ids"
    );

    // Navigating to Settings -> Downloads shows both recorded entries from DB load.
    view.update(vtc, |v, cx| {
        v.dispatch(Message::Nav(NavSection::Settings), cx);
        v.dispatch(Message::SetSettingsScreen(SettingsScreen::Downloads), cx);
    });
    for _ in 0..8 {
        vtc.run_until_parked();
    }
    draw_now(vtc);
    let id0 = hist2[0].id.clone();
    let id1 = hist2[1].id.clone();
    assert!(
        has_sel(vtc, &format!("history-row-{id0}")) && has_sel(vtc, &format!("history-row-{id1}")),
        "recorded entries displayed on Settings Downloads page"
    );
    assert_eq!(store.pack_calls.load(Ordering::SeqCst), 2);
}
