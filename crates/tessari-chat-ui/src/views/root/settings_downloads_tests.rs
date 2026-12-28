//! GPUI window tests for Settings -> Downloads DB history and confirm-delete modal.

use std::sync::Arc;

use gpui::{px, size, TestAppContext};

use super::pack_test_store::PackScriptStore;
use super::pack_test_ui::{bounds_of, click, draw_now, has_sel, mount_settings_view, sample_entry};
use crate::app::{Message, NavSection, SettingsScreen};
use crate::download_history::DownloadHistoryStatus;
use crate::views::RootView;

#[gpui::test]
fn test_settings_rail_navigates_to_downloads_page_and_renders_db_history_rows_in_bounds(
    cx: &mut TestAppContext,
) {
    let e1 = sample_entry(
        "e1",
        "Pack A",
        DownloadHistoryStatus::Completed,
        1_735_689_600_000,
    );
    let e2 = sample_entry(
        "e2",
        "Pack B",
        DownloadHistoryStatus::Failed,
        1_798_488_930_000,
    );
    let store = Arc::new(PackScriptStore::new());
    store.seed_history(vec![e2.clone(), e1.clone()]);

    let (view, vtc) = mount_settings_view(cx, store);
    assert!(
        has_sel(vtc, "settings-nav-Downloads"),
        "Settings left rail has Downloads item"
    );
    click(vtc, "settings-nav-Downloads");
    for _ in 0..8 {
        vtc.run_until_parked();
    }
    draw_now(vtc);

    view.update(vtc, |v, _cx| {
        assert_eq!(
            v.state.settings_screen,
            SettingsScreen::Downloads,
            "rail click opens Downloads screen"
        );
        assert_eq!(
            v.state.download_history.len(),
            2,
            "DB history loaded into view state"
        );
    });
    assert!(
        has_sel(vtc, "settings-downloads-page"),
        "Downloads page container rendered"
    );
    assert!(
        has_sel(vtc, "settings-downloads-history"),
        "History section rendered"
    );
    assert!(
        has_sel(vtc, "history-row-e1") && has_sel(vtc, "history-row-e2"),
        "both history rows rendered"
    );

    let scroll = bounds_of(vtc, "settings-scroll");
    for sel in ["history-row-e1", "history-row-e2"] {
        let r = bounds_of(vtc, sel);
        assert!(
            r.origin.x >= scroll.origin.x - px(1.0),
            "{sel} sits in right content pane"
        );
        assert!(
            r.origin.x + r.size.width <= scroll.origin.x + scroll.size.width + px(1.0),
            "{sel} fits right pane width"
        );
    }
    for id in ["e1", "e2"] {
        let dsel = format!("history-delete-{id}");
        assert!(has_sel(vtc, &dsel), "Delete button rendered for {id}");
        let db = bounds_of(vtc, &dsel);
        let rb = bounds_of(vtc, &format!("history-row-{id}"));
        assert!(
            db.origin.x >= rb.origin.x
                && db.origin.x + db.size.width <= rb.origin.x + rb.size.width + px(1.0),
            "Delete button inside row bounds"
        );
        assert!(
            db.size.height >= px(20.0),
            "Delete target comfortable height"
        );
    }

    // Narrow window resize keeps history rows and Delete buttons inside viewport.
    vtc.simulate_resize(size(px(760.0), px(700.0)));
    vtc.run_until_parked();
    draw_now(vtc);
    let b = bounds_of(vtc, "history-row-e2");
    assert!(
        b.origin.x + b.size.width <= px(760.0) + px(1.0),
        "history row stays inside narrow viewport"
    );
}

#[gpui::test]
fn test_history_delete_requires_confirmation_modal_cancel_keeps_confirm_deletes_from_db(
    cx: &mut TestAppContext,
) {
    let e1 = sample_entry(
        "e1",
        "First",
        DownloadHistoryStatus::Completed,
        1_735_689_600_000,
    );
    let e2 = sample_entry(
        "e2",
        "Second",
        DownloadHistoryStatus::Failed,
        1_735_689_700_000,
    );
    let e3 = sample_entry(
        "e3",
        "Third",
        DownloadHistoryStatus::Cancelled,
        1_735_689_800_000,
    );
    let store = Arc::new(PackScriptStore::new());
    store.seed_history(vec![e3.clone(), e2.clone(), e1.clone()]);

    let (view, vtc) = mount_settings_view(cx, store.clone());
    view.update(vtc, |v, cx| {
        v.dispatch(Message::SetSettingsScreen(SettingsScreen::Downloads), cx);
    });
    for _ in 0..8 {
        vtc.run_until_parked();
    }
    draw_now(vtc);
    assert!(
        has_sel(vtc, "history-row-e2"),
        "target row rendered before delete flow (positive control)"
    );

    // 1) Click row Delete -> confirmation modal opens, NOTHING deleted yet.
    click(vtc, "history-delete-e2");
    assert!(
        has_sel(vtc, "confirm-delete-dialog"),
        "confirmation modal opened on Delete click"
    );
    assert!(
        has_sel(vtc, "confirm-delete") && has_sel(vtc, "cancel-delete"),
        "modal buttons found via debug_selector"
    );
    view.update(vtc, |v, _cx| {
        assert!(
            v.state.confirm_delete.is_some(),
            "confirm_delete subject set while modal open"
        );
    });
    assert_eq!(
        store.db_history().len(),
        3,
        "clicking Delete alone does NOT change DB history"
    );
    assert!(
        has_sel(vtc, "history-row-e2"),
        "entry still visible while confirmation modal open"
    );

    // 2) Cancel keeps record in UI and DB.
    click(vtc, "cancel-delete");
    assert!(
        !has_sel(vtc, "confirm-delete-dialog"),
        "modal closed after Cancel (was proven is_some above)"
    );
    view.update(vtc, |v, _cx| {
        assert!(
            v.state.confirm_delete.is_none(),
            "confirm_delete cleared after Cancel"
        );
    });
    assert_eq!(
        store.db_history().len(),
        3,
        "Cancel leaves DB history untouched"
    );
    assert!(has_sel(vtc, "history-row-e2"), "Cancel keeps row in list");

    // 3) Confirm deletes ONLY target entry from UI and DB, persists across view recreation.
    click(vtc, "history-delete-e2");
    assert!(
        has_sel(vtc, "confirm-delete-dialog"),
        "modal reopens for second delete"
    );
    click(vtc, "confirm-delete");
    for _ in 0..8 {
        vtc.run_until_parked();
    }
    draw_now(vtc);

    assert!(
        !has_sel(vtc, "confirm-delete-dialog"),
        "modal closed after confirm Delete"
    );
    assert!(
        !has_sel(vtc, "history-row-e2"),
        "deleted entry row removed from list"
    );
    assert!(
        has_sel(vtc, "history-row-e1") && has_sel(vtc, "history-row-e3"),
        "other history rows untouched"
    );
    let db_ids: Vec<String> = store.db_history().into_iter().map(|e| e.id).collect();
    assert_eq!(
        db_ids,
        vec!["e3".to_string(), "e1".to_string()],
        "only target record removed from DB"
    );

    // Recreate RootView over same store (simulates reopen): deleted entry stays gone.
    let store2 = Arc::clone(&store);
    let (view2, vtc2) = cx.add_window_view(move |window, cx| RootView::new(store2, window, cx));
    vtc2.run_until_parked();
    view2.update(&mut *vtc2, |v, cx| {
        v.dispatch(Message::Nav(NavSection::Settings), cx);
        v.dispatch(Message::SetSettingsScreen(SettingsScreen::Downloads), cx);
    });
    for _ in 0..8 {
        vtc2.run_until_parked();
    }
    vtc2.update(|window, cx| {
        window.draw(cx).clear(cx);
    });
    assert!(
        vtc2.debug_bounds("history-row-e2").is_none(),
        "deleted entry does not reappear after reopening"
    );
    assert!(
        vtc2.debug_bounds("history-row-e1").is_some(),
        "surviving entry present after reopening"
    );
}
