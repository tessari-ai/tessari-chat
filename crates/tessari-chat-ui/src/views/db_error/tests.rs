use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use gpui::{point, size, Modifiers, TestAppContext};

use super::{settings_save_error_message, DatabaseUnavailableView};

#[test]
fn settings_save_error_message_names_failure_only_on_error() {
    assert_eq!(settings_save_error_message(Ok(())), None);
    let msg =
        settings_save_error_message(Err("disk full".to_string())).expect("error surfaces notice");
    assert!(
        msg.contains("disk full") && msg.contains("not saved"),
        "message tells user settings not saved: {msg}"
    );
}

fn click_selector(vtc: &mut gpui::VisualTestContext, selector: &str) {
    let b = vtc
        .debug_bounds(Box::leak(selector.to_string().into_boxed_str()))
        .unwrap_or_else(|| panic!("missing debug bounds for {selector}"));
    let pos = point(
        b.origin.x + b.size.width / 2.0,
        b.origin.y + b.size.height / 2.0,
    );
    vtc.simulate_click(pos, Modifiers::default());
    vtc.run_until_parked();
    vtc.update(|window, cx| {
        window.draw(cx).clear(cx);
    });
}

#[gpui::test]
fn db_unavailable_view_shows_error_and_triggers_retry_and_quit_callbacks(cx: &mut TestAppContext) {
    cx.update(gpui_component::init);
    let retries = Arc::new(AtomicUsize::new(0));
    let quits = Arc::new(AtomicUsize::new(0));
    let r_clone = Arc::clone(&retries);
    let q_clone = Arc::clone(&quits);

    let (view, vtc) = cx.add_window_view(move |_window, _cx| {
        DatabaseUnavailableView::new(
            "/tmp/w7-test-db".to_string(),
            "Database unavailable at /tmp/w7-test-db: lock held".to_string(),
            move |this, _window, cx| {
                r_clone.fetch_add(1, Ordering::SeqCst);
                this.set_detail("Retrying open...".to_string(), cx);
            },
            move |_window, _cx| {
                q_clone.fetch_add(1, Ordering::SeqCst);
            },
        )
    });
    vtc.simulate_resize(size(800.0.into(), 600.0.into()));
    vtc.run_until_parked();
    vtc.update(|window, cx| {
        window.draw(cx).clear(cx);
    });

    for sel in [
        "db-unavailable-retry",
        "db-unavailable-quit",
        "db-unavailable-message",
    ] {
        assert!(
            vtc.debug_bounds(Box::leak(sel.to_string().into_boxed_str()))
                .is_some(),
            "expected element with debug_selector {sel}"
        );
    }

    click_selector(vtc, "db-unavailable-retry");
    assert_eq!(
        retries.load(Ordering::SeqCst),
        1,
        "Retry click invokes retry callback once"
    );
    assert_eq!(
        view.read_with(vtc, |v, _| v.detail_text().to_string()),
        "Retrying open..."
    );

    view.update(vtc, |v, cx| {
        v.set_detail(
            "Database unavailable at /tmp/w7-test-db: second failure".to_string(),
            cx,
        );
    });
    vtc.run_until_parked();
    assert!(view.read_with(vtc, |v, _| v.detail_text().contains("second failure")));
    assert!(!view.read_with(vtc, |v, _| v.is_retrying()));

    click_selector(vtc, "db-unavailable-quit");
    assert_eq!(
        quits.load(Ordering::SeqCst),
        1,
        "Quit click invokes quit callback once"
    );
}
