//! GPUI window tests for Strata managed engine Install and Update controls.

use std::sync::Arc;

use gpui::{px, size, TestAppContext, VisualTestContext};

use super::test_store::FakeStore;
use super::RootView;
use crate::app::{Message, NavSection};

fn draw_now(vtc: &mut VisualTestContext) {
    vtc.update(|window, cx| {
        window.draw(cx).clear(cx);
    });
}

fn mount_engines(cx: &mut TestAppContext) -> (gpui::Entity<RootView>, &mut VisualTestContext) {
    cx.update(gpui_component::init);
    let store = Arc::new(FakeStore::default());
    let (view, vtc) = cx.add_window_view(move |window, cx| RootView::new(store, window, cx));
    vtc.run_until_parked();
    view.update(vtc, |v, cx| {
        v.dispatch(Message::Nav(NavSection::Engines), cx);
    });
    vtc.simulate_resize(size(px(1600.0), px(3600.0)));
    vtc.run_until_parked();
    draw_now(vtc);
    (view, vtc)
}

fn click_selector(vtc: &mut VisualTestContext, selector: &'static str) {
    let b = vtc
        .debug_bounds(selector)
        .unwrap_or_else(|| panic!("expected selector {selector} rendered"));
    vtc.simulate_click(b.center(), gpui::Modifiers::default());
}

#[gpui::test]
fn test_strata_engine_card_hides_install_once_installed_and_checks_before_update(
    cx: &mut TestAppContext,
) {
    let (view, vtc) = mount_engines(cx);

    // Uninstalled: Install is shown, managed-only check button is not.
    assert!(
        vtc.debug_bounds("strata-engine-install").is_some(),
        "uninstalled state shows managed Strata Install button"
    );
    assert!(
        vtc.debug_bounds("strata-engine-update").is_none(),
        "check for updates button is for an installed managed engine"
    );

    // Click Install on uninstalled card dispatches and completes cleanly.
    click_selector(vtc, "strata-engine-install");
    vtc.run_until_parked();
    draw_now(vtc);
    assert!(!view.read_with(vtc, |v, _| v.state.engine_busy));
    assert!(view.read_with(vtc, |v, _| v
        .state
        .strata_update_note
        .contains("Managed Strata engine")));

    // Simulate our managed engine now active (as probed after real install).
    view.update(vtc, |v, cx| {
        v.state.strata_status = Some((
            true,
            "/Users/boogvar/.tessari.ai/tessari-chat/engines/strata-engine/current/bin/strata"
                .to_string(),
            "strata 0.2.44".to_string(),
            1,
        ));
        cx.notify();
    });
    vtc.run_until_parked();
    draw_now(vtc);
    assert!(
        vtc.debug_bounds("strata-engine-install").is_none(),
        "after engine is installed the Install button must disappear"
    );
    assert!(
        vtc.debug_bounds("strata-engine-update").is_some(),
        "installed managed engine shows Check for updates button"
    );

    // Clicking Check for updates runs the check path and finishes (does NOT install directly).
    view.update(vtc, |v, cx| v.check_strata_engine_updates(cx));
    assert!(
        view.read_with(vtc, |v, _| v.state.engine_busy),
        "check_strata_engine_updates sets engine_busy synchronously"
    );
    vtc.run_until_parked();
    draw_now(vtc);
    assert!(
        !view.read_with(vtc, |v, _| v.state.engine_busy),
        "check_strata_engine_updates clears engine_busy when finished"
    );

    click_selector(vtc, "strata-engine-update");
    vtc.run_until_parked();
    draw_now(vtc);
    assert!(!view.read_with(vtc, |v, _| v.state.engine_busy));
    assert_eq!(
        view.read_with(vtc, |v, _| v.state.strata_update_note.clone()),
        "Up to date",
        "clicking Check for updates must call store check and store its note"
    );

    // Up-to-date result: note shown, NO Install update offer button.
    view.update(vtc, |v, cx| {
        v.dispatch(
            Message::StrataUpdateChecked("Up to date: 0.1.96".to_string(), None),
            cx,
        );
    });
    vtc.run_until_parked();
    draw_now(vtc);
    assert!(vtc.debug_bounds("strata-update-note").is_some());
    assert!(
        vtc.debug_bounds("strata-engine-update-confirm").is_none(),
        "up-to-date check never offers update install"
    );

    // Update-available result: offers explicit Install update control; clicking it dispatches install.
    view.update(vtc, |v, cx| {
        v.dispatch(
            Message::StrataUpdateChecked(
                "Update available: 0.1.96 -> 0.1.97".to_string(),
                Some("0.1.97".to_string()),
            ),
            cx,
        );
    });
    vtc.run_until_parked();
    draw_now(vtc);
    assert!(
        vtc.debug_bounds("strata-engine-update-confirm").is_some(),
        "available update offers explicit install button"
    );
    click_selector(vtc, "strata-engine-update-confirm");
    vtc.run_until_parked();
    draw_now(vtc);
    assert!(!view.read_with(vtc, |v, _| v.state.engine_busy));
    assert!(
        view.read_with(vtc, |v, _| v
            .state
            .strata_update_note
            .contains("Managed Strata engine")),
        "clicking Install update must dispatch engine install/update"
    );

    // Direct store launch entry points still dispatch and clear busy.
    for update in [false, true] {
        view.update(vtc, |v, cx| v.install_or_update_strata_engine(update, cx));
        assert!(
            view.read_with(vtc, |v, _| v.state.engine_busy),
            "install_or_update_strata_engine(update={update}) sets engine_busy synchronously"
        );
        vtc.run_until_parked();
        draw_now(vtc);
        assert!(!view.read_with(vtc, |v, _| v.state.engine_busy));
    }
}

#[test]
fn test_chat_store_default_strata_install_methods_return_ok() {
    let store = FakeStore::default();
    let a = futures::executor::block_on(crate::views::ChatStore::install_strata_engine(&store));
    assert!(a.is_ok());
    let b = futures::executor::block_on(crate::views::ChatStore::update_strata_engine(&store));
    assert!(b.is_ok());
    let c =
        futures::executor::block_on(crate::views::ChatStore::check_strata_engine_update(&store));
    assert!(c.is_ok());
}
