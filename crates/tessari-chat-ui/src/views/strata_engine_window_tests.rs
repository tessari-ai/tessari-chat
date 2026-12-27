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
fn test_strata_engine_card_has_install_and_update_controls_that_dispatch_and_clear_busy(
    cx: &mut TestAppContext,
) {
    let (view, vtc) = mount_engines(cx);
    assert!(
        vtc.debug_bounds("strata-engine-install").is_some(),
        "managed Strata Install button rendered on Engines page"
    );
    assert!(
        vtc.debug_bounds("strata-engine-update").is_some(),
        "managed Strata Update button rendered on Engines page"
    );

    for update in [false, true] {
        view.update(vtc, |v, cx| v.install_or_update_strata_engine(update, cx));
        assert!(
            view.read_with(vtc, |v, _| v.state.engine_busy),
            "install_or_update_strata_engine(update={update}) sets engine_busy synchronously"
        );
        vtc.run_until_parked();
        draw_now(vtc);
        assert!(
            !view.read_with(vtc, |v, _| v.state.engine_busy),
            "completion clears engine_busy (update={update})"
        );
    }

    // Real button clicks on rendered controls also dispatch and complete cleanly.
    click_selector(vtc, "strata-engine-install");
    vtc.run_until_parked();
    draw_now(vtc);
    assert!(!view.read_with(vtc, |v, _| v.state.engine_busy));
    click_selector(vtc, "strata-engine-update");
    vtc.run_until_parked();
    draw_now(vtc);
    assert!(!view.read_with(vtc, |v, _| v.state.engine_busy));
}

#[test]
fn test_chat_store_default_strata_install_methods_return_ok() {
    let store = FakeStore::default();
    let a = futures::executor::block_on(crate::views::ChatStore::install_strata_engine(&store));
    assert!(a.is_ok());
    let b = futures::executor::block_on(crate::views::ChatStore::update_strata_engine(&store));
    assert!(b.is_ok());
}
