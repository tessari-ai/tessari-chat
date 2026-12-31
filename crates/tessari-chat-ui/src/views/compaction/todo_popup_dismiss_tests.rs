//! C12 tests: × cross button closes popup; outside click closes; inside click does not close.

use std::sync::Arc;
use std::time::SystemTime;

use gpui::{point, px, Modifiers, TestAppContext, VisualTestContext};

use crate::app::TaskItem;
use crate::views::strategy_window_store::StrategyWindowStore;
use crate::views::RootView;

fn draw_now(vtc: &mut VisualTestContext) {
    vtc.update(|window, cx| {
        window.draw(cx).clear(cx);
    });
}

fn setup_popup_state(view: &gpui::Entity<RootView>, vtc: &mut VisualTestContext) {
    view.update(vtc, |v, cx| {
        v.state.chat_tasks = vec![TaskItem {
            content: "open todo item".to_string(),
            done: false,
        }];
        v.state.tasks_popover_open = true;
        cx.notify();
    });
    draw_now(vtc);
}

#[gpui::test]
fn todo_popup_dismiss_cross_button_closes_popup(cx: &mut TestAppContext) {
    cx.update(gpui_component::init);
    let chat =
        tessari_chat_core::chats::Chat::new(tessari_chat_types::ChatId::new(), SystemTime::now());
    let store = Arc::new(StrategyWindowStore::new(chat, false, None, None));
    let store_in = store.clone();
    let (view, vtc) = cx.add_window_view(move |window, cx| RootView::new(store_in, window, cx));
    vtc.run_until_parked();
    setup_popup_state(&view, vtc);

    let cross = vtc.debug_bounds("tasks-popover-close-x");
    assert!(
        cross.is_some(),
        "explicit × cross button selector tasks-popover-close-x must exist"
    );
    if let Some(b) = cross {
        vtc.simulate_click(b.center(), Modifiers::default());
    }
    vtc.run_until_parked();
    assert!(
        !view.read_with(vtc, |v, _| v.state.tasks_popover_open),
        "× click closes todo popup"
    );
}

#[gpui::test]
fn todo_popup_dismiss_outside_closes_and_inside_keeps_open(cx: &mut TestAppContext) {
    cx.update(gpui_component::init);
    let chat =
        tessari_chat_core::chats::Chat::new(tessari_chat_types::ChatId::new(), SystemTime::now());
    let store = Arc::new(StrategyWindowStore::new(chat, false, None, None));
    let store_in = store.clone();
    let (view, vtc) = cx.add_window_view(move |window, cx| RootView::new(store_in, window, cx));
    vtc.run_until_parked();
    setup_popup_state(&view, vtc);

    // Inside click on row does NOT close popup.
    let row = vtc
        .debug_bounds("tasks-popover-row-0")
        .unwrap_or_else(|| panic!("row bounds"));
    vtc.simulate_click(row.center(), Modifiers::default());
    vtc.run_until_parked();
    assert!(
        view.read_with(vtc, |v, _| v.state.tasks_popover_open),
        "inside click keeps popup open"
    );

    // Outside pointer click on backdrop away from panel closes popup.
    let panel = vtc
        .debug_bounds("tasks-popover-panel")
        .unwrap_or_else(|| panic!("panel bounds"));
    let backdrop = vtc
        .debug_bounds("tasks-popover-backdrop")
        .unwrap_or_else(|| panic!("backdrop bounds"));
    let outside = point(
        backdrop.origin.x + backdrop.size.width - px(24.0),
        backdrop.origin.y + px(24.0),
    );
    assert!(
        !panel.contains(&outside),
        "chosen click point must be outside panel bounds"
    );
    vtc.simulate_click(outside, Modifiers::default());
    vtc.run_until_parked();
    assert!(
        !view.read_with(vtc, |v, _| v.state.tasks_popover_open),
        "outside click closes popup"
    );
}
