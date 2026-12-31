//! C04 tests: hover scroll offset advances, click expands wrapped height, green ✓ done marker.

use std::sync::Arc;
use std::time::SystemTime;

use gpui::{Modifiers, TestAppContext, VisualTestContext};

use crate::app::TaskItem;
use crate::views::strategy_window_store::StrategyWindowStore;
use crate::views::RootView;

use super::todo_item_state::{marquee_offset_px, row_min_height_px, todo_item_marker};

fn draw_now(vtc: &mut VisualTestContext) {
    vtc.update(|window, cx| {
        window.draw(cx).clear(cx);
    });
}

#[test]
fn todo_item_hover_expand_check_pure_model() {
    let m_done = todo_item_marker(true);
    let m_open = todo_item_marker(false);
    assert_eq!(
        m_done.0, "✓",
        "done marker is checkmark ✓, got {}",
        m_done.0
    );
    assert!(m_done.1, "done marker uses green success color token");
    assert_ne!(
        m_open.0, "[ ]",
        "pending marker is open glyph, not raw [ ] text"
    );
    assert_ne!(m_open.0, "[x]");
    assert!(!m_open.1);

    // Hover scroll offset changes over time on overflowing item; reduced-motion/short text stays 0.
    let off0 = marquee_offset_px(0, 120, 40, false);
    let off1 = marquee_offset_px(800, 120, 40, false);
    assert_ne!(
        off0, off1,
        "hover offset advances over time for overflowing text"
    );
    assert!(off1 > 0.0, "positive scroll offset after hover time");
    assert_eq!(
        marquee_offset_px(800, 20, 40, false),
        0.0,
        "non-overflowing text needs no scroll"
    );
    assert_eq!(
        marquee_offset_px(800, 120, 40, true),
        0.0,
        "reduced motion disables scroll animation"
    );

    // Expanded row target height > single line for long content.
    assert!(row_min_height_px(true, 240, 60, 18.0) > row_min_height_px(false, 240, 60, 18.0));

    let src = include_str!("tasks.rs");
    assert!(
        !src.contains("[x]"),
        "view source must not render literal [x] text marker"
    );
}

#[gpui::test]
fn todo_item_hover_expand_check_click_expands_row_height(cx: &mut TestAppContext) {
    cx.update(gpui_component::init);
    let chat =
        tessari_chat_core::chats::Chat::new(tessari_chat_types::ChatId::new(), SystemTime::now());
    let store = Arc::new(StrategyWindowStore::new(chat.clone(), false, None, None));
    let store_in = store.clone();
    let (view, vtc) = cx.add_window_view(move |window, cx| RootView::new(store_in, window, cx));
    vtc.run_until_parked();

    view.update(vtc, |v, cx| {
        v.state.chat_tasks = vec![TaskItem {
            content: "word ".repeat(80).trim().to_string(),
            done: false,
        }];
        v.state.tasks_popover_open = true;
        cx.notify();
    });
    draw_now(vtc);

    let b0 = vtc
        .debug_bounds("tasks-popover-row-0")
        .unwrap_or_else(|| panic!("row-0 bounds missing"));
    vtc.simulate_click(b0.center(), Modifiers::default());
    vtc.run_until_parked();
    view.update(vtc, |_v, cx| {
        cx.notify();
    });
    vtc.run_until_parked();
    draw_now(vtc);

    assert!(
        view.read_with(vtc, |v, _| v.state.todo_expanded_rows.contains(&0)),
        "clicking row toggles expanded state"
    );
    let b1 = vtc
        .debug_bounds("tasks-popover-row-0")
        .unwrap_or_else(|| panic!("row-0 bounds missing after"));
    assert!(
        b1.size.height > b0.size.height,
        "expanded row wraps taller than collapsed row: before {:?} after {:?}",
        b0.size.height,
        b1.size.height
    );
}
