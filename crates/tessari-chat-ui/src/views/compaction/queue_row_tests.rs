//! C01 tests: collapsed queue indicator and tasks indicator share one horizontal row.

use std::sync::Arc;
use std::time::SystemTime;

use gpui::{px, Modifiers, TestAppContext, VisualTestContext};

use crate::app::TaskItem;
use crate::views::strategy_window_store::StrategyWindowStore;
use crate::views::RootView;

use super::queue_row::plan_queue_tasks_bar;

fn draw_now(vtc: &mut VisualTestContext) {
    vtc.update(|window, cx| {
        window.draw(cx).clear(cx);
    });
}

#[test]
fn queue_tasks_bar_plan_combines_collapsed_controls_with_zero_gap_rows() {
    let plan = plan_queue_tasks_bar(3, true, 2, false);
    assert!(
        plan.combined_single_row,
        "collapsed queue + non-empty tasks must combine on one row"
    );
    assert!(
        plan.show_queue_pill && plan.show_tasks_toggle,
        "both controls visible"
    );
    assert_eq!(
        plan.rows_between_controls, 0,
        "0 extra vertical rows between controls"
    );

    // Control arm: expanded queue uses full card, not pill combination.
    let open_q = plan_queue_tasks_bar(3, false, 2, false);
    assert!(!open_q.combined_single_row);
}

#[gpui::test]
fn queue_tasks_bar_rendered_same_row_and_expander_preserved(cx: &mut TestAppContext) {
    cx.update(gpui_component::init);
    let mut chat =
        tessari_chat_core::chats::Chat::new(tessari_chat_types::ChatId::new(), SystemTime::now());
    let cid = chat.id();
    let m = tessari_chat_core::chats::ChatMessage::new(
        tessari_chat_types::MessageId::new(),
        cid,
        tessari_chat_core::chats::Role::User,
        "hi",
        SystemTime::now(),
    )
    .unwrap_or_else(|e| panic!("m: {e}"));
    chat.append(m, SystemTime::now());
    let store = Arc::new(StrategyWindowStore::new(chat.clone(), false, None, None));
    let store_in = store.clone();
    let (view, vtc) = cx.add_window_view(move |window, cx| RootView::new(store_in, window, cx));
    vtc.run_until_parked();

    view.update(vtc, |v, cx| {
        v.state.chats = vec![chat.clone()];
        v.state.current = Some(cid);
        v.send_queue
            .enqueue(cid, "queued task one".to_string(), Vec::new(), None);
        v.send_queue
            .enqueue(cid, "queued task two".to_string(), Vec::new(), None);
        v.send_queue.set_collapsed(true);
        v.state.chat_tasks = vec![
            TaskItem {
                content: "todo a".to_string(),
                done: true,
            },
            TaskItem {
                content: "todo b".to_string(),
                done: false,
            },
        ];
        cx.notify();
    });
    draw_now(vtc);

    let pill = vtc.debug_bounds("send-queue-pill");
    let tasks_btn = vtc.debug_bounds("tasks-toggle-button");
    let expander = vtc.debug_bounds("queue-expand-toggle");
    assert!(
        pill.is_some() && tasks_btn.is_some() && expander.is_some(),
        "all three controls rendered"
    );
    let pill = pill.unwrap_or_else(|| panic!("pill bounds missing"));
    let tasks_btn = tasks_btn.unwrap_or_else(|| panic!("tasks bounds missing"));
    assert_eq!(
        pill.origin.y, tasks_btn.origin.y,
        "queue pill and tasks toggle share exact same horizontal row y"
    );
    assert!(
        pill.size.height > px(0.0) && tasks_btn.size.height > px(0.0),
        "non-zero heights on shared row"
    );

    // Expander preserved and functional: clicking [+] expands queue (leaves combined pill row).
    let exp = expander.unwrap_or_else(|| panic!("expander missing"));
    vtc.simulate_click(exp.center(), Modifiers::default());
    vtc.run_until_parked();
    assert!(
        !view.read_with(vtc, |v, _| v.send_queue.collapsed()),
        "expander click expands queue"
    );
}

fn mount_collapsed_queue_with_tasks(
    cx: &mut TestAppContext,
) -> (gpui::Entity<RootView>, &mut VisualTestContext) {
    cx.update(gpui_component::init);
    let mut chat =
        tessari_chat_core::chats::Chat::new(tessari_chat_types::ChatId::new(), SystemTime::now());
    let cid = chat.id();
    let m = tessari_chat_core::chats::ChatMessage::new(
        tessari_chat_types::MessageId::new(),
        cid,
        tessari_chat_core::chats::Role::User,
        "hi",
        SystemTime::now(),
    )
    .unwrap_or_else(|e| panic!("m: {e}"));
    chat.append(m, SystemTime::now());
    let store = Arc::new(StrategyWindowStore::new(chat.clone(), false, None, None));
    let store_in = store.clone();
    let (view, vtc) = cx.add_window_view(move |window, cx| RootView::new(store_in, window, cx));
    vtc.run_until_parked();
    view.update(vtc, |v, cx| {
        v.state.chats = vec![chat.clone()];
        v.state.current = Some(cid);
        v.send_queue
            .enqueue(cid, "queued task one".to_string(), Vec::new(), None);
        v.send_queue
            .enqueue(cid, "queued task two".to_string(), Vec::new(), None);
        v.send_queue.set_collapsed(true);
        v.state.chat_tasks = vec![
            TaskItem {
                content: "todo a".to_string(),
                done: true,
            },
            TaskItem {
                content: "todo b".to_string(),
                done: false,
            },
        ];
        cx.notify();
    });
    draw_now(vtc);
    (view, vtc)
}

fn required_bounds(
    vtc: &mut VisualTestContext,
    selector: &'static str,
) -> gpui::Bounds<gpui::Pixels> {
    vtc.debug_bounds(selector)
        .unwrap_or_else(|| panic!("missing bounds for {selector}"))
}

#[gpui::test]
fn queue_pill_placement_pill_is_right_of_tasks_on_same_row(cx: &mut TestAppContext) {
    let (_view, vtc) = mount_collapsed_queue_with_tasks(cx);
    let pill = required_bounds(vtc, "send-queue-pill");
    let tasks = required_bounds(vtc, "tasks-toggle-button");

    assert_eq!(
        pill.origin.y, tasks.origin.y,
        "collapsed queue pill and tasks stay on the same horizontal row"
    );
    assert!(
        pill.origin.x > tasks.origin.x + tasks.size.width,
        "collapsed queue pill must sit to the RIGHT of tasks (got pill x={:?}, tasks right={:?})",
        pill.origin.x,
        tasks.origin.x + tasks.size.width
    );
}

#[gpui::test]
fn queue_pill_placement_collapsed_right_edge_matches_expanded_card(cx: &mut TestAppContext) {
    let (view, vtc) = mount_collapsed_queue_with_tasks(cx);
    let pill = required_bounds(vtc, "send-queue-pill");
    let row = required_bounds(vtc, "queue-tasks-header-row");
    let pill_right = pill.origin.x + pill.size.width;
    let row_right = row.origin.x + row.size.width;
    assert!(
        (row_right - pill_right).abs() <= px(2.0),
        "collapsed pill must hug right edge of its row (pill_right={pill_right:?}, row_right={row_right:?})"
    );

    // Expand via [+] and compare expanded card right edge on the same row container.
    let exp = required_bounds(vtc, "queue-expand-toggle");
    vtc.simulate_click(exp.center(), Modifiers::default());
    vtc.run_until_parked();
    draw_now(vtc);
    assert!(!view.read_with(vtc, |v, _| v.send_queue.collapsed()));
    let card = required_bounds(vtc, "send-queue-popover");
    let card_right = card.origin.x + card.size.width;
    assert!(
        (card_right - pill_right).abs() <= px(2.0),
        "collapsed pill and expanded queue card share the same right side (pill_right={pill_right:?}, card_right={card_right:?})"
    );
}

#[gpui::test]
fn queue_pill_placement_whole_pill_click_expands_and_plus_click_does_not_double_toggle(
    cx: &mut TestAppContext,
) {
    let (view, vtc) = mount_collapsed_queue_with_tasks(cx);

    // Click on the pill's count text (away from [+]).
    let count = required_bounds(vtc, "send-queue-pill-count");
    vtc.simulate_click(count.center(), Modifiers::default());
    vtc.run_until_parked();
    draw_now(vtc);
    assert!(
        !view.read_with(vtc, |v, _| v.send_queue.collapsed()),
        "clicking anywhere on collapsed pill (count text area, not [+]) must expand queue"
    );

    // Collapse via [-], then click [+] once: must end expanded (no bubbling double-toggle).
    let collapse = required_bounds(vtc, "queue-collapse-toggle");
    vtc.simulate_click(collapse.center(), Modifiers::default());
    vtc.run_until_parked();
    draw_now(vtc);
    assert!(
        view.read_with(vtc, |v, _| v.send_queue.collapsed()),
        "collapse button returns to collapsed pill"
    );

    let exp = required_bounds(vtc, "queue-expand-toggle");
    vtc.simulate_click(exp.center(), Modifiers::default());
    vtc.run_until_parked();
    draw_now(vtc);
    assert!(
        !view.read_with(vtc, |v, _| v.send_queue.collapsed()),
        "clicking [+] once expands exactly once (inner click must stop propagation to pill)"
    );
}
