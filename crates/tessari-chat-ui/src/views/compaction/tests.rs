//! GPUI window tests for compaction progress bar and immediate post-compact meter.

use std::sync::Arc;

use gpui::TestAppContext;

use super::super::strategy_window_store::StrategyWindowStore;
use super::super::test_store::sample_chat;
use super::super::RootView;

#[gpui::test]
fn compaction_progress_bar_renders_while_manual_compact_in_flight(cx: &mut TestAppContext) {
    cx.update(gpui_component::init);
    let chat = sample_chat(26);
    let chat_id = chat.id();
    let store = Arc::new(StrategyWindowStore::new(chat.clone(), false, None, None));
    let (view, vtc) = cx.add_window_view(move |window, cx| RootView::new(store, window, cx));
    vtc.run_until_parked();

    view.update(vtc, |v, cx| {
        v.state.chats = vec![chat];
        v.state.current = Some(chat_id);
        v.compact_in_flight = true;
        cx.notify();
    });
    vtc.update(|window, cx| {
        window.draw(cx).clear(cx);
    });

    assert!(
        vtc.debug_bounds("context-compact-progress").is_some(),
        "visible progress indicator must render while manual compaction is in flight"
    );
}

#[gpui::test]
fn compaction_progress_bar_uses_static_fill_under_reduced_motion(cx: &mut TestAppContext) {
    cx.update(gpui_component::init);
    let chat = sample_chat(26);
    let chat_id = chat.id();
    let store = Arc::new(StrategyWindowStore::new(chat.clone(), false, None, None));
    let (view, vtc) = cx.add_window_view(move |window, cx| RootView::new(store, window, cx));
    vtc.run_until_parked();
    vtc.cx.update(|app| app.set_reduce_motion(true));

    view.update(vtc, |v, cx| {
        v.state.chats = vec![chat];
        v.state.current = Some(chat_id);
        v.compact_in_flight = true;
        cx.notify();
    });
    vtc.update(|window, cx| {
        window.draw(cx).clear(cx);
    });

    assert!(
        vtc.debug_bounds("context-compact-progress").is_some(),
        "reduced-motion mode must still render visible progress bar container"
    );
    assert!(
        vtc.debug_bounds("context-compact-progress-fill-static")
            .is_some(),
        "reduced-motion mode must render static non-animated progress fill"
    );
    assert!(
        vtc.debug_bounds("context-compact-progress-fill").is_none(),
        "reduced-motion mode must NOT run animated progress fill"
    );
    vtc.cx.update(|app| app.set_reduce_motion(false));
}

#[gpui::test]
fn manual_compact_completion_updates_meter_immediately_to_estimate(cx: &mut TestAppContext) {
    cx.update(gpui_component::init);
    let chat = sample_chat(26);
    let chat_id = chat.id();
    let store = Arc::new(StrategyWindowStore::new(chat.clone(), false, None, None));
    let store_in_view = store.clone();
    if let Ok(mut slot) = store.compact_reply.lock() {
        *slot = Some(Ok(true));
    }
    let (view, vtc) =
        cx.add_window_view(move |window, cx| RootView::new(store_in_view, window, cx));
    vtc.run_until_parked();

    view.update(vtc, |v, cx| {
        v.state.chats = vec![chat];
        v.state.current = Some(chat_id);
        v.state.context_window = Some(1_048_576);
        v.state.last_usage = Some((991_250, 500));
        v.state.session_tokens = (991_250, 500);
        v.run_compact_for_chat(chat_id, cx);
    });
    vtc.run_until_parked();

    let occupancy = view.read_with(vtc, |v, _| {
        (
            v.compact_in_flight,
            v.state.context_occupancy(),
            v.state.context_notice,
        )
    });
    assert!(!occupancy.0, "compact_in_flight released after completion");
    let (used, estimated) = occupancy.1.unwrap_or((0, false));
    assert!(
        estimated,
        "post-compact context occupancy must be marked estimated until next provider usage, got ({used}, {estimated})"
    );
    assert!(
        used < 100_000,
        "post-compact estimate must reflect shrunk context, not old 991250 prompt tokens (got {used})"
    );
    assert!(
        occupancy.2.is_some(),
        "compaction completion notice must be visible"
    );
}

fn draw_now(vtc: &mut gpui::VisualTestContext) {
    vtc.update(|window, cx| {
        window.draw(cx).clear(cx);
    });
}

fn click_selector(vtc: &mut gpui::VisualTestContext, selector: &str) {
    let leaked: &'static str = Box::leak(selector.to_string().into_boxed_str());
    let b = vtc
        .debug_bounds(leaked)
        .unwrap_or_else(|| panic!("selector '{selector}' bounds missing"));
    vtc.simulate_click(b.center(), gpui::Modifiers::default());
    vtc.run_until_parked();
    draw_now(vtc);
}

fn y_of(vtc: &mut gpui::VisualTestContext, selector: &str) -> f32 {
    let leaked: &'static str = Box::leak(selector.to_string().into_boxed_str());
    let b = vtc
        .debug_bounds(leaked)
        .unwrap_or_else(|| panic!("selector '{selector}' bounds missing"));
    f32::from(b.origin.y)
}

#[gpui::test]
fn queue_renders_above_context_status_bar(cx: &mut TestAppContext) {
    cx.update(gpui_component::init);
    let chat = sample_chat(4);
    let chat_id = chat.id();
    let store = Arc::new(StrategyWindowStore::new(chat.clone(), false, None, None));
    let (view, vtc) = cx.add_window_view(move |window, cx| RootView::new(store, window, cx));
    vtc.run_until_parked();

    view.update(vtc, |v, cx| {
        v.state.chats = vec![chat];
        v.state.current = Some(chat_id);
        v.state.context_window = Some(1_048_576);
        v.send_queue
            .enqueue(chat_id, "queued follow-up".to_string(), Vec::new(), None);
        v.send_queue.set_collapsed(false);
        cx.notify();
    });
    draw_now(vtc);

    let card_q = y_of(vtc, "send-queue-popover");
    let card_status = y_of(vtc, "live-turn-status-bar");
    assert!(
        card_q < card_status,
        "expanded queue card must render ABOVE context status bar (queue y={card_q}, context bar y={card_status})"
    );

    view.update(vtc, |v, cx| {
        v.send_queue.set_collapsed(true);
        cx.notify();
    });
    draw_now(vtc);
    let pill_q = y_of(vtc, "send-queue-pill");
    let pill_status = y_of(vtc, "live-turn-status-bar");
    assert!(
        pill_q < pill_status,
        "collapsed queue pill must render ABOVE context status bar (pill y={pill_q}, context bar y={pill_status})"
    );
}

#[gpui::test]
fn tasks_summary_and_popover_work_after_turn_end_and_close_on_outside_click(
    cx: &mut TestAppContext,
) {
    cx.update(gpui_component::init);
    let chat = sample_chat(4);
    let chat_id = chat.id();
    let store = Arc::new(StrategyWindowStore::new(chat.clone(), false, None, None));
    let (view, vtc) = cx.add_window_view(move |window, cx| RootView::new(store, window, cx));
    vtc.run_until_parked();

    let tasks = vec![
        crate::TaskItem {
            content: "scan weights".to_string(),
            done: true,
        },
        crate::TaskItem {
            content: "build engine".to_string(),
            done: false,
        },
    ];
    view.update(vtc, |v, cx| {
        v.state.chats = vec![chat];
        v.state.current = Some(chat_id);
        v.state.context_window = Some(1_048_576);
        // Turn has ended: streaming is None; tasks must still be visible & toggleable.
        assert!(v.state.streaming.is_none());
        v.dispatch(crate::Message::TodoList(tasks), cx);
    });
    draw_now(vtc);

    assert!(
        vtc.debug_bounds("tasks-toggle-button").is_some(),
        "Tasks summary button must stay visible above context bar after turn ends (streaming=None)"
    );
    assert!(
        y_of(vtc, "tasks-toggle-button") < y_of(vtc, "live-turn-status-bar"),
        "Tasks toggle row must sit above context status bar"
    );

    click_selector(vtc, "tasks-toggle-button");
    assert!(
        vtc.debug_bounds("tasks-popover-panel").is_some(),
        "clicking Tasks summary must open todo popover"
    );
    assert!(vtc.debug_bounds("tasks-popover-row-0").is_some());
    assert!(vtc.debug_bounds("tasks-popover-row-1").is_some());

    // Clicking toggle button again closes it.
    let btn_b = vtc.debug_bounds("tasks-toggle-button");
    let pan_b = vtc.debug_bounds("tasks-popover-panel");
    click_selector(vtc, "tasks-toggle-button");
    let st_open = view.read_with(vtc, |v, _| v.state.tasks_popover_open);
    assert!(
        vtc.debug_bounds("tasks-popover-panel").is_none(),
        "second click on Tasks summary must close popover (state.tasks_popover_open={st_open}); btn={btn_b:?} panel={pan_b:?}"
    );

    // Reopen then click outside (top-left backdrop corner) closes it.
    click_selector(vtc, "tasks-toggle-button");
    assert!(vtc.debug_bounds("tasks-popover-panel").is_some());
    vtc.simulate_click(
        gpui::point(gpui::px(4.0), gpui::px(4.0)),
        gpui::Modifiers::default(),
    );
    vtc.run_until_parked();
    draw_now(vtc);
    assert!(
        vtc.debug_bounds("tasks-popover-panel").is_none(),
        "clicking outside todo popover must close it"
    );
}

#[test]
fn compaction_status_banner_real_pct_never_false_100() {
    use crate::app_settings::ContextFillAction;
    for pct in [66u8, 83, 95] {
        for action in [
            ContextFillAction::NotifyOnly,
            ContextFillAction::ExpandWindow,
            ContextFillAction::CompactHistory,
        ] {
            let text = crate::views::compaction::context_notice_label_text(pct, action, Some(40));
            assert!(
                text.contains(&format!("{pct}%")),
                "banner for {pct}% must contain real pct {pct}% (action {action:?}): {text}"
            );
            assert!(
                !text.contains("Context is 100%") && !text.starts_with("Context is 100%"),
                "banner must never claim 100% when usage is {pct}%: {text}"
            );
        }
    }
    assert_eq!(
        crate::views::compaction::context_notice_label_text(
            83,
            ContextFillAction::NotifyOnly,
            None,
        ),
        "Context is 83% full"
    );
}
