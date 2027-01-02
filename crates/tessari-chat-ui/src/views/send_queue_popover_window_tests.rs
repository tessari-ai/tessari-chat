//! Headless `RootView` window tests for `MQ3` queue popover actions and layout.

use std::sync::Arc;

use gpui::{Entity, Focusable, Modifiers, TestAppContext, VisualTestContext};

use super::RootView;
use crate::app::{Message, NavSection};
use crate::send_queue::{rect_intersection_area, RectPx};
use crate::views::queue_window_store::QueueWindowStore;
use crate::views::test_store::sample_chat;
use tessari_chat_types::ChatId;

fn draw_now(vtc: &mut VisualTestContext) {
    vtc.update(|window, cx| {
        window.draw(cx).clear(cx);
    });
}

fn window_handle(vtc: &mut VisualTestContext) -> gpui::AnyWindowHandle {
    vtc.update(|window, _cx| window.window_handle())
}

fn mount(
    cx: &mut TestAppContext,
    chat: tessari_chat_core::chats::Chat,
) -> (
    Entity<RootView>,
    &mut VisualTestContext,
    Arc<QueueWindowStore>,
) {
    cx.update(gpui_component::init);
    let cid = chat.id();
    let store = Arc::new(QueueWindowStore::new(chat));
    let in_view = store.clone();
    let (view, vtc) = cx.add_window_view(move |window, cx| RootView::new(in_view, window, cx));
    vtc.run_until_parked();
    view.update(vtc, |v, cx| {
        v.state.current = Some(cid);
        v.state.nav = NavSection::Chats;
        cx.notify();
    });
    draw_now(vtc);
    (view, vtc, store)
}

fn type_and_enter(view: &Entity<RootView>, vtc: &mut VisualTestContext, text: &str) {
    let fh = view.read_with(vtc, |v, cx| v.composer.focus_handle(cx));
    vtc.update(|window, cx| fh.focus(window, cx));
    let owned = text.to_string();
    vtc.update(|window, cx| {
        view.update(cx, |v, cx| {
            v.composer
                .update(cx, |i, cx| i.set_value(&owned, window, cx));
            v.dispatch(Message::DraftChanged(owned.clone()), cx);
        });
    });
    draw_now(vtc);
    let wh = window_handle(vtc);
    vtc.cx.simulate_keystrokes(wh, "secondary-enter");
    vtc.run_until_parked();
    draw_now(vtc);
}

fn click_selector(vtc: &mut VisualTestContext, selector: &str) {
    let sel: &'static str = Box::leak(selector.to_string().into_boxed_str());
    let Some(bounds) = vtc.debug_bounds(sel) else {
        panic!("missing bounds for {selector}");
    };
    let pos = gpui::point(
        bounds.origin.x + bounds.size.width / 2.0,
        bounds.origin.y + bounds.size.height / 2.0,
    );
    vtc.simulate_click(pos, Modifiers::default());
    vtc.run_until_parked();
    draw_now(vtc);
}

fn bounds_for(vtc: &mut VisualTestContext, selector: &str) -> gpui::Bounds<gpui::Pixels> {
    let sel: &'static str = Box::leak(selector.to_string().into_boxed_str());
    vtc.debug_bounds(sel)
        .unwrap_or_else(|| panic!("missing bounds for {selector}"))
}

fn queue_texts(view: &Entity<RootView>, vtc: &mut VisualTestContext, cid: ChatId) -> Vec<String> {
    view.read_with(vtc, |v, _| {
        v.send_queue
            .items(cid)
            .into_iter()
            .map(|it| it.text)
            .collect()
    })
}

#[gpui::test]
fn mq3_window_popover_layout_non_overlap_and_four_actions(cx: &mut TestAppContext) {
    let chat = sample_chat(1);
    let cid = chat.id();
    let (view, vtc, store) = mount(cx, chat);

    type_and_enter(&view, vtc, "active turn");
    for t in ["q1", "q2", "q3", "q4", "q5"] {
        type_and_enter(&view, vtc, t);
    }
    assert_eq!(store.sent_log().len(), 1);
    assert_eq!(
        queue_texts(&view, vtc, cid),
        vec!["q1", "q2", "q3", "q4", "q5"]
    );

    // Popover exists at right edge above composer, non-overlapping input AND stop button.
    let pop = bounds_for(vtc, "send-queue-popover");
    let pop_r = RectPx::from_bounds(pop);
    let input = bounds_for(vtc, "composer-input");
    let stop_btn = bounds_for(vtc, "stop-conversation");
    let card = bounds_for(vtc, "composer-card");

    let px_w = f32::from(pop.size.width);
    assert!(
        (520.0..=700.0).contains(&px_w),
        "popover width {px_w} in 520-700px"
    );
    let card_right = card.origin.x + card.size.width;
    let pop_right = pop.origin.x + pop.size.width;
    assert!(
        (card_right - pop_right).abs() <= gpui::px(40.0) && pop.origin.x > card.origin.x,
        "popover anchored at RIGHT edge inside chat/composer area (pop_right={pop_right:?}, card_right={card_right:?})"
    );
    assert!(
        pop.origin.y + pop.size.height <= card.origin.y + gpui::px(1.0),
        "popover sits above composer card (bottom <= composer top)"
    );

    let area_input = rect_intersection_area(pop_r, RectPx::from_bounds(input));
    let area_stop = rect_intersection_area(pop_r, RectPx::from_bounds(stop_btn));
    let self_area = rect_intersection_area(pop_r, pop_r);
    assert!(
        self_area > 0.0,
        "positive control arm overlap(pop, pop) > 0"
    );
    assert_eq!(area_input, 0.0, "popover must NOT overlap composer input");
    assert_eq!(
        area_stop, 0.0,
        "popover must NOT overlap active stop button"
    );
    assert_eq!(
        crate::app::sidebar_more_nav().len(),
        4,
        "More has 4 items (C18)"
    );

    let ids: Vec<u64> = view.read_with(vtc, |v, _| {
        v.send_queue.items(cid).iter().map(|i| i.id).collect()
    });

    // 1) Delete middle item (q2) -> removes ONLY q2, triggers 0 LLM sends and 0 cancels.
    click_selector(vtc, &format!("queue-act-del-{}", ids[1]));
    assert_eq!(queue_texts(&view, vtc, cid), vec!["q1", "q3", "q4", "q5"]);
    assert_eq!(store.sent_log().len(), 1, "Delete triggers 0 LLM sends");
    assert_eq!(store.cancel_count(), 0, "Delete triggers 0 cancels");

    // 2) Send up to on q4 (current index 2, middle of [q1,q3,q4,q5]) -> runs q1,q3,q4 one at a time, leaves q5 queued.
    click_selector(vtc, &format!("queue-act-up-{}", ids[3]));
    assert_eq!(
        store.sent_log().len(),
        1,
        "still busy on turn 1 -> waits for quiescence"
    );
    store.close_turn(0, "t1 done");
    vtc.run_until_parked();
    draw_now(vtc);
    assert_eq!(
        store.sent_log().last().map(|x| x.1.as_str()),
        Some("q1"),
        "head q1 first"
    );

    store.close_turn(1, "r1");
    vtc.run_until_parked();
    draw_now(vtc);
    assert_eq!(
        store.sent_log().last().map(|x| x.1.as_str()),
        Some("q3"),
        "second is q3 (q2 deleted)"
    );

    store.close_turn(2, "r3");
    vtc.run_until_parked();
    draw_now(vtc);
    assert_eq!(
        store.sent_log().last().map(|x| x.1.as_str()),
        Some("q4"),
        "third is target q4 inclusive"
    );

    let before_tail = store.sent_log().len();
    store.close_turn(3, "r4");
    vtc.run_until_parked();
    draw_now(vtc);
    assert_eq!(
        store.sent_log().len(),
        before_tail,
        "tail q5 NOT auto-sent after batch ends"
    );
    assert_eq!(queue_texts(&view, vtc, cid), vec!["q5"]);

    // Now idle: verify popover ALSO does not overlap send button when visible with idle queue (q5 still queued, send-conversation visible).
    let idle_pop = bounds_for(vtc, "send-queue-popover");
    let send_btn = bounds_for(vtc, "send-conversation");
    let area_send =
        rect_intersection_area(RectPx::from_bounds(idle_pop), RectPx::from_bounds(send_btn));
    assert_eq!(
        area_send, 0.0,
        "popover never overlaps send button when idle"
    );

    // 3) Per-item Send all on q5 while idle -> drains q5 immediately (and header Send all exists too).
    let _ = bounds_for(vtc, "queue-header-send-all");
    click_selector(vtc, &format!("queue-act-all-{}", ids[4]));
    assert_eq!(
        store.sent_log().last().map(|x| x.1.as_str()),
        Some("q5"),
        "Send all starts remaining FIFO immediately when idle"
    );
    assert!(
        queue_texts(&view, vtc, cid).is_empty(),
        "queue empty after Send all"
    );
    store.close_turn(4, "r5");
    vtc.run_until_parked();
    draw_now(vtc);
}

#[gpui::test]
fn mq3_window_send_now_busy_cancels_then_starts_selected_and_idle_no_cancel(
    cx: &mut TestAppContext,
) {
    let chat = sample_chat(1);
    let cid = chat.id();
    let (view, vtc, store) = mount(cx, chat);

    type_and_enter(&view, vtc, "running turn");
    for t in ["n1", "n2", "n3"] {
        type_and_enter(&view, vtc, t);
    }
    let ids: Vec<u64> = view.read_with(vtc, |v, _| {
        v.send_queue.items(cid).iter().map(|i| i.id).collect()
    });

    // Keep cancelled worker stream OPEN after cancel_reply to prove no overlapping turns.
    store
        .close_on_cancel
        .store(false, std::sync::atomic::Ordering::SeqCst);
    click_selector(vtc, &format!("queue-act-now-{}", ids[2]));
    assert_eq!(
        store.cancel_count(),
        1,
        "Send now while busy calls cancel_reply once"
    );
    assert_eq!(
        store.sent_log().len(),
        1,
        "Send now selected item MUST NOT start while cancelled worker stream is still open"
    );
    assert_eq!(queue_texts(&view, vtc, cid), vec!["n1", "n2"]);

    // Cancelled worker finishes -> stream closes -> selected item n3 starts immediately after.
    store.close_turn(0, "cancelled-partial");
    vtc.run_until_parked();
    draw_now(vtc);
    assert_eq!(
        store.sent_log().last().map(|x| x.1.as_str()),
        Some("n3"),
        "n3 dispatched next after cancel quiescence"
    );
    assert_eq!(store.cancel_count(), 1);

    // Let n3 finish and stop remaining queue cleanly via Stop click.
    store.close_turn(1, "n3-done");
    vtc.run_until_parked();
    draw_now(vtc);
    // n1 auto-drains next on normal completion; press Stop via store + UI stop button selector to test pause.
    assert_eq!(store.sent_log().last().map(|x| x.1.as_str()), Some("n1"));
    click_selector(vtc, "stop-conversation");
    assert_eq!(
        store.cancel_count(),
        2,
        "Stop button still calls cancel_reply"
    );
    store.close_turn(2, "n1-partial");
    vtc.run_until_parked();
    draw_now(vtc);
    assert_eq!(
        queue_texts(&view, vtc, cid),
        vec!["n2"],
        "explicit Stop pauses remaining queue (n2 NOT auto-dispatched)"
    );
    assert_eq!(
        store.sent_log().last().map(|x| x.1.as_str()),
        Some("n1"),
        "n2 not sent behind Stop"
    );

    // Idle Send now on remaining n2 -> starts immediately with NO extra cancel.
    click_selector(vtc, &format!("queue-act-now-{}", ids[1]));
    assert_eq!(
        store.sent_log().last().map(|x| x.1.as_str()),
        Some("n2"),
        "idle Send now dispatches selected item"
    );
    assert_eq!(
        store.cancel_count(),
        2,
        "idle Send now does NOT call cancel_reply"
    );
    assert!(queue_texts(&view, vtc, cid).is_empty());
    store.close_turn(3, "n2-done");
    vtc.run_until_parked();
    draw_now(vtc);
    let _ = view;
}

#[gpui::test]
fn mq3_window_collapse_pill_expand_memory_and_more_four(cx: &mut TestAppContext) {
    let chat = sample_chat(1);
    let cid = chat.id();
    let (view, vtc, store) = mount(cx, chat);

    type_and_enter(&view, vtc, "busy");
    type_and_enter(&view, vtc, "first");
    type_and_enter(&view, vtc, "second");
    let expanded = bounds_for(vtc, "send-queue-popover");

    click_selector(vtc, "queue-collapse-toggle");
    assert!(
        vtc.debug_bounds("send-queue-popover").is_none(),
        "collapse hides expanded popover card"
    );
    let pill = bounds_for(vtc, "send-queue-pill");
    assert!(
        f32::from(pill.size.height) < f32::from(expanded.size.height)
            && f32::from(pill.size.width) < f32::from(expanded.size.width),
        "collapsed pill is compact vs expanded card"
    );
    assert!(f32::from(pill.size.height) <= 40.0, "compact pill height");
    assert!(f32::from(pill.size.width) < 220.0, "compact pill width");
    let count_bounds = bounds_for(vtc, "send-queue-pill-count");
    assert!(f32::from(count_bounds.size.width) > 0.0);

    // New arrival while manually collapsed MUST NOT force-pop open.
    type_and_enter(&view, vtc, "third-while-collapsed");
    assert!(
        vtc.debug_bounds("send-queue-popover").is_none(),
        "new arrival never force-pops collapsed queue"
    );
    assert_eq!(
        queue_texts(&view, vtc, cid),
        vec!["first", "second", "third-while-collapsed"]
    );
    assert!(
        vtc.debug_bounds("send-queue-pill").is_some(),
        "pill stays visible with updated count"
    );

    // Expand restores item rows for all 3 items.
    click_selector(vtc, "queue-expand-toggle");
    let restored = bounds_for(vtc, "send-queue-popover");
    assert!(f32::from(restored.size.height) > f32::from(pill.size.height));
    let ids: Vec<u64> = view.read_with(vtc, |v, _| {
        v.send_queue.items(cid).iter().map(|i| i.id).collect()
    });
    for id in ids {
        let row_sel = format!("queue-row-{id}");
        assert!(
            vtc.debug_bounds(Box::leak(row_sel.into_boxed_str()))
                .is_some(),
            "item row present {id}"
        );
    }
    assert_eq!(crate::app::sidebar_more_nav().len(), 4);
    let _ = store;
}
