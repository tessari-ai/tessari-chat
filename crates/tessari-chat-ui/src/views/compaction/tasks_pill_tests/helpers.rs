use std::sync::Arc;
use std::time::SystemTime;

use gpui::{point, px, size, Bounds, Pixels, TestAppContext, VisualTestContext};
use tessari_chat_types::ChatId;

use crate::app::TaskItem;
use crate::views::strategy_window_store::StrategyWindowStore;
use crate::views::RootView;

pub(super) fn draw_now(vtc: &mut VisualTestContext) {
    vtc.run_until_parked();
    vtc.update(|window, cx| {
        window.draw(cx).clear(cx);
    });
    vtc.update(|window, cx| {
        window.draw(cx).clear(cx);
    });
}

pub(super) fn bounds(vtc: &mut VisualTestContext, selector: &str) -> Bounds<Pixels> {
    vtc.debug_bounds(Box::leak(selector.to_string().into_boxed_str()))
        .unwrap_or_else(|| panic!("expected rendered selector {selector}"))
}

pub(super) fn mount_popover_fixture(
    cx: &mut TestAppContext,
    task_count: usize,
    with_queue: bool,
    open_popover: bool,
) -> (gpui::Entity<RootView>, &mut VisualTestContext) {
    cx.update(gpui_component::init);
    let mut chat = tessari_chat_core::chats::Chat::new(ChatId::new(), SystemTime::now());
    let cid = chat.id();
    let m = tessari_chat_core::chats::ChatMessage::new(
        tessari_chat_types::MessageId::new(),
        cid,
        tessari_chat_core::chats::Role::User,
        "Seed message for tasks popover and island tests",
        SystemTime::now(),
    )
    .unwrap_or_else(|e| panic!("seed msg: {e}"));
    chat.append(m, SystemTime::now());

    let store = Arc::new(StrategyWindowStore::new(chat.clone(), false, None, None));
    let store_in = store.clone();
    let (view, vtc) = cx.add_window_view(move |window, cx| RootView::new(store_in, window, cx));
    vtc.run_until_parked();
    vtc.simulate_resize(size(px(1280.0), px(960.0)));
    view.update(vtc, |v, cx| {
        v.state.chats = vec![chat.clone()];
        v.state.current = Some(cid);
        if with_queue {
            for q in 0..3 {
                v.send_queue.enqueue(
                    cid,
                    format!("Queued message {q} for island geometry"),
                    Vec::new(),
                    None,
                );
            }
            v.send_queue.set_collapsed(true);
        }
        v.state.chat_tasks = (0..task_count)
            .map(|i| TaskItem {
                content: format!("Task item number {i:02} — checklist entry"),
                done: i % 3 == 0,
            })
            .collect();
        v.state.tasks_popover_open = open_popover;
        v.tasks_popover_scroll.set_offset(point(px(0.0), px(0.0)));
        cx.notify();
    });
    draw_now(vtc);
    (view, vtc)
}

pub(super) fn scroll_tasks_to(
    view: &gpui::Entity<RootView>,
    vtc: &mut VisualTestContext,
    offset_y: f32,
) {
    view.update(vtc, |v, _cx| {
        v.tasks_popover_scroll
            .set_offset(point(px(0.0), px(offset_y)));
    });
    draw_now(vtc);
}

pub(super) fn press_escape(vtc: &mut VisualTestContext) {
    let wh = vtc.update(|window, _cx| window.window_handle());
    vtc.cx.simulate_keystrokes(wh, "escape");
    draw_now(vtc);
}
