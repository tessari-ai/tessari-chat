//! Shared helpers for W4 GPUI window tests (skill summary, bash preview, write live tail).

use std::sync::Arc;
use std::time::SystemTime;

use gpui::{TestAppContext, VisualTestContext};
use tessari_chat_core::chats::{Chat, ChatMessage, Role};
use tessari_chat_types::{ChatId, MessageId};

use super::test_store::FakeStore;
use super::RootView;
use crate::tool_blocks::ToolCallItem;

pub(super) fn draw_now(vtc: &mut VisualTestContext) {
    vtc.update(|window, cx| {
        window.draw(cx).clear(cx);
    });
}

pub(super) fn sel(s: String) -> &'static str {
    Box::leak(s.into_boxed_str())
}

pub(super) fn mount_chat(
    cx: &mut TestAppContext,
    chat: Chat,
) -> (gpui::Entity<RootView>, &mut VisualTestContext) {
    cx.update(gpui_component::init);
    let chat_id = chat.id();
    let store = Arc::new(FakeStore::with_chat_and_skills(chat, Vec::new()));
    let store_for_state = store.clone();
    let (view, vtc) = cx.add_window_view(move |window, cx| RootView::new(store, window, cx));
    vtc.run_until_parked();
    view.update(vtc, |v, cx| {
        v.state.chats = store_for_state.chats.clone();
        v.state.current = Some(chat_id);
        cx.notify();
    });
    vtc.run_until_parked();
    draw_now(vtc);
    (view, vtc)
}

pub(super) fn first_live_item(
    view: &gpui::Entity<RootView>,
    vtc: &mut VisualTestContext,
) -> ToolCallItem {
    view.read_with(vtc, |v, _| {
        v.state
            .streaming
            .as_ref()
            .and_then(|r| {
                r.live_segments.iter().find_map(|s| match s {
                    crate::tool_blocks::live::LiveSegment::Tools { calls, .. }
                        if !calls.is_empty() =>
                    {
                        Some(calls[0].clone())
                    }
                    _ => None,
                })
            })
            .expect("live tool call item in streaming segments")
    })
}

pub(super) fn open_live_rows(view: &gpui::Entity<RootView>, vtc: &mut VisualTestContext) {
    view.update(vtc, |v, cx| {
        if let Some(r) = v.state.streaming.as_ref() {
            for seg in &r.live_segments {
                if let crate::tool_blocks::live::LiveSegment::Tools { anchor, calls } = seg {
                    v.state.tool_group_overrides.insert(*anchor, true);
                    for c in calls {
                        v.state.tool_row_open.insert(c.key.clone());
                    }
                }
            }
        }
        cx.notify();
    });
    vtc.run_until_parked();
    draw_now(vtc);
}

pub(super) fn live_chat() -> Chat {
    let now = SystemTime::now();
    let id = ChatId::new();
    let msgs =
        vec![ChatMessage::new(MessageId::new(), id, Role::User, "run tools", now).expect("m")];
    Chat::from_parts(id, "W4 live".to_string(), now, now, msgs, None, None)
}
