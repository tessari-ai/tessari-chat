//! C19 GPUI window test: duration badges on live tool/thinking cards and historical omission.

use std::sync::Arc;
use std::time::SystemTime;

use gpui::{TestAppContext, VisualTestContext};
use tessari_chat_core::chats::{Chat, ChatMessage, Role};
use tessari_chat_types::{ChatId, MessageId};

use super::test_store::FakeStore;
use super::RootView;
use crate::app::{Message, NavSection};
use crate::duration_badge::{monotonic_ms, thinking_track_key, tool_track_key};
use crate::tool_blocks::{build_turn_blocks, TurnBlock};

fn draw_now(vtc: &mut VisualTestContext) {
    vtc.update(|window, cx| {
        window.draw(cx).clear(cx);
    });
}

fn sel(s: &str) -> &'static str {
    Box::leak(s.to_string().into_boxed_str())
}

fn mount_view(
    cx: &mut TestAppContext,
    chat: Chat,
) -> (gpui::Entity<RootView>, &mut VisualTestContext) {
    cx.update(gpui_component::init);
    let cid = chat.id();
    let store = Arc::new(FakeStore::with_chat_and_skills(chat.clone(), Vec::new()));
    let (view, vtc) = cx.add_window_view(move |window, cx| RootView::new(store, window, cx));
    vtc.run_until_parked();
    view.update(vtc, |v, cx| {
        v.state.chats = vec![chat];
        v.state.current = Some(cid);
        v.state.nav = NavSection::Chats;
        cx.notify();
    });
    vtc.run_until_parked();
    draw_now(vtc);
    (view, vtc)
}

fn build_hist_chat() -> (Chat, String, tessari_chat_types::MessageId) {
    let chat_id = ChatId::new();
    let now = SystemTime::now();
    let turn = format!(
        "\u{2692} {}",
        serde_json::json!({
            "content": "Ran old command",
            "calls": [{"id": "h1", "name": "bash", "arguments": "{\"command\":\"echo old\"}"}],
        })
    );
    let mk = |role: Role, text: &str| {
        ChatMessage::new(MessageId::new(), chat_id, role, text, now).expect("m")
    };
    let messages = vec![
        mk(Role::User, "run bash"),
        mk(Role::Assistant, &turn),
        mk(Role::System, "[tool bash echo old] OLD_DONE_OUTPUT"),
    ];
    let chat = Chat::from_parts(
        chat_id,
        "W7 hist".to_string(),
        now,
        now,
        messages,
        None,
        None,
    );
    let (group_anchor, key) = build_turn_blocks(chat.messages())
        .into_iter()
        .find_map(|b| match b {
            TurnBlock::ToolGroup(g) => Some((g.anchor, g.calls[0].key.clone())),
            _ => None,
        })
        .expect("one historical tool group");
    (chat, key, group_anchor)
}

fn open_all_tool_groups(view: &gpui::Entity<RootView>, vtc: &mut VisualTestContext) {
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

#[gpui::test]
fn duration_badge_live_tool_and_thinking_render_and_historical_omits(cx: &mut TestAppContext) {
    let (chat, hist_key, hist_anchor) = build_hist_chat();
    let (view, vtc) = mount_view(cx, chat);
    view.update(vtc, |v, cx| {
        v.state.tool_group_overrides.insert(hist_anchor, true);
        cx.notify();
    });
    vtc.run_until_parked();
    draw_now(vtc);

    assert!(
        vtc.debug_bounds(sel(&format!("tool-row-{hist_key}")))
            .is_some(),
        "historical tool row rendered"
    );
    assert!(
        vtc.debug_bounds(sel(&format!("duration-badge-{hist_key}")))
            .is_none(),
        "historical item without recorded start timestamp omits duration badge"
    );

    view.update(vtc, |v, cx| {
        v.dispatch(Message::ReplyStarted, cx);
        v.dispatch(
            Message::ReplyReasoning {
                delta: "thinking about task".to_string(),
            },
            cx,
        );
    });
    open_all_tool_groups(&view, vtc);
    let thinking_id = view.read_with(vtc, |v, _| {
        v.state
            .streaming
            .as_ref()
            .and_then(|r| {
                crate::tool_blocks::live::build_live_turn_blocks(r)
                    .into_iter()
                    .find_map(|b| match b {
                        TurnBlock::Thinking { message_id, .. } => Some(message_id),
                        _ => None,
                    })
            })
            .expect("live thinking block exists")
    });
    assert!(
        vtc.debug_bounds(sel(&format!("duration-badge-thinking-{thinking_id}")))
            .is_some(),
        "running thinking header renders live duration badge"
    );

    view.update(vtc, |v, cx| {
        v.dispatch(
            Message::ReplyTool {
                name: "bash".to_string(),
                target: "echo".to_string(),
                arguments: r#"{"command":"echo hi"}"#.to_string(),
            },
            cx,
        );
    });
    open_all_tool_groups(&view, vtc);
    let tool_key = view.read_with(vtc, |v, _| {
        v.state
            .streaming
            .as_ref()
            .and_then(|r| {
                crate::tool_blocks::live::build_live_turn_blocks(r)
                    .into_iter()
                    .find_map(|b| match b {
                        TurnBlock::ToolGroup(g) if !g.calls.is_empty() => {
                            Some(g.calls[0].key.clone())
                        }
                        _ => None,
                    })
            })
            .expect("live bash tool item exists")
    });
    assert!(
        vtc.debug_bounds(sel(&format!("tool-row-{tool_key}")))
            .is_some(),
        "live bash row rendered"
    );
    assert!(
        vtc.debug_bounds(sel(&format!("duration-badge-{tool_key}")))
            .is_some(),
        "running bash card renders duration badge at header"
    );
    assert!(
        view.read_with(vtc, |v, _| {
            v.duration_tracker
                .badge_text(&tool_track_key(&tool_key), monotonic_ms())
                .is_some()
                && v.duration_tracker
                    .badge_text(&thinking_track_key(thinking_id), monotonic_ms())
                    .is_some()
        }),
        "tracker carries start timestamps for live bash and thinking items"
    );
}

#[gpui::test]
fn duration_badge_thinking_timer_in_parens_before_chevron(cx: &mut TestAppContext) {
    let (chat, _hist_key, _hist_anchor) = build_hist_chat();
    let (view, vtc) = mount_view(cx, chat);
    view.update(vtc, |v, cx| {
        v.dispatch(Message::ReplyStarted, cx);
        v.dispatch(
            Message::ReplyReasoning {
                delta: "thinking with timer".to_string(),
            },
            cx,
        );
    });
    vtc.run_until_parked();
    let thinking_id = view.read_with(vtc, |v, _| {
        v.state
            .streaming
            .as_ref()
            .and_then(|r| {
                crate::tool_blocks::live::build_live_turn_blocks(r)
                    .into_iter()
                    .find_map(|b| match b {
                        TurnBlock::Thinking { message_id, .. } => Some(message_id),
                        _ => None,
                    })
            })
            .expect("live thinking block")
    });
    let badge_text = view.update(vtc, |_v, _cx| {
        let mut dt = crate::duration_badge::DurationTracker::new();
        let key = thinking_track_key(thinking_id);
        dt.observe_items(&[(key.clone(), true)], 1_000);
        dt.observe_items(&[(key.clone(), true)], 28_000);
        dt.badge_text(&key, 28_000)
    });
    assert_eq!(
        badge_text.as_deref(),
        Some("(27s)"),
        "timer text is parenthesized"
    );

    draw_now(vtc);
    let badge = vtc
        .debug_bounds(sel(&format!("duration-badge-thinking-{thinking_id}")))
        .expect("thinking duration badge bounds");
    let chevron = vtc
        .debug_bounds(sel(&format!("thinking-chevron-{thinking_id}")))
        .expect("thinking chevron bounds");
    let badge_right = badge.origin.x + badge.size.width;
    assert!(
        badge_right <= chevron.origin.x,
        "thinking time in parens must sit BEFORE expand arrow `>` (badge_right={badge_right:?}, chevron_left={:?})",
        chevron.origin.x
    );
}
