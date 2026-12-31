//! C06 GPUI window test: skill/ref rows render one summary line with no body in any expansion state.

use gpui::{TestAppContext, VisualTestContext};
use std::time::SystemTime;
use tessari_chat_core::chats::{Chat, ChatMessage, Role};
use tessari_chat_types::{ChatId, MessageId};

use super::w4_tool_test_support::{draw_now, mount_chat, sel};
use super::RootView;
use crate::tool_blocks::{build_turn_blocks, TurnBlock};

fn build_skill_fixture() -> (Chat, String, String, String, tessari_chat_types::MessageId) {
    let chat_id = ChatId::new();
    let now = SystemTime::now();
    let turn = format!(
        "\u{2692} {}",
        serde_json::json!({
            "content": "Loading skills and file",
            "calls": [
                {"id": "s1", "name": "skill", "arguments": "{\"name\":\"bgv-rust-developer\"}"},
                {"id": "s2", "name": "read_skill_ref", "arguments": "{\"skill\":\"bgv-rust-developer\",\"file\":\"references/concurrency-primitives.md\"}"},
                {"id": "r1", "name": "read", "arguments": "{\"file_path\":\"src/lib.rs\"}"}
            ],
        })
    );
    let mk = |role: Role, text: &str| {
        ChatMessage::new(MessageId::new(), chat_id, role, text, now).expect("msg")
    };
    let messages = vec![
        mk(Role::User, "Load rust skill and reference"),
        mk(Role::Assistant, &turn),
        mk(Role::System, "[tool skill bgv-rust-developer] <skill_content name=\"bgv-rust-developer\">\nSKILL_BODY_SENTINEL\n<skill_resources>\nBase directory: /skills/rust\n</skill_resources>\n</skill_content>"),
        mk(Role::System, "[tool read_skill_ref bgv-rust-developer] <skill_resources>\nREF_BODY_SENTINEL\n</skill_resources>"),
        mk(Role::System, "[tool read src/lib.rs] fn main() {}\nfn extra_line() {}"),
    ];
    let chat = Chat::from_parts(
        chat_id,
        "W4 skill fixture".to_string(),
        now,
        now,
        messages,
        None,
        None,
    );
    let group = build_turn_blocks(chat.messages())
        .into_iter()
        .find_map(|b| match b {
            TurnBlock::ToolGroup(g) => Some(g),
            _ => None,
        })
        .expect("one tool group in fixture");
    assert_eq!(group.calls.len(), 3);
    (
        chat,
        group.calls[0].key.clone(),
        group.calls[1].key.clone(),
        group.calls[2].key.clone(),
        group.anchor,
    )
}

#[gpui::test]
fn skill_tool_block_summary_only_window_no_body_any_state(cx: &mut TestAppContext) {
    let (chat, skill_key, ref_key, read_key, group_anchor) = build_skill_fixture();
    let (view, vtc): (gpui::Entity<RootView>, &mut VisualTestContext) = mount_chat(cx, chat);
    view.update(vtc, |v, cx| {
        v.state.tool_group_overrides.insert(group_anchor, true);
        cx.notify();
    });
    vtc.run_until_parked();
    draw_now(vtc);

    assert!(
        vtc.debug_bounds(sel(format!("tool-row-{skill_key}")))
            .is_some(),
        "skill header summary row rendered"
    );
    assert!(
        vtc.debug_bounds(sel(format!("tool-text-preview-{skill_key}")))
            .is_none(),
        "0 skill preview lines when collapsed"
    );

    view.update(vtc, |v, cx| {
        v.state.tool_row_open.insert(skill_key.clone());
        v.state.tool_row_open.insert(ref_key.clone());
        v.state.tool_row_open.insert(read_key.clone());
        cx.notify();
    });
    vtc.run_until_parked();
    draw_now(vtc);

    assert!(
        vtc.debug_bounds(sel(format!("tool-row-{skill_key}")))
            .is_some(),
        "expanded skill header still present"
    );
    assert!(
        vtc.debug_bounds(sel(format!("tool-row-{ref_key}")))
            .is_some(),
        "expanded ref header still present"
    );
    assert!(
        vtc.debug_bounds(sel(format!("tool-expanded-box-{skill_key}")))
            .is_none(),
        "expanded skill row renders NO body box containing <skill_content>"
    );
    assert!(
        vtc.debug_bounds(sel(format!("tool-expanded-box-{ref_key}")))
            .is_none(),
        "expanded read_skill_ref row renders NO body box containing <skill_resources>"
    );
    assert!(
        vtc.debug_bounds(sel(format!("tool-expanded-box-{read_key}")))
            .is_some(),
        "positive control: non-skill read row DOES render expanded body box when open"
    );
}
