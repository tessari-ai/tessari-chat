//! Unit tests for user-attachment wire projection (OpenAI + Anthropic bodies).

use std::collections::BTreeMap;

use serde_json::Value;
use tessari_chat_core::chats::{ChatMessage, Role};
use tessari_chat_core::engines::{ChatRequest, PreparedAttachment};
use tessari_chat_types::{ChatId, EngineId, MessageId};

use super::super::cloud_anthropic::build_anthropic_body_json;
use super::super::openai::fold_system_messages_with_attachments;
use super::super::wire_history::encode_tool_turn_record;

fn msg(role: Role, content: &str) -> ChatMessage {
    ChatMessage::new(
        MessageId::new(),
        ChatId::new(),
        role,
        content,
        std::time::SystemTime::now(),
    )
    .unwrap_or_else(|e| panic!("msg: {e}"))
}

fn png_image_attachment(path: &str) -> PreparedAttachment {
    PreparedAttachment {
        path: path.to_string(),
        image_data_url: Some("data:image/png;base64,AAAABBBB".to_string()),
        mime_type: Some("image/png".to_string()),
        text_content: None,
        detail: "image/png image, 32x16 px, 28 bytes".to_string(),
    }
}

fn request_with(
    messages: Vec<ChatMessage>,
    prepared: BTreeMap<String, PreparedAttachment>,
) -> ChatRequest {
    ChatRequest::new(ChatId::new(), EngineId::new("cloud"), messages, "vision-m")
        .unwrap_or_else(|e| panic!("req: {e}"))
        .with_prepared_attachments(prepared)
}

fn anth_body_json(
    messages: Vec<ChatMessage>,
    prepared: BTreeMap<String, PreparedAttachment>,
    vision: bool,
) -> Value {
    let req = request_with(messages, prepared);
    let bytes = build_anthropic_body_json(&req, "claude-test", None, vision)
        .unwrap_or_else(|e| panic!("anth body: {e}"));
    serde_json::from_slice(&bytes).unwrap_or_else(|e| panic!("anth json: {e}"))
}

#[test]
fn test_wire_user_image_on_vision_route_emits_image_url_part() {
    let user = msg(Role::User, "What is on this screenshot?")
        .with_attachments(vec!["/tmp/pic.png".to_string()]);
    let mut prepared = BTreeMap::new();
    prepared.insert(
        "/tmp/pic.png".to_string(),
        png_image_attachment("/tmp/pic.png"),
    );

    let wires = fold_system_messages_with_attachments(&[user], &prepared, true);

    let u = wires
        .iter()
        .find(|w| w.role == "user")
        .unwrap_or_else(|| panic!("user wire missing: {wires:?}"));
    let parts = u
        .content_parts
        .as_ref()
        .unwrap_or_else(|| panic!("expected content_parts, got {u:?}"));
    let has_img = parts.iter().any(|p| matches!(p, super::super::wire_history::WireContentPart::ImageUrl { image_url } if image_url.url == "data:image/png;base64,AAAABBBB"));
    assert!(has_img, "expected image_url data URL part in {parts:?}");
}

#[test]
fn test_wire_image_only_placeholder_text_still_emits_image_part() {
    let user =
        msg(Role::User, "[attached files]").with_attachments(vec!["/tmp/only.png".to_string()]);
    let mut prepared = BTreeMap::new();
    prepared.insert(
        "/tmp/only.png".to_string(),
        png_image_attachment("/tmp/only.png"),
    );

    let wires = fold_system_messages_with_attachments(&[user], &prepared, true);

    assert!(
        wires
            .iter()
            .any(|w| w.role == "user" && w.content_parts.as_ref().is_some_and(|p| !p.is_empty())),
        "empty-text image-only message must still produce a non-empty user wire message: {wires:?}"
    );
}

#[test]
fn test_wire_user_image_on_text_only_route_omits_pixels_and_keeps_path_manifest() {
    let user = msg(Role::User, "see file").with_attachments(vec!["/tmp/pic.png".to_string()]);
    let mut prepared = BTreeMap::new();
    prepared.insert(
        "/tmp/pic.png".to_string(),
        png_image_attachment("/tmp/pic.png"),
    );

    let wires = fold_system_messages_with_attachments(&[user], &prepared, false);

    let serialized = serde_json::to_string(&wires).unwrap_or_default();
    assert!(
        !serialized.contains("image_url"),
        "text-only route must not receive image_url: {serialized}"
    );
    assert!(
        !serialized.contains("AAAABBBB"),
        "base64 pixels leaked to text-only route"
    );
    assert!(
        serialized.contains("/tmp/pic.png"),
        "attachment path manifest missing: {serialized}"
    );
    assert!(
        serialized.contains("see file"),
        "user text preserved: {serialized}"
    );
}

#[test]
fn test_wire_text_file_attachment_inlines_text_with_path_label() {
    let user =
        msg(Role::User, "[attached files]").with_attachments(vec!["/tmp/notes.txt".to_string()]);
    let mut prepared = BTreeMap::new();
    prepared.insert(
        "/tmp/notes.txt".to_string(),
        PreparedAttachment {
            path: "/tmp/notes.txt".to_string(),
            image_data_url: None,
            mime_type: None,
            text_content: Some("INLINE_TEXT_MARKER_555".to_string()),
            detail: "text/plain, 20 bytes".to_string(),
        },
    );

    let wires = fold_system_messages_with_attachments(&[user], &prepared, false);

    assert_eq!(
        wires.len(),
        1,
        "one user wire message emitted even with empty draft text"
    );
    let serialized = serde_json::to_string(&wires[0]).unwrap_or_default();
    assert!(
        serialized.contains("INLINE_TEXT_MARKER_555"),
        "inline text missing: {serialized}"
    );
    assert!(
        serialized.contains("/tmp/notes.txt"),
        "file path label missing: {serialized}"
    );
}

#[test]
fn test_anthropic_user_image_serializes_base64_image_block_on_vision_route() {
    let user = msg(Role::User, "Look").with_attachments(vec!["/tmp/pic.png".to_string()]);
    let mut prepared = BTreeMap::new();
    prepared.insert(
        "/tmp/pic.png".to_string(),
        png_image_attachment("/tmp/pic.png"),
    );

    let body = anth_body_json(vec![user], prepared, true);

    let msgs = body
        .get("messages")
        .and_then(Value::as_array)
        .unwrap_or_else(|| panic!("messages: {body}"));
    let blocks: Vec<&Value> = msgs
        .iter()
        .filter(|m| m.get("role").and_then(Value::as_str) == Some("user"))
        .flat_map(|m| {
            m.get("content")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
        })
        .collect();
    let img = blocks
        .iter()
        .find(|b| b.get("type").and_then(Value::as_str) == Some("image"));
    let img = img.unwrap_or_else(|| panic!("Anthropic user image block missing: {body}"));
    assert_eq!(
        img.pointer("/source/type").and_then(Value::as_str),
        Some("base64")
    );
    assert_eq!(
        img.pointer("/source/media_type").and_then(Value::as_str),
        Some("image/png")
    );
    assert_eq!(
        img.pointer("/source/data").and_then(Value::as_str),
        Some("AAAABBBB"),
        "source.data must be raw base64 without data: prefix"
    );
}

#[test]
fn test_anthropic_text_only_route_omits_image_block() {
    let user = msg(Role::User, "Look").with_attachments(vec!["/tmp/pic.png".to_string()]);
    let mut prepared = BTreeMap::new();
    prepared.insert(
        "/tmp/pic.png".to_string(),
        png_image_attachment("/tmp/pic.png"),
    );

    let body = anth_body_json(vec![user], prepared, false);
    let raw = serde_json::to_string(&body).unwrap_or_default();

    assert!(
        !raw.contains(r#""type":"image""#),
        "text-only Anthropic route must not get image block: {raw}"
    );
    assert!(
        raw.contains("/tmp/pic.png"),
        "path manifest present on text-only route: {raw}"
    );
}

#[test]
fn test_anthropic_tool_result_image_and_merged_user_ordering_follow_anthropic_contract() {
    let dir = std::env::temp_dir().join(format!("tessari-anth-proj-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap_or_else(|e| panic!("mkdir: {e}"));
    let img_path = dir.join("img.png");
    let mut png = vec![137u8, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13];
    png.extend_from_slice(b"IHDR");
    png.extend_from_slice(&32u32.to_be_bytes());
    png.extend_from_slice(&16u32.to_be_bytes());
    png.extend_from_slice(&[0, 0, 0, 0]);
    std::fs::write(&img_path, &png).unwrap_or_else(|e| panic!("write png: {e}"));

    let dir_str = dir.to_string_lossy().into_owned();
    let goal_store = crate::tools::shared_goal_store();
    let ctx = crate::tools::ToolSessionContext {
        ui_panel_port: None,
        ui_owner_chat_id: None,
        owner: None,
        image_route: Some(crate::tools::ImageRouteInfo {
            model_label: "test-vision".to_string(),
            supports_images: true,
        }),
        goal_authority: crate::tools::GoalAuthority::DirectHuman,
        goal_store,
        cancel: None,
    };
    let args = serde_json::json!({"file_path": "img.png"});
    let envelope = crate::tools::execute_tool_session(
        "read_image",
        &args.to_string(),
        Some(&dir_str),
        &[],
        &ctx,
    )
    .result;
    let envelope = envelope.unwrap_or_else(|e| panic!("read_image tool failed: {e}"));

    let call_id = "call_anth_img_1".to_string();
    let turn = encode_tool_turn_record(
        "",
        &[(call_id.clone(), "read_image".to_string(), args.to_string())],
    );
    let assistant = msg(Role::Assistant, &turn);
    let tool_result_row = msg(
        Role::System,
        &format!("[tool read_image img.png] {envelope}"),
    );
    let user = msg(Role::User, "Follow-up question")
        .with_attachments(vec![img_path.to_string_lossy().into_owned()]);

    let mut prepared = BTreeMap::new();
    prepared.insert(
        img_path.to_string_lossy().into_owned(),
        png_image_attachment(&img_path.to_string_lossy()),
    );

    let first_user = msg(Role::User, "Initial question");
    let body = anth_body_json(
        vec![first_user, assistant, tool_result_row, user],
        prepared,
        true,
    );
    let _ = std::fs::remove_dir_all(&dir);

    let msgs = body
        .get("messages")
        .and_then(Value::as_array)
        .unwrap_or_else(|| panic!("messages: {body}"));
    let last_user = msgs
        .iter()
        .rev()
        .find(|m| m.get("role").and_then(Value::as_str) == Some("user"))
        .unwrap_or_else(|| panic!("merged user message missing: {body}"));
    let blocks = last_user
        .get("content")
        .and_then(Value::as_array)
        .unwrap_or_else(|| panic!("blocks: {last_user}"));
    assert_eq!(
        blocks.first().and_then(|b| b.get("type")).and_then(Value::as_str),
        Some("tool_result"),
        "Anthropic requires tool_result blocks before other user blocks in merged user message: {blocks:?}"
    );
    let tr = &blocks[0];
    let tr_content = tr.get("content");
    let tr_blocks: Vec<&Value> = tr_content
        .and_then(Value::as_array)
        .map(|a| a.iter().collect())
        .unwrap_or_default();
    assert!(
        tr_blocks
            .iter()
            .any(|b| b.get("type").and_then(Value::as_str) == Some("image")),
        "read_image pixels must reach Anthropic tool_result content blocks: {tr}"
    );
}
