use super::*;
use tessari_chat_types::{ChatId, MessageId};

fn make(role: Role, content: &str) -> ChatMessage {
    ChatMessage::new(
        MessageId::new(),
        ChatId::new(),
        role,
        content.to_string(),
        std::time::SystemTime::now(),
    )
    .expect("valid message")
}

fn roles(wire: &[WireMessage]) -> Vec<&str> {
    wire.iter().map(|m| m.role.as_str()).collect()
}

#[test]
fn test_legacy_array_tool_turn_binds_results_by_tool_call_id() {
    let messages = vec![
        make(Role::User, "read the file"),
        make(
            Role::Assistant,
            "\u{2692} [{\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\\\"a.txt\\\"}\"}]",
        ),
        make(Role::System, "[tool read_file a.txt] file body here"),
        make(Role::Assistant, "done"),
    ];

    let wire = build_wire_messages(&messages);

    assert_eq!(roles(&wire), ["user", "assistant", "tool", "assistant"]);
    let calls = wire[1].tool_calls.as_ref().expect("assistant tool_calls");
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].id, "call_1_0");
    assert_eq!(calls[0].kind, "function");
    assert_eq!(calls[0].function.name, "read_file");
    assert_eq!(wire[1].content, None);
    assert_eq!(wire[2].tool_call_id.as_deref(), Some("call_1_0"));
    assert_eq!(wire[2].content.as_deref(), Some("file body here"));
}

#[test]
fn test_preamble_stays_on_assistant_tool_calls_turn() {
    let encoded = encode_tool_turn_record(
        "Checking the folder now.",
        &[(
            "call_x".to_string(),
            "list_files".to_string(),
            "{}".to_string(),
        )],
    );
    assert!(encoded.starts_with("\u{2692} "));
    let messages = vec![
        make(Role::User, "what is here?"),
        make(Role::Assistant, &encoded),
        make(Role::System, "[tool list_files] a.txt"),
    ];

    let wire = build_wire_messages(&messages);

    assert_eq!(roles(&wire), ["user", "assistant", "tool"]);
    assert_eq!(wire[1].content.as_deref(), Some("Checking the folder now."));
    let call = &wire[1].tool_calls.as_ref().expect("calls")[0];
    assert_eq!(call.id, "call_x");
    assert_eq!(wire[2].tool_call_id.as_deref(), Some("call_x"));
}

#[test]
fn test_orphaned_tool_calls_get_synthetic_results_before_next_user_turn() {
    let messages = vec![
        make(Role::User, "first"),
        make(
            Role::Assistant,
            "\u{2692} [{\"id\":\"c0\",\"name\":\"read_file\",\"arguments\":\"{}\"},{\"id\":\"c1\",\"name\":\"list_files\",\"arguments\":\"{}\"}]",
        ),
        make(Role::System, "[tool read_file a.txt] only first result"),
        make(Role::System, "a late note between turns"),
        make(Role::User, "next question"),
    ];

    let wire = build_wire_messages(&messages);

    assert_eq!(
        roles(&wire),
        ["user", "assistant", "tool", "tool", "user", "user"]
    );
    assert_eq!(wire[2].tool_call_id.as_deref(), Some("c0"));
    assert_eq!(wire[3].tool_call_id.as_deref(), Some("c1"));
    assert!(wire[3].content.is_some());
    assert!(wire[4]
        .content
        .as_deref()
        .expect("note text")
        .contains("a late note"));
    assert_eq!(wire[5].content.as_deref(), Some("next question"));
}

#[test]
fn test_late_system_messages_become_user_in_place_not_hoisted() {
    let messages = vec![
        make(Role::System, "base rules"),
        make(Role::User, "hi"),
        make(Role::System, "skills note"),
        make(Role::Assistant, "hello"),
        make(Role::System, "[tool read_file a.txt] orphan legacy output"),
    ];

    let wire = build_wire_messages(&messages);

    assert_eq!(
        roles(&wire),
        ["system", "user", "user", "assistant", "user"]
    );
    assert_eq!(wire[0].content.as_deref(), Some("base rules"));
    assert_eq!(wire[2].content.as_deref(), Some("skills note"));
    assert_eq!(
        wire[4].content.as_deref(),
        Some("[tool read_file a.txt] orphan legacy output")
    );
}

#[test]
fn test_leading_system_messages_merge_into_one_leading_block() {
    let messages = vec![
        make(Role::System, "user system"),
        make(Role::System, "agent system"),
        make(Role::User, "task"),
    ];

    let wire = build_wire_messages(&messages);

    assert_eq!(roles(&wire), ["system", "user"]);
    let sys = wire[0].content.as_deref().expect("system text");
    assert!(sys.contains("user system") && sys.contains("agent system"));
}

#[test]
fn test_wire_arguments_are_always_valid_json_object_strings() {
    for raw in [
        "",
        "   ",
        r#"{"path":"a.txt"}"#,
        "not json",
        "[1,2]",
        r#""plain""#,
    ] {
        let row = format!(
            "\u{2692} [{}]",
            serde_json::json!({"name": "f", "arguments": raw})
        );
        let wire = build_wire_messages(&[
            make(Role::User, "go"),
            make(Role::Assistant, &row),
            make(Role::System, "[tool f] ok"),
        ]);
        let args_str = &wire[1].tool_calls.as_ref().expect("calls")[0]
            .function
            .arguments;
        let parsed: serde_json::Value =
            serde_json::from_str(args_str).expect("arguments must parse as JSON");
        assert!(
            parsed.is_object(),
            "arguments must be a JSON object for input {raw:?}, got {args_str}"
        );
    }
}

#[test]
fn wire_arguments_preserve_model_parameter_order_verbatim() {
    let row = encode_tool_turn_record(
        "",
        &[
            (
                "c_w".to_string(),
                "write".to_string(),
                r#"{"file_path":"a.py","content":"print(1)"}"#.to_string(),
            ),
            (
                "c_b".to_string(),
                "bash".to_string(),
                r#"{"description":"List files","command":"ls"}"#.to_string(),
            ),
        ],
    );
    let wire = build_wire_messages(&[
        make(Role::User, "write then list"),
        make(Role::Assistant, &row),
        make(Role::System, "[tool write a.py] ok"),
        make(Role::System, "[tool bash List files] ok"),
    ]);
    let calls = wire[1].tool_calls.as_ref().expect("tool_calls");
    assert_eq!(calls.len(), 2);
    assert_eq!(
        calls[0].function.arguments, r#"{"file_path":"a.py","content":"print(1)"}"#,
        "write arguments must keep file_path before content on wire history replay"
    );
    assert_eq!(
        calls[1].function.arguments, r#"{"description":"List files","command":"ls"}"#,
        "bash arguments must keep description before command on wire history replay"
    );
}

#[test]
fn test_empty_tool_output_gets_placeholder_and_bracket_target_keeps_output() {
    let wire = build_wire_messages(&[
        make(Role::User, "run"),
        make(
            Role::Assistant,
            "\u{2692} [{\"name\":\"run_command\",\"arguments\":\"{}\"}]",
        ),
        make(Role::System, "[tool run_command] "),
    ]);
    assert_eq!(wire[2].content.as_deref(), Some("(no tool output)"));

    let wire2 = build_wire_messages(&[
        make(Role::User, "run"),
        make(
            Role::Assistant,
            "\u{2692} [{\"name\":\"run_command\",\"arguments\":\"{}\"}]",
        ),
        make(
            Role::System,
            "[tool run_command echo \"] \" x] actual output\nline2",
        ),
    ]);
    assert_eq!(wire2[2].content.as_deref(), Some("actual output\nline2"));
}

#[test]
fn test_swapped_results_of_different_tools_reorder_to_match_their_calls() {
    let messages = vec![
        make(Role::User, "read both"),
        make(
            Role::Assistant,
            "\u{2692} [{\"id\":\"c_read\",\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\\\"a.txt\\\"}\"},{\"id\":\"c_list\",\"name\":\"list_files\",\"arguments\":\"{}\"}]",
        ),
        make(Role::System, "[tool list_files] LIST_RESULT"),
        make(Role::System, "[tool read_file a.txt] READ_RESULT"),
    ];
    let wire = build_wire_messages(&messages);
    assert_eq!(roles(&wire), ["user", "assistant", "tool", "tool"]);
    assert_eq!(wire[2].tool_call_id.as_deref(), Some("c_read"));
    assert_eq!(wire[2].content.as_deref(), Some("READ_RESULT"));
    assert_eq!(wire[3].tool_call_id.as_deref(), Some("c_list"));
    assert_eq!(wire[3].content.as_deref(), Some("LIST_RESULT"));
}

#[test]
fn assistant_reasoning_content_reaches_wire_for_plain_and_tool_turns_only() {
    let turn = encode_tool_turn_record(
        "Let me check",
        &[(
            "c1".to_string(),
            "read".to_string(),
            r#"{"file_path":"a.txt"}"#.to_string(),
        )],
    );
    let messages = vec![
        make(Role::User, "question").with_reasoning("user must not leak reasoning"),
        make(Role::Assistant, &turn).with_reasoning("reasoning on tool turn"),
        make(Role::System, "[tool read a.txt] body"),
        make(Role::Assistant, "final answer").with_reasoning("final thinking"),
    ];
    let wire = build_wire_messages(&messages);
    assert_eq!(wire[0].role, "user");
    assert_eq!(
        wire[0].reasoning_content, None,
        "user row never gets reasoning_content"
    );
    assert_eq!(wire[1].role, "assistant");
    assert_eq!(
        wire[1].reasoning_content.as_deref(),
        Some("reasoning on tool turn")
    );
    assert_eq!(wire[2].role, "tool");
    assert_eq!(
        wire[2].reasoning_content, None,
        "tool result never gets reasoning_content"
    );
    let last = wire.last().expect("final assistant row");
    assert_eq!(last.reasoning_content.as_deref(), Some("final thinking"));
    let json = serde_json::to_string(&wire[1]).expect("serialize");
    assert!(
        json.contains("\"reasoning_content\":\"reasoning on tool turn\""),
        "{json}"
    );
    let sys_json = serde_json::to_string(&wire[0]).expect("serialize user");
    assert!(
        !sys_json.contains("reasoning_content"),
        "skip when None: {sys_json}"
    );
}

#[test]
fn decode_tool_turn_record_round_trips_preamble_ids_and_argument_order() {
    let calls = vec![
        (
            "call_1".to_string(),
            "write".to_string(),
            r#"{"file_path":"a.py","content":"print(1)"}"#.to_string(),
        ),
        (
            "call_2".to_string(),
            "bash".to_string(),
            r#"{"description":"List files","command":"ls"}"#.to_string(),
        ),
    ];
    let encoded = encode_tool_turn_record("I'll create a.py and list files.", &calls);
    let (preamble, decoded) = decode_tool_turn_record(&encoded).expect("decodable turn");
    assert_eq!(preamble, "I'll create a.py and list files.");
    assert_eq!(decoded.len(), 2);
    assert_eq!(decoded[0].id.as_deref(), Some("call_1"));
    assert_eq!(decoded[0].name, "write");
    assert_eq!(
        decoded[0].arguments, r#"{"file_path":"a.py","content":"print(1)"}"#,
        "arguments keep file_path before content verbatim"
    );
    assert_eq!(decoded[1].name, "bash");
    assert_eq!(
        decoded[1].arguments, r#"{"description":"List files","command":"ls"}"#,
        "arguments keep description before command verbatim"
    );
}

#[test]
fn read_image_tool_result_serializes_multimodal_content_array_on_wire() {
    let dir = std::env::temp_dir().join(format!("wire-img-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir image dir");
    let mut png = vec![137u8, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13];
    png.extend_from_slice(b"IHDR");
    png.extend_from_slice(&12u32.to_be_bytes());
    png.extend_from_slice(&5u32.to_be_bytes());
    png.extend_from_slice(&[0, 0, 0, 0]);
    std::fs::write(dir.join("pic.png"), &png).expect("write png");
    let roots = [dir.canonicalize().expect("canon")];
    let route = crate::tools::ImageRouteInfo {
        model_label: "vision".to_string(),
        supports_images: true,
    };
    let envelope = crate::tools::execute_tool_session(
        "read_image",
        r#"{"file_path":"pic.png"}"#,
        Some(roots[0].to_string_lossy().as_ref()),
        &[],
        &crate::tools::ToolSessionContext {
            ui_panel_port: None,
            ui_owner_chat_id: None,
            owner: Some("wire-img-test"),
            image_route: Some(route),
            goal_authority: crate::tools::GoalAuthority::DirectHuman,
            goal_store: crate::tools::shared_goal_store(),
            cancel: None,
        },
    )
    .result
    .expect("read_image produces envelope");

    let turn = encode_tool_turn_record(
        "",
        &[(
            "call_img".to_string(),
            "read_image".to_string(),
            r#"{"file_path":"pic.png"}"#.to_string(),
        )],
    );
    let stored_result = format!("[tool read_image pic.png] {envelope}");
    let msgs = vec![
        make(Role::User, "look at pic.png"),
        make(Role::Assistant, &turn),
        make(Role::System, &stored_result),
        make(Role::Assistant, "It is an image."),
    ];
    let wire = build_wire_messages(&msgs);
    let tool_msg = wire
        .iter()
        .find(|m| m.role == "tool")
        .expect("tool wire message present");
    assert_eq!(
        tool_msg.content.as_deref(),
        Some(envelope.as_str()),
        "stored model-visible content stays text envelope (no base64 in DB/string field)"
    );
    let json = serde_json::to_value(&wire).expect("serialize wire");
    let tool_json = json
        .as_array()
        .expect("wire array")
        .iter()
        .find(|m| m["role"] == "tool")
        .expect("tool json");
    let content = tool_json["content"]
        .as_array()
        .expect("image tool result content must serialize as array of content parts");
    assert_eq!(content.len(), 2, "text + image_url parts: {content:?}");
    assert_eq!(content[0]["type"], "text");
    assert_eq!(content[0]["text"], envelope.as_str());
    assert_eq!(content[1]["type"], "image_url");
    assert_eq!(
        content[1]["image_url"]["url"],
        "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAwAAAAFAAAAAA=="
    );

    // Ordinary tool output stays plain string content (no content array).
    let bash_turn = encode_tool_turn_record(
        "",
        &[(
            "call_bash".to_string(),
            "bash".to_string(),
            "{}".to_string(),
        )],
    );
    let plain_wire = build_wire_messages(&[
        make(Role::User, "ls"),
        make(Role::Assistant, &bash_turn),
        make(Role::System, "[tool bash ls] ok"),
    ]);
    let plain_json = serde_json::to_value(&plain_wire).expect("serialize plain wire");
    let plain_tool = plain_json
        .as_array()
        .expect("plain array")
        .iter()
        .find(|m| m["role"] == "tool")
        .expect("plain tool");
    assert_eq!(plain_tool["content"], "ok");
    assert_eq!(plain_tool["tool_call_id"], "call_bash");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn decode_tool_turn_record_handles_legacy_array_and_rejects_non_records() {
    let legacy = encode_tool_turn_record(
        "",
        &[("".to_string(), "read".to_string(), "{}".to_string())],
    );
    let (preamble, calls) = decode_tool_turn_record(&legacy).expect("legacy array decodes");
    assert_eq!(preamble, "");
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].id, None);
    assert_eq!(calls[0].name, "read");
    assert_eq!(calls[0].arguments, "{}");

    assert_eq!(decode_tool_turn_record("plain assistant text"), None);
    assert_eq!(decode_tool_turn_record("\u{2692} not json"), None);
}

#[test]
fn wire_tool_call_ids_stay_unique_across_turns_when_model_reuses_ids() {
    let turn1 = encode_tool_turn_record(
        "",
        &[(
            "dup_id".to_string(),
            "glob".to_string(),
            "{\"pattern\":\"*\"}".to_string(),
        )],
    );
    let turn2 = encode_tool_turn_record(
        "",
        &[(
            "dup_id".to_string(),
            "glob".to_string(),
            "{\"pattern\":\"*.rs\"}".to_string(),
        )],
    );
    let messages = vec![
        make(Role::User, "start"),
        make(Role::Assistant, &turn1),
        make(Role::System, "[tool glob a.rs] first.rs"),
        make(Role::Assistant, &turn2),
        make(Role::System, "[tool glob b.rs] second.rs"),
    ];
    let wire = build_wire_messages(&messages);
    let turn_a = &wire[1].tool_calls.as_ref().expect("turn 1 calls")[0];
    let turn_b = &wire[3].tool_calls.as_ref().expect("turn 2 calls")[0];
    assert_eq!(turn_a.id, "dup_id", "first occurrence keeps original id");
    assert_ne!(
        turn_b.id, turn_a.id,
        "second turn must not reuse duplicate wire id"
    );
    assert_eq!(wire[2].tool_call_id.as_deref(), Some(turn_a.id.as_str()));
    assert_eq!(wire[4].tool_call_id.as_deref(), Some(turn_b.id.as_str()));
    assert_eq!(wire[4].content, Some("second.rs".to_string()));
}
