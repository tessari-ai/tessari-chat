//! Tests for `ChatMode` built-in system prompt selection (`C20`).

use tessari_chat_core::chats::ChatMode;
use tessari_chat_infrastructure::tools::DSH_TOOL_SECTIONS;
use tessari_chat_ui::{AppSettings, ComposerMode};

use super::chat_mode_prompt::{
    builtin_turn_prompt_blocks, standing_system_texts, tool_info_system_prompt,
};
use crate::hook_test_support::{
    build_store, open_storage, run_turn, text_turn, RecordingEngine, TempDir,
};

const BUILTIN_MARKERS: [&str; 4] = [
    "Do the task in the user's latest message",
    "Inspect files with glob, grep and read",
    "Never end a turn right after a tool result",
    "Call draw_table for tables",
];
const USER_PROMPT: &str = "USER_SETTINGS_PROMPT_MARKER_QQ7 Keep answers in haiku.";
const WD: &str = "/tmp/chat-mode-prompt-wd";

fn joined_texts(texts: &[String]) -> String {
    texts.join("\n\n")
}

#[test]
fn chat_mode_prompt_pure_chat_omits_builtin_keeps_tool_info_and_user_prompt() {
    for mode in [
        ComposerMode::ChatOnly,
        ComposerMode::ReadOnly,
        ComposerMode::AskFirst,
        ComposerMode::Auto,
    ] {
        let chat_texts = standing_system_texts(ChatMode::Chat, mode, Some(WD), USER_PROMPT);
        let chat_joined = joined_texts(&chat_texts);
        for marker in BUILTIN_MARKERS {
            assert!(
                !chat_joined.contains(marker),
                "Chat mode leaked built-in agent prompt marker {marker:?} in {mode:?}"
            );
        }
        assert!(
            chat_joined.contains(USER_PROMPT)
                && chat_joined.contains("Additional user instructions:"),
            "Chat mode dropped Settings user system prompt in {mode:?}: {chat_joined}"
        );

        // Tool info availability matches existing ComposerMode policy in both ChatMode values.
        let coding_texts = standing_system_texts(ChatMode::Coding, mode, Some(WD), USER_PROMPT);
        let coding_joined = joined_texts(&coding_texts);
        for section in DSH_TOOL_SECTIONS {
            assert_eq!(
                chat_joined.contains(*section),
                coding_joined.contains(section),
                "DSH tool prompt section availability differs between Chat and Coding in {mode:?}: {section:?}"
            );
        }
        if mode != ComposerMode::ChatOnly {
            assert!(
                chat_joined.contains(DSH_TOOL_SECTIONS[1]),
                "Chat mode lost DSH tool prompt sections in {mode:?}"
            );
            assert!(
                chat_joined.contains(WD),
                "Chat mode lost working folder context in {mode:?}"
            );
        } else {
            assert!(
                !chat_joined.contains(DSH_TOOL_SECTIONS[1]),
                "ChatOnly policy must not include DSH tool sections"
            );
        }

        // Coding mode keeps the exact built-in agent_system_prompt_for string plus user prompt.
        let expected_builtin = super::agent_system_prompt_for(mode, Some(WD)).unwrap_or_default();
        assert!(
            builtin_turn_prompt_blocks(ChatMode::Coding, mode, Some(WD))
                .iter()
                .any(|b| b == &expected_builtin),
            "Coding mode must include exact agent_system_prompt_for block in {mode:?}"
        );
        assert!(coding_joined.contains(USER_PROMPT));
        assert_eq!(
            coding_joined.contains("Never end a turn right after a tool result"),
            mode != ComposerMode::ChatOnly,
            "agent completion rule presence must match agent_system_prompt_for ChatOnly contract"
        );

        let info = tool_info_system_prompt(mode, Some(WD));
        assert!(!info.is_empty());
    }
}

#[test]
fn chat_mode_prompt_pure_switch_flips_builtin_and_empty_user_prompt_stays_omitted() {
    let seq = [ChatMode::Chat, ChatMode::Coding, ChatMode::Chat];
    for mode in seq {
        let blocks = builtin_turn_prompt_blocks(mode, ComposerMode::Auto, Some(WD));
        let has_builtin = joined_texts(&blocks).contains(BUILTIN_MARKERS[0]);
        assert_eq!(has_builtin, mode == ChatMode::Coding);
        let texts = standing_system_texts(mode, ComposerMode::Auto, Some(WD), "   ");
        let joined = joined_texts(&texts);
        assert!(
            !joined.contains("Additional user instructions:"),
            "blank Settings prompt must not add an empty instructions block"
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn chat_mode_prompt_store_turns_respect_chat_mode_and_persisted_settings_prompt() {
    let dir = TempDir::new("chat-mode-prompt-store");
    let storage = open_storage(&dir.0).await;
    let app_settings = AppSettings {
        system_prompt: USER_PROMPT.to_string(),
        ..Default::default()
    };
    storage
        .settings()
        .set("app_settings", &app_settings)
        .await
        .unwrap_or_else(|e| panic!("seed app_settings: {e}"));

    let engine = RecordingEngine::new(vec![text_turn("ok answer")]);
    let store = build_store(&dir.0, &storage, engine.clone());

    // New chat defaults to ChatMode::Chat; first turn must omit built-in prompt but send user + tool info.
    let chat = storage
        .chats()
        .create_chat(Some("chat mode prompt tdd".to_string()), None)
        .await
        .unwrap_or_else(|e| panic!("create chat: {e}"));
    assert_eq!(chat.chat_mode(), ChatMode::Chat);
    let chat_id = chat.id();

    let n0 = engine.requests().len();
    run_turn(&store, chat_id, "first turn question", ComposerMode::Auto).await;
    let reqs1 = engine.requests();
    let last1 = reqs1
        .last()
        .unwrap_or_else(|| panic!("engine received no request"))
        .clone();
    let wire1: String = last1
        .iter()
        .map(|(_, c)| c.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(reqs1.len() > n0);
    assert!(
        !wire1.contains(BUILTIN_MARKERS[0]),
        "new Chat chat first turn sent built-in agent prompt"
    );
    assert!(
        wire1.contains(USER_PROMPT),
        "Chat first turn dropped Settings user prompt"
    );
    assert!(
        wire1.contains(DSH_TOOL_SECTIONS[1]),
        "Chat first turn dropped DSH tool prompt info"
    );

    // Existing chat switched to Coding: next turn sends built-in + user + tool info.
    storage
        .chats()
        .set_chat_mode(chat_id, ChatMode::Coding)
        .await
        .unwrap_or_else(|e| panic!("set Coding: {e}"));
    run_turn(&store, chat_id, "second turn question", ComposerMode::Auto).await;
    let reqs2 = engine.requests();
    let last2 = reqs2
        .last()
        .unwrap_or_else(|| panic!("no request turn 2"))
        .clone();
    let wire2: String = last2
        .iter()
        .map(|(_, c)| c.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        wire2.contains(BUILTIN_MARKERS[0]),
        "Coding turn did not send built-in agent prompt"
    );
    assert!(
        wire2.contains(USER_PROMPT),
        "Coding turn dropped Settings user prompt"
    );
    assert!(
        wire2.contains(DSH_TOOL_SECTIONS[1]),
        "Coding turn dropped DSH tool info"
    );

    // Switch back to Chat: next turn omits built-in again, still sends user + tool info.
    storage
        .chats()
        .set_chat_mode(chat_id, ChatMode::Chat)
        .await
        .unwrap_or_else(|e| panic!("set Chat: {e}"));
    run_turn(&store, chat_id, "third turn question", ComposerMode::Auto).await;
    let reqs3 = engine.requests();
    let last3 = reqs3
        .last()
        .unwrap_or_else(|| panic!("no request turn 3"))
        .clone();
    let wire3: String = last3
        .iter()
        .map(|(_, c)| c.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        !wire3.contains(BUILTIN_MARKERS[0]),
        "mode flip back to Chat kept built-in prompt"
    );
    assert!(wire3.contains(USER_PROMPT));
    assert!(wire3.contains(DSH_TOOL_SECTIONS[1]));

    // New chat pre-set to Coding before first turn (mirrors begin_turn persisting pending_chat_mode first).
    let chat2 = storage
        .chats()
        .create_chat(Some("new coding chat".to_string()), None)
        .await
        .unwrap_or_else(|e| panic!("create chat2: {e}"));
    storage
        .chats()
        .set_chat_mode(chat2.id(), ChatMode::Coding)
        .await
        .unwrap_or_else(|e| panic!("pre-set Coding: {e}"));
    let n_before = engine.requests().len();
    run_turn(
        &store,
        chat2.id(),
        "new coding first turn",
        ComposerMode::Auto,
    )
    .await;
    let reqs4 = engine.requests();
    assert!(reqs4.len() > n_before);
    let first_coding_wire: String = reqs4[n_before]
        .iter()
        .map(|(_, c)| c.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(first_coding_wire.contains(BUILTIN_MARKERS[0]));
    assert!(first_coding_wire.contains(USER_PROMPT));
}
