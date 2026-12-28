//! Loop integration tests for GOAL-020 Block B (KV-stable tool_search, spill files, AGENTS.md stability).

use std::sync::{Arc, Mutex};

use futures::stream::{self, BoxStream};
use futures::StreamExt;
use tessari_chat_core::chats::ChatMode;
use tessari_chat_core::engines::{ChatRequest, Engine, EngineEvent};
use tessari_chat_storage::Storage;
use tessari_chat_ui::views::ChatStore;
use tessari_chat_ui::ComposerMode;

use crate::hook_test_support::{new_chat_with_dir, text_turn, tool_turn, TempDir};
use crate::stream_error_survival_tests::build_store_with_engine;

struct BRecordingEngine {
    scripts: Mutex<std::collections::VecDeque<Vec<EngineEvent>>>,
    tools: Mutex<Vec<Vec<(String, String)>>>,
    msgs: Mutex<Vec<Vec<(String, String)>>>,
}

impl Engine for BRecordingEngine {
    fn stream_chat(
        &self,
        request: ChatRequest,
    ) -> BoxStream<'_, tessari_chat_core::Result<EngineEvent>> {
        if let Ok(mut t) = self.tools.lock() {
            t.push(
                request
                    .tools
                    .iter()
                    .map(|s| {
                        (
                            s.name.clone(),
                            format!("{}{}", s.description, s.parameters_json),
                        )
                    })
                    .collect(),
            );
        }
        if let Ok(mut m) = self.msgs.lock() {
            m.push(
                request
                    .messages
                    .iter()
                    .map(|msg| (format!("{:?}", msg.role()), msg.content().to_string()))
                    .collect(),
            );
        }
        let next = self
            .scripts
            .lock()
            .ok()
            .and_then(|mut q| q.pop_front())
            .unwrap_or_else(|| text_turn("fallback"));
        Box::pin(stream::iter(next.into_iter().map(Ok)))
    }
}

async fn run_b(
    scripts: Vec<Vec<EngineEvent>>,
    setup: impl FnOnce(&std::path::Path),
    chat_mode: ChatMode,
    composer: ComposerMode,
) -> (
    Vec<String>,
    Vec<Vec<(String, String)>>,
    Vec<Vec<(String, String)>>,
    TempDir,
) {
    let tmp = TempDir::new("turn-b");
    setup(&tmp.0);
    let storage = Storage::in_memory().await.expect("in-memory storage");
    let engine = Arc::new(BRecordingEngine {
        scripts: Mutex::new(scripts.into()),
        tools: Mutex::new(Vec::new()),
        msgs: Mutex::new(Vec::new()),
    });
    let store = build_store_with_engine(&tmp.0, &storage, engine.clone() as Arc<dyn Engine>);
    let mut chat = new_chat_with_dir(&storage, &tmp.0).await;
    if chat_mode != ChatMode::Coding {
        chat = storage
            .chats()
            .set_chat_mode(chat.id(), chat_mode)
            .await
            .expect("set chat mode");
    }
    let mut s = store.stream_reply(
        chat.id(),
        "run block b probe".to_string(),
        Vec::new(),
        composer,
        Default::default(),
        None,
    );
    tokio::time::timeout(std::time::Duration::from_secs(20), async {
        while let Some(ev) = s.next().await {
            ev.expect("stream ok");
        }
    })
    .await
    .expect("turn drains");
    let tools = engine.tools.lock().map(|t| t.clone()).unwrap_or_default();
    let msgs = engine.msgs.lock().map(|m| m.clone()).unwrap_or_default();
    let persisted: Vec<String> = storage
        .chats()
        .get_chat(chat.id())
        .await
        .expect("get chat")
        .messages()
        .iter()
        .map(|m| m.content().to_string())
        .collect();
    (persisted, tools, msgs, tmp)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_tool_search_keeps_tools_identical_and_loaded_tool_callable_with_schema_in_result() {
    let scripts = vec![
        tool_turn("ts1", "tool_search", r#"{"query":"get_goal"}"#),
        tool_turn("gg1", "get_goal", "{}"),
        text_turn("done"),
    ];
    let (persisted, tools, _msgs, _tmp) =
        run_b(scripts, |_| {}, ChatMode::Coding, ComposerMode::Auto).await;
    assert!(
        tools.len() >= 3,
        "expected >=3 model rounds, got {}",
        tools.len()
    );
    assert!(
        !tools[0].iter().any(|(n, _)| n == "get_goal"),
        "precondition: get_goal absent from initial focused tools"
    );
    assert_eq!(
        tools[0], tools[1],
        "tools offered on round 2 must be byte-identical after tool_search (KV prefix)"
    );
    assert_eq!(
        tools[1], tools[2],
        "tools offered on round 3 must stay identical after calling loaded tool"
    );

    let ts_msg = persisted
        .iter()
        .find(|m| m.starts_with("[tool tool_search"))
        .expect("persisted tool_search result");
    let get_goal_spec = tessari_chat_infrastructure::tools::tool_specs()
        .into_iter()
        .find(|s| s.name == "get_goal")
        .expect("get_goal spec");
    assert!(
        ts_msg.contains(&get_goal_spec.parameters_json),
        "tool_search result must include exact parameters_json schema for model: {ts_msg}"
    );
    assert!(
        !persisted
            .iter()
            .any(|m| m.starts_with("[tool get_goal") && m.contains("no such tool")),
        "newly found tool must execute without no-such-tool refusal"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_large_tool_output_middle_recoverable_from_spill_file_in_loop() {
    let scripts = vec![
        tool_turn("rd1", "read", r#"{"file_path":"big.txt","limit":2000}"#),
        text_turn("read done"),
    ];
    let (persisted, _t, _m, _tmp) = run_b(
        scripts,
        |d| {
            let mut s = String::new();
            for i in 0..1500 {
                s.push_str(&format!("row_{i:04}_abcdefghijklmnopq\n"));
            }
            std::fs::write(d.join("big.txt"), s).expect("write big file");
        },
        ChatMode::Coding,
        ComposerMode::Auto,
    )
    .await;

    let tmsg = persisted
        .iter()
        .find(|m| m.starts_with("[tool read"))
        .expect("read tool message");
    assert!(
        tmsg.contains("full output saved to "),
        "oversized loop output must point to spill file: {}",
        &tmsg[..tmsg.len().min(300)]
    );
    let path = tmsg
        .split("full output saved to ")
        .nth(1)
        .and_then(|s| s.split(" (").next())
        .expect("spill path");
    let spilled = std::fs::read_to_string(path).expect("read spill file");
    assert!(
        spilled.contains("row_0750_"),
        "omitted middle row must be present in full spill file"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_coding_project_instructions_loaded_once_per_turn_and_absent_in_chat_mode() {
    let scripts = vec![
        tool_turn(
            "w_ag",
            "write",
            r#"{"file_path":"AGENTS.md","content":"PROJECT_RULE_BETA_999\n"}"#,
        ),
        text_turn("rewrote agents"),
    ];
    let (_p, _t, msgs, _tmp) = run_b(
        scripts,
        |d| {
            std::fs::write(d.join("AGENTS.md"), "PROJECT_RULE_ALPHA_123\n")
                .expect("seed AGENTS.md");
        },
        ChatMode::Coding,
        ComposerMode::Auto,
    )
    .await;

    assert!(msgs.len() >= 2, "expected >=2 rounds");
    let extract_inst = |round: &Vec<(String, String)>| -> Vec<String> {
        round
            .iter()
            .map(|(_, c)| c.clone())
            .filter(|c| c.contains("Project instructions from AGENTS.md"))
            .collect()
    };
    let r1_inst = extract_inst(&msgs[0]);
    let r2_inst = extract_inst(&msgs[1]);
    assert_eq!(
        r1_inst.len(),
        1,
        "Coding mode must include AGENTS.md block in system context: {r1_inst:?}"
    );
    assert!(
        r1_inst[0].contains("PROJECT_RULE_ALPHA_123"),
        "r1 system block carries initial AGENTS content"
    );
    assert_eq!(
        r1_inst, r2_inst,
        "AGENTS.md block must stay byte-identical across rounds even when file rewritten mid-turn"
    );

    let (_p2, _t2, msgs_chat, _tmp2) = run_b(
        vec![text_turn("plain chat")],
        |d| {
            std::fs::write(d.join("AGENTS.md"), "PROJECT_RULE_ALPHA_123\n").expect("seed");
        },
        ChatMode::Chat,
        ComposerMode::Auto,
    )
    .await;
    assert!(
        !msgs_chat[0]
            .iter()
            .any(|(_, c)| c.contains("PROJECT_RULE_ALPHA_123")),
        "Chat mode must not inject project AGENTS.md content"
    );
}
