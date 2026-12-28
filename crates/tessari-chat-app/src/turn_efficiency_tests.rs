//! Loop integration tests for GOAL-020 Block A (edit recovery guard and parallel tool rounds).

use std::sync::{Arc, Mutex};

use futures::stream::{self, BoxStream};
use futures::StreamExt;
use tessari_chat_core::engines::{ChatRequest, Engine, EngineEvent};
use tessari_chat_storage::Storage;
use tessari_chat_ui::views::ChatStore;
use tessari_chat_ui::ComposerMode;

use crate::hook_test_support::{new_chat_with_dir, text_turn, tool_turn, TempDir};
use crate::stream_error_survival_tests::build_store_with_engine;

struct ScriptedToolsEngine {
    scripts: Mutex<std::collections::VecDeque<Vec<EngineEvent>>>,
    requests: Mutex<Vec<Vec<String>>>,
}

impl Engine for ScriptedToolsEngine {
    fn stream_chat(
        &self,
        request: ChatRequest,
    ) -> BoxStream<'_, tessari_chat_core::Result<EngineEvent>> {
        if let Ok(mut r) = self.requests.lock() {
            r.push(
                request
                    .messages
                    .iter()
                    .map(|m| m.content().to_string())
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

async fn drive_turn(
    scripts: Vec<Vec<EngineEvent>>,
    setup_dir: impl FnOnce(&std::path::Path),
    composer_mode: ComposerMode,
) -> (Vec<String>, Vec<Vec<String>>, TempDir) {
    let tmp = TempDir::new("turn-eff");
    setup_dir(&tmp.0);
    let storage = Storage::in_memory().await.expect("in-memory storage");
    let engine = Arc::new(ScriptedToolsEngine {
        scripts: Mutex::new(scripts.into()),
        requests: Mutex::new(Vec::new()),
    });
    let store = build_store_with_engine(&tmp.0, &storage, engine.clone() as Arc<dyn Engine>);
    let chat = new_chat_with_dir(&storage, &tmp.0).await;
    let mut s = store.stream_reply(
        chat.id(),
        "run scripted tools".to_string(),
        Vec::new(),
        composer_mode,
        Default::default(),
        None,
    );
    tokio::time::timeout(std::time::Duration::from_secs(20), async {
        while let Some(ev) = s.next().await {
            ev.expect("stream item ok");
        }
    })
    .await
    .expect("turn drains within timeout");
    let reqs = engine
        .requests
        .lock()
        .map(|r| r.clone())
        .unwrap_or_default();
    let msgs: Vec<String> = storage
        .chats()
        .get_chat(chat.id())
        .await
        .expect("get chat")
        .messages()
        .iter()
        .map(|m| m.content().to_string())
        .collect();
    (msgs, reqs, tmp)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_edit_miss_blocks_blind_edit_until_loop_read_succeeds() {
    let scripts = vec![
        tool_turn(
            "e1",
            "edit",
            r#"{"file_path":"a.txt","old_string":"NO_SUCH_LITERAL","new_string":"X"}"#,
        ),
        tool_turn(
            "e2",
            "edit",
            r#"{"file_path":"a.txt","old_string":"ORIGINAL_TEXT","new_string":"BLIND_HACK"}"#,
        ),
        tool_turn("r1", "read", r#"{"file_path":"a.txt"}"#),
        tool_turn(
            "e4",
            "edit",
            r#"{"file_path":"a.txt","old_string":"ORIGINAL_TEXT","new_string":"UPDATED_TEXT"}"#,
        ),
        text_turn("finished edits"),
    ];
    let (msgs, reqs, tmp) = drive_turn(
        scripts,
        |d| {
            std::fs::write(d.join("a.txt"), "ORIGINAL_TEXT keep\n").expect("seed a.txt");
        },
        ComposerMode::Auto,
    )
    .await;

    let content = std::fs::read_to_string(tmp.0.join("a.txt")).expect("read final a.txt");
    assert_eq!(
        content, "UPDATED_TEXT keep\n",
        "blind edit e2 must never overwrite file before read; final edit after read succeeds"
    );

    let tool_results: Vec<&String> = msgs.iter().filter(|m| m.starts_with("[tool ")).collect();
    assert!(
        tool_results.len() >= 4,
        "expected 4 persisted tool results, got {tool_results:?}"
    );
    assert!(
        tool_results[0].contains("Use read on this file now"),
        "e1 miss result must append guidance: {}",
        tool_results[0]
    );
    assert!(
        tool_results[1].starts_with("[tool edit")
            && tool_results[1].contains("error:")
            && tool_results[1].contains("Use read on this file now"),
        "e2 blind edit must be refused with guidance: {}",
        tool_results[1]
    );
    assert!(
        tool_results[2].contains("ORIGINAL_TEXT keep"),
        "r1 read after refused blind edit still sees original text: {}",
        tool_results[2]
    );
    assert!(
        reqs.len() >= 5,
        "expected at least 5 model rounds (4 tool + final), got {}",
        reqs.len()
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_two_parallel_read_tool_calls_in_one_reply_both_reach_next_model_round() {
    let both_calls = vec![
        EngineEvent::ToolCall {
            id: "r_a".to_string(),
            name: "read".to_string(),
            arguments: r#"{"file_path":"alpha.txt"}"#.to_string(),
        },
        EngineEvent::ToolCall {
            id: "r_b".to_string(),
            name: "read".to_string(),
            arguments: r#"{"file_path":"beta.txt"}"#.to_string(),
        },
        EngineEvent::Done,
    ];
    let scripts = vec![both_calls, text_turn("both read done")];
    let (_msgs, reqs, _tmp) = drive_turn(
        scripts,
        |d| {
            std::fs::write(d.join("alpha.txt"), "ALPHA_UNIQUE_BODY\n").expect("seed alpha");
            std::fs::write(d.join("beta.txt"), "BETA_UNIQUE_BODY\n").expect("seed beta");
        },
        ComposerMode::Auto,
    )
    .await;

    assert_eq!(
        reqs.len(),
        2,
        "two tool calls in one reply must cost exactly 1 tool round + 1 final round"
    );
    let round2 = reqs[1].join("\n");
    assert!(
        round2.contains("ALPHA_UNIQUE_BODY"),
        "round 2 must include first parallel read result: {round2}"
    );
    assert!(
        round2.contains("BETA_UNIQUE_BODY"),
        "round 2 must include second parallel read result: {round2}"
    );
    assert!(
        round2.contains("ALPHA_UNIQUE_BODY")
            && round2.find("ALPHA_UNIQUE_BODY").unwrap_or(usize::MAX)
                < round2.rfind("BETA_UNIQUE_BODY").unwrap_or(0)
    );
}
