//! End-to-end loop autonomy tests on scripted fake engines.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use futures::stream::{self, BoxStream};
use futures::StreamExt;
use tessari_chat_core::chats::Role;
use tessari_chat_core::engines::{ChatRequest, Engine, EngineEvent};
use tessari_chat_storage::Storage;
use tessari_chat_types::{ChatId, MessageId};
use tessari_chat_ui::views::{ChatStore, StreamEvent};
use tessari_chat_ui::ComposerMode;

use crate::child_agent::{child_offered_tools, run_child_agent_turn, ChildTurnRequest};
use crate::stream_error_survival_tests::build_store_with_engine;

enum Script {
    DistinctGlob { rounds: usize, final_text: String },
    IdenticalGlobPermuted { rounds: usize, final_text: String },
}

struct ScriptedLoopEngine {
    calls: AtomicUsize,
    script: Script,
}

impl ScriptedLoopEngine {
    fn events_for(&self, n: usize) -> Vec<tessari_chat_core::Result<EngineEvent>> {
        match &self.script {
            Script::DistinctGlob { rounds, final_text } => {
                if n < *rounds {
                    vec![
                        EngineEvent::ToolCall {
                            id: format!("call_auto_{n}"),
                            name: "glob".to_string(),
                            arguments: format!(r#"{{"pattern":"autonomy_no_match_{n}"}}"#),
                        },
                        EngineEvent::FinishReason {
                            reason: "tool_calls".to_string(),
                        },
                        EngineEvent::Done,
                    ]
                } else {
                    vec![
                        EngineEvent::Token {
                            delta: final_text.clone(),
                        },
                        EngineEvent::FinishReason {
                            reason: "stop".to_string(),
                        },
                        EngineEvent::Done,
                    ]
                }
            }
            Script::IdenticalGlobPermuted { rounds, final_text } => {
                if n < *rounds {
                    let arguments = if n.is_multiple_of(2) {
                        r#"{"pattern":"*.same","path":"."}"#.to_string()
                    } else {
                        r#"{ "path": ".", "pattern": "*.same" }"#.to_string()
                    };
                    vec![
                        EngineEvent::ToolCall {
                            id: format!("call_rep_{n}"),
                            name: "glob".to_string(),
                            arguments,
                        },
                        EngineEvent::FinishReason {
                            reason: "tool_calls".to_string(),
                        },
                        EngineEvent::Done,
                    ]
                } else {
                    vec![
                        EngineEvent::Token {
                            delta: final_text.clone(),
                        },
                        EngineEvent::FinishReason {
                            reason: "stop".to_string(),
                        },
                        EngineEvent::Done,
                    ]
                }
            }
        }
        .into_iter()
        .map(Ok)
        .collect()
    }
}

impl Engine for ScriptedLoopEngine {
    fn stream_chat(
        &self,
        _request: ChatRequest,
    ) -> BoxStream<'_, tessari_chat_core::Result<EngineEvent>> {
        let n = self.calls.fetch_add(1, Ordering::SeqCst);
        Box::pin(stream::iter(self.events_for(n)))
    }

    fn context_window(&self) -> Option<u64> {
        None
    }
}

fn temp_dir(tag: &str) -> std::path::PathBuf {
    static SEQ: AtomicUsize = AtomicUsize::new(1);
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "tessari-autonomy-{tag}-{}-{seq}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn child_req(cancel: &Arc<std::sync::atomic::AtomicBool>) -> (ChatId, ChildTurnRequest, String) {
    let work = temp_dir("child");
    let cid = ChatId::new();
    let user = tessari_chat_core::chats::ChatMessage::new(
        MessageId::new(),
        cid,
        Role::User,
        "run child".to_string(),
        std::time::SystemTime::now(),
    )
    .expect("user message");
    let req = ChildTurnRequest {
        chat_id: cid,
        convo: vec![user],
        system_text: "You are a test child agent.".to_string(),
        tools: child_offered_tools(ComposerMode::ReadOnly),
        cancel: Arc::clone(cancel),
        cancel_notify: Arc::new(tokio::sync::Notify::new()),
        child_owner: format!("autonomy-child-{cid}"),
    };
    let wd = work.to_string_lossy().into_owned();
    (cid, req, wd)
}

#[test]
fn main_loop_runs_95_distinct_tool_rounds_and_finishes_without_cap_note() {
    crate::runtime::tokio_runtime().block_on(async {
        tokio::time::timeout(Duration::from_secs(60), async {
            let base = temp_dir("main95-base");
            let work = temp_dir("main95-work");
            let storage = Storage::in_memory().await.expect("in_memory storage");
            let engine = Arc::new(ScriptedLoopEngine {
                calls: AtomicUsize::new(0),
                script: Script::DistinctGlob {
                    rounds: 95,
                    final_text: "MAIN_DONE_AFTER_95".to_string(),
                },
            });
            let store = build_store_with_engine(&base, &storage, engine.clone());
            let chat = store.create_chat(None).await.expect("create chat");
            let cid = chat.id();
            storage
                .chats()
                .set_chat_working_dir(cid, work.to_string_lossy().into_owned())
                .await
                .expect("set working dir");

            let mut stream = store.stream_reply(
                cid,
                "Run 95 distinct glob probes".to_string(),
                Vec::new(),
                ComposerMode::ReadOnly,
                Default::default(),
                None,
            );
            let mut tool_finished = 0usize;
            while let Some(ev) = stream.next().await {
                if matches!(ev, Ok(StreamEvent::ToolFinished { .. })) {
                    tool_finished += 1;
                }
            }

            let full = storage.chats().get_chat(cid).await.expect("load chat");
            let contents: Vec<&str> = full.messages().iter().map(|m| m.content()).collect();
            let final_found = contents.iter().any(|c| c.contains("MAIN_DONE_AFTER_95"));
            let cap_notes: Vec<&&str> = contents
                .iter()
                .filter(|c| c.contains("Stopped after") || c.contains("safety limit"))
                .collect();
            assert!(
                final_found && cap_notes.is_empty(),
                "expected 95 rounds to finish naturally; engine_calls={} tool_finished={tool_finished} final_found={final_found} cap_notes={cap_notes:?}",
                engine.calls.load(Ordering::SeqCst)
            );
            assert_eq!(engine.calls.load(Ordering::SeqCst), 96);
            assert_eq!(tool_finished, 95);
            let _ = std::fs::remove_dir_all(&base);
            let _ = std::fs::remove_dir_all(&work);
        })
        .await
        .expect("main 95-round scenario within timeout");
    });
}

#[test]
fn main_loop_stops_on_16th_canonical_identical_call_before_batch() {
    crate::runtime::tokio_runtime().block_on(async {
        tokio::time::timeout(Duration::from_secs(60), async {
            let base = temp_dir("maintight-base");
            let work = temp_dir("maintight-work");
            let storage = Storage::in_memory().await.expect("in_memory storage");
            let engine = Arc::new(ScriptedLoopEngine {
                calls: AtomicUsize::new(0),
                script: Script::IdenticalGlobPermuted {
                    rounds: 40,
                    final_text: "NEVER_SHOULD_COMPLETE".to_string(),
                },
            });
            let store = build_store_with_engine(&base, &storage, engine.clone());
            let chat = store.create_chat(None).await.expect("create chat");
            let cid = chat.id();
            storage
                .chats()
                .set_chat_working_dir(cid, work.to_string_lossy().into_owned())
                .await
                .expect("set working dir");

            let mut stream = store.stream_reply(
                cid,
                "Repeat same glob".to_string(),
                Vec::new(),
                ComposerMode::ReadOnly,
                Default::default(),
                None,
            );
            let mut tool_finished = 0usize;
            while let Some(ev) = stream.next().await {
                if matches!(ev, Ok(StreamEvent::ToolFinished { .. })) {
                    tool_finished += 1;
                }
            }
            let full = storage.chats().get_chat(cid).await.expect("load chat");
            let loop_notes: Vec<&str> = full
                .messages()
                .iter()
                .map(|m| m.content())
                .filter(|c| c.contains("60 s") && c.contains("16"))
                .collect();
            assert_eq!(
                engine.calls.load(Ordering::SeqCst),
                16,
                "16th model round requested but loop stops BEFORE executing its batch"
            );
            assert_eq!(
                tool_finished, 15,
                "only 15 tool batches executed before tight repeat stop"
            );
            assert_eq!(
                loop_notes.len(),
                1,
                "exactly one tight-repeat note persisted: {loop_notes:?}"
            );
            let _ = std::fs::remove_dir_all(&base);
            let _ = std::fs::remove_dir_all(&work);
        })
        .await
        .expect("main tight-repeat scenario within timeout");
    });
}

#[test]
fn child_loop_runs_twenty_distinct_tool_rounds_without_round_limit() {
    crate::runtime::tokio_runtime().block_on(async {
        tokio::time::timeout(Duration::from_secs(60), async {
            let engine = Arc::new(ScriptedLoopEngine {
                calls: AtomicUsize::new(0),
                script: Script::DistinctGlob {
                    rounds: 20,
                    final_text: "CHILD_DONE_20".to_string(),
                },
            });
            let ctx =
                crate::b6_support::child_ctx(engine.clone(), "owner-auto", ComposerMode::ReadOnly);
            let cancel = Arc::new(std::sync::atomic::AtomicBool::new(false));
            let (cid, req, work) = child_req(&cancel);
            let mut ctx = ctx;
            ctx.working_dir = work.clone();
            ctx.owner = format!("owner-{cid}");

            let out = run_child_agent_turn(&ctx, req)
                .await
                .expect("child turn ok");
            assert_eq!(
                out.text, "CHILD_DONE_20",
                "child must finish all 20 rounds and emit final text"
            );
            assert_eq!(out.finish_reason.as_deref(), Some("stop"));
            assert_ne!(out.finish_reason.as_deref(), Some("round_limit"));
            assert!(!out.cancelled);
            assert_eq!(engine.calls.load(Ordering::SeqCst), 21);
            let _ = std::fs::remove_dir_all(&work);
        })
        .await
        .expect("child 20-round scenario within timeout");
    });
}

#[test]
fn child_loop_stops_with_repeat_loop_finish_reason_on_tight_loop() {
    crate::runtime::tokio_runtime().block_on(async {
        tokio::time::timeout(Duration::from_secs(60), async {
            let engine = Arc::new(ScriptedLoopEngine {
                calls: AtomicUsize::new(0),
                script: Script::IdenticalGlobPermuted {
                    rounds: 40,
                    final_text: "NEVER_CHILD".to_string(),
                },
            });
            let ctx = crate::b6_support::child_ctx(engine.clone(), "owner-tight", ComposerMode::ReadOnly);
            let cancel = Arc::new(std::sync::atomic::AtomicBool::new(false));
            let (cid, req, work) = child_req(&cancel);
            let mut ctx = ctx;
            ctx.working_dir = work.clone();
            ctx.owner = format!("owner-{cid}");

            let out = run_child_agent_turn(&ctx, req).await.expect("child turn ok");
            assert_eq!(
                out.finish_reason.as_deref(),
                Some("repeat_loop"),
                "tight repeat loop ends child with repeat_loop finish_reason, got {:?} after {} calls",
                out.finish_reason,
                engine.calls.load(Ordering::SeqCst)
            );
            assert_eq!(engine.calls.load(Ordering::SeqCst), 16);
            assert!(!out.cancelled);
            let _ = std::fs::remove_dir_all(&work);
        })
        .await
        .expect("child tight-loop scenario within timeout");
    });
}
