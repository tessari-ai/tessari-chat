//! Store stream units (pure code-motion split from store.rs).

use super::*;

/// Records per-request cumulative usage without summing duplicate frames:
/// the last non-zero report wins; zero reports never erase a real report.
pub(crate) fn accumulate_round_usage(
    prompt_tokens: &mut u64,
    completion_tokens: &mut u64,
    round_prompt: u64,
    round_completion: u64,
) {
    if round_prompt > 0 {
        *prompt_tokens = round_prompt;
    }
    if round_completion > 0 {
        *completion_tokens = round_completion;
    }
}

pub(crate) async fn stream_round(
    engine: &Arc<dyn Engine>,
    request: ChatRequest,
    send: &(dyn Fn(std::result::Result<StreamEvent, String>) + Sync),
    cancel: &std::sync::atomic::AtomicBool,
) -> std::result::Result<crate::loop_guard::RoundOutcome, String> {
    use crate::loop_guard::{RoundCall, RoundOutcome};
    use std::sync::atomic::Ordering;

    let mut text = String::new();
    let mut reasoning = String::new();
    let mut native_calls: Vec<RoundCall> = Vec::new();
    let mut stream_unread = false;
    let mut finish_reason: Option<String> = None;
    let mut prompt_tokens: u64 = 0;
    let mut completion_tokens: u64 = 0;
    let mut stream = engine.stream_chat(request);
    loop {
        if cancel.load(Ordering::Relaxed) {
            // Stop pressed: dropping the stream cancels the request and no
            // partial tool call from a cancelled stream is ever executed.
            return Ok(RoundOutcome {
                text,
                calls: Vec::new(),
                unread: false,
                finish_reason,
                prompt_tokens,
                completion_tokens,
                reasoning,
            });
        }
        let next = stream.next().await;
        let Some(event) = next else {
            break;
        };
        if cancel.load(Ordering::Relaxed) {
            return Ok(RoundOutcome {
                text,
                calls: Vec::new(),
                unread: false,
                finish_reason,
                prompt_tokens,
                completion_tokens,
                reasoning,
            });
        }
        match event {
            Ok(EngineEvent::Token { delta }) => {
                text.push_str(&delta);
                send(Ok(StreamEvent::Token(delta)));
            }
            Ok(EngineEvent::Reasoning { delta }) => {
                reasoning.push_str(&delta);
                send(Ok(StreamEvent::Reasoning(delta)));
            }
            Ok(EngineEvent::ToolCall {
                id,
                name,
                arguments,
            }) => {
                send(Ok(StreamEvent::ToolCall {
                    name: name.clone(),
                    target: tessari_chat_infrastructure::tools::describe_call(&name, &arguments),
                    arguments: arguments.clone(),
                }));
                let id = if id.is_empty() {
                    format!("call_native_{}", native_calls.len())
                } else {
                    id
                };
                native_calls.push(RoundCall {
                    id,
                    name,
                    arguments,
                });
            }
            Ok(EngineEvent::UnreadToolCall) => {
                stream_unread = true;
            }
            Ok(EngineEvent::FinishReason { reason }) => {
                finish_reason = Some(reason);
            }
            Ok(EngineEvent::Usage {
                prompt_tokens: round_prompt,
                completion_tokens: round_completion,
                reasoning_tokens: round_reasoning,
            }) => {
                accumulate_round_usage(
                    &mut prompt_tokens,
                    &mut completion_tokens,
                    round_prompt,
                    round_completion,
                );
                if round_prompt > 0 {
                    send(Ok(StreamEvent::Usage {
                        prompt_tokens: round_prompt,
                        completion_tokens: round_completion,
                        reasoning_tokens: round_reasoning,
                    }));
                }
            }
            Ok(EngineEvent::Done) => break,
            Ok(EngineEvent::ToolDraft {
                index,
                name,
                target,
                bytes,
                lines,
                tail,
                ..
            }) => {
                send(Ok(StreamEvent::ToolDraft {
                    index,
                    name,
                    target,
                    bytes,
                    lines,
                    tail,
                }));
            }
            Err(error) => return Err(error.to_string()),
        }
    }

    // Native OpenAI tool_calls are authoritative; inline Hermes XML / JSON
    // tool_call markup is only recovered when the engine produced none, so a
    // single model intent never runs twice. Unclosed/unparsed blocks never run.
    if native_calls.is_empty() {
        let (clean, xml_calls, xml_unread) =
            tessari_chat_infrastructure::tools::extract_tool_calls(&text);
        let mut calls: Vec<RoundCall> = Vec::with_capacity(xml_calls.len());
        for (pos, (name, arguments)) in xml_calls.into_iter().enumerate() {
            send(Ok(StreamEvent::ToolCall {
                name: name.clone(),
                target: tessari_chat_infrastructure::tools::describe_call(&name, &arguments),
                arguments: arguments.clone(),
            }));
            calls.push(RoundCall {
                id: format!("call_xml_{pos}"),
                name,
                arguments,
            });
        }
        return Ok(RoundOutcome {
            text: clean,
            calls,
            unread: stream_unread || xml_unread > 0,
            finish_reason,
            prompt_tokens,
            completion_tokens,
            reasoning,
        });
    }
    Ok(RoundOutcome {
        text: crate::loop_guard::clean_assistant_text(&text),
        calls: native_calls,
        unread: stream_unread,
        finish_reason,
        prompt_tokens,
        completion_tokens,
        reasoning,
    })
}

/// Persists one chat row (and its usage when it is a final answer with tokens)
/// without aborting silently: returns a String error for the worker to surface.
pub(crate) async fn append_chat_row(
    chats: &tessari_chat_storage::chats::ChatService,
    chat_id: ChatId,
    role: Role,
    content: String,
    prompt_tokens: u64,
    completion_tokens: u64,
) -> std::result::Result<(), String> {
    append_chat_row_with_reasoning(
        chats,
        chat_id,
        role,
        content,
        prompt_tokens,
        completion_tokens,
        "",
    )
    .await
}

pub(crate) async fn append_chat_row_with_reasoning(
    chats: &tessari_chat_storage::chats::ChatService,
    chat_id: ChatId,
    role: Role,
    content: String,
    prompt_tokens: u64,
    completion_tokens: u64,
    reasoning: &str,
) -> std::result::Result<(), String> {
    let reasoning_opt = if reasoning.trim().is_empty() {
        None
    } else {
        Some(reasoning.to_string())
    };
    let message = chats
        .append_message_with_reasoning(chat_id, role, content, Vec::new(), reasoning_opt)
        .await
        .map_err(|error| error.to_string())?;
    if completion_tokens > 0 {
        chats
            .set_message_usage(chat_id, message.id(), prompt_tokens, completion_tokens)
            .await
            .map_err(|error| error.to_string())?;
    }
    Ok(())
}

/// Runs one interactive question bridge: arms the oneshot slot, emits the card
/// event, waits with 100 ms cancel polls, clears its matching slot and returns
/// either the dsh JSON answer render or exact dsh abort error text.
pub(crate) async fn run_user_question_bridge<F>(
    slot: &tokio::sync::Mutex<Option<PendingUserQuestion>>,
    qid: &str,
    questions: Vec<tessari_chat_ui::UserQuestionItem>,
    send: &F,
    cancel: &std::sync::atomic::AtomicBool,
) -> String
where
    F: Fn(Result<StreamEvent, String>),
{
    let (tx, mut rx) = tokio::sync::oneshot::channel();
    *slot.lock().await = Some((qid.to_string(), tx));
    send(Ok(StreamEvent::UserQuestion(
        tessari_chat_ui::UserQuestionPrompt {
            id: qid.to_string(),
            questions,
        },
    )));
    let mut answer_batch: Option<Vec<tessari_chat_ui::UserQuestionAnswer>> = None;
    loop {
        if cancel.load(std::sync::atomic::Ordering::Relaxed) {
            break;
        }
        match tokio::time::timeout(std::time::Duration::from_millis(100), &mut rx).await {
            Ok(Ok(batch)) => {
                answer_batch = Some(batch);
                break;
            }
            Ok(Err(_)) => break,
            Err(_) => continue,
        }
    }
    {
        let mut guard = slot.lock().await;
        if guard
            .as_ref()
            .map(|(pending_id, _)| pending_id == qid)
            .unwrap_or(false)
        {
            *guard = None;
        }
    }
    if cancel.load(std::sync::atomic::Ordering::Relaxed) {
        return format!(
            "error: {}",
            tessari_chat_infrastructure::tools::ASK_USER_ABORTED_MESSAGE
        );
    }
    match answer_batch {
        Some(batch) => {
            let mapped: Vec<tessari_chat_infrastructure::tools::AskAnswer> = batch
                .into_iter()
                .map(|a| tessari_chat_infrastructure::tools::AskAnswer {
                    id: a.id,
                    selected: a.selected,
                    custom: a.custom,
                })
                .collect();
            tessari_chat_infrastructure::tools::format_ask_user_answers(&mapped)
        }
        None => format!(
            "error: {}",
            tessari_chat_infrastructure::tools::ASK_USER_ABORTED_MESSAGE
        ),
    }
}

/// Writes one event line into the ring buffer and appends it to the file.
/// Shared by `StorageStore::log_event` and the stream worker (which holds
/// only the two handles, not the whole store).
pub(crate) fn record_event(
    log: &Arc<std::sync::Mutex<std::collections::VecDeque<String>>>,
    file: &std::path::Path,
    kind: &str,
    message: &str,
) {
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|duration| {
            let seconds = duration.as_secs() % 86_400;
            format!(
                "{:02}:{:02}:{:02}",
                seconds / 3_600,
                (seconds / 60) % 60,
                seconds % 60
            )
        })
        .unwrap_or_else(|_| "??:??:??".to_string());
    let line = format!("{stamp} {kind} {message}");
    if let Ok(mut log) = log.lock() {
        while log.len() >= 300 {
            log.pop_front();
        }
        log.push_back(line.clone());
    }
    if let Some(parent) = file.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let _ = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(file)
        .and_then(|mut file| {
            use std::io::Write as _;
            writeln!(file, "{line}")
        });
}

/// Formats a finished tool call for the chat history. The target ("src/main.rs",
/// a command) rides in the header line — `[tool read_file src/main.rs]` — so
/// the model, and the chat's tool tree, sees WHICH file a result belongs to;
/// that was missing before and left read_file results context-disconnected.
pub(crate) fn tool_result_message(name: &str, arguments: &str, output: &str) -> String {
    let target = tessari_chat_infrastructure::tools::describe_call(name, arguments);
    if target.is_empty() {
        format!("[tool {name}] {output}")
    } else {
        format!("[tool {name} {target}] {output}")
    }
}

pub(crate) fn request_model_name(active_label: &str, fallback: &str) -> String {
    let label = active_label.trim();
    if label.is_empty() {
        fallback.to_string()
    } else {
        label.to_string()
    }
}

impl StorageStore {
    pub(crate) fn cancel_reply_impl(&self) {
        self.reply_cancel
            .store(true, std::sync::atomic::Ordering::SeqCst);
    }
}
