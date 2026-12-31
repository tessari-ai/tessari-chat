//! Compaction execution: model summary round, checkpoint persistence and typed outcome.

use std::path::PathBuf;
use std::sync::Arc;

use tessari_chat_core::chats::Role;
use tessari_chat_core::engines::{ChatRequest, Engine};
use tessari_chat_types::{ChatId, EngineId};
use tessari_chat_ui::CompactChatReport;

use super::{policy, CompactionCheckpoints};
use crate::store::stream_2::stream_round;
use crate::store::ActiveEngine;

pub(crate) async fn compact_history_run(
    chats: &tessari_chat_storage::chats::ChatService,
    engine: &Arc<dyn Engine>,
    engine_id: EngineId,
    chat_id: ChatId,
    model: String,
    keep_recent: usize,
    checkpoints: &CompactionCheckpoints,
) -> Result<CompactChatReport, String> {
    let chat = chats
        .get_chat(chat_id)
        .await
        .map_err(|e| format!("failed to load chat for compaction: {e}"))?;
    let messages = chat.messages();
    let before_tokens_est = policy::estimate_messages_tokens(messages);
    if messages.len() <= keep_recent {
        return Ok(CompactChatReport {
            applied: false,
            before_tokens_est,
            ..Default::default()
        });
    }
    let tail_start = messages.len().saturating_sub(keep_recent);
    let keep_from = messages[tail_start].created_at();
    let transcript = messages[..tail_start]
        .iter()
        .map(|message| format!("{:?}: {}", message.role(), message.content()))
        .collect::<Vec<_>>()
        .join(
            "
",
        );
    let transcript: String = transcript
        .chars()
        .rev()
        .take(100_000)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();
    let mut history = Vec::with_capacity(2);
    for (role, text) in [
        (
            Role::System,
            "Summarize the conversation so far concisely in plain text. Keep the facts, names, decisions and open tasks; write in the conversation's language. Reply with the summary text only, do not call tools."
                .to_string(),
        ),
        (Role::User, transcript),
    ] {
        let msg = tessari_chat_core::chats::ChatMessage::new(
            tessari_chat_types::MessageId::new(),
            chat_id,
            role,
            text,
            std::time::SystemTime::now(),
        )
        .map_err(|e| format!("failed to build compaction prompt message: {e}"))?;
        history.push(msg);
    }
    let request = ChatRequest::new(chat_id, engine_id, history, model)
        .map_err(|e| format!("failed to build compaction request: {e}"))?
        .with_effort(None)
        .with_thinking_off(true);
    // Summary tokens are never leaked into the live reply stream.
    let quiet = |_event: std::result::Result<crate::store::StreamEvent, String>| {};
    let summary_cancel = std::sync::atomic::AtomicBool::new(false);
    // Bounded retry on transient transport drops so a single network blip does
    // not fail `/compact` and pause the entire queued pipeline.
    let mut attempt: u32 = 0;
    let outcome = loop {
        match stream_round(engine, request.clone(), &quiet, &summary_cancel).await {
            Ok(out) => break out,
            Err(err)
                if attempt < 2
                    && crate::store::is_transient_transport_error(&err)
                    && !summary_cancel.load(std::sync::atomic::Ordering::Relaxed) =>
            {
                attempt = attempt.saturating_add(1);
                tokio::time::sleep(std::time::Duration::from_millis(
                    u64::from(attempt).saturating_mul(500),
                ))
                .await;
            }
            Err(err) => return Err(format!("compaction summary request failed: {err}")),
        }
    };
    let summary = outcome.text.trim().to_string();
    if summary.is_empty() {
        return Err("compaction summary returned empty text (nothing persisted)".to_string());
    }
    checkpoints.persist(chat_id, &summary, keep_from).await?;
    let after_tokens_est = policy::estimate_messages_tokens(&messages[tail_start..])
        .saturating_add(tessari_chat_ui::estimate_context_tokens(&summary).saturating_add(32));
    Ok(CompactChatReport {
        applied: true,
        summary_chars: summary.chars().count(),
        kept_messages: messages.len().saturating_sub(tail_start),
        before_tokens_est,
        after_tokens_est,
    })
}

pub(crate) async fn compact_chat_report_on_tokio(
    chats: tessari_chat_storage::chats::ChatService,
    hooks: (
        crate::hook_runtime::HookRuntimeHandle,
        Option<(tessari_chat_storage::plugins::PluginsService, PathBuf)>,
    ),
    active_ctx: (
        Arc<tokio::sync::RwLock<ActiveEngine>>,
        Arc<dyn Engine>,
        EngineId,
    ),
    fallback_model_label: String,
    checkpoints: CompactionCheckpoints,
    keep_recent: usize,
    chat_id: ChatId,
) -> Result<CompactChatReport, String> {
    let (hook_handle, hook_plugins) = hooks;
    if let Some((ref svc, ref root)) = hook_plugins {
        let _ = hook_handle.refresh(svc, root).await;
    }
    match chats.get_chat(chat_id).await {
        Ok(c) => hook_handle.set_chat_hooks_allowed(chat_id, c.chat_mode().hooks_enabled()),
        Err(_) => hook_handle.set_chat_hooks_allowed(chat_id, false),
    }
    if !hook_handle.is_empty() {
        let cwd = chats
            .get_chat(chat_id)
            .await
            .ok()
            .and_then(|c| c.working_dir().map(PathBuf::from))
            .unwrap_or_else(|| PathBuf::from("/tmp"));
        let pc_out = hook_handle
            .fire(
                chat_id,
                crate::hook_runtime::HookEventInput::base(
                    tessari_chat_infrastructure::plugins::hooks::HookEvent::PreCompact,
                    cwd,
                    "manual",
                )
                .with_trigger("manual"),
            )
            .await;
        let _ = hook_handle
            .persist_emissions(&chats, chat_id, &pc_out.emissions)
            .await;
    }
    let (engine, engine_id, active_label) = {
        let active = active_ctx.0.read().await;
        match &active.engine {
            Some(engine) => (engine.clone(), active.id.clone(), active.label.clone()),
            None => (active_ctx.1.clone(), active_ctx.2.clone(), String::new()),
        }
    };
    // Persist `/compact` itself as a user row (visible in chat history AND kept
    // inside the post-compaction tail sent to the model context).
    chats
        .append_message(chat_id, Role::User, "/compact".to_string(), Vec::new())
        .await
        .map_err(|e| format!("failed to record /compact command row: {e}"))?;
    let model = policy::resolve_summary_model(&active_label, &fallback_model_label);
    let result = compact_history_run(
        &chats,
        &engine,
        engine_id,
        chat_id,
        model,
        keep_recent,
        &checkpoints,
    )
    .await;
    if let Ok(report) = &result {
        if report.applied {
            hook_handle.reset_context_band_flags(chat_id);
        }
    }
    result
}
