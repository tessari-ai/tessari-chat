//! Ephemeral LLM prompt composition via chat `Engine` with `tools: []` and `ToolCall` refusal.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::SystemTime;

use futures::StreamExt;
use tessari_chat_core::chats::{ChatMessage, Role};
use tessari_chat_core::engines::{ChatRequest, Engine, EngineEvent};
use tessari_chat_types::{ChatId, EngineId, MessageId};
use tessari_chat_ui::views::media::effects::ComposeJobSpec;

use crate::store::StorageStore;

fn build_messages(chat_id: ChatId, spec: &ComposeJobSpec) -> Result<Vec<ChatMessage>, String> {
    let sys = if spec.system.trim().is_empty() {
        "You write image or media prompt packages. Reply with the prompt package text only. Never call tools."
            .to_string()
    } else {
        spec.system.clone()
    };
    let user = if spec.user.trim().is_empty() {
        "Write a concise prompt package.".to_string()
    } else {
        spec.user.clone()
    };
    let now = SystemTime::now();
    let m1 = ChatMessage::new(MessageId::new(), chat_id, Role::System, sys, now)
        .map_err(|e| format!("compose system message invalid: {e}"))?;
    let m2 = ChatMessage::new(MessageId::new(), chat_id, Role::User, user, now)
        .map_err(|e| format!("compose user message invalid: {e}"))?;
    Ok(vec![m1, m2])
}

pub(crate) async fn run_compose_with_engine(
    engine: Arc<dyn Engine>,
    engine_id: EngineId,
    model: String,
    spec: ComposeJobSpec,
    cancel: Arc<AtomicBool>,
) -> Result<String, String> {
    // Ephemeral ChatId: never writes to user chat history or DB.
    let chat_id = ChatId::new();
    let messages = build_messages(chat_id, &spec)?;
    let request = ChatRequest::new(chat_id, engine_id, messages, model)
        .map_err(|e| format!("compose request invalid: {e}"))?
        .with_tools(Vec::new())
        .with_thinking_off(true);

    let mut out = String::new();
    let mut stream = engine.stream_chat(request);
    while let Some(ev) = stream.next().await {
        if cancel.load(Ordering::Relaxed) {
            return Err("Compose cancelled".to_string());
        }
        match ev {
            Ok(EngineEvent::Token { delta }) => out.push_str(&delta),
            Ok(EngineEvent::ToolCall { name, .. }) => {
                return Err(format!(
                    "Chat model attempted tool call '{name}' during prompt compose; refused without executing anything."
                ));
            }
            Ok(EngineEvent::Done) => break,
            Ok(_) => {}
            Err(e) => return Err(format!("Prompt compose stream failed: {e}")),
        }
    }
    drop(stream);

    if cancel.load(Ordering::Relaxed) {
        return Err("Compose cancelled".to_string());
    }
    let trimmed = out.trim();
    if trimmed.is_empty() {
        Err("Chat model returned an empty prompt draft — try composing again.".to_string())
    } else {
        Ok(trimmed.to_string())
    }
}

pub(crate) async fn run_compose(
    store: Arc<StorageStore>,
    spec: ComposeJobSpec,
    cancel: Arc<AtomicBool>,
) -> Result<String, String> {
    let (engine, engine_id, model) = store.media_chat_runtime().await;
    run_compose_with_engine(engine, engine_id, model, spec, cancel).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures::stream::{self, BoxStream};

    struct FakeEngine {
        events: Vec<EngineEvent>,
        tools_seen: Arc<std::sync::Mutex<usize>>,
    }

    impl Engine for FakeEngine {
        fn stream_chat(
            &self,
            req: ChatRequest,
        ) -> BoxStream<'_, tessari_chat_core::Result<EngineEvent>> {
            if let Ok(mut g) = self.tools_seen.lock() {
                *g = req.tools.len();
            }
            stream::iter(self.events.clone().into_iter().map(Ok)).boxed()
        }
    }

    fn engine_of(events: Vec<EngineEvent>, seen: &Arc<std::sync::Mutex<usize>>) -> Arc<dyn Engine> {
        Arc::new(FakeEngine {
            events,
            tools_seen: Arc::clone(seen),
        })
    }

    #[tokio::test]
    async fn compose_collects_tokens_with_zero_tools_and_refuses_tool_calls(
    ) -> Result<(), Box<dyn std::error::Error>> {
        let seen = Arc::new(std::sync::Mutex::new(usize::MAX));
        let e = engine_of(
            vec![
                EngineEvent::Token {
                    delta: "MAIN ".into(),
                },
                EngineEvent::Token {
                    delta: "BLOCK".into(),
                },
                EngineEvent::Done,
            ],
            &seen,
        );
        let spec = ComposeJobSpec {
            operation_id: 1,
            system: "sys".into(),
            user: "idea".into(),
        };
        let out = run_compose_with_engine(
            e,
            EngineId::new("fake"),
            "m".into(),
            spec.clone(),
            Arc::new(AtomicBool::new(false)),
        )
        .await?;
        assert_eq!(out, "MAIN BLOCK");
        assert_eq!(*seen.lock().map_err(|e| e.to_string())?, 0);

        let bad = engine_of(
            vec![
                EngineEvent::Token {
                    delta: "partial".into(),
                },
                EngineEvent::ToolCall {
                    id: "c1".into(),
                    name: "bash".into(),
                    arguments: "{}".into(),
                },
            ],
            &seen,
        );
        let err = run_compose_with_engine(
            bad,
            EngineId::new("fake"),
            "m".into(),
            spec,
            Arc::new(AtomicBool::new(false)),
        )
        .await
        .expect_err("ToolCall must be refused");
        assert!(err.contains("refused"), "{err}");
        Ok(())
    }
}
