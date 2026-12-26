//! Request model handed to an engine.

use std::collections::BTreeMap;
use std::sync::Arc;

use tessari_chat_types::{ChatId, EngineId};

use super::PreparedAttachment;

use crate::chats::ChatMessage;

/// A tool the model may call, in OpenAI tools schema shape.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolSpec {
    /// Tool name.
    pub name: String,
    /// What the tool does (shown to the model).
    pub description: String,
    /// JSON-schema object string for the arguments.
    pub parameters_json: String,
}

/// Reasoning effort levels understood by OpenAI-compatible reasoning
/// endpoints. Chat templates validate against their own subset and reject
/// the rest (LM Studio: `supported levels: low, medium, xhigh`), so the
/// client must learn the set per model rather than assume it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReasoningEffort {
    /// Fewer reasoning resources.
    Low,
    /// Between Low and High (not every template offers it).
    Medium,
    /// Full reasoning.
    High,
    /// Above High.
    XHigh,
}

impl ReasoningEffort {
    /// Wire value for the `reasoning_effort` request field.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::XHigh => "xhigh",
        }
    }

    /// Parses the wire value (learning from a server's supported-levels list).
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "low" => Some(Self::Low),
            "medium" => Some(Self::Medium),
            "high" => Some(Self::High),
            "xhigh" => Some(Self::XHigh),
            _ => None,
        }
    }
}

/// A streaming chat completion request.
#[derive(Debug, Clone)]
pub struct ChatRequest {
    /// Owning conversation (engines may use it for context caching).
    pub chat_id: ChatId,
    /// Engine instance to route to.
    pub engine: EngineId,
    /// Full message history, in order.
    pub messages: Vec<ChatMessage>,
    /// Model identifier within the engine (e.g. a GGUF filename or HF repo).
    pub model: String,
    /// Tools offered to the model (empty = plain completion).
    pub tools: Vec<ToolSpec>,
    /// Reasoning effort for reasoning-capable models (None = server default).
    pub effort: Option<ReasoningEffort>,
    /// Explicitly disable model thinking on the wire via
    /// `chat_template_kwargs.enable_thinking = false` (used by the composer's
    /// `Off` effort, whose label promises reasoning is disabled).
    pub thinking_off: bool,
    /// Per-turn user attachment payloads prepared once off the async runtime.
    pub prepared_attachments: Arc<BTreeMap<String, PreparedAttachment>>,
}

impl ChatRequest {
    /// Constructs a request (validation: non-empty message list and model).
    pub fn new(
        chat_id: ChatId,
        engine: EngineId,
        messages: Vec<ChatMessage>,
        model: impl Into<String>,
    ) -> crate::Result<Self> {
        if messages.is_empty() {
            return Err(crate::Error::Validation("request has no messages"));
        }
        let model = model.into();
        if model.trim().is_empty() {
            return Err(crate::Error::Validation("request has no model"));
        }
        Ok(Self {
            chat_id,
            engine,
            messages,
            model,
            tools: Vec::new(),
            effort: None,
            thinking_off: false,
            prepared_attachments: Arc::new(BTreeMap::new()),
        })
    }

    /// Attaches the tool list (builder style).
    pub fn with_tools(mut self, tools: Vec<ToolSpec>) -> Self {
        self.tools = tools;
        self
    }

    /// Sets the reasoning effort (builder style; None = server default).
    pub fn with_effort(mut self, effort: Option<ReasoningEffort>) -> Self {
        self.effort = effort;
        self
    }

    /// Attaches per-turn prepared user attachments (builder style).
    pub fn with_prepared_attachments(
        mut self,
        prepared: impl Into<Arc<BTreeMap<String, PreparedAttachment>>>,
    ) -> Self {
        self.prepared_attachments = prepared.into();
        self
    }

    /// Sets whether thinking is explicitly disabled (builder style).
    pub fn with_thinking_off(mut self, thinking_off: bool) -> Self {
        self.thinking_off = thinking_off;
        self
    }
}

#[cfg(test)]
mod tests {
    use tessari_chat_types::MessageId;

    use crate::chats::{ChatMessage, Role};

    use super::*;

    fn message() -> ChatMessage {
        ChatMessage::new(
            MessageId::new(),
            ChatId::new(),
            Role::User,
            "hi",
            std::time::SystemTime::now(),
        )
        .unwrap()
    }

    #[test]
    fn rejects_empty_messages_and_model() {
        assert!(ChatRequest::new(ChatId::new(), EngineId::new("e"), Vec::new(), "m").is_err());
        assert!(ChatRequest::new(ChatId::new(), EngineId::new("e"), vec![message()], " ").is_err());
    }

    #[test]
    fn effort_defaults_to_none_and_builds() {
        let request =
            ChatRequest::new(ChatId::new(), EngineId::new("e"), vec![message()], "m").unwrap();
        assert_eq!(request.effort, None);
        let request = request.with_effort(Some(ReasoningEffort::XHigh));
        assert_eq!(request.effort, Some(ReasoningEffort::XHigh));
        assert_eq!(ReasoningEffort::Low.as_str(), "low");
        assert_eq!(ReasoningEffort::Medium.as_str(), "medium");
        assert_eq!(ReasoningEffort::High.as_str(), "high");
        assert_eq!(ReasoningEffort::XHigh.as_str(), "xhigh");
        for value in ["low", "medium", "high", "xhigh"] {
            assert_eq!(ReasoningEffort::parse(value).unwrap().as_str(), value);
        }
        assert_eq!(ReasoningEffort::parse("max"), None);
    }
}
