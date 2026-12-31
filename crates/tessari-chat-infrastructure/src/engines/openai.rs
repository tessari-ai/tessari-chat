//! OpenAI-compatible remote engine (strata, atomic-chat, ollama, LM Studio, llama-server).

use std::time::Duration;

use futures::stream::{self, BoxStream};
use futures::StreamExt;
use serde::Serialize;
use tessari_chat_core::engines::{ChatRequest, Engine, EngineEvent};
use tessari_chat_core::Result as CoreResult;
use tessari_chat_types::EngineId;

use super::sse::SseParser;

/// An engine speaking the OpenAI chat-completions protocol over HTTP(S).
pub struct OpenAiCompatibleEngine {
    id: EngineId,
    client: reqwest::Client,
    base_url: String,
    api_key: Option<String>,
    default_model: String,
    context_window: Option<u64>,
}

impl OpenAiCompatibleEngine {
    /// Builds an engine against a base URL like `http://localhost:1337/v1`.
    pub fn new(
        id: EngineId,
        base_url: impl Into<String>,
        default_model: impl Into<String>,
    ) -> CoreResult<Self> {
        Self::with_api_key(id, base_url, default_model, None)
    }

    /// Builds an engine with an optional bearer token.
    pub fn with_api_key(
        id: EngineId,
        base_url: impl Into<String>,
        default_model: impl Into<String>,
        api_key: Option<String>,
    ) -> CoreResult<Self> {
        let base_url = base_url.into();
        if base_url.trim().is_empty() {
            return Err(tessari_chat_core::Error::Validation(
                "engine base url is empty",
            ));
        }
        let default_model = default_model.into();
        if default_model.trim().is_empty() {
            return Err(tessari_chat_core::Error::Validation(
                "engine default model is empty",
            ));
        }
        // TCP connect budget only: model prefill/thinking is uncapped; Stop closes HTTP.
        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(20))
            .build()
            .map_err(|error| tessari_chat_core::Error::Engine(error.to_string()))?;
        Ok(Self {
            id,
            client,
            base_url: base_url.trim_end_matches('/').to_string(),
            api_key,
            default_model,
            context_window: None,
        })
    }

    /// Declares the model's context window (tokens) for the UI capacity bar.
    pub fn with_context_window(mut self, tokens: u64) -> Self {
        self.context_window = Some(tokens);
        self
    }

    /// Engine identifier.
    pub fn id(&self) -> &EngineId {
        &self.id
    }
}

#[derive(Serialize)]
struct ApiRequest<'a> {
    model: &'a str,
    messages: Vec<crate::engines::wire_history::WireMessage>,
    stream: bool,
    /// llama-server does not send usage in streaming chunks without this
    /// (the 0-token stats); OpenAI-compatible servers ignore it safely.
    stream_options: StreamOptions,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    tools: Vec<ApiTool<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_effort: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    chat_template_kwargs: Option<ChatTemplateKwargs>,
}

#[derive(Serialize)]
struct ChatTemplateKwargs {
    enable_thinking: bool,
}

#[derive(Serialize)]
struct StreamOptions {
    include_usage: bool,
}

#[derive(Serialize)]
struct ApiTool<'a> {
    #[serde(rename = "type")]
    tool_type: &'a str,
    function: ApiToolFunction<'a>,
}

#[derive(Serialize)]
struct ApiToolFunction<'a> {
    name: &'a str,
    description: &'a str,
    parameters: crate::tools::schema_json::ToolSchemaParams,
}

/// Builds OpenAI wire messages from persisted history via the shared Strata
/// contract builder (valid object arguments, stable call ids, bound tool results,
/// late system rows in place, orphan closure).
pub(crate) fn push_raw_head_bounded(raw_head: &mut String, chunk: &[u8], cap: usize) {
    if raw_head.len() >= cap {
        return;
    }
    let room = cap.saturating_sub(raw_head.len());
    let lossy = String::from_utf8_lossy(chunk);
    let mut take = room.min(lossy.len());
    while take > 0 && !lossy.is_char_boundary(take) {
        take -= 1;
    }
    raw_head.push_str(&lossy[..take]);
}

pub(crate) fn fold_system_messages(
    messages: &[tessari_chat_core::chats::ChatMessage],
) -> Vec<crate::engines::wire_history::WireMessage> {
    super::wire_history::build_wire_messages(messages)
}

pub(crate) fn fold_system_messages_with_attachments(
    messages: &[tessari_chat_core::chats::ChatMessage],
    prepared: &std::collections::BTreeMap<String, tessari_chat_core::engines::PreparedAttachment>,
    supports_images: bool,
) -> Vec<crate::engines::wire_history::WireMessage> {
    super::wire_history::build_wire_messages_with_attachments(messages, prepared, supports_images)
}

#[derive(serde::Deserialize)]
struct ApiChunk {
    #[serde(default)]
    choices: Vec<ApiChoice>,
    usage: Option<ApiUsage>,
    // Strata sends {"error": {...}} frames mid-stream on failure and markers
    // on the terminal chunk; all handled in one deserialization pass.
    #[serde(default)]
    error: Option<ApiErrorObject>,
    #[serde(default)]
    strata_unread_tool_markup: Option<serde_json::Value>,
}

#[derive(serde::Deserialize)]
struct ApiErrorObject {
    message: String,
    #[serde(rename = "type")]
    kind: Option<String>,
}

#[derive(serde::Deserialize)]
struct ApiChoice {
    delta: Option<ApiDelta>,
    #[serde(default)]
    finish_reason: Option<String>,
    /// Moonshot/Kimi non-standard per-choice usage on finish chunks (`cloud_openai_kimi_issue3_tests.rs`).
    #[serde(default)]
    usage: Option<ApiUsage>,
}

#[derive(serde::Deserialize)]
struct ApiDelta {
    content: Option<String>,
    /// DeepSeek-style reasoning field used by OpenAI-compatible servers.
    reasoning_content: Option<String>,
    /// OpenAI-style reasoning field (o-series and pass-through servers).
    reasoning: Option<String>,
    #[serde(default)]
    tool_calls: Vec<ApiToolCallFragment>,
}

#[derive(serde::Deserialize)]
struct ApiToolCallFragment {
    index: Option<u64>,
    id: Option<String>,
    #[serde(rename = "function")]
    function: Option<ApiToolCallFunction>,
}

#[derive(serde::Deserialize)]
struct ApiToolCallFunction {
    name: Option<String>,
    arguments: Option<String>,
}

#[derive(serde::Deserialize)]
struct ApiUsage {
    #[serde(default)]
    prompt_tokens: u64,
    #[serde(default)]
    completion_tokens: u64,
    /// OpenAI/DeepSeek breakdown: reasoning tokens inside the completion
    /// count (reported by llama.cpp b13640+ and Strata's serve layer).
    #[serde(default)]
    completion_tokens_details: Option<ApiCompletionDetails>,
}

#[derive(serde::Deserialize)]
struct ApiCompletionDetails {
    reasoning_tokens: Option<u64>,
}

impl Engine for OpenAiCompatibleEngine {
    fn stream_chat(&self, request: ChatRequest) -> BoxStream<'_, CoreResult<EngineEvent>> {
        let model = if request.model.trim().is_empty() {
            self.default_model.clone()
        } else {
            request.model.clone()
        };
        let api_messages = fold_system_messages(&request.messages);
        let tools: Vec<ApiTool<'_>> = request
            .tools
            .iter()
            .map(|tool| ApiTool {
                tool_type: "function",
                function: ApiToolFunction {
                    name: &tool.name,
                    description: &tool.description,
                    parameters: serde_json::from_str(&tool.parameters_json).unwrap_or_default(),
                },
            })
            .collect();
        let body = ApiRequest {
            model: &model,
            messages: api_messages,
            stream: true,
            stream_options: StreamOptions {
                include_usage: true,
            },
            tools,
            reasoning_effort: request.effort.map(|effort| effort.as_str()),
            chat_template_kwargs: if request.thinking_off {
                Some(ChatTemplateKwargs {
                    enable_thinking: false,
                })
            } else {
                None
            },
        };
        let url = format!("{}/chat/completions", self.base_url);
        let mut builder = self.client.post(&url).json(&body);
        if let Some(api_key) = &self.api_key {
            builder = builder.bearer_auth(api_key);
        }

        // The SSE body is parsed incrementally: every parsed event is yielded
        // as it arrives (buffering the whole body here would defeat live
        // token streaming upstream).
        enum SseState {
            Start,
            Reading {
                bytes: std::pin::Pin<
                    Box<dyn futures::Stream<Item = Result<bytes::Bytes, reqwest::Error>> + Send>,
                >,
                parser: SseParser,
                pending: std::collections::VecDeque<CoreResult<EngineEvent>>,
                decoder: Box<StreamDecoder>,
                done_reading: bool,
                /// Whether any content/usage/tool fragment arrived — an HTTP 200
                /// with an empty body must not pass for a finished reply.
                saw_output: bool,
                /// Raw body head (first ~2 KiB), attached to the empty-stream
                /// error so the cause is visible.
                raw_head: String,
            },
            Failed,
        }

        Box::pin(
            stream::unfold((SseState::Start, Some(builder)), move |(state, builder)| {
                async move {
                    match state {
                        SseState::Start => {
                            let builder = builder.expect("start state carries the request");
                            match builder.send().await {
                                Ok(response) => {
                                    let status = response.status();
                                    if !status.is_success() {
                                        let body = response.text().await.unwrap_or_default();
                                        return Some((
                                            Some(Err(tessari_chat_core::Error::Engine(format!(
                                                "{status}: {body}"
                                            )))),
                                            (SseState::Failed, None),
                                        ));
                                    }
                                    Some((
                                        None,
                                        (
                                            SseState::Reading {
                                                bytes: Box::pin(response.bytes_stream()),
                                                parser: SseParser::new(),
                                                pending: std::collections::VecDeque::new(),
                                                decoder: Box::new(StreamDecoder::default()),
                                                done_reading: false,
                                                saw_output: false,
                                                raw_head: String::new(),
                                            },
                                            None,
                                        ),
                                    ))
                                }
                                Err(error) => Some((
                                    Some(Err(tessari_chat_core::Error::Engine(format!(
                                        "local model request failed: {}",
                                        super::cloud_chat_common::transport_error_chain(&error)
                                    )))),
                                    (SseState::Failed, None),
                                )),
                            }
                        }
                        SseState::Reading {
                            mut bytes,
                            mut parser,
                            mut pending,
                            mut decoder,
                            mut done_reading,
                            mut saw_output,
                            mut raw_head,
                        } => {
                            while pending.is_empty() {
                                if done_reading || decoder.done_emitted || decoder.failed {
                                    return None;
                                }
                                match bytes.next().await {
                                    Some(Ok(chunk)) => {
                                        push_raw_head_bounded(&mut raw_head, &chunk, 2048);
                                        for event in parser.feed(&chunk) {
                                            let outcome = decoder.push(&mut pending, &event.data);
                                            saw_output |= outcome.output;
                                        }
                                    }
                                    Some(Err(error)) => {
                                        return Some((
                                            Some(Err(tessari_chat_core::Error::Engine(format!(
                                                "local model stream read failed: {}",
                                                super::cloud_chat_common::transport_error_chain(&error)
                                            )))),
                                            (SseState::Failed, None),
                                        ));
                                    }
                                    None => {
                                        done_reading = true;
                                        for event in parser.finish() {
                                            if decoder.failed {
                                                break;
                                            }
                                            let outcome = decoder.push(&mut pending, &event.data);
                                            saw_output |= outcome.output;
                                        }
                                        let had_tool_fragments = decoder.has_tool_fragments();
                                        decoder.finalize(&mut pending);
                                        if !saw_output
                                            && !had_tool_fragments
                                            && !decoder.failed
                                            && decoder.unread_seen
                                        {
                                            // No content/usage but unread fragments: surfaced via UnreadToolCall.
                                        } else if !saw_output
                                            && !had_tool_fragments
                                            && !decoder.failed
                                        {
                                            let head = if raw_head.trim().is_empty() {
                                                "(body empty)".to_string()
                                            } else {
                                                format!("raw body head: {}", raw_head.trim())
                                            };
                                            // Insert the error before the final Done.
                                            if pending
                                                .back()
                                                .is_some_and(|e| matches!(e, Ok(EngineEvent::Done)))
                                            {
                                                pending.pop_back();
                                            }
                                            pending.push_back(Err(
                                                tessari_chat_core::Error::Engine(format!(
                                                    "engine returned an empty stream (HTTP 200, no content, no usage) — the server accepted the request but produced nothing; {head}"
                                                )),
                                            ));
                                            pending.push_back(Ok(EngineEvent::Done));
                                        }
                                    }
                                }
                            }
                            let event = pending.pop_front();
                            Some((
                                event,
                                (
                                    SseState::Reading {
                                        bytes,
                                        parser,
                                        pending,
                                        decoder,
                                        done_reading,
                                        saw_output,
                                        raw_head,
                                    },
                                    None,
                                ),
                            ))
                        }
                        SseState::Failed => None,
                    }
                }
            })
            .filter_map(|item| async move { item }),
        )
    }
    fn context_window(&self) -> Option<u64> {
        self.context_window
    }
}

/// Buffered fragments of one streamed tool call: (id, name parts, arguments).
type BufferedToolCall = (Option<String>, Option<String>, String);

/// Incremental OpenAI SSE tool/terminal decoder (Strata openai_collect contract):
/// merges tool_call fragments by stream index (array position when index is
/// absent), concatenates name and argument fragments, validates that arguments
/// form a JSON object before emitting a ToolCall, and emits buffered results
/// BEFORE Done. Parses error frames and markers in the same single pass.
#[derive(Default)]
pub(crate) struct StreamDecoder {
    tool_calls: std::collections::BTreeMap<u64, BufferedToolCall>,
    drafts: std::collections::BTreeMap<u64, tessari_chat_core::engines::ToolDraft>,
    last_draft_emit: std::collections::BTreeMap<u64, std::time::Instant>,
    finish_reason: Option<String>,
    unread_marker: bool,
    flushed: bool,
    pub(crate) done_emitted: bool,
    pub(crate) failed: bool,
    emitted_tool_calls: usize,
    unread_seen: bool,
    last_usage_emitted: Option<(u64, u64, u64)>,
}

pub(crate) struct ChunkOutcome {
    output: bool,
}

impl StreamDecoder {
    pub(crate) fn has_tool_fragments(&self) -> bool {
        !self.tool_calls.is_empty()
    }

    pub(crate) fn push(
        &mut self,
        output: &mut std::collections::VecDeque<CoreResult<EngineEvent>>,
        data: &str,
    ) -> ChunkOutcome {
        self.push_at(output, data, std::time::Instant::now())
    }

    fn push_at(
        &mut self,
        output: &mut std::collections::VecDeque<CoreResult<EngineEvent>>,
        data: &str,
        now: std::time::Instant,
    ) -> ChunkOutcome {
        if self.failed {
            return ChunkOutcome { output: false };
        }
        if data.trim() == "[DONE]" {
            self.finalize(output);
            return ChunkOutcome { output: false };
        }
        match serde_json::from_str::<ApiChunk>(data) {
            Ok(chunk) => {
                if let Some(err) = chunk.error {
                    let text = match err.kind.filter(|k| !k.trim().is_empty()) {
                        Some(kind) => format!("{kind}: {}", err.message),
                        None => err.message,
                    };
                    output.push_back(Err(tessari_chat_core::Error::Engine(format!(
                        "engine stream error: {text}"
                    ))));
                    self.failed = true;
                    return ChunkOutcome { output: true };
                }
                let mut saw_output = false;
                let mut draft_deltas: Vec<(u64, String)> = Vec::new();
                if chunk.strata_unread_tool_markup.is_some() {
                    self.unread_marker = true;
                    saw_output = true;
                }
                if chunk.usage.is_some() {
                    saw_output = true;
                }
                let reasoning_of = |u: &ApiUsage| {
                    u.completion_tokens_details
                        .as_ref()
                        .and_then(|d| d.reasoning_tokens)
                        .unwrap_or(0)
                };
                let top_usage: Option<(u64, u64, u64)> = chunk
                    .usage
                    .as_ref()
                    .map(|u| (u.prompt_tokens, u.completion_tokens, reasoning_of(u)));
                let choice_usage: Option<(u64, u64, u64)> = chunk
                    .choices
                    .iter()
                    .filter_map(|c| c.usage.as_ref())
                    .find(|u| u.prompt_tokens > 0)
                    .map(|u| (u.prompt_tokens, u.completion_tokens, reasoning_of(u)));
                let selected_usage = match (top_usage, choice_usage) {
                    (Some(t), Some(c)) if t.0 == 0 && c.0 > 0 => Some(c),
                    (Some(t), _) => Some(t),
                    (None, c) => c,
                };
                if let Some((pt, ct, rt)) = selected_usage {
                    if pt > 0 && self.last_usage_emitted != Some((pt, ct, rt)) {
                        self.last_usage_emitted = Some((pt, ct, rt));
                        output.push_back(Ok(EngineEvent::Usage {
                            prompt_tokens: pt,
                            completion_tokens: ct,
                            reasoning_tokens: rt,
                        }));
                    }
                }
                for choice in chunk.choices {
                    if let Some(reason) = choice.finish_reason.filter(|r| !r.trim().is_empty()) {
                        self.finish_reason = Some(reason);
                    }
                    if let Some(delta) = choice.delta {
                        if let Some(reasoning) = delta
                            .reasoning_content
                            .or(delta.reasoning)
                            .filter(|text| !text.is_empty())
                        {
                            saw_output = true;
                            output.push_back(Ok(EngineEvent::Reasoning { delta: reasoning }));
                        }
                        if let Some(content) = delta.content {
                            if !content.is_empty() {
                                saw_output = true;
                                output.push_back(Ok(EngineEvent::Token { delta: content }));
                            }
                        }
                        for (position, fragment) in delta.tool_calls.into_iter().enumerate() {
                            saw_output = true;
                            let index = fragment
                                .index
                                .unwrap_or_else(|| u64::try_from(position).unwrap_or(0));
                            let entry =
                                self.tool_calls
                                    .entry(index)
                                    .or_insert((None, None, String::new()));
                            if let Some(id) = fragment.id.filter(|id| !id.is_empty()) {
                                entry.0 = Some(id);
                            }
                            if let Some(function) = fragment.function {
                                if let Some(name) = function.name.filter(|name| !name.is_empty()) {
                                    entry.1.get_or_insert_with(String::new).push_str(&name);
                                }
                                if let Some(arguments) =
                                    function.arguments.filter(|args| !args.is_empty())
                                {
                                    entry.2.push_str(&arguments);
                                    draft_deltas.push((index, arguments));
                                }
                            }
                        }
                    }
                }
                // Live ToolDraft snapshots: latest-value coalesced at most once per 300 ms
                // per stream index using injected clock `now` (deterministic tests).
                // Loss accounting: drafts are advisory UI progress only; every complete
                // tool call is still delivered exactly once in `finalize` as `ToolCall`.
                for (index, args_delta) in draft_deltas {
                    let Some((id_so_far, name_so_far, _)) = self.tool_calls.get(&index) else {
                        continue;
                    };
                    let id_for_event = id_so_far.clone().unwrap_or_default();
                    let name_for_event = name_so_far.clone().unwrap_or_default();
                    let draft = self
                        .drafts
                        .entry(index)
                        .or_insert_with(|| tessari_chat_core::engines::ToolDraft::new(""));
                    draft.add(&args_delta);
                    draft.set_name(&name_for_event);
                    let due = self
                        .last_draft_emit
                        .get(&index)
                        .map(|prev| {
                            now.saturating_duration_since(*prev)
                                >= std::time::Duration::from_millis(300)
                        })
                        .unwrap_or(true);
                    if due {
                        let bytes = draft.bytes();
                        let lines = draft.lines();
                        let target = draft.target().to_string();
                        let tail = draft.tail_lines(3).join("\n");
                        output.push_back(Ok(EngineEvent::ToolDraft {
                            index,
                            id: id_for_event,
                            name: name_for_event,
                            target,
                            bytes,
                            lines,
                            tail,
                        }));
                        self.last_draft_emit.insert(index, now);
                    }
                }
                ChunkOutcome { output: saw_output }
            }
            Err(error) => {
                output.push_back(Err(tessari_chat_core::Error::Engine(format!(
                    "malformed chunk: {error}"
                ))));
                ChunkOutcome { output: false }
            }
        }
    }

    /// Emits buffered valid tool calls, at most one UnreadToolCall, FinishReason
    /// (when reported) and exactly one Done. Idempotent.
    pub(crate) fn finalize(
        &mut self,
        output: &mut std::collections::VecDeque<CoreResult<EngineEvent>>,
    ) {
        if self.flushed {
            return;
        }
        self.flushed = true;
        let mut unread = 0usize;
        for (index, (id, name, args_raw)) in std::mem::take(&mut self.tool_calls) {
            let name = name.filter(|n| !n.trim().is_empty());
            let Some(name) = name else {
                unread += 1;
                continue;
            };
            let trimmed = args_raw.trim();
            let arguments = if trimmed.is_empty() {
                "{}".to_string()
            } else {
                match serde_json::from_str::<serde_json::Value>(&args_raw) {
                    Ok(serde_json::Value::Object(_)) => args_raw,
                    // Partial or non-object JSON: never execute (Strata #211).
                    _ => {
                        unread += 1;
                        continue;
                    }
                }
            };
            let id = id
                .filter(|value| !value.is_empty())
                .unwrap_or_else(|| format!("call_{index}"));
            output.push_back(Ok(EngineEvent::ToolCall {
                id,
                name,
                arguments,
            }));
            self.emitted_tool_calls += 1;
        }
        self.drafts.clear();
        self.last_draft_emit.clear();
        if unread > 0 || self.unread_marker {
            self.unread_seen = true;
            output.push_back(Ok(EngineEvent::UnreadToolCall));
        }
        if let Some(reason) = self.finish_reason.take() {
            output.push_back(Ok(EngineEvent::FinishReason { reason }));
        }
        output.push_back(Ok(EngineEvent::Done));
        self.done_emitted = true;
    }
}

#[cfg(test)]
mod tests {
    use tessari_chat_core::chats::{ChatMessage, Role};
    use tessari_chat_types::ChatId;

    #[test]
    fn api_tool_serialization_keeps_dsh_property_order() {
        let spec = crate::tools::tool_specs()
            .into_iter()
            .find(|s| s.name == "write")
            .expect("write spec exists");
        let parameters = serde_json::from_str(&spec.parameters_json).expect("valid params");
        let tool = super::ApiToolFunction {
            name: &spec.name,
            description: &spec.description,
            parameters,
        };
        let serialized = serde_json::to_string(&tool).expect("serialize tool function");
        let start = serialized
            .find("\"properties\":{")
            .expect("properties start")
            + "\"properties\":{".len();
        let end = serialized.find("},\"required\"").expect("properties end");
        assert!(end > start, "well-formed properties slice: {serialized}");
        let slice = &serialized[start..end];
        let fp = slice.find("\"file_path\":").expect("file_path key");
        let ct = slice.find("\"content\":").expect("content key");
        assert!(
            fp < ct,
            "HTTP tool schema must keep file_path before content, got: {slice}"
        );
    }

    fn make(role: Role, content: &str) -> ChatMessage {
        ChatMessage::new(
            tessari_chat_types::MessageId::new(),
            ChatId::new(),
            role,
            content.to_string(),
            std::time::SystemTime::now(),
        )
        .expect("message")
    }

    #[test]
    fn tool_turns_use_protocol_tool_messages() {
        // The persisted machine turn (⚒ + JSON) becomes an assistant message
        // carrying tool_calls; each following tool result becomes a
        // role:"tool" message bound by tool_call_id — the result stays
        // attached to its call instead of folding into a leading system blob.
        let messages = vec![
            make(Role::User, "read the file"),
            make(
                Role::Assistant,
                "\u{2692} [{\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\\\"a.txt\\\"}\"}]",
            ),
            make(Role::System, "[tool read_file a.txt] file body here"),
            make(Role::Assistant, "done"),
        ];
        let folded = fold_system_messages(&messages);
        assert_eq!(folded.len(), 4);
        assert_eq!(folded[0].role, "user");
        let calls = folded[1].tool_calls.as_ref().expect("tool_calls");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "read_file");
        assert_eq!(calls[0].id, "call_1_0");
        assert!(folded[1].content.is_none());
        assert_eq!(folded[2].role, "tool");
        assert_eq!(folded[2].tool_call_id.as_deref(), Some("call_1_0"));
        assert!(folded[2]
            .content
            .as_ref()
            .expect("tool content")
            .contains("file body here"));
        assert_eq!(folded[3].role, "assistant");
    }

    use super::*;

    #[test]
    fn system_messages_fold_into_one_leading_block() {
        use tessari_chat_core::chats::{ChatMessage, Role};
        use tessari_chat_types::ChatId;
        let chat = ChatId::new();
        let make = |role, text: &str| {
            ChatMessage::new(
                tessari_chat_types::MessageId::new(),
                chat,
                role,
                text.to_string(),
                std::time::SystemTime::now(),
            )
            .expect("message")
        };
        let messages = vec![
            make(Role::System, "lead base"),
            make(Role::User, "hello"),
            make(Role::Assistant, "hi"),
            make(Role::System, "extra rules"),
            make(Role::User, "next"),
            make(Role::System, "skills note"),
        ];
        let folded = fold_system_messages(&messages);
        assert_eq!(folded.len(), 6);
        assert_eq!(folded[0].role, "system");
        // Non-leading System notes become role:"user" in place (Strata rule), so
        // only the leading message has role system and late notes stay in position.
        assert_eq!(folded[3].role, "user");
        assert_eq!(folded[3].content.as_deref(), Some("extra rules"));
        assert_eq!(folded[5].content.as_deref(), Some("skills note"));
        assert_eq!(folded[1].role, "user");
        assert_eq!(folded[2].role, "assistant");
        assert_eq!(folded[3].role, "user");
    }

    #[test]
    fn no_system_messages_means_no_leading_block() {
        use tessari_chat_core::chats::{ChatMessage, Role};
        use tessari_chat_types::ChatId;
        let chat = ChatId::new();
        let make = |role, text: &str| {
            ChatMessage::new(
                tessari_chat_types::MessageId::new(),
                chat,
                role,
                text.to_string(),
                std::time::SystemTime::now(),
            )
            .expect("message")
        };
        let messages = vec![make(Role::User, "a"), make(Role::Assistant, "b")];
        let folded = fold_system_messages(&messages);
        assert_eq!(folded.len(), 2);
        assert!(folded.iter().all(|message| message.role != "system"));
    }

    #[test]
    fn tool_call_fragments_reassemble_across_chunks() {
        let mut decoder = StreamDecoder::default();
        let mut output = std::collections::VecDeque::new();
        let first = r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","function":{"name":"run_","arguments":"{\"command\": \""}}]}}]}"#;
        let second = r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"command","arguments":"ls -la\"}"}}]}}]}"#;
        let saw1 = decoder.push(&mut output, first).output;
        let saw2 = decoder.push(&mut output, second).output;
        assert!(saw1 && saw2, "tool fragments count as output");
        assert!(
            output
                .iter()
                .all(|e| !matches!(e, Ok(EngineEvent::ToolCall { .. }))),
            "no ToolCall before stream finalizes (live ToolDraft previews are allowed)"
        );
        assert!(
            output
                .iter()
                .any(|e| matches!(e, Ok(EngineEvent::ToolDraft { .. }))),
            "live ToolDraft preview emitted while call streams"
        );
        decoder.finalize(&mut output);
        let remaining: Vec<_> = output
            .into_iter()
            .filter(|e| !matches!(e, Ok(EngineEvent::ToolDraft { .. })))
            .collect();
        assert_eq!(
            remaining.len(),
            2,
            "one ToolCall then Done after filtering drafts: {remaining:?}"
        );
        match &remaining[0] {
            Ok(EngineEvent::ToolCall {
                id,
                name,
                arguments,
            }) => {
                assert_eq!(id, "call_1");
                assert_eq!(name, "run_command");
                assert_eq!(arguments, r#"{"command": "ls -la"}"#);
            }
            other => panic!("expected ToolCall, got {other:?}"),
        }
        assert!(matches!(remaining[1], Ok(EngineEvent::Done)));
    }

    #[test]
    fn done_flushes_buffered_tool_calls_first() {
        let mut decoder = StreamDecoder::default();
        let mut output = std::collections::VecDeque::new();
        decoder.push(
            &mut output,
            r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"run_command","arguments":"{}"}}]}}]}"#,
        );
        decoder.push(&mut output, "[DONE]");
        assert!(decoder.done_emitted);
        assert!(decoder.tool_calls.is_empty(), "buffer drained at [DONE]");
        let completion_events: Vec<_> = output
            .iter()
            .filter(|e| !matches!(e, Ok(EngineEvent::ToolDraft { .. })))
            .collect();
        assert_eq!(completion_events.len(), 2);
        match &completion_events[0] {
            Ok(EngineEvent::ToolCall { name, .. }) => assert_eq!(name, "run_command"),
            other => panic!("ToolCall must be first completion event: {other:?}"),
        }
        assert!(matches!(completion_events[1], Ok(EngineEvent::Done)));
        // All ToolDraft previews precede ToolCall (never interleaved after flush begins).
        let mut seen_call = false;
        for ev in output.iter().flatten() {
            if matches!(ev, EngineEvent::ToolCall { .. }) {
                seen_call = true;
            } else if matches!(ev, EngineEvent::ToolDraft { .. }) {
                assert!(!seen_call, "no ToolDraft emitted after ToolCall");
            }
        }
    }

    #[test]
    fn tool_serializes_with_openai_type_key() {
        // Regression: the wire format requires "type":"function"; with the
        // default serde field naming the request carried "tool_type" and
        // the server rejected every chat request that included tools.
        let tool = ApiTool {
            tool_type: "function",
            function: ApiToolFunction {
                name: "list_files",
                description: "Lists files",
                parameters: Default::default(),
            },
        };
        let json = serde_json::to_value(&tool).expect("tool serializes");
        assert_eq!(json["type"], "function");
        assert_eq!(json["function"]["name"], "list_files");
        assert!(json.get("tool_type").is_none());
    }

    #[test]
    fn reasoning_effort_serializes_only_when_set() {
        let message = crate::engines::wire_history::WireMessage {
            content_parts: None,
            role: "user".to_string(),
            content: Some("hi".to_string()),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        };
        let none = ApiRequest {
            model: "m",
            messages: vec![message],
            stream: true,
            stream_options: StreamOptions {
                include_usage: true,
            },
            tools: Vec::new(),
            reasoning_effort: None,
            chat_template_kwargs: None,
        };
        let json = serde_json::to_value(&none).expect("request serializes");
        assert!(json.get("reasoning_effort").is_none());

        let some = ApiRequest {
            reasoning_effort: Some("xhigh"),
            ..none
        };
        let json = serde_json::to_value(&some).expect("request serializes");
        assert_eq!(json["reasoning_effort"], "xhigh");
    }

    #[test]
    fn reasoning_fields_parse_into_reasoning_events() {
        // Servers emit either DeepSeek-style "reasoning_content" or an
        // OpenAI-style "reasoning" delta; both must surface as Reasoning.
        for field in ["reasoning_content", "reasoning"] {
            let chunk = format!(r#"{{"choices":[{{"delta":{{"{field}":"let me think"}}}}]}}"#);
            let mut output = std::collections::VecDeque::new();
            let mut decoder = StreamDecoder::default();
            let outcome = decoder.push(&mut output, &chunk);
            assert!(outcome.output, "reasoning delta counts as output");
            match output.pop_front() {
                Some(Ok(EngineEvent::Reasoning { delta })) => {
                    assert_eq!(delta, "let me think");
                }
                other => panic!("unexpected event for {field}: {other:?}"),
            }
        }
    }

    fn args_chunk(arguments: &str, first: bool) -> String {
        let call = if first {
            serde_json::json!({"index": 0, "id": "call_0", "type": "function", "function": {"name": "write", "arguments": arguments}})
        } else {
            serde_json::json!({"index": 0, "function": {"arguments": arguments}})
        };
        serde_json::json!({"choices": [{"delta": {"tool_calls": [call]}}]}).to_string()
    }

    #[test]
    fn tool_draft_emission_throttles_at_300ms_with_injected_clock_and_delivers_final_call() {
        let base = std::time::Instant::now();
        let mut dec = StreamDecoder::default();
        let mut out = std::collections::VecDeque::new();

        dec.push_at(
            &mut out,
            &args_chunk(r#"{"file_path":"a.txt","content":"hello"#, true),
            base,
        );
        let drafts1: Vec<_> = out
            .iter()
            .filter_map(|e| match e {
                Ok(EngineEvent::ToolDraft { bytes, target, .. }) => Some((*bytes, target.clone())),
                _ => None,
            })
            .collect();
        assert_eq!(
            drafts1,
            vec![(5, "a.txt".to_string())],
            "first draft emitted immediately: {drafts1:?}"
        );

        // +100ms: throttled (<300ms) — no ToolDraft emitted.
        dec.push_at(
            &mut out,
            &args_chunk(" world", false),
            base + std::time::Duration::from_millis(100),
        );
        let count_after_100 = out
            .iter()
            .filter(|e| matches!(e, Ok(EngineEvent::ToolDraft { .. })))
            .count();
        assert_eq!(count_after_100, 1, "throttled below 300ms");

        // +350ms: emitted with updated bytes/lines.
        dec.push_at(
            &mut out,
            &args_chunk(r#"\nmore"#, false),
            base + std::time::Duration::from_millis(350),
        );
        let drafts2: Vec<(u64, u64, String)> = out
            .iter()
            .filter_map(|e| match e {
                Ok(EngineEvent::ToolDraft {
                    bytes, lines, tail, ..
                }) => Some((*bytes, *lines, tail.clone())),
                _ => None,
            })
            .collect();
        assert_eq!(drafts2.len(), 2, "second draft after 300ms: {drafts2:?}");
        assert_eq!(drafts2[1].0, 16, "bytes of 'hello world\\nmore'");
        assert_eq!(drafts2[1].1, 2, "two lines");

        // Close arguments and stream end: final ToolCall must arrive once with full JSON.
        dec.push_at(
            &mut out,
            &args_chunk(r#""}"#, false),
            base + std::time::Duration::from_millis(360),
        );
        dec.push(&mut out, "[DONE]");
        let tool_calls: Vec<_> = out
            .iter()
            .filter_map(|e| match e {
                Ok(EngineEvent::ToolCall {
                    id,
                    name,
                    arguments,
                }) => Some((id.clone(), name.clone(), arguments.clone())),
                _ => None,
            })
            .collect();
        assert_eq!(tool_calls.len(), 1, "exactly one final ToolCall");
        assert_eq!(tool_calls[0].0, "call_0");
        assert_eq!(tool_calls[0].1, "write");
        let parsed: serde_json::Value =
            serde_json::from_str(&tool_calls[0].2).expect("valid json object");
        assert_eq!(parsed["content"], "hello world\nmore");
        assert_eq!(parsed["file_path"], "a.txt");
        assert!(dec.drafts.is_empty(), "drafts map freed on finalize");
        assert!(out.iter().any(|e| matches!(e, Ok(EngineEvent::Done))));
    }

    #[test]
    fn push_raw_head_bounded_never_panics_mid_char_and_respects_cap() {
        let mut raw = String::new();
        let mut chunk = vec![b'a'; 2047];
        // UTF-8 bytes for multi-byte Cyrillic letters plus a 4-byte emoji straddling byte 2048.
        chunk.extend_from_slice(&[0xd0, 0xbc, 0xd0, 0xb8, 0xd1, 0x80, 0xf0, 0x9f, 0x9a, 0x80]);
        push_raw_head_bounded(&mut raw, &chunk, 2048);
        assert_eq!(raw.len(), 2047, "cut backs off to char boundary before cap");
        assert!(raw.is_char_boundary(raw.len()));
        assert!(raw.ends_with(&"a".repeat(64)));
        push_raw_head_bounded(&mut raw, b"more", 2048);
        assert_eq!(raw.len(), 2048, "fills remaining room up to exact cap");
        push_raw_head_bounded(&mut raw, b"overflow", 2048);
        assert_eq!(raw.len(), 2048, "already-full buffer never exceeds cap");
        let mut split = String::new();
        push_raw_head_bounded(&mut split, &[0xe2, 0x82], 16);
        assert_eq!(
            split.len(),
            3,
            "incomplete trailing sequence replaced by single U+FFFD"
        );
        assert!(split.is_char_boundary(split.len()));
    }
}
