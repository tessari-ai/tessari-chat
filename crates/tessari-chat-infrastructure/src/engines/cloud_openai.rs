//! Cloud OpenAI-compatible chat completions `Engine` adapter.

use std::collections::{BTreeMap, VecDeque};
use std::pin::Pin;

use futures::stream::{self, BoxStream, StreamExt};
use serde::Serialize;
use tessari_chat_core::engines::{ChatRequest, Engine, EngineEvent};
use tessari_chat_core::Error as CoreError;
use tessari_chat_types::EngineId;

use super::cloud_chat_common::{
    bounded_error_body_message, build_chat_client, post_json_bytes, redact_core_err,
    redacted_reqwest_error,
};
use super::cloud_http::{
    build_chat_headers_openai, ensure_not_own_server, redacted_excerpt, validate_http_base_url,
};
use super::openai::{fold_system_messages_with_attachments, StreamDecoder};
use super::sse::SseParser;
use super::wire_history::WireMessage;

const MAX_ERR_CHARS: usize = 300;
const RAW_HEAD_CAP_BYTES: usize = 2048;

#[derive(Serialize)]
struct CloudToolFunction<'a> {
    name: &'a str,
    description: &'a str,
    parameters: crate::tools::schema_json::ToolSchemaParams,
}

#[derive(Serialize)]
struct CloudTool<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    function: CloudToolFunction<'a>,
}

#[derive(Serialize)]
struct CloudStreamOptions {
    include_usage: bool,
}

/// Cloud chat body with OpenAI `stream_options.include_usage` and without local-only `chat_template_kwargs` or sampling fields.
#[derive(Serialize)]
struct CloudChatBody<'a> {
    model: &'a str,
    messages: Vec<WireMessage>,
    stream: bool,
    stream_options: CloudStreamOptions,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    tools: Vec<CloudTool<'a>>,
}

/// Cloud OpenAI chat completions engine binding a specific model id on the wire.
pub struct CloudOpenAiEngine {
    base_url: String,
    model_id: String,
    api_key: String,
    headers: Vec<(String, String)>,
    client: reqwest::Client,
    context_window: Option<u64>,
    supports_images: bool,
}

impl CloudOpenAiEngine {
    /// Builds a cloud OpenAI engine after validating base URL, model and own-server guard.
    pub fn new(
        _id: EngineId,
        base_url: String,
        model_id: String,
        api_key: String,
        custom_headers: BTreeMap<String, String>,
        own_server_ports: &[u16],
    ) -> Result<Self, CoreError> {
        if model_id.trim().is_empty() {
            return Err(CoreError::Validation("cloud model id must be non-empty"));
        }
        let clean_base = validate_http_base_url(
            &tessari_chat_types::normalize_kimi_coding_base_url(&base_url),
        )
        .map_err(|e| {
            CoreError::Engine(redacted_excerpt(
                &format!("validation: {e}"),
                &api_key,
                MAX_ERR_CHARS,
            ))
        })?;
        ensure_not_own_server(&clean_base, own_server_ports).map_err(|e| {
            CoreError::Engine(redacted_excerpt(
                &format!("validation: {e}"),
                &api_key,
                MAX_ERR_CHARS,
            ))
        })?;
        let headers = build_chat_headers_openai(&api_key, &custom_headers);
        let client = build_chat_client()?;
        Ok(Self {
            base_url: clean_base,
            model_id: model_id.trim().to_string(),
            api_key,
            headers,
            client,
            context_window: None,
            supports_images: false,
        })
    }

    /// Sets the context window reported to the app and Server proxy.
    pub fn with_context_window(mut self, context_window: u64) -> Self {
        self.context_window = Some(context_window);
        self
    }

    /// Sets whether this cloud model route accepts image input.
    pub fn with_supports_images(mut self, supports_images: bool) -> Self {
        self.supports_images = supports_images;
        self
    }
}

pub(crate) fn build_openai_body_json(
    request: &ChatRequest,
    model_id: &str,
    supports_images: bool,
) -> Result<Vec<u8>, CoreError> {
    let messages = fold_system_messages_with_attachments(
        &request.messages,
        &request.prepared_attachments,
        supports_images,
    );
    let tools: Vec<CloudTool<'_>> = request
        .tools
        .iter()
        .map(|tool| CloudTool {
            kind: "function",
            function: CloudToolFunction {
                name: &tool.name,
                description: &tool.description,
                parameters: serde_json::from_str(&tool.parameters_json).unwrap_or_default(),
            },
        })
        .collect();
    let body = CloudChatBody {
        model: model_id,
        messages,
        stream: true,
        stream_options: CloudStreamOptions {
            include_usage: true,
        },
        tools,
    };
    serde_json::to_vec(&body).map_err(|e| {
        CoreError::Engine(redacted_excerpt(
            &format!("cloud body encode error: {e}"),
            "",
            MAX_ERR_CHARS,
        ))
    })
}

enum OaiStreamState {
    Start,
    Reading {
        bytes: Pin<Box<dyn futures::Stream<Item = Result<bytes::Bytes, reqwest::Error>> + Send>>,
        parser: SseParser,
        pending: VecDeque<tessari_chat_core::Result<EngineEvent>>,
        decoder: Box<StreamDecoder>,
        done_reading: bool,
        saw_output: bool,
        raw_head: Vec<u8>,
    },
    Failed,
}

impl Engine for CloudOpenAiEngine {
    fn stream_chat(
        &self,
        request: ChatRequest,
    ) -> BoxStream<'_, tessari_chat_core::Result<EngineEvent>> {
        let body_bytes =
            match build_openai_body_json(&request, &self.model_id, self.supports_images) {
                Ok(b) => b,
                Err(e) => {
                    return Box::pin(stream::iter(vec![Err(redact_core_err(e, &self.api_key))]));
                }
            };
        let url = format!("{}/chat/completions", self.base_url);
        let builder = post_json_bytes(&self.client, &url, body_bytes, &self.headers);
        let key_for_stream = self.api_key.clone();

        Box::pin(
            stream::unfold((OaiStreamState::Start, Some(builder)), move |(state, builder_opt)| {
                let key = key_for_stream.clone();
                async move {
                    match state {
                        OaiStreamState::Start => {
                            let Some(builder) = builder_opt else {
                                return Some((
                                    Some(Err(CoreError::Engine("cloud request builder missing".to_string()))),
                                    (OaiStreamState::Failed, None),
                                ));
                            };
                            match builder.send().await {
                                Ok(response) => {
                                    let status = response.status();
                                    if !status.is_success() {
                                        let msg = bounded_error_body_message(response, &key).await;
                                        return Some((
                                            Some(Err(CoreError::Engine(msg))),
                                            (OaiStreamState::Failed, None),
                                        ));
                                    }
                                    Some((
                                        None,
                                        (
                                            OaiStreamState::Reading {
                                                bytes: Box::pin(response.bytes_stream()),
                                                parser: SseParser::new(),
                                                pending: VecDeque::new(),
                                                decoder: Box::new(StreamDecoder::default()),
                                                done_reading: false,
                                                saw_output: false,
                                                raw_head: Vec::new(),
                                            },
                                            None,
                                        ),
                                    ))
                                }
                                Err(error) => {
                                    let err = redacted_reqwest_error(&error, &key, MAX_ERR_CHARS);
                                    Some((Some(Err(err)), (OaiStreamState::Failed, None)))
                                }
                            }
                        }
                        OaiStreamState::Reading {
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
                                        if raw_head.len() < RAW_HEAD_CAP_BYTES {
                                            let room = RAW_HEAD_CAP_BYTES.saturating_sub(raw_head.len());
                                            let take = chunk.len().min(room);
                                            if let Some(slice) = chunk.get(..take) {
                                                raw_head.extend_from_slice(slice);
                                            }
                                        }
                                        for event in parser.feed(&chunk) {
                                            if decoder.failed {
                                                break;
                                            }
                                            let _ = decoder.push(&mut pending, &event.data);
                                        }
                                        if !pending.is_empty() {
                                            saw_output = true;
                                        }
                                    }
                                    Some(Err(error)) => {
                                        let err = redacted_reqwest_error(&error, &key, MAX_ERR_CHARS);
                                        return Some((Some(Err(err)), (OaiStreamState::Failed, None)));
                                    }
                                    None => {
                                        done_reading = true;
                                        for event in parser.finish() {
                                            if decoder.failed {
                                                break;
                                            }
                                            let _ = decoder.push(&mut pending, &event.data);
                                        }
                                        let had_tools = decoder.has_tool_fragments();
                                        decoder.finalize(&mut pending);
                                        let has_unread = pending
                                            .iter()
                                            .any(|e| matches!(e, Ok(EngineEvent::UnreadToolCall)));
                                        if !saw_output && !had_tools && !decoder.failed && !has_unread {
                                            if matches!(pending.back(), Some(Ok(EngineEvent::Done))) {
                                                pending.pop_back();
                                            }
                                            let msg = format!(
                                                "cloud provider returned an empty stream (HTTP 200, no content or usage): {}",
                                                String::from_utf8_lossy(&raw_head).trim()
                                            );
                                            pending.push_back(Err(CoreError::Engine(redacted_excerpt(
                                                &msg, &key, MAX_ERR_CHARS,
                                            ))));
                                        }
                                    }
                                }
                            }
                            let item = pending.pop_front().map(|r| r.map_err(|e| redact_core_err(e, &key)));
                            let is_err = item.as_ref().is_some_and(|r| r.is_err());
                            let next_state = if is_err {
                                OaiStreamState::Failed
                            } else {
                                OaiStreamState::Reading {
                                    bytes,
                                    parser,
                                    pending,
                                    decoder,
                                    done_reading,
                                    saw_output,
                                    raw_head,
                                }
                            };
                            Some((item, (next_state, None)))
                        }
                        OaiStreamState::Failed => None,
                    }
                }
            })
            .filter_map(|item| async move { item }),
        )
    }

    fn context_window(&self) -> Option<u64> {
        self.context_window
    }

    fn supports_images(&self) -> bool {
        self.supports_images
    }
}
