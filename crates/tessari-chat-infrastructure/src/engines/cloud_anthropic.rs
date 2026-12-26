//! Cloud Anthropic Messages `Engine` adapter.

use std::collections::{BTreeMap, VecDeque};
use std::pin::Pin;

use futures::stream::{self, BoxStream, StreamExt};
use tessari_chat_core::engines::{ChatRequest, Engine, EngineEvent};
use tessari_chat_core::Error as CoreError;
use tessari_chat_types::EngineId;

use super::cloud_anthropic_sse::AnthStreamDecoder;
use super::cloud_chat_common::{
    bounded_error_body_message, build_chat_client, post_json_bytes, redact_core_err,
};
use super::cloud_http::{
    build_chat_headers_anthropic, ensure_not_own_server, redacted_excerpt, validate_http_base_url,
};
use super::sse::SseParser;

/// Default `max_tokens` for Anthropic Messages requests.
pub const ANTHROPIC_DEFAULT_MAX_TOKENS: u32 = 8192;

const MAX_ERR_CHARS: usize = 300;

/// Cloud Anthropic Messages engine binding a specific model id on the wire.
pub struct CloudAnthropicEngine {
    base_url: String,
    model_id: String,
    api_key: String,
    headers: Vec<(String, String)>,
    client: reqwest::Client,
    context_window: Option<u64>,
    supports_images: bool,
}

impl CloudAnthropicEngine {
    /// Builds a cloud Anthropic engine after validating base URL, model and own-server guard.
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
        let headers = build_chat_headers_anthropic(&api_key, &custom_headers);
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

    /// Sets the context window reported to the app and used to cap `max_tokens`.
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

pub(crate) fn build_anthropic_body_json(
    request: &ChatRequest,
    model_id: &str,
    context_window: Option<u64>,
    supports_images: bool,
) -> Result<Vec<u8>, CoreError> {
    super::cloud_anthropic_wire::build_body_bytes(
        request,
        model_id,
        context_window,
        supports_images,
    )
}

enum AnthState {
    Start,
    Reading {
        bytes: Pin<Box<dyn futures::Stream<Item = Result<bytes::Bytes, reqwest::Error>> + Send>>,
        parser: SseParser,
        pending: VecDeque<tessari_chat_core::Result<EngineEvent>>,
        decoder: AnthStreamDecoder,
        done_reading: bool,
        saw_output: bool,
    },
    Failed,
}

impl Engine for CloudAnthropicEngine {
    fn stream_chat(
        &self,
        request: ChatRequest,
    ) -> BoxStream<'_, tessari_chat_core::Result<EngineEvent>> {
        let body_bytes = match build_anthropic_body_json(
            &request,
            &self.model_id,
            self.context_window,
            self.supports_images,
        ) {
            Ok(b) => b,
            Err(e) => {
                return Box::pin(stream::iter(vec![Err(redact_core_err(e, &self.api_key))]));
            }
        };
        let url = format!("{}/messages", self.base_url);
        let builder = post_json_bytes(&self.client, &url, body_bytes, &self.headers);
        let key_for_stream = self.api_key.clone();

        Box::pin(
            stream::unfold(
                (AnthState::Start, Some(builder)),
                move |(state, builder_opt)| {
                    let key = key_for_stream.clone();
                    async move {
                        match state {
                            AnthState::Start => {
                                let Some(builder) = builder_opt else {
                                    return Some((
                                        Some(Err(CoreError::Engine(
                                            "cloud request builder missing".to_string(),
                                        ))),
                                        (AnthState::Failed, None),
                                    ));
                                };
                                match builder.send().await {
                                    Ok(response) => {
                                        let status = response.status();
                                        if !status.is_success() {
                                            let msg =
                                                bounded_error_body_message(response, &key).await;
                                            return Some((
                                                Some(Err(CoreError::Engine(msg))),
                                                (AnthState::Failed, None),
                                            ));
                                        }
                                        Some((
                                            None,
                                            (
                                                AnthState::Reading {
                                                    bytes: Box::pin(response.bytes_stream()),
                                                    parser: SseParser::new(),
                                                    pending: VecDeque::new(),
                                                    decoder: AnthStreamDecoder::new(),
                                                    done_reading: false,
                                                    saw_output: false,
                                                },
                                                None,
                                            ),
                                        ))
                                    }
                                    Err(error) => {
                                        let err = redact_core_err(
                                            CoreError::Engine(error.to_string()),
                                            &key,
                                        );
                                        Some((Some(Err(err)), (AnthState::Failed, None)))
                                    }
                                }
                            }
                            AnthState::Reading {
                                mut bytes,
                                mut parser,
                                mut pending,
                                mut decoder,
                                mut done_reading,
                                mut saw_output,
                            } => {
                                while pending.is_empty() {
                                    if done_reading || decoder.is_done() || decoder.is_failed() {
                                        return None;
                                    }
                                    match bytes.next().await {
                                        Some(Ok(chunk)) => {
                                            for event in parser.feed(&chunk) {
                                                decoder.push(&mut pending, &event.data, &key);
                                                if decoder.is_failed() {
                                                    break;
                                                }
                                            }
                                            if !pending.is_empty() {
                                                saw_output = true;
                                            }
                                        }
                                        Some(Err(error)) => {
                                            let err = redact_core_err(
                                                CoreError::Engine(error.to_string()),
                                                &key,
                                            );
                                            return Some((
                                                Some(Err(err)),
                                                (AnthState::Failed, None),
                                            ));
                                        }
                                        None => {
                                            done_reading = true;
                                            for event in parser.finish() {
                                                if decoder.is_failed() || decoder.is_done() {
                                                    break;
                                                }
                                                decoder.push(&mut pending, &event.data, &key);
                                            }
                                            if !pending.is_empty() {
                                                saw_output = true;
                                            }
                                            decoder.finish_eof(&mut pending, saw_output);
                                        }
                                    }
                                }
                                let item = pending
                                    .pop_front()
                                    .map(|r| r.map_err(|e| redact_core_err(e, &key)));
                                let is_err = item.as_ref().is_some_and(|r| r.is_err());
                                let next_state = if is_err {
                                    AnthState::Failed
                                } else {
                                    AnthState::Reading {
                                        bytes,
                                        parser,
                                        pending,
                                        decoder,
                                        done_reading,
                                        saw_output,
                                    }
                                };
                                Some((item, (next_state, None)))
                            }
                            AnthState::Failed => None,
                        }
                    }
                },
            )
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
