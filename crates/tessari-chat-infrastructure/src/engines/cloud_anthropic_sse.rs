//! Anthropic SSE event decoder into `EngineEvent` (matches JSON `"type"` field).

use std::collections::{BTreeMap, VecDeque};

use serde::Deserialize;
use serde_json::{Map, Value};
use tessari_chat_core::engines::EngineEvent;
use tessari_chat_core::Error as CoreError;

use super::cloud_http::redacted_excerpt;

const MAX_ERR_CHARS: usize = 300;

struct PendingTool {
    id: String,
    name: String,
    args: String,
}

#[derive(Deserialize)]
struct AnthErrObj {
    #[serde(rename = "type")]
    kind: Option<String>,
    message: Option<String>,
}

#[derive(Deserialize)]
struct AnthBlockStart {
    #[serde(rename = "type")]
    kind: String,
    id: Option<String>,
    name: Option<String>,
}

#[derive(Deserialize)]
struct AnthDelta {
    #[serde(rename = "type")]
    kind: Option<String>,
    text: Option<String>,
    thinking: Option<String>,
    partial_json: Option<String>,
    stop_reason: Option<String>,
}

#[derive(Deserialize)]
struct AnthUsageRaw {
    input_tokens: Option<u64>,
    output_tokens: Option<u64>,
    cache_read_input_tokens: Option<u64>,
    cache_creation_input_tokens: Option<u64>,
}

/// Anthropic `input_tokens` excludes prompt-cache reads/writes; true prompt size
/// is uncached + cache_read + cache_creation so context meter/hooks stay truthful.
fn anth_total_input_tokens(u: &AnthUsageRaw) -> Option<u64> {
    if u.input_tokens.is_none()
        && u.cache_read_input_tokens.is_none()
        && u.cache_creation_input_tokens.is_none()
    {
        return None;
    }
    Some(
        u.input_tokens
            .unwrap_or(0)
            .saturating_add(u.cache_read_input_tokens.unwrap_or(0))
            .saturating_add(u.cache_creation_input_tokens.unwrap_or(0)),
    )
}

#[derive(Deserialize)]
struct AnthMsgStart {
    usage: Option<AnthUsageRaw>,
}

#[derive(Deserialize)]
struct AnthSseFrame {
    #[serde(rename = "type")]
    kind: String,
    index: Option<u64>,
    message: Option<AnthMsgStart>,
    content_block: Option<AnthBlockStart>,
    delta: Option<AnthDelta>,
    usage: Option<AnthUsageRaw>,
    error: Option<AnthErrObj>,
}

pub(super) struct AnthStreamDecoder {
    input_tokens: u64,
    output_tokens: u64,
    tools: BTreeMap<u64, PendingTool>,
    finish_emitted: bool,
    failed: bool,
    done_emitted: bool,
}

impl AnthStreamDecoder {
    pub fn new() -> Self {
        Self {
            input_tokens: 0,
            output_tokens: 0,
            tools: BTreeMap::new(),
            finish_emitted: false,
            failed: false,
            done_emitted: false,
        }
    }

    pub fn is_failed(&self) -> bool {
        self.failed
    }

    pub fn is_done(&self) -> bool {
        self.done_emitted
    }

    fn emit_finish(
        &mut self,
        pending: &mut VecDeque<Result<EngineEvent, CoreError>>,
        reason: &str,
    ) {
        if self.finish_emitted {
            return;
        }
        self.finish_emitted = true;
        let mapped = match reason {
            "end_turn" => "stop",
            "tool_use" => "tool_calls",
            "max_tokens" => "length",
            other => other,
        };
        pending.push_back(Ok(EngineEvent::FinishReason {
            reason: mapped.to_string(),
        }));
    }

    fn emit_done(&mut self, pending: &mut VecDeque<Result<EngineEvent, CoreError>>) {
        if self.done_emitted || self.failed {
            return;
        }
        self.emit_finish(pending, "stop");
        pending.push_back(Ok(EngineEvent::Usage {
            prompt_tokens: self.input_tokens,
            completion_tokens: self.output_tokens,
            reasoning_tokens: 0,
        }));
        pending.push_back(Ok(EngineEvent::Done));
        self.done_emitted = true;
    }

    pub fn push(
        &mut self,
        pending: &mut VecDeque<Result<EngineEvent, CoreError>>,
        data: &str,
        secret: &str,
    ) {
        if self.failed || self.done_emitted {
            return;
        }
        if data.trim() == "[DONE]" {
            self.emit_done(pending);
            return;
        }
        let frame: AnthSseFrame = match serde_json::from_str(data) {
            Ok(f) => f,
            Err(e) => {
                let msg = format!("anthropic malformed SSE event: {e}");
                pending.push_back(Err(CoreError::Engine(redacted_excerpt(
                    &msg,
                    secret,
                    MAX_ERR_CHARS,
                ))));
                self.failed = true;
                return;
            }
        };
        match frame.kind.as_str() {
            "message_start" => {
                if let Some(msg) = frame.message {
                    if let Some(u) = msg.usage {
                        if let Some(total) = anth_total_input_tokens(&u) {
                            self.input_tokens = total;
                        }
                        if let Some(ot) = u.output_tokens {
                            self.output_tokens = ot;
                        }
                    }
                }
            }
            "content_block_start" => {
                if let Some(cb) = frame.content_block {
                    if cb.kind == "tool_use" {
                        let idx = frame.index.unwrap_or(0);
                        self.tools.insert(
                            idx,
                            PendingTool {
                                id: cb.id.unwrap_or_default(),
                                name: cb.name.unwrap_or_default(),
                                args: String::new(),
                            },
                        );
                    }
                }
            }
            "content_block_delta" => {
                if let Some(d) = frame.delta {
                    match d.kind.as_deref() {
                        Some("text_delta") => {
                            if let Some(text) = d.text.filter(|t| !t.is_empty()) {
                                pending.push_back(Ok(EngineEvent::Token { delta: text }));
                            }
                        }
                        Some("thinking_delta") => {
                            if let Some(th) = d.thinking.filter(|t| !t.is_empty()) {
                                pending.push_back(Ok(EngineEvent::Reasoning { delta: th }));
                            }
                        }
                        Some("input_json_delta") => {
                            let idx = frame.index.unwrap_or(0);
                            let entry = self.tools.entry(idx).or_insert(PendingTool {
                                id: String::new(),
                                name: String::new(),
                                args: String::new(),
                            });
                            if let Some(pj) = d.partial_json {
                                entry.args.push_str(&pj);
                            }
                        }
                        _ => {}
                    }
                }
            }
            "content_block_stop" => {
                let idx = frame.index.unwrap_or(0);
                if let Some(tool) = self.tools.remove(&idx) {
                    if tool.name.trim().is_empty() {
                        pending.push_back(Ok(EngineEvent::UnreadToolCall));
                    } else {
                        let trimmed = tool.args.trim();
                        let arguments = if trimmed.is_empty() {
                            "{}".to_string()
                        } else {
                            match serde_json::from_str::<Map<String, Value>>(&tool.args) {
                                Ok(_) => tool.args,
                                Err(_) => {
                                    pending.push_back(Ok(EngineEvent::UnreadToolCall));
                                    return;
                                }
                            }
                        };
                        pending.push_back(Ok(EngineEvent::ToolCall {
                            id: if tool.id.is_empty() {
                                format!("toolu_{idx}")
                            } else {
                                tool.id
                            },
                            name: tool.name,
                            arguments,
                        }));
                    }
                }
            }
            "message_delta" => {
                if let Some(d) = &frame.delta {
                    if let Some(sr) = d.stop_reason.as_deref().filter(|s| !s.trim().is_empty()) {
                        self.emit_finish(pending, sr);
                    }
                }
                if let Some(u) = frame.usage {
                    if let Some(ot) = u.output_tokens {
                        self.output_tokens = ot;
                    }
                }
            }
            "message_stop" => {
                self.emit_done(pending);
            }
            "error" => {
                let detail = match frame.error {
                    Some(e) => format!(
                        "{}: {}",
                        e.kind.unwrap_or_else(|| "upstream_error".to_string()),
                        e.message.unwrap_or_default()
                    ),
                    None => "anthropic stream error event".to_string(),
                };
                pending.push_back(Err(CoreError::Engine(redacted_excerpt(
                    &detail,
                    secret,
                    MAX_ERR_CHARS,
                ))));
                self.failed = true;
            }
            _ => {}
        }
    }

    pub fn finish_eof(
        &mut self,
        pending: &mut VecDeque<Result<EngineEvent, CoreError>>,
        saw_output: bool,
    ) {
        if self.done_emitted || self.failed {
            return;
        }
        let msg = if saw_output {
            "anthropic stream ended before message_stop (incomplete stream)"
        } else {
            "anthropic provider returned an empty stream (no events)"
        };
        pending.push_back(Err(CoreError::Engine(msg.to_string())));
        self.failed = true;
    }
}

#[cfg(test)]
mod cache_usage_tests {
    use super::*;

    fn run_frames(frames: &[&str]) -> (u64, u64) {
        let mut dec = AnthStreamDecoder::new();
        let mut pending = VecDeque::new();
        for f in frames {
            dec.push(&mut pending, f, "");
        }
        for item in pending.drain(..) {
            if let Ok(EngineEvent::Usage {
                prompt_tokens,
                completion_tokens,
                ..
            }) = item
            {
                return (prompt_tokens, completion_tokens);
            }
        }
        panic!("Usage event not emitted");
    }

    #[test]
    fn anth_usage_includes_cache_read_and_creation_tokens() {
        let got = run_frames(&[
            r#"{"type":"message_start","message":{"usage":{"input_tokens":100,"output_tokens":2,"cache_read_input_tokens":900,"cache_creation_input_tokens":50}}}"#,
            r#"{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":20}}"#,
            r#"{"type":"message_stop"}"#,
        ]);
        assert_eq!(got, (1050, 20));
    }

    #[test]
    fn anth_usage_without_cache_fields_keeps_input_tokens() {
        let got = run_frames(&[
            r#"{"type":"message_start","message":{"usage":{"input_tokens":777,"output_tokens":1}}}"#,
            r#"{"type":"message_stop"}"#,
        ]);
        assert_eq!(got, (777, 1));
    }
}
