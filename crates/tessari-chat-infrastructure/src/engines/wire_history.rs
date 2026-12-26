//! OpenAI wire message construction from persisted chat history (Strata contract).

use serde::{Deserialize, Serialize};
use tessari_chat_core::chats::{ChatMessage, Role};

/// OpenAI tool-call function payload on the wire (`arguments` is a JSON object string).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct WireToolFunction {
    /// Function name.
    pub name: String,
    /// Arguments serialized as a JSON object string (never empty or malformed JSON).
    pub arguments: String,
}

/// OpenAI assistant tool call on the wire.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct WireToolCall {
    /// Stable call identifier bound to a `role:"tool"` result.
    pub id: String,
    /// Always `"function"`.
    #[serde(rename = "type")]
    pub kind: &'static str,
    /// Function payload.
    pub function: WireToolFunction,
}

/// Image URL block inside a multimodal tool result (OpenAI `image_url` shape).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct WireImageUrl {
    pub url: String,
}

/// One content block in a multimodal message (`type: "text"` or `type: "image_url"`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(tag = "type")]
pub enum WireContentPart {
    #[serde(rename = "text")]
    Text { text: String },
    #[serde(rename = "image_url")]
    ImageUrl { image_url: WireImageUrl },
}

/// OpenAI chat message on the wire.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WireMessage {
    /// OpenAI role (`system`, `user`, `assistant`, `tool`).
    pub role: String,
    /// Text content; `null` beside `tool_calls` as OpenAI sends it.
    pub content: Option<String>,
    /// Multimodal content parts serialized as the `content` array when non-empty.
    pub content_parts: Option<Vec<WireContentPart>>,
    /// Assistant tool calls, when present.
    pub tool_calls: Option<Vec<WireToolCall>>,
    /// Bound tool call id on `role:"tool"` messages.
    pub tool_call_id: Option<String>,
    /// Prior assistant reasoning (`<think>` continuity on Qwen4/Strata templates).
    pub reasoning_content: Option<String>,
}

impl Serialize for WireMessage {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        #[derive(Serialize)]
        #[serde(untagged)]
        enum Body<'a> {
            Text(&'a str),
            Parts(&'a [WireContentPart]),
        }
        #[derive(Serialize)]
        struct BodyView<'a> {
            role: &'a str,
            content: Option<Body<'a>>,
            #[serde(skip_serializing_if = "Option::is_none")]
            tool_calls: Option<&'a [WireToolCall]>,
            #[serde(skip_serializing_if = "Option::is_none")]
            tool_call_id: Option<&'a str>,
            #[serde(skip_serializing_if = "Option::is_none")]
            reasoning_content: Option<&'a str>,
        }
        let content = match &self.content_parts {
            Some(parts) if !parts.is_empty() => Some(Body::Parts(parts.as_slice())),
            _ => self.content.as_deref().map(Body::Text),
        };
        BodyView {
            role: &self.role,
            content,
            tool_calls: self.tool_calls.as_deref(),
            tool_call_id: self.tool_call_id.as_deref(),
            reasoning_content: self.reasoning_content.as_deref(),
        }
        .serialize(serializer)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct RecordedCall {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    id: Option<String>,
    name: String,
    arguments: String,
}

#[derive(Serialize)]
struct EncodedTurn<'a> {
    content: &'a str,
    calls: &'a [RecordedCall],
}

#[derive(Deserialize)]
#[serde(untagged)]
enum StoredTurn {
    Legacy(Vec<RecordedCall>),
    WithContent {
        #[serde(default)]
        content: String,
        calls: Vec<RecordedCall>,
    },
}

#[derive(Serialize)]
struct ArgsWrapValue {
    arguments: serde_json::Value,
}

#[derive(Serialize)]
struct ArgsWrapStr<'a> {
    arguments: &'a str,
}

/// Encodes an assistant tool-call turn into the persisted `⚒ ` format shared
/// with `build_wire_messages` (legacy-compatible array when preamble is empty,
/// object `{content, calls}` when the model wrote text before the calls).
pub fn encode_tool_turn_record(preamble: &str, calls: &[(String, String, String)]) -> String {
    let recorded: Vec<RecordedCall> = calls
        .iter()
        .map(|(id, name, arguments)| RecordedCall {
            id: if id.trim().is_empty() {
                None
            } else {
                Some(id.clone())
            },
            name: name.clone(),
            arguments: normalize_wire_arguments(arguments),
        })
        .collect();
    let json = if preamble.trim().is_empty() {
        serde_json::to_string(&recorded)
    } else {
        serde_json::to_string(&EncodedTurn {
            content: preamble,
            calls: &recorded,
        })
    }
    .unwrap_or_else(|_| "[]".to_string());
    format!("\u{2692} {json}")
}

fn normalize_wire_arguments(raw: &str) -> String {
    if raw.trim().is_empty() {
        return "{}".to_string();
    }
    match serde_json::from_str::<serde_json::Value>(raw) {
        Ok(value) if value.is_object() => {
            // Preserve original parameter order (dsh expects file_path before content and
            // description before command); re-serializing a map alphabetizes keys.
            raw.trim().to_string()
        }
        // Non-object or unparsed arguments ride under "arguments" (Strata tool_arguments).
        Ok(other) => serde_json::to_string(&ArgsWrapValue { arguments: other })
            .unwrap_or_else(|_| "{}".to_string()),
        Err(_) => serde_json::to_string(&ArgsWrapStr { arguments: raw })
            .unwrap_or_else(|_| "{}".to_string()),
    }
}

/// Parses a persisted `[tool name target] output` line. The closing bracket is
/// the last `"] "` on the first line, so `"] "` inside a shell command target
/// never truncates the output. Returns (tool_name, output).
fn parse_stored_tool_result(content: &str) -> Option<(&str, &str)> {
    let rest = content.strip_prefix("[tool ")?;
    let line_end = rest.find('\n').unwrap_or(rest.len());
    let close = rest[..line_end].rfind("] ")?;
    let head = &rest[..close];
    let name = head.split_once(' ').map(|(n, _)| n).unwrap_or(head).trim();
    if name.is_empty() {
        return None;
    }
    Some((name, &rest[close + 2..]))
}

fn decode_turn(payload: &str) -> Option<(String, Vec<RecordedCall>)> {
    match serde_json::from_str::<StoredTurn>(payload).ok()? {
        StoredTurn::Legacy(calls) => Some((String::new(), calls)),
        StoredTurn::WithContent { content, calls } => Some((content, calls)),
    }
}

/// Decodes a persisted `⚒ ...` tool-turn row into `(preamble, [DecodedToolCall])`.
///
/// Returns `None` when `record` is not a `⚒` row with a JSON object/array payload;
/// callers that still want the text of a malformed legacy row fall back to stripping `⚒`.
/// One decoded tool call from a persisted `⚒` record.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedToolCall {
    /// Engine tool call id when recorded.
    pub id: Option<String>,
    /// Tool name.
    pub name: String,
    /// Arguments JSON string in recorded parameter order.
    pub arguments: String,
}

/// Decoded persisted tool turn: `(preamble text, ordered calls)`.
pub type DecodedToolTurn = (String, Vec<DecodedToolCall>);

pub fn decode_tool_turn_record(record: &str) -> Option<DecodedToolTurn> {
    let payload = record.strip_prefix("\u{2692}")?;
    let (preamble, calls) = decode_turn(payload.trim())?;
    Some((
        preamble,
        calls
            .into_iter()
            .map(|call| DecodedToolCall {
                id: call.id,
                name: call.name,
                arguments: call.arguments,
            })
            .collect(),
    ))
}

fn tool_message(content: &str, id: &str) -> WireMessage {
    let text = if content.is_empty() {
        "(no tool output)".to_string()
    } else {
        content.to_string()
    };
    // Image bytes ride on the wire beside the text envelope (`role:"tool"` array content);
    // only the envelope text is stored in chat history, looked up in the bounded image cache.
    let content_parts = crate::tools::lookup_image_data_url(&text).map(|url| {
        vec![
            WireContentPart::Text { text: text.clone() },
            WireContentPart::ImageUrl {
                image_url: WireImageUrl { url },
            },
        ]
    });
    WireMessage {
        role: "tool".to_string(),
        content: Some(text),
        content_parts,
        tool_calls: None,
        tool_call_id: Some(id.to_string()),
        reasoning_content: None,
    }
}

pub(super) fn build_wire_messages(messages: &[ChatMessage]) -> Vec<WireMessage> {
    build_wire_messages_with_attachments(messages, &std::collections::BTreeMap::new(), false)
}

pub(super) fn build_wire_messages_with_attachments(
    messages: &[ChatMessage],
    prepared: &std::collections::BTreeMap<String, tessari_chat_core::engines::PreparedAttachment>,
    supports_images: bool,
) -> Vec<WireMessage> {
    let mut out: Vec<WireMessage> = Vec::new();
    let mut used_ids: std::collections::HashSet<String> = std::collections::HashSet::new();
    // Leading contiguous system rows merge into one system message; any system
    // row after the first non-system row becomes a user message in place
    // (Strata _late_system_to_user + pi-ai held system notes).
    let lead_end = messages
        .iter()
        .take_while(|m| m.role() == Role::System)
        .count();
    if lead_end > 0 {
        let merged = messages[..lead_end]
            .iter()
            .map(|m| m.content())
            .collect::<Vec<_>>()
            .join("\n\n");
        out.push(WireMessage {
            content_parts: None,
            role: "system".to_string(),
            content: Some(merged),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        });
    }

    let mut index = lead_end;
    while index < messages.len() {
        let message = &messages[index];
        let decoded = if message.role() == Role::Assistant {
            message
                .content()
                .strip_prefix("\u{2692} ")
                .and_then(decode_turn)
        } else {
            None
        };
        let Some((preamble, calls)) = decoded else {
            let role = if message.role() == Role::System {
                "user"
            } else {
                message.role().as_str()
            };
            if message.role() == Role::User && !message.attachments().is_empty() {
                out.push(
                    super::attachments::projection::user_attachment_wire_message(
                        message,
                        prepared,
                        supports_images,
                    ),
                );
            } else if !message.content().trim().is_empty() {
                out.push(WireMessage {
                    content_parts: None,
                    role: role.to_string(),
                    content: Some(message.content().to_string()),
                    tool_calls: None,
                    tool_call_id: None,
                    reasoning_content: if message.role() == Role::Assistant {
                        message.reasoning().map(str::to_string)
                    } else {
                        None
                    },
                });
            }
            index += 1;
            continue;
        };

        if calls.is_empty() {
            if !preamble.trim().is_empty() {
                out.push(WireMessage {
                    content_parts: None,
                    role: "assistant".to_string(),
                    content: Some(preamble),
                    tool_calls: None,
                    tool_call_id: None,
                    reasoning_content: message.reasoning().map(str::to_string),
                });
            }
            index += 1;
            continue;
        }

        let mut ids: Vec<String> = Vec::with_capacity(calls.len());
        for (pos, call) in calls.iter().enumerate() {
            let base = call
                .id
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .unwrap_or_else(|| format!("call_{index}_{pos}"));
            let mut candidate = base.clone();
            let mut suffix = 0usize;
            while used_ids.contains(&candidate) {
                suffix += 1;
                candidate = format!("{base}_{suffix}");
            }
            used_ids.insert(candidate.clone());
            ids.push(candidate);
        }
        let tool_calls = calls
            .iter()
            .zip(ids.iter())
            .map(|(call, id)| WireToolCall {
                id: id.clone(),
                kind: "function",
                function: WireToolFunction {
                    name: call.name.clone(),
                    arguments: normalize_wire_arguments(&call.arguments),
                },
            })
            .collect();
        out.push(WireMessage {
            content_parts: None,
            role: "assistant".to_string(),
            content: if preamble.trim().is_empty() {
                None
            } else {
                Some(preamble)
            },
            tool_calls: Some(tool_calls),
            tool_call_id: None,
            reasoning_content: message.reasoning().map(str::to_string),
        });

        // Gather the contiguous run of stored tool results immediately after
        // this turn (never consuming plain System notes as tool outputs).
        let mut bound: Vec<(&str, &str)> = Vec::new();
        let mut cursor = index + 1;
        while cursor < messages.len() && bound.len() < calls.len() {
            let next = &messages[cursor];
            if next.role() != Role::System {
                break;
            }
            match parse_stored_tool_result(next.content()) {
                Some(pair) if pair.0 == calls[bound.len()].name => {
                    bound.push(pair);
                    cursor += 1;
                }
                Some((name, output)) if calls.iter().any(|c| c.name == name) => {
                    // Result arrived out of order among different tool names:
                    // still a tool result of this turn; bind by unique name below.
                    bound.push((name, output));
                    cursor += 1;
                }
                _ => break,
            }
        }

        let consumed_rows = bound.len();
        // When the whole run is present and names match unambiguously, restore
        // call order by name (Strata _order_chat_tool_results); otherwise bind
        // positionally in received order.
        let mut ordered: Vec<(&str, &str)> = Vec::with_capacity(bound.len());
        let all_positionally_named = bound
            .iter()
            .zip(calls.iter())
            .all(|((rname, _), c)| *rname == c.name);
        if !all_positionally_named {
            let mut matched: Vec<Option<(&str, &str)>> = vec![None; calls.len()];
            let mut ambiguous = false;
            for result in &bound {
                let positions: Vec<usize> = calls
                    .iter()
                    .enumerate()
                    .filter(|(_, c)| c.name == result.0)
                    .map(|(i, _)| i)
                    .collect();
                if positions.len() != 1 || matched[positions[0]].is_some() {
                    ambiguous = true;
                    break;
                }
                matched[positions[0]] = Some(*result);
            }
            if !ambiguous && bound.len() == calls.len() && matched.iter().all(Option::is_some) {
                ordered = matched.into_iter().flatten().collect();
            }
        }
        if ordered.is_empty() {
            ordered = bound;
        }

        let consumed = ordered.len().min(ids.len());
        for (pos, (_, output)) in ordered.iter().enumerate() {
            out.push(tool_message(output, &ids[pos]));
        }
        // Every unanswered call gets a synthetic tool result immediately after
        // the bound results, before any later message (pi-ai orphan closure).
        for id in ids.iter().skip(consumed) {
            out.push(tool_message(
                "No result provided (the call did not return a result)",
                id,
            ));
        }
        index += 1 + consumed_rows;
    }
    out
}

#[cfg(test)]
mod tests;
