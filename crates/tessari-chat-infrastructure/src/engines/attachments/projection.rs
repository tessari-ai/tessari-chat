//! Pure OpenAI-shaped user attachment projection from prepared per-turn data.

use std::collections::BTreeMap;
use tessari_chat_core::chats::ChatMessage;

use tessari_chat_core::engines::PreparedAttachment;

use super::super::wire_history::{WireContentPart, WireImageUrl, WireMessage};

pub(crate) fn user_attachment_wire_message(
    message: &ChatMessage,
    prepared: &BTreeMap<String, PreparedAttachment>,
    supports_images: bool,
) -> WireMessage {
    let mut text_blocks: Vec<String> = Vec::new();
    if !message.content().trim().is_empty() {
        text_blocks.push(message.content().to_string());
    }
    let mut manifest_lines: Vec<String> = Vec::new();
    let mut image_parts: Vec<WireContentPart> = Vec::new();

    for path in message.attachments() {
        match prepared.get(&path) {
            Some(entry) => {
                if entry.image_data_url.is_some() {
                    if supports_images {
                        if let Some(url) = &entry.image_data_url {
                            manifest_lines
                                .push(format!("[attached image: {path} | {}]", entry.detail));
                            image_parts.push(WireContentPart::ImageUrl {
                                image_url: WireImageUrl { url: url.clone() },
                            });
                        }
                    } else {
                        manifest_lines.push(format!(
                            "[attached image: {path} | {}] -- pixels not inlined: current model route does not accept image input",
                            entry.detail
                        ));
                    }
                } else if let Some(txt) = &entry.text_content {
                    text_blocks.push(format!("[attached file: {path} | {}]\n{txt}", entry.detail));
                } else {
                    manifest_lines.push(format!("[attached file: {path} | {}]", entry.detail));
                }
            }
            None => {
                manifest_lines.push(format!(
                    "[attached file: {path}] (preparation unavailable; path attached)"
                ));
            }
        }
    }

    text_blocks.extend(manifest_lines);
    let combined_text = text_blocks.join("\n\n");
    if !image_parts.is_empty() {
        let mut parts = Vec::with_capacity(image_parts.len().saturating_add(1));
        if !combined_text.is_empty() {
            parts.push(WireContentPart::Text {
                text: combined_text.clone(),
            });
        }
        parts.extend(image_parts);
        WireMessage {
            role: "user".to_string(),
            content: if combined_text.is_empty() {
                None
            } else {
                Some(combined_text)
            },
            content_parts: Some(parts),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        }
    } else {
        WireMessage {
            role: "user".to_string(),
            content: Some(combined_text),
            content_parts: None,
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        }
    }
}
