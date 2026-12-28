//! Typed inbound JSON parser for provider model-list responses (C1 `extractModels` parity).

use std::collections::BTreeSet;

use tessari_chat_types::CloudModelOption;

use super::cloud_http::{redacted_excerpt, CloudFetchError};

#[derive(Debug, serde::Deserialize)]
#[serde(untagged)]
enum RawRoot {
    List(RawListBody),
    Items(Vec<RawModelItem>),
}

#[derive(Debug, serde::Deserialize)]
struct RawListBody {
    data: Option<Vec<RawModelItem>>,
    models: Option<Vec<RawModelItem>>,
    error: Option<RawErrorBody>,
    last_id: Option<String>,
    has_more: Option<bool>,
}

#[derive(Debug, serde::Deserialize)]
#[serde(untagged)]
enum RawErrorBody {
    Msg(String),
    Obj(RawErrorObj),
}

#[derive(Debug, serde::Deserialize)]
struct RawErrorObj {
    message: Option<String>,
}

#[derive(Debug, serde::Deserialize)]
#[serde(untagged)]
enum RawModelItem {
    Id(String),
    Row(Box<RawModelRow>),
}

#[derive(Debug, serde::Deserialize)]
struct RawModelRow {
    id: Option<String>,
    name: Option<String>,
    display_name: Option<String>,
    context_length: Option<serde_json::Number>,
    #[serde(rename = "contextWindow")]
    context_window: Option<serde_json::Number>,
    max_model_len: Option<serde_json::Number>,
    max_context_length: Option<serde_json::Number>,
    limit: Option<RawLimit>,
    meta: Option<RawMeta>,
    owned_by: Option<String>,
    architecture: Option<RawArchitecture>,
    input_modalities: Option<Vec<String>>,
    capabilities: Option<Vec<String>>,
    supports_image_in: Option<bool>,
}

#[derive(Debug, serde::Deserialize)]
struct RawArchitecture {
    input_modalities: Option<Vec<String>>,
}

fn modality_supports_images(
    mods: Option<&Vec<String>>,
    capabilities: Option<&Vec<String>>,
    supports_image_in: Option<bool>,
) -> Option<bool> {
    if let Some(list) = mods {
        return Some(list.iter().any(|s| s.eq_ignore_ascii_case("image")));
    }
    if let Some(flag) = supports_image_in {
        return Some(flag);
    }
    if let Some(caps) = capabilities {
        if caps
            .iter()
            .any(|s| s.eq_ignore_ascii_case("image") || s.eq_ignore_ascii_case("vision"))
        {
            return Some(true);
        }
    }
    None
}

#[derive(Debug, serde::Deserialize)]
struct RawLimit {
    context: Option<serde_json::Number>,
}

#[derive(Debug, serde::Deserialize)]
struct RawMeta {
    n_ctx: Option<serde_json::Number>,
}

pub(super) struct ParsedPage {
    pub models: Vec<CloudModelOption>,
    pub last_id: Option<String>,
    pub has_more: Option<bool>,
}

fn non_blank(s: Option<String>) -> Option<String> {
    s.and_then(|v| {
        let t = v.trim();
        if t.is_empty() {
            None
        } else {
            Some(t.to_string())
        }
    })
}

fn raw_error_message(err: &RawErrorBody) -> Option<String> {
    match err {
        RawErrorBody::Msg(s) => non_blank(Some(s.clone())),
        RawErrorBody::Obj(o) => non_blank(o.message.clone()),
    }
}

fn map_items(items: Vec<RawModelItem>) -> Vec<CloudModelOption> {
    let mut out = Vec::new();
    let mut seen = BTreeSet::new();
    for item in items {
        let (id_opt, label_opt, ctx_num, owner_opt, supports_images) = match item {
            RawModelItem::Id(s) => (Some(s), None, Vec::new(), None, None),
            RawModelItem::Row(r) => {
                let mods = r
                    .architecture
                    .as_ref()
                    .and_then(|a| a.input_modalities.as_ref())
                    .or(r.input_modalities.as_ref());
                let supports_images =
                    modality_supports_images(mods, r.capabilities.as_ref(), r.supports_image_in);
                let limit_ctx = r.limit.and_then(|l| l.context);
                let meta_ctx = r.meta.and_then(|m| m.n_ctx);
                let cands = vec![
                    r.context_length,
                    r.context_window,
                    r.max_model_len,
                    r.max_context_length,
                    limit_ctx,
                    meta_ctx,
                ];
                (
                    r.id,
                    r.name.or(r.display_name),
                    cands,
                    r.owned_by,
                    supports_images,
                )
            }
        };
        let Some(id) = non_blank(id_opt) else {
            continue;
        };
        if !seen.insert(id.clone()) {
            continue;
        }
        let mut context_length = None;
        for n in ctx_num.into_iter().flatten() {
            if let Some(v) = n.as_u64() {
                if v > 0 && v <= u64::from(u32::MAX) {
                    context_length = u32::try_from(v).ok();
                    break;
                }
            }
        }
        let label = non_blank(label_opt).unwrap_or_else(|| id.clone());
        out.push(CloudModelOption {
            id,
            label,
            context_length,
            owned_by: non_blank(owner_opt),
            supports_images,
        });
    }
    out
}

pub(super) fn parse_page(bytes: &[u8], api_key: &str) -> Result<ParsedPage, CloudFetchError> {
    let text = std::str::from_utf8(bytes).map_err(|_| CloudFetchError::Malformed {
        detail: "response body is not UTF-8 JSON".to_string(),
    })?;
    let root: RawRoot = serde_json::from_str(text).map_err(|e| CloudFetchError::Malformed {
        detail: redacted_excerpt(&e.to_string(), api_key, 300),
    })?;
    match root {
        RawRoot::Items(items) => Ok(ParsedPage {
            models: map_items(items),
            last_id: None,
            has_more: None,
        }),
        RawRoot::List(body) => {
            let selected = body.data.or(body.models);
            match selected {
                Some(items) => Ok(ParsedPage {
                    models: map_items(items),
                    last_id: non_blank(body.last_id),
                    has_more: body.has_more,
                }),
                None => {
                    if let Some(msg) = body.error.as_ref().and_then(raw_error_message) {
                        return Err(CloudFetchError::UpstreamEnvelope {
                            detail: redacted_excerpt(&msg, api_key, 300),
                        });
                    }
                    Ok(ParsedPage {
                        models: Vec::new(),
                        last_id: None,
                        has_more: None,
                    })
                }
            }
        }
    }
}

/// Parses a model-list JSON body into deduplicated `CloudModelOption` rows.
pub fn extract_models(
    bytes: &[u8],
    api_key: &str,
) -> Result<Vec<CloudModelOption>, CloudFetchError> {
    parse_page(bytes, api_key).map(|p| p.models)
}

pub(super) fn error_message_from_body(body: &str) -> Option<String> {
    serde_json::from_str::<RawListBody>(body)
        .ok()
        .and_then(|b| b.error.as_ref().and_then(raw_error_message))
}
