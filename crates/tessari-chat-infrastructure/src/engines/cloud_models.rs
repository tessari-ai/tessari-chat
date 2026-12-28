//! Live cloud model list fetching and Test connection probes (C1 parity).

use std::collections::{BTreeMap, BTreeSet};

use tessari_chat_types::{
    cloud_preset, is_loopback_base_url, CloudModelOption, ProtocolFamily, CUSTOM_PRESET_ID,
};

use super::cloud_http::{
    build_fetch_headers, build_http_client, build_key_check_headers, ensure_not_own_server,
    key_check_url, models_urls, percent_encode_query, redacted_excerpt, send_get_capped,
    validate_http_base_url, CloudFetchError, CloudTestCategory, CloudTestOutcome, CloudTimeouts,
};
use super::cloud_models_parse::{error_message_from_body, parse_page, ParsedPage};

const MAX_MODEL_PAGES: u32 = 5;
const PAGE_SIZE_LIMIT: &str = "100";

/// Inputs for model fetch and Test connection (`Debug` redacts `api_key`).
#[derive(Clone, PartialEq, Eq)]
pub struct CloudFetchInput {
    /// Configured provider base URL.
    pub base_url: String,
    /// Raw API key used only in auth headers and redaction (never in errors).
    pub api_key: String,
    /// Preset id or `custom`.
    pub preset_id: String,
    /// Wire protocol family of the preset or custom endpoint.
    pub protocol_family: ProtocolFamily,
    /// Whether the preset lists models live by default.
    pub supports_model_listing: bool,
    /// Extra custom headers applied last on requests.
    pub custom_headers: BTreeMap<String, String>,
    /// Own local `Server` ports refused for loopback `base_url` (loop guard).
    pub own_server_ports: Vec<u16>,
    /// Request timeout budgets.
    pub timeouts: CloudTimeouts,
}

impl CloudFetchInput {
    /// Convenience constructor with preset/default flags.
    pub fn for_preset(preset_id: &str, base_url: &str, api_key: &str) -> Self {
        let preset = cloud_preset(preset_id);
        Self {
            base_url: base_url.to_string(),
            api_key: api_key.to_string(),
            preset_id: preset_id.to_string(),
            protocol_family: preset
                .map(|p| p.protocol_family)
                .unwrap_or(ProtocolFamily::OpenaiChatCompletions),
            supports_model_listing: preset.map(|p| p.supports_model_listing).unwrap_or(true),
            custom_headers: BTreeMap::new(),
            own_server_ports: Vec::new(),
            timeouts: CloudTimeouts::default(),
        }
    }
}

impl Default for CloudFetchInput {
    fn default() -> Self {
        Self::for_preset(CUSTOM_PRESET_ID, "", "")
    }
}

impl std::fmt::Debug for CloudFetchInput {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CloudFetchInput")
            .field("base_url", &self.base_url)
            .field(
                "api_key",
                &if self.api_key.is_empty() { "" } else { "****" },
            )
            .field("preset_id", &self.preset_id)
            .field("protocol_family", &self.protocol_family)
            .field("supports_model_listing", &self.supports_model_listing)
            .field(
                "custom_headers",
                &self.custom_headers.keys().collect::<Vec<_>>(),
            )
            .field("own_server_ports", &self.own_server_ports)
            .field("timeouts", &self.timeouts)
            .finish()
    }
}

/// Result of fetching live models from a provider.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CloudFetchResult {
    /// Parsed models deduplicated by id in first-seen order.
    pub models: Vec<CloudModelOption>,
    /// Number of upstream pages actually read.
    pub pages_fetched: u32,
    /// True when Anthropic pagination stopped at the page cap with more pages left.
    pub pagination_truncated: bool,
}

fn classify_status(status: u16, body: &str, api_key: &str) -> CloudFetchError {
    let from_json = error_message_from_body(body);
    let raw_detail = from_json.unwrap_or_else(|| body.trim().to_string());
    let detail = redacted_excerpt(&raw_detail, api_key, 300);
    match status {
        401 => {
            let lower = body.to_ascii_lowercase();
            if lower.contains("insufficient_permissions")
                || lower.contains("missing scope")
                || lower.contains("insufficient scope")
                || lower.contains("insufficient permissions")
            {
                CloudFetchError::MissingPermission { detail }
            } else {
                CloudFetchError::InvalidKey { detail }
            }
        }
        400 if body.contains("API_KEY_INVALID") || body.contains("API key not valid") => {
            CloudFetchError::InvalidKey { detail }
        }
        402 => CloudFetchError::PaymentRequired { detail },
        403 => CloudFetchError::Forbidden { detail },
        404 => CloudFetchError::NotFound { detail },
        429 => CloudFetchError::RateLimited { detail },
        300..=399 => CloudFetchError::RedirectRefused { status },
        500..=599 => CloudFetchError::UpstreamServer { status, detail },
        _ => CloudFetchError::UpstreamEnvelope { detail },
    }
}

fn validate_fetch_inputs(input: &CloudFetchInput) -> Result<String, CloudFetchError> {
    let base = validate_http_base_url(&tessari_chat_types::normalize_kimi_coding_base_url(
        &input.base_url,
    ))?;
    ensure_not_own_server(&base, &input.own_server_ports)?;
    let key_required = !(input.preset_id == CUSTOM_PRESET_ID && is_loopback_base_url(&base));
    if key_required && input.api_key.trim().is_empty() {
        return Err(CloudFetchError::Validation {
            detail: "API key is required for this provider".to_string(),
        });
    }
    Ok(base)
}

async fn request_page(
    client: &reqwest::Client,
    url: &str,
    headers: &[(String, String)],
    timeout: std::time::Duration,
    api_key: &str,
) -> Result<ParsedPage, CloudFetchError> {
    let (status, body) = send_get_capped(client, url, headers, timeout, api_key).await?;
    if (200..300).contains(&status) {
        parse_page(body.as_bytes(), api_key)
    } else {
        Err(classify_status(status, &body, api_key))
    }
}

fn page_one_url(models_url: &str, family: ProtocolFamily) -> String {
    if family == ProtocolFamily::AnthropicMessages {
        format!("{models_url}?limit={PAGE_SIZE_LIMIT}")
    } else {
        models_url.to_string()
    }
}

/// Fetches live models: 404-only `/v1/models` fallback, Anthropic-only pagination.
pub async fn fetch_models(input: &CloudFetchInput) -> Result<CloudFetchResult, CloudFetchError> {
    let _base = validate_fetch_inputs(input)?;
    let urls = models_urls(&input.base_url)?;
    let client = build_http_client()?;
    let headers = build_fetch_headers(input.protocol_family, &input.api_key, &input.custom_headers);
    let timeout = input.timeouts.fetch;

    let first_url = page_one_url(&urls[0], input.protocol_family);
    let first = request_page(&client, &first_url, &headers, timeout, &input.api_key).await;
    let (models_page_url, first_page) = match first {
        Ok(page) => (urls[0].clone(), page),
        Err(first_err) => {
            let fallback_allowed =
                matches!(first_err, CloudFetchError::NotFound { .. }) && urls.len() > 1;
            if !fallback_allowed {
                return Err(first_err);
            }
            let alt_url = urls[1].clone();
            let alt_first = page_one_url(&alt_url, input.protocol_family);
            let page = request_page(&client, &alt_first, &headers, timeout, &input.api_key).await?;
            (alt_url, page)
        }
    };

    let mut models = first_page.models;
    let mut pages_fetched: u32 = 1;
    let mut pagination_truncated = false;
    if input.protocol_family == ProtocolFamily::AnthropicMessages {
        let mut seen_cursors = BTreeSet::new();
        let mut cursor = if first_page.has_more == Some(true) {
            first_page.last_id
        } else {
            None
        };
        while let Some(after) = cursor {
            if pages_fetched >= MAX_MODEL_PAGES {
                pagination_truncated = true;
                break;
            }
            if !seen_cursors.insert(after.clone()) {
                break;
            }
            let encoded = percent_encode_query(&after);
            let next_url = format!("{models_page_url}?limit={PAGE_SIZE_LIMIT}&after_id={encoded}");
            let page = request_page(&client, &next_url, &headers, timeout, &input.api_key).await?;
            pages_fetched = pages_fetched.saturating_add(1);
            models.extend(page.models);
            cursor = if page.has_more == Some(true) {
                page.last_id
            } else {
                None
            };
        }
    }

    // Cross-page first-seen dedupe after the bounded page loop.
    let mut seen_ids = BTreeSet::new();
    let deduped: Vec<CloudModelOption> = models
        .into_iter()
        .filter(|m| seen_ids.insert(m.id.clone()))
        .collect();
    Ok(CloudFetchResult {
        models: deduped,
        pages_fetched,
        pagination_truncated,
    })
}

fn outcome_from_error(err: &CloudFetchError) -> CloudTestOutcome {
    let (status, status_text) = match err {
        CloudFetchError::InvalidKey { .. } => (CloudTestCategory::InvalidKey, "Key invalid"),
        CloudFetchError::MissingPermission { .. } => (
            CloudTestCategory::Unverified,
            "Not verified: key lacks model-list permission (check scopes or try chat)",
        ),
        CloudFetchError::Forbidden { .. } => (
            CloudTestCategory::Unverified,
            "Not verified: access forbidden (check key permissions, budget limits or region)",
        ),
        CloudFetchError::PaymentRequired { .. } => (
            CloudTestCategory::Unverified,
            "Not verified: account credit limit reached (check provider billing balance)",
        ),
        CloudFetchError::RateLimited { .. } => (
            CloudTestCategory::Unverified,
            "Not verified: provider rate limit hit (retry in a moment)",
        ),
        CloudFetchError::RedirectRefused { .. } => (
            CloudTestCategory::Unverified,
            "Not verified: endpoint redirected - set Base URL to the final https:// address",
        ),
        CloudFetchError::NotFound { .. } => (
            CloudTestCategory::Unverified,
            "Not verified: model endpoint not found (check Base URL path)",
        ),
        CloudFetchError::Timeout => (
            CloudTestCategory::Unverified,
            "Not verified: request timed out (check network and Base URL host)",
        ),
        CloudFetchError::Unreachable { .. } => (
            CloudTestCategory::Unverified,
            "Not verified: provider unreachable (check network and Base URL)",
        ),
        CloudFetchError::Malformed { .. } => (
            CloudTestCategory::Unverified,
            "Not verified: unexpected response format from provider",
        ),
        CloudFetchError::UpstreamServer { .. } => (
            CloudTestCategory::Unverified,
            "Not verified: provider server error (retry shortly)",
        ),
        CloudFetchError::UpstreamEnvelope { .. } | CloudFetchError::Validation { .. } => (
            CloudTestCategory::Unverified,
            "Not verified: provider returned an error message (check Base URL and model access)",
        ),
    };
    CloudTestOutcome {
        status,
        status_text: status_text.to_string(),
        detail: format!("{err}"),
    }
}

fn verified_outcome(note: &str) -> CloudTestOutcome {
    CloudTestOutcome {
        status: CloudTestCategory::Verified,
        status_text: "Key verified".to_string(),
        detail: note.to_string(),
    }
}

/// Tests connection with exact 3-state classification (Validation returned as Err).
pub async fn test_connection(input: &CloudFetchInput) -> Result<CloudTestOutcome, CloudFetchError> {
    let base = validate_fetch_inputs(input)?;
    let client = build_http_client()?;
    if let Some(kc) = cloud_preset(&input.preset_id).and_then(|p| p.key_check) {
        let kurl = key_check_url(&base, &kc)?;
        ensure_not_own_server(&kurl, &input.own_server_ports)?;
        let headers = build_key_check_headers(&input.api_key, &input.custom_headers);
        let (status, body) = match send_get_capped(
            &client,
            &kurl,
            &headers,
            input.timeouts.check,
            &input.api_key,
        )
        .await
        {
            Ok(pair) => pair,
            Err(e) => return Ok(outcome_from_error(&e)),
        };
        if (200..300).contains(&status) {
            let is_object =
                serde_json::from_str::<BTreeMap<String, serde::de::IgnoredAny>>(&body).is_ok();
            if is_object {
                return Ok(verified_outcome(
                    "Provider key endpoint accepted the API key.",
                ));
            }
            return Ok(CloudTestOutcome {
                status: CloudTestCategory::Unverified,
                status_text: "Not verified: key endpoint returned unexpected content".to_string(),
                detail: "The key endpoint returned non-JSON content (possible proxy or captive portal). Check Base URL."
                    .to_string(),
            });
        }
        return Ok(outcome_from_error(&classify_status(
            status,
            &body,
            &input.api_key,
        )));
    }

    let preset_listing_disabled = cloud_preset(&input.preset_id)
        .map(|p| !p.supports_model_listing)
        .unwrap_or(false);
    if !input.supports_model_listing && preset_listing_disabled {
        // Presets whose catalog disables /models never probe a public/nonexistent catalog to
        // fake "key accepted" or fail a valid key with a misleading 404 (GOAL-019 C03).
        return Ok(CloudTestOutcome {
            status: CloudTestCategory::Unverified,
            status_text: "Not verified: model listing not supported by this preset".to_string(),
            detail: "Live model listing is disabled for this preset. Curated models are loaded; confirm your API key with a short chat or in the provider console."
                .to_string(),
        });
    }

    if !input.supports_model_listing {
        // Manual per-form opt-out on a listing-capable or custom endpoint keeps its probe.
        let probe_url = format!("{base}/models");
        let headers =
            build_fetch_headers(input.protocol_family, &input.api_key, &input.custom_headers);
        let (status, body) = match send_get_capped(
            &client,
            &probe_url,
            &headers,
            input.timeouts.check,
            &input.api_key,
        )
        .await
        {
            Ok(pair) => pair,
            Err(e) => return Ok(outcome_from_error(&e)),
        };
        if (200..300).contains(&status) {
            return Ok(verified_outcome(
                "Provider probe endpoint responded; key accepted on probe.",
            ));
        }
        return Ok(outcome_from_error(&classify_status(
            status,
            &body,
            &input.api_key,
        )));
    }

    let mut check_input = input.clone();
    check_input.timeouts.fetch = input.timeouts.check;
    match fetch_models(&check_input).await {
        Ok(_) if tessari_chat_types::cloud_listing_is_public(&input.preset_id) => Ok(CloudTestOutcome {
            status: CloudTestCategory::Unverified,
            status_text: "Not verified: public model catalog".to_string(),
            detail: "This provider serves its model list without checking the API key. Models are available to load; confirm your key with a short chat or in the provider console."
                .to_string(),
        }),
        Ok(res) => Ok(verified_outcome(&format!(
            "Provider listed {} model(s); the configured key was accepted.",
            res.models.len()
        ))),
        Err(e @ CloudFetchError::Validation { .. }) => Err(e),
        Err(e) => Ok(outcome_from_error(&e)),
    }
}
