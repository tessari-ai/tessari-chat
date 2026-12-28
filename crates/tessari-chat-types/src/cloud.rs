//! Shared cloud provider value types used by storage, infrastructure, app and UI.

use std::collections::BTreeMap;
use std::fmt;

use serde::{Deserialize, Serialize};

/// Mask string used in UI DTOs in place of secret values.
pub const CLOUD_SECRET_MASK: &str = "****";
/// Reserved preset id for a user-configured custom endpoint.
pub const CUSTOM_PRESET_ID: &str = "custom";

/// Last connected cloud provider and model, remembered separately from `app_settings`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CloudSelection {
    /// Cloud provider record id.
    pub provider_id: String,
    /// Connected model id.
    pub model_id: String,
}

/// Upstream chat wire protocol family of a cloud provider.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ProtocolFamily {
    /// OpenAI-compatible `POST {base}/chat/completions` streaming wire.
    #[default]
    OpenaiChatCompletions,
    /// Anthropic `POST {base}/messages` wire (`.../v1/messages` on Anthropic).
    AnthropicMessages,
}

impl ProtocolFamily {
    /// Kebab-case wire identifier.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::OpenaiChatCompletions => "openai-chat-completions",
            Self::AnthropicMessages => "anthropic-messages",
        }
    }
}

impl fmt::Display for ProtocolFamily {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Atomic `key_check` descriptor used by Test connection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeyCheck {
    /// Relative path beginning with `/` joined to `base_url` (for example `/key`).
    Path(&'static str),
    /// Absolute https URL constrained to related hosts of `base_url`.
    Url(&'static str),
}

/// Official documented model seed when live listing is disabled or optional.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CuratedModelSeed {
    /// Model id on the wire.
    pub id: &'static str,
    /// Display label.
    pub label: &'static str,
    /// Verified context window in tokens (`None` when not a single fixed figure).
    pub context_length: Option<u32>,
}

/// Static cloud provider preset definition from the C1 source-verified catalog.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CloudPreset {
    /// Preset identifier (`provider` in Atomic registry or `official_doc` id).
    pub id: &'static str,
    /// Full disambiguated display name used in cards and headings.
    pub display_name: &'static str,
    /// Compact chip label in preset selector.
    pub short_label: &'static str,
    /// Default API base URL from C1 matrix (trailing slash stripped).
    pub default_base_url: &'static str,
    /// Documented region alternatives for this same protocol family.
    pub alt_base_urls: &'static [&'static str],
    /// Non-color region and key-scope hint shown under `Base URL`.
    pub region_hint: &'static str,
    /// Chat protocol family.
    pub protocol_family: ProtocolFamily,
    /// Whether live model listing is supported as default refresh path.
    pub supports_model_listing: bool,
    /// Optional dedicated key-check endpoint (`openrouter` `/key`).
    pub key_check: Option<KeyCheck>,
    /// Official curated model seeds used when list is empty at create.
    pub curated_models: &'static [CuratedModelSeed],
}

/// One cached model option (never carries invented price or context values).
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct CloudModelOption {
    /// Model identifier sent on the wire.
    pub id: String,
    /// Human-readable label (`name`/`display_name` or `id`).
    pub label: String,
    /// Context window in tokens when supplied by the source, else `None`.
    pub context_length: Option<u32>,
    /// Owning organization field when supplied by the source.
    pub owned_by: Option<String>,
    /// Declared or resolved image-input support; `None` = source did not declare.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub supports_images: Option<bool>,
}

/// Resolves whether a cloud model route supports image input (`explicit` cache bit first, then model family rules).
pub fn cloud_model_supports_images(
    explicit: Option<bool>,
    preset_id: &str,
    model_id: &str,
) -> bool {
    if let Some(v) = explicit {
        return v;
    }
    let m = model_id.trim().to_ascii_lowercase();
    const TEXT_ONLY: &[&str] = &[
        "o3-mini",
        "o1-mini",
        "gpt-3.5",
        "codestral",
        "sonar",
        "command-a",
        "command-r",
        "minimax-m2",
        "text-embedding",
        "deepseek-chat",
        "deepseek-reasoner",
    ];
    if TEXT_ONLY.iter().any(|p| m.contains(p)) || m.contains("gemini-embedding") {
        return false;
    }
    const VISION: &[&str] = &[
        "gpt-4o",
        "gpt-4.1",
        "gpt-4.5",
        "gpt-5",
        "gpt-4-turbo",
        "gpt-4-vision",
        "chatgpt-4o",
        "o3",
        "o4-mini",
        "claude-3",
        "claude-sonnet-4",
        "claude-opus-4",
        "claude-haiku-4",
        "claude-3-5",
        "claude-3-7",
        "qwen-vl",
        "qwen2-vl",
        "qwen2.5-vl",
        "qwen3-vl",
        "-vl",
        "llava",
        "pixtral",
        "glm-4v",
        "glm-4.5v",
        "glm-4.6v",
        "step-1v",
        "step-3",
        "muse-spark",
        "minimax-m3",
        "llama-4-scout",
        "llama-4-maverick",
        "grok-2-vision",
        "grok-4-1-fast",
        "grok-4.20",
        "kimi-vl",
    ];
    if VISION.iter().any(|p| m.contains(p)) {
        return true;
    }
    // Kimi K3 family native visual understanding (https://platform.kimi.ai/docs/models, retrieved 2026-12-28).
    let bare_model = m.rsplit('/').next().unwrap_or(&m);
    if bare_model.starts_with("k3") || bare_model.starts_with("kimi-k3") {
        return true;
    }
    if m.contains("gemini-") && !m.contains("embedding") {
        return true;
    }
    if m.contains("llama-3.2") && m.contains("vision") {
        return true;
    }
    preset_id == CUSTOM_PRESET_ID
}

/// Domain input for creating or updating a cloud provider row.
/// `Debug` is manually redacted so an in-progress form draft never logs a raw key.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct CloudProviderDraft {
    /// Preset identifier or `CUSTOM_PRESET_ID`.
    pub preset_id: String,
    /// Display name (trimmed non-empty, max 80 chars).
    pub display_name: String,
    /// Effective base URL (user override or preset default), trailing `/` stripped.
    pub base_url: String,
    /// Raw API key input; blank or `****` on update preserves stored key.
    pub api_key: String,
    /// Whether config is enabled for cloud launch selection.
    pub enabled: bool,
    /// Wire family (used from draft only when `preset_id == custom`).
    pub protocol_family: ProtocolFamily,
    /// Model-listing flag (used from draft only when `preset_id == custom`).
    pub supports_model_listing: bool,
    /// User extra custom HTTP headers (`custom_header` entries).
    pub custom_headers: BTreeMap<String, String>,
    /// Non-secret extra setting map (`settings` entries other than `api-key`/`base-url`).
    pub settings_extra: BTreeMap<String, String>,
    /// Optional explicit seed models on create (empty uses preset curated seeds).
    pub models_cache: Vec<CloudModelOption>,
    /// Explicit fetch timestamp when seeding from an existing fetch.
    pub models_fetched_at_ms: Option<u64>,
}

impl Default for CloudProviderDraft {
    fn default() -> Self {
        Self {
            preset_id: "openrouter".to_string(),
            display_name: "OpenRouter".to_string(),
            base_url: "https://openrouter.ai/api/v1".to_string(),
            api_key: String::new(),
            enabled: true,
            protocol_family: ProtocolFamily::OpenaiChatCompletions,
            supports_model_listing: true,
            custom_headers: BTreeMap::new(),
            settings_extra: BTreeMap::new(),
            models_cache: Vec::new(),
            models_fetched_at_ms: None,
        }
    }
}

impl CloudProviderDraft {
    /// Builds a draft pre-filled with the preset defaults (key left blank).
    pub fn for_preset(preset_id: &str) -> Self {
        match crate::cloud_preset(preset_id) {
            Some(p) => Self {
                preset_id: p.id.to_string(),
                display_name: p.display_name.to_string(),
                base_url: p.default_base_url.to_string(),
                protocol_family: p.protocol_family,
                supports_model_listing: p.supports_model_listing,
                ..Self::default()
            },
            None => Self {
                preset_id: preset_id.to_string(),
                display_name: String::new(),
                ..Self::default()
            },
        }
    }
}

impl fmt::Debug for CloudProviderDraft {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CloudProviderDraft")
            .field("preset_id", &self.preset_id)
            .field("display_name", &self.display_name)
            .field("base_url", &self.base_url)
            .field(
                "api_key",
                &if self.api_key.is_empty() {
                    ""
                } else {
                    CLOUD_SECRET_MASK
                },
            )
            .field("enabled", &self.enabled)
            .field("protocol_family", &self.protocol_family)
            .field("supports_model_listing", &self.supports_model_listing)
            .field(
                "custom_header_keys",
                &self.custom_headers.keys().collect::<Vec<_>>(),
            )
            .field(
                "settings_extra_keys",
                &self.settings_extra.keys().collect::<Vec<_>>(),
            )
            .field("models_count", &self.models_cache.len())
            .finish()
    }
}

/// Returns true when the base URL host is loopback (`localhost` or loopback IP).
pub fn is_loopback_base_url(base_url: &str) -> bool {
    let Some((_, after_scheme)) = base_url.trim().split_once("://") else {
        return false;
    };
    let auth_end = after_scheme
        .find(['/', '?', '#'])
        .unwrap_or(after_scheme.len());
    let authority = &after_scheme[..auth_end];
    let host = if let Some(rest) = authority.strip_prefix('[') {
        match rest.split_once(']') {
            Some((h, _)) => h,
            None => rest,
        }
    } else {
        match authority.rsplit_once(':') {
            Some((h, _)) => h,
            None => authority,
        }
    };
    let lower = host.to_ascii_lowercase();
    if lower == "localhost" {
        return true;
    }
    match host.parse::<std::net::IpAddr>() {
        Ok(ip) => ip.is_loopback(),
        Err(_) => false,
    }
}

/// Returns true when preset officially supports selecting OpenAI vs Anthropic wire family.
pub fn preset_supports_protocol_override(preset_id: &str) -> bool {
    matches!(preset_id, "kimi-subscription" | "minimax-subscription")
}

/// Normalizes preset base URL for Kimi `/coding` root and MiniMax protocol-specific roots.
pub fn normalize_preset_base_url(
    preset_id: &str,
    protocol_family: ProtocolFamily,
    base_url: &str,
) -> String {
    let kimi_base = normalize_kimi_coding_base_url(base_url);
    if preset_id != "minimax-subscription" {
        return kimi_base;
    }
    let trimmed = kimi_base.trim_end_matches('/');
    for origin in ["https://api.minimax.io", "https://api.minimax.cn"] {
        if let Some(rest) = trimmed.strip_prefix(origin) {
            if rest == "/v1" || rest == "/anthropic" || rest == "/anthropic/v1" {
                return match protocol_family {
                    ProtocolFamily::AnthropicMessages => format!("{origin}/anthropic/v1"),
                    ProtocolFamily::OpenaiChatCompletions => format!("{origin}/v1"),
                };
            }
        }
    }
    kimi_base
}

/// Default model id for Kimi Code subscription when user has not picked another.
pub const DEFAULT_KIMI_MODEL_ID: &str = "k3.2-flash";

/// Normalizes Kimi Code base URL (`/coding` or `/coding/`) to the `/coding/v1` wire base.
pub fn normalize_kimi_coding_base_url(base_url: &str) -> String {
    let trimmed = base_url.trim().trim_end_matches('/');
    for origin in ["https://api.kimi.ai", "https://api.kimi.com"] {
        if let Some(rest) = trimmed.strip_prefix(origin) {
            if rest == "/coding" {
                return format!("{origin}/coding/v1");
            }
        }
    }
    trimmed.to_string()
}

/// Default model id pre-selected for a preset on the Cloud launch tab.
pub fn default_cloud_model_id(preset_id: &str) -> Option<String> {
    if preset_id == "kimi-subscription" {
        return Some(DEFAULT_KIMI_MODEL_ID.to_string());
    }
    crate::cloud_preset(preset_id)
        .and_then(|p| p.curated_models.first())
        .map(|m| m.id.to_string())
}

#[cfg(test)]
mod vision_resolver_tests {
    use super::cloud_model_supports_images;

    #[test]
    fn test_resolver_explicit_metadata_wins_over_name_heuristics() {
        assert!(!cloud_model_supports_images(
            Some(false),
            "openrouter",
            "gpt-4o"
        ));
        assert!(cloud_model_supports_images(
            Some(true),
            "openrouter",
            "deepseek-chat"
        ));
    }

    #[test]
    fn test_resolver_known_vision_families_return_true() {
        for id in [
            "gpt-4o",
            "openai/gpt-4o",
            "gpt-4.1",
            "gpt-4o-mini",
            "claude-3-5-sonnet",
            "claude-sonnet-4-20250514",
            "gemini-2.0-flash",
            "qwen2.5-vl-72b",
            "pixtral-12b",
            "glm-4v",
        ] {
            assert!(
                cloud_model_supports_images(None, "openrouter", id),
                "expected vision for {id}"
            );
        }
    }

    #[test]
    fn test_resolver_text_only_and_unknown_models_default_false() {
        for id in [
            "o3-mini",
            "o1-mini",
            "gpt-3.5-turbo",
            "codestral",
            "deepseek-chat",
            "deepseek-reasoner",
            "sonar",
            "command-r",
            "minimax-m2",
            "text-embedding-3-large",
            "gemini-embedding-001",
            "unknown-totally",
        ] {
            assert!(
                !cloud_model_supports_images(None, "openrouter", id),
                "expected text-only for {id}"
            );
        }
    }

    #[test]
    fn test_resolver_kimi_k3_family_defaults_true_and_explicit_false_still_wins() {
        for preset in ["kimi-subscription", "moonshot", "openrouter"] {
            for id in [
                "k3.2-flash",
                "K3.2-Flash",
                "kimi-k3.2-flash",
                "moonshotai/kimi-k3.2-flash",
                "k3.1-pro",
                "k3.1-pro-highspeed",
                "kimi-k3.1-pro",
                "kimi-k3.1-pro-highspeed",
                "k3",
                "k3-256k",
                "kimi-k3",
            ] {
                assert!(
                    cloud_model_supports_images(None, preset, id),
                    "Kimi K3 family native vision expected without metadata for {preset} {id}"
                );
            }
        }
        assert!(
            !cloud_model_supports_images(Some(false), "kimi-subscription", "k3.2-flash"),
            "explicit Some(false) metadata must still override family heuristic"
        );
        assert!(
            cloud_model_supports_images(Some(true), "openrouter", "text-only-model"),
            "explicit Some(true) metadata still wins"
        );
    }

    #[test]
    fn test_resolver_custom_preset_defaults_true_unless_explicit_false() {
        assert!(cloud_model_supports_images(
            None,
            "custom",
            "my-openai-compatible-vlm"
        ));
        assert!(!cloud_model_supports_images(
            Some(false),
            "custom",
            "my-text-endpoint"
        ));
    }
}
