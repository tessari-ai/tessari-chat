//! Pure validation, label, region and empty-state copy helpers for cloud forms.

use tessari_chat_types::{cloud_preset, is_loopback_base_url, CLOUD_SECRET_MASK, CUSTOM_PRESET_ID};

use crate::cloud_state::CloudTestStatus;
use crate::launch_cloud_state::{CloudField, EmptyCloudKind, LaunchCloudState};

const CLEARTEXT_HTTP_WARNING: &str = "Cleartext HTTP warning: Base URL uses http:// on a non-loopback host. Your API key and prompts travel unencrypted on the network. Prefer https:// when the provider offers it.";

const KIMI_REGIONS: &[(&str, &str)] = &[
    ("Overseas", "https://api.kimi.ai/coding/v1"),
    ("China", "https://api.kimi.com/coding/v1"),
];
const MOONSHOT_REGIONS: &[(&str, &str)] = &[
    ("Global", "https://api.moonshot.ai/v1"),
    ("China", "https://api.moonshot.cn/v1"),
];
const QWEN_REGIONS: &[(&str, &str)] = &[
    (
        "Global",
        "https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
    ),
    ("China", "https://dashscope.aliyuncs.com/compatible-mode/v1"),
];
const MINIMAX_REGIONS: &[(&str, &str)] = &[
    ("Global", "https://api.minimax.io/v1"),
    ("China", "https://api.minimaxi.com/v1"),
];

/// Non-blocking cleartext HTTP warning for non-loopback `http://` URLs.
pub(crate) fn cleartext_warning_for(base_url: &str) -> Option<String> {
    let b = base_url.trim();
    if b.to_ascii_lowercase().starts_with("http://") && !is_loopback_base_url(b) {
        Some(CLEARTEXT_HTTP_WARNING.to_string())
    } else {
        None
    }
}

/// Persistent label and accessible name for the API Key field (never includes key text).
pub(crate) fn api_key_label(
    preset_id: &str,
    base_url: &str,
    _editing_with_key: bool,
) -> (String, String) {
    if preset_id == CUSTOM_PRESET_ID && is_loopback_base_url(base_url) {
        (
            "API Key (optional on local loopback)".to_string(),
            "API Key, optional".to_string(),
        )
    } else {
        (
            "API Key (required)".to_string(),
            "API Key, required".to_string(),
        )
    }
}

/// Documented region selector chips `(chip label, exact base URL)` for a preset.
const ZAI_REGIONS: &[(&str, &str)] = &[
    ("Global", "https://api.z.ai/api/paas/v4"),
    ("China", "https://open.bigmodel.cn/api/paas/v4"),
];
const SILICONFLOW_REGIONS: &[(&str, &str)] = &[
    ("Global", "https://api.siliconflow.com/v1"),
    ("China", "https://api.siliconflow.cn/v1"),
];
const MINIMAX_SUB_REGIONS: &[(&str, &str)] = &[
    ("Global", "https://api.minimax.io/anthropic/v1"),
    ("China", "https://api.minimax.cn/anthropic/v1"),
];
const QWEN_SUB_REGIONS: &[(&str, &str)] = &[
    (
        "International",
        "https://coding-intl.dashscope.aliyuncs.com/v1",
    ),
    ("China", "https://coding.dashscope.aliyuncs.com/v1"),
];
const MIMO_SUB_REGIONS: &[(&str, &str)] = &[
    ("Singapore", "https://token-plan-sgp.xiaomimimo.com/v1"),
    ("China", "https://token-plan-cn.xiaomimimo.com/v1"),
    ("Europe", "https://token-plan-ams.xiaomimimo.com/v1"),
];

pub(crate) fn region_options(preset_id: &str) -> &'static [(&'static str, &'static str)] {
    match preset_id {
        "kimi-subscription" => KIMI_REGIONS,
        "moonshot" => MOONSHOT_REGIONS,
        "qwen" => QWEN_REGIONS,
        "minimax" => MINIMAX_REGIONS,
        "zai" => ZAI_REGIONS,
        "siliconflow" => SILICONFLOW_REGIONS,
        "minimax-subscription" => MINIMAX_SUB_REGIONS,
        "qwen-subscription" => QWEN_SUB_REGIONS,
        "mimo-subscription" => MIMO_SUB_REGIONS,
        _ => &[],
    }
}

/// Classifies the active empty state subtype from current state.
pub(crate) fn empty_state_kind(
    s: &LaunchCloudState,
    filtered_model_count: usize,
) -> Option<EmptyCloudKind> {
    if !s.model_filter.trim().is_empty() && filtered_model_count == 0 {
        return Some(EmptyCloudKind::NoResults);
    }
    if s.rows_error.is_some() && s.rows.is_empty() {
        return Some(EmptyCloudKind::ErrorEmpty);
    }
    if let Some(t) = &s.test_status {
        if t.status == CloudTestStatus::Unverified
            && (t.status_text.contains("permission") || t.status_text.contains("forbidden"))
        {
            return Some(EmptyCloudKind::NoPermissions);
        }
    }
    if s.rows.is_empty() && !s.rows_loading {
        return Some(if s.last_deleted_name.is_some() {
            EmptyCloudKind::UserCleared
        } else {
            EmptyCloudKind::FirstUse
        });
    }
    None
}

/// Returns `(reason, value, action label)` 3-part copy for an empty subtype.
pub(crate) fn empty_state_copy(kind: EmptyCloudKind, query: &str) -> (String, String, String) {
    match kind {
        EmptyCloudKind::FirstUse => (
            "No cloud providers saved yet.".to_string(),
            "Add OpenRouter, Kimi (Subscription), Kimi (Platform) or another provider to use cloud models alongside local ones.".to_string(),
            "Add provider".to_string(),
        ),
        EmptyCloudKind::UserCleared => (
            "Last cloud provider removed.".to_string(),
            "Saved models cache for removed entries is cleared from the list; local models are unchanged.".to_string(),
            "Add another provider".to_string(),
        ),
        EmptyCloudKind::NoResults => (
            format!("No models matching \"{query}\"."),
            "Try a shorter model id or fetch the latest list from the provider.".to_string(),
            "Clear filter".to_string(),
        ),
        EmptyCloudKind::NoPermissions => (
            "This key cannot list models for the selected endpoint.".to_string(),
            "The key may lack model-list scope or hit a budget/permission limit; it is not confirmed invalid. You can try a known model ID directly.".to_string(),
            "Edit API key".to_string(),
        ),
        EmptyCloudKind::ErrorEmpty => (
            "We couldn't load models from the provider.".to_string(),
            "Check network, Base URL and API key status above; your saved settings and key were not changed.".to_string(),
            "Fetch models".to_string(),
        ),
    }
}

/// Non-color model cache summary label (`1 model cached` / `N models cached` / curated label).
pub(crate) fn models_cached_label(count: usize, fetched: bool) -> String {
    if !fetched {
        return format!("Using built-in curated model list ({count} models)");
    }
    if count == 1 {
        "1 model cached".to_string()
    } else {
        format!("{count} models cached")
    }
}

/// Pure form validation before calling store bridge on Save (0 store calls on error).
pub(crate) fn validate_form_for_save(s: &LaunchCloudState) -> Result<(), (CloudField, String)> {
    if let Err(msg) = s.form.validate() {
        return Err((CloudField::DisplayName, msg));
    }
    let default_base = cloud_preset(&s.form.preset_id)
        .map(|p| p.default_base_url)
        .unwrap_or("");
    let raw_base = if s.form.base_url.trim().is_empty() {
        default_base
    } else {
        s.form.base_url.trim()
    };
    let base = tessari_chat_types::normalize_preset_base_url(
        &s.form.preset_id,
        s.form.protocol_family,
        raw_base,
    );
    if !(base.starts_with("http://") || base.starts_with("https://")) || base.len() <= 10 {
        return Err((
            CloudField::BaseUrl,
            "Enter a full http:// or https:// Base URL such as https://openrouter.ai/api/v1 (without an embedded password or query string).".to_string(),
        ));
    }
    let key = s.form.api_key.trim();
    if key == CLOUD_SECRET_MASK && s.form.editing_id.is_none() {
        return Err((
            CloudField::ApiKey,
            "Do not paste the mask placeholder as a new API key. Paste the real key from your provider console.".to_string(),
        ));
    }
    let stored_key_kept = if let Some(eid) = &s.form.editing_id {
        (key.is_empty() || key == CLOUD_SECRET_MASK)
            && s.rows
                .iter()
                .find(|r| &r.id == eid)
                .map(|r| r.has_api_key)
                .unwrap_or(true)
    } else {
        false
    };
    let loopback_optional = s.form.preset_id == CUSTOM_PRESET_ID && is_loopback_base_url(&base);
    if !stored_key_kept && key.is_empty() && !loopback_optional {
        return Err((
            CloudField::ApiKey,
            "Paste your API key to save this provider. The key is stored locally in the app database and shown only as **** afterwards.".to_string(),
        ));
    }
    Ok(())
}
