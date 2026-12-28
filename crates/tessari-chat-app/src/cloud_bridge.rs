//! Bridge conversions between cloud provider storage views/records and UI DTOs.

use std::collections::BTreeMap;

use tessari_chat_infrastructure::engines::{
    CloudFetchError, CloudFetchInput, CloudTestCategory, CloudTestOutcome, CloudTimeouts,
};
use tessari_chat_storage::cloud_providers::{CloudProviderRecord, CloudProviderView};
use tessari_chat_types::{
    cloud_preset, is_loopback_base_url, CloudProviderDraft, CLOUD_SECRET_MASK,
};
use tessari_chat_ui::cloud_state::{
    CloudProviderFormDraft, CloudProviderRowData, CloudTestResultData, CloudTestStatus,
    CLOUD_UI_SECRET_MASK,
};

fn parse_header_lines(text: &str) -> std::result::Result<Vec<(String, String)>, String> {
    let mut out = Vec::new();
    for line in text.lines() {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        match t.split_once(':') {
            Some((k, v)) => {
                let name = k.trim();
                if name.is_empty() {
                    return Err(
                        "Custom header lines must have a non-empty name before ':'".to_string()
                    );
                }
                out.push((name.to_string(), v.trim().to_string()));
            }
            None => return Err("Custom headers must use Name: Value lines".to_string()),
        }
    }
    Ok(out)
}

fn parse_kv_lines(text: &str) -> std::result::Result<BTreeMap<String, String>, String> {
    let mut map = BTreeMap::new();
    for line in text.lines() {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        match t.split_once('=') {
            Some((k, v)) if !k.trim().is_empty() => {
                map.insert(k.trim().to_string(), v.trim().to_string());
            }
            _ => return Err("Extra settings must use key=value lines".to_string()),
        }
    }
    Ok(map)
}

/// Converts an ephemeral UI form plus optional stored record into a domain draft.
pub(crate) fn form_to_draft(
    form: &CloudProviderFormDraft,
    existing: Option<&CloudProviderRecord>,
) -> std::result::Result<CloudProviderDraft, String> {
    form.validate()?;
    let input_key = form.api_key.trim();
    let api_key = if !input_key.is_empty() && input_key != CLOUD_UI_SECRET_MASK {
        input_key.to_string()
    } else {
        existing.map(|r| r.api_key.clone()).unwrap_or_default()
    };

    let mut custom_headers = BTreeMap::new();
    for (name, val) in parse_header_lines(&form.custom_headers_text)? {
        if val.is_empty() || val == CLOUD_UI_SECRET_MASK || val == CLOUD_SECRET_MASK {
            if let Some(prev) = existing.and_then(|r| r.custom_headers.get(&name)) {
                custom_headers.insert(name, prev.clone());
            } else {
                return Err(format!(
                    "Custom header '{name}' needs a non-empty value when adding it"
                ));
            }
        } else {
            custom_headers.insert(name, val);
        }
    }

    let settings_extra = parse_kv_lines(&form.settings_extra_text)?;
    let raw_base = if form.base_url.trim().is_empty() {
        cloud_preset(&form.preset_id)
            .map(|p| p.default_base_url.to_string())
            .unwrap_or_default()
    } else {
        form.base_url.trim().to_string()
    };
    let base_url = tessari_chat_types::normalize_preset_base_url(
        &form.preset_id,
        form.protocol_family,
        &raw_base,
    );
    let display_name = if form.display_name.trim().is_empty() {
        cloud_preset(&form.preset_id)
            .map(|p| p.display_name.to_string())
            .unwrap_or_else(|| form.display_name.trim().to_string())
    } else {
        form.display_name.trim().to_string()
    };

    Ok(CloudProviderDraft {
        preset_id: form.preset_id.clone(),
        display_name,
        base_url,
        api_key,
        enabled: form.enabled,
        protocol_family: form.protocol_family,
        supports_model_listing: form.supports_model_listing,
        custom_headers,
        settings_extra,
        models_cache: Vec::new(),
        models_fetched_at_ms: None,
    })
}

fn row_from_view(view: CloudProviderView, active_label: Option<&str>) -> CloudProviderRowData {
    let is_active = active_label
        .map(|l| l.starts_with(&format!("{} / ", view.display_name)))
        .unwrap_or(false);
    let status_text = if is_active {
        format!("Connected - {} models", view.models_cache.len())
    } else if !view.has_api_key {
        "Not configured".to_string()
    } else {
        "Configured - not verified".to_string()
    };
    let cleartext_warning = if view.base_url.to_ascii_lowercase().starts_with("http://")
        && !is_loopback_base_url(&view.base_url)
    {
        Some(
            "Cleartext HTTP warning: Base URL uses http:// on a non-loopback host. Your API key and prompts travel unencrypted on the network. Prefer https:// when the provider offers it."
                .to_string(),
        )
    } else {
        None
    };
    let region_hint = cloud_preset(&view.preset_id)
        .map(|p| p.region_hint.to_string())
        .unwrap_or_else(|| {
            "Custom endpoint: API requests go only to your configured Base URL.".to_string()
        });
    CloudProviderRowData {
        id: view.id,
        preset_id: view.preset_id,
        display_name: view.display_name,
        base_url: view.base_url,
        enabled: view.enabled,
        protocol_family: view.protocol_family,
        supports_model_listing: view.supports_model_listing,
        models: view.models_cache,
        models_fetched_at_ms: view.models_fetched_at_ms,
        has_api_key: view.has_api_key,
        api_key_mask: view.api_key_mask,
        custom_headers: view.custom_headers,
        settings_extra: view.settings_extra,
        status_text,
        cleartext_warning,
        region_hint,
    }
}

/// Converts masked service views into masked UI rows.
pub(crate) fn rows_from_views(
    views: Vec<CloudProviderView>,
    active_label: Option<&str>,
) -> Vec<CloudProviderRowData> {
    views
        .into_iter()
        .map(|v| row_from_view(v, active_label))
        .collect()
}

/// Builds validated fetch/test input from the current form plus stored record on edit.
pub(crate) fn fetch_input_from_form(
    form: &CloudProviderFormDraft,
    existing: Option<&CloudProviderRecord>,
    own_ports: Vec<u16>,
) -> std::result::Result<CloudFetchInput, String> {
    let draft = form_to_draft(form, existing)?;
    let protocol_family = if tessari_chat_types::preset_supports_protocol_override(&draft.preset_id)
    {
        draft.protocol_family
    } else {
        cloud_preset(&draft.preset_id)
            .map(|p| p.protocol_family)
            .unwrap_or(draft.protocol_family)
    };
    let base_url = tessari_chat_types::normalize_preset_base_url(
        &draft.preset_id,
        protocol_family,
        &draft.base_url,
    );
    Ok(CloudFetchInput {
        base_url,
        api_key: draft.api_key,
        preset_id: draft.preset_id,
        protocol_family,
        supports_model_listing: draft.supports_model_listing,
        custom_headers: draft.custom_headers,
        own_server_ports: own_ports,
        timeouts: CloudTimeouts::default(),
    })
}

/// Builds fetch input from a stored DB record (raw key never leaves the bridge).
pub(crate) fn fetch_input_from_record(
    record: &CloudProviderRecord,
    own_ports: Vec<u16>,
) -> CloudFetchInput {
    let protocol_family =
        if tessari_chat_types::preset_supports_protocol_override(&record.preset_id) {
            record.protocol_family
        } else {
            cloud_preset(&record.preset_id)
                .map(|p| p.protocol_family)
                .unwrap_or(record.protocol_family)
        };
    let base_url = tessari_chat_types::normalize_preset_base_url(
        &record.preset_id,
        protocol_family,
        &record.base_url,
    );
    CloudFetchInput {
        base_url,
        api_key: record.api_key.clone(),
        preset_id: record.preset_id.clone(),
        protocol_family,
        supports_model_listing: record.supports_model_listing,
        custom_headers: record.custom_headers.clone(),
        own_server_ports: own_ports,
        timeouts: CloudTimeouts::default(),
    }
}

/// Collects this app's own `Server` ports (saved setting and live bound port).
pub(crate) fn own_server_ports_from(saved_port: u16, running: bool, bound_port: u16) -> Vec<u16> {
    let mut ports = Vec::new();
    if saved_port > 0 {
        ports.push(saved_port);
    }
    if running && bound_port > 0 && !ports.contains(&bound_port) {
        ports.push(bound_port);
    }
    ports
}

/// Maps infrastructure Test outcome to UI non-color DTO (all strings pre-redacted).
pub(crate) fn test_result_from_outcome(out: CloudTestOutcome) -> CloudTestResultData {
    let status = match out.status {
        CloudTestCategory::Verified => CloudTestStatus::Verified,
        CloudTestCategory::InvalidKey => CloudTestStatus::InvalidKey,
        CloudTestCategory::Unverified => CloudTestStatus::Unverified,
    };
    CloudTestResultData {
        status,
        status_text: out.status_text,
        detail: out.detail,
    }
}

/// Formats a redacted fetch error with stable category prefix (never contains raw key).
pub(crate) fn error_string_from_fetch(err: &CloudFetchError) -> String {
    format!("{}: {}", err.category(), err)
}

pub(crate) const FALLBACK_CLOUD_CONTEXT_WINDOW: u64 = 131_072;

/// Whether a cloud model route accepts image input (cache metadata first, then model family rules).
pub(crate) fn cloud_supports_images_for_model(
    models: &[tessari_chat_types::CloudModelOption],
    preset_id: &str,
    model_id: &str,
) -> bool {
    let explicit = models
        .iter()
        .find(|m| m.id == model_id)
        .and_then(|m| m.supports_images);
    tessari_chat_types::cloud_model_supports_images(explicit, preset_id, model_id)
}

/// Context window for a cloud model: live `models_cache` value first, then the
/// preset's curated seed (`k3.2-flash` = 1 048 576), then conservative default so
/// the context meter never vanishes on cloud providers.
pub(crate) fn cloud_context_window_for_model(
    models: &[tessari_chat_types::CloudModelOption],
    preset_id: &str,
    model_id: &str,
) -> Option<u64> {
    if let Some(w) = models
        .iter()
        .find(|m| m.id == model_id)
        .and_then(|m| m.context_length)
        .map(u64::from)
        .filter(|w| *w > 0)
    {
        return Some(w);
    }
    if let Some(preset) = tessari_chat_types::cloud_preset(preset_id) {
        if let Some(w) = preset
            .curated_models
            .iter()
            .find(|m| m.id == model_id)
            .and_then(|m| m.context_length)
            .map(u64::from)
            .filter(|w| *w > 0)
        {
            return Some(w);
        }
    }
    Some(FALLBACK_CLOUD_CONTEXT_WINDOW)
}
