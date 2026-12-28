//! Pure validation and entity/view/record conversion helpers for cloud providers.

use std::collections::{BTreeMap, BTreeSet};
use std::time::{SystemTime, UNIX_EPOCH};

use tessari_chat_types::{
    cloud_preset, is_loopback_base_url, CloudModelOption, CloudProviderDraft, ProtocolFamily,
    CLOUD_SECRET_MASK, CUSTOM_PRESET_ID,
};

use super::entity::{CloudProviderEntity, CLOUD_PROVIDER_SCHEMA_VERSION};
use super::service::{CloudProviderRecord, CloudProviderView};
use crate::{Error, Result};

pub(super) struct ValidatedInput {
    pub(super) preset_id: String,
    pub(super) display_name: String,
    pub(super) base_url: String,
    pub(super) api_key: String,
    pub(super) enabled: bool,
    pub(super) protocol_family: ProtocolFamily,
    pub(super) supports_model_listing: bool,
    pub(super) custom_headers: BTreeMap<String, String>,
    pub(super) settings_extra: BTreeMap<String, String>,
}

pub(super) fn now_millis() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
        .unwrap_or(0)
}

fn validate_base_url(raw: &str) -> Result<String> {
    let trimmed = raw.trim();
    let bytes = trimmed.as_bytes();
    let has_http = bytes.len() >= 7 && bytes[..7].eq_ignore_ascii_case(b"http://");
    let has_https = bytes.len() >= 8 && bytes[..8].eq_ignore_ascii_case(b"https://");
    if !has_http && !has_https {
        return Err(Error::Validation(
            "base_url must start with http:// or https://".to_string(),
        ));
    }
    if trimmed.contains('?') || trimmed.contains('#') {
        return Err(Error::Validation(
            "base_url must not contain a query string or fragment".to_string(),
        ));
    }
    let rest = if has_https {
        &trimmed[8..]
    } else {
        &trimmed[7..]
    };
    let auth_end = rest.find('/').unwrap_or(rest.len());
    let authority = &rest[..auth_end];
    if authority.is_empty()
        || authority.contains('@')
        || authority
            .chars()
            .any(|c| c.is_whitespace() || c.is_control())
    {
        return Err(Error::Validation(
            "base_url authority must be a valid host without embedded credentials".to_string(),
        ));
    }
    let port_part = if let Some(close) = authority.rfind(']') {
        authority
            .get(close + 1..)
            .and_then(|tail| tail.strip_prefix(':'))
    } else {
        authority.rsplit_once(':').map(|(_, p)| p)
    };
    if let Some(p) = port_part {
        if p.is_empty() || p.parse::<u16>().is_err() {
            return Err(Error::Validation("base_url port is invalid".to_string()));
        }
    }
    Ok(trimmed.trim_end_matches('/').to_string())
}

fn valid_header_name(name: &str) -> bool {
    !name.is_empty()
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
        && !matches!(
            name.to_ascii_lowercase().as_str(),
            "authorization" | "host" | "content-length"
        )
}

pub(super) fn validate_draft(
    draft: &CloudProviderDraft,
    existing: Option<&CloudProviderEntity>,
) -> Result<ValidatedInput> {
    let preset = cloud_preset(&draft.preset_id);
    if preset.is_none() && draft.preset_id != CUSTOM_PRESET_ID {
        return Err(Error::Validation("unknown cloud preset_id".to_string()));
    }
    let display_name = draft.display_name.trim().to_string();
    if display_name.is_empty() || display_name.chars().count() > 80 {
        return Err(Error::Validation(
            "display_name must be non-empty and at most 80 characters".to_string(),
        ));
    }
    let raw_base = if draft.base_url.trim().is_empty() {
        preset.map(|p| p.default_base_url).unwrap_or("")
    } else {
        draft.base_url.trim()
    };
    let base_url = validate_base_url(&tessari_chat_types::normalize_preset_base_url(
        &draft.preset_id,
        draft.protocol_family,
        raw_base,
    ))?;

    let api_key = match existing {
        Some(prev)
            if draft.api_key.trim().is_empty() || draft.api_key.trim() == CLOUD_SECRET_MASK =>
        {
            prev.api_key.clone()
        }
        Some(_) => draft.api_key.trim().to_string(),
        None => {
            let k = draft.api_key.trim();
            if k == CLOUD_SECRET_MASK {
                return Err(Error::Validation(
                    "api_key must not be the mask placeholder".to_string(),
                ));
            }
            k.to_string()
        }
    };
    if api_key.is_empty()
        && !(draft.preset_id == CUSTOM_PRESET_ID && is_loopback_base_url(&base_url))
    {
        return Err(Error::Validation(
            "API key is required for this provider".to_string(),
        ));
    }

    let mut custom_headers = existing
        .map(|e| e.custom_headers.clone())
        .unwrap_or_default();
    let draft_keys: BTreeSet<&String> = draft.custom_headers.keys().collect();
    custom_headers.retain(|k, _| draft_keys.contains(k));
    for (k, v) in &draft.custom_headers {
        if !valid_header_name(k) {
            return Err(Error::Validation(
                "invalid or reserved custom header name".to_string(),
            ));
        }
        let val = v.trim();
        if val.is_empty() || val == CLOUD_SECRET_MASK {
            if existing.and_then(|e| e.custom_headers.get(k)).is_none() {
                return Err(Error::Validation(
                    "new custom header value must not be blank or mask placeholder".to_string(),
                ));
            }
        } else {
            custom_headers.insert(k.clone(), val.to_string());
        }
    }

    for k in draft.settings_extra.keys() {
        if k.trim().is_empty()
            || matches!(
                k.trim().to_ascii_lowercase().as_str(),
                "api-key" | "api_key" | "base-url" | "base_url"
            )
        {
            return Err(Error::Validation(
                "settings_extra keys must be non-canonical setting names".to_string(),
            ));
        }
    }
    let settings_extra: BTreeMap<String, String> = draft
        .settings_extra
        .iter()
        .map(|(k, v)| (k.trim().to_string(), v.clone()))
        .collect();

    let (family, listing) = match preset {
        Some(p) if !tessari_chat_types::preset_supports_protocol_override(p.id) => {
            (p.protocol_family, p.supports_model_listing)
        }
        _ => (draft.protocol_family, draft.supports_model_listing),
    };
    Ok(ValidatedInput {
        preset_id: draft.preset_id.clone(),
        display_name,
        base_url,
        api_key,
        enabled: draft.enabled,
        protocol_family: family,
        supports_model_listing: listing,
        custom_headers,
        settings_extra,
    })
}

pub(super) fn dedupe_models(models: &[CloudModelOption]) -> Vec<CloudModelOption> {
    let mut seen = BTreeSet::new();
    let mut out = Vec::with_capacity(models.len());
    for m in models {
        if !m.id.trim().is_empty() && seen.insert(m.id.clone()) {
            out.push(m.clone());
        }
    }
    out
}

pub(super) fn entity_from_input(
    id: String,
    v: ValidatedInput,
    models_cache: Vec<CloudModelOption>,
    models_fetched_at_ms: Option<u64>,
    created_at_ms: u64,
    updated_at_ms: u64,
) -> CloudProviderEntity {
    CloudProviderEntity {
        id,
        preset_id: v.preset_id,
        display_name: v.display_name,
        base_url: v.base_url,
        api_key: v.api_key,
        enabled: v.enabled,
        protocol_family: v.protocol_family,
        supports_model_listing: v.supports_model_listing,
        models_cache,
        models_fetched_at_ms,
        custom_headers: v.custom_headers,
        settings_extra: v.settings_extra,
        schema_version: CLOUD_PROVIDER_SCHEMA_VERSION,
        created_at_ms,
        updated_at_ms,
    }
}

pub(super) fn ensure_known_version(entity: &CloudProviderEntity) -> Result<()> {
    if entity.schema_version > CLOUD_PROVIDER_SCHEMA_VERSION {
        return Err(Error::Validation(format!(
            "unsupported cloud_providers schema_version {}",
            entity.schema_version
        )));
    }
    Ok(())
}

pub(super) fn to_view(entity: &CloudProviderEntity) -> Result<CloudProviderView> {
    ensure_known_version(entity)?;
    let has_api_key = !entity.api_key.is_empty();
    let custom_headers = entity
        .custom_headers
        .keys()
        .map(|k| (k.clone(), CLOUD_SECRET_MASK.to_string()))
        .collect();
    Ok(CloudProviderView {
        id: entity.id.clone(),
        preset_id: entity.preset_id.clone(),
        display_name: entity.display_name.clone(),
        base_url: entity.base_url.clone(),
        enabled: entity.enabled,
        protocol_family: entity.protocol_family,
        supports_model_listing: entity.supports_model_listing,
        models_cache: entity.models_cache.clone(),
        models_fetched_at_ms: entity.models_fetched_at_ms,
        custom_headers,
        settings_extra: entity.settings_extra.clone(),
        has_api_key,
        api_key_mask: if has_api_key {
            Some(CLOUD_SECRET_MASK.to_string())
        } else {
            None
        },
        schema_version: entity.schema_version,
        created_at_ms: entity.created_at_ms,
        updated_at_ms: entity.updated_at_ms,
    })
}

pub(super) fn to_record(entity: CloudProviderEntity) -> Result<CloudProviderRecord> {
    ensure_known_version(&entity)?;
    Ok(CloudProviderRecord {
        id: entity.id,
        preset_id: entity.preset_id,
        display_name: entity.display_name,
        base_url: entity.base_url,
        api_key: entity.api_key,
        enabled: entity.enabled,
        protocol_family: entity.protocol_family,
        supports_model_listing: entity.supports_model_listing,
        models_cache: entity.models_cache,
        models_fetched_at_ms: entity.models_fetched_at_ms,
        custom_headers: entity.custom_headers,
        settings_extra: entity.settings_extra,
        schema_version: entity.schema_version,
        created_at_ms: entity.created_at_ms,
        updated_at_ms: entity.updated_at_ms,
    })
}
