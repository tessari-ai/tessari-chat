//! Cloud providers domain service (validation, secret preservation, masked views).

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

use tessari_chat_types::{
    cloud_preset, CloudModelOption, CloudProviderDraft, ProtocolFamily, CLOUD_SECRET_MASK,
};

use super::convert::{
    dedupe_models, ensure_known_version, entity_from_input, now_millis, to_record, to_view,
    validate_draft,
};
use super::repository::CloudProvidersRepository;
use crate::{Error, Result};

/// Unmasked internal config record used by connection runtime.
/// `Debug` is manually redacted and `Serialize` is intentionally not derived
/// so accidental serialization to UI/logs cannot leak secrets.
#[derive(Clone, PartialEq, Eq)]
pub struct CloudProviderRecord {
    /// Row identifier (`uuid` v4 string).
    pub id: String,
    /// Preset identifier or `custom`.
    pub preset_id: String,
    /// Display name.
    pub display_name: String,
    /// Effective base URL.
    pub base_url: String,
    /// Raw API key (never printed or returned to UI).
    pub api_key: String,
    /// Enabled flag.
    pub enabled: bool,
    /// Wire protocol family.
    pub protocol_family: ProtocolFamily,
    /// Live model-listing default flag.
    pub supports_model_listing: bool,
    /// Cached model options.
    pub models_cache: Vec<CloudModelOption>,
    /// Timestamp of last successful live fetch.
    pub models_fetched_at_ms: Option<u64>,
    /// Raw custom header values (never logged).
    pub custom_headers: BTreeMap<String, String>,
    /// Non-secret extra settings map.
    pub settings_extra: BTreeMap<String, String>,
    /// Stored schema version.
    pub schema_version: u32,
    /// Creation timestamp (unix ms).
    pub created_at_ms: u64,
    /// Last update timestamp (unix ms).
    pub updated_at_ms: u64,
}

impl fmt::Debug for CloudProviderRecord {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CloudProviderRecord")
            .field("id", &self.id)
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
            .field("models_count", &self.models_cache.len())
            .field(
                "header_keys",
                &self.custom_headers.keys().collect::<Vec<_>>(),
            )
            .field(
                "settings_extra_keys",
                &self.settings_extra.keys().collect::<Vec<_>>(),
            )
            .field("schema_version", &self.schema_version)
            .field("created_at_ms", &self.created_at_ms)
            .field("updated_at_ms", &self.updated_at_ms)
            .finish()
    }
}

/// Public masked DTO for UI lists: never holds raw secret values.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct CloudProviderView {
    /// Row identifier.
    pub id: String,
    /// Preset identifier or `custom`.
    pub preset_id: String,
    /// Display name.
    pub display_name: String,
    /// Effective base URL.
    pub base_url: String,
    /// Enabled flag.
    pub enabled: bool,
    /// Wire protocol family.
    pub protocol_family: ProtocolFamily,
    /// Live model-listing flag.
    pub supports_model_listing: bool,
    /// Cached or curated models.
    pub models_cache: Vec<CloudModelOption>,
    /// Last fetch timestamp (unix ms).
    pub models_fetched_at_ms: Option<u64>,
    /// Masked custom headers (`****` values, real names).
    pub custom_headers: BTreeMap<String, String>,
    /// Extra non-secret settings.
    pub settings_extra: BTreeMap<String, String>,
    /// Whether a non-empty API key is stored.
    pub has_api_key: bool,
    /// Masked key indicator (`****` or `None`).
    pub api_key_mask: Option<String>,
    /// Schema version.
    pub schema_version: u32,
    /// Creation timestamp.
    pub created_at_ms: u64,
    /// Last update timestamp.
    pub updated_at_ms: u64,
}

/// Domain service for cloud provider configs (validation, masking, secrets).
#[derive(Clone)]
pub struct CloudProvidersService {
    repository: Arc<dyn CloudProvidersRepository>,
    write_gate: Arc<tokio::sync::Mutex<()>>,
}

impl CloudProvidersService {
    pub(crate) fn new(repository: Arc<dyn CloudProvidersRepository>) -> Self {
        Self {
            repository,
            write_gate: Arc::new(tokio::sync::Mutex::new(())),
        }
    }

    /// Creates a new cloud provider config (never performs network I/O).
    pub async fn create(&self, draft: CloudProviderDraft) -> Result<CloudProviderView> {
        let _guard = self.write_gate.lock().await;
        let v = validate_draft(&draft, None)?;
        let now = now_millis();
        let preset = cloud_preset(&v.preset_id);
        let (cache, fetched_at) = if draft.models_cache.is_empty() {
            let seeds = preset
                .map(|p| {
                    p.curated_models
                        .iter()
                        .map(|s| CloudModelOption {
                            id: s.id.to_string(),
                            label: s.label.to_string(),
                            context_length: s.context_length,
                            owned_by: None,
                            supports_images: None,
                        })
                        .collect()
                })
                .unwrap_or_default();
            (seeds, None)
        } else {
            (
                dedupe_models(&draft.models_cache),
                draft.models_fetched_at_ms,
            )
        };
        let entity = entity_from_input(
            uuid::Uuid::new_v4().to_string(),
            v,
            cache,
            fetched_at,
            now,
            now,
        );
        self.repository.save(&entity).await?;
        to_view(&entity)
    }

    /// Updates an existing row, preserving stored key on blank or `****` edit and keeping models cache.
    pub async fn update(&self, id: &str, draft: CloudProviderDraft) -> Result<CloudProviderView> {
        let _guard = self.write_gate.lock().await;
        let existing =
            self.repository.get(id).await?.ok_or_else(|| {
                Error::NotFound(format!("cloud_providers.id: no provider '{id}'"))
            })?;
        ensure_known_version(&existing)?;
        let v = validate_draft(&draft, Some(&existing))?;
        let updated_at = now_millis().max(existing.updated_at_ms);
        let entity = entity_from_input(
            existing.id.clone(),
            v,
            existing.models_cache.clone(),
            existing.models_fetched_at_ms,
            existing.created_at_ms,
            updated_at,
        );
        self.repository.save(&entity).await?;
        to_view(&entity)
    }

    /// Replaces model cache and fetch timestamp (only non-empty lists accepted).
    pub async fn replace_models_cache(
        &self,
        id: &str,
        models: Vec<CloudModelOption>,
    ) -> Result<CloudProviderView> {
        let deduped = dedupe_models(&models);
        if deduped.is_empty() {
            return Err(Error::Validation(
                "models_cache replacement requires a non-empty model list".to_string(),
            ));
        }
        let _guard = self.write_gate.lock().await;
        let mut existing =
            self.repository.get(id).await?.ok_or_else(|| {
                Error::NotFound(format!("cloud_providers.id: no provider '{id}'"))
            })?;
        ensure_known_version(&existing)?;
        existing.models_cache = deduped;
        existing.models_fetched_at_ms = Some(now_millis());
        existing.updated_at_ms = now_millis().max(existing.updated_at_ms);
        self.repository.save(&existing).await?;
        to_view(&existing)
    }

    /// Deletes a cloud provider row (idempotent when absent).
    pub async fn delete(&self, id: &str) -> Result<()> {
        self.repository.delete(id).await
    }

    /// Loads one masked view by `id`.
    pub async fn get(&self, id: &str) -> Result<Option<CloudProviderView>> {
        match self.repository.get(id).await? {
            Some(entity) => Ok(Some(to_view(&entity)?)),
            None => Ok(None),
        }
    }

    /// Lists masked views sorted by `display_name` then `id` ascending.
    pub async fn list(&self) -> Result<Vec<CloudProviderView>> {
        let entities = self.repository.list().await?;
        let mut views = Vec::with_capacity(entities.len());
        for entity in &entities {
            views.push(to_view(entity)?);
        }
        views.sort_by(|a, b| {
            a.display_name
                .cmp(&b.display_name)
                .then_with(|| a.id.cmp(&b.id))
        });
        Ok(views)
    }

    /// Loads unmasked internal record by `id` for connection runtime only.
    pub async fn get_record(&self, id: &str) -> Result<Option<CloudProviderRecord>> {
        match self.repository.get(id).await? {
            Some(entity) => Ok(Some(to_record(entity)?)),
            None => Ok(None),
        }
    }
}
