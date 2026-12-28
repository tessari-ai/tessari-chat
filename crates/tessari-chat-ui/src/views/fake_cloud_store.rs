//! Fake cloud provider bridge backing `FakeStore` (test builds only, no network).

use std::collections::{BTreeMap, VecDeque};
use std::sync::Mutex;

use tessari_chat_types::{cloud_preset, CloudModelOption, ProtocolFamily, CLOUD_SECRET_MASK};

use crate::cloud_state::{
    CloudFetchResultData, CloudProviderFormDraft, CloudProviderRowData, CloudTestResultData,
    CloudTestStatus,
};

#[derive(Default)]
pub(crate) struct FakeCloudStore {
    pub(crate) rows: Mutex<Vec<CloudProviderRowData>>,
    // bgv-allow(shared-map-lock): test-only fake secret map, guard dropped before await-capable return
    pub(crate) secrets: Mutex<BTreeMap<String, String>>,
    pub(crate) saved_forms: Mutex<Vec<CloudProviderFormDraft>>,
    pub(crate) deleted_ids: Mutex<Vec<String>>,
    pub(crate) test_calls: Mutex<Vec<CloudProviderFormDraft>>,
    pub(crate) fetch_ids: Mutex<Vec<String>>,
    pub(crate) connect_calls: Mutex<Vec<(String, String)>>,
    pub(crate) test_results: Mutex<VecDeque<Result<CloudTestResultData, String>>>,
    pub(crate) fetch_results: Mutex<VecDeque<Result<CloudFetchResultData, String>>>,
    pub(crate) connect_results: Mutex<VecDeque<Result<String, String>>>,
    pub(crate) next_save_error: Mutex<Option<String>>,
}

fn lock_ok<'a, T>(m: &'a Mutex<T>) -> std::sync::MutexGuard<'a, T> {
    m.lock()
        .unwrap_or_else(|e| panic!("fake lock poisoned: {e}"))
}

impl FakeCloudStore {
    pub(crate) fn seed_row(&self, mut row: CloudProviderRowData, raw_key: &str) {
        if !raw_key.is_empty() {
            row.has_api_key = true;
            row.api_key_mask = Some(CLOUD_SECRET_MASK.to_string());
            row.status_text = "Configured - not verified".to_string();
            lock_ok(&self.secrets).insert(row.id.clone(), raw_key.to_string());
        }
        if row.models.is_empty() {
            row.models = curated_models_for(&row.preset_id);
        }
        let mut rows = lock_ok(&self.rows);
        rows.retain(|r| r.id != row.id);
        rows.push(row);
    }

    pub(crate) fn raw_secret_of(&self, id: &str) -> Option<String> {
        lock_ok(&self.secrets).get(id).cloned()
    }

    pub(crate) async fn list(&self) -> Result<Vec<CloudProviderRowData>, String> {
        Ok(lock_ok(&self.rows).clone())
    }

    pub(crate) async fn save(
        &self,
        form: CloudProviderFormDraft,
    ) -> Result<Vec<CloudProviderRowData>, String> {
        lock_ok(&self.saved_forms).push(form.clone());
        if let Some(err) = lock_ok(&self.next_save_error).take() {
            return Err(err);
        }
        let key_in = form.api_key.trim().to_string();
        let (id, resolved_key) = {
            let mut secrets = lock_ok(&self.secrets);
            let key = match &form.editing_id {
                Some(id) if key_in.is_empty() || key_in == CLOUD_SECRET_MASK => {
                    secrets.get(id).cloned().unwrap_or_default()
                }
                None if key_in == CLOUD_SECRET_MASK => {
                    return Err("API key must not be mask placeholder on create".to_string());
                }
                _ => key_in,
            };
            let id = form
                .editing_id
                .clone()
                .unwrap_or_else(|| format!("fake-row-{}", secrets.len() + 1));
            secrets.insert(id.clone(), key.clone());
            (id, key)
        };
        let preset = cloud_preset(&form.preset_id);
        let family: ProtocolFamily =
            if tessari_chat_types::preset_supports_protocol_override(&form.preset_id)
                || form.preset_id == "custom"
            {
                form.protocol_family
            } else {
                preset
                    .map(|p| p.protocol_family)
                    .unwrap_or(form.protocol_family)
            };
        let listing = preset
            .map(|p| p.supports_model_listing)
            .unwrap_or(form.supports_model_listing);

        let mut rows = lock_ok(&self.rows);
        let prev_models = form
            .editing_id
            .as_ref()
            .and_then(|eid| rows.iter().find(|r| &r.id == eid))
            .map(|r| (r.models.clone(), r.models_fetched_at_ms))
            .unwrap_or((Vec::new(), None));
        let models = if prev_models.0.is_empty() {
            curated_models_for(&form.preset_id)
        } else {
            prev_models.0
        };
        let row = CloudProviderRowData {
            id: id.clone(),
            preset_id: form.preset_id.clone(),
            display_name: if form.display_name.trim().is_empty() {
                preset
                    .map(|p| p.display_name.to_string())
                    .unwrap_or_default()
            } else {
                form.display_name.clone()
            },
            base_url: form.base_url.clone(),
            enabled: form.enabled,
            protocol_family: family,
            supports_model_listing: listing,
            models,
            models_fetched_at_ms: prev_models.1,
            has_api_key: !resolved_key.is_empty(),
            api_key_mask: if resolved_key.is_empty() {
                None
            } else {
                Some(CLOUD_SECRET_MASK.to_string())
            },
            custom_headers: BTreeMap::new(),
            settings_extra: BTreeMap::new(),
            status_text: if resolved_key.is_empty() {
                "Not configured".to_string()
            } else {
                "Configured - not verified".to_string()
            },
            cleartext_warning: crate::launch_cloud_reducer::cleartext_warning_for(&form.base_url),
            region_hint: preset
                .map(|p| p.region_hint.to_string())
                .unwrap_or_default(),
        };
        if let Some(pos) = rows.iter().position(|r| r.id == id) {
            rows[pos] = row;
        } else {
            rows.push(row);
        }
        Ok(rows.clone())
    }

    pub(crate) async fn delete(&self, id: String) -> Result<Vec<CloudProviderRowData>, String> {
        lock_ok(&self.deleted_ids).push(id.clone());
        lock_ok(&self.rows).retain(|r| r.id != id);
        lock_ok(&self.secrets).remove(&id);
        Ok(lock_ok(&self.rows).clone())
    }

    pub(crate) async fn test_connection(
        &self,
        form: CloudProviderFormDraft,
    ) -> Result<CloudTestResultData, String> {
        lock_ok(&self.test_calls).push(form);
        if let Some(r) = lock_ok(&self.test_results).pop_front() {
            return r;
        }
        Ok(CloudTestResultData {
            status: CloudTestStatus::Verified,
            status_text: "Key verified".to_string(),
            detail: "Fake key verified on loopback".to_string(),
        })
    }

    pub(crate) async fn fetch_models(&self, id: String) -> Result<CloudFetchResultData, String> {
        lock_ok(&self.fetch_ids).push(id.clone());
        if let Some(r) = lock_ok(&self.fetch_results).pop_front() {
            return r;
        }
        let mut rows = lock_ok(&self.rows);
        let count = if let Some(r) = rows.iter_mut().find(|r| r.id == id) {
            if r.models.is_empty() {
                r.models.push(CloudModelOption {
                    id: "fetched-m1".to_string(),
                    label: "Fetched M1".to_string(),
                    context_length: Some(8192),
                    owned_by: None,
                    supports_images: None,
                });
            }
            r.models_fetched_at_ms = Some(1_700_000_000_000);
            r.models.len()
        } else {
            return Err(format!("cloud provider not found: {id}"));
        };
        Ok(CloudFetchResultData {
            rows: rows.clone(),
            model_count: count,
            pagination_truncated: false,
            status_text: format!("{count} models cached"),
        })
    }

    pub(crate) async fn connect(&self, id: String, model_id: String) -> Result<String, String> {
        lock_ok(&self.connect_calls).push((id.clone(), model_id.clone()));
        if let Some(r) = lock_ok(&self.connect_results).pop_front() {
            return r;
        }
        let rows = lock_ok(&self.rows);
        let name = rows
            .iter()
            .find(|r| r.id == id)
            .map(|r| r.display_name.clone())
            .unwrap_or_else(|| "Cloud provider".to_string());
        Ok(format!("{name} / {model_id}"))
    }
}

fn curated_models_for(preset_id: &str) -> Vec<CloudModelOption> {
    cloud_preset(preset_id)
        .map(|p| {
            p.curated_models
                .iter()
                .map(|m| CloudModelOption {
                    id: m.id.to_string(),
                    label: m.label.to_string(),
                    context_length: m.context_length,
                    owned_by: None,
                    supports_images: None,
                })
                .collect()
        })
        .unwrap_or_default()
}
