//! Plugins domain service: business rules and persistence over repository.

use std::sync::Arc;

use super::model::{apply_meta, entity_from_new, now_ms, NewPlugin, PluginRecord};
use super::{PluginEntity, PluginsRepository};
use crate::{Error, Result};

/// Plugins domain service (public entry of the domain module).
#[derive(Clone)]
pub struct PluginsService {
    repository: Arc<dyn PluginsRepository>,
}

impl PluginsService {
    /// Crate-internal constructor (assembled by `Storage`).
    pub(crate) fn new(repository: Arc<dyn PluginsRepository>) -> Self {
        Self { repository }
    }

    async fn must_entity(&self, id: &str) -> Result<PluginEntity> {
        self.repository
            .get(id)
            .await?
            .ok_or_else(|| Error::NotFound(id.to_string()))
    }

    async fn mutate<F>(&self, id: &str, f: F) -> Result<PluginRecord>
    where
        F: FnOnce(&mut PluginEntity),
    {
        let mut e = self.must_entity(id).await?;
        f(&mut e);
        e.updated_at_ms = now_ms();
        self.repository.save(&e).await?;
        Ok(PluginRecord::from(e))
    }

    fn validate_input(&self, new: &NewPlugin) -> Result<()> {
        if new.name.trim().is_empty() {
            return Err(Error::Validation(
                "plugin name must not be empty".to_string(),
            ));
        }
        if new.plugin_dir.trim().is_empty() {
            return Err(Error::Validation(
                "plugin plugin_dir must not be empty".to_string(),
            ));
        }
        Ok(())
    }

    /// Explicit install/register: upserts metadata and unarchives; a user's
    /// existing `enabled` choice is preserved on existing rows.
    pub async fn upsert(&self, new: NewPlugin) -> Result<PluginRecord> {
        self.upsert_inner(new, true).await
    }

    /// Folder scan discovery: updates metadata without overriding user's
    /// `enabled` or resurrecting an `archived` (removed) row.
    pub async fn scan_upsert(&self, new: NewPlugin) -> Result<PluginRecord> {
        self.upsert_inner(new, false).await
    }

    async fn upsert_inner(&self, new: NewPlugin, unarchive: bool) -> Result<PluginRecord> {
        self.validate_input(&new)?;
        match self.repository.get(&new.plugin_dir).await? {
            Some(mut existing) => {
                apply_meta(&mut existing, &new);
                if unarchive {
                    existing.archived = false;
                }
                self.repository.save(&existing).await?;
                Ok(PluginRecord::from(existing))
            }
            None => {
                let entity = entity_from_new(&new);
                self.repository.save(&entity).await?;
                Ok(PluginRecord::from(entity))
            }
        }
    }

    /// Lists non-archived plugins sorted by name (case-insensitive).
    pub async fn list(&self) -> Result<Vec<PluginRecord>> {
        self.sorted_records(false).await
    }

    /// Lists all plugins including archived ones.
    pub async fn list_all(&self) -> Result<Vec<PluginRecord>> {
        self.sorted_records(true).await
    }

    async fn sorted_records(&self, include_archived: bool) -> Result<Vec<PluginRecord>> {
        let mut rows: Vec<PluginEntity> = self
            .repository
            .list()
            .await?
            .into_iter()
            .filter(|e| include_archived || !e.archived)
            .collect();
        rows.sort_by(|a, b| {
            a.name
                .to_lowercase()
                .cmp(&b.name.to_lowercase())
                .then_with(|| a.plugin_dir.cmp(&b.plugin_dir))
        });
        Ok(rows.into_iter().map(PluginRecord::from).collect())
    }

    /// Loads one plugin by id.
    pub async fn get(&self, id: &str) -> Result<Option<PluginRecord>> {
        Ok(self.repository.get(id).await?.map(PluginRecord::from))
    }

    /// Persists the master enable flag.
    pub async fn set_enabled(&self, id: &str, enabled: bool) -> Result<PluginRecord> {
        self.mutate(id, |e| e.enabled = enabled).await
    }

    /// Persists external command-hook trust.
    pub async fn set_trust(&self, id: &str, trust: bool) -> Result<PluginRecord> {
        self.mutate(id, |e| e.trust_command_hooks = trust).await
    }

    /// Persists capability-review flag.
    pub async fn set_review(&self, id: &str, pending: bool) -> Result<PluginRecord> {
        self.mutate(id, |e| e.pending_capability_review = pending)
            .await
    }

    /// Stores accepted capability fingerprint and clears review flag.
    pub async fn set_fingerprint(&self, id: &str, fingerprint: String) -> Result<PluginRecord> {
        self.mutate(id, |e| {
            e.capability_fingerprint = fingerprint;
            e.pending_capability_review = false;
        })
        .await
    }

    /// Removes a plugin from active lists (`archived = true`, `enabled = false`)
    /// without touching files on disk.
    pub async fn archive(&self, id: &str) -> Result<PluginRecord> {
        self.mutate(id, |e| {
            e.archived = true;
            e.enabled = false;
        })
        .await
    }

    /// Toggles one declarative hook rule disabled flag (idempotent, sorted).
    pub async fn set_hook_disabled(
        &self,
        id: &str,
        hook_id: &str,
        disabled: bool,
    ) -> Result<PluginRecord> {
        let key = hook_id.to_string();
        self.mutate(id, move |e| {
            toggle_sorted(&mut e.disabled_hook_ids, &key, disabled);
        })
        .await
    }

    /// Toggles one external command-hook entry disabled flag.
    pub async fn set_command_hook_disabled(
        &self,
        id: &str,
        key: &str,
        disabled: bool,
    ) -> Result<PluginRecord> {
        let key = key.to_string();
        self.mutate(id, move |e| {
            toggle_sorted(&mut e.disabled_command_hook_keys, &key, disabled);
        })
        .await
    }

    /// Sets enable/disable flags for all declarative and command hooks of one plugin in one row update.
    pub async fn set_all_hooks_disabled(
        &self,
        id: &str,
        mut rule_keys: Vec<String>,
        mut command_keys: Vec<String>,
        disabled: bool,
    ) -> Result<PluginRecord> {
        self.mutate(id, move |e| {
            if disabled {
                rule_keys.sort();
                rule_keys.dedup();
                command_keys.sort();
                command_keys.dedup();
                e.disabled_hook_ids = rule_keys;
                e.disabled_command_hook_keys = command_keys;
            } else {
                e.disabled_hook_ids.clear();
                e.disabled_command_hook_keys.clear();
            }
        })
        .await
    }

    /// Toggles one plugin MCP server disabled flag.
    pub async fn set_mcp_disabled(
        &self,
        id: &str,
        server_key: &str,
        disabled: bool,
    ) -> Result<PluginRecord> {
        let key = server_key.to_string();
        self.mutate(id, move |e| {
            toggle_sorted(&mut e.disabled_mcp_keys, &key, disabled);
        })
        .await
    }

    /// Updates capability fingerprint from install/update path.
    pub async fn set_pending_fingerprint(
        &self,
        id: &str,
        fingerprint: &str,
        review: bool,
    ) -> Result<PluginRecord> {
        let fp = fingerprint.to_string();
        self.mutate(id, move |e| {
            e.capability_fingerprint = fp;
            e.pending_capability_review = review;
        })
        .await
    }

    /// Records a non-fatal plugin load/sync error text.
    pub async fn set_last_error(&self, id: &str, message: Option<String>) -> Result<PluginRecord> {
        self.mutate(id, move |e| e.last_error = message).await
    }
}

fn toggle_sorted(list: &mut Vec<String>, key: &str, present: bool) {
    let key = key.trim();
    if key.is_empty() {
        return;
    }
    match list.binary_search_by(|item| item.as_str().cmp(key)) {
        Ok(pos) => {
            if !present {
                list.remove(pos);
            }
        }
        Err(pos) => {
            if present {
                list.insert(pos, key.to_string());
            }
        }
    }
}
