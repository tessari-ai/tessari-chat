//! Startup provider/model restore and `last_cloud_selection` persistence helpers.

use tessari_chat_storage::settings::SettingsService;
use tessari_chat_types::CloudSelection;

use crate::store::StorageStore;

#[cfg(test)]
mod tests;

pub(crate) const LAST_CLOUD_SELECTION_KEY: &str = "last_cloud_selection";

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum StartupRestoreAction {
    ReconnectCloud {
        provider_id: String,
        model_id: String,
    },
    KeepParamsOnly,
}

pub(crate) fn startup_restore_plan(selection: Option<&CloudSelection>) -> StartupRestoreAction {
    match selection {
        Some(sel) if !sel.provider_id.trim().is_empty() && !sel.model_id.trim().is_empty() => {
            StartupRestoreAction::ReconnectCloud {
                provider_id: sel.provider_id.trim().to_string(),
                model_id: sel.model_id.trim().to_string(),
            }
        }
        _ => StartupRestoreAction::KeepParamsOnly,
    }
}

pub(crate) async fn persist_last_cloud_selection(
    settings: &SettingsService,
    selection: &CloudSelection,
) -> Result<(), String> {
    settings
        .set(LAST_CLOUD_SELECTION_KEY, selection)
        .await
        .map_err(|error| error.to_string())
}

pub(crate) async fn clear_last_cloud_selection(settings: &SettingsService) -> Result<(), String> {
    settings
        .set(LAST_CLOUD_SELECTION_KEY, &Option::<CloudSelection>::None)
        .await
        .map_err(|error| error.to_string())
}

pub(crate) async fn read_last_cloud_selection(
    settings: &SettingsService,
) -> Option<CloudSelection> {
    match settings
        .get::<Option<CloudSelection>>(LAST_CLOUD_SELECTION_KEY)
        .await
    {
        Ok(Some(inner)) => inner,
        Ok(None) => None,
        Err(error) => {
            tracing::warn!(%error, "last_cloud_selection read/decode failed");
            None
        }
    }
}

pub(crate) async fn complete_local_load_result(
    settings: &SettingsService,
    result: std::result::Result<String, String>,
) -> std::result::Result<String, String> {
    if result.is_ok() {
        if let Err(err) = clear_last_cloud_selection(settings).await {
            tracing::warn!(%err, "could not clear last_cloud_selection after local model load");
        }
    }
    result
}

impl StorageStore {
    pub(crate) async fn restore_startup_engine_impl(
        &self,
    ) -> std::result::Result<Option<(String, Option<u64>)>, String> {
        let selection = read_last_cloud_selection(&self.services.settings).await;
        match startup_restore_plan(selection.as_ref()) {
            StartupRestoreAction::KeepParamsOnly => Ok(None),
            StartupRestoreAction::ReconnectCloud {
                provider_id,
                model_id,
            } => match self.cloud_connect_impl(provider_id, model_id).await {
                Ok(label) => {
                    let window = self.context_window_impl().await;
                    Ok(Some((label, window)))
                }
                Err(error) => {
                    tracing::warn!(%error, "startup cloud restore failed; keeping saved selection");
                    Err(error)
                }
            },
        }
    }
}
