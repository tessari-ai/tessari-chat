//! StorageStore DB-backed download history persistence and effective models root label.

use tessari_chat_ui::download_history::{
    DownloadHistoryEntry, DownloadHistoryRecord, DOWNLOAD_HISTORY_SCHEMA_VERSION,
    DOWNLOAD_HISTORY_SETTING_KEY, MAX_DOWNLOAD_HISTORY_ENTRIES,
};

use crate::store::StorageStore;

impl StorageStore {
    pub(crate) async fn load_download_history_impl(&self) -> Vec<DownloadHistoryEntry> {
        match self
            .services
            .settings
            .get::<DownloadHistoryRecord>(DOWNLOAD_HISTORY_SETTING_KEY)
            .await
        {
            Ok(Some(rec)) if rec.version == DOWNLOAD_HISTORY_SCHEMA_VERSION => rec
                .entries
                .into_iter()
                .take(MAX_DOWNLOAD_HISTORY_ENTRIES)
                .collect(),
            Ok(Some(_)) | Ok(None) => Vec::new(),
            Err(e) => {
                tracing::warn!(error = %e, "ignoring unreadable download history setting");
                Vec::new()
            }
        }
    }

    pub(crate) async fn save_download_history_impl(
        &self,
        entries: Vec<DownloadHistoryEntry>,
        revision: u64,
    ) -> Result<(), String> {
        // tokio Mutex guard intentionally spans KV write await to serialize revision order.
        let mut guard = self.download_history_write.lock().await;
        if revision <= *guard {
            return Ok(());
        }
        let rec = DownloadHistoryRecord {
            version: DOWNLOAD_HISTORY_SCHEMA_VERSION,
            revision,
            entries: entries
                .into_iter()
                .take(MAX_DOWNLOAD_HISTORY_ENTRIES)
                .collect(),
        };
        self.services
            .settings
            .set(DOWNLOAD_HISTORY_SETTING_KEY, &rec)
            .await
            .map_err(|e| e.to_string())?;
        *guard = revision;
        Ok(())
    }

    pub(crate) async fn models_root_display_impl(&self) -> String {
        let cached_setting = self
            .models_dir_setting
            .read()
            .map(|g| g.clone())
            .unwrap_or_default();
        self.effective_models_root(&cached_setting)
            .to_string_lossy()
            .into_owned()
    }
}
