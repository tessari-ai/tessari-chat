//! StorageStore pending pack persistence and pack download bridge (W001/W002).

use tessari_chat_ui::model_packs::pending::{
    known_pack_ids, PendingPacksRecord, PENDING_PACKS_SCHEMA_VERSION, PENDING_PACKS_SETTING_KEY,
};

use crate::store::StorageStore;

impl StorageStore {
    pub(crate) async fn load_pending_pack_ids_impl(&self) -> Vec<String> {
        match self
            .services
            .settings
            .get::<PendingPacksRecord>(PENDING_PACKS_SETTING_KEY)
            .await
        {
            Ok(Some(rec)) if rec.version == PENDING_PACKS_SCHEMA_VERSION => {
                known_pack_ids(rec.pack_ids)
            }
            Ok(Some(_)) | Ok(None) => Vec::new(),
            Err(e) => {
                tracing::warn!(error = %e, "ignoring unreadable pending pack downloads setting");
                Vec::new()
            }
        }
    }

    pub(crate) async fn save_pending_pack_ids_impl(
        &self,
        pack_ids: Vec<String>,
        revision: u64,
    ) -> Result<(), String> {
        // tokio Mutex guard intentionally spans the KV write await so concurrent save
        // tasks cannot land an older revision after a newer one has committed.
        let mut guard = self.pack_pending_write.lock().await;
        if revision <= *guard {
            return Ok(());
        }
        let rec = PendingPacksRecord {
            version: PENDING_PACKS_SCHEMA_VERSION,
            revision,
            pack_ids: known_pack_ids(pack_ids),
        };
        self.services
            .settings
            .set(PENDING_PACKS_SETTING_KEY, &rec)
            .await
            .map_err(|e| e.to_string())?;
        *guard = revision;
        Ok(())
    }
}
