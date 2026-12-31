//! Store chat units (pure code-motion split from store.rs).

use super::*;

/// CompactHistory: summarizes older messages into a persisted checkpoint.
/// Kept rows remain stored and visible; errors return `Err`, not `false`.
pub(crate) async fn compact_history_for_chat(
    chats: &tessari_chat_storage::chats::ChatService,
    engine: &Arc<dyn Engine>,
    engine_id: EngineId,
    chat_id: ChatId,
    model: String,
    keep_recent: usize,
    checkpoints: &crate::store::compaction_persist::CompactionCheckpoints,
) -> Result<tessari_chat_ui::CompactChatReport, String> {
    crate::store::compaction_persist::compact_history_run(
        chats,
        engine,
        engine_id,
        chat_id,
        model,
        keep_recent,
        checkpoints,
    )
    .await
}

impl StorageStore {
    /// `/compact` (composer command): runs its hook and model summary work on
    /// the shared tokio runtime so GPUI executor callers never touch tokio timers
    /// or subprocesses outside reactor context (`bridge` module contract).
    pub async fn compact_chat(&self, chat_id: ChatId) -> Result<bool, String> {
        Ok(self.compact_chat_report(chat_id).await?.applied)
    }

    pub(crate) async fn compact_chat_report(
        &self,
        chat_id: ChatId,
    ) -> Result<tessari_chat_ui::CompactChatReport, String> {
        let settings = self.load_app_settings().await;
        crate::store::record_event(
            &self.event_log,
            &self.log_file,
            "compact",
            &format!(
                "manual compact started keep_recent={}",
                settings.context.keep_recent_messages.max(1)
            ),
        );
        let res = bridge(
            crate::store::compaction_persist::compact_chat_report_on_tokio(
                self.services.chats.clone(),
                (
                    self.hook_handle.clone(),
                    self.plugins_service
                        .clone()
                        .map(|svc| (svc, self.plugins_root.clone())),
                ),
                (
                    self.active.clone(),
                    self.engine.clone(),
                    self.engine_id.clone(),
                ),
                self.engine_id.as_str().to_string(),
                crate::store::compaction_persist::CompactionCheckpoints::new(
                    self.compactions.clone(),
                    self.services.settings.clone(),
                ),
                usize::from(settings.context.keep_recent_messages.max(1)),
                chat_id,
            ),
        )
        .await;
        match &res {
            Ok(report) => crate::store::record_event(
                &self.event_log,
                &self.log_file,
                "compact",
                &format!(
                    "manual compact finished applied={} kept={} before_est={} after_est={}",
                    report.applied,
                    report.kept_messages,
                    report.before_tokens_est,
                    report.after_tokens_est
                ),
            ),
            Err(error) => crate::store::record_event(
                &self.event_log,
                &self.log_file,
                "error",
                &format!("manual compact failed: {error}"),
            ),
        }
        res
    }

    pub(crate) async fn chat_tasks_impl(
        &self,
        chat_id: ChatId,
    ) -> std::result::Result<Vec<tessari_chat_ui::TaskItem>, String> {
        let settings = self.services.settings.clone();
        bridge(
            async move { crate::store::skills_1::todo::load_chat_tasks(&settings, chat_id).await },
        )
        .await
    }

    pub(crate) async fn load_chats_impl(&self) -> std::result::Result<Vec<Chat>, String> {
        self.services
            .chats
            .list_chats()
            .await
            .map_err(|error| error.to_string())
    }

    pub(crate) async fn create_chat_impl(
        &self,
        project_id: Option<tessari_chat_types::ProjectId>,
    ) -> std::result::Result<Chat, String> {
        self.services
            .chats
            .create_chat(None, project_id)
            .await
            .map_err(|error| error.to_string())
    }

    pub(crate) async fn rename_chat_impl(
        &self,
        chat_id: ChatId,
        title: String,
    ) -> std::result::Result<Chat, String> {
        self.services
            .chats
            .rename_chat(chat_id, title)
            .await
            .map_err(|error| error.to_string())
    }

    pub(crate) async fn load_projects_impl(
        &self,
    ) -> std::result::Result<Vec<tessari_chat_core::chats::ChatProject>, String> {
        self.services
            .chats
            .list_projects()
            .await
            .map_err(|error| error.to_string())
    }

    pub(crate) async fn create_project_impl(
        &self,
        name: String,
    ) -> std::result::Result<tessari_chat_core::chats::ChatProject, String> {
        self.services
            .chats
            .create_project(Some(name))
            .await
            .map_err(|error| error.to_string())
    }

    pub(crate) async fn rename_project_impl(
        &self,
        project_id: tessari_chat_types::ProjectId,
        name: String,
    ) -> std::result::Result<tessari_chat_core::chats::ChatProject, String> {
        self.services
            .chats
            .rename_project(project_id, name)
            .await
            .map_err(|error| error.to_string())
    }

    pub(crate) async fn delete_project_impl(
        &self,
        project_id: tessari_chat_types::ProjectId,
    ) -> std::result::Result<(), String> {
        self.services
            .chats
            .delete_project(project_id)
            .await
            .map_err(|error| error.to_string())
    }

    pub(crate) async fn append_user_message_impl(
        &self,
        chat_id: ChatId,
        content: String,
        attachments: Vec<String>,
    ) -> std::result::Result<Chat, String> {
        self.services
            .chats
            .append_message(chat_id, Role::User, content, attachments)
            .await
            .map_err(|error| error.to_string())?;
        self.services
            .chats
            .get_chat(chat_id)
            .await
            .map_err(|error| error.to_string())
    }

    pub(crate) async fn set_project_default_dir_impl(
        &self,
        project_id: tessari_chat_types::ProjectId,
        dir: Option<String>,
    ) -> std::result::Result<tessari_chat_core::chats::ChatProject, String> {
        self.services
            .chats
            .set_project_default_dir(project_id, dir)
            .await
            .map_err(|error| error.to_string())
    }

    pub(crate) async fn set_project_default_chat_mode_impl(
        &self,
        project_id: tessari_chat_types::ProjectId,
        mode: tessari_chat_core::chats::ChatMode,
    ) -> std::result::Result<tessari_chat_core::chats::ChatProject, String> {
        self.services
            .chats
            .set_project_default_chat_mode(project_id, mode)
            .await
            .map_err(|error| error.to_string())
    }

    pub(crate) async fn set_chat_working_dir_impl(
        &self,
        chat_id: ChatId,
        working_dir: String,
    ) -> std::result::Result<Chat, String> {
        self.services
            .chats
            .set_chat_working_dir(chat_id, working_dir)
            .await
            .map_err(|error| error.to_string())
    }

    pub(crate) async fn delete_chat_impl(
        &self,
        chat_id: ChatId,
    ) -> std::result::Result<(), String> {
        self.services
            .chats
            .delete_chat(chat_id)
            .await
            .map_err(|error| error.to_string())
    }

    pub(crate) async fn compact_chat_impl(
        &self,
        chat_id: ChatId,
    ) -> std::result::Result<bool, String> {
        StorageStore::compact_chat(self, chat_id).await
    }
}
