//! Store chat units (pure code-motion split from store.rs).

use super::*;

/// CompactHistory (W-X5): asks the model to summarize the older part of the
/// history, then records and persists a `Compaction` so following rounds see
/// the kept tail plus a summary note (overwriting any prior checkpoint for the
/// chat, including across restarts). Nothing is deleted from storage.
pub(crate) async fn compact_history_for_chat(
    chats: &tessari_chat_storage::chats::ChatService,
    engine: &Arc<dyn Engine>,
    engine_id: EngineId,
    chat_id: ChatId,
    model: String,
    keep_recent: usize,
    checkpoints: &crate::store::compaction_persist::CompactionCheckpoints,
) -> bool {
    let chat = match chats.get_chat(chat_id).await {
        Ok(chat) => chat,
        Err(_) => return false,
    };
    let messages = chat.messages();
    if messages.len() <= keep_recent {
        return false;
    }
    let keep_from = messages[messages.len() - keep_recent].created_at();
    let transcript = messages[..messages.len() - keep_recent]
        .iter()
        .map(|message| format!("{:?}: {}", message.role(), message.content()))
        .collect::<Vec<_>>()
        .join("\n");
    let transcript: String = transcript
        .chars()
        .rev()
        .take(100_000)
        .collect::<Vec<_>>()
        .iter()
        .rev()
        .collect();
    let mut history = Vec::new();
    for (role, text) in [
        (
            tessari_chat_core::chats::Role::System,
            "Summarize the conversation so far in a few sentences. Keep the facts, names, decisions and open tasks; write in the conversation's language.".to_string(),
        ),
        (tessari_chat_core::chats::Role::User, transcript),
    ] {
        if let Ok(message) = tessari_chat_core::chats::ChatMessage::new(
            tessari_chat_types::MessageId::new(),
            chat_id,
            role,
            text,
            std::time::SystemTime::now(),
        ) {
            history.push(message);
        }
    }
    let Ok(request) = ChatRequest::new(chat_id, engine_id, history, model) else {
        return false;
    };
    let request = request.with_effort(None);
    // The summary round must not leak tokens into the live reply stream.
    let quiet = |_event: std::result::Result<StreamEvent, String>| {};
    let summary_cancel = std::sync::atomic::AtomicBool::new(false);
    let outcome = stream_round(engine, request, &quiet, &summary_cancel).await;
    let mut compacted = false;
    if let Ok(outcome) = outcome {
        let summary = outcome.text.trim().to_string();
        if !summary.is_empty() {
            checkpoints.persist(chat_id, &summary, keep_from).await;
            compacted = true;
        }
    }
    compacted
}

async fn compact_chat_on_tokio(
    chats: tessari_chat_storage::chats::ChatService,
    hooks: (
        crate::hook_runtime::HookRuntimeHandle,
        Option<(tessari_chat_storage::plugins::PluginsService, PathBuf)>,
    ),
    active_ctx: (
        Arc<tokio::sync::RwLock<ActiveEngine>>,
        Arc<dyn Engine>,
        EngineId,
    ),
    checkpoints: crate::store::compaction_persist::CompactionCheckpoints,
    keep_recent: usize,
    chat_id: ChatId,
) -> Result<bool, String> {
    let (hook_handle, hook_plugins) = hooks;
    if let Some((ref svc, ref root)) = hook_plugins {
        let _ = hook_handle.refresh(svc, root).await;
    }
    match chats.get_chat(chat_id).await {
        Ok(c) => hook_handle.set_chat_hooks_allowed(chat_id, c.chat_mode().hooks_enabled()),
        Err(_) => hook_handle.set_chat_hooks_allowed(chat_id, false),
    }
    if !hook_handle.is_empty() {
        let cwd = chats
            .get_chat(chat_id)
            .await
            .ok()
            .and_then(|c| c.working_dir().map(PathBuf::from))
            .unwrap_or_else(|| PathBuf::from("/tmp"));
        let pc_out = hook_handle
            .fire(
                chat_id,
                crate::hook_runtime::HookEventInput::base(
                    tessari_chat_infrastructure::plugins::hooks::HookEvent::PreCompact,
                    cwd,
                    "manual",
                )
                .with_trigger("manual"),
            )
            .await;
        let _ = hook_handle
            .persist_emissions(&chats, chat_id, &pc_out.emissions)
            .await;
    }
    let (engine, engine_id) = {
        let active = active_ctx.0.read().await;
        match &active.engine {
            Some(engine) => (engine.clone(), active.id.clone()),
            None => (active_ctx.1.clone(), active_ctx.2.clone()),
        }
    };
    let model = chats
        .get_chat(chat_id)
        .await
        .map(|chat| chat.title().to_string())
        .unwrap_or_else(|_| "chat".to_string());
    Ok(compact_history_for_chat(
        &chats,
        &engine,
        engine_id,
        chat_id,
        model,
        keep_recent,
        &checkpoints,
    )
    .await)
}

impl StorageStore {
    /// `/compact` (composer command): runs its hook and model summary work on
    /// the shared tokio runtime so GPUI executor callers never touch tokio timers
    /// or subprocesses outside reactor context (`bridge` module contract).
    pub async fn compact_chat(&self, chat_id: ChatId) -> Result<bool, String> {
        let settings = self.load_app_settings().await;
        bridge(compact_chat_on_tokio(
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
            crate::store::compaction_persist::CompactionCheckpoints::new(
                self.compactions.clone(),
                self.services.settings.clone(),
            ),
            usize::from(settings.context.keep_recent_messages.max(1)),
            chat_id,
        ))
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
