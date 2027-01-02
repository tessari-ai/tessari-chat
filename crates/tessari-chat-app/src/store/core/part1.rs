//! Store core units (pure code-motion split from store.rs).

use super::*;

/// Pure transient-transport predicate: retries only connection/timeout transport
/// failures and never HTTP 4xx validation/auth refusals.
pub(crate) fn is_transient_transport_error(message: &str) -> bool {
    let lower = message.to_ascii_lowercase();
    if lower.contains("http 4")
        || lower.contains("400")
        || lower.contains("401")
        || lower.contains("403")
        || lower.contains("404")
        || lower.contains("422")
        || lower.contains("validation")
    {
        return false;
    }
    lower.contains("error sending request")
        || lower.contains("timed out")
        || lower.contains("timeout")
        || lower.contains("connection reset")
        || lower.contains("connection closed")
        || lower.contains("incomplete message")
}

/// Ollama presence: (CLI installed, server answering, served models).
pub(crate) async fn ollama_status_inner() -> (bool, bool, Vec<String>) {
    let installed = tessari_chat_infrastructure::engines::paths::resolve_ollama().is_some();
    let models = tessari_chat_infrastructure::engines::paths::ollama_models().await;
    (installed, models.is_some(), models.unwrap_or_default())
}

impl StorageStore {
    /// Composes the store from opened storage and the configured engine.
    pub fn new(
        services: StorageServices,
        engines_root: PathBuf,
        skill_dirs: Vec<(&'static str, PathBuf)>,
        engine: Arc<dyn Engine>,
        engine_id: EngineId,
        label: String,
        discovery: tessari_chat_infrastructure::models_discovery::ModelDiscovery,
    ) -> Self {
        // The log sits next to the engines root: `<data root>/logs/events.log`.
        let log_file = engines_root
            .parent()
            .map(|root| root.join("logs").join("events.log"))
            .unwrap_or_else(|| PathBuf::from("events.log"));
        let slot_engine = engine.clone();
        let slot_id = engine_id.clone();
        let active = Arc::new(tokio::sync::RwLock::new(ActiveEngine {
            engine: Some(slot_engine),
            id: slot_id,
            label: label.clone(),
        }));
        let server_manager = Arc::new(tessari_chat_infrastructure::server::ServerManager::new(
            crate::server_bridge::provider_from_active(Arc::clone(&active)),
        ));
        let mcp_manager = Arc::new(crate::mcp_manager::McpManager::new(
            services.mcp_servers.clone(),
        ));
        let plugins_root = engines_root
            .parent()
            .map(|p| p.join("plugins"))
            .unwrap_or_else(|| PathBuf::from("plugins"));
        let lsp_managed_root =
            tessari_chat_constants::lsp_dir::lsp_root_from_engines_root(&engines_root);
        Self {
            ui_panel_bridge: tessari_chat_ui::uipanelbridge::UiPanelBridgeHandle::shared(),
            mcp_manager,
            mcp_oauth_opener: Arc::new(open_mcp_oauth_browser),
            ssh_hosts: None,
            plugins_service: None,
            plugins_root,
            hook_handle: crate::hook_runtime::HookRuntimeHandle::default(),
            ssh_config_path: None,
            ssh_transport: std::sync::Arc::new(
                tessari_chat_infrastructure::ssh_transport::SystemSshTransport::default(),
            ),
            services,
            engines_root,
            lsp_pool: std::sync::Arc::new(tessari_chat_infrastructure::lsp::LspPool::new(
                tessari_chat_infrastructure::lsp::LspPoolConfig {
                    managed_root: Some(lsp_managed_root),
                    ..Default::default()
                },
            )),
            lsp_active_roots: crate::lsp::ActiveLspHandle::new(),
            preview_server: std::sync::OnceLock::new(),
            skill_dirs,
            engine,
            engine_id,
            active,
            server_manager,
            discovery,
            models_dir_setting: std::sync::Arc::new(std::sync::RwLock::new(String::new())),
            pack_pending_write: tokio::sync::Mutex::new(0),
            download_history_write: tokio::sync::Mutex::new(0),
            reply_cancel: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            steer_queue: crate::command_queue::SharedSteerQueue::new(),
            tool_approval: Arc::new(tokio::sync::Mutex::new(None)),
            user_question: Arc::new(tokio::sync::Mutex::new(None)),
            always_allow: Arc::new(std::sync::Mutex::new(
                crate::tool_gate::ApprovalMemory::default(),
            )),
            compactions: Arc::new(std::sync::Mutex::new(std::collections::HashMap::new())),
            loaded_compactions: std::sync::Arc::new(std::sync::Mutex::new(
                std::collections::HashSet::new(),
            )),
            event_log: Arc::new(std::sync::Mutex::new(std::collections::VecDeque::new())),
            log_file,
        }
    }

    pub(crate) fn engines_root_path(&self) -> &std::path::Path {
        &self.engines_root
    }

    /// Rebuilds the active declarative/command hook snapshot from enabled plugin rows.
    pub async fn refresh_hook_runtime(&self) -> usize {
        match &self.plugins_service {
            Some(svc) => self.hook_handle.refresh(svc, &self.plugins_root).await,
            None => 0,
        }
    }

    /// Bounded snapshot of recent hook audit records (newest last).
    pub fn hook_audit_snapshot(
        &self,
    ) -> Vec<tessari_chat_infrastructure::plugins::hooks::HookAuditItem> {
        self.hook_handle.audit_snapshot()
    }

    /// Answers a pending tool approval and atomically records chat-scoped "Always".
    pub async fn resolve_tool_approval(&self, allowed: bool, remember_for_chat: bool) {
        let pending = self.tool_approval.lock().await.take();
        if let Some(p) = pending {
            if let Ok(mut m) = self.always_allow.lock() {
                m.record_decision(&p.chat_key, &p.name, allowed, remember_for_chat);
            }
            let _ = p.sender.send(allowed);
        }
    }

    /// Answers (or completes with skipped batch) the pending `ask_user_question` call.
    pub async fn resolve_user_question(&self, answers: Vec<tessari_chat_ui::UserQuestionAnswer>) {
        let pending = self.user_question.lock().await.take();
        if let Some((_, sender)) = pending {
            let _ = sender.send(answers);
        }
    }

    /// Records one app event in the ring buffer and (best effort) the log
    /// file. `kind` is a short stable tag (`error`, `tool`, `load`, `stream`).
    pub fn log_event(&self, kind: &str, message: &str) {
        record_event(&self.event_log, &self.log_file, kind, message);
    }

    /// The recent app events, oldest first (the Monitor log view).
    pub fn recent_events(&self) -> Vec<String> {
        self.event_log
            .lock()
            .map(|log| log.iter().cloned().collect())
            .unwrap_or_default()
    }

    pub async fn shutdown(&self) -> std::result::Result<(), String> {
        self.cancel_reply_impl();
        let _ = self.server_manager.stop().await;
        let mcp_manager = self.mcp_manager.clone();
        let _ = bridge(async move {
            mcp_manager
                .shutdown()
                .await
                .map_err(|error| error.to_string())
        })
        .await;
        crate::subagents::shared_subagents().cancel_all();
        tessari_chat_infrastructure::tools::shutdown_all_terminals_and_jobs();
        <Self as ChatStore>::unload_model(self).await
    }

    pub(crate) async fn resolve_tool_approval_impl(&self, allowed: bool, remember_for_chat: bool) {
        StorageStore::resolve_tool_approval(self, allowed, remember_for_chat).await;
    }

    pub(crate) async fn resolve_user_question_impl(
        &self,
        answers: Vec<tessari_chat_ui::UserQuestionAnswer>,
    ) {
        StorageStore::resolve_user_question(self, answers).await;
    }

    pub(crate) async fn load_app_settings_impl(&self) -> tessari_chat_ui::AppSettings {
        let raw_result: tessari_chat_storage::Result<Option<tessari_chat_ui::AppSettings>> =
            self.services.settings.get("app_settings").await;
        if let Some(warn) = crate::startup_db::app_settings_fallback_warning(&raw_result) {
            tracing::warn!(warning = %warn, "load_app_settings falling back to defaults");
        }
        let loaded: tessari_chat_ui::AppSettings = raw_result.ok().flatten().unwrap_or_default();
        if let Ok(mut guard) = self.models_dir_setting.write() {
            *guard = loaded.models_dir.clone();
        }
        loaded
    }

    pub(crate) async fn save_app_settings_impl(
        &self,
        settings: &tessari_chat_ui::AppSettings,
    ) -> std::result::Result<(), String> {
        self.services
            .settings
            .set("app_settings", settings)
            .await
            .map_err(|error| error.to_string())?;
        if let Ok(mut guard) = self.models_dir_setting.write() {
            *guard = settings.models_dir.clone();
        }
        Ok(())
    }

    pub(crate) async fn event_log_impl(&self) -> std::result::Result<Vec<String>, String> {
        Ok(StorageStore::recent_events(self))
    }
}
