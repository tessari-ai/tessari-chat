//! Store module root (W11 folder split of former `store.rs`).
pub(crate) use crate::runtime::{bridge, tokio_runtime};
pub(crate) use futures::StreamExt;
pub(crate) use std::path::PathBuf;
pub(crate) use std::sync::Arc;
pub(crate) use tessari_chat_core::chats::{Chat, Role};
pub(crate) use tessari_chat_core::engines::{ChatRequest, Engine, EngineEvent};
pub(crate) use tessari_chat_types::{ChatId, EngineId};
pub(crate) use tessari_chat_ui::views::{
    ChatStore, DownloadEvent, LoadPreset, ModelListItem, StreamEvent,
};
#[cfg(test)]
#[path = "plugins/bulk_tests.rs"]
mod bulk_tests;
#[path = "chat/part1.rs"]
pub(crate) mod chat_1;
#[path = "chat_store_impl.rs"]
mod chat_store_impl;
#[path = "cloud/part1.rs"]
pub(crate) mod cloud_1;
pub(crate) mod compaction_persist;
#[path = "core/part1.rs"]
pub(crate) mod core_1;
#[cfg(test)]
#[path = "launch/engine_override_tests.rs"]
mod engine_override_tests;
#[path = "launch/part1.rs"]
pub(crate) mod launch_1;
#[path = "launch/part2.rs"]
pub(crate) mod launch_2;
#[path = "launch/part3.rs"]
pub(crate) mod launch_3;
#[path = "launch/part4.rs"]
pub(crate) mod launch_4;
#[path = "launch/mlx_runtime.rs"]
pub(crate) mod launch_mlx;
#[path = "launch/strata_engine_install.rs"]
pub(crate) mod launch_strata_engine;
#[cfg(test)]
#[path = "load_routing_tests_module.rs"]
mod load_routing_tests;
#[path = "mcp/part1.rs"]
pub(crate) mod mcp_1;
pub(crate) mod media_models;
#[path = "plugins/part1.rs"]
pub(crate) mod plugins_1;
mod preview_bridge;
#[path = "remote/part1.rs"]
pub(crate) mod remote_1;
#[path = "server/part1.rs"]
pub(crate) mod server_1;
#[path = "launch/sidecars/mod.rs"]
pub(crate) mod sidecars;
#[path = "skills/part1.rs"]
pub(crate) mod skills_1;
pub(crate) mod startup_restore;
pub(crate) mod steer;
#[cfg(test)]
#[path = "launch/strata_engine_install_tests.rs"]
mod strata_engine_install_tests;
#[path = "stream/part1.rs"]
pub(crate) mod stream_1;
#[path = "stream/part2.rs"]
pub(crate) mod stream_2;
pub(crate) mod terminal_lock;
#[cfg(test)]
#[path = "tests_module.rs"]
mod tests;
#[cfg(test)]
#[path = "todo_tests_module.rs"]
mod todo_tests;
#[path = "types/defs.rs"]
mod types_defs;
pub(crate) use self::chat_1::compact_history_for_chat;
pub(crate) use self::core_1::{is_transient_transport_error, ollama_status_inner};
pub use self::launch_2::llama_server_binary;
pub(crate) use self::launch_2::{
    connect_ollama_inner, newest_registry_binary, parse_supported_efforts, record_from_settings,
    route_load, settings_from_record, start_ollama_inner, to_engine_item, turbo_kv_failure_hint,
};
pub(crate) use self::mcp_1::open_mcp_oauth_browser;
pub(crate) use self::skills_1::{
    build_turn_skill_entries, enabled_skill_entries_only, parse_todo_tasks,
    skills_context_note_for_entries,
};
pub(crate) use self::stream_2::{
    append_chat_row, append_chat_row_with_reasoning, record_event, request_model_name,
    run_user_question_bridge, stream_round, tool_result_message,
};
pub(crate) use self::types_defs::{
    Compaction, LoadRoute, PendingApproval, PendingUserQuestion, RoundAccum,
};
/// The active engine slot; `load_model` replaces it.
pub struct ActiveEngine {
    /// Engine currently serving replies.
    pub engine: Option<Arc<dyn Engine>>,
    /// Identifier of the active engine.
    pub id: EngineId,
    /// Display label of the active model.
    pub label: String,
}
/// Storage domain services handed over by the composition root.
pub struct StorageServices {
    /// Conversation persistence.
    pub chats: tessari_chat_storage::chats::ChatService,
    /// Skills registry.
    pub skills: tessari_chat_storage::skills::SkillsService,
    /// Installed engines registry.
    pub engines: tessari_chat_storage::engines::EnginesService,
    /// Per-model launch settings.
    pub model_settings: tessari_chat_storage::model_settings::ModelSettingsService,
    /// App-level settings (context compaction, system prompt, defaults).
    pub settings: tessari_chat_storage::settings::SettingsService,
    /// MCP servers configuration service.
    pub mcp_servers: tessari_chat_storage::mcp_servers::McpServersService,
    /// Cloud providers configuration service.
    pub cloud_providers: tessari_chat_storage::cloud_providers::CloudProvidersService,
}
pub struct StorageStore {
    services: StorageServices,
    pub(crate) ui_panel_bridge: std::sync::Arc<tessari_chat_ui::uipanelbridge::UiPanelBridgeHandle>,
    ssh_hosts: Option<tessari_chat_storage::ssh_hosts::SshHostService>,
    plugins_service: Option<tessari_chat_storage::plugins::PluginsService>,
    plugins_root: PathBuf,
    hook_handle: crate::hook_runtime::HookRuntimeHandle,
    ssh_config_path: Option<PathBuf>,
    ssh_transport: std::sync::Arc<dyn tessari_chat_infrastructure::ssh_transport::SshTransport>,
    /// Root of the installed engines (`<data root>/engines`).
    engines_root: PathBuf,
    lsp_pool: std::sync::Arc<tessari_chat_infrastructure::lsp::LspPool>,
    pub(crate) lsp_active_roots: crate::lsp::ActiveLspHandle,
    /// Lazily started loopback preview HTTP server (shared across window roots).
    preview_server:
        std::sync::OnceLock<std::sync::Arc<tessari_chat_infrastructure::preview::PreviewServer>>,
    /// Folders scanned for system and installed skills (source, dir).
    skill_dirs: Vec<(&'static str, PathBuf)>,
    engine: Arc<dyn Engine>,
    engine_id: EngineId,
    active: Arc<tokio::sync::RwLock<ActiveEngine>>,
    server_manager: Arc<tessari_chat_infrastructure::server::ServerManager>,
    mcp_manager: Arc<crate::mcp_manager::McpManager>,
    mcp_oauth_opener: Arc<dyn Fn(&str) + Send + Sync>,
    discovery: tessari_chat_infrastructure::models_discovery::ModelDiscovery,
    models_dir_setting: std::sync::Arc<std::sync::RwLock<String>>,
    pack_pending_write: tokio::sync::Mutex<u64>,
    download_history_write: tokio::sync::Mutex<u64>,
    /// Set by `cancel_reply`: the in-flight stream worker sees it between
    /// engine events, drops the engine stream (cancelling the request) and
    /// persists whatever text already arrived.
    reply_cancel: Arc<std::sync::atomic::AtomicBool>,
    /// Steering + strict command gating inbox consumed at model step boundaries (`T-21`).
    steer_queue: crate::command_queue::SharedSteerQueue,
    /// Pending write-tool approval: the stream worker waits on the receiver
    /// while the UI shows the approvals dock; `resolve_tool_approval` sends
    /// the decision. The guard is never held across an `.await`.
    tool_approval: Arc<tokio::sync::Mutex<Option<PendingApproval>>>,
    /// Pending `ask_user_question` batch: worker waits on oneshot and polls
    /// `reply_cancel` on a bounded 100 ms interval so Stop never hangs it.
    user_question: Arc<tokio::sync::Mutex<Option<PendingUserQuestion>>>,
    /// Tools the user chose "Always in chat" for, scoped per chat key.
    always_allow: Arc<std::sync::Mutex<crate::tool_gate::ApprovalMemory>>,
    /// Per-chat history compactions (W-X5 context policy): once the window
    /// fills, CompactHistory keeps the last N messages engine-visible and
    /// leads with an ephemeral summary of the older ones.
    /// Recent app events (engine errors, tool calls, loads, stream ends) —
    /// the diagnosability backbone the Monitor page shows. Tiny deque
    /// (UI thread + stream worker), guard never across `.await`.
    event_log: Arc<std::sync::Mutex<std::collections::VecDeque<String>>>,
    /// Log file the same events append to (`<data root>/logs/events.log`).
    log_file: PathBuf,
    compactions: Arc<std::sync::Mutex<std::collections::HashMap<ChatId, Compaction>>>, // bgv-allow(shared-map-lock): single stream_reply worker, guard dropped before every `.await`, no iteration need — same discipline as `always_allow` above
    /// Chats whose persisted compaction checkpoint was already checked once in this process.
    loaded_compactions: Arc<std::sync::Mutex<std::collections::HashSet<ChatId>>>, // bgv-allow(shared-map-lock): once-per-process load dedupe set, guard dropped before every `.await`, never iterated
}
#[cfg(test)]
pub(crate) use self::launch_2::cache_flag;
#[cfg(test)]
pub(crate) use self::skills_1::skill_markdown_gate;
#[cfg(test)]
pub(crate) use self::skills_1::to_skill_item;
#[cfg(test)]
#[path = "../server_tools_tests.rs"]
mod server_tools_tests;

#[cfg(test)]
#[path = "../store_strata_group_tests.rs"]
mod store_strata_group_tests;

#[cfg(test)]
mod compact_bridge_tests;

impl StorageStore {
    /// Composition-root accessor for the Media Studio bridge (same selection as `stream_reply`).
    pub(crate) async fn media_chat_runtime(
        &self,
    ) -> (
        std::sync::Arc<dyn tessari_chat_core::engines::Engine>,
        tessari_chat_types::EngineId,
        String,
    ) {
        let active = self.active.read().await;
        let (engine, engine_id, active_label) = match &active.engine {
            Some(e) => (
                std::sync::Arc::clone(e),
                active.id.clone(),
                active.label.clone(),
            ),
            None => (
                std::sync::Arc::clone(&self.engine),
                self.engine_id.clone(),
                String::new(),
            ),
        };
        drop(active);
        let model = if active_label.trim().is_empty() {
            self.engine_id.as_str().to_string()
        } else {
            active_label
        };
        (engine, engine_id, model)
    }

    /// Effective models root honoring the user's saved `models_dir` override.
    pub(crate) fn media_models_root(&self) -> PathBuf {
        let setting = self
            .models_dir_setting
            .read()
            .map(|g| g.clone())
            .unwrap_or_default();
        self.effective_models_root(&setting)
    }
}
