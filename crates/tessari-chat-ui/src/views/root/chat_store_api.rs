//! Storage port trait `ChatStore` (moved verbatim from `views/root.rs`).

use super::*;

/// Storage port the composition root injects (keeps the UI free of storage deps).
#[async_trait::async_trait]
pub trait ChatStore: Send + Sync {
    /// Loads conversations, most recent first.
    async fn load_chats(&self) -> std::result::Result<Vec<Chat>, String>;
    /// Persists a new conversation (optionally inside a project) and returns it.
    async fn create_chat(&self, project_id: Option<ProjectId>)
        -> std::result::Result<Chat, String>;
    /// Renames a conversation and returns the updated row.
    async fn rename_chat(
        &self,
        chat_id: ChatId,
        title: String,
    ) -> std::result::Result<Chat, String>;
    /// Loads projects, most recently updated first.
    async fn load_projects(&self) -> std::result::Result<Vec<ChatProject>, String>;
    /// Persists a new project and returns it.
    async fn create_project(&self, name: String) -> std::result::Result<ChatProject, String>;
    /// Renames a project and returns the updated row.
    async fn rename_project(
        &self,
        project_id: ProjectId,
        name: String,
    ) -> std::result::Result<ChatProject, String>;
    /// Deletes a project (its chats become ungrouped).
    async fn delete_project(&self, project_id: ProjectId) -> std::result::Result<(), String>;

    /// Searches the online model catalog (Hugging Face).
    async fn search_catalog(
        &self,
        query: &str,
    ) -> std::result::Result<Vec<crate::app::ModelSearchItem>, String>;

    /// Searches HF models optionally restricted to one `author` account.
    async fn search_catalog_author(
        &self,
        author: Option<String>,
        query: &str,
    ) -> std::result::Result<Vec<crate::app::ModelSearchItem>, String> {
        let _ = author;
        self.search_catalog(query).await
    }

    /// Fetches the official Strata catalog with full download byte sizes.
    async fn list_strata_catalog(
        &self,
    ) -> std::result::Result<Vec<crate::model_tabs::StrataCatalogRow>, String> {
        Err("Strata catalog is unavailable in this store".to_string())
    }

    /// Downloads a full Strata model set into `<models>/strata/<catalog_id>` via `strata install`.
    fn download_strata_model(
        &self,
        family: String,
        model: String,
        catalog_id: String,
        expected_total: u64,
    ) -> futures::stream::BoxStream<'static, std::result::Result<DownloadEvent, String>> {
        let _ = (family, model, catalog_id, expected_total);
        use futures::StreamExt;
        futures::stream::once(async {
            Err("Strata downloads are unavailable in this store".to_string())
        })
        .boxed()
    }

    /// Downloads one HF file into `<models>/tessari.ai/<repo_name>` for the Tessari.AI tab.
    fn download_tessari_ai_model(
        &self,
        repo_id: &str,
        file: String,
    ) -> futures::stream::BoxStream<'static, std::result::Result<DownloadEvent, String>> {
        self.download_model(repo_id, file)
    }

    /// Status of managed qwen4_fast runtime: `(installed, version_or_empty)`.
    async fn q4fast_engine_status(&self) -> std::result::Result<(bool, String), String> {
        Ok((false, String::new()))
    }

    /// Installs or updates managed qwen4_fast binary + serve.py + Python deps.
    async fn install_q4fast_engine(&self) -> std::result::Result<String, String> {
        Err("qwen4_fast install is unavailable in this store".to_string())
    }

    /// Checks GitHub for a newer qwen4_fast release: `(update_available, current, available)`.
    async fn check_q4fast_engine_update(
        &self,
    ) -> std::result::Result<(bool, String, String), String> {
        Err("qwen4_fast update check is unavailable in this store".to_string())
    }

    /// Status of managed Basalt runtime: `(installed, version_or_empty, note_or_platform_reason)`.
    async fn basalt_engine_status(&self) -> std::result::Result<(bool, String, String), String> {
        Ok((false, String::new(), String::new()))
    }

    /// Installs Basalt prebuilt bundle into managed engines folder on Windows/Linux.
    async fn install_basalt_engine(&self) -> std::result::Result<String, String> {
        Err("Basalt install is unavailable in this store".to_string())
    }

    /// Checks GitHub for a newer Basalt release: `(update_available, current, available)`.
    async fn check_basalt_engine_update(
        &self,
    ) -> std::result::Result<(bool, String, String), String> {
        Err("Basalt update check is unavailable in this store".to_string())
    }

    /// Downloads a whole multi-file pack as ONE managed stream through our downloader
    /// (skips complete files, resumes partials, reports aggregate pack bytes).
    fn download_engine_pack(
        &self,
        repo_id: &str,
        files: Vec<(String, u64)>,
        dest_subdir: String,
    ) -> futures::stream::BoxStream<'static, std::result::Result<DownloadEvent, String>> {
        let _ = (repo_id, files, dest_subdir);
        use futures::StreamExt;
        futures::stream::once(async {
            Err("engine pack downloads are unavailable in this store".to_string())
        })
        .boxed()
    }

    /// Persisted download history from the app database (newest first).
    async fn load_download_history(&self) -> Vec<crate::download_history::DownloadHistoryEntry> {
        Vec::new()
    }

    /// Saves full newest-first history list to the app database (monotonic revision).
    async fn save_download_history(
        &self,
        entries: Vec<crate::download_history::DownloadHistoryEntry>,
        revision: u64,
    ) -> std::result::Result<(), String> {
        let _ = (entries, revision);
        Ok(())
    }

    /// Effective models root directory as a human-readable display path.
    async fn models_root_display(&self) -> String {
        "Models folder".to_string()
    }

    /// Active pack ids persisted for automatic resume on app restart (empty when none).
    async fn load_pending_pack_ids(&self) -> Vec<String> {
        Vec::new()
    }

    /// Persists active pack ids with monotonic UI revision (stale revisions ignored).
    async fn save_pending_pack_ids(
        &self,
        pack_ids: Vec<String>,
        revision: u64,
    ) -> std::result::Result<(), String> {
        let _ = (pack_ids, revision);
        Ok(())
    }

    /// Lists the GGUF files (quant variants) of a catalog repo.
    async fn catalog_files(
        &self,
        repo_id: &str,
    ) -> std::result::Result<Vec<crate::app::CatalogFileInfo>, String>;

    /// Downloads one catalog file into the app's models directory.
    fn download_model(
        &self,
        repo_id: &str,
        file: String,
    ) -> futures::stream::BoxStream<'static, std::result::Result<DownloadEvent, String>>;

    /// Forks `source_chat_id` from `boundary_message_id` into a new persisted chat (Before/Through).
    async fn fork_chat(
        &self,
        _source_chat_id: ChatId,
        _boundary_message_id: tessari_chat_types::MessageId,
        _include_target: bool,
    ) -> std::result::Result<Chat, String> {
        Err("chat fork unsupported stub".to_string())
    }

    /// Cancels the in-flight reply: the store drops the engine request and
    /// persists whatever text already arrived.
    fn cancel_reply(&self);

    /// Clears subagent quiet-stop flag on a new explicit user prompt (default no-op for test stores).
    fn clear_subagent_stop_quiet(&self, _chat_id: ChatId) {}

    /// Permanently removes messages of `chat_id` from `boundary_message_id` (inclusive) onward and returns deleted count.
    async fn truncate_chat_from(
        &self,
        _chat_id: ChatId,
        _boundary_message_id: tessari_chat_types::MessageId,
    ) -> std::result::Result<u64, String> {
        Ok(0)
    }

    /// Answers a pending tool approval (optionally remembered for this chat only).
    async fn resolve_tool_approval(&self, allowed: bool, remember_for_chat: bool);
    /// Submits the user's answer batch for a pending `ask_user_question` call.
    async fn resolve_user_question(&self, answers: Vec<crate::user_questions::UserQuestionAnswer>) {
        let _ = answers;
    }

    /// Lists the skills registry.
    async fn load_skills(&self) -> std::result::Result<Vec<crate::app::SkillItem>, String>;
    /// Re-scans the system and installed skill folders and returns the registry.
    async fn refresh_skills(&self) -> std::result::Result<Vec<crate::app::SkillItem>, String>;
    /// Imports a .zip / .skill / SKILL.md file into the installed folder.
    async fn import_skill(
        &self,
        file: String,
    ) -> std::result::Result<Vec<crate::app::SkillItem>, String>;
    /// Registers a custom skill folder (SKILL.md inside).
    async fn register_custom_skill(
        &self,
        folder: String,
    ) -> std::result::Result<Vec<crate::app::SkillItem>, String>;

    /// Lists the installed-engines registry.
    async fn load_engines(&self) -> std::result::Result<Vec<crate::app::EngineItem>, String>;
    /// Current local model server snapshot (status, settings, telemetry ring, snippets).
    async fn server_snapshot(
        &self,
    ) -> std::result::Result<crate::server_state::ServerSnapshot, String> {
        Ok(crate::server_state::ServerSnapshot::default())
    }
    /// Starts (or keeps running) the local model server with the given settings.
    async fn server_start(
        &self,
        _settings: crate::server_state::ServerSettingsData,
    ) -> std::result::Result<crate::server_state::ServerStatusData, String> {
        Err("local model server is unavailable in this store".to_string())
    }
    /// Stops the local model server.
    async fn server_stop(
        &self,
    ) -> std::result::Result<crate::server_state::ServerStatusData, String> {
        Err("local model server is unavailable in this store".to_string())
    }
    /// Persists server settings (and applies them when running).
    async fn server_save_settings(
        &self,
        _settings: crate::server_state::ServerSettingsData,
    ) -> std::result::Result<(), String> {
        Err("server settings persistence is unavailable in this store".to_string())
    }
    /// Clears the server Activity request ring and counters.
    async fn server_clear_activity(&self) -> std::result::Result<(), String> {
        Ok(())
    }

    /// Catalog of integrations with live binary-detection and connected state.
    async fn server_integrations(
        &self,
    ) -> std::result::Result<Vec<crate::server_integrations_state::IntegrationToolDto>, String>
    {
        Ok(Vec::new())
    }

    /// Connects a one-click integration (Claude Code or Codex CLI) after starting listener.
    async fn server_connect_tool(
        &self,
        _tool_id: String,
        _allow_foreign_override: bool,
    ) -> std::result::Result<crate::server_integrations_state::ToolConnectOutcome, String> {
        Err("tool connectors are unavailable in this store".to_string())
    }

    /// Disconnects a one-click integration, restoring sidecar-backed values.
    async fn server_disconnect_tool(&self, _tool_id: String) -> std::result::Result<(), String> {
        Err("tool connectors are unavailable in this store".to_string())
    }

    /// Loads the app settings row (defaults when absent).
    async fn load_app_settings(&self) -> crate::app_settings::AppSettings;
    /// Persists the app settings row.
    async fn save_app_settings(
        &self,
        settings: &crate::app_settings::AppSettings,
    ) -> std::result::Result<(), String>;
    /// The newest installable llama.cpp builds (tag, size in MB), newest
    /// first — the visible tags the user installs pinned versions from.
    async fn list_engine_releases(&self) -> std::result::Result<Vec<(String, u64)>, String>;
    /// Installs (or updates to) the given build tag (empty = newest) and
    /// returns the refreshed registry.
    async fn install_engine(
        &self,
        tag: String,
    ) -> std::result::Result<Vec<crate::app::EngineItem>, String>;
    /// Removes an engine (files + registry row) and returns the registry.
    async fn remove_engine(
        &self,
        id: String,
    ) -> std::result::Result<Vec<crate::app::EngineItem>, String>;
    /// Installs or updates a manifest-driven provider (`turboquant`,
    /// `prism`, `atomic-engine`) and returns the refreshed registry.
    async fn install_provider_engine(
        &self,
        id: String,
    ) -> std::result::Result<Vec<crate::app::EngineItem>, String>;
    /// The newest installable version of a manifest provider.
    async fn provider_latest_tag(&self, id: String) -> std::result::Result<String, String>;
    /// Installs or adopts the MLX Python runtime and returns the registry.
    async fn install_mlx(&self) -> std::result::Result<Vec<crate::app::EngineItem>, String>;
    /// Installs our managed standalone Strata engine bundle into `<engines root>/strata-engine`.
    async fn install_strata_engine(&self) -> std::result::Result<String, String> {
        Ok("Managed Strata engine installed".to_string())
    }
    /// Updates our managed standalone Strata engine bundle to the latest official verified release.
    async fn update_strata_engine(&self) -> std::result::Result<String, String> {
        self.install_strata_engine().await
    }
    /// Checks official feed for a newer managed Strata engine version without installing.
    async fn check_strata_engine_update(
        &self,
    ) -> std::result::Result<crate::strata_update::StrataUpdateCheck, String> {
        Ok(crate::strata_update::StrataUpdateCheck {
            status_text: "Up to date".to_string(),
            ..Default::default()
        })
    }
    /// Ollama presence: (CLI installed, server answering, served models).
    async fn ollama_status(&self) -> std::result::Result<(bool, bool, Vec<String>), String>;
    /// Strata presence: (CLI installed, binary path, version, model count).
    async fn strata_status(&self) -> std::result::Result<(bool, String, String, usize), String>;
    /// Starts `ollama serve` when installed but stopped.
    async fn start_ollama(&self) -> std::result::Result<(bool, Vec<String>), String>;
    /// Connects the active engine to the local Ollama (first model).
    async fn connect_ollama(&self) -> std::result::Result<String, String>;
    /// The recent app events for the Monitor log (oldest first).
    async fn event_log(&self) -> std::result::Result<Vec<String>, String>;
    /// Registers a remote OpenAI-compatible endpoint (Ollama, LM Studio):
    /// `url` is the base URL, `model` the served model name.
    async fn save_remote_engine(
        &self,
        id: String,
        url: String,
        model: String,
    ) -> std::result::Result<Vec<crate::app::EngineItem>, String>;
    /// Points the active engine slot at a registered remote endpoint and
    /// returns its model label.
    async fn connect_remote_engine(&self, id: String) -> std::result::Result<String, String>;

    /// Loads the saved load settings of a model, when present.
    async fn load_model_settings(
        &self,
        path: String,
    ) -> std::result::Result<Option<crate::app::ModelLoadSettings>, String>;
    /// Persists the load settings of a model for the next pick.
    async fn save_model_settings(
        &self,
        path: String,
        settings: crate::app::ModelLoadSettings,
    ) -> std::result::Result<(), String>;
    /// Persists a user message (optionally with an attachment) in the conversation.
    async fn append_user_message(
        &self,
        chat_id: ChatId,
        content: String,
        attachments: Vec<String>,
    ) -> std::result::Result<Chat, String>;
    /// Sets the chat's working directory (file/tools work happens there).
    async fn set_chat_working_dir(
        &self,
        chat_id: ChatId,
        working_dir: String,
    ) -> std::result::Result<Chat, String>;
    /// Persists per-chat `Chat` (`hooks off`) or `Coding` (`hooks on`) mode (default: unavailable).
    async fn set_chat_mode(
        &self,
        chat_id: ChatId,
        mode: tessari_chat_core::chats::ChatMode,
    ) -> std::result::Result<Chat, String> {
        let _ = (chat_id, mode);
        Err("chat mode persistence is unavailable in this store".to_string())
    }
    /// Sets the chat's execution strategy and recorded worktree directory (default: unavailable).
    async fn set_chat_worktree_binding(
        &self,
        chat_id: ChatId,
        strategy: tessari_chat_core::chats::ExecutionStrategy,
        worktree_dir: Option<String>,
    ) -> std::result::Result<Chat, String> {
        let _ = (chat_id, strategy, worktree_dir);
        Err("chat worktree strategy is unavailable in this store".to_string())
    }
    /// Whether the chat working directory is inside a Git work tree (default: false).
    async fn inspect_chat_git_worktree(
        &self,
        chat_id: ChatId,
    ) -> std::result::Result<bool, String> {
        let _ = chat_id;
        Ok(false)
    }
    /// Ensures an isolated worktree for the chat and persists `Worktree` (default: unavailable).
    async fn ensure_chat_worktree(&self, chat_id: ChatId) -> std::result::Result<Chat, String> {
        let _ = chat_id;
        Err("chat worktree creation is unavailable in this store".to_string())
    }
    /// Sets or clears (`None` = Local) the chat's remote SSH working location (default: unavailable).
    async fn set_chat_remote_target(
        &self,
        chat_id: ChatId,
        target: Option<tessari_chat_types::RemoteTarget>,
    ) -> std::result::Result<Chat, String> {
        let _ = (chat_id, target);
        Err("remote SSH working location is unavailable in this store".to_string())
    }
    /// Lists SSH hosts in the local registry (default: unavailable).
    async fn list_ssh_hosts(
        &self,
    ) -> std::result::Result<Vec<tessari_chat_types::SshHost>, String> {
        Err("SSH host registry is unavailable in this store".to_string())
    }
    /// Reads `~/.ssh/config` read-only into concrete candidates (default: empty).
    async fn preview_ssh_config_hosts(
        &self,
    ) -> std::result::Result<Vec<tessari_chat_types::SshConfigCandidate>, String> {
        Ok(Vec::new())
    }
    /// Adds a manually entered host draft (default: unavailable).
    async fn add_ssh_host_manual(
        &self,
        draft: tessari_chat_types::SshHostDraft,
    ) -> std::result::Result<tessari_chat_types::SshHost, String> {
        let _ = draft;
        Err("SSH host registry is unavailable in this store".to_string())
    }
    /// Imports one config candidate into the registry (default: unavailable).
    async fn import_ssh_config_candidate(
        &self,
        candidate: tessari_chat_types::SshConfigCandidate,
    ) -> std::result::Result<tessari_chat_types::SshHost, String> {
        let _ = candidate;
        Err("SSH host registry is unavailable in this store".to_string())
    }
    /// Deletes one SSH host registry row (default: unavailable).
    async fn delete_ssh_host(&self, id: String) -> std::result::Result<(), String> {
        let _ = id;
        Err("SSH host registry is unavailable in this store".to_string())
    }
    /// Runs non-interactive connection probe (default: unavailable).
    async fn test_ssh_host_connection(&self, id: String) -> std::result::Result<(), String> {
        let _ = id;
        Err("SSH transport is unavailable in this store".to_string())
    }
    /// Lists remote directory entries via SSH transport (default: unavailable).
    async fn list_remote_folder_entries(
        &self,
        host_id: String,
        remote_dir: String,
    ) -> std::result::Result<Vec<String>, String> {
        let _ = (host_id, remote_dir);
        Err("SSH transport is unavailable in this store".to_string())
    }
    /// Display label of the active engine's model.
    async fn engine_label(&self) -> String;

    /// Context window of the active engine, when known (top bar capacity).
    async fn context_window(&self) -> Option<u64>;

    /// Discovers models installed on this machine.
    async fn discover_models(&self) -> std::result::Result<Vec<ModelListItem>, String>;

    /// Removes a discovered model file from disk.
    async fn delete_model(&self, path: String) -> std::result::Result<(), String>;

    /// Starts a model on the embedded runtime with a memory placement preset
    /// and explicit accelerator choices (GPU offload / threads / mlock).
    /// Returns the engine label when the server is ready.
    async fn load_model(
        &self,
        path: String,
        preset: LoadPreset,
        context_tokens: u64,
        accelerators: Accelerators,
    ) -> std::result::Result<String, String>;

    /// Loads local model with an optional explicit engine id override (`None` = auto route default).
    /// Default body keeps legacy stores (and test fakes) forwarding to 4-argument `load_model`.
    async fn load_model_with_engine(
        &self,
        path: String,
        preset: LoadPreset,
        context_tokens: u64,
        accelerators: Accelerators,
        engine_id: Option<String>,
    ) -> std::result::Result<String, String> {
        let _ = engine_id;
        self.load_model(path, preset, context_tokens, accelerators)
            .await
    }

    /// Stops the active engine and releases its resources.
    async fn unload_model(&self) -> std::result::Result<(), String>;

    /// Deletes a conversation and all of its messages.
    async fn delete_chat(&self, chat_id: ChatId) -> std::result::Result<(), String>;
    /// `/compact`: compacts the chat history on demand; true when it happened.
    async fn compact_chat(&self, chat_id: ChatId) -> std::result::Result<bool, String>;
    /// Latest persisted todo checklist for a chat (empty when none recorded).
    async fn chat_tasks(
        &self,
        _chat_id: ChatId,
    ) -> std::result::Result<Vec<crate::app::TaskItem>, String> {
        Ok(Vec::new())
    }
    async fn chat_tasks_with_rev(
        &self,
        chat_id: ChatId,
    ) -> std::result::Result<(u64, Vec<crate::app::TaskItem>), String> {
        self.chat_tasks(chat_id).await.map(|t| (0, t))
    }

    /// Persists task list with monotonic KV revision.
    async fn save_chat_tasks_with_rev(
        &self,
        _chat_id: ChatId,
        _tasks: Vec<crate::app::TaskItem>,
        _min_revision: u64,
    ) -> std::result::Result<u64, String> {
        Ok(0)
    }

    /// Loads persisted send queue snapshot for `chat_id` only.
    async fn load_send_queue_snapshot(
        &self,
        _chat_id: ChatId,
    ) -> std::result::Result<Option<crate::send_queue::QueueChatSnapshot>, String> {
        Ok(None)
    }

    /// Saves persisted send queue snapshot; returns effective stored monotonic revision (store monotonic guard intact).
    async fn save_send_queue_snapshot(
        &self,
        snapshot: crate::send_queue::QueueChatSnapshot,
    ) -> std::result::Result<u64, String> {
        Ok(snapshot.revision)
    }
    /// Persisted terminal-overflow lock reason for a chat (None when continuable).
    async fn chat_terminal_lock_reason(
        &self,
        _chat_id: ChatId,
    ) -> std::result::Result<Option<String>, String> {
        Ok(None)
    }
    /// `/compact` with typed outcome and token estimates (default delegates to `compact_chat`).
    async fn compact_chat_report(
        &self,
        chat_id: ChatId,
    ) -> std::result::Result<crate::views::compaction::CompactChatReport, String> {
        self.compact_chat(chat_id).await.map(|applied| {
            crate::views::compaction::CompactChatReport {
                applied,
                ..Default::default()
            }
        })
    }

    /// Streams an assistant reply: persists user + assistant messages,
    /// yielding engine events (token deltas and usage) as they arrive.
    /// `skill` (name + SKILL.md content) injects the loaded skill's
    /// instructions as an ephemeral system note for this stream.
    fn stream_reply(
        &self,
        chat_id: ChatId,
        content: String,
        attachments: Vec<String>,
        mode: crate::app::ComposerMode,
        effort: crate::app::ComposerEffort,
        skill: Option<(String, String)>,
    ) -> futures::stream::BoxStream<'static, std::result::Result<StreamEvent, String>>;
    /// Reads a registered skill's SKILL.md by name: (canonical name, text).
    /// Powers the `/{skill}` composer command.
    async fn skill_markdown(&self, name: String) -> std::result::Result<(String, String), String>;
    /// Enables or disables a skill by registry id (`source:path`) and returns the refreshed list.
    async fn set_skill_enabled(
        &self,
        _id: String,
        _enabled: bool,
    ) -> std::result::Result<Vec<crate::app::SkillItem>, String> {
        Err("skill toggle is unavailable".to_string())
    }
    /// Lists registered non-archived plugins from the plugin registry.
    async fn load_plugins(
        &self,
    ) -> std::result::Result<Vec<crate::plugin_state::PluginItem>, String> {
        Ok(Vec::new())
    }
    /// Loads plugins, marketplaces and active plugin commands in one snapshot.
    async fn load_plugin_overview(
        &self,
    ) -> std::result::Result<crate::plugin_state::PluginOverviewData, String> {
        Ok(crate::plugin_state::PluginOverviewData::default())
    }
    /// Re-scans home plugins folder and registered plugin folders, then returns snapshot.
    async fn scan_plugins(
        &self,
    ) -> std::result::Result<crate::plugin_state::PluginOverviewData, String> {
        Err("plugin scan is unavailable".to_string())
    }
    /// Copies a plugin folder into the home plugins directory and installs it.
    async fn install_plugin_folder(
        &self,
        _path: String,
    ) -> std::result::Result<crate::plugin_state::PluginOverviewData, String> {
        Err("plugin install is unavailable".to_string())
    }
    /// Clones a git repository into the home plugins directory and installs it.
    async fn install_plugin_git(
        &self,
        _url: String,
        _reference: Option<String>,
    ) -> std::result::Result<crate::plugin_state::PluginOverviewData, String> {
        Err("plugin git install is unavailable".to_string())
    }
    /// Links an existing plugin folder in place without copying.
    async fn register_external_plugin(
        &self,
        _path: String,
    ) -> std::result::Result<crate::plugin_state::PluginOverviewData, String> {
        Err("plugin link is unavailable".to_string())
    }
    /// Enables or disables a plugin master switch.
    async fn set_plugin_enabled(
        &self,
        _id: String,
        _enabled: bool,
    ) -> std::result::Result<crate::plugin_state::PluginOverviewData, String> {
        Err("plugin toggle is unavailable".to_string())
    }
    /// Removes (archives) a plugin registration without deleting files on disk.
    async fn remove_plugin(
        &self,
        _id: String,
    ) -> std::result::Result<crate::plugin_state::PluginOverviewData, String> {
        Err("plugin remove is unavailable".to_string())
    }
    /// Runs `git pull` for a git-managed plugin and applies update review rules.
    async fn update_plugin_git(
        &self,
        _id: String,
    ) -> std::result::Result<crate::plugin_state::PluginOverviewData, String> {
        Err("plugin update is unavailable".to_string())
    }
    /// Adds a marketplace from local path or git URL.
    async fn add_marketplace(
        &self,
        _source: String,
    ) -> std::result::Result<crate::plugin_state::PluginOverviewData, String> {
        Err("marketplace add is unavailable".to_string())
    }
    /// Updates (pull or re-read) a marketplace.
    async fn update_marketplace(
        &self,
        _name: String,
    ) -> std::result::Result<crate::plugin_state::PluginOverviewData, String> {
        Err("marketplace update is unavailable".to_string())
    }
    /// Removes a marketplace registration (keeps files on disk).
    async fn remove_marketplace(
        &self,
        _name: String,
    ) -> std::result::Result<crate::plugin_state::PluginOverviewData, String> {
        Err("marketplace remove is unavailable".to_string())
    }
    /// Installs a plugin from a marketplace entry.
    async fn install_marketplace_entry(
        &self,
        _marketplace_name: String,
        _entry_name: String,
    ) -> std::result::Result<crate::plugin_state::PluginOverviewData, String> {
        Err("marketplace install is unavailable".to_string())
    }
    /// Enables or disables external command hook execution trust for a plugin.
    async fn set_plugin_command_trust(
        &self,
        _id: String,
        _trust: bool,
    ) -> std::result::Result<crate::plugin_state::PluginOverviewData, String> {
        Err("plugin trust toggle is unavailable".to_string())
    }
    /// Accepts updated plugin capabilities after review (clears review pause).
    async fn apply_plugin_capability_update(
        &self,
        _id: String,
    ) -> std::result::Result<crate::plugin_state::PluginOverviewData, String> {
        Err("plugin capability review is unavailable".to_string())
    }
    /// Renders active plugin slash command body expanded with arguments.
    async fn render_plugin_command(
        &self,
        _name: String,
        _args: String,
    ) -> std::result::Result<String, String> {
        Err("plugin command execution is unavailable".to_string())
    }
    /// Syncs active plugin skills and MCP servers and returns fresh overview.
    async fn sync_plugins_and_skills(
        &self,
    ) -> std::result::Result<crate::plugin_state::PluginOverviewData, String> {
        self.load_plugin_overview().await
    }
    /// Globally enables or disables all plugin hooks while keeping skills and commands active.
    async fn set_plugins_hooks_enabled(
        &self,
        _enabled: bool,
    ) -> std::result::Result<crate::plugin_state::PluginOverviewData, String> {
        self.load_plugin_overview().await
    }

    /// Sets or clears the default folder inherited by NEW chats in a project.
    async fn set_project_default_dir(
        &self,
        _project_id: ProjectId,
        _dir: Option<String>,
    ) -> std::result::Result<ChatProject, String> {
        Err("project default folder is unavailable".to_string())
    }

    /// Sets the default `Chat`/`Coding` mode inherited by NEW chats in a project.
    async fn set_project_default_chat_mode(
        &self,
        _project_id: ProjectId,
        _mode: tessari_chat_core::chats::ChatMode,
    ) -> std::result::Result<ChatProject, String> {
        Err("project default chat mode is unavailable".to_string())
    }

    /// Persists per-rule declarative hook enable flag for a plugin.
    async fn set_plugin_hook_item_enabled(
        &self,
        _plugin_id: String,
        _rule_key: String,
        _enabled: bool,
    ) -> std::result::Result<crate::plugin_state::PluginOverviewData, String> {
        Err("plugin hook item toggle is unavailable".to_string())
    }
    /// Persists enable/disable for all declarative and command hook items of one plugin.
    async fn set_all_plugin_hooks_enabled(
        &self,
        _plugin_id: String,
        _enabled: bool,
    ) -> std::result::Result<crate::plugin_state::PluginOverviewData, String> {
        Err("bulk plugin hooks toggle is unavailable".to_string())
    }

    /// Persists per-entry command hook enable flag for a plugin.
    async fn set_plugin_command_item_enabled(
        &self,
        _plugin_id: String,
        _entry_key: String,
        _enabled: bool,
    ) -> std::result::Result<crate::plugin_state::PluginOverviewData, String> {
        Err("plugin command item toggle is unavailable".to_string())
    }
    /// Persists per-server MCP enable flag for a plugin and reconciles live servers.
    async fn set_plugin_mcp_item_enabled(
        &self,
        _plugin_id: String,
        _server_key: String,
        _enabled: bool,
    ) -> std::result::Result<crate::plugin_state::PluginOverviewData, String> {
        Err("plugin mcp item toggle is unavailable".to_string())
    }
    /// Lists masked MCP server configs and current health text.
    async fn mcp_list(
        &self,
    ) -> std::result::Result<Vec<crate::mcp_state::McpServerRowData>, String> {
        Ok(Vec::new())
    }
    /// Connects all DB-enabled MCP servers (no-op default for in-memory fakes).
    async fn connect_enabled_mcp(&self) -> std::result::Result<(), String> {
        Ok(())
    }
    /// Creates or updates an MCP server from a form draft; enabled servers connect right away.
    async fn mcp_save(
        &self,
        _form: crate::mcp_state::McpFormDraft,
    ) -> std::result::Result<Vec<crate::mcp_state::McpServerRowData>, String> {
        Err("MCP management is unavailable in this store".to_string())
    }
    /// Deletes one MCP server and closes its live session (caller enforces confirmation).
    async fn mcp_delete(
        &self,
        _server_id: String,
    ) -> std::result::Result<Vec<crate::mcp_state::McpServerRowData>, String> {
        Err("MCP management is unavailable in this store".to_string())
    }
    /// Atomically imports pasted MCP JSON (mcpServers or supported dialects).
    async fn mcp_import_json(
        &self,
        _text: String,
    ) -> std::result::Result<Vec<crate::mcp_state::McpServerRowData>, String> {
        Err("MCP import is unavailable in this store".to_string())
    }
    /// Persists enabled flag and connects/disables the live session.
    async fn mcp_set_enabled(
        &self,
        _server_id: String,
        _enabled: bool,
    ) -> std::result::Result<Vec<crate::mcp_state::McpServerRowData>, String> {
        Err("MCP management is unavailable in this store".to_string())
    }
    /// Returns cached tool names for one MCP server (never spawns a process).
    async fn mcp_cached_tool_names(
        &self,
        _server_id: String,
    ) -> std::result::Result<Vec<String>, String> {
        Ok(Vec::new())
    }
    /// Returns map of server_id -> disabled original tool names.
    async fn mcp_disabled_tools_map(
        &self,
    ) -> std::result::Result<
        std::collections::BTreeMap<String, std::collections::BTreeSet<String>>,
        String,
    > {
        Ok(std::collections::BTreeMap::new())
    }
    /// Persists per-tool enabled state and returns updated disabled map.
    async fn mcp_set_tool_enabled(
        &self,
        _server_id: String,
        _tool_name: String,
        _enabled: bool,
    ) -> std::result::Result<
        std::collections::BTreeMap<String, std::collections::BTreeSet<String>>,
        String,
    > {
        Err("MCP per-tool settings unavailable".to_string())
    }
    /// Validates and persists the models download folder override (`""` resets to default).
    async fn models_dir_apply(&self, candidate: String) -> std::result::Result<String, String> {
        let normalized = tessari_chat_constants::models_dir::validate_models_dir_input(&candidate)?;
        let mut settings = self.load_app_settings().await;
        settings.models_dir = normalized.clone();
        self.save_app_settings(&settings).await?;
        Ok(normalized)
    }

    /// Installs one language server by explicit user `Install` button click (`rust`, `typescript`, `python`).
    /// Returns installed binary path on success; default keeps non-production test stores untouched.
    async fn install_lsp_server(&self, server_id: String) -> std::result::Result<String, String> {
        Err(format!(
            "LSP server install is unavailable for '{server_id}' in this store backend"
        ))
    }
    /// App-managed LSP server root for install-status lookup (`None` -> default data root `lsp`).
    fn lsp_managed_root(&self) -> Option<std::path::PathBuf> {
        None
    }
    /// Runs MCP healthchecks (`All`, one `Id`, or one `Name` even when disabled).
    async fn mcp_test(
        &self,
        _target: crate::mcp_state::McpTestTarget,
    ) -> std::result::Result<crate::mcp_state::McpTestReport, String> {
        Err("MCP healthcheck is unavailable in this store".to_string())
    }
    /// Runs OAuth 2.1 sign-in for one server (browser opened only by user click path).
    async fn mcp_sign_in_oauth(
        &self,
        _server_id: String,
    ) -> std::result::Result<Vec<crate::mcp_state::McpServerRowData>, String> {
        Err("MCP OAuth sign-in is unavailable in this store".to_string())
    }
    /// Persists a loaded skill as a system message (the `/{skill}` command
    /// without args) and returns the updated chat.
    async fn inject_skill(
        &self,
        chat_id: ChatId,
        name: String,
        content: String,
    ) -> std::result::Result<Chat, String>;

    /// Lists saved cloud provider configs as masked rows (never raw keys).
    async fn cloud_list(
        &self,
    ) -> std::result::Result<Vec<crate::cloud_state::CloudProviderRowData>, String> {
        Ok(Vec::new())
    }
    /// Creates or updates one cloud provider config in DB without network calls.
    async fn cloud_save(
        &self,
        _form: crate::cloud_state::CloudProviderFormDraft,
    ) -> std::result::Result<Vec<crate::cloud_state::CloudProviderRowData>, String> {
        Err("cloud provider storage is unavailable in this store".to_string())
    }
    /// Deletes one cloud provider config by id and returns refreshed masked rows.
    async fn cloud_delete(
        &self,
        _id: String,
    ) -> std::result::Result<Vec<crate::cloud_state::CloudProviderRowData>, String> {
        Err("cloud provider storage is unavailable in this store".to_string())
    }
    /// Tests connection of current form draft (stored key used when key input blank or mask).
    async fn cloud_test_connection(
        &self,
        _form: crate::cloud_state::CloudProviderFormDraft,
    ) -> std::result::Result<crate::cloud_state::CloudTestResultData, String> {
        Err("cloud connection testing is unavailable in this store".to_string())
    }
    /// Fetches live models for a saved config id and updates models_cache only on non-empty success.
    async fn cloud_fetch_models(
        &self,
        _id: String,
    ) -> std::result::Result<crate::cloud_state::CloudFetchResultData, String> {
        Err("cloud model fetch is unavailable in this store".to_string())
    }
    /// Activates one saved cloud model into the active engine slot used by chat and Server.
    async fn cloud_connect(
        &self,
        _id: String,
        _model_id: String,
    ) -> std::result::Result<String, String> {
        Err("cloud model activation is unavailable in this store".to_string())
    }

    /// Reconnects the last saved cloud selection at startup (`Ok(None)` when none / unsupported).
    async fn restore_startup_engine(
        &self,
    ) -> std::result::Result<Option<(String, Option<u64>)>, String> {
        Ok(None)
    }

    /// Resolves a loopback HTTP URL serving an `.html`/`.htm` file in the preview panel.
    async fn preview_url_for_html_file(
        &self,
        _file_path: &str,
    ) -> std::result::Result<String, String> {
        Err("Local preview server is unavailable in this store".to_string())
    }

    /// Returns factory for system PTY terminal sessions (`None` for stores without PTY support).
    fn terminal_pty_factory(
        &self,
    ) -> Option<std::sync::Arc<dyn crate::terminal::port::TerminalFactory>> {
        None
    }

    /// Returns shared UI panel effect bridge (`None` for stores without UI panel bridge support).
    fn ui_panel_bridge(&self) -> Option<std::sync::Arc<crate::uipanelbridge::UiPanelBridgeHandle>> {
        None
    }
}
