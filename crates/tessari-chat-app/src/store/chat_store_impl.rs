// `ChatStore` trait implementation delegating to inherent domain methods.

use super::*;
use std::collections::{BTreeMap, BTreeSet};
use tessari_chat_core::chats::Chat;
use tessari_chat_core::chats::ChatProject;
use tessari_chat_core::chats::ExecutionStrategy;
use tessari_chat_types::ProjectId;
use tessari_chat_types::RemoteTarget;
use tessari_chat_types::SshConfigCandidate;
use tessari_chat_types::SshHost;
use tessari_chat_types::SshHostDraft;
use tessari_chat_ui::cloud_state::CloudFetchResultData;
use tessari_chat_ui::cloud_state::CloudProviderFormDraft;
use tessari_chat_ui::cloud_state::CloudProviderRowData;
use tessari_chat_ui::cloud_state::CloudTestResultData;
use tessari_chat_ui::model_tabs::StrataCatalogRow;
use tessari_chat_ui::plugin_state::PluginItem;
use tessari_chat_ui::plugin_state::PluginOverviewData;
use tessari_chat_ui::views::Accelerators;
use tessari_chat_ui::AppSettings;
use tessari_chat_ui::CatalogFileInfo;
use tessari_chat_ui::ComposerEffort;
use tessari_chat_ui::ComposerMode;
use tessari_chat_ui::EngineItem;
use tessari_chat_ui::IntegrationToolDto;
use tessari_chat_ui::McpFormDraft;
use tessari_chat_ui::McpServerRowData;
use tessari_chat_ui::McpTestReport;
use tessari_chat_ui::McpTestTarget;
use tessari_chat_ui::ModelLoadSettings;
use tessari_chat_ui::ModelSearchItem;
use tessari_chat_ui::ServerSettingsData;
use tessari_chat_ui::ServerSnapshot;
use tessari_chat_ui::ServerStatusData;
use tessari_chat_ui::SkillItem;
use tessari_chat_ui::ToolConnectOutcome;
use tessari_chat_ui::UserQuestionAnswer;

#[async_trait::async_trait]
impl ChatStore for StorageStore {
    fn clear_subagent_stop_quiet(&self, chat_id: tessari_chat_types::ChatId) {
        crate::subagents::shared_subagents().clear_stopping_for_new_prompt(&chat_id.to_string());
    }

    async fn preview_url_for_html_file(
        &self,
        file_path: &str,
    ) -> std::result::Result<String, String> {
        self.preview_html_url(file_path).await
    }

    async fn fork_chat(
        &self,
        source_chat_id: tessari_chat_types::ChatId,
        boundary_message_id: tessari_chat_types::MessageId,
        include_target: bool,
    ) -> std::result::Result<tessari_chat_core::chats::Chat, String> {
        use tessari_chat_core::chats::fork::{fork_message_slice, next_fork_title, ForkBoundary};
        let source = self
            .services
            .chats
            .get_chat(source_chat_id)
            .await
            .map_err(|e| e.to_string())?;
        let mode = if include_target {
            ForkBoundary::Through
        } else {
            ForkBoundary::Before
        };
        let slice_items: Vec<_> = fork_message_slice(source.messages(), boundary_message_id, mode)
            .map_err(|e| e.to_string())?
            .to_vec();
        let mut new_chat = self
            .services
            .chats
            .create_chat(Some(next_fork_title(source.title())), source.project_id())
            .await
            .map_err(|e| e.to_string())?;
        if new_chat.chat_mode() != source.chat_mode() {
            new_chat = self
                .services
                .chats
                .set_chat_mode(new_chat.id(), source.chat_mode())
                .await
                .map_err(|e| e.to_string())?;
        }
        if let Some(wd) = source.working_dir() {
            new_chat = self
                .services
                .chats
                .set_chat_working_dir(new_chat.id(), wd.to_string())
                .await
                .map_err(|e| e.to_string())?;
        }
        for m in &slice_items {
            self.services
                .chats
                .append_message_with_reasoning(
                    new_chat.id(),
                    m.role(),
                    m.content(),
                    m.attachments(),
                    m.reasoning().map(str::to_string),
                )
                .await
                .map_err(|e| e.to_string())?;
        }
        self.services
            .settings
            .set(
                &format!("chat_fork_parent:{}", new_chat.id()),
                &source_chat_id.to_string(),
            )
            .await
            .map_err(|e| e.to_string())?;
        self.services
            .chats
            .get_chat(new_chat.id())
            .await
            .map_err(|e| e.to_string())
    }

    async fn load_send_queue_snapshot(
        &self,
        chat_id: tessari_chat_types::ChatId,
    ) -> std::result::Result<Option<tessari_chat_ui::send_queue::QueueChatSnapshot>, String> {
        let key = format!("chat_queue:{chat_id}");
        let opt = self
            .services
            .settings
            .get::<tessari_chat_ui::send_queue::QueueChatSnapshot>(&key)
            .await
            .map_err(|e| e.to_string())?;
        if let Some(snap) = &opt {
            if snap.chat_id != chat_id.to_string()
                || snap.items.iter().any(|it| it.chat_id != snap.chat_id)
            {
                return Err("persisted queue snapshot chat_id mismatch".to_string());
            }
        }
        Ok(opt)
    }

    async fn save_send_queue_snapshot(
        &self,
        snapshot: tessari_chat_ui::send_queue::QueueChatSnapshot,
    ) -> std::result::Result<u64, String> {
        if snapshot.chat_id.is_empty()
            || snapshot
                .items
                .iter()
                .any(|it| it.chat_id != snapshot.chat_id)
        {
            return Err("queue snapshot item chat_id mismatch".to_string());
        }
        let key = format!("chat_queue:{}", snapshot.chat_id);
        let cur = self
            .services
            .settings
            .get::<tessari_chat_ui::send_queue::QueueChatSnapshot>(&key)
            .await
            .map_err(|e| e.to_string())?;
        if let Some(old) = cur.as_ref() {
            if snapshot.revision < old.revision {
                return Ok(old.revision);
            }
        }
        self.services
            .settings
            .set(&key, &snapshot)
            .await
            .map_err(|e| e.to_string())?;
        Ok(snapshot.revision)
    }

    async fn chat_tasks_with_rev(
        &self,
        chat_id: tessari_chat_types::ChatId,
    ) -> std::result::Result<(u64, Vec<tessari_chat_ui::TaskItem>), String> {
        crate::store::skills_1::todo::load_chat_tasks_versioned(&self.services.settings, chat_id)
            .await
    }

    async fn save_chat_tasks_with_rev(
        &self,
        chat_id: tessari_chat_types::ChatId,
        tasks: Vec<tessari_chat_ui::TaskItem>,
        min_revision: u64,
    ) -> std::result::Result<u64, String> {
        crate::store::skills_1::todo::save_chat_tasks_versioned(
            &self.services.settings,
            chat_id,
            &tasks,
            min_revision,
        )
        .await
    }

    async fn truncate_chat_from(
        &self,
        chat_id: tessari_chat_types::ChatId,
        boundary_message_id: tessari_chat_types::MessageId,
    ) -> std::result::Result<u64, String> {
        self.services
            .chats
            .delete_messages_from(chat_id, boundary_message_id)
            .await
            .map_err(|e| e.to_string())
    }

    async fn server_snapshot(&self) -> Result<ServerSnapshot, String> {
        StorageStore::server_snapshot_impl(self).await
    }
    async fn server_start(&self, cfg: ServerSettingsData) -> Result<ServerStatusData, String> {
        StorageStore::server_start_impl(self, cfg).await
    }
    async fn server_stop(&self) -> Result<ServerStatusData, String> {
        StorageStore::server_stop_impl(self).await
    }
    async fn server_save_settings(&self, cfg: ServerSettingsData) -> Result<(), String> {
        StorageStore::server_save_settings_impl(self, cfg).await
    }
    async fn server_clear_activity(&self) -> Result<(), String> {
        StorageStore::server_clear_activity_impl(self).await
    }
    async fn server_integrations(&self) -> Result<Vec<IntegrationToolDto>, String> {
        StorageStore::server_integrations_impl(self).await
    }
    async fn server_connect_tool(
        &self,
        tool_id: String,
        allow_foreign_override: bool,
    ) -> Result<ToolConnectOutcome, String> {
        StorageStore::server_connect_tool_impl(self, tool_id, allow_foreign_override).await
    }
    async fn server_disconnect_tool(&self, tool_id: String) -> Result<(), String> {
        StorageStore::server_disconnect_tool_impl(self, tool_id).await
    }
    async fn mcp_list(&self) -> Result<Vec<McpServerRowData>, String> {
        StorageStore::mcp_list_impl(self).await
    }
    async fn connect_enabled_mcp(&self) -> Result<(), String> {
        StorageStore::connect_enabled_mcp_impl(self).await
    }
    async fn mcp_save(&self, form: McpFormDraft) -> Result<Vec<McpServerRowData>, String> {
        StorageStore::mcp_save_impl(self, form).await
    }
    async fn mcp_delete(&self, server_id: String) -> Result<Vec<McpServerRowData>, String> {
        StorageStore::mcp_delete_impl(self, server_id).await
    }
    async fn mcp_import_json(&self, text: String) -> Result<Vec<McpServerRowData>, String> {
        StorageStore::mcp_import_json_impl(self, text).await
    }
    async fn mcp_set_enabled(
        &self,
        server_id: String,
        enabled: bool,
    ) -> Result<Vec<McpServerRowData>, String> {
        StorageStore::mcp_set_enabled_impl(self, server_id, enabled).await
    }
    async fn mcp_cached_tool_names(&self, server_id: String) -> Result<Vec<String>, String> {
        StorageStore::mcp_cached_tool_names_impl(self, server_id).await
    }
    async fn mcp_disabled_tools_map(&self) -> Result<BTreeMap<String, BTreeSet<String>>, String> {
        StorageStore::mcp_disabled_tools_map_impl(self).await
    }
    async fn mcp_set_tool_enabled(
        &self,
        server_id: String,
        tool_name: String,
        enabled: bool,
    ) -> Result<BTreeMap<String, BTreeSet<String>>, String> {
        StorageStore::mcp_set_tool_enabled_impl(self, server_id, tool_name, enabled).await
    }
    async fn mcp_test(&self, target: McpTestTarget) -> Result<McpTestReport, String> {
        StorageStore::mcp_test_impl(self, target).await
    }
    async fn mcp_sign_in_oauth(&self, server_id: String) -> Result<Vec<McpServerRowData>, String> {
        StorageStore::mcp_sign_in_oauth_impl(self, server_id).await
    }
    async fn load_chats(&self) -> Result<Vec<Chat>, String> {
        StorageStore::load_chats_impl(self).await
    }
    async fn create_chat(&self, project_id: Option<ProjectId>) -> Result<Chat, String> {
        StorageStore::create_chat_impl(self, project_id).await
    }
    async fn rename_chat(&self, chat_id: ChatId, title: String) -> Result<Chat, String> {
        StorageStore::rename_chat_impl(self, chat_id, title).await
    }
    async fn load_projects(&self) -> Result<Vec<ChatProject>, String> {
        StorageStore::load_projects_impl(self).await
    }
    async fn create_project(&self, name: String) -> Result<ChatProject, String> {
        StorageStore::create_project_impl(self, name).await
    }
    async fn rename_project(
        &self,
        project_id: ProjectId,
        name: String,
    ) -> Result<ChatProject, String> {
        StorageStore::rename_project_impl(self, project_id, name).await
    }
    async fn delete_project(&self, project_id: ProjectId) -> Result<(), String> {
        StorageStore::delete_project_impl(self, project_id).await
    }
    async fn search_catalog(&self, query: &str) -> Result<Vec<ModelSearchItem>, String> {
        StorageStore::search_catalog_impl(self, query).await
    }
    async fn search_catalog_author(
        &self,
        author: Option<String>,
        query: &str,
    ) -> Result<Vec<ModelSearchItem>, String> {
        StorageStore::search_catalog_author_impl(self, author, query).await
    }
    async fn list_strata_catalog(&self) -> Result<Vec<StrataCatalogRow>, String> {
        StorageStore::list_strata_catalog_impl(self).await
    }
    fn download_strata_model(
        &self,
        family: String,
        model: String,
        catalog_id: String,
        expected_total: u64,
    ) -> futures::stream::BoxStream<'static, Result<DownloadEvent, String>> {
        StorageStore::download_strata_model_impl(self, family, model, catalog_id, expected_total)
    }
    async fn catalog_files(&self, repo_id: &str) -> Result<Vec<CatalogFileInfo>, String> {
        StorageStore::catalog_files_impl(self, repo_id).await
    }
    fn cancel_reply(&self) {
        StorageStore::cancel_reply_impl(self)
    }
    async fn resolve_tool_approval(&self, allowed: bool, remember_for_chat: bool) {
        StorageStore::resolve_tool_approval_impl(self, allowed, remember_for_chat).await
    }
    async fn resolve_user_question(&self, answers: Vec<UserQuestionAnswer>) {
        StorageStore::resolve_user_question_impl(self, answers).await
    }
    async fn load_skills(&self) -> Result<Vec<SkillItem>, String> {
        StorageStore::load_skills_impl(self).await
    }
    async fn set_skill_enabled(&self, id: String, enabled: bool) -> Result<Vec<SkillItem>, String> {
        StorageStore::set_skill_enabled_impl(self, id, enabled).await
    }
    async fn refresh_skills(&self) -> Result<Vec<SkillItem>, String> {
        StorageStore::refresh_skills_impl(self).await
    }
    async fn skill_markdown(&self, name: String) -> Result<(String, String), String> {
        StorageStore::skill_markdown_impl(self, name).await
    }
    async fn inject_skill(
        &self,
        chat_id: ChatId,
        name: String,
        content: String,
    ) -> Result<Chat, String> {
        StorageStore::inject_skill_impl(self, chat_id, name, content).await
    }
    async fn import_skill(&self, file: String) -> Result<Vec<SkillItem>, String> {
        StorageStore::import_skill_impl(self, file).await
    }
    async fn register_custom_skill(&self, folder: String) -> Result<Vec<SkillItem>, String> {
        StorageStore::register_custom_skill_impl(self, folder).await
    }
    async fn load_engines(&self) -> Result<Vec<EngineItem>, String> {
        StorageStore::load_engines_impl(self).await
    }
    async fn load_plugins(&self) -> Result<Vec<PluginItem>, String> {
        StorageStore::load_plugins_impl(self).await
    }
    async fn load_plugin_overview(&self) -> Result<PluginOverviewData, String> {
        StorageStore::load_plugin_overview_impl(self).await
    }
    async fn scan_plugins(&self) -> Result<PluginOverviewData, String> {
        StorageStore::scan_plugins_impl(self).await
    }
    async fn sync_plugins_and_skills(&self) -> Result<PluginOverviewData, String> {
        StorageStore::sync_plugins_and_skills_impl(self).await
    }
    async fn install_plugin_folder(&self, path: String) -> Result<PluginOverviewData, String> {
        StorageStore::install_plugin_folder_impl(self, path).await
    }
    async fn install_plugin_git(
        &self,
        url: String,
        reference: Option<String>,
    ) -> Result<PluginOverviewData, String> {
        StorageStore::install_plugin_git_impl(self, url, reference).await
    }
    async fn register_external_plugin(&self, path: String) -> Result<PluginOverviewData, String> {
        StorageStore::register_external_plugin_impl(self, path).await
    }
    async fn set_plugin_enabled(
        &self,
        id: String,
        enabled: bool,
    ) -> Result<PluginOverviewData, String> {
        StorageStore::set_plugin_enabled_impl(self, id, enabled).await
    }
    async fn remove_plugin(&self, id: String) -> Result<PluginOverviewData, String> {
        StorageStore::remove_plugin_impl(self, id).await
    }
    async fn update_plugin_git(&self, id: String) -> Result<PluginOverviewData, String> {
        StorageStore::update_plugin_git_impl(self, id).await
    }
    async fn add_marketplace(&self, source: String) -> Result<PluginOverviewData, String> {
        StorageStore::add_marketplace_impl(self, source).await
    }
    async fn update_marketplace(&self, name: String) -> Result<PluginOverviewData, String> {
        StorageStore::update_marketplace_impl(self, name).await
    }
    async fn remove_marketplace(&self, name: String) -> Result<PluginOverviewData, String> {
        StorageStore::remove_marketplace_impl(self, name).await
    }
    async fn install_marketplace_entry(
        &self,
        marketplace_name: String,
        entry_name: String,
    ) -> Result<PluginOverviewData, String> {
        StorageStore::install_marketplace_entry_impl(self, marketplace_name, entry_name).await
    }
    async fn set_plugin_command_trust(
        &self,
        id: String,
        trust: bool,
    ) -> Result<PluginOverviewData, String> {
        StorageStore::set_plugin_command_trust_impl(self, id, trust).await
    }
    async fn apply_plugin_capability_update(
        &self,
        id: String,
    ) -> Result<PluginOverviewData, String> {
        StorageStore::apply_plugin_capability_update_impl(self, id).await
    }
    async fn render_plugin_command(&self, name: String, args: String) -> Result<String, String> {
        StorageStore::render_plugin_command_impl(self, name, args).await
    }
    async fn set_plugins_hooks_enabled(
        &self,
        enabled: bool,
    ) -> Result<tessari_chat_ui::plugin_state::PluginOverviewData, String> {
        StorageStore::set_plugins_hooks_enabled_impl(self, enabled).await?;
        StorageStore::load_plugin_overview_impl(self).await
    }

    async fn set_plugin_hook_item_enabled(
        &self,
        id: String,
        rule: String,
        enabled: bool,
    ) -> Result<PluginOverviewData, String> {
        StorageStore::set_plugin_hook_item_enabled_impl(self, id, rule, enabled).await
    }

    async fn set_all_plugin_hooks_enabled(
        &self,
        id: String,
        enabled: bool,
    ) -> Result<PluginOverviewData, String> {
        StorageStore::set_all_plugin_hooks_enabled_impl(self, id, enabled).await
    }
    async fn set_plugin_command_item_enabled(
        &self,
        id: String,
        entry: String,
        enabled: bool,
    ) -> Result<PluginOverviewData, String> {
        StorageStore::set_plugin_command_item_enabled_impl(self, id, entry, enabled).await
    }
    async fn set_plugin_mcp_item_enabled(
        &self,
        id: String,
        srv: String,
        enabled: bool,
    ) -> Result<PluginOverviewData, String> {
        StorageStore::set_plugin_mcp_item_enabled_impl(self, id, srv, enabled).await
    }
    async fn load_app_settings(&self) -> AppSettings {
        StorageStore::load_app_settings_impl(self).await
    }
    async fn save_app_settings(&self, cfg: &AppSettings) -> Result<(), String> {
        StorageStore::save_app_settings_impl(self, cfg).await
    }
    async fn models_dir_apply(&self, cand: String) -> Result<String, String> {
        StorageStore::models_dir_apply_impl(self, cand).await
    }
    async fn install_lsp_server(&self, server_id: String) -> Result<String, String> {
        self.install_lsp_server_with_deps(
            &server_id,
            tessari_chat_infrastructure::lsp::LspInstallDeps::real(),
        )
        .await
    }
    fn lsp_managed_root(&self) -> Option<std::path::PathBuf> {
        Some(tessari_chat_constants::lsp_dir::lsp_root_from_engines_root(
            self.engines_root_path(),
        ))
    }
    async fn list_engine_releases(&self) -> Result<Vec<(String, u64)>, String> {
        StorageStore::list_engine_releases_impl(self).await
    }
    async fn install_engine(&self, tag: String) -> Result<Vec<EngineItem>, String> {
        StorageStore::install_engine_impl(self, tag).await
    }
    async fn remove_engine(&self, id: String) -> Result<Vec<EngineItem>, String> {
        StorageStore::remove_engine_impl(self, id).await
    }
    async fn install_provider_engine(&self, id: String) -> Result<Vec<EngineItem>, String> {
        StorageStore::install_provider_engine_impl(self, id).await
    }
    async fn provider_latest_tag(&self, id: String) -> Result<String, String> {
        StorageStore::provider_latest_tag_impl(self, id).await
    }
    async fn install_mlx(&self) -> Result<Vec<EngineItem>, String> {
        StorageStore::install_mlx_impl(self).await
    }
    async fn install_strata_engine(&self) -> Result<String, String> {
        StorageStore::install_strata_engine_impl(self).await
    }
    async fn update_strata_engine(&self) -> Result<String, String> {
        StorageStore::update_strata_engine_impl(self).await
    }
    async fn check_strata_engine_update(
        &self,
    ) -> Result<tessari_chat_ui::strata_update::StrataUpdateCheck, String> {
        StorageStore::check_strata_engine_update_impl(self).await
    }
    async fn save_remote_engine(
        &self,
        id: String,
        url: String,
        model: String,
    ) -> Result<Vec<EngineItem>, String> {
        StorageStore::save_remote_engine_impl(self, id, url, model).await
    }
    async fn connect_remote_engine(&self, id: String) -> Result<String, String> {
        StorageStore::connect_remote_engine_impl(self, id).await
    }
    async fn load_model_settings(&self, path: String) -> Result<Option<ModelLoadSettings>, String> {
        StorageStore::load_model_settings_impl(self, path).await
    }
    async fn save_model_settings(
        &self,
        path: String,
        cfg: ModelLoadSettings,
    ) -> Result<(), String> {
        StorageStore::save_model_settings_impl(self, path, cfg).await
    }
    fn download_model(
        &self,
        repo_id: &str,
        file: String,
    ) -> futures::stream::BoxStream<'static, Result<DownloadEvent, String>> {
        StorageStore::download_model_impl(self, repo_id, file)
    }
    fn download_tessari_ai_model(
        &self,
        repo_id: &str,
        file: String,
    ) -> futures::stream::BoxStream<'static, Result<DownloadEvent, String>> {
        StorageStore::download_tessari_ai_model_impl(self, repo_id, file)
    }
    async fn q4fast_engine_status(&self) -> Result<(bool, String), String> {
        StorageStore::q4fast_status_impl(self).await
    }
    async fn install_q4fast_engine(&self) -> Result<String, String> {
        StorageStore::install_q4fast_engine_impl(self).await
    }
    async fn check_q4fast_engine_update(&self) -> Result<(bool, String, String), String> {
        StorageStore::check_q4fast_engine_update_impl(self).await
    }
    async fn basalt_engine_status(&self) -> Result<(bool, String, String), String> {
        StorageStore::basalt_status_impl(self).await
    }
    async fn install_basalt_engine(&self) -> Result<String, String> {
        StorageStore::install_basalt_engine_impl(self).await
    }
    async fn check_basalt_engine_update(&self) -> Result<(bool, String, String), String> {
        StorageStore::check_basalt_engine_update_impl(self).await
    }
    fn download_engine_pack(
        &self,
        repo_id: &str,
        files: Vec<(String, u64)>,
        dest_subdir: String,
    ) -> futures::stream::BoxStream<'static, std::result::Result<DownloadEvent, String>> {
        StorageStore::download_engine_pack_impl(self, repo_id, files, dest_subdir)
    }
    async fn load_download_history(
        &self,
    ) -> Vec<tessari_chat_ui::download_history::DownloadHistoryEntry> {
        StorageStore::load_download_history_impl(self).await
    }
    async fn save_download_history(
        &self,
        entries: Vec<tessari_chat_ui::download_history::DownloadHistoryEntry>,
        revision: u64,
    ) -> Result<(), String> {
        StorageStore::save_download_history_impl(self, entries, revision).await
    }
    async fn models_root_display(&self) -> String {
        StorageStore::models_root_display_impl(self).await
    }
    async fn load_pending_pack_ids(&self) -> Vec<String> {
        StorageStore::load_pending_pack_ids_impl(self).await
    }
    async fn save_pending_pack_ids(
        &self,
        pack_ids: Vec<String>,
        revision: u64,
    ) -> Result<(), String> {
        StorageStore::save_pending_pack_ids_impl(self, pack_ids, revision).await
    }
    async fn append_user_message(
        &self,
        chat_id: ChatId,
        content: String,
        atts: Vec<String>,
    ) -> Result<Chat, String> {
        StorageStore::append_user_message_impl(self, chat_id, content, atts).await
    }
    async fn set_project_default_dir(
        &self,
        project_id: ProjectId,
        dir: Option<String>,
    ) -> Result<tessari_chat_core::chats::ChatProject, String> {
        StorageStore::set_project_default_dir_impl(self, project_id, dir).await
    }

    async fn set_project_default_chat_mode(
        &self,
        project_id: ProjectId,
        mode: tessari_chat_core::chats::ChatMode,
    ) -> Result<tessari_chat_core::chats::ChatProject, String> {
        StorageStore::set_project_default_chat_mode_impl(self, project_id, mode).await
    }

    async fn set_chat_working_dir(&self, chat_id: ChatId, wdir: String) -> Result<Chat, String> {
        StorageStore::set_chat_working_dir_impl(self, chat_id, wdir).await
    }
    async fn set_chat_worktree_binding(
        &self,
        chat_id: ChatId,
        strat: ExecutionStrategy,
        wdir: Option<String>,
    ) -> Result<Chat, String> {
        StorageStore::set_chat_worktree_binding_impl(self, chat_id, strat, wdir).await
    }
    async fn set_chat_mode(
        &self,
        chat_id: ChatId,
        mode: tessari_chat_core::chats::ChatMode,
    ) -> Result<Chat, String> {
        StorageStore::set_chat_mode_impl(self, chat_id, mode).await
    }
    async fn set_chat_remote_target(
        &self,
        chat_id: ChatId,
        target: Option<RemoteTarget>,
    ) -> Result<Chat, String> {
        StorageStore::set_chat_remote_target_impl(self, chat_id, target).await
    }
    async fn list_ssh_hosts(&self) -> Result<Vec<SshHost>, String> {
        StorageStore::list_ssh_hosts_impl(self).await
    }
    async fn preview_ssh_config_hosts(&self) -> Result<Vec<SshConfigCandidate>, String> {
        StorageStore::preview_ssh_config_hosts_impl(self).await
    }
    async fn add_ssh_host_manual(&self, draft: SshHostDraft) -> Result<SshHost, String> {
        StorageStore::add_ssh_host_manual_impl(self, draft).await
    }
    async fn import_ssh_config_candidate(
        &self,
        cand: SshConfigCandidate,
    ) -> Result<SshHost, String> {
        StorageStore::import_ssh_config_candidate_impl(self, cand).await
    }
    async fn delete_ssh_host(&self, id: String) -> Result<(), String> {
        StorageStore::delete_ssh_host_impl(self, id).await
    }
    async fn test_ssh_host_connection(&self, id: String) -> Result<(), String> {
        StorageStore::test_ssh_host_connection_impl(self, id).await
    }
    async fn list_remote_folder_entries(
        &self,
        host_id: String,
        remote_dir: String,
    ) -> Result<Vec<String>, String> {
        StorageStore::list_remote_folder_entries_impl(self, host_id, remote_dir).await
    }
    async fn inspect_chat_git_worktree(&self, chat_id: ChatId) -> Result<bool, String> {
        StorageStore::inspect_chat_git_worktree_impl(self, chat_id).await
    }
    async fn ensure_chat_worktree(&self, chat_id: ChatId) -> Result<Chat, String> {
        StorageStore::ensure_chat_worktree_impl(self, chat_id).await
    }
    async fn engine_label(&self) -> String {
        StorageStore::engine_label_impl(self).await
    }
    async fn context_window(&self) -> Option<u64> {
        StorageStore::context_window_impl(self).await
    }
    async fn discover_models(&self) -> Result<Vec<ModelListItem>, String> {
        StorageStore::discover_models_impl(self).await
    }
    async fn delete_model(&self, path: String) -> Result<(), String> {
        StorageStore::delete_model_impl(self, path).await
    }
    async fn load_model(
        &self,
        path: String,
        preset: LoadPreset,
        ctx_t: u64,
        accel: Accelerators,
    ) -> Result<String, String> {
        StorageStore::load_model_impl(self, path, preset, ctx_t, accel).await
    }
    async fn load_model_with_engine(
        &self,
        path: String,
        preset: LoadPreset,
        ctx_t: u64,
        accel: tessari_chat_ui::views::Accelerators,
        engine_id: Option<String>,
    ) -> Result<String, String> {
        StorageStore::load_model_impl_with_engine(self, path, preset, ctx_t, accel, engine_id).await
    }
    async fn unload_model(&self) -> Result<(), String> {
        StorageStore::unload_model_impl(self).await
    }
    async fn delete_chat(&self, chat_id: ChatId) -> Result<(), String> {
        StorageStore::delete_chat_impl(self, chat_id).await
    }
    async fn compact_chat(&self, chat_id: ChatId) -> Result<bool, String> {
        StorageStore::compact_chat_impl(self, chat_id).await
    }
    async fn compact_chat_report(
        &self,
        chat_id: ChatId,
    ) -> Result<tessari_chat_ui::CompactChatReport, String> {
        StorageStore::compact_chat_report(self, chat_id).await
    }
    async fn chat_tasks(&self, chat_id: ChatId) -> Result<Vec<tessari_chat_ui::TaskItem>, String> {
        StorageStore::chat_tasks_impl(self, chat_id).await
    }
    async fn chat_terminal_lock_reason(&self, chat_id: ChatId) -> Result<Option<String>, String> {
        self.chat_terminal_overflow_lock(chat_id)
            .await
            .map(|opt| opt.map(|l| l.reason))
    }
    async fn ollama_status(&self) -> Result<(bool, bool, Vec<String>), String> {
        StorageStore::ollama_status_impl(self).await
    }
    async fn strata_status(&self) -> Result<(bool, String, String, usize), String> {
        StorageStore::strata_status_impl(self).await
    }
    async fn start_ollama(&self) -> Result<(bool, Vec<String>), String> {
        StorageStore::start_ollama_impl(self).await
    }
    async fn connect_ollama(&self) -> Result<String, String> {
        StorageStore::connect_ollama_impl(self).await
    }
    async fn event_log(&self) -> Result<Vec<String>, String> {
        StorageStore::event_log_impl(self).await
    }
    fn stream_reply(
        &self,
        chat_id: ChatId,
        content: String,
        atts: Vec<String>,
        mode: ComposerMode,
        effort: ComposerEffort,
        skill: Option<(String, String)>,
    ) -> futures::stream::BoxStream<'static, Result<StreamEvent, String>> {
        StorageStore::stream_reply_impl(self, chat_id, content, atts, mode, effort, skill)
    }
    async fn cloud_list(&self) -> Result<Vec<CloudProviderRowData>, String> {
        StorageStore::cloud_list_impl(self).await
    }
    async fn cloud_save(
        &self,
        form: CloudProviderFormDraft,
    ) -> Result<Vec<CloudProviderRowData>, String> {
        StorageStore::cloud_save_impl(self, form).await
    }
    async fn cloud_delete(&self, id: String) -> Result<Vec<CloudProviderRowData>, String> {
        StorageStore::cloud_delete_impl(self, id).await
    }
    async fn cloud_test_connection(
        &self,
        form: CloudProviderFormDraft,
    ) -> Result<CloudTestResultData, String> {
        StorageStore::cloud_test_connection_impl(self, form).await
    }
    async fn cloud_fetch_models(&self, id: String) -> Result<CloudFetchResultData, String> {
        StorageStore::cloud_fetch_models_impl(self, id).await
    }
    async fn restore_startup_engine(
        &self,
    ) -> std::result::Result<Option<(String, Option<u64>)>, String> {
        StorageStore::restore_startup_engine_impl(self).await
    }
    async fn cloud_connect(&self, id: String, model_id: String) -> Result<String, String> {
        StorageStore::cloud_connect_impl(self, id, model_id).await
    }

    fn terminal_pty_factory(
        &self,
    ) -> Option<std::sync::Arc<dyn tessari_chat_ui::terminal::port::TerminalFactory>> {
        let f: std::sync::Arc<dyn tessari_chat_ui::terminal::port::TerminalFactory> =
            std::sync::Arc::new(crate::ptybridge::InfraTerminalFactory);
        Some(f)
    }

    fn ui_panel_bridge(
        &self,
    ) -> Option<std::sync::Arc<tessari_chat_ui::uipanelbridge::UiPanelBridgeHandle>> {
        Some(self.ui_panel_bridge.clone())
    }
}
