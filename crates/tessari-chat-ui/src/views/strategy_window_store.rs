//! Test-only `ChatStore` wrapper adding scripted worktree bridge seams over `FakeStore`.

use super::models::{Accelerators, LoadPreset, ModelListItem};
use super::root::{ChatStore, DownloadEvent, StreamEvent};
use super::test_store::FakeStore;
use crate::{
    AppSettings, CatalogFileInfo, ComposerEffort, ComposerMode, EngineItem, ModelLoadSettings,
    ModelSearchItem, SkillItem,
};
use futures::stream::BoxStream;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use tessari_chat_core::chats::{Chat, ChatProject, ExecutionStrategy};
use tessari_chat_types::{ChatId, ProjectId};

type McpDisMap = std::collections::BTreeMap<String, std::collections::BTreeSet<String>>;
type StartupRestoreReply = std::sync::Mutex<Option<Result<Option<(String, Option<u64>)>, String>>>;

pub(crate) struct StrategyWindowStore {
    pub(crate) inner: FakeStore,
    pub(crate) is_git: bool,
    pub(crate) worktree_dir_ok: Option<String>,
    pub(crate) ensure_error: Option<String>,
    pub(crate) ensure_calls: Arc<AtomicUsize>,
    pub(crate) startup_restore_calls: Arc<AtomicUsize>,
    pub(crate) startup_restore_reply: StartupRestoreReply,
    pub(crate) startup_restored_label: std::sync::Mutex<Option<String>>,
    pub(crate) startup_restored_window: std::sync::Mutex<Option<Option<u64>>>,
    pub(crate) compact_reply: std::sync::Mutex<Option<Result<bool, String>>>,
    pub(crate) chat_modes: std::sync::Mutex<Vec<(ChatId, tessari_chat_core::chats::ChatMode)>>,
}

impl StrategyWindowStore {
    pub(crate) fn new(
        chat: Chat,
        is_git: bool,
        worktree_dir_ok: Option<String>,
        ensure_error: Option<String>,
    ) -> Self {
        Self {
            inner: FakeStore {
                chats: vec![chat],
                ..Default::default()
            },
            is_git,
            worktree_dir_ok,
            ensure_error,
            ensure_calls: Arc::new(AtomicUsize::new(0)),
            startup_restore_calls: Arc::new(AtomicUsize::new(0)),
            startup_restore_reply: std::sync::Mutex::new(None),
            startup_restored_label: std::sync::Mutex::new(None),
            startup_restored_window: std::sync::Mutex::new(None),
            compact_reply: std::sync::Mutex::new(None),
            chat_modes: std::sync::Mutex::new(Vec::new()),
        }
    }

    pub(crate) fn ensure_count(&self) -> usize {
        self.ensure_calls.load(Ordering::SeqCst)
    }

    pub(crate) fn chat_mode_calls(&self) -> Vec<(ChatId, tessari_chat_core::chats::ChatMode)> {
        self.chat_modes
            .lock()
            .map(|v| v.clone())
            .unwrap_or_default()
    }

    fn scripted_chat(&self, chat_id: ChatId) -> Option<Chat> {
        self.inner.chats.iter().find(|c| c.id() == chat_id).cloned()
    }
}

#[async_trait::async_trait]
impl ChatStore for StrategyWindowStore {
    async fn load_chats(&self) -> Result<Vec<Chat>, String> {
        self.inner.load_chats().await
    }
    async fn create_chat(&self, project_id: Option<ProjectId>) -> Result<Chat, String> {
        self.inner.create_chat(project_id).await
    }
    async fn rename_chat(&self, chat_id: ChatId, title: String) -> Result<Chat, String> {
        self.inner.rename_chat(chat_id, title).await
    }
    async fn load_projects(&self) -> Result<Vec<ChatProject>, String> {
        self.inner.load_projects().await
    }
    async fn create_project(&self, name: String) -> Result<ChatProject, String> {
        self.inner.create_project(name).await
    }
    async fn rename_project(
        &self,
        project_id: ProjectId,
        name: String,
    ) -> Result<ChatProject, String> {
        self.inner.rename_project(project_id, name).await
    }
    async fn delete_project(&self, project_id: ProjectId) -> Result<(), String> {
        self.inner.delete_project(project_id).await
    }
    async fn search_catalog(&self, query: &str) -> Result<Vec<ModelSearchItem>, String> {
        self.inner.search_catalog(query).await
    }
    async fn catalog_files(&self, repo_id: &str) -> Result<Vec<CatalogFileInfo>, String> {
        self.inner.catalog_files(repo_id).await
    }
    fn download_model(
        &self,
        repo_id: &str,
        file: String,
    ) -> BoxStream<'static, Result<DownloadEvent, String>> {
        self.inner.download_model(repo_id, file)
    }
    fn cancel_reply(&self) {
        self.inner.cancel_reply()
    }
    async fn resolve_user_question(&self, answers: Vec<crate::UserQuestionAnswer>) {
        self.inner.resolve_user_question(answers).await
    }
    async fn resolve_tool_approval(&self, allowed: bool, remember_for_chat: bool) {
        self.inner
            .resolve_tool_approval(allowed, remember_for_chat)
            .await
    }
    async fn load_skills(&self) -> Result<Vec<SkillItem>, String> {
        self.inner.load_skills().await
    }
    async fn refresh_skills(&self) -> Result<Vec<SkillItem>, String> {
        self.inner.refresh_skills().await
    }
    async fn import_skill(&self, file: String) -> Result<Vec<SkillItem>, String> {
        self.inner.import_skill(file).await
    }
    async fn register_custom_skill(&self, folder: String) -> Result<Vec<SkillItem>, String> {
        self.inner.register_custom_skill(folder).await
    }
    async fn set_skill_enabled(&self, id: String, enabled: bool) -> Result<Vec<SkillItem>, String> {
        self.inner.set_skill_enabled(id, enabled).await
    }
    async fn load_engines(&self) -> Result<Vec<EngineItem>, String> {
        self.inner.load_engines().await
    }
    async fn load_app_settings(&self) -> AppSettings {
        self.inner.load_app_settings().await
    }
    async fn save_app_settings(&self, settings: &AppSettings) -> Result<(), String> {
        self.inner.save_app_settings(settings).await
    }
    async fn models_dir_apply(&self, candidate: String) -> Result<String, String> {
        self.inner.models_dir_apply(candidate).await
    }
    async fn list_engine_releases(&self) -> Result<Vec<(String, u64)>, String> {
        self.inner.list_engine_releases().await
    }
    async fn install_engine(&self, tag: String) -> Result<Vec<EngineItem>, String> {
        self.inner.install_engine(tag).await
    }
    async fn remove_engine(&self, id: String) -> Result<Vec<EngineItem>, String> {
        self.inner.remove_engine(id).await
    }
    async fn install_provider_engine(&self, id: String) -> Result<Vec<EngineItem>, String> {
        self.inner.install_provider_engine(id).await
    }
    async fn provider_latest_tag(&self, id: String) -> Result<String, String> {
        self.inner.provider_latest_tag(id).await
    }
    async fn install_mlx(&self) -> Result<Vec<EngineItem>, String> {
        self.inner.install_mlx().await
    }
    async fn install_strata_engine(&self) -> Result<String, String> {
        self.inner.install_strata_engine().await
    }
    async fn update_strata_engine(&self) -> Result<String, String> {
        self.inner.update_strata_engine().await
    }
    async fn check_strata_engine_update(
        &self,
    ) -> Result<crate::strata_update::StrataUpdateCheck, String> {
        self.inner.check_strata_engine_update().await
    }
    async fn ollama_status(&self) -> Result<(bool, bool, Vec<String>), String> {
        self.inner.ollama_status().await
    }
    async fn strata_status(&self) -> Result<(bool, String, String, usize), String> {
        self.inner.strata_status().await
    }
    async fn start_ollama(&self) -> Result<(bool, Vec<String>), String> {
        self.inner.start_ollama().await
    }
    async fn connect_ollama(&self) -> Result<String, String> {
        self.inner.connect_ollama().await
    }
    async fn event_log(&self) -> Result<Vec<String>, String> {
        self.inner.event_log().await
    }
    async fn save_remote_engine(
        &self,
        id: String,
        url: String,
        model: String,
    ) -> Result<Vec<EngineItem>, String> {
        self.inner.save_remote_engine(id, url, model).await
    }
    async fn connect_remote_engine(&self, id: String) -> Result<String, String> {
        self.inner.connect_remote_engine(id).await
    }
    async fn load_model_settings(&self, path: String) -> Result<Option<ModelLoadSettings>, String> {
        self.inner.load_model_settings(path).await
    }
    async fn save_model_settings(
        &self,
        path: String,
        settings: ModelLoadSettings,
    ) -> Result<(), String> {
        self.inner.save_model_settings(path, settings).await
    }
    async fn append_user_message(
        &self,
        chat_id: ChatId,
        content: String,
        attachments: Vec<String>,
    ) -> Result<Chat, String> {
        self.inner
            .append_user_message(chat_id, content, attachments)
            .await
    }
    async fn set_chat_working_dir(
        &self,
        chat_id: ChatId,
        working_dir: String,
    ) -> Result<Chat, String> {
        self.inner.set_chat_working_dir(chat_id, working_dir).await
    }
    async fn restore_startup_engine(&self) -> Result<Option<(String, Option<u64>)>, String> {
        self.startup_restore_calls.fetch_add(1, Ordering::SeqCst);
        self.startup_restore_reply
            .lock()
            .ok()
            .and_then(|guard| guard.clone())
            .unwrap_or(Ok(None))
    }
    async fn engine_label(&self) -> String {
        if let Ok(guard) = self.startup_restored_label.lock() {
            if let Some(label) = guard.as_ref() {
                return label.clone();
            }
        }
        self.inner.engine_label().await
    }
    async fn context_window(&self) -> Option<u64> {
        if let Ok(guard) = self.startup_restored_window.lock() {
            if let Some(win) = guard.as_ref() {
                return *win;
            }
        }
        self.inner.context_window().await
    }
    async fn discover_models(&self) -> Result<Vec<ModelListItem>, String> {
        self.inner.discover_models().await
    }
    async fn delete_model(&self, path: String) -> Result<(), String> {
        self.inner.delete_model(path).await
    }
    async fn load_model(
        &self,
        path: String,
        preset: LoadPreset,
        context_tokens: u64,
        accelerators: Accelerators,
    ) -> Result<String, String> {
        self.inner
            .load_model(path, preset, context_tokens, accelerators)
            .await
    }
    async fn load_model_with_engine(
        &self,
        path: String,
        preset: LoadPreset,
        context_tokens: u64,
        accelerators: Accelerators,
        engine_id: Option<String>,
    ) -> Result<String, String> {
        self.inner
            .load_model_with_engine(path, preset, context_tokens, accelerators, engine_id)
            .await
    }
    async fn unload_model(&self) -> Result<(), String> {
        self.inner.unload_model().await
    }
    async fn delete_chat(&self, chat_id: ChatId) -> Result<(), String> {
        self.inner.delete_chat(chat_id).await
    }
    async fn compact_chat(&self, chat_id: ChatId) -> Result<bool, String> {
        if let Ok(mut guard) = self.compact_reply.lock() {
            if let Some(reply) = guard.take() {
                return reply;
            }
        }
        self.inner.compact_chat(chat_id).await
    }
    fn stream_reply(
        &self,
        chat_id: ChatId,
        content: String,
        attachments: Vec<String>,
        mode: ComposerMode,
        effort: ComposerEffort,
        skill: Option<(String, String)>,
    ) -> BoxStream<'static, Result<StreamEvent, String>> {
        self.inner
            .stream_reply(chat_id, content, attachments, mode, effort, skill)
    }
    async fn skill_markdown(&self, name: String) -> Result<(String, String), String> {
        self.inner.skill_markdown(name).await
    }
    async fn mcp_list(&self) -> Result<Vec<crate::mcp_state::McpServerRowData>, String> {
        self.inner.mcp_list().await
    }

    async fn connect_enabled_mcp(&self) -> std::result::Result<(), String> {
        self.inner.connect_enabled_mcp().await
    }
    async fn mcp_save(
        &self,
        form: crate::mcp_state::McpFormDraft,
    ) -> Result<Vec<crate::mcp_state::McpServerRowData>, String> {
        self.inner.mcp_save(form).await
    }
    async fn mcp_delete(
        &self,
        server_id: String,
    ) -> Result<Vec<crate::mcp_state::McpServerRowData>, String> {
        self.inner.mcp_delete(server_id).await
    }
    async fn mcp_import_json(
        &self,
        text: String,
    ) -> Result<Vec<crate::mcp_state::McpServerRowData>, String> {
        self.inner.mcp_import_json(text).await
    }
    async fn mcp_set_enabled(
        &self,
        server_id: String,
        enabled: bool,
    ) -> Result<Vec<crate::mcp_state::McpServerRowData>, String> {
        self.inner.mcp_set_enabled(server_id, enabled).await
    }
    async fn mcp_cached_tool_names(&self, server_id: String) -> Result<Vec<String>, String> {
        self.inner.mcp_cached_tool_names(server_id).await
    }
    async fn mcp_disabled_tools_map(&self) -> Result<McpDisMap, String> {
        self.inner.mcp_disabled_tools_map().await
    }
    async fn mcp_set_tool_enabled(
        &self,
        server_id: String,
        tool_name: String,
        enabled: bool,
    ) -> Result<McpDisMap, String> {
        self.inner
            .mcp_set_tool_enabled(server_id, tool_name, enabled)
            .await
    }
    async fn mcp_test(
        &self,
        target: crate::mcp_state::McpTestTarget,
    ) -> Result<crate::mcp_state::McpTestReport, String> {
        self.inner.mcp_test(target).await
    }
    async fn inject_skill(
        &self,
        chat_id: ChatId,
        name: String,
        content: String,
    ) -> Result<Chat, String> {
        self.inner.inject_skill(chat_id, name, content).await
    }
    async fn cloud_list(&self) -> Result<Vec<crate::cloud_state::CloudProviderRowData>, String> {
        self.inner.cloud_list().await
    }
    async fn cloud_save(
        &self,
        f: crate::cloud_state::CloudProviderFormDraft,
    ) -> Result<Vec<crate::cloud_state::CloudProviderRowData>, String> {
        self.inner.cloud_save(f).await
    }
    async fn cloud_delete(
        &self,
        id: String,
    ) -> Result<Vec<crate::cloud_state::CloudProviderRowData>, String> {
        self.inner.cloud_delete(id).await
    }
    async fn cloud_test_connection(
        &self,
        f: crate::cloud_state::CloudProviderFormDraft,
    ) -> Result<crate::cloud_state::CloudTestResultData, String> {
        self.inner.cloud_test_connection(f).await
    }
    async fn cloud_fetch_models(
        &self,
        id: String,
    ) -> Result<crate::cloud_state::CloudFetchResultData, String> {
        self.inner.cloud_fetch_models(id).await
    }
    async fn cloud_connect(&self, id: String, m: String) -> Result<String, String> {
        self.inner.cloud_connect(id, m).await
    }

    async fn set_chat_mode(
        &self,
        chat_id: ChatId,
        mode: tessari_chat_core::chats::ChatMode,
    ) -> std::result::Result<Chat, String> {
        if let Ok(mut log) = self.chat_modes.lock() {
            log.push((chat_id, mode));
        }
        let mut chat = self
            .scripted_chat(chat_id)
            .ok_or_else(|| "chat not found in wrapper".to_string())?;
        chat.set_chat_mode(mode);
        Ok(chat)
    }

    async fn set_chat_worktree_binding(
        &self,
        chat_id: ChatId,
        strategy: ExecutionStrategy,
        worktree_dir: Option<String>,
    ) -> std::result::Result<Chat, String> {
        let mut chat = self
            .scripted_chat(chat_id)
            .ok_or_else(|| "chat not found in wrapper".to_string())?;
        chat.set_worktree_binding(strategy, worktree_dir);
        Ok(chat)
    }

    async fn inspect_chat_git_worktree(
        &self,
        _chat_id: ChatId,
    ) -> std::result::Result<bool, String> {
        Ok(self.is_git)
    }

    async fn ensure_chat_worktree(&self, chat_id: ChatId) -> std::result::Result<Chat, String> {
        self.ensure_calls.fetch_add(1, Ordering::SeqCst);
        if let Some(err) = &self.ensure_error {
            return Err(err.clone());
        }
        if let Some(dir) = &self.worktree_dir_ok {
            return self
                .set_chat_worktree_binding(chat_id, ExecutionStrategy::Worktree, Some(dir.clone()))
                .await;
        }
        Err("scripted worktree outcome missing".to_string())
    }
}
