//! Test-only scripted pack download store wrapper (`#[cfg(test)]` only; wraps FakeStore).

use std::collections::VecDeque;
use std::sync::atomic::AtomicUsize;
use std::sync::Mutex;

use futures::stream::BoxStream;

use super::pack_test_store_logic::{PackScript, Res};
use super::*;
use crate::app::{
    CatalogFileInfo, ComposerEffort, ComposerMode, EngineItem, ModelLoadSettings, ModelSearchItem,
    SkillItem,
};
use crate::app_settings::AppSettings;
use crate::download_history::DownloadHistoryEntry;

pub(crate) struct PackScriptStore {
    pub(crate) inner: crate::views::test_store::FakeStore,
    pub(crate) scripts: Mutex<VecDeque<PackScript>>,
    pub(crate) pack_calls: AtomicUsize,
    pub(crate) saved_packs: Mutex<Vec<Vec<String>>>,
    pub(crate) pending_ids: Mutex<Vec<String>>,
    pub(crate) stream_drops: std::sync::Arc<AtomicUsize>,
    pub(crate) last_pack_files: Mutex<Vec<Vec<(String, u64)>>>,
    pub(crate) history_entries: Mutex<Vec<DownloadHistoryEntry>>,
    pub(crate) saved_history: Mutex<Vec<Vec<DownloadHistoryEntry>>>,
}

#[async_trait::async_trait]
impl ChatStore for PackScriptStore {
    fn download_engine_pack(
        &self,
        repo_id: &str,
        files: Vec<(String, u64)>,
        dest_subdir: String,
    ) -> BoxStream<'static, Res<DownloadEvent>> {
        let _ = (repo_id, dest_subdir);
        self.pack_stream_inner(files)
    }
    async fn load_pending_pack_ids(&self) -> Vec<String> {
        self.pending_ids
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default()
    }
    async fn save_pending_pack_ids(&self, pack_ids: Vec<String>, revision: u64) -> Res<()> {
        let _ = revision;
        self.save_packs_inner(pack_ids)
    }
    async fn load_download_history(&self) -> Vec<DownloadHistoryEntry> {
        self.db_history()
    }
    async fn save_download_history(
        &self,
        entries: Vec<DownloadHistoryEntry>,
        revision: u64,
    ) -> Res<()> {
        let _ = revision;
        self.save_history_inner(entries)
    }
    async fn models_root_display(&self) -> String {
        "/tmp/test-models".to_string()
    }
    async fn load_chats(&self) -> Res<Vec<Chat>> {
        self.inner.load_chats().await
    }
    async fn create_chat(&self, project_id: Option<ProjectId>) -> Res<Chat> {
        self.inner.create_chat(project_id).await
    }
    async fn rename_chat(&self, chat_id: ChatId, title: String) -> Res<Chat> {
        self.inner.rename_chat(chat_id, title).await
    }
    async fn load_projects(&self) -> Res<Vec<ChatProject>> {
        self.inner.load_projects().await
    }
    async fn create_project(&self, name: String) -> Res<ChatProject> {
        self.inner.create_project(name).await
    }
    async fn rename_project(&self, project_id: ProjectId, name: String) -> Res<ChatProject> {
        self.inner.rename_project(project_id, name).await
    }
    async fn delete_project(&self, project_id: ProjectId) -> Res<()> {
        self.inner.delete_project(project_id).await
    }
    async fn search_catalog(&self, query: &str) -> Res<Vec<ModelSearchItem>> {
        self.inner.search_catalog(query).await
    }
    async fn catalog_files(&self, repo_id: &str) -> Res<Vec<CatalogFileInfo>> {
        self.inner.catalog_files(repo_id).await
    }
    async fn resolve_tool_approval(&self, allowed: bool, remember_for_chat: bool) -> () {
        self.inner
            .resolve_tool_approval(allowed, remember_for_chat)
            .await
    }
    async fn load_skills(&self) -> Res<Vec<SkillItem>> {
        self.inner.load_skills().await
    }
    async fn refresh_skills(&self) -> Res<Vec<SkillItem>> {
        self.inner.refresh_skills().await
    }
    async fn import_skill(&self, file: String) -> Res<Vec<SkillItem>> {
        self.inner.import_skill(file).await
    }
    async fn register_custom_skill(&self, folder: String) -> Res<Vec<SkillItem>> {
        self.inner.register_custom_skill(folder).await
    }
    async fn load_engines(&self) -> Res<Vec<EngineItem>> {
        self.inner.load_engines().await
    }
    async fn load_app_settings(&self) -> AppSettings {
        self.inner.load_app_settings().await
    }
    async fn save_app_settings(&self, settings: &AppSettings) -> Res<()> {
        self.inner.save_app_settings(settings).await
    }
    async fn list_engine_releases(&self) -> Res<Vec<(String, u64)>> {
        self.inner.list_engine_releases().await
    }
    async fn install_engine(&self, tag: String) -> Res<Vec<EngineItem>> {
        self.inner.install_engine(tag).await
    }
    async fn remove_engine(&self, id: String) -> Res<Vec<EngineItem>> {
        self.inner.remove_engine(id).await
    }
    async fn install_provider_engine(&self, id: String) -> Res<Vec<EngineItem>> {
        self.inner.install_provider_engine(id).await
    }
    async fn provider_latest_tag(&self, id: String) -> Res<String> {
        self.inner.provider_latest_tag(id).await
    }
    async fn install_mlx(&self) -> Res<Vec<EngineItem>> {
        self.inner.install_mlx().await
    }
    async fn ollama_status(&self) -> Res<(bool, bool, Vec<String>)> {
        self.inner.ollama_status().await
    }
    async fn strata_status(&self) -> Res<(bool, String, String, usize)> {
        self.inner.strata_status().await
    }
    async fn start_ollama(&self) -> Res<(bool, Vec<String>)> {
        self.inner.start_ollama().await
    }
    async fn connect_ollama(&self) -> Res<String> {
        self.inner.connect_ollama().await
    }
    async fn event_log(&self) -> Res<Vec<String>> {
        self.inner.event_log().await
    }
    async fn save_remote_engine(
        &self,
        id: String,
        url: String,
        model: String,
    ) -> Res<Vec<EngineItem>> {
        self.inner.save_remote_engine(id, url, model).await
    }
    async fn connect_remote_engine(&self, id: String) -> Res<String> {
        self.inner.connect_remote_engine(id).await
    }
    async fn load_model_settings(&self, path: String) -> Res<Option<ModelLoadSettings>> {
        self.inner.load_model_settings(path).await
    }
    async fn save_model_settings(&self, path: String, settings: ModelLoadSettings) -> Res<()> {
        self.inner.save_model_settings(path, settings).await
    }
    async fn append_user_message(
        &self,
        chat_id: ChatId,
        content: String,
        attachments: Vec<String>,
    ) -> Res<Chat> {
        self.inner
            .append_user_message(chat_id, content, attachments)
            .await
    }
    async fn set_chat_working_dir(&self, chat_id: ChatId, working_dir: String) -> Res<Chat> {
        self.inner.set_chat_working_dir(chat_id, working_dir).await
    }
    async fn engine_label(&self) -> String {
        self.inner.engine_label().await
    }
    async fn context_window(&self) -> Option<u64> {
        self.inner.context_window().await
    }
    async fn discover_models(&self) -> Res<Vec<ModelListItem>> {
        self.inner.discover_models().await
    }
    async fn delete_model(&self, path: String) -> Res<()> {
        self.inner.delete_model(path).await
    }
    async fn load_model(
        &self,
        path: String,
        preset: LoadPreset,
        context_tokens: u64,
        accelerators: Accelerators,
    ) -> Res<String> {
        self.inner
            .load_model(path, preset, context_tokens, accelerators)
            .await
    }
    async fn unload_model(&self) -> Res<()> {
        self.inner.unload_model().await
    }
    async fn delete_chat(&self, chat_id: ChatId) -> Res<()> {
        self.inner.delete_chat(chat_id).await
    }
    async fn compact_chat(&self, chat_id: ChatId) -> Res<bool> {
        self.inner.compact_chat(chat_id).await
    }
    async fn skill_markdown(&self, name: String) -> Res<(String, String)> {
        self.inner.skill_markdown(name).await
    }
    async fn inject_skill(&self, chat_id: ChatId, name: String, content: String) -> Res<Chat> {
        self.inner.inject_skill(chat_id, name, content).await
    }
    fn download_model(
        &self,
        repo_id: &str,
        file: String,
    ) -> BoxStream<'static, Res<DownloadEvent>> {
        self.inner.download_model(repo_id, file)
    }
    fn cancel_reply(&self) {
        self.inner.cancel_reply()
    }
    fn stream_reply(
        &self,
        chat_id: ChatId,
        content: String,
        attachments: Vec<String>,
        mode: ComposerMode,
        effort: ComposerEffort,
        skill: Option<(String, String)>,
    ) -> futures::stream::BoxStream<'static, Res<StreamEvent>> {
        self.inner
            .stream_reply(chat_id, content, attachments, mode, effort, skill)
    }
}
