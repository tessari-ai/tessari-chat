//! Test-only `ChatStore` wrapper with scripted SSH registry, config and transport seams.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Mutex;

use futures::stream::BoxStream;
use tessari_chat_core::chats::{Chat, ChatProject};
use tessari_chat_types::{
    ChatId, ProjectId, RemoteTarget, SshConfigCandidate, SshHost, SshHostDraft,
};

use super::models::{Accelerators, LoadPreset, ModelListItem};
use super::root::{ChatStore, DownloadEvent, StreamEvent};
use super::test_store::FakeStore;
use crate::{
    AppSettings, CatalogFileInfo, ComposerEffort, ComposerMode, EngineItem, ModelLoadSettings,
    ModelSearchItem, SkillItem,
};

type McpDisMap = std::collections::BTreeMap<String, std::collections::BTreeSet<String>>;

pub(crate) struct SshWindowStore {
    pub(crate) inner: FakeStore,
    pub(crate) hosts: Mutex<Vec<SshHost>>,
    pub(crate) candidates: Vec<SshConfigCandidate>,
    pub(crate) remote_entries: Vec<String>,
    pub(crate) probe_fail: AtomicBool,
    pub(crate) manual_save_calls: AtomicUsize,
    pub(crate) import_calls: AtomicUsize,
    pub(crate) delete_calls: AtomicUsize,
    pub(crate) remote_set_calls: AtomicUsize,
    pub(crate) list_remote_calls: AtomicUsize,
    pub(crate) next_host_seq: AtomicUsize,
    pub(crate) remote_saved: Mutex<Vec<Option<RemoteTarget>>>,
    pub(crate) last_remote_dir_query: Mutex<Option<(String, String)>>,
    chats_cache: Mutex<Vec<Chat>>,
}

impl SshWindowStore {
    pub(crate) fn new(
        chat: Chat,
        hosts: Vec<SshHost>,
        candidates: Vec<SshConfigCandidate>,
    ) -> Self {
        Self {
            inner: FakeStore {
                chats: vec![chat.clone()],
                ..Default::default()
            },
            chats_cache: Mutex::new(vec![chat]),
            hosts: Mutex::new(hosts),
            candidates,
            remote_entries: vec!["src".to_string(), "docs".to_string()],
            probe_fail: AtomicBool::new(false),
            manual_save_calls: AtomicUsize::new(0),
            import_calls: AtomicUsize::new(0),
            delete_calls: AtomicUsize::new(0),
            remote_set_calls: AtomicUsize::new(0),
            list_remote_calls: AtomicUsize::new(0),
            next_host_seq: AtomicUsize::new(100),
            remote_saved: Mutex::new(Vec::new()),
            last_remote_dir_query: Mutex::new(None),
        }
    }

    pub(crate) fn host_count(&self) -> usize {
        self.hosts.lock().map(|h| h.len()).unwrap_or_default()
    }

    pub(crate) fn import_count(&self) -> usize {
        self.import_calls.load(Ordering::SeqCst)
    }

    pub(crate) fn manual_count(&self) -> usize {
        self.manual_save_calls.load(Ordering::SeqCst)
    }

    pub(crate) fn delete_count(&self) -> usize {
        self.delete_calls.load(Ordering::SeqCst)
    }

    pub(crate) fn remote_set_count(&self) -> usize {
        self.remote_set_calls.load(Ordering::SeqCst)
    }

    pub(crate) fn list_remote_count(&self) -> usize {
        self.list_remote_calls.load(Ordering::SeqCst)
    }

    pub(crate) fn remote_saved_targets(&self) -> Vec<Option<RemoteTarget>> {
        self.remote_saved
            .lock()
            .map(|r| r.clone())
            .unwrap_or_default()
    }

    async fn insert_validated(
        &self,
        draft: SshHostDraft,
        from_config: bool,
    ) -> Result<SshHost, String> {
        let mut d = draft;
        d.added_from_config = from_config;
        tessari_chat_types::validate_ssh_host_draft(&d).map_err(|e| e.to_string())?;
        let mut hosts = self.hosts.lock().map_err(|_| "lock poisoned".to_string())?;
        if hosts.iter().any(|h| h.name.eq_ignore_ascii_case(&d.name)) {
            return Err("ssh host name already exists".to_string());
        }
        let seq = self.next_host_seq.fetch_add(1, Ordering::SeqCst) + 1;
        let host = SshHost {
            id: format!("00000000-0000-4000-8000-{seq:012}"),
            name: d.name,
            hostname: d.hostname,
            port: d.port,
            username: d.username,
            identity_file: d.identity_file,
            added_from_config: from_config,
        };
        hosts.push(host.clone());
        Ok(host)
    }
}

#[async_trait::async_trait]
impl ChatStore for SshWindowStore {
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
    async fn engine_label(&self) -> String {
        self.inner.engine_label().await
    }
    async fn context_window(&self) -> Option<u64> {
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
    async fn set_chat_remote_target(
        &self,
        chat_id: ChatId,
        target: Option<RemoteTarget>,
    ) -> Result<Chat, String> {
        self.remote_set_calls.fetch_add(1, Ordering::SeqCst);
        if let Ok(mut saved) = self.remote_saved.lock() {
            saved.push(target.clone());
        }
        let mut c = {
            let cache = self
                .chats_cache
                .lock()
                .map_err(|_| "lock poisoned".to_string())?;
            cache
                .iter()
                .find(|x| x.id() == chat_id)
                .cloned()
                .or_else(|| self.inner.chats.iter().find(|x| x.id() == chat_id).cloned())
                .ok_or_else(|| "chat not found".to_string())?
        };
        c.set_remote_target(target);
        if let Ok(mut cache) = self.chats_cache.lock() {
            if let Some(slot) = cache.iter_mut().find(|x| x.id() == chat_id) {
                *slot = c.clone();
            } else {
                cache.push(c.clone());
            }
        }
        Ok(c)
    }

    async fn list_ssh_hosts(&self) -> Result<Vec<SshHost>, String> {
        Ok(self.hosts.lock().map(|h| h.clone()).unwrap_or_default())
    }

    async fn preview_ssh_config_hosts(&self) -> Result<Vec<SshConfigCandidate>, String> {
        Ok(self.candidates.clone())
    }

    async fn add_ssh_host_manual(&self, draft: SshHostDraft) -> Result<SshHost, String> {
        self.manual_save_calls.fetch_add(1, Ordering::SeqCst);
        self.insert_validated(draft, false).await
    }

    async fn import_ssh_config_candidate(
        &self,
        candidate: SshConfigCandidate,
    ) -> Result<SshHost, String> {
        self.import_calls.fetch_add(1, Ordering::SeqCst);
        self.insert_validated(candidate.to_draft(), true).await
    }

    async fn delete_ssh_host(&self, id: String) -> Result<(), String> {
        self.delete_calls.fetch_add(1, Ordering::SeqCst);
        if let Ok(mut hosts) = self.hosts.lock() {
            hosts.retain(|h| h.id != id);
        }
        Ok(())
    }

    async fn test_ssh_host_connection(&self, _id: String) -> Result<(), String> {
        if self.probe_fail.load(Ordering::SeqCst) {
            Err("Permission denied (publickey)".to_string())
        } else {
            Ok(())
        }
    }

    async fn list_remote_folder_entries(
        &self,
        host_id: String,
        remote_dir: String,
    ) -> Result<Vec<String>, String> {
        self.list_remote_calls.fetch_add(1, Ordering::SeqCst);
        if let Ok(mut last) = self.last_remote_dir_query.lock() {
            *last = Some((host_id, remote_dir.clone()));
        }
        if !remote_dir.starts_with('/') {
            return Err("remote_dir must be absolute".to_string());
        }
        Ok(self.remote_entries.clone())
    }
}
