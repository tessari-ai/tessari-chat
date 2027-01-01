//! Test-only `ChatStore` wrapper with manually gated reply streams.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use futures::channel::mpsc;
use futures::stream::BoxStream;
use tessari_chat_core::chats::{Chat, ChatProject};
use tessari_chat_types::{ChatId, ProjectId};

use super::models::{Accelerators, LoadPreset, ModelListItem};
use super::root::{ChatStore, DownloadEvent, StreamEvent};
use super::test_store::FakeStore;
use crate::{
    AppSettings, CatalogFileInfo, ComposerEffort, ComposerMode, EngineItem, ModelLoadSettings,
    ModelSearchItem, SkillItem,
};

type McpDisMap = std::collections::BTreeMap<String, std::collections::BTreeSet<String>>;

type GateSender = mpsc::UnboundedSender<std::result::Result<StreamEvent, String>>;
type GateList = Arc<Mutex<Vec<Option<GateSender>>>>;
type SkillArgLog = Arc<Mutex<Vec<Option<(String, String)>>>>;
type ProjectDefaultDirCalls = Arc<Mutex<Vec<(ProjectId, Option<String>)>>>;
type ProjectDefaultModeCalls = Arc<Mutex<Vec<(ProjectId, tessari_chat_core::chats::ChatMode)>>>;

type TestQueueKvMap =
    std::sync::Arc<Mutex<std::collections::BTreeMap<String, crate::send_queue::QueueChatSnapshot>>>;
type TestTaskKvMap =
    std::sync::Arc<Mutex<std::collections::BTreeMap<ChatId, (u64, Vec<crate::TaskItem>)>>>;

pub(crate) struct QueueWindowStore {
    pub(crate) inner: FakeStore,
    pub(crate) sent: Arc<Mutex<Vec<(ChatId, String)>>>,
    pub(crate) skill_args_log: SkillArgLog,
    pub(crate) plugin_render_calls: Arc<Mutex<Vec<(String, String)>>>,
    pub(crate) plugin_render_error: Mutex<Option<String>>,
    pub(crate) senders: GateList,
    pub(crate) cancel_calls: Arc<Mutex<usize>>,
    pub(crate) close_on_cancel: AtomicBool,
    pub(crate) compact_error: Mutex<Option<String>>,
    pub(crate) project_default_dir_calls: ProjectDefaultDirCalls,
    pub(crate) project_default_mode_calls: ProjectDefaultModeCalls,
    pub(crate) project_rows: Mutex<Vec<ChatProject>>,
    pub(crate) terminal_lock_reason: Mutex<Option<String>>,
    pub(crate) test_queue_kv: TestQueueKvMap,
    pub(crate) test_task_kv: TestTaskKvMap,
    pub(crate) task_load_calls: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    pub(crate) forked_chats: Mutex<Vec<Chat>>,
    pub(crate) queue_load_gates:
        Mutex<std::collections::BTreeMap<String, futures::channel::oneshot::Receiver<()>>>,
}

impl QueueWindowStore {
    pub(crate) fn new(chat: Chat) -> Self {
        Self {
            inner: FakeStore {
                chats: vec![chat],
                ..Default::default()
            },
            sent: Arc::new(Mutex::new(Vec::new())),
            skill_args_log: Arc::new(Mutex::new(Vec::new())),
            plugin_render_calls: Arc::new(Mutex::new(Vec::new())),
            plugin_render_error: Mutex::new(None),
            senders: Arc::new(Mutex::new(Vec::new())),
            cancel_calls: Arc::new(Mutex::new(0)),
            close_on_cancel: AtomicBool::new(true),
            compact_error: Mutex::new(None),
            project_default_dir_calls: Arc::new(Mutex::new(Vec::new())),
            project_default_mode_calls: Arc::new(Mutex::new(Vec::new())),
            project_rows: Mutex::new(Vec::new()),
            terminal_lock_reason: Mutex::new(None),
            test_queue_kv: std::sync::Arc::new(Mutex::new(std::collections::BTreeMap::new())),
            test_task_kv: std::sync::Arc::new(Mutex::new(std::collections::BTreeMap::new())),
            task_load_calls: std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            forked_chats: Mutex::new(Vec::new()),
            queue_load_gates: Mutex::new(std::collections::BTreeMap::new()),
        }
    }

    pub(crate) fn sent_log(&self) -> Vec<(ChatId, String)> {
        self.sent.lock().map(|s| s.clone()).unwrap_or_default()
    }

    pub(crate) fn skill_args_snapshot(&self) -> Vec<Option<(String, String)>> {
        self.skill_args_log
            .lock()
            .map(|s| s.clone())
            .unwrap_or_default()
    }

    pub(crate) fn plugin_render_log(&self) -> Vec<(String, String)> {
        self.plugin_render_calls
            .lock()
            .map(|s| s.clone())
            .unwrap_or_default()
    }

    pub(crate) fn cancel_count(&self) -> usize {
        self.cancel_calls.lock().map(|c| *c).unwrap_or(0)
    }

    pub(crate) fn close_turn(&self, index: usize, token: &str) {
        if let Ok(mut list) = self.senders.lock() {
            if let Some(slot) = list.get_mut(index) {
                if let Some(tx) = slot.take() {
                    let _ = tx.unbounded_send(Ok(StreamEvent::Token(token.to_string())));
                    drop(tx);
                }
            }
        }
    }

    pub(crate) fn fail_turn(&self, index: usize, message: &str) {
        if let Ok(mut list) = self.senders.lock() {
            if let Some(slot) = list.get_mut(index) {
                if let Some(tx) = slot.take() {
                    let _ = tx.unbounded_send(Err(message.to_string()));
                    drop(tx);
                }
            }
        }
    }

    pub(crate) fn open_turn_count(&self) -> usize {
        self.senders
            .lock()
            .map(|l| l.iter().filter(|s| s.is_some()).count())
            .unwrap_or(0)
    }
}

#[async_trait::async_trait]
impl ChatStore for QueueWindowStore {
    async fn fork_chat(
        &self,
        source_chat_id: ChatId,
        boundary_message_id: tessari_chat_types::MessageId,
        include_target: bool,
    ) -> std::result::Result<Chat, String> {
        let source = self
            .inner
            .chats
            .iter()
            .find(|c| c.id() == source_chat_id)
            .cloned()
            .or_else(|| {
                self.forked_chats
                    .lock()
                    .ok()
                    .and_then(|list| list.iter().find(|c| c.id() == source_chat_id).cloned())
            })
            .ok_or_else(|| "source chat not found".to_string())?;
        let mode = if include_target {
            tessari_chat_core::chats::fork::ForkBoundary::Through
        } else {
            tessari_chat_core::chats::fork::ForkBoundary::Before
        };
        let slice = tessari_chat_core::chats::fork::fork_message_slice(
            source.messages(),
            boundary_message_id,
            mode,
        )
        .map_err(|e| e.to_string())?;
        let now = std::time::SystemTime::now();
        let mut new_chat = Chat::from_parts(
            ChatId::new(),
            tessari_chat_core::chats::fork::next_fork_title(source.title()),
            now,
            now,
            slice.to_vec(),
            source.project_id(),
            source.working_dir().map(str::to_string),
        );
        new_chat.set_chat_mode(source.chat_mode());
        if let Ok(mut list) = self.forked_chats.lock() {
            list.push(new_chat.clone());
        }
        Ok(new_chat)
    }

    async fn load_send_queue_snapshot(
        &self,
        chat_id: ChatId,
    ) -> std::result::Result<Option<crate::send_queue::QueueChatSnapshot>, String> {
        // Capture snapshot bytes at read start (stale in-flight read), then honor optional test gate.
        let snap = self.persisted_queue_for_test(chat_id);
        let gate = self
            .queue_load_gates
            .lock()
            .ok()
            .and_then(|mut m| m.remove(&chat_id.to_string()));
        if let Some(rx) = gate {
            let _ = rx.await;
        }
        Ok(snap)
    }

    async fn save_send_queue_snapshot(
        &self,
        snapshot: crate::send_queue::QueueChatSnapshot,
    ) -> std::result::Result<u64, String> {
        if snapshot
            .items
            .iter()
            .any(|it| it.chat_id != snapshot.chat_id)
        {
            return Err("queue snapshot item chat_id mismatch".to_string());
        }
        let mut effective = snapshot.revision;
        if let Ok(mut m) = self.test_queue_kv.lock() {
            let key = snapshot.chat_id.clone();
            let old_rev = m.get(&key).map(|old| old.revision).unwrap_or(0);
            if old_rev > snapshot.revision {
                effective = old_rev;
            } else {
                m.insert(key, snapshot);
            }
        }
        Ok(effective)
    }

    async fn chat_tasks_with_rev(
        &self,
        chat_id: ChatId,
    ) -> std::result::Result<(u64, Vec<crate::TaskItem>), String> {
        self.task_load_calls
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if let Ok(m) = self.test_task_kv.lock() {
            if let Some(v) = m.get(&chat_id).cloned() {
                return Ok(v);
            }
        }
        self.chat_tasks(chat_id).await.map(|t| (0, t))
    }

    async fn save_chat_tasks_with_rev(
        &self,
        chat_id: ChatId,
        tasks: Vec<crate::TaskItem>,
        min_revision: u64,
    ) -> std::result::Result<u64, String> {
        if let Ok(mut m) = self.test_task_kv.lock() {
            let cur = m.get(&chat_id).map(|(r, _)| *r).unwrap_or(0);
            let next = cur.saturating_add(1).max(min_revision);
            m.insert(chat_id, (next, tasks));
            return Ok(next);
        }
        Ok(0)
    }

    fn stream_reply(
        &self,
        chat_id: ChatId,
        content: String,
        attachments: Vec<String>,
        mode: ComposerMode,
        effort: ComposerEffort,
        skill: Option<(String, String)>,
    ) -> BoxStream<'static, std::result::Result<StreamEvent, String>> {
        let _ = (attachments, mode, effort);
        if let Ok(mut l) = self.skill_args_log.lock() {
            l.push(skill.clone());
        }
        drop(
            self.inner
                .stream_reply(chat_id, content.clone(), Vec::new(), mode, effort, None),
        );
        if let Ok(mut l) = self.sent.lock() {
            l.push((chat_id, content));
        }
        let (tx, rx) = mpsc::unbounded();
        if let Ok(mut list) = self.senders.lock() {
            list.push(Some(tx));
        }
        Box::pin(rx)
    }

    async fn render_plugin_command(&self, name: String, args: String) -> Result<String, String> {
        if let Ok(mut l) = self.plugin_render_calls.lock() {
            l.push((name, args.clone()));
        }
        if let Ok(err) = self.plugin_render_error.lock() {
            if let Some(e) = err.clone() {
                return Err(e);
            }
        }
        Ok(format!("PLUGIN EXPANDED BODY [{args}]"))
    }

    fn cancel_reply(&self) {
        if let Ok(mut c) = self.cancel_calls.lock() {
            *c = c.saturating_add(1);
        }
        if self.close_on_cancel.load(Ordering::SeqCst) {
            if let Ok(mut list) = self.senders.lock() {
                if let Some(slot) = list.iter_mut().rev().find(|s| s.is_some()) {
                    slot.take();
                }
            }
        }
    }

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

    async fn set_project_default_dir(
        &self,
        project_id: ProjectId,
        dir: Option<String>,
    ) -> Result<ChatProject, String> {
        if let Ok(mut calls) = self.project_default_dir_calls.lock() {
            calls.push((project_id, dir.clone()));
        }
        let mut rows = self
            .project_rows
            .lock()
            .map_err(|_| "project rows lock poisoned".to_string())?;
        rows.iter_mut()
            .find(|row| row.id() == project_id)
            .map(|slot| {
                let updated = slot.clone().with_default_working_dir(dir.clone());
                *slot = updated.clone();
                updated
            })
            .ok_or_else(|| "project not found".to_string())
    }

    async fn set_project_default_chat_mode(
        &self,
        project_id: ProjectId,
        mode: tessari_chat_core::chats::ChatMode,
    ) -> Result<ChatProject, String> {
        if let Ok(mut calls) = self.project_default_mode_calls.lock() {
            calls.push((project_id, mode));
        }
        let mut rows = self
            .project_rows
            .lock()
            .map_err(|_| "project rows lock poisoned".to_string())?;
        rows.iter_mut()
            .find(|row| row.id() == project_id)
            .map(|slot| {
                let updated = slot.clone().with_default_chat_mode(mode);
                *slot = updated.clone();
                updated
            })
            .ok_or_else(|| "project not found".to_string())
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

    async fn chat_terminal_lock_reason(&self, _chat_id: ChatId) -> Result<Option<String>, String> {
        Ok(self
            .terminal_lock_reason
            .lock()
            .ok()
            .and_then(|g| g.clone()))
    }

    async fn compact_chat(&self, chat_id: ChatId) -> Result<bool, String> {
        if let Some(err) = self
            .compact_error
            .lock()
            .ok()
            .and_then(|guard| guard.clone())
        {
            if let Ok(mut calls) = self.inner.compact_calls.lock() {
                calls.push(chat_id);
            }
            return Err(err);
        }
        self.inner.compact_chat(chat_id).await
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
}

#[cfg(test)]
impl QueueWindowStore {
    pub(crate) fn gate_queue_load_for_test(
        &self,
        chat_id: ChatId,
    ) -> futures::channel::oneshot::Sender<()> {
        let (tx, rx) = futures::channel::oneshot::channel();
        if let Ok(mut m) = self.queue_load_gates.lock() {
            m.insert(chat_id.to_string(), rx);
        }
        tx
    }

    pub(crate) fn seed_queue_snapshot_for_test(&self, snap: crate::send_queue::QueueChatSnapshot) {
        if let Ok(mut m) = self.test_queue_kv.lock() {
            m.insert(snap.chat_id.clone(), snap);
        }
    }

    pub(crate) fn persisted_queue_for_test(
        &self,
        chat_id: ChatId,
    ) -> Option<crate::send_queue::QueueChatSnapshot> {
        self.test_queue_kv
            .lock()
            .ok()
            .and_then(|m| m.get(&chat_id.to_string()).cloned())
    }

    pub(crate) fn seed_tasks_for_test(&self, chat_id: ChatId, tasks: Vec<crate::TaskItem>) {
        if let Ok(mut m) = self.test_task_kv.lock() {
            let next_rev = m
                .get(&chat_id)
                .map(|(r, _)| r.saturating_add(1))
                .unwrap_or(1);
            m.insert(chat_id, (next_rev, tasks));
        }
    }

    pub(crate) fn task_load_count_for_test(&self) -> usize {
        self.task_load_calls
            .load(std::sync::atomic::Ordering::Relaxed)
    }
}

#[cfg(test)]
impl QueueWindowStore {
    pub(crate) fn forked_chats_for_test(&self) -> Vec<Chat> {
        self.forked_chats
            .lock()
            .map(|v| v.clone())
            .unwrap_or_default()
    }
}
