//! Test-only `ChatStore` spy and mount helpers for command attachment tests.

use std::sync::{Arc, Mutex};

use futures::stream::BoxStream;
use futures::StreamExt;
use gpui::{Entity, TestAppContext, VisualTestContext};
use tessari_chat_core::chats::{Chat, ChatProject};
use tessari_chat_types::{ChatId, ProjectId};

use super::super::models::{Accelerators, LoadPreset, ModelListItem};
use super::super::test_store::{sample_chat, FakeStore};
use super::{ChatStore, DownloadEvent, RootView, StreamEvent};
use crate::app::{Message, SkillItem};
use crate::plugin_state::PluginCommandItem;

pub(super) type StreamCall = (String, Vec<String>, Option<(String, String)>);

pub(super) struct SpyStore {
    inner: FakeStore,
    calls: Mutex<Vec<StreamCall>>,
}
impl SpyStore {
    fn new(chat: Chat, skills: Vec<SkillItem>) -> Arc<Self> {
        Arc::new(Self {
            inner: FakeStore::with_chat_and_skills(chat, skills),
            calls: Mutex::new(Vec::new()),
        })
    }
    pub(super) fn stream_calls(&self) -> Vec<StreamCall> {
        self.calls.lock().map(|c| c.clone()).unwrap_or_default()
    }
}

#[rustfmt::skip]
#[async_trait::async_trait]
impl ChatStore for SpyStore {
    async fn load_chats(&self) -> std::result::Result<Vec<Chat>, String>  { self.inner.load_chats().await }
    async fn create_chat(&self, project_id: Option<ProjectId>) -> std::result::Result<Chat, String>  { self.inner.create_chat(project_id).await }
    async fn rename_chat(&self, chat_id: ChatId, title: String) -> std::result::Result<Chat, String>  { self.inner.rename_chat(chat_id, title).await }
    async fn load_projects(&self) -> std::result::Result<Vec<ChatProject>, String>  { self.inner.load_projects().await }
    async fn create_project(&self, name: String) -> std::result::Result<ChatProject, String>  { self.inner.create_project(name).await }
    async fn rename_project(&self, project_id: ProjectId, name: String) -> std::result::Result<ChatProject, String>  { self.inner.rename_project(project_id, name).await }
    async fn delete_project(&self, project_id: ProjectId) -> std::result::Result<(), String>  { self.inner.delete_project(project_id).await }
    async fn search_catalog(&self, query: &str) -> std::result::Result<Vec<crate::app::ModelSearchItem>, String>  { self.inner.search_catalog(query).await }
    async fn catalog_files(&self, repo_id: &str) -> std::result::Result<Vec<crate::app::CatalogFileInfo>, String>  { self.inner.catalog_files(repo_id).await }
    fn download_model(&self, repo_id: &str, file: String) -> futures::stream::BoxStream<'static, std::result::Result<DownloadEvent, String>>  { self.inner.download_model(repo_id, file) }
    fn cancel_reply(&self) { self.inner.cancel_reply() }
    async fn resolve_tool_approval(&self, allowed: bool, remember_for_chat: bool) -> ()  { self.inner.resolve_tool_approval(allowed, remember_for_chat).await }
    async fn load_skills(&self) -> std::result::Result<Vec<crate::app::SkillItem>, String>  { self.inner.load_skills().await }
    async fn refresh_skills(&self) -> std::result::Result<Vec<crate::app::SkillItem>, String>  { self.inner.refresh_skills().await }
    async fn import_skill(&self, file: String) -> std::result::Result<Vec<crate::app::SkillItem>, String>  { self.inner.import_skill(file).await }
    async fn register_custom_skill(&self, folder: String) -> std::result::Result<Vec<crate::app::SkillItem>, String>  { self.inner.register_custom_skill(folder).await }
    async fn load_engines(&self) -> std::result::Result<Vec<crate::app::EngineItem>, String>  { self.inner.load_engines().await }
    async fn load_app_settings(&self) -> crate::app_settings::AppSettings  { self.inner.load_app_settings().await }
    async fn save_app_settings(&self, settings: &crate::app_settings::AppSettings) -> std::result::Result<(), String>  { self.inner.save_app_settings(settings).await }
    async fn list_engine_releases(&self) -> std::result::Result<Vec<(String, u64)>, String>  { self.inner.list_engine_releases().await }
    async fn install_engine(&self, tag: String) -> std::result::Result<Vec<crate::app::EngineItem>, String>  { self.inner.install_engine(tag).await }
    async fn remove_engine(&self, id: String) -> std::result::Result<Vec<crate::app::EngineItem>, String>  { self.inner.remove_engine(id).await }
    async fn install_provider_engine(&self, id: String) -> std::result::Result<Vec<crate::app::EngineItem>, String>  { self.inner.install_provider_engine(id).await }
    async fn provider_latest_tag(&self, id: String) -> std::result::Result<String, String>  { self.inner.provider_latest_tag(id).await }
    async fn install_mlx(&self) -> std::result::Result<Vec<crate::app::EngineItem>, String>  { self.inner.install_mlx().await }
    async fn ollama_status(&self) -> std::result::Result<(bool, bool, Vec<String>), String>  { self.inner.ollama_status().await }
    async fn strata_status(&self) -> std::result::Result<(bool, String, String, usize), String>  { self.inner.strata_status().await }
    async fn start_ollama(&self) -> std::result::Result<(bool, Vec<String>), String>  { self.inner.start_ollama().await }
    async fn connect_ollama(&self) -> std::result::Result<String, String>  { self.inner.connect_ollama().await }
    async fn event_log(&self) -> std::result::Result<Vec<String>, String>  { self.inner.event_log().await }
    async fn save_remote_engine(&self, id: String, url: String, model: String) -> std::result::Result<Vec<crate::app::EngineItem>, String>  { self.inner.save_remote_engine(id, url, model).await }
    async fn connect_remote_engine(&self, id: String) -> std::result::Result<String, String>  { self.inner.connect_remote_engine(id).await }
    async fn load_model_settings(&self, path: String) -> std::result::Result<Option<crate::app::ModelLoadSettings>, String>  { self.inner.load_model_settings(path).await }
    async fn save_model_settings(&self, path: String, settings: crate::app::ModelLoadSettings) -> std::result::Result<(), String>  { self.inner.save_model_settings(path, settings).await }
    async fn append_user_message(&self, chat_id: ChatId, content: String, attachments: Vec<String>) -> std::result::Result<Chat, String>  { self.inner.append_user_message(chat_id, content, attachments).await }
    async fn set_chat_working_dir(&self, chat_id: ChatId, working_dir: String) -> std::result::Result<Chat, String>  { self.inner.set_chat_working_dir(chat_id, working_dir).await }
    async fn engine_label(&self) -> String  { self.inner.engine_label().await }
    async fn context_window(&self) -> Option<u64>  { self.inner.context_window().await }
    async fn discover_models(&self) -> std::result::Result<Vec<ModelListItem>, String>  { self.inner.discover_models().await }
    async fn delete_model(&self, path: String) -> std::result::Result<(), String>  { self.inner.delete_model(path).await }
    async fn load_model(&self, path: String, preset: LoadPreset, context_tokens: u64, accelerators: Accelerators) -> std::result::Result<String, String>  { self.inner.load_model(path, preset, context_tokens, accelerators).await }
    async fn unload_model(&self) -> std::result::Result<(), String>  { self.inner.unload_model().await }
    async fn delete_chat(&self, chat_id: ChatId) -> std::result::Result<(), String>  { self.inner.delete_chat(chat_id).await }
    async fn compact_chat(&self, chat_id: ChatId) -> std::result::Result<bool, String>  { self.inner.compact_chat(chat_id).await }
    async fn inject_skill(&self, chat_id: ChatId, name: String, content: String) -> std::result::Result<Chat, String>  { self.inner.inject_skill(chat_id, name, content).await }
    async fn skill_markdown(&self, name: String) -> Result<(String, String), String> { self.inner.skill_markdown(name).await }
    fn stream_reply(&self, _chat_id: ChatId, content: String, attachments: Vec<String>, _mode: crate::app::ComposerMode, _effort: crate::app::ComposerEffort, skill: Option<(String, String)>) -> BoxStream<'static, Result<StreamEvent, String>> { self.calls.lock().map(|mut c| c.push((content, attachments, skill))).ok(); futures::stream::empty().boxed() }
    async fn render_plugin_command(&self, name: String, args: String) -> Result<String, String> { let _ = name; Ok(format!("<bgv-command>EXPANDED {args}</bgv-command>")) }

}

pub(super) fn skill_row(name: &str, enabled: bool) -> SkillItem {
    SkillItem {
        id: format!("test:{name}"),
        name: name.to_string(),
        description: "test skill".to_string(),
        source: "custom".to_string(),
        path: format!("/tmp/{name}"),
        enabled,
        load_error: None,
    }
}

fn plugin_item(name: &str) -> PluginCommandItem {
    let local = name.split(':').next_back().unwrap_or(name).to_string();
    PluginCommandItem {
        name: name.to_string(),
        description: "plugin cmd".to_string(),
        argument_hint: None,
        plugin_id: "p1".to_string(),
        plugin_name: "pack".to_string(),
        local_name: local,
    }
}

pub(super) fn mount_view(
    cx: &mut TestAppContext,
) -> (Entity<RootView>, &mut VisualTestContext, Arc<SpyStore>) {
    cx.update(gpui_component::init);
    let chat = sample_chat(0);
    let cid = chat.id();
    let spy = SpyStore::new(chat, Vec::new());
    let dyn_store: Arc<dyn ChatStore> = spy.clone();
    let (view, vtc) = cx.add_window_view(move |window, cx| RootView::new(dyn_store, window, cx));
    vtc.run_until_parked();
    view.update(vtc, |v, cx| {
        v.state.current = Some(cid);
        cx.notify();
    });
    (view, vtc, spy)
}

pub(super) fn apply_draft(
    view: &Entity<RootView>,
    vtc: &mut VisualTestContext,
    text: &str,
    atts: &[&str],
    plugins: &[&str],
    skills: Vec<SkillItem>,
) {
    let staged: Vec<String> = atts.iter().map(|s| s.to_string()).collect();
    let plgs: Vec<&str> = plugins.to_vec();
    vtc.update(|window, cx| {
        view.update(cx, |v, cx| {
            v.state.draft_attachments = staged;
            v.plugin_commands = plgs.into_iter().map(plugin_item).collect();
            if !skills.is_empty() {
                v.state.skills = skills;
            }
            v.composer
                .update(cx, |i, cx| i.set_value(text.to_string(), window, cx));
            v.dispatch(Message::DraftChanged(text.to_string()), cx);
        });
    });
}

pub(super) fn send_with(
    view: &Entity<RootView>,
    vtc: &mut VisualTestContext,
    text: &str,
    atts: &[&str],
    plugins: &[&str],
    skills: Vec<SkillItem>,
) {
    apply_draft(view, vtc, text, atts, plugins, skills);
    vtc.update(|window, cx| view.update(cx, |v, cx| v.send_draft(window, cx)));
}
