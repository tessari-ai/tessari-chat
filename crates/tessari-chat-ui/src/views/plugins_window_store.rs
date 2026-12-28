//! Test-only ChatStore wrapper with scripted plugin overview for window tests.

use std::sync::atomic::AtomicBool;
use std::sync::Mutex;

use tessari_chat_core::chats::{Chat, ChatProject};
use tessari_chat_types::{ChatId, ProjectId};

use super::models::{Accelerators, LoadPreset, ModelListItem};
use super::root::{ChatStore, DownloadEvent, StreamEvent};
use super::test_store::FakeStore;
use crate::plugin_state::{MarketplaceItem, PluginItem, PluginOverviewData};

pub(crate) struct PluginsWindowStore {
    pub(crate) inner: FakeStore,
    pub(crate) overview: Mutex<PluginOverviewData>,
    pub(crate) calls: Mutex<Vec<String>>,
    pub(crate) fail_next: AtomicBool,
}

#[async_trait::async_trait]
impl ChatStore for PluginsWindowStore {
    async fn load_chats(&self) -> std::result::Result<Vec<Chat>, String> {
        self.inner.load_chats().await
    }
    async fn create_chat(
        &self,
        project_id: Option<ProjectId>,
    ) -> std::result::Result<Chat, String> {
        self.inner.create_chat(project_id).await
    }
    async fn rename_chat(
        &self,
        chat_id: ChatId,
        title: String,
    ) -> std::result::Result<Chat, String> {
        self.inner.rename_chat(chat_id, title).await
    }
    async fn load_projects(&self) -> std::result::Result<Vec<ChatProject>, String> {
        self.inner.load_projects().await
    }
    async fn create_project(&self, name: String) -> std::result::Result<ChatProject, String> {
        self.inner.create_project(name).await
    }
    async fn rename_project(
        &self,
        project_id: ProjectId,
        name: String,
    ) -> std::result::Result<ChatProject, String> {
        self.inner.rename_project(project_id, name).await
    }
    async fn delete_project(&self, project_id: ProjectId) -> std::result::Result<(), String> {
        self.inner.delete_project(project_id).await
    }
    async fn search_catalog(
        &self,
        query: &str,
    ) -> std::result::Result<Vec<crate::app::ModelSearchItem>, String> {
        self.inner.search_catalog(query).await
    }
    async fn catalog_files(
        &self,
        repo_id: &str,
    ) -> std::result::Result<Vec<crate::app::CatalogFileInfo>, String> {
        self.inner.catalog_files(repo_id).await
    }
    fn download_model(
        &self,
        repo_id: &str,
        file: String,
    ) -> futures::stream::BoxStream<'static, std::result::Result<DownloadEvent, String>> {
        self.inner.download_model(repo_id, file)
    }
    fn cancel_reply(&self) {
        self.inner.cancel_reply()
    }
    async fn resolve_tool_approval(&self, allowed: bool, remember_for_chat: bool) {
        self.inner
            .resolve_tool_approval(allowed, remember_for_chat)
            .await
    }
    async fn load_skills(&self) -> std::result::Result<Vec<crate::app::SkillItem>, String> {
        self.inner.load_skills().await
    }
    async fn refresh_skills(&self) -> std::result::Result<Vec<crate::app::SkillItem>, String> {
        self.inner.refresh_skills().await
    }
    async fn import_skill(
        &self,
        file: String,
    ) -> std::result::Result<Vec<crate::app::SkillItem>, String> {
        self.inner.import_skill(file).await
    }
    async fn register_custom_skill(
        &self,
        folder: String,
    ) -> std::result::Result<Vec<crate::app::SkillItem>, String> {
        self.inner.register_custom_skill(folder).await
    }
    async fn load_engines(&self) -> std::result::Result<Vec<crate::app::EngineItem>, String> {
        self.inner.load_engines().await
    }
    async fn load_app_settings(&self) -> crate::app_settings::AppSettings {
        self.inner.load_app_settings().await
    }
    async fn save_app_settings(
        &self,
        settings: &crate::app_settings::AppSettings,
    ) -> std::result::Result<(), String> {
        self.inner.save_app_settings(settings).await
    }
    async fn list_engine_releases(&self) -> std::result::Result<Vec<(String, u64)>, String> {
        self.inner.list_engine_releases().await
    }
    async fn install_engine(
        &self,
        tag: String,
    ) -> std::result::Result<Vec<crate::app::EngineItem>, String> {
        self.inner.install_engine(tag).await
    }
    async fn remove_engine(
        &self,
        id: String,
    ) -> std::result::Result<Vec<crate::app::EngineItem>, String> {
        self.inner.remove_engine(id).await
    }
    async fn install_provider_engine(
        &self,
        id: String,
    ) -> std::result::Result<Vec<crate::app::EngineItem>, String> {
        self.inner.install_provider_engine(id).await
    }
    async fn provider_latest_tag(&self, id: String) -> std::result::Result<String, String> {
        self.inner.provider_latest_tag(id).await
    }
    async fn install_mlx(&self) -> std::result::Result<Vec<crate::app::EngineItem>, String> {
        self.inner.install_mlx().await
    }
    async fn install_strata_engine(&self) -> std::result::Result<String, String> {
        self.inner.install_strata_engine().await
    }
    async fn update_strata_engine(&self) -> std::result::Result<String, String> {
        self.inner.update_strata_engine().await
    }
    async fn check_strata_engine_update(
        &self,
    ) -> std::result::Result<crate::strata_update::StrataUpdateCheck, String> {
        self.inner.check_strata_engine_update().await
    }
    async fn ollama_status(&self) -> std::result::Result<(bool, bool, Vec<String>), String> {
        self.inner.ollama_status().await
    }
    async fn strata_status(&self) -> std::result::Result<(bool, String, String, usize), String> {
        self.inner.strata_status().await
    }
    async fn start_ollama(&self) -> std::result::Result<(bool, Vec<String>), String> {
        self.inner.start_ollama().await
    }
    async fn connect_ollama(&self) -> std::result::Result<String, String> {
        self.inner.connect_ollama().await
    }
    async fn event_log(&self) -> std::result::Result<Vec<String>, String> {
        self.inner.event_log().await
    }
    async fn save_remote_engine(
        &self,
        id: String,
        url: String,
        model: String,
    ) -> std::result::Result<Vec<crate::app::EngineItem>, String> {
        self.inner.save_remote_engine(id, url, model).await
    }
    async fn connect_remote_engine(&self, id: String) -> std::result::Result<String, String> {
        self.inner.connect_remote_engine(id).await
    }
    async fn load_model_settings(
        &self,
        path: String,
    ) -> std::result::Result<Option<crate::app::ModelLoadSettings>, String> {
        self.inner.load_model_settings(path).await
    }
    async fn save_model_settings(
        &self,
        path: String,
        settings: crate::app::ModelLoadSettings,
    ) -> std::result::Result<(), String> {
        self.inner.save_model_settings(path, settings).await
    }
    async fn append_user_message(
        &self,
        chat_id: ChatId,
        content: String,
        attachments: Vec<String>,
    ) -> std::result::Result<Chat, String> {
        self.inner
            .append_user_message(chat_id, content, attachments)
            .await
    }
    async fn set_chat_working_dir(
        &self,
        chat_id: ChatId,
        working_dir: String,
    ) -> std::result::Result<Chat, String> {
        self.inner.set_chat_working_dir(chat_id, working_dir).await
    }
    async fn engine_label(&self) -> String {
        self.inner.engine_label().await
    }
    async fn context_window(&self) -> Option<u64> {
        self.inner.context_window().await
    }
    async fn discover_models(&self) -> std::result::Result<Vec<ModelListItem>, String> {
        self.inner.discover_models().await
    }
    async fn delete_model(&self, path: String) -> std::result::Result<(), String> {
        self.inner.delete_model(path).await
    }
    async fn load_model(
        &self,
        path: String,
        preset: LoadPreset,
        context_tokens: u64,
        accelerators: Accelerators,
    ) -> std::result::Result<String, String> {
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
    ) -> std::result::Result<String, String> {
        self.inner
            .load_model_with_engine(path, preset, context_tokens, accelerators, engine_id)
            .await
    }
    async fn unload_model(&self) -> std::result::Result<(), String> {
        self.inner.unload_model().await
    }
    async fn delete_chat(&self, chat_id: ChatId) -> std::result::Result<(), String> {
        self.inner.delete_chat(chat_id).await
    }
    async fn compact_chat(&self, chat_id: ChatId) -> std::result::Result<bool, String> {
        self.inner.compact_chat(chat_id).await
    }
    fn stream_reply(
        &self,
        chat_id: ChatId,
        content: String,
        attachments: Vec<String>,
        mode: crate::app::ComposerMode,
        effort: crate::app::ComposerEffort,
        skill: Option<(String, String)>,
    ) -> futures::stream::BoxStream<'static, std::result::Result<StreamEvent, String>> {
        self.calls_lock().push(format!("sent_prompt:{content}"));
        if let Some((label, body)) = &skill {
            self.calls_lock()
                .push(format!("sent_skill:{label}\n{body}"));
        }
        self.inner
            .stream_reply(chat_id, content, attachments, mode, effort, skill)
    }
    async fn skill_markdown(&self, name: String) -> std::result::Result<(String, String), String> {
        self.inner.skill_markdown(name).await
    }
    async fn inject_skill(
        &self,
        chat_id: ChatId,
        name: String,
        content: String,
    ) -> std::result::Result<Chat, String> {
        self.inner.inject_skill(chat_id, name, content).await
    }
    async fn load_plugins(&self) -> Result<Vec<PluginItem>, String> {
        Ok(self.ov().plugins.clone())
    }

    async fn load_plugin_overview(&self) -> Result<PluginOverviewData, String> {
        Ok(self.ov().clone())
    }

    async fn scan_plugins(&self) -> Result<PluginOverviewData, String> {
        if let Some(r) = self.pre_call("scan".to_string()) {
            return r;
        }
        Ok(self.ov().clone())
    }

    async fn install_plugin_folder(&self, path: String) -> Result<PluginOverviewData, String> {
        if let Some(r) = self.pre_call(format!("install_folder:{path}")) {
            return r;
        }
        self.upsert_item(PluginItem {
            id: path.clone(),
            name: "ui-installed".to_string(),
            display_name: "ui-installed".to_string(),
            plugin_dir: path,
            enabled: true,
            origin: "managed_folder".to_string(),
            ..Default::default()
        })
    }

    async fn install_plugin_git(
        &self,
        url: String,
        reference: Option<String>,
    ) -> Result<PluginOverviewData, String> {
        let rf = reference.unwrap_or_default();
        if let Some(r) = self.pre_call(format!("install_git:{url}:{rf}")) {
            return r;
        }
        self.upsert_item(PluginItem {
            id: format!("git:{url}"),
            name: "git-installed".to_string(),
            plugin_dir: url,
            enabled: true,
            is_git: true,
            origin: "git".to_string(),
            ..Default::default()
        })
    }

    async fn register_external_plugin(&self, path: String) -> Result<PluginOverviewData, String> {
        if let Some(r) = self.pre_call(format!("register_external:{path}")) {
            return r;
        }
        self.upsert_item(PluginItem {
            id: path.clone(),
            name: "linked-external".to_string(),
            plugin_dir: path,
            enabled: true,
            origin: "external".to_string(),
            ..Default::default()
        })
    }

    async fn set_plugin_enabled(
        &self,
        id: String,
        enabled: bool,
    ) -> Result<PluginOverviewData, String> {
        if let Some(r) = self.pre_call(format!("set_enabled:{id}:{enabled}")) {
            return r;
        }
        let mut ov = self.ov();
        for p in ov.plugins.iter_mut() {
            if p.id == id {
                p.enabled = enabled;
            }
        }
        Ok(ov.clone())
    }

    async fn remove_plugin(&self, id: String) -> Result<PluginOverviewData, String> {
        if let Some(r) = self.pre_call(format!("remove:{id}")) {
            return r;
        }
        let mut ov = self.ov();
        ov.plugins.retain(|p| p.id != id);
        Ok(ov.clone())
    }

    async fn update_plugin_git(&self, id: String) -> Result<PluginOverviewData, String> {
        if let Some(r) = self.pre_call(format!("update_git:{id}")) {
            return r;
        }
        Ok(self.ov().clone())
    }

    async fn add_marketplace(&self, source: String) -> Result<PluginOverviewData, String> {
        if let Some(r) = self.pre_call(format!("add_marketplace:{source}")) {
            return r;
        }
        let mut ov = self.ov();
        ov.marketplaces.push(MarketplaceItem {
            name: "added-market".to_string(),
            local_root: source,
            is_git: false,
            entries: Vec::new(),
            description: String::new(),
        });
        Ok(ov.clone())
    }

    async fn update_marketplace(&self, name: String) -> Result<PluginOverviewData, String> {
        if let Some(r) = self.pre_call(format!("update_marketplace:{name}")) {
            return r;
        }
        Ok(self.ov().clone())
    }

    async fn remove_marketplace(&self, name: String) -> Result<PluginOverviewData, String> {
        if let Some(r) = self.pre_call(format!("remove_marketplace:{name}")) {
            return r;
        }
        let mut ov = self.ov();
        ov.marketplaces.retain(|m| m.name != name);
        Ok(ov.clone())
    }

    async fn install_marketplace_entry(
        &self,
        market_name: String,
        entry_name: String,
    ) -> Result<PluginOverviewData, String> {
        if let Some(r) = self.pre_call(format!("market_install:{market_name}:{entry_name}")) {
            return r;
        }
        self.upsert_item(PluginItem {
            id: format!("mkt:{entry_name}"),
            name: format!("mkt-{entry_name}"),
            plugin_dir: format!("/tmp/mkt-{entry_name}"),
            enabled: true,
            origin: "marketplace".to_string(),
            ..Default::default()
        })
    }

    async fn set_plugin_command_trust(
        &self,
        id: String,
        trust: bool,
    ) -> Result<PluginOverviewData, String> {
        if let Some(r) = self.pre_call(format!("set_trust:{id}:{trust}")) {
            return r;
        }
        let mut ov = self.ov();
        for p in ov.plugins.iter_mut() {
            if p.id == id {
                p.trust_command_hooks = trust;
            }
        }
        Ok(ov.clone())
    }

    async fn apply_plugin_capability_update(
        &self,
        id: String,
    ) -> Result<PluginOverviewData, String> {
        if let Some(r) = self.pre_call(format!("apply_review:{id}")) {
            return r;
        }
        let mut ov = self.ov();
        for p in ov.plugins.iter_mut() {
            if p.id == id {
                p.pending_capability_review = false;
            }
        }
        Ok(ov.clone())
    }
    async fn render_plugin_command(&self, name: String, args: String) -> Result<String, String> {
        self.calls_lock()
            .push(format!("render_plugin_command:{name}:{args}"));
        Ok(format!("EXPANDED FOR {args}"))
    }

    async fn set_plugins_hooks_enabled(&self, enabled: bool) -> Result<PluginOverviewData, String> {
        self.calls_lock().push(format!("hooks_master:{enabled}"));
        let mut ov = self.ov();
        ov.hooks_enabled = enabled;
        Ok(ov.clone())
    }

    async fn set_plugin_hook_item_enabled(
        &self,
        plugin_id: String,
        rule_key: String,
        enabled: bool,
    ) -> Result<PluginOverviewData, String> {
        let label = format!("hook_item:{plugin_id}:{rule_key}:{enabled}");
        self.apply_item_toggle("hook", &plugin_id, &rule_key, enabled, label)
    }

    async fn set_all_plugin_hooks_enabled(
        &self,
        id: String,
        enabled: bool,
    ) -> Result<PluginOverviewData, String> {
        self.apply_all_hooks_toggle(&id, enabled, format!("all_hooks:{id}:{enabled}"))
    }

    async fn set_plugin_command_item_enabled(
        &self,
        plugin_id: String,
        entry_key: String,
        enabled: bool,
    ) -> Result<PluginOverviewData, String> {
        let label = format!("cmd_item:{plugin_id}:{entry_key}:{enabled}");
        self.apply_item_toggle("cmd", &plugin_id, &entry_key, enabled, label)
    }

    async fn set_plugin_mcp_item_enabled(
        &self,
        plugin_id: String,
        server_key: String,
        enabled: bool,
    ) -> Result<PluginOverviewData, String> {
        let label = format!("mcp_item:{plugin_id}:{server_key}:{enabled}");
        self.apply_item_toggle("mcp", &plugin_id, &server_key, enabled, label)
    }

    async fn set_skill_enabled(
        &self,
        id: String,
        enabled: bool,
    ) -> Result<Vec<crate::app::SkillItem>, String> {
        self.calls_lock()
            .push(format!("skill_toggle:{id}:{enabled}"));
        self.inner.set_skill_enabled(id, enabled).await
    }
}
