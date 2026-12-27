//! Store plugins units (pure code-motion split from store.rs).

use super::*;

impl StorageStore {
    /// Attaches the plugin registry service.
    pub fn with_plugins_service(
        mut self,
        plugins: tessari_chat_storage::plugins::PluginsService,
    ) -> Self {
        self.plugins_service = Some(plugins);
        self
    }

    /// Overrides the home `plugins` directory (defaults to `<data root>/plugins`).
    pub fn with_plugins_root(mut self, root: PathBuf) -> Self {
        self.plugins_root = root;
        self
    }

    pub(crate) async fn load_plugins_impl(
        &self,
    ) -> std::result::Result<Vec<tessari_chat_ui::plugin_state::PluginItem>, String> {
        self.load_plugin_overview().await.map(|o| o.plugins)
    }

    pub(crate) async fn set_plugins_hooks_enabled_impl(
        &self,
        enabled: bool,
    ) -> std::result::Result<(), String> {
        self.services
            .settings
            .set("plugins.hooks_enabled", &enabled)
            .await
            .map_err(|e| e.to_string())?;
        self.hook_handle.set_hooks_enabled(enabled);
        Ok(())
    }

    pub(crate) async fn load_plugin_overview_impl(
        &self,
    ) -> std::result::Result<tessari_chat_ui::plugin_state::PluginOverviewData, String> {
        let Some(svc) = self.plugins_service.clone() else {
            return Ok(tessari_chat_ui::plugin_state::PluginOverviewData::default());
        };
        let settings = self.services.settings.clone();
        let skills = self.services.skills.clone();
        let root = self.plugins_root.clone();
        crate::runtime::bridge(async move {
            crate::plugin_overview::build_overview(&svc, &settings, &root, Some(&skills)).await
        })
        .await
    }

    pub(crate) async fn scan_plugins_impl(
        &self,
    ) -> std::result::Result<tessari_chat_ui::plugin_state::PluginOverviewData, String> {
        let Some(svc) = self.plugins_service.clone() else {
            return Err("plugin registry unavailable".to_string());
        };
        let settings = self.services.settings.clone();
        let skills = self.services.skills.clone();
        let mcp_svc = self.services.mcp_servers.clone();
        let mgr = self.mcp_manager.clone();
        let root = self.plugins_root.clone();
        crate::runtime::bridge(async move {
            crate::plugin_install::scan_plugins_home(&svc, &root).await?;
            crate::plugin_sync::sync_plugin_components(
                &svc, &skills, &settings, &mcp_svc, &mgr, &root,
            )
            .await
        })
        .await
    }

    pub(crate) async fn sync_plugins_and_skills_impl(
        &self,
    ) -> std::result::Result<tessari_chat_ui::plugin_state::PluginOverviewData, String> {
        let Some(svc) = self.plugins_service.clone() else {
            return Ok(tessari_chat_ui::plugin_state::PluginOverviewData::default());
        };
        let settings = self.services.settings.clone();
        let skills = self.services.skills.clone();
        let mcp_svc = self.services.mcp_servers.clone();
        let mgr = self.mcp_manager.clone();
        let root = self.plugins_root.clone();
        crate::runtime::bridge(async move {
            crate::plugin_sync::sync_plugin_components(
                &svc, &skills, &settings, &mcp_svc, &mgr, &root,
            )
            .await
        })
        .await
    }

    pub(crate) async fn install_plugin_folder_impl(
        &self,
        path: String,
    ) -> std::result::Result<tessari_chat_ui::plugin_state::PluginOverviewData, String> {
        let Some(svc) = self.plugins_service.clone() else {
            return Err("plugin registry unavailable".to_string());
        };
        let settings = self.services.settings.clone();
        let skills = self.services.skills.clone();
        let mcp_svc = self.services.mcp_servers.clone();
        let mgr = self.mcp_manager.clone();
        let root = self.plugins_root.clone();
        crate::runtime::bridge(async move {
            let op =
                crate::plugin_install::install_folder_copy(&svc, &settings, &root, &path).await;
            crate::plugin_sync::after_plugin_op(&svc, &skills, &settings, &mcp_svc, &mgr, &root, op)
                .await
        })
        .await
    }

    pub(crate) async fn install_plugin_git_impl(
        &self,
        url: String,
        reference: Option<String>,
    ) -> std::result::Result<tessari_chat_ui::plugin_state::PluginOverviewData, String> {
        let Some(svc) = self.plugins_service.clone() else {
            return Err("plugin registry unavailable".to_string());
        };
        let settings = self.services.settings.clone();
        let skills = self.services.skills.clone();
        let mcp_svc = self.services.mcp_servers.clone();
        let mgr = self.mcp_manager.clone();
        let root = self.plugins_root.clone();
        crate::runtime::bridge(async move {
            let op = crate::plugin_install::install_plugin_git(
                &svc,
                &settings,
                &root,
                &url,
                reference.as_deref(),
            )
            .await;
            crate::plugin_sync::after_plugin_op(&svc, &skills, &settings, &mcp_svc, &mgr, &root, op)
                .await
        })
        .await
    }

    pub(crate) async fn register_external_plugin_impl(
        &self,
        path: String,
    ) -> std::result::Result<tessari_chat_ui::plugin_state::PluginOverviewData, String> {
        let Some(svc) = self.plugins_service.clone() else {
            return Err("plugin registry unavailable".to_string());
        };
        let settings = self.services.settings.clone();
        let skills = self.services.skills.clone();
        let mcp_svc = self.services.mcp_servers.clone();
        let mgr = self.mcp_manager.clone();
        let root = self.plugins_root.clone();
        crate::runtime::bridge(async move {
            let op = crate::plugin_install::register_external_plugin(&svc, &settings, &root, &path)
                .await;
            crate::plugin_sync::after_plugin_op(&svc, &skills, &settings, &mcp_svc, &mgr, &root, op)
                .await
        })
        .await
    }

    pub(crate) async fn set_plugin_enabled_impl(
        &self,
        id: String,
        enabled: bool,
    ) -> std::result::Result<tessari_chat_ui::plugin_state::PluginOverviewData, String> {
        let Some(svc) = self.plugins_service.clone() else {
            return Err("plugin registry unavailable".to_string());
        };
        let settings = self.services.settings.clone();
        let skills = self.services.skills.clone();
        let mcp_svc = self.services.mcp_servers.clone();
        let mgr = self.mcp_manager.clone();
        let root = self.plugins_root.clone();
        crate::runtime::bridge(async move {
            let op =
                crate::plugin_install::set_plugin_enabled(&svc, &settings, &root, &id, enabled)
                    .await;
            crate::plugin_sync::after_plugin_op(&svc, &skills, &settings, &mcp_svc, &mgr, &root, op)
                .await
        })
        .await
    }

    pub(crate) async fn remove_plugin_impl(
        &self,
        id: String,
    ) -> std::result::Result<tessari_chat_ui::plugin_state::PluginOverviewData, String> {
        let Some(svc) = self.plugins_service.clone() else {
            return Err("plugin registry unavailable".to_string());
        };
        let settings = self.services.settings.clone();
        let skills = self.services.skills.clone();
        let mcp_svc = self.services.mcp_servers.clone();
        let mgr = self.mcp_manager.clone();
        let root = self.plugins_root.clone();
        crate::runtime::bridge(async move {
            let op = crate::plugin_install::remove_plugin(&svc, &settings, &root, &id).await;
            crate::plugin_sync::after_plugin_op(&svc, &skills, &settings, &mcp_svc, &mgr, &root, op)
                .await
        })
        .await
    }

    pub(crate) async fn update_plugin_git_impl(
        &self,
        id: String,
    ) -> std::result::Result<tessari_chat_ui::plugin_state::PluginOverviewData, String> {
        let Some(svc) = self.plugins_service.clone() else {
            return Err("plugin registry unavailable".to_string());
        };
        let settings = self.services.settings.clone();
        let skills = self.services.skills.clone();
        let mcp_svc = self.services.mcp_servers.clone();
        let mgr = self.mcp_manager.clone();
        let root = self.plugins_root.clone();
        crate::runtime::bridge(async move {
            let op = crate::plugin_install::update_plugin_git(&svc, &settings, &root, &id).await;
            crate::plugin_sync::after_plugin_op(&svc, &skills, &settings, &mcp_svc, &mgr, &root, op)
                .await
        })
        .await
    }

    pub(crate) async fn add_marketplace_impl(
        &self,
        source: String,
    ) -> std::result::Result<tessari_chat_ui::plugin_state::PluginOverviewData, String> {
        let Some(svc) = self.plugins_service.clone() else {
            return Err("plugin registry unavailable".to_string());
        };
        let settings = self.services.settings.clone();
        let root = self.plugins_root.clone();
        crate::runtime::bridge(async move {
            crate::plugin_marketplace::add_marketplace(&svc, &settings, &root, &source).await
        })
        .await
    }

    pub(crate) async fn update_marketplace_impl(
        &self,
        name: String,
    ) -> std::result::Result<tessari_chat_ui::plugin_state::PluginOverviewData, String> {
        let Some(svc) = self.plugins_service.clone() else {
            return Err("plugin registry unavailable".to_string());
        };
        let settings = self.services.settings.clone();
        let root = self.plugins_root.clone();
        crate::runtime::bridge(async move {
            crate::plugin_marketplace::update_marketplace(&svc, &settings, &root, &name).await
        })
        .await
    }

    pub(crate) async fn remove_marketplace_impl(
        &self,
        name: String,
    ) -> std::result::Result<tessari_chat_ui::plugin_state::PluginOverviewData, String> {
        let Some(svc) = self.plugins_service.clone() else {
            return Err("plugin registry unavailable".to_string());
        };
        let settings = self.services.settings.clone();
        let root = self.plugins_root.clone();
        crate::runtime::bridge(async move {
            crate::plugin_marketplace::remove_marketplace(&svc, &settings, &root, &name).await
        })
        .await
    }

    pub(crate) async fn install_marketplace_entry_impl(
        &self,
        marketplace_name: String,
        entry_name: String,
    ) -> std::result::Result<tessari_chat_ui::plugin_state::PluginOverviewData, String> {
        let Some(svc) = self.plugins_service.clone() else {
            return Err("plugin registry unavailable".to_string());
        };
        let settings = self.services.settings.clone();
        let skills = self.services.skills.clone();
        let mcp_svc = self.services.mcp_servers.clone();
        let mgr = self.mcp_manager.clone();
        let root = self.plugins_root.clone();
        crate::runtime::bridge(async move {
            let op = crate::plugin_marketplace::install_marketplace_entry(
                &svc,
                &settings,
                &root,
                &marketplace_name,
                &entry_name,
            )
            .await;
            crate::plugin_sync::after_plugin_op(&svc, &skills, &settings, &mcp_svc, &mgr, &root, op)
                .await
        })
        .await
    }

    pub(crate) async fn set_plugin_command_trust_impl(
        &self,
        id: String,
        trust: bool,
    ) -> std::result::Result<tessari_chat_ui::plugin_state::PluginOverviewData, String> {
        let Some(svc) = self.plugins_service.clone() else {
            return Err("plugin registry unavailable".to_string());
        };
        let settings = self.services.settings.clone();
        let skills = self.services.skills.clone();
        let mcp_svc = self.services.mcp_servers.clone();
        let mgr = self.mcp_manager.clone();
        let root = self.plugins_root.clone();
        crate::runtime::bridge(async move {
            let op =
                crate::plugin_install::set_plugin_command_trust(&svc, &settings, &root, &id, trust)
                    .await;
            crate::plugin_sync::after_plugin_op(&svc, &skills, &settings, &mcp_svc, &mgr, &root, op)
                .await
        })
        .await
    }

    pub(crate) async fn apply_plugin_capability_update_impl(
        &self,
        id: String,
    ) -> std::result::Result<tessari_chat_ui::plugin_state::PluginOverviewData, String> {
        let Some(svc) = self.plugins_service.clone() else {
            return Err("plugin registry unavailable".to_string());
        };
        let settings = self.services.settings.clone();
        let skills = self.services.skills.clone();
        let mcp_svc = self.services.mcp_servers.clone();
        let mgr = self.mcp_manager.clone();
        let root = self.plugins_root.clone();
        crate::runtime::bridge(async move {
            let op =
                crate::plugin_install::apply_plugin_capability_update(&svc, &settings, &root, &id)
                    .await;
            crate::plugin_sync::after_plugin_op(&svc, &skills, &settings, &mcp_svc, &mgr, &root, op)
                .await
        })
        .await
    }

    pub(crate) async fn render_plugin_command_impl(
        &self,
        name: String,
        args: String,
    ) -> std::result::Result<String, String> {
        let Some(svc) = self.plugins_service.clone() else {
            return Err("plugin registry unavailable".to_string());
        };
        let root = self.plugins_root.clone();
        crate::runtime::bridge(async move {
            crate::plugin_sync::render_active_command(&svc, &root, &name, &args).await
        })
        .await
    }

    pub(crate) async fn set_plugin_hook_item_enabled_impl(
        &self,
        plugin_id: String,
        rule_key: String,
        enabled: bool,
    ) -> std::result::Result<tessari_chat_ui::plugin_state::PluginOverviewData, String> {
        let Some(svc) = self.plugins_service.clone() else {
            return Err("plugin registry unavailable".to_string());
        };
        let settings = self.services.settings.clone();
        let skills = self.services.skills.clone();
        let mcp_svc = self.services.mcp_servers.clone();
        let mgr = self.mcp_manager.clone();
        let root = self.plugins_root.clone();
        crate::runtime::bridge(async move {
            svc.set_hook_disabled(&plugin_id, &rule_key, !enabled)
                .await
                .map_err(|e| e.to_string())?;
            crate::plugin_sync::sync_plugin_components(
                &svc, &skills, &settings, &mcp_svc, &mgr, &root,
            )
            .await
        })
        .await
    }

    pub(crate) async fn set_all_plugin_hooks_enabled_impl(
        &self,
        plugin_id: String,
        enabled: bool,
    ) -> std::result::Result<tessari_chat_ui::plugin_state::PluginOverviewData, String> {
        let Some(svc) = self.plugins_service.clone() else {
            return Err("plugin registry unavailable".to_string());
        };
        let settings = self.services.settings.clone();
        let skills = self.services.skills.clone();
        let mcp_svc = self.services.mcp_servers.clone();
        let mgr = self.mcp_manager.clone();
        let root = self.plugins_root.clone();
        let ov = crate::runtime::bridge(async move {
            let rows = svc.list().await.map_err(|e| e.to_string())?;
            let row = rows
                .iter()
                .find(|r| r.id == plugin_id)
                .ok_or_else(|| format!("plugin {plugin_id} not found"))?;
            let parsed = tessari_chat_infrastructure::plugins::parse_plugin_dir(
                std::path::Path::new(&row.plugin_dir),
            )
            .map_err(|e| format!("parse plugin hooks: {e}"))?;
            let rule_keys: Vec<String> = parsed
                .declarative_rules_raw
                .iter()
                .enumerate()
                .map(|(i, v)| crate::plugin_overview::declarative_rule_key(v, i))
                .collect();
            let command_keys: Vec<String> = parsed
                .command_hooks
                .iter()
                .map(|(k, _)| k.clone())
                .collect();
            svc.set_all_hooks_disabled(&plugin_id, rule_keys, command_keys, !enabled)
                .await
                .map_err(|e| e.to_string())?;
            crate::plugin_sync::sync_plugin_components(
                &svc, &skills, &settings, &mcp_svc, &mgr, &root,
            )
            .await
        })
        .await?;
        self.refresh_hook_runtime().await;
        Ok(ov)
    }

    pub(crate) async fn set_plugin_command_item_enabled_impl(
        &self,
        plugin_id: String,
        entry_key: String,
        enabled: bool,
    ) -> std::result::Result<tessari_chat_ui::plugin_state::PluginOverviewData, String> {
        let Some(svc) = self.plugins_service.clone() else {
            return Err("plugin registry unavailable".to_string());
        };
        let settings = self.services.settings.clone();
        let skills = self.services.skills.clone();
        let mcp_svc = self.services.mcp_servers.clone();
        let mgr = self.mcp_manager.clone();
        let root = self.plugins_root.clone();
        crate::runtime::bridge(async move {
            svc.set_command_hook_disabled(&plugin_id, &entry_key, !enabled)
                .await
                .map_err(|e| e.to_string())?;
            crate::plugin_sync::sync_plugin_components(
                &svc, &skills, &settings, &mcp_svc, &mgr, &root,
            )
            .await
        })
        .await
    }

    pub(crate) async fn set_plugin_mcp_item_enabled_impl(
        &self,
        plugin_id: String,
        server_key: String,
        enabled: bool,
    ) -> std::result::Result<tessari_chat_ui::plugin_state::PluginOverviewData, String> {
        let Some(svc) = self.plugins_service.clone() else {
            return Err("plugin registry unavailable".to_string());
        };
        let settings = self.services.settings.clone();
        let skills = self.services.skills.clone();
        let mcp_svc = self.services.mcp_servers.clone();
        let mgr = self.mcp_manager.clone();
        let root = self.plugins_root.clone();
        crate::runtime::bridge(async move {
            svc.set_mcp_disabled(&plugin_id, &server_key, !enabled)
                .await
                .map_err(|e| e.to_string())?;
            crate::plugin_sync::sync_plugin_components(
                &svc, &skills, &settings, &mcp_svc, &mgr, &root,
            )
            .await
        })
        .await
    }
}
