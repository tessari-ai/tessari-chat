//! Builds UI `PluginOverviewData` snapshots from `PluginsService` and parsers.

use std::path::Path;

use serde_json::Value;
use tessari_chat_infrastructure::plugins::parse_plugin_dir;
use tessari_chat_storage::plugins::PluginsService;
use tessari_chat_storage::settings::SettingsService;
use tessari_chat_storage::skills::SkillsService;
use tessari_chat_ui::plugin_state::{
    HookItemInfo, McpItemInfo, PluginCommandItem, PluginItem, PluginOverviewData, PluginSkillInfo,
};

/// Stable key of a declarative rule JSON at `idx` (shared by overview, toggle and W5 engine).
pub(crate) fn declarative_rule_key(value: &Value, idx: usize) -> String {
    value
        .get("id")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| format!("rule-{idx}"))
}

/// Assembles a read-only overview snapshot (no registry mutations).
pub(crate) async fn build_overview(
    svc: &PluginsService,
    settings: &SettingsService,
    _plugins_root: &Path,
    skills_svc: Option<&SkillsService>,
) -> Result<PluginOverviewData, String> {
    let rows = svc.list().await.map_err(|e| e.to_string())?;
    let skill_rows = match skills_svc {
        Some(ss) => ss.list().await.unwrap_or_default(),
        None => Vec::new(),
    };
    let mut plugins = Vec::with_capacity(rows.len());
    let mut commands = Vec::new();
    for row in rows {
        match parse_plugin_dir(Path::new(&row.plugin_dir)) {
            Ok(p) => {
                let skill_items: Vec<PluginSkillInfo> = p
                    .skills
                    .iter()
                    .map(|s| {
                        let row_enabled = skill_rows
                            .iter()
                            .find(|sr| sr.name == s.name)
                            .map(|sr| sr.enabled)
                            .unwrap_or(row.enabled);
                        PluginSkillInfo {
                            name: s.name.clone(),
                            description: s.description.clone(),
                            enabled: row.enabled && row_enabled,
                        }
                    })
                    .collect();
                let hook_rule_items: Vec<HookItemInfo> = p
                    .declarative_rules_raw
                    .iter()
                    .enumerate()
                    .map(|(i, v)| {
                        let key = declarative_rule_key(v, i);
                        let ev = v
                            .get("event")
                            .or_else(|| v.get("on"))
                            .and_then(Value::as_str)
                            .unwrap_or("unknown");
                        HookItemInfo {
                            label: format!("{}:{}", p.name, key),
                            detail: format!("event: {ev}"),
                            enabled: !row.disabled_hook_ids.contains(&key),
                            key,
                        }
                    })
                    .collect();
                let command_hook_items: Vec<HookItemInfo> = p
                    .command_hooks
                    .iter()
                    .map(|(k, cmd)| {
                        let trust_note = if row.trust_command_hooks {
                            " (trusted)"
                        } else {
                            " (untrusted - skipped)"
                        };
                        HookItemInfo {
                            key: k.clone(),
                            label: format!("{}:hook {k}", p.name),
                            detail: format!("{cmd}{trust_note}"),
                            enabled: !row.disabled_command_hook_keys.contains(k),
                        }
                    })
                    .collect();
                let mcp_items: Vec<McpItemInfo> = p
                    .mcp_servers
                    .keys()
                    .map(|k| McpItemInfo {
                        key: k.clone(),
                        name: format!("{}:{}", p.name, k),
                        enabled: !row.disabled_mcp_keys.contains(k),
                    })
                    .collect();
                if row.enabled {
                    for c in &p.commands {
                        commands.push(PluginCommandItem {
                            name: c.name.clone(),
                            description: c.description.clone(),
                            argument_hint: c.argument_hint.clone(),
                            plugin_id: row.id.clone(),
                            plugin_name: p.name.clone(),
                            local_name: c.local_name.clone(),
                        });
                    }
                }
                plugins.push(PluginItem {
                    id: row.id.clone(),
                    name: p.name.clone(),
                    display_name: row.display_name.clone(),
                    description: if p.description.is_empty() {
                        row.description.clone()
                    } else {
                        p.description.clone()
                    },
                    version: if p.version.is_empty() {
                        row.version.clone()
                    } else {
                        p.version.clone()
                    },
                    origin: row.origin.as_str().to_string(),
                    plugin_dir: row.plugin_dir.clone(),
                    enabled: row.enabled,
                    is_git: row.git_root.is_some(),
                    repo_url: row.repo_url.clone(),
                    trust_command_hooks: row.trust_command_hooks,
                    pending_capability_review: row.pending_capability_review,
                    skills_count: p.skills.len(),
                    commands_count: p.commands.len(),
                    mcp_servers_count: p.mcp_servers.len(),
                    declarative_hooks_count: p.declarative_rules_raw.len(),
                    command_hooks_count: p.command_hooks.len(),
                    warnings: p.warnings.clone(),
                    last_error: row.last_error.clone(),
                    skills_preview: p.skills.iter().map(|s| s.name.clone()).collect(),
                    commands_preview: p.commands.iter().map(|c| format!("/{}", c.name)).collect(),
                    mcp_names: p
                        .mcp_servers
                        .keys()
                        .map(|k| format!("{}:{}", p.name, k))
                        .collect(),
                    skill_items,
                    hook_rule_items,
                    command_hook_items,
                    mcp_items,
                });
            }
            Err(err) => {
                plugins.push(PluginItem {
                    id: row.id.clone(),
                    name: row.name.clone(),
                    display_name: row.display_name.clone(),
                    description: row.description.clone(),
                    version: row.version.clone(),
                    origin: row.origin.as_str().to_string(),
                    plugin_dir: row.plugin_dir.clone(),
                    enabled: row.enabled,
                    is_git: row.git_root.is_some(),
                    repo_url: row.repo_url.clone(),
                    trust_command_hooks: row.trust_command_hooks,
                    pending_capability_review: row.pending_capability_review,
                    last_error: Some(err),
                    ..Default::default()
                });
            }
        }
    }
    let marketplaces = crate::plugin_marketplace::marketplace_items(settings).await;
    let hooks_enabled = settings
        .get::<bool>("plugins.hooks_enabled")
        .await
        .ok()
        .flatten()
        .unwrap_or(true);
    Ok(PluginOverviewData {
        plugins,
        marketplaces,
        commands,
        hooks_enabled,
    })
}
