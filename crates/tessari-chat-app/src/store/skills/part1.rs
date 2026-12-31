//! Store skills units (pure code-motion split from store.rs).

use super::*;

/// Parses todo_write arguments (dsh `{"todos": [{content, status}]}`, plus legacy `tasks`)
/// into checklist items; unknown shapes yield an empty list.
pub(crate) fn parse_todo_tasks(arguments: &str) -> Vec<tessari_chat_ui::TaskItem> {
    let Ok(value) = serde_json::from_str::<serde_json::Value>(arguments) else {
        return Vec::new();
    };
    value
        .get("todos")
        .or_else(|| value.get("tasks"))
        .and_then(serde_json::Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(|item| {
                    let content = item.get("content")?.as_str()?.to_string();
                    let status = item.get("status").and_then(serde_json::Value::as_str);
                    let done = matches!(status, Some("completed") | Some("done"));
                    Some(tessari_chat_ui::TaskItem { content, done })
                })
                .collect()
        })
        .unwrap_or_default()
}

/// Formats the registered skills as Strata's `dsh-tool-skill` `<available_skills>`
/// `<system-reminder>` catalog (loaded via the 1-step `skill` tool, never folder probing).
pub(crate) fn skills_context_note_for_entries(
    entries: &[tessari_chat_infrastructure::tools::SkillEntry],
) -> String {
    let rows: Vec<String> = entries
        .iter()
        .map(|e| format!("- `{}`: {}", e.name, e.description))
        .collect();
    [
        "<system-reminder>".to_string(),
        "A skill is a reusable set of task-specific instructions. The following skills are available in this session:".to_string(),
        String::new(),
        "<available_skills>".to_string(),
        rows.join("\n"),
        "</available_skills>".to_string(),
        String::new(),
        "If the user names a skill, or the task clearly matches a skill's description, call the `skill` tool with the exact skill name before taking task actions. Load all applicable skills, then follow their full instructions. This catalog contains summaries only; do not infer or follow a skill's instructions until it has been loaded.".to_string(),
        "Use ONLY skill names listed in `<available_skills>`. To read a skill's reference files, call `read_skill_ref` with `skill` and `file` (relative path like `references/name.md`) — never guess absolute paths or use unlisted names.".to_string(),
        "</system-reminder>".to_string(),
    ]
    .join("\n")
}

pub(crate) async fn refresh_skills_inner(
    skills: tessari_chat_storage::skills::SkillsService,
    skill_dirs: Vec<(&'static str, PathBuf)>,
    plugins: Option<tessari_chat_storage::plugins::PluginsService>,
) -> std::result::Result<Vec<tessari_chat_ui::SkillItem>, String> {
    for (source, dir) in &skill_dirs {
        let found = tessari_chat_infrastructure::skills::scan_skills_dir(dir);
        let scanned = found
            .into_iter()
            .map(|skill| tessari_chat_storage::skills::ScannedSkill {
                name: skill.meta.name,
                description: skill.meta.description,
                path: skill.path,
            })
            .collect();
        let source = tessari_chat_storage::skills::SkillSource::parse(source)
            .ok_or_else(|| format!("unknown skill source {source}"))?;
        skills
            .sync_source(source, scanned)
            .await
            .map_err(|error| error.to_string())?;
    }
    // Custom registrations: re-read metadata, drop folders whose SKILL.md vanished.
    let rows = skills.list().await.map_err(|error| error.to_string())?;
    let mut existing = Vec::new();
    for row in &rows {
        if row.source == tessari_chat_storage::skills::SkillSource::Custom {
            let skill_md = std::path::Path::new(&row.path).join("SKILL.md");
            if let Ok(text) = std::fs::read_to_string(&skill_md) {
                let meta = tessari_chat_infrastructure::skills::parse_skill_md(&text);
                if meta.name != row.name || meta.description != row.description {
                    let _ = skills
                        .register_custom(meta.name, meta.description, row.path.clone())
                        .await;
                }
                existing.push(row.path.clone());
            }
        }
    }
    skills
        .prune_missing_custom(&existing)
        .await
        .map_err(|error| error.to_string())?;
    if let Some(ps) = plugins {
        crate::plugin_sync::sync_plugin_skills(&ps, &skills).await?;
    }
    skills
        .list()
        .await
        .map(|rows| rows.into_iter().map(to_skill_item).collect())
        .map_err(|error| error.to_string())
}

pub(crate) fn skill_markdown_gate(name: &str, enabled: bool) -> std::result::Result<(), String> {
    if enabled {
        Ok(())
    } else {
        Err(tessari_chat_ui::skill_toggle::disabled_skill_notice(name))
    }
}

pub(crate) fn build_turn_skill_entries(
    records: &[tessari_chat_storage::skills::SkillRecord],
    search_dirs: &[std::path::PathBuf],
) -> (
    Vec<tessari_chat_infrastructure::tools::SkillEntry>,
    Vec<std::path::PathBuf>,
) {
    let custom_skill_folders: Vec<std::path::PathBuf> = records
        .iter()
        .filter(|record| {
            record.enabled && record.source == tessari_chat_storage::skills::SkillSource::Custom
        })
        .map(|record| std::path::PathBuf::from(&record.path))
        .collect();
    let mut entries = tessari_chat_infrastructure::tools::discover_skill_entries(
        search_dirs,
        &custom_skill_folders,
    );
    for record in records {
        if !entries.iter().any(|e| e.name == record.name) {
            entries.push(tessari_chat_infrastructure::tools::SkillEntry {
                name: record.name.clone(),
                description: record.description.clone(),
                folder: std::path::PathBuf::from(&record.path),
            });
        }
    }
    (entries, custom_skill_folders)
}

pub(crate) fn enabled_skill_entries_only(
    records: &[tessari_chat_storage::skills::SkillRecord],
    entries: Vec<tessari_chat_infrastructure::tools::SkillEntry>,
) -> Vec<tessari_chat_infrastructure::tools::SkillEntry> {
    let disabled_paths: std::collections::BTreeSet<&str> = records
        .iter()
        .filter(|r| !r.enabled)
        .map(|r| r.path.as_str())
        .collect();
    entries
        .into_iter()
        .filter(|e| !disabled_paths.contains(e.folder.to_string_lossy().as_ref()))
        .collect()
}

pub(crate) fn to_skill_item(
    row: tessari_chat_storage::skills::SkillRecord,
) -> tessari_chat_ui::SkillItem {
    let md_file = std::path::Path::new(&row.path).join("SKILL.md");
    let readable = std::fs::File::open(&md_file).is_ok();
    let load_error = tessari_chat_infrastructure::skills::skill_load_error(&row.name, readable);
    tessari_chat_ui::SkillItem {
        id: row.id,
        name: row.name,
        description: row.description,
        source: row.source.as_str().to_string(),
        path: row.path,
        enabled: row.enabled,
        load_error,
    }
}

impl StorageStore {
    pub(crate) fn installed_skills_dir(&self) -> std::result::Result<PathBuf, String> {
        self.skill_dirs
            .iter()
            .find(|(source, _)| *source == "installed")
            .map(|(_, dir)| dir.clone())
            .ok_or_else(|| "installed skills directory is not configured".to_string())
    }

    pub(crate) async fn load_skills_impl(
        &self,
    ) -> std::result::Result<Vec<tessari_chat_ui::SkillItem>, String> {
        let skills = self.services.skills.clone();
        bridge(async move {
            let rows = skills.list().await.map_err(|error| error.to_string())?;
            Ok(rows.into_iter().map(to_skill_item).collect())
        })
        .await
    }

    pub(crate) async fn set_skill_enabled_impl(
        &self,
        id: String,
        enabled: bool,
    ) -> std::result::Result<Vec<tessari_chat_ui::SkillItem>, String> {
        let skills = self.services.skills.clone();
        bridge(async move {
            skills
                .set_enabled(&id, enabled)
                .await
                .map_err(|error| error.to_string())?;
            let rows = skills.list().await.map_err(|error| error.to_string())?;
            Ok(rows.into_iter().map(to_skill_item).collect())
        })
        .await
    }

    pub(crate) async fn refresh_skills_impl(
        &self,
    ) -> std::result::Result<Vec<tessari_chat_ui::SkillItem>, String> {
        let skills = self.services.skills.clone();
        let dirs = self.skill_dirs.clone();
        let plugins = self.plugins_service.clone();
        bridge(async move { refresh_skills_inner(skills, dirs, plugins).await }).await
    }

    /// Reads a registered skill's SKILL.md by (case-insensitive) name for
    /// the `/{skill}` composer command.
    pub(crate) async fn skill_markdown_impl(
        &self,
        name: String,
    ) -> std::result::Result<(String, String), String> {
        let skills = self.services.skills.clone();
        bridge(async move {
            let rows = skills.list().await.map_err(|error| error.to_string())?;
            let row = rows
                .into_iter()
                .find(|row| row.name.eq_ignore_ascii_case(name.trim()))
                .ok_or_else(|| format!("unknown skill: {name}"))?;
            skill_markdown_gate(&row.name, row.enabled)?;
            let file = std::path::Path::new(&row.path).join("SKILL.md");
            let text = std::fs::read_to_string(&file)
                .map_err(|error| format!("{}: {error}", file.display()))?;
            Ok((row.name, text))
        })
        .await
    }

    /// Persists a loaded skill as a system message so it applies to the
    /// whole conversation (the `/{skill}` command without arguments).
    pub(crate) async fn inject_skill_impl(
        &self,
        chat_id: ChatId,
        name: String,
        content: String,
    ) -> std::result::Result<tessari_chat_core::chats::Chat, String> {
        let chats = self.services.chats.clone();
        bridge(async move {
            chats
                .append_message(
                    chat_id,
                    Role::System,
                    format!("\u{2b21} [skill {name}]\n{content}"),
                    Vec::new(),
                )
                .await
                .map_err(|error| error.to_string())?;
            chats
                .get_chat(chat_id)
                .await
                .map_err(|error| error.to_string())
        })
        .await
    }

    pub(crate) async fn import_skill_impl(
        &self,
        file: String,
    ) -> std::result::Result<Vec<tessari_chat_ui::SkillItem>, String> {
        let skills = self.services.skills.clone();
        let dirs = self.skill_dirs.clone();
        let installed = self.installed_skills_dir()?;
        let plugins = self.plugins_service.clone();
        bridge(async move {
            let file_path = std::path::PathBuf::from(file);
            tokio::task::spawn_blocking(move || {
                tessari_chat_infrastructure::skills::import_skill_file(&file_path, &installed)
            })
            .await
            .map_err(|error| format!("skill import task failed: {error}"))??;
            refresh_skills_inner(skills, dirs, plugins).await
        })
        .await
    }

    pub(crate) async fn register_custom_skill_impl(
        &self,
        folder: String,
    ) -> std::result::Result<Vec<tessari_chat_ui::SkillItem>, String> {
        let skills = self.services.skills.clone();
        let dirs = self.skill_dirs.clone();
        let plugins = self.plugins_service.clone();
        bridge(async move {
            let skill_md = std::path::Path::new(&folder).join("SKILL.md");
            let text = std::fs::read_to_string(&skill_md)
                .map_err(|error| format!("SKILL.md not readable in {folder}: {error}"))?;
            let meta = tessari_chat_infrastructure::skills::parse_skill_md(&text);
            skills
                .register_custom(meta.name, meta.description, folder)
                .await
                .map_err(|error| error.to_string())?;
            refresh_skills_inner(skills, dirs, plugins).await
        })
        .await
    }
}

#[path = "todo.rs"]
pub(crate) mod todo;
pub(crate) mod todo_reminder;
#[cfg(test)]
mod todo_reminder_tests;
