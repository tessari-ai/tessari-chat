//! Plugin folder layout scanner (standard folders plus manifest overrides/merges).

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use serde_json::Value;

use super::command_files::collect_md_files;
use super::hooks_inventory::collect_command_hooks;
use super::manifest::{
    fallback_plugin_name, read_raw_manifest, resolve_plugin_rel, strings_from_value,
    validate_plugin_name,
};
use super::scan_parts::{
    merge_mcp_map, push_command_file, push_command_parts, push_skill_dir, scan_skills_container,
};

/// One plugin skill discovered on disk (namespaced `<plugin>:<local_name>`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScannedPluginSkill {
    /// Local skill name (without plugin prefix).
    pub local_name: String,
    /// Full namespaced skill name `<plugin>:<local_name>`.
    pub name: String,
    /// Description text.
    pub description: String,
    /// Directory containing `SKILL.md`.
    pub folder: String,
}

/// One plugin slash command discovered on disk or inline in manifest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScannedCommand {
    /// Local command name (subdirectories separated by `:`).
    pub local_name: String,
    /// Full namespaced command name `<plugin>:<local_name>`.
    pub name: String,
    /// Description text.
    pub description: String,
    /// Optional argument hint.
    pub argument_hint: Option<String>,
    /// Command template body (frontmatter stripped for `.md` files).
    pub body: String,
}

/// Parsed plugin folder contents (components namespaced by manifest/folder `name`).
#[derive(Debug, Clone, PartialEq)]
pub struct ParsedPlugin {
    /// Plugin namespace name.
    pub name: String,
    /// Description text.
    pub description: String,
    /// Version string (may be empty).
    pub version: String,
    /// Manifest `defaultEnabled` (defaults true).
    pub default_enabled: bool,
    /// Whether a plugin manifest existed.
    pub manifest_present: bool,
    /// Canonical plugin root directory string.
    pub plugin_dir: String,
    /// Skills found.
    pub skills: Vec<ScannedPluginSkill>,
    /// Commands found.
    pub commands: Vec<ScannedCommand>,
    /// Merged `.mcp.json` + manifest `mcpServers` raw JSON objects.
    pub mcp_servers: BTreeMap<String, Value>,
    /// Raw declarative rules from `hooks/tessari-hooks.json` and `tessariHooks`.
    pub declarative_rules_raw: Vec<Value>,
    /// External command hook summaries `(entry_key, command_preview)` (empty for native-source plugins).
    pub command_hooks: Vec<(String, String)>,
    /// Canonical command hooks JSON for capability fingerprint (empty object for native-source plugins).
    pub command_hooks_raw: Value,
    /// Non-fatal parse/path warnings (skipped items recorded here).
    pub warnings: Vec<String>,
}

impl ParsedPlugin {
    /// Capability fingerprint over MCP + external command hooks.
    pub fn capability_fingerprint(&self) -> String {
        super::command_files::capability_fingerprint(&self.mcp_servers, &self.command_hooks_raw)
    }
}

fn extract_rules_array(v: &Value) -> Vec<Value> {
    match v {
        Value::Array(a) => a.clone(),
        Value::Object(o) => o
            .get("hooks")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default(),
        _ => Vec::new(),
    }
}

/// Parses a plugin folder following Claude layout defaults, manifest merge/replace rules
/// and optional `.tessari-plugin/plugin.json` overlay.
pub fn parse_plugin_dir(root: &Path) -> Result<ParsedPlugin, String> {
    let canon = root
        .canonicalize()
        .map_err(|e| format!("plugin dir not accessible ({}): {e}", root.display()))?;
    if !canon.is_dir() {
        return Err(format!(
            "plugin path is not a directory: {}",
            canon.display()
        ));
    }
    let (raw_manifest, mut warnings) = read_raw_manifest(&canon)?;
    let manifest_name = raw_manifest.as_ref().and_then(|m| m.name.clone());
    let name = match manifest_name {
        Some(n) => {
            validate_plugin_name(&n)?;
            n
        }
        None => {
            let dir_name = canon
                .file_name()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| "plugin".to_string());
            fallback_plugin_name(&dir_name)
        }
    };

    let mut skills = Vec::new();
    let mut skill_seen = BTreeSet::new();
    let default_skills_dir = canon.join("skills");
    if default_skills_dir.is_dir() {
        scan_skills_container(
            &canon,
            &name,
            &default_skills_dir,
            &mut skills,
            &mut skill_seen,
        );
    }
    if let Some(m) = &raw_manifest {
        if let Some(sv) = &m.skills {
            if sv.is_string() || sv.is_array() {
                for rel in strings_from_value(sv) {
                    match resolve_plugin_rel(&canon, &rel, true) {
                        Ok(p) if p.join("SKILL.md").is_file() => {
                            push_skill_dir(&canon, &name, &p, &mut skills, &mut skill_seen);
                        }
                        Ok(p) if p.is_dir() => {
                            scan_skills_container(&canon, &name, &p, &mut skills, &mut skill_seen);
                        }
                        Ok(p) => warnings
                            .push(format!("skills path is not a directory: {}", p.display())),
                        Err(e) => warnings.push(format!("skill path skipped ({rel}): {e}")),
                    }
                }
            } else {
                warnings.push("manifest skills value must be a path string or array".to_string());
            }
        } else if !default_skills_dir.is_dir() && canon.join("SKILL.md").is_file() {
            push_skill_dir(&canon, &name, &canon, &mut skills, &mut skill_seen);
        }
    } else if !default_skills_dir.is_dir() && canon.join("SKILL.md").is_file() {
        push_skill_dir(&canon, &name, &canon, &mut skills, &mut skill_seen);
    }

    let mut commands = Vec::new();
    let mut cmd_seen = BTreeSet::new();
    match raw_manifest.as_ref().and_then(|m| m.commands.as_ref()) {
        None => {
            let default_cmds = canon.join("commands");
            if default_cmds.is_dir() {
                if let Ok(real_base) = default_cmds.canonicalize() {
                    for f in collect_md_files(&real_base) {
                        push_command_file(&real_base, &name, &f, &mut commands, &mut cmd_seen);
                    }
                }
            }
        }
        Some(Value::Object(map)) => {
            for (key, spec) in map {
                let source = spec.get("source").and_then(Value::as_str);
                let content = spec.get("content").and_then(Value::as_str);
                if source.is_some() == content.is_some() {
                    warnings.push(format!(
                        "commands entry {key} skipped (need source XOR content)"
                    ));
                    continue;
                }
                let desc = spec.get("description").and_then(Value::as_str);
                let hint = spec
                    .get("argumentHint")
                    .or_else(|| spec.get("argument-hint"))
                    .and_then(Value::as_str);
                if let Some(content) = content {
                    push_command_parts(
                        &name,
                        key.clone(),
                        desc,
                        hint,
                        content,
                        &mut commands,
                        &mut cmd_seen,
                    );
                } else if let Some(rel) = source {
                    match resolve_plugin_rel(&canon, rel, false) {
                        Ok(p) if p.is_file() => {
                            if let Ok(text) = std::fs::read_to_string(&p) {
                                push_command_parts(
                                    &name,
                                    key.clone(),
                                    desc,
                                    hint,
                                    &text,
                                    &mut commands,
                                    &mut cmd_seen,
                                );
                            }
                        }
                        Ok(_) => warnings.push(format!("command source {rel} is not a file")),
                        Err(e) => warnings.push(format!("command source skipped ({rel}): {e}")),
                    }
                }
            }
        }
        Some(other) => {
            for rel in strings_from_value(other) {
                match resolve_plugin_rel(&canon, &rel, false) {
                    Ok(p) if p.is_file() => {
                        if let Ok(text) = std::fs::read_to_string(&p) {
                            let stem = p
                                .file_stem()
                                .map(|s| s.to_string_lossy().into_owned())
                                .unwrap_or_else(|| rel.clone());
                            push_command_parts(
                                &name,
                                stem,
                                None,
                                None,
                                &text,
                                &mut commands,
                                &mut cmd_seen,
                            );
                        }
                    }
                    Ok(p) if p.is_dir() => {
                        if let Ok(real_base) = p.canonicalize() {
                            for f in collect_md_files(&real_base) {
                                push_command_file(
                                    &real_base,
                                    &name,
                                    &f,
                                    &mut commands,
                                    &mut cmd_seen,
                                );
                            }
                        }
                    }
                    Ok(p) => warnings.push(format!("commands path not found: {}", p.display())),
                    Err(e) => warnings.push(format!("commands path skipped ({rel}): {e}")),
                }
            }
        }
    }

    let mut mcp_servers = BTreeMap::new();
    let mcp_file = canon.join(".mcp.json");
    if mcp_file.is_file() {
        match std::fs::read_to_string(&mcp_file)
            .ok()
            .and_then(|t| serde_json::from_str::<Value>(&t).ok())
        {
            Some(v) => {
                let inner = v.get("mcpServers").unwrap_or(&v);
                if let Some(obj) = inner.as_object() {
                    merge_mcp_map(&mut mcp_servers, obj, &mut warnings);
                } else {
                    warnings.push(".mcp.json mcpServers must be an object".to_string());
                }
            }
            None => warnings.push(".mcp.json could not be parsed as JSON".to_string()),
        }
    }
    if let Some(ms) = raw_manifest.as_ref().and_then(|m| m.mcp_servers.as_ref()) {
        if let Some(obj) = ms.as_object() {
            merge_mcp_map(&mut mcp_servers, obj, &mut warnings);
        } else {
            warnings.push("manifest mcpServers must be an object".to_string());
        }
    }

    let mut declarative_rules_raw = Vec::new();
    let tfile = canon.join("hooks").join("tessari-hooks.json");
    if tfile.is_file() {
        match std::fs::read_to_string(&tfile)
            .ok()
            .and_then(|t| serde_json::from_str::<Value>(&t).ok())
        {
            Some(v) => declarative_rules_raw.extend(extract_rules_array(&v)),
            None => warnings.push("hooks/tessari-hooks.json is invalid JSON".to_string()),
        }
    }
    if let Some(th) = raw_manifest.as_ref().and_then(|m| m.tessari_hooks.as_ref()) {
        match th {
            Value::String(rel) => match resolve_plugin_rel(&canon, rel, false) {
                Ok(p) => match std::fs::read_to_string(&p)
                    .ok()
                    .and_then(|t| serde_json::from_str::<Value>(&t).ok())
                {
                    Some(v) => declarative_rules_raw.extend(extract_rules_array(&v)),
                    None => warnings.push(format!("tessariHooks file invalid JSON: {rel}")),
                },
                Err(e) => warnings.push(format!("tessariHooks path skipped ({rel}): {e}")),
            },
            Value::Array(_) => declarative_rules_raw.extend(extract_rules_array(th)),
            Value::Object(o) if o.get("hooks").is_some() => {
                declarative_rules_raw.extend(extract_rules_array(th))
            }
            _ => warnings.push("tessariHooks must be a ./path or an array of rules".to_string()),
        }
    }

    let native_hooks_declared = raw_manifest
        .as_ref()
        .and_then(|m| m.tessari_hooks.as_ref())
        .is_some()
        || canon.join(".tessari-plugin").join("plugin.json").is_file();
    let (command_hooks, command_hooks_raw) = if native_hooks_declared {
        (Vec::new(), Value::Object(serde_json::Map::new()))
    } else {
        collect_command_hooks(&canon, raw_manifest.as_ref().and_then(|m| m.hooks.as_ref()))
    };

    Ok(ParsedPlugin {
        name,
        description: raw_manifest
            .as_ref()
            .and_then(|m| m.description.clone())
            .unwrap_or_default(),
        version: raw_manifest
            .as_ref()
            .and_then(|m| m.version.clone())
            .unwrap_or_default(),
        default_enabled: raw_manifest
            .as_ref()
            .and_then(|m| m.default_enabled)
            .unwrap_or(true),
        manifest_present: raw_manifest.is_some(),
        plugin_dir: canon.to_string_lossy().into_owned(),
        skills,
        commands,
        mcp_servers,
        declarative_rules_raw,
        command_hooks,
        command_hooks_raw,
        warnings,
    })
}
