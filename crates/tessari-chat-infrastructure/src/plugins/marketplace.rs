//! `.claude-plugin/marketplace.json` parser and entry source model.

use std::path::{Path, PathBuf};

use serde_json::Value;

use super::manifest::validate_plugin_name;

/// Marketplace entry source kind.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MarketplaceSource {
    /// Relative directory path inside marketplace (string source).
    Relative(String),
    /// Git clone source (`github`, `url` or `git-subdir` with subdir).
    Git {
        /// Git URL to clone.
        url: String,
        /// Optional branch or tag ref.
        reference: Option<String>,
        /// Optional commit sha (informational in v1).
        sha: Option<String>,
        /// Optional subdirectory inside cloned repo (`git-subdir`).
        subdir: Option<String>,
    },
    /// Unsupported source (`npm`, `archive`, `command`, etc.) - never executed.
    Unsupported,
}

/// One marketplace plugin entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MarketplaceEntry {
    /// Entry name.
    pub name: String,
    /// Description.
    pub description: String,
    /// Version label (may be empty).
    pub version: String,
    /// Human source label.
    pub source_label: String,
    /// Parsed source.
    pub source: MarketplaceSource,
    /// Whether Tessari Chat can install this entry.
    pub supported: bool,
    /// Reason when `supported == false`.
    pub unsupported_reason: Option<String>,
}

/// Parsed marketplace manifest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MarketplaceManifest {
    /// Marketplace name.
    pub name: String,
    /// Description (empty when absent).
    pub description: String,
    /// Optional `metadata.pluginRoot` base for bare relative names.
    pub plugin_root: Option<String>,
    /// Plugin entries.
    pub entries: Vec<MarketplaceEntry>,
}

fn opt_str(v: &Value, key: &str) -> Option<String> {
    v.get(key).and_then(Value::as_str).map(str::to_string)
}

fn valid_git_url(url: &str) -> bool {
    !url.starts_with('-')
        && (url.starts_with("https://")
            || url.starts_with("http://")
            || url.starts_with("file://")
            || url.starts_with("git@"))
}

fn valid_subpath(path: &str) -> bool {
    !path.is_empty()
        && !path.starts_with('/')
        && !path.starts_with('-')
        && !path.split('/').any(|p| p == ".." || p.is_empty())
}

fn unsupported_entry(
    name: String,
    description: String,
    version: String,
    label: String,
    reason: String,
) -> MarketplaceEntry {
    MarketplaceEntry {
        name,
        description,
        version,
        source_label: label,
        source: MarketplaceSource::Unsupported,
        supported: false,
        unsupported_reason: Some(reason),
    }
}

fn parse_entry(v: &Value) -> Option<MarketplaceEntry> {
    let obj = v.as_object()?;
    let name = obj.get("name")?.as_str()?.to_string();
    if validate_plugin_name(&name).is_err() {
        return None;
    }
    let description = obj
        .get("description")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let version = obj
        .get("version")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let Some(source) = obj.get("source") else {
        return Some(unsupported_entry(
            name,
            description,
            version,
            "missing".to_string(),
            "entry missing source".to_string(),
        ));
    };
    if let Some(s) = source.as_str() {
        if s == "." || (s.starts_with("./") && valid_subpath(&s[2..])) {
            return Some(MarketplaceEntry {
                name,
                description,
                version,
                source_label: s.to_string(),
                source: MarketplaceSource::Relative(s.to_string()),
                supported: true,
                unsupported_reason: None,
            });
        }
        if valid_subpath(s) {
            return Some(MarketplaceEntry {
                name,
                description,
                version,
                source_label: s.to_string(),
                source: MarketplaceSource::Relative(s.to_string()),
                supported: true,
                unsupported_reason: None,
            });
        }
        return Some(unsupported_entry(
            name,
            description,
            version,
            s.to_string(),
            "relative source path is not contained (.. or absolute)".to_string(),
        ));
    }
    let kind = source.get("source").and_then(Value::as_str).unwrap_or("");
    match kind {
        "github" => {
            let repo = opt_str(source, "repo").unwrap_or_default();
            let parts: Vec<&str> = repo.split('/').collect();
            if parts.len() == 2 && !repo.starts_with('-') && valid_subpath(&repo) {
                return Some(MarketplaceEntry {
                    name,
                    description,
                    version,
                    source_label: format!("github:{repo}"),
                    source: MarketplaceSource::Git {
                        url: format!("https://github.com/{repo}.git"),
                        reference: opt_str(source, "ref"),
                        sha: opt_str(source, "sha"),
                        subdir: None,
                    },
                    supported: true,
                    unsupported_reason: None,
                });
            }
            Some(unsupported_entry(
                name,
                description,
                version,
                kind.to_string(),
                "github source needs owner/repo".to_string(),
            ))
        }
        "url" | "git-subdir" => {
            let url = opt_str(source, "url").unwrap_or_default();
            if !valid_git_url(&url) {
                return Some(unsupported_entry(
                    name,
                    description,
                    version,
                    kind.to_string(),
                    format!("{kind} url scheme not supported"),
                ));
            }
            let subdir = if kind == "git-subdir" {
                let p = opt_str(source, "path").unwrap_or_default();
                if !valid_subpath(&p) {
                    return Some(unsupported_entry(
                        name,
                        description,
                        version,
                        kind.to_string(),
                        "git-subdir path is not a contained relative path".to_string(),
                    ));
                }
                Some(p)
            } else {
                None
            };
            let label = match &subdir {
                Some(p) => format!("git-subdir:{url}#{p}"),
                None => format!("git:{url}"),
            };
            Some(MarketplaceEntry {
                name,
                description,
                version,
                source_label: label,
                source: MarketplaceSource::Git {
                    url,
                    reference: opt_str(source, "ref"),
                    sha: opt_str(source, "sha"),
                    subdir,
                },
                supported: true,
                unsupported_reason: None,
            })
        }
        other => Some(unsupported_entry(
            name,
            description,
            version,
            if other.is_empty() {
                "unknown".to_string()
            } else {
                other.to_string()
            },
            format!("unsupported marketplace source type: {other}"),
        )),
    }
}

/// Parses `marketplace.json` text into a typed manifest.
pub fn parse_marketplace_str(text: &str) -> Result<MarketplaceManifest, String> {
    let v: Value =
        serde_json::from_str(text).map_err(|e| format!("marketplace.json invalid JSON: {e}"))?;
    let obj = v
        .as_object()
        .ok_or_else(|| "marketplace.json must be a JSON object".to_string())?;
    let name = obj
        .get("name")
        .and_then(Value::as_str)
        .ok_or_else(|| "marketplace.json requires string name".to_string())?
        .to_string();
    validate_plugin_name(&name).map_err(|e| format!("invalid marketplace name: {e}"))?;
    if let Some(owner) = obj.get("owner") {
        let ok = owner
            .get("name")
            .and_then(Value::as_str)
            .is_some_and(|s| !s.trim().is_empty());
        if !ok {
            return Err("marketplace owner.name is required when owner is set".to_string());
        }
    }
    let plugin_root = obj
        .get("metadata")
        .and_then(|m| m.get("pluginRoot"))
        .and_then(Value::as_str)
        .map(str::to_string);
    let mut entries = Vec::new();
    if let Some(arr) = obj.get("plugins").and_then(Value::as_array) {
        for item in arr {
            if let Some(e) = parse_entry(item) {
                entries.push(e);
            }
        }
    }
    Ok(MarketplaceManifest {
        name,
        description: obj
            .get("description")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string(),
        plugin_root,
        entries,
    })
}

/// Loads `marketplace.json` preferring `.tessari-plugin/marketplace.json`, then
/// `.claude-plugin/marketplace.json`, root fallback `marketplace.json`, or a direct
/// `.json` file path. Returns `(manifest_file, manifest)`.
pub fn load_marketplace(path: &Path) -> Result<(PathBuf, MarketplaceManifest), String> {
    let p = if path.is_file() {
        path.to_path_buf()
    } else if path
        .join(".tessari-plugin")
        .join("marketplace.json")
        .is_file()
    {
        path.join(".tessari-plugin").join("marketplace.json")
    } else if path
        .join(".claude-plugin")
        .join("marketplace.json")
        .is_file()
    {
        path.join(".claude-plugin").join("marketplace.json")
    } else if path.join("marketplace.json").is_file() {
        path.join("marketplace.json")
    } else {
        return Err(format!(
            "marketplace.json not found under {}",
            path.display()
        ));
    };
    let text = std::fs::read_to_string(&p).map_err(|e| format!("read marketplace.json: {e}"))?;
    Ok((p, parse_marketplace_str(&text)?))
}
