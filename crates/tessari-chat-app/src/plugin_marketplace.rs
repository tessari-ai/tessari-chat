//! Marketplace registry persistence (in `SettingsService`), add/update/remove.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use tessari_chat_infrastructure::plugins::{load_marketplace, MarketplaceSource};
use tessari_chat_storage::plugins::PluginsService;
use tessari_chat_storage::settings::SettingsService;
use tessari_chat_ui::plugin_state::{MarketplaceEntryItem, MarketplaceItem, PluginOverviewData};

use crate::plugin_fs::safe_folder_slug;

pub(crate) use crate::plugin_market_install::install_marketplace_entry;

/// Settings key holding the JSON array of stored marketplaces.
pub(crate) const MARKETPLACES_KEY: &str = "plugins.marketplaces";

/// Stored marketplace registration (relative `./source` paths resolve against `market_root`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct StoredMarketplace {
    pub name: String,
    pub market_root: String,
    pub manifest_path: String,
    pub is_git: bool,
    pub git_root: Option<String>,
}

pub(crate) async fn load_stored(settings: &SettingsService) -> Vec<StoredMarketplace> {
    settings
        .get(MARKETPLACES_KEY)
        .await
        .ok()
        .flatten()
        .unwrap_or_default()
}

async fn save_stored(settings: &SettingsService, list: &[StoredMarketplace]) -> Result<(), String> {
    settings
        .set(MARKETPLACES_KEY, &list)
        .await
        .map_err(|e| e.to_string())
}

/// Resolves a marketplace relative `./path` or bare entry name against `market_root` with containment.
pub(crate) fn resolve_market_relative(
    market_root: &Path,
    plugin_root_opt: Option<&str>,
    raw: &str,
) -> Result<PathBuf, String> {
    let raw = raw.trim();
    if raw.is_empty() || raw.starts_with('/') || raw.split('/').any(|p| p == "..") {
        return Err(format!("marketplace relative path is not contained: {raw}"));
    }
    let candidate = if raw == "." {
        market_root.to_path_buf()
    } else if let Some(sub) = raw.strip_prefix("./") {
        market_root.join(sub)
    } else {
        match plugin_root_opt.map(str::trim).filter(|s| !s.is_empty()) {
            Some(pr) => market_root.join(pr).join(raw),
            None => market_root.join(raw),
        }
    };
    let root_real = market_root
        .canonicalize()
        .map_err(|e| format!("canonicalize marketplace root: {e}"))?;
    let cand_real = candidate
        .canonicalize()
        .map_err(|e| format!("marketplace relative source not found ({raw}): {e}"))?;
    if !cand_real.starts_with(&root_real) {
        return Err(format!(
            "relative plugin source escapes marketplace root: {raw}"
        ));
    }
    Ok(cand_real)
}

/// Builds UI marketplace items (never mutates DB).
pub(crate) async fn marketplace_items(settings: &SettingsService) -> Vec<MarketplaceItem> {
    let stored = load_stored(settings).await;
    let mut out = Vec::with_capacity(stored.len());
    for sm in stored {
        match load_marketplace(Path::new(&sm.manifest_path)) {
            Ok((_, m)) => {
                let entries: Vec<MarketplaceEntryItem> = m
                    .entries
                    .iter()
                    .map(|e| {
                        let mut supported = e.supported;
                        let mut reason = e.unsupported_reason.clone();
                        if supported {
                            if let MarketplaceSource::Relative(raw) = &e.source {
                                if let Err(err) = resolve_market_relative(
                                    Path::new(&sm.market_root),
                                    m.plugin_root.as_deref(),
                                    raw,
                                ) {
                                    supported = false;
                                    reason = Some(err);
                                }
                            }
                        }
                        MarketplaceEntryItem {
                            name: e.name.clone(),
                            description: e.description.clone(),
                            version: e.version.clone(),
                            source_label: e.source_label.clone(),
                            supported,
                            unsupported_reason: reason,
                        }
                    })
                    .collect();
                out.push(MarketplaceItem {
                    name: sm.name.clone(),
                    description: if m.description.is_empty() {
                        sm.market_root.clone()
                    } else {
                        m.description.clone()
                    },
                    local_root: sm.market_root.clone(),
                    is_git: sm.is_git,
                    entries,
                });
            }
            Err(err) => out.push(MarketplaceItem {
                name: sm.name.clone(),
                description: format!("Cannot read marketplace manifest: {err}"),
                local_root: sm.market_root.clone(),
                is_git: sm.is_git,
                entries: Vec::new(),
            }),
        }
    }
    out
}

pub(crate) async fn add_marketplace(
    svc: &PluginsService,
    settings: &SettingsService,
    plugins_root: &Path,
    source: &str,
) -> Result<PluginOverviewData, String> {
    let src = source.trim();
    if src.is_empty() || src.starts_with('-') {
        return Err(
            "marketplace source must be a non-empty path or git URL (no leading '-')".to_string(),
        );
    }
    let mut stored = load_stored(settings).await;
    let (sm, manifest_name) = if Path::new(src).exists() {
        let cp = Path::new(src)
            .canonicalize()
            .map_err(|e| format!("canonicalize marketplace path: {e}"))?;
        let (manifest_path, manifest) = load_marketplace(&cp)?;
        let market_root = if cp.is_file() {
            let parent_dir = cp
                .parent()
                .map(Path::to_path_buf)
                .unwrap_or_else(|| cp.clone());
            let base_dir = if matches!(
                parent_dir.file_name().and_then(|s| s.to_str()),
                Some(".tessari-plugin") | Some(".claude-plugin")
            ) {
                parent_dir
                    .parent()
                    .map(Path::to_path_buf)
                    .unwrap_or_else(|| parent_dir.clone())
            } else {
                parent_dir
            };
            base_dir
                .canonicalize()
                .map_err(|e| format!("canonicalize marketplace parent: {e}"))?
        } else {
            cp.clone()
        };
        (
            StoredMarketplace {
                name: manifest.name.clone(),
                market_root: market_root.to_string_lossy().into_owned(),
                manifest_path: manifest_path.to_string_lossy().into_owned(),
                is_git: false,
                git_root: None,
            },
            manifest.name,
        )
    } else {
        let home = crate::plugin_install::canonical_home(plugins_root)?;
        let mkt_dir = home.join(".marketplaces");
        std::fs::create_dir_all(&mkt_dir).map_err(|e| format!("create marketplaces dir: {e}"))?;
        let dest = mkt_dir.join(safe_folder_slug(src));
        if dest.exists() {
            return Err(format!(
                "marketplace clone folder {} already exists",
                dest.display()
            ));
        }
        if let Err(e) = crate::plugin_git::git_clone(src, None, &dest).await {
            let _ = std::fs::remove_dir_all(&dest);
            return Err(e);
        }
        match load_marketplace(&dest) {
            Ok((manifest_path, manifest)) => {
                let canon_dest = dest
                    .canonicalize()
                    .map_err(|e| format!("canon dest: {e}"))?;
                let sm = StoredMarketplace {
                    name: manifest.name.clone(),
                    market_root: canon_dest.to_string_lossy().into_owned(),
                    manifest_path: manifest_path.to_string_lossy().into_owned(),
                    is_git: true,
                    git_root: Some(canon_dest.to_string_lossy().into_owned()),
                };
                (sm, manifest.name)
            }
            Err(e) => {
                let _ = std::fs::remove_dir_all(&dest);
                return Err(e);
            }
        }
    };
    if stored.iter().any(|s| s.name == manifest_name) {
        if sm.is_git {
            if let Some(gr) = &sm.git_root {
                let _ = std::fs::remove_dir_all(gr);
            }
        }
        return Err(format!("marketplace {manifest_name} is already added"));
    }
    stored.push(sm);
    save_stored(settings, &stored).await?;
    crate::plugin_install::finish_overview(svc, settings, plugins_root).await
}

pub(crate) async fn update_marketplace(
    svc: &PluginsService,
    settings: &SettingsService,
    plugins_root: &Path,
    name: &str,
) -> Result<PluginOverviewData, String> {
    let mut stored = load_stored(settings).await;
    let found = stored
        .iter_mut()
        .find(|s| s.name == name)
        .ok_or_else(|| format!("marketplace not found: {name}"))?;
    if found.is_git {
        if let Some(gr) = &found.git_root {
            crate::plugin_git::git_pull(Path::new(gr)).await?;
        }
    }
    let root_p = Path::new(&found.market_root);
    if let Ok((mp, _)) = load_marketplace(root_p) {
        found.manifest_path = mp.to_string_lossy().into_owned();
    }
    save_stored(settings, &stored).await?;
    crate::plugin_install::finish_overview(svc, settings, plugins_root).await
}

pub(crate) async fn remove_marketplace(
    svc: &PluginsService,
    settings: &SettingsService,
    plugins_root: &Path,
    name: &str,
) -> Result<PluginOverviewData, String> {
    let mut stored = load_stored(settings).await;
    stored.retain(|s| s.name != name);
    save_stored(settings, &stored).await?;
    crate::plugin_install::finish_overview(svc, settings, plugins_root).await
}
