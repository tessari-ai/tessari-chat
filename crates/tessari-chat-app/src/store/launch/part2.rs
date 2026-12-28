//! Store launch units (pure code-motion split from store.rs).

use super::*;

/// llama-server binary for the embedded runtime (dev default: reuse a local build).
pub fn llama_server_binary() -> Option<PathBuf> {
    if let Ok(custom) = std::env::var("TESSARI_CHAT_LLAMA_SERVER") {
        let path = PathBuf::from(custom);
        if path.exists() {
            return Some(path);
        }
    }
    let home = std::env::var_os("HOME").map(PathBuf::from)?;
    let candidate = home
        .join("Library/Application Support/Atomic Chat/data/llamacpp-upstream/backends/b13494/macos-arm64/build/bin/llama-server");
    candidate.exists().then_some(candidate)
}

/// Picks the engine family from the model path (W-X3 format routing).
pub(crate) fn route_load(path: &std::path::Path) -> Result<LoadRoute, String> {
    // `strata://<size>` names an INSTALLED Strata model (run config) — one
    // entry per model, like the Strata app shows, not one per file.
    if path.to_string_lossy().starts_with("strata://") {
        return Ok(LoadRoute::Strata);
    }
    if path
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
    {
        return Ok(LoadRoute::LlamaCpp);
    }
    if path
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("strata"))
    {
        return Ok(LoadRoute::Strata);
    }
    if path
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("basalt"))
    {
        return Ok(LoadRoute::Basalt);
    }
    if path.is_dir() {
        if tessari_chat_infrastructure::engines::strata_group::is_strata_model_dir(path) {
            return Ok(LoadRoute::Strata);
        }
        if tessari_chat_infrastructure::engines::qwen4_fast::is_q4fast_pack_dir(path) {
            return Ok(LoadRoute::Qwen4Fast);
        }
        return Ok(LoadRoute::Mlx);
    }
    if path
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("safetensors"))
    {
        return Ok(LoadRoute::Mlx);
    }
    Err(format!(
        "no engine available for model format: {}",
        path.display()
    ))
}

/// Parses the supported-levels list out of a reasoning_effort rejection, when
/// the server names one (LM Studio/llama.cpp: `supported levels: low, medium,
/// xhigh`). Returns None for any other error.
pub(crate) fn parse_supported_efforts(error: &str) -> Option<Vec<String>> {
    let lower = error.to_ascii_lowercase();
    let start = lower
        .find("supported levels:")
        .map(|at| at + "supported levels:".len())
        .or_else(|| {
            lower
                .find("supported efforts are")
                .map(|at| at + "supported efforts are".len())
        })?;
    // The list ends at the first JSON/string boundary after it.
    let tail = &error[start..];
    let end = tail.find(['"', '}', '\n', '\r']).unwrap_or(tail.len());
    let cleaned = tail[..end]
        .trim()
        .trim_end_matches('.')
        .replace(" and ", ",");
    let levels = cleaned
        .split(',')
        .map(str::trim)
        .map(|level| level.trim_matches(|ch: char| ch == '\'').trim().to_string())
        .filter(|level| !level.is_empty())
        .collect::<Vec<_>>();
    if levels.is_empty() {
        None
    } else {
        Some(levels)
    }
}

/// The newest installed binary of a registry engine family
/// (`<engines_root>/<id>/<tag>/bin/<server binary>`), picked by the numeric
/// part of the tag. Manifest providers (turboquant, prism) install into the
/// same layout, so one scanner serves them all.
pub(crate) fn newest_registry_binary(engines_root: &std::path::Path, id: &str) -> Option<PathBuf> {
    let tags = std::fs::read_dir(engines_root.join(id)).ok()?;
    let mut best: Option<(u32, PathBuf)> = None;
    for entry in tags.flatten() {
        let bin = entry
            .path()
            .join("bin")
            .join(tessari_chat_infrastructure::engines::server_binary_name());
        if !bin.is_file() {
            continue;
        }
        let tag = entry.file_name().to_string_lossy().into_owned();
        // Tags are `b13638` (llama.cpp), `b10269-1.7.0` (TurboQuant) and
        // `prism-b12387-38ae4ab` (Prism): the build number is the first
        // digit run after a `b`.
        let number = tag.find('b').map(|at| &tag[at + 1..]).and_then(|rest| {
            rest.chars()
                .take_while(|ch| ch.is_ascii_digit())
                .collect::<String>()
                .parse::<u32>()
                .ok()
        });
        let Some(number) = number else { continue };
        if best
            .as_ref()
            .is_none_or(|(best_number, _)| number > *best_number)
        {
            best = Some((number, bin));
        }
    }
    best.map(|(_, bin)| bin)
}

/// Starts the Ollama server (`ollama serve`, detached) when the CLI is
/// installed but nothing answers on 11434. Returns (running, models).
pub(crate) async fn start_ollama_inner() -> Result<(bool, Vec<String>), String> {
    if let Some(models) = tessari_chat_infrastructure::engines::paths::ollama_models().await {
        return Ok((true, models));
    }
    let binary = tessari_chat_infrastructure::engines::paths::resolve_ollama()
        .ok_or_else(|| "ollama CLI not found on this system".to_string())?;
    tokio::process::Command::new(&binary)
        .arg("serve")
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
        .map_err(|error| format!("ollama serve launch: {error}"))?;
    for _ in 0..30 {
        if let Some(models) = tessari_chat_infrastructure::engines::paths::ollama_models().await {
            return Ok((true, models));
        }
        tokio::time::sleep(std::time::Duration::from_millis(500)).await;
    }
    Err("ollama did not start answering on 127.0.0.1:11434 within 15 s".to_string())
}

/// Points the active engine at the local Ollama server (first served
/// model) and returns its label.
pub(crate) async fn connect_ollama_inner(
    engines: tessari_chat_storage::engines::EnginesService,
    active: Arc<tokio::sync::RwLock<ActiveEngine>>,
    event_log: &Arc<std::sync::Mutex<std::collections::VecDeque<String>>>,
    log_file: &std::path::Path,
) -> Result<String, String> {
    let _ = tessari_chat_infrastructure::engines::paths::ollama_models()
        .await
        .ok_or_else(|| "ollama not answering on 127.0.0.1:11434".to_string())?;
    let chat_models = tessari_chat_infrastructure::engines::paths::ollama_chat_models()
        .await
        .unwrap_or_default();
    let model = chat_models
        .first()
        .ok_or_else(|| {
            "ollama serves no chat models — pull one first (ollama pull <model>)".to_string()
        })?
        .clone();
    let id = format!("ollama|{model}");
    engines
        .register(
            id,
            tessari_chat_storage::engines::EngineKind::Remote,
            model.clone(),
            String::new(),
            "http://127.0.0.1:11434/v1".to_string(),
        )
        .await
        .map_err(|error| error.to_string())?;
    let engine = tessari_chat_infrastructure::engines::OpenAiCompatibleEngine::new(
        EngineId::new("remote"),
        "http://127.0.0.1:11434/v1",
        model.clone(),
    )
    .map_err(|error| error.to_string())?;
    let mut slot = active.write().await;
    slot.engine = Some(Arc::new(engine));
    slot.id = EngineId::new("remote");
    slot.label = model.clone();
    record_event(
        event_log,
        log_file,
        "load",
        &format!("connected ollama model {model}"),
    );
    Ok(model)
}

pub(crate) fn to_engine_item(
    row: tessari_chat_storage::engines::EngineRecord,
) -> tessari_chat_ui::EngineItem {
    // Remote endpoints keep the base URL in the source field; surface it as
    // the install path so the UI can show it.
    let install_path = if row.kind == tessari_chat_storage::engines::EngineKind::Remote {
        row.source_url.clone()
    } else {
        row.install_path
    };
    tessari_chat_ui::EngineItem {
        id: row.id,
        kind: row.kind.as_str().to_string(),
        version: row.version,
        install_path,
    }
}

/// UI settings <-> storage record conversions (string encodings keep serde
/// off the UI/core enums; the storage row lives in the `model_settings`
/// keyspace).
pub(crate) fn record_from_settings(
    settings: &tessari_chat_ui::ModelLoadSettings,
) -> tessari_chat_storage::model_settings::ModelSettingsRecord {
    tessari_chat_storage::model_settings::ModelSettingsRecord {
        model_path: String::new(),
        preset: match settings.preset {
            tessari_chat_ui::views::LoadPreset::Balanced => "balanced",
            tessari_chat_ui::views::LoadPreset::FullPerformance => "full",
            tessari_chat_ui::views::LoadPreset::LeaveRoom => "room",
        }
        .to_string(),
        context_k: settings.context_k,
        gpu_layers: match settings.gpu_layers {
            tessari_chat_core::engines::GpuLayers::All => "all".to_string(),
            tessari_chat_core::engines::GpuLayers::None => "none".to_string(),
            tessari_chat_core::engines::GpuLayers::Count(count) => format!("count:{count}"),
        },
        threads: settings.threads,
        mlock: settings.mlock,
        draft_model_path: settings.draft_model_path.clone(),
        draft_max_tokens: settings.draft_max_tokens,
        cache_k: cache_flag(settings.kv_cache).to_string(),
        cache_v: cache_flag(settings.kv_cache).to_string(),
        flash_attn: settings.flash_attn,
        ssd_spill: settings.ssd_spill,
        moe_cache_mib: settings.moe_cache_mib,
        experts_in_ram: settings.experts_in_ram,
        drafting: if settings.dflash2 {
            "dflash2".to_string()
        } else {
            "mtp".to_string()
        },
    }
}

pub(crate) fn cache_flag(cache_type: tessari_chat_core::engines::CacheType) -> &'static str {
    cache_type.as_flag_value()
}

pub(crate) fn turbo_kv_failure_hint(turbo_kv: bool) -> &'static str {
    if turbo_kv {
        " - TurboQuant engine is required for turbo3/turbo4 KV cache (check turboquant install or network)"
    } else {
        ""
    }
}

pub(crate) fn settings_from_record(
    record: tessari_chat_storage::model_settings::ModelSettingsRecord,
) -> Option<tessari_chat_ui::ModelLoadSettings> {
    let preset = match record.preset.as_str() {
        "balanced" => tessari_chat_ui::views::LoadPreset::Balanced,
        "full" => tessari_chat_ui::views::LoadPreset::FullPerformance,
        "room" => tessari_chat_ui::views::LoadPreset::LeaveRoom,
        _ => return None,
    };
    let gpu_layers = match record.gpu_layers.as_str() {
        "all" => tessari_chat_core::engines::GpuLayers::All,
        "none" => tessari_chat_core::engines::GpuLayers::None,
        value => {
            let count = value.strip_prefix("count:")?.parse().ok()?;
            tessari_chat_core::engines::GpuLayers::Count(count)
        }
    };
    let cache = |value: &str| match value {
        "q8_0" => Some(tessari_chat_core::engines::CacheType::Q8_0),
        "q4_0" => Some(tessari_chat_core::engines::CacheType::Q4_0),
        "turbo3" => Some(tessari_chat_core::engines::CacheType::Turbo3),
        "turbo4" => Some(tessari_chat_core::engines::CacheType::Turbo4),
        "f16" => Some(tessari_chat_core::engines::CacheType::F16),
        _ => None,
    };
    Some(tessari_chat_ui::ModelLoadSettings {
        preset,
        context_k: record.context_k,
        gpu_layers,
        threads: record.threads,
        mlock: record.mlock,
        draft_model_path: record.draft_model_path,
        draft_max_tokens: record.draft_max_tokens,
        kv_cache: cache(&record.cache_k)?,
        flash_attn: record.flash_attn,
        ssd_spill: record.ssd_spill,
        moe_cache_mib: record.moe_cache_mib,
        experts_in_ram: record.experts_in_ram,
        dflash2: record.drafting == "dflash2",
    })
}

impl StorageStore {
    pub(crate) fn models_base_root(&self) -> PathBuf {
        self.discovery
            .tessari_root()
            .and_then(|p| p.parent().map(|b| b.to_path_buf()))
            .unwrap_or_else(tessari_chat_constants::models_dir::default_models_data_root)
    }

    pub(crate) fn effective_models_root(&self, setting: &str) -> PathBuf {
        tessari_chat_constants::models_dir::models_root(&self.models_base_root(), setting)
    }

    #[cfg(test)]
    pub(crate) fn debug_models_resolution_for_test(&self) -> (PathBuf, PathBuf, PathBuf, PathBuf) {
        let cached = self
            .models_dir_setting
            .read()
            .map(|g| g.clone())
            .unwrap_or_default();
        let eff = self.effective_models_root(&cached);
        let skills = self
            .skill_dirs
            .first()
            .map(|(_, p)| p.clone())
            .unwrap_or_default();
        (
            eff,
            self.engines_root.clone(),
            skills,
            self.models_base_root(),
        )
    }

    pub(crate) fn stream_hf_download(
        &self,
        repo_id: &str,
        file: String,
        dest_dir: std::path::PathBuf,
    ) -> futures::stream::BoxStream<'static, std::result::Result<DownloadEvent, String>> {
        let stream = {
            let _runtime = tokio_runtime().enter();
            tessari_chat_infrastructure::hf::download_file(repo_id, &file, dest_dir)
        };
        use futures::StreamExt;
        stream
            .map(|event| {
                event.map(|progress| match progress {
                    tessari_chat_infrastructure::hf::DownloadProgress::Total(total) => {
                        DownloadEvent::Total { total }
                    }
                    tessari_chat_infrastructure::hf::DownloadProgress::Bytes(downloaded) => {
                        DownloadEvent::Progress { downloaded }
                    }
                    tessari_chat_infrastructure::hf::DownloadProgress::Finished(_) => {
                        DownloadEvent::Finished
                    }
                })
            })
            .boxed()
    }

    pub(crate) async fn search_catalog_impl(
        &self,
        query: &str,
    ) -> std::result::Result<Vec<tessari_chat_ui::ModelSearchItem>, String> {
        self.search_catalog_author(None, query).await
    }

    pub(crate) async fn search_catalog_author_impl(
        &self,
        author: Option<String>,
        query: &str,
    ) -> std::result::Result<Vec<tessari_chat_ui::ModelSearchItem>, String> {
        let query = query.to_string();
        bridge(async move {
            tessari_chat_infrastructure::hf::search_models_filtered(author.as_deref(), &query, 25)
                .await
                .map(|models| {
                    models
                        .into_iter()
                        .map(|model| tessari_chat_ui::ModelSearchItem {
                            repo_id: model.id,
                            downloads: model.downloads,
                            likes: model.likes,
                            last_modified: model.last_modified,
                        })
                        .collect()
                })
        })
        .await
    }

    pub(crate) async fn load_engines_impl(
        &self,
    ) -> std::result::Result<Vec<tessari_chat_ui::EngineItem>, String> {
        self.load_engines_with_mlx_deps(
            tessari_chat_infrastructure::engines::MlxInstallDeps::real(),
        )
        .await
    }

    /// The newest installable version of a manifest provider — the label the
    /// Engines page shows next to its Install button.
    pub(crate) async fn provider_latest_tag_impl(
        &self,
        id: String,
    ) -> std::result::Result<String, String> {
        bridge(async move {
            tessari_chat_infrastructure::engines::manifest::provider_release(&id)
                .await
                .map(|release| release.tag)
                .map_err(|error| error.to_string())
        })
        .await
    }
}
