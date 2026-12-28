//! Store launch units (pure code-motion split from store.rs).

use super::*;

impl StorageStore {
    pub(crate) async fn load_model_impl(
        &self,
        path: String,
        preset: LoadPreset,
        context_tokens: u64,
        accelerators: tessari_chat_ui::views::Accelerators,
    ) -> std::result::Result<String, String> {
        self.load_model_impl_with_engine(path, preset, context_tokens, accelerators, None)
            .await
    }

    pub(crate) async fn load_model_impl_with_engine(
        &self,
        path: String,
        preset: LoadPreset,
        context_tokens: u64,
        accelerators: tessari_chat_ui::views::Accelerators,
        engine_override: Option<String>,
    ) -> std::result::Result<String, String> {
        let _ = preset;
        // The launch (child process + health wait) needs the tokio runtime;
        // the caller is the GPUI executor, so the work is bridged.
        let active = self.active.clone();
        let engines_root = self.engines_root.clone();
        let engines_service = self.services.engines.clone();
        let settings_service = self.services.settings.clone();
        let settings_for_cloud_clear = settings_service.clone();
        let event_log = self.event_log.clone();
        let log_file = self.log_file.clone();
        let result: std::result::Result<String, String> = bridge(async move {
            let route = route_load(std::path::Path::new(&path))?;
            if let Some(ref chosen) = engine_override {
                let family = match route {
                    LoadRoute::LlamaCpp => tessari_chat_ui::engine_choice::EngineFamily::Gguf,
                    LoadRoute::Mlx => tessari_chat_ui::engine_choice::EngineFamily::Mlx,
                    LoadRoute::Strata => tessari_chat_ui::engine_choice::EngineFamily::Strata,
                    LoadRoute::Qwen4Fast => tessari_chat_ui::engine_choice::EngineFamily::Qwen4Fast,
                    LoadRoute::Basalt => tessari_chat_ui::engine_choice::EngineFamily::Basalt,
                };
                tessari_chat_ui::engine_choice::validate_engine_override(chosen, family)?;
            }
            let port: u16 = std::env::var("TESSARI_CHAT_PORT")
                .ok()
                .and_then(|value| value.parse().ok())
                .unwrap_or(47931);
            let label = path
                .strip_prefix("strata://")
                .map(str::to_string)
                .or_else(|| {
                    PathBuf::from(&path)
                        .file_stem()
                        .map(|stem| stem.to_string_lossy().into_owned())
                })
                .unwrap_or_else(|| "model".to_string());
            match route {
                LoadRoute::LlamaCpp => {
                    // Candidate llama-server builds in priority order: the
                    // user's preferred provider, then stock llama.cpp, then
                    // the other llama-server-compatible providers, then the
                    // dev fallback bundle. A model the first build cannot
                    // load — e.g. a Bonsai GGUF (Ternary-Bonsai quant) that
                    // only Prism understands, which the user hit on Atomic's
                    // build — falls through to the next candidate instead of
                    // failing the whole launch.
                    let preferred = settings_service
                        .get::<tessari_chat_ui::AppSettings>("app_settings")
                        .await
                        .ok()
                        .flatten()
                        .unwrap_or_default()
                        .gguf_engine;
                    let turbo_kv = accelerators.kv_cache.is_turbo();
                    let mut candidates = gguf_candidate_binaries(
                        &engines_root,
                        &preferred,
                        turbo_kv,
                        engine_override.as_deref(),
                    )?;
                    // Turbo KV needs the TurboQuant binary up front: stock and
                    // Prism builds reject turbo3/turbo4 after a slow start.
                    if engine_override.is_none() && turbo_kv && candidates.is_empty() {
                        record_event(
                            &event_log,
                            &log_file,
                            "load",
                            "auto-installing turboquant: turbo KV cache chip requested",
                        );
                        let release =
                            tessari_chat_infrastructure::engines::manifest::turboquant_release()
                                .await
                                .map_err(|error| error.to_string())?;
                        let installed =
                            tessari_chat_infrastructure::engines::manifest::install_manifest_engine(
                                "turboquant", &release, &engines_root,
                            )
                            .await
                            .map_err(|error| error.to_string())?;
                        engines_service
                            .register(
                                "turboquant".to_string(),
                                tessari_chat_storage::engines::EngineKind::Language,
                                installed.tag.clone(),
                                installed.install_path.to_string_lossy().into_owned(),
                                release.asset_url.clone(),
                            )
                            .await
                            .map_err(|error| error.to_string())?;
                        candidates.push(
                            installed.install_path.join("bin").join(
                                tessari_chat_infrastructure::engines::server_binary_name(),
                            ),
                        );
                    }
                    if engine_override.is_none() && candidates.is_empty() && !turbo_kv {
                        // Nothing installed anywhere: the newest known
                        // prebuilt stock llama.cpp is installed automatically.
                        let release =
                            tessari_chat_infrastructure::engines::latest_release()
                                .await
                                .map_err(|error| error.to_string())?
                                .ok_or_else(|| {
                                    "no prebuilt llama.cpp build for this platform".to_string()
                                })?;
                        let installed =
                            tessari_chat_infrastructure::engines::install_llamacpp(
                                &release,
                                &engines_root,
                            )
                            .await
                            .map_err(|error| error.to_string())?;
                        engines_service
                            .register(
                                "llama.cpp".to_string(),
                                tessari_chat_storage::engines::EngineKind::Language,
                                installed.tag.clone(),
                                installed.install_path.to_string_lossy().into_owned(),
                                release.asset_url.clone(),
                            )
                            .await
                            .map_err(|error| error.to_string())?;
                        candidates.push(
                            installed.install_path.join("bin").join(
                                tessari_chat_infrastructure::engines::server_binary_name(),
                            ),
                        );
                    }
                    // The drafter rides the same launch; a missing file fails
                    // here rather than inside the server start.
                    if let Some(drafter) = &accelerators.drafter {
                        if !PathBuf::from(&drafter.model).exists() {
                            return Err("draft model file does not exist".to_string());
                        }
                    }
                    let companion_mmproj =
                        tessari_chat_infrastructure::models_companions::companion_mmproj_for(
                            std::path::Path::new(&path),
                        );
                    let build_engine = |binary: &PathBuf| {
                        let mut placement = match preset {
                            LoadPreset::Balanced => {
                                tessari_chat_core::engines::MemoryPlacement::balanced()
                            }
                            LoadPreset::FullPerformance => {
                                tessari_chat_core::engines::MemoryPlacement::full_performance()
                            }
                            LoadPreset::LeaveRoom => {
                                tessari_chat_core::engines::MemoryPlacement::leave_room_for_my_work()
                            }
                        };
                        placement.context_tokens = u32::try_from(context_tokens / 1024)
                            .map(|k| k.saturating_mul(1024))
                            .unwrap_or(u32::MAX);
                        // Explicit accelerator choices (W-X2) override the
                        // preset's defaults: GPU offload always, threads when
                        // set, mlock as an OR.
                        placement.gpu_layers = accelerators.gpu_layers;
                        if accelerators.threads > 0 {
                            placement.threads = accelerators.threads;
                        }
                        placement.keep_in_ram = placement.keep_in_ram || accelerators.mlock;
                        // W-X4: KV-cache quantization and flash attention.
                        placement.cache_type_k = accelerators.kv_cache;
                        placement.cache_type_v = accelerators.kv_cache;
                        placement.flash_attention = accelerators.flash_attn;
                        // W-X4 tiering: Full RAM defeats the memory-map so the
                        // whole model stays resident (no SSD paging).
                        placement.allow_ssd_spill = accelerators.ssd_spill;
                        placement.moe_cache_mib = accelerators.moe_cache_mib;
                        placement.experts_in_ram = accelerators.experts_in_ram;
                        let mut engine =
                            tessari_chat_infrastructure::engines::LlamaCppEngine::new(
                                EngineId::new("embedded"),
                                binary,
                                &path,
                                port,
                            )
                            .map_err(|error| error.to_string())?
                            .with_placement(placement);
                        if let Some(drafter) = accelerators.drafter.clone() {
                            engine = engine.with_drafter(drafter);
                        }
                        if let Some(mmproj) = &companion_mmproj {
                            engine = engine.with_mmproj(mmproj.clone());
                        }
                        Ok(engine)
                    };
                    let mut last_error = "no llama-server candidate available".to_string();
                    let mut engine = None;
                    for binary in &candidates {
                        record_event(
                            &event_log,
                            &log_file,
                            "load",
                            &format!("GGUF attempt via {}", binary.display()),
                        );
                        // A construction error (validation) is identical for
                        // every build — abort instead of retrying.
                        let candidate = match build_engine(binary) {
                            Ok(candidate) => candidate,
                            Err(error) => {
                                last_error = error;
                                break;
                            }
                        };
                        match candidate.start().await {
                            Ok(()) => {
                                engine = Some(candidate);
                                break;
                            }
                            Err(error) => {
                                last_error = error.to_string();
                                record_event(
                                    &event_log,
                                    &log_file,
                                    "error",
                                    &format!(
                                        "GGUF via {} failed: {last_error}",
                                        binary.display()
                                    ),
                                );
                            }
                        }
                    }
                    // Every installed build rejected the model file itself —
                    // the signature of tensor types only Prism loads (Bonsai).
                    // Prism is small: install it and try once, so an unknown
                    // quant "just works" without a trip to the Engines page.
                    if engine_override.is_none()
                        && engine.is_none()
                        && !turbo_kv
                        && last_error.contains("failed to load model")
                    {
                        let prism_tried = candidates
                            .iter()
                            .any(|binary| binary.to_string_lossy().contains("prism"));
                        if !prism_tried {
                            record_event(
                                &event_log,
                                &log_file,
                                "load",
                                "auto-installing prism: the model was rejected by every installed build",
                            );
                            let attempt = async {
                                let release = tessari_chat_infrastructure::engines::manifest::prism_release()
                                    .await
                                    .map_err(|error| error.to_string())?;
                                let installed = tessari_chat_infrastructure::engines::manifest::install_manifest_engine(
                                    "prism", &release, &engines_root,
                                )
                                .await
                                .map_err(|error| error.to_string())?;
                                engines_service
                                    .register(
                                        "prism".to_string(),
                                        tessari_chat_storage::engines::EngineKind::Language,
                                        installed.tag.clone(),
                                        installed.install_path.to_string_lossy().into_owned(),
                                        release.asset_url.clone(),
                                    )
                                    .await
                                    .map_err(|error| error.to_string())?;
                                Ok::<PathBuf, String>(
                                    installed.install_path.join("bin").join(
                                        tessari_chat_infrastructure::engines::server_binary_name(),
                                    ),
                                )
                            };
                            match attempt.await {
                                Ok(binary) => {
                                    if let Ok(candidate) = build_engine(&binary) {
                                        if let Err(error) = candidate.start().await {
                                            last_error = error.to_string();
                                        } else {
                                            engine = Some(candidate);
                                        }
                                    }
                                }
                                Err(error) => {
                                    last_error =
                                        format!("{last_error} (prism auto-install failed: {error})");
                                }
                            }
                        }
                    }
                    let Some(engine) = engine else {
                        let hint = if turbo_kv {
                            turbo_kv_failure_hint(true)
                        } else if last_error.contains("failed to load model") {
                            " — this build cannot read the model's tensor types; install Prism (Engines page) for Bonsai models"
                        } else {
                            ""
                        };
                        return Err(format!("{last_error}{hint}"));
                    };
                    let mut slot = active.write().await;
                    slot.engine = Some(Arc::new(engine));
                    slot.id = EngineId::new("embedded");
                    slot.label = label.clone();
                    Ok(label)
                }
                LoadRoute::Mlx => {
                    if !cfg!(target_os = "macos") {
                        return Err("the MLX engine runs on macOS (Apple Silicon) only".to_string());
                    }
                    let python = tessari_chat_infrastructure::engines::resolve_mlx_runtime(&engines_root)
                        .await
                        .map(|info| info.python)
                        .ok_or_else(|| {
                            "no Python runtime with mlx-lm >=3.11 found (use Install on Engines -> MLX)".to_string()
                        })?;
                    // mlx_lm wants the model directory; a picked weights file
                    // resolves to its parent.
                    let model_arg = {
                        let picked = PathBuf::from(&path);
                        if picked.is_dir() {
                            path.clone()
                        } else {
                            picked
                                .parent()
                                .map(|parent| parent.to_string_lossy().into_owned())
                                .unwrap_or(path)
                        }
                    };
                    let mut engine = tessari_chat_infrastructure::engines::MlxEngine::new(
                        EngineId::new("mlx"),
                        python,
                        model_arg,
                        port,
                    )
                    .map_err(|error| error.to_string())?;
                    // Speculative decoding rides the same launch (mlx-lm ≥
                    // 0.21, same-tokenizer draft pairs).
                    if let Some(drafter) = accelerators.drafter {
                        engine = engine.with_draft(drafter);
                    }
                    engine.start().await.map_err(|error| error.to_string())?;
                    let mut slot = active.write().await;
                    slot.engine = Some(Arc::new(engine));
                    slot.id = EngineId::new("mlx");
                    slot.label = label.clone();
                    Ok(label)
                }
                LoadRoute::Strata => {
                    let binary = tessari_chat_infrastructure::engines::resolve_strata()
                        .ok_or_else(|| {
                            "strata CLI not found (set TESSARI_CHAT_STRATA)".to_string()
                        })?;
                    // Installed Strata model (`strata://<name>`). The
                    // preferred path is the install run-config served by
                    // serve/server.py — exactly what the Strata app launches;
                    // it never consults the feed, so a feed rename cannot
                    // redirect the launch at a different model or start a
                    // multi-GB download. Only when no install config exists
                    // (files moved, non-standard layout) fall back to the
                    // feed token with the CLI's "Did you mean" repair.
                    let installed_name = path.strip_prefix("strata://").map(str::to_string);
                    let install_config = installed_name
                        .as_deref()
                        .and_then(tessari_chat_infrastructure::engines::strata_models::install_config);
                    let mut size_for_launch = install_config
                        .is_none()
                        .then(|| installed_name.clone())
                        .flatten();
                    if size_for_launch.is_some() {
                        use tessari_chat_infrastructure::engines::strata_models::did_you_mean;
                        let probe = tokio::process::Command::new(&binary)
                            .args([
                                "launch",
                                "--model",
                                size_for_launch.as_deref().unwrap_or_default(),
                                "--plan",
                            ])
                            .output()
                            .await;
                        if let Ok(output) = probe {
                            let stderr = String::from_utf8_lossy(&output.stderr);
                            if !output.status.success() {
                                if let Some(suggestion) = did_you_mean(&stderr) {
                                    size_for_launch = Some(suggestion);
                                }
                            }
                        }
                        record_event(
                            &event_log,
                            &log_file,
                            "load",
                            &format!("strata model {} -> size {}", path, size_for_launch.as_deref().unwrap_or("?")),
                        );
                    }
                    // W-X4 accelerators ride the same launch: the KV chip maps
                    // to `--kv` (Strata format names), a drafter selects MTP
                    // with the chosen tokens-per-verify-window.
                    if accelerators.draft_tokens > 7 {
                        record_event(
                            &event_log,
                            &log_file,
                            "load",
                            "strata MTP draft window chip 8 capped to native MTP maximum 7 tokens",
                        );
                    }
                    let options = tessari_chat_infrastructure::engines::StrataOptions {
                        kv: Some(accelerators.kv_cache.as_strata_kv().to_string()),
                        drafting: if accelerators.dflash2 {
                            tessari_chat_infrastructure::engines::StrataDrafting::Dflash2
                        } else {
                            tessari_chat_infrastructure::engines::StrataDrafting::Mtp
                        },
                        draft_tokens: Some(accelerators.draft_tokens.clamp(1, 7)),
                        ..tessari_chat_infrastructure::engines::StrataOptions::default()
                    };
                    let engine = tessari_chat_infrastructure::engines::StrataEngine::new(
                        EngineId::new("strata"),
                        binary,
                        path.clone(),
                        port,
                        context_tokens,
                        options,
                    )
                    .map_err(|error| error.to_string())?;
                    let engine = match (install_config, size_for_launch) {
                        (Some(config), _) => engine.with_install_config(config),
                        (None, Some(size)) => engine.with_model_size(size),
                        (None, None) => engine,
                    }
                    .with_runtime_dir(engines_root.join(".strata-runtime"));
                    engine.start().await.map_err(|error| error.to_string())?;
                    if engine.is_attached() {
                        record_event(
                            &event_log,
                            &log_file,
                            "load",
                            &format!("attached to already running strata server on port {port}; no new launch overrides applied"),
                        );
                    }
                    let mut slot = active.write().await;
                    slot.engine = Some(Arc::new(engine));
                    slot.id = EngineId::new("strata");
                    slot.label = label.clone();
                    Ok(label)
                }
                            LoadRoute::Qwen4Fast => {
                    let (engine, label) =
                        super::sidecars::launch_q4fast_pack(&path, &engines_root, context_tokens)
                            .await?;
                    let mut slot = active.write().await;
                    if let Some(prev) = slot.engine.take() {
                        prev.shutdown().await;
                    }
                    slot.engine = Some(engine);
                    slot.id = EngineId::new("qwen4_fast");
                    slot.label = label.clone();
                    Ok(label)
                }
                LoadRoute::Basalt => {
                    let ctx_tokens = context_tokens.max(
                        tessari_chat_infrastructure::engines::basalt::BASALT_MIN_CONTEXT,
                    );
                    let (engine, label) =
                        super::sidecars::launch_basalt_pack(&path, &engines_root, ctx_tokens)
                            .await?;
                    let mut slot = active.write().await;
                    if let Some(prev) = slot.engine.take() {
                        prev.shutdown().await;
                    }
                    slot.engine = Some(engine);
                    slot.id = EngineId::new("basalt");
                    slot.label = label.clone();
                    Ok(label)
                }
}
        })
        .await;
        super::startup_restore::complete_local_load_result(&settings_for_cloud_clear, result).await
    }
}

/// Resolves candidate llama-server binaries for an optional explicit provider override.
pub(crate) fn gguf_candidate_binaries(
    engines_root: &std::path::Path,
    preferred: &str,
    turbo_kv: bool,
    engine_override: Option<&str>,
) -> std::result::Result<Vec<PathBuf>, String> {
    if let Some(chosen) = engine_override {
        if !tessari_chat_ui::engine_choice::is_llama_provider_id(chosen) {
            return Err(format!(
                "engine '{chosen}' is not a llama-server provider for GGUF models"
            ));
        }
        if let Some(bin) = newest_registry_binary(engines_root, chosen) {
            return Ok(vec![bin]);
        }
        if chosen == "llama.cpp" {
            if let Some(fb) = llama_server_binary() {
                return Ok(vec![fb]);
            }
        }
        return Err(format!(
            "selected engine '{chosen}' is not installed on this computer"
        ));
    }
    let provider_ids = tessari_chat_infrastructure::engines::manifest::llama_candidate_provider_ids(
        turbo_kv, preferred,
    );
    let mut candidates: Vec<PathBuf> = Vec::new();
    for id in &provider_ids {
        if id.is_empty() {
            continue;
        }
        if let Some(binary) = newest_registry_binary(engines_root, id) {
            if !candidates.contains(&binary) {
                candidates.push(binary);
            }
        }
    }
    if !turbo_kv {
        if let Some(fallback) = llama_server_binary() {
            if !candidates.contains(&fallback) {
                candidates.push(fallback);
            }
        }
    }
    Ok(candidates)
}
