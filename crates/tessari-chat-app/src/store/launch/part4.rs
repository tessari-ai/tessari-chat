//! Store launch units (pure code-motion split from store.rs).

use super::*;

impl StorageStore {
    pub(crate) async fn context_window_impl(&self) -> Option<u64> {
        let active = self.active.read().await;
        active
            .engine
            .as_ref()
            .and_then(|engine| engine.context_window())
    }

    pub(crate) async fn discover_models_impl(
        &self,
    ) -> std::result::Result<Vec<ModelListItem>, String> {
        // Settings of models that no longer exist on disk are dropped here
        // (periodic prune, cheap: one list plus per-row existence checks).
        let _ = self.services.model_settings.prune_missing().await;
        // Weights that belong to a Strata run config. The disk scan would
        // list them as standalone GGUF models next to the `strata://`
        // entries (the same model twice, under two names) — the run config
        // IS the model, like in the Strata app, so the raw files are hidden.
        let managed = tessari_chat_infrastructure::engines::strata_models::managed_model_dirs();
        let loaded_settings = self.load_app_settings().await;
        let scan_root = self.effective_models_root(&loaded_settings.models_dir);
        let scan_discovery = self.discovery.with_models_root_path(scan_root.clone());
        // Files under `<models root>/strata/<model folder>/` are parts and sidecars of ONE
        // Strata model folder; collapse each download folder to one row, like Strata's own folder view.
        let strata_root =
            tessari_chat_constants::models_dir::scoped_models_dir(&scan_root, "strata");
        let default_root =
            tessari_chat_constants::models_dir::models_root(&self.models_base_root(), "");
        let default_strata_root =
            tessari_chat_constants::models_dir::scoped_models_dir(&default_root, "strata");
        let roots = if default_root == scan_root {
            vec![scan_root.clone()]
        } else {
            vec![default_root.clone(), scan_root.clone()]
        };
        let mut collected = Vec::new();
        for root in roots {
            let disc = tessari_chat_infrastructure::models_discovery::ModelDiscovery::with_only_tessari_root(
                root.clone(),
            )
            .scan();
            let sr = tessari_chat_constants::models_dir::scoped_models_dir(&root, "strata");
            collected.extend(
                tessari_chat_infrastructure::engines::strata_group::group_strata_download_folders(
                    &sr, disc,
                ),
            );
        }
        collected.extend(scan_discovery.scan().into_iter().filter(|m| {
            m.source != tessari_chat_infrastructure::models_discovery::ModelSource::Tessari
        }));
        let scanned =
            tessari_chat_infrastructure::models_discovery::dedup_discovered_models(collected);
        let mut items: Vec<ModelListItem> = scanned
            .into_iter()
            .filter(|model| {
                // Sidecars of a Strata model set (drafter, mmproj, PLE,
                // MTP/vision packs, `.done` markers) and vision mmproj projectors are not
                // standalone models; they are listed on the main model's expanded row.
                let sidecar = !model.path.is_dir()
                    && (tessari_chat_infrastructure::models_companions::is_companion_weight_name(
                        model
                            .path
                            .file_name()
                            .and_then(|name| name.to_str())
                            .unwrap_or_default(),
                    )
                        || tessari_chat_infrastructure::models_companions::is_strata_metal_runtime_file(
                            &model.path,
                        ));
                !sidecar && !managed.iter().any(|dir| model.path.starts_with(dir))
            })
            .map(|model| {
                let companions = tessari_chat_infrastructure::models_companions::companions_for_entry(
                    &model.path,
                )
                .into_iter()
                .map(|c| tessari_chat_ui::views::ModelCompanionItem {
                    label: c.role.to_string(),
                    file_name: c.file_name,
                    size_bytes: c.size_bytes,
                })
                .collect();
                ModelListItem {
                    name: model.name,
                    path: model.path.to_string_lossy().into_owned(),
                    size_bytes: model.size_bytes,
                    source: model.source.as_str(),
                    publisher: model.publisher,
                    engine: match route_load(&model.path) {
                        Ok(LoadRoute::LlamaCpp) => "llama.cpp",
                        Ok(LoadRoute::Mlx) => "MLX",
                        Ok(LoadRoute::Strata) => "Strata",
                        Err(_) => "unknown",
                    },
                    companions,
                }
            })
            .collect();
        // Installed Strata models: `strata models list` names ONE entry per
        // model (the run config) — the same view the Strata app shows,
        // launched with all its sidecars and tuning via `strata launch`.
        // The subprocess needs the tokio reactor; `discover_models` runs on
        // the GPUI executor, so the call is bridged onto the shared runtime
        // (an unbridged `tokio::process` here panicked with "no reactor
        // running" and aborted the app at startup).
        let mut covered_folder_paths: Vec<String> = Vec::new();
        if let Some(binary) = tessari_chat_infrastructure::engines::resolve_strata() {
            let disk_map = bridge(async {
                Ok::<_, String>(
                    tessari_chat_infrastructure::engines::strata_python::fetch_strata_installed_disk_bytes()
                        .await,
                )
            })
            .await
            .unwrap_or_default();
            let listing = bridge(async move {
                let output = tokio::process::Command::new(&binary)
                    .args(["models", "list"])
                    .output()
                    .await
                    .map_err(|error| error.to_string())?;
                if !output.status.success() {
                    return Err(format!("strata models list exited with {}", output.status));
                }
                Ok::<_, String>(String::from_utf8_lossy(&output.stdout).into_owned())
            })
            .await;
            if let Ok(stdout) = listing {
                for model in
                    tessari_chat_infrastructure::engines::strata_models::parse_models_list(&stdout)
                {
                    let folder = tessari_chat_infrastructure::engines::strata_models::install_config(
                        &model.name,
                    )
                    .and_then(|cfg| std::fs::read_to_string(cfg).ok())
                    .and_then(|raw| {
                        serde_json::from_str::<serde_json::Value>(&raw).ok()
                    })
                    .and_then(|val| {
                        let args: Vec<String> = val
                            .get("args")
                            .and_then(serde_json::Value::as_array)
                            .map(|arr| {
                                arr.iter()
                                    .filter_map(|a| a.as_str().map(str::to_string))
                                    .collect()
                            })
                            .unwrap_or_default();
                        tessari_chat_infrastructure::engines::strata_group::model_folder_for_strata_args(
                            &strata_root,
                            &args,
                        )
                        .or_else(|| {
                            tessari_chat_infrastructure::engines::strata_group::model_folder_for_strata_args(
                                &default_strata_root,
                                &args,
                            )
                        })
                    });
                    let companions = folder
                        .as_ref()
                        .map(|dir| {
                            tessari_chat_infrastructure::models_companions::companions_for_entry(
                                dir,
                            )
                            .into_iter()
                            .map(|c| tessari_chat_ui::views::ModelCompanionItem {
                                label: c.role.to_string(),
                                file_name: c.file_name,
                                size_bytes: c.size_bytes,
                            })
                            .collect()
                        })
                        .unwrap_or_default();
                    if let Some(f) = folder {
                        covered_folder_paths.push(f.to_string_lossy().into_owned());
                    }
                    let size_bytes = disk_map
                        .get(&model.name)
                        .copied()
                        .filter(|bytes| *bytes > 0)
                        .unwrap_or_else(|| {
                            tessari_chat_infrastructure::engines::strata_models::install_config(
                                &model.name,
                            )
                            .and_then(|path| std::fs::read_to_string(path).ok())
                            .map(|text| {
                                tessari_chat_infrastructure::engines::strata_catalog::fallback_config_size_bytes(
                                    &text,
                                )
                            })
                            .unwrap_or(0)
                        });
                    items.push(ModelListItem {
                        name: model.name.clone(),
                        path: format!("strata://{}", model.size),
                        size_bytes,
                        source: "strata",
                        publisher: None,
                        engine: "Strata",
                        companions,
                    });
                }
            }
        }
        // Drop folder rows already represented by their installed Strata run-config entry
        // (the `strata://` row launches via the exact install config and lists companions).
        items.retain(|item| !covered_folder_paths.contains(&item.path));
        // Name first; for equal names the run-config entry leads so the
        // dedup below keeps it and drops the raw-weights row.
        items.sort_by(|a, b| {
            a.name.cmp(&b.name).then_with(|| {
                b.path
                    .starts_with("strata://")
                    .cmp(&a.path.starts_with("strata://"))
            })
        });
        // A Strata model and its on-disk weights can share a display name;
        // the run-config entry wins, the raw file row drops.
        items.dedup_by(|a, b| {
            a.name == b.name && (a.path.starts_with("strata://") || b.path.starts_with("strata://"))
        });
        items.dedup_by(|a, b| a.path == b.path);
        Ok(items)
    }

    pub(crate) async fn delete_model_impl(&self, path: String) -> std::result::Result<(), String> {
        // Single local file unlink, or a grouped model folder strictly inside the
        // configured models root (never a collection root or outside directory).
        let target = std::path::PathBuf::from(&path);
        if target.is_dir() {
            let settings = self.load_app_settings().await;
            let models_root = self.effective_models_root(&settings.models_dir);
            let canonical_root = std::fs::canonicalize(&models_root).map_err(|e| e.to_string())?;
            let canonical_target = std::fs::canonicalize(&target).map_err(|e| e.to_string())?;
            let rel = canonical_target
                .strip_prefix(&canonical_root)
                .map_err(|_| "model folder is outside the configured models folder".to_string())?;
            if rel.components().count() < 2 {
                return Err(
                    "refusing to delete a models collection folder; only a model's own folder can be deleted"
                        .to_string(),
                );
            }
            std::fs::remove_dir_all(&canonical_target).map_err(|e| e.to_string())?;
        } else {
            std::fs::remove_file(&target).map_err(|e| e.to_string())?;
        }
        self.services
            .model_settings
            .remove(&path)
            .await
            .map_err(|error| error.to_string())
    }

    pub(crate) async fn unload_model_impl(&self) -> std::result::Result<(), String> {
        // Terminating the sidecar and clearing the slot is engine work:
        // bridged onto the shared runtime like every other engine call.
        let active = self.active.clone();
        bridge(async move {
            // Take the engine out and drop the write guard before awaiting
            // the shutdown (no lock held across the suspension point).
            let engine = {
                let mut slot = active.write().await;
                slot.label = "No model loaded".to_string();
                slot.engine.take()
            };
            if let Some(engine) = engine {
                engine.shutdown().await;
            }
            Ok(())
        })
        .await
    }

    pub(crate) async fn ollama_status_impl(
        &self,
    ) -> std::result::Result<(bool, bool, Vec<String>), String> {
        bridge(async move { Ok(ollama_status_inner().await) }).await
    }

    /// Strata presence: (CLI installed, binary path, version line, installed
    /// model count). Probed when the Engines page opens.
    pub(crate) async fn strata_status_impl(
        &self,
    ) -> std::result::Result<(bool, String, String, usize), String> {
        bridge(async move {
            let Some(binary) = tessari_chat_infrastructure::engines::resolve_strata() else {
                return Ok((false, String::new(), String::new(), 0));
            };
            let path = binary.display().to_string();
            let version = tokio::process::Command::new(&binary)
                .arg("--version")
                .output()
                .await
                .ok()
                .filter(|output| output.status.success())
                .map(|output| {
                    let line = String::from_utf8_lossy(&output.stdout);
                    // "strata 0.2.40 (build 0.1.92; python 3.12.15 at
                    // /Applications/...)" — keep the leading "strata X.Y.Z"
                    // and drop the long parenthetical.
                    let short = line.split(" (build").next().unwrap_or_default();
                    short.trim().chars().take(60).collect()
                })
                .unwrap_or_default();
            let models = tokio::process::Command::new(&binary)
                .args(["models", "list"])
                .output()
                .await
                .ok()
                .filter(|output| output.status.success())
                .map(|output| {
                    tessari_chat_infrastructure::engines::strata_models::parse_models_list(
                        &String::from_utf8_lossy(&output.stdout),
                    )
                    .len()
                })
                .unwrap_or(0);
            Ok((true, path, version, models))
        })
        .await
    }

    pub(crate) async fn start_ollama_impl(
        &self,
    ) -> std::result::Result<(bool, Vec<String>), String> {
        let event_log = self.event_log.clone();
        let log_file = self.log_file.clone();
        bridge(async move {
            let result = start_ollama_inner().await;
            if let Err(error) = &result {
                record_event(&event_log, &log_file, "error", &format!("ollama: {error}"));
            }
            result
        })
        .await
    }

    pub(crate) async fn connect_ollama_impl(&self) -> std::result::Result<String, String> {
        let engines = self.services.engines.clone();
        let active = self.active.clone();
        let event_log = self.event_log.clone();
        let log_file = self.log_file.clone();
        bridge(async move { connect_ollama_inner(engines, active, &event_log, &log_file).await })
            .await
    }
}
