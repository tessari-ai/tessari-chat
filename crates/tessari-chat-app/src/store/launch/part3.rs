//! Store launch units (pure code-motion split from store.rs).

use super::*;

impl StorageStore {
    pub(crate) async fn list_strata_catalog_impl(
        &self,
    ) -> std::result::Result<Vec<tessari_chat_ui::model_tabs::StrataCatalogRow>, String> {
        bridge(async move {
            let items =
                tessari_chat_infrastructure::engines::strata_python::fetch_strata_catalog().await?;
            Ok(items
                .into_iter()
                .map(|item| tessari_chat_ui::model_tabs::StrataCatalogRow {
                    family: item.family,
                    family_title: item.family_title,
                    model: item.model,
                    catalog_id: item.catalog_id,
                    about: item.about,
                    download_bytes: item.download_bytes,
                    ram_needed_gb: item.ram_needed_gb,
                    on_this_pc: item.on_this_pc,
                    installed: item.installed,
                })
                .collect())
        })
        .await
    }

    pub(crate) fn download_strata_model_impl(
        &self,
        family: String,
        model: String,
        catalog_id: String,
        expected_total: u64,
    ) -> futures::stream::BoxStream<'static, std::result::Result<DownloadEvent, String>> {
        let cached_setting = self
            .models_dir_setting
            .read()
            .map(|g| g.clone())
            .unwrap_or_default();
        let root = self.effective_models_root(&cached_setting);
        let raw_folder = if catalog_id.trim().is_empty() {
            format!("{family}-{model}")
        } else {
            catalog_id
        };
        let folder = tessari_chat_infrastructure::engines::strata_catalog::safe_model_folder_name(
            &raw_folder,
        );
        let models_dir =
            tessari_chat_constants::models_dir::scoped_models_dir(&root, "strata").join(folder);
        let stream = {
            let _runtime = tokio_runtime().enter();
            tessari_chat_infrastructure::engines::strata_download_stream::download_strata_stream(
                &family,
                &model,
                models_dir,
                expected_total,
            )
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

    pub(crate) async fn catalog_files_impl(
        &self,
        repo_id: &str,
    ) -> std::result::Result<Vec<tessari_chat_ui::CatalogFileInfo>, String> {
        let repo = repo_id.to_string();
        bridge(async move {
            tessari_chat_infrastructure::hf::list_model_files(&repo)
                .await
                .map(|files| {
                    files
                        .into_iter()
                        .map(|file| tessari_chat_ui::CatalogFileInfo {
                            name: file.name,
                            size_bytes: file.size_bytes,
                        })
                        .collect()
                })
        })
        .await
    }

    pub(crate) async fn models_dir_apply_impl(
        &self,
        candidate: String,
    ) -> std::result::Result<String, String> {
        let normalized = tessari_chat_constants::models_dir::validate_models_dir_input(&candidate)?;
        if !normalized.is_empty() {
            let dir = PathBuf::from(&normalized);
            bridge(async move {
                match tokio::fs::metadata(&dir).await {
                    Ok(meta) if !meta.is_dir() => {
                        return Err(format!(
                            "Models folder is not a directory: {}",
                            dir.display()
                        ));
                    }
                    Ok(_) => {}
                    Err(_) => {
                        tokio::fs::create_dir_all(&dir).await.map_err(|e| {
                            format!("Cannot create models folder {}: {e}", dir.display())
                        })?;
                    }
                }
                let probe = dir.join(format!(
                    ".tessari-md-write-probe-{}",
                    tessari_chat_types::ChatId::new()
                ));
                match tokio::fs::OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(&probe)
                    .await
                {
                    Ok(file) => {
                        drop(file);
                        let _ = tokio::fs::remove_file(&probe).await;
                    }
                    Err(e) => {
                        return Err(format!(
                            "Models folder is not writable {}: {e}",
                            dir.display()
                        ));
                    }
                }
                Ok(())
            })
            .await?;
        }
        let mut settings = self.load_app_settings().await;
        settings.models_dir = normalized.clone();
        self.save_app_settings(&settings).await?;
        Ok(normalized)
    }

    pub(crate) async fn list_engine_releases_impl(
        &self,
    ) -> std::result::Result<Vec<(String, u64)>, String> {
        bridge(async move {
            tessari_chat_infrastructure::engines::list_releases(5)
                .await
                .map(|releases| {
                    releases
                        .into_iter()
                        .map(|release| (release.tag, release.asset_size / 1_048_576))
                        .collect()
                })
                .map_err(|error| error.to_string())
        })
        .await
    }

    pub(crate) async fn install_engine_impl(
        &self,
        tag: String,
    ) -> std::result::Result<Vec<tessari_chat_ui::EngineItem>, String> {
        let engines = self.services.engines.clone();
        let engines_root = self.engines_root.clone();
        bridge(async move {
            let release = tessari_chat_infrastructure::engines::latest_release()
                .await
                .map_err(|error| error.to_string())?
                .filter(|release| tag.is_empty() || release.tag == tag)
                .ok_or_else(|| format!("no installable llama.cpp build found for tag {tag}"))?;
            let installed =
                tessari_chat_infrastructure::engines::install_llamacpp(&release, &engines_root)
                    .await
                    .map_err(|error| error.to_string())?;
            let previous = engines
                .get("llama.cpp")
                .await
                .map_err(|error| error.to_string())?;
            engines
                .register(
                    "llama.cpp".to_string(),
                    tessari_chat_storage::engines::EngineKind::Language,
                    installed.tag.clone(),
                    installed.install_path.to_string_lossy().into_owned(),
                    release.asset_url.clone(),
                )
                .await
                .map_err(|error| error.to_string())?;
            // The new build smoke-ran: only now drop the previous install.
            if let Some(previous) = previous {
                if previous.install_path != installed.install_path {
                    let old = std::path::PathBuf::from(&previous.install_path);
                    if old.exists() {
                        tessari_chat_infrastructure::engines::remove_install(&old)
                            .await
                            .map_err(|error| error.to_string())?;
                    }
                }
            }
            engines.list().await.map_err(|error| error.to_string())
        })
        .await
        .map(|rows| rows.into_iter().map(to_engine_item).collect())
    }

    pub(crate) async fn remove_engine_impl(
        &self,
        id: String,
    ) -> std::result::Result<Vec<tessari_chat_ui::EngineItem>, String> {
        let engines = self.services.engines.clone();
        bridge(async move {
            if let Some(record) = engines.get(&id).await.map_err(|error| error.to_string())? {
                let path = std::path::PathBuf::from(&record.install_path);
                if path.exists() {
                    tessari_chat_infrastructure::engines::remove_install(&path)
                        .await
                        .map_err(|error| error.to_string())?;
                }
            }
            engines
                .remove(&id)
                .await
                .map_err(|error| error.to_string())?;
            engines.list().await.map_err(|error| error.to_string())
        })
        .await
        .map(|rows| rows.into_iter().map(to_engine_item).collect())
    }

    /// Installs (or updates) a manifest-driven engine provider —
    /// `turboquant`, `prism` or `atomic-engine` (research/2026-12-23
    /// -atomic-chat-engines.md) — and returns the refreshed registry.
    pub(crate) async fn install_provider_engine_impl(
        &self,
        id: String,
    ) -> std::result::Result<Vec<tessari_chat_ui::EngineItem>, String> {
        let engines = self.services.engines.clone();
        let engines_root = self.engines_root.clone();
        bridge(async move {
            let release = tessari_chat_infrastructure::engines::manifest::provider_release(&id)
                .await
                .map_err(|error| error.to_string())?;
            let installed =
                tessari_chat_infrastructure::engines::manifest::install_manifest_engine(
                    &id,
                    &release,
                    &engines_root,
                )
                .await
                .map_err(|error| error.to_string())?;
            let previous = engines.get(&id).await.map_err(|error| error.to_string())?;
            engines
                .register(
                    id,
                    tessari_chat_storage::engines::EngineKind::Language,
                    installed.tag.clone(),
                    installed.install_path.to_string_lossy().into_owned(),
                    release.asset_url.clone(),
                )
                .await
                .map_err(|error| error.to_string())?;
            // The new build smoke-ran: only now drop the previous install.
            if let Some(previous) = previous {
                if previous.install_path != installed.install_path {
                    let old = std::path::PathBuf::from(&previous.install_path);
                    if old.exists() {
                        tessari_chat_infrastructure::engines::remove_install(&old)
                            .await
                            .map_err(|error| error.to_string())?;
                    }
                }
            }
            engines.list().await.map_err(|error| error.to_string())
        })
        .await
        .map(|rows| rows.into_iter().map(to_engine_item).collect())
    }

    /// Installs the MLX runtime (`mlx-lm`, user site) so the MLX sidecar
    /// engine can spawn `mlx_lm.server`; returns the refreshed registry.
    pub(crate) async fn install_mlx_impl(
        &self,
    ) -> std::result::Result<Vec<tessari_chat_ui::EngineItem>, String> {
        self.install_mlx_with_mlx_deps(tessari_chat_infrastructure::engines::MlxInstallDeps::real())
            .await
    }

    pub(crate) async fn save_remote_engine_impl(
        &self,
        id: String,
        url: String,
        model: String,
    ) -> std::result::Result<Vec<tessari_chat_ui::EngineItem>, String> {
        let engines = self.services.engines.clone();
        bridge(async move {
            engines
                .register(
                    id,
                    tessari_chat_storage::engines::EngineKind::Remote,
                    model,
                    String::new(),
                    url,
                )
                .await
                .map_err(|error| error.to_string())?;
            engines.list().await.map_err(|error| error.to_string())
        })
        .await
        .map(|rows| rows.into_iter().map(to_engine_item).collect())
    }

    pub(crate) async fn connect_remote_engine_impl(
        &self,
        id: String,
    ) -> std::result::Result<String, String> {
        let record = self
            .services
            .engines
            .get(&id)
            .await
            .map_err(|error| error.to_string())?
            .ok_or_else(|| format!("engine not found: {id}"))?;
        let active = self.active.clone();
        let model = record.version.clone();
        bridge(async move {
            let engine = tessari_chat_infrastructure::engines::OpenAiCompatibleEngine::new(
                EngineId::new("remote"),
                record.source_url.clone(),
                model.clone(),
            )
            .map_err(|error| error.to_string())?;
            let mut slot = active.write().await;
            slot.engine = Some(Arc::new(engine));
            slot.id = EngineId::new("remote");
            slot.label = model.clone();
            Ok(model)
        })
        .await
    }

    pub(crate) async fn load_model_settings_impl(
        &self,
        path: String,
    ) -> std::result::Result<Option<tessari_chat_ui::ModelLoadSettings>, String> {
        let record = self
            .services
            .model_settings
            .get(&path)
            .await
            .map_err(|error| error.to_string())?;
        Ok(record.and_then(settings_from_record))
    }

    pub(crate) async fn save_model_settings_impl(
        &self,
        path: String,
        settings: tessari_chat_ui::ModelLoadSettings,
    ) -> std::result::Result<(), String> {
        let mut record = record_from_settings(&settings);
        record.model_path = path;
        self.services
            .model_settings
            .save(&record)
            .await
            .map_err(|error| error.to_string())
    }

    pub(crate) fn download_model_impl(
        &self,
        repo_id: &str,
        file: String,
    ) -> futures::stream::BoxStream<'static, std::result::Result<DownloadEvent, String>> {
        let cached_setting = self
            .models_dir_setting
            .read()
            .map(|g| g.clone())
            .unwrap_or_default();
        let root = self.effective_models_root(&cached_setting);
        let dest_dir = tessari_chat_constants::models_dir::scoped_models_dir(&root, "");
        self.stream_hf_download(repo_id, file, dest_dir)
    }

    pub(crate) fn download_tessari_ai_model_impl(
        &self,
        repo_id: &str,
        file: String,
    ) -> futures::stream::BoxStream<'static, std::result::Result<DownloadEvent, String>> {
        let cached_setting = self
            .models_dir_setting
            .read()
            .map(|g| g.clone())
            .unwrap_or_default();
        let root = self.effective_models_root(&cached_setting);
        let repo_name = repo_id.rsplit('/').next().unwrap_or(repo_id);
        let folder =
            tessari_chat_infrastructure::engines::strata_catalog::safe_model_folder_name(repo_name);
        let dest_dir =
            tessari_chat_constants::models_dir::scoped_models_dir(&root, "tessari.ai").join(folder);
        self.stream_hf_download(repo_id, file, dest_dir)
    }

    pub(crate) async fn engine_label_impl(&self) -> String {
        self.active.read().await.label.clone()
    }
}
