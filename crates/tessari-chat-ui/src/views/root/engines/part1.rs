//! Engines slice of `RootView` (pure code motion from `views/root.rs`).

use super::*;

impl RootView {
    /// Loads the installed-engines registry into the app state.
    pub(crate) fn refresh_engines(&self, cx: &mut Context<Self>) {
        let store = self.store.clone();
        cx.spawn(async move |this, cx| {
            let message = match store.load_engines().await {
                Ok(engines) => Message::EnginesLoaded(engines),
                Err(error) => Message::Error(error),
            };
            let _ = this.update(&mut *cx, |this, cx| this.dispatch(message, cx));
        })
        .detach();
    }

    /// Runs the engine update check and stores the newest build tag plus
    /// the visible tag list the user installs from (versions stay pinned);
    /// also fetches the manifest providers' newest versions (TurboQuant,
    /// Prism, Atomic Engine).
    pub(crate) fn check_engine_updates(&mut self, cx: &mut Context<Self>) {
        self.dispatch(Message::EngineBusy(true), cx);
        let store = self.store.clone();
        cx.spawn(async move |this, cx| {
            let message = match store.list_engine_releases().await {
                Ok(releases) => Message::EngineLatestChecked {
                    latest: releases.first().map(|(tag, _)| tag.clone()),
                    releases,
                },
                Err(error) => Message::Error(error),
            };
            let _ = this.update(&mut *cx, |this, cx| this.dispatch(message, cx));
            let mut tags = Vec::new();
            for id in ["turboquant", "prism", "atomic-engine"] {
                if let Ok(tag) = store.provider_latest_tag(id.to_string()).await {
                    tags.push((id.to_string(), tag));
                }
            }
            let _ = this.update(&mut *cx, |this, cx| {
                this.dispatch(Message::ProviderTagsLoaded(tags), cx)
            });
            let _ = this.update(&mut *cx, |this, cx| {
                this.dispatch(Message::EngineBusy(false), cx)
            });
        })
        .detach();
    }

    /// Installs or updates a manifest-driven provider (turboquant, prism,
    /// atomic-engine); the registry reloads on completion.
    pub(crate) fn install_provider_engine(&mut self, id: String, cx: &mut Context<Self>) {
        self.dispatch(Message::EngineBusy(true), cx);
        let store = self.store.clone();
        cx.spawn(async move |this, cx| {
            let message = match store.install_provider_engine(id).await {
                Ok(engines) => Message::EnginesLoaded(engines),
                Err(error) => Message::Error(error),
            };
            let _ = this.update(&mut *cx, |this, cx| this.dispatch(message, cx));
            let _ = this.update(&mut *cx, |this, cx| {
                this.dispatch(Message::EngineBusy(false), cx)
            });
        })
        .detach();
    }

    /// Installs or adopts the MLX Python runtime; the registry reloads on
    /// completion.
    pub(crate) fn install_mlx_engine(&mut self, cx: &mut Context<Self>) {
        self.dispatch(Message::EngineBusy(true), cx);
        let store = self.store.clone();
        cx.spawn(async move |this, cx| {
            let message = match store.install_mlx().await {
                Ok(engines) => Message::EnginesLoaded(engines),
                Err(error) => Message::Error(error),
            };
            let _ = this.update(&mut *cx, |this, cx| this.dispatch(message, cx));
            let _ = this.update(&mut *cx, |this, cx| {
                this.dispatch(Message::EngineBusy(false), cx)
            });
        })
        .detach();
    }

    /// Installs or updates our managed standalone Strata engine bundle and refreshes status.
    pub(crate) fn install_or_update_strata_engine(&mut self, update: bool, cx: &mut Context<Self>) {
        if self.state.engine_busy {
            return;
        }
        self.dispatch(Message::StrataUpdateChecked(String::new(), None), cx);
        self.dispatch(Message::EngineBusy(true), cx);
        let store = self.store.clone();
        cx.spawn(async move |this, cx| {
            let result = if update {
                store.update_strata_engine().await
            } else {
                store.install_strata_engine().await
            };
            let _ = this.update(&mut *cx, |this, cx| {
                this.dispatch(Message::EngineBusy(false), cx);
                match result {
                    Ok(label) => {
                        this.dispatch(Message::StrataUpdateChecked(label, None), cx);
                    }
                    Err(error) => {
                        this.dispatch(Message::StrataUpdateChecked(format!("! {error}"), None), cx);
                        this.dispatch(Message::Error(error), cx);
                    }
                }
                this.refresh_strata_status(cx);
            });
        })
        .detach();
    }

    /// Probes the Ollama CLI/server for the Engines page row.
    pub(crate) fn refresh_ollama_status(&self, cx: &mut Context<Self>) {
        let store = self.store.clone();
        cx.spawn(async move |this, cx| {
            let message = match store.ollama_status().await {
                Ok(status) => Message::OllamaStatusLoaded(status),
                Err(error) => Message::Error(error),
            };
            let _ = this.update(&mut *cx, |this, cx| this.dispatch(message, cx));
        })
        .detach();
    }

    /// Checks the official feed for a newer managed Strata version without installing.
    pub(crate) fn check_strata_engine_updates(&mut self, cx: &mut Context<Self>) {
        if self.state.engine_busy {
            return;
        }
        self.dispatch(Message::EngineBusy(true), cx);
        let store = self.store.clone();
        cx.spawn(async move |this, cx| {
            let result = store.check_strata_engine_update().await;
            let _ = this.update(&mut *cx, |this, cx| {
                this.dispatch(Message::EngineBusy(false), cx);
                match result {
                    Ok(check) => {
                        let avail = if check.update_available {
                            Some(check.available_version)
                        } else {
                            None
                        };
                        this.dispatch(Message::StrataUpdateChecked(check.status_text, avail), cx);
                    }
                    Err(error) => {
                        this.dispatch(
                            Message::StrataUpdateChecked(
                                format!("! Check for updates failed: {error}"),
                                None,
                            ),
                            cx,
                        );
                    }
                }
            });
        })
        .detach();
    }

    /// Probes the Strata CLI for the Engines page row.
    pub(crate) fn refresh_strata_status(&self, cx: &mut Context<Self>) {
        let store = self.store.clone();
        cx.spawn(async move |this, cx| {
            let message = match store.strata_status().await {
                Ok(status) => Message::StrataStatusLoaded(status),
                Err(error) => Message::Error(error),
            };
            let _ = this.update(&mut *cx, |this, cx| this.dispatch(message, cx));
        })
        .detach();
    }

    /// Starts `ollama serve` and refreshes the row afterwards.
    pub(crate) fn start_ollama(&mut self, cx: &mut Context<Self>) {
        self.dispatch(Message::EngineBusy(true), cx);
        let store = self.store.clone();
        cx.spawn(async move |this, cx| {
            let message = match store.start_ollama().await {
                Ok((running, models)) => Message::OllamaStatusLoaded((true, running, models)),
                Err(error) => Message::Error(error),
            };
            let _ = this.update(&mut *cx, |this, cx| this.dispatch(message, cx));
            let _ = this.update(&mut *cx, |this, cx| {
                this.dispatch(Message::EngineBusy(false), cx)
            });
        })
        .detach();
    }

    /// Connects the active engine to the local Ollama (first model).
    pub(crate) fn connect_ollama(&mut self, cx: &mut Context<Self>) {
        self.dispatch(Message::EngineBusy(true), cx);
        let store = self.store.clone();
        cx.spawn(async move |this, cx| {
            let message = match store.connect_ollama().await {
                Ok(label) => Message::EngineLabel(label),
                Err(error) => Message::Error(error),
            };
            let _ = this.update(&mut *cx, |this, cx| this.dispatch(message, cx));
            let _ = this.update(&mut *cx, |this, cx| {
                this.dispatch(Message::EngineBusy(false), cx)
            });
        })
        .detach();
    }

    /// Makes the engine the default GGUF runner (Engines page radio).
    pub(crate) fn set_gguf_engine(&mut self, id: String, cx: &mut Context<Self>) {
        let mut settings = self.state.app_settings.clone();
        settings.gguf_engine = id;
        self.dispatch(Message::AppSettingsChanged(settings), cx);
    }

    /// Installs (or updates to) a build; the registry reloads on completion.
    pub(crate) fn install_engine(&mut self, tag: String, cx: &mut Context<Self>) {
        self.dispatch(Message::EngineBusy(true), cx);
        let store = self.store.clone();
        cx.spawn(async move |this, cx| {
            let message = match store.install_engine(tag).await {
                Ok(engines) => Message::EnginesLoaded(engines),
                Err(error) => Message::Error(error),
            };
            let _ = this.update(&mut *cx, |this, cx| this.dispatch(message, cx));
        })
        .detach();
    }

    /// Removes an engine; the registry reloads on completion.
    pub(crate) fn remove_engine(&mut self, id: String, cx: &mut Context<Self>) {
        self.dispatch(Message::EngineBusy(true), cx);
        // Removing the preferred GGUF provider must not leave a dangling
        // default: fall back to stock llama.cpp.
        if self.state.app_settings.gguf_engine == id {
            crate::views::RootView::set_gguf_engine(self, "llama.cpp".to_string(), cx);
        }
        let store = self.store.clone();
        cx.spawn(async move |this, cx| {
            let message = match store.remove_engine(id).await {
                Ok(engines) => Message::EnginesLoaded(engines),
                Err(error) => Message::Error(error),
            };
            let _ = this.update(&mut *cx, |this, cx| this.dispatch(message, cx));
        })
        .detach();
    }

    /// Registers the remote endpoint typed on the Engines page.
    pub(crate) fn save_remote_engine(&mut self, cx: &mut Context<Self>) {
        let url = self.remote_url_input.read(cx).value().trim().to_string();
        let model = self.remote_model_input.read(cx).value().trim().to_string();
        if url.is_empty() || model.is_empty() {
            return;
        }
        let host = url
            .trim_start_matches("http://")
            .trim_start_matches("https://")
            .trim_end_matches('/');
        let id = format!("{host}|{model}");
        self.dispatch(Message::EngineBusy(true), cx);
        let store = self.store.clone();
        cx.spawn(async move |this, cx| {
            let message = match store.save_remote_engine(id, url, model).await {
                Ok(engines) => Message::EnginesLoaded(engines),
                Err(error) => Message::Error(error),
            };
            let _ = this.update(&mut *cx, |this, cx| this.dispatch(message, cx));
        })
        .detach();
    }

    /// Points the active engine slot at a registered remote endpoint.
    pub(crate) fn connect_remote_engine(&mut self, id: String, cx: &mut Context<Self>) {
        self.dispatch(Message::EngineBusy(true), cx);
        let store = self.store.clone();
        cx.spawn(async move |this, cx| {
            let message = match store.connect_remote_engine(id).await {
                Ok(label) => Message::EngineLabel(label),
                Err(error) => Message::Error(error),
            };
            let _ = this.update(&mut *cx, |this, cx| this.dispatch(message, cx));
        })
        .detach();
    }

    pub(crate) fn refresh_context_window(&self, cx: &mut Context<Self>) {
        let store = self.store.clone();
        cx.spawn(async move |this, cx| {
            let window = store.context_window().await;
            let _ = this.update(&mut *cx, |this, cx| {
                this.dispatch(Message::ContextWindow(window), cx)
            });
        })
        .detach();
    }

    /// Runs the online catalog search from the search box.
    pub(crate) fn run_catalog_search(&mut self, cx: &mut Context<Self>) {
        if matches!(
            self.state.catalog_tab,
            crate::model_tabs::ModelTab::Strata
                | crate::model_tabs::ModelTab::Qwen4Fast
                | crate::model_tabs::ModelTab::Basalt
        ) {
            cx.notify();
            return;
        }
        let query = self.catalog_search_input.read(cx).value().to_string();
        let author = if self.state.catalog_tab == crate::model_tabs::ModelTab::TessariAi {
            Some("tessari-ai".to_string())
        } else {
            None
        };
        self.dispatch(Message::CatalogSearchStarted, cx);
        let store = self.store.clone();
        cx.spawn(async move |this, cx| {
            let message = match store.search_catalog_author(author, &query).await {
                Ok(results) => Message::CatalogSearched(results),
                Err(error) => Message::Error(error),
            };
            let _ = this.update(&mut *cx, |this, cx| this.dispatch(message, cx));
        })
        .detach();
    }

    /// Loads (or refreshes) the official Strata catalog on a background worker.
    pub(crate) fn load_strata_catalog(&mut self, cx: &mut Context<Self>) {
        if self.state.strata_catalog_loading {
            return;
        }
        self.dispatch(Message::StrataCatalogLoading, cx);
        let store = self.store.clone();
        cx.spawn(
            async move |this, cx| match store.list_strata_catalog().await {
                Ok(rows) => {
                    let _ = this.update(&mut *cx, |this, cx| {
                        this.dispatch(Message::StrataCatalogLoaded(rows), cx)
                    });
                }
                Err(error) => {
                    let _ = this.update(&mut *cx, |this, cx| {
                        this.dispatch(Message::StrataCatalogLoaded(Vec::new()), cx);
                        this.dispatch(Message::Error(error), cx);
                    });
                }
            },
        )
        .detach();
    }

    /// Starts an official full Strata model download into `models/strata/<model>`.
    pub(crate) fn download_strata_row(
        &mut self,
        row: crate::model_tabs::StrataCatalogRow,
        cx: &mut Context<Self>,
    ) {
        let key = format!("strata/{}", row.catalog_id);
        self.dispatch(
            Message::DownloadStarted {
                key: key.clone(),
                file_name: row.catalog_id.clone(),
                engine: "Strata".to_string(),
            },
            cx,
        );
        let store = self.store.clone();
        let task_key = key.clone();
        let strata_source = format!("strata:{} ({} / {})", row.catalog_id, row.family, row.model);
        let task = cx.spawn(async move |this, cx| {
            let mut stream = store.download_strata_model(
                row.family,
                row.model,
                row.catalog_id,
                row.download_bytes,
            );
            use futures::StreamExt;
            let mut outcome: Option<crate::download_history::DownloadHistoryStatus> = None;
            while let Some(event) = stream.next().await {
                let message = match event {
                    Ok(DownloadEvent::Total { total }) => Message::DownloadTotal {
                        key: task_key.clone(),
                        total,
                    },
                    Ok(DownloadEvent::Progress { downloaded }) => Message::DownloadProgress {
                        key: task_key.clone(),
                        downloaded,
                    },
                    Ok(DownloadEvent::Finished) => {
                        outcome = Some(crate::download_history::DownloadHistoryStatus::Completed);
                        Message::DownloadFinished {
                            key: task_key.clone(),
                        }
                    }
                    Err(error) => {
                        outcome = Some(crate::download_history::DownloadHistoryStatus::Failed);
                        Message::Error(error)
                    }
                };
                let done = matches!(
                    message,
                    Message::DownloadFinished { .. } | Message::Error(_)
                );
                let _ = this.update(&mut *cx, |this, cx| this.dispatch(message, cx));
                if done {
                    break;
                }
            }
            let _ = this.update(&mut *cx, |this, cx| {
                if let Some(st) = outcome {
                    this.record_download_history(&task_key, st, &strata_source, "", cx);
                    if st == crate::download_history::DownloadHistoryStatus::Failed {
                        this.dispatch(
                            Message::DownloadFailed {
                                key: task_key.clone(),
                            },
                            cx,
                        );
                    }
                }
                this.reload_models(cx);
            });
            let refreshed = store.list_strata_catalog().await;
            let _ = this.update(&mut *cx, |this, cx| {
                if let Ok(rows) = refreshed {
                    this.dispatch(Message::StrataCatalogLoaded(rows), cx);
                }
                this.download_tasks.remove(&task_key);
            });
        });
        self.download_tasks.insert(key, task);
    }

    /// Expands a catalog repo and loads its GGUF file list.
    pub(crate) fn select_catalog_repo(&mut self, repo: String, cx: &mut Context<Self>) {
        if self.state.catalog_selected.as_deref() == Some(repo.as_str()) {
            // Clicking the expanded row collapses it back.
            let message = Message::CatalogSearched(self.state.catalog_results.clone());
            self.dispatch(message, cx);
            return;
        }
        self.dispatch(Message::SelectCatalogRepo(repo.clone()), cx);
        let store = self.store.clone();
        cx.spawn(async move |this, cx| {
            let message = match store.catalog_files(&repo).await {
                Ok(files) => Message::CatalogFilesLoaded(files),
                Err(error) => Message::Error(error),
            };
            let _ = this.update(&mut *cx, |this, cx| this.dispatch(message, cx));
        })
        .detach();
    }
}
