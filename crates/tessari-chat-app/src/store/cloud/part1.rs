//! Store cloud units (pure code-motion split from store.rs).

use super::*;

impl StorageStore {
    pub(crate) async fn cloud_list_impl(
        &self,
    ) -> std::result::Result<Vec<tessari_chat_ui::cloud_state::CloudProviderRowData>, String> {
        let svc = self.services.cloud_providers.clone();
        let active = self.active.clone();
        bridge(async move {
            let views = svc.list().await.map_err(|e| e.to_string())?;
            let label = active.read().await.label.clone();
            Ok(crate::cloud_bridge::rows_from_views(
                views,
                if label.is_empty() { None } else { Some(&label) },
            ))
        })
        .await
    }

    pub(crate) async fn cloud_save_impl(
        &self,
        form: tessari_chat_ui::cloud_state::CloudProviderFormDraft,
    ) -> std::result::Result<Vec<tessari_chat_ui::cloud_state::CloudProviderRowData>, String> {
        let svc = self.services.cloud_providers.clone();
        let active = self.active.clone();
        bridge(async move {
            let existing = match &form.editing_id {
                Some(id) => Some(
                    svc.get_record(id)
                        .await
                        .map_err(|e| e.to_string())?
                        .ok_or_else(|| "cloud provider no longer exists".to_string())?,
                ),
                None => None,
            };
            let draft = crate::cloud_bridge::form_to_draft(&form, existing.as_ref())?;
            match &form.editing_id {
                Some(id) => {
                    svc.update(id, draft).await.map_err(|e| e.to_string())?;
                }
                None => {
                    svc.create(draft).await.map_err(|e| e.to_string())?;
                }
            }
            let views = svc.list().await.map_err(|e| e.to_string())?;
            let label = active.read().await.label.clone();
            Ok(crate::cloud_bridge::rows_from_views(
                views,
                if label.is_empty() { None } else { Some(&label) },
            ))
        })
        .await
    }

    pub(crate) async fn cloud_delete_impl(
        &self,
        id: String,
    ) -> std::result::Result<Vec<tessari_chat_ui::cloud_state::CloudProviderRowData>, String> {
        let svc = self.services.cloud_providers.clone();
        let active = self.active.clone();
        bridge(async move {
            svc.delete(&id).await.map_err(|e| e.to_string())?;
            let views = svc.list().await.map_err(|e| e.to_string())?;
            let label = active.read().await.label.clone();
            Ok(crate::cloud_bridge::rows_from_views(
                views,
                if label.is_empty() { None } else { Some(&label) },
            ))
        })
        .await
    }

    pub(crate) async fn cloud_test_connection_impl(
        &self,
        form: tessari_chat_ui::cloud_state::CloudProviderFormDraft,
    ) -> std::result::Result<tessari_chat_ui::cloud_state::CloudTestResultData, String> {
        let svc = self.services.cloud_providers.clone();
        let settings_svc = self.services.settings.clone();
        let mgr = self.server_manager.clone();
        bridge(async move {
            let saved = crate::server_bridge::load_settings(&settings_svc).await;
            let st = mgr.status().await;
            let ports = crate::cloud_bridge::own_server_ports_from(saved.port, st.running, st.port);
            let existing = match &form.editing_id {
                Some(id) => Some(
                    svc.get_record(id)
                        .await
                        .map_err(|e| e.to_string())?
                        .ok_or_else(|| "cloud provider no longer exists".to_string())?,
                ),
                None => None,
            };
            let input =
                crate::cloud_bridge::fetch_input_from_form(&form, existing.as_ref(), ports)?;
            match tessari_chat_infrastructure::engines::test_connection(&input).await {
                Ok(out) => Ok(crate::cloud_bridge::test_result_from_outcome(out)),
                Err(e) => Err(crate::cloud_bridge::error_string_from_fetch(&e)),
            }
        })
        .await
    }

    pub(crate) async fn cloud_fetch_models_impl(
        &self,
        id: String,
    ) -> std::result::Result<tessari_chat_ui::cloud_state::CloudFetchResultData, String> {
        let svc = self.services.cloud_providers.clone();
        let active = self.active.clone();
        let settings_svc = self.services.settings.clone();
        let mgr = self.server_manager.clone();
        bridge(async move {
            let record = svc
                .get_record(&id)
                .await
                .map_err(|e| e.to_string())?
                .ok_or_else(|| "cloud provider no longer exists".to_string())?;
            let saved = crate::server_bridge::load_settings(&settings_svc).await;
            let st = mgr.status().await;
            let ports = crate::cloud_bridge::own_server_ports_from(saved.port, st.running, st.port);
            let input = crate::cloud_bridge::fetch_input_from_record(&record, ports);
            match tessari_chat_infrastructure::engines::fetch_models(&input).await {
                Ok(res) if !res.models.is_empty() => {
                    let view = svc
                        .replace_models_cache(&id, res.models)
                        .await
                        .map_err(|e| e.to_string())?;
                    let count = view.models_cache.len();
                    let views = svc.list().await.map_err(|e| e.to_string())?;
                    let label = active.read().await.label.clone();
                    let rows = crate::cloud_bridge::rows_from_views(
                        views,
                        if label.is_empty() { None } else { Some(&label) },
                    );
                    let status_text = if res.pagination_truncated {
                        format!(
                            "Fetched {count} models (page limit reached; further pages omitted)"
                        )
                    } else {
                        format!("Fetched {count} models")
                    };
                    Ok(tessari_chat_ui::cloud_state::CloudFetchResultData {
                        rows,
                        model_count: count,
                        pagination_truncated: res.pagination_truncated,
                        status_text,
                    })
                }
                Ok(res) => {
                    let views = svc.list().await.map_err(|e| e.to_string())?;
                    let label = active.read().await.label.clone();
                    let rows = crate::cloud_bridge::rows_from_views(
                        views,
                        if label.is_empty() { None } else { Some(&label) },
                    );
                    Ok(tessari_chat_ui::cloud_state::CloudFetchResultData {
                        rows,
                        model_count: record.models_cache.len(),
                        pagination_truncated: res.pagination_truncated,
                        status_text: "Provider returned 0 models; kept existing model list"
                            .to_string(),
                    })
                }
                Err(e) => Err(crate::cloud_bridge::error_string_from_fetch(&e)),
            }
        })
        .await
    }

    pub(crate) async fn cloud_connect_impl(
        &self,
        id: String,
        model_id: String,
    ) -> std::result::Result<String, String> {
        let svc = self.services.cloud_providers.clone();
        let active = self.active.clone();
        let settings_svc = self.services.settings.clone();
        let mgr = self.server_manager.clone();
        let event_log = self.event_log.clone();
        let log_file = self.log_file.clone();
        let settings_for_selection = self.services.settings.clone();
        let provider_id_for_save = id.clone();
        let model_id_for_save = model_id.trim().to_string();
        let result: std::result::Result<String, String> = bridge(async move {
            let model_id = model_id.trim().to_string();
            if model_id.is_empty() {
                return Err("model id is required".to_string());
            }
            let record = svc
                .get_record(&id)
                .await
                .map_err(|e| e.to_string())?
                .ok_or_else(|| "cloud provider not found".to_string())?;
            let context_window = crate::cloud_bridge::cloud_context_window_for_model(
                &record.models_cache,
                &record.preset_id,
                &model_id,
            );
            let supports_images = crate::cloud_bridge::cloud_supports_images_for_model(
                &record.models_cache,
                &record.preset_id,
                &model_id,
            );
            let saved = crate::server_bridge::load_settings(&settings_svc).await;
            let st = mgr.status().await;
            let ports = crate::cloud_bridge::own_server_ports_from(saved.port, st.running, st.port);
            let engine_id = EngineId::new(format!("cloud-{id}"));
            let engine: std::sync::Arc<dyn tessari_chat_core::engines::Engine> =
                match record.protocol_family {
                    tessari_chat_types::ProtocolFamily::OpenaiChatCompletions => {
                        let e = tessari_chat_infrastructure::engines::CloudOpenAiEngine::new(
                            engine_id.clone(),
                            record.base_url.clone(),
                            model_id.clone(),
                            record.api_key.clone(),
                            record.custom_headers.clone(),
                            &ports,
                        )
                        .map_err(|err| err.to_string())?;
                        let e = match context_window {
                            Some(w) => e.with_context_window(w),
                            None => e,
                        };
                        let e = e.with_supports_images(supports_images);
                        std::sync::Arc::new(e)
                    }
                    tessari_chat_types::ProtocolFamily::AnthropicMessages => {
                        let e = tessari_chat_infrastructure::engines::CloudAnthropicEngine::new(
                            engine_id.clone(),
                            record.base_url.clone(),
                            model_id.clone(),
                            record.api_key.clone(),
                            record.custom_headers.clone(),
                            &ports,
                        )
                        .map_err(|err| err.to_string())?;
                        let e = match context_window {
                            Some(w) => e.with_context_window(w),
                            None => e,
                        };
                        let e = e.with_supports_images(supports_images);
                        std::sync::Arc::new(e)
                    }
                };
            let label = format!("{} / {}", record.display_name, model_id);
            let mut slot = active.write().await;
            slot.engine = Some(engine);
            slot.id = engine_id;
            slot.label = label.clone();
            drop(slot);
            record_event(
                &event_log,
                &log_file,
                "load",
                &format!("connected cloud model {label}"),
            );
            Ok(label)
        })
        .await;
        if result.is_ok() {
            let selection = tessari_chat_types::CloudSelection {
                provider_id: provider_id_for_save,
                model_id: model_id_for_save,
            };
            if let Err(err) = super::startup_restore::persist_last_cloud_selection(
                &settings_for_selection,
                &selection,
            )
            .await
            {
                tracing::warn!(%err, "could not persist last_cloud_selection");
            }
        }
        result
    }
}
