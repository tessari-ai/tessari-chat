//! Lifecycle slice of `RootView` (pure code motion from `views/root.rs`).

use super::*;

impl RootView {
    pub(crate) fn persist_app_settings_to_store(
        &mut self,
        settings: &crate::app_settings::AppSettings,
        cx: &mut Context<Self>,
    ) {
        let store = self.store.clone();
        let settings = settings.clone();
        cx.spawn(async move |this, cx| {
            if let Some(msg) = crate::views::db_error::settings_save_error_message(
                store.save_app_settings(&settings).await,
            ) {
                let _ = this.update(&mut *cx, |this, cx| {
                    this.dispatch(Message::SkillStatusNotice(Some(msg)), cx)
                });
            }
        })
        .detach();
    }

    pub(crate) fn dispatch(&mut self, message: Message, cx: &mut Context<Self>) {
        match &message {
            // A fresh slash-word typed in the chat composer opens the palette,
            // which moves focus and search text into its own search input.
            Message::DraftChanged(text) => {
                if !self.palette_open && crate::commands::palette_open_for_draft(text, false) {
                    let query = crate::commands::palette_query_from_draft(text);
                    self.palette_open = true;
                    self.palette_index = 0;
                    self.palette_options_scroll
                        .set_offset(gpui::Point::default());
                    self.palette_seed = Some(query);
                }
            }
            Message::SteeredQueueTexts { chat_id, texts } => {
                self.send_queue.remove_steered_texts(*chat_id, texts);
                self.reload_chats(cx);
                cx.notify();
            }
            Message::TerminalChatLockState { chat_id, reason } => {
                self.send_queue
                    .set_terminal_locked(*chat_id, reason.is_some());
            }
            // Opening the Engines or Monitor page refreshes the probe that
            // backs its Ollama row / log view.
            Message::Nav(crate::app::NavSection::Engines) => {
                self.refresh_ollama_status(cx);
                self.refresh_strata_status(cx);
                self.refresh_q4fast_status(cx);
                self.refresh_basalt_status(cx);
            }
            Message::Nav(crate::app::NavSection::ActiveModel) => {
                self.refresh_q4fast_status(cx);
                self.refresh_basalt_status(cx);
            }
            Message::Nav(crate::app::NavSection::Monitor) => self.refresh_event_log(cx),
            Message::ReplyToolFinished {
                name,
                output,
                failed,
            } => {
                if name.as_str() == "present" && !*failed {
                    self.preview_auto_open_from_present(name, output, *failed, cx);
                }
            }
            Message::Nav(crate::app::NavSection::CloudProviders) => {
                self.cloud_refresh_rows(cx);
            }
            Message::Nav(crate::app::NavSection::Settings)
                if self.state.settings_screen == crate::app::SettingsScreen::Mcp =>
            {
                self.refresh_mcp(cx);
            }
            Message::SetSettingsScreen(screen) if *screen == crate::app::SettingsScreen::Mcp => {
                self.refresh_mcp(cx);
            }
            Message::SetSettingsScreen(screen)
                if *screen == crate::app::SettingsScreen::Plugins =>
            {
                self.refresh_plugins(cx);
            }
            Message::SetSettingsScreen(screen)
                if *screen == crate::app::SettingsScreen::Downloads =>
            {
                self.reload_download_history(cx);
            }
            Message::Nav(crate::app::NavSection::Settings)
                if self.state.settings_screen == crate::app::SettingsScreen::Downloads =>
            {
                self.reload_download_history(cx);
            }
            // Models arrived: restore the last selected model (and through
            // it the saved launch settings) so a restart doesn't reset the
            // context size and accelerators to defaults.
            Message::ModelsLoaded(models) => {
                if self.selected_model_path.is_none() {
                    let last = self.state.app_settings.last_model_path.clone();
                    if !last.is_empty() && models.iter().any(|model| model.path == last) {
                        self.selected_model_path = Some(last.clone());
                        self.apply_model_settings(last, cx);
                    }
                }
            }
            // The settings row moved: apply it, then persist it.
            Message::AppSettingsChanged(settings) => {
                self.state.app_settings = settings.clone();
                self.persist_app_settings_to_store(settings, cx);
            }
            Message::SupportedEfforts(levels) => {
                // Persist the learned levels under this model's path so the
                // menu survives app restarts and model switches.
                let key = self
                    .state
                    .loaded_model_path
                    .clone()
                    .unwrap_or_else(|| "default".to_string());
                let mut settings = self.state.app_settings.clone();
                settings.effort_levels.insert(key, levels.clone());
                self.state.app_settings = settings.clone();
                let store = self.store.clone();
                cx.spawn(async move |this, cx| {
                    if let Some(msg) = crate::views::db_error::settings_save_error_message(
                        store.save_app_settings(&settings).await,
                    ) {
                        let _ = this.update(&mut *cx, |this, cx| {
                            this.dispatch(Message::SkillStatusNotice(Some(msg)), cx)
                        });
                    }
                })
                .detach();
            }
            Message::SetSidebarWidthPx(width_px) => {
                self.commit_sidebar_width_value(f32::from(*width_px), cx);
            }
            Message::AppSettingsLoaded(settings) => {
                self.sidebar_width_px = crate::app_settings::clamp_sidebar_width_bounds(
                    settings.appearance.sidebar_width_px,
                );
                // Apply the saved composer/load defaults on launch. The
                // prompt Textarea is filled at render time (window lives there).
                self.state.effort = settings.defaults.effort;
                self.state.mode = settings.defaults.mode;
                self.preset = settings.defaults.preset;
                self.settings_prompt_dirty = true;
            }
            _ => {}
        }
        let selected_catalog_tab = match &message {
            Message::SelectCatalogTab(tab) => Some(*tab),
            _ => None,
        };
        let selected_chat = match &message {
            Message::SelectChat(id) => Some(*id),
            _ => None,
        };
        let refresh_lock = matches!(&message, Message::ChatsLoaded(_) | Message::SelectChat(_));
        let entered_server = matches!(&message, Message::Nav(crate::app::NavSection::Server));
        let engine_changed = matches!(
            &message,
            Message::ModelLoadFinished(_) | Message::EngineLabel(_)
        );
        let strategy_sync = matches!(
            &message,
            Message::ChatsLoaded(_)
                | Message::SelectChat(_)
                | Message::ChatUpserted(_)
                | Message::NewChat
        );
        let strategy_check = matches!(&message, Message::ChatsLoaded(_) | Message::SelectChat(_));
        let tps_wake = matches!(
            &message,
            Message::ReplyStarted
                | Message::ReplyToken { .. }
                | Message::ReplyReasoning { .. }
                | Message::ReplyFinished
        );
        let prev_draft_chat = self.state.current;
        self.state.update(message);
        self.sync_component_theme_if_needed(cx);
        let next_draft_chat = self.state.current;
        if next_draft_chat != prev_draft_chat {
            self.note_draft_chat_switch(prev_draft_chat, next_draft_chat, cx);
            if let Some(cid) = next_draft_chat {
                self.hydrate_queue_for_chat(cid, cx);
                self.reload_chat_tasks_for_chat(cid, cx);
            }
        }
        self.start_periodic_tasks_timer(cx);
        self.flush_send_queue_persistence(cx);
        self.sync_duration_tracker(cx);
        if tps_wake {
            self.schedule_tps_idle_refresh(cx);
        }
        if strategy_sync {
            self.sync_worktree_strategy_from_chat();
        }
        if strategy_check {
            self.strategy_check_git_eligibility(cx);
        }
        if let Some(selected_id) = selected_chat {
            self.reload_chat_tasks_for_chat(selected_id, cx);
            let slot_busy = self.state.streaming.is_some()
                || self.active_turn_chat.is_some()
                || self.compact_in_flight;
            if !slot_busy {
                if let Some(QueueEffect::Start(item)) = self
                    .send_queue
                    .kick_if_idle(selected_id, false)
                    .into_iter()
                    .next()
                {
                    self.launch_queued(item, cx);
                }
            }
        }
        if refresh_lock {
            if let Some(cid) = self.state.current {
                self.reload_terminal_lock_for_chat(cid, cx);
            }
        }
        if entered_server {
            self.enter_server_page(cx);
        }
        if engine_changed {
            self.refresh_context_window(cx);
        }
        if let Some(tab) = selected_catalog_tab {
            match tab {
                crate::model_tabs::ModelTab::Strata => {
                    if !self.state.strata_catalog_loaded && !self.state.strata_catalog_loading {
                        self.load_strata_catalog(cx);
                    }
                }
                crate::model_tabs::ModelTab::Qwen4Fast | crate::model_tabs::ModelTab::Basalt => {
                    self.run_catalog_search(cx)
                }
                _ => self.run_catalog_search(cx),
            }
        }
        self.drain_immediate_sends_if_idle(cx);
        cx.notify();
    }

    /// Projects appearance changes into `gpui_component::Theme` only when they changed.
    pub(crate) fn sync_component_theme_if_needed(&mut self, cx: &mut Context<Self>) {
        let current = self.state.app_settings.appearance.clone();
        if self.applied_component_appearance.as_ref() != Some(&current) {
            let theme = self.theme();
            let font_family = self.applied_font_family();
            let base_px = self.ui_base_font_px();
            crate::theme::apply_component_theme(&theme, font_family, base_px, &mut *cx);
            self.applied_component_appearance = Some(current);
        }
    }

    pub(crate) fn reload_models(&self, cx: &mut Context<Self>) {
        let store = self.store.clone();
        cx.spawn(async move |this, cx| {
            let message = match store.discover_models().await {
                Ok(models) => Message::ModelsLoaded(models),
                Err(error) => Message::Error(error),
            };
            let _ = this.update(&mut *cx, |this, cx| this.dispatch(message, cx));
        })
        .detach();
    }

    /// Reloads the Monitor log view.
    pub(crate) fn refresh_event_log(&self, cx: &mut Context<Self>) {
        let store = self.store.clone();
        cx.spawn(async move |this, cx| {
            let message = match store.event_log().await {
                Ok(events) => Message::EventLogLoaded(events),
                Err(error) => Message::Error(error),
            };
            let _ = this.update(&mut *cx, |this, cx| this.dispatch(message, cx));
        })
        .detach();
    }

    pub(crate) fn reload_chats(&self, cx: &mut Context<Self>) {
        let store = self.store.clone();
        cx.spawn(async move |this, cx| {
            let settings = store.load_app_settings().await;
            let _ = this.update(&mut *cx, |this, cx| {
                this.dispatch(Message::AppSettingsLoaded(settings), cx)
            });
        })
        .detach();
        let store = self.store.clone();
        cx.spawn(async move |this, cx| {
            let result = store.load_chats().await;
            let message = match result {
                Ok(chats) => Message::ChatsLoaded(chats),
                Err(error) => Message::Error(error),
            };
            let _ = this.update(&mut *cx, |this, cx| this.dispatch(message, cx));
        })
        .detach();
    }

    pub(crate) fn reload_projects(&self, cx: &mut Context<Self>) {
        let store = self.store.clone();
        cx.spawn(async move |this, cx| {
            let result = store.load_projects().await;
            let message = match result {
                Ok(projects) => Message::ProjectsLoaded(projects),
                Err(error) => Message::Error(error),
            };
            let _ = this.update(&mut *cx, |this, cx| this.dispatch(message, cx));
        })
        .detach();
    }

    pub(crate) fn new_chat(
        &mut self,
        _: &gpui::ClickEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.new_chat_in(None, window, cx);
    }

    /// Opens a new conversation, optionally inside a project, and shows it.
    pub(crate) fn new_chat_in(
        &mut self,
        project_id: Option<ProjectId>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.dispatch(Message::NewChat, cx);
        self.dispatch(Message::Nav(crate::app::NavSection::Chats), cx);
        self.composer
            .update(cx, |input, cx| input.set_value("", window, cx));
        let store = self.store.clone();
        cx.spawn(async move |this, cx| {
            let message = match store.create_chat(project_id).await {
                Ok(chat) => Message::ChatUpserted(chat),
                Err(error) => Message::Error(error),
            };
            let _ = this.update(&mut *cx, |this, cx| this.dispatch(message, cx));
        })
        .detach();
    }

    /// Deletes a conversation from storage and the sidebar.
    pub(crate) fn delete_chat(&mut self, chat_id: ChatId, cx: &mut Context<Self>) {
        let store = self.store.clone();
        cx.spawn(async move |this, cx| {
            let message = match store.delete_chat(chat_id).await {
                Ok(()) => Message::ChatDeleted(chat_id),
                Err(error) => Message::Error(error),
            };
            let _ = this.update(&mut *cx, |this, cx| this.dispatch(message, cx));
        })
        .detach();
    }

    /// Deletes a project from storage; its chats become ungrouped.
    pub(crate) fn delete_project(&mut self, project_id: ProjectId, cx: &mut Context<Self>) {
        let store = self.store.clone();
        cx.spawn(async move |this, cx| {
            let message = match store.delete_project(project_id).await {
                Ok(()) => Message::ProjectDeleted(project_id),
                Err(error) => Message::Error(error),
            };
            let _ = this.update(&mut *cx, |this, cx| this.dispatch(message, cx));
        })
        .detach();
    }

    /// Starts inline-renaming a sidebar item with the shared rename input.
    pub(crate) fn begin_rename(
        &mut self,
        subject: RenameSubject,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let current = match subject {
            RenameSubject::Chat(id) => self
                .state
                .chats
                .iter()
                .find(|chat| chat.id() == id)
                .map(|chat| chat.title().to_string()),
            RenameSubject::Project(id) => self
                .state
                .projects
                .iter()
                .find(|project| project.id() == id)
                .map(|project| project.name().to_string()),
        };
        let Some(current) = current else { return };
        self.rename_input.update(cx, |input, cx| {
            input.set_value(current, window, cx);
            input.focus(window, cx);
        });
        self.dispatch(Message::StartRename(subject), cx);
    }

    /// Applies the rename input to the sidebar item being renamed.
    pub(crate) fn commit_rename(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some(subject) = self.state.renaming else {
            return;
        };
        let name = self.rename_input.read(cx).value().trim().to_string();
        self.rename_input
            .update(cx, |input, cx| input.set_value("", window, cx));
        if name.is_empty() {
            self.dispatch(Message::CancelRename, cx);
            return;
        }
        let store = self.store.clone();
        cx.spawn(async move |this, cx| {
            let message = match subject {
                RenameSubject::Chat(id) => match store.rename_chat(id, name).await {
                    Ok(chat) => Message::ChatUpserted(chat),
                    Err(error) => Message::Error(error),
                },
                RenameSubject::Project(id) => match store.rename_project(id, name).await {
                    Ok(project) => Message::ProjectUpserted(project),
                    Err(error) => Message::Error(error),
                },
            };
            let _ = this.update(&mut *cx, |this, cx| this.dispatch(message, cx));
        })
        .detach();
    }

    /// Cancels an in-progress inline rename.
    pub(crate) fn cancel_rename(&mut self, cx: &mut Context<Self>) {
        self.dispatch(Message::CancelRename, cx);
    }

    /// Executes the deletion the modal dialog confirmed.
    pub(crate) fn confirm_delete(&mut self, cx: &mut Context<Self>) {
        let Some(subject) = self.state.confirm_delete.clone() else {
            return;
        };
        self.dispatch(Message::CancelDelete, cx);
        match subject {
            DeleteSubject::Chat(id) => self.delete_chat(id, cx),
            DeleteSubject::Project(id) => self.delete_project(id, cx),
            DeleteSubject::Model(path) => self.delete_model(path, cx),
            DeleteSubject::DownloadHistory(id) => self.delete_download_history_entry(&id, cx),
        }
    }

    /// Opens the native folder picker and stores the choice on the chat.
    pub(crate) fn pick_working_folder(&mut self, cx: &mut Context<Self>) {
        let Some(chat) = self.state.current_chat().cloned() else {
            return;
        };
        let receiver = cx.prompt_for_paths(gpui::PathPromptOptions {
            files: false,
            directories: true,
            multiple: false,
            prompt: Some("Choose the chat's working folder".into()),
        });
        let store = self.store.clone();
        cx.spawn(async move |this, cx| {
            let picked = match receiver.await {
                Ok(Ok(Some(mut paths))) => paths.pop(),
                _ => None,
            };
            let Some(path) = picked else { return };
            let message = match store
                .set_chat_working_dir(chat.id(), path.to_string_lossy().into_owned())
                .await
            {
                Ok(chat) => Message::ChatUpserted(chat),
                Err(error) => Message::Error(error),
            };
            let _ = this.update(&mut *cx, |this, cx| this.dispatch(message, cx));
        })
        .detach();
    }

    /// Reveals the chat's working folder in the system file manager.
    pub(crate) fn open_working_folder(&mut self, dir: String, cx: &mut Context<Self>) {
        cx.open_url(&format!("file://{dir}"));
    }
}
