//! Lifecycle slice of `RootView` (pure code motion from `views/root.rs`).

use super::*;

impl RootView {
    /// Creates the view, wires the composer input and starts the initial load.
    pub fn new(store: Arc<dyn ChatStore>, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let composer = cx
            .new(|cx| TextareaState::new(window, cx).placeholder(composer_placeholder_text(false)));
        let settings_prompt_input = cx.new(|cx| {
            TextareaState::new(window, cx).placeholder("System prompt applied to every chat…")
        });
        let palette_search =
            cx.new(|cx| InputState::new(window, cx).placeholder("Search commands and skills..."));
        cx.subscribe(&composer, |this, _, event: &InputEvent, cx| {
            let text = this.composer.read(cx).value().to_string();
            if matches!(event, InputEvent::Focus)
                && this.palette_open
                && this.palette_seed.is_none()
            {
                this.close_palette_popup();
            }
            this.dispatch(Message::DraftChanged(text), cx);
        })
        .detach();
        cx.subscribe(&palette_search, |this, _, event: &InputEvent, cx| {
            if matches!(event, InputEvent::Change) {
                this.palette_index = 0;
                this.palette_options_scroll
                    .set_offset(gpui::Point::default());
                cx.notify();
            }
        })
        .detach();
        // The system-prompt editor feeds the settings row live.
        cx.subscribe(
            &settings_prompt_input,
            |this, _, _event: &InputEvent, cx| {
                let text = this.settings_prompt_input.read(cx).value().to_string();
                if text != this.state.app_settings.system_prompt {
                    let mut settings = this.state.app_settings.clone();
                    settings.system_prompt = text;
                    this.dispatch(Message::AppSettingsChanged(settings), cx);
                }
            },
        )
        .detach();
        let rename_input = cx.new(|cx| InputState::new(window, cx).placeholder("Name…"));
        let queue_edit_input =
            cx.new(|cx| InputState::new(window, cx).placeholder("/command args or message text"));
        let appearance_font_input =
            cx.new(|cx| InputState::new(window, cx).placeholder("Font family name (e.g. Inter)"));
        cx.subscribe(&queue_edit_input, |this, _input, event: &InputEvent, cx| {
            if matches!(event, InputEvent::PressEnter { .. }) {
                this.save_queue_edit(cx);
            }
        })
        .detach();
        let context_custom = cx.new(|cx| InputState::new(window, cx).placeholder("Custom"));
        let remote_url_input =
            cx.new(|cx| InputState::new(window, cx).placeholder("http://127.0.0.1:11434/v1"));
        let remote_model_input =
            cx.new(|cx| InputState::new(window, cx).placeholder("Model name (e.g. qwen2.5)"));
        let catalog_search_input =
            cx.new(|cx| InputState::new(window, cx).placeholder("Search models on Hugging Face…"));
        let server_port_input = cx.new(|cx| InputState::new(window, cx).placeholder("48731"));
        let server_prefix_input = cx.new(|cx| InputState::new(window, cx).placeholder("/v1"));
        let server_key_input =
            cx.new(|cx| InputState::new(window, cx).placeholder("API key (optional on loopback)"));
        let server_cors_input = cx.new(|cx| {
            InputState::new(window, cx)
                .placeholder("Optional browser origin (e.g. http://localhost:3000)")
        });
        let server_search_input =
            cx.new(|cx| InputState::new(window, cx).placeholder("Client, model or request ID..."));
        cx.subscribe(&server_port_input, |this, _i, _e: &InputEvent, cx| {
            let v = this.server_port_input.read(cx).value().to_string();
            this.server_last_synced[0] = v.clone();
            this.dispatch(
                Message::ServerDraftChanged(crate::server_state::ServerDraftField::Port, v),
                cx,
            );
        })
        .detach();
        cx.subscribe(&server_prefix_input, |this, _i, _e: &InputEvent, cx| {
            let v = this.server_prefix_input.read(cx).value().to_string();
            this.server_last_synced[1] = v.clone();
            this.dispatch(
                Message::ServerDraftChanged(crate::server_state::ServerDraftField::Prefix, v),
                cx,
            );
        })
        .detach();
        cx.subscribe(&server_key_input, |this, _i, _e: &InputEvent, cx| {
            let v = this.server_key_input.read(cx).value().to_string();
            this.server_last_synced[2] = v.clone();
            this.dispatch(
                Message::ServerDraftChanged(crate::server_state::ServerDraftField::ApiKey, v),
                cx,
            );
        })
        .detach();
        cx.subscribe(&server_cors_input, |this, _i, _e: &InputEvent, cx| {
            let v = this.server_cors_input.read(cx).value().to_string();
            this.server_last_synced[3] = v.clone();
            this.dispatch(
                Message::ServerDraftChanged(crate::server_state::ServerDraftField::Cors, v),
                cx,
            );
        })
        .detach();
        cx.subscribe(&server_search_input, |this, _i, _e: &InputEvent, cx| {
            let v = this.server_search_input.read(cx).value().to_string();
            this.server_search_synced = v.clone();
            this.dispatch(Message::ServerSearchChanged(v), cx);
        })
        .detach();
        let server_tool_search_input =
            cx.new(|cx| InputState::new(window, cx).placeholder("Find a tool..."));
        cx.subscribe(
            &server_tool_search_input,
            |this, _i, _e: &InputEvent, cx| {
                let v = this.server_tool_search_input.read(cx).value().to_string();
                this.server_tool_search_synced = v.clone();
                this.dispatch(Message::ServerToolSearchChanged(v), cx);
            },
        )
        .detach();
        cx.subscribe(&context_custom, |this, _input, _event: &InputEvent, cx| {
            if this.state.context_custom_mode {
                RootView::persist_launch_settings(this, cx);
            }
        })
        .detach();
        cx.subscribe(
            &catalog_search_input,
            |_this, _input, _event: &InputEvent, cx| {
                cx.notify();
            },
        )
        .detach();
        let chat_msg_search_input =
            cx.new(|cx| InputState::new(window, cx).placeholder("Search messages…"));
        let sidebar_search_input =
            cx.new(|cx| InputState::new(window, cx).placeholder("Search messages…"));
        let messages_list = gpui::ListState::new(0, gpui::ListAlignment::Bottom, gpui::px(240.0));
        let settings_nav_search =
            cx.new(|cx| InputState::new(window, cx).placeholder("Search settings…"));
        let preview_address =
            cx.new(|cx| InputState::new(window, cx).placeholder("http://localhost:3000"));
        cx.subscribe(&preview_address, |this, _input, event: &InputEvent, cx| {
            if matches!(event, InputEvent::PressEnter { .. }) {
                this.submit_preview_address_from_input(cx);
            }
        })
        .detach();
        let ui_panel_bridge = store
            .ui_panel_bridge()
            .unwrap_or_else(crate::uipanelbridge::UiPanelBridgeHandle::shared);
        let mut view = Self {
            state: AppState::default(),
            sidebar_width_px: crate::app_settings::SIDEBAR_DEFAULT_PX,
            sidebar_drag: None,
            sidebar_width_menu_open: false,
            sidebar_handle_focus: cx.focus_handle(),
            store: store.clone(),
            composer,
            duration_tracker: Default::default(),
            timer_lifecycle: Default::default(),
            duration_timer_task_active: false,
            duration_task_gen: 0,
            paste_model: Default::default(),
            paste_preview_id: None,
            settings_prompt_input,
            mcp_inputs: crate::views::settings_mcp_form::McpFormInputs::new(window, cx),
            mcp_market_inputs: crate::views::settings_mcp_market_inputs::McpMarketInputs::new(
                window, cx,
            ),
            mcp_kv_rows: crate::views::settings_mcp_kv::KvRowsState::new(),
            mcp_tool_panel: crate::mcp_tools_panel::McpToolPanelState::default(),
            cloud_ui: crate::launch_cloud_state::LaunchCloudState::default(),
            cloud_inputs: crate::views::cloud_providers_inputs::CloudInputs::new(window, cx),
            models_dir_input: cx.new(|cx| {
                gpui_component::input::InputState::new(window, cx)
                    .placeholder("Default models folder")
            }),
            models_dir_pending_input: None,
            models_dir_error: None,
            models_dir_busy: false,
            lsp_install_busy: None,
            selected_engine_id: None,
            lsp_install_notes: std::collections::BTreeMap::new(),
            plugin_items: Vec::new(),
            plugin_marketplaces: Vec::new(),
            plugin_commands: Vec::new(),
            plugin_detail_id: None,
            plugins_tab: crate::plugin_state::PluginsTab::default(),
            plugins_error: None,
            plugins_notice: None,
            plugin_install_folder_selected: None,
            plugin_git_url_input: cx.new(|cx| {
                gpui_component::input::InputState::new(window, cx)
                    .placeholder("https://github.com/owner/plugin.git or file://...")
            }),
            plugin_git_ref_input: cx.new(|cx| {
                gpui_component::input::InputState::new(window, cx)
                    .placeholder("Optional branch or tag (empty = default)")
            }),
            plugin_link_folder_selected: None,
            plugin_marketplace_input: cx.new(|cx| {
                gpui_component::input::InputState::new(window, cx)
                    .placeholder("Marketplace folder, marketplace.json or git URL")
            }),
            settings_prompt_dirty: false,
            rename_input,
            preset: LoadPreset::Balanced,
            context_k: 16,
            gpu_layers: tessari_chat_core::engines::GpuLayers::All,
            threads: 0,
            mlock: false,
            token_limit_open: false,
            draft_model_path: None,
            draft_max_tokens: 3,
            kv_cache: tessari_chat_core::engines::CacheType::F16,
            flash_attn: false,
            ssd_spill: true,
            moe_cache_mib: 0,
            experts_in_ram: false,
            dflash2: false,
            context_custom,
            remote_url_input,
            remote_model_input,
            selected_model_path: None,
            catalog_search_input,
            server_port_input,
            server_prefix_input,
            server_key_input,
            server_cors_input,
            server_search_input,
            server_tool_search_input,
            server_refreshing: false,
            server_seq_counter: 0,
            server_polling_started: false,
            server_tools_loading: false,
            server_last_synced: vec![
                "48731".to_string(),
                "/v1".to_string(),
                String::new(),
                String::new(),
            ]
            .try_into()
            .unwrap_or_else(|_| [String::new(), String::new(), String::new(), String::new()]),
            server_search_synced: String::new(),
            server_tool_search_synced: String::new(),
            messages_scroll: crate::views::root::chat_scroll::ChatScrollHandle::new(
                messages_list.clone(),
            ),
            messages_list,
            messages_list_chat: None,
            messages_scroll_handler_set: false,
            chat_msg_search_open: false,
            chat_msg_search_input,
            sidebar_search_input,
            settings_nav_search,
            preview_open: false,
            workspace_panel: Default::default(),
            terminal_pane: Default::default(),
            terminal_focus: cx.focus_handle(),
            terminal_factory_override: None,
            preview_preferred_width: 440.0,
            preview_url: None,
            preview_error: None,
            preview_address,
            preview_pending_address_sync: None,
            preview_next_action: None,
            preview_native: crate::views::preview_panel::NativePreviewWebView::default(),
            ui_panel_bridge,
            last_attachment_open_intent: None,
            chat_msg_search_all_chats: true,
            chat_msg_search_hits: Vec::new(),
            chat_msg_search_target: None,
            active_model_scroll: gpui::ScrollHandle::default(),
            model_menu_scroll: gpui::ScrollHandle::default(),
            draft_menu_scroll: gpui::ScrollHandle::default(),
            context_menu_scroll: gpui::ScrollHandle::default(),
            settings_scroll: gpui::ScrollHandle::default(),
            mcp_tools_list_scroll: gpui::ScrollHandle::default(),
            user_question_scroll: gpui::ScrollHandle::default(),
            send_queue_list_scroll: gpui::ScrollHandle::default(),
            error_full_text_scroll: gpui::ScrollHandle::default(),
            palette_options_scroll: gpui::ScrollHandle::default(),
            sidebar_marquee: crate::sidebar_marquee::MarqueeState::default(),
            catalog_results_scroll: gpui::ScrollHandle::default(),
            strata_variant_scroll: gpui::ScrollHandle::default(),
            file_select_scroll: gpui::ScrollHandle::default(),
            stick_to_bottom: true,
            seen_message_count: 0,
            palette_index: 0,
            palette_open: false,
            palette_search,
            palette_seed: None,
            user_question_inputs: Vec::new(),
            user_question_inputs_for: None,
            pending_skill: None,
            send_queue: SendQueue::new(),
            queue_hydrated_chats: Default::default(),
            queue_sync_reqs: Default::default(),
            queue_sync_running: false,
            tasks_timer_started: false,
            prompt_history: Default::default(),
            revert_tracker: Default::default(),
            draft_stash: Default::default(),
            pending_composer_apply: None,
            staged_revert_queue_ids: Default::default(),
            worktree_strategy: crate::worktree_strategy::StrategyUiState::default(),
            pending_chat_mode: None,
            project_settings_open: None,
            enlarged_image: None,
            queue_edit_target: None,
            queue_edit_input,
            appearance_font_input,
            applied_window_bg: None,
            applied_component_appearance: None,
            queue_edit_error: None,
            tps_refresh_seq: 0,
            worktree_git: std::collections::HashMap::new(),
            ssh_ui: crate::ssh_state::SshUiState::default(),
            ssh_inputs: crate::views::settings_ssh::SshInputs::new(window, cx),
            active_turn_chat: None,
            compact_in_flight: false,
            tasks_popover_scroll: gpui::ScrollHandle::new(),
            plugins_hooks_enabled: true,
            turn_cancel_kind: TurnCancelKind::Normal,
            reply_gen: 0,
            pending_immediate_sends: std::collections::VecDeque::new(),
            download_tasks: std::collections::HashMap::new(),
            download_errors: std::collections::HashMap::new(),
            pack_pending_rev: 0,
            history_write_rev: 0,
            history_id_seq: 0,
            media: crate::views::media::page::MediaPanelState::new(window, cx),
            models_root_cache: String::new(),
        };
        if let Some(mut wake_rx) = view.ui_panel_bridge.take_wake_receiver() {
            cx.spawn(async move |this, cx| {
                use futures::StreamExt as _;
                while wake_rx.next().await.is_some() {
                    if this
                        .update(&mut *cx, |this, cx| this.drain_ui_panel_bridge(cx))
                        .is_err()
                    {
                        break;
                    }
                }
            })
            .detach();
        }
        view.reload_chats(cx);
        view.reload_models(cx);
        view.resume_pending_pack_downloads(cx);
        view.reload_download_history(cx);
        view.reload_projects(cx);
        view.refresh_skills(cx);
        view.sync_plugins_startup(cx);
        view.refresh_engines(cx);
        view.refresh_mcp(cx);
        let store = view.store.clone();
        cx.spawn(async move |this, cx| {
            let restore_result = store.restore_startup_engine().await;
            let restore_notice =
                crate::views::startup_restore::startup_restore_notice(&restore_result);
            let label = store.engine_label().await;
            let _ = this.update(&mut *cx, |this, cx| {
                this.dispatch(Message::EngineLabel(label), cx)
            });
            let window = store.context_window().await;
            let _ = this.update(&mut *cx, |this, cx| {
                this.dispatch(Message::ContextWindow(window), cx);
                if let Some(notice) = restore_notice {
                    this.dispatch(Message::SkillStatusNotice(Some(notice)), cx);
                }
            });
        })
        .detach();
        let connect_store = view.store.clone();
        cx.spawn(async move |this, cx| {
            let _ = connect_store.connect_enabled_mcp().await;
            if let Ok(rows) = connect_store.mcp_list().await {
                let _ = this.update(&mut *cx, |v, cx| {
                    v.dispatch(
                        Message::McpPage(crate::mcp_state::McpPageMsg::Loaded(rows)),
                        cx,
                    );
                });
            }
        })
        .detach();
        view.sync_component_theme_if_needed(cx);
        view
    }

    pub(crate) fn theme(&self) -> Theme {
        self.state.app_settings.appearance.to_theme()
    }

    /// Effective UI font family string (custom user string or preset/system family).
    pub(crate) fn applied_font_family(&self) -> gpui::SharedString {
        gpui::SharedString::from(self.state.app_settings.appearance.resolved_font_family())
    }

    /// Effective UI base font size in logical px (`14px * ui_font_scale`).
    pub(crate) fn ui_base_font_px(&self) -> f32 {
        14.0 * self.theme().ui_font_scale
    }
}
