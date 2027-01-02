//! Store stream units (pure code-motion split from store.rs).

use super::*;

impl StorageStore {
    pub(crate) fn stream_reply_impl(
        &self,
        chat_id: ChatId,
        content: String,
        attachments: Vec<String>,
        mode: tessari_chat_ui::ComposerMode,
        effort: tessari_chat_ui::ComposerEffort,
        skill: Option<(String, String)>,
    ) -> futures::stream::BoxStream<'static, std::result::Result<StreamEvent, String>> {
        let chats = self.services.chats.clone();
        let ui_panel_bridge_for_tools = self.ui_panel_bridge.clone();
        let skills_service = self.services.skills.clone();
        let settings_service = self.services.settings.clone();
        let fallback = (self.engine.clone(), self.engine_id.clone());
        let active_slot = self.active.clone();
        let cancel = self.reply_cancel.clone();
        let steer_queue = self.steer_queue.clone();
        let tool_approval_slot = self.tool_approval.clone();
        let user_question_slot = self.user_question.clone();
        let always_allowed = self.always_allow.clone();
        let checkpoints = crate::store::compaction_persist::CompactionCheckpoints::new(
            self.compactions.clone(),
            self.services.settings.clone(),
        );
        let loaded_compactions = self.loaded_compactions.clone();
        let event_log = self.event_log.clone();
        let log_file = self.log_file.clone();
        let mcp_manager = self.mcp_manager.clone();
        let lsp_pool = self.lsp_pool.clone();
        let lsp_active_handle = self.lsp_active_roots.clone();
        let mcp_settings_svc = self.services.settings.clone();
        let ssh_hosts_for_tools = self.ssh_hosts.clone();
        let ssh_transport_for_tools = self.ssh_transport.clone();
        // Default sandbox for chats that never got a working directory: the
        // process cwd of a GUI app is "/" (LaunchServices), and a model let
        // loose on the filesystem root just loops directory probes until the
        // round cap kills the reply (seen in the event log).
        let default_work_dir = self
            .engines_root
            .parent()
            .map(|parent| parent.join("work"))
            .unwrap_or_else(|| PathBuf::from("/tmp/tessari-chat-work"));
        let tool_spill_root = self
            .engines_root
            .parent()
            .map(|p| p.join("tool-spill"))
            .unwrap_or_else(|| std::env::temp_dir().join("tessari-chat-tool-spill"));
        let _ = std::fs::create_dir_all(&tool_spill_root);
        // Our skill folders (`system-skills`, `skills`) are searchable by the skill tool itself.
        let skill_search_dirs: Vec<PathBuf> =
            self.skill_dirs.iter().map(|(_, dir)| dir.clone()).collect();
        let fallback_model_label = self.engine_id.as_str().to_string();
        let hook_handle = self.hook_handle.clone();
        let hook_plugins_svc = self.plugins_service.clone();
        let hook_plugins_root = self.plugins_root.clone();
        // Events are forwarded as they arrive (live tokens), not collected:
        // the worker sends into the channel right after each engine event.
        let (sender, receiver) = futures::channel::mpsc::unbounded();
        let _worker = tokio_runtime().spawn(async move {
            // RAII busy slot: `agent_busy` stays true for whole turn and clears on every exit path.
            let _busy_guard = steer_queue.busy_guard();
            cancel.store(false, std::sync::atomic::Ordering::SeqCst);
            let send = |event: std::result::Result<StreamEvent, String>| {
                // Every engine error lands in the event log before it reaches
                // the UI — a chat that "just breaks off" leaves a trail.
                if let Err(error) = &event {
                    record_event(&event_log, &log_file, "error", &format!("stream: {error}"));
                }
                let _ = sender.unbounded_send(event);
            };
            let (engine, engine_id, active_label) = {
                let active = active_slot.read().await;
                match &active.engine {
                    Some(engine) => (engine.clone(), active.id.clone(), active.label.clone()),
                    None => (fallback.0.clone(), fallback.1.clone(), String::new()),
                }
            };
            let turn_prompt_for_tools = content.clone();
            let stored_content = if content.trim().is_empty() && !attachments.is_empty() {
                "[attached files]".to_string()
            } else {
                content.clone()
            };
            // Terminal-chat lock hard guard: 0 user rows persisted and 0 model turns started when locked.
            match crate::store::terminal_lock::persistence::load_terminal_lock(
                &settings_service,
                chat_id,
            )
            .await
            {
                Ok(Some(lock)) => {
                    record_event(
                        &event_log,
                        &log_file,
                        "info",
                        &format!("terminal chat lock held dispatch: {}", lock.reason),
                    );
                    send(Ok(StreamEvent::TerminalChatLocked { chat_id, reason: lock.reason }));
                    return;
                }
                Ok(None) => {}
                Err(error) => {
                    send(Err(error));
                    return;
                }
            }
            if let Err(error) = chats
                .append_message(chat_id, Role::User, stored_content, attachments)
                .await
                .map_err(|error| error.to_string())
            {
                send(Err(error));
                return;
            }
            let mut chat = match chats.get_chat(chat_id).await {
                Ok(chat) => chat,
                Err(error) => {
                    send(Err(error.to_string()));
                    return;
                }
            };
            let model = request_model_name(&active_label, &fallback_model_label);
            // Agent loop: the model may call tools; each call is executed
            // inside the chat's working directory and fed back as a system
            // message, until a round produces no tool calls (bounded).
            let turn_strategy = chat.execution_strategy();
            let turn_remote_target = chat.remote_target().cloned();
            let turn_plan = match crate::worktree_turn::plan_turn_working_dir(
                chat.working_dir(),
                turn_strategy,
                chat.worktree_dir(),
                &default_work_dir,
                chat.worktree_dir().is_some_and(|d| std::path::Path::new(d).is_dir()),
            ) {
                Ok(plan) => plan,
                Err(notice) => {
                    send(Err(notice));
                    return;
                }
            };
            if turn_plan.persist_project_default {
                std::fs::create_dir_all(&turn_plan.effective_dir).ok();
            }
            let mut working_dir = Some(turn_plan.effective_dir);
            if turn_plan.persist_project_default {
                if let Some(dir) = &working_dir {
                    if let Ok(updated) = chats
                        .set_chat_working_dir(chat_id, dir.clone())
                        .await
                    {
                        chat = updated;
                    }
                }
            }
            send(Ok(StreamEvent::Chat(chat.clone())));
            let lsp_turn_root = working_dir
                .as_deref()
                .map(PathBuf::from)
                .unwrap_or_else(|| default_work_dir.clone());
            let lsp_coding_turn = crate::lsp::is_lsp_coding_chat(
                chat.chat_mode(),
                mode,
                turn_remote_target.is_some(),
            );
            let _lsp_root_guard = crate::lsp::enter_turn_lsp_roots(
                &lsp_active_handle,
                &chat_id.to_string(),
                chat.chat_mode(),
                mode,
                turn_remote_target.is_some(),
                &lsp_turn_root,
            );
            hook_handle.set_chat_hooks_allowed(chat_id, chat.chat_mode().hooks_enabled());
            if let Some(svc) = &hook_plugins_svc {
                let _ = hook_handle.refresh(svc, &hook_plugins_root).await;
            }
            if !hook_handle.is_empty() {
                hook_handle.seed_injected_skills_from_messages(chat_id, &chat);
                if let Some((skill_name, _)) = &skill {
                    hook_handle.record_injected_skill(chat_id, skill_name);
                }
            }
            let hook_cwd = working_dir.as_deref().map(PathBuf::from).unwrap_or_else(|| default_work_dir.clone());
            let hook_mode = match mode {
                tessari_chat_ui::ComposerMode::ChatOnly => "chat_only",
                tessari_chat_ui::ComposerMode::AskFirst => "ask_first",
                tessari_chat_ui::ComposerMode::ReadOnly => "read_only",
                tessari_chat_ui::ComposerMode::Auto => "auto",
            };
            let context_window_tokens = engine.context_window().unwrap_or(0);
            // Skill catalog + tool entries come ONLY from our skill folders and
            // registered custom folders (never Strata's folders). The skill
            // tool also searches these folders live by name on cache miss.
            let search_dirs = skill_search_dirs.clone();
            let records = skills_service.list().await.unwrap_or_default();
            let (entries, custom_skill_folders) =
                build_turn_skill_entries(&records, &search_dirs);
            let mut skill_roots = search_dirs.clone();
            for entry in &entries {
                if !skill_roots.contains(&entry.folder) {
                    skill_roots.push(entry.folder.clone());
                }
            }
            let skill_entries = enabled_skill_entries_only(&records, entries);
            let disabled_skill_folders: Vec<std::path::PathBuf> = records
                .iter()
                .filter(|r| !r.enabled)
                .map(|r| std::path::PathBuf::from(&r.path))
                .collect();
            let disabled_skill_names: Vec<String> = records
                .iter()
                .filter(|r| !r.enabled)
                .map(|r| r.name.clone())
                .collect();
            let skills_note = if skill_entries.is_empty() {
                None
            } else {
                Some(skills_context_note_for_entries(&skill_entries))
            };
            // The default system prompt (Settings screen) leads the history
            // when the chat itself does not start with a system message.
            let app_settings_raw: tessari_chat_storage::Result<Option<tessari_chat_ui::AppSettings>> =
                settings_service.get("app_settings").await;
            if let Some(warn) = crate::startup_db::app_settings_fallback_warning(&app_settings_raw) {
                tracing::warn!(warning = %warn, "per-turn app_settings load falling back to defaults");
            }
            let app_settings: tessari_chat_ui::AppSettings =
                app_settings_raw.ok().flatten().unwrap_or_default();
            use crate::loop_guard::{LoopGuard, RecoveryDecision};
            use std::sync::atomic::Ordering;

            let mut offered_tools = crate::loop_guard::focus_tools_for_turn(mode, &turn_prompt_for_tools);
            if mode == tessari_chat_ui::ComposerMode::Auto {
                offered_tools.push(crate::loop_guard::tool_search_spec());
            }
            let declared_names: Vec<String> =
                tessari_chat_infrastructure::tools::tool_specs()
                    .iter()
                    .map(|spec| spec.name.clone())
                    .collect();
            let mcp_sources = mcp_manager.connected_tools_snapshot().await;
            let mcp_tool_prefs = crate::mcp_tool_prefs::load_tool_prefs(&mcp_settings_svc).await;
            let mcp_offer = crate::mcp_tools::build_mcp_tool_offer(
                &mcp_sources,
                &declared_names,
                mode,
                &turn_prompt_for_tools,
                &mcp_tool_prefs,
            );
            offered_tools.extend(mcp_offer.specs.iter().cloned());
            let mut guard = LoopGuard::new();
            let mut edit_recovery = crate::loop_guard::edit_recovery::EditRecoveryGuard::new();
            let mut web_guard = crate::loop_guard::web_search_guard::WebSearchGuard::new();
            let mut pending_notices: Vec<String> = Vec::new();
            let mut lsp_notified_statuses = std::collections::HashSet::new();
            let mut step_seq: u64 = 0;
            let mut last_prompt_tokens: u64 = 0;
            let mut hook_context_budget =
                crate::store::compaction_persist::hook_budget::HookContextBudget::default();
            let mut todo_reminder_tracker =
                crate::store::skills_1::todo_reminder::TodoReminderTracker::with_defaults();
            let initial_todos = crate::store::skills_1::todo::load_chat_tasks(&settings_service, chat_id)
                .await
                .unwrap_or_default();
            todo_reminder_tracker.seed_open_tasks(&initial_todos);
            let todo_tool_offered = offered_tools.iter().any(|t| t.name == "todo_write");
            let mut current_todos = initial_todos;
            let mut compaction_todo_flag = false;
            let mut mid_turn_compact_attempted = false;
            let goal_store = tessari_chat_infrastructure::tools::shared_goal_store();
            let mut goal_authority =
                tessari_chat_infrastructure::tools::GoalAuthority::DirectHuman;
            let supports_images = engine.supports_images();
            let mut turn_hook_notes: Vec<String> = Vec::new();
            let mut stop_continued = false;
            let master_hooks_on = settings_service
                .get::<bool>("plugins.hooks_enabled")
                .await
                .ok()
                .flatten()
                .unwrap_or(true);
            hook_handle.set_hooks_enabled(master_hooks_on);
            if !hook_handle.is_empty() {
                if hook_handle.try_mark_session_started(chat_id) {
                    let mut ss_in = crate::hook_runtime::HookEventInput::base(
                        tessari_chat_infrastructure::plugins::hooks::HookEvent::SessionStart,
                        hook_cwd.clone(),
                        hook_mode,
                    );
                    ss_in.session_source =
                        if chat.messages().len() > 1 { "resume" } else { "startup" }.to_string();
                    ss_in.prompt = turn_prompt_for_tools.clone();
                    let ss_out = hook_handle.fire(chat_id, ss_in).await;
                    crate::hook_delivery::deliver_hook_outcome(
                        &ss_out,
                        &mut turn_hook_notes,
                        &hook_handle,
                        &chats,
                        chat_id,
                        Some(&sender),
                    )
                    .await;
                }
                let mut up_in = crate::hook_runtime::HookEventInput::base(
                    tessari_chat_infrastructure::plugins::hooks::HookEvent::UserPromptSubmit,
                    hook_cwd.clone(),
                    hook_mode,
                );
                up_in.prompt = turn_prompt_for_tools.clone();
                up_in.session_source = "user_prompt".to_string();
                let up_out = hook_handle.fire(chat_id, up_in).await;
                if let Some(reason) = &up_out.deny_reason {
                    for notice in &up_out.notices {
                        let _ = sender.unbounded_send(Ok(StreamEvent::PluginHookNotice(notice.clone())));
                    }
                    let _ = hook_handle
                        .persist_emissions(&chats, chat_id, &up_out.emissions)
                        .await;
                    if let Err(error) = append_chat_row(
                        &chats,
                        chat_id,
                        Role::System,
                        format!("[plugin hook blocked prompt] {reason}"),
                        0,
                        0,
                    )
                    .await
                    {
                        send(Err(error));
                        return;
                    }
                    if let Ok(fresh) = chats.get_chat(chat_id).await {
                        send(Ok(StreamEvent::Chat(fresh)));
                    }
                    return;
                }
                crate::hook_delivery::deliver_hook_outcome(
                    &up_out,
                    &mut turn_hook_notes,
                    &hook_handle,
                    &chats,
                    chat_id,
                    Some(&sender),
                )
                .await;
            }

            let attachment_paths: Vec<String> = chat
                .messages()
                .iter()
                .filter(|m| m.role() == Role::User)
                .flat_map(|m| m.attachments())
                .collect();
            let prepared_attachments: std::sync::Arc<
                std::collections::BTreeMap<String, tessari_chat_core::engines::PreparedAttachment>,
            > = if attachment_paths.is_empty() {
                std::sync::Arc::new(std::collections::BTreeMap::new())
            } else {
                match tokio::task::spawn_blocking(move || {
                    tessari_chat_infrastructure::engines::attachments::prepare_attachments_blocking(
                        &attachment_paths,
                    )
                })
                .await
                {
                    Ok(map) => std::sync::Arc::new(map),
                    Err(error) => {
                        tracing::warn!(%error, "attachment preparation worker failed");
                        std::sync::Arc::new(std::collections::BTreeMap::new())
                    }
                }
            };

            checkpoints
                .ensure_loaded(chat_id, &loaded_compactions)
                .await;

            let mut project_note_cache: Option<Option<String>> = None;
            loop {
                if cancel.load(Ordering::Relaxed) {
                    break;
                }
                if let Err(error) =
                    super::steer::sync_step_boundary_inbox(&steer_queue, &settings_service, &chats, chat_id, &send)
                        .await
                {
                    send(Err(error));
                    return;
                }
                let (mut history, turn_chat_mode) = match chats.get_chat(chat_id).await {
                    Ok(chat) => (
                        chat.messages()
                            .iter()
                            .filter(|m| !m.content().starts_with("[tool plugin_hook "))
                            .cloned()
                            .collect::<Vec<_>>(),
                        chat.chat_mode(),
                    ),
                    Err(error) => {
                        send(Err(error.to_string()));
                        return;
                    }
                };
                // Compaction hides everything older than the kept tail and
                // leads with the summary note (stored rows stay untouched).
                let compaction = checkpoints
                    .map
                    .lock()
                    .ok()
                    .and_then(|map| map.get(&chat_id).cloned());
                if let Some(compaction) = compaction {
                    let keep_from = compaction.keep_from;
                    history.retain(|message| message.created_at() >= keep_from);
                    if let Ok(note) = tessari_chat_core::chats::ChatMessage::new(
                        tessari_chat_types::MessageId::new(),
                        chat_id,
                        Role::System,
                        format!("Summary of the earlier conversation: {}", compaction.summary),
                        std::time::SystemTime::now(),
                    ) {
                        history.insert(0, note);
                    }
                }

                // Mid-turn context threshold: check before EVERY model round (not
                // only after `reply finished`) so a long tool loop stops and
                // compacts when remaining context reaches policy threshold.
                if app_settings.context.action
                    == tessari_chat_ui::app_settings::ContextFillAction::CompactHistory
                    && !mid_turn_compact_attempted
                {
                    if let Some(window) = engine.context_window().filter(|w| *w > 0) {
                        let keep_recent =
                            usize::from(app_settings.context.keep_recent_messages.max(1));
                        let est_tokens = crate::store::compaction_persist::policy::estimate_messages_tokens(&history)
                            .saturating_add(crate::store::compaction_persist::policy::estimate_tools_tokens(&offered_tools));
                        let eff_tokens = crate::store::compaction_persist::policy::effective_prompt_tokens(
                            last_prompt_tokens,
                            est_tokens,
                        );
                        let (triggered, used_pct) = crate::store::compaction_persist::policy::threshold_triggered(
                            eff_tokens,
                            window,
                            app_settings.context.compact_threshold_pct,
                        );
                        if triggered && history.len() > keep_recent {
                            // At most one mid-turn auto-compaction per user turn: never
                            // compact summaries repeatedly when a large tail remains.
                            mid_turn_compact_attempted = true;
                            send(Ok(StreamEvent::CompactionStatus(
                                tessari_chat_ui::CompactionProgressEvent::Started {
                                    used_pct,
                                    tokens_est: eff_tokens,
                                },
                            )));
                            let compact_res = compact_history_for_chat(
                                &chats,
                                &engine,
                                engine_id.clone(),
                                chat_id,
                                model.clone(),
                                keep_recent,
                                &checkpoints,
                            )
                            .await;
                            match compact_res {
                                Ok(report) if report.applied => {
                                    hook_context_budget
                                        .reset_after_compaction(report.after_tokens_est);
                                    hook_handle.reset_context_band_flags(chat_id);
                                    compaction_todo_flag = true;
                                    let after_pct = crate::store::compaction_persist::policy::context_used_pct(
                                        report.after_tokens_est,
                                        window,
                                    );
                                    send(Ok(StreamEvent::CompactionStatus(
                                        tessari_chat_ui::CompactionProgressEvent::Completed {
                                            before_used_pct: used_pct,
                                            after_used_pct: after_pct,
                                            after_tokens_est: report.after_tokens_est,
                                        },
                                    )));
                                    continue;
                                }
                                Ok(_) => {
                                    send(Ok(StreamEvent::CompactionStatus(
                                        tessari_chat_ui::CompactionProgressEvent::Failed {
                                            message: "nothing to compact within recent window".to_string(),
                                        },
                                    )));
                                }
                                Err(error) => {
                                    record_event(
                                        &event_log,
                                        &log_file,
                                        "error",
                                        &format!("auto-compact failed: {error}"),
                                    );
                                    send(Ok(StreamEvent::CompactionStatus(
                                        tessari_chat_ui::CompactionProgressEvent::Failed {
                                            message: error.clone(),
                                        },
                                    )));
                                    send(Ok(StreamEvent::PluginHookNotice(format!(
                                        "Auto-compaction failed: {error}"
                                    ))));
                                }
                            }
                        }
                    }
                }

                // Standing instructions lead the history as one merged system
                // block (built-in agent prompt only in Coding mode, tool info in
                // both modes, Settings user prompt in both, skills, skill command);
                // wire_history merges contiguous leading System rows.
                let mut standing_texts =
                    crate::loop_guard::chat_mode_prompt::standing_system_texts(
                        turn_chat_mode,
                        mode,
                        working_dir.as_deref(),
                        &app_settings.system_prompt,
                    );
                let project_note = project_note_cache
                    .get_or_insert_with(|| {
                        crate::loop_guard::project_instructions::load_project_instructions(
                            turn_chat_mode,
                            working_dir.as_deref(),
                        )
                    })
                    .clone();
                if let Some(note) = project_note {
                    standing_texts.push(note);
                }
                if let Some(note) = &skills_note {
                    standing_texts.push(note.clone());
                }
                for note in &turn_hook_notes {
                    standing_texts.push(note.clone());
                }
                if let Some((skill_name, skill_text)) = &skill {
                    standing_texts.push(format!("[skill {skill_name}]\n{skill_text}"));
                }
                let mut leading_messages: Vec<tessari_chat_core::chats::ChatMessage> =
                    Vec::with_capacity(standing_texts.len());
                for text in standing_texts {
                    if let Ok(message) = tessari_chat_core::chats::ChatMessage::new(
                        tessari_chat_types::MessageId::new(),
                        chat_id,
                        Role::System,
                        text,
                        std::time::SystemTime::now(),
                    ) {
                        leading_messages.push(message);
                    }
                }
                leading_messages.append(&mut history);
                let mut history = leading_messages;

                // Per-turn reminders/nudges ride as trailing ephemeral System
                // rows; wire_history turns non-leading System rows into
                // role:"user" in place right after tool results (Strata rule).
                let after_compact_now = compaction_todo_flag;
                compaction_todo_flag = false;
                if let Some(rem) = todo_reminder_tracker.take_reminder_checked(&current_todos, after_compact_now, todo_tool_offered) {
                    pending_notices.push(rem);
                } else if !current_todos.iter().any(|t| !t.done) {
                    if let Some(rem) = todo_reminder_tracker.take_empty_plan_reminder(todo_tool_offered) {
                        pending_notices.push(rem);
                    }
                }
                for notice in pending_notices.drain(..) {
                    if let Ok(message) = tessari_chat_core::chats::ChatMessage::new(
                        tessari_chat_types::MessageId::new(),
                        chat_id,
                        Role::System,
                        notice,
                        std::time::SystemTime::now(),
                    ) {
                        history.push(message);
                    }
                }

                if !hook_handle.is_empty() {
                    hook_context_budget.ensure_seeded(|| {
                        let raw = crate::store::compaction_persist::policy::estimate_messages_tokens(
                            &history,
                        )
                        .saturating_add(
                            crate::store::compaction_persist::policy::estimate_tools_tokens(
                                &offered_tools,
                            ),
                        );
                        crate::store::compaction_persist::policy::calibrated_token_estimate(raw)
                    });
                }
                let history_snapshot = history;
                let build_request =
                    |effort_level: Option<tessari_chat_core::engines::ReasoningEffort>| {
                        ChatRequest::new(
                            chat_id,
                            engine_id.clone(),
                            history_snapshot.clone(),
                            model.clone(),
                        )
                        .map(|request| {
                            request.with_prepared_attachments(std::sync::Arc::clone(&prepared_attachments))
                        })
                        .map(|request| request.with_tools(offered_tools.clone()))
                        .map(|request| request.with_effort(effort_level))
                        .map(|request| {
                            request.with_thinking_off(
                                effort == tessari_chat_ui::ComposerEffort::Off,
                            )
                        })
                        .map_err(|error| error.to_string())
                    };
                let map_effort = |effort_value: tessari_chat_ui::ComposerEffort| {
                    match effort_value {
                        tessari_chat_ui::ComposerEffort::Off => None,
                        tessari_chat_ui::ComposerEffort::Low => {
                            Some(tessari_chat_core::engines::ReasoningEffort::Low)
                        }
                        tessari_chat_ui::ComposerEffort::Medium => {
                            Some(tessari_chat_core::engines::ReasoningEffort::Medium)
                        }
                        tessari_chat_ui::ComposerEffort::High => {
                            Some(tessari_chat_core::engines::ReasoningEffort::High)
                        }
                        tessari_chat_ui::ComposerEffort::XHigh => {
                            Some(tessari_chat_core::engines::ReasoningEffort::XHigh)
                        }
                    }
                };
                let mut request = match build_request(map_effort(effort)) {
                    Ok(request) => request,
                    Err(error) => {
                        send(Err(error));
                        return;
                    }
                };
                let mut attempt_with_effort = true;
                let mut transport_retries: u32 = 0;
                let outcome = loop {
                    let round_acc = std::sync::Arc::new(std::sync::Mutex::new(RoundAccum::default()));
                    let acc_for_send = std::sync::Arc::clone(&round_acc);
                    let round_send = |ev: std::result::Result<StreamEvent, String>| {
                        if let Ok(StreamEvent::Token(delta)) = &ev {
                            if let Ok(mut a) = acc_for_send.lock() {
                                a.text.push_str(delta);
                                a.saw_output = true;
                            }
                        } else if let Ok(StreamEvent::Reasoning(delta)) = &ev {
                            if let Ok(mut a) = acc_for_send.lock() {
                                a.reasoning.push_str(delta);
                                a.saw_output = true;
                            }
                        } else if let Ok(StreamEvent::ToolCall { .. }) = &ev {
                            if let Ok(mut a) = acc_for_send.lock() {
                                a.saw_output = true;
                            }
                        }
                        send(ev);
                    };
                    match stream_round(&engine, request.clone(), &round_send, &cancel).await {
                        Ok(outcome) => break outcome,
                        Err(error) => {
                            if attempt_with_effort {
                                if let Some(levels) = parse_supported_efforts(&error) {
                                    attempt_with_effort = false;
                                    send(Ok(StreamEvent::SupportedEfforts(levels)));
                                    request = match build_request(None) {
                                        Ok(request) => request,
                                        Err(error) => {
                                            send(Err(error));
                                            return;
                                        }
                                    };
                                    continue;
                                }
                            }
                            let (partial_text, partial_reasoning, saw_output) = round_acc
                                .lock()
                                .map(|a| (a.text.clone(), a.reasoning.clone(), a.saw_output))
                                .unwrap_or_default();
                            // Transient transport errors BEFORE any output of this round are safe
                            // to retry: no token/call was streamed to UI and no tool ran yet.
                            if !saw_output
                                && transport_retries < 2
                                && is_transient_transport_error(&error)
                            {
                                transport_retries = transport_retries.saturating_add(1);
                                record_event(
                                    &event_log,
                                    &log_file,
                                    "stream",
                                    &format!("retrying transport error before output (attempt {transport_retries}): {error}"),
                                );
                                tokio::time::sleep(std::time::Duration::from_millis(
                                    u64::from(transport_retries).saturating_mul(250),
                                ))
                                .await;
                                continue;
                            }
                            // Persist partial output of the failed round so a network drop never
                            // throws away the model's work (history must survive the error).
                            let clean_partial = crate::loop_guard::clean_assistant_text(&partial_text);
                            if !clean_partial.trim().is_empty() {
                                if let Err(save_err) = append_chat_row_with_reasoning(
                                    &chats,
                                    chat_id,
                                    Role::Assistant,
                                    clean_partial,
                                    0,
                                    0,
                                    &partial_reasoning,
                                )
                                .await
                                {
                                    record_event(
                                        &event_log,
                                        &log_file,
                                        "error",
                                        &format!("failed to persist partial reply on error: {save_err}"),
                                    );
                                }
                            }
                            // Send the store-truth chat before the error so UI replaces its stale
                            // turn-start snapshot with every persisted round and partial row.
                            if let Ok(fresh) = chats.get_chat(chat_id).await {
                                send(Ok(StreamEvent::Chat(fresh)));
                            }
                            send(Err(error));
                            return;
                        }
                    }
                };
                crate::store::compaction_persist::policy::record_reported_prompt_tokens(&mut last_prompt_tokens, outcome.prompt_tokens);
                let tool_args_for_budget = outcome
                    .calls
                    .iter()
                    .map(|call| call.arguments.as_str())
                    .collect::<Vec<&str>>()
                    .join("\n");
                hook_context_budget.record_model_round(
                    last_prompt_tokens,
                    &outcome.text,
                    &outcome.reasoning,
                    &tool_args_for_budget,
                );
                todo_reminder_tracker.note_model_round();

                // Repeat reminders (Strata DSH thresholds 3, 5, 8) queue for
                // the next prompt so they arrive AFTER this round's results.
                for call in &outcome.calls {
                    if let Some(reminder) = guard.observe_call(&call.name, &call.arguments) {
                        pending_notices.push(reminder);
                    }
                }
                if let Some(reason) = guard.end_step() {
                    let note = reason.note();
                    record_event(&event_log, &log_file, "stream", note.as_str());
                    let _ = append_chat_row(&chats, chat_id, Role::Assistant, note, 0, 0).await;
                    break;
                }

                if outcome.calls.is_empty() && !outcome.unread {
                    if !outcome.text.trim().is_empty() {
                        if let Err(error) = append_chat_row_with_reasoning(
                            &chats,
                            chat_id,
                            Role::Assistant,
                            outcome.text.clone(),
                            outcome.prompt_tokens,
                            outcome.completion_tokens,
                            &outcome.reasoning,
                        )
                        .await
                        {
                            send(Err(error));
                            return;
                        }
                    }
                    if outcome.finish_reason.as_deref() == Some("length")
                        && !cancel.load(Ordering::Relaxed)
                    {
                        match guard.request_recovery(false) {
                            RecoveryDecision::Nudge(nudge) => {
                                pending_notices.push(nudge);
                                continue;
                            }
                            RecoveryDecision::Stop(reason) => {
                                let _ = append_chat_row(
                                    &chats, chat_id, Role::Assistant, reason.note(), 0, 0,
                                )
                                .await;
                                break;
                            }
                        }
                    }
                    // Automatic goal continuation (dsh goal-round driver): only in modes
                    // that offer update_goal, bounded by the goal's own max_goal_rounds.
                    if matches!(
                        mode,
                        tessari_chat_ui::ComposerMode::Auto | tessari_chat_ui::ComposerMode::AskFirst
                    ) && !cancel.load(Ordering::Relaxed)
                    {
                        if let Some(next_goal) = tessari_chat_infrastructure::tools::start_next_goal_round(
                            chat_id.to_string().as_str(),
                            goal_store,
                        ) {
                            if let Some(reason) = guard.end_step() {
                                record_event(&event_log, &log_file, "stream", reason.note().as_str());
                                let _ = append_chat_row(
                                    &chats, chat_id, Role::Assistant, reason.note(), 0, 0,
                                )
                                .await;
                                break;
                            }
                            goal_authority =
                                tessari_chat_infrastructure::tools::GoalAuthority::GoalRound {
                                    goal_id: next_goal.goal_id,
                                    revision: next_goal.revision,
                                    round: next_goal.round,
                                };
                            pending_notices.push(next_goal.prompt);
                            continue;
                        }
                    }
                    if mode != tessari_chat_ui::ComposerMode::ChatOnly
                        && !cancel.load(Ordering::Relaxed)
                    {
                        let sub_notices = crate::delegation_loop::collect_subagent_turn_end(
                            &crate::subagents::shared_subagents(),
                            chat_id.to_string().as_str(),
                            cancel.as_ref(),
                            std::time::Duration::from_secs(2),
                        )
                        .await;
                        if !sub_notices.is_empty() {
                            if let Some(reason) = guard.end_step() {
                                record_event(&event_log, &log_file, "stream", reason.note().as_str());
                                let _ = append_chat_row(
                                    &chats, chat_id, Role::Assistant, reason.note(), 0, 0,
                                )
                                .await;
                                break;
                            }
                            for n in sub_notices {
                                pending_notices.push(n);
                            }
                            continue;
                        }
                    }
                    if cancel.load(Ordering::Relaxed) {
                        crate::subagents::shared_subagents()
                            .stop_owner_tree_quietly(&chat_id.to_string());
                    }
                    if !hook_handle.is_empty()
                        && !cancel.load(Ordering::Relaxed)
                        && !stop_continued
                    {
                        let mut st_in = crate::hook_runtime::HookEventInput::base(
                            tessari_chat_infrastructure::plugins::hooks::HookEvent::Stop,
                            hook_cwd.clone(),
                            hook_mode,
                        );
                        st_in.last_assistant_message = outcome.text.clone();
                        st_in.context_text = turn_prompt_for_tools.clone();
                        st_in.context_tokens = Some(hook_context_budget.current_tokens());
                        st_in.context_window_tokens = context_window_tokens;
                        let st_out = hook_handle.fire(chat_id, st_in).await;
                        crate::hook_delivery::deliver_hook_outcome(
                            &st_out,
                            &mut Vec::new(),
                            &hook_handle,
                            &chats,
                            chat_id,
                            Some(&sender),
                        )
                        .await;
                        if let Some(d) = st_out.deny_reason {
                            stop_continued = true;
                            pending_notices.push(d);
                            continue;
                        }
                    }
                    if !cancel.load(Ordering::Relaxed) && !outcome.text.trim().is_empty() {
                        if let Some(rem) = todo_reminder_tracker.take_turn_end_reminder(&current_todos, todo_tool_offered) {
                            if let Some(reason) = guard.end_step() {
                                record_event(&event_log, &log_file, "stream", reason.note().as_str());
                                let _ = append_chat_row(
                                    &chats, chat_id, Role::Assistant, reason.note(), 0, 0,
                                )
                                .await;
                                break;
                            }
                            pending_notices.push(rem);
                            continue;
                        }
                    }
                    break;
                }

                // Tool round: persist the machine ⚒ turn FIRST (preamble and
                // engine call ids preserved inside), then each tool result
                // immediately after — never a separate assistant text row
                // between tool calls and results.
                if !outcome.calls.is_empty() {
                    let triples: Vec<(String, String, String)> = outcome
                        .calls
                        .iter()
                        .map(|c| (c.id.clone(), c.name.clone(), c.arguments.clone()))
                        .collect();
                    let calls_line =
                        tessari_chat_infrastructure::engines::encode_tool_turn_record(
                            &outcome.text,
                            &triples,
                        );
                    if let Err(error) = append_chat_row_with_reasoning(
                        &chats,
                        chat_id,
                        Role::Assistant,
                        calls_line,
                        0,
                        0,
                        &outcome.reasoning,
                    )
                    .await
                    {
                        send(Err(error));
                        return;
                    }
                }

                let mut cancelled_mid_tools = false;
                let mut prefetch: std::collections::BTreeMap<usize, String> = std::collections::BTreeMap::new();
                let chat_key_for_memory = chat_id.to_string();
                for (index, call) in outcome.calls.iter().enumerate() {
                    if cancel.load(Ordering::Relaxed) {
                        for remaining in &outcome.calls[index..] {
                            let row = tool_result_message(
                                &remaining.name,
                                &remaining.arguments,
                                "error: tool call aborted before dispatch",
                            );
                            if let Err(error) =
                                append_chat_row(&chats, chat_id, Role::System, row, 0, 0).await
                            {
                                send(Err(error));
                                return;
                            }
                        }
                        cancelled_mid_tools = true;
                        break;
                    }
                    if prefetch.is_empty() {
                        let mut candidates: Vec<crate::tool_batch::ReadBatchItem> = Vec::new();
                        for next in outcome.calls.iter().skip(index) {
                            let nname = next.name.as_str();
                            let gate = crate::tool_gate::decide_tool_gate(
                                mode,
                                tessari_chat_infrastructure::tools::is_read_only(nname),
                                always_allowed
                                    .lock()
                                    .map(|m| m.allows(&chat_key_for_memory, nname))
                                    .unwrap_or(false),
                                cancel.load(Ordering::Relaxed),
                            );
                            let eligible = crate::tool_batch::is_parallel_read_tool(nname)
                                && declared_names.iter().any(|n| n == nname)
                                && turn_remote_target.is_none()
                                && hook_handle.is_empty()
                                && gate == crate::tool_gate::ToolGateDecision::Run
                                && web_guard.check_call(nname).is_none();
                            if !eligible {
                                candidates.push(crate::tool_batch::ReadBatchItem {
                                    name: nname.to_string(),
                                    runnable_without_approval: false,
                                });
                                break;
                            }
                            candidates.push(crate::tool_batch::ReadBatchItem {
                                name: nname.to_string(),
                                runnable_without_approval: true,
                            });
                        }
                        if let Some(first) = crate::tool_batch::plan_parallel_read_batches(&candidates)
                            .into_iter()
                            .next()
                        {
                            if first.start == 0 && first.end.saturating_sub(first.start) >= 2 {
                                let span = first
                                    .end
                                    .saturating_sub(index)
                                    .min(outcome.calls.len().saturating_sub(index));
                                let end_idx = index.saturating_add(span);
                                let mut tasks: Vec<crate::tool_batch::ReadTaskFuture> = Vec::new();
                                for c in outcome.calls.iter().take(end_idx).skip(index) {
                                    let mut extra_roots = skill_roots.clone();
                                    extra_roots.push(tool_spill_root.clone());
                                    let targs = crate::tool_batch::ReadToolExecArgs {
                                        name: c.name.clone(),
                                        arguments: c.arguments.clone(),
                                        working_dir: working_dir.clone(),
                                        extra_roots,
                                        owner: chat_id.to_string(),
                                        model_label: model.clone(),
                                        supports_images,
                                        goal_authority: goal_authority.clone(),
                                        goal_store,
                                        cancel: cancel.clone(),
                                    };
                                    tasks.push(Box::pin(
                                        crate::tool_batch::execute_allowlisted_read_tool(targs),
                                    ));
                                }
                                let batch = crate::tool_batch::run_parallel_read_tasks(
                                    tasks,
                                    crate::tool_batch::PARALLEL_READ_MAX_IN_FLIGHT,
                                    cancel.clone(),
                                )
                                .await;
                                let merged = crate::tool_batch::merge_batch_in_input_order(
                                    &batch,
                                    "error: tool call aborted before dispatch",
                                    span,
                                );
                                for (off, out_text) in merged.into_iter().enumerate() {
                                    prefetch.insert(index.saturating_add(off), out_text);
                                }
                            }
                        }
                    }
                    let name = call.name.as_str();
                    let arguments = call.arguments.as_str();
                    if mode == tessari_chat_ui::ComposerMode::Auto
                        && name == crate::loop_guard::TOOL_SEARCH_NAME
                    {
                        let parsed: serde_json::Value =
                            serde_json::from_str(arguments).unwrap_or(serde_json::Value::Null);
                        let load_all = parsed
                            .get("load_all")
                            .and_then(|v| v.as_bool())
                            .unwrap_or(false);
                        let query = parsed
                            .get("query")
                            .and_then(|v| v.as_str())
                            .unwrap_or("");
                        let mode_pool = crate::loop_guard::offered_tools_for_mode(mode);
                        let added = crate::tool_dispatch::parity::search_dispatchable_catalog_tools(
                            &mode_pool,
                            &offered_tools,
                            query,
                            load_all,
                        );
                        let n_added = added.len();
                        let visible_native = offered_tools
                            .iter()
                            .filter(|s| s.name != crate::loop_guard::TOOL_SEARCH_NAME)
                            .count();
                        // Top-level offered_tools stay frozen for the whole turn so the
                        // prompt prefix (and KV cache) never shifts mid-turn (GOAL-020 B1);
                        // every advertised tool here has a verified host dispatch path.
                        let result_text =
                            crate::tool_dispatch::parity::tool_search_catalog_result_text(
                                &added,
                                visible_native,
                            );
                        record_event(
                            &event_log,
                            &log_file,
                            "tool",
                            &format!("tool {name} -> matched {n_added} tools ({visible_native} offered)"),
                        );
                        send(Ok(StreamEvent::ToolFinished {
                            name: name.to_string(),
                            output: result_text.clone(),
                            failed: false,
                        }));
                        if let Err(error) = append_chat_row(
                            &chats,
                            chat_id,
                            Role::System,
                            tool_result_message(name, arguments, &result_text),
                            0,
                            0,
                        )
                        .await
                        {
                            send(Err(error));
                            return;
                        }
                        continue;
                    }
                    let is_mcp_call = crate::mcp_tools::is_mcp_tool_name(name);
                    let declared = declared_names.iter().any(|n| n == name);
                    let tool_read_only = if is_mcp_call {
                        false
                    } else {
                        tessari_chat_infrastructure::tools::is_read_only(name)
                    };
                    let gate_decision = crate::tool_gate::decide_tool_gate(
                        mode,
                        tool_read_only,
                        always_allowed
                            .lock()
                            .map(|m| m.allows(&chat_key_for_memory, name))
                            .unwrap_or(false),
                        cancel.load(Ordering::Relaxed),
                    );
                    let mut gate_denial: Option<String> = if !declared && !is_mcp_call {
                        Some(format!(
                            "error: {}",
                            crate::loop_guard::no_such_tool_correction(name, &declared_names)
                        ))
                    } else {
                        match gate_decision {
                            crate::tool_gate::ToolGateDecision::Run
                            | crate::tool_gate::ToolGateDecision::NeedApproval => None,
                            crate::tool_gate::ToolGateDecision::DenyChatOnly
                            | crate::tool_gate::ToolGateDecision::DenyReadOnly
                            | crate::tool_gate::ToolGateDecision::DenyCancelled => {
                                Some(gate_decision.refusal_text().to_string())
                            }
                        }
                    };
                    if gate_denial.is_none() && !is_mcp_call && turn_remote_target.is_none() {
                        if let Some(reason) = web_guard
                            .check_call(name)
                            .or_else(|| edit_recovery.pre_block(name, arguments, working_dir.as_deref()))
                        {
                            gate_denial = Some(reason);
                        }
                    }
                    if gate_denial.is_none() && !hook_handle.is_empty() {
                        let mut pre_in = crate::hook_runtime::HookEventInput::base(
                            tessari_chat_infrastructure::plugins::hooks::HookEvent::PreToolUse,
                            working_dir.as_deref().map(PathBuf::from).unwrap_or_else(|| hook_cwd.clone()),
                            hook_mode,
                        );
                        pre_in.tool_name = name.to_string();
                        pre_in.tool_input_json = arguments.to_string();
                        pre_in.prompt = turn_prompt_for_tools.clone();
                        pre_in.context_tokens = Some(hook_context_budget.current_tokens());
                        pre_in.context_window_tokens = context_window_tokens;
                        let pre_out = hook_handle.fire(chat_id, pre_in).await;
                        crate::hook_delivery::deliver_hook_outcome(
                            &pre_out,
                            &mut pending_notices,
                            &hook_handle,
                            &chats,
                            chat_id,
                            Some(&sender),
                        )
                        .await;
                        if let Some(hd) = pre_out.deny_reason {
                            gate_denial = Some(format!("error: {hd}"));
                        }
                    }
                    if gate_denial.is_none()
                        && matches!(
                            gate_decision,
                            crate::tool_gate::ToolGateDecision::NeedApproval
                        )
                    {
                        let decided = {
                            let id = format!("ap-{step_seq}-{index}");
                            let (tx, mut rx) = tokio::sync::oneshot::channel();
                            *tool_approval_slot.lock().await = Some(PendingApproval {
                                id: id.clone(),
                                chat_key: chat_key_for_memory.clone(),
                                name: name.to_string(),
                                sender: tx,
                            });
                            send(Ok(StreamEvent::ToolApproval {
                                id: id.clone(),
                                name: name.to_string(),
                                arguments: arguments.to_string(),
                            }));
                            let mut approved = false;
                            loop {
                                if cancel.load(Ordering::Relaxed) {
                                    break;
                                }
                                match tokio::time::timeout(
                                    std::time::Duration::from_millis(100),
                                    &mut rx,
                                )
                                .await
                                {
                                    Ok(Ok(decision)) => {
                                        approved = decision;
                                        break;
                                    }
                                    Ok(Err(_)) => break,
                                    Err(_) => continue,
                                }
                            }
                            let mut slot = tool_approval_slot.lock().await;
                            if slot.as_ref().map(|p| p.id == id).unwrap_or(false) {
                                *slot = None;
                            }
                            drop(slot);
                            approved
                                };
                                let final_decision = crate::tool_gate::post_wait_decision(
                                    gate_decision,
                                    cancel.load(Ordering::Relaxed),
                                );
                                if final_decision == crate::tool_gate::ToolGateDecision::DenyCancelled {
                                    gate_denial = Some(
                                        "error: tool call aborted before dispatch".to_string(),
                                    );
                                } else if decided && !cancel.load(Ordering::Relaxed) {
                                    gate_denial = None;
                                } else {
                                    let refusal = final_decision.refusal_text();
                                    gate_denial = if refusal.is_empty() {
                                        Some("error: not approved by the user".to_string())
                                    } else {
                                        Some(refusal.to_string())
                                    };
                                }
                    }
                    let output: String = if let Some(pre) = prefetch.remove(&index) {
                        pre
                    } else if let Some(denial) = gate_denial {
                        denial
                    } else if let Some(target) = turn_remote_target.as_ref() {
                        crate::remote_turn::execute_remote_ssh_tool(
                            name,
                            arguments,
                            target,
                            ssh_hosts_for_tools.as_ref(),
                            &ssh_transport_for_tools,
                        )
                        .await
                    } else if is_mcp_call {
                        crate::mcp_tools::execute_mcp_call(
                            &mcp_manager,
                            &mcp_offer.routes,
                            name,
                            arguments,
                            cancel.clone(),
                            &mcp_tool_prefs,
                        )
                        .await
                    } else if name == "todo_write" {
                        match tessari_chat_infrastructure::tools::execute_todo_write_or_summary(arguments) {
                            Ok(summary) => {
                                let tasks = parse_todo_tasks(arguments);
                                current_todos = tasks.clone();
                                todo_reminder_tracker.record_todo_write_with_args(arguments);
                                if let Err(error) = crate::store::skills_1::todo::save_chat_tasks(
                                    &settings_service,
                                    chat_id,
                                    &tasks,
                                )
                                .await
                                {
                                    record_event(
                                        &event_log,
                                        &log_file,
                                        "error",
                                        &format!("todo checklist persist failed: {error}"),
                                    );
                                }
                                send(Ok(StreamEvent::TodoListFor { chat_id, tasks }));
                                summary
                            }
                            Err(error) => format!("error: {error}"),
                        }
                    } else if tessari_chat_infrastructure::tools::is_delegation_tool(name) {
                        let wd_now = working_dir.clone().unwrap_or_else(|| {
                            default_work_dir.to_string_lossy().into_owned()
                        });
                        let raw_hist = chats
                            .get_chat(chat_id)
                            .await
                            .map(|c| c.messages().to_vec())
                            .unwrap_or_default();
                        let eng_id = engine_id.clone();
                        let (providers, allowed_routes) = crate::delegation_loop::default_route_catalog(
                            &model,
                            &eng_id,
                            &active_label,
                        );
                        let child_ui_port: tessari_chat_infrastructure::tools::uipanel::SharedUiPanelPort =
                            std::sync::Arc::new(crate::uipanelport::AppUiPanelPort::new(
                                ui_panel_bridge_for_tools.clone(),
                            ));
                        let child_ctx = crate::child_agent::ChildContext {
                            ui_panel_port: Some(child_ui_port),
                            engine: engine.clone(),
                            engine_id: eng_id,
                            model: model.clone(),
                            working_dir: wd_now,
                            mode,
                            owner: chat_id.to_string(),
                            cancel: cancel.clone(),
                            parent_history: raw_hist,
                            skill_roots: skill_roots.clone(),
                            providers,
                            allowed_routes,
                        };
                        let parsed_args: serde_json::Value = serde_json::from_str(arguments)
                            .unwrap_or_else(|_| serde_json::json!({}));
                        match crate::delegation_loop::execute_delegation_loop_tool(
                            name,
                            &parsed_args,
                            &child_ctx,
                            &crate::subagents::shared_subagents(),
                        )
                        .await
                        {
                            Ok(out) => out,
                            Err(e) => format!("error: {e}"),
                        }
                    } else if name == "ask_user_question" {
                        match tessari_chat_infrastructure::tools::parse_ask_user_questions(arguments) {
                            Err(error) => format!("error: {error}"),
                            Ok(items) => {
                                let qid = format!("uq-{step_seq}-{index}");
                                let questions: Vec<tessari_chat_ui::UserQuestionItem> = items
                                    .iter()
                                    .map(|q| tessari_chat_ui::UserQuestionItem {
                                        id: q.id.clone(),
                                        question: q.question.clone(),
                                        header: q.header.clone(),
                                        options: q
                                            .options
                                            .iter()
                                            .map(|o| tessari_chat_ui::UserQuestionOption {
                                                label: o.label.clone(),
                                                description: o.description.clone(),
                                            })
                                            .collect(),
                                        multi_select: q.multi_select,
                                    })
                                    .collect();
                                run_user_question_bridge(
                                    &user_question_slot,
                                    &qid,
                                    questions,
                                    &send,
                                    &cancel,
                                )
                                .await
                            }
                        }
                    } else {
                        let name_for_call = name.to_string();
                        let arguments_for_call = arguments.to_string();
                        let working_dir_for_call = working_dir.clone();
                        let skill_roots = skill_roots.clone();
                        let tool_spill_for_call = tool_spill_root.clone();
                        let skill_entries = skill_entries.clone();
                        let search_dirs_for_skill = search_dirs.clone();
                        let custom_folders_for_skill = custom_skill_folders.clone();
                        let disabled_folders_for_tool = disabled_skill_folders.clone();
                        let disabled_names_for_tool = disabled_skill_names.clone();
                        let owner_for_call = chat_id.to_string();
                        let image_route_for_call = Some(
                            tessari_chat_infrastructure::tools::ImageRouteInfo {
                                model_label: model.clone(),
                                supports_images,
                            },
                        );
                        let authority_for_call = goal_authority.clone();
                        let cancel_for_tool = cancel.clone();
                        let ui_bridge_for_call = ui_panel_bridge_for_tools.clone();
                        let join = tokio::task::spawn_blocking(move || {

                            if tessari_chat_infrastructure::tools::is_skill_tool(
                                &name_for_call,
                            ) {
                                return tessari_chat_infrastructure::tools::ToolSessionOutcome {
                                    result: tessari_chat_infrastructure::tools::execute_skill_tool_searching(
                                        &name_for_call,
                                        &arguments_for_call,
                                        &skill_entries,
                                        &search_dirs_for_skill,
                                        &custom_folders_for_skill,
                                        &disabled_folders_for_tool,
                                        &disabled_names_for_tool,
                                    ),
                                    new_working_dir: None,
                                    deferred_notice: None,
                                };
                            }
                            let session_ui_port: tessari_chat_infrastructure::tools::uipanel::SharedUiPanelPort =
                                std::sync::Arc::new(crate::uipanelport::AppUiPanelPort::new(
                                    ui_bridge_for_call,
                                ));
                            let ctx = tessari_chat_infrastructure::tools::ToolSessionContext {
                                ui_panel_port: Some(session_ui_port),
                                ui_owner_chat_id: Some(owner_for_call.as_str()),
                                owner: Some(owner_for_call.as_str()),
                                image_route: image_route_for_call,
                                goal_authority: authority_for_call,
                                goal_store,
                                cancel: Some(cancel_for_tool),
                            };
                            let mut extra_roots_for_call = skill_roots;
                            extra_roots_for_call.push(tool_spill_for_call);
                            tessari_chat_infrastructure::tools::execute_tool_session(
                                &name_for_call,
                                &arguments_for_call,
                                working_dir_for_call.as_deref(),
                                &extra_roots_for_call,
                                &ctx,
                            )
                        });
                        let joined_res = tokio::select! {
                            biased;
                            r = join => r.map_err(|e| format!("{e}")),
                            _ = async {
                                while !cancel.load(Ordering::Relaxed) {
                                    let _ = tokio::time::timeout(
                                        std::time::Duration::from_millis(25),
                                        std::future::pending::<()>(),
                                    )
                                    .await;
                                }
                            } => Err("tool call aborted before dispatch".to_string()),
                        };
                        match joined_res {
                            Ok(outcome) => {
                                if let Some(dir) = outcome.new_working_dir {
                                    working_dir = Some(dir.clone());
                                    if crate::worktree_turn::persists_tool_cd_to_project(turn_strategy) {
                                        if let Ok(updated) =
                                            chats.set_chat_working_dir(chat_id, dir).await
                                        {
                                            chat = updated;
                                            send(Ok(StreamEvent::Chat(chat.clone())));
                                        }
                                    }
                                }
                                if let Some(notice) = outcome.deferred_notice {
                                    pending_notices.push(notice);
                                }
                                match outcome.result {
                                    Ok(value) => value,
                                    Err(error) => format!("error: {error}"),
                                }
                            }
                            Err(error) => format!("error: {error}"),
                        }
                    };
                    let failed = crate::loop_guard::is_tool_error_result(name, &output);
                    web_guard.observe_result(name, failed);
                    if !is_mcp_call && turn_remote_target.is_none() {
                        edit_recovery.observe_result(name, arguments, &output, failed, working_dir.as_deref());
                    }
                    let mut pruned =
                        crate::tool_spill::project_tool_output(name, &output, &tool_spill_root);
                    if name == "edit" && !is_mcp_call {
                        if let Some(hint) = crate::loop_guard::edit_recovery::recovery_hint_for_miss(&pruned) {
                            pruned.push_str("\n\n");
                            pruned.push_str(hint);
                        }
                    }
                    let detail = if failed {
                        let cut = pruned
                            .char_indices()
                            .nth(160)
                            .map(|(idx, _)| idx)
                            .unwrap_or(pruned.len());
                        format!(": {}", &pruned[..cut])
                    } else {
                        String::new()
                    };
                    record_event(
                        &event_log,
                        &log_file,
                        "tool",
                        &format!(
                            "{name} -> {} chars{}{detail}",
                            pruned.len(),
                            if failed { " (failed)" } else { "" }
                        ),
                    );
                    send(Ok(StreamEvent::ToolFinished {
                        name: name.to_string(),
                        output: pruned.chars().take(4_000).collect(),
                        failed,
                    }));
                    let result_row = tool_result_message(name, arguments, &pruned);
                    if let Err(error) = append_chat_row(
                        &chats,
                        chat_id,
                        Role::System,
                        result_row.clone(),
                        0,
                        0,
                    )
                    .await
                    {
                        send(Err(error));
                        return;
                    }
                    if !hook_handle.is_empty() {
                        hook_handle.record_tool_outcome(
                            chat_id, name, arguments, &output, failed,
                        );
                        let mut post_in = crate::hook_runtime::HookEventInput::base(
                            tessari_chat_infrastructure::plugins::hooks::HookEvent::PostToolUse,
                            working_dir.as_deref().map(PathBuf::from).unwrap_or_else(|| hook_cwd.clone()),
                            hook_mode,
                        );
                        post_in.tool_name = name.to_string();
                        post_in.tool_input_json = arguments.to_string();
                        post_in.tool_output = output.clone();
                        post_in.prompt = turn_prompt_for_tools.clone();
                        // Count ONLY the pruned row the model actually receives on the next
                        // round, never the unpruned pre-spill output (phantom +10-25% bug).
                        hook_context_budget.record_tool_result(&result_row);
                        post_in.context_tokens = Some(hook_context_budget.current_tokens());
                        post_in.context_window_tokens = context_window_tokens;
                        let post_out = hook_handle.fire(chat_id, post_in).await;
                        crate::hook_delivery::deliver_hook_outcome(
                            &post_out,
                            &mut pending_notices,
                            &hook_handle,
                            &chats,
                            chat_id,
                            Some(&sender),
                        )
                        .await;
                    }
                    if !cancel.load(Ordering::Relaxed) {
                        let lsp_persisted_trusted: Vec<PathBuf> = app_settings
                            .lsp_diagnostics
                            .trusted_roots
                            .iter()
                            .map(PathBuf::from)
                            .collect();
                        let lsp_roots_for_check =
                            lsp_active_handle.effective_roots(&lsp_persisted_trusted);
                        crate::lsp::maybe_run_post_edit_lsp_check(
                            &lsp_pool,
                            crate::lsp::PostEditToolCall {
                                name,
                                arguments,
                                failed,
                                is_remote: turn_remote_target.is_some(),
                                working_dir: working_dir
                                    .as_deref()
                                    .map(std::path::Path::new),
                                active_lsp_roots: &lsp_roots_for_check,
                                is_coding_chat: lsp_coding_turn,
                            },
                            &app_settings,
                            &mut pending_notices,
                            &mut lsp_notified_statuses,
                        )
                        .await;
                    }
                }

                if cancelled_mid_tools || cancel.load(Ordering::Relaxed) {
                    break;
                }
                if !outcome.calls.is_empty() {
                    step_seq = step_seq.saturating_add(1);
                }
                if outcome.unread {
                    match guard.request_recovery(true) {
                        RecoveryDecision::Nudge(text) => pending_notices.push(text),
                        RecoveryDecision::Stop(reason) => {
                            let note = reason.note();
                            record_event(&event_log, &log_file, "stream", note.as_str());
                            let _ = append_chat_row(&chats, chat_id, Role::Assistant, note, 0, 0).await;
                            break;
                        }
                    }
                }
            }
            record_event(
                &event_log,
                &log_file,
                "stream",
                &format!("reply finished: last prompt {last_prompt_tokens} tokens"),
            );
            // W-X5 context policy: the last round's prompt size against the
            // engine window decides whether the configured action fires.
            if let Some(window) = engine.context_window().filter(|w| *w > 0) {
                let policy = &app_settings.context;
                // Use compacted model-visible history (not all uncompacted DB rows):
                // otherwise post-compact turns keep seeing phantom >80-100% occupancy.
                let hist_est = chats
                    .get_chat(chat_id)
                    .await
                    .ok()
                    .map(|c| {
                        let raw_msgs: Vec<tessari_chat_core::chats::ChatMessage> = c
                            .messages()
                            .iter()
                            .filter(|m| !m.content().starts_with("[tool plugin_hook "))
                            .cloned()
                            .collect();
                        let comp = checkpoints
                            .map
                            .lock()
                            .ok()
                            .and_then(|map| map.get(&chat_id).cloned());
                        let compacted = crate::store::compaction_persist::policy::history_after_compaction(
                            &raw_msgs,
                            comp.as_ref(),
                            chat_id,
                        );
                        let raw_est =
                            crate::store::compaction_persist::policy::estimate_messages_tokens(
                                &compacted,
                            );
                        crate::store::compaction_persist::policy::calibrated_token_estimate(raw_est)
                    })
                    .unwrap_or(0);
                let eff_tokens = crate::store::compaction_persist::policy::effective_prompt_tokens(
                    last_prompt_tokens,
                    hist_est,
                );
                let (triggered, mut banner_pct) = crate::store::compaction_persist::policy::threshold_triggered(
                    eff_tokens,
                    window,
                    policy.compact_threshold_pct,
                );
                if triggered {
                    let action = if policy.action
                        == tessari_chat_ui::app_settings::ContextFillAction::CompactHistory
                    {
                        if !hook_handle.is_empty() {
                            let mut ac_in = crate::hook_runtime::HookEventInput::base(
                                tessari_chat_infrastructure::plugins::hooks::HookEvent::PreCompact,
                                hook_cwd.clone(),
                                hook_mode,
                            )
                            .with_trigger("auto");
                            ac_in.context_tokens = Some(eff_tokens);
                            ac_in.context_window_tokens = window;
                            let ac_out = hook_handle.fire(chat_id, ac_in).await;
                            let mut ac_notes: Vec<String> = Vec::new();
                            crate::hook_delivery::deliver_hook_outcome(
                                &ac_out,
                                &mut ac_notes,
                                &hook_handle,
                                &chats,
                                chat_id,
                                Some(&sender),
                            )
                            .await;
                        }
                        match compact_history_for_chat(
                            &chats,
                            &engine,
                            engine_id.clone(),
                            chat_id,
                            model.clone(),
                            usize::from(policy.keep_recent_messages.max(1)),
                            &checkpoints,
                        )
                        .await
                        {
                            Ok(report) if report.applied => {
                                hook_handle.reset_context_band_flags(chat_id);
                                let after_pct = crate::store::compaction_persist::policy::context_used_pct(
                                    report.after_tokens_est,
                                    window,
                                );
                                banner_pct = after_pct;
                                send(Ok(StreamEvent::CompactionStatus(
                                    tessari_chat_ui::CompactionProgressEvent::Completed {
                                        before_used_pct: crate::store::compaction_persist::policy::context_used_pct(eff_tokens, window),
                                        after_used_pct: after_pct,
                                        after_tokens_est: report.after_tokens_est,
                                    },
                                )));
                                policy.action
                            }
                            Ok(_) => tessari_chat_ui::app_settings::ContextFillAction::NotifyOnly,
                            Err(error) => {
                                record_event(
                                    &event_log,
                                    &log_file,
                                    "error",
                                    &format!("auto-compact failed: {error}"),
                                );
                                send(Ok(StreamEvent::CompactionStatus(
                                    tessari_chat_ui::CompactionProgressEvent::Failed {
                                        message: error.clone(),
                                    },
                                )));
                                tessari_chat_ui::app_settings::ContextFillAction::NotifyOnly
                            }
                        }
                    } else {
                        policy.action
                    };
                    send(Ok(StreamEvent::ContextFill {
                        used_pct: banner_pct,
                        action,
                    }));
                }
            }
            match chats.get_chat(chat_id).await {
                Ok(chat) => send(Ok(StreamEvent::Chat(chat))),
                Err(error) => send(Err(error.to_string())),
            }
        });
        Box::pin(receiver)
    }
}
