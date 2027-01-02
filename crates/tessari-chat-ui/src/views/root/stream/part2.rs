//! Stream slice of `RootView` (pure code motion from `views/root.rs`).

use super::*;

impl RootView {
    /// Copies a message's text to the clipboard.
    pub(crate) fn copy_message(
        &mut self,
        message_id: tessari_chat_types::MessageId,
        cx: &mut Context<Self>,
    ) {
        let text = self
            .state
            .chats
            .iter()
            .flat_map(|chat| chat.messages().iter())
            .find(|message| message.id() == message_id)
            .map(|message| message.content().to_string());
        if let Some(text) = text {
            cx.write_to_clipboard(gpui::ClipboardItem::new_string(text));
            self.dispatch(Message::ShowCopyToast, cx);
            let seq = self.state.copy_toast_seq;
            cx.spawn(async move |this, cx| {
                cx.background_executor()
                    .timer(std::time::Duration::from_millis(1500))
                    .await;
                let _ = this.update(&mut *cx, |this, cx| {
                    this.dispatch(Message::HideCopyToast(seq), cx)
                });
            })
            .detach();
        }
    }

    /// Sends a message's text again: the user message itself, or the user turn preceding an assistant reply.
    pub(crate) fn resend_message(
        &mut self,
        message_id: tessari_chat_types::MessageId,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let target_text = self
            .state
            .chats
            .iter()
            .find_map(|chat| crate::app::resend_target_text(chat.messages(), message_id));
        let Some(content) = target_text else {
            return;
        };
        self.composer
            .update(cx, |input, cx| input.set_value(content, window, cx));
        self.dispatch(
            Message::DraftChanged(self.composer.read(cx).value().to_string()),
            cx,
        );
        self.send_draft(window, cx);
    }

    /// Shared send path for the button and the Cmd+Enter shortcut.
    pub(crate) fn send_draft(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let draft = self
            .paste_model
            .expand_draft(&self.state.draft)
            .trim()
            .to_string();
        if draft.is_empty() && self.state.draft_attachments.is_empty() {
            return;
        }
        let chat_id = self
            .state
            .current
            .or_else(|| self.state.chats.first().map(|chat| chat.id()));
        if let Some(target_id) = chat_id {
            if self.is_chat_terminal_locked(target_id) {
                cx.notify();
                return;
            }
        }
        if self.try_handle_local_tasklist(&draft, chat_id, cx) {
            self.composer
                .update(cx, |input, cx| input.set_value("", window, cx));
            self.paste_model.clear();
            self.paste_preview_id = None;
            self.dispatch(Message::DraftChanged(String::new()), cx);
            self.close_palette_popup();
            cx.notify();
            return;
        }
        // Explicit user composer send is the resume trigger promised by `DrainMode::Paused`.
        if let Some(target_id) = chat_id {
            self.send_queue.resume_after_explicit_send(target_id);
        }
        let busy = self.state.streaming.is_some()
            || self.active_turn_chat.is_some()
            || self.compact_in_flight;
        let slash_route =
            crate::commands::classify_slash_enter_route(&draft, busy, &|word: &str| {
                crate::commands::is_local_only_system_command(word.trim_start_matches('/'))
            });
        if slash_route == crate::commands::SlashEnterRoute::HandleLocalOnly {
            self.composer
                .update(cx, |input, cx| input.set_value("", window, cx));
            self.paste_model.clear();
            self.paste_preview_id = None;
            self.dispatch(Message::DraftChanged(String::new()), cx);
            self.dispatch(
                Message::SkillStatusNotice(Some(
                    "local system command handled (no chat send)".to_string(),
                )),
                cx,
            );
            cx.notify();
            return;
        }
        // Slash-commands: built-ins plus every registered skill
        // (`/{skill_name} {args}` — the palette advertises the same set).
        let skill_names: Vec<String> = self
            .state
            .skills
            .iter()
            .map(|skill| skill.name.clone())
            .collect();
        let plugin_cmd_names: Vec<String> = self
            .plugin_commands
            .iter()
            .map(|c| c.name.clone())
            .collect();
        match crate::commands_plugin::parse_with_plugin_commands(
            &draft,
            &skill_names,
            &plugin_cmd_names,
        ) {
            Ok(Some(crate::commands::ComposerCommand::Compact)) => {
                self.composer
                    .update(cx, |input, cx| input.set_value("", window, cx));
                self.paste_model.clear();
                self.paste_preview_id = None;
                self.dispatch(Message::DraftChanged(String::new()), cx);
                self.close_palette_popup();
                if let Some(target) = chat_id.or(self.active_turn_chat) {
                    self.send_queue.enqueue_compact(target);
                    let busy = self.state.streaming.is_some()
                        || self.active_turn_chat.is_some()
                        || self.compact_in_flight;
                    if !busy {
                        for eff in self.send_queue.kick_if_idle(target, false) {
                            if let QueueEffect::Start(item) = eff {
                                self.launch_queued(item, cx);
                            }
                        }
                    }
                    cx.notify();
                } else {
                    self.dispatch(Message::Error("no chat to compact".to_string()), cx);
                }
                return;
            }
            Ok(Some(crate::commands::ComposerCommand::Skill { name, args })) => {
                if let Some(canon) =
                    crate::skill_toggle::disabled_skill_match(&self.state.skills, &name)
                {
                    self.composer
                        .update(cx, |input, cx| input.set_value("", window, cx));
                    self.paste_model.clear();
                    self.paste_preview_id = None;
                    self.dispatch(Message::DraftChanged(String::new()), cx);
                    self.close_palette_popup();
                    self.dispatch(
                        Message::SkillStatusNotice(Some(
                            crate::skill_toggle::disabled_skill_notice(&canon),
                        )),
                        cx,
                    );
                    return;
                }
                let raw_command = draft.clone();
                self.composer
                    .update(cx, |input, cx| input.set_value("", window, cx));
                self.paste_model.clear();
                self.paste_preview_id = None;
                self.dispatch(Message::DraftChanged(String::new()), cx);
                self.close_palette_popup();
                if !args.trim().is_empty() {
                    let attachments = std::mem::take(&mut self.state.draft_attachments);
                    self.enqueue_command_or_launch(chat_id, raw_command, attachments, cx);
                    return;
                }
                let store = self.store.clone();
                cx.spawn(async move |this, cx| {
                    // Load only: persist the skill into the chat so it
                    // applies to the whole conversation.
                    let outcome = async {
                        let id = match chat_id {
                            Some(id) => id,
                            None => store.create_chat(None).await?.id(),
                        };
                        let (canonical, text) = store.skill_markdown(name).await?;
                        store
                            .inject_skill(id, canonical, text)
                            .await
                            .map_err(|e| e.to_string())
                    };
                    let message = match outcome.await {
                        Ok(chat) => Message::ChatUpserted(chat),
                        Err(error) => Message::Error(error),
                    };
                    let _ = this.update(&mut *cx, |this, cx| this.dispatch(message, cx));
                })
                .detach();
                return;
            }
            Ok(Some(crate::commands::ComposerCommand::PluginCommand { .. })) => {
                let raw_command = draft.clone();
                let attachments = std::mem::take(&mut self.state.draft_attachments);
                self.composer
                    .update(cx, |input, cx| input.set_value("", window, cx));
                self.paste_model.clear();
                self.paste_preview_id = None;
                self.dispatch(Message::DraftChanged(String::new()), cx);
                self.close_palette_popup();
                self.enqueue_command_or_launch(chat_id, raw_command, attachments, cx);
                return;
            }
            Ok(Some(crate::commands::ComposerCommand::Mcp(action))) => {
                self.composer
                    .update(cx, |input, cx| input.set_value("", window, cx));
                self.paste_model.clear();
                self.paste_preview_id = None;
                self.dispatch(Message::DraftChanged(String::new()), cx);
                self.close_palette_popup();
                match action {
                    crate::commands::McpSlashAction::List => self.open_mcp_page(cx),
                    crate::commands::McpSlashAction::Status => self.run_mcp_status_notice(cx),
                    crate::commands::McpSlashAction::TestAll => {
                        self.test_mcp(crate::mcp_state::McpTestTarget::All, cx);
                    }
                    crate::commands::McpSlashAction::TestOne(name) => {
                        self.test_mcp(crate::mcp_state::McpTestTarget::Name(name), cx);
                    }
                }
                return;
            }
            Ok(None) => {}
            Err(error) => {
                if slash_route == crate::commands::SlashEnterRoute::EnqueueCommand {
                    // Busy `/cmd` input is always classified as a command and queued (+1),
                    // never sent as an immediate chat turn or rejected into plain text.
                    self.close_palette_popup();
                    self.composer
                        .update(cx, |input, cx| input.set_value("", window, cx));
                    self.paste_model.clear();
                    self.paste_preview_id = None;
                    self.dispatch(Message::DraftChanged(String::new()), cx);
                    let attachments = std::mem::take(&mut self.state.draft_attachments);
                    self.enqueue_command_or_launch(chat_id, draft, attachments, cx);
                    return;
                }
                if draft.split_whitespace().next() == Some("/mcp") {
                    self.dispatch(Message::McpStatusNotice(Some(error)), cx);
                } else {
                    self.dispatch(Message::Error(error), cx);
                }
                return;
            }
        }
        if slash_route == crate::commands::SlashEnterRoute::EnqueueCommand {
            self.composer
                .update(cx, |input, cx| input.set_value("", window, cx));
            self.paste_model.clear();
            self.paste_preview_id = None;
            self.dispatch(Message::DraftChanged(String::new()), cx);
            let attachments = std::mem::take(&mut self.state.draft_attachments);
            self.enqueue_command_or_launch(chat_id, draft, attachments, cx);
            return;
        }
        // Normal message: clear the input (queued or sent, input clears the same way).
        let attachments = std::mem::take(&mut self.state.draft_attachments);
        self.composer
            .update(cx, |input, cx| input.set_value("", window, cx));
        self.paste_model.clear();
        self.paste_preview_id = None;
        self.dispatch(Message::DraftChanged(String::new()), cx);
        self.enqueue_or_begin(chat_id, draft, attachments, None, cx);
    }

    /// Queues a slash command when a turn is busy, or runs it through the queue now.
    pub(crate) fn enqueue_command_or_launch(
        &mut self,
        chat_id: Option<ChatId>,
        raw_command: String,
        attachments: Vec<String>,
        cx: &mut Context<Self>,
    ) {
        let busy = self.state.streaming.is_some()
            || self.active_turn_chat.is_some()
            || self.compact_in_flight;
        let target = chat_id.or(self.active_turn_chat);
        if let Some(target_id) = target {
            if self.is_chat_terminal_locked(target_id) {
                cx.notify();
                return;
            }
            self.send_queue
                .enqueue_command(target_id, raw_command, attachments);
            self.flush_send_queue_persistence(cx);
            if !busy {
                for eff in self.send_queue.kick_if_idle(target_id, false) {
                    if let QueueEffect::Start(item) = eff {
                        self.launch_queued(item, cx);
                    }
                }
            }
            cx.notify();
        } else {
            self.resolve_and_launch_command(None, raw_command, attachments, cx);
        }
    }

    /// Runs `/compact` outside a model turn, holding the turn slot so queued prompts wait for it.
    pub(crate) fn run_compact_for_chat(&mut self, chat_id: ChatId, cx: &mut Context<Self>) {
        // Immediate `/compact` bubble in chat history view BEFORE summary runs (CB-10).
        if let Some(echo_chat) = crate::views::compaction::command_echo::with_command_echo(
            &self.state.chats,
            chat_id,
            "/compact",
        ) {
            if let Some(slot) = self.state.chats.iter_mut().find(|c| c.id() == chat_id) {
                *slot = echo_chat;
            }
            cx.notify();
        }
        self.compact_in_flight = true;
        cx.notify();
        let before_used = self.state.context_occupancy().map(|(u, _)| u).unwrap_or(0);
        let store = self.store.clone();
        cx.spawn(async move |this, cx| {
            let result = store.compact_chat_report(chat_id).await;
            let _ = this.update(&mut *cx, |this, cx| {
                this.compact_in_flight = false;
                match result {
                    Ok(report) if report.applied => {
                        let keep_recent = usize::from(
                            this.state.app_settings.context.keep_recent_messages.max(1),
                        );
                        let after_est = if report.after_tokens_est > 0 {
                            report.after_tokens_est
                        } else {
                            crate::views::compaction::estimate_kept_chat_tokens(
                                &this.state.chats,
                                chat_id,
                                keep_recent,
                            )
                        };
                        let to_pct = |tokens: u64| {
                            this.state
                                .context_window
                                .filter(|w| *w > 0)
                                .map(|w| {
                                    u8::try_from(tokens.saturating_mul(100) / w.max(1))
                                        .unwrap_or(100)
                                })
                                .unwrap_or(0)
                        };
                        let after_pct = to_pct(after_est);
                        let before_pct = to_pct(before_used);
                        this.dispatch(
                            Message::CompactionStatus(
                                crate::views::compaction::CompactionProgressEvent::Completed {
                                    before_used_pct: before_pct,
                                    after_used_pct: after_pct,
                                    after_tokens_est: after_est,
                                },
                            ),
                            cx,
                        );
                        this.reload_chats(cx);
                        if let Some(QueueEffect::Start(next)) =
                            this.send_queue.on_turn_quiesced(chat_id, true)
                        {
                            this.launch_queued(next, cx);
                        }
                    }
                    Ok(_) => {
                        this.reload_chats(cx);
                        this.dispatch(
                            Message::SkillStatusNotice(Some(
                                "nothing to compact in this chat yet".to_string(),
                            )),
                            cx,
                        );
                        if let Some(QueueEffect::Start(next)) =
                            this.send_queue.on_turn_quiesced(chat_id, true)
                        {
                            this.launch_queued(next, cx);
                        }
                    }
                    Err(error) => {
                        // Never leave queue hanging on a failed /compact message:
                        // surface error and immediately run next queued item.
                        this.dispatch(Message::Error(format!("Compaction failed: {error}")), cx);
                        this.reload_chats(cx);
                        if let Some(QueueEffect::Start(next)) =
                            this.send_queue.on_turn_quiesced(chat_id, true)
                        {
                            this.launch_queued(next, cx);
                        }
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    /// Enqueues into the target chat's FIFO when a turn is busy, else sends now.
    pub(crate) fn enqueue_or_begin(
        &mut self,
        chat_id: Option<ChatId>,
        text: String,
        attachments: Vec<String>,
        skill: Option<(String, String)>,
        cx: &mut Context<Self>,
    ) {
        if let Some(lock_target) = chat_id.or(self.active_turn_chat) {
            if self.is_chat_terminal_locked(lock_target) {
                cx.notify();
                return;
            }
        }
        let busy = self.state.streaming.is_some()
            || self.active_turn_chat.is_some()
            || self.compact_in_flight;
        if busy {
            if let Some(target) = chat_id.or(self.active_turn_chat) {
                self.send_queue.enqueue(target, text, attachments, skill);
                self.flush_send_queue_persistence(cx);
                cx.notify();
                return;
            }
        }
        self.begin_reply_for(chat_id, text, attachments, skill, cx);
        self.flush_send_queue_persistence(cx);
    }

    /// Starts one turn for an explicit `chat_id` and text (never re-reads current draft).
    pub(crate) fn begin_reply_for(
        &mut self,
        chat_id: Option<ChatId>,
        draft: String,
        attachments: Vec<String>,
        skill: Option<(String, String)>,
        cx: &mut Context<Self>,
    ) {
        if let Some(cid) = chat_id {
            self.store.clear_subagent_stop_quiet(cid);
            self.reload_chat_tasks_for_chat(cid, cx);
        }
        self.record_prompt_for_history(&draft);
        if let Some(lock_id) = chat_id {
            if self.is_chat_terminal_locked(lock_id) {
                cx.notify();
                return;
            }
        }
        let store = self.store.clone();
        let mode = self.state.mode;
        let effort = self.state.effort;
        self.turn_cancel_kind = TurnCancelKind::Normal;
        if let Some(id) = chat_id {
            self.active_turn_chat = Some(id);
            self.send_queue.note_chat_activity(id);
        }
        self.stick_to_bottom = true;
        let viewing_target = self.state.current == chat_id;
        self.state.pending_attachments = attachments.clone();
        if viewing_target {
            self.dispatch(Message::PendingUser(Some(draft.clone())), cx);
        }
        let skill = skill.or_else(|| self.pending_skill.take());
        let new_chat_mode = self.pending_chat_mode.take().unwrap_or_default();
        self.reply_gen = self.reply_gen.saturating_add(1);
        let gen = self.reply_gen;
        let staged_commit_target = chat_id.and_then(|id| self.take_staged_commit_for_chat(id));
        cx.spawn(async move |this, cx| {
            let chat_id = match chat_id {
                Some(id) => id,
                None => match store.create_chat(None).await {
                    Ok(mut chat) => {
                        if chat.chat_mode() != new_chat_mode {
                            if let Ok(updated) = store.set_chat_mode(chat.id(), new_chat_mode).await
                            {
                                chat = updated;
                            }
                        }
                        chat.id()
                    }
                    Err(error) => {
                        let _ = this.update(&mut *cx, |this, cx| {
                            if this.reply_gen == gen {
                                this.active_turn_chat = None;
                                this.dispatch(Message::Error(error), cx);
                            }
                        });
                        return;
                    }
                },
            };
            let store = store.clone();
            let _ = this.update(&mut *cx, |this, cx| {
                this.active_turn_chat = Some(chat_id);
                this.dispatch(Message::ReplyStarted, cx)
            });
            if let Some(target_id) = staged_commit_target {
                if let Err(error) = store.truncate_chat_from(chat_id, target_id).await {
                    let _ = this.update(&mut *cx, |this, cx| {
                        this.active_turn_chat = None;
                        this.dispatch(crate::app::Message::Error(error), cx);
                    });
                    return;
                }
                if let Ok(chats) = store.load_chats().await {
                    let _ = this.update(&mut *cx, |this, cx| {
                        this.state.chats = chats;
                        cx.notify();
                    });
                }
            }
            let mut stream = store.stream_reply(chat_id, draft, attachments, mode, effort, skill);
            use futures::StreamExt;
            let mut saw_error = false;
            while let Some(event) = stream.next().await {
                let (message, is_error) = stream_event_to_message(event);
                if is_error {
                    saw_error = true;
                }
                let _ = this.update(&mut *cx, |this, cx| this.dispatch(message, cx));
            }
            let _ = this.update(&mut *cx, |this, cx| {
                this.finish_turn_quiesced(gen, chat_id, saw_error, cx)
            });
        })
        .detach();
    }

    /// Runs ONLY at stream channel close (worker quiescence), never on early UI flags.
    pub(crate) fn finish_turn_quiesced(
        &mut self,
        gen: u64,
        chat_id: ChatId,
        _saw_error: bool,
        cx: &mut Context<Self>,
    ) {
        // Stale worker close must never clear a newer turn's streaming or touch its queue.
        if self.reply_gen != gen {
            return;
        }
        self.dispatch(Message::ReplyFinished, cx);
        // Always reload persisted chats at worker quiescence: after an error the
        // in-memory list may still hold the turn-start snapshot (user + partial
        // ephemeral buffer cleared), hiding rounds that ARE saved in storage.
        self.reload_chats(cx);
        self.reload_chat_tasks_for_chat(chat_id, cx);
        self.active_turn_chat = None;
        let kind = std::mem::replace(&mut self.turn_cancel_kind, TurnCancelKind::Normal);
        if self.drain_immediate_sends_if_idle(cx) {
            return;
        }
        // Queue continuation rule: only explicit human Stop pauses remaining items;
        // hook checkpoint stops and stream errors advance to the next queued command.
        let advance =
            !crate::send_queue::pauses_queue_after_turn_end(kind == TurnCancelKind::UserStop);
        if let Some(QueueEffect::Start(item)) = self.send_queue.on_turn_quiesced(chat_id, advance) {
            self.launch_queued(item, cx);
            return;
        }
        let viewing = self.state.current;
        if let Some(cur) = viewing {
            if cur != chat_id {
                if let Some(QueueEffect::Start(item)) =
                    self.send_queue.kick_if_idle(cur, false).into_iter().next()
                {
                    self.launch_queued(item, cx);
                }
            }
        }
    }

    pub(crate) fn sync_composer_placeholder(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let desired = composer_placeholder_text(self.state.engine_label.is_some());
        let current = self
            .composer
            .read(cx)
            .presentation()
            .placeholder()
            .to_string();
        if current != desired {
            self.composer
                .update(cx, |s, cx| s.set_placeholder(desired, window, cx));
        }
    }
}
