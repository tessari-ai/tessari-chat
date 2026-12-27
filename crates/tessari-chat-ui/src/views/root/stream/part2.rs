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
        let draft = self.state.draft.trim().to_string();
        if draft.is_empty() && self.state.draft_attachments.is_empty() {
            return;
        }
        let chat_id = self
            .state
            .current
            .or_else(|| self.state.chats.first().map(|chat| chat.id()));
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
                self.composer
                    .update(cx, |input, cx| input.set_value("", window, cx));
                self.dispatch(Message::DraftChanged(String::new()), cx);
                let store = self.store.clone();
                cx.spawn(async move |this, cx| {
                    let message = match store.skill_markdown(name).await {
                        Ok((canonical, text)) => {
                            if args.trim().is_empty() {
                                // Load only: persist the skill into the chat
                                // so it applies to the whole conversation.
                                let outcome = async {
                                    let id = match chat_id {
                                        Some(id) => id,
                                        None => store.create_chat(None).await?.id(),
                                    };
                                    store.inject_skill(id, canonical, text).await
                                };
                                match outcome.await {
                                    Ok(chat) => Message::ChatUpserted(chat),
                                    Err(error) => Message::Error(error),
                                }
                            } else {
                                // Load for this request: instructions ride the
                                // stream, args go as the user message.
                                let _ = this.update(&mut *cx, |this, cx| {
                                    this.dispatch(Message::DraftChanged(args.clone()), cx);
                                    this.enqueue_or_begin(
                                        chat_id,
                                        args.clone(),
                                        Vec::new(),
                                        Some((canonical, text)),
                                        cx,
                                    );
                                });
                                return;
                            }
                        }
                        Err(error) => Message::Error(error),
                    };
                    let _ = this.update(&mut *cx, |this, cx| this.dispatch(message, cx));
                })
                .detach();
                return;
            }
            Ok(Some(crate::commands::ComposerCommand::PluginCommand { name, args })) => {
                self.composer
                    .update(cx, |input, cx| input.set_value("", window, cx));
                self.dispatch(Message::DraftChanged(String::new()), cx);
                self.close_palette_popup();
                let store = self.store.clone();
                cx.spawn(async move |this, cx| {
                    match store.render_plugin_command(name, args).await {
                        Ok(expanded) => {
                            let _ = this.update(&mut *cx, |this, cx| {
                                this.enqueue_or_begin(chat_id, expanded, Vec::new(), None, cx);
                            });
                        }
                        Err(error) => {
                            let _ = this.update(&mut *cx, |this, cx| {
                                this.dispatch(Message::Error(error), cx)
                            });
                        }
                    }
                })
                .detach();
                return;
            }
            Ok(Some(crate::commands::ComposerCommand::Mcp(action))) => {
                self.composer
                    .update(cx, |input, cx| input.set_value("", window, cx));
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
                if draft.split_whitespace().next() == Some("/mcp") {
                    self.dispatch(Message::McpStatusNotice(Some(error)), cx);
                } else {
                    self.dispatch(Message::Error(error), cx);
                }
                return;
            }
        }
        // Normal message: clear the input (queued or sent, input clears the same way).
        let attachments = std::mem::take(&mut self.state.draft_attachments);
        self.composer
            .update(cx, |input, cx| input.set_value("", window, cx));
        self.dispatch(Message::DraftChanged(String::new()), cx);
        self.enqueue_or_begin(chat_id, draft, attachments, None, cx);
    }

    /// Runs `/compact` outside a model turn, holding the turn slot so queued prompts wait for it.
    pub(crate) fn run_compact_for_chat(&mut self, chat_id: ChatId, cx: &mut Context<Self>) {
        self.compact_in_flight = true;
        cx.notify();
        let store = self.store.clone();
        cx.spawn(async move |this, cx| {
            let result = store.compact_chat(chat_id).await;
            let _ = this.update(&mut *cx, |this, cx| {
                this.compact_in_flight = false;
                match result {
                    Ok(true) => {
                        this.dispatch(
                            Message::ContextFill {
                                used_pct: 0,
                                action: crate::app_settings::ContextFillAction::CompactHistory,
                            },
                            cx,
                        );
                        if let Some(QueueEffect::Start(next)) =
                            this.send_queue.on_turn_quiesced(chat_id, true)
                        {
                            this.launch_queued(next, cx);
                        }
                    }
                    Ok(false) => {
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
                        this.send_queue.pause_for_error(chat_id);
                        this.dispatch(Message::Error(error), cx);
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
        let busy = self.state.streaming.is_some()
            || self.active_turn_chat.is_some()
            || self.compact_in_flight;
        if busy {
            if let Some(target) = chat_id.or(self.active_turn_chat) {
                self.send_queue.enqueue(target, text, attachments, skill);
                cx.notify();
                return;
            }
        }
        self.begin_reply_for(chat_id, text, attachments, skill, cx);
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
        let store = self.store.clone();
        let mode = self.state.mode;
        let effort = self.state.effort;
        self.turn_cancel_kind = TurnCancelKind::Normal;
        if let Some(id) = chat_id {
            self.active_turn_chat = Some(id);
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
                            this.dispatch(Message::Error(error), cx)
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
        saw_error: bool,
        cx: &mut Context<Self>,
    ) {
        self.dispatch(Message::ReplyFinished, cx);
        // Always reload persisted chats at worker quiescence: after an error the
        // in-memory list may still hold the turn-start snapshot (user + partial
        // ephemeral buffer cleared), hiding rounds that ARE saved in storage.
        self.reload_chats(cx);
        if self.reply_gen != gen {
            return;
        }
        self.active_turn_chat = None;
        let kind = std::mem::replace(&mut self.turn_cancel_kind, TurnCancelKind::Normal);
        if saw_error && kind != TurnCancelKind::SendNow {
            self.send_queue.pause_for_error(chat_id);
        }
        let advance = kind != TurnCancelKind::UserStop;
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
