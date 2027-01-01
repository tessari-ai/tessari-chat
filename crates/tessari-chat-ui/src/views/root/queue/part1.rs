//! Queue slice of `RootView` (pure code motion from `views/root.rs`).

use super::*;

impl RootView {
    /// Clears all pending items for current chat only; never launches or dispatches anything.
    pub(crate) fn queue_clear_all_current_chat(&mut self, cx: &mut Context<Self>) {
        let chat_id = self
            .state
            .current
            .or_else(|| self.state.chats.first().map(|c| c.id()))
            .or(self.active_turn_chat);
        if let Some(cid) = chat_id {
            let removed = self.send_queue.clear_all_for_chat(cid);
            if removed > 0 {
                cx.notify();
            }
        }
        self.flush_send_queue_persistence(cx);
    }

    pub(crate) fn queue_toggle_collapse(&mut self, cx: &mut Context<Self>) {
        let next = !self.send_queue.collapsed();
        self.send_queue.set_collapsed(next);
        cx.notify();
    }

    pub(crate) fn queue_item_action(
        &mut self,
        kind: QueueActionKind,
        item_id: u64,
        cx: &mut Context<Self>,
    ) {
        if let Some(cid) = self
            .state
            .current
            .or_else(|| self.state.chats.first().map(|c| c.id()))
        {
            self.queue_action_for_chat(kind, item_id, cid, cx);
        }
    }

    pub(crate) fn queue_toggle_pause(&mut self, cx: &mut Context<Self>) {
        if let Some(cid) = self
            .state
            .current
            .or_else(|| self.state.chats.first().map(|c| c.id()))
        {
            if self.is_chat_terminal_locked(cid) {
                cx.notify();
                return;
            }
            let busy = self.state.streaming.is_some()
                || self.active_turn_chat.is_some()
                || self.compact_in_flight;
            let effs = self.send_queue.toggle_paused(cid, busy);
            for eff in effs {
                if let QueueEffect::Start(item) = eff {
                    self.launch_queued(item, cx);
                }
            }
            self.flush_send_queue_persistence(cx);
            cx.notify();
        }
    }

    pub(crate) fn queue_action_for_chat(
        &mut self,
        kind: QueueActionKind,
        item_id: u64,
        chat_id: ChatId,
        cx: &mut Context<Self>,
    ) {
        if self.is_chat_terminal_locked(chat_id)
            && !matches!(
                kind,
                QueueActionKind::Delete
                    | QueueActionKind::Edit
                    | QueueActionKind::Collapse
                    | QueueActionKind::Expand
            )
        {
            cx.notify();
            return;
        }
        let busy = self.state.streaming.is_some()
            || self.active_turn_chat.is_some()
            || self.compact_in_flight;
        let effs = match kind {
            QueueActionKind::Delete => {
                self.send_queue.delete(chat_id, item_id);
                Vec::new()
            }
            QueueActionKind::Edit => Vec::new(),
            QueueActionKind::SendAll => self.send_queue.send_all(chat_id, busy),
            QueueActionKind::SendUpTo => self.send_queue.send_up_to(chat_id, item_id, busy),
            QueueActionKind::SendNow => {
                let out = self.send_queue.send_now(chat_id, item_id, busy);
                if out.contains(&QueueEffect::CancelActive) {
                    self.store.cancel_reply();
                    self.turn_cancel_kind = TurnCancelKind::SendNow;
                    self.dispatch(Message::ReplyFinished, cx);
                    if self.active_turn_chat.is_none() {
                        if let Some(QueueEffect::Start(item)) =
                            self.send_queue.on_turn_quiesced(chat_id, true)
                        {
                            self.launch_queued(item, cx);
                        }
                    }
                    cx.notify();
                    return;
                }
                out
            }
            QueueActionKind::Collapse | QueueActionKind::Expand => {
                self.queue_toggle_collapse(cx);
                return;
            }
        };
        for eff in effs {
            if let QueueEffect::Start(item) = eff {
                self.launch_queued(item, cx);
            }
        }
        cx.notify();
        self.flush_send_queue_persistence(cx);
    }

    pub(crate) fn launch_queued(&mut self, item: QueuedItem, cx: &mut Context<Self>) {
        // Item was already removed from in-memory queue before handoff; persist that deletion BEFORE model turn starts.
        self.flush_send_queue_persistence(cx);
        if item.compact {
            self.run_compact_for_chat(item.chat_id, cx);
            return;
        }
        if let Some(raw) = item.raw_command {
            self.resolve_and_launch_command(Some(item.chat_id), raw, item.attachments, cx);
            return;
        }
        self.begin_reply_for(
            Some(item.chat_id),
            item.text,
            item.attachments,
            item.skill,
            cx,
        );
    }

    /// Resolves a queued `/command args` at dispatch time: user bubble and DB
    /// keep the raw command while the expanded body rides the model instruction channel.
    pub(crate) fn resolve_and_launch_command(
        &mut self,
        chat_id: Option<ChatId>,
        raw: String,
        attachments: Vec<String>,
        cx: &mut Context<Self>,
    ) {
        if self.try_handle_local_tasklist(&raw, chat_id.or(self.state.current), cx) {
            return;
        }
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
        if let Some(id) = chat_id {
            self.active_turn_chat = Some(id);
        }
        match crate::commands_plugin::parse_with_plugin_commands(
            &raw,
            &skill_names,
            &plugin_cmd_names,
        ) {
            Ok(Some(crate::commands::ComposerCommand::Compact)) => {
                self.active_turn_chat = None;
                if let Some(id) = chat_id {
                    self.run_compact_for_chat(id, cx);
                } else {
                    self.dispatch(Message::Error("no chat to compact".to_string()), cx);
                }
                cx.notify();
            }
            Ok(Some(crate::commands::ComposerCommand::Skill { name, .. })) => {
                if let Some(canon) =
                    crate::skill_toggle::disabled_skill_match(&self.state.skills, &name)
                {
                    self.fail_queued_command(
                        chat_id,
                        crate::skill_toggle::disabled_skill_notice(&canon),
                        cx,
                    );
                    return;
                }
                let store = self.store.clone();
                let raw_for_display = raw;
                cx.spawn(async move |this, cx| {
                    let result = store.skill_markdown(name).await;
                    let _ = this.update(&mut *cx, |this, cx| match result {
                        Ok((canonical, text)) => {
                            this.begin_reply_for(
                                chat_id,
                                raw_for_display,
                                attachments,
                                Some((canonical, text)),
                                cx,
                            );
                        }
                        Err(error) => this.fail_queued_command(chat_id, error, cx),
                    });
                })
                .detach();
            }
            Ok(Some(crate::commands::ComposerCommand::PluginCommand { name, args })) => {
                let store = self.store.clone();
                let raw_for_display = raw;
                let label = format!("command /{name}");
                cx.spawn(async move |this, cx| {
                    let result = store.render_plugin_command(name, args).await;
                    let _ = this.update(&mut *cx, |this, cx| match result {
                        Ok(expanded) => {
                            this.begin_reply_for(
                                chat_id,
                                raw_for_display,
                                attachments,
                                Some((label, expanded)),
                                cx,
                            );
                        }
                        Err(error) => this.fail_queued_command(chat_id, error, cx),
                    });
                })
                .detach();
            }
            Ok(None) => {
                self.active_turn_chat = None;
                self.begin_reply_for(chat_id, raw, attachments, None, cx);
            }
            Ok(Some(crate::commands::ComposerCommand::Mcp(_))) => {
                self.fail_queued_command(
                    chat_id,
                    "MCP commands run directly from the composer".to_string(),
                    cx,
                );
            }
            Err(error) => self.fail_queued_command(chat_id, error, cx),
        }
    }

    fn fail_queued_command(
        &mut self,
        chat_id: Option<ChatId>,
        error: String,
        cx: &mut Context<Self>,
    ) {
        self.active_turn_chat = None;
        self.dispatch(Message::Error(error), cx);
        // Bad queued command must not strand the whole queue on an error message:
        // report the error and advance to the next queued item immediately.
        if let Some(id) = chat_id {
            if let Some(QueueEffect::Start(next)) = self.send_queue.on_turn_quiesced(id, true) {
                self.launch_queued(next, cx);
            }
        }
        cx.notify();
    }

    /// Ensures per-question custom input entities match the open question prompt.
    pub(crate) fn ensure_user_question_inputs(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let wanted_id = self
            .state
            .pending_user_question
            .as_ref()
            .map(|card| card.prompt.id.clone());
        if self.user_question_inputs_for == wanted_id {
            return;
        }
        self.user_question_inputs.clear();
        self.user_question_inputs_for = wanted_id;
        if let Some(card) = &self.state.pending_user_question {
            for (at, item) in card.prompt.questions.iter().enumerate() {
                let placeholder = if item.options.is_empty() {
                    "Type your answer..."
                } else {
                    "Custom answer (optional)..."
                };
                let input = cx.new(|cx| InputState::new(window, cx).placeholder(placeholder));
                cx.subscribe(&input, move |this, entity, event: &InputEvent, cx| {
                    if matches!(event, InputEvent::Change) {
                        let text = entity.read(cx).value().to_string();
                        this.dispatch(Message::SetUserQuestionCustom { question: at, text }, cx);
                    }
                })
                .detach();
                self.user_question_inputs.push(input);
            }
        }
    }

    /// Validates (or skips) the open question card and delivers answers to the store bridge.
    pub(crate) fn submit_user_question(&mut self, skip: bool, cx: &mut Context<Self>) {
        let Some(mut card) = self.state.pending_user_question.clone() else {
            return;
        };
        if !skip {
            for (i, input) in self.user_question_inputs.iter().enumerate() {
                if i < card.custom.len() {
                    card.custom[i] = input.read(cx).value().to_string();
                }
            }
        }
        let outcome = if skip {
            Ok(crate::user_questions::skipped_answers(&card))
        } else {
            crate::user_questions::build_submission(&card)
        };
        match outcome {
            Ok(answers) => {
                self.dispatch(Message::UserQuestionCleared, cx);
                let store = self.store.clone();
                cx.spawn(async move |_this, _cx| {
                    store.resolve_user_question(answers).await;
                })
                .detach();
            }
            Err(message) => self.dispatch(Message::UserQuestionValidationFailed(message), cx),
        }
        cx.notify();
    }
}
