//! Stream slice of `RootView` (pure code motion from `views/root.rs`).

use super::*;

impl RootView {
    pub(crate) fn resolve_approval(
        &mut self,
        id: String,
        allowed: bool,
        remember_for_chat: bool,
        cx: &mut Context<Self>,
    ) {
        let store = self.store.clone();
        cx.spawn(async move |_this, _cx| {
            store
                .resolve_tool_approval(allowed, remember_for_chat)
                .await;
        })
        .detach();
        self.dispatch(Message::ApprovalResolved { id }, cx);
    }

    /// Renders one non-tool message: user bubble (right), assistant text or
    /// a quiet system note, plus the action row and the usage stats.
    pub(crate) fn message_row(
        &self,
        message: &tessari_chat_core::chats::ChatMessage,
        index: usize,
        chat: &tessari_chat_core::chats::Chat,
        theme: &crate::theme::Theme,
        cx: &mut Context<Self>,
    ) -> gpui::AnyElement {
        let t = theme.colors;
        let is_user = message.role() == tessari_chat_core::chats::Role::User;
        let is_assistant = message.role() == tessari_chat_core::chats::Role::Assistant;
        let message_id = message.id();
        let collapsed = self.state.collapsed_messages.contains(&message_id);
        let preview: String = message
            .content()
            .chars()
            .take(90)
            .collect::<String>()
            .trim_end()
            .to_string();
        // User messages sit on the right as framed
        // bubbles; agent messages are plain text on the
        // left (they run close together with tool cards).
        let mut bubble = div()
            .id(gpui::SharedString::from(format!("msg-{}", message.id())))
            .debug_selector(move || format!("msg-bubble-{message_id}"))
            .role(gpui::Role::Button)
            .cursor_pointer()
            .px_4()
            .py_3()
            .w_full()
            .text_size(px(self.state.app_settings.chat_font_size.px()));
        if is_user {
            bubble = bubble
                .rounded(px(theme.radius_card))
                .bg(t.accent)
                .text_color(t.text_on_accent);
        } else {
            bubble = bubble.text_color(t.text_primary);
        }
        let bubble = bubble
            .child(if collapsed {
                gpui::StyledText::new(format!("{preview}…")).into_any_element()
            } else if is_assistant {
                crate::markdown_table::render_markdown_text(
                    message.content(),
                    px(self.state.app_settings.chat_font_size.px()),
                    theme,
                    &message_id.to_string(),
                )
            } else {
                crate::selectable_text::selectable_plain_text(
                    message.content().to_string(),
                    t.text_on_accent,
                )
                .id(gpui::SharedString::from(format!("msg-text-{message_id}")))
                .into_any_element()
            })
            .children(
                (!collapsed)
                    .then(|| {
                        message
                            .attachments()
                            .iter()
                            .enumerate()
                            .map(|(idx, path)| {
                                self.attachment_preview(
                                    &format!("msg-image-thumb-{message_id}-{idx}"),
                                    path,
                                    theme,
                                    cx,
                                )
                            })
                            .collect::<Vec<_>>()
                    })
                    .into_iter()
                    .flatten(),
            )
            .on_click(
                cx.listener(move |this, event: &gpui::ClickEvent, _window, cx| {
                    let should_toggle = match event {
                        gpui::ClickEvent::Mouse(mce) => {
                            crate::selectable_text::bubble_click_toggles_collapse(
                                mce.down.position,
                                mce.up.position,
                            )
                        }
                        _ => true,
                    };
                    if should_toggle {
                        this.dispatch(Message::ToggleMessageCollapsed(message_id), cx);
                    }
                }),
            );
        let mut column = v_flex().gap(px(2.0)).child(bubble);
        if !collapsed {
            let copy_id = gpui::SharedString::from(format!("copy-{message_id}"));
            let retry_id = gpui::SharedString::from(format!("retry-{message_id}"));
            let mut actions = h_flex()
                .w_full()
                .gap(px(theme.space_3))
                .items_center()
                .text_sm()
                .text_color(t.text_secondary)
                .children(
                    crate::copy_actions::copy_action_visible(message.role(), message.content())
                        .then(|| {
                            div()
                                .id(copy_id)
                                .debug_selector(move || format!("msg-copy-btn-{message_id}"))
                                .role(gpui::Role::Button)
                                .aria_label("Copy message")
                                .cursor_pointer()
                                .child("\u{29c9}")
                                .on_click(cx.listener(move |this, _event, _window, cx| {
                                    cx.stop_propagation();
                                    this.copy_message(message_id, cx);
                                }))
                        }),
                )
                .child(
                    div()
                        .id(retry_id)
                        .role(gpui::Role::Button)
                        .aria_label(if is_assistant {
                            "Retry reply"
                        } else {
                            "Send message again"
                        })
                        .cursor_pointer()
                        .child("\u{27f3}")
                        .on_click(cx.listener(move |this, _event, window, cx| {
                            this.resend_message(message_id, window, cx);
                        })),
                );
            if !is_assistant {
                // The user bubble hugs the right edge —
                // its actions must sit under it, not on
                // the far left of the window.
                actions = actions.child(
                    div()
                        .id(gpui::SharedString::from(format!(
                            "fork-btn-id-{message_id}"
                        )))
                        .debug_selector(move || format!("fork-msg-btn-{message_id}"))
                        .role(gpui::Role::Button)
                        .aria_label("Fork chat from this message")
                        .cursor_pointer()
                        .text_sm()
                        .child("Fork")
                        .on_click(cx.listener(move |this, _event, _window, cx| {
                            cx.stop_propagation();
                            this.fork_chat_at_message(message_id, true, cx);
                        })),
                );
                actions = actions.justify_end();
            }
            column = column.child(actions);
            if is_assistant {
                if let (Some(prompt), Some(completion)) =
                    (message.prompt_tokens(), message.completion_tokens())
                {
                    // Elapsed: from the nearest preceding user
                    // message to this one (generation time).
                    let elapsed_millis = chat.messages()[..index]
                        .iter()
                        .rev()
                        .find(|earlier| earlier.role() == tessari_chat_core::chats::Role::User)
                        .and_then(|earlier| {
                            message
                                .created_at()
                                .duration_since(earlier.created_at())
                                .ok()
                        })
                        .map(|duration| i64::try_from(duration.as_millis()).unwrap_or(i64::MAX));
                    let total = prompt.saturating_add(completion);
                    let stats = match elapsed_millis {
                        Some(elapsed) if elapsed > 0 => format!(
                            "{} · {:.1} tok/s · {}",
                            format_count(total),
                            completion as f64 / (elapsed as f64 / 1000.0),
                            format_elapsed(elapsed)
                        ),
                        _ => format!("{} tok", format_count(total)),
                    };
                    column =
                        column.child(div().text_xs().text_color(t.text_secondary).child(stats));
                }
            }
        }
        column.into_any_element()
    }

    /// W-X5 notice: the last prompt crossed the configured context threshold.
    /// ExpandWindow additionally offers the one-click reload with a doubled
    /// window; CompactHistory reports that the history was compacted.
    pub(crate) fn live_turn_status_bar(
        &self,
        theme: &crate::theme::Theme,
    ) -> Option<gpui::AnyElement> {
        if self.state.streaming.is_none() && self.state.context_window.filter(|w| *w > 0).is_none()
        {
            return None;
        }
        let t = theme.colors;
        let mut col = v_flex()
            .id("live-turn-status-bar")
            .debug_selector(|| "live-turn-status-bar".to_string())
            .w_full()
            .gap(px(theme.space_1))
            .px_3()
            .py_2()
            .rounded(px(theme.radius_interactive))
            .border_1()
            .border_color(t.border)
            .bg(t.surface_raised);

        if let Some(reply) = self.state.streaming.as_ref() {
            let now = now_millis();
            let elapsed = now.saturating_sub(reply.started_millis);
            let has_pending_call = !reply.live_drafts.is_empty()
                || reply.live_segments.iter().any(|s| match s {
                    crate::tool_blocks::live::LiveSegment::Tools { calls, .. } => calls
                        .iter()
                        .any(|c| c.status == crate::tool_blocks::CallStatus::Pending),
                    _ => false,
                });
            let phase = if has_pending_call {
                "Working tools\u{2026}"
            } else {
                "Thinking\u{2026}"
            };
            let tok_label = if reply.tokens > reply.reported_completion_tokens {
                format!("~{} tokens", format_count(reply.tokens))
            } else {
                format!("{} tokens", format_count(reply.tokens))
            };
            col = col.child(
                div()
                    .id("live-turn-phase-status")
                    .role(gpui::Role::Status)
                    .text_xs()
                    .text_color(t.text_primary)
                    .child(format!(
                        "{phase}  \u{b7}  {:.1} tok/s  \u{b7}  {}  \u{b7}  {tok_label}",
                        reply.display_tokens_per_second(now),
                        format_elapsed(elapsed),
                    )),
            );
        }

        if let Some((label, bar_pct)) = self.state.context_meter_view() {
            let pct_u16 = u16::try_from(bar_pct).unwrap_or(100);
            let fill_w = f32::from(pct_u16) * 0.96;
            col = col.child(
                h_flex()
                    .id("live-context-meter")
                    .debug_selector(|| "live-context-meter".to_string())
                    .role(gpui::Role::Meter)
                    .aria_label(label.clone())
                    .w_full()
                    .items_center()
                    .justify_between()
                    .gap(px(theme.space_3))
                    .child(div().text_xs().text_color(t.text_secondary).child(label))
                    .child(
                        div()
                            .w(px(96.0))
                            .h(px(4.0))
                            .rounded(px(2.0))
                            .bg(t.border)
                            .child(
                                div()
                                    .h_full()
                                    .w(px(fill_w))
                                    .debug_selector(|| "live-context-bar-fill".to_string())
                                    .rounded(px(2.0))
                                    .bg(t.accent),
                            ),
                    ),
            );
        }
        Some(col.into_any_element())
    }

    pub(crate) fn context_notice_bar(
        &self,
        theme: &crate::theme::Theme,
        cx: &mut Context<Self>,
    ) -> Option<gpui::AnyElement> {
        let t = theme.colors;
        let notice = self.state.context_notice?;
        Some(
            h_flex()
                .w_full()
                .children(Some(notice).map(|(used_pct, action)| {
                    let mut text = crate::views::compaction::context_notice_label_text(
                        used_pct,
                        action,
                        self.state.last_compaction_before_pct,
                    );
                    if action == crate::app_settings::ContextFillAction::ExpandWindow
                        && self.state.loaded_model_path.is_some()
                    {
                        text.push_str(" — reload with a doubled window?");
                    }
                    let row = h_flex()
                        .w_full()
                        .items_center()
                        .gap(px(theme.space_3))
                        .rounded(px(theme.radius_interactive))
                        .border_1()
                        .border_color(t.accent)
                        .px_3()
                        .py_2()
                        .bg(t.surface_raised)
                        .child(
                            div()
                                .flex_1()
                                .text_xs()
                                .text_color(t.text_primary)
                                .debug_selector(|| "context-notice-text".to_string())
                                .child(text),
                        );
                    let row = if action == crate::app_settings::ContextFillAction::ExpandWindow
                        && self.state.loaded_model_path.is_some()
                    {
                        row.child(
                            Button::new("context-expand")
                                .debug_selector(|| "context-expand".to_string())
                                .primary()
                                .child("Expand window")
                                .on_click(cx.listener(|this, _event, _window, cx| {
                                    this.expand_context_window(cx);
                                })),
                        )
                    } else {
                        row
                    };
                    row.into_any_element()
                }))
                .into_any_element(),
        )
    }

    /// W-X5 ExpandWindow: reloads the loaded model with the saved launch
    /// settings, doubling the context window.
    pub(crate) fn expand_context_window(&mut self, cx: &mut Context<Self>) {
        let Some(path) = self.state.loaded_model_path.clone() else {
            return;
        };
        self.dispatch(Message::ModelLoadStarted(path.clone()), cx);
        let store = self.store.clone();
        cx.spawn(async move |this, cx| {
            let message = match store.load_model_settings(path.clone()).await {
                Ok(Some(settings)) => {
                    let context_k = settings.context_k.saturating_mul(2).max(8);
                    let accelerators = Accelerators {
                        gpu_layers: settings.gpu_layers,
                        threads: settings.threads,
                        mlock: settings.mlock,
                        drafter: settings.draft_model_path.clone().map(|model| {
                            tessari_chat_core::engines::DrafterSpec {
                                model,
                                draft_tokens: settings.draft_max_tokens,
                            }
                        }),
                        draft_tokens: settings.draft_max_tokens,
                        kv_cache: settings.kv_cache,
                        flash_attn: settings.flash_attn,
                        ssd_spill: settings.ssd_spill,
                        moe_cache_mib: settings.moe_cache_mib,
                        experts_in_ram: settings.experts_in_ram,
                        dflash2: settings.dflash2,
                    };
                    let preset = settings.preset;
                    let mut saved = settings;
                    saved.context_k = context_k;
                    let _ = store.save_model_settings(path.clone(), saved).await;
                    match store
                        .load_model(path, preset, u64::from(context_k) * 1024, accelerators)
                        .await
                    {
                        Ok(label) => Message::ModelLoadFinished(label),
                        Err(error) => Message::Error(error),
                    }
                }
                _ => Message::Error("no saved launch settings for the loaded model".to_string()),
            };
            let _ = this.update(&mut *cx, |this, cx| this.dispatch(message, cx));
            let window = store.context_window().await;
            let _ = this.update(&mut *cx, |this, cx| {
                this.dispatch(Message::ContextWindow(window), cx)
            });
        })
        .detach();
    }

    /// Sends the draft and streams the assistant reply.
    pub(crate) fn send(
        &mut self,
        _: &gpui::ClickEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.send_draft(window, cx);
    }

    /// Jumps to the bottom of the chat and re-enables auto-follow.
    pub(crate) fn jump_to_bottom(&mut self, cx: &mut Context<Self>) {
        self.stick_to_bottom = true;
        self.messages_scroll.scroll_to_bottom();
        cx.notify();
    }
}
