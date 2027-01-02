//! Composer slice of `RootView` (pure code motion from `views/root.rs`).

use super::*;

pub(crate) fn composer_bar(
    this: &RootView,
    theme: &crate::theme::Theme,
    window: &gpui::Window,
    cx: &mut Context<RootView>,
) -> impl IntoElement {
    let t = theme.colors;
    let current_chat = this.state.current_chat().cloned();
    let composer_locked = this.state.terminal_overflow_reason.is_some();
    let composer_focused = gpui::Focusable::focus_handle(&this.composer, cx).is_focused(window);
    let cplate = crate::views::glass::composer_plate_style(theme, composer_focused);
    v_flex()
        .id("composer-card")
        .debug_selector(|| "composer-card".to_string())
        .relative()
        .on_drop(
            cx.listener(|this, event: &gpui::ExternalPaths, _window, cx| {
                for path in event.paths() {
                    this.dispatch(
                        Message::AddDraftAttachment(path.to_string_lossy().into_owned()),
                        cx,
                    );
                }
            }),
        )
        .w_full()
        .rounded(px(theme.radius_composer))
        .bg(t.surface_raised)
        .border_1()
        .border_color(t.border)
        .p_3()
        .gap(px(theme.space_2))
        .children(this.render_terminal_lock_banner(theme, cx))
        .capture_action(cx.listener(|this, _: &MoveUp, window, cx| {
            if this.palette_open {
                this.move_palette_selection(crate::commands::PaletteKey::Up, cx);
                cx.stop_propagation();
            } else if this.history_recall_prev(window, cx) {
                cx.stop_propagation();
            }
        }))
        .capture_action(cx.listener(|this, _: &MoveDown, window, cx| {
            if this.palette_open {
                this.move_palette_selection(crate::commands::PaletteKey::Down, cx);
                cx.stop_propagation();
            } else if this.history_recall_next(window, cx) {
                cx.stop_propagation();
            }
        }))
        .capture_action(cx.listener(|this, _: &Escape, window, cx| {
            if this.palette_open {
                cx.stop_propagation();
                this.handle_palette_escape(window, cx);
            } else if this.state.tasks_popover_open {
                cx.stop_propagation();
                this.dispatch(crate::app::Message::CloseTasksPopover, cx);
            }
        }))
        .capture_action(cx.listener(|this, _: &IndentInline, window, cx| {
            if this.palette_open {
                cx.stop_propagation();
                this.handle_palette_tab(window, cx);
            }
        }))
        .capture_action(cx.listener(|this, action: &Enter, window, cx| {
            if action.secondary {
                cx.stop_propagation();
                this.send_draft(window, cx);
            } else if this.palette_open {
                cx.stop_propagation();
                this.handle_palette_enter(window, cx);
            }
        }))
        .capture_action(cx.listener(
            |this, _: &crate::composer_keymap::ImmediateSend, window, cx| {
                cx.stop_propagation();
                this.immediate_send_draft(window, cx);
            },
        ))
        .capture_action(
            cx.listener(|this, _: &gpui_component::input::Paste, window, cx| {
                let Some(clip) = cx.read_from_clipboard().and_then(|item| item.text()) else {
                    return;
                };
                if crate::paste_block::model::PasteBlockModel::is_large_paste(&clip) {
                    let current = this.composer.read(cx).value().to_string();
                    let pos = this.composer.read(cx).cursor().min(current.len());
                    let (updated, _) = this
                        .paste_model
                        .insert_token_for_span(&current, pos, pos, &clip);
                    cx.stop_propagation();
                    this.set_composer_text_guarded(&updated, window, cx);
                    cx.notify();
                }
            }),
        )
        .child(folder_bar(this, current_chat.as_ref(), theme, cx))
        .children((!this.state.draft_attachments.is_empty()).then(|| {
            h_flex()
                .id("draft-attachments")
                .w_full()
                .gap(px(theme.space_2))
                .overflow_x_scroll()
                .children(
                    this.state
                        .draft_attachments
                        .iter()
                        .enumerate()
                        .map(|(idx, path)| {
                            staged_attachment_card(idx, path, theme, cx).into_any_element()
                        }),
                )
        }))
        .children(this.paste_chip_ui(theme, cx))
        .child(
            h_flex()
                .relative()
                .gap(px(theme.space_2))
                .items_center()
                .child(
                    div()
                        .id("attach-chip")
                        .role(gpui::Role::Button)
                        .cursor_pointer()
                        .rounded(px(theme.radius_interactive))
                        .w(px(28.0))
                        .h(px(28.0))
                        .flex()
                        .items_center()
                        .justify_center()
                        .text_xl()
                        .text_color(t.text_secondary)
                        .child("\u{ff0b}")
                        .on_click(cx.listener(|this, _event, _window, cx| {
                            this.dispatch(Message::ToggleComposerMenu(ComposerMenu::Attach), cx);
                        })),
                )
                .child(composer_chip(
                    this,
                    theme,
                    cx,
                    "effort-chip",
                    ComposerMenu::Effort,
                    "\u{25cd}",
                    this.state.effort.label(),
                ))
                .child(composer_chip(
                    this,
                    theme,
                    cx,
                    "mode-chip",
                    ComposerMenu::Mode,
                    "\u{3df}",
                    this.state.mode.label(),
                ))
                .child(crate::composer_keymap::send_hotkey_hint_element(theme)),
        )
        .children(if this.palette_open {
            let rows = this.palette_rows(cx);
            Some(crate::views::command_palette_view::render_command_palette(
                &this.palette_search,
                &rows,
                this.palette_index,
                &this.palette_options_scroll,
                theme,
                cx,
            ))
        } else {
            None
        })
        .child(
            h_flex()
                .w_full()
                .items_center()
                .gap(px(theme.space_2))
                .child(
                    div()
                        .id("composer-input-box")
                        .debug_selector(|| "composer-input".to_string())
                        .flex_1()
                        .min_w_0()
                        .child(
                            div()
                                .id("composer-glass-backing")
                                .debug_selector(|| "composer-glass-backing".to_string())
                                .rounded(px(cplate.radius))
                                .bg(cplate.bg)
                                .p(px(4.0))
                                .h(px(64.0))
                                .shadow_md()
                                .child(
                                    Textarea::new(&this.composer)
                                        .disabled(composer_locked)
                                        .appearance(false)
                                        .text_color(t.text_primary)
                                        .text_size(px(
                                            crate::views::chat_typography::composer_input_px(),
                                        ))
                                        .h(px(54.0))
                                        .w_full(),
                                ),
                        ),
                )
                .child(if this.state.streaming.is_some() {
                    round_action_button(
                        theme,
                        "stop-conversation",
                        t.surface_raised,
                        t.text_secondary,
                        "\u{25a0}",
                    )
                    .on_click(cx.listener(|this, _event, _window, cx| {
                        // Truly interrupts the engine request; the worker
                        // persists whatever text already arrived.
                        this.store.cancel_reply();
                        this.turn_cancel_kind = TurnCancelKind::UserStop;
                        this.dispatch(Message::ReplyFinished, cx);
                    }))
                    .into_any_element()
                } else {
                    round_action_button(
                        theme,
                        "send-conversation",
                        t.accent,
                        t.text_on_accent,
                        "\u{27a4}",
                    )
                    .tooltip(move |_, cx| {
                        cx.new(|_| {
                            gpui_component::tooltip::Tooltip::new(
                                crate::composer_keymap::SEND_HOTKEY_HINT_TEXT,
                            )
                        })
                        .into()
                    })
                    .on_click(cx.listener(|this, event, window, cx| this.send(event, window, cx)))
                    .into_any_element()
                }),
        )
        .children(
            this.state
                .composer_menu
                .map(|menu| composer_menu(this, menu, theme, cx)),
        )
}

/// The round send/stop button of the input row.
pub(crate) fn round_action_button(
    _theme: &crate::theme::Theme,
    id: &'static str,
    bg: gpui::Hsla,
    fg: gpui::Hsla,
    glyph: &'static str,
) -> gpui::Stateful<gpui::Div> {
    div()
        .id(id)
        .debug_selector(move || id.to_string())
        .role(gpui::Role::Button)
        .cursor_pointer()
        .flex_none()
        .w(px(32.0))
        .h(px(32.0))
        .rounded(px(16.0))
        .bg(bg)
        .flex()
        .items_center()
        .justify_center()
        .text_color(fg)
        .child(glyph)
}

/// One staged-attachment card above the tools row: image thumbnail or file
/// glyph, truncated name, trailing ✕ to remove.
pub(crate) fn staged_attachment_card(
    idx: usize,
    path: &str,
    theme: &crate::theme::Theme,
    cx: &mut Context<RootView>,
) -> impl IntoElement {
    let t = theme.colors;
    let info =
        crate::views::image_preview::attachment_type_icon_for_path(std::path::Path::new(path));
    let file_name = std::path::Path::new(path)
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| path.to_string());
    let shown: String = file_name.chars().take(22).collect();
    let shown = if file_name.chars().count() > 22 {
        format!("{shown}…")
    } else {
        shown
    };
    let staged = path.to_string();
    let open_path = std::path::PathBuf::from(path);
    let open_badge = info.badge.clone();
    let open_is_image = info.is_image;
    let open_badge_label = open_badge.clone();
    let open_name_label = file_name.clone();
    let thumb_or_icon = if info.is_image {
        gpui::img(path.to_string())
            .w(px(28.0))
            .h(px(28.0))
            .rounded(px(theme.radius_interactive))
            .into_any_element()
    } else {
        crate::tool_icons::chip_icon_element(info.icon_stem, t.text_secondary).into_any_element()
    };
    h_flex()
        .flex_none()
        .items_center()
        .gap(px(theme.space_2))
        .rounded(px(theme.radius_interactive))
        .px_2()
        .py_1()
        .bg(t.surface_hover)
        .child(
            h_flex()
                .id(gpui::SharedString::from(format!(
                    "draft-attachment-chip-{idx}"
                )))
                .debug_selector(move || format!("draft-attachment-chip-{idx}"))
                .role(gpui::Role::Button)
                .aria_label(format!(
                    "Open attachment {open_badge_label}: {open_name_label}"
                ))
                .cursor_pointer()
                .min_h(px(28.0))
                .items_center()
                .gap(px(theme.space_1))
                .child(thumb_or_icon)
                .child(
                    div()
                        .text_xs()
                        .text_color(t.text_secondary)
                        .child(open_badge.clone()),
                )
                .child(div().text_xs().text_color(t.text_secondary).child(shown))
                .on_click(cx.listener(move |this, _event, _window, cx| {
                    cx.stop_propagation();
                    this.open_attachment_typed(
                        crate::views::image_preview::AttachmentOpenIntent {
                            path: open_path.clone(),
                            is_image: open_is_image,
                            badge: open_badge.clone(),
                        },
                        cx,
                    );
                })),
        )
        .child(
            div()
                .id(gpui::SharedString::from(format!("clear-{staged}")))
                .role(gpui::Role::Button)
                .cursor_pointer()
                .text_xs()
                .text_color(t.text_secondary)
                .child("\u{2715}")
                .on_click(cx.listener(move |this, _event, _window, cx| {
                    this.dispatch(Message::RemoveDraftAttachment(staged.clone()), cx);
                })),
        )
}
impl RootView {
    /// Opens the native file picker (multiple allowed) and stages every
    /// picked file/photo as a composer attachment.
    pub(crate) fn pick_attachments(&mut self, _window: &mut Window, cx: &mut Context<Self>) {
        let receiver = cx.prompt_for_paths(gpui::PathPromptOptions {
            files: true,
            directories: false,
            multiple: true,
            prompt: Some("Add files or photos".into()),
        });
        cx.spawn(async move |this, cx| {
            let picked = match receiver.await {
                Ok(Ok(Some(paths))) => paths,
                _ => Vec::new(),
            };
            for path in picked {
                let path = path.to_string_lossy().into_owned();
                let _ = this.update(&mut *cx, |this, cx| {
                    this.dispatch(Message::AddDraftAttachment(path), cx)
                });
            }
        })
        .detach();
    }

    /// Opens the native directory picker and stages the picked folder as a
    /// composer attachment.
    pub(crate) fn pick_attachment_folder(&mut self, _window: &mut Window, cx: &mut Context<Self>) {
        let receiver = cx.prompt_for_paths(gpui::PathPromptOptions {
            files: false,
            directories: true,
            multiple: false,
            prompt: Some("Add folder".into()),
        });
        cx.spawn(async move |this, cx| {
            let picked = match receiver.await {
                Ok(Ok(Some(paths))) => paths,
                _ => Vec::new(),
            };
            for path in picked {
                let path = path.to_string_lossy().into_owned();
                let _ = this.update(&mut *cx, |this, cx| {
                    this.dispatch(Message::AddDraftAttachment(path), cx)
                });
            }
        })
        .detach();
    }

    /// Re-scans the skill folders and reloads the registry.
    pub(crate) fn refresh_skills(&mut self, cx: &mut Context<Self>) {
        let store = self.store.clone();
        cx.spawn(async move |this, cx| {
            let message = match store.refresh_skills().await {
                Ok(skills) => Message::SkillsLoaded(skills),
                Err(error) => Message::Error(error),
            };
            let _ = this.update(&mut *cx, |this, cx| this.dispatch(message, cx));
        })
        .detach();
    }

    /// Imports a .zip / .skill / SKILL.md file into the skills folder.
    pub(crate) fn import_skill(&mut self, cx: &mut Context<Self>) {
        let receiver = cx.prompt_for_paths(gpui::PathPromptOptions {
            files: true,
            directories: false,
            multiple: false,
            prompt: Some("Choose a .zip, .skill or SKILL.md file".into()),
        });
        let store = self.store.clone();
        cx.spawn(async move |this, cx| {
            let picked = match receiver.await {
                Ok(Ok(Some(mut paths))) => paths.pop(),
                _ => None,
            };
            let Some(path) = picked else { return };
            let message = match store
                .import_skill(path.to_string_lossy().into_owned())
                .await
            {
                Ok(skills) => Message::SkillsLoaded(skills),
                Err(error) => Message::Error(error),
            };
            let _ = this.update(&mut *cx, |this, cx| this.dispatch(message, cx));
        })
        .detach();
    }

    /// Registers a custom skill folder (SKILL.md inside).
    pub(crate) fn register_custom_skill(&mut self, cx: &mut Context<Self>) {
        let receiver = cx.prompt_for_paths(gpui::PathPromptOptions {
            files: false,
            directories: true,
            multiple: false,
            prompt: Some("Choose the folder that contains SKILL.md".into()),
        });
        let store = self.store.clone();
        cx.spawn(async move |this, cx| {
            let picked = match receiver.await {
                Ok(Ok(Some(mut paths))) => paths.pop(),
                _ => None,
            };
            let Some(path) = picked else { return };
            let message = match store
                .register_custom_skill(path.to_string_lossy().into_owned())
                .await
            {
                Ok(skills) => Message::SkillsLoaded(skills),
                Err(error) => Message::Error(error),
            };
            let _ = this.update(&mut *cx, |this, cx| this.dispatch(message, cx));
        })
        .detach();
    }
}
