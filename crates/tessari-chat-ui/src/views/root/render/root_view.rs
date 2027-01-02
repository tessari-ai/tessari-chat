//! Root window render body (`render_root`, moved verbatim from `views/root.rs`).

use super::*;
use crate::views::preview_panel::{preview_panel_element, preview_toggle_button};
use crate::views::send_queue_popover::render_send_queue_overlay;

impl RootView {
    pub(crate) fn render_root(
        &mut self,
        _window: &mut Window,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let theme = self.theme();
        let desired_bg = if theme.is_glass() {
            gpui::WindowBackgroundAppearance::Blurred
        } else {
            gpui::WindowBackgroundAppearance::Opaque
        };
        if self.applied_window_bg != Some(desired_bg) {
            _window.set_background_appearance(desired_bg);
            self.applied_window_bg = Some(desired_bg);
        }
        if let Some(text) = self.pending_composer_apply.take() {
            self.composer
                .update(cx, |input, cx| input.set_value(text.clone(), _window, cx));
            self.dispatch(crate::app::Message::DraftChanged(text), cx);
        }
        let t = theme.colors;
        let current = self.state.current_chat().cloned();
        let switch_placement = crate::views::switch_controls::model::chat_mode_switch_placement(
            current.as_ref().map(|c| c.messages().len()),
        );

        let sidebar = sidebar(self, &theme, cx);

        let engine_label = self
            .state
            .engine_label
            .clone()
            .unwrap_or_else(|| "No model loaded".to_string());
        let conversation_view = match current.clone() {
            Some(chat) => v_flex()
                .flex_1()
                .min_w_0()
                .min_h_0()
                .p_6()
                .gap(px(theme.space_4))
                .child(
                    h_flex()
                        .items_center()
                        .justify_between()
                        .child(
                            {
                                let mut title_el = div()
                                    .id("chat-conversation-title")
                                    .debug_selector(|| "chat-conversation-title".to_string())
                                    .text_base()
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(t.text_primary);
                                if theme.palette == crate::theme::ThemePalette::GlassLight {
                                    title_el = title_el
                                        .px(px(10.0))
                                        .py(px(4.0))
                                        .rounded(px(theme.radius_interactive))
                                        .bg(t.glass_inner_card)
                                        .border_1()
                                        .border_color(t.hairline_rim);
                                }
                                title_el.child(chat.title().to_string())
                            },
                        )
                        .children(
                            (switch_placement
                                == crate::views::switch_controls::model::SwitchPlacement::TopBar)
                                .then(|| {
                                    crate::views::switch_controls::render_chat_mode_segment(
                                        self, &theme, cx,
                                    )
                                }),
                        ),
                )
                .child(
                    div()
                        .relative()
                        .flex()
                        .flex_col()
                        .flex_1()
                        .min_w_0()
                        .min_h_0()
                        .w_full()
                        .child(
                            div()
                                .id("messages-scroll")
                                .debug_selector(|| "messages-scroll".to_string())
                                .flex_1()
                                .min_h_0()
                                .w_full()
                                .child({
                                    if !self.messages_scroll_handler_set {
                                        self.messages_scroll_handler_set = true;
                                        let weak = cx.entity().downgrade();
                                        // ListState invokes this handler while holding inner borrow_mut:
                                        // never call ListState methods inside the callback itself;
                                        // defer pixel metric reads until the end of the effect cycle.
                                        self.messages_list.set_scroll_handler(move |event: &gpui::ListScrollEvent, _window, app: &mut gpui::App| {
                                            // With ListAlignment::Bottom, ListState sets scroll_anchor = None
                                            // only when scrolled to bottom, and Some(..) immediately on wheel-up.
                                            // Never call ListState methods inside this callback (borrow_mut held).
                                            let pinned = !event.is_scrolled;
                                            let _ = weak.update(app, move |this, cx| {
                                                if this.stick_to_bottom != pinned {
                                                    this.stick_to_bottom = pinned;
                                                    cx.notify();
                                                }
                                            });
                                        });
                                    }
                                    let messages = chat.messages();
                                    let visible_messages = self.revert_tracker.visible_messages(chat.id(), messages);
                                    let positions: std::collections::HashMap<tessari_chat_types::MessageId, usize> = messages
                                        .iter()
                                        .enumerate()
                                        .map(|(i, m)| (m.id(), i))
                                        .collect();
                                    let mut entries: Vec<crate::views::root::chat_scroll::ChatListEntry> =
                                        crate::tool_blocks::build_turn_blocks(visible_messages)
                                            .into_iter()
                                            .map(crate::views::root::chat_scroll::ChatListEntry::Turn)
                                            .collect();
                                    if self.state.pending_user.is_some() {
                                        entries.push(crate::views::root::chat_scroll::ChatListEntry::PendingUser);
                                    }
                                    if self.state.streaming.is_some() {
                                        entries.push(crate::views::root::chat_scroll::ChatListEntry::LiveTurn);
                                    }
                                    let n = entries.len();
                                    if self.messages_list_chat != Some(chat.id()) {
                                        self.messages_list_chat = Some(chat.id());
                                        self.messages_list.reset(n);
                                        self.messages_list.scroll_to_end();
                                    } else {
                                        let prev = self.messages_list.item_count();
                                        if n > prev {
                                            self.messages_list.splice(prev..prev, n - prev);
                                        } else if n < prev {
                                            self.messages_list.splice(n..prev, 0);
                                        }
                                    }
                                    let entries_rc = std::rc::Rc::new(entries);
                                    let positions_rc = std::rc::Rc::new(positions);
                                    let view_entity = cx.entity();
                                    let ls_for_list = self.messages_list.clone();
                                    gpui::list(ls_for_list, move |ix: usize, _window: &mut gpui::Window, app_cx: &mut gpui::App| -> gpui::AnyElement {
                                        let entries = entries_rc.clone();
                                        let positions = positions_rc.clone();
                                        view_entity.update(app_cx, |this: &mut RootView, inner_cx: &mut Context<RootView>| -> gpui::AnyElement {
                                            let this_ref: &RootView = &*this;
                                            let theme = this_ref.theme();
                                            let t = theme.colors;
                                            let Some(chat_ref) = this_ref.state.current_chat() else {
                                                return div().into_any_element();
                                            };
                                            let Some(entry) = entries.get(ix).cloned() else {
                                                return div().into_any_element();
                                            };
                                            let body: gpui::AnyElement = match entry {
                                                crate::views::root::chat_scroll::ChatListEntry::Turn(block) => {
                                                    crate::views::tool_blocks_view::render_turn_block(
                                                        this_ref, &block, &positions, chat_ref, &theme, inner_cx,
                                                    )
                                                }
                                                crate::views::root::chat_scroll::ChatListEntry::PendingUser => {
                                                    if let Some(content) = this_ref.state.pending_user.as_ref() {
                                                        div()
                                                            .rounded(px(theme.radius_card))
                                                            .px_4()
                                                            .py_3()
                                                            .w_full()
                                                            .bg(t.accent)
                                                            .text_color(t.text_on_accent)
                                                            .text_size(px(this_ref.state.app_settings.chat_font_size.px()))
                                                            .child(content.clone())
                                                            .children(
                                                                (!this_ref.state.pending_attachments.is_empty()).then(|| {
                                                                    h_flex()
                                                                        .debug_selector(|| "pending-attachments-row".to_string())
                                                                        .w_full()
                                                                        .flex_wrap()
                                                                        .items_start()
                                                                        .gap(px(theme.space_2))
                                                                        .mt(px(theme.space_2))
                                                                        .children(
                                                                            this_ref.state.pending_attachments.iter().enumerate().map(
                                                                                |(idx, path)| {
                                                                                    this_ref.attachment_preview(
                                                                                        &format!("pending-user-image-thumb-{idx}"),
                                                                                        path,
                                                                                        &theme,
                                                                                        inner_cx,
                                                                                    )
                                                                                },
                                                                            ),
                                                                        )
                                                                        .into_any_element()
                                                                }),
                                                            )
                                                            .into_any_element()
                                                    } else {
                                                        div().into_any_element()
                                                    }
                                                }
                                                crate::views::root::chat_scroll::ChatListEntry::LiveTurn => {
                                                    if let Some(reply) = this_ref.state.streaming.as_ref() {
                                                        let live_positions: std::collections::HashMap<tessari_chat_types::MessageId, usize> = chat_ref
                                                            .messages()
                                                            .iter()
                                                            .enumerate()
                                                            .map(|(i, m)| (m.id(), i))
                                                            .collect();
                                                        v_flex()
                                                            .w_full()
                                                            .gap(px(theme.space_2))
                                                            .children(
                                                                crate::tool_blocks::live::build_live_turn_blocks(reply)
                                                                    .into_iter()
                                                                    .map(|block| {
                                                                        crate::views::tool_blocks_view::render_turn_block(
                                                                            this_ref, &block, &live_positions, chat_ref, &theme, inner_cx,
                                                                        )
                                                                    })
                                                                    .collect::<Vec<_>>(),
                                                            )
                                                            .into_any_element()
                                                    } else {
                                                        div().into_any_element()
                                                    }
                                                }
                                            };
                                            div().w_full().pb(px(theme.space_3)).child(body).into_any_element()
                                        })
                                    })
                                    .size_full()
                                }))
                        .children(
                            (switch_placement
                                == crate::views::switch_controls::model::SwitchPlacement::Center)
                                .then(|| {
                                    div()
                                        .absolute()
                                        .inset_0()
                                        .flex()
                                        .items_center()
                                        .justify_center()
                                        .child(
                                            crate::views::switch_controls::render_chat_mode_segment(
                                                self, &theme, cx,
                                            ),
                                        )
                                }),
                        )
                        .children(render_send_queue_overlay(self, &theme, _window, cx))
                )
                .children(self.state.pending_approvals.iter().map(|request| {
                    let args_preview: String = request.arguments.chars().take(120).collect();
                    v_flex()
                        .id(gpui::SharedString::from(format!("ap-{}", request.id)))
                        .rounded(px(theme.radius_card))
                        .border_1()
                        .border_color(t.warning)
                        .px_3()
                        .py_2()
                        .gap(px(theme.space_2))
                        .max_w(px(640.0))
                        .child(
                            h_flex()
                                .items_center()
                                .justify_between()
                                .child(
                                    h_flex()
                                        .gap(px(theme.space_2))
                                        .items_center()
                                        .child(div().text_color(t.warning).child("\u{26a0}"))
                                        .child(
                                            div()
                                                .text_sm()
                                                .font_weight(FontWeight::SEMIBOLD)
                                                .text_color(t.text_primary)
                                                .child(format!("Allow {}?", request.name)),
                                        ),
                                )
                                .child(
                                    div()
                                        .text_xs()
                                        .text_color(t.text_secondary)
                                        .child(args_preview),
                                ),
                        )
                        .child(
                            h_flex()
                                .gap(px(theme.space_2))
                                .child(
                                    div()
                                        .id(gpui::SharedString::from(format!(
                                            "ap-yes-{}",
                                            request.id
                                        )))
                                        .role(gpui::Role::Button)
                                        .cursor_pointer()
                                        .rounded(px(theme.radius_interactive))
                                        .px_3()
                                        .py_1()
                                        .bg(t.accent)
                                        .text_color(t.text_on_accent)
                                        .text_xs()
                                        .child("Allow")
                                        .on_click(cx.listener({
                                            let id = request.id.clone();
                                            move |this, _event, _window, cx| {
                                                this.resolve_approval(id.clone(), true, false, cx);
                                            }
                                        })),
                                )
                                .child(
                                    div()
                                        .id(gpui::SharedString::from(format!(
                                            "ap-always-{}",
                                            request.id
                                        )))
                                        .role(gpui::Role::Button)
                                        .cursor_pointer()
                                        .rounded(px(theme.radius_interactive))
                                        .px_3()
                                        .py_1()
                                        .bg(t.surface_raised)
                                        .text_color(t.text_primary)
                                        .text_xs()
                                        .child("Always in chat")
                                        .on_click(cx.listener({
                                            let id = request.id.clone();
                                            move |this, _event, _window, cx| {
                                                this.resolve_approval(id.clone(), true, true, cx);
                                            }
                                        })),
                                )
                                .child(
                                    div()
                                        .id(gpui::SharedString::from(format!(
                                            "ap-no-{}",
                                            request.id
                                        )))
                                        .role(gpui::Role::Button)
                                        .cursor_pointer()
                                        .rounded(px(theme.radius_interactive))
                                        .px_3()
                                        .py_1()
                                        .bg(t.surface_raised)
                                        .text_color(t.text_secondary)
                                        .text_xs()
                                        .child("Deny")
                                        .on_click(cx.listener({
                                            let id = request.id.clone();
                                            move |this, _event, _window, cx| {
                                                this.resolve_approval(id.clone(), false, false, cx);
                                            }
                                        })),
                                ),
                        )
                        .into_any_element()
                }))
                .children(
                    (self.state.streaming.is_none())
                        .then(|| {
                            self.state.last_reply_stats.map(
                                |(tokens, tok_per_s, elapsed, reasoning)| {
                                    let reasoning_block = if reasoning > 0 {
                                        format!(" \u{b7} {} reasoning", format_count(reasoning))
                                    } else {
                                        String::new()
                                    };
                                    h_flex()
                                        .gap(px(theme.space_2))
                                        .items_center()
                                        .text_xs()
                                        .text_color(t.text_secondary)
                                        .child(format!(
                                            "{} \u{b7} {:.1} tok/s \u{b7} {}{} \u{b7} {} this chat",
                                            format_count(tokens),
                                            tok_per_s,
                                            format_elapsed(elapsed),
                                            reasoning_block,
                                            format_count(
                                                self.state
                                                    .session_tokens
                                                    .0
                                                    .saturating_add(self.state.session_tokens.1),
                                            ),
                                        ))
                                        .into_any_element()
                                },
                            )
                        })
                        .into_iter()
                        .flatten(),
                )
                .children(
                    crate::views::compaction::queue_row::render_queue_tasks_area(self, &theme, cx),
                )
                .children({
                    let show_jump = self.state.composer_menu != Some(crate::app::ComposerMenu::Strategy)
                        && !self.ssh_ui.picker_open;
                    let fallback = show_jump;
                    let jump_el = show_jump.then(|| scroll_to_bottom_button(&theme, cx));
                    match self.live_turn_status_bar(&theme, jump_el, cx) {
                        Some(bar) => vec![bar],
                        None if fallback => vec![h_flex()
                            .w_full()
                            .h(px(28.0))
                            .justify_end()
                            .items_center()
                            .child(scroll_to_bottom_button(&theme, cx))
                            .into_any_element()],
                        None => Vec::new(),
                    }
                })
                .children(crate::views::compaction::compaction_progress_bar_element(
                    self.compact_in_flight || self.state.auto_compact_in_flight,
                    cx.reduce_motion(),
                    &theme,
                ))
                .children(self.context_notice_bar(&theme, cx))
                .children(crate::views::user_question_card::render_user_question_card(
                    self, &theme, cx,
                ))
                .child(
                    v_flex()
                        .w_full()
                        .gap(px(theme.space_1))
                        .children(self.revert_banner(&theme, cx))
                        .child(composer_bar(self, &theme, &*_window, cx)),
                )
                .into_any_element(),
            None => v_flex()
                .flex_1()
                .min_w_0()
                .min_h_0()
                .p_6()
                .gap(px(theme.space_4))
                .child(
                    v_flex()
                        .relative()
                        .flex_1()
                        .items_center()
                        .justify_center()
                        .gap(px(theme.space_6))
                        .child(
                            div()
                                .text_2xl()
                                .font_weight(FontWeight::SEMIBOLD)
                                .text_color(t.text_primary)
                                .child("What do we start with?"),
                        )
                        .child(crate::views::switch_controls::render_chat_mode_segment(
                            self, &theme, cx,
                        ))
                        .children(render_send_queue_overlay(self, &theme, _window, cx)),
                )
                // The same composer as in a chat: effort/mode chips,
                // attachments and send — the first window is a ready chat
                // window, not a bare stub (user directive).
                .child(
                    v_flex()
                        .w_full()
                        .gap(px(theme.space_1))
                        .children(crate::views::send_queue_popover::render_send_queue_area(
                            self, &theme, cx,
                        ))
                        .child(composer_bar(self, &theme, &*_window, cx)),
                )
                .into_any_element(),
        };
        let conversation: gpui::AnyElement = match self.state.nav {
            crate::app::NavSection::Library => library_panel(self, &theme, cx).into_any_element(),
            crate::app::NavSection::ActiveModel => {
                active_model_panel(self, &theme, cx).into_any_element()
            }
            crate::app::NavSection::Monitor => monitor_panel(self, &theme, cx).into_any_element(),
            crate::app::NavSection::ModelSearch => {
                crate::views::search::search_panel(self, &theme, cx).into_any_element()
            }
            crate::app::NavSection::Engines => engines_panel(self, &theme, cx).into_any_element(),
            crate::app::NavSection::Skills => {
                crate::views::skills_view::skills_panel(self, &theme, cx).into_any_element()
            }
            crate::app::NavSection::Chats => conversation_view,
            crate::app::NavSection::Settings => {
                crate::views::settings::settings_panel(self, _window, &theme, cx).into_any_element()
            }
            crate::app::NavSection::Server => {
                crate::views::server_view::server_panel(self, &theme, _window, cx)
                    .into_any_element()
            }
            crate::app::NavSection::CloudProviders => {
                crate::views::cloud_providers_view::cloud_manage_panel(self, &theme, cx)
            }
            crate::app::NavSection::Media => {
                crate::views::media::page::media_studio_panel(self, &theme, _window, cx)
            }
        };

        let error_banner = self.state.last_error.as_ref().map(|error| {
            let st = crate::views::root::error_banner_style(&theme);
            let expanded = self.state.error_expanded;
            let preview: String = error
                .chars()
                .map(|ch| if ch.is_whitespace() { ' ' } else { ch })
                .collect::<String>()
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ")
                .chars()
                .take(220)
                .collect();
            let preview = if error.chars().count() > 220 || error.contains('\n') {
                format!("{preview}…")
            } else {
                preview
            };
            let full_for_copy = error.clone();
            let mut banner = v_flex()
                .id("app-error-banner")
                .debug_selector(|| "app-error-banner".to_string())
                .w_full()
                .max_w_full()
                .min_w(px(0.0))
                .rounded(px(theme.radius_interactive))
                .bg(st.bg)
                .border_1()
                .border_color(st.rim)
                .px_3()
                .py_2()
                .gap(px(6.0))
                .child(
                    h_flex()
                        .w_full()
                        .min_w(px(0.0))
                        .items_center()
                        .gap(px(8.0))
                        .child(
                            div()
                                .flex_none()
                                .text_size(px(12.0))
                                .font_weight(FontWeight::BOLD)
                                .text_color(t.error)
                                .child("Error"),
                        )
                        .child(
                            div()
                                .flex_1()
                                .min_w(px(0.0))
                                .overflow_hidden()
                                .whitespace_normal()
                                .text_size(px(13.0))
                                .text_color(st.text)
                                .child(if expanded { String::new() } else { preview }),
                        )
                        .child(
                            div()
                                .id("error-banner-copy")
                                .debug_selector(|| "error-banner-copy".to_string())
                                .role(gpui::Role::Button)
                                .aria_label("Copy error message")
                                .cursor_pointer()
                                .flex_none()
                                .h(px(26.0))
                                .px_2p5()
                                .rounded(px(theme.radius_interactive))
                                .border_1()
                                .border_color(t.border)
                                .bg(t.surface_hover)
                                .text_size(px(12.5))
                                .font_weight(FontWeight::MEDIUM)
                                .text_color(t.text_primary)
                                .flex()
                                .items_center()
                                .justify_center()
                                .child("Copy")
                                .on_click(cx.listener(move |this, _event, _window, cx| {
                                    let _ = this;
                                    cx.stop_propagation();
                                    cx.write_to_clipboard(gpui::ClipboardItem::new_string(
                                        full_for_copy.clone(),
                                    ));
                                })),
                        )
                        .child(
                            Button::new("toggle-error")
                                .ghost()
                                .label(if expanded { "▸ Hide" } else { "▾ Details" })
                                .on_click(cx.listener(|this, _event, _window, cx| {
                                    this.dispatch(Message::ToggleErrorExpanded, cx);
                                })),
                        )
                        .child(
                            Button::new("dismiss-error")
                                .ghost()
                                .label("Dismiss")
                                .on_click(cx.listener(|this, _event, _window, cx| {
                                    this.dispatch(Message::DismissError, cx);
                                })),
                        ),
                );
            if expanded {
                banner = banner.child(
                    div()
                        .id("error-full-text")
                        .w_full()
                        .min_w(px(0.0))
                        .max_h(px(240.0))
                        .track_scroll(&self.error_full_text_scroll)
                        .on_scroll(
                            |_: &gpui::ScrollEvent, _: &mut gpui::Window, cx: &mut gpui::App| {
                                cx.stop_propagation();
                            },
                        )
                        .overflow_y_scroll()
                        .p_2()
                        .rounded(px(theme.radius_interactive))
                        .text_size(px(13.0))
                        .text_color(st.text)
                        .whitespace_normal()
                        .child(error.clone()),
                );
            }
            div()
                .w_full()
                .px_4()
                .pt_1()
                .child(banner)
                .into_any_element()
        });

        let confirm_dialog = self.state.confirm_delete.clone().map(|subject| {
            let (what, detail) = match subject {
                crate::app::DeleteSubject::Chat(id) => {
                    let title = self
                        .state
                        .chats
                        .iter()
                        .find(|chat| chat.id() == id)
                        .map(|chat| chat.title().to_string())
                        .unwrap_or_else(|| "this chat".to_string());
                    (
                        format!("Delete “{title}”?"),
                        "All of its messages will be removed.".to_string(),
                    )
                }
                crate::app::DeleteSubject::Project(id) => {
                    let name = self
                        .state
                        .projects
                        .iter()
                        .find(|project| project.id() == id)
                        .map(|project| project.name().to_string())
                        .unwrap_or_else(|| "this project".to_string());
                    (
                        format!("Delete project “{name}”?"),
                        "Its chats will be moved out of the group.".to_string(),
                    )
                }
                crate::app::DeleteSubject::DownloadHistory(id) => {
                    let title = self
                        .state
                        .download_history
                        .iter()
                        .find(|entry| entry.id == id)
                        .map(|entry| entry.title.clone())
                        .unwrap_or_else(|| "this history entry".to_string());
                    crate::download_history::history_delete_copy(&title)
                }
                crate::app::DeleteSubject::Model(path) => {
                    let name = self
                        .state
                        .models
                        .iter()
                        .find(|model| model.path == path)
                        .map(|model| model.name.clone())
                        .unwrap_or_else(|| "this model".to_string());
                    (
                        format!("Delete model “{name}”?"),
                        "The model file will be removed from disk.".to_string(),
                    )
                }
            };
            div()
                .absolute()
                .inset_0()
                .flex()
                .items_center()
                .justify_center()
                .bg(t.surface_base.opacity(0.6))
                .child(
                    v_flex()
                        .id("confirm-delete-dialog")
                        .debug_selector(|| "confirm-delete-dialog".to_string())
                        .role(gpui::Role::Dialog)
                        .aria_label("Confirm deletion")
                        .w(px(360.0))
                        .rounded(px(theme.radius_card))
                        .border_1()
                        .border_color(t.border)
                        .bg(t.surface_raised)
                        .p_4()
                        .gap(px(theme.space_3))
                        .child(
                            div()
                                .text_sm()
                                .font_weight(FontWeight::SEMIBOLD)
                                .text_color(t.text_primary)
                                .child(what),
                        )
                        .child(div().text_sm().text_color(t.text_secondary).child(detail))
                        .child(
                            h_flex()
                                .justify_end()
                                .gap(px(theme.space_2))
                                .child(
                                    Button::new("cancel-delete")
                                        .debug_selector(|| "cancel-delete".to_string())
                                        .ghost()
                                        .label("Cancel")
                                        .on_click(cx.listener(|this, _event, _window, cx| {
                                            this.dispatch(Message::CancelDelete, cx);
                                        })),
                                )
                                .child(
                                    Button::new("confirm-delete")
                                        .debug_selector(|| "confirm-delete".to_string())
                                        .primary()
                                        .label("Delete")
                                        .on_click(cx.listener(|this, _event, _window, cx| {
                                            this.confirm_delete(cx);
                                        })),
                                ),
                        ),
                )
                .into_any_element()
        });

        let copy_toast = self.state.copy_toast_visible.then(|| {
            div()
                .absolute()
                .inset_0()
                .flex()
                .items_center()
                .justify_center()
                .child(
                    div()
                        .id("copy-toast")
                        .role(gpui::Role::Status)
                        .aria_label("Message copied")
                        .rounded(px(theme.radius_card))
                        .border_1()
                        .border_color(t.accent)
                        .bg(t.surface_raised)
                        .px_4()
                        .py_2p5()
                        .text_sm()
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(t.text_primary)
                        .child("Copied"),
                )
        });

        let downloads_window_el = self
            .state
            .show_downloads
            .then(|| downloads_window(self, &theme, _window, cx));
        let project_settings_el = self.project_settings_open.and_then(|project_id| {
            crate::views::project_folder::project_settings_modal(
                self, project_id, &theme, _window, cx,
            )
        });

        // First visit to Model Search preloads the popular list (empty query
        // sorts by downloads on the API side).
        if self.state.nav == crate::app::NavSection::ModelSearch
            && self.state.catalog_tab == crate::model_tabs::ModelTab::All
            && !self.state.catalog_searched
            && !self.state.catalog_searching
        {
            self.run_catalog_search(cx);
        }

        // Follow bottom on every render while pinned (tokens, thinking, tool
        // groups and diffs all change height dynamically); user scroll away
        // from bottom sets `stick_to_bottom = false` via on_scroll above.
        let message_count = current
            .as_ref()
            .map(|chat| chat.messages().len())
            .unwrap_or(0);
        if self.stick_to_bottom {
            self.messages_scroll.scroll_to_bottom();
        }
        if message_count != self.seen_message_count {
            self.seen_message_count = message_count;
        }

        // Transparent layer under the open composer menu: pressing anywhere
        // outside the menu dismisses it (the menu itself paints above) and
        // the press does not reach the controls underneath.
        let menu_dismiss = self.state.composer_menu.map(|menu| {
            div()
                .id("composer-menu-dismiss")
                .absolute()
                .inset_0()
                .on_mouse_down(
                    gpui::MouseButton::Left,
                    cx.listener(move |this, _event, _window, cx| {
                        if this.state.composer_menu == Some(menu) {
                            this.dispatch(Message::ToggleComposerMenu(menu), cx);
                        }
                        cx.stop_propagation();
                    }),
                )
        });

        let left_sidebar_toggle = crate::views::sidebar::shell::left_sidebar_toggle_button(
            &theme,
            self.state.sidebar_collapsed,
            cx,
        );

        div()
            .size_full()
            .relative()
            .bg(if theme.is_glass() {
                gpui::transparent_black()
            } else {
                t.surface_base
            })
            .font_family(self.applied_font_family())
            .text_size(px(self.ui_base_font_px()))
            .text_color(t.text_primary)
            .on_mouse_move(
                cx.listener(|this, event: &gpui::MouseMoveEvent, _window, cx| {
                    if this.sidebar_drag_active() {
                        this.preview_sidebar_drag(f32::from(event.position.x), cx);
                    }
                }),
            )
            .on_mouse_up(
                gpui::MouseButton::Left,
                cx.listener(|this, event: &gpui::MouseUpEvent, _window, cx| {
                    if this.sidebar_drag_active() {
                        this.end_sidebar_drag(Some(f32::from(event.position.x)), true, cx);
                    }
                }),
            )
            .on_mouse_exit(
                cx.listener(|this, _event: &gpui::MouseExitEvent, _window, cx| {
                    if this.sidebar_drag_active() {
                        this.cancel_sidebar_drag(cx);
                    }
                }),
            )
            .on_key_down(cx.listener(|this, event: &gpui::KeyDownEvent, window, cx| {
                if event.keystroke.key.as_str() == "escape" && this.sidebar_drag_active() {
                    this.cancel_sidebar_drag(cx);
                    cx.stop_propagation();
                    return;
                }
                if event.keystroke.key.as_str() == "escape"
                    && this.preview_open
                    && !this.preview_overlay_open()
                {
                    this.close_preview(window, cx);
                }
                if event.keystroke.key.as_str() == "f"
                    && event.keystroke.modifiers.platform
                    && event.keystroke.modifiers.shift
                {
                    this.open_chat_msg_search(cx);
                }
                if event.keystroke.key.as_str() == "k"
                    && event.keystroke.modifiers.platform
                    && !event.keystroke.modifiers.shift
                {
                    this.open_chat_msg_search(cx);
                }
            }))
            .child(
                h_flex()
                    .size_full()
                    .child(sidebar)
                    .child(
                        v_flex()
                            .flex_1()
                            .min_w_0()
                            .min_h_0()
                            .h_full()
                            .relative()
                            .debug_selector(|| "chat-center-column".to_string())
                            .children(menu_dismiss)
                            .child(
                                h_flex()
                                    .id("global-top-bar")
                                    .debug_selector(|| "global-top-bar".to_string())
                                    .w_full()
                                    .p_3()
                                    .items_center()
                                    .justify_end()
                                    .border_b_1()
                                    .border_color(t.border)
                                    .child(
                                        h_flex()
                                            .flex_none()
                                            .gap(px(theme.space_3))
                                            .items_center()
                                            .child(
                                                div()
                                                    .id("status-bar-model-link")
                                                    .debug_selector(|| {
                                                        "status-bar-model-link".to_string()
                                                    })
                                                    .role(gpui::Role::Button)
                                                    .aria_label("Open active model")
                                                    .cursor_pointer()
                                                    .text_size(px(
                                                        crate::views::stats::top_bar_model_font_px(
                                                        ),
                                                    ))
                                                    .text_color(t.text_primary)
                                                    .child(engine_label.clone())
                                                    .on_click(cx.listener(|this, _e, _w, cx| {
                                                        this.dispatch(
                                                            Message::Nav(
                                                                crate::app::NavSection::ActiveModel,
                                                            ),
                                                            cx,
                                                        );
                                                    })),
                                            )
                                            .child(top_bar_stats(&self.state, &theme))
                                            .children(download_badge(&self.state, &theme, cx))
                                            .child(preview_toggle_button(self, &theme, cx)),
                                    ),
                            )
                            .children(error_banner)
                            .child(self.mcp_status_notice_bar(&theme, cx))
                            .child(crate::views::skills_view::skill_status_notice_bar(
                                self, &theme, cx,
                            ))
                            .child(conversation),
                    )
                    .children(preview_panel_element(self, &theme, _window, cx))
                    .children(confirm_dialog)
                    .children(downloads_window_el)
                    .children(project_settings_el)
                    .children(crate::views::compaction::tasks_popover_overlay(
                        self, &theme, _window, cx,
                    ))
                    .children(crate::views::queue_edit::queue_edit_modal(
                        self, &theme, _window, cx,
                    ))
                    .children(crate::views::image_preview::image_preview_modal(
                        self, &theme, _window, cx,
                    ))
                    .children(self.chat_msg_search_overlay(&theme, _window, cx))
                    .children(self.chat_msg_search_target_banner(&theme))
                    .children(copy_toast),
            )
            .child(left_sidebar_toggle)
    }
}
