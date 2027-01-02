//! View rendering for chat message search overlay and target highlight.

use gpui::{
    div, px, AnyElement, Context, FontWeight, InteractiveElement, IntoElement, ParentElement,
    Role as GpuiRole, SharedString, StatefulInteractiveElement, Styled, Window,
};
use gpui_component::input::Input;

use crate::views::RootView;

impl RootView {
    pub(crate) fn chat_msg_search_overlay(
        &self,
        theme: &crate::theme::Theme,
        _window: &Window,
        cx: &mut Context<Self>,
    ) -> Option<AnyElement> {
        if !self.chat_msg_search_open {
            return None;
        }
        let t = theme.colors;
        let scope_label = if self.chat_msg_search_all_chats {
            "Scope: all chats"
        } else {
            "Scope: current chat"
        };
        let summary = format!("{} result(s)", self.chat_msg_search_hits.len());
        let rows: Vec<gpui::AnyElement> = self
            .chat_msg_search_hits
            .iter()
            .enumerate()
            .map(|(idx, item)| {
                let sel = format!("chat-msg-search-hit-{idx}");
                let dom = format!("chat-msg-search-hit-el-{idx}");
                let text = format!(
                    "{} · {} · {} match(es) — {}",
                    item.chat_title,
                    item.role.as_str(),
                    item.match_count,
                    item.snippet
                );
                div()
                    .id(SharedString::from(dom))
                    .debug_selector(move || sel.clone())
                    .role(GpuiRole::Button)
                    .aria_label("Open search result")
                    .cursor_pointer()
                    .w_full()
                    .min_h(px(48.0))
                    .px_3()
                    .py_2()
                    .rounded(px(theme.radius_interactive))
                    .bg(t.surface_hover)
                    .text_color(t.text_primary)
                    .child(div().w_full().text_xs().line_clamp(2).child(text))
                    .on_click(cx.listener(move |this, _event, window, cx| {
                        this.open_chat_msg_search_hit(idx, window, cx);
                    }))
                    .into_any_element()
            })
            .collect();

        let card = div()
            .id("chat-msg-search-panel")
            .debug_selector(|| "chat-msg-search-panel".to_string())
            .role(GpuiRole::Dialog)
            .aria_label("Search messages")
            .absolute()
            .top(px(72.0))
            .left(px(300.0))
            .w(px(680.0))
            .p(px(20.0))
            .flex()
            .flex_col()
            .gap(px(theme.space_4))
            .rounded(px(theme.radius_card))
            .bg(crate::views::chat_chrome::surface::popup_glass_bg(theme))
            .border_1()
            .border_color(t.border)
            .text_color(t.text_primary)
            .on_key_down(
                cx.listener(|this, event: &gpui::KeyDownEvent, _window, cx| {
                    let key = event.keystroke.key.as_str();
                    if key == "escape" {
                        this.close_chat_msg_search(cx);
                    } else if key == "enter" {
                        this.run_chat_msg_search(cx);
                    }
                }),
            )
            .child(
                div()
                    .id("chat-msg-search-header")
                    .debug_selector(|| "chat-msg-search-header".to_string())
                    .w_full()
                    .min_h(px(28.0))
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .text_base()
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(t.text_primary)
                            .child("Search in messages"),
                    )
                    .child(crate::views::glass::modal_close_button(
                        "chat-msg-search-close",
                        "chat-msg-search-close",
                        "Close message search",
                        theme,
                        cx,
                        |this, cx| this.close_chat_msg_search(cx),
                    )),
            )
            .child(
                div()
                    .w_full()
                    .flex()
                    .items_center()
                    .gap(px(theme.space_2))
                    .child(
                        div()
                            .id("chat-msg-search-input")
                            .debug_selector(|| "chat-msg-search-input".to_string())
                            .flex_1()
                            .min_w_0()
                            .h(px(40.0))
                            .flex()
                            .items_center()
                            .rounded(px(10.0))
                            .bg(t.surface_overlay)
                            .border_1()
                            .border_color(t.hairline_rim)
                            .px(px(12.0))
                            .child(
                                Input::new(&self.chat_msg_search_input)
                                    .appearance(false)
                                    .text_color(t.text_primary)
                                    .h(px(38.0))
                                    .w_full()
                                    .px_0(),
                            ),
                    )
                    .child(
                        div()
                            .id("chat-msg-search-run")
                            .debug_selector(|| "chat-msg-search-run".to_string())
                            .role(GpuiRole::Button)
                            .aria_label("Run message search")
                            .cursor_pointer()
                            .flex_none()
                            .rounded(px(10.0))
                            .h(px(40.0))
                            .px_3()
                            .flex()
                            .items_center()
                            .justify_center()
                            .text_xs()
                            .bg(t.accent)
                            .text_color(t.text_on_accent)
                            .child("Search")
                            .on_click(cx.listener(|this, _event, _window, cx| {
                                this.run_chat_msg_search(cx);
                            })),
                    ),
            )
            .child(
                div()
                    .id("chat-msg-search-meta-row")
                    .debug_selector(|| "chat-msg-search-meta-row".to_string())
                    .w_full()
                    .flex()
                    .items_center()
                    .gap(px(theme.space_4))
                    .child(
                        div()
                            .flex_none()
                            .id("chat-msg-search-scope")
                            .debug_selector(|| "chat-msg-search-scope".to_string())
                            .role(GpuiRole::Button)
                            .aria_label("Toggle search scope")
                            .cursor_pointer()
                            .rounded(px(8.0))
                            .h(px(32.0))
                            .px_3()
                            .flex()
                            .items_center()
                            .text_xs()
                            .bg(t.surface_overlay)
                            .border_1()
                            .border_color(t.hairline_rim)
                            .text_color(t.text_primary)
                            .child(scope_label)
                            .on_click(cx.listener(|this, _event, _window, cx| {
                                let next = !this.chat_msg_search_all_chats;
                                this.set_chat_msg_search_scope_all(next, cx);
                            })),
                    )
                    .child(
                        div()
                            .id("chat-msg-search-summary")
                            .debug_selector(|| "chat-msg-search-summary".to_string())
                            .text_xs()
                            .text_color(t.text_secondary)
                            .child(summary),
                    ),
            )
            .child(
                div()
                    .flex_col()
                    .w_full()
                    .gap(px(theme.space_2))
                    .children(rows),
            );

        Some(crate::views::chat_chrome::surface::glass_popup_surface(
            card, theme,
        ))
    }

    pub(crate) fn chat_msg_search_target_banner(
        &self,
        theme: &crate::theme::Theme,
    ) -> Option<AnyElement> {
        let _target_id = self.chat_msg_search_target()?;
        let t = theme.colors;
        Some(
            div()
                .id("chat-msg-search-target-banner")
                .debug_selector(|| "chat-msg-search-target-highlight".to_string())
                .absolute()
                .top(px(48.0))
                .left(px(360.0))
                .w(px(420.0))
                .h(px(32.0))
                .px_3()
                .py_1()
                .rounded(px(theme.radius_interactive))
                .bg(t.accent)
                .text_color(t.text_on_accent)
                .child("Target message from search highlighted")
                .into_any_element(),
        )
    }
}
