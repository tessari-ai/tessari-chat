//! Android-style `Chat | Coding` segmented control (left `Chat` default, right `Coding`).

use gpui::{
    px, AnyElement, Context, FontWeight, InteractiveElement, IntoElement, ParentElement, Role,
    Stateful, StatefulInteractiveElement, Styled,
};
use gpui_component::h_flex;
use tessari_chat_core::chats::ChatMode;

use super::model::{
    SegmentSpec, CHAT_MODE_TRACK_H, CHAT_MODE_TRACK_W, CHAT_SEGMENT, CODING_SEGMENT,
};
use crate::app::Message;
use crate::theme::Theme;
use crate::views::RootView;

pub(crate) fn render_chat_mode_segment(
    this: &RootView,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> AnyElement {
    let t = theme.colors;
    let mode = this
        .state
        .current_chat()
        .map(|c| c.chat_mode())
        .or(this.pending_chat_mode)
        .unwrap_or_default();
    h_flex()
        .id("chat-mode-switch")
        .debug_selector(|| "chat-mode-switch".to_string())
        .role(Role::Group)
        .aria_label("Chat hook mode")
        .w(px(CHAT_MODE_TRACK_W))
        .h(px(CHAT_MODE_TRACK_H))
        .p(px(3.0))
        .gap(px(2.0))
        .rounded_full()
        .border_1()
        .border_color(t.border)
        .bg(t.surface_hover)
        .flex_none()
        .child(segment(CHAT_SEGMENT, mode, theme, cx))
        .child(segment(CODING_SEGMENT, mode, theme, cx))
        .into_any_element()
}

fn segment(
    spec: SegmentSpec,
    mode: ChatMode,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> Stateful<gpui::Div> {
    let t = theme.colors;
    let active = mode == spec.target;
    let (bg, fg, weight) = if active {
        (t.accent, t.text_on_accent, FontWeight::BOLD)
    } else {
        (t.surface_hover, t.text_secondary, FontWeight::NORMAL)
    };
    h_flex()
        .id(spec.id)
        .debug_selector(move || spec.sel.to_string())
        .role(Role::Button)
        .aria_label(spec.aria)
        .aria_selected(active)
        .flex_1()
        .h_full()
        .items_center()
        .justify_center()
        .rounded_full()
        .text_xs()
        .cursor_pointer()
        .bg(bg)
        .text_color(fg)
        .font_weight(weight)
        .child(spec.label)
        .on_click(cx.listener(move |this, _e, _w, cx| {
            this.choose_chat_mode(spec.target, cx);
        }))
}

impl RootView {
    pub(crate) fn choose_chat_mode(&mut self, mode: ChatMode, cx: &mut Context<Self>) {
        let Some(cid) = self.state.current else {
            if self.pending_chat_mode != Some(mode) {
                self.pending_chat_mode = Some(mode);
                cx.notify();
            }
            return;
        };
        let known_mode = self
            .state
            .chats
            .iter()
            .find(|c| c.id() == cid)
            .map(|c| c.chat_mode());
        if known_mode == Some(mode) {
            return;
        }
        let store = self.store.clone();
        cx.spawn(async move |this, cx| {
            let res = store.set_chat_mode(cid, mode).await;
            let _ = this.update(&mut *cx, |this, cx| match res {
                Ok(updated) => this.dispatch(Message::ChatModeUpdated(updated), cx),
                Err(err) => this.dispatch(
                    Message::SkillStatusNotice(Some(format!("Could not save chat mode: {err}"))),
                    cx,
                ),
            });
        })
        .detach();
    }
}
