//! GPUI chip strip, preview card and guarded composer updates for paste blocks (C17).
//!
//! Press feedback on custom chip/action buttons via `.hover` and `.active` styles with semantic Theme tokens.

use gpui::{
    px, AnyElement, Context, InteractiveElement, IntoElement, ParentElement, Role, SharedString,
    StatefulInteractiveElement, Styled, Window,
};
use gpui_component::{h_flex, v_flex};

use super::model::PasteBlockModel;
use crate::app::Message;
use crate::theme::Theme;
use crate::views::RootView;

fn chip_label_div(id: u64, text_color: gpui::Hsla, label: String) -> gpui::Stateful<gpui::Div> {
    gpui::div()
        .id(SharedString::from(format!("paste-chip-lbl-{id}")))
        .debug_selector(move || format!("paste-chip-label-{id}"))
        .text_xs()
        .text_color(text_color)
        .child(label)
}

impl RootView {
    /// Sets composer text without re-triggering paste interception from our own `set_value`.
    pub(crate) fn set_composer_text_guarded(
        &mut self,
        text: &str,
        window: &mut Window,
        cx: &mut Context<RootView>,
    ) {
        self.composer
            .update(cx, |input, cx| input.set_value(text, window, cx));
        self.dispatch(Message::DraftChanged(text.to_string()), cx);
    }

    pub(crate) fn paste_chip_ui(
        &self,
        theme: &Theme,
        cx: &mut Context<RootView>,
    ) -> Vec<AnyElement> {
        let t = theme.colors;
        let mut out: Vec<AnyElement> = Vec::new();

        if !self.paste_model.blocks.is_empty() {
            let mut strip = h_flex()
                .id("paste-chip-strip")
                .debug_selector(|| "paste-chip-strip".to_string())
                .w_full()
                .gap(px(theme.space_2))
                .items_center();
            for b in &self.paste_model.blocks {
                let id = b.id;
                let label = PasteBlockModel::label_for(id);
                let label_el = chip_label_div(id, t.text_primary, label.clone());
                strip = strip.child(
                    h_flex()
                        .id(SharedString::from(format!("paste-chip-{id}")))
                        .debug_selector(move || format!("paste-chip-{id}"))
                        .role(Role::Button)
                        .aria_label(label)
                        .cursor_pointer()
                        .rounded(px(theme.radius_interactive))
                        .border_1()
                        .border_color(t.border)
                        .bg(t.surface_hover)
                        .px_2()
                        .py_1()
                        .gap(px(theme.space_1))
                        .items_center()
                        .hover(|s| s.border_color(t.accent))
                        .on_click(cx.listener(move |this, _e, _window, cx| {
                            cx.stop_propagation();
                            this.paste_preview_id = Some(id);
                            cx.notify();
                        }))
                        .child(label_el)
                        .child(
                            gpui::div()
                                .id(SharedString::from(format!("paste-chip-rm-{id}")))
                                .debug_selector(move || format!("paste-chip-remove-{id}"))
                                .role(Role::Button)
                                .aria_label("Удалить блок вставки")
                                .cursor_pointer()
                                .px_1()
                                .text_xs()
                                .text_color(t.text_secondary)
                                .hover(|s| s.text_color(t.error))
                                .child("\u{00d7}")
                                .on_click(cx.listener(move |this, _e, window, cx| {
                                    cx.stop_propagation();
                                    this.remove_paste_block_by_id(id, window, cx);
                                })),
                        ),
                );
            }
            out.push(strip.into_any_element());
        }

        if let Some(pid) = self.paste_preview_id {
            if let Some(text) = self.paste_model.preview_text(pid) {
                let full_text = text.to_string();
                let panel = v_flex()
                    .id(SharedString::from(format!("paste-preview-panel-{pid}")))
                    .debug_selector(move || format!("paste-preview-panel-{pid}"))
                    .w_full()
                    .rounded(px(theme.radius_card))
                    .border_1()
                    .border_color(t.border)
                    .bg(t.surface_raised)
                    .p_3()
                    .gap(px(theme.space_2))
                    .child(
                        h_flex()
                            .w_full()
                            .items_center()
                            .justify_between()
                            .child(
                                gpui::div()
                                    .text_xs()
                                    .text_color(t.text_secondary)
                                    .child(PasteBlockModel::label_for(pid)),
                            )
                            .child(
                                gpui::div()
                                    .id(SharedString::from(format!("paste-preview-close-{pid}")))
                                    .debug_selector(move || format!("paste-preview-close-{pid}"))
                                    .role(Role::Button)
                                    .aria_label("Close preview")
                                    .cursor_pointer()
                                    .px_2()
                                    .text_xs()
                                    .text_color(t.text_secondary)
                                    .hover(|s| s.text_color(t.text_primary))
                                    .child("\u{00d7}")
                                    .on_click(cx.listener(|this, _e, _window, cx| {
                                        cx.stop_propagation();
                                        this.paste_preview_id = None;
                                        cx.notify();
                                    })),
                            ),
                    )
                    .child(
                        gpui::div()
                            .id(SharedString::from(format!("paste-preview-scroll-{pid}")))
                            .debug_selector(move || format!("paste-preview-text-{pid}"))
                            .w_full()
                            .max_h(px(240.0))
                            .overflow_y_scroll()
                            .text_xs()
                            .text_color(t.text_primary)
                            .child(gpui::StyledText::new(full_text)),
                    )
                    .child(
                        h_flex().w_full().child(
                            gpui::div()
                                .id(SharedString::from(format!("paste-expand-btn-{pid}")))
                                .debug_selector(move || format!("paste-preview-expand-{pid}"))
                                .role(Role::Button)
                                .aria_label("Вставить как текст")
                                .cursor_pointer()
                                .rounded(px(theme.radius_interactive))
                                .bg(t.accent)
                                .text_color(t.text_on_accent)
                                .px_3()
                                .py_1()
                                .text_xs()
                                .hover(|s| s.opacity(0.92))
                                .active(|s| s.opacity(0.82))
                                .child("Вставить как текст")
                                .on_click(cx.listener(move |this, _e, window, cx| {
                                    cx.stop_propagation();
                                    this.expand_paste_block_inline(pid, window, cx);
                                })),
                        ),
                    );
                out.push(panel.into_any_element());
            }
        }

        out
    }

    pub(crate) fn remove_paste_block_by_id(
        &mut self,
        id: u64,
        window: &mut Window,
        cx: &mut Context<RootView>,
    ) {
        let current = self.composer.read(cx).value().to_string();
        let updated = self.paste_model.remove_block(id, &current);
        if self.paste_preview_id == Some(id) {
            self.paste_preview_id = None;
        }
        self.set_composer_text_guarded(&updated, window, cx);
        cx.notify();
    }

    pub(crate) fn expand_paste_block_inline(
        &mut self,
        id: u64,
        window: &mut Window,
        cx: &mut Context<RootView>,
    ) {
        let current = self.composer.read(cx).value().to_string();
        let updated = self.paste_model.expand_block_to_text(id, &current);
        self.paste_preview_id = None;
        self.set_composer_text_guarded(&updated, window, cx);
        cx.notify();
    }
}
