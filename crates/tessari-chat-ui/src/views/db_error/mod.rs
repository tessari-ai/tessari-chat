//! Database-unavailable GPUI error view with explicit Retry and Quit actions.

use std::sync::Arc;

use gpui::{
    div, px, Context, FontWeight, InteractiveElement, IntoElement, ParentElement, Render, Role,
    SharedString, StatefulInteractiveElement, Styled, Window,
};
use gpui_component::{h_flex, v_flex};

#[cfg(test)]
mod tests;

type RetryCallback = Arc<
    dyn Fn(&mut DatabaseUnavailableView, &mut Window, &mut Context<DatabaseUnavailableView>)
        + 'static,
>;
type QuitCallback = Arc<dyn Fn(&mut Window, &mut Context<DatabaseUnavailableView>) + 'static>;

pub fn settings_save_error_message(result: std::result::Result<(), String>) -> Option<String> {
    result
        .err()
        .map(|error| format!("Settings were not saved: {error}"))
}

pub struct DatabaseUnavailableView {
    db_path: String,
    detail: String,
    retrying: bool,
    on_retry: RetryCallback,
    on_quit: QuitCallback,
}

impl DatabaseUnavailableView {
    pub fn new(
        db_path: String,
        detail: String,
        on_retry: impl Fn(&mut Self, &mut Window, &mut Context<Self>) + 'static,
        on_quit: impl Fn(&mut Window, &mut Context<Self>) + 'static,
    ) -> Self {
        Self {
            db_path,
            detail,
            retrying: false,
            on_retry: Arc::new(on_retry),
            on_quit: Arc::new(on_quit),
        }
    }

    pub fn detail_text(&self) -> &str {
        &self.detail
    }

    pub fn is_retrying(&self) -> bool {
        self.retrying
    }

    pub fn set_detail(&mut self, detail: String, cx: &mut Context<Self>) {
        self.detail = detail;
        self.retrying = false;
        cx.notify();
    }

    pub fn set_retrying(&mut self, retrying: bool, cx: &mut Context<Self>) {
        self.retrying = retrying;
        cx.notify();
    }

    pub fn db_path(&self) -> &str {
        &self.db_path
    }
}

impl Render for DatabaseUnavailableView {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let theme = crate::theme::Theme::dark();
        let t = theme.colors;
        let retry_label = if self.retrying {
            "Retrying..."
        } else {
            "Retry"
        };

        v_flex()
            .size_full()
            .bg(t.surface_base)
            .p(px(theme.space_6))
            .items_center()
            .justify_center()
            .child(
                v_flex()
                    .max_w(px(640.0))
                    .gap(px(theme.space_4))
                    .child(
                        div()
                            .text_lg()
                            .font_weight(FontWeight::BOLD)
                            .text_color(t.text_primary)
                            .child("Database unavailable"),
                    )
                    .child(
                        div()
                            .debug_selector(|| "db-unavailable-message".to_string())
                            .text_sm()
                            .text_color(t.text_primary)
                            .child(self.detail.clone()),
                    )
                    .child(
                        h_flex()
                            .gap(px(theme.space_3))
                            .child(
                                div()
                                    .id(SharedString::from("db-unavailable-retry-id"))
                                    .debug_selector(|| "db-unavailable-retry".to_string())
                                    .role(Role::Button)
                                    .aria_label("Retry opening database")
                                    .cursor_pointer()
                                    .rounded(px(theme.radius_interactive))
                                    .px_4()
                                    .py_2()
                                    .bg(t.accent)
                                    .text_color(t.text_on_accent)
                                    .font_weight(FontWeight::BOLD)
                                    .text_sm()
                                    .child(retry_label)
                                    .on_click(cx.listener(|this, _event, window, cx| {
                                        let callback = this.on_retry.clone();
                                        callback(this, window, cx);
                                    })),
                            )
                            .child(
                                div()
                                    .id(SharedString::from("db-unavailable-quit-id"))
                                    .debug_selector(|| "db-unavailable-quit".to_string())
                                    .role(Role::Button)
                                    .aria_label("Quit Tessari Chat")
                                    .cursor_pointer()
                                    .rounded(px(theme.radius_interactive))
                                    .px_4()
                                    .py_2()
                                    .border_1()
                                    .border_color(t.border)
                                    .text_color(t.text_primary)
                                    .font_weight(FontWeight::BOLD)
                                    .text_sm()
                                    .child("Quit")
                                    .on_click(cx.listener(|this, _event, window, cx| {
                                        let callback = this.on_quit.clone();
                                        callback(window, cx);
                                    })),
                            ),
                    ),
            )
    }
}
