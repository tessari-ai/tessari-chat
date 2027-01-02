//! Controller methods for the right preview panel on `RootView`.

use gpui::{Context, Focusable, Window};

use super::super::RootView;
use super::policy::{normalize_preview_url, presented_html_paths_from_output};
use super::NativePreviewCommand;

impl RootView {
    pub(crate) fn preview_should_mount(&self) -> bool {
        self.preview_open
    }

    pub(crate) fn preview_overlay_open(&self) -> bool {
        self.palette_open
            || self.chat_msg_search_open
            || self.queue_edit_target.is_some()
            || self.project_settings_open.is_some()
            || self.enlarged_image.is_some()
            || self.state.confirm_delete.is_some()
            || self.state.composer_menu.is_some()
            || self.state.tasks_popover_open
            || self.state.show_downloads
    }

    pub(crate) fn toggle_preview(&mut self, cx: &mut Context<Self>) {
        self.preview_open = !self.preview_open;
        if !self.preview_open {
            self.preview_native.hide();
        }
        cx.notify();
    }

    pub(crate) fn close_preview(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.preview_open = false;
        self.preview_native.hide();
        // Pi/DeepSeek close semantics: closing side panel returns focus to chat composer.
        let handle = self.composer.focus_handle(cx);
        handle.focus(window, cx);
        cx.notify();
    }

    pub(crate) fn submit_preview_address_from_input(&mut self, cx: &mut Context<Self>) {
        let text = self.preview_address.read(cx).value().trim().to_string();
        self.go_preview_url(&text, cx);
    }

    pub(crate) fn go_preview_url(&mut self, raw: &str, cx: &mut Context<Self>) {
        match normalize_preview_url(raw) {
            Ok(url) => {
                self.preview_error = None;
                self.workspace_panel.tab =
                    crate::views::workspace_panel::model::WorkspaceTab::Browser;
                self.preview_open = true;
                self.preview_url = Some(url.clone());
                self.preview_pending_address_sync = Some(url.clone());
                self.preview_next_action = Some(NativePreviewCommand::Load(url));
            }
            Err(err) => {
                self.preview_error = Some(err);
            }
        }
        cx.notify();
    }

    #[cfg(test)]
    pub(crate) fn set_preview_address_text(
        &mut self,
        text: &str,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let value = text.to_string();
        self.preview_address
            .update(cx, |input, cx| input.set_value(value, window, cx));
        cx.notify();
    }

    pub(crate) fn preview_back(&mut self, cx: &mut Context<Self>) {
        self.preview_next_action = Some(NativePreviewCommand::Back);
        cx.notify();
    }

    pub(crate) fn preview_forward(&mut self, cx: &mut Context<Self>) {
        self.preview_next_action = Some(NativePreviewCommand::Forward);
        cx.notify();
    }

    pub(crate) fn preview_reload(&mut self, cx: &mut Context<Self>) {
        self.preview_next_action = Some(NativePreviewCommand::Reload);
        cx.notify();
    }

    pub(crate) fn open_preview_html_file(&mut self, file_path: String, cx: &mut Context<Self>) {
        let store = self.store.clone();
        self.preview_open = true;
        self.preview_error = None;
        cx.notify();
        cx.spawn(async move |this, cx| {
            let result = store.preview_url_for_html_file(&file_path).await;
            let _ = this.update(&mut *cx, |this, cx| {
                match result {
                    Ok(url) => {
                        this.preview_error = None;
                        this.workspace_panel.tab =
                            crate::views::workspace_panel::model::WorkspaceTab::Browser;
                        this.preview_url = Some(url.clone());
                        this.preview_pending_address_sync = Some(url.clone());
                        this.preview_next_action = Some(NativePreviewCommand::Load(url));
                    }
                    Err(err) => {
                        this.preview_error = Some(err);
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    pub(crate) fn preview_auto_open_from_present(
        &mut self,
        name: &str,
        output: &str,
        failed: bool,
        cx: &mut Context<Self>,
    ) {
        if failed || name != "present" {
            return;
        }
        let foreground = match self.active_turn_chat {
            Some(turn_id) => self.state.current == Some(turn_id),
            None => true,
        };
        if !foreground {
            return;
        }
        if let Some(first) = presented_html_paths_from_output(output).into_iter().next() {
            self.open_preview_html_file(first, cx);
        }
    }

    pub(crate) fn sync_preview_address_input(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if let Some(next) = self.preview_pending_address_sync.take() {
            self.preview_address
                .update(cx, |input, cx| input.set_value(next, window, cx));
        }
    }
}
