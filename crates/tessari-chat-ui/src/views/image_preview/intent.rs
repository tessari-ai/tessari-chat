//! Typed attachment open intent and RootView handler for attachment chip clicks.

use std::path::PathBuf;

use gpui::Context;

use crate::views::workspace_panel::model::{PlayerState, WorkspaceTab};
use crate::views::RootView;

/// Typed open-file intent emitted when user clicks an attachment chip.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct AttachmentOpenIntent {
    pub(crate) path: PathBuf,
    pub(crate) is_image: bool,
    pub(crate) badge: String,
}

impl RootView {
    pub(crate) fn open_attachment_typed(
        &mut self,
        intent: AttachmentOpenIntent,
        cx: &mut Context<Self>,
    ) {
        self.last_attachment_open_intent = Some(intent.clone());
        if intent.is_image {
            self.open_image_preview(intent.path.to_string_lossy().into_owned(), cx);
            return;
        }
        if !intent.path.is_file() {
            self.workspace_panel.notice =
                Some(format!("File is not available: {}", intent.path.display()));
            cx.notify();
            return;
        }
        self.workspace_panel.tab = WorkspaceTab::Files;
        self.workspace_panel.selected_path = Some(intent.path);
        self.workspace_panel.image_zoom = 1.0;
        self.workspace_panel.last_export = None;
        self.workspace_panel.player = PlayerState::default();
        self.preview_open = true;
        self.workspace_panel.notice = None;
        cx.notify();
    }
}
