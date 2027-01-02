//! `RootView` application of typed UI panel bridge commands and foreground guard (`SG-11`).

use std::path::PathBuf;

use gpui::Context;

use super::{PanelKindTag, UiPanelCommand, FOREIGN_CHAT_MSG};
use crate::app::Message;
use crate::app_settings::clamp_sidebar_width_bounds;
use crate::views::preview_panel::{policy::normalize_preview_url, NativePreviewCommand};
use crate::views::workspace_panel::media::{apply_player_action, PlayerAction, UiPlayerPort};
use crate::views::workspace_panel::model::{PlayerState, WorkspaceTab};
use crate::views::RootView;

impl RootView {
    pub(crate) fn preview_next_for_browser(
        cmd: &UiPanelCommand,
        normalized: &str,
    ) -> Option<NativePreviewCommand> {
        match cmd {
            UiPanelCommand::BrowserNavigate(_) => {
                Some(NativePreviewCommand::Load(normalized.to_string()))
            }
            UiPanelCommand::BrowserBack => Some(NativePreviewCommand::Back),
            UiPanelCommand::BrowserForward => Some(NativePreviewCommand::Forward),
            UiPanelCommand::BrowserReload => Some(NativePreviewCommand::Reload),
            _ => None,
        }
    }

    fn apply_panel_sidebar_cmd(
        &mut self,
        collapsed: bool,
        next_collapsed: bool,
        width: f32,
        cx: &mut Context<Self>,
    ) {
        if next_collapsed != collapsed {
            self.dispatch(Message::SetSidebarCollapsed(next_collapsed), cx);
        }
        if (width - self.sidebar_width_px()).abs() > f32::EPSILON {
            self.commit_sidebar_width_value(width, cx);
        }
        cx.notify();
    }

    fn apply_panel_open_file(
        &mut self,
        path: PathBuf,
        kind: PanelKindTag,
        focus: bool,
        cx: &mut Context<Self>,
    ) -> Result<String, String> {
        if !path.is_file() {
            return Err(format!(
                "open_file_in_panel target is not a regular file: {}",
                path.display()
            ));
        }
        self.workspace_panel.tab = WorkspaceTab::Files;
        self.workspace_panel.selected_path = Some(path.clone());
        self.workspace_panel.image_zoom = 1.0;
        self.workspace_panel.last_export = None;
        self.workspace_panel.notice = None;
        self.workspace_panel.player = PlayerState::default();
        if matches!(kind, PanelKindTag::Video | PanelKindTag::Audio) {
            let mut player_port = UiPlayerPort;
            apply_player_action(
                &mut self.workspace_panel.player,
                &path,
                PlayerAction::Toggle,
                &mut player_port,
            );
        }
        if focus {
            self.preview_open = true;
        }
        cx.notify();
        Ok(format!("opened in right panel: {}", path.display()))
    }

    fn apply_panel_browser_cmd(
        &mut self,
        cmd: UiPanelCommand,
        cx: &mut Context<Self>,
    ) -> Result<String, String> {
        match &cmd {
            UiPanelCommand::BrowserNavigate(raw) => match normalize_preview_url(raw) {
                Ok(url) => {
                    self.preview_error = None;
                    self.workspace_panel.tab = WorkspaceTab::Browser;
                    self.preview_open = true;
                    self.preview_url = Some(url.clone());
                    self.preview_pending_address_sync = Some(url.clone());
                    self.preview_next_action = Self::preview_next_for_browser(&cmd, &url);
                    cx.notify();
                    Ok(url)
                }
                Err(e) => {
                    self.preview_error = Some(e.clone());
                    cx.notify();
                    Err(e)
                }
            },
            UiPanelCommand::BrowserBack => {
                self.preview_back(cx);
                Ok("browser back dispatched (history state not read back)".to_string())
            }
            UiPanelCommand::BrowserForward => {
                self.preview_forward(cx);
                Ok("browser forward dispatched (history state not read back)".to_string())
            }
            UiPanelCommand::BrowserReload => {
                self.preview_reload(cx);
                Ok("browser reload dispatched (history state not read back)".to_string())
            }
            UiPanelCommand::BrowserClose => {
                self.preview_open = false;
                self.preview_native.hide();
                cx.notify();
                Ok("browser preview closed".to_string())
            }
            _ => Err("internal ui panel browser command mismatch".to_string()),
        }
    }

    /// Applies a typed UI panel command for `owner_chat_id` with state-level foreground guard before mutation.
    pub fn apply_ui_panel_command_for_chat(
        &mut self,
        owner_chat_id: &str,
        cmd: UiPanelCommand,
        cx: &mut Context<Self>,
    ) -> Result<String, String> {
        let owner_chat = self
            .state
            .chats
            .iter()
            .map(|c| c.id())
            .find(|id| id.to_string() == owner_chat_id);
        let Some(owner_id) = owner_chat else {
            return Err(FOREIGN_CHAT_MSG.to_string());
        };
        if !crate::sidebarcontrol::foreground_allowed(self.state.current, owner_id) {
            return Err(FOREIGN_CHAT_MSG.to_string());
        }
        match cmd {
            UiPanelCommand::SidebarShow
            | UiPanelCommand::SidebarHide
            | UiPanelCommand::SidebarToggle => {
                let cur_c = self.state.sidebar_collapsed;
                let next_c = match cmd {
                    UiPanelCommand::SidebarShow => false,
                    UiPanelCommand::SidebarHide => true,
                    _ => !cur_c,
                };
                let w = self.sidebar_width_px();
                self.apply_panel_sidebar_cmd(cur_c, next_c, w, cx);
                Ok(format!("sidebar visibility updated (collapsed={next_c})"))
            }
            UiPanelCommand::SidebarSetWidth(px_val) => {
                let w = clamp_sidebar_width_bounds(f32::from(px_val));
                let c = self.state.sidebar_collapsed;
                self.apply_panel_sidebar_cmd(c, c, w, cx);
                Ok(format!("sidebar width set to {w:.0}"))
            }
            UiPanelCommand::OpenFile { path, kind, focus } => {
                self.apply_panel_open_file(path, kind, focus, cx)
            }
            other => self.apply_panel_browser_cmd(other, cx),
        }
    }

    /// Drains pending bridge items and applies them on the UI thread, replying to each worker.
    pub(crate) fn drain_ui_panel_bridge(&mut self, cx: &mut Context<Self>) {
        let items = self.ui_panel_bridge.drain_items();
        for item in items {
            let result =
                self.apply_ui_panel_command_for_chat(&item.owner_chat_id, item.command, cx);
            let _ = item.reply.send(result);
        }
    }
}
