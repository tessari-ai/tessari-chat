//! Terminal pane session state and `RootView` terminal helpers.

use std::path::PathBuf;

use futures::StreamExt;
use gpui::{Context, Window};

use crate::terminal::ansi::{AnsiScreen, StyledSpan};
use crate::terminal::port::{TerminalEvent, TerminalFactory, TerminalPty};

const TERM_COLS: u16 = 80;
const TERM_ROWS: u16 = 24;

/// Session state owned by `RootView` for the right-panel `Terminal` tab.
pub(crate) struct TerminalPaneState {
    screen: AnsiScreen,
    pty: Option<Box<dyn TerminalPty>>,
    last_exit: Option<i32>,
    last_error: Option<String>,
}

impl Default for TerminalPaneState {
    fn default() -> Self {
        Self::new()
    }
}

impl TerminalPaneState {
    pub(crate) fn new() -> Self {
        Self {
            screen: AnsiScreen::new(usize::from(TERM_COLS), usize::from(TERM_ROWS)),
            pty: None,
            last_exit: None,
            last_error: None,
        }
    }

    pub(crate) fn is_running(&self) -> bool {
        self.pty.is_some() && self.last_exit.is_none()
    }

    pub(crate) fn exit_code(&self) -> Option<i32> {
        self.last_exit
    }

    pub(crate) fn error_text(&self) -> Option<String> {
        self.last_error.clone()
    }

    pub(crate) fn plain_text(&self) -> String {
        self.screen.plain_text()
    }

    pub(crate) fn styled_lines(&self) -> Vec<Vec<StyledSpan>> {
        self.screen.styled_lines()
    }

    pub(crate) fn ensure_started(&mut self, factory: &dyn TerminalFactory, cwd: &std::path::Path) {
        if self.pty.is_some() || self.last_exit.is_some() {
            return;
        }
        match factory.spawn(cwd, TERM_COLS, TERM_ROWS) {
            Ok(p) => {
                self.pty = Some(p);
                self.last_error = None;
                self.screen.clear();
            }
            Err(err) => {
                self.pty = None;
                self.last_error = Some(err);
            }
        }
    }

    pub(crate) fn restart(&mut self, factory: &dyn TerminalFactory, cwd: &std::path::Path) {
        self.terminate();
        self.screen.clear();
        self.last_exit = None;
        self.last_error = None;
        self.ensure_started(factory, cwd);
    }

    pub(crate) fn terminate(&mut self) {
        if let Some(mut p) = self.pty.take() {
            p.terminate();
        }
    }

    fn key_bytes(key: &str, key_char: Option<&str>, ctrl: bool) -> Option<Vec<u8>> {
        match key {
            "enter" => Some(b"\r".to_vec()),
            "backspace" => Some(vec![0x7f]),
            "tab" => Some(b"\t".to_vec()),
            "escape" => Some(vec![0x1b]),
            "up" => Some(b"\x1b[A".to_vec()),
            "down" => Some(b"\x1b[B".to_vec()),
            "right" => Some(b"\x1b[C".to_vec()),
            "left" => Some(b"\x1b[D".to_vec()),
            "delete" => Some(b"\x1b[3~".to_vec()),
            _ if ctrl => {
                let mut chs = key.chars();
                let c = chs.next()?;
                if chs.next().is_some() {
                    return None;
                }
                if c.is_ascii_alphabetic() {
                    let code = u32::from(c.to_ascii_uppercase()).saturating_sub(64);
                    return u8::try_from(code).ok().map(|b| vec![b]);
                }
                if c == '[' {
                    return Some(vec![0x1b]);
                }
                None
            }
            _ if !ctrl => {
                if let Some(s) = key_char.filter(|s| !s.is_empty()) {
                    return Some(s.as_bytes().to_vec());
                }
                if key.chars().count() == 1 {
                    return Some(key.as_bytes().to_vec());
                }
                None
            }
            _ => None,
        }
    }

    pub(crate) fn handle_key(&mut self, key: &str, key_char: Option<&str>, ctrl: bool) -> bool {
        let Some(bytes) = Self::key_bytes(key, key_char, ctrl) else {
            return false;
        };
        if bytes.is_empty() {
            return false;
        }
        let Some(p) = self.pty.as_mut() else {
            return false;
        };
        match p.write_input(&bytes) {
            Ok(()) => {
                self.pump();
                true
            }
            Err(err) => {
                self.last_error = Some(err);
                false
            }
        }
    }

    pub(crate) fn pump(&mut self) {
        let mut exited = None;
        if let Some(p) = self.pty.as_mut() {
            for ev in p.drain_events() {
                match ev {
                    TerminalEvent::Output(b) => self.screen.feed(&b),
                    TerminalEvent::Exited(code) => exited = Some(code),
                }
            }
        }
        if let Some(code) = exited {
            self.last_exit = Some(code);
            self.terminate();
        }
    }

    pub(crate) fn clear(&mut self) {
        self.screen.clear();
    }

    pub(crate) fn take_wake_receiver(&mut self) -> Option<futures::channel::mpsc::Receiver<()>> {
        self.pty.as_mut().and_then(|p| p.take_wake_receiver())
    }
}

impl Drop for TerminalPaneState {
    fn drop(&mut self) {
        self.terminate();
    }
}

impl crate::views::RootView {
    pub(crate) fn terminal_factory_port(&self) -> Option<std::sync::Arc<dyn TerminalFactory>> {
        self.terminal_factory_override
            .clone()
            .or_else(|| self.store.terminal_pty_factory())
    }

    pub(crate) fn terminal_cwd(&self) -> PathBuf {
        let chat = self
            .state
            .current
            .and_then(|cid| self.state.chats.iter().find(|c| c.id() == cid))
            .or_else(|| self.state.chats.first());
        let chat_wd = chat.and_then(|c| c.working_dir()).map(str::to_string);
        let proj_wd = chat
            .and_then(|c| c.project_id())
            .and_then(|pid| self.state.projects.iter().find(|p| p.id() == pid))
            .and_then(|p| p.default_working_dir())
            .map(str::to_string);
        let home = std::env::var_os("HOME").map(PathBuf::from);
        crate::views::workspace_panel::rootnav::resolve_explorer_base_root(
            None,
            chat_wd.as_deref(),
            proj_wd.as_deref(),
            None,
            home.as_deref(),
        )
    }

    pub(crate) fn spawn_terminal_wake_task(&mut self, cx: &mut Context<Self>) {
        let Some(mut wrx) = self.terminal_pane.take_wake_receiver() else {
            return;
        };
        cx.spawn(async move |this, cx| {
            while wrx.next().await.is_some() {
                let _ = this.update(&mut *cx, |this, cx| this.pump_terminal_pane(cx));
            }
        })
        .detach();
    }

    pub(crate) fn ensure_terminal_session(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if !self.terminal_pane.is_running() && self.terminal_pane.exit_code().is_none() {
            if let Some(f) = self.terminal_factory_port() {
                let cwd = self.terminal_cwd();
                self.terminal_pane.ensure_started(f.as_ref(), &cwd);
                self.spawn_terminal_wake_task(cx);
                self.terminal_pane.pump();
            } else {
                self.workspace_panel.notice = Some("Terminal backend unavailable".to_string());
            }
        }
        let fh = self.terminal_focus.clone();
        fh.focus(window, cx);
        cx.notify();
    }

    pub(crate) fn restart_terminal_session(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if let Some(f) = self.terminal_factory_port() {
            let cwd = self.terminal_cwd();
            self.terminal_pane.restart(f.as_ref(), &cwd);
            self.spawn_terminal_wake_task(cx);
            self.terminal_pane.pump();
        }
        let fh = self.terminal_focus.clone();
        fh.focus(window, cx);
        cx.notify();
    }

    pub(crate) fn pump_terminal_pane(&mut self, cx: &mut Context<Self>) {
        self.terminal_pane.pump();
        cx.notify();
    }

    pub(crate) fn clear_terminal_screen(&mut self, cx: &mut Context<Self>) {
        self.terminal_pane.clear();
        cx.notify();
    }

    pub(crate) fn copy_terminal_output(&mut self, cx: &mut Context<Self>) {
        let text = self.terminal_pane.plain_text();
        cx.write_to_clipboard(gpui::ClipboardItem::new_string(text));
        cx.notify();
    }

    pub(crate) fn handle_terminal_key(&mut self, ev: &gpui::KeyDownEvent, cx: &mut Context<Self>) {
        let ks = &ev.keystroke;
        let wrote =
            self.terminal_pane
                .handle_key(&ks.key, ks.key_char.as_deref(), ks.modifiers.control);
        if wrote {
            self.pump_terminal_pane(cx);
        } else {
            cx.notify();
        }
    }
}
