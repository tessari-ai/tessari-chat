//! C22 GPUI tests for system Terminal tab and interactive port behavior using scripted PTY port.

use std::path::Path;
use std::sync::{Arc, Mutex};

use super::{mount_with_wd, try_click, TempFixture};
use crate::terminal::port::{TerminalEvent, TerminalFactory, TerminalPty};
use crate::theme::ThemePalette;
use crate::views::ChatStore;
use gpui::{TestAppContext, VisualTestContext};

#[derive(Default)]
struct SessRec {
    written: Vec<u8>,
    writes: Vec<Vec<u8>>,
    queue: Vec<TerminalEvent>,
    terminated: usize,
}

struct FakePty {
    shared: Arc<Mutex<Vec<SessRec>>>,
    idx: usize,
}

impl TerminalPty for FakePty {
    fn write_input(&mut self, data: &[u8]) -> Result<(), String> {
        let mut sh = self.shared.lock().map_err(|_| "poison".to_string())?;
        if let Some(s) = sh.get_mut(self.idx) {
            s.writes.push(data.to_vec());
            s.written.extend_from_slice(data);
        }
        Ok(())
    }
    fn resize(&mut self, cols: u16, rows: u16) -> Result<(), String> {
        let _ = (cols, rows);
        Ok(())
    }
    fn drain_events(&mut self) -> Vec<TerminalEvent> {
        let mut sh = self.shared.lock().unwrap_or_else(|e| e.into_inner());
        match sh.get_mut(self.idx) {
            Some(s) => std::mem::take(&mut s.queue),
            None => Vec::new(),
        }
    }
    fn terminate(&mut self) {
        if let Ok(mut sh) = self.shared.lock() {
            if let Some(s) = sh.get_mut(self.idx) {
                s.terminated += 1;
            }
        }
    }
}

#[derive(Default, Clone)]
struct FakeFactory {
    sessions: Arc<Mutex<Vec<SessRec>>>,
    spawns: Arc<Mutex<Vec<(String, u16, u16)>>>,
}

impl TerminalFactory for FakeFactory {
    fn spawn(&self, cwd: &Path, cols: u16, rows: u16) -> Result<Box<dyn TerminalPty>, String> {
        let mut guard = self.sessions.lock().map_err(|_| "poison".to_string())?;
        let idx = guard.len();
        guard.push(SessRec::default());
        drop(guard);
        self.spawns
            .lock()
            .map(|mut s| s.push((cwd.to_string_lossy().to_string(), cols, rows)))
            .ok();
        Ok(Box::new(FakePty {
            shared: self.sessions.clone(),
            idx,
        }))
    }
}

fn install_factory(
    view: &gpui::Entity<crate::views::RootView>,
    vtc: &mut VisualTestContext,
    f: &FakeFactory,
) {
    let arc: Arc<dyn TerminalFactory> = Arc::new(f.clone());
    view.update(vtc, |v, cx| {
        v.terminal_factory_override = Some(arc);
        cx.notify();
    });
}

#[gpui::test]
fn workspace_terminal_tab_replaces_consoles_and_runs_interactive_session_ui(
    cx: &mut TestAppContext,
) {
    let fx = TempFixture::new("term-cwd");
    let root = fx.canon();
    let root_s = root.to_string_lossy().to_string();
    let (store, view, vtc) = mount_with_wd(cx, Some(&root_s), ThemePalette::ClassicDark);
    assert!(
        store.terminal_pty_factory().is_none(),
        "FakeStore default terminal_pty_factory must be None"
    );

    let ff = FakeFactory::default();
    let sh = ff.sessions.clone();
    install_factory(&view, vtc, &ff);
    view.update(vtc, |v, cx| {
        v.preview_open = true;
        cx.notify();
    });
    vtc.run_until_parked();
    super::draw_now(vtc);

    assert!(
        try_click(vtc, "workspace-tab-terminal"),
        "Terminal tab selector `workspace-tab-terminal` must exist and be clickable in right panel"
    );
    assert!(
        vtc.debug_bounds("workspace-tab-consoles").is_none(),
        "Consoles tab selector must be absent from right panel tab bar"
    );
    assert!(
        vtc.debug_bounds("workspace-terminal-pane").is_some(),
        "workspace-terminal-pane must render when Terminal tab active"
    );
    assert_eq!(
        sh.lock().map(|s| s.len()).unwrap_or(0),
        1,
        "explicitly opening Terminal tab must spawn exactly one PTY shell session via factory"
    );

    if let Ok(mut guard) = sh.lock() {
        if let Some(s) = guard.get_mut(0) {
            s.queue.push(TerminalEvent::Output(
                b"\x1b[32mhello-term-output\x1b[0m\r\n".to_vec(),
            ));
        }
    }
    view.update(vtc, |v, cx| v.pump_terminal_pane(cx));
    vtc.run_until_parked();
    super::draw_now(vtc);
    let plain = view.read_with(vtc, |v, _| v.terminal_pane.plain_text());
    assert!(
        plain.contains("hello-term-output"),
        "pumped PTY output must appear in terminal screen text, got {plain:?}"
    );

    view.update(vtc, |v, _| {
        v.terminal_pane.handle_key("l", Some("l"), false);
        v.terminal_pane.handle_key("s", Some("s"), false);
        v.terminal_pane.handle_key("enter", None, false);
    });
    let written = sh
        .lock()
        .map(|s| s.first().map(|x| x.written.clone()).unwrap_or_default())
        .unwrap_or_default();
    assert!(
        written.ends_with(b"ls\r"),
        "typing `l`, `s`, Enter must write exact bytes `ls\\r` to PTY port, got {written:?}"
    );
}

#[gpui::test]
fn workspace_terminal_ctrl_c_clear_copy_and_restart_drive_port(cx: &mut TestAppContext) {
    let fx = TempFixture::new("term-ops");
    let root_s = fx.canon().to_string_lossy().to_string();
    let (_store, view, vtc) = mount_with_wd(cx, Some(&root_s), ThemePalette::ClassicDark);
    let ff = FakeFactory::default();
    let sh = ff.sessions.clone();
    install_factory(&view, vtc, &ff);
    view.update(vtc, |v, cx| {
        v.preview_open = true;
        cx.notify();
    });
    vtc.run_until_parked();
    assert!(
        try_click(vtc, "workspace-tab-terminal"),
        "Terminal tab must open for Ctrl+C/Clear/Copy/Restart test"
    );

    view.update(vtc, |v, _| {
        let _ = v.terminal_pane.handle_key("c", None, true);
    });
    let last_write = sh
        .lock()
        .ok()
        .and_then(|s| s.first().and_then(|x| x.writes.last().cloned()))
        .unwrap_or_default();
    assert_eq!(
        last_write.as_slice(),
        b"\x03",
        "Ctrl+C key must write exact ETX byte \\x03 to PTY port"
    );

    if let Ok(mut guard) = sh.lock() {
        if let Some(s) = guard.get_mut(0) {
            s.queue
                .push(TerminalEvent::Output(b"line-to-copy\n".to_vec()));
        }
    }
    view.update(vtc, |v, cx| v.pump_terminal_pane(cx));
    vtc.run_until_parked();
    assert!(
        try_click(vtc, "terminal-copy-btn"),
        "terminal-copy-btn must render and be clickable"
    );
    let clip = vtc
        .update(|_, cx| cx.read_from_clipboard().and_then(|item| item.text()))
        .unwrap_or_default();
    assert!(
        clip.contains("line-to-copy"),
        "Copy button must write visible terminal text to clipboard, got clipboard {clip:?}"
    );

    assert!(
        try_click(vtc, "terminal-clear-btn"),
        "terminal-clear-btn must render and be clickable"
    );
    let cleared = view.read_with(vtc, |v, _| v.terminal_pane.plain_text());
    assert!(
        cleared.trim().is_empty(),
        "Clear button must clear visible terminal screen text, got {cleared:?}"
    );

    if let Ok(mut guard) = sh.lock() {
        if let Some(s) = guard.get_mut(0) {
            s.queue.push(TerminalEvent::Exited(5));
        }
    }
    view.update(vtc, |v, cx| v.pump_terminal_pane(cx));
    vtc.run_until_parked();
    super::draw_now(vtc);
    assert_eq!(
        view.read_with(vtc, |v, _| v.terminal_pane.exit_code()),
        Some(5),
        "Exited(5) from PTY port must surface exit code 5 in pane state"
    );
    assert!(
        vtc.debug_bounds("terminal-exit-badge").is_some(),
        "terminal-exit-badge must render when shell exited"
    );

    assert!(
        try_click(vtc, "terminal-restart-btn"),
        "terminal-restart-btn must be clickable"
    );
    assert_eq!(
        sh.lock().map(|s| s.len()).unwrap_or(0),
        2,
        "Restart must spawn a fresh PTY session via factory"
    );
    assert!(
        sh.lock()
            .ok()
            .and_then(|s| s.first().map(|x| x.terminated))
            .unwrap_or(0)
            >= 1,
        "Restart must terminate the previous PTY session before spawning a new one"
    );
    assert_eq!(
        view.read_with(vtc, |v, _| v.terminal_pane.exit_code()),
        None,
        "Restart must clear previous exit code state"
    );
}

#[gpui::test]
fn terminal_pane_never_auto_writes_commands_without_key_input(cx: &mut TestAppContext) {
    let fx = TempFixture::new("term-noauto");
    let root_s = fx.canon().to_string_lossy().to_string();
    let (_store, view, vtc) = mount_with_wd(cx, Some(&root_s), ThemePalette::ClassicDark);
    let ff = FakeFactory::default();
    let sh = ff.sessions.clone();
    install_factory(&view, vtc, &ff);
    view.update(vtc, |v, cx| {
        v.preview_open = true;
        cx.notify();
    });
    vtc.run_until_parked();
    assert!(
        try_click(vtc, "workspace-tab-terminal"),
        "Terminal tab must open to verify no auto-written commands"
    );
    view.update(vtc, |v, cx| v.pump_terminal_pane(cx));
    vtc.run_until_parked();
    let all_empty = sh
        .lock()
        .map(|s| s.iter().all(|x| x.written.is_empty()))
        .unwrap_or(false);
    assert!(
        all_empty,
        "opening terminal must NEVER auto-write preset/model command bytes into PTY without user key input"
    );
}
