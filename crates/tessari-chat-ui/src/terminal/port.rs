//! Typed ports between UI terminal pane and PTY backend.

use std::path::Path;

/// Event emitted by a terminal PTY session port.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TerminalEvent {
    /// Raw output bytes from PTY master.
    Output(Vec<u8>),
    /// Shell exited and was reaped with exit code.
    Exited(i32),
}

/// One live PTY session handle owned by the UI terminal pane (`Send` for UI ownership).
pub trait TerminalPty: Send {
    /// Writes exact input bytes to PTY master (never shell-interpolated by port).
    fn write_input(&mut self, data: &[u8]) -> Result<(), String>;
    /// Resizes PTY window columns and rows.
    fn resize(&mut self, cols: u16, rows: u16) -> Result<(), String>;
    /// Non-blocking drain of queued terminal events.
    fn drain_events(&mut self) -> Vec<TerminalEvent>;
    /// Terminates child session cleanly (no zombie processes).
    fn terminate(&mut self);
    /// Takes event-driven wake channel receiver once so UI wakes on output without polling.
    fn take_wake_receiver(&mut self) -> Option<futures::channel::mpsc::Receiver<()>> {
        None
    }
}

/// Factory spawning PTY sessions for a given working directory and size.
pub trait TerminalFactory: Send + Sync {
    /// Spawns one PTY session in `cwd` with `(cols, rows)`.
    fn spawn(&self, cwd: &Path, cols: u16, rows: u16) -> Result<Box<dyn TerminalPty>, String>;
}
