//! Bridge from infrastructure `PtyProcess` to UI terminal ports.

use std::path::Path;

use futures::channel::mpsc::Receiver;
use tessari_chat_infrastructure::pty::{PtyEvent, PtyProcess};
use tessari_chat_ui::terminal::port::{TerminalEvent, TerminalFactory, TerminalPty};

pub(crate) struct InfraTerminalFactory;

struct InfraTerminalPty {
    inner: PtyProcess,
    wake_rx: Option<Receiver<()>>,
}

impl TerminalPty for InfraTerminalPty {
    fn write_input(&mut self, data: &[u8]) -> Result<(), String> {
        self.inner.write_bytes(data).map_err(|e| e.to_string())
    }
    fn resize(&mut self, cols: u16, rows: u16) -> Result<(), String> {
        self.inner.resize(cols, rows).map_err(|e| e.to_string())
    }
    fn drain_events(&mut self) -> Vec<TerminalEvent> {
        self.inner
            .drain_events()
            .into_iter()
            .map(|ev| match ev {
                PtyEvent::Output(b) => TerminalEvent::Output(b),
                PtyEvent::Exited(c) => TerminalEvent::Exited(c),
            })
            .collect()
    }
    fn terminate(&mut self) {
        self.inner.terminate();
    }
    fn take_wake_receiver(&mut self) -> Option<Receiver<()>> {
        self.wake_rx.take()
    }
}

impl TerminalFactory for InfraTerminalFactory {
    fn spawn(&self, cwd: &Path, cols: u16, rows: u16) -> Result<Box<dyn TerminalPty>, String> {
        let mut inner = PtyProcess::spawn_default(cwd, cols, rows).map_err(|e| e.to_string())?;
        let wake_rx = inner.take_wake_receiver();
        Ok(Box::new(InfraTerminalPty { inner, wake_rx }))
    }
}

#[cfg(test)]
mod tests;
