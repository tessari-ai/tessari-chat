//! Typed UI panel effect bridge between worker tool ports and `RootView` (`C18`–`C20`, `SG-11`).
//!
//! Pure UI crate module: zero infrastructure imports. Commands cross via queue + wake channel and
//! are applied only on the GPUI UI thread with a state-level foreground guard before any mutation.

mod apply;

use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::{mpsc, Arc, Mutex, MutexGuard};

use futures::channel::mpsc as fmpsc;

/// UI-side typed file kind tag (mapped explicitly from infra `PanelFileKind` in the app adapter).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PanelKindTag {
    /// Image viewer.
    Image,
    /// Video player controls.
    Video,
    /// Audio player controls.
    Audio,
    /// HTML source/document.
    Html,
    /// PDF file details/viewer routing.
    Pdf,
    /// Markdown document.
    Markdown,
    /// Syntax-highlighted code.
    Code,
    /// Plain text.
    Text,
    /// Generic bounded file details fallback.
    Other,
}

/// Typed visible-panel command applied on `RootView` for one root chat owner.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UiPanelCommand {
    /// Expand left sidebar.
    SidebarShow,
    /// Collapse left sidebar.
    SidebarHide,
    /// Toggle left sidebar.
    SidebarToggle,
    /// Set left sidebar width in logical pixels.
    SidebarSetWidth(u16),
    /// Open workspace file in right panel.
    OpenFile {
        /// Canonical file path.
        path: PathBuf,
        /// Typed file kind tag.
        kind: PanelKindTag,
        /// Focus/expand panel flag.
        focus: bool,
    },
    /// Navigate embedded preview browser to URL (normalized via `normalize_preview_url` in UI).
    BrowserNavigate(String),
    /// Browser history back.
    BrowserBack,
    /// Browser history forward.
    BrowserForward,
    /// Browser reload.
    BrowserReload,
    /// Hide preview panel without deleting files.
    BrowserClose,
}

/// One enqueued bridge item carrying owner, command and reply channel.
#[derive(Debug)]
pub struct UiPanelBridgeItem {
    /// Root chat owner string.
    pub owner_chat_id: String,
    /// Typed command.
    pub command: UiPanelCommand,
    /// Reply sender for worker caller.
    pub reply: mpsc::Sender<Result<String, String>>,
}

/// Shared nonblocking inbox + bounded cap-1 coalescing wake handle for model UI panel tool effects.
#[derive(Debug)]
pub struct UiPanelBridgeHandle {
    inbox: Mutex<VecDeque<UiPanelBridgeItem>>,
    wake_tx: Mutex<fmpsc::Sender<()>>,
    wake_rx: Mutex<Option<fmpsc::Receiver<()>>>,
}

impl UiPanelBridgeHandle {
    /// Creates bridge handle value with its single wake receiver ready to take once.
    pub fn new() -> Self {
        let (wake_tx, wake_rx) = fmpsc::channel(1);
        Self {
            inbox: Mutex::new(VecDeque::new()),
            wake_tx: Mutex::new(wake_tx),
            wake_rx: Mutex::new(Some(wake_rx)),
        }
    }

    /// Creates a shared `Arc` bridge handle.
    pub fn shared() -> Arc<Self> {
        Arc::new(Self::new())
    }

    fn lock_inbox(&self) -> MutexGuard<'_, VecDeque<UiPanelBridgeItem>> {
        self.inbox
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Nonblocking enqueue (short mutex push, then bounded cap-1 nonblocking wake). Returns reply receiver.
    pub fn enqueue(
        &self,
        owner_chat_id: impl Into<String>,
        command: UiPanelCommand,
    ) -> mpsc::Receiver<Result<String, String>> {
        let (tx, rx) = mpsc::channel();
        {
            let mut guard = self.lock_inbox();
            guard.push_back(UiPanelBridgeItem {
                owner_chat_id: owner_chat_id.into(),
                command,
                reply: tx,
            });
        }
        {
            let mut wtx = self
                .wake_tx
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let _ = wtx.try_send(());
        }
        rx
    }

    /// Swap-drains all currently queued items and releases the inbox lock before applying them.
    pub fn drain_items(&self) -> Vec<UiPanelBridgeItem> {
        let mut guard = self.lock_inbox();
        guard.drain(..).collect()
    }

    /// Takes the wake receiver exactly once for the `RootView` wake task.
    pub fn take_wake_receiver(&self) -> Option<fmpsc::Receiver<()>> {
        self.lock_wake().take()
    }

    fn lock_wake(&self) -> MutexGuard<'_, Option<fmpsc::Receiver<()>>> {
        self.wake_rx
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

impl Default for UiPanelBridgeHandle {
    fn default() -> Self {
        Self::new()
    }
}

const FOREIGN_CHAT_MSG: &str =
    "ui panel refused: source chat is not the foreground chat (BROWSER_FOREIGN_SESSION)";
