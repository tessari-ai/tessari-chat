//! Typed UI panel effect port and action/value types (`C18`–`C20`).

use std::path::{Path, PathBuf};
use std::sync::Arc;

use super::browser::BrowserAction;
use super::sidebar::SidebarControlAction;

/// Error returned when no UI panel port is bound (`None`, fail-closed).
pub const UI_PANEL_UNAVAILABLE_MSG: &str = "ui panel unavailable in this execution context";

/// Classified workspace file kind for typed right-panel viewer routing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PanelFileKind {
    /// Image file.
    Image,
    /// Video file.
    Video,
    /// Audio file.
    Audio,
    /// HTML document (`html`/`htm`).
    Html,
    /// PDF document.
    Pdf,
    /// Markdown document.
    Markdown,
    /// Source code file.
    Code,
    /// Plain text file.
    Text,
    /// Fallback bounded file details view.
    Other,
}

impl PanelFileKind {
    /// Stable lowercase tag for status/log labels.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Image => "image",
            Self::Video => "video",
            Self::Audio => "audio",
            Self::Html => "html",
            Self::Pdf => "pdf",
            Self::Markdown => "markdown",
            Self::Code => "code",
            Self::Text => "text",
            Self::Other => "other",
        }
    }

    /// Maps file extension (case-insensitive) to a typed panel file kind.
    pub fn from_path(path: &Path) -> Self {
        let ext = path
            .extension()
            .map(|s| s.to_string_lossy().to_ascii_lowercase())
            .unwrap_or_default();
        match ext.as_str() {
            "png" | "jpg" | "jpeg" | "webp" | "gif" | "bmp" | "ico" | "tif" | "tiff" => Self::Image,
            "mp4" | "mov" | "m4v" | "webm" | "avi" | "mkv" => Self::Video,
            "mp3" | "wav" | "m4a" | "ogg" | "flac" | "aac" => Self::Audio,
            "html" | "htm" => Self::Html,
            "pdf" => Self::Pdf,
            "md" | "markdown" => Self::Markdown,
            "txt" => Self::Text,
            "rs" | "py" | "toml" | "json" | "js" | "jsx" | "ts" | "tsx" | "css" | "sh" | "c"
            | "cpp" | "h" | "hpp" | "go" | "java" | "rb" | "swift" | "kt" | "yml" | "yaml"
            | "xml" | "sql" | "zig" | "lua" | "m" | "mm" => Self::Code,
            _ => Self::Other,
        }
    }
}

/// Typed side-effect intent for the user's visible UI panel.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UiPanelAction {
    /// Left sidebar visibility/width action.
    Sidebar(SidebarControlAction),
    /// Open file in right panel (`focus` requests visible expansion).
    OpenFile {
        /// Canonical regular file path.
        path: PathBuf,
        /// Typed viewer kind.
        kind: PanelFileKind,
        /// Whether to open/expand visible panel.
        focus: bool,
    },
    /// Embedded browser panel action.
    Browser(BrowserAction),
}

/// Object-safe port applying typed UI panel effects for a specific root chat owner.
pub trait UiPanelEffectPort: Send + Sync {
    /// Applies `action` on behalf of `owner_chat_id` (state-level foreground guard lives at the consumer).
    fn apply(&self, owner_chat_id: &str, action: UiPanelAction) -> Result<String, String>;
}

/// Shared dynamic port handle stored on session contexts.
pub type SharedUiPanelPort = Arc<dyn UiPanelEffectPort>;

/// Dispatches `action` to `port` or fails closed when `port` is `None`.
pub fn dispatch_port(
    port: Option<&SharedUiPanelPort>,
    owner_chat_id: &str,
    action: UiPanelAction,
) -> Result<String, String> {
    match port {
        Some(p) => p.apply(owner_chat_id, action),
        None => Err(UI_PANEL_UNAVAILABLE_MSG.to_string()),
    }
}

/// Truncates `text` to at most `max_bytes` UTF-8 bytes on a character boundary.
pub(crate) fn bound_utf8(text: &str, max_bytes: usize) -> String {
    if text.len() <= max_bytes {
        return text.to_string();
    }
    let mut end = 0usize;
    for (idx, ch) in text.char_indices() {
        let next = idx.saturating_add(ch.len_utf8());
        if next > max_bytes {
            break;
        }
        end = next;
    }
    text.get(..end).unwrap_or("").to_string()
}
