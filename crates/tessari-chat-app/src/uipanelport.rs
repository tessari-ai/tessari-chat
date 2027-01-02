//! App-side adapter from infra `UiPanelEffectPort` to UI `UiPanelBridgeHandle` (`SG-11`).

use std::sync::{mpsc, Arc};
use std::time::{Duration, Instant};

use tessari_chat_infrastructure::tools::uipanel::SidebarControlAction;
use tessari_chat_infrastructure::tools::uipanel::{
    BrowserAction, PanelFileKind, UiPanelAction, UiPanelEffectPort,
};
use tessari_chat_ui::uipanelbridge::{PanelKindTag, UiPanelBridgeHandle, UiPanelCommand};

/// Default bounded wait budget for a UI panel effect reply (10 seconds).
pub const DEFAULT_UI_PANEL_TIMEOUT_MS: u64 = 10_000;

const REPLY_SLICE_MS: u64 = 50;

/// `UiPanelEffectPort` implementation bridging worker tool threads to the UI bridge inbox.
#[derive(Clone)]
pub struct AppUiPanelPort {
    bridge: Arc<UiPanelBridgeHandle>,
    timeout_ms: u64,
}

impl AppUiPanelPort {
    /// Creates port with default bounded 10s reply budget.
    pub fn new(bridge: Arc<UiPanelBridgeHandle>) -> Self {
        Self {
            bridge,
            timeout_ms: DEFAULT_UI_PANEL_TIMEOUT_MS,
        }
    }

    /// Test-only custom timeout constructor for fast deterministic timeout proof.
    #[cfg(test)]
    pub(crate) fn with_timeout_ms(bridge: Arc<UiPanelBridgeHandle>, timeout_ms: u64) -> Self {
        Self { bridge, timeout_ms }
    }
}

fn kind_to_tag(kind: PanelFileKind) -> PanelKindTag {
    match kind {
        PanelFileKind::Image => PanelKindTag::Image,
        PanelFileKind::Video => PanelKindTag::Video,
        PanelFileKind::Audio => PanelKindTag::Audio,
        PanelFileKind::Html => PanelKindTag::Html,
        PanelFileKind::Pdf => PanelKindTag::Pdf,
        PanelFileKind::Markdown => PanelKindTag::Markdown,
        PanelFileKind::Code => PanelKindTag::Code,
        PanelFileKind::Text => PanelKindTag::Text,
        PanelFileKind::Other => PanelKindTag::Other,
    }
}

fn action_to_command(action: UiPanelAction) -> UiPanelCommand {
    match action {
        UiPanelAction::Sidebar(sa) => match sa {
            SidebarControlAction::Show => UiPanelCommand::SidebarShow,
            SidebarControlAction::Hide => UiPanelCommand::SidebarHide,
            SidebarControlAction::Toggle => UiPanelCommand::SidebarToggle,
            SidebarControlAction::SetWidth(px_val) => UiPanelCommand::SidebarSetWidth(px_val),
        },
        UiPanelAction::OpenFile { path, kind, focus } => UiPanelCommand::OpenFile {
            path,
            kind: kind_to_tag(kind),
            focus,
        },
        UiPanelAction::Browser(ba) => match ba {
            BrowserAction::Navigate(url) => UiPanelCommand::BrowserNavigate(url),
            BrowserAction::Back => UiPanelCommand::BrowserBack,
            BrowserAction::Forward => UiPanelCommand::BrowserForward,
            BrowserAction::Reload => UiPanelCommand::BrowserReload,
            BrowserAction::Close => UiPanelCommand::BrowserClose,
        },
    }
}

impl UiPanelEffectPort for AppUiPanelPort {
    fn apply(&self, owner_chat_id: &str, action: UiPanelAction) -> Result<String, String> {
        let rx = self
            .bridge
            .enqueue(owner_chat_id.to_string(), action_to_command(action));
        let start = Instant::now();
        let deadline = start
            .checked_add(Duration::from_millis(self.timeout_ms))
            .ok_or_else(|| "ui panel timeout budget overflow".to_string())?;
        loop {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err(format!(
                    "ui panel bridge reply timeout after {} ms",
                    self.timeout_ms
                ));
            }
            let slice = remaining.min(Duration::from_millis(REPLY_SLICE_MS));
            match rx.recv_timeout(slice) {
                Ok(reply_result) => return reply_result,
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    return Err("ui panel bridge reply channel closed before reply".to_string());
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tessari_chat_ui::uipanelbridge::UiPanelCommand;

    #[test]
    fn uipanel_bridge_app_port_relays_replies_and_times_out_cleanly() {
        let bridge = UiPanelBridgeHandle::shared();
        let port = AppUiPanelPort::with_timeout_ms(bridge.clone(), 2_000);

        let worker_port = port.clone();
        let handle = std::thread::spawn(move || {
            worker_port.apply(
                "chat-root-1",
                UiPanelAction::Browser(BrowserAction::Navigate(
                    "https://example.com/docs".to_string(),
                )),
            )
        });

        let deadline = Instant::now() + Duration::from_secs(2);
        let mut items = bridge.drain_items();
        while items.is_empty() && Instant::now() < deadline {
            std::thread::park_timeout(Duration::from_millis(2));
            items = bridge.drain_items();
        }
        assert_eq!(
            items.len(),
            1,
            "AppUiPanelPort must enqueue exactly one UI panel bridge item for a worker call"
        );
        let item = items.into_iter().next().expect("one item");
        assert_eq!(
            item.owner_chat_id, "chat-root-1",
            "bridge item must carry caller owner_chat_id"
        );
        assert_eq!(
            item.command,
            UiPanelCommand::BrowserNavigate("https://example.com/docs".to_string()),
            "Browser Navigate action must map to UiPanelCommand::BrowserNavigate"
        );
        item.reply
            .send(Ok("ui-nav-done".to_string()))
            .expect("send reply");
        let worker_res = handle.join().expect("worker must join cleanly");
        assert_eq!(
            worker_res,
            Ok("ui-nav-done".to_string()),
            "port must relay real UI Ok reply"
        );

        let file_port = port.clone();
        let file_path = std::path::PathBuf::from("/tmp/example-clip.mp4");
        let expected_path = file_path.clone();
        let file_handle = std::thread::spawn(move || {
            file_port.apply(
                "chat-root-1",
                UiPanelAction::OpenFile {
                    path: expected_path,
                    kind: PanelFileKind::Video,
                    focus: false,
                },
            )
        });
        let mut items2 = Vec::new();
        let deadline2 = Instant::now() + Duration::from_secs(2);
        while items2.is_empty() && Instant::now() < deadline2 {
            std::thread::park_timeout(Duration::from_millis(2));
            items2 = bridge.drain_items();
        }
        assert_eq!(items2.len(), 1, "second call must enqueue one item");
        let item2 = items2.into_iter().next().expect("item2");
        assert_eq!(
            item2.command,
            UiPanelCommand::OpenFile {
                path: file_path,
                kind: PanelKindTag::Video,
                focus: false,
            },
            "infra Video kind and focus=false must map explicitly to UI PanelKindTag::Video and focus=false"
        );
        item2.reply.send(Ok("file-ok".to_string())).expect("reply2");
        assert_eq!(
            file_handle.join().expect("join2"),
            Ok("file-ok".to_string())
        );

        let err_port = port.clone();
        let err_handle = std::thread::spawn(move || {
            err_port.apply("chat-root-1", UiPanelAction::Browser(BrowserAction::Close))
        });
        let mut items3 = Vec::new();
        let deadline3 = Instant::now() + Duration::from_secs(2);
        while items3.is_empty() && Instant::now() < deadline3 {
            std::thread::park_timeout(Duration::from_millis(2));
            items3 = bridge.drain_items();
        }
        assert_eq!(items3.len(), 1, "close call must enqueue item");
        let item3 = items3.into_iter().next().expect("item3");
        assert_eq!(
            item3.command,
            UiPanelCommand::BrowserClose,
            "Close maps to BrowserClose"
        );
        item3
            .reply
            .send(Err("ui refusal reason".to_string()))
            .expect("reply3");
        assert_eq!(
            err_handle.join().expect("join3"),
            Err("ui refusal reason".to_string()),
            "port must propagate real UI Err refusal"
        );

        let short_port = AppUiPanelPort::with_timeout_ms(bridge.clone(), 120);
        let start = Instant::now();
        let timed = short_port.apply("chat-root-1", UiPanelAction::Browser(BrowserAction::Back));
        assert!(
            matches!(&timed, Err(e) if e.to_ascii_lowercase().contains("timeout")),
            "unanswered UI bridge call must fail with named timeout error: {timed:?}"
        );
        assert!(
            start.elapsed() < Duration::from_secs(3),
            "timeout budget must bound total worker wait"
        );
        let _ = bridge.drain_items();
    }
}
