//! End-to-end `execute_tool_session` UI panel port lineage and fail-closed tests (`T-27`).

use std::path::PathBuf;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{SystemTime, UNIX_EPOCH};

use super::browser::{BrowserAction, BROWSER_UNTRUSTED_NOTE};
use super::port::{UiPanelAction, UiPanelEffectPort, UI_PANEL_UNAVAILABLE_MSG};
use super::sidebar::SidebarControlAction;
use crate::tools::{execute_tool_session, ToolSessionContext};

#[derive(Default)]
struct ForegroundFakePort {
    fg_chat: String,
    applied: Mutex<Vec<(String, UiPanelAction)>>,
}

impl ForegroundFakePort {
    fn applied(&self) -> Vec<(String, UiPanelAction)> {
        self.guard().clone()
    }

    fn guard(&self) -> MutexGuard<'_, Vec<(String, UiPanelAction)>> {
        self.applied
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

impl UiPanelEffectPort for ForegroundFakePort {
    fn apply(&self, owner_chat_id: &str, action: UiPanelAction) -> Result<String, String> {
        if owner_chat_id != self.fg_chat {
            return Err(format!(
                "refused: source chat is not the foreground chat (BROWSER_FOREIGN_SESSION): {owner_chat_id}"
            ));
        }
        self.guard().push((owner_chat_id.to_string(), action));
        Ok("fg-ui-applied".to_string())
    }
}

fn run_session<'a>(
    name: &str,
    args: &str,
    wd: &str,
    ctx_owner: Option<&'a str>,
    ui_owner: Option<&'a str>,
    port: Option<super::port::SharedUiPanelPort>,
) -> Result<String, String> {
    let goal_store = crate::tools::shared_goal_store();
    let tctx = ToolSessionContext {
        owner: ctx_owner,
        ui_panel_port: port,
        ui_owner_chat_id: ui_owner,
        image_route: None,
        goal_authority: crate::tools::GoalAuthority::DirectHuman,
        goal_store,
        cancel: None,
    };
    execute_tool_session(name, args, Some(wd), &[], &tctx).result
}

#[test]
fn ui_panel_tools_execute_via_tool_session_port_for_foreground_and_refuse_background() {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let wd_buf = std::env::temp_dir().join(format!("sg11-exec-{}-{nanos}", std::process::id()));
    std::fs::create_dir_all(&wd_buf).expect("create exec temp dir");
    std::fs::write(wd_buf.join("a.png"), b"png-bytes").expect("write a.png");
    let wd_canon = std::fs::canonicalize(&wd_buf).expect("canon wd");
    let wd = wd_canon.display().to_string();

    let none_fg = run_session(
        "open_file_in_panel",
        r#"{"path":"a.png"}"#,
        &wd,
        Some("fg-chat"),
        Some("fg-chat"),
        None,
    );
    match none_fg {
        Err(e) => assert_eq!(
            e, UI_PANEL_UNAVAILABLE_MSG,
            "fail-closed error must equal UI_PANEL_UNAVAILABLE_MSG"
        ),
        Ok(v) => panic!(
            "headless None port must fail closed with ui panel unavailable message, got Ok({v})"
        ),
    }

    let fake = Arc::new(ForegroundFakePort {
        fg_chat: "fg-chat".to_string(),
        applied: Mutex::new(Vec::new()),
    });
    let port: super::port::SharedUiPanelPort = fake.clone();

    let r1 = run_session(
        "open_file_in_panel",
        r#"{"path":"a.png"}"#,
        &wd,
        Some("fg-chat"),
        Some("fg-chat"),
        Some(port.clone()),
    );
    assert!(
        r1.is_ok(),
        "foreground open_file_in_panel must return Ok: {r1:?}"
    );
    let r2 = run_session(
        "browser_control",
        r#"{"action":"navigate","url":"https://example.com/docs"}"#,
        &wd,
        Some("fg-chat"),
        Some("fg-chat"),
        Some(port.clone()),
    );
    assert!(
        r2.is_ok(),
        "foreground browser_control navigate must return Ok: {r2:?}"
    );
    assert!(
        r2.unwrap_or_default().contains(BROWSER_UNTRUSTED_NOTE),
        "browser output via session must carry untrusted note"
    );
    let r3 = run_session(
        "sidebar_control",
        r#"{"action":"show"}"#,
        &wd,
        Some("fg-chat"),
        Some("fg-chat"),
        Some(port.clone()),
    );
    assert!(
        r3.is_ok(),
        "foreground sidebar_control must return Ok: {r3:?}"
    );

    // Child job owner differs from root chat owner; explicit ui_owner_chat_id carries root chat id (RU4).
    let c1 = run_session(
        "browser_control",
        r#"{"action":"reload"}"#,
        &wd,
        Some("job-owner-777"),
        Some("fg-chat"),
        Some(port.clone()),
    );
    assert!(
        c1.is_ok(),
        "child of foreground root chat must be allowed via ui_owner_chat_id: {c1:?}"
    );
    assert!(
        c1.unwrap_or_default()
            .contains("history state not read back"),
        "child reload output must carry history state not read back"
    );

    // Fallback when ui_owner_chat_id is None uses ctx.owner.
    let fb = run_session(
        "sidebar_control",
        r#"{"action":"toggle"}"#,
        &wd,
        Some("fg-chat"),
        None,
        Some(port.clone()),
    );
    assert!(
        fb.is_ok(),
        "ui_owner_chat_id None must fall back to ctx.owner: {fb:?}"
    );

    let bg = run_session(
        "browser_control",
        r#"{"action":"navigate","url":"https://example.com"}"#,
        &wd,
        Some("bg-chat"),
        Some("bg-chat"),
        Some(port),
    );
    match bg {
        Err(e) => assert!(
            e.contains("foreground"),
            "background chat refusal must name foreground, got: {e}"
        ),
        Ok(v) => panic!("background chat must be refused by foreground guard, got Ok({v})"),
    }

    let applied = fake.applied();
    assert_eq!(
        applied.len(),
        5,
        "exactly 5 allowed actions must apply (3 fg + child reload + owner fallback), got {}",
        applied.len()
    );
    for (owner, _) in &applied {
        assert_eq!(
            owner, "fg-chat",
            "only fg-chat actions may apply, got owner {owner}"
        );
    }
    assert_eq!(
        applied[0].1,
        UiPanelAction::OpenFile {
            path: PathBuf::from(&wd).join("a.png"),
            kind: super::port::PanelFileKind::Image,
            focus: true,
        },
        "first session OpenFile action must carry canonical path and Image kind"
    );
    assert_eq!(
        applied[1].1,
        UiPanelAction::Browser(BrowserAction::Navigate(
            "https://example.com/docs".to_string()
        )),
        "second session action must be Browser Navigate"
    );
    assert_eq!(
        applied[2].1,
        UiPanelAction::Sidebar(SidebarControlAction::Show),
        "third session action must be Sidebar Show"
    );
    assert!(
        applied
            .iter()
            .any(|(_, a)| *a == UiPanelAction::Browser(BrowserAction::Reload)),
        "reload action recorded"
    );

    let _ = std::fs::remove_dir_all(&wd_buf);
}
