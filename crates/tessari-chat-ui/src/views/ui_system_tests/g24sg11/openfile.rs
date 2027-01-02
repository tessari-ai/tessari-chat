//! Window tests for `open_file_in_panel` typed viewer routing and foreground-only guard (`T-25`).

use crate::uipanelbridge::{PanelKindTag, UiPanelCommand};
use crate::views::preview_panel::NativePreviewCommand;
use crate::views::workspace_panel::explorer::{kind_for_path, FileViewKind};
use crate::views::workspace_panel::media::{apply_player_action, FakePlayerPort, PlayerAction};
use crate::views::workspace_panel::model::PlayerState;
use crate::views::workspace_panel::model::WorkspaceTab;
use crate::views::RootView;

use super::{make_sample_files, mount_two_chats};

fn apply_cmd(
    view: &gpui::Entity<RootView>,
    vtc: &mut gpui::VisualTestContext,
    owner: &str,
    cmd: UiPanelCommand,
) -> Result<String, String> {
    let owner_owned = owner.to_string();
    view.update(vtc, |v, cx| {
        v.apply_ui_panel_command_for_chat(&owner_owned, cmd, cx)
    })
}

#[gpui::test]
fn open_file_in_panel_dispatches_typed_viewer_for_user(cx: &mut gpui::TestAppContext) {
    let (view, vtc, fg, _bg) = mount_two_chats(cx);
    let dir = make_sample_files();
    let fg_str = fg.to_string();

    let cases = [
        ("pic.png", PanelKindTag::Image, FileViewKind::Image),
        ("clip.mp4", PanelKindTag::Video, FileViewKind::Video),
        ("song.mp3", PanelKindTag::Audio, FileViewKind::Audio),
        ("page.html", PanelKindTag::Html, FileViewKind::Code),
        ("doc.pdf", PanelKindTag::Pdf, FileViewKind::Other),
        ("note.md", PanelKindTag::Markdown, FileViewKind::Code),
        ("main.rs", PanelKindTag::Code, FileViewKind::Code),
        ("plain.txt", PanelKindTag::Text, FileViewKind::Code),
        ("blob.bin", PanelKindTag::Other, FileViewKind::Other),
    ];

    for (rel, tag, expected_view_kind) in cases {
        let canon = dir.join(rel);
        let r = apply_cmd(
            &view,
            vtc,
            &fg_str,
            UiPanelCommand::OpenFile {
                path: canon.clone(),
                kind: tag,
                focus: true,
            },
        );
        assert!(
            r.is_ok(),
            "foreground open_file_in_panel must return Ok for {rel}: {r:?}"
        );
        let snap = view.read_with(vtc, |v, _| {
            (
                v.workspace_panel.selected_path.clone(),
                v.workspace_panel.tab,
                v.preview_open,
                v.workspace_panel.image_zoom,
                v.workspace_panel.player.path.clone(),
            )
        });
        assert_eq!(
            snap.0,
            Some(canon.clone()),
            "open_file_in_panel must set selected_path to opened file for {rel}"
        );
        assert_eq!(
            snap.1,
            WorkspaceTab::Files,
            "open_file_in_panel must switch tab to Files for {rel}"
        );
        assert!(
            snap.2,
            "focus=true open_file_in_panel must open preview_open panel for {rel}"
        );
        assert!(
            (snap.3 - 1.0).abs() < 0.001,
            "image_zoom must reset to 1.0 on open"
        );
        assert_eq!(
            kind_for_path(&canon),
            expected_view_kind,
            "SG-03 viewer kind_for_path must select expected typed viewer for {rel}"
        );
        if matches!(tag, PanelKindTag::Video | PanelKindTag::Audio) {
            assert_eq!(
                snap.4,
                Some(canon.clone()),
                "video/audio open must bind player path for user controls"
            );
        }
    }

    // Explicit fake media player port check (no real playback spawned).
    let mp4 = dir.join("clip.mp4");
    let mut player_state = PlayerState::default();
    let mut fake_player = FakePlayerPort::default();
    apply_player_action(
        &mut player_state,
        &mp4,
        PlayerAction::Toggle,
        &mut fake_player,
    );
    assert_eq!(
        fake_player.calls,
        vec!["play".to_string()],
        "fake player port must observe play call"
    );
    assert!(
        player_state.playing,
        "player state must mark playing after toggle"
    );

    // focus=false updates viewer state without forcing preview_open.
    let pic2 = dir.join("other.png");
    view.update(vtc, |v, _| {
        v.preview_open = false;
        v.workspace_panel.selected_path = None;
    });
    let rf = apply_cmd(
        &view,
        vtc,
        &fg_str,
        UiPanelCommand::OpenFile {
            path: pic2.clone(),
            kind: PanelKindTag::Image,
            focus: false,
        },
    );
    assert!(rf.is_ok(), "focus=false open_file_in_panel must return Ok");
    let after_focus_false = view.read_with(vtc, |v, _| {
        (v.workspace_panel.selected_path.clone(), v.preview_open)
    });
    assert_eq!(
        after_focus_false.0,
        Some(pic2),
        "focus=false must still update file viewer selection state"
    );
    assert!(
        !after_focus_false.1,
        "focus=false must not force preview_open expansion"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[gpui::test]
fn open_file_in_panel_never_hijacks_background_chat(cx: &mut gpui::TestAppContext) {
    let (view, vtc, _fg, bg) = mount_two_chats(cx);
    let dir = make_sample_files();
    let pic = dir.join("pic.png");

    view.update(vtc, |v, _| {
        v.preview_open = true;
        v.preview_next_action = Some(NativePreviewCommand::Load(
            "https://example.com/start".to_string(),
        ));
    });
    let before = view.read_with(vtc, |v, _| {
        (
            v.workspace_panel.selected_path.clone(),
            v.preview_url.clone(),
            v.preview_open,
            v.state.sidebar_collapsed,
            v.workspace_panel.player.path.clone(),
            v.preview_next_action.clone(),
        )
    });

    for bad_owner in [bg.to_string(), "nonexistent-chat-owner".to_string()] {
        let r_file = apply_cmd(
            &view,
            vtc,
            &bad_owner,
            UiPanelCommand::OpenFile {
                path: pic.clone(),
                kind: PanelKindTag::Image,
                focus: true,
            },
        );
        assert!(
            r_file.is_err(),
            "background open_file_in_panel must be refused with foreground error, got Ok for {bad_owner}"
        );
        if let Err(e) = &r_file {
            assert!(
                e.contains("foreground") && e.contains("BROWSER_FOREIGN_SESSION"),
                "background refusal must name foreground and BROWSER_FOREIGN_SESSION, got: {e}"
            );
        }
        let r_side = apply_cmd(&view, vtc, &bad_owner, UiPanelCommand::SidebarHide);
        assert!(
            r_side.is_err(),
            "background sidebar effect via bridge must also be refused"
        );

        let after = view.read_with(vtc, |v, _| {
            (
                v.workspace_panel.selected_path.clone(),
                v.preview_url.clone(),
                v.preview_open,
                v.state.sidebar_collapsed,
                v.workspace_panel.player.path.clone(),
                v.preview_next_action.clone(),
            )
        });
        assert_eq!(
            after, before,
            "background chat call must cause zero visible UI state mutation"
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}
