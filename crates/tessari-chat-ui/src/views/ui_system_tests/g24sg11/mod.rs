//! GPUI window tests for GOAL-024 SG-11 (`T-25`/`T-26`/`T-27` UI panel tools and bridge).

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use gpui::{px, size, TestAppContext, VisualTestContext};

use crate::app::NavSection;
use crate::theme::ThemePalette;
use crate::views::test_store::{self, FakeStore};
use crate::views::{ChatStore, RootView};
use tessari_chat_types::ChatId;

mod browser;
mod openfile;

pub(super) fn draw_now(vtc: &mut VisualTestContext) {
    vtc.update(|window, cx| {
        window.draw(cx).clear(cx);
    });
}

/// Mounts a `RootView` with two chats (`fg` foreground, `bg` background) on `FakeStore` (`test_store.rs` untouched).
pub(super) fn mount_two_chats(
    cx: &mut TestAppContext,
) -> (
    gpui::Entity<RootView>,
    &mut VisualTestContext,
    ChatId,
    ChatId,
) {
    let ch1 = test_store::sample_chat(2);
    let ch2 = test_store::sample_chat(3);
    let cid1 = ch1.id();
    let cid2 = ch2.id();
    let store = Arc::new(FakeStore::with_chat_and_skills(ch1.clone(), Vec::new()));
    cx.update(gpui_component::init);
    cx.update(crate::composer_keymap::init);
    let dyn_store: Arc<dyn ChatStore> = store;
    let (view, vtc) = cx.add_window_view(move |window, cx| RootView::new(dyn_store, window, cx));
    vtc.run_until_parked();
    vtc.simulate_resize(size(px(1440.0), px(960.0)));
    view.update(vtc, |v, cx| {
        v.state.chats = vec![ch1, ch2];
        v.state.current = Some(cid1);
        v.state.nav = NavSection::Chats;
        v.state.app_settings.appearance.theme_palette = ThemePalette::ClassicDark;
        cx.notify();
    });
    for _ in 0..3 {
        vtc.run_until_parked();
    }
    draw_now(vtc);
    (view, vtc, cid1, cid2)
}

/// Creates an isolated canonical temp dir with sample files of all viewer kinds.
pub(super) fn make_sample_files() -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let base = std::env::temp_dir().join(format!("sg11-ui-{}-{nanos}", std::process::id()));
    std::fs::create_dir_all(&base).expect("create ui sample dir");
    for name in [
        "pic.png",
        "other.png",
        "clip.mp4",
        "song.mp3",
        "page.html",
        "doc.pdf",
        "note.md",
        "main.rs",
        "plain.txt",
        "blob.bin",
    ] {
        std::fs::write(base.join(name), format!("sample bytes for {name}"))
            .expect("write ui sample file");
    }
    std::fs::canonicalize(&base).expect("canonicalize ui sample dir")
}

#[test]
fn ui_panel_tool_icon_stems_and_svg_present() {
    use crate::tool_icons::{icon_asset_for_tool, icon_bytes, tool_icon_bytes};
    assert_eq!(
        icon_asset_for_tool("sidebar_control"),
        "sidebar-left",
        "sidebar_control icon stem must be sidebar-left"
    );
    assert_eq!(
        icon_asset_for_tool("open_file_in_panel"),
        "image",
        "open_file_in_panel icon stem must be image"
    );
    assert_eq!(
        icon_asset_for_tool("browser_control"),
        "globe",
        "browser_control icon stem must be globe"
    );
    for (name, stem) in [
        ("sidebar_control", "sidebar-left"),
        ("open_file_in_panel", "image"),
        ("browser_control", "globe"),
    ] {
        let bytes = icon_bytes(stem);
        assert!(!bytes.is_empty(), "icon_bytes({stem}) must be non-empty");
        assert!(
            bytes.windows(4).any(|w| w == b"<svg"),
            "icon {stem} must contain <svg root"
        );
        assert_eq!(
            tool_icon_bytes(name),
            bytes,
            "tool_icon_bytes({name}) must use stem {stem}"
        );
    }
}
