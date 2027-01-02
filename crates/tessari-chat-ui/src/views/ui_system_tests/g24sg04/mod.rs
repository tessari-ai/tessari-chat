//! GPUI window tests for GOAL-024 SG-04 (`T-10` attachment type icons/previews and click intent).

use std::path::PathBuf;

use gpui::{px, size, TestAppContext, VisualTestContext};
use tessari_chat_core::chats::ChatMessage;

use crate::app::{Message, NavSection};
use crate::views::test_store::{self, FakeStore};
use crate::views::RootView;
use std::sync::Arc;

mod chips;

pub(super) const CHIP_FILES: &[&str] =
    &["pic.png", "notes.txt", "doc.pdf", "bundle.zip", "main.rs"];

const TINY_PNG: &[u8] = include_bytes!("../../image_preview/tiny_png_fixture.bytes");

pub(super) fn draw_now(vtc: &mut VisualTestContext) {
    vtc.update(|window, cx| {
        window.draw(cx).clear(cx);
    });
}

pub(super) fn click_selector(vtc: &mut VisualTestContext, selector: &str) -> bool {
    let Some(b) = vtc.debug_bounds(Box::leak(selector.to_string().into_boxed_str())) else {
        return false;
    };
    vtc.simulate_click(b.center(), gpui::Modifiers::default());
    vtc.run_until_parked();
    draw_now(vtc);
    true
}

/// Creates canonical temp sample files and mounts `RootView` with a sent user message attaching all 5.
pub(super) fn mount_chip_message(
    cx: &mut TestAppContext,
) -> (
    gpui::Entity<RootView>,
    &mut VisualTestContext,
    PathBuf,
    tessari_chat_types::MessageId,
) {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let raw_dir = std::env::temp_dir().join(format!("sg04-chip-ui-{}-{nanos}", std::process::id()));
    std::fs::create_dir_all(&raw_dir).expect("create chip fixture dir");
    std::fs::write(raw_dir.join("pic.png"), TINY_PNG).expect("write png bytes");
    for name in &CHIP_FILES[1..] {
        std::fs::write(raw_dir.join(name), format!("fixture content for {name}"))
            .expect("write sample file");
    }
    let dir = std::fs::canonicalize(&raw_dir).expect("canonicalize fixture dir");
    let paths: Vec<String> = CHIP_FILES
        .iter()
        .map(|name| dir.join(name).to_string_lossy().into_owned())
        .collect();

    let mut base = test_store::sample_chat(2);
    let now = std::time::SystemTime::now();
    let user_msg = ChatMessage::new(
        tessari_chat_types::MessageId::new(),
        base.id(),
        tessari_chat_core::chats::Role::User,
        "Review attached files".to_string(),
        now,
    )
    .expect("chat message")
    .with_attachments(paths);
    let msg_id = user_msg.id();
    base.append(user_msg, now);

    cx.update(gpui_component::init);
    cx.update(crate::composer_keymap::init);
    let store = Arc::new(FakeStore {
        chats: vec![base.clone()],
        ..Default::default()
    });
    let store_dyn: Arc<dyn crate::views::ChatStore> = store;
    let (view, vtc) = cx.add_window_view(move |window, cx| RootView::new(store_dyn, window, cx));
    vtc.run_until_parked();
    vtc.simulate_resize(size(px(1440.0), px(1000.0)));
    let chat_id = base.id();
    view.update(vtc, |v, cx| {
        v.dispatch(Message::Nav(NavSection::Chats), cx);
        v.dispatch(Message::ChatsLoaded(vec![base.clone()]), cx);
        v.dispatch(Message::SelectChat(chat_id), cx);
        cx.notify();
    });
    for _ in 0..3 {
        vtc.run_until_parked();
    }
    draw_now(vtc);
    draw_now(vtc);
    (view, vtc, dir, msg_id)
}
