//! Window tests for image thumbnails in sent user messages and click-to-enlarge preview.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::SystemTime;

use gpui::{point, px, size, Modifiers, TestAppContext, VisualTestContext};
use tessari_chat_core::chats::ChatMessage;

use crate::app::{Message, NavSection};
use crate::views::root::RootView;
use crate::views::test_store::{sample_chat, FakeStore};

const TINY_PNG: &[u8] = include_bytes!("tiny_png_fixture.bytes");

fn draw_now(vtc: &mut VisualTestContext) {
    vtc.update(|window, cx| {
        window.draw(cx).clear(cx);
    });
}

fn click_pos(vtc: &mut VisualTestContext, pos: gpui::Point<gpui::Pixels>, expect_render: bool) {
    vtc.simulate_click(pos, Modifiers::default());
    vtc.run_until_parked();
    if expect_render {
        draw_now(vtc);
    }
}

fn click_selector(vtc: &mut VisualTestContext, selector: &str) {
    let b = vtc
        .debug_bounds(Box::leak(selector.to_string().into_boxed_str()))
        .unwrap_or_else(|| panic!("missing debug bounds for {selector}"));
    click_pos(vtc, b.center(), true);
}

fn has_sel(vtc: &mut VisualTestContext, selector: &str) -> bool {
    vtc.debug_bounds(Box::leak(selector.to_string().into_boxed_str()))
        .is_some()
}

fn mount_chat_with_png(
    cx: &mut TestAppContext,
) -> (
    gpui::Entity<RootView>,
    &mut VisualTestContext,
    PathBuf,
    tessari_chat_types::MessageId,
) {
    cx.update(gpui_component::init);
    let png_path = std::env::temp_dir().join(format!(
        "tessari-ui-thumb-test-{}-{}.png",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));
    std::fs::write(&png_path, TINY_PNG).unwrap_or_else(|e| panic!("write png fixture: {e}"));

    let mut base = sample_chat(2);
    let now = SystemTime::now();
    let user_msg = ChatMessage::new(
        tessari_chat_types::MessageId::new(),
        base.id(),
        tessari_chat_core::chats::Role::User,
        "Check this picture".to_string(),
        now,
    )
    .unwrap_or_else(|e| panic!("chat message: {e}"))
    .with_attachments(vec![png_path.to_string_lossy().into_owned()]);
    let msg_id = user_msg.id();
    base.append(user_msg, now);

    let store = Arc::new(FakeStore {
        chats: vec![base.clone()],
        ..Default::default()
    });
    let (view, vtc) = cx.add_window_view(move |window, cx| RootView::new(store, window, cx));
    vtc.run_until_parked();
    vtc.simulate_resize(size(px(1400.0), px(1000.0)));
    let chat_id = base.id();
    view.update(vtc, |v, cx| {
        v.dispatch(Message::Nav(NavSection::Chats), cx);
        v.dispatch(Message::ChatsLoaded(vec![base.clone()]), cx);
        v.dispatch(Message::SelectChat(chat_id), cx);
        cx.notify();
    });
    vtc.run_until_parked();
    draw_now(vtc);
    draw_now(vtc);
    (view, vtc, png_path, msg_id)
}

#[test]
fn local_image_source_is_filesystem_path_not_embedded_asset() {
    let source = super::local_image_source("/Users/boogvar/Downloads/IMG_1955.PNG");
    assert!(
        matches!(source, gpui::ImageSource::Resource(gpui::Resource::Path(_))),
        "local path string must map to Resource::Path, not Embedded/Uri"
    );
}

#[gpui::test]
fn sent_image_thumbnail_shows_and_click_enlarges_without_collapsing_message(
    cx: &mut TestAppContext,
) {
    let (view, vtc, png_path, msg_id) = mount_chat_with_png(cx);
    let thumb_sel = format!("msg-image-thumb-{msg_id}-0");
    let tb = vtc
        .debug_bounds(Box::leak(thumb_sel.clone().into_boxed_str()))
        .unwrap_or_else(|| {
            panic!("thumbnail {thumb_sel} rendered inside sent user message bubble")
        });
    assert!(
        f32::from(tb.size.width) >= 180.0 && f32::from(tb.size.height) >= 120.0,
        "thumbnail has visible bounded size, got {}x{}",
        f32::from(tb.size.width),
        f32::from(tb.size.height)
    );
    assert!(
        !has_sel(vtc, "image-preview-panel"),
        "enlarged preview closed before click"
    );

    click_selector(vtc, &thumb_sel);
    assert!(
        has_sel(vtc, "image-preview-panel"),
        "clicking message image opens enlarged preview modal"
    );
    assert!(
        !view.read_with(vtc, |v, _| v.state.collapsed_messages.contains(&msg_id)),
        "clicking image must NOT collapse the message bubble (image stays visible underneath)"
    );
    let lb = vtc
        .debug_bounds("image-preview-large")
        .unwrap_or_else(|| panic!("large preview image box rendered"));
    assert!(
        f32::from(lb.size.width) >= f32::from(tb.size.width)
            && f32::from(lb.size.height) > f32::from(tb.size.height),
        "enlarged preview image box larger than thumbnail ({}x{} vs {}x{})",
        f32::from(lb.size.width),
        f32::from(lb.size.height),
        f32::from(tb.size.width),
        f32::from(tb.size.height)
    );

    click_selector(vtc, "image-preview-close");
    assert!(
        !has_sel(vtc, "image-preview-panel"),
        "close X dismisses enlarged image preview"
    );

    click_selector(vtc, &thumb_sel);
    assert!(
        has_sel(vtc, "image-preview-panel"),
        "reopens on second click"
    );
    click_pos(vtc, point(px(8.0), px(8.0)), true);
    assert!(
        !has_sel(vtc, "image-preview-panel"),
        "clicking backdrop outside modal panel dismisses enlarged preview"
    );
    assert!(
        !view.read_with(vtc, |v, _| v.state.collapsed_messages.contains(&msg_id)),
        "message remains expanded after lightbox interactions"
    );

    let _ = std::fs::remove_file(png_path);
}

#[test]
fn image_preview_helpers_extension_and_bounds() {
    assert!(super::is_image_path("/tmp/IMG_1955.PNG"));
    assert!(super::is_image_path("/tmp/a.jpeg"));
    assert!(!super::is_image_path("/tmp/notes.txt"));
    let (w, h) = super::image_preview_box_size(1400.0, 1000.0);
    assert!(w > super::THUMB_W * 2.0 && h > super::THUMB_H);
    let (sw, sh) = super::image_preview_box_size(300.0, 200.0);
    assert!((0.0..=300.0).contains(&sw) && (0.0..=200.0).contains(&sh));
}
