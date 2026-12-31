//! Headless `RootView` window tests for sidebar chat row hover marquee.

use std::sync::Arc;
use std::time::{Duration, SystemTime};

use gpui::{point, px, size, Bounds, Modifiers, Pixels, TestAppContext, VisualTestContext};
use tessari_chat_types::ChatId;

use crate::app::{Message, NavSection};
use crate::views::test_store::FakeStore;
use crate::views::RootView;

fn draw_now(vtc: &mut VisualTestContext) {
    vtc.update(|window, cx| {
        window.draw(cx).clear(cx);
    });
}

fn sel_s(text: &str) -> &'static str {
    Box::leak(text.to_string().into_boxed_str())
}

fn bounds_of(vtc: &mut VisualTestContext, selector: &str) -> Bounds<Pixels> {
    let name = sel_s(selector);
    vtc.debug_bounds(name)
        .unwrap_or_else(|| panic!("expected debug selector {selector} rendered"))
}

fn mount_sidebar(
    cx: &mut TestAppContext,
    chats: Vec<tessari_chat_core::chats::Chat>,
) -> (gpui::Entity<RootView>, &mut VisualTestContext) {
    cx.update(gpui_component::init);
    let store = Arc::new(FakeStore {
        chats: chats.clone(),
        ..Default::default()
    });
    let (view, vtc) = cx.add_window_view(move |window, cx| RootView::new(store, window, cx));
    vtc.run_until_parked();
    view.update(vtc, |v, cx| {
        v.dispatch(Message::Nav(NavSection::Chats), cx);
        v.dispatch(Message::ChatsLoaded(chats), cx);
    });
    vtc.simulate_resize(size(px(1280.0), px(1000.0)));
    vtc.run_until_parked();
    draw_now(vtc);
    (view, vtc)
}

fn make_chat(title: &str, working_dir: Option<&str>) -> tessari_chat_core::chats::Chat {
    let now = SystemTime::now();
    tessari_chat_core::chats::Chat::from_parts(
        ChatId::new(),
        title.to_string(),
        now,
        now,
        Vec::new(),
        None,
        working_dir.map(str::to_string),
    )
}

fn move_mouse(vtc: &mut VisualTestContext, position: gpui::Point<Pixels>) {
    vtc.simulate_mouse_move(position, None::<gpui::MouseButton>, Modifiers::default());
    vtc.run_until_parked();
    draw_now(vtc);
}

fn advance_ms(vtc: &mut VisualTestContext, ms: u64) {
    let executor = vtc.update(|_window, app_cx| app_cx.background_executor().clone());
    executor.advance_clock(Duration::from_millis(ms));
    vtc.run_until_parked();
    draw_now(vtc);
}

#[gpui::test]
fn sidebar_marquee_window_hover_advances_offset_without_row_or_sibling_shift(
    cx: &mut TestAppContext,
) {
    let long_title =
        "Quarterly architecture review for the distributed inference runtime and sidebar overflow behavior verification";
    let chat = make_chat(long_title, Some("/tmp/project-alpha"));
    let id = chat.id();
    let (view, vtc) = mount_sidebar(cx, vec![chat]);
    let row_b0 = bounds_of(vtc, &format!("chat-{id}"));
    let age_b0 = bounds_of(vtc, &format!("chat-age-{id}"));
    let ren_b0 = bounds_of(vtc, &format!("chat-rename-{id}"));
    let del_b0 = bounds_of(vtc, &format!("chat-del-{id}"));
    assert!(
        age_b0.origin.x + age_b0.size.width <= ren_b0.origin.x,
        "age label must not overlap rename button"
    );
    assert!(
        ren_b0.origin.x + ren_b0.size.width <= del_b0.origin.x,
        "rename and delete buttons must not overlap"
    );

    move_mouse(vtc, row_b0.center());
    assert_eq!(
        view.update(vtc, |v, _| v.sidebar_marquee.hovered()),
        Some(id),
        "hovering row must set hovered chat id in state"
    );

    advance_ms(vtc, 320);
    for _ in 0..10 {
        advance_ms(vtc, 64);
    }
    let off = view.update(vtc, |v, _| v.sidebar_marquee.offset_px());
    assert!(
        off > 0.0,
        "hovering overflowing title after dwell must advance marquee offset, got {off}"
    );

    let row_b1 = bounds_of(vtc, &format!("chat-{id}"));
    let age_b1 = bounds_of(vtc, &format!("chat-age-{id}"));
    let ren_b1 = bounds_of(vtc, &format!("chat-rename-{id}"));
    let del_b1 = bounds_of(vtc, &format!("chat-del-{id}"));
    assert_eq!(
        row_b1.size.height, row_b0.size.height,
        "row height must not change on hover"
    );
    assert_eq!(
        age_b1.origin.x, age_b0.origin.x,
        "age label x must not shift during marquee"
    );
    assert_eq!(
        ren_b1.origin.x, ren_b0.origin.x,
        "rename button x must not shift during marquee"
    );
    assert_eq!(
        del_b1.origin.x, del_b0.origin.x,
        "delete button x must not shift during marquee"
    );

    move_mouse(vtc, point(px(700.0), px(20.0)));
    assert_eq!(
        view.update(vtc, |v, _| v.sidebar_marquee.hovered()),
        None,
        "leaving row must clear hover"
    );
    assert_eq!(
        view.update(vtc, |v, _| v.sidebar_marquee.offset_px()),
        0.0,
        "leaving row must reset marquee offset to 0"
    );
    assert_eq!(
        crate::app::sidebar_more_nav().len(),
        4,
        "More flyout has 4 items (C18)"
    );
}

#[gpui::test]
fn sidebar_marquee_window_short_title_static_and_click_switches_chat(cx: &mut TestAppContext) {
    let a = make_chat("Alpha", None);
    let b = make_chat("Beta", None);
    let aid = a.id();
    let (view, vtc) = mount_sidebar(cx, vec![a, b]);
    let row_b0 = bounds_of(vtc, &format!("chat-{aid}"));
    let age_b0 = bounds_of(vtc, &format!("chat-age-{aid}"));
    let ren_b0 = bounds_of(vtc, &format!("chat-rename-{aid}"));
    move_mouse(vtc, row_b0.center());
    advance_ms(vtc, 1_000);
    assert_eq!(
        view.update(vtc, |v, _| v.sidebar_marquee.offset_px()),
        0.0,
        "short non-overflowing title never scrolls"
    );
    assert_eq!(
        bounds_of(vtc, &format!("chat-{aid}")).size.height,
        row_b0.size.height
    );
    assert_eq!(
        bounds_of(vtc, &format!("chat-age-{aid}")).origin.x,
        age_b0.origin.x
    );
    assert_eq!(
        bounds_of(vtc, &format!("chat-rename-{aid}")).origin.x,
        ren_b0.origin.x
    );

    vtc.simulate_click(row_b0.center(), Modifiers::default());
    vtc.run_until_parked();
    draw_now(vtc);
    assert_eq!(
        view.update(vtc, |v, _| v.state.current),
        Some(aid),
        "clicking hovered row still selects chat"
    );
    assert_eq!(crate::app::sidebar_more_nav().len(), 4);
}
