//! Shared helpers for preview panel GPUI window tests.

use std::sync::Arc;

use gpui::{point, px, size, Modifiers, TestAppContext, VisualTestContext};

use super::super::root::{ChatStore, RootView};
use super::super::test_store::sample_chat;
use super::test_store::PreviewScriptedStore;
use crate::app::{Message, NavSection};

pub(super) fn draw_now(vtc: &mut VisualTestContext) {
    vtc.update(|window, cx| {
        window.draw(cx).clear(cx);
    });
}

pub(super) fn bounds_opt(
    vtc: &mut VisualTestContext,
    selector: &'static str,
) -> Option<gpui::Bounds<gpui::Pixels>> {
    vtc.debug_bounds(selector)
}

pub(super) fn right_of(b: gpui::Bounds<gpui::Pixels>) -> f32 {
    f32::from(b.origin.x) + f32::from(b.size.width)
}

pub(super) fn width_of(b: gpui::Bounds<gpui::Pixels>) -> f32 {
    f32::from(b.size.width)
}

pub(super) fn require_bounds(
    vtc: &mut VisualTestContext,
    selector: &'static str,
) -> gpui::Bounds<gpui::Pixels> {
    match bounds_opt(vtc, selector) {
        Some(b) => b,
        None => panic!("expected mounted element for selector {selector}"),
    }
}

pub(super) fn click_selector(vtc: &mut VisualTestContext, selector: &str) {
    let selector_static: &'static str = match selector {
        "preview-panel-toggle-btn" => "preview-panel-toggle-btn",
        "preview-panel-close-btn" => "preview-panel-close-btn",
        other => Box::leak(other.to_string().into_boxed_str()),
    };
    let b = require_bounds(vtc, selector_static);
    vtc.simulate_click(
        point(
            b.origin.x + b.size.width / 2.0,
            b.origin.y + b.size.height / 2.0,
        ),
        Modifiers::default(),
    );
    for _ in 0..4 {
        vtc.run_until_parked();
    }
    draw_now(vtc);
}

pub(super) fn mount_preview<'a>(
    cx: &'a mut TestAppContext,
    scripted_url: Option<&str>,
) -> (gpui::Entity<RootView>, &'a mut VisualTestContext) {
    cx.update(gpui_component::init);
    let chat = sample_chat(4);
    let scripted = match scripted_url {
        Some(u) => Ok(u.to_string()),
        None => Ok("http://127.0.0.1:49152/unscripted.html".to_string()),
    };
    let store = Arc::new(PreviewScriptedStore::new(chat.clone(), scripted));
    let dyn_store: Arc<dyn ChatStore> = store;
    let (view, vtc) = cx.add_window_view(move |window, cx| {
        let mut v = RootView::new(dyn_store, window, cx);
        v.state.current = Some(chat.id());
        v
    });
    vtc.update(|window, _cx| {
        window.resize(size(px(1440.0), px(900.0)));
    });
    view.update(vtc, |v, cx| {
        v.dispatch(Message::Nav(NavSection::Chats), cx);
    });
    for _ in 0..4 {
        vtc.run_until_parked();
    }
    draw_now(vtc);
    (view, vtc)
}
