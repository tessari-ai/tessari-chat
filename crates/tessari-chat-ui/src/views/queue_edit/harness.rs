//! Shared headless window harness for queue edit tests.

use std::sync::Arc;

use gpui::{point, size, Entity, Focusable, Modifiers, TestAppContext, VisualTestContext};
use tessari_chat_types::ChatId;

use crate::app::{Message, NavSection};
use crate::plugin_state::PluginCommandItem;
use crate::views::queue_window_store::QueueWindowStore;
use crate::views::root::{ChatStore, RootView};
use crate::views::test_store::{sample_chat, sample_skills};

pub(crate) fn draw_now(vtc: &mut VisualTestContext) {
    vtc.update(|window, cx| {
        window.draw(cx).clear(cx);
    });
}

pub(crate) fn pump(vtc: &mut VisualTestContext) {
    for _ in 0..6 {
        vtc.run_until_parked();
        draw_now(vtc);
    }
}

pub(crate) fn window_handle(vtc: &mut VisualTestContext) -> gpui::AnyWindowHandle {
    vtc.update(|window, _cx| window.window_handle())
}

pub(crate) fn has_selector(vtc: &mut VisualTestContext, selector: &str) -> bool {
    vtc.debug_bounds(Box::leak(selector.to_string().into_boxed_str()))
        .is_some()
}

pub(crate) fn click_selector(vtc: &mut VisualTestContext, selector: &str) {
    let sel: &'static str = Box::leak(selector.to_string().into_boxed_str());
    let b = vtc
        .debug_bounds(sel)
        .unwrap_or_else(|| panic!("missing bounds for {selector}"));
    let pos = point(
        b.origin.x + b.size.width / 2.0,
        b.origin.y + b.size.height / 2.0,
    );
    vtc.simulate_click(pos, Modifiers::default());
    pump(vtc);
}

pub(crate) fn submit_text(view: &Entity<RootView>, vtc: &mut VisualTestContext, text: &str) {
    let fh = view.read_with(vtc, |v, cx| v.composer.focus_handle(cx));
    vtc.update(|window, cx| fh.focus(window, cx));
    let owned = text.to_string();
    vtc.update(|window, cx| {
        view.update(cx, |v, cx| {
            v.composer
                .update(cx, |i, cx| i.set_value(&owned, window, cx));
            v.dispatch(Message::DraftChanged(owned.clone()), cx);
            v.send_draft(window, cx);
        });
    });
    pump(vtc);
}

pub(crate) fn set_edit_input(view: &Entity<RootView>, vtc: &mut VisualTestContext, text: &str) {
    let owned = text.to_string();
    vtc.update(|window, cx| {
        view.update(cx, |v, cx| {
            v.queue_edit_input
                .update(cx, |i, cx| i.set_value(&owned, window, cx));
        });
    });
}

pub(crate) fn edit_input_value(view: &Entity<RootView>, vtc: &mut VisualTestContext) -> String {
    view.read_with(vtc, |v, cx| v.queue_edit_input.read(cx).value().to_string())
}

pub(crate) fn mount(
    cx: &mut TestAppContext,
) -> (
    Entity<RootView>,
    &mut VisualTestContext,
    Arc<QueueWindowStore>,
    ChatId,
) {
    cx.update(gpui_component::init);
    let chat = sample_chat(1);
    let cid = chat.id();
    let store = Arc::new(QueueWindowStore::new(chat));
    let dyn_store: Arc<dyn ChatStore> = store.clone();
    let (view, vtc) = cx.add_window_view(move |window, cx| RootView::new(dyn_store, window, cx));
    vtc.run_until_parked();
    vtc.simulate_resize(size(1280.0.into(), 1000.0.into()));
    view.update(vtc, |v, cx| {
        v.state.current = Some(cid);
        v.state.nav = NavSection::Chats;
        v.state.skills = sample_skills();
        v.plugin_commands = vec![PluginCommandItem {
            name: "plugin:ship".to_string(),
            description: "Ship release command".to_string(),
            argument_hint: None,
            plugin_id: "plugin".to_string(),
            plugin_name: "plugin".to_string(),
            local_name: "ship".to_string(),
        }];
        cx.notify();
    });
    pump(vtc);
    (view, vtc, store, cid)
}
