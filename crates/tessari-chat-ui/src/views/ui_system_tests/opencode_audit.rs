//! Real-window wiring audit for features adopted from OpenCode (`P1D` steering).
//! Drives the mounted `RootView` via real focus, keystrokes and mouse drags.

use std::sync::Arc;

use gpui::{
    px, size, AppContext as _, Entity, Focusable as _, Modifiers, MouseButton, Point,
    TestAppContext, VisualTestContext,
};
use tessari_chat_core::chats::{Chat, ChatMessage, Role};
use tessari_chat_types::{ChatId, MessageId};

use crate::app::Message;
use crate::views::queue_window_store::QueueWindowStore;
use crate::views::RootView;

fn draw_now(vtc: &mut VisualTestContext) {
    vtc.update(|window, cx| {
        window.draw(cx).clear(cx);
    });
}

fn leak(s: &str) -> &'static str {
    Box::leak(s.to_string().into_boxed_str())
}

fn mount_live(cx: &mut TestAppContext, chat: Chat) -> (Entity<RootView>, &mut VisualTestContext) {
    cx.update(gpui_component::init);
    cx.update(crate::composer_keymap::init);
    let start_id = chat.id();
    let store = Arc::new(QueueWindowStore::new(chat.clone()));
    let slot: std::rc::Rc<std::cell::RefCell<Option<Entity<RootView>>>> =
        std::rc::Rc::new(std::cell::RefCell::new(None));
    let slot_in = slot.clone();
    let (_r, vtc) = cx.add_window_view(move |window, cx| {
        let view = cx.new(|cx| RootView::new(store, window, cx));
        *slot_in.borrow_mut() = Some(view.clone());
        gpui_component::Root::new(view, window, cx)
    });
    let view = slot.borrow().clone().expect("view");
    vtc.run_until_parked();
    vtc.simulate_resize(size(px(1280.0), px(900.0)));
    view.update(vtc, |v, cx| {
        v.state.current = Some(start_id);
        v.state.nav = crate::app::NavSection::Chats;
        cx.notify();
    });
    vtc.run_until_parked();
    draw_now(vtc);
    (view, vtc)
}

fn chat_with_user_and_assistant(a_text: &str) -> Chat {
    let cid = ChatId::new();
    let now = std::time::SystemTime::now();
    let u = ChatMessage::new(
        MessageId::new(),
        cid,
        Role::User,
        "user asks for table",
        now,
    )
    .expect("user msg");
    let a = ChatMessage::new(MessageId::new(), cid, Role::Assistant, a_text, now)
        .expect("assistant msg");
    Chat::from_parts(
        cid,
        "audit chat".to_string(),
        now,
        now,
        vec![u, a],
        None,
        None,
    )
}

#[gpui::test]
fn op_audit_table_renders_in_final_assistant_message(cx: &mut TestAppContext) {
    let table_md = concat!(
        "### Предкодинговый чек-лист (24 пункта)\n",
        "| # | Пункт | Статус / доказательство |\n",
        "|---|---|---|\n",
        "| 1 | Фрейминг задачи и критерии успеха записаны | [x] Plan P1-D |\n",
        "| 2 | План сохранён на диске и указатель `ACTIVE_PLAN.md` указывает на него | [x] `open()` |\n",
        "| 3 | Губернатор и доменные скиллы загружены через `skill` | [x] `bgv-using-framework` |\n\n",
        "`[BGV_STAGE] | stage=P1D-A | scope=project:tessari-chat`\n",
    );
    let chat = chat_with_user_and_assistant(table_md);
    let aid = chat.messages()[1].id();
    let (_view, vtc) = mount_live(cx, chat);

    let bubble = vtc.debug_bounds(leak(&format!("msg-bubble-{aid}")));
    let table = vtc.debug_bounds(leak(&format!("md-table-{aid}")));
    assert!(
        table.is_some(),
        "final assistant message must render GFM pipe table element md-table-{aid}; bubble_present={} table_present={}",
        bubble.is_some(),
        table.is_some()
    );
}

#[gpui::test]
fn op_audit_history_up_down_real_keys(cx: &mut TestAppContext) {
    let chat = chat_with_user_and_assistant("answer");
    let (view, vtc) = mount_live(cx, chat);
    let composer_fh = view.read_with(vtc, |v, cx| v.composer.focus_handle(cx));
    vtc.update(|window, cx| composer_fh.focus(window, cx));
    view.update(vtc, |v, _| {
        v.record_prompt_for_history("alpha prompt");
        v.record_prompt_for_history("beta prompt");
    });
    vtc.update(|window, cx| {
        view.update(cx, |v, cx| {
            v.composer
                .update(cx, |i, cx| i.set_value("my draft".to_string(), window, cx));
            v.dispatch(Message::DraftChanged("my draft".to_string()), cx);
        });
    });
    vtc.run_until_parked();
    draw_now(vtc);

    let wh = vtc.update(|window, _| window.window_handle());
    let val = |vtc: &mut VisualTestContext| {
        view.read_with(vtc, |v, cx| v.composer.read(cx).value().to_string())
    };

    vtc.cx.simulate_keystrokes(wh, "up");
    vtc.run_until_parked();
    assert_eq!(
        val(vtc),
        "beta prompt",
        "Up key on focused composer must recall newest prompt when palette closed"
    );
    vtc.cx.simulate_keystrokes(wh, "up");
    vtc.run_until_parked();
    assert_eq!(val(vtc), "alpha prompt", "second Up recalls older prompt");
    vtc.cx.simulate_keystrokes(wh, "down");
    vtc.run_until_parked();
    assert_eq!(
        val(vtc),
        "beta prompt",
        "Down moves forward in prompt history"
    );
    vtc.cx.simulate_keystrokes(wh, "down");
    vtc.run_until_parked();
    assert_eq!(val(vtc), "my draft", "Down at bottom restores unsent draft");
}

#[gpui::test]
fn op_audit_text_selection_copy_with_composer_focused(cx: &mut TestAppContext) {
    let source = "Assistant selectable text AlphaBeta GammaDelta EpsilonZeta 0123456789 extra words to drag across";
    let chat = chat_with_user_and_assistant(source);
    let aid = chat.messages()[1].id();
    let (view, vtc) = mount_live(cx, chat);

    let composer_fh = view.read_with(vtc, |v, cx| v.composer.focus_handle(cx));
    vtc.update(|window, cx| composer_fh.focus(window, cx));
    draw_now(vtc);
    vtc.run_until_parked();

    let ub = vtc
        .debug_bounds(leak(&format!("msg-bubble-{aid}")))
        .expect("assistant bubble bounds");
    let start = Point {
        x: ub.origin.x + px(20.0),
        y: ub.origin.y + px(24.0),
    };
    let end = Point {
        x: ub.origin.x + px(220.0),
        y: start.y,
    };
    vtc.simulate_mouse_down(start, MouseButton::Left, Modifiers::default());
    vtc.simulate_mouse_move(
        Point {
            x: start.x + px(70.0),
            y: start.y,
        },
        Some(MouseButton::Left),
        Modifiers::default(),
    );
    vtc.simulate_mouse_move(end, Some(MouseButton::Left), Modifiers::default());
    vtc.simulate_mouse_up(end, MouseButton::Left, Modifiers::default());
    draw_now(vtc);
    vtc.run_until_parked();

    let wh = vtc.update(|window, _| window.window_handle());
    let key = if cfg!(target_os = "macos") {
        "cmd-c"
    } else {
        "ctrl-c"
    };
    vtc.cx.simulate_keystrokes(wh, key);
    vtc.run_until_parked();
    let clip = vtc
        .update(|_window, cx| cx.read_from_clipboard().and_then(|item| item.text()))
        .unwrap_or_default();
    assert!(
        !clip.trim().is_empty() && source.contains(clip.trim()),
        "drag selection + {key} with composer focused must copy selected chat text; got clipboard={clip:?}"
    );
}

fn chat_with_tool_turn_content(text: &str) -> (Chat, MessageId) {
    let cid = ChatId::new();
    let now = std::time::SystemTime::now();
    let u = ChatMessage::new(MessageId::new(), cid, Role::User, "do work", now).expect("u");
    let payload = serde_json::json!({
        "content": text,
        "calls": [{"id": "c1", "name": "bash", "arguments": "{\"command\":\"ls\"}"}]
    });
    let hammer = ChatMessage::new(
        MessageId::new(),
        cid,
        Role::Assistant,
        format!("\u{2692} {payload}"),
        now,
    )
    .expect("hammer msg");
    let hammer_id = hammer.id();
    let res = ChatMessage::new(
        MessageId::new(),
        cid,
        Role::System,
        "[tool bash ls] ok".to_string(),
        now,
    )
    .expect("tool result");
    let chat = Chat::from_parts(
        cid,
        "tool turn".to_string(),
        now,
        now,
        vec![u, hammer, res],
        None,
        None,
    );
    (chat, hammer_id)
}

#[gpui::test]
fn op_audit_tool_turn_content_renders_table(cx: &mut TestAppContext) {
    let md = "### Метрики\n| Колонка A | Колонка B |\n| --- | --- |\n| одна | две |\n";
    let (chat, hid) = chat_with_tool_turn_content(md);
    let (_v, vtc) = mount_live(cx, chat);
    let tb = vtc.debug_bounds(leak(&format!("md-table-{hid}")));
    assert!(
        tb.is_some(),
        "tool-turn text table must render md-table-{hid}, got none"
    );
}

#[gpui::test]
fn op_audit_tool_turn_content_selection_copy(cx: &mut TestAppContext) {
    let md = "UniqueToolTurnText AlphaBeta GammaDelta EpsilonZeta words to drag select";
    let (chat, hid) = chat_with_tool_turn_content(md);
    let (view, vtc) = mount_live(cx, chat);
    let composer_fh = view.read_with(vtc, |v, cx| v.composer.focus_handle(cx));
    vtc.update(|window, cx| composer_fh.focus(window, cx));
    draw_now(vtc);
    vtc.run_until_parked();
    let key = leak(&format!("turn-text-{hid}"));
    let b = vtc
        .debug_bounds(key)
        .expect("tool-turn text block rendered via assistant markdown helper");
    let start = Point {
        x: b.origin.x + px(12.0),
        y: b.origin.y + b.size.height / 2.0,
    };
    let end = Point {
        x: start.x + px(220.0),
        y: start.y,
    };
    vtc.simulate_mouse_down(start, MouseButton::Left, Modifiers::default());
    vtc.simulate_mouse_move(end, Some(MouseButton::Left), Modifiers::default());
    vtc.simulate_mouse_up(end, MouseButton::Left, Modifiers::default());
    draw_now(vtc);
    vtc.run_until_parked();
    let wh = vtc.update(|window, _| window.window_handle());
    let k = if cfg!(target_os = "macos") {
        "cmd-c"
    } else {
        "ctrl-c"
    };
    vtc.cx.simulate_keystrokes(wh, k);
    vtc.run_until_parked();
    let clip = vtc
        .update(|_w, cx| cx.read_from_clipboard().and_then(|i| i.text()))
        .unwrap_or_default();
    let _ = view;
    assert!(
        !clip.trim().is_empty() && md.contains(clip.trim()),
        "tool-turn text drag+{k} must copy text; clip={clip:?}"
    );
}

#[gpui::test]
fn op_audit_draft_stash_real_sidebar_clicks(cx: &mut TestAppContext) {
    let ca = chat_with_user_and_assistant("answer A");
    let cb = chat_with_user_and_assistant("answer B");
    let a_id = ca.id();
    let b_id = cb.id();
    let (view, vtc) = mount_live(cx, ca.clone());
    view.update(vtc, |v, cx| {
        v.state.chats = vec![ca, cb];
        v.state.current = Some(a_id);
        v.state.sidebar_drill_in = None;
        v.state.nav = crate::app::NavSection::Chats;
        cx.notify();
    });
    vtc.run_until_parked();
    draw_now(vtc);

    let composer_fh = view.read_with(vtc, |v, cx| v.composer.focus_handle(cx));
    vtc.update(|window, cx| composer_fh.focus(window, cx));
    let wh = vtc.update(|window, _| window.window_handle());
    vtc.cx.simulate_keystrokes(wh, "d r a f t");
    vtc.run_until_parked();

    let row_b = vtc
        .debug_bounds(leak(&format!("chat-{b_id}")))
        .expect("sidebar row for B visible");
    vtc.simulate_click(row_b.center(), Modifiers::default());
    vtc.run_until_parked();
    draw_now(vtc);
    assert_eq!(
        view.read_with(vtc, |v, _| v.state.current),
        Some(b_id),
        "clicking sidebar chat B row selects B"
    );
    let val_b = view.read_with(vtc, |v, cx| v.composer.read(cx).value().to_string());
    assert_eq!(
        val_b, "",
        "draft typed in A must not leak into B after sidebar click"
    );

    vtc.cx.simulate_keystrokes(wh, "b");
    vtc.run_until_parked();
    let row_a = vtc
        .debug_bounds(leak(&format!("chat-{a_id}")))
        .expect("sidebar row for A visible");
    vtc.simulate_click(row_a.center(), Modifiers::default());
    vtc.run_until_parked();
    draw_now(vtc);
    let val_a = view.read_with(vtc, |v, cx| v.composer.read(cx).value().to_string());
    assert_eq!(
        val_a, "draft",
        "switching back to A via real click restores A draft"
    );
}

#[gpui::test]
fn op_audit_fork_button_real_mouse_click(cx: &mut TestAppContext) {
    let chat = chat_with_msgs_four("orig");
    let a_id = chat.id();
    let u2_id = chat.messages()[2].id();
    let (view, vtc) = mount_live(cx, chat);
    vtc.run_until_parked();
    draw_now(vtc);

    let btn_sel = leak(&format!("fork-msg-btn-{u2_id}"));
    let fb = vtc
        .debug_bounds(btn_sel)
        .expect("fork button rendered on user message action row");
    vtc.simulate_mouse_move(fb.center(), None, Modifiers::default());
    vtc.run_until_parked();
    draw_now(vtc);
    vtc.simulate_click(fb.center(), Modifiers::default());
    for _ in 0..8 {
        vtc.run_until_parked();
    }
    draw_now(vtc);

    let (count, cur) = view.read_with(vtc, |v, _| (v.state.chats.len(), v.state.current));
    assert_eq!(
        count, 2,
        "real click on fork button must create a branch chat in state"
    );
    assert_ne!(
        cur,
        Some(a_id),
        "after real fork click UI switches to the new branch chat"
    );
}

fn chat_with_msgs_four(_tag: &str) -> Chat {
    let cid = ChatId::new();
    let now = std::time::SystemTime::now();
    let msgs = vec![
        ChatMessage::new(MessageId::new(), cid, Role::User, "q1", now).expect("m1"),
        ChatMessage::new(MessageId::new(), cid, Role::Assistant, "a1", now).expect("m2"),
        ChatMessage::new(MessageId::new(), cid, Role::User, "q2", now).expect("m3"),
        ChatMessage::new(MessageId::new(), cid, Role::Assistant, "a2", now).expect("m4"),
    ];
    Chat::from_parts(cid, "four".to_string(), now, now, msgs, None, None)
}
