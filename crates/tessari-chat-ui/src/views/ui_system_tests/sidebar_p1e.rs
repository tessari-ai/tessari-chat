//! TDD guards for P1-E sidebar logo, traffic-light inset, collapsed rail icons/menus
//! and search-on-Enter + spacious search overlay (user directives P1-E).

use std::sync::Arc;

use gpui::{px, size, Modifiers, MouseButton, Point, TestAppContext, VisualTestContext};
use tessari_chat_core::chats::{Chat, ChatMessage, ChatProject, Role};
use tessari_chat_types::{ChatId, MessageId, ProjectId};

use crate::app::{Message, NavSection};
use crate::views::test_store::{self, FakeStore};
use crate::views::{ChatStore, RootView};

fn draw_now(vtc: &mut VisualTestContext) {
    vtc.update(|window, cx| {
        window.draw(cx).clear(cx);
    });
}

fn leak(s: &str) -> &'static str {
    Box::leak(s.to_string().into_boxed_str())
}

fn mount_expanded(
    cx: &mut TestAppContext,
    chats: Vec<Chat>,
    projects: Vec<ChatProject>,
) -> (gpui::Entity<RootView>, &mut VisualTestContext) {
    let first = chats
        .first()
        .cloned()
        .unwrap_or_else(|| test_store::sample_chat(2));
    let store = Arc::new(FakeStore::with_chat_and_skills(first, Vec::new()));
    cx.update(gpui_component::init);
    cx.update(crate::composer_keymap::init);
    let dyn_store: Arc<dyn ChatStore> = store;
    let (view, vtc) = cx.add_window_view(move |window, cx| RootView::new(dyn_store, window, cx));
    vtc.run_until_parked();
    vtc.simulate_resize(size(px(1280.0), px(900.0)));
    let first_id = chats.first().map(Chat::id);
    view.update(vtc, |v, cx| {
        v.state.chats = chats;
        v.state.projects = projects;
        v.state.current = first_id;
        v.state.nav = NavSection::Chats;
        v.state.sidebar_collapsed = false;
        cx.notify();
    });
    vtc.run_until_parked();
    draw_now(vtc);
    (view, vtc)
}

fn click_selector(vtc: &mut VisualTestContext, sel_name: &str) {
    draw_now(vtc);
    let b = vtc
        .debug_bounds(leak(sel_name))
        .unwrap_or_else(|| panic!("selector {sel_name} rendered"));
    vtc.simulate_click(b.center(), Modifiers::default());
    for _ in 0..4 {
        vtc.run_until_parked();
    }
    draw_now(vtc);
}

#[test]
fn p1e_brand_badge_indigo_and_sidebar_below_traffic_lights_and_search_enter() {
    let mut cx = TestAppContext::single();
    let (view, vtc) = mount_expanded(&mut cx, vec![test_store::sample_chat(2)], Vec::new());

    let panel_b = vtc
        .debug_bounds("sidebar-glass-panel")
        .expect("expanded sidebar glass panel bounds");
    let py = f32::from(panel_b.origin.y);
    assert!(
        (40.0..=56.0).contains(&py),
        "expanded sidebar top must sit below traffic lights aligned with right header (40..56px), got y={py}"
    );

    // Brand logo tile must not use lime-yellow fill on the badge container.
    let shell_src = include_str!("../sidebar/shell.rs");
    let badge_start = shell_src.find("fn brand_logo_badge").expect("brand fn");
    let badge_end = shell_src[badge_start..]
        .find("\n}\n")
        .map(|d| badge_start + d)
        .unwrap_or(shell_src.len());
    let badge_src = &shell_src[badge_start..badge_end];
    assert!(
        !badge_src.contains("brand_lime"),
        "brand logo badge must not use yellow-lime brand_lime background"
    );

    // Clicking sidebar search input must NOT open overlay immediately.
    draw_now(vtc);
    let sp = vtc
        .debug_bounds("sidebar-search-pill")
        .expect("sidebar search pill bounds");
    let click_pt = Point {
        x: sp.origin.x + px(40.0),
        y: sp.origin.y + sp.size.height / 2.0,
    };
    vtc.simulate_click(click_pt, Modifiers::default());
    vtc.run_until_parked();
    draw_now(vtc);
    assert!(
        vtc.debug_bounds("chat-msg-search-panel").is_none(),
        "clicking sidebar search field must focus inline input only, not open overlay"
    );

    // Typing must keep overlay closed; Enter opens overlay with typed query and results.
    let wh = vtc.update(|window, _| window.window_handle());
    vtc.cx.simulate_keystrokes(wh, "c a t");
    vtc.run_until_parked();
    assert!(
        vtc.debug_bounds("chat-msg-search-panel").is_none(),
        "typing into sidebar search must not open overlay before Enter"
    );
    vtc.cx.simulate_keystrokes(wh, "enter");
    vtc.run_until_parked();
    draw_now(vtc);
    assert!(
        vtc.debug_bounds("chat-msg-search-panel").is_some(),
        "pressing Enter in sidebar search must open search overlay"
    );
    let q = view.read_with(vtc, |v, cx| {
        v.chat_msg_search_input.read(cx).value().to_string()
    });
    assert_eq!(q, "cat", "search overlay receives typed sidebar query");
    let _ = MouseButton::Left;
}

#[test]
fn p1e_collapsed_rail_large_icons_model_and_flyout_menus() {
    let mut cx = TestAppContext::single();
    let pid = ProjectId::new();
    let proj = ChatProject::new(pid, "Alpha Proj".to_string(), std::time::SystemTime::now());
    let c_in = {
        let cid = ChatId::new();
        let now = std::time::SystemTime::now();
        let u = ChatMessage::new(MessageId::new(), cid, Role::User, "in project", now).expect("m");
        Chat::from_parts(
            cid,
            "Project chat item".to_string(),
            now,
            now,
            vec![u],
            Some(pid),
            None,
        )
    };
    let c_in_id = c_in.id();
    let c_free = test_store::sample_chat(3);
    let c_free_id = c_free.id();

    let (view, vtc) = mount_expanded(&mut cx, vec![c_in, c_free], vec![proj]);
    view.update(vtc, |v, cx| {
        v.state.engine_label = Some("Kimi (Subscription)".to_string());
        v.dispatch(Message::ToggleSidebarCollapsed, cx);
    });
    for _ in 0..4 {
        vtc.run_until_parked();
    }
    draw_now(vtc);

    let slot = vtc.debug_bounds("sidebar-rail-slot").expect("rail slot");
    assert!(
        (40.0..=56.0).contains(&f32::from(slot.origin.y))
            || (40.0..=56.0).contains(&f32::from(
                vtc.debug_bounds("glass-rail-capsule")
                    .expect("capsule")
                    .origin
                    .y
            )),
        "collapsed rail top also clears traffic lights (40..56px)"
    );

    // Larger icon slots: nav icons rendered as SVG with >= 22px glyph size.
    for stem in ["Library", "Monitor", "Settings"] {
        let sel_icon = format!("rail-icon-{stem}");
        let ib = vtc
            .debug_bounds(leak(&sel_icon))
            .unwrap_or_else(|| panic!("large icon slot {sel_icon} present"));
        assert!(
            f32::from(ib.size.width) >= 22.0 && f32::from(ib.size.height) >= 22.0,
            "collapsed rail icon {sel_icon} must be >=22px, got {}x{}",
            f32::from(ib.size.width),
            f32::from(ib.size.height)
        );
    }

    // Bottom active model badge (not generic dot only).
    assert!(
        vtc.debug_bounds("rail-active-model").is_some(),
        "collapsed rail bottom shows active neural-network model badge"
    );

    // More opens menu without expanding rail.
    click_selector(vtc, "rail-more");
    assert!(
        view.read_with(vtc, |v, _| v.state.sidebar_collapsed),
        "clicking More in collapsed rail must NOT expand sidebar"
    );
    assert!(
        vtc.debug_bounds("sidebar-more-menu").is_some(),
        "More menu must appear as flyout next to collapsed rail"
    );

    // Chats flyout from rail: click Chats button -> menu -> click chat row selects and closes menu.
    click_selector(vtc, "rail-chats-btn");
    assert!(
        vtc.debug_bounds("rail-chats-menu").is_some(),
        "Chats flyout menu appears next to collapsed rail"
    );
    click_selector(vtc, &format!("rail-flyout-chat-{c_free_id}"));
    assert_eq!(
        view.read_with(vtc, |v, _| v.state.current),
        Some(c_free_id),
        "clicking chat row in rail flyout selects that chat"
    );
    assert!(
        vtc.debug_bounds("rail-chats-menu").is_none(),
        "flyout menu closes after selecting chat"
    );

    // Project flyout: click project icon -> menu with that project's chats -> select chat.
    click_selector(vtc, &format!("rail-project-btn-{pid}"));
    assert!(
        vtc.debug_bounds("rail-project-menu").is_some(),
        "project flyout menu appears on clicking project icon"
    );
    click_selector(vtc, &format!("rail-flyout-chat-{c_in_id}"));
    assert_eq!(
        view.read_with(vtc, |v, _| v.state.current),
        Some(c_in_id),
        "project flyout row selects project chat"
    );
    click_selector(vtc, "rail-active-model");
    assert_eq!(
        view.read_with(vtc, |v, _| v.state.nav),
        NavSection::ActiveModel,
        "bottom active model badge navigates to ActiveModel page"
    );
}

#[test]
fn p1e_search_overlay_spacious_visible_fields() {
    let mut cx = TestAppContext::single();
    let chat = test_store::sample_chat(2);
    let (view, vtc) = mount_expanded(&mut cx, vec![chat], Vec::new());
    view.update(vtc, |v, cx| v.open_chat_msg_search(cx));
    vtc.run_until_parked();
    draw_now(vtc);

    let header_b = vtc
        .debug_bounds("chat-msg-search-header")
        .expect("search header row selector");
    let input_b = vtc
        .debug_bounds("chat-msg-search-input")
        .expect("search input box bounds");
    let meta_b = vtc
        .debug_bounds("chat-msg-search-meta-row")
        .expect("search meta row selector");
    let run_b = vtc
        .debug_bounds("chat-msg-search-run")
        .expect("search run button bounds");
    let scope_b = vtc
        .debug_bounds("chat-msg-search-scope")
        .expect("scope chip bounds");

    let gap1 = f32::from(input_b.origin.y)
        - (f32::from(header_b.origin.y) + f32::from(header_b.size.height));
    let gap2 =
        f32::from(meta_b.origin.y) - (f32::from(input_b.origin.y) + f32::from(input_b.size.height));
    assert!(
        gap1 >= 13.0 && gap2 >= 13.0,
        "search panel rows need >=13px breathing gaps, got header->input={gap1}, input->meta={gap2}"
    );
    let ih = f32::from(input_b.size.height);
    let rh = f32::from(run_b.size.height);
    assert!(
        (ih - 40.0).abs() <= 1.5 && (rh - 40.0).abs() <= 1.5,
        "input box and Search button must both be 40px tall, got {ih} and {rh}"
    );
    assert!(
        (f32::from(input_b.origin.y) - f32::from(run_b.origin.y)).abs() <= 1.5,
        "input box and Search button share top origin.y"
    );
    assert!(
        (f32::from(input_b.origin.x) - f32::from(scope_b.origin.x)).abs() <= 1.5,
        "Scope chip left edge aligns with input box left edge"
    );
    assert!(
        f32::from(scope_b.size.height) >= 30.0,
        "Scope chip has real pill height >=30px, got {}",
        f32::from(scope_b.size.height)
    );
}
