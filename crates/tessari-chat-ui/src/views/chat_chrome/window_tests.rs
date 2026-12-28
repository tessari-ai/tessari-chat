//! GPUI window tests for W3 top bar, palette width, dropdown overlays and live thinking pulse.

use std::sync::Arc;

use gpui::{point, px, size, Modifiers, TestAppContext, VisualTestContext};
use tessari_chat_core::chats::{Chat, ExecutionStrategy};

use super::super::root::{ChatStore, RootView};
use super::super::strategy_window_store::StrategyWindowStore;
use super::super::test_store;
use crate::app::{ComposerMenu, Message, NavSection};
use crate::SkillItem;

pub(super) fn draw_now(vtc: &mut VisualTestContext) {
    vtc.update(|window, cx| {
        window.draw(cx).clear(cx);
    });
}

fn bounds_for(vtc: &mut VisualTestContext, selector: &str) -> gpui::Bounds<gpui::Pixels> {
    vtc.debug_bounds(Box::leak(selector.to_string().into_boxed_str()))
        .unwrap_or_else(|| panic!("missing debug bounds for {selector}"))
}

fn click_selector(vtc: &mut VisualTestContext, selector: &str) {
    let b = bounds_for(vtc, selector);
    vtc.simulate_click(
        point(
            b.origin.x + b.size.width / 2.0,
            b.origin.y + b.size.height / 2.0,
        ),
        Modifiers::default(),
    );
    for _ in 0..3 {
        vtc.run_until_parked();
    }
    draw_now(vtc);
}

fn overlap_area(a: gpui::Bounds<gpui::Pixels>, b: gpui::Bounds<gpui::Pixels>) -> f32 {
    let ax0 = f32::from(a.origin.x);
    let ay0 = f32::from(a.origin.y);
    let ax1 = ax0 + f32::from(a.size.width);
    let ay1 = ay0 + f32::from(a.size.height);
    let bx0 = f32::from(b.origin.x);
    let by0 = f32::from(b.origin.y);
    let bx1 = bx0 + f32::from(b.size.width);
    let by1 = by0 + f32::from(b.size.height);
    let w = ax1.min(bx1) - ax0.max(bx0);
    let h = ay1.min(by1) - ay0.max(by0);
    if w > 0.0 && h > 0.0 {
        w * h
    } else {
        0.0
    }
}

pub(super) fn mount_chat(
    cx: &mut TestAppContext,
    chat: Chat,
    worktree_dir_ok: Option<String>,
) -> (
    gpui::Entity<RootView>,
    &mut VisualTestContext,
    Arc<StrategyWindowStore>,
) {
    cx.update(gpui_component::init);
    let store = Arc::new(StrategyWindowStore::new(
        chat.clone(),
        true,
        worktree_dir_ok,
        None,
    ));
    let dyn_store: Arc<dyn ChatStore> = store.clone();
    let (view, vtc) = cx.add_window_view(move |window, cx| RootView::new(dyn_store, window, cx));
    vtc.run_until_parked();
    view.update(vtc, |v, cx| {
        v.dispatch(Message::Nav(NavSection::Chats), cx);
        v.dispatch(Message::ChatsLoaded(vec![chat.clone()]), cx);
        v.dispatch(Message::SelectChat(chat.id()), cx);
    });
    vtc.simulate_resize(size(px(1500.0), px(950.0)));
    for _ in 0..4 {
        vtc.run_until_parked();
    }
    draw_now(vtc);
    (view, vtc, store)
}

#[gpui::test]
fn w3_global_top_bar_model_and_tps_without_path_version_or_context(cx: &mut TestAppContext) {
    let mut chat = test_store::sample_chat(2);
    chat.set_title("UNIQUE CHAT TITLE 42").ok();
    let (view, vtc, _store) = mount_chat(cx, chat, None);
    view.update(vtc, |v, cx| {
        v.state.engine_label = Some("TestModel / m-1".to_string());
        v.state.context_window = Some(1_048_576);
        v.state.last_usage = Some((12_345, 10));
        cx.notify();
    });
    draw_now(vtc);

    let bar = bounds_for(vtc, "global-top-bar");
    let model_link = bounds_for(vtc, "status-bar-model-link");
    let tps = bounds_for(vtc, "top-bar-tps");
    let conv_title = bounds_for(vtc, "chat-conversation-title");

    assert!(
        vtc.debug_bounds("global-top-bar-tech").is_none(),
        "top bar no longer renders path + Tessari Chat version tech block"
    );
    assert!(
        vtc.debug_bounds("top-bar-context-meter").is_none()
            && vtc.debug_bounds("status-bar-context-counter").is_none(),
        "top bar no longer renders context counter or meter (in-chat meter stays)"
    );
    assert!(
        f32::from(model_link.origin.y) >= f32::from(bar.origin.y) - 0.5
            && f32::from(tps.origin.y) < f32::from(bar.origin.y + bar.size.height),
        "model and tok/s cluster lives inside global top bar"
    );
    assert!(
        f32::from(conv_title.origin.y) >= f32::from(bar.origin.y + bar.size.height) - 1.0,
        "chat title renders in chat's own header below the global top bar"
    );
    let model_right = f32::from(model_link.origin.x) + f32::from(model_link.size.width);
    assert!(
        f32::from(tps.origin.x) - model_right >= 8.0,
        "model label and throughput have >=8px gap"
    );
    let tps_right = f32::from(tps.origin.x) + f32::from(tps.size.width);
    assert!(
        tps_right <= f32::from(bar.origin.x + bar.size.width),
        "throughput stays inside right side of top bar"
    );

    click_selector(vtc, "status-bar-model-link");
    assert_eq!(
        view.read_with(vtc, |v, _| v.state.nav),
        NavSection::ActiveModel,
        "clicking model name in top bar navigates to ActiveModel from chat screen"
    );

    view.update(vtc, |v, cx| {
        v.dispatch(Message::Nav(NavSection::Library), cx)
    });
    for _ in 0..2 {
        vtc.run_until_parked();
    }
    draw_now(vtc);
    assert!(vtc.debug_bounds("global-top-bar-tech").is_none());
    assert!(vtc.debug_bounds("status-bar-model-link").is_some());
    click_selector(vtc, "status-bar-model-link");
    assert_eq!(
        view.read_with(vtc, |v, _| v.state.nav),
        NavSection::ActiveModel,
        "model click navigates to ActiveModel from non-chat screen too"
    );
}

#[gpui::test]
fn context_plaque_gap_to_composer_halved_to_single_space4(cx: &mut TestAppContext) {
    let chat = test_store::sample_chat(3);
    let (view, vtc, _store) = mount_chat(cx, chat, None);
    view.update(vtc, |v, cx| {
        v.state.context_window = Some(1_048_576);
        cx.notify();
    });
    draw_now(vtc);
    draw_now(vtc);

    let bar = bounds_for(vtc, "live-turn-status-bar");
    let composer = bounds_for(vtc, "composer-card");
    let bar_bottom = f32::from(bar.origin.y) + f32::from(bar.size.height);
    let gap = f32::from(composer.origin.y) - bar_bottom;
    assert!(
        (gap - 16.0).abs() < 0.5,
        "context plaque to composer gap must halve from 32px (double space_4 across empty notice row) to single space_4=16px, got {gap:.2}px"
    );

    view.update(vtc, |v, cx| {
        v.dispatch(
            Message::ContextFill {
                used_pct: 88,
                action: crate::app_settings::ContextFillAction::NotifyOnly,
            },
            cx,
        );
    });
    vtc.run_until_parked();
    draw_now(vtc);
    draw_now(vtc);
    assert!(
        vtc.debug_bounds("live-context-meter").is_some(),
        "context meter plaque still renders in chat window"
    );
    let bar2 = bounds_for(vtc, "live-turn-status-bar");
    let composer2 = bounds_for(vtc, "composer-card");
    let bottom2 = f32::from(bar2.origin.y) + f32::from(bar2.size.height);
    let gap2 = f32::from(composer2.origin.y) - bottom2;
    assert!(
        gap2 >= 16.0 - 0.5,
        "notice banner between plaque and composer does not overlap composer (gap {gap2:.2}px)"
    );
}

#[gpui::test]
fn w3_palette_long_command_title_gets_wide_column_without_overlap(cx: &mut TestAppContext) {
    cx.update(gpui_component::init);
    let long_name = "bgv-ai-agent-framework:bgv-using-framework-extended-skill";
    let skill = SkillItem {
        id: format!("custom:{long_name}"),
        name: long_name.to_string(),
        description: "Long skill description that remains readable beside title".to_string(),
        source: "custom".to_string(),
        path: "/tmp/skills/long".to_string(),
        enabled: true,
        load_error: None,
    };
    let store = Arc::new(test_store::FakeStore::with_chat_and_skills(
        test_store::sample_chat(1),
        vec![skill],
    ));
    let dyn_store: Arc<dyn ChatStore> = store;
    let (view, vtc) = cx.add_window_view(move |window, cx| RootView::new(dyn_store, window, cx));
    vtc.run_until_parked();
    vtc.simulate_resize(size(px(1500.0), px(950.0)));
    draw_now(vtc);
    view.update(vtc, |v, cx| {
        v.palette_open = true;
        let rows = v.palette_rows(cx);
        v.palette_index = rows
            .iter()
            .position(|(c, _, _)| c.contains("bgv-ai-agent-framework"))
            .unwrap_or(0);
        cx.notify();
    });
    for _ in 0..3 {
        vtc.run_until_parked();
    }
    draw_now(vtc);

    let at = view.read_with(vtc, |v, cx| {
        let rows = v.palette_rows(cx);
        rows.iter()
            .position(|(c, _, _)| c.contains("bgv-ai-agent-framework"))
            .unwrap_or(0)
    });
    let pal = bounds_for(vtc, "command-palette");
    let title = bounds_for(vtc, &format!("palette-cmd-{at}"));
    let desc = bounds_for(vtc, &format!("palette-desc-{at}"));
    let tw: f32 = title.size.width.into();
    assert!(
        tw >= 420.0,
        "palette title column must be >=420px and >1.5x old 210px (got {tw:.2}px, palette width {:.1}px)",
        f32::from(pal.size.width)
    );
    assert!(
        f32::from(pal.size.width) >= 1050.0,
        "palette width large enough for threshold: {:.1}",
        f32::from(pal.size.width)
    );
    let title_right = f32::from(title.origin.x) + f32::from(title.size.width);
    assert!(
        f32::from(desc.origin.x) >= title_right - 0.5,
        "description column never overlaps title column"
    );
    assert!(
        f32::from(desc.size.width) >= 120.0,
        "description keeps readable width"
    );
}

#[gpui::test]
fn w3_composer_dropdown_menus_bounds_and_deferred_strategy_click(cx: &mut TestAppContext) {
    let (view, vtc, _store) = mount_chat(
        cx,
        test_store::sample_chat(2),
        Some("/tmp/w3-wt-dir".to_string()),
    );
    for (menu, sel) in [
        (ComposerMenu::Effort, "effort-menu"),
        (ComposerMenu::Mode, "mode-menu"),
        (ComposerMenu::Attach, "attach-menu"),
    ] {
        view.update(vtc, |v, cx| {
            v.dispatch(Message::ToggleComposerMenu(menu), cx)
        });
        draw_now(vtc);
        assert!(
            vtc.debug_bounds(Box::leak(sel.to_string().into_boxed_str()))
                .is_some(),
            "menu {sel} has debug bounds"
        );
        let mb = bounds_for(vtc, sel);
        let input = bounds_for(vtc, "composer-input");
        assert_eq!(
            overlap_area(mb, input),
            0.0,
            "menu {sel} sits above composer input without overlap"
        );
        view.update(vtc, |v, cx| {
            v.dispatch(Message::ToggleComposerMenu(menu), cx)
        });
    }

    view.update(vtc, |v, cx| {
        v.worktree_strategy.strategy = ExecutionStrategy::Local;
        v.dispatch(Message::ToggleComposerMenu(ComposerMenu::Strategy), cx);
    });
    draw_now(vtc);
    assert!(vtc.debug_bounds("strategy-menu").is_some());
    click_selector(vtc, "strategy-item-worktree");
    assert_eq!(
        view.read_with(vtc, |v, _| v.worktree_strategy.strategy),
        ExecutionStrategy::Worktree,
        "deferred strategy menu item click still reaches selection handler"
    );

    view.update(vtc, |v, cx| {
        v.ssh_ui.picker_open = true;
        cx.notify();
    });
    draw_now(vtc);
    assert!(vtc.debug_bounds("ssh-location-menu").is_some());
}
