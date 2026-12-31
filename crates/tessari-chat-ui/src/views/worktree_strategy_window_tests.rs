//! Headless `RootView` window tests for composer `Local` vs `Worktree` selector.

use std::sync::Arc;

use gpui::{point, px, size, Entity, Modifiers, TestAppContext, VisualTestContext};
use tessari_chat_core::chats::ExecutionStrategy;

use super::{ChatStore, RootView};
use crate::app::{ComposerMenu, Message, NavSection};
use crate::views::strategy_window_store::StrategyWindowStore;
use crate::worktree_strategy::{chip_label, strategy_menu_items};

fn draw_now(vtc: &mut VisualTestContext) {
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
    let pos = point(
        b.origin.x + b.size.width / 2.0,
        b.origin.y + b.size.height / 2.0,
    );
    vtc.simulate_click(pos, Modifiers::default());
    vtc.run_until_parked();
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

fn mount(
    cx: &mut TestAppContext,
    is_git: bool,
    worktree_dir_ok: Option<String>,
    ensure_error: Option<String>,
) -> (
    Entity<RootView>,
    &mut VisualTestContext,
    Arc<StrategyWindowStore>,
) {
    cx.update(gpui_component::init);
    let mut chat = crate::views::test_store::sample_chat(1);
    chat.set_worktree_binding(ExecutionStrategy::Local, None);
    let store = Arc::new(StrategyWindowStore::new(
        chat.clone(),
        is_git,
        worktree_dir_ok,
        ensure_error,
    ));
    let dyn_store: Arc<dyn ChatStore> = store.clone();
    let (view, vtc) = cx.add_window_view(move |window, cx| RootView::new(dyn_store, window, cx));
    vtc.run_until_parked();
    view.update(vtc, |v, cx| {
        v.dispatch(Message::Nav(NavSection::Chats), cx);
        v.dispatch(Message::ChatsLoaded(vec![chat.clone()]), cx);
        v.dispatch(Message::SelectChat(chat.id()), cx);
    });
    vtc.simulate_resize(size(px(1000.0), px(800.0)));
    vtc.run_until_parked();
    draw_now(vtc);
    (view, vtc, store)
}

fn open_strategy_menu(view: &Entity<RootView>, vtc: &mut VisualTestContext) {
    click_selector(vtc, "composer-strategy-chip");
    assert_eq!(
        view.read_with(vtc, |v, _| v.state.composer_menu),
        Some(ComposerMenu::Strategy),
        "chip click opens strategy menu"
    );
}

#[gpui::test]
fn worktree_strategy_window_chip_default_local_and_menu_subtitles_and_non_overlap(
    cx: &mut TestAppContext,
) {
    let (view, vtc, _store) = mount(
        cx,
        true,
        Some("/tmp/tessari-wt-window-ok".to_string()),
        None,
    );
    assert_eq!(
        view.read_with(vtc, |v, _| v.worktree_strategy.strategy),
        ExecutionStrategy::Local
    );
    assert_eq!(
        view.read_with(vtc, |v, _| chip_label(&v.worktree_strategy)),
        "Local dir"
    );
    open_strategy_menu(&view, vtc);
    vtc.run_until_parked();
    draw_now(vtc);

    let menu = bounds_for(vtc, "strategy-menu");
    let item_l = bounds_for(vtc, "strategy-item-local");
    let item_w = bounds_for(vtc, "strategy-item-worktree");
    assert!(f32::from(item_l.size.height) > 0.0);
    assert!(f32::from(item_w.size.height) > 0.0);

    let items = strategy_menu_items(ExecutionStrategy::Local, true);
    assert_eq!(items[0].subtitle, "Work directly in the project directory");
    assert_eq!(
        items[1].subtitle,
        "Work in an isolated Git worktree of this project"
    );

    let input = bounds_for(vtc, "composer-input");
    let send = bounds_for(vtc, "send-conversation");
    assert_eq!(overlap_area(menu, input), 0.0, "menu never overlaps input");
    assert_eq!(
        overlap_area(menu, send),
        0.0,
        "menu never overlaps send button"
    );
    assert!(overlap_area(menu, menu) > 0.0, "self-overlap control > 0");

    let x0 = f32::from(menu.origin.x);
    let y0 = f32::from(menu.origin.y);
    let x1 = x0 + f32::from(menu.size.width);
    let y1 = y0 + f32::from(menu.size.height);
    assert!(
        x0 >= 0.0 && y0 >= 0.0 && x1 <= 1000.0 && y1 <= 800.0,
        "menu inside viewport: {x0}..{x1} x {y0}..{y1}"
    );
    assert_eq!(crate::app::sidebar_more_nav().len(), 4);
}

#[gpui::test]
fn worktree_strategy_window_non_git_reason_exact_and_click_zero_create_calls(
    cx: &mut TestAppContext,
) {
    let (view, vtc, store) = mount(
        cx,
        false,
        Some("/tmp/should-never-be-created".to_string()),
        None,
    );
    open_strategy_menu(&view, vtc);
    vtc.run_until_parked();
    draw_now(vtc);

    let reason = bounds_for(vtc, "strategy-non-git-reason");
    assert!(f32::from(reason.size.width) > 0.0 && f32::from(reason.size.height) > 0.0);
    let items = strategy_menu_items(ExecutionStrategy::Local, false);
    assert_eq!(
        items[1].reason,
        Some("The current project is not a Git repository.")
    );
    assert!(include_str!("worktree_strategy_view.rs").contains("NON_GIT_REASON"));
    assert!(include_str!("../worktree_strategy.rs")
        .contains("\"The current project is not a Git repository.\""));

    click_selector(vtc, "strategy-item-worktree");
    assert_eq!(
        store.ensure_count(),
        0,
        "non-git click on Worktree must make 0 worktree-create store calls"
    );
    click_selector(vtc, "strategy-non-git-reason");
    assert_eq!(
        store.ensure_count(),
        0,
        "clicking non-git reason area also creates 0 worktrees"
    );
    assert_eq!(
        view.read_with(vtc, |v, _| v.worktree_strategy.strategy),
        ExecutionStrategy::Local
    );
    assert_eq!(
        view.read_with(vtc, |v, _| chip_label(&v.worktree_strategy)),
        "Local dir"
    );
    assert_eq!(crate::app::sidebar_more_nav().len(), 4);
}

#[gpui::test]
fn worktree_strategy_window_git_scripted_success_switches_chip_to_worktree(
    cx: &mut TestAppContext,
) {
    let (view, vtc, store) = mount(
        cx,
        true,
        Some("/tmp/tessari-wt-window-created".to_string()),
        None,
    );
    view.update(vtc, |v, cx| {
        v.dispatch(
            Message::DraftChanged("draft text untouched".to_string()),
            cx,
        );
    });
    open_strategy_menu(&view, vtc);
    vtc.run_until_parked();
    draw_now(vtc);
    click_selector(vtc, "strategy-item-worktree");
    vtc.run_until_parked();
    draw_now(vtc);

    assert_eq!(
        store.ensure_count(),
        1,
        "git click creates/ensures worktree once"
    );
    assert_eq!(
        view.read_with(vtc, |v, _| v.worktree_strategy.strategy),
        ExecutionStrategy::Worktree
    );
    assert_eq!(
        view.read_with(vtc, |v, _| chip_label(&v.worktree_strategy)),
        "Worktree"
    );
    assert_eq!(
        view.read_with(vtc, |v, _| v.worktree_strategy.worktree_dir.clone()),
        Some("/tmp/tessari-wt-window-created".to_string())
    );
    assert_eq!(
        view.read_with(vtc, |v, _| v.state.draft.clone()),
        "draft text untouched"
    );
    assert_eq!(
        view.read_with(vtc, |v, _| v.state.composer_menu),
        None,
        "menu closes on success"
    );
    let chat_wt = view.read_with(vtc, |v, _| {
        v.state
            .current_chat()
            .map(|c| (c.execution_strategy(), c.worktree_dir().map(str::to_string)))
    });
    assert_eq!(
        chat_wt,
        Some((
            ExecutionStrategy::Worktree,
            Some("/tmp/tessari-wt-window-created".to_string())
        ))
    );
}

#[gpui::test]
fn worktree_strategy_window_git_scripted_failure_keeps_local_and_shows_error(
    cx: &mut TestAppContext,
) {
    let (view, vtc, store) = mount(
        cx,
        true,
        None,
        Some("simulated worktree add failure".to_string()),
    );
    view.update(vtc, |v, cx| {
        v.dispatch(Message::DraftChanged("draft must survive".to_string()), cx);
    });
    open_strategy_menu(&view, vtc);
    vtc.run_until_parked();
    draw_now(vtc);
    click_selector(vtc, "strategy-item-worktree");
    vtc.run_until_parked();
    draw_now(vtc);

    assert_eq!(store.ensure_count(), 1, "one bridge attempt executed");
    assert_eq!(
        view.read_with(vtc, |v, _| v.worktree_strategy.strategy),
        ExecutionStrategy::Local
    );
    assert_eq!(
        view.read_with(vtc, |v, _| chip_label(&v.worktree_strategy)),
        "Local dir"
    );
    let err = view.read_with(vtc, |v, _| v.worktree_strategy.error.clone());
    assert!(
        err.as_deref()
            .unwrap_or("")
            .contains("simulated worktree add failure"),
        "inline error carries bridge reason: {err:?}"
    );
    let eb = bounds_for(vtc, "strategy-inline-error");
    assert!(f32::from(eb.size.width) > 0.0 && f32::from(eb.size.height) > 0.0);
    assert_eq!(
        view.read_with(vtc, |v, _| v.state.draft.clone()),
        "draft must survive"
    );
    assert_eq!(
        view.read_with(vtc, |v, _| v.state.composer_menu),
        Some(ComposerMenu::Strategy)
    );
}
