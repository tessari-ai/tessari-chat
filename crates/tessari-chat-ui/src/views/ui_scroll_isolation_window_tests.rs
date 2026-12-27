//! Wheel isolation regression tests: inner bounded scrolls must scroll natively
//! without scrolling the outer page, and all 8 inner containers carry the guard.

use std::sync::Arc;

use gpui::{
    point, px, size, PlatformInput, Point, ScrollDelta, ScrollEvent, TestAppContext, TouchPhase,
    VisualTestContext,
};

use super::RootView;
use crate::app::{Message, NavSection};
use crate::views::test_store::{sample_chat, FakeStore};
use crate::views::ModelListItem;

fn draw_now(vtc: &mut VisualTestContext) {
    vtc.update(|window, cx| {
        window.draw(cx).clear(cx);
    });
}

fn wheel_at(pos: Point<gpui::Pixels>, delta_y: f32) -> PlatformInput {
    PlatformInput::Scroll(ScrollEvent {
        position: pos,
        delta: ScrollDelta::Pixels(point(px(0.0), px(delta_y))),
        modifiers: Default::default(),
        touch_phase: TouchPhase::Moved,
        source: gpui::ScrollSource::Pointer,
    })
}

fn dispatch_wheels(vtc: &mut VisualTestContext, pos: Point<gpui::Pixels>, delta_y: f32, n: usize) {
    for _ in 0..n {
        vtc.update(|window, cx| {
            window.dispatch_event(wheel_at(pos, delta_y), cx);
        });
        draw_now(vtc);
    }
}

fn mount(cx: &mut TestAppContext) -> (gpui::Entity<RootView>, &mut VisualTestContext) {
    cx.update(gpui_component::init);
    let store = Arc::new(FakeStore::with_chat_and_skills(sample_chat(1), Vec::new()));
    let (view, vtc) = cx.add_window_view(move |window, cx| RootView::new(store, window, cx));
    vtc.run_until_parked();
    (view, vtc)
}

fn assert_nonoverlap_pt(pt: Point<gpui::Pixels>, b: gpui::Bounds<gpui::Pixels>) -> bool {
    !(pt.x >= b.origin.x && pt.x <= b.right() && pt.y >= b.origin.y && pt.y <= b.bottom())
}

#[gpui::test]
fn model_menu_wheel_moves_only_inner_menu_not_active_model_page(cx: &mut TestAppContext) {
    let (view, vtc) = mount(cx);
    view.update(vtc, |v, cx| {
        v.dispatch(Message::Nav(NavSection::ActiveModel), cx);
        v.state.models = (0..30)
            .map(|i| ModelListItem {
                name: format!("model-{i}"),
                path: format!("/tmp/model-{i}.gguf"),
                size_bytes: 1_000_000_000,
                source: "test",
                publisher: None,
                engine: "llama.cpp",
                companions: Vec::new(),
            })
            .collect();
        v.state.model_menu_open = true;
        cx.notify();
    });
    vtc.simulate_resize(size(px(1280.0), px(560.0)));
    vtc.run_until_parked();
    draw_now(vtc);
    draw_now(vtc);

    let (inner_max, outer_max) = view.read_with(vtc, |v, _| {
        (
            v.model_menu_scroll.max_offset().y,
            v.active_model_scroll.max_offset().y,
        )
    });
    assert!(
        inner_max > px(120.0),
        "precondition inner menu overflows beyond wheel batch ({inner_max:?})"
    );
    assert!(
        outer_max > px(60.0),
        "precondition outer Launch page overflows ({outer_max:?})"
    );

    view.update(vtc, |v, _| {
        v.active_model_scroll.set_offset(point(px(0.0), px(-60.0)));
    });
    draw_now(vtc);
    draw_now(vtc);

    let inner_bounds = view.read_with(vtc, |v, _| v.model_menu_scroll.bounds());
    let top_vis = inner_bounds.origin.y.max(px(4.0));
    let bot_vis = inner_bounds.bottom().min(px(556.0));
    assert!(
        bot_vis > top_vis + px(8.0),
        "inner menu intersects window viewport ({inner_bounds:?})"
    );
    let inner_pt = point(inner_bounds.origin.x + px(30.0), (top_vis + bot_vis) / 2.0);
    assert!(
        inner_pt.y >= inner_bounds.origin.y && inner_pt.y <= inner_bounds.bottom(),
        "inner point inside inner menu bounds ({inner_pt:?} vs {inner_bounds:?})"
    );

    let (inner0, outer0) = view.read_with(vtc, |v, _| {
        (
            v.model_menu_scroll.offset().y,
            v.active_model_scroll.offset().y,
        )
    });
    assert!(
        outer0 < px(0.0),
        "non-zero initial outer offset ({outer0:?})"
    );
    dispatch_wheels(vtc, inner_pt, -20.0, 4);
    let (inner1, outer1) = view.read_with(vtc, |v, _| {
        (
            v.model_menu_scroll.offset().y,
            v.active_model_scroll.offset().y,
        )
    });
    assert_eq!(
        inner1,
        inner0 - px(80.0),
        "inner menu moves natively by exact 4 wheel deltas once ({inner0:?} -> {inner1:?})"
    );
    assert_eq!(
        outer1, outer0,
        "double scroll: wheel over model-menu moved outer active-model page ({outer0:?} -> {outer1:?})"
    );

    // Control arm: wheel over outer page outside inner menu still scrolls outer page.
    let outer_bounds = view.read_with(vtc, |v, _| v.active_model_scroll.bounds());
    let candidate_top = point(
        outer_bounds.origin.x + px(20.0),
        outer_bounds.origin.y + px(12.0),
    );
    let candidate_bottom = point(
        outer_bounds.origin.x + px(20.0),
        outer_bounds.bottom() - px(12.0),
    );
    let outer_pt = if assert_nonoverlap_pt(candidate_top, inner_bounds) {
        candidate_top
    } else {
        candidate_bottom
    };
    assert!(
        assert_nonoverlap_pt(outer_pt, inner_bounds),
        "outer control point outside inner menu"
    );
    dispatch_wheels(vtc, outer_pt, -20.0, 2);
    let outer_after_control = view.read_with(vtc, |v, _| v.active_model_scroll.offset().y);
    assert_ne!(
        outer_after_control, outer1,
        "control arm: outer page scrolls when wheeling outside inner menu"
    );
}

#[gpui::test]
fn mcp_tools_list_wheel_moves_only_inner_list_not_settings_scroll(cx: &mut TestAppContext) {
    cx.update(gpui_component::init);
    let store = Arc::new(FakeStore::default());
    if let Ok(mut rows) = store.mcp_rows.lock() {
        rows.push(crate::mcp_state::McpServerRowData {
            id: "srv-tools".to_string(),
            name: "srv-tools".to_string(),
            command: Some("/bin/echo".to_string()),
            enabled: true,
            status_label: "Connected".to_string(),
            status_line: "Connected (40 tools)".to_string(),
            ..Default::default()
        });
    }
    if let Ok(mut map) = store.mcp_cached_tool_map.lock() {
        map.insert(
            "srv-tools".to_string(),
            (0..40).map(|i| format!("tool_{i:02}")).collect(),
        );
    }
    let (view, vtc) = cx.add_window_view({
        let s = store.clone();
        move |window, cx| RootView::new(s, window, cx)
    });
    vtc.run_until_parked();
    view.update(vtc, |v, cx| v.open_mcp_page(cx));
    vtc.simulate_resize(size(px(1280.0), px(560.0)));
    vtc.run_until_parked();
    draw_now(vtc);

    // Scroll outer settings page until the Tools button is visible, then open the real panel.
    let outer_bounds = view.read_with(vtc, |v, _| v.settings_scroll.bounds());
    let outer_pt = point(
        (outer_bounds.origin.x + outer_bounds.size.width / 2.0).max(px(320.0)),
        px(60.0),
    );
    for _ in 0..12 {
        let btn_visible = vtc
            .debug_bounds("mcp-card-tools-srv-tools")
            .map(|b| b.origin.y >= px(20.0) && b.bottom() <= px(540.0))
            .unwrap_or(false);
        if btn_visible {
            break;
        }
        dispatch_wheels(vtc, outer_pt, -120.0, 2);
    }
    let btn_b = vtc
        .debug_bounds("mcp-card-tools-srv-tools")
        .unwrap_or_else(|| panic!("mcp-card-tools-srv-tools debug bounds missing"));
    vtc.simulate_click(btn_b.center(), gpui::Modifiers::default());
    vtc.run_until_parked();
    draw_now(vtc);
    draw_now(vtc);
    assert_eq!(
        view.read_with(vtc, |v, _| v.mcp_tool_panel.open_for.clone()),
        Some("srv-tools".to_string()),
        "Tools panel opened"
    );

    let (inner_max, outer_max) = view.read_with(vtc, |v, _| {
        (
            v.mcp_tools_list_scroll.max_offset().y,
            v.settings_scroll.max_offset().y,
        )
    });
    assert!(
        inner_max > px(120.0),
        "precondition MCP tool list overflows beyond wheel batch ({inner_max:?})"
    );
    assert!(
        outer_max > px(60.0),
        "precondition settings page overflows ({outer_max:?})"
    );

    let find_visible_row = |vtc: &mut VisualTestContext| -> Option<gpui::Bounds<gpui::Pixels>> {
        for i in 0..40 {
            let sel: &'static str = Box::leak(format!("mcp-tool-toggle-{i}").into_boxed_str());
            if let Some(b) = vtc.debug_bounds(sel) {
                if b.origin.y >= px(20.0) && b.bottom() <= px(540.0) {
                    return Some(b);
                }
            }
        }
        None
    };
    let mut row_b = find_visible_row(vtc);
    for _ in 0..12 {
        if row_b.is_some() {
            break;
        }
        dispatch_wheels(vtc, outer_pt, -120.0, 2);
        row_b = find_visible_row(vtc);
    }
    let row_b = row_b.unwrap_or_else(|| panic!("no visible MCP tool row after outer scroll"));
    let inner_x = (row_b.origin.x + px(20.0)).min(px(1260.0));
    assert!(inner_x >= row_b.origin.x && inner_x <= row_b.right());
    let inner_pt = point(inner_x, row_b.origin.y + row_b.size.height / 2.0);

    let (inner0, outer0) = view.read_with(vtc, |v, _| {
        (
            v.mcp_tools_list_scroll.offset().y,
            v.settings_scroll.offset().y,
        )
    });
    dispatch_wheels(vtc, inner_pt, -20.0, 4);
    let (inner1, outer1) = view.read_with(vtc, |v, _| {
        (
            v.mcp_tools_list_scroll.offset().y,
            v.settings_scroll.offset().y,
        )
    });
    assert_eq!(
        inner1,
        inner0 - px(80.0),
        "inner MCP tool list moves natively once ({inner0:?} -> {inner1:?})"
    );
    assert_eq!(
        outer1, outer0,
        "double scroll: wheel over MCP tool list moved settings-scroll ({outer0:?} -> {outer1:?})"
    );
}

#[test]
fn all_8_targeted_inner_scroll_containers_have_stop_propagation_guard() {
    let models_src = include_str!("models.rs");
    let settings_tools_src = include_str!("settings_mcp_tools_panel.rs");
    let uq_src = include_str!("user_question_card.rs");
    let sq_src = include_str!("send_queue_popover.rs");
    let root_src = include_str!("root/render/root_view.rs");
    let pal_src = include_str!("command_palette_view.rs");

    let pairs: [(&str, &str); 8] = [
        (models_src, ".id(\"model-menu\")"),
        (models_src, ".id(\"draft-menu\")"),
        (models_src, ".id(\"context-menu\")"),
        (settings_tools_src, ".id(\"mcp-tool-list-scroll\")"),
        (uq_src, ".id(\"user-question-card\")"),
        (sq_src, ".id(\"send-queue-list\")"),
        (root_src, ".id(\"error-full-text\")"),
        (pal_src, ".id(\"command-palette-options\")"),
    ];
    for (src, id_lit) in pairs {
        let start = src
            .find(id_lit)
            .unwrap_or_else(|| panic!("missing {id_lit}"));
        let rest = &src[start..];
        let end = rest.find(".overflow_y_scroll()").unwrap_or(0);
        assert!(end > 0 && end < 900, "bounded chain for {id_lit}");
        let chain = &rest[..end];
        assert!(
            chain.contains(".on_scroll") && chain.contains("stop_propagation"),
            "inner scroll container {id_lit} must carry .on_scroll cx.stop_propagation() guard"
        );
        assert!(
            chain.contains(".track_scroll"),
            "inner scroll container {id_lit} keeps .track_scroll observation"
        );
    }
}
