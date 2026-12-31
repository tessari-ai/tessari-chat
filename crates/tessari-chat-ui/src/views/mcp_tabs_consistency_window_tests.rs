//! Window test: MCP settings tabs use shared Server-style tabs (`R-009`).

use std::sync::Arc;

use gpui::{TestAppContext, VisualTestContext};

use crate::app::{Message, NavSection, SettingsScreen};
use crate::mcp_market::McpPageTab;
use crate::views::test_store::FakeStore;
use crate::views::RootView;

fn draw_now(vtc: &mut VisualTestContext) {
    vtc.update(|window, cx| {
        window.draw(cx).clear(cx);
    });
}

fn click_selector(vtc: &mut VisualTestContext, selector: &'static str) {
    let b = vtc
        .debug_bounds(selector)
        .unwrap_or_else(|| panic!("expected selector {selector} rendered"));
    vtc.simulate_click(b.center(), gpui::Modifiers::default());
    vtc.run_until_parked();
    draw_now(vtc);
}

#[gpui::test]
fn mcp_tabs_share_server_tab_label_and_switch_without_bracket_markers(cx: &mut TestAppContext) {
    cx.update(gpui_component::init);
    let store = Arc::new(FakeStore::default());
    let (view, vtc) = cx.add_window_view(move |window, cx| RootView::new(store, window, cx));
    vtc.run_until_parked();
    view.update(vtc, |v, cx| {
        v.dispatch(Message::Nav(NavSection::Settings), cx);
        v.dispatch(Message::SetSettingsScreen(SettingsScreen::Mcp), cx);
    });
    vtc.simulate_resize(gpui::size(gpui::px(1600.0), gpui::px(3600.0)));
    vtc.run_until_parked();
    draw_now(vtc);

    assert_eq!(super::page_tabs::page_tab_label("Servers"), "Servers");
    assert_eq!(super::page_tabs::page_tab_label("Market"), "Market");
    assert!(vtc.debug_bounds("mcp-tab-Servers").is_some());
    assert!(vtc.debug_bounds("mcp-tab-Market").is_some());

    click_selector(vtc, "mcp-tab-Market");
    assert_eq!(
        view.read_with(vtc, |v, _| v.state.mcp.market.tab),
        McpPageTab::Market
    );
    assert!(vtc.debug_bounds("mcp-market-panel").is_some());

    click_selector(vtc, "mcp-tab-Servers");
    assert_eq!(
        view.read_with(vtc, |v, _| v.state.mcp.market.tab),
        McpPageTab::Servers
    );
    assert!(vtc.debug_bounds("mcp-market-panel").is_none());
    assert_eq!(crate::app::sidebar_more_nav().len(), 4);
}
