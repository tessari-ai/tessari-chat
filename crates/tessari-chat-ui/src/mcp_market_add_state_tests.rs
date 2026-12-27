//! Pure state and label tests for per-entry MCP Market add busy and delete busy recovery.

use super::mcp_market::{market_add_button_label, McpMarketMsg, McpMarketState, MCP_CATALOG};
use super::mcp_state::{McpPageMsg, McpPageState};

#[test]
fn test_playwright_and_all_npx_catalog_entries_are_non_interactive() {
    let pw = MCP_CATALOG
        .iter()
        .find(|e| e.id == "playwright")
        .expect("pw entry");
    assert_eq!(pw.args, &["-y", "@playwright/mcp@latest"]);
    for e in MCP_CATALOG.iter().filter(|e| e.command == Some("npx")) {
        assert_eq!(
            e.args.first().copied(),
            Some("-y"),
            "npx entry {} must pass non-interactive -y flag",
            e.id
        );
    }
}

#[test]
fn test_market_add_is_per_entry_and_does_not_set_global_page_busy() {
    let mut page = McpPageState::default();
    page.update(McpPageMsg::Market(McpMarketMsg::AddStarted(
        "memory".to_string(),
    )));
    assert!(page.market.is_adding("memory"), "memory marked in-flight");
    assert!(
        !page.market.is_adding("notion"),
        "other entries not in-flight"
    );
    assert!(
        !page.busy,
        "market add must not set global page busy (keeps other buttons clickable)"
    );

    page.update(McpPageMsg::Market(McpMarketMsg::AddStarted(
        "notion".to_string(),
    )));
    page.update(McpPageMsg::Market(McpMarketMsg::AddFailed(
        "memory".to_string(),
        "install failed detail".to_string(),
    )));
    assert!(
        !page.market.is_adding("memory"),
        "failed entry leaves in-flight set"
    );
    assert!(
        page.market.is_adding("notion"),
        "other in-flight entry untouched by sibling failure"
    );
    assert_eq!(page.market.error.as_deref(), Some("install failed detail"));

    page.update(McpPageMsg::Market(McpMarketMsg::AddSucceeded(
        "notion".to_string(),
        Vec::new(),
    )));
    assert!(
        !page.market.is_adding("notion"),
        "succeeded entry leaves in-flight set"
    );

    assert_eq!(market_add_button_label(true), "Adding...");
    assert_eq!(market_add_button_label(false), "Add");

    // Independent McpMarketState also tracks set directly.
    let mut ms = McpMarketState::default();
    ms.apply(McpMarketMsg::AddStarted("fetch".to_string()));
    assert!(ms.is_adding("fetch"));
}
