//! Focused unit tests for `tool_dispatch::parity` helpers.

use super::parity::{
    is_host_dispatchable_tool, search_dispatchable_catalog_tools, tool_search_catalog_result_text,
};

#[test]
fn read_image_dispatch_parity_predicate_and_search_filter() {
    assert!(is_host_dispatchable_tool("read_image"));
    assert!(is_host_dispatchable_tool("create_goal"));
    assert!(is_host_dispatchable_tool("get_goal"));
    assert!(is_host_dispatchable_tool("update_goal"));
    assert!(is_host_dispatchable_tool("skill"));
    assert!(is_host_dispatchable_tool("read_skill_ref"));
    assert!(!is_host_dispatchable_tool("nonexistent_tool_xyz_123"));

    let mut pool = crate::loop_guard::offered_tools_for_mode(tessari_chat_ui::ComposerMode::Auto);
    pool.push(tessari_chat_core::engines::ToolSpec {
        name: "nonexistent_tool_xyz_123".to_string(),
        description: "phantom".to_string(),
        parameters_json: "{}".to_string(),
    });
    let found = search_dispatchable_catalog_tools(&pool, &[], "", true);
    assert!(found.iter().all(|s| s.name != "nonexistent_tool_xyz_123"));
    assert!(found.iter().any(|s| s.name == "read_image"));
}

#[test]
fn read_image_dispatch_parity_result_text_names_equal_shown_blocks() {
    let pool = crate::loop_guard::offered_tools_for_mode(tessari_chat_ui::ComposerMode::Auto);
    let added = search_dispatchable_catalog_tools(&pool, &[], "", true);
    assert!(added.len() > 8);
    let text = tool_search_catalog_result_text(&added, 14);
    assert_eq!(text.matches("Parameters (JSON schema):").count(), 8);
    let names_line = text
        .lines()
        .find(|l| l.starts_with("Matching tool names: "))
        .expect("names line");
    let names: Vec<&str> = names_line
        .trim_start_matches("Matching tool names: ")
        .split(", ")
        .collect();
    assert_eq!(names.len(), 8);
    for n in &names {
        assert!(
            text.contains(&format!("Tool: {n}\n")),
            "shown block for {n}"
        );
    }
}
