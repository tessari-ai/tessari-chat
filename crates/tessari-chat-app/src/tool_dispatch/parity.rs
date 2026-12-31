//! Pure catalog filtering and result formatting with host dispatch parity (C15 / CB-15).

use tessari_chat_core::engines::ToolSpec;

/// True when host stream dispatcher has a real execution path for `name`
/// (native catalog/session tools in `tool_specs()` or skill-registry tools).
pub(crate) fn is_host_dispatchable_tool(name: &str) -> bool {
    if tessari_chat_infrastructure::tools::is_skill_tool(name) {
        return true;
    }
    tessari_chat_infrastructure::tools::tool_specs()
        .iter()
        .any(|spec| spec.name == name)
}

/// Catalog matches restricted to tools with verified host dispatch paths (never meta itself).
pub(crate) fn search_dispatchable_catalog_tools(
    pool: &[ToolSpec],
    offered: &[ToolSpec],
    query: &str,
    load_all: bool,
) -> Vec<ToolSpec> {
    crate::loop_guard::search_catalog_tools(pool, offered, query, load_all)
        .into_iter()
        .filter(|spec| is_host_dispatchable_tool(&spec.name))
        .collect()
}

/// Formats `tool_search` result text so `Matching tool names` lists EXACTLY the tools
/// whose full schemas are shown below (never advertises unshown names without schema).
pub(crate) fn tool_search_catalog_result_text(added: &[ToolSpec], visible_native: usize) -> String {
    let n_added = added.len();
    if n_added == 0 {
        return format!(
            "No additional tools matched ({visible_native} native tools currently offered). Call an offered tool or pass a broader query / load_all: true."
        );
    }
    let shown_specs: Vec<&ToolSpec> = added.iter().take(8).collect();
    let mut blocks = String::new();
    for spec in &shown_specs {
        let short_desc = spec.description.lines().next().unwrap_or("");
        blocks.push_str(&format!(
            "Tool: {}\nDescription: {}\nParameters (JSON schema): {}\n\n",
            spec.name, short_desc, spec.parameters_json
        ));
    }
    let more_note = if n_added > 8 {
        format!(
            "\nShowing 8 of {n_added} matches; call tool_search with a more specific query to load other schemas."
        )
    } else {
        String::new()
    };
    let names = shown_specs
        .iter()
        .map(|s| s.name.as_str())
        .collect::<Vec<_>>()
        .join(", ");
    format!(
        "Loaded {shown} of {n_added} matching tools - call by exact name on your next step using these schemas (top-level tools list kept unchanged). Catalog tools called by exact name are dispatched by the host.\nMatching tool names: {names}\n\n{blocks}{more_note}",
        shown = shown_specs.len()
    )
}
