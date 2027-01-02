use super::*;
use tessari_chat_infrastructure::tools::is_read_only;

#[test]
fn focus_auto_caps_budget_and_preserves_non_auto_modes_exactly() {
    let full_auto = offered_tools_for_mode(ComposerMode::Auto);
    assert_eq!(full_auto.len(), 42);
    let focused = focus_tools_for_turn(
        ComposerMode::Auto,
        "Create helper.py and app.py with write and read them back.",
    );
    assert!(!focused.is_empty());
    assert!(
        focused.len() <= AUTO_TURN_TOOL_BUDGET,
        "focused budget: {}",
        focused.len()
    );
    assert!(focused.iter().all(|t| !t.name.is_empty()));

    assert_eq!(
        focus_tools_for_turn(ComposerMode::ChatOnly, "table image web"),
        Vec::new()
    );
    for mode in [ComposerMode::ReadOnly, ComposerMode::AskFirst] {
        assert_eq!(
            focus_tools_for_turn(mode, "table image web"),
            offered_tools_for_mode(mode)
        );
    }
    assert!(offered_tools_for_mode(ComposerMode::ReadOnly)
        .iter()
        .all(|t| is_read_only(&t.name)));
}

#[test]
fn focus_every_catalog_tool_is_summonable_by_name_and_natural_intent() {
    for spec in tessari_chat_infrastructure::tools::tool_specs() {
        let named = format!("Please call the {} tool for this step.", spec.name);
        let focused = focus_tools_for_turn(ComposerMode::Auto, &named);
        assert!(
            focused.iter().any(|t| t.name == spec.name),
            "naming {} must offer it in focused Auto set, got {:?}",
            spec.name,
            focused.iter().map(|t| &t.name).collect::<Vec<_>>()
        );
    }
    let table = focus_tools_for_turn(
        ComposerMode::Auto,
        "Draw a small comparison table of scores",
    );
    assert!(table.iter().any(|t| t.name == "draw_table"));
    let img = focus_tools_for_turn(
        ComposerMode::Auto,
        "Inspect this PNG screenshot image and tell its color",
    );
    assert!(img.iter().any(|t| t.name == "read_image"));
    let web = focus_tools_for_turn(
        ComposerMode::Auto,
        "Fetch the URL https://example.com with web_fetch",
    );
    assert!(web.iter().any(|t| t.name == "web_fetch"));
}

#[test]
fn focus_coding_prompt_keeps_fs_and_shell_tools_with_nonempty_content() {
    let prompt = "Use write to create helper.py with add(a,b) and write to create app.py printing add(sys.argv[1], sys.argv[2]); then read app.py, run python3 app.py and summarize.";
    let focused = focus_tools_for_turn(ComposerMode::Auto, prompt);
    for needed in ["write", "read", "bash"] {
        assert!(
            focused.iter().any(|t| t.name == needed),
            "missing {needed} in {:?}",
            focused.iter().map(|t| &t.name).collect::<Vec<_>>()
        );
    }
    assert!(focused.len() <= AUTO_TURN_TOOL_BUDGET);
    assert_eq!(
        focused,
        focus_tools_for_turn(ComposerMode::Auto, prompt),
        "deterministic order"
    );
}

#[test]
fn focus_domain_families_surface_together_within_budget() {
    let goal = focus_tools_for_turn(
        ComposerMode::Auto,
        "Call create_goal then get_goal then update_goal to complete.",
    );
    for t in ["create_goal", "get_goal", "update_goal"] {
        assert!(goal.iter().any(|s| s.name == t), "goal family missing {t}");
    }
    let deleg = focus_tools_for_turn(
        ComposerMode::Auto,
        "Call list_subagent_models and list_agents, do not spawn subagent.",
    );
    for t in ["list_subagent_models", "list_agents"] {
        assert!(
            deleg.iter().any(|s| s.name == t),
            "delegation family missing {t}"
        );
    }
    let editor = focus_tools_for_turn(
        ComposerMode::Auto,
        "Use str_replace_editor view then working_directory.",
    );
    for t in ["str_replace_editor", "working_directory"] {
        assert!(
            editor.iter().any(|s| s.name == t),
            "editor family missing {t}"
        );
    }
}
