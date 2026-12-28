use super::{agent_system_prompt_for, focus_tools_for_turn, AUTO_TURN_TOOL_BUDGET, FOCUS_CORE};
use tessari_chat_ui::ComposerMode;

#[test]
fn test_auto_initial_focus_always_offers_both_web_tools_without_growing_budget() {
    let prompts = [
        "Добавь обработку ошибок в модуль авторизации",
        "Найди в интернете свежую версию tokenizers и обнови зависимость",
        "Поищи в сети документацию по reqwest",
        "Погугли последние релизы gpui и сравни",
        "Найди онлайн пример работы с tokio select",
        "What is the latest version of reqwest? Look it up online.",
        "Search online for the current GPUI release notes",
        "Fetch this URL https://example.com/spec and summarize",
        "Refactor parser in src/lib.rs and run tests",
        "Проверь код и при необходимости уточни в интернете поведение функции",
    ];
    for prompt in prompts {
        let focused = focus_tools_for_turn(ComposerMode::Auto, prompt);
        let names: Vec<&str> = focused.iter().map(|s| s.name.as_str()).collect();
        assert_eq!(
            focused.len(),
            AUTO_TURN_TOOL_BUDGET,
            "Auto content budget must stay exactly {AUTO_TURN_TOOL_BUDGET} for {prompt:?}, got {names:?}"
        );
        for core in FOCUS_CORE {
            assert!(
                names.contains(&core),
                "core tool {core} starved for {prompt:?}: {names:?}"
            );
        }
        assert!(
            names.contains(&"web_fetch"),
            "web_fetch missing on initial Auto offer for {prompt:?}: {names:?}"
        );
        assert!(
            names.contains(&"web_search"),
            "web_search missing on initial Auto offer for {prompt:?}: {names:?}"
        );
    }
}

#[test]
fn test_non_auto_modes_and_catalog_unchanged_and_explicit_tools_beat_web_priority() {
    assert_eq!(
        focus_tools_for_turn(ComposerMode::ChatOnly, "web search").len(),
        0
    );
    assert_eq!(
        focus_tools_for_turn(ComposerMode::ReadOnly, "web search").len(),
        24
    );
    assert_eq!(
        focus_tools_for_turn(ComposerMode::AskFirst, "web search").len(),
        39
    );
    assert_eq!(tessari_chat_infrastructure::tools::tool_specs().len(), 39);

    let explicit = focus_tools_for_turn(
        ComposerMode::Auto,
        "Call draw_table and present and working_directory and create_goal for this step.",
    );
    let names: Vec<&str> = explicit.iter().map(|s| s.name.as_str()).collect();
    for needed in ["draw_table", "present", "working_directory", "create_goal"] {
        assert!(
            names.contains(&needed),
            "explicitly named {needed} must beat default web priority: {names:?}"
        );
    }
}

#[test]
fn test_coding_system_prompt_instructs_parallel_independent_tool_calls() {
    let prompt = agent_system_prompt_for(ComposerMode::Auto, Some("/tmp")).unwrap_or_default();
    assert!(
        prompt.contains("in parallel") && prompt.contains("independent"),
        "coding system prompt must instruct parallel independent tool calls: {prompt}"
    );
}
