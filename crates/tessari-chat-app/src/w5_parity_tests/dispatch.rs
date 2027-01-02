use serde_json::json;
use tessari_chat_storage::Storage;
use tessari_chat_ui::views::ChatStore;
use tessari_chat_ui::ComposerMode;

use crate::loop_guard::{offered_tools_for_mode, search_catalog_tools};
use crate::stream_error_survival_tests::build_store_with_engine;

use super::support::{drain_stream, scripted_engine, unique_tmp};

#[test]
fn read_image_tool_search_load_all_names_match_shown_schemas_and_pool_dispatchable() {
    crate::runtime::tokio_runtime().block_on(async {
        let base = unique_tmp("ts-parity");
        let storage = Storage::in_memory().await.expect("in_memory storage");
        let engine = scripted_engine(true, [("tool_search".to_string(), r#"{"query":"zzzz-no-match","load_all":true}"#.to_string())]);
        let store = build_store_with_engine(&base, &storage, engine);
        let chat = store.create_chat(None).await.expect("create chat");
        drain_stream(&store, chat.id(), "Find tools in catalog").await;

        let persisted = storage
            .chats()
            .get_chat(chat.id())
            .await
            .expect("get chat")
            .messages()
            .to_vec();
        let ts_row = persisted
            .iter()
            .map(|m| m.content())
            .find(|c| c.contains("[tool tool_search"))
            .expect("tool_search result persisted");
        let schema_blocks = ts_row.matches("Parameters (JSON schema):").count();
        assert_eq!(schema_blocks, 8, "load_all shows 8 schemas: {ts_row}");
        let names_line = ts_row.lines().find(|l| l.starts_with("Matching tool names: ")).expect("Matching tool names line");
        let listed: Vec<&str> = names_line
            .trim_start_matches("Matching tool names: ")
            .split(", ")
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        assert_eq!(
            listed.len(),
            schema_blocks,
            "every advertised callable name in Matching tool names must have its schema shown (or be callable from schema): {listed:?}"
        );
        for n in &listed {
            assert!(ts_row.contains(&format!("Tool: {n}\n")), "name {n} has shown Tool block: {ts_row}");
        }
        let _ = std::fs::remove_dir_all(&base);
    });

    // Parity audit across every catalog candidate in pool + goal family real execution.
    let dir = unique_tmp("parity-audit");
    std::fs::create_dir_all(&dir).expect("mkdir audit");
    let goal_store = tessari_chat_infrastructure::tools::shared_goal_store();
    let ctx = tessari_chat_infrastructure::tools::ToolSessionContext {
        ui_panel_port: None,
        ui_owner_chat_id: None,
        owner: Some("w5-parity-audit-owner"),
        image_route: Some(tessari_chat_infrastructure::tools::ImageRouteInfo {
            model_label: "audit".to_string(),
            supports_images: true,
        }),
        goal_authority: tessari_chat_infrastructure::tools::GoalAuthority::DirectHuman,
        goal_store,
        cancel: None,
    };
    for mode in [
        ComposerMode::Auto,
        ComposerMode::ReadOnly,
        ComposerMode::AskFirst,
    ] {
        let pool = offered_tools_for_mode(mode);
        let loaded = search_catalog_tools(&pool, &[], "", true);
        for spec in &loaded {
            if tessari_chat_infrastructure::tools::is_skill_tool(&spec.name) {
                continue;
            }
            let out = tessari_chat_infrastructure::tools::execute_tool_session(
                &spec.name,
                "{}",
                dir.to_str(),
                &[],
                &ctx,
            );
            let text = out.result.unwrap_or_else(|e| e);
            assert!(
                !text.contains("unknown tool:"),
                "tool_search pool candidate {} must never hit unknown tool dispatch: {text}",
                spec.name
            );
        }
    }
    let create_args = json!({"objective": "W5 parity audit goal"}).to_string();
    let c_out = tessari_chat_infrastructure::tools::execute_tool_session(
        "create_goal",
        &create_args,
        dir.to_str(),
        &[],
        &ctx,
    )
    .result;
    assert!(
        c_out.is_ok(),
        "create_goal dispatches successfully: {c_out:?}"
    );
    let g_out = tessari_chat_infrastructure::tools::execute_tool_session(
        "get_goal",
        "{}",
        dir.to_str(),
        &[],
        &ctx,
    )
    .result;
    assert!(g_out.is_ok(), "get_goal dispatches successfully: {g_out:?}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn read_image_tool_search_discovered_goal_tool_dispatches_by_native_call() {
    crate::runtime::tokio_runtime().block_on(async {
        let base = unique_tmp("ts-dispatch");
        let storage = Storage::in_memory().await.expect("in_memory storage");
        let engine = scripted_engine(
            true,
            [
                (
                    "tool_search".to_string(),
                    r#"{"query":"get_goal"}"#.to_string(),
                ),
                ("get_goal".to_string(), "{}".to_string()),
            ],
        );
        let store = build_store_with_engine(&base, &storage, engine);
        let chat = store.create_chat(None).await.expect("create chat");
        drain_stream(&store, chat.id(), "Search then call goal tool").await;

        let persisted = storage
            .chats()
            .get_chat(chat.id())
            .await
            .expect("get chat")
            .messages()
            .to_vec();
        assert!(persisted
            .iter()
            .any(|m| m.content().contains("[tool tool_search")
                && m.content().contains("Tool: get_goal")));
        let g_rows: Vec<&str> = persisted
            .iter()
            .map(|m| m.content())
            .filter(|c| c.contains("[tool get_goal"))
            .collect();
        assert_eq!(g_rows.len(), 1, "get_goal executed once: {persisted:?}");
        assert!(
            !g_rows[0].contains("no such tool") && !g_rows[0].contains("unknown tool"),
            "no unknown-tool rejection: {}",
            g_rows[0]
        );
        let _ = std::fs::remove_dir_all(&base);
    });
}
