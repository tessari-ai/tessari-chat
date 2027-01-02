//! Wiring tests for `execute_tool_session` (goal authority, cwd change, image route, present).

use serde_json::Value;

use super::goal_ops::{start_next_goal_round, GoalStore};
use super::{
    execute_tool, execute_tool_session, GoalAuthority, ImageRouteInfo, ToolSessionContext,
};

#[test]
fn b2_execute_tool_session_dispatches_b2_tools_with_context_effects() {
    let dir = std::env::temp_dir().join(format!("b2-wire-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("sub")).expect("mkdir sub");
    std::fs::write(dir.join("a.txt"), b"alpha").expect("write a");
    let mut png = vec![137u8, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13];
    png.extend_from_slice(b"IHDR");
    png.extend_from_slice(&8u32.to_be_bytes());
    png.extend_from_slice(&6u32.to_be_bytes());
    png.extend_from_slice(&[0, 0, 0, 0]);
    std::fs::write(dir.join("img.png"), &png).expect("write png");
    let root_str = dir
        .canonicalize()
        .expect("canon")
        .to_string_lossy()
        .to_string();

    let store = GoalStore::new();
    let sk = "b2-wiring-session";
    let ctx = ToolSessionContext {
        ui_panel_port: None,
        ui_owner_chat_id: None,
        owner: Some(sk),
        image_route: Some(ImageRouteInfo {
            model_label: "vision".to_string(),
            supports_images: true,
        }),
        goal_authority: GoalAuthority::DirectHuman,
        goal_store: &store,
        cancel: None,
    };

    let get = execute_tool_session("get_goal", "{}", Some(&root_str), &[], &ctx);
    assert_eq!(get.result.expect("get_goal via session"), "{\"goal\":null}");
    assert!(get.deferred_notice.is_none());

    let created = execute_tool_session(
        "create_goal",
        r#"{"objective":"Via dispatch","max_goal_rounds":3}"#,
        Some(&root_str),
        &[],
        &ctx,
    )
    .result
    .expect("create_goal via session");
    let cv: Value = serde_json::from_str(&created).expect("json");
    assert_eq!(cv["goal"]["objective"], "Via dispatch");

    let start = start_next_goal_round(sk, &store).expect("round 1 admitted");
    let round_ctx = ToolSessionContext {
        ui_panel_port: None,
        ui_owner_chat_id: None,
        owner: Some(sk),
        image_route: None,
        goal_authority: GoalAuthority::GoalRound {
            goal_id: start.goal_id.clone(),
            revision: start.revision,
            round: start.round,
        },
        goal_store: &store,
        cancel: None,
    };
    let completed = execute_tool_session(
        "update_goal",
        &format!(
            "{{\"goal_id\":\"{}\",\"revision\":{},\"action\":\"complete\"}}",
            start.goal_id, start.revision
        ),
        Some(&root_str),
        &[],
        &round_ctx,
    );
    assert!(
        completed
            .result
            .expect("complete in goal round")
            .contains("\"phase\":\"complete\""),
        "complete result expected"
    );
    assert!(
        completed
            .deferred_notice
            .as_deref()
            .is_some_and(|n| n.starts_with("<goal_complete>\n")),
        "goal-round complete must return wrapup deferred notice: {:?}",
        completed.deferred_notice
    );
    assert!(
        start_next_goal_round(sk, &store).is_none(),
        "completed goal disarms auto-continuation"
    );

    let cd = execute_tool_session(
        "working_directory",
        r#"{"cd":"sub"}"#,
        Some(&root_str),
        &[],
        &ctx,
    );
    let cd_dir = cd.result.expect("cd sub via session");
    assert!(cd_dir.ends_with("sub"), "{cd_dir}");
    assert_eq!(
        cd.new_working_dir.as_deref(),
        Some(cd_dir.as_str()),
        "working_directory cd must surface new_working_dir to persist"
    );

    let presented = execute_tool_session(
        "present",
        r#"{"files":[{"path":"a.txt","description":"doc"}]}"#,
        Some(&root_str),
        &[],
        &ctx,
    )
    .result
    .expect("present via session");
    assert!(presented.starts_with("Presented "), "{presented}");

    let img = execute_tool_session(
        "read_image",
        r#"{"file_path":"img.png"}"#,
        Some(&root_str),
        &[],
        &ctx,
    )
    .result
    .expect("read_image via session with vision route");
    assert!(img.contains("<type>image</type>"), "{img}");

    let blind_ctx = ToolSessionContext {
        ui_panel_port: None,
        ui_owner_chat_id: None,
        owner: Some(sk),
        image_route: None,
        goal_authority: GoalAuthority::DirectHuman,
        goal_store: &store,
        cancel: None,
    };
    assert_eq!(
        execute_tool_session(
            "read_image",
            r#"{"file_path":"img.png"}"#,
            Some(&root_str),
            &[],
            &blind_ctx,
        )
        .result
        .unwrap_err(),
        "cannot read \"img.png\" as an image: the current model route could not be resolved"
    );

    // Legacy wrapper defaults to no image route (exact refusal) and direct-human authority.
    assert_eq!(
        execute_tool("get_goal", "{}", Some(&root_str)).expect("legacy get_goal"),
        "{\"goal\":null}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}
