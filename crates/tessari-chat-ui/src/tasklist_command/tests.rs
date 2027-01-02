use super::*;

fn items(texts: &[&str]) -> Vec<crate::TaskItem> {
    texts
        .iter()
        .enumerate()
        .map(|(i, t)| crate::TaskItem {
            content: (*t).to_string(),
            done: i % 2 == 0,
        })
        .collect()
}

fn expect_err(res: Option<Result<TasklistCommand, String>>) {
    match res {
        Some(Err(msg)) => assert!(!msg.is_empty(), "usage error message must be non-empty"),
        other => panic!("expected usage error Some(Err(_)), got {other:?}"),
    }
}

#[test]
fn pure_parse_add_appends_plain_words_without_position() {
    assert_eq!(
        parse_tasklist_command("/tasklist-add buy milk and eggs"),
        Some(Ok(TasklistCommand::Add {
            text: "buy milk and eggs".to_string(),
            position: None,
        }))
    );
}

#[test]
fn pure_parse_add_alias_and_outer_braces_tolerated() {
    assert_eq!(
        parse_tasklist_command("/tasklist-add {ship release notes}"),
        Some(Ok(TasklistCommand::Add {
            text: "ship release notes".to_string(),
            position: None,
        }))
    );
    assert_eq!(
        parse_tasklist_command("/tasklist-add {insert me} 2"),
        Some(Ok(TasklistCommand::Add {
            text: "insert me".to_string(),
            position: Some(2),
        }))
    );
}

#[test]
fn pure_parse_add_position_zero_is_usage_error() {
    expect_err(parse_tasklist_command("/tasklist-add write docs 0"));
}

#[test]
fn pure_parse_add_missing_or_empty_text_is_usage_error() {
    expect_err(parse_tasklist_command("/tasklist-add"));
    expect_err(parse_tasklist_command("/tasklist-add {}"));
    expect_err(parse_tasklist_command("/tasklist-add {   }"));
}

#[test]
fn pure_parse_non_tasklist_strings_return_none() {
    for s in [
        "hello world",
        "/tasklist-show-all",
        "/task-list-addition x",
        "/task-list-add x",
        "/tasklist",
        "/mcp list",
        "/compact",
    ] {
        assert_eq!(
            parse_tasklist_command(s),
            None,
            "non-tasklist input must return None: {s}"
        );
    }
}

#[test]
fn pure_parse_show_accepts_trimmed_form() {
    assert_eq!(
        parse_tasklist_command("/tasklist-show"),
        Some(Ok(TasklistCommand::Show))
    );
    assert_eq!(
        parse_tasklist_command("  /tasklist-show   "),
        Some(Ok(TasklistCommand::Show))
    );
}

#[test]
fn pure_parse_update_done_open_toggle_positions() {
    assert_eq!(
        parse_tasklist_command("/tasklist-update 2 done"),
        Some(Ok(TasklistCommand::Update(TasklistUpdate::SetDone(2))))
    );
    assert_eq!(
        parse_tasklist_command("/tasklist-update 3 open"),
        Some(Ok(TasklistCommand::Update(TasklistUpdate::SetOpen(3))))
    );
    assert_eq!(
        parse_tasklist_command("/tasklist-update 1 toggle"),
        Some(Ok(TasklistCommand::Update(TasklistUpdate::Toggle(1))))
    );
}

#[test]
fn pure_parse_update_text_replaces_non_empty() {
    assert_eq!(
        parse_tasklist_command("/tasklist-update 1 new title here"),
        Some(Ok(TasklistCommand::Update(TasklistUpdate::SetText(
            1,
            "new title here".to_string()
        ))))
    );
    assert_eq!(
        parse_tasklist_command("/tasklist-update 2 {wrapped title}"),
        Some(Ok(TasklistCommand::Update(TasklistUpdate::SetText(
            2,
            "wrapped title".to_string()
        ))))
    );
}

#[test]
fn pure_parse_update_invalid_position_and_missing_action_usage() {
    expect_err(parse_tasklist_command("/tasklist-update 0 done"));
    expect_err(parse_tasklist_command("/tasklist-update abc done"));
    expect_err(parse_tasklist_command("/tasklist-update 2"));
}

#[test]
fn pure_parse_bare_update_maps_to_sync_show() {
    assert_eq!(
        parse_tasklist_command("/tasklist-update"),
        Some(Ok(TasklistCommand::Update(TasklistUpdate::SyncShow)))
    );
}

#[test]
fn pure_apply_add_appends_inserts_and_clamps_above_end() {
    let base = items(&["a", "b"]);
    let Ok(TasklistApply::Mutated { tasks, .. }) = apply_tasklist_command(
        &base,
        &TasklistCommand::Add {
            text: "tail".into(),
            position: None,
        },
    ) else {
        panic!("append must return Mutated");
    };
    assert_eq!(
        tasks.iter().map(|t| t.content.as_str()).collect::<Vec<_>>(),
        vec!["a", "b", "tail"]
    );

    let Ok(TasklistApply::Mutated { tasks, .. }) = apply_tasklist_command(
        &base,
        &TasklistCommand::Add {
            text: "first".into(),
            position: Some(1),
        },
    ) else {
        panic!("position 1 must return Mutated");
    };
    assert_eq!(
        tasks.iter().map(|t| t.content.as_str()).collect::<Vec<_>>(),
        vec!["first", "a", "b"]
    );

    let Ok(TasklistApply::Mutated { tasks, .. }) = apply_tasklist_command(
        &base,
        &TasklistCommand::Add {
            text: "clamped".into(),
            position: Some(99),
        },
    ) else {
        panic!("overflow position must clamp to end Mutated");
    };
    assert_eq!(
        tasks.iter().map(|t| t.content.as_str()).collect::<Vec<_>>(),
        vec!["a", "b", "clamped"]
    );
}

#[test]
fn pure_apply_invalid_add_non_mutating_and_utf8_cap() {
    let base = items(&["a", "b"]);
    assert!(apply_tasklist_command(
        &base,
        &TasklistCommand::Add {
            text: "x".into(),
            position: Some(0)
        },
    )
    .is_err());
    assert!(apply_tasklist_command(
        &base,
        &TasklistCommand::Add {
            text: "   ".into(),
            position: None
        },
    )
    .is_err());
    assert_eq!(base, items(&["a", "b"]));

    let long_text = "я".repeat(600);
    let Some(Ok(TasklistCommand::Add { text, .. })) =
        parse_tasklist_command(&format!("/tasklist-add {long_text}"))
    else {
        panic!("valid long text must parse");
    };
    assert_eq!(
        text.chars().count(),
        500,
        "UTF-8 cap must be 500 chars on char boundary"
    );
}

#[test]
fn pure_apply_update_states_text_and_refuses_invalid_position() {
    let base = items(&["one", "two"]);
    let run = |u: TasklistUpdate| apply_tasklist_command(&base, &TasklistCommand::Update(u));
    let Ok(TasklistApply::Mutated { tasks, .. }) = run(TasklistUpdate::SetDone(2)) else {
        panic!("SetDone must mutate");
    };
    assert!(tasks[1].done);
    let Ok(TasklistApply::Mutated { tasks, .. }) = run(TasklistUpdate::Toggle(1)) else {
        panic!("Toggle must mutate");
    };
    assert!(!tasks[0].done);
    let Ok(TasklistApply::Mutated { tasks, .. }) =
        run(TasklistUpdate::SetText(1, "renamed".into()))
    else {
        panic!("SetText must mutate");
    };
    assert_eq!(tasks[0].content, "renamed");
    assert!(run(TasklistUpdate::SetDone(99)).is_err());
    assert!(run(TasklistUpdate::Toggle(0)).is_err());
    assert!(run(TasklistUpdate::SetText(1, "".into())).is_err());
    assert_eq!(base, items(&["one", "two"]));
}

#[test]
fn pure_apply_show_and_sync_non_mutating() {
    let base = items(&["a"]);
    assert_eq!(
        apply_tasklist_command(&base, &TasklistCommand::Show),
        Ok(TasklistApply::Show)
    );
    assert_eq!(
        apply_tasklist_command(&base, &TasklistCommand::Update(TasklistUpdate::SyncShow)),
        Ok(TasklistApply::Sync)
    );
    assert_eq!(base, items(&["a"]));
}
