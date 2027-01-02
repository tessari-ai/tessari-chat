use super::*;

const EXPECTED_LEGACY_SCHEMA: &str = "{\"type\":\"object\",\"properties\":{\"questions\":{\"type\":\"array\",\"description\":\"Questions to ask the user before continuing.\",\"items\":{\"type\":\"object\",\"additionalProperties\":true,\"properties\":{\"id\":{\"type\":\"string\",\"description\":\"Stable id for this question; echoed in the answer.\"},\"question\":{\"type\":\"string\",\"description\":\"The specific question to ask the user.\"},\"header\":{\"type\":\"string\",\"description\":\"Optional short heading for the question, such as \\\"Confirm\\\" or \\\"Choose Mode\\\".\"},\"options\":{\"type\":\"array\",\"description\":\"Optional choices to show the user. If you recommend one, put it first and append \\\"(Recommended)\\\" to that label.\",\"items\":{\"type\":\"object\",\"additionalProperties\":true,\"properties\":{\"label\":{\"type\":\"string\",\"description\":\"Short user-facing option label.\"},\"description\":{\"type\":\"string\",\"description\":\"One sentence explaining the tradeoff or impact.\"}},\"required\":[\"label\"]}},\"multi_select\":{\"type\":\"boolean\",\"description\":\"Whether the user may select more than one option. Defaults to false.\"}},\"required\":[\"id\",\"question\"]}}},\"required\":[\"questions\"]}";

#[test]
fn b4_ask_user_schema_is_exact_legacy_dsh_and_21st_offered() {
    let spec = ask_user_question_tool_spec();
    assert_eq!(spec.name, "ask_user_question");
    assert_eq!(
        spec.description,
        "Ask the user a concise question when you need confirmation, a choice, or missing information before proceeding."
    );
    assert_eq!(spec.parameters_json, EXPECTED_LEGACY_SCHEMA);

    let offered = tool_specs();
    assert_eq!(
        offered.len(),
        42,
        "35 dsh + read_skill_ref + draw_table + NotebookEdit + ReportFindings + 3 UI panel tools = 42"
    );
    assert!(offered.iter().any(|s| s.name == "ask_user_question"));
    assert!(is_read_only("ask_user_question"));
}

#[test]
fn b4_ask_user_validation_matches_node_exact_messages_and_order() {
    let bad1 = r#"{"questions":[{"extra":1,"question":5,"id":7,"options":[{"description":9}]}]}"#;
    assert_eq!(
        parse_ask_user_questions(bad1).expect_err("bad1 must refuse"),
        "invalid arguments: \"questions[0].id\" must be a string; \"questions[0].question\" must be a string; missing required property \"questions[0].options[0].label\"; \"questions[0].options[0].description\" must be a string"
    );
    let bad2 =
        r#"{"questions":[{"id":"q","question":"x","options":[{"label":1},{}]},{"question":3}]}"#;
    assert_eq!(
        parse_ask_user_questions(bad2).expect_err("bad2 must refuse"),
        "invalid arguments: \"questions[0].options[0].label\" must be a string; missing required property \"questions[0].options[1].label\"; missing required property \"questions[1].id\"; \"questions[1].question\" must be a string"
    );
    assert_eq!(
        parse_ask_user_questions("{}").expect_err("missing questions"),
        "invalid arguments: missing required property \"questions\""
    );
    assert_eq!(
        parse_ask_user_questions(r#"{"questions":"no"}"#).expect_err("wrong type"),
        "invalid arguments: \"questions\" must be an array"
    );
}

#[test]
fn b4_ask_user_parses_questions_and_formats_exact_json_render() {
    let good = r#"{"questions":[{"id":"q1","question":"Pick one","header":"Mode","options":[{"label":"A","description":"First"},{"label":"B","extra":"kept-by-schema"}],"multi_select":false,"unknown":42},{"id":"q2","question":"Second?"}]}"#;
    let qs = parse_ask_user_questions(good).expect("valid questions parse");
    assert_eq!(qs.len(), 2);
    assert_eq!(qs[0].id, "q1");
    assert_eq!(qs[0].header.as_deref(), Some("Mode"));
    assert_eq!(qs[0].options.len(), 2);
    assert_eq!(qs[0].options[0].description.as_deref(), Some("First"));
    assert!(!qs[0].multi_select);
    assert!(qs[1].header.is_none() && qs[1].options.is_empty() && !qs[1].multi_select);

    assert_eq!(
        parse_ask_user_questions(r#"{"questions":[]}"#).expect_err("empty refused"),
        "ask_user_question requires at least one question"
    );

    // Duplicate ids pass through like dsh legacy execute (verified via node).
    let dup = parse_ask_user_questions(
        r#"{"questions":[{"id":"q","question":"a"},{"id":"q","question":"b"}]}"#,
    )
    .expect("legacy allows duplicate ids");
    assert_eq!(dup.len(), 2);

    let rendered = format_ask_user_answers(&[
        AskAnswer {
            id: "q1".to_string(),
            selected: vec!["A".to_string()],
            custom: Some("hi".to_string()),
        },
        AskAnswer {
            id: "q2".to_string(),
            selected: Vec::new(),
            custom: None,
        },
    ]);
    assert_eq!(
        rendered,
        r#"{"answers":[{"id":"q1","selected":["A"],"custom":"hi"},{"id":"q2","selected":[]}]}"#
    );

    assert_eq!(
        describe_call("ask_user_question", good),
        "Pick one",
        "describe_call summarizes the first question text"
    );
    let direct_err = execute_tool("ask_user_question", good, None).expect_err("no bridge error");
    assert_eq!(
        direct_err,
        "no user-questions answerer accepted the request"
    );
}
