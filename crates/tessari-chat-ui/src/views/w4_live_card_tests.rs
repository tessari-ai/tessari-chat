//! C07 and C13 GPUI window tests: running bash command preview and running Write live tail.

use gpui::TestAppContext;

use super::w4_tool_test_support::{first_live_item, live_chat, mount_chat, open_live_rows, sel};
use crate::app::Message;
use crate::tool_blocks::CallStatus;
use crate::tool_presenters::{expanded_text_body, present_item};

#[gpui::test]
fn bash_running_command_preview_window_shows_command_then_result_and_command(
    cx: &mut TestAppContext,
) {
    let (view, vtc) = mount_chat(cx, live_chat());
    let long_cmd = format!(
        "cargo test --workspace -- {}",
        "test_case_filter_".repeat(20)
    );
    view.update(vtc, |v, cx| {
        v.dispatch(Message::ReplyStarted, cx);
        v.dispatch(
            Message::ReplyTool {
                name: "bash".to_string(),
                target: "Run tests".to_string(),
                arguments: serde_json::json!({"command": long_cmd, "description": "Run tests"})
                    .to_string(),
            },
            cx,
        );
    });
    open_live_rows(&view, vtc);
    let item = first_live_item(&view, vtc);
    assert_eq!(item.status, CallStatus::Pending);
    assert!(vtc
        .debug_bounds(sel(format!("tool-row-{}", item.key)))
        .is_some());
    assert!(vtc
        .debug_bounds(sel(format!("tool-expanded-text-{}", item.key)))
        .is_some());

    let model = present_item(&item, true);
    let body_str =
        expanded_text_body(&item, &model, false).expect("running bash expanded body string");
    assert!(
        body_str.contains(&long_cmd[..60]) && body_str.contains('…') && body_str.contains("running"),
        "running bash expanded text shows truncated command with ellipsis and running indicator: {body_str}"
    );

    view.update(vtc, |v, cx| {
        v.dispatch(
            Message::ReplyToolFinished {
                name: "bash".to_string(),
                output: "FINAL_BASH_OUTPUT_OK".to_string(),
                failed: false,
            },
            cx,
        );
    });
    open_live_rows(&view, vtc);
    let done_item = first_live_item(&view, vtc);
    let pd = present_item(&done_item, true);
    let done_body =
        expanded_text_body(&done_item, &pd, false).expect("completed bash expanded body string");
    assert!(
        done_body.contains("FINAL_BASH_OUTPUT_OK") && done_body.contains(&long_cmd[..40]),
        "completed bash expanded text shows result output AND keeps command visible: {done_body}"
    );
}

#[gpui::test]
fn write_running_tail_preview_window_live_tail_advances_and_completes(cx: &mut TestAppContext) {
    let (view, vtc) = mount_chat(cx, live_chat());
    let c8 = (1..=8)
        .map(|i| format!("row_{i}"))
        .collect::<Vec<_>>()
        .join("\n");
    let q = serde_json::to_string(&c8).expect("json");
    let partial_args = format!(
        "{{\"file_path\":\"src/out.rs\",\"content\":{}",
        &q[..q.len() - 1]
    );

    view.update(vtc, |v, cx| {
        v.dispatch(Message::ReplyStarted, cx);
        v.dispatch(
            Message::ReplyTool {
                name: "write".to_string(),
                target: "src/out.rs".to_string(),
                arguments: partial_args,
            },
            cx,
        );
    });
    open_live_rows(&view, vtc);
    let item = first_live_item(&view, vtc);
    assert_eq!(item.status, CallStatus::Pending);
    assert!(vtc
        .debug_bounds(sel(format!("tool-expanded-text-{}", item.key)))
        .is_some());
    let model = present_item(&item, true);
    assert_eq!(
        expanded_text_body(&item, &model, false).as_deref(),
        Some("row_4\nrow_5\nrow_6\nrow_7\nrow_8"),
        "running Write expanded text is exact last 5 lines, never '(no output)'"
    );

    view.update(vtc, |v, cx| {
        if let Some(r) = v.state.streaming.as_mut() {
            for seg in &mut r.live_segments {
                if let crate::tool_blocks::live::LiveSegment::Tools { calls, .. } = seg {
                    for c in calls.iter_mut() {
                        if c.name == "write" {
                            let c10 = (1..=10)
                                .map(|i| format!("row_{i}"))
                                .collect::<Vec<_>>()
                                .join("\n");
                            let q10 = serde_json::to_string(&c10).expect("json");
                            c.arguments = format!(
                                "{{\"file_path\":\"src/out.rs\",\"content\":{}",
                                &q10[..q10.len() - 1]
                            );
                        }
                    }
                }
            }
        }
        cx.notify();
    });
    open_live_rows(&view, vtc);
    let item2 = first_live_item(&view, vtc);
    let m2 = present_item(&item2, true);
    assert_eq!(
        expanded_text_body(&item2, &m2, false).as_deref(),
        Some("row_6\nrow_7\nrow_8\nrow_9\nrow_10"),
        "live tail advances as more content lines stream in"
    );

    view.update(vtc, |v, cx| {
        v.dispatch(
            Message::ReplyToolFinished {
                name: "write".to_string(),
                output: "WROTE_FINAL_RESULT_OK".to_string(),
                failed: false,
            },
            cx,
        );
    });
    open_live_rows(&view, vtc);
    let done_item = first_live_item(&view, vtc);
    assert_eq!(done_item.status, CallStatus::Done);
    let dm = present_item(&done_item, true);
    assert_eq!(
        expanded_text_body(&done_item, &dm, false).as_deref(),
        Some("WROTE_FINAL_RESULT_OK"),
        "completed Write expanded body shows final result output"
    );
}
