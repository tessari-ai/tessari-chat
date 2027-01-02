//! Headless GPUI regression tests: slash commands must forward composer attachments.

use gpui::TestAppContext;
use tessari_chat_types::ChatId;

use super::cmdattspy::{apply_draft, mount_view, send_with, skill_row, SpyStore};
use crate::app::SkillItem;

fn calls_of(spy: &SpyStore) -> Vec<super::cmdattspy::StreamCall> {
    spy.stream_calls()
}

const AUTOPILOT: &str = "bgv-ai-agent-framework:bgv-autopilot";
const RAW_CMD: &str = "/bgv-ai-agent-framework:bgv-autopilot продолжи работу";
const RAW_SKILL: &str = "/rust-dev review patch";
const PIC: &str = "/tmp/cmd-att-shot.png";

#[gpui::test]
fn cmdattach_plugin_command_idle_forwards_attachments(cx: &mut TestAppContext) {
    let (view, vtc, spy) = mount_view(cx);
    send_with(&view, vtc, RAW_CMD, &[PIC], &[AUTOPILOT], Vec::new());
    vtc.run_until_parked();
    vtc.run_until_parked();
    let calls = calls_of(&spy);
    assert_eq!(
        calls.len(),
        1,
        "plugin command must start exactly one stream_reply, got {calls:?}"
    );
    assert_eq!(calls[0].0, RAW_CMD, "raw command stays user content");
    assert_eq!(
        calls[0].1,
        vec![PIC.to_string()],
        "plugin command must forward staged image attachments to stream_reply"
    );
    assert!(
        calls[0].2.is_some(),
        "expanded command body must ride skill instruction channel"
    );
    assert!(
        view.read_with(vtc, |v, _| v.state.draft_attachments.is_empty()),
        "draft_attachments must be cleared after send"
    );
}

#[gpui::test]
fn cmdattach_skill_with_args_idle_forwards_attachments(cx: &mut TestAppContext) {
    let (view, vtc, spy) = mount_view(cx);
    send_with(
        &view,
        vtc,
        RAW_SKILL,
        &[PIC],
        &[],
        vec![skill_row("rust-dev", true)],
    );
    vtc.run_until_parked();
    vtc.run_until_parked();
    let calls = calls_of(&spy);
    assert_eq!(
        calls.len(),
        1,
        "skill with args must start one stream_reply, got {calls:?}"
    );
    assert_eq!(
        calls[0].1,
        vec![PIC.to_string()],
        "skill with args must forward staged attachments to stream_reply"
    );
    assert!(
        calls[0].2.as_ref().is_some_and(|s| s.0 == "rust-dev"),
        "skill channel must carry skill body: {calls:?}"
    );
    assert!(
        view.read_with(vtc, |v, _| v.state.draft_attachments.is_empty()),
        "draft_attachments must be cleared after skill send"
    );
}

fn busy_case(
    cx: &mut TestAppContext,
    draft: &str,
    plugins: &[&str],
    skills: Vec<SkillItem>,
    expect_label: &str,
) {
    let (view, vtc, spy) = mount_view(cx);
    apply_draft(&view, vtc, draft, &[PIC], plugins, skills);
    vtc.update(|window, cx| {
        view.update(cx, |v, cx| {
            let cid = v.state.current.unwrap_or_else(ChatId::new);
            v.active_turn_chat = Some(cid);
            v.queue_sync_running = false;
            v.queue_sync_reqs.clear();
            v.send_draft(window, cx);
            let items = v.send_queue.items(cid);
            assert_eq!(items.len(), 1, "busy slash command must enqueue 1 item");
            assert_eq!(
                items[0].attachments,
                vec![PIC.to_string()],
                "busy queued command must capture staged attachments"
            );
            assert!(
                v.state.draft_attachments.is_empty(),
                "draft_attachments must be cleared on enqueue"
            );
            assert!(
                v.queue_sync_running,
                "enqueueing command must start queue persistence worker synchronously"
            );
            v.active_turn_chat = None;
            let gen = v.reply_gen;
            v.finish_turn_quiesced(gen, cid, false, cx);
        });
    });
    vtc.run_until_parked();
    vtc.run_until_parked();
    vtc.run_until_parked();
    let calls = calls_of(&spy);
    assert_eq!(
        calls.len(),
        1,
        "queued command must dispatch once after quiescence, got {calls:?}"
    );
    assert_eq!(
        calls[0].1,
        vec![PIC.to_string()],
        "drained command must deliver its captured attachments to stream_reply"
    );
    assert!(
        calls[0].2.as_ref().is_some_and(|s| s.0 == expect_label),
        "expected skill label {expect_label}, got {calls:?}"
    );
}

#[gpui::test]
fn cmdattach_plugin_command_busy_queue_forwards_and_persists(cx: &mut TestAppContext) {
    busy_case(
        cx,
        RAW_CMD,
        &[AUTOPILOT],
        Vec::new(),
        &format!("command /{AUTOPILOT}"),
    );
}

#[gpui::test]
fn cmdattach_skill_busy_queue_forwards_and_persists(cx: &mut TestAppContext) {
    busy_case(
        cx,
        RAW_SKILL,
        &[],
        vec![skill_row("rust-dev", true)],
        "rust-dev",
    );
}

#[gpui::test]
fn cmdattach_plain_text_control_and_empty_command_clean(cx: &mut TestAppContext) {
    let (view, vtc, spy) = mount_view(cx);
    send_with(
        &view,
        vtc,
        "plain text question",
        &["/tmp/plain.png"],
        &[],
        Vec::new(),
    );
    vtc.run_until_parked();
    let calls = calls_of(&spy);
    assert_eq!(calls.len(), 1);
    assert_eq!(
        calls[0].1,
        vec!["/tmp/plain.png".to_string()],
        "plain text control arm still forwards attachments"
    );
    assert!(calls[0].2.is_none(), "plain text has no skill channel");

    let (view2, vtc2, spy2) = mount_view(cx);
    send_with(
        &view2,
        vtc2,
        "/pack:deploy prod",
        &[],
        &["pack:deploy"],
        Vec::new(),
    );
    vtc2.run_until_parked();
    vtc2.run_until_parked();
    let calls2 = calls_of(&spy2);
    assert_eq!(calls2.len(), 1);
    assert!(
        calls2[0].1.is_empty(),
        "command with no staged attachments must not invent attachments"
    );
    assert!(
        calls2[0].2.is_some(),
        "empty-attachment plugin command still expands"
    );
}

#[gpui::test]
fn cmdattach_refused_command_preserves_staged_attachments(cx: &mut TestAppContext) {
    let (view, vtc, spy) = mount_view(cx);
    send_with(
        &view,
        vtc,
        RAW_SKILL,
        &[PIC],
        &[],
        vec![skill_row("rust-dev", false)],
    );
    vtc.run_until_parked();
    let notice = view
        .read_with(vtc, |v, _| v.state.skill_status_notice.clone())
        .unwrap_or_default();
    assert!(
        notice.contains("rust-dev") && notice.contains("disabled"),
        "expected disabled-skill notice, got {notice:?}"
    );
    assert_eq!(
        view.read_with(vtc, |v, _| v.state.draft_attachments.clone()),
        vec![PIC.to_string()],
        "refused disabled skill must keep staged attachments for retry"
    );
    assert!(
        calls_of(&spy).is_empty(),
        "disabled skill must not call stream_reply"
    );

    let (view2, vtc2, spy2) = mount_view(cx);
    send_with(
        &view2,
        vtc2,
        "/nonexistent-cmd-xyz do",
        &[PIC],
        &[],
        Vec::new(),
    );
    vtc2.run_until_parked();
    let err = view2
        .read_with(vtc2, |v, _| v.state.last_error.clone())
        .unwrap_or_default();
    assert!(
        err.contains("unknown command") && err.contains("nonexistent-cmd-xyz"),
        "expected named unknown command refusal, got {err:?}"
    );
    assert_eq!(
        view2.read_with(vtc2, |v, _| v.state.draft_attachments.clone()),
        vec![PIC.to_string()],
        "unknown command refusal must keep staged attachments"
    );
    assert!(
        calls_of(&spy2).is_empty(),
        "unknown command must not call stream_reply when idle"
    );
}
