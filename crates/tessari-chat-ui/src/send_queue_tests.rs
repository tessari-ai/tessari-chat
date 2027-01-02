//! Pure state machine tests for the per-`ChatId` FIFO send queue.

use tessari_chat_types::ChatId;

use crate::send_queue::{
    popover_max_height_px, popover_max_width_px, queue_action_aria, queue_action_selector,
    queue_count_label, queue_item_preview_text, rect_intersection_area, send_up_to_tooltip,
    DrainMode, QueueActionKind, QueueEffect, RectPx, SendQueue,
};

fn texts(q: &SendQueue, chat: ChatId) -> Vec<String> {
    q.items(chat).into_iter().map(|it| it.text).collect()
}

fn start_texts(effects: &[QueueEffect]) -> Vec<String> {
    effects
        .iter()
        .filter_map(|e| match e {
            QueueEffect::Start(it) => Some(it.text.clone()),
            QueueEffect::CancelActive => None,
        })
        .collect()
}

fn enqueue_n(q: &mut SendQueue, chat: ChatId, n: usize) -> Vec<u64> {
    (1..=n)
        .map(|i| q.enqueue(chat, format!("msg-{i}"), Vec::new(), None))
        .collect()
}

#[test]
fn queue_fifo_enqueue_while_busy_drains_one_by_one_in_order() {
    let mut q = SendQueue::new();
    let chat = ChatId::new();
    let ids = enqueue_n(&mut q, chat, 4);
    assert_eq!(ids.len(), 4);
    assert!(
        ids[0] < ids[1] && ids[1] < ids[2] && ids[2] < ids[3],
        "ids monotonic"
    );
    assert_eq!(texts(&q, chat), vec!["msg-1", "msg-2", "msg-3", "msg-4"]);
    assert_eq!(q.len(chat), 4);
    assert!(!q.is_empty(chat));

    // Turn currently busy: quiescence is only called once it finishes; each
    // completion dispatches EXACTLY the next item and no two overlap.
    let e1 = q.on_turn_quiesced(chat, true);
    assert_eq!(
        e1.map(|e| start_texts(&[e])),
        Some(vec!["msg-1".to_string()])
    );
    assert_eq!(texts(&q, chat), vec!["msg-2", "msg-3", "msg-4"]);
    let e2 = q.on_turn_quiesced(chat, true);
    assert_eq!(
        e2.map(|e| start_texts(&[e])),
        Some(vec!["msg-2".to_string()])
    );

    let mut order = vec!["msg-1".to_string(), "msg-2".to_string()];
    while let Some(eff) = q.on_turn_quiesced(chat, true) {
        order.extend(start_texts(&[eff]));
    }
    assert_eq!(order, vec!["msg-1", "msg-2", "msg-3", "msg-4"]);
    assert!(q.is_empty(chat));
    assert_eq!(q.enqueued_total(), 4);
    assert_eq!(q.dispatched_total(), 4);
    assert_eq!(q.deleted_total(), 0);
    assert!(q.loss_accounting_holds());
}

#[test]
fn queue_per_chat_isolation_never_sends_chat_a_item_into_chat_b() {
    let mut q = SendQueue::new();
    let chat_a = ChatId::new();
    let chat_b = ChatId::new();
    q.enqueue(chat_a, "a-1".to_string(), Vec::new(), None);
    q.enqueue(chat_b, "b-1".to_string(), Vec::new(), None);
    q.enqueue(chat_a, "a-2".to_string(), Vec::new(), None);
    q.enqueue(chat_b, "b-2".to_string(), Vec::new(), None);

    let mut a_seen = Vec::new();
    while let Some(eff) = q.on_turn_quiesced(chat_a, true) {
        for t in start_texts(&[eff]) {
            a_seen.push(t);
        }
    }
    assert_eq!(a_seen, vec!["a-1", "a-2"]);
    assert_eq!(
        texts(&q, chat_b),
        vec!["b-1", "b-2"],
        "B queue untouched by A drain"
    );

    // Simulate user viewing chat B when B kicks: items carry chat_id == chat_b.
    let kick_b = q.kick_if_idle(chat_b, false);
    assert_eq!(start_texts(&kick_b), vec!["b-1"]);
    for eff in &kick_b {
        if let QueueEffect::Start(it) = eff {
            assert_eq!(it.chat_id, chat_b);
        }
    }
    assert_eq!(texts(&q, chat_a), Vec::<String>::new());
    assert_eq!(texts(&q, chat_b), vec!["b-2"]);
    assert!(q.loss_accounting_holds());
}

#[test]
fn queue_idle_kick_and_busy_enqueue_gate_behavior() {
    let mut q = SendQueue::new();
    let chat = ChatId::new();
    q.enqueue(chat, "later".to_string(), Vec::new(), None);
    // While turn slot busy, kick_if_idle emits nothing (no concurrent turns).
    assert_eq!(q.kick_if_idle(chat, true), Vec::new());
    assert_eq!(texts(&q, chat), vec!["later"]);
    // Once idle, kick dispatches immediately once.
    assert_eq!(start_texts(&q.kick_if_idle(chat, false)), vec!["later"]);
    assert_eq!(q.kick_if_idle(chat, false), Vec::new());
    assert!(q.is_empty(chat));
}

#[test]
fn queue_stop_pause_and_error_pause_hold_remaining_until_action() {
    let mut q = SendQueue::new();
    let chat = ChatId::new();
    enqueue_n(&mut q, chat, 3);
    // Turn 1 was not from queue (idle send) then user pressed Stop.
    q.pause_for_stop(chat);
    assert_eq!(q.mode(chat), DrainMode::Paused);
    assert_eq!(q.on_turn_quiesced(chat, false), None);
    assert_eq!(
        q.on_turn_quiesced(chat, true),
        None,
        "paused auto-drain never resumes on its own"
    );
    assert_eq!(q.kick_if_idle(chat, false), Vec::new());
    assert_eq!(texts(&q, chat), vec!["msg-1", "msg-2", "msg-3"]);

    // Explicit user action resumes it: Send all drains all sequentially.
    let first = q.send_all(chat, false);
    assert_eq!(start_texts(&first), vec!["msg-1"]);
    let next = q.on_turn_quiesced(chat, true);
    assert_eq!(
        next.map(|e| start_texts(&[e])),
        Some(vec!["msg-2".to_string()])
    );

    // Error during turn pauses remaining queue so msg-3 is NOT fired into broken backend.
    q.pause_for_error(chat);
    assert_eq!(q.on_turn_quiesced(chat, false), None);
    assert_eq!(texts(&q, chat), vec!["msg-3"]);
    assert!(q.loss_accounting_holds());
}

#[test]
fn action_send_now_promotes_item_3_and_cancels_only_when_busy() {
    // Busy case: item 3 promoted into ready_now, CancelActive emitted, other items stay in order.
    let mut q = SendQueue::new();
    let chat = ChatId::new();
    let ids = enqueue_n(&mut q, chat, 5);
    let eff = q.send_now(chat, ids[2], true);
    assert_eq!(eff, vec![QueueEffect::CancelActive]);
    assert_eq!(
        q.ready_now(chat).map(|it| it.text),
        Some("msg-3".to_string())
    );
    assert_eq!(texts(&q, chat), vec!["msg-1", "msg-2", "msg-4", "msg-5"]);
    assert!(!q.delete(chat, ids[2]), "already promoted out of items");
    assert!(q.loss_accounting_holds());

    // Quiescence after cancel launches item 3 NEXT, not msg-1.
    // Turn cancelled for Send now: RootView passes advance=true so ready_now runs next and mode stays Auto.
    let after = q.on_turn_quiesced(chat, true);
    assert_eq!(
        after.map(|e| start_texts(&[e])),
        Some(vec!["msg-3".to_string()])
    );
    assert_eq!(q.ready_now(chat), None);
    // Then normal auto-drain continues with remaining FIFO msg-1, msg-2, msg-4, msg-5.
    let rest1 = q.on_turn_quiesced(chat, true);
    assert_eq!(
        rest1.map(|e| start_texts(&[e])),
        Some(vec!["msg-1".to_string()])
    );
    assert!(q.loss_accounting_holds());

    // Idle case: item 2 sent immediately with 0 cancel effects, others untouched.
    let mut q2 = SendQueue::new();
    let ids2 = enqueue_n(&mut q2, chat, 4);
    let eff2 = q2.send_now(chat, ids2[1], false);
    assert_eq!(start_texts(&eff2), vec!["msg-2".to_string()]);
    assert!(!eff2.contains(&QueueEffect::CancelActive));
    assert_eq!(texts(&q2, chat), vec!["msg-1", "msg-3", "msg-4"]);

    // Out-of-order clicks on different items: only target removed each time.
    let mut q3 = SendQueue::new();
    let ids3 = enqueue_n(&mut q3, chat, 3);
    assert_eq!(
        start_texts(&q3.send_now(chat, ids3[0], false)),
        vec!["msg-1"]
    );
    assert_eq!(
        start_texts(&q3.send_now(chat, ids3[2], false)),
        vec!["msg-3"]
    );
    assert_eq!(texts(&q3, chat), vec!["msg-2"]);
}

#[test]
fn action_send_up_to_head_middle_last_and_out_of_order() {
    let chat = ChatId::new();

    // Head (index 0): only 1 item runs, tail of 4 stays queued and untouched.
    let mut q = SendQueue::new();
    let ids = enqueue_n(&mut q, chat, 5);
    q.send_up_to(chat, ids[0], true);
    assert_eq!(
        q.on_turn_quiesced(chat, true).map(|e| start_texts(&[e])),
        Some(vec!["msg-1".to_string()])
    );
    assert_eq!(
        q.on_turn_quiesced(chat, true),
        None,
        "tail after head target stays queued"
    );
    assert_eq!(texts(&q, chat), vec!["msg-2", "msg-3", "msg-4", "msg-5"]);

    // Middle (index 2 -> items 1,2,3 run one turn at a time, tail msg-4,msg-5 remain).
    let mut qm = SendQueue::new();
    let idsm = enqueue_n(&mut qm, chat, 5);
    qm.send_up_to(chat, idsm[2], true);
    let mut got = Vec::new();
    for _ in 0..4 {
        if let Some(e) = qm.on_turn_quiesced(chat, true) {
            got.extend(start_texts(&[e]));
        }
    }
    assert_eq!(got, vec!["msg-1", "msg-2", "msg-3"]);
    assert_eq!(texts(&qm, chat), vec!["msg-4", "msg-5"]);
    assert_eq!(qm.mode(chat), DrainMode::Paused);
    assert_eq!(qm.on_turn_quiesced(chat, true), None);
    assert!(qm.loss_accounting_holds());

    // Last (index 4): all 5 run in order and queue ends empty.
    let mut ql = SendQueue::new();
    let idsl = enqueue_n(&mut ql, chat, 5);
    ql.send_up_to(chat, idsl[4], true);
    let mut got_l = Vec::new();
    for _ in 0..8 {
        if let Some(e) = ql.on_turn_quiesced(chat, true) {
            got_l.extend(start_texts(&[e]));
        }
    }
    assert_eq!(got_l, vec!["msg-1", "msg-2", "msg-3", "msg-4", "msg-5"]);
    assert!(ql.is_empty(chat));

    // Idle click on `Send up to` starts head immediately then sequential on quiescence.
    let mut qi = SendQueue::new();
    let idsi = enqueue_n(&mut qi, chat, 4);
    let start = qi.send_up_to(chat, idsi[1], false);
    assert_eq!(start_texts(&start), vec!["msg-1"]);
    let second = qi.on_turn_quiesced(chat, true);
    assert_eq!(
        second.map(|e| start_texts(&[e])),
        Some(vec!["msg-2".to_string()])
    );
    assert_eq!(qi.on_turn_quiesced(chat, true), None);
    assert_eq!(texts(&qi, chat), vec!["msg-3", "msg-4"]);

    // Out-of-order repeated click: target resolved against current items deterministically.
    let mut qr = SendQueue::new();
    let idsr = enqueue_n(&mut qr, chat, 5);
    qr.send_up_to(chat, idsr[3], true); // Batch(4) over [1,2,3,4,5]
    let s1 = qr.on_turn_quiesced(chat, true); // runs msg-1, Batch(3) left
    assert_eq!(
        s1.map(|e| start_texts(&[e])),
        Some(vec!["msg-1".to_string()])
    );
    // User now clicks Send up to on msg-2 (current index 0) -> Batch(1): only msg-2 more.
    let remaining_eff = qr.send_up_to(chat, idsr[1], true);
    assert_eq!(
        remaining_eff,
        Vec::<QueueEffect>::new(),
        "turn busy so waits for completion"
    );
    let s2 = qr.on_turn_quiesced(chat, true);
    assert_eq!(
        s2.map(|e| start_texts(&[e])),
        Some(vec!["msg-2".to_string()])
    );
    assert_eq!(qr.on_turn_quiesced(chat, true), None);
    assert_eq!(texts(&qr, chat), vec!["msg-3", "msg-4", "msg-5"]);
    assert!(qr.loss_accounting_holds());
}

#[test]
fn action_delete_removes_only_target_with_zero_effects_and_unknown_id_noop() {
    let mut q = SendQueue::new();
    let chat = ChatId::new();
    let ids = enqueue_n(&mut q, chat, 5);
    assert!(q.delete(chat, ids[2]));
    assert_eq!(texts(&q, chat), vec!["msg-1", "msg-2", "msg-4", "msg-5"]);
    assert!(!q.delete(chat, ids[2]), "second delete of same id is false");
    assert_eq!(texts(&q, chat), vec!["msg-1", "msg-2", "msg-4", "msg-5"]);
    assert!(q.delete(chat, ids[0]), "delete head");
    assert!(q.delete(chat, ids[4]), "delete last");
    assert_eq!(texts(&q, chat), vec!["msg-2", "msg-4"]);
    assert_eq!(
        q.on_turn_quiesced(chat, true).map(|e| start_texts(&[e])),
        Some(vec!["msg-2".to_string()])
    );
    assert_eq!(q.deleted_total(), 3);
    assert!(q.loss_accounting_holds());
}

#[test]
fn collapse_choice_remembered_across_new_arrivals_and_loss_accounting_every_op() {
    let mut q = SendQueue::new();
    let chat = ChatId::new();
    assert!(
        !q.collapsed(),
        "first arrival shows expanded card by default"
    );
    enqueue_n(&mut q, chat, 1);
    assert!(!q.collapsed());
    q.set_collapsed(true);
    enqueue_n(&mut q, chat, 2);
    assert!(
        q.collapsed(),
        "new arrivals must NEVER force-pop a manually collapsed pill open"
    );
    assert_eq!(q.len(chat), 3);
    assert!(q.loss_accounting_holds());
    let mut effects_seen = 0u64;
    for e in q.send_all(chat, false) {
        effects_seen += 1;
        let _ = e;
    }
    assert!(q.loss_accounting_holds());
    while q.on_turn_quiesced(chat, true).is_some() {
        effects_seen += 1;
        assert!(q.loss_accounting_holds());
    }
    assert_eq!(effects_seen, 3);
    q.set_collapsed(false);
    assert!(!q.collapsed());
}

#[test]
fn labels_and_bounds_geometry_contracts() {
    assert_eq!(queue_count_label(0), "Queue: 0");
    assert_eq!(queue_count_label(12), "Queue: 12");
    assert_eq!(send_up_to_tooltip(), "Send everything up to this message");
    let up = queue_action_aria(QueueActionKind::SendUpTo, 3);
    assert!(
        up.contains("Send everything up to this message"),
        "aria {up}"
    );
    assert!(up.contains('3'), "index in aria {up}");
    assert!(queue_action_aria(QueueActionKind::SendNow, 2).contains("Send now"));
    assert!(queue_action_aria(QueueActionKind::SendNow, 2).contains('2'));
    assert!(queue_action_aria(QueueActionKind::SendAll, 1).contains("Send all"));
    assert!(queue_action_aria(QueueActionKind::Delete, 4).contains("Delete"));
    assert!(queue_action_aria(QueueActionKind::Delete, 4).contains('4'));
    assert!(queue_action_aria(QueueActionKind::Collapse, 2).contains("Collapse"));
    assert!(queue_action_aria(QueueActionKind::Expand, 2).contains("Expand"));

    assert_eq!(
        queue_action_selector(QueueActionKind::SendNow, 7),
        "queue-act-now-7"
    );
    assert_eq!(
        queue_action_selector(QueueActionKind::SendUpTo, 7),
        "queue-act-up-7"
    );
    assert_eq!(
        queue_action_selector(QueueActionKind::SendAll, 7),
        "queue-act-all-7"
    );
    assert_eq!(
        queue_action_selector(QueueActionKind::Delete, 7),
        "queue-act-del-7"
    );

    // Self-overlap control arm > 0 and disjoint rects == 0.
    let r1 = RectPx::new(10.0, 20.0, 100.0, 50.0);
    let self_area = rect_intersection_area(r1, r1);
    assert!((self_area - 5000.0).abs() < 0.01, "self area {self_area}");
    let partial = rect_intersection_area(r1, RectPx::new(80.0, 60.0, 50.0, 50.0));
    assert!(partial > 0.0, "partial overlap > 0 got {partial}");
    assert_eq!(
        rect_intersection_area(
            RectPx::new(0.0, 0.0, 100.0, 50.0),
            RectPx::new(0.0, 60.0, 320.0, 200.0)
        ),
        0.0
    );
}

#[test]
fn popover_geometry_constants_in_compact_envelope() {
    let w = popover_max_width_px();
    assert!(
        (520.0..=620.0).contains(&w),
        "popover max width {w} must be within 520-620px"
    );
    let h = popover_max_height_px();
    assert!(
        (120.0..=360.0).contains(&h),
        "popover list max height {h} bounded and usable"
    );
}

#[test]
fn on_turn_quiesced_false_alone_pauses_auto_queue_without_prior_pause_call() {
    let mut q = SendQueue::new();
    let chat = ChatId::new();
    q.enqueue(chat, "hold-1".to_string(), Vec::new(), None);
    q.enqueue(chat, "hold-2".to_string(), Vec::new(), None);
    assert_eq!(
        q.mode(chat),
        DrainMode::Auto,
        "precondition: queue starts in Auto"
    );
    let eff = q.on_turn_quiesced(chat, false);
    assert_eq!(
        eff, None,
        "non-normal completion must not dispatch when not already paused via pause_for_stop"
    );
    assert_eq!(q.mode(chat), DrainMode::Paused);
    assert_eq!(
        q.on_turn_quiesced(chat, true),
        None,
        "stays paused after false-completion pause"
    );
    assert_eq!(texts(&q, chat), vec!["hold-1", "hold-2"]);
    assert!(q.loss_accounting_holds());
}

#[test]
fn queue_compact_keeps_command_flag_and_drains_after_plain_text() {
    let mut q = SendQueue::new();
    let chat = ChatId::new();

    q.enqueue(chat, "before".to_string(), Vec::new(), None);
    q.enqueue_compact(chat);
    q.enqueue(chat, "after".to_string(), Vec::new(), None);

    let items = q.items(chat);
    assert_eq!(items.len(), 3);
    assert!(!items[0].compact);
    assert!(
        items[1].compact,
        "middle item must be marked as compact command: {items:?}"
    );
    assert_eq!(items[1].text, "/compact");
    assert!(items[1].is_slash_command(), "/compact is a slash command");
    assert_eq!(items[1].display_text(), "/compact");
    assert!(items[1].attachments.is_empty() && items[1].skill.is_none());
    assert!(!items[2].compact);
    assert_eq!(q.enqueued_total(), 3);

    let mut flags = Vec::new();
    for _ in 0..3 {
        if let Some(QueueEffect::Start(it)) = q.on_turn_quiesced(chat, true) {
            flags.push(it.compact);
        } else {
            panic!("expected queued item to drain");
        }
    }
    // User rule: plain text items dispatch ahead of slash commands (including /compact).
    assert_eq!(flags, vec![false, false, true]);
    assert_eq!(q.dispatched_total(), 3);
    assert_eq!(
        q.enqueued_total(),
        q.dispatched_total(),
        "loss accounting: none dropped"
    );
}

#[test]
fn queue_command_raw_display_and_preview_and_edit_selector() {
    let mut q = SendQueue::new();
    let chat = ChatId::new();
    q.enqueue_command(
        chat,
        "/plugin:ship release v2 --fast".to_string(),
        vec!["/tmp/pic.png".to_string()],
    );
    q.enqueue(chat, "plain note".to_string(), Vec::new(), None);
    q.enqueue_compact(chat);

    let items = q.items(chat);
    assert_eq!(
        items[0].raw_command.as_deref(),
        Some("/plugin:ship release v2 --fast")
    );
    assert_eq!(items[0].text, "/plugin:ship release v2 --fast");
    assert_eq!(items[0].display_text(), "/plugin:ship release v2 --fast");
    assert!(items[0].is_slash_command());
    assert!(!items[0].compact);
    assert!(items[0].skill.is_none());
    assert_eq!(items[0].attachments, vec!["/tmp/pic.png".to_string()]);

    assert!(!items[1].is_slash_command());
    assert_eq!(items[1].display_text(), "plain note");
    assert!(items[1].raw_command.is_none());

    assert!(items[2].is_slash_command());
    assert_eq!(items[2].display_text(), "/compact");

    let preview = queue_item_preview_text(&items[0], 16);
    assert_eq!(preview, "/plugin:ship rel");
    let ws_preview = queue_item_preview_text(&items[0], 20);
    assert!(!ws_preview.contains('\n'));

    assert_eq!(
        queue_action_selector(QueueActionKind::Edit, 7),
        "queue-act-edit-7"
    );
    let aria = queue_action_aria(QueueActionKind::Edit, 2);
    assert!(aria.contains("Edit"), "aria {aria}");
    assert!(aria.contains('2'), "index in aria {aria}");
}

#[test]
fn queue_plain_text_drains_before_slash_commands_fifo_within_classes() {
    let mut q = SendQueue::new();
    let chat = ChatId::new();
    q.enqueue_command(chat, "/c one".to_string(), Vec::new());
    q.enqueue(chat, "plain one".to_string(), Vec::new(), None);
    q.enqueue_command(chat, "/c two".to_string(), Vec::new());
    q.enqueue(chat, "plain two".to_string(), Vec::new(), None);
    q.enqueue_compact(chat);
    q.enqueue_command(chat, "/c three".to_string(), Vec::new());

    let mut order = Vec::new();
    while let Some(QueueEffect::Start(it)) = q.on_turn_quiesced(chat, true) {
        order.push(it.display_text().to_string());
    }
    assert_eq!(
        order,
        vec![
            "plain one",
            "plain two",
            "/c one",
            "/c two",
            "/compact",
            "/c three",
        ]
    );
    assert!(q.is_empty(chat));
    assert!(q.loss_accounting_holds());
}

#[test]
fn queue_send_now_explicit_override_still_precedes_text_priority() {
    let mut q = SendQueue::new();
    let chat = ChatId::new();
    q.enqueue_command(chat, "/c first".to_string(), Vec::new());
    q.enqueue(chat, "plain text".to_string(), Vec::new(), None);
    let ids = q.items(chat).iter().map(|i| i.id).collect::<Vec<_>>();
    let cmd2 = q.enqueue_command(chat, "/c second".to_string(), Vec::new());

    // Busy Send now promotes the slash command into ready_now and runs it right after quiescence.
    assert_eq!(
        q.send_now(chat, cmd2, true),
        vec![QueueEffect::CancelActive]
    );
    assert!(q.loss_accounting_holds());
    let first = q.on_turn_quiesced(chat, true);
    assert_eq!(
        first.map(|e| start_texts(&[e])),
        Some(vec!["/c second".to_string()])
    );

    // Idle Send now on a slash command also runs it directly ahead of pending plain text.
    let mut q2 = SendQueue::new();
    q2.enqueue_command(chat, "/c a".to_string(), Vec::new());
    q2.enqueue(chat, "plain".to_string(), Vec::new(), None);
    let cmd = q2.items(chat)[0].id;
    let eff = q2.send_now(chat, cmd, false);
    assert_eq!(start_texts(&eff), vec!["/c a"]);
    assert_eq!(ids.len(), 2);
}

#[test]
fn queue_edit_item_validates_preserves_input_on_error_and_keeps_loss_accounting() {
    let mut q = SendQueue::new();
    let chat = ChatId::new();
    let text_id = q.enqueue(chat, "original text".to_string(), Vec::new(), None);
    let cmd_id = q.enqueue_command(
        chat,
        "/skill old args".to_string(),
        vec!["keep.png".to_string()],
    );

    assert!(q
        .edit_item(chat, cmd_id, "not-a-slash".to_string())
        .is_err());
    assert_eq!(
        q.items(chat)
            .into_iter()
            .find(|i| i.id == cmd_id)
            .map(|i| i.text),
        Some("/skill old args".to_string()),
        "invalid edit leaves original command untouched"
    );

    assert!(q.edit_item(chat, text_id, "   ".to_string()).is_err());
    assert!(q.edit_item(chat, 99_999, "anything".to_string()).is_err());

    assert_eq!(
        q.edit_item(chat, cmd_id, "  /skill new args  ".to_string()),
        Ok(())
    );
    let after_cmd = q.items(chat).into_iter().find(|i| i.id == cmd_id);
    assert_eq!(
        after_cmd.as_ref().map(|i| i.display_text()),
        Some("/skill new args")
    );
    assert_eq!(
        after_cmd.as_ref().and_then(|i| i.raw_command.clone()),
        Some("/skill new args".to_string())
    );
    assert_eq!(
        after_cmd.as_ref().map(|i| i.attachments.clone()),
        Some(vec!["keep.png".to_string()]),
        "attachments preserved across edit"
    );

    assert_eq!(
        q.edit_item(chat, text_id, "updated plain".to_string()),
        Ok(())
    );
    assert_eq!(q.items(chat)[0].text, "updated plain");
    assert!(q.items(chat)[0].raw_command.is_none());

    assert_eq!(q.enqueued_total(), 2);
    assert_eq!(q.dispatched_total(), 0);
    assert_eq!(q.deleted_total(), 0);
    assert!(q.loss_accounting_holds());

    // Editing a command item into /compact marks it as compact.
    assert_eq!(q.edit_item(chat, cmd_id, "/compact".to_string()), Ok(()));
    let compact_it = q.items(chat).into_iter().find(|i| i.id == cmd_id);
    assert!(compact_it.is_some_and(|i| i.compact));
}
