//! TDD invariants for `C21` / `CB-21` (`queue_steering` filter).

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::Barrier;
use std::time::{Duration, Instant};

use tessari_chat_core::chats::Role;

use super::shared::SharedSteerQueue;
use super::{QueueItem, SteerQueue};
use tessari_chat_infrastructure::tools::job_argv::{live_pids_in_group, spawn_argv_background};

fn item_texts(items: &[QueueItem]) -> Vec<String> {
    items.iter().map(|it| it.text().to_string()).collect()
}

#[test]
fn queue_steering_adversarial_sequence_gates_commands_and_steers_text_once() {
    let mut q = SteerQueue::new();
    for raw in ["text1", "/cmd1", "text2", "/cmd2"] {
        q.enqueue(raw);
    }
    q.set_agent_busy(true);

    let b1 = q.steer_boundary(1);
    assert_eq!(item_texts(&b1.steered_texts), vec!["text1", "text2"]);
    assert_eq!(
        b1.next_command, None,
        "0 commands executed while bg running + busy"
    );

    let b2 = q.steer_boundary(1);
    assert!(b2.steered_texts.is_empty(), "0 duplicate text deliveries");
    assert_eq!(b2.next_command, None);
    assert_eq!(b2.parked_commands, 2);
    assert_eq!(b2.remaining_items, 2);
    assert!(!b2.is_idle_empty());

    q.set_agent_busy(false);
    let b3 = q.steer_boundary(0);
    assert_eq!(b3.steered_texts.len(), 0);
    assert_eq!(
        b3.next_command.as_ref().map(|c| c.text()),
        Some("/cmd1"),
        "only after running_bg == 0 && agent_busy == false /cmd1 dequeues first"
    );
}

#[test]
fn queue_steering_command_guard_matrix_blocks_each_guard_independently() {
    for (bg, busy) in [(0usize, true), (1, true), (2, false), (1, false)] {
        let mut q = SteerQueue::new();
        q.enqueue("/compact");
        q.enqueue("/cmd");
        q.enqueue("steer me");
        q.set_agent_busy(busy);
        assert_eq!(
            q.claim_command(bg),
            None,
            "command dequeued for bg={bg} busy={busy}"
        );
        let b = q.steer_boundary(bg);
        assert_eq!(item_texts(&b.steered_texts), vec!["steer me"]);
        assert_eq!(b.next_command, None);
        assert_eq!(q.pending_len(), 2, "both commands must remain queued");
    }

    let mut q = SteerQueue::new();
    q.enqueue("/cmd1");
    q.enqueue("/cmd2");
    q.set_agent_busy(false);
    let c1 = q.claim_command(0).expect("first command expected");
    assert_eq!(c1.text(), "/cmd1");
    let c2 = q.claim_command(0).expect("second command expected");
    assert_eq!(c2.text(), "/cmd2", "FIFO command execution order");
    assert!(q.complete_command(c1.id, "result-1"));
    assert!(
        !q.complete_command(c1.id, "result-dup"),
        "command result processed at most once"
    );
    assert!(q.complete_command(c2.id, "result-2"));
    assert_eq!(q.pending_len(), 0);
    assert_eq!(q.in_flight_count(), 0);
    assert_eq!(
        q.processed_command_results(),
        &[
            (c1.id, "result-1".to_string()),
            (c2.id, "result-2".to_string())
        ]
    );
    assert!(q.loss_accounting_holds());
}

#[test]
fn queue_steering_background_completion_delivers_non_user_result_event() {
    let mut q = SteerQueue::new();
    q.record_background_completion("job-7", "completed", "build ok");
    let notices = q.drain_notices();
    assert_eq!(notices.len(), 1);
    if let Some(n) = notices.first() {
        assert_eq!(n.context_role(), Role::System);
        assert_ne!(
            n.context_role(),
            Role::User,
            "completion notice must never be user speech"
        );
        let txt = n.context_text();
        assert!(txt.contains("<background-result"), "expected tag in {txt}");
        assert!(
            txt.contains("build ok") && txt.contains("job-7"),
            "payload pinned: {txt}"
        );
    }
    assert!(q.drain_notices().is_empty(), "notices delivered once");

    let snap = vec![(
        "job-9".to_string(),
        "completed".to_string(),
        "tests pass".to_string(),
    )];
    q.sync_background_jobs(&snap);
    q.sync_background_jobs(&snap);
    let synced = q.drain_notices();
    assert_eq!(synced.len(), 1, "same terminal job must never notify twice");
    assert_eq!(
        q.pending_len(),
        0,
        "notification never enters user prompt queue"
    );
}

#[test]
fn queue_steering_command_completion_emits_non_user_callback_notice() {
    let mut q = SteerQueue::new();
    q.enqueue("/review src");
    q.set_agent_busy(false);
    let cmd = q.claim_command(0).expect("command claimable when idle");
    assert!(q.complete_command(cmd.id, "review clean"));
    let notices = q.drain_notices();
    assert_eq!(notices.len(), 1);
    if let Some(n) = notices.first() {
        assert_eq!(n.context_role(), Role::System);
        assert_ne!(n.context_role(), Role::User);
        assert!(n.context_text().contains("review clean"));
    }
}

#[test]
fn queue_steering_concurrent_consumers_zero_double_pop_50_stress_runs() {
    for _run in 0..50usize {
        let shared = SharedSteerQueue::new();
        for i in 0..24usize {
            shared.enqueue(&format!("text-{i}"));
            shared.enqueue(&format!("/cmd-{i}"));
        }
        shared.set_agent_busy(false);
        let barrier = Barrier::new(8);
        let mut claimed_by_workers = Vec::new();
        std::thread::scope(|s| {
            let mut handles = Vec::new();
            for worker in 0..8usize {
                let q = shared.clone();
                let bar = &barrier;
                handles.push(s.spawn(move || {
                    bar.wait();
                    let rg = if worker % 3 == 0 { 1 } else { 0 };
                    let mut claimed: Vec<QueueItem> = Vec::new();
                    let mut gated_violation = false;
                    for _ in 0..40usize {
                        let b = q.steer_boundary(rg);
                        if rg > 0 && b.next_command.is_some() {
                            gated_violation = true;
                        }
                        claimed.extend(b.steered_texts);
                        if let Some(c) = b.next_command {
                            claimed.push(c);
                        }
                        if rg == 0 {
                            if let Some(c) = q.claim_command(rg) {
                                claimed.push(c);
                            }
                        } else if q.claim_command(rg).is_some() {
                            gated_violation = true;
                        }
                    }
                    (claimed, gated_violation)
                }));
            }
            let mut all_ids: Vec<u64> = Vec::new();
            for h in handles {
                let (claimed, violation) = match h.join() {
                    Ok(v) => v,
                    Err(_) => panic!("consumer thread panicked"),
                };
                assert!(!violation, "command dequeued while running_bg > 0");
                all_ids.extend(claimed.iter().map(|it| it.id));
                claimed_by_workers.extend(claimed);
            }
            let unique: BTreeSet<u64> = all_ids.iter().copied().collect();
            assert_eq!(all_ids.len(), unique.len(), "no item dequeued twice");
            assert_eq!(all_ids.len(), 48, "all enqueued items consumed once");
            assert_eq!(unique.len(), 48);
        });
        for item in claimed_by_workers {
            if item.kind.is_command() {
                assert!(shared.complete_command(item.id, "done"));
            }
        }
        assert_eq!(shared.pending_len(), 0);
        assert_eq!(shared.in_flight_count(), 0);
        assert!(shared.loss_accounting_holds());
    }
}

fn python_bin() -> PathBuf {
    for p in ["/opt/homebrew/bin/python3", "/usr/bin/python3"] {
        if Path::new(p).exists() {
            return PathBuf::from(p);
        }
    }
    panic!("python3 interpreter not found for argv lifecycle test");
}

fn wait_group_gone(pgid: u32) -> Vec<u32> {
    let deadline = Instant::now() + Duration::from_secs(3);
    loop {
        let pids = live_pids_in_group(pgid);
        if pids.is_empty() || Instant::now() >= deadline {
            return pids;
        }
        std::thread::park_timeout(Duration::from_millis(20));
    }
}

#[test]
fn queue_steering_argv_cancel_escalates_and_reaps_all_child_pids() {
    let py = python_bin();
    let child_code =
        "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(30)";
    let parent_code = format!(
        "import signal, subprocess, sys, time\nsignal.signal(signal.SIGTERM, signal.SIG_IGN)\np = subprocess.Popen([sys.executable, '-c', {:?}], start_new_session=False)\nprint(p.pid, flush=True)\ntime.sleep(30)\n",
        child_code
    );
    let argv = vec![
        py.to_string_lossy().to_string(),
        "-c".to_string(),
        parent_code,
    ];
    let mut handle =
        spawn_argv_background(&argv, Path::new("/tmp")).expect("spawn argv background");
    let pgid = handle.pgid();
    let deadline = Instant::now() + Duration::from_secs(3);
    while live_pids_in_group(pgid).len() < 2 && Instant::now() < deadline {
        std::thread::park_timeout(Duration::from_millis(20));
    }
    assert!(
        live_pids_in_group(pgid).len() >= 2,
        "parent and child running before cancel"
    );

    let reaped = handle.cancel_and_reap(300);
    let observed_child_pids = wait_group_gone(pgid);
    assert!(reaped, "cancel_and_reap must reap leader within grace");
    assert_eq!(
        observed_child_pids,
        Vec::<u32>::new(),
        "observed_child_pids must be empty after cancel"
    );
    assert!(handle.was_reaped());
}

#[test]
fn queue_steering_argv_natural_completion_reaps_and_leaves_no_orphans() {
    let py = python_bin();
    let code = "import subprocess, sys\np = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(0.15)'])\np.wait()\n";
    let argv = vec![
        py.to_string_lossy().to_string(),
        "-c".to_string(),
        code.to_string(),
    ];
    let mut handle =
        spawn_argv_background(&argv, Path::new("/tmp")).expect("spawn argv background");
    let pgid = handle.pgid();
    let done = handle.wait_reap(10_000);
    let observed_child_pids = wait_group_gone(pgid);
    assert!(done, "process must finish naturally within timeout");
    assert!(handle.was_reaped(), "direct child reaped after completion");
    assert_eq!(
        observed_child_pids,
        Vec::<u32>::new(),
        "observed_child_pids must be empty after completion"
    );
}
