//! Regression tests for Stop cancellation of in-flight tool calls (W-HARDEN H2).

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use serde_json::Value;

use super::pty_driver::{signal_group_kill, signal_group_term};
use super::terminal_ops::default_terminal_registry;
use super::{execute_tool_session, GoalAuthority, ToolSessionContext};

fn wait_brief(ms: u64) {
    let m = Mutex::new(());
    let cv = Condvar::new();
    if let Ok(g) = m.lock() {
        if let Ok((d, _)) = cv.wait_timeout(g, Duration::from_millis(ms)) {
            drop(d);
        }
    };
}

fn marker_pgids(marker: &str) -> Vec<i32> {
    let Ok(out) = std::process::Command::new("/bin/ps")
        .args(["-Ao", "pid=,stat=,args="])
        .output()
    else {
        return Vec::new();
    };
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter(|l| l.contains(marker))
        .filter_map(|l| {
            let mut it = l.split_whitespace();
            let pid = it.next()?.parse::<i32>().ok()?;
            let stat = it.next().unwrap_or("");
            if stat.starts_with('Z') {
                None
            } else {
                Some(pid)
            }
        })
        .collect()
}

fn kill_marker_groups(marker: &str) {
    for pid in marker_pgids(marker) {
        if pid > 1 {
            let _ = signal_group_term(pid);
            let _ = signal_group_kill(pid);
        }
    }
}

fn temp_dir(tag: &str) -> PathBuf {
    let raw = std::env::temp_dir().join(format!("h2-cancel-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&raw);
    std::fs::create_dir_all(&raw).expect("create h2 temp dir");
    raw.canonicalize().expect("canonical h2 temp dir")
}

#[test]
fn bash_foreground_stops_group_and_returns_within_2s_of_cancel() {
    let dir = temp_dir("bash");
    let marker = format!("h2bash{}marker", std::process::id());
    let script = format!(
        "python3 -c \"# {marker}\nimport signal; signal.signal(signal.SIGTERM, signal.SIG_IGN); print('READY', flush=True); signal.pause()\""
    );
    let args = serde_json::json!({"description": "block", "command": script, "timeoutMs": 20000})
        .to_string();
    let wd = dir.to_string_lossy().to_string();
    let flag = Arc::new(AtomicBool::new(false));
    let flag_worker = Arc::clone(&flag);
    let wd_worker = wd.clone();
    let (tx, rx) = mpsc::sync_channel(1);

    // bgv-allow(raw-thread-spawn): test worker running blocking execute_tool_session (blocking child I/O, not CPU parallelism) to prove cancel unblocks it.
    std::thread::spawn(move || {
        let ctx = ToolSessionContext {
            ui_panel_port: None,
            ui_owner_chat_id: None,
            owner: Some("h2-cancel-bash"),
            image_route: None,
            goal_authority: GoalAuthority::DirectHuman,
            goal_store: super::shared_goal_store(),
            cancel: Some(flag_worker),
        };
        let out = execute_tool_session("bash", &args, Some(&wd_worker), &[], &ctx).result;
        let _ = tx.send(out);
    });

    let deadline = Instant::now() + Duration::from_secs(4);
    while marker_pgids(&marker).is_empty() && Instant::now() < deadline {
        wait_brief(25);
    }
    assert!(!marker_pgids(&marker).is_empty(), "test bash child started");

    flag.store(true, Ordering::SeqCst);
    let got = rx.recv_timeout(Duration::from_secs(2));
    let kill_deadline = Instant::now() + Duration::from_secs(6);
    let mut alive = marker_pgids(&marker);
    while !alive.is_empty() && Instant::now() < kill_deadline {
        wait_brief(50);
        alive = marker_pgids(&marker);
    }
    let leaked_alive = alive.clone();
    kill_marker_groups(&marker);
    let _ = std::fs::remove_dir_all(&dir);
    assert!(
        got.is_ok(),
        "foreground bash must return within 2s of cancel, got {got:?}"
    );
    assert!(
        leaked_alive.is_empty(),
        "cancelled foreground bash process group must be dead before cleanup, leaked {leaked_alive:?}"
    );
}

#[test]
fn job_output_wait_stops_within_2s_on_cancel_and_leaves_background_job_running() {
    let dir = temp_dir("jobout");
    let wd = dir.to_string_lossy().to_string();
    let owner = format!("h2-jobout-owner-{}", std::process::id());
    let cmd = "tail -f /dev/null";
    let start_args = serde_json::json!({
        "description": "bg tail",
        "command": cmd,
        "run_in_background": true
    })
    .to_string();
    let ctx_bg = ToolSessionContext {
        ui_panel_port: None,
        ui_owner_chat_id: None,
        owner: Some(&owner),
        image_route: None,
        goal_authority: GoalAuthority::DirectHuman,
        goal_store: super::shared_goal_store(),
        cancel: None,
    };
    let started = execute_tool_session("bash", &start_args, Some(&wd), &[], &ctx_bg)
        .result
        .expect("background bash started");
    let job_id = started
        .strip_prefix("started background job ")
        .expect("job id prefix")
        .trim()
        .to_string();

    let flag = Arc::new(AtomicBool::new(false));
    let flag_worker = Arc::clone(&flag);
    let owner_worker = owner.clone();
    let wd_worker = wd.clone();
    let jid_worker = job_id.clone();
    let (tx, rx) = mpsc::sync_channel(1);
    // bgv-allow(raw-thread-spawn): test worker running blocking job_output wait (blocking Condvar I/O, not CPU parallelism) to prove cancel unblocks it.
    std::thread::spawn(move || {
        let ctx = ToolSessionContext {
            ui_panel_port: None,
            ui_owner_chat_id: None,
            owner: Some(&owner_worker),
            image_route: None,
            goal_authority: GoalAuthority::DirectHuman,
            goal_store: super::shared_goal_store(),
            cancel: Some(flag_worker),
        };
        let call_args =
            serde_json::json!({"job_id": jid_worker, "wait": true, "timeout_ms": 60000})
                .to_string();
        let out =
            execute_tool_session("job_output", &call_args, Some(&wd_worker), &[], &ctx).result;
        let _ = tx.send(out);
    });

    flag.store(true, Ordering::SeqCst);
    let got = rx.recv_timeout(Duration::from_secs(2));

    let ctx_list = ToolSessionContext {
        ui_panel_port: None,
        ui_owner_chat_id: None,
        owner: Some(&owner),
        image_route: None,
        goal_authority: GoalAuthority::DirectHuman,
        goal_store: super::shared_goal_store(),
        cancel: None,
    };
    let list = execute_tool_session("job_list", "{}", Some(&wd), &[], &ctx_list).result;
    let _ = execute_tool_session(
        "job_kill",
        &serde_json::json!({"job_id": job_id}).to_string(),
        Some(&wd),
        &[],
        &ctx_list,
    );
    let _ = std::fs::remove_dir_all(&dir);

    assert!(
        got.is_ok(),
        "job_output wait must return within 2s of cancel"
    );
    let list_text: String = list.unwrap_or_default();
    assert!(
        list_text.contains("running")
            || list_text.contains("completed")
            || list_text.contains("stopping"),
        "background job not force-killed by cancelling its reader: {list_text}"
    );
    assert!(
        !list_text.contains("killed"),
        "job_output cancel killed background job: {list_text}"
    );
}

#[test]
fn terminal_send_foreground_aborts_within_2500ms_on_cancel() {
    let dir = temp_dir("termsend");
    let wd = dir.to_string_lossy().to_string();
    let owner = format!("h2-term-owner-{}", std::process::id());
    let ctx_open = ToolSessionContext {
        ui_panel_port: None,
        ui_owner_chat_id: None,
        owner: Some(&owner),
        image_route: None,
        goal_authority: GoalAuthority::DirectHuman,
        goal_store: super::shared_goal_store(),
        cancel: None,
    };
    let open = execute_tool_session(
        "terminal_open",
        &serde_json::json!({"type": "shell"}).to_string(),
        Some(&wd),
        &[],
        &ctx_open,
    )
    .result
    .expect("terminal_open ok");
    let sid = open.split_whitespace().nth(3).unwrap_or("").to_string();
    assert!(sid.starts_with("pty-"), "parsed session id from: {open}");

    let flag = Arc::new(AtomicBool::new(false));
    let flag_worker = Arc::clone(&flag);
    let owner_worker = owner.clone();
    let wd_worker = wd.clone();
    let sid_worker = sid.clone();
    let (tx, rx) = mpsc::sync_channel(1);
    // bgv-allow(raw-thread-spawn): test worker running foreground terminal_send (blocking PTY I/O, not CPU parallelism) to prove cancel interrupts it.
    std::thread::spawn(move || {
        let ctx = ToolSessionContext {
            ui_panel_port: None,
            ui_owner_chat_id: None,
            owner: Some(&owner_worker),
            image_route: None,
            goal_authority: GoalAuthority::DirectHuman,
            goal_store: super::shared_goal_store(),
            cancel: Some(flag_worker),
        };
        let send_args: Value = serde_json::json!({
            "sessionId": sid_worker,
            "text": "yes",
            "submit": true
        });
        let out = execute_tool_session(
            "terminal_send",
            &send_args.to_string(),
            Some(&wd_worker),
            &[],
            &ctx,
        )
        .result;
        let _ = tx.send(out);
    });

    wait_brief(250);
    flag.store(true, Ordering::SeqCst);
    let got = rx.recv_timeout(Duration::from_millis(2500));

    let _ = execute_tool_session(
        "terminal_close",
        &serde_json::json!({"sessionId": sid}).to_string(),
        Some(&wd),
        &[],
        &ctx_open,
    );
    default_terminal_registry().close_owner(Some(&owner));
    let _ = std::fs::remove_dir_all(&dir);
    assert!(
        got.is_ok(),
        "terminal_send must abort within 2.5s of cancel, got {got:?}"
    );
}
