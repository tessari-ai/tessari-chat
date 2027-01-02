//! Real kernel PTY integration tests (isolated temp cwd, real shell child, reaping checks).

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use super::{PtyEvent, PtyProcess};

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let p =
            std::env::temp_dir().join(format!("tessari-pty-{tag}-{nanos}-{}", std::process::id()));
        std::fs::create_dir_all(&p).expect("create pty temp dir");
        Self { path: p }
    }

    fn canon(&self) -> PathBuf {
        self.path.canonicalize().expect("canonicalize pty temp dir")
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn has_line(text: &str, expected: &str) -> bool {
    text.split('\n')
        .map(|l| l.trim_end_matches('\r').trim())
        .any(|l| l == expected)
}

fn collect_until(p: &mut PtyProcess, pred: impl Fn(&str) -> bool, timeout: Duration) -> String {
    let deadline = Instant::now() + timeout;
    let mut acc = String::new();
    while Instant::now() < deadline {
        for ev in p.drain_events() {
            if let PtyEvent::Output(b) = ev {
                acc.push_str(&String::from_utf8_lossy(&b));
            }
        }
        if pred(&acc) {
            return acc;
        }
        std::thread::yield_now();
    }
    acc
}

fn wait_exit_code(p: &mut PtyProcess, timeout: Duration) -> Option<i32> {
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        for ev in p.drain_events() {
            if let PtyEvent::Exited(code) = ev {
                return Some(code);
            }
        }
        std::thread::yield_now();
    }
    None
}

fn child_reaped_esrch(pid: u32) -> bool {
    let pid_i32 = i32::try_from(pid).unwrap_or(-1);
    // SAFETY: libc::kill with signal 0 never delivers a signal; it only checks existence of pid.
    let rc = unsafe { libc::kill(pid_i32, 0) };
    rc == -1
}

#[test]
fn pty_process_runs_shell_commands_in_cwd_and_captures_standalone_output() {
    let tmp = TempDir::new("cwd");
    let cwd_c = tmp.canon();
    let cwd_s = cwd_c.to_string_lossy().to_string();
    let mut p = PtyProcess::spawn_with_shell(Path::new("/bin/sh"), &cwd_c, 80, 24)
        .expect("pty spawn must succeed");

    p.write_bytes(b"echo G24PTY_MARK_8c41\n")
        .expect("write echo command");
    let out = collect_until(
        &mut p,
        |s| has_line(s, "G24PTY_MARK_8c41"),
        Duration::from_secs(6),
    );
    assert!(
        has_line(&out, "G24PTY_MARK_8c41"),
        "expected standalone command output line G24PTY_MARK_8c41 (distinct from typed echo line), got:\n{out}"
    );

    p.write_bytes(b"pwd\n").expect("write pwd command");
    let out_pwd = collect_until(&mut p, |s| has_line(s, &cwd_s), Duration::from_secs(6));
    assert!(
        has_line(&out_pwd, &cwd_s),
        "expected pwd line equal to temp cwd {cwd_s} (cwd must be applied before exec), got:\n{out_pwd}"
    );

    let pid = p.child_pid();
    assert!(pid > 0, "child_pid must be positive OS pid, got {pid}");
    p.terminate();
    drop(p);
    assert!(
        child_reaped_esrch(pid),
        "child {pid} must be reaped after terminate/drop (kill(pid,0) must return -1/ESRCH, never zombie)"
    );
}

#[test]
fn pty_resize_and_exit_code_and_reaping_leave_no_zombies() {
    let tmp = TempDir::new("resize");
    let cwd_c = tmp.canon();
    let mut p = PtyProcess::spawn_with_shell(Path::new("/bin/sh"), &cwd_c, 80, 24)
        .expect("pty spawn must succeed");
    let pid = p.child_pid();
    assert!(pid > 0, "child_pid must be positive OS pid");

    p.resize(100, 30).expect("pty resize ioctl must succeed");
    p.write_bytes(b"stty size\n").expect("write stty size");
    let out = collect_until(&mut p, |s| has_line(s, "30 100"), Duration::from_secs(6));
    assert!(
        has_line(&out, "30 100"),
        "expected `stty size` to print `30 100` after resize(100, 30), got:\n{out}"
    );

    p.write_bytes(b"exit 7\n").expect("write exit 7");
    let code = wait_exit_code(&mut p, Duration::from_secs(6));
    assert_eq!(
        code,
        Some(7),
        "exit 7 must emit PtyEvent::Exited(Some(7)) after reaping child"
    );
    assert!(
        child_reaped_esrch(pid),
        "child {pid} must be reaped after exit 7 (no zombie left behind)"
    );
    drop(p);
}
