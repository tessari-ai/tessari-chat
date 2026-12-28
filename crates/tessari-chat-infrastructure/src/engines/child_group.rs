//! Process-group lifecycle helpers for our own spawned sidecar child processes.

use std::time::Duration;
use tokio::process::Child;

#[cfg(unix)]
fn signal_pgid(pgid: u32, sig: i32) {
    if let Ok(pgid_i32) = libc::pid_t::try_from(pgid) {
        // SAFETY: killpg signals only the process group with this numeric pgid; no pointers involved.
        unsafe {
            libc::killpg(pgid_i32, sig);
        }
    }
}

#[cfg(not(unix))]
fn signal_pgid(_pgid: u32, _sig: i32) {}

/// Sends SIGKILL to the owned child's process group and requests direct child kill (non-blocking).
/// Used from Drop paths where awaiting is impossible. Never targets any PID we did not spawn.
pub(crate) fn kill_group_now(child: &mut Child) {
    if let Some(pid) = child.id() {
        signal_pgid(pid, libc_sigkill());
    }
    let _ = child.start_kill();
}

#[cfg(unix)]
fn libc_sigkill() -> i32 {
    libc::SIGKILL
}

#[cfg(not(unix))]
fn libc_sigkill() -> i32 {
    0
}

/// Graceful SIGTERM to the owned process group, bounded 4s wait, then SIGKILL + reap of direct child.
pub(crate) async fn stop_child_group(child: &mut Child) {
    if child.id().is_some() {
        if let Some(pid) = child.id() {
            signal_pgid(pid, libc_sigterm());
        }
        if tokio::time::timeout(Duration::from_secs(4), child.wait())
            .await
            .is_ok()
        {
            return;
        }
    }
    kill_group_now(child);
    let _ = child.wait().await;
}

#[cfg(unix)]
fn libc_sigterm() -> i32 {
    libc::SIGTERM
}

#[cfg(not(unix))]
fn libc_sigterm() -> i32 {
    0
}
