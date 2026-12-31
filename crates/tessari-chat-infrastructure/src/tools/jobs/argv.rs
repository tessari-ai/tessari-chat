//! Argv-only background child lifecycle (`spawn` without shell, process-group TERM->KILL, reap).

use std::io;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// Owns one argv-spawned background process in its own process group.
pub struct ArgvBackgroundHandle {
    child: Option<std::process::Child>,
    pgid: u32,
    reaped: bool,
}

impl ArgvBackgroundHandle {
    pub fn pgid(&self) -> u32 {
        self.pgid
    }

    pub fn was_reaped(&self) -> bool {
        self.reaped
    }

    /// Graceful process-group stop: TERM -> bounded grace -> group KILL + `kill`, then reap leader.
    /// Synchronous helper for non-async worker/test threads (uses `try_wait` + `park_timeout`).
    pub fn cancel_and_reap(&mut self, grace_ms: u64) -> bool {
        if self.reaped {
            return true;
        }
        super::super::bash_op::signal_group(self.pgid, "TERM");
        if self.poll_reap_for(Duration::from_millis(grace_ms)) {
            return true;
        }
        super::super::bash_op::signal_group(self.pgid, "KILL");
        if let Some(child) = self.child.as_mut() {
            let _ = child.kill();
        }
        self.poll_reap_for(Duration::from_secs(5))
    }

    /// Waits for natural exit up to `timeout_ms` and reaps leader without sending signals.
    pub fn wait_reap(&mut self, timeout_ms: u64) -> bool {
        if self.reaped {
            return true;
        }
        self.poll_reap_for(Duration::from_millis(timeout_ms))
    }

    fn poll_reap_for(&mut self, budget: Duration) -> bool {
        let start = Instant::now();
        loop {
            let exited = match self.child.as_mut() {
                Some(child) => matches!(child.try_wait(), Ok(Some(_))),
                None => true,
            };
            if exited {
                self.reaped = true;
                return true;
            }
            if start.elapsed() >= budget {
                return false;
            }
            std::thread::park_timeout(Duration::from_millis(10));
        }
    }
}

impl Drop for ArgvBackgroundHandle {
    fn drop(&mut self) {
        if self.reaped {
            return;
        }
        // Cleanup guarantee on drop/panic: always kill process group and reap direct child
        // so a dropped handle never leaks orphaned child processes.
        super::super::bash_op::signal_group(self.pgid, "KILL");
        if let Some(child) = self.child.as_mut() {
            let _ = child.kill();
        }
        let _ = self.poll_reap_for(Duration::from_secs(5));
    }
}

/// Spawns `argv` directly (no shell) in a new process group (`pgid == child pid`).
pub fn spawn_argv_background(
    argv: &[String],
    workdir: &Path,
) -> Result<ArgvBackgroundHandle, String> {
    let Some((program, rest)) = argv.split_first() else {
        return Err("argv must contain at least program path".to_string());
    };
    if program.trim().is_empty() {
        return Err("argv program path must not be empty".to_string());
    }
    let mut cmd = Command::new(program);
    cmd.args(rest)
        .current_dir(workdir)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }
    let child = cmd.spawn().map_err(|e: io::Error| e.to_string())?;
    let pid = child.id();
    Ok(ArgvBackgroundHandle {
        child: Some(child),
        pgid: pid,
        reaped: false,
    })
}

/// Returns live (non-zombie) PIDs currently in process group `pgid` (audited OS instrument).
pub fn live_pids_in_group(pgid: u32) -> Vec<u32> {
    let Ok(out) = Command::new("ps")
        .args(["-axo", "pid=,pgid=,stat="])
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
    else {
        return Vec::new();
    };
    let text = String::from_utf8_lossy(&out.stdout);
    let mut pids = Vec::new();
    for line in text.lines() {
        let mut parts = line.split_whitespace();
        let (Some(pid_s), Some(pgid_s), Some(stat_s)) = (parts.next(), parts.next(), parts.next())
        else {
            continue;
        };
        let (Ok(pid), Ok(g)) = (pid_s.parse::<u32>(), pgid_s.parse::<u32>()) else {
            continue;
        };
        if g == pgid && !stat_s.starts_with('Z') {
            pids.push(pid);
        }
    }
    pids
}
