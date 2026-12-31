//! Managed child process spawning with bounded stderr tail drain and kill/reap RAII guard.

use std::io::Read;
use std::path::PathBuf;
use std::process::{Child, ChildStderr, ChildStdout, Command, Stdio};
use std::thread::{self, JoinHandle};

use crate::error::{Error, Result};

use super::argv::{FFMPEG_BIN, FFPROBE_BIN};

const MAX_STDERR_TAIL_BYTES: usize = 64 * 1024;

pub(crate) fn ffmpeg_command() -> Command {
    Command::new(FFMPEG_BIN)
}

pub(crate) fn ffprobe_command() -> Command {
    Command::new(FFPROBE_BIN)
}

fn spawn_stderr_drain(mut stderr: ChildStderr) -> std::io::Result<JoinHandle<Vec<u8>>> {
    thread::Builder::new()
        .name("media-stderr-tail".to_string())
        .spawn(move || {
            let mut tail: Vec<u8> = Vec::new();
            let mut chunk = [0u8; 8192];
            loop {
                match stderr.read(&mut chunk) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => {
                        tail.extend_from_slice(&chunk[..n]);
                        if tail.len() > MAX_STDERR_TAIL_BYTES {
                            let excess = tail.len() - MAX_STDERR_TAIL_BYTES;
                            drop(tail.drain(..excess));
                        }
                    }
                }
            }
            tail
        })
}

pub(crate) fn spawn_managed(
    mut cmd: Command,
    stdin_cfg: Stdio,
    partial_path: Option<PathBuf>,
) -> Result<ChildKillGuard> {
    cmd.stdin(stdin_cfg)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let child = cmd.spawn()?;
    let mut guard = ChildKillGuard {
        child: Some(child),
        stderr_handle: None,
        partial_path,
        committed: false,
    };
    if let Some(c) = guard.child.as_mut() {
        if let Some(stderr) = c.stderr.take() {
            guard.stderr_handle = Some(spawn_stderr_drain(stderr)?);
        }
    }
    Ok(guard)
}

pub(crate) fn read_stdout_capped(guard: &mut ChildKillGuard, cap_bytes: usize) -> Result<Vec<u8>> {
    let mut stdout = guard.take_stdout()?;
    let limit = u64::try_from(cap_bytes)
        .map_err(|_| Error::validation("stdout cap u64 overflow"))?
        .saturating_add(1);
    let mut buf = Vec::new();
    stdout
        .by_ref()
        .take(limit)
        .read_to_end(&mut buf)
        .map_err(Error::Io)?;
    Ok(buf)
}

pub(crate) struct ChildKillGuard {
    child: Option<Child>,
    stderr_handle: Option<JoinHandle<Vec<u8>>>,
    partial_path: Option<PathBuf>,
    committed: bool,
}

impl ChildKillGuard {
    pub(crate) fn child_mut(&mut self) -> Result<&mut Child> {
        self.child
            .as_mut()
            .ok_or_else(|| Error::conflict("child process already reaped"))
    }

    pub(crate) fn take_stdout(&mut self) -> Result<ChildStdout> {
        let c = self.child_mut()?;
        c.stdout
            .take()
            .ok_or_else(|| Error::conflict("child stdout already taken"))
    }

    pub(crate) fn kill_now(&mut self) {
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }

    fn join_stderr(&mut self) -> Vec<u8> {
        match self.stderr_handle.take() {
            Some(handle) => handle.join().unwrap_or_default(),
            None => Vec::new(),
        }
    }

    fn remove_partial(&self) {
        if let Some(p) = &self.partial_path {
            let _ = std::fs::remove_file(p);
        }
    }

    pub(crate) fn wait_for_exit(&mut self) -> Result<Vec<u8>> {
        if let Some(c) = self.child.as_mut() {
            if let Some(stdin) = c.stdin.take() {
                drop(stdin);
            }
        }
        let mut child = self
            .child
            .take()
            .ok_or_else(|| Error::conflict("child process already reaped"))?;
        let status = match child.wait() {
            Ok(s) => s,
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(Error::Io(e));
            }
        };
        let tail = self.join_stderr();
        if !status.success() {
            self.remove_partial();
            self.committed = true;
            let tail_str = String::from_utf8_lossy(&tail);
            let short: String = tail_str
                .chars()
                .rev()
                .take(800)
                .collect::<Vec<_>>()
                .into_iter()
                .rev()
                .collect();
            return Err(Error::validation(format!(
                "media tool exited with {status}: {short}"
            )));
        }
        if self.partial_path.is_none() {
            self.committed = true;
        }
        Ok(tail)
    }

    pub(crate) fn mark_committed(&mut self) {
        self.committed = true;
    }
}

impl Drop for ChildKillGuard {
    fn drop(&mut self) {
        self.kill_now();
        let _ = self.join_stderr();
        if !self.committed {
            self.remove_partial();
        }
    }
}
