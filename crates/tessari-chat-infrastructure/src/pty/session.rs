//! Safe `PtyProcess` session wrapper reusing project `pty_driver` with reaping monitor.

use std::fs::File;
use std::io::{self, Read, Write};
use std::os::unix::io::AsRawFd;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use futures::channel::mpsc::{channel, Receiver};

use crate::tools::pty_driver::{
    resize_pty_master, signal_group_kill, signal_group_term, signal_session_kill,
    signal_session_term, spawn_shell_pty_with,
};

use super::sys::{args_for_shell, exit_code_from_status, resolve_shell};

/// Event emitted by a PTY worker.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PtyEvent {
    /// Raw PTY master output bytes.
    Output(Vec<u8>),
    /// Child process exited and was reaped with this exit code.
    Exited(i32),
}

const MAX_BACKLOG_BYTES: usize = 4 * 1024 * 1024;
const EV_CHANNEL_CAP: usize = 512;
const WAKE_CHANNEL_CAP: usize = 64;
const EXIT_SEND_TIMEOUT: Duration = Duration::from_secs(3);
const POLL_IDLE: Duration = Duration::from_millis(20);
const TERM_GRACE: Duration = Duration::from_millis(700);

/// Handle to one interactive PTY child session with owned reaping monitor.
pub struct PtyProcess {
    master: Arc<File>,
    pid: u32,
    ev_rx: Receiver<PtyEvent>,
    wake_rx: Option<Receiver<()>>,
    queued_bytes: Arc<AtomicUsize>,
    dropped_chunks: Arc<AtomicU64>,
    running: Arc<AtomicBool>,
    stop: Arc<AtomicBool>,
    monitor_join: Option<JoinHandle<()>>,
    write_lock: Mutex<()>,
}

impl PtyProcess {
    /// Spawns user's default interactive shell in `cwd` with `(cols, rows)`.
    pub fn spawn_default(cwd: &Path, cols: u16, rows: u16) -> io::Result<Self> {
        let shell = resolve_shell();
        Self::spawn_with_shell(&shell, cwd, cols, rows)
    }

    /// Spawns explicit shell binary in `cwd` with `(cols, rows)`.
    pub fn spawn_with_shell(shell: &Path, cwd: &Path, cols: u16, rows: u16) -> io::Result<Self> {
        if !cwd.is_dir() {
            return Err(io::Error::other(format!(
                "pty cwd is not a directory: {}",
                cwd.display()
            )));
        }
        let args = args_for_shell(shell);
        let spawn = spawn_shell_pty_with(shell, args, cwd, cols, rows).map_err(io::Error::other)?;
        Self::from_spawn_parts(spawn)
    }

    fn from_spawn_parts(spawn: crate::tools::pty_driver::PtySpawn) -> io::Result<Self> {
        let crate::tools::pty_driver::PtySpawn { master, child, pid } = spawn;
        let mut reader_file = master.try_clone()?;
        let (ev_tx, ev_rx) = channel::<PtyEvent>(EV_CHANNEL_CAP);
        let (wake_tx, wake_rx) = channel::<()>(WAKE_CHANNEL_CAP);

        let queued_bytes = Arc::new(AtomicUsize::new(0));
        let dropped_chunks = Arc::new(AtomicU64::new(0));
        let running = Arc::new(AtomicBool::new(true));
        let stop = Arc::new(AtomicBool::new(false));

        let r_qb = queued_bytes.clone();
        let r_drop = dropped_chunks.clone();
        let r_running = running.clone();
        let mut r_ev = ev_tx.clone();
        let mut r_wake = wake_tx.clone();

        // bgv-allow(raw-thread-spawn): one owned PTY reader thread per session draining master into bounded channel.
        std::thread::spawn(move || {
            let mut buf = [0u8; 8192];
            while r_running.load(Ordering::Relaxed) {
                match reader_file.read(&mut buf) {
                    Ok(0) => break,
                    Ok(n) => {
                        let cur = r_qb.load(Ordering::Relaxed);
                        if cur.saturating_add(n) > MAX_BACKLOG_BYTES {
                            r_drop.fetch_add(1, Ordering::Relaxed);
                            continue;
                        }
                        r_qb.fetch_add(n, Ordering::Relaxed);
                        if r_ev.try_send(PtyEvent::Output(buf[..n].to_vec())).is_ok() {
                            let _ = r_wake.try_send(());
                        } else {
                            r_qb.fetch_sub(n, Ordering::Relaxed);
                            r_drop.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                    Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                    Err(_) => break,
                }
            }
        });

        let m_running = running.clone();
        let m_stop = stop.clone();
        let m_child = child;
        let mut m_ev = ev_tx;
        let mut m_wake = wake_tx;
        let pg = i32::try_from(pid).unwrap_or(-1);

        // bgv-allow(raw-thread-spawn): single reaping monitor thread per session owning child.try_wait and terminate escalation.
        let monitor_join = std::thread::spawn(move || {
            let mut term_started: Option<Instant> = None;
            loop {
                let mut status_opt = None;
                if let Ok(mut c) = m_child.lock() {
                    if let Ok(Some(st)) = c.try_wait() {
                        status_opt = Some(st);
                    }
                }
                if let Some(st) = status_opt {
                    m_running.store(false, Ordering::Relaxed);
                    let code = exit_code_from_status(&st);
                    let mut exit_ev = PtyEvent::Exited(code);
                    let deadline = Instant::now() + EXIT_SEND_TIMEOUT;
                    let _ = m_wake.try_send(());
                    loop {
                        match m_ev.try_send(exit_ev) {
                            Ok(()) => {
                                let _ = m_wake.try_send(());
                                break;
                            }
                            Err(e) => {
                                if e.is_disconnected()
                                    || m_ev.is_closed()
                                    || Instant::now() >= deadline
                                {
                                    break;
                                }
                                exit_ev = e.into_inner();
                                std::thread::park_timeout(Duration::from_millis(5));
                            }
                        }
                    }
                    break;
                }
                if m_stop.load(Ordering::Relaxed) || m_ev.is_closed() {
                    if term_started.is_none() {
                        signal_session_term(pg);
                        let _ = signal_group_term(pg);
                        term_started = Some(Instant::now());
                    } else if let Some(t0) = term_started {
                        if t0.elapsed() >= TERM_GRACE {
                            let _ = signal_group_kill(pg);
                            signal_session_kill(pg);
                            if let Ok(mut c) = m_child.lock() {
                                let _ = c.kill();
                            }
                        }
                    }
                }
                std::thread::park_timeout(POLL_IDLE);
            }
        });

        Ok(Self {
            master,
            pid,
            ev_rx,
            wake_rx: Some(wake_rx),
            queued_bytes,
            dropped_chunks,
            running,
            stop,
            monitor_join: Some(monitor_join),
            write_lock: Mutex::new(()),
        })
    }

    /// Writes exact bytes to PTY master.
    pub fn write_bytes(&self, data: &[u8]) -> io::Result<()> {
        if !self.running.load(Ordering::Relaxed) {
            return Err(io::Error::other("terminal session is not running"));
        }
        let _guard = self.write_lock.lock().unwrap_or_else(|e| e.into_inner());
        let mut w: &File = &self.master;
        w.write_all(data)
    }

    /// Resizes PTY window to `(cols, rows)`.
    pub fn resize(&self, cols: u16, rows: u16) -> io::Result<()> {
        resize_pty_master(self.master.as_raw_fd(), cols, rows).map_err(io::Error::other)
    }

    /// Non-blocking drain of queued PTY events.
    pub fn drain_events(&mut self) -> Vec<PtyEvent> {
        let mut out = Vec::new();
        while let Ok(ev) = self.ev_rx.try_recv() {
            if let PtyEvent::Output(b) = &ev {
                let len = b.len();
                let _ = self
                    .queued_bytes
                    .try_update(Ordering::Relaxed, Ordering::Relaxed, |q| {
                        Some(q.saturating_sub(len))
                    });
            }
            out.push(ev);
        }
        out
    }

    /// Takes wake channel receiver once (used by UI to wake on new output without polling).
    pub fn take_wake_receiver(&mut self) -> Option<Receiver<()>> {
        self.wake_rx.take()
    }

    /// Child process id.
    pub fn child_pid(&self) -> u32 {
        self.pid
    }

    /// Whether child is still running.
    pub fn is_running(&self) -> bool {
        self.running.load(Ordering::Relaxed)
    }

    /// Number of PTY output chunks dropped due to bounded backlog cap (loss accounting).
    pub fn dropped_chunks(&self) -> u64 {
        self.dropped_chunks.load(Ordering::Relaxed)
    }

    /// Terminates session group and joins monitor after child is reaped (idempotent).
    pub fn terminate(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(h) = self.monitor_join.take() {
            let _ = h.join();
        }
        self.running.store(false, Ordering::SeqCst);
    }

    /// Compatibility helper alias for bounded drain.
    pub fn wait_slice(&mut self, max_wait: Duration) -> Vec<PtyEvent> {
        let deadline = std::time::Instant::now() + max_wait.min(Duration::from_millis(50));
        loop {
            let evs = self.drain_events();
            if !evs.is_empty() || std::time::Instant::now() >= deadline {
                return evs;
            }
            std::thread::park_timeout(Duration::from_millis(2));
        }
    }
}

impl Drop for PtyProcess {
    fn drop(&mut self) {
        self.terminate();
    }
}
