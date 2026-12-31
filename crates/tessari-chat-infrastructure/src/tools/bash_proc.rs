//! Process supervision for `dsh-bash-local` background jobs and admission-fallback direct runs.

use std::path::{Path, PathBuf};
use std::process::ExitStatus;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Arc};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use super::bash_op::{kill_process_group, signal_group, spawn_shell};
use super::job_render::{render_bash_result, stream_text, MAX_OUTPUT_BYTES};
use super::jobs::{JobRecord, JobRegistry, MAX_CONCURRENT_JOBS};

const MAX_SPILL_BYTES: usize = 64 * 1024 * 1024;
pub(crate) const GRACE_MS: u64 = 3_000;

pub(crate) const LIMIT_REFUSAL: &str = "background job limit reached for this owner (limit: 10); use job_kill to stop an unneeded job, wait for it to finish, then retry";

static ID_COUNTER: AtomicU64 = AtomicU64::new(1);

fn next_job_id(registry: &JobRegistry) -> String {
    loop {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| u64::try_from(d.as_nanos()).unwrap_or(u64::MAX))
            .unwrap_or(0);
        let seq = ID_COUNTER.fetch_add(1, Ordering::Relaxed);
        let id = format!(
            "bash-{:016x}",
            nanos ^ seq.wrapping_mul(0x9E37_79B9_7F4A_7C15)
        );
        if !registry.contains(&id) {
            return id;
        }
    }
}

fn drain_into_registry(
    registry: &JobRegistry,
    id: &str,
    rx: &mpsc::Receiver<(bool, Vec<u8>)>,
) -> bool {
    let mut disconnected = false;
    loop {
        match rx.try_recv() {
            Ok((is_err, bytes)) => registry.push_output(id, is_err, &bytes),
            Err(mpsc::TryRecvError::Empty) => break,
            Err(mpsc::TryRecvError::Disconnected) => {
                disconnected = true;
                break;
            }
        }
    }
    disconnected
}

fn push_capped(target: &mut Vec<u8>, bytes: &[u8]) {
    if target.len() < MAX_SPILL_BYTES {
        let room = MAX_SPILL_BYTES - target.len();
        target.extend_from_slice(&bytes[..bytes.len().min(room)]);
    }
}

fn drain_into_buffers(
    out: &mut Vec<u8>,
    err: &mut Vec<u8>,
    rx: &mpsc::Receiver<(bool, Vec<u8>)>,
) -> bool {
    let mut disconnected = false;
    loop {
        match rx.try_recv() {
            Ok((is_err, bytes)) => {
                if is_err {
                    push_capped(err, &bytes);
                } else {
                    push_capped(out, &bytes);
                }
            }
            Err(mpsc::TryRecvError::Empty) => break,
            Err(mpsc::TryRecvError::Disconnected) => {
                disconnected = true;
                break;
            }
        }
    }
    disconnected
}

fn drain_after_exit(rx: &mpsc::Receiver<(bool, Vec<u8>)>, mut push: impl FnMut(bool, &[u8])) {
    let deadline = Instant::now() + Duration::from_millis(1_000);
    while Instant::now() < deadline {
        match rx.recv_timeout(Duration::from_millis(25)) {
            Ok((is_err, bytes)) => push(is_err, &bytes),
            Err(mpsc::RecvTimeoutError::Timeout) => {
                if let Ok((is_err, bytes)) = rx.try_recv() {
                    push(is_err, &bytes);
                } else {
                    break;
                }
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }
    }
}

fn write_spill(prefix: &str, suffix: &str, bytes: &[u8]) -> Option<String> {
    if bytes.len() <= MAX_OUTPUT_BYTES {
        return None;
    }
    let path: PathBuf = std::env::temp_dir().join(format!("dsh-bash-spill-{prefix}-{suffix}.log"));
    std::fs::write(&path, bytes).ok()?;
    path.to_str().map(str::to_string)
}

fn signal_of(status: &ExitStatus) -> Option<i32> {
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt;
        status.signal()
    }
    #[cfg(not(unix))]
    {
        None
    }
}

/// Registers a background bash job and starts its owned supervisor thread.
pub(crate) fn spawn_job(
    command: &str,
    workdir: &Path,
    owner: Option<String>,
    registry: &Arc<JobRegistry>,
) -> Result<String, String> {
    if registry.active_count(owner.as_deref()) >= MAX_CONCURRENT_JOBS {
        return Err(LIMIT_REFUSAL.to_string());
    }
    let id = next_job_id(registry);
    registry.insert_job(JobRecord::new(&id, command, owner));
    let mut shell = match spawn_shell(command, workdir) {
        Ok(s) => s,
        Err(e) => {
            registry.fail_spawn(&id, &e);
            return Err(e);
        }
    };
    let pid = shell.child.id();
    registry.set_pgid(&id, pid);
    let reg = Arc::clone(registry);
    let job_id = id.clone();
    // bgv-allow(raw-thread-spawn): one owned supervisor per background job (blocks on pipe channel recv_timeout + try_wait, handles cancel SIGTERM/SIGKILL grace and settles via Condvar; cannot use rayon which forbids blocking I/O and cannot use tokio task from sync execute_tool).
    std::thread::spawn(move || {
        let cancel = reg
            .cancel_flag(&job_id)
            .unwrap_or_else(|| Arc::new(std::sync::atomic::AtomicBool::new(false)));
        let mut term_at: Option<Instant> = None;
        let mut kill_sent = false;
        loop {
            drain_into_registry(&reg, &job_id, &shell.rx);
            if cancel.load(Ordering::SeqCst) {
                if term_at.is_none() {
                    signal_group(pid, "TERM");
                    term_at = Some(Instant::now());
                } else if !kill_sent
                    && term_at
                        .map(|t| t.elapsed() >= Duration::from_millis(GRACE_MS))
                        .unwrap_or(false)
                {
                    signal_group(pid, "KILL");
                    let _ = shell.child.kill();
                    kill_sent = true;
                }
            }
            match shell.child.try_wait() {
                Ok(Some(status)) => {
                    let _ = drain_into_registry(&reg, &job_id, &shell.rx);
                    drain_after_exit(&shell.rx, |is_err, bytes| {
                        reg.push_output(&job_id, is_err, bytes);
                    });
                    reg.settle_process(&job_id, &status, "0");
                    return;
                }
                Ok(None) => match shell.rx.recv_timeout(Duration::from_millis(20)) {
                    Ok((is_err, bytes)) => reg.push_output(&job_id, is_err, &bytes),
                    Err(mpsc::RecvTimeoutError::Timeout) => {}
                    Err(mpsc::RecvTimeoutError::Disconnected) => {}
                },
                Err(_) => {
                    kill_process_group(&mut shell.child);
                    if let Ok(status) = shell.child.wait() {
                        reg.settle_process(&job_id, &status, "0");
                    }
                    return;
                }
            }
        }
    });
    Ok(id)
}

/// Fallback foreground run with deadline termination when the per-owner job limit is full.
pub(crate) fn run_direct(
    command: &str,
    workdir: &Path,
    timeout_ms: f64,
    timeout_label: &str,
    cancel: Option<&std::sync::atomic::AtomicBool>,
) -> Result<String, String> {
    let mut shell = spawn_shell(command, workdir)?;
    let mut out = Vec::new();
    let mut err = Vec::new();
    let started = Instant::now();
    let limit = Duration::from_secs_f64(timeout_ms / 1000.0);
    let mut timed_out = false;

    let status = loop {
        drain_into_buffers(&mut out, &mut err, &shell.rx);
        match shell.child.try_wait() {
            Ok(Some(st)) => {
                drain_after_exit(&shell.rx, |is_err, bytes| {
                    push_capped(if is_err { &mut err } else { &mut out }, bytes);
                });
                break st;
            }
            Ok(None) => {
                if cancel.is_some_and(|f| f.load(Ordering::SeqCst)) {
                    kill_process_group(&mut shell.child);
                    let _ = shell.child.wait();
                    return Err("tool call aborted before dispatch".to_string());
                }
                if started.elapsed() >= limit {
                    timed_out = true;
                    signal_group(shell.child.id(), "TERM");
                    let term_start = Instant::now();
                    let exit = loop {
                        match shell.child.try_wait() {
                            Ok(Some(st)) => break Some(st),
                            Ok(None) => {
                                if term_start.elapsed() >= Duration::from_millis(GRACE_MS) {
                                    break None;
                                }
                                if let Ok((is_err, bytes)) =
                                    shell.rx.recv_timeout(Duration::from_millis(25))
                                {
                                    push_capped(if is_err { &mut err } else { &mut out }, &bytes);
                                }
                            }
                            Err(_) => break None,
                        }
                    };
                    match exit {
                        Some(st) => {
                            drain_after_exit(&shell.rx, |is_err, bytes| {
                                push_capped(if is_err { &mut err } else { &mut out }, bytes);
                            });
                            break st;
                        }
                        None => {
                            kill_process_group(&mut shell.child);
                            let st = shell
                                .child
                                .wait()
                                .map_err(|e| format!("failed waiting for bash: {e}"))?;
                            drain_after_exit(&shell.rx, |is_err, bytes| {
                                push_capped(if is_err { &mut err } else { &mut out }, bytes);
                            });
                            break st;
                        }
                    }
                }
                if let Ok((is_err, bytes)) = shell.rx.recv_timeout(Duration::from_millis(20)) {
                    push_capped(if is_err { &mut err } else { &mut out }, &bytes);
                }
            }
            Err(e) => {
                kill_process_group(&mut shell.child);
                let _ = shell.child.wait();
                return Err(format!("failed waiting for bash: {e}"));
            }
        }
    };

    let tag = format!("{:x}", ID_COUNTER.fetch_add(1, Ordering::Relaxed));
    let out_spill = write_spill(&tag, "stdout", &out);
    let err_spill = write_spill(&tag, "stderr", &err);
    let out_txt = stream_text(&out, out.len() > MAX_OUTPUT_BYTES, out_spill.as_deref());
    let err_txt = stream_text(&err, err.len() > MAX_OUTPUT_BYTES, err_spill.as_deref());
    Ok(render_bash_result(
        &out_txt,
        &err_txt,
        signal_of(&status),
        status.code(),
        timed_out,
        timeout_label,
        None,
    ))
}
