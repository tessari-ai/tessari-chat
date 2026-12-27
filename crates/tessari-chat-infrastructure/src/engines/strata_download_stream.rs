//! Streaming runner for `strata install` with bounded progress channel and
//! process-group teardown on cancel, error, or drop.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::process::Stdio;
use std::task::{Context, Poll};

use futures::channel::mpsc;
use futures::{SinkExt, Stream};
use tokio::io::{AsyncBufReadExt, BufReader};

use super::strata_catalog::strata_control_paths;
use super::strata_download::{strata_install_args, StrataProgressAggregator, StrataProgressUpdate};
use crate::hf::DownloadProgress;

const CHANNEL_CAP: usize = 64;
const STDERR_TAIL_LINES: usize = 40;

/// Stream of official Strata install progress; dropping it cancels the process group.
pub struct StrataDownloadStream {
    receiver: mpsc::Receiver<Result<DownloadProgress, String>>,
    cancel_tx: Option<tokio::sync::oneshot::Sender<()>>,
}

impl StrataDownloadStream {
    /// Cancels the underlying installer process group while keeping the stream readable to close.
    pub fn cancel(&mut self) {
        if let Some(tx) = self.cancel_tx.take() {
            let _ = tx.send(());
        }
    }
}

impl Stream for StrataDownloadStream {
    type Item = Result<DownloadProgress, String>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        Pin::new(&mut self.receiver).poll_next(cx)
    }
}

impl Drop for StrataDownloadStream {
    fn drop(&mut self) {
        self.cancel();
    }
}

fn kill_pgid(pgid: u32) {
    let kill_bin = if Path::new("/bin/kill").exists() {
        "/bin/kill"
    } else {
        "kill"
    };
    let neg = format!("-{}", pgid);
    let _ = std::process::Command::new(kill_bin)
        .args(["-KILL", &neg])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
}

struct GroupGuard {
    pgid: Option<u32>,
}

impl Drop for GroupGuard {
    fn drop(&mut self) {
        if let Some(pgid) = self.pgid.take() {
            kill_pgid(pgid);
        }
    }
}

/// Starts an official `strata install` stream. Must be called inside a tokio runtime context.
pub fn download_strata_stream(
    family: &str,
    model: &str,
    models_dir: PathBuf,
    expected_total: u64,
) -> StrataDownloadStream {
    let Some((_control, _python, cli)) = strata_control_paths() else {
        return failed_stream("strata CLI is not installed");
    };
    let args = strata_install_args(family, model, &models_dir);
    spawn_stream_inner(
        cli,
        args,
        models_dir,
        expected_total,
        Some((family.to_string(), model.to_string())),
    )
}

fn failed_stream(message: &str) -> StrataDownloadStream {
    let (mut tx, receiver) = mpsc::channel(1);
    let _ = tx.try_send(Err(message.to_string()));
    StrataDownloadStream {
        receiver,
        cancel_tx: None,
    }
}

fn spawn_stream_inner(
    program: PathBuf,
    args: Vec<String>,
    models_dir: PathBuf,
    expected_total: u64,
    precheck: Option<(String, String)>,
) -> StrataDownloadStream {
    let (sender, receiver) = mpsc::channel(CHANNEL_CAP);
    let (cancel_tx, cancel_rx) = tokio::sync::oneshot::channel();
    tokio::spawn(async move {
        if let Some((family, model)) = precheck {
            if super::strata_plan::precheck_already_downloaded(
                &program,
                &family,
                &model,
                &models_dir,
            )
            .await
            {
                let mut tx = sender.clone();
                let _ = tx
                    .send(Ok(DownloadProgress::Finished(models_dir.clone())))
                    .await;
                return;
            }
        }
        run_install(program, args, models_dir, expected_total, sender, cancel_rx).await;
    });
    StrataDownloadStream {
        receiver,
        cancel_tx: Some(cancel_tx),
    }
}

async fn run_install(
    program: PathBuf,
    args: Vec<String>,
    models_dir: PathBuf,
    expected_total: u64,
    mut sender: mpsc::Sender<Result<DownloadProgress, String>>,
    mut cancel_rx: tokio::sync::oneshot::Receiver<()>,
) {
    if let Err(error) = tokio::fs::create_dir_all(&models_dir).await {
        let _ = sender
            .send(Err(format!("create {}: {error}", models_dir.display())))
            .await;
        return;
    }
    let mut cmd = tokio::process::Command::new(&program);
    cmd.args(&args)
        .current_dir(&models_dir)
        .env(
            "STRATA_SETTINGS_FILE",
            models_dir.join(".strata-data-settings.json"),
        )
        .env("STRATA_DATA_DIR", &models_dir)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    #[cfg(unix)]
    {
        cmd.process_group(0);
    }
    let mut child = match cmd.spawn() {
        Ok(child) => child,
        Err(error) => {
            let _ = sender
                .send(Err(format!(
                    "failed to start {}: {error}",
                    program.display()
                )))
                .await;
            return;
        }
    };
    // Keep stdin open so child installers never see premature EOF; dropped with `child`.
    let stdin_keepalive = child.stdin.take();
    let mut guard = GroupGuard { pgid: child.id() };
    let mut stdout = match child.stdout.take() {
        Some(out) => BufReader::new(out).lines(),
        None => {
            kill_pgid_of(&mut child).await;
            let _ = sender
                .send(Err("strata install stdout unavailable".to_string()))
                .await;
            return;
        }
    };
    let mut stderr = match child.stderr.take() {
        Some(err) => BufReader::new(err).lines(),
        None => {
            kill_pgid_of(&mut child).await;
            let _ = sender
                .send(Err("strata install stderr unavailable".to_string()))
                .await;
            return;
        }
    };

    let mut agg = StrataProgressAggregator::new(expected_total);
    let mut last_total = 0u64;
    if expected_total > 0 {
        last_total = expected_total;
        let _ = sender
            .send(Ok(DownloadProgress::Total(expected_total)))
            .await;
    }
    let mut stderr_tail: VecDeque<String> = VecDeque::new();
    let mut stdout_done = false;
    let mut stderr_done = false;
    let mut cancelled = false;
    let mut failure: Option<String> = None;
    let mut saw_finished = false;

    loop {
        if failure.is_some() || saw_finished || cancelled {
            break;
        }
        if stdout_done && stderr_done {
            break;
        }
        tokio::select! {
            biased;
            _ = &mut cancel_rx => {
                cancelled = true;
                break;
            }
            line = stdout.next_line(), if !stdout_done => {
                match line {
                    Ok(Some(line)) => {
                        match agg.handle_line(&line) {
                            Some(StrataProgressUpdate::Bytes { done, total }) => {
                                if total > 0 && total != last_total {
                                    last_total = total;
                                    if sender.send(Ok(DownloadProgress::Total(total))).await.is_err() {
                                        cancelled = true;
                                        break;
                                    }
                                }
                                if sender.send(Ok(DownloadProgress::Bytes(done))).await.is_err() {
                                    cancelled = true;
                                    break;
                                }
                            }
                            Some(StrataProgressUpdate::Finished) => {
                                saw_finished = true;
                            }
                            Some(StrataProgressUpdate::Failed(msg)) => {
                                failure = Some(msg);
                            }
                            None => {}
                        }
                    }
                    Ok(None) => stdout_done = true,
                    Err(_) => stdout_done = true,
                }
            }
            line = stderr.next_line(), if !stderr_done => {
                match line {
                    Ok(Some(line)) => {
                        if stderr_tail.len() >= STDERR_TAIL_LINES {
                            stderr_tail.pop_front();
                        }
                        stderr_tail.push_back(line);
                    }
                    Ok(None) => stderr_done = true,
                    Err(_) => stderr_done = true,
                }
            }
        }
        if failure.is_some() || saw_finished || cancelled {
            break;
        }
    }

    if cancelled || failure.is_some() || !saw_finished {
        kill_pgid_of(&mut child).await;
        drop(stdin_keepalive);
        guard.pgid = None;
        if cancelled {
            return;
        }
        let msg = failure.unwrap_or_else(|| {
            let tail = stderr_tail.iter().cloned().collect::<Vec<_>>().join("\n");
            if tail.is_empty() {
                "strata install ended without completion".to_string()
            } else {
                format!("strata install failed: {tail}")
            }
        });
        let _ = sender.send(Err(msg)).await;
        return;
    }

    drop(stdin_keepalive);
    match tokio::time::timeout(std::time::Duration::from_secs(30), child.wait()).await {
        Ok(Ok(status)) if status.success() => {
            guard.pgid = None;
            let _ = sender
                .send(Ok(DownloadProgress::Finished(models_dir.clone())))
                .await;
        }
        Ok(Ok(status)) => {
            kill_pgid_of(&mut child).await;
            guard.pgid = None;
            let tail = stderr_tail.iter().cloned().collect::<Vec<_>>().join("\n");
            let _ = sender
                .send(Err(format!("strata install exited with {status}: {tail}")))
                .await;
        }
        _ => {
            kill_pgid_of(&mut child).await;
            guard.pgid = None;
            let _ = sender
                .send(Err(
                    "strata install timed out waiting for exit after done".to_string()
                ))
                .await;
        }
    }
}

async fn kill_pgid_of(child: &mut tokio::process::Child) {
    if let Some(id) = child.id() {
        kill_pgid(id);
    }
    let _ = child.kill().await;
    let _ = child.wait().await;
}

#[cfg(test)]
#[path = "strata_download_precheck_tests.rs"]
mod precheck_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use futures::StreamExt;

    #[tokio::test]
    async fn mock_jsonl_progress_and_stderr_do_not_deadlock_and_finish() {
        let dir = std::env::temp_dir().join(format!("strata-stream-ok-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let script = concat!(
            "echo noise-on-stderr >&2; ",
            "echo '{\"event\":\"progress\",\"label\":\"w\",\"done_bytes\":100,\"total_bytes\":200}'; ",
            "echo '{\"event\":\"progress\",\"label\":\"w\",\"done_bytes\":200,\"total_bytes\":200}'; ",
            "echo '{\"event\":\"done\",\"exit_code\":0}'"
        );
        let mut stream = spawn_stream_inner(
            PathBuf::from("/bin/sh"),
            vec!["-c".to_string(), script.to_string()],
            dir.clone(),
            200,
            None,
        );
        let mut events = Vec::new();
        while let Some(ev) = tokio::time::timeout(std::time::Duration::from_secs(5), stream.next())
            .await
            .expect("stream timed out")
        {
            events.push(ev.expect("no error event expected"));
        }
        assert!(
            events.contains(&DownloadProgress::Finished(dir.clone())),
            "{events:?}"
        );
        assert!(dir.is_dir());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn mock_error_event_and_exit_code_surface_refusal_text() {
        let dir = std::env::temp_dir().join(format!("strata-stream-err-{}", std::process::id()));
        let script = "echo '{\"event\":\"error\",\"message\":\"no_space: 10 GB needed\"}'; exit 2";
        let mut stream = spawn_stream_inner(
            PathBuf::from("/bin/sh"),
            vec!["-c".to_string(), script.to_string()],
            dir,
            0,
            None,
        );
        let mut errors = Vec::new();
        while let Some(ev) = tokio::time::timeout(std::time::Duration::from_secs(5), stream.next())
            .await
            .expect("stream timed out")
        {
            if let Err(e) = ev {
                errors.push(e);
            }
        }
        assert!(
            errors.iter().any(|e| e.contains("no_space: 10 GB needed")),
            "{errors:?}"
        );
    }

    #[tokio::test]
    async fn cancel_terminates_blocked_child_and_closes_stream() {
        let dir = std::env::temp_dir().join(format!("strata-stream-cancel-{}", std::process::id()));
        let mut stream = spawn_stream_inner(PathBuf::from("/bin/cat"), Vec::new(), dir, 0, None);
        tokio::task::yield_now().await;
        stream.cancel();
        let next = tokio::time::timeout(std::time::Duration::from_secs(5), stream.next()).await;
        assert!(
            matches!(next, Ok(None)),
            "expected clean end after cancel: {next:?}"
        );
    }
}
