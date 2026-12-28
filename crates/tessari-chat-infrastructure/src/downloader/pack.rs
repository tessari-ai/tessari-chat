//! Pack download orchestration over any `DownloadBackend`.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use futures::StreamExt;

use crate::hf::{
    error_download_stream, safe_relative_target, DownloadCancel, DownloadProgress, DownloadStream,
    CANCELLED,
};

use super::{DownloadBackend, DownloadItem};

type ProgressSender = futures::channel::mpsc::UnboundedSender<Result<DownloadProgress, String>>;

/// True only for a non-symlink regular file at `path` whose byte length equals
/// `expected_bytes` (and `expected_bytes > 0`). Partial `.partN` files never count.
pub fn is_complete_regular_file(path: &Path, expected_bytes: u64) -> bool {
    if expected_bytes == 0 {
        return false;
    }
    match std::fs::symlink_metadata(path) {
        Ok(meta) => {
            meta.is_file() && !meta.file_type().is_symlink() && meta.len() == expected_bytes
        }
        Err(_) => false,
    }
}

async fn run_pack_loop(
    backend: Arc<dyn DownloadBackend>,
    targets: Vec<(DownloadItem, PathBuf)>,
    finish_root: PathBuf,
    sender: ProgressSender,
    cancel: DownloadCancel,
) -> Result<(), String> {
    let mut completed: u64 = 0;
    for (item, dest) in targets {
        if cancel.cancelled() {
            return Err(CANCELLED.to_string());
        }
        if is_complete_regular_file(&dest, item.size_bytes) {
            completed = completed.saturating_add(item.size_bytes);
            let _ = sender.unbounded_send(Ok(DownloadProgress::Bytes(completed)));
            continue;
        }

        let mut inner = backend.open(&item.source, dest.clone());
        let mut inner_expected: u64 = item.size_bytes;
        let mut last_bytes: u64 = 0;
        let mut finished = false;
        loop {
            tokio::select! {
                biased;
                _ = cancel.notified() => {
                    drop(inner);
                    return Err(CANCELLED.to_string());
                }
                ev = inner.next() => match ev {
                    Some(Ok(DownloadProgress::Total(t))) => {
                        if inner_expected == 0 {
                            inner_expected = t;
                        }
                    }
                    Some(Ok(DownloadProgress::Bytes(b))) => {
                        last_bytes = if inner_expected > 0 { b.min(inner_expected) } else { b };
                        let _ = sender.unbounded_send(Ok(DownloadProgress::Bytes(
                            completed.saturating_add(last_bytes),
                        )));
                    }
                    Some(Ok(DownloadProgress::Finished(_))) => {
                        finished = true;
                        break;
                    }
                    Some(Err(e)) => {
                        drop(inner);
                        return Err(e);
                    }
                    None => break,
                }
            }
        }
        drop(inner);
        if cancel.cancelled() {
            return Err(CANCELLED.to_string());
        }
        if !finished {
            return Err(format!("pack stream ended early on {}", item.relative_path));
        }
        let advance = if inner_expected > 0 {
            inner_expected
        } else {
            last_bytes
        };
        completed = completed.saturating_add(advance);
        let _ = sender.unbounded_send(Ok(DownloadProgress::Bytes(completed)));
    }

    if cancel.cancelled() {
        return Err(CANCELLED.to_string());
    }
    let _ = sender.unbounded_send(Ok(DownloadProgress::Finished(finish_root)));
    Ok(())
}

pub(crate) fn download_pack_with(
    backend: Arc<dyn DownloadBackend>,
    items: Vec<DownloadItem>,
    dest_dir: PathBuf,
) -> DownloadStream {
    // Validate the whole pack plan before any network request or file write.
    let mut targets = Vec::with_capacity(items.len());
    for item in items {
        match safe_relative_target(&dest_dir, &item.relative_path) {
            Ok(dest) => targets.push((item, dest)),
            Err(e) => return error_download_stream(e),
        }
    }
    let total_bytes = targets
        .iter()
        .fold(0_u64, |acc, (i, _)| acc.saturating_add(i.size_bytes));
    let (sender, receiver) = futures::channel::mpsc::unbounded();
    let cancel = DownloadCancel::default();
    let task_cancel = cancel.clone();
    let _ = sender.unbounded_send(Ok(DownloadProgress::Total(total_bytes)));
    tokio::spawn(async move {
        match run_pack_loop(backend, targets, dest_dir, sender.clone(), task_cancel).await {
            Ok(()) => {}
            Err(e) if e == CANCELLED => {}
            Err(e) => {
                let _ = sender.unbounded_send(Err(e));
            }
        }
    });
    DownloadStream::from_parts(receiver, cancel)
}
