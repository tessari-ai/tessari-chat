//! HF transfer execution: strict Range status/size checks, atomic staging writes,
//! checked part stitching and cancellation that wakes stalled stream reads.

use std::path::{Path, PathBuf};
use std::time::Duration;

use super::{ensure_parent_dir, DownloadCancel, DownloadProgress, CANCELLED};

/// Minimum file size that gets the segmented path.
const SEGMENT_THRESHOLD: u64 = 64 * 1024 * 1024;
/// Segment count target for large files.
const SEGMENTS: u64 = 6;
/// Attempts per segment before the download fails (resume makes retries cheap).
const SEGMENT_ATTEMPTS: u32 = 8;
const CONNECT_TIMEOUT: Duration = Duration::from_secs(15);
const IDLE_CHUNK_TIMEOUT: Duration = Duration::from_secs(60);

struct ProbeResult {
    total: u64,
    ranges_supported: bool,
}

fn build_client() -> Result<reqwest::Client, String> {
    reqwest::Client::builder()
        .connect_timeout(CONNECT_TIMEOUT)
        .build()
        .map_err(|error| error.to_string())
}

pub(super) async fn run_download_transfer(
    url: &str,
    dest: &Path,
    sender: &futures::channel::mpsc::UnboundedSender<Result<DownloadProgress, String>>,
    cancel: &DownloadCancel,
) -> Result<(), String> {
    ensure_parent_dir(dest).await?;
    if cancel.cancelled() {
        return Err(CANCELLED.to_string());
    }
    let client = build_client()?;
    let probe = probe_total(&client, url).await?;
    let _ = sender.unbounded_send(Ok(DownloadProgress::Total(probe.total)));

    if probe.ranges_supported && probe.total >= SEGMENT_THRESHOLD {
        download_segmented(&client, url, dest, probe.total, sender, cancel).await?;
    } else {
        let received = download_full_staged(&client, url, dest, sender, cancel).await?;
        let _ = sender.unbounded_send(Ok(DownloadProgress::Bytes(received)));
    }
    if cancel.cancelled() {
        return Err(CANCELLED.to_string());
    }
    let _ = sender.unbounded_send(Ok(DownloadProgress::Finished(dest.to_path_buf())));
    Ok(())
}

/// Asks the server for the full size and Range support with a `bytes=0-0` probe.
async fn probe_total(client: &reqwest::Client, url: &str) -> Result<ProbeResult, String> {
    let response = client
        .get(url)
        .header("Range", "bytes=0-0")
        .send()
        .await
        .map_err(|error| error.to_string())?;
    if !response.status().is_success() {
        return Err(format!("probe HTTP {}", response.status()));
    }
    let status_partial = response.status() == reqwest::StatusCode::PARTIAL_CONTENT;
    let range_size = response
        .headers()
        .get("content-range")
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.rsplit('/').next())
        .and_then(|value| value.parse::<u64>().ok());
    if status_partial {
        if let Some(total) = range_size {
            return Ok(ProbeResult {
                total,
                ranges_supported: true,
            });
        }
    }
    Ok(ProbeResult {
        total: response.content_length().unwrap_or(0),
        ranges_supported: false,
    })
}

/// Non-segmented full download into a fresh `.downloading` staging file, verified
/// against Content-Length when known, then atomically renamed over `dest`.
async fn download_full_staged(
    client: &reqwest::Client,
    url: &str,
    dest: &Path,
    sender: &futures::channel::mpsc::UnboundedSender<Result<DownloadProgress, String>>,
    cancel: &DownloadCancel,
) -> Result<u64, String> {
    let staging = dest.with_extension("downloading");
    if std::fs::symlink_metadata(&staging).is_ok() {
        let _ = std::fs::remove_file(&staging);
    }
    let response = client
        .get(url)
        .send()
        .await
        .map_err(|error| error.to_string())?;
    if !response.status().is_success() {
        let _ = std::fs::remove_file(&staging);
        return Err(format!("download HTTP {}", response.status()));
    }
    let expected_len = response.content_length();
    let result = async {
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .open(&staging)
            .map_err(|error| format!("open staging {}: {error}", staging.display()))?;
        let mut received: u64 = 0;
        let mut last_progress_step: u64 = 0;
        use futures::StreamExt as _;
        use std::io::Write as _;
        let mut stream = response.bytes_stream();
        loop {
            if cancel.cancelled() {
                return Err(CANCELLED.to_string());
            }
            let next = tokio::select! {
                biased;
                _ = cancel.notified() => return Err(CANCELLED.to_string()),
                item = tokio::time::timeout(IDLE_CHUNK_TIMEOUT, stream.next()) => item,
            };
            let Some(item) =
                next.map_err(|_| format!("download stalled: idle timeout on {url}"))?
            else {
                break;
            };
            let chunk = item.map_err(|error| error.to_string())?;
            file.write_all(&chunk).map_err(|error| error.to_string())?;
            received = received
                .saturating_add(u64::try_from(chunk.len()).map_err(|error| error.to_string())?);
            // Non-segmented files also report live progress in 256 KiB steps.
            let step = received / (256 * 1024);
            if step != last_progress_step {
                last_progress_step = step;
                let _ = sender.unbounded_send(Ok(DownloadProgress::Bytes(received)));
            }
        }
        file.sync_data().map_err(|error| error.to_string())?;
        drop(file);
        if let Some(expected) = expected_len {
            if received != expected {
                return Err(format!(
                    "download size mismatch: expected {expected} bytes, got {received}"
                ));
            }
        }
        Ok(received)
    }
    .await;

    match result {
        Ok(received) => {
            if let Err(error) = tokio::fs::rename(&staging, dest).await {
                let _ = std::fs::remove_file(&staging);
                return Err(format!("publish {}: {error}", dest.display()));
            }
            Ok(received)
        }
        Err(error) => {
            let _ = std::fs::remove_file(&staging);
            Err(error)
        }
    }
}

/// Downloads one byte range `[start, end]` inclusive into `part_path` with strict
/// HTTP 206 and exact-length verification, resuming valid partial `.part` bytes.
pub(super) async fn download_segment(
    client: &reqwest::Client,
    url: &str,
    part_path: &Path,
    start: u64,
    end: u64,
    cancel: &DownloadCancel,
) -> Result<u64, String> {
    let expected_len = end.saturating_sub(start).saturating_add(1);
    let mut attempts = 0_u32;
    loop {
        if cancel.cancelled() {
            return Err(CANCELLED.to_string());
        }
        let existing = std::fs::metadata(part_path)
            .map(|meta| meta.len())
            .unwrap_or(0);
        if existing > expected_len {
            std::fs::remove_file(part_path).map_err(|error| {
                format!("remove oversized part {}: {error}", part_path.display())
            })?;
        } else if existing == expected_len {
            return Ok(existing);
        }

        let attempt_result =
            fetch_segment_attempt(client, url, part_path, start, end, cancel).await;
        match attempt_result {
            Ok(len) if len == expected_len => return Ok(len),
            Err(error) if error == CANCELLED => return Err(error),
            Ok(len) => {
                attempts = attempts.saturating_add(1);
                if attempts >= SEGMENT_ATTEMPTS {
                    return Err(format!(
                        "segment part {} incomplete after {attempts} attempts (expected {expected_len}, got {len})",
                        part_path.display()
                    ));
                }
            }
            Err(error) => {
                attempts = attempts.saturating_add(1);
                if attempts >= SEGMENT_ATTEMPTS {
                    return Err(error);
                }
            }
        }
    }
}

async fn fetch_segment_attempt(
    client: &reqwest::Client,
    url: &str,
    part_path: &Path,
    start: u64,
    end: u64,
    cancel: &DownloadCancel,
) -> Result<u64, String> {
    let resume_from = std::fs::metadata(part_path)
        .map(|meta| meta.len())
        .unwrap_or(0);
    let range_start = start.saturating_add(resume_from);
    let response = client
        .get(url)
        .header("Range", format!("bytes={range_start}-{end}"))
        .send()
        .await
        .map_err(|error| error.to_string())?;
    if response.status() != reqwest::StatusCode::PARTIAL_CONTENT {
        return Err(format!(
            "segment expected HTTP 206, got HTTP {}",
            response.status()
        ));
    }

    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(part_path)
        .map_err(|error| error.to_string())?;
    use futures::StreamExt as _;
    use std::io::Write as _;
    let mut stream = response.bytes_stream();
    loop {
        if cancel.cancelled() {
            return Err(CANCELLED.to_string());
        }
        let next = tokio::select! {
            biased;
            _ = cancel.notified() => return Err(CANCELLED.to_string()),
            item = tokio::time::timeout(IDLE_CHUNK_TIMEOUT, stream.next()) => item,
        };
        let Some(item) = next.map_err(|_| "segment stalled: idle timeout exceeded".to_string())?
        else {
            break;
        };
        let chunk = item.map_err(|error| error.to_string())?;
        file.write_all(&chunk).map_err(|error| error.to_string())?;
    }
    file.sync_data().map_err(|error| error.to_string())?;
    drop(file);
    std::fs::metadata(part_path)
        .map(|meta| meta.len())
        .map_err(|error| error.to_string())
}

/// Parallel segmented download with a progress ticker; stitches parts after checking size.
async fn download_segmented(
    client: &reqwest::Client,
    url: &str,
    dest: &Path,
    total: u64,
    sender: &futures::channel::mpsc::UnboundedSender<Result<DownloadProgress, String>>,
    cancel: &DownloadCancel,
) -> Result<(), String> {
    let segment_size = total.div_ceil(SEGMENTS).max(1);
    let mut set = tokio::task::JoinSet::new();
    let mut part_paths = Vec::new();
    for index in 0..SEGMENTS {
        let start = segment_size
            .saturating_mul(index)
            .min(total.saturating_sub(1));
        if start >= total {
            break;
        }
        let end = segment_size
            .saturating_mul(index.saturating_add(1))
            .saturating_sub(1)
            .min(total.saturating_sub(1));
        let part_path = dest.with_extension(format!("part{index}"));
        part_paths.push(part_path.clone());
        let client = client.clone();
        let url = url.to_string();
        let cancel = cancel.clone();
        set.spawn(
            async move { download_segment(&client, &url, &part_path, start, end, &cancel).await },
        );
    }

    let progress_paths = part_paths.clone();
    let progress_sender = sender.clone();
    let progress = tokio::spawn(async move {
        let mut ticker = tokio::time::interval(Duration::from_millis(500));
        loop {
            ticker.tick().await;
            let bytes = progress_paths
                .iter()
                .filter_map(|path| std::fs::metadata(path).ok())
                .map(|meta| meta.len())
                .sum::<u64>();
            if progress_sender
                .unbounded_send(Ok(DownloadProgress::Bytes(bytes)))
                .is_err()
            {
                break;
            }
        }
    });

    let mut outcome: Result<(), String> = Ok(());
    while let Some(joined) = set.join_next().await {
        match joined {
            Ok(Ok(_)) => {}
            Ok(Err(error)) => {
                outcome = Err(error);
                set.abort_all();
                break;
            }
            Err(error) => {
                outcome = Err(format!("segment task failed: {error}"));
                set.abort_all();
                break;
            }
        }
    }
    progress.abort();
    while let Some(joined) = set.join_next().await {
        if let Err(join_err) = joined {
            if !join_err.is_cancelled() && outcome.is_ok() {
                outcome = Err(format!("segment task failed: {join_err}"));
            }
        }
    }
    outcome?;

    if cancel.cancelled() {
        // Parts stay on disk: the next attempt resumes from them.
        return Err(CANCELLED.to_string());
    }

    stitch_parts_checked(&part_paths, dest, total)?;
    let _ = sender.unbounded_send(Ok(DownloadProgress::Bytes(total)));
    Ok(())
}

/// Stitches `part_paths` into a temporary `.assembling` file, verifying the exact
/// byte total before atomically renaming over `dest` and deleting `.part` files.
/// On mismatch or error, `dest` and the `.part` files are left untouched.
fn assemble_to_tmp(part_paths: &[PathBuf], tmp: &Path) -> Result<u64, String> {
    use std::io::Write as _;
    let mut out = std::fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .open(tmp)
        .map_err(|error| format!("create assembling file {}: {error}", tmp.display()))?;
    let mut written: u64 = 0;
    for part_path in part_paths {
        let mut part = std::fs::File::open(part_path)
            .map_err(|error| format!("open part {}: {error}", part_path.display()))?;
        written = written
            .saturating_add(std::io::copy(&mut part, &mut out).map_err(|error| error.to_string())?);
    }
    out.flush().map_err(|error| error.to_string())?;
    out.sync_data().map_err(|error| error.to_string())?;
    drop(out);
    Ok(written)
}

pub(super) fn stitch_parts_checked(
    part_paths: &[PathBuf],
    dest: &Path,
    expected_total: u64,
) -> Result<u64, String> {
    let tmp = dest.with_extension("assembling");
    if std::fs::symlink_metadata(&tmp).is_ok() {
        let _ = std::fs::remove_file(&tmp);
    }
    let result = assemble_to_tmp(part_paths, &tmp).and_then(|written| {
        if written != expected_total {
            Err(format!(
                "stitched size mismatch: expected {expected_total} bytes, got {written}"
            ))
        } else {
            Ok(written)
        }
    });

    match result {
        Ok(written) => {
            std::fs::rename(&tmp, dest)
                .map_err(|error| format!("publish assembled {}: {error}", dest.display()))?;
            for part_path in part_paths {
                let _ = std::fs::remove_file(part_path);
            }
            Ok(written)
        }
        Err(error) => {
            let _ = std::fs::remove_file(&tmp);
            Err(error)
        }
    }
}
