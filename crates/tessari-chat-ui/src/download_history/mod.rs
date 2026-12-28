//! Durable download history records, pure update helpers and UTC display formatting.

use serde::{Deserialize, Serialize};

/// SettingsService key (app database) for persisted download history.
pub const DOWNLOAD_HISTORY_SETTING_KEY: &str = "downloads.history.v1";
/// Schema version of `DownloadHistoryRecord`.
pub const DOWNLOAD_HISTORY_SCHEMA_VERSION: u32 = 1;
/// Maximum retained history records (newest kept, oldest beyond cap dropped).
pub const MAX_DOWNLOAD_HISTORY_ENTRIES: usize = 200;

/// Terminal outcome recorded for a download in the history.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DownloadHistoryStatus {
    Completed,
    Cancelled,
    Failed,
}

impl DownloadHistoryStatus {
    pub fn label(self) -> &'static str {
        match self {
            Self::Completed => "Completed",
            Self::Cancelled => "Cancelled",
            Self::Failed => "Failed",
        }
    }
}

/// One completed/cancelled/failed download entry in the user-visible history.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DownloadHistoryEntry {
    pub id: String,
    pub key: String,
    pub title: String,
    pub engine: String,
    pub source: String,
    pub dest_path: String,
    pub status: DownloadHistoryStatus,
    pub downloaded_bytes: u64,
    pub total_bytes: u64,
    pub started_at_ms: i64,
    pub finished_at_ms: i64,
}

/// Versioned JSON payload stored in `SettingsService` (`downloads.history.v1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DownloadHistoryRecord {
    pub version: u32,
    pub revision: u64,
    pub entries: Vec<DownloadHistoryEntry>,
}

/// Prepends a new entry (newest first), dedups by `id`, caps to newest `MAX_DOWNLOAD_HISTORY_ENTRIES`.
pub fn prepend_history_entry(
    existing: &[DownloadHistoryEntry],
    entry: DownloadHistoryEntry,
) -> Vec<DownloadHistoryEntry> {
    let mut out: Vec<DownloadHistoryEntry> = Vec::new();
    out.push(entry);
    for item in existing {
        if out.len() >= MAX_DOWNLOAD_HISTORY_ENTRIES {
            break;
        }
        if !out.iter().any(|kept| kept.id == item.id) {
            out.push(item.clone());
        }
    }
    out
}

/// Removes only entries matching `id`, keeping relative order of all others.
pub fn remove_history_entry(
    existing: &[DownloadHistoryEntry],
    id: &str,
) -> Vec<DownloadHistoryEntry> {
    existing.iter().filter(|e| e.id != id).cloned().collect()
}

/// `(year, month, day)` UTC from Unix epoch days (Howard Hinnant civil_from_days).
fn civil_from_days(days: i64) -> (i64, u64, u64) {
    let z = days.saturating_add(719_468);
    let era = if z >= 0 { z } else { z.saturating_sub(146_096) } / 146_097;
    let era_mul = era.saturating_mul(146_097);
    let doe = u64::try_from(z.saturating_sub(era_mul).max(0)).unwrap_or(0);
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = i64::try_from(yoe)
        .unwrap_or(0)
        .saturating_add(era.saturating_mul(400));
    let doy = doe.saturating_sub(365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy.saturating_sub((153 * mp + 2) / 5).saturating_add(1);
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y.saturating_add(1) } else { y };
    (year, m, d)
}

/// Deterministic UTC label `YYYY-MM-DD HH:MM:SS UTC` from epoch milliseconds (no new crates).
pub fn format_history_time_utc(ms: i64) -> String {
    let non_negative = ms.max(0);
    let total_secs = non_negative / 1000;
    let days = total_secs / 86_400;
    let secs_of_day = total_secs % 86_400;
    let (year, month, day) = civil_from_days(days);
    let hour = secs_of_day / 3600;
    let minute = (secs_of_day % 3600) / 60;
    let second = secs_of_day % 60;
    format!("{year:04}-{month:02}-{day:02} {hour:02}:{minute:02}:{second:02} UTC")
}

/// `(title, detail)` for the shared confirmation modal on a history record delete.
pub fn history_delete_copy(title: &str) -> (String, String) {
    (
        format!("Delete download history entry for {title}?"),
        "Only this download history record will be removed from the database. Downloaded files on disk are not deleted."
            .to_string(),
    )
}

#[cfg(test)]
mod tests;
