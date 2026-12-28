use super::*;

fn entry(id: &str, title: &str, status: DownloadHistoryStatus) -> DownloadHistoryEntry {
    DownloadHistoryEntry {
        id: id.to_string(),
        key: format!("key-{id}"),
        title: title.to_string(),
        engine: "qwen4_fast".to_string(),
        source: "org/repo".to_string(),
        dest_path: "/models/dest".to_string(),
        status,
        downloaded_bytes: 100,
        total_bytes: 200,
        started_at_ms: 1735689600000,
        finished_at_ms: 1735689605000,
    }
}

#[test]
fn test_prepend_history_newest_first_dedups_and_caps_with_exact_loss_accounting() {
    let e1 = entry("a", "first", DownloadHistoryStatus::Completed);
    let e2 = entry("b", "second", DownloadHistoryStatus::Cancelled);
    let after1 = prepend_history_entry(&[], e1.clone());
    let after2 = prepend_history_entry(&after1, e2.clone());
    assert_eq!(
        after2.iter().map(|e| e.id.as_str()).collect::<Vec<_>>(),
        vec!["b", "a"]
    );

    // Re-inserting id "a" replaces prior copy instead of duplicating.
    let a_new = entry("a", "first-updated", DownloadHistoryStatus::Failed);
    let after3 = prepend_history_entry(&after2, a_new);
    assert_eq!(after3.len(), 2);
    assert_eq!(after3[0].title, "first-updated");
    assert_eq!(after3[0].status, DownloadHistoryStatus::Failed);
    assert_eq!(after3.iter().filter(|e| e.id == "a").count(), 1);

    // Cap: pushing MAX + 7 entries keeps newest MAX and drops exactly the 7 oldest.
    let mut acc: Vec<DownloadHistoryEntry> = Vec::new();
    let extra = 7usize;
    for i in 0..(MAX_DOWNLOAD_HISTORY_ENTRIES + extra) {
        acc = prepend_history_entry(
            &acc,
            entry(&format!("id-{i}"), "x", DownloadHistoryStatus::Completed),
        );
    }
    assert_eq!(
        acc.len(),
        MAX_DOWNLOAD_HISTORY_ENTRIES,
        "history capped at MAX_DOWNLOAD_HISTORY_ENTRIES"
    );
    assert_eq!(
        acc[0].id,
        format!("id-{}", MAX_DOWNLOAD_HISTORY_ENTRIES + extra - 1),
        "newest entry first"
    );
    let oldest_kept = MAX_DOWNLOAD_HISTORY_ENTRIES + extra - MAX_DOWNLOAD_HISTORY_ENTRIES;
    assert_eq!(
        acc.last().map(|e| e.id.clone()),
        Some(format!("id-{oldest_kept}")),
        "oldest kept is exact boundary after dropping {extra} oldest"
    );
}

#[test]
fn test_remove_history_entry_removes_only_target_and_is_idempotent_for_unknown() {
    let list = vec![
        entry("1", "one", DownloadHistoryStatus::Completed),
        entry("2", "two", DownloadHistoryStatus::Failed),
        entry("3", "three", DownloadHistoryStatus::Cancelled),
    ];
    let out = remove_history_entry(&list, "2");
    assert_eq!(
        out.iter().map(|e| e.id.as_str()).collect::<Vec<_>>(),
        vec!["1", "3"]
    );
    let noop = remove_history_entry(&list, "does-not-exist");
    assert_eq!(noop, list, "removing unknown id changes nothing");
}

#[test]
fn test_format_history_time_utc_known_epoch_vectors() {
    assert_eq!(format_history_time_utc(0), "1970-01-01 00:00:00 UTC");
    assert_eq!(
        format_history_time_utc(1_735_689_600_000),
        "2025-01-01 00:00:00 UTC"
    );
    assert_eq!(
        format_history_time_utc(1_798_488_930_000),
        "2026-12-28 20:15:30 UTC"
    );
}

#[test]
fn test_history_delete_copy_warns_record_only_and_files_kept() {
    let (title, detail) = history_delete_copy("Qwen4 Pack");
    assert!(
        title.contains("Qwen4 Pack"),
        "modal title names entry: {title}"
    );
    assert!(
        detail.contains("history"),
        "detail states history record removal: {detail}"
    );
    let low = detail.to_ascii_lowercase();
    assert!(
        low.contains("not") && low.contains("disk")
            || low.contains("not deleted")
            || low.contains("files on disk are not"),
        "detail explicitly preserves downloaded files: {detail}"
    );
    assert_eq!(DownloadHistoryStatus::Completed.label(), "Completed");
    assert_eq!(DownloadHistoryStatus::Cancelled.label(), "Cancelled");
    assert_eq!(DownloadHistoryStatus::Failed.label(), "Failed");
}
