//! Unit tests for the per-turn attachment loader.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use super::loader::{prepare_attachments_blocking, MAX_TEXT_FILE_BYTES};

fn temp_dir(tag: &str) -> PathBuf {
    static SEQ: AtomicU64 = AtomicU64::new(1);
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "tessari-att-loader-{tag}-{}-{seq}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap_or_else(|e| panic!("mkdir {dir:?}: {e}"));
    dir
}

fn png_bytes() -> Vec<u8> {
    let mut png = vec![137u8, 80, 78, 71, 13, 10, 26, 10];
    png.extend_from_slice(&[0, 0, 0, 13]);
    png.extend_from_slice(b"IHDR");
    png.extend_from_slice(&32u32.to_be_bytes());
    png.extend_from_slice(&16u32.to_be_bytes());
    png.extend_from_slice(&[0, 0, 0, 0]);
    png
}

fn path_str(p: &Path) -> String {
    p.to_string_lossy().into_owned()
}

#[test]
fn test_prepare_png_image_produces_base64_data_url_and_dimensions() {
    let dir = temp_dir("png");
    let file = dir.join("shot.png");
    std::fs::write(&file, png_bytes()).unwrap_or_else(|e| panic!("write png: {e}"));

    let out = prepare_attachments_blocking(&[path_str(&file)]);

    let entry = out
        .get(&path_str(&file))
        .unwrap_or_else(|| panic!("entry missing: {out:?}"));
    assert!(
        entry
            .image_data_url
            .as_deref()
            .unwrap_or("")
            .starts_with("data:image/png;base64,"),
        "expected PNG data URL, got {:?}",
        entry.image_data_url
    );
    assert_eq!(entry.mime_type.as_deref(), Some("image/png"));
    assert!(
        entry.text_content.is_none(),
        "image must not inline raw bytes as text"
    );
    assert!(
        entry.detail.contains("32") && entry.detail.contains("16"),
        "detail has dims: {}",
        entry.detail
    );
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn test_prepare_utf8_text_file_inlines_content() {
    let dir = temp_dir("text");
    let file = dir.join("notes.txt");
    std::fs::write(&file, "UNIQUE_NOTES_MARKER_77\nsecond line")
        .unwrap_or_else(|e| panic!("write: {e}"));

    let out = prepare_attachments_blocking(&[path_str(&file)]);

    let entry = out
        .get(&path_str(&file))
        .unwrap_or_else(|| panic!("entry missing: {out:?}"));
    assert_eq!(
        entry.text_content.as_deref(),
        Some("UNIQUE_NOTES_MARKER_77\nsecond line")
    );
    assert!(entry.image_data_url.is_none());
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn test_prepare_secret_like_files_never_inline_contents() {
    let dir = temp_dir("secret");
    let env_file = dir.join(".env");
    std::fs::write(&env_file, "API_KEY=super-secret-value-999")
        .unwrap_or_else(|e| panic!("write: {e}"));
    let pem_file = dir.join("cert.pem");
    std::fs::write(&pem_file, "-----BEGIN PRIVATE KEY-----SECRET")
        .unwrap_or_else(|e| panic!("write: {e}"));
    let ssh_dir = dir.join(".ssh");
    std::fs::create_dir_all(&ssh_dir).unwrap_or_else(|e| panic!("mkdir ssh: {e}"));
    let key_file = ssh_dir.join("id_rsa");
    std::fs::write(&key_file, "PRIVATE-SSH-KEY-BYTES").unwrap_or_else(|e| panic!("write: {e}"));

    let paths = vec![
        path_str(&env_file),
        path_str(&pem_file),
        path_str(&key_file),
    ];
    let out = prepare_attachments_blocking(&paths);

    for p in &paths {
        let entry = out
            .get(p)
            .unwrap_or_else(|| panic!("entry missing for {p}: {out:?}"));
        assert!(
            entry.text_content.is_none(),
            "secret-like file inlined: {p}"
        );
        assert!(
            entry.image_data_url.is_none(),
            "secret-like file inlined as image: {p}"
        );
        assert!(!entry.detail.is_empty(), "skip reason recorded in detail");
        assert!(
            !entry.detail.contains("super-secret-value-999"),
            "secret leaked in detail"
        );
        assert!(
            !entry.detail.contains("PRIVATE-SSH-KEY"),
            "secret leaked in detail"
        );
    }
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn test_prepare_large_text_truncated_and_total_budget_enforced() {
    let dir = temp_dir("caps");
    let per_file = MAX_TEXT_FILE_BYTES.saturating_add(4096);
    let chunk = "x".repeat(per_file);
    let mut paths = Vec::new();
    for i in 0..4 {
        let p = dir.join(format!("big-{i}.txt"));
        std::fs::write(&p, &chunk).unwrap_or_else(|e| panic!("write big: {e}"));
        paths.push(path_str(&p));
    }

    let out = prepare_attachments_blocking(&paths);

    let total_inlined: usize = out
        .values()
        .map(|e| e.text_content.as_ref().map(|s| s.len()).unwrap_or(0))
        .sum();
    assert!(
        total_inlined <= super::loader::MAX_TOTAL_INLINE_TEXT_BYTES.saturating_add(1024),
        "total inline text exceeded cap: {total_inlined}"
    );
    assert!(
        out.values().any(|e| e.text_content.is_some()),
        "at least one text file inlined"
    );
    assert!(
        out.values()
            .any(|e| e.detail.contains("truncat") || e.detail.contains("budget")),
        "truncation or budget cap explicitly marked: {out:?}"
    );
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn test_prepare_binary_missing_and_directory_paths_report_honest_detail() {
    let dir = temp_dir("misc");
    let bin = dir.join("blob.bin");
    std::fs::write(&bin, [0xffu8, 0xfe, 0x00, 0x01, 0x80])
        .unwrap_or_else(|e| panic!("write bin: {e}"));
    let missing = dir.join("gone.png");
    let subdir = dir.join("folder");
    std::fs::create_dir_all(&subdir).unwrap_or_else(|e| panic!("mkdir sub: {e}"));

    let paths = vec![path_str(&bin), path_str(&missing), path_str(&subdir)];
    let out = prepare_attachments_blocking(&paths);

    for p in &paths {
        let entry = out
            .get(p)
            .unwrap_or_else(|| panic!("entry missing for {p}: {out:?}"));
        assert!(
            entry.image_data_url.is_none(),
            "non-image produced image data url"
        );
        assert!(
            entry.text_content.is_none(),
            "binary/missing/dir inlined as text"
        );
        assert!(entry.detail.len() > 3, "honest detail required for {p}");
    }
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn prepare_attachments_cache_serves_second_turn_without_disk_touch() {
    let dir = temp_dir("session-cache");
    let file = dir.join("cached-note.txt");
    std::fs::write(&file, b"FIRST-TURN-ATTACHMENT-BODY").unwrap_or_else(|e| panic!("write: {e}"));
    let p = path_str(&file);

    let first = prepare_attachments_blocking(std::slice::from_ref(&p));
    let e1 = first.get(&p).expect("first entry");
    assert_eq!(
        e1.text_content.as_deref(),
        Some("FIRST-TURN-ATTACHMENT-BODY")
    );

    // Remove the file from disk entirely: a session cache hit must NOT touch the path on disk.
    std::fs::remove_file(&file).unwrap_or_else(|e| panic!("remove: {e}"));
    let second = prepare_attachments_blocking(std::slice::from_ref(&p));
    let e2 = second.get(&p).expect("cached second entry");
    assert_eq!(
        e2.text_content.as_deref(),
        Some("FIRST-TURN-ATTACHMENT-BODY"),
        "second turn must reuse session-cached attachment without re-opening disk path"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn prepare_attachments_unreadable_miss_is_not_cached() {
    let dir = temp_dir("no-negative-cache");
    let file = dir.join("granted-later.txt");
    let p = path_str(&file);

    let missing = prepare_attachments_blocking(std::slice::from_ref(&p));
    assert!(
        missing
            .get(&p)
            .expect("missing entry")
            .text_content
            .is_none(),
        "missing file has no inline content"
    );

    // User grants access / file appears: must be readable on next turn (no negative caching).
    std::fs::write(&file, b"NOW-ACCESSIBLE").unwrap_or_else(|e| panic!("write later: {e}"));
    let later = prepare_attachments_blocking(std::slice::from_ref(&p));
    assert_eq!(
        later.get(&p).expect("later entry").text_content.as_deref(),
        Some("NOW-ACCESSIBLE"),
        "previously unreadable file must be re-checked on later turns"
    );
    let _ = std::fs::remove_dir_all(&dir);
}
