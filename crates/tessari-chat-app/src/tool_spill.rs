//! Tool output projection with full-text spill files so omitted middles stay recoverable.

use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Once;
use std::time::{Duration, SystemTime};

static SPILL_SEQ: AtomicU64 = AtomicU64::new(1);
static SPILL_CLEANUP: Once = Once::new();

/// Projects oversized tool output (MCP included) to bounded head+tail with a spill
/// file holding the exact full text; skill results keep their 96k ceiling.
pub(crate) fn project_tool_output(name: &str, output: &str, spill_dir: &Path) -> String {
    let (threshold, head, tail): (usize, usize, usize) =
        if tessari_chat_infrastructure::tools::is_skill_tool(name) {
            (96_000, 64_000, 24_000)
        } else {
            (8_192, 4_096, 1_024)
        };
    let total_chars = output.chars().count();
    if total_chars <= threshold {
        return output.to_string();
    }
    SPILL_CLEANUP.call_once(|| {
        let now = SystemTime::now();
        if let Some(cutoff) = now.checked_sub(Duration::from_secs(604_800)) {
            cleanup_spills_before(spill_dir, cutoff);
        }
    });
    let omitted = total_chars.saturating_sub(head.saturating_add(tail));
    let head_end = output
        .char_indices()
        .nth(head)
        .map(|(idx, _)| idx)
        .unwrap_or(output.len());
    let tail_start = output
        .char_indices()
        .nth(head.saturating_add(omitted))
        .map(|(idx, _)| idx)
        .unwrap_or(output.len());
    let head_str = &output[..head_end];
    let tail_str = &output[tail_start..];
    let file_name = format!(
        "tool_{:x}_{:x}.txt",
        std::process::id(),
        SPILL_SEQ.fetch_add(1, Ordering::Relaxed)
    );
    let path = spill_dir.join(file_name);
    let write_result =
        std::fs::create_dir_all(spill_dir).and_then(|()| std::fs::write(&path, output));
    match write_result {
        Ok(()) => format!(
            "{head_str}\n\n[... {omitted} chars omitted from middle; full output saved to {} (use read with offset/limit on that file to read omitted lines)]\n\n{tail_str}",
            path.display()
        ),
        Err(err) => format!(
            "{head_str}\n\n[... {omitted} chars omitted from middle; spill file write failed ({err})]\n\n{tail_str}"
        ),
    }
}

fn is_spill_name(name: &str) -> bool {
    name.strip_prefix("tool_")
        .and_then(|rest| rest.strip_suffix(".txt"))
        .is_some_and(|middle| {
            !middle.is_empty() && middle.chars().all(|c| c.is_ascii_hexdigit() || c == '_')
        })
}

fn cleanup_spills_before(dir: &Path, cutoff: SystemTime) {
    if let Ok(entries) = std::fs::read_dir(dir) {
        for entry in entries.flatten() {
            let name = entry.file_name();
            let Some(name_str) = name.to_str() else {
                continue;
            };
            if !is_spill_name(name_str) {
                continue;
            }
            let old_enough = entry
                .metadata()
                .and_then(|m| m.modified())
                .map(|t| t < cutoff)
                .unwrap_or(false);
            if old_enough {
                let _ = std::fs::remove_file(entry.path());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static SEQ: AtomicU64 = AtomicU64::new(1);

    struct SpillDir(PathBuf);
    impl SpillDir {
        fn new(tag: &str) -> Self {
            let n = SEQ.fetch_add(1, Ordering::Relaxed);
            let d = std::env::temp_dir()
                .join(format!("tessari-spill-{tag}-{}-{n}", std::process::id()));
            let _ = std::fs::create_dir_all(&d);
            Self(d)
        }
    }
    impl Drop for SpillDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn test_small_output_creates_no_spill_and_oversized_spills_full_text_with_path() {
        let dir = SpillDir::new("basic");
        let small = "small tool output".to_string();
        assert_eq!(project_tool_output("bash", &small, &dir.0), small);
        assert_eq!(
            std::fs::read_dir(&dir.0).map(|r| r.count()).unwrap_or(99),
            0,
            "small output must not write spill files"
        );

        let mut big = String::new();
        for i in 0..1500 {
            big.push_str(&format!("line_{i:04}_abcdefghijklmno\n"));
        }
        assert!(big.chars().count() > 8_192);
        let out = project_tool_output("mcp__demo__big", &big, &dir.0);
        assert!(
            out.len() < big.len() && out.contains("omitted"),
            "MCP output must also be bounded with omission marker: len {}",
            out.len()
        );
        assert!(
            out.contains("full output saved to "),
            "marker must carry spill file path: {out}"
        );
        assert!(
            !out.contains("line_0750_"),
            "middle line must be omitted from inline bounded text"
        );

        let path_str = out
            .split("full output saved to ")
            .nth(1)
            .and_then(|s| s.split(" (").next())
            .expect("extract spill path");
        let spilled = std::fs::read_to_string(path_str).expect("read spill file");
        assert_eq!(
            spilled, big,
            "spill file must preserve exact original tool output bytes"
        );
        assert!(
            spilled.contains("line_0750_"),
            "omitted middle line must be recoverable from spill file"
        );
    }

    #[test]
    fn test_skill_tool_keeps_larger_limit() {
        let dir = SpillDir::new("skill");
        let mid_size = "s".repeat(12_000);
        assert_eq!(
            project_tool_output("skill", &mid_size, &dir.0),
            mid_size,
            "12k skill result must stay whole (skill limit 96k)"
        );
        let exact_limit = "s".repeat(96_000);
        assert_eq!(
            project_tool_output("skill", &exact_limit, &dir.0),
            exact_limit
        );
        assert_eq!(
            std::fs::read_dir(&dir.0).map(|r| r.count()).unwrap_or(99),
            0,
            "skill output at or under 96k creates no spill files"
        );
        let over_limit = "s".repeat(100_000);
        let projected = project_tool_output("skill", &over_limit, &dir.0);
        assert!(projected.len() < over_limit.len() && projected.contains("full output saved to "));
        let path = projected
            .split("full output saved to ")
            .nth(1)
            .and_then(|s| s.split(" (").next())
            .expect("skill spill path");
        assert_eq!(
            std::fs::read_to_string(path).expect("read skill spill"),
            over_limit,
            "oversized skill spill preserves exact full text"
        );
    }

    #[test]
    fn test_cleanup_deletes_only_matching_spill_files() {
        let dir = SpillDir::new("cleanup");
        std::fs::write(dir.0.join("tool_ab12.txt"), "spill").expect("write spill");
        std::fs::write(dir.0.join("notes.txt"), "keep").expect("write notes");
        std::fs::write(dir.0.join("tool_zz.txt"), "not hex").expect("write nonhex");
        cleanup_spills_before(&dir.0, SystemTime::now() + Duration::from_secs(3600));
        assert!(
            !dir.0.join("tool_ab12.txt").exists(),
            "old matching spill file must be removed before cutoff"
        );
        assert!(
            dir.0.join("notes.txt").exists(),
            "unrelated file must never be removed"
        );
        assert!(
            dir.0.join("tool_zz.txt").exists(),
            "non-hex spill-like file must not be removed"
        );
    }
}
