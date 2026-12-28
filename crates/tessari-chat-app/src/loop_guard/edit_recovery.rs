//! Edit-failure recovery guard: append read-first guidance on `old_string` miss and
//! refuse further blind `edit`/`write` on the same resolved file until `read` succeeds.

use std::collections::BTreeMap;
use std::path::{Component, Path, PathBuf};

/// Guidance appended to a failed `edit` result whose literal text did not match.
pub(crate) const EDIT_RECOVERY_GUIDANCE: &str = "Use read on this file now to inspect its current contents. If the intended change is already present, verify it; otherwise rebuild the edit from the current text and preserve other changes.";

/// Returns recovery guidance when a failed `edit` output reports `old_string` not found.
pub(crate) fn recovery_hint_for_miss(output: &str) -> Option<&'static str> {
    if output.contains("old_string was not found") {
        Some(EDIT_RECOVERY_GUIDANCE)
    } else {
        None
    }
}

/// Tracks files whose last `edit` failed on `old_string` until `read` refreshes them.
#[derive(Default)]
pub(crate) struct EditRecoveryGuard {
    blocked: BTreeMap<PathBuf, ()>,
}

impl EditRecoveryGuard {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn pre_block(
        &self,
        name: &str,
        arguments: &str,
        working_dir: Option<&str>,
    ) -> Option<String> {
        if !matches!(name, "edit" | "write") {
            return None;
        }
        let key = resolve_file_key(arguments, working_dir)?;
        if self.blocked.contains_key(&key) {
            return Some(format!(
                "error: previous edit on this file failed to match its text; nothing was written. {EDIT_RECOVERY_GUIDANCE}"
            ));
        }
        None
    }

    pub(crate) fn observe_result(
        &mut self,
        name: &str,
        arguments: &str,
        output: &str,
        failed: bool,
        working_dir: Option<&str>,
    ) {
        let Some(key) = resolve_file_key(arguments, working_dir) else {
            return;
        };
        if name == "read" && !failed {
            self.blocked.remove(&key);
        } else if name == "edit" && failed && recovery_hint_for_miss(output).is_some() {
            self.blocked.insert(key, ());
        }
    }
}

fn resolve_file_key(arguments: &str, working_dir: Option<&str>) -> Option<PathBuf> {
    let value: serde_json::Value = serde_json::from_str(arguments).ok()?;
    let raw = value.get("file_path")?.as_str()?.trim();
    if raw.is_empty() {
        return None;
    }
    let p = Path::new(raw);
    let joined = if p.is_absolute() {
        p.to_path_buf()
    } else if let Some(wd) = working_dir.filter(|d| !d.trim().is_empty()) {
        Path::new(wd).join(p)
    } else {
        p.to_path_buf()
    };
    Some(normalize_path(&joined))
}

fn normalize_path(path: &Path) -> PathBuf {
    if let Ok(canon) = std::fs::canonicalize(path) {
        return canon;
    }
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::ParentDir => {
                out.pop();
            }
            Component::CurDir => {}
            other => out.push(other.as_os_str()),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    struct GuardDir(PathBuf);
    impl GuardDir {
        fn new(tag: &str) -> Self {
            let d = std::env::temp_dir().join(format!(
                "tessari-guard-{tag}-{}-{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_nanos())
                    .unwrap_or(0)
            ));
            std::fs::create_dir_all(&d).expect("create temp guard dir");
            Self(d)
        }
    }
    impl Drop for GuardDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn edit_args(file: &str, old: &str, new: &str) -> String {
        serde_json::json!({"file_path": file, "old_string": old, "new_string": new}).to_string()
    }

    fn write_args(file: &str, content: &str) -> String {
        serde_json::json!({"file_path": file, "content": content}).to_string()
    }

    fn read_args(file: &str) -> String {
        serde_json::json!({"file_path": file}).to_string()
    }

    #[test]
    fn test_old_string_miss_hint_only_for_miss() {
        let hint = recovery_hint_for_miss("error: old_string was not found in \"a.txt\"");
        assert!(hint.is_some(), "miss output must carry recovery hint");
        assert!(hint.unwrap_or_default().contains("read"));
        assert!(recovery_hint_for_miss("error: permission denied").is_none());
    }

    #[test]
    fn test_blind_edit_and_write_blocked_until_successful_read() {
        let dir = GuardDir::new("edit-recovery");
        let a = dir.0.join("a.txt");
        let b = dir.0.join("b.txt");
        std::fs::write(&a, "ORIGINAL_TEXT keep\n").expect("write a");
        std::fs::write(&b, "OTHER keep\n").expect("write b");
        let wd = Some(dir.0.to_string_lossy().into_owned());
        let mut guard = EditRecoveryGuard::new();

        let bad_args = edit_args("a.txt", "NO_SUCH_LITERAL", "REPLACED");
        let real_err =
            tessari_chat_infrastructure::tools::execute_tool("edit", &bad_args, wd.as_deref())
                .expect_err("bad old_string must fail");
        let err_text = format!("error: {real_err}");
        guard.observe_result("edit", &bad_args, &err_text, true, wd.as_deref());

        assert!(
            guard
                .pre_block(
                    "edit",
                    &edit_args("a.txt", "ORIGINAL_TEXT", "x"),
                    wd.as_deref()
                )
                .is_some(),
            "blind edit on same file must be refused before dispatch"
        );
        assert!(
            guard
                .pre_block("write", &write_args("a.txt", "overwrite"), wd.as_deref())
                .is_some(),
            "blind write on same file must be refused before dispatch"
        );
        assert!(
            guard
                .pre_block("edit", &edit_args("b.txt", "OTHER", "y"), wd.as_deref())
                .is_none(),
            "other file must stay editable"
        );
        assert!(
            guard
                .pre_block("read", &read_args("a.txt"), wd.as_deref())
                .is_none(),
            "read itself never blocked"
        );

        let failed_read = guard.pre_block("read", &read_args("a.txt"), wd.as_deref());
        guard.observe_result(
            "read",
            &read_args("a.txt"),
            "error: read failed",
            true,
            wd.as_deref(),
        );
        assert!(
            guard
                .pre_block(
                    "edit",
                    &edit_args("a.txt", "ORIGINAL_TEXT", "x"),
                    wd.as_deref()
                )
                .is_some(),
            "failed read must not clear block (was {:?})",
            failed_read
        );

        let ok_read = tessari_chat_infrastructure::tools::execute_tool(
            "read",
            &read_args("a.txt"),
            wd.as_deref(),
        )
        .expect("real read succeeds");
        guard.observe_result("read", &read_args("a.txt"), &ok_read, false, wd.as_deref());
        assert!(
            guard
                .pre_block(
                    "edit",
                    &edit_args("a.txt", "ORIGINAL_TEXT", "UPDATED"),
                    wd.as_deref()
                )
                .is_none(),
            "successful read must clear block"
        );

        // Relative path vs absolute path pointing at the same file must match the same key.
        let abs_bad = edit_args(&a.to_string_lossy(), "STILL_MISSING", "z");
        guard.observe_result(
            "edit",
            &abs_bad,
            "error: old_string was not found in a",
            true,
            wd.as_deref(),
        );
        assert!(
            guard
                .pre_block(
                    "edit",
                    &edit_args("a.txt", "ORIGINAL_TEXT", "x"),
                    wd.as_deref()
                )
                .is_some(),
            "absolute and relative path to same file share lock"
        );
        guard.observe_result("read", &read_args("a.txt"), &ok_read, false, wd.as_deref());
        assert!(guard
            .pre_block("write", &write_args("a.txt", "ok"), wd.as_deref())
            .is_none());
    }
}
