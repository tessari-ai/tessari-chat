//! Bounded `AGENTS.md` / `CLAUDE.md` project instructions loader for Coding mode.

use tessari_chat_core::chats::ChatMode;

pub(crate) const MAX_PROJECT_INSTRUCTIONS_BYTES: usize = 32 * 1024;

pub(crate) fn load_project_instructions(
    chat_mode: ChatMode,
    working_dir: Option<&str>,
) -> Option<String> {
    if chat_mode != ChatMode::Coding {
        return None;
    }
    let dir = std::path::Path::new(working_dir?);
    let candidates = [
        ("AGENTS.md", dir.join("AGENTS.md")),
        ("CLAUDE.md", dir.join("CLAUDE.md")),
    ];
    let (file_name, path) = candidates.into_iter().find(|(_, p)| p.is_file())?;
    let bytes = std::fs::read(&path).ok()?;
    let text = String::from_utf8(bytes).ok()?;
    let body = if text.len() > MAX_PROJECT_INSTRUCTIONS_BYTES {
        let mut end = MAX_PROJECT_INSTRUCTIONS_BYTES;
        while !text.is_char_boundary(end) {
            end = end.saturating_sub(1);
        }
        format!(
            "{}\n\n[project instructions truncated at 32 KiB]",
            &text[..end]
        )
    } else {
        text
    };
    Some(format!(
        "Project instructions from {file_name} (conventions for this folder; follow the user's current request first):\n{body}"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    struct Dir(PathBuf);
    impl Dir {
        fn new() -> Self {
            let d = std::env::temp_dir().join(format!(
                "tessari-proj-inst-{}-{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|x| x.as_nanos())
                    .unwrap_or(0)
            ));
            std::fs::create_dir_all(&d).expect("mkdir project instructions dir");
            Self(d)
        }
    }
    impl Drop for Dir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn test_agents_preferred_then_claude_fallback_and_chat_mode_excluded() {
        let dir = Dir::new();
        let wd = Some(dir.0.to_string_lossy().into_owned());
        assert!(
            load_project_instructions(ChatMode::Coding, wd.as_deref()).is_none(),
            "missing files -> None"
        );
        std::fs::write(dir.0.join("CLAUDE.md"), "CLAUDE_ONLY_RULE_42").expect("write claude");
        let fb =
            load_project_instructions(ChatMode::Coding, wd.as_deref()).expect("claude fallback");
        assert!(
            fb.contains("CLAUDE_ONLY_RULE_42") && fb.contains("CLAUDE.md"),
            "fallback must load and name CLAUDE.md: {fb}"
        );
        std::fs::write(dir.0.join("AGENTS.md"), "AGENTS_PRIMARY_RULE_77").expect("write agents");
        let primary =
            load_project_instructions(ChatMode::Coding, wd.as_deref()).expect("agents primary");
        assert!(
            primary.contains("AGENTS_PRIMARY_RULE_77") && !primary.contains("CLAUDE_ONLY_RULE_42"),
            "AGENTS.md must win over CLAUDE.md: {primary}"
        );
        assert!(
            primary.contains("user"),
            "framing must state user's request precedence: {primary}"
        );
        assert!(
            load_project_instructions(ChatMode::Chat, wd.as_deref()).is_none(),
            "Chat mode must not inject project instructions"
        );
    }

    #[test]
    fn test_utf8_cap_32kib_keeps_valid_boundaries_with_notice() {
        let dir = Dir::new();
        // Build string exceeding 32 KiB with multi-byte char straddling boundary.
        let s = "a".repeat(MAX_PROJECT_INSTRUCTIONS_BYTES - 1) + "\u{044f}\u{044f}tail";
        std::fs::write(dir.0.join("AGENTS.md"), &s).expect("write big agents");
        let out = load_project_instructions(ChatMode::Coding, Some(&dir.0.to_string_lossy()))
            .expect("load capped");
        assert!(
            out.contains("truncated"),
            "over-cap content must include explicit truncation notice: tail={}",
            &out[out.len().saturating_sub(120)..]
        );
        // Every line valid UTF-8 inherently; body before notice ends cleanly before first partial char.
        assert!(
            !out.contains('\u{FFFD}'),
            "must never cut mid-character producing replacement char"
        );
    }
}
