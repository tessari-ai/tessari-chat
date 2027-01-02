//! Pure safe helpers for shell path and exit-code mapping (no unsafe FFI here).

use std::os::unix::process::ExitStatusExt;
use std::path::{Path, PathBuf};

pub(crate) fn resolve_shell() -> PathBuf {
    if let Ok(s) = std::env::var("SHELL") {
        let p = PathBuf::from(s.trim());
        if p.is_absolute() && p.is_file() {
            return p;
        }
    }
    let zsh = PathBuf::from("/bin/zsh");
    if zsh.is_file() {
        zsh
    } else {
        PathBuf::from("/bin/sh")
    }
}

pub(crate) fn args_for_shell(shell: &Path) -> &'static [&'static str] {
    match shell.file_name().and_then(|s| s.to_str()) {
        Some("bash") => &["--noprofile", "--norc", "-i"],
        _ => &["-i"],
    }
}

pub(crate) fn exit_code_from_status(status: &std::process::ExitStatus) -> i32 {
    status.code().unwrap_or_else(|| {
        let sig = status.signal().unwrap_or(1);
        128i32.saturating_add(sig)
    })
}
