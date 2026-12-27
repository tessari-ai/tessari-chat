//! GUI-safe PATH augmentation and executable resolution for stdio MCP servers.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// Standard binary directories that macOS LaunchServices GUI launches omit from PATH.
pub fn default_mcp_extra_bin_dirs() -> Vec<PathBuf> {
    let mut dirs = vec![
        PathBuf::from("/opt/homebrew/bin"),
        PathBuf::from("/usr/local/bin"),
    ];
    if let Some(home) = std::env::var_os("HOME").map(PathBuf::from) {
        dirs.push(home.join(".local/bin"));
    }
    dirs
}

/// Joins current PATH directories with additional directories without duplicates.
pub fn stdio_augmented_path(current_path: Option<&str>, extra_dirs: &[PathBuf]) -> String {
    let mut parts: Vec<PathBuf> = current_path
        .map(|p| {
            std::env::split_paths(&p)
                .filter(|part| !part.as_os_str().is_empty())
                .collect()
        })
        .unwrap_or_default();
    for extra in extra_dirs {
        if !parts.contains(extra) {
            parts.push(extra.clone());
        }
    }
    std::env::join_paths(&parts)
        .map(|os| os.to_string_lossy().into_owned())
        .unwrap_or_else(|_| {
            parts
                .iter()
                .map(|p| p.to_string_lossy().into_owned())
                .collect::<Vec<_>>()
                .join(":")
        })
}

/// Resolves a bare command name on `path_env` to an executable path, else returns input.
pub fn resolve_stdio_command(command: &str, path_env: &str) -> String {
    let trimmed = command.trim();
    if trimmed.is_empty() || trimmed.contains('/') {
        return command.to_string();
    }
    for dir in std::env::split_paths(path_env) {
        if dir.as_os_str().is_empty() {
            continue;
        }
        let candidate = dir.join(trimmed);
        if is_executable_file(&candidate) {
            return candidate.to_string_lossy().into_owned();
        }
    }
    command.to_string()
}

fn is_executable_file(path: &Path) -> bool {
    if !path.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        path.metadata()
            .map(|m| m.permissions().mode() & 0o111 != 0)
            .unwrap_or(false)
    }
    #[cfg(not(unix))]
    {
        true
    }
}

/// Returns resolved command and base env map carrying the augmented `PATH` for child spawns.
pub fn mcp_stdio_env_and_command(
    command: &str,
    base_env: &BTreeMap<String, String>,
    extra_dirs: &[PathBuf],
) -> (String, BTreeMap<String, String>) {
    let aug = stdio_augmented_path(base_env.get("PATH").map(String::as_str), extra_dirs);
    let resolved = resolve_stdio_command(command, &aug);
    let mut env = base_env.clone();
    env.insert("PATH".to_string(), aug);
    (resolved, env)
}
