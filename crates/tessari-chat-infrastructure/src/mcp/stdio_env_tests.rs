//! Hermetic offline tests for GUI-safe stdio MCP command and PATH resolution.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use super::stdio_env::{
    default_mcp_extra_bin_dirs, mcp_stdio_env_and_command, resolve_stdio_command,
    stdio_augmented_path,
};

static NEXT_DIR: AtomicU64 = AtomicU64::new(1);

struct TempBinDir(PathBuf);

impl Drop for TempBinDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn make_bin_dir(tag: &str) -> TempBinDir {
    let n = NEXT_DIR.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("mcp-stdio-env-{tag}-{}-{n}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp bin dir");
    TempBinDir(dir)
}

fn write_exec(path: &Path, body: &str) {
    fs::write(path, body).expect("write script file");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(path, fs::Permissions::from_mode(0o755)).expect("chmod 755 script");
    }
}

#[test]
fn test_resolves_npx_in_extra_dir_and_augments_child_path_for_node() {
    let bin = make_bin_dir("npx-node");
    let npx = bin.0.join("npx");
    let node = bin.0.join("node");
    write_exec(&npx, "#!/usr/bin/env node\n");
    write_exec(&node, "#!/bin/sh\nprintf NODE_SHEBANG_OK\n");

    // Negative control: GUI minimal PATH cannot run the npx script's `#!/usr/bin/env node` shebang.
    let ctrl = Command::new(&npx)
        .env_clear()
        .env("PATH", "/usr/bin:/bin")
        .output()
        .expect("run npx control");
    assert!(
        !ctrl.status.success(),
        "control without node on PATH must fail"
    );

    let mut base = BTreeMap::new();
    base.insert("PATH".to_string(), "/usr/bin:/bin".to_string());
    base.insert("HOME".to_string(), "/tmp".to_string());
    let (cmd, env_map) = mcp_stdio_env_and_command("npx", &base, std::slice::from_ref(&bin.0));

    assert_eq!(cmd, npx.to_string_lossy().into_owned());
    let out = Command::new(&cmd)
        .env_clear()
        .envs(&env_map)
        .output()
        .expect("spawn resolved npx with returned env");
    assert!(
        out.status.success(),
        "resolved npx + augmented child PATH must find node; stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&out.stdout), "NODE_SHEBANG_OK");
}

#[test]
fn test_preserves_explicit_paths_dedups_dirs_and_handles_missing_command() {
    let bin = make_bin_dir("dedup");
    let base_path = "/usr/bin:/opt/homebrew/bin";
    let aug = stdio_augmented_path(
        Some(base_path),
        &[
            bin.0.clone(),
            PathBuf::from("/usr/bin"),
            PathBuf::from("/opt/homebrew/bin"),
        ],
    );
    assert_eq!(
        aug.split(':').collect::<Vec<_>>(),
        vec![
            "/usr/bin",
            "/opt/homebrew/bin",
            bin.0.to_string_lossy().as_ref()
        ],
        "keeps existing PATH order first and appends only missing extra dirs once"
    );

    assert_eq!(
        resolve_stdio_command("/explicit/path/npx", &aug),
        "/explicit/path/npx"
    );
    assert_eq!(
        resolve_stdio_command("definitely-missing-npx-xyz", &aug),
        "definitely-missing-npx-xyz",
        "unfound bare command falls back to original token"
    );

    let defaults = default_mcp_extra_bin_dirs();
    assert!(
        defaults.iter().any(|d| d == Path::new("/opt/homebrew/bin"))
            && defaults.iter().any(|d| d == Path::new("/usr/local/bin")),
        "default extra bin dirs include Homebrew and /usr/local/bin: {defaults:?}"
    );
}
