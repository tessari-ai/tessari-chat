//! Process-group teardown, atomic derived-config write and log helpers for `StrataEngine`.

use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;

use tokio::process::{Child, Command};
use tokio::time::timeout;

use super::strata::{StrataDrafting, StrataOptions};

/// Resolves the Strata control CLI: `TESSARI_CHAT_STRATA` first, then the
/// desktop app's bundled CLI (macOS), then the Terminal's install location
/// (`~/.local/bin/strata` per the Strata installer docs), then `strata` on
/// `PATH`.
pub fn resolve_strata() -> Option<PathBuf> {
    let engines_root = super::strata_engine::default_managed_engines_root();
    let home = std::env::var_os("HOME").map(PathBuf::from);
    let path_env = std::env::var_os("PATH");
    let env_override = std::env::var_os("TESSARI_CHAT_STRATA");
    let bundled = PathBuf::from("/Applications/Strata.app/Contents/Resources/control/bin/strata");
    if let Some(found) = super::strata_engine::resolve_strata_with(
        &engines_root,
        home.as_deref(),
        path_env.as_deref(),
        env_override,
        &bundled,
    ) {
        return Some(found);
    }
    #[cfg(target_os = "windows")]
    if let Some(h) = &home {
        let windows = h.join("AppData/Local/Programs/Strata/strata.exe");
        if windows.is_file() {
            return Some(windows);
        }
    }
    None
}

pub(super) fn cli_launch_args(
    model_size: Option<&str>,
    model_path: &str,
    context_tokens: u64,
    port: u16,
    options: &StrataOptions,
) -> Vec<String> {
    let mut args = vec!["launch".to_string()];
    if let Some(size) = &model_size {
        args.push("--model".to_string());
        args.push(size.to_string());
    } else {
        args.push("--model-path".to_string());
        args.push(model_path.to_string());
    }
    args.extend([
        "--context".to_string(),
        context_tokens.to_string(),
        "--port".to_string(),
        port.to_string(),
        // Local-only launch managed by us: no key on loopback, same
        // default-trust level as the other local sidecars.
        "--no-api-key".to_string(),
        "--yes".to_string(),
        "--no-tui".to_string(),
    ]);
    if let Some(kv) = &options.kv {
        args.push("--kv".to_string());
        args.push(kv.clone());
    }
    if let Some(tokens) = options.draft_tokens {
        args.push("--drafting".to_string());
        args.push(
            match options.drafting {
                StrataDrafting::Mtp => "mtp",
                StrataDrafting::Dflash2 => "dflash2",
            }
            .to_string(),
        );
        args.push("--draft-tokens".to_string());
        args.push(tokens.to_string());
    }
    args
}

pub(super) fn tail_chars(text: &str, max_chars: usize) -> String {
    let count = text.chars().count();
    if count <= max_chars {
        return text.to_string();
    }
    text.chars().skip(count.saturating_sub(max_chars)).collect()
}

pub(super) async fn kill_child_group(child: &mut Child) {
    #[cfg(unix)]
    if let Some(pid) = child.id() {
        let kill_bin = if Path::new("/bin/kill").exists() {
            "/bin/kill"
        } else {
            "kill"
        };
        let neg = format!("-{pid}");
        let _ = timeout(
            Duration::from_secs(5),
            Command::new(kill_bin)
                .args(["-KILL", &neg])
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status(),
        )
        .await;
    }
    let _ = child.kill().await;
    let _ = child.wait().await;
}

pub(super) async fn read_log_tail(path: &Path) -> String {
    let p = path.to_path_buf();
    tokio::task::spawn_blocking(move || {
        std::fs::read(&p)
            .map(|bytes| tail_chars(&String::from_utf8_lossy(&bytes), 1500))
            .unwrap_or_default()
    })
    .await
    .unwrap_or_default()
}

pub(super) async fn write_derived_atomic(
    cfg_path: &Path,
    derived: &serde_json::Value,
) -> std::io::Result<()> {
    let cfg_clone = cfg_path.to_path_buf();
    let text = serde_json::to_string_pretty(derived)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    tokio::task::spawn_blocking(move || {
        if let Some(parent) = cfg_clone.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let tmp = cfg_clone.with_extension(format!("json.tmp-{}", std::process::id()));
        std::fs::write(&tmp, text)?;
        std::fs::rename(&tmp, &cfg_clone)
    })
    .await
    .map_err(|e| std::io::Error::other(format!("write task failed: {e}")))?
}

pub(super) async fn open_log_pair(
    log_path: &Path,
) -> std::io::Result<(std::fs::File, std::fs::File)> {
    let log_clone = log_path.to_path_buf();
    tokio::task::spawn_blocking(move || {
        let f = std::fs::OpenOptions::new()
            .create(true)
            .truncate(true)
            .write(true)
            .open(&log_clone)?;
        let second = f.try_clone()?;
        Ok((f, second))
    })
    .await
    .map_err(|e| std::io::Error::other(format!("log task failed: {e}")))?
}

#[cfg(test)]
mod tests {
    #[test]
    fn tail_chars_keeps_utf8_boundaries_and_last_chars() {
        assert_eq!(super::tail_chars("abcdef", 3), "def");
        assert_eq!(super::tail_chars("a\u{1F600}cd", 3), "\u{1F600}cd");
        assert_eq!(super::tail_chars("hi", 10), "hi");
    }
}

#[cfg(test)]
mod extra_tests {
    use super::*;
    use serde_json::json;

    #[tokio::test]
    async fn read_log_tail_returns_last_1500_chars() {
        let dir = std::env::temp_dir().join(format!(
            "strata-ltail-{}",
            tessari_chat_types::ChatId::new()
        ));
        std::fs::create_dir_all(&dir).expect("mk dir");
        let log = dir.join("server.log");
        let text = format!("{}{}", "a".repeat(1800), "TAIL-MARKER");
        std::fs::write(&log, text).expect("write log");
        let tail = read_log_tail(&log).await;
        assert_eq!(tail.chars().count(), 1500, "tail capped at 1500 chars");
        assert!(
            tail.ends_with("TAIL-MARKER"),
            "tail holds end of log: {tail}"
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn write_derived_atomic_and_open_log_pair_truncate_existing() {
        let dir = std::env::temp_dir().join(format!(
            "strata-atwrite-{}",
            tessari_chat_types::ChatId::new()
        ));
        let cfg = dir.join("nested/run-123.json");
        write_derived_atomic(&cfg, &json!({"port": 123}))
            .await
            .expect("write cfg");
        let saved = std::fs::read_to_string(&cfg).expect("read cfg");
        assert!(saved.contains("123"));
        let log = dir.join("run-123.log");
        std::fs::write(&log, b"OLD-CONTENT-LONG-LINE").expect("seed log");
        let (mut a, mut b) = open_log_pair(&log).await.expect("open pair");
        use std::io::Write as _;
        a.write_all(b"NEW").expect("write a");
        b.flush().expect("flush b");
        let after = std::fs::read_to_string(&log).expect("read log");
        assert_eq!(
            after, "NEW",
            "log must be truncated on fresh spawn: {after}"
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn kill_child_group_terminates_blocked_cat_child() {
        let mut cmd = Command::new("/bin/cat");
        cmd.stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .process_group(0);
        let mut child = cmd.spawn().expect("spawn cat");
        let pid = child.id().expect("child pid");
        timeout(Duration::from_secs(5), kill_child_group(&mut child))
            .await
            .expect("kill_child_group completes within timeout");
        assert!(
            child.try_wait().expect("try_wait").is_some(),
            "child must be reaped"
        );
        // kill -0 on exited pid returns non-zero (or PID gone) -> verify not a zombie running process
        let st = std::process::Command::new("/bin/ps")
            .args(["-p", &pid.to_string(), "-o", "stat="])
            .output()
            .expect("ps stat");
        let stat = String::from_utf8_lossy(&st.stdout);
        assert!(
            !stat.contains('S') && !stat.contains('R'),
            "process not running: {stat}"
        );
    }
}
