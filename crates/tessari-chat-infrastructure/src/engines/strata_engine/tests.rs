//! Hermetic offline tests for standalone Strata engine manifest, resolution and install/update.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use super::{managed_strata_cli, parse_install_manifest, platform_key, resolve_strata_with};

static NEXT_ID: AtomicU64 = AtomicU64::new(1);

struct TempDir(PathBuf);

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn temp_dir(tag: &str) -> TempDir {
    let n = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    let p = std::env::temp_dir().join(format!(
        "strata-engine-test-{tag}-{}-{n}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&p);
    fs::create_dir_all(&p).expect("mkdir temp dir");
    TempDir(p)
}

fn manifest_line(version: &str, archive: &str, sha: &str) -> String {
    format!(
        "macos-arm64 {version} {archive} {sha} 1024\nlinux-x86_64 {version} strata-control-{version}-linux-x86_64.tar.gz {sha} 2048\n"
    )
}

#[test]
fn test_platform_key_and_manifest_strict_parse() {
    assert_eq!(platform_key("macos", "aarch64"), Ok("macos-arm64"));
    assert_eq!(platform_key("Darwin", "arm64"), Ok("macos-arm64"));
    assert_eq!(platform_key("linux", "x86_64"), Ok("linux-x86_64"));
    assert!(platform_key("macos", "x86_64").is_err());

    let sha = "ec973c6e35226eaca1e309f55d138c27cfd93e536f79ea2e50b40456757ce4f0";
    let text = manifest_line("0.1.96", "strata-control-0.1.96-macos-arm64.tar.gz", sha);
    let pkg = parse_install_manifest(&text, "macos-arm64").expect("valid macos row parses");
    assert_eq!(pkg.version, "0.1.96");
    assert_eq!(pkg.archive_name, "strata-control-0.1.96-macos-arm64.tar.gz");
    assert_eq!(pkg.sha256_hex, sha);
    assert_eq!(pkg.size_bytes, 1024);

    assert!(parse_install_manifest(&text, "windows-x86_64").is_err());
    for bad_line in [
        "macos-arm64 0.1.96 ../evil.tar.gz ec973c6e35226eaca1e309f55d138c27cfd93e536f79ea2e50b40456757ce4f0 1024".to_string(),
        "macos-arm64 0.1.96 sub/evil.tar.gz ec973c6e35226eaca1e309f55d138c27cfd93e536f79ea2e50b40456757ce4f0 1024".to_string(),
        "macos-arm64 0.1.96 pkg.tar.gz deadbeef 1024".to_string(),
        format!("macos-arm64 0.1.96 pkg.tar.gz {} 0", "a".repeat(64)),
    ] {
        assert!(
            parse_install_manifest(&bad_line, "macos-arm64").is_err(),
            "unsafe manifest line must be refused: {bad_line}"
        );
    }
}

fn touch_file(path: &Path) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("mkdir parent");
    }
    fs::write(path, b"#!/bin/sh\nexit 0\n").expect("write fake file");
}

#[test]
fn test_resolve_strata_prefers_managed_over_bundle_and_terminal_without_app() {
    let root = temp_dir("resolve");
    let engines_root = root.0.join("engines");
    let home = root.0.join("home");
    let bundled = root
        .0
        .join("Strata.app/Contents/Resources/control/bin/strata");
    let managed = managed_strata_cli(&engines_root);
    let terminal = home.join(".local/bin/strata");
    let path_dir = root.0.join("pathbin");
    touch_file(&path_dir.join("strata"));

    // Nothing installed except PATH entry -> falls back to PATH when Strata.app and managed absent.
    assert_eq!(
        resolve_strata_with(
            &engines_root,
            Some(&home),
            Some(path_dir.as_os_str()),
            None,
            &bundled
        ),
        Some(path_dir.join("strata"))
    );

    touch_file(&terminal);
    assert_eq!(
        resolve_strata_with(&engines_root, Some(&home), None, None, &bundled),
        Some(terminal.clone())
    );

    touch_file(&bundled);
    touch_file(&managed);
    assert_eq!(
        resolve_strata_with(&engines_root, Some(&home), None, None, &bundled),
        Some(managed.clone()),
        "managed install must beat Strata.app bundle and ~/.local/bin"
    );

    let env_cli = root.0.join("custom-strata");
    touch_file(&env_cli);
    assert_eq!(
        resolve_strata_with(
            &engines_root,
            Some(&home),
            None,
            Some(env_cli.clone().into_os_string()),
            &bundled
        ),
        Some(env_cli),
        "explicit TESSARI_CHAT_STRATA stays highest priority"
    );

    // Strata.app deleted: managed binary still resolves cleanly on its own.
    fs::remove_file(&bundled).expect("remove fake bundle");
    assert_eq!(
        resolve_strata_with(&engines_root, Some(&home), None, None, &bundled),
        Some(managed)
    );
}

#[test]
fn test_folder_launch_args_use_model_path_in_place_without_feed_token() {
    let opts = crate::engines::strata::StrataOptions::default();
    let folder = "/models-tessari/strata/qwen4-35b-a3b-compact";
    let args = super::super::strata_process::cli_launch_args(None, folder, 32768, 47999, &opts);
    assert_eq!(args[0], "launch");
    let mp = args
        .iter()
        .position(|a| a == "--model-path")
        .expect("--model-path present");
    assert_eq!(args.get(mp + 1).map(String::as_str), Some(folder));
    assert!(
        !args.iter().any(|a| a == "--model") && !args.join(" ").contains("strata://"),
        "folder launch must not redirect to feed token or strata:// scheme: {args:?}"
    );
    assert!(args.iter().any(|a| a == "--no-tui") && args.iter().any(|a| a == "--yes"));
}
