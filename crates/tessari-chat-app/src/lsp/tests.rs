//! Tests for LSP post-edit gate/dedupe helpers and install bridge.

use std::collections::HashSet;
use std::path::Path;

use super::diagnostics::{extract_post_edit_target, settings_to_request, should_emit_notice};
use super::install::{install_lsp_server_for_root, managed_lsp_servers_root};
use tessari_chat_infrastructure::lsp::{CheckStatus, PostEditCheckOutcome};
use tessari_chat_ui::AppSettings;

#[test]
fn extract_accepts_only_successful_write_edit_with_nonempty_file_path() {
    assert_eq!(
        extract_post_edit_target("write", r#"{"file_path":"src/a.rs","content":"x"}"#, false),
        Some(Path::new("src/a.rs").to_path_buf())
    );
    assert_eq!(
        extract_post_edit_target(
            "edit",
            r#"{"file_path":"src/b.py","old_string":"a","new_string":"b"}"#,
            false
        ),
        Some(Path::new("src/b.py").to_path_buf())
    );
    assert_eq!(
        extract_post_edit_target("read", r#"{"file_path":"src/a.rs"}"#, false),
        None
    );
    assert_eq!(
        extract_post_edit_target("write", r#"{"file_path":"src/a.rs"}"#, true),
        None
    );
    assert_eq!(
        extract_post_edit_target("edit", r#"{"file_path":"src/a.rs"}"#, true),
        None
    );
    assert_eq!(extract_post_edit_target("write", "not-json", false), None);
    assert_eq!(extract_post_edit_target("write", r#"{}"#, false), None);
    assert_eq!(
        extract_post_edit_target("write", r#"{"file_path":""}"#, false),
        None
    );
    assert_eq!(
        extract_post_edit_target("write", r#"{"file_path":123}"#, false),
        None
    );
}

#[test]
fn settings_to_request_applies_enabled_local_and_override_mapping_once() {
    let mut s = AppSettings::default();
    s.lsp_diagnostics.enabled = true;
    s.lsp_diagnostics.trusted_roots =
        vec!["/tmp/trust-one".to_string(), "/tmp/trust-two".to_string()];
    s.lsp_diagnostics.rust_analyzer_path = "/opt/ra/rust-analyzer".to_string();
    s.lsp_diagnostics.ts_server_path = "/opt/ts/tls".to_string();
    s.lsp_diagnostics.pyright_path = "/opt/py/pyright-langserver".to_string();

    let req = settings_to_request(
        "write",
        r#"{"file_path":"/tmp/proj/src/a.rs"}"#,
        false,
        false,
        Some(Path::new("/tmp/proj")),
        &s,
        &[],
        true,
    )
    .expect("enabled local trusted request built");
    assert!(req.enabled);
    assert!(!req.remote);
    assert_eq!(req.workspace_root, Path::new("/tmp/proj"));
    assert_eq!(req.file_path, Path::new("/tmp/proj/src/a.rs"));
    assert_eq!(
        req.trusted_roots,
        vec![
            Path::new("/tmp/trust-one").to_path_buf(),
            Path::new("/tmp/trust-two").to_path_buf()
        ]
    );
    assert_eq!(req.overrides.rust, "/opt/ra/rust-analyzer");
    assert_eq!(req.overrides.typescript, "/opt/ts/tls");
    assert_eq!(req.overrides.python, "/opt/py/pyright-langserver");

    // disabled master flag -> None at request builder level
    s.lsp_diagnostics.enabled = false;
    assert!(settings_to_request(
        "write",
        r#"{"file_path":"/tmp/a.rs"}"#,
        false,
        false,
        Some(Path::new("/tmp")),
        &s,
        &[],
        true
    )
    .is_none());
    s.lsp_diagnostics.enabled = true;

    // remote chat -> None (tested here directly, not absorbed by pool gate)
    assert!(settings_to_request(
        "write",
        r#"{"file_path":"/tmp/a.rs"}"#,
        false,
        true,
        Some(Path::new("/tmp")),
        &s,
        &[],
        true
    )
    .is_none());
    // missing working_dir -> None
    assert!(settings_to_request(
        "write",
        r#"{"file_path":"/tmp/a.rs"}"#,
        false,
        false,
        None,
        &s,
        &[],
        true
    )
    .is_none());
    // non-edit / failed -> None
    assert!(settings_to_request(
        "bash",
        r#"{"file_path":"/tmp/a.rs"}"#,
        false,
        false,
        Some(Path::new("/tmp")),
        &s,
        &[],
        true
    )
    .is_none());
}

#[test]
fn status_notices_deduped_once_per_turn_but_issue_notices_always_emit() {
    let mut seen = HashSet::new();
    let not_inst = PostEditCheckOutcome {
        status: CheckStatus::NotInstalled,
        item_count: 0,
        notice: Some("LSP post-edit (rust-analyzer, status=not_installed): ...".to_string()),
    };
    assert!(
        should_emit_notice(&not_inst, &mut seen),
        "first not_installed emits"
    );
    assert!(
        !should_emit_notice(&not_inst, &mut seen),
        "second not_installed deduped"
    );
    assert!(
        !should_emit_notice(&not_inst, &mut seen),
        "third not_installed deduped"
    );

    let pending = PostEditCheckOutcome {
        status: CheckStatus::PendingTimeout,
        item_count: 0,
        notice: Some("LSP post-edit (rust-analyzer, status=pending_timeout): ...".to_string()),
    };
    assert!(
        should_emit_notice(&pending, &mut seen),
        "pending_timeout status distinct from not_installed"
    );
    assert!(
        !should_emit_notice(&pending, &mut seen),
        "second pending_timeout deduped"
    );

    let ready = PostEditCheckOutcome {
        status: CheckStatus::Ready,
        item_count: 2,
        notice: Some("LSP post-edit (rust-analyzer, status=ready): a.rs - 2 issue(s)".to_string()),
    };
    assert!(should_emit_notice(&ready, &mut seen));
    assert!(
        should_emit_notice(&ready, &mut seen),
        "issue notices never suppressed by status dedupe"
    );

    let clean = PostEditCheckOutcome {
        status: CheckStatus::Clean,
        item_count: 0,
        notice: None,
    };
    assert!(!should_emit_notice(&clean, &mut seen));
}

#[test]
fn managed_lsp_root_sits_next_to_engines_dir() {
    assert_eq!(
        managed_lsp_servers_root(Path::new("/tmp/data-root/engines")),
        Path::new("/tmp/data-root/lsp")
    );
    assert_eq!(
        managed_lsp_servers_root(Path::new("")),
        std::path::PathBuf::from("lsp")
    );
}

#[test]
fn lsp_pool_and_status_binary_resolution_uses_managed_lsp_root() {
    use std::ffi::OsString;
    use std::os::unix::fs::PermissionsExt;
    use tessari_chat_constants::lsp_dir::{lsp_managed_binary_path, lsp_root_from_engines_root};
    use tessari_chat_infrastructure::lsp::servers::{
        resolve_server_binary_with_managed_in, BinaryOverrides, LanguageFamily,
    };

    let base = std::env::temp_dir().join(format!("lsp-c21-root-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let engines = base.join("engines");
    std::fs::create_dir_all(&engines).unwrap_or_else(|e| panic!("mkdir engines: {e}"));
    let expected_root = base.join("lsp");
    assert_eq!(managed_lsp_servers_root(&engines), expected_root);
    assert_eq!(lsp_root_from_engines_root(&engines), expected_root);
    assert_eq!(
        expected_root.file_name().and_then(|s| s.to_str()),
        Some("lsp")
    );

    let bin = lsp_managed_binary_path(&expected_root, "python").unwrap_or_default();
    assert!(
        bin.starts_with(&expected_root),
        "managed binary under <data>/lsp"
    );
    std::fs::create_dir_all(bin.parent().unwrap_or(&expected_root))
        .unwrap_or_else(|e| panic!("mkdir managed bin parent: {e}"));
    std::fs::write(&bin, "#!/bin/sh\n").unwrap_or_else(|e| panic!("write fake bin: {e}"));
    std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755))
        .unwrap_or_else(|e| panic!("chmod fake bin: {e}"));
    let empty_path = Some(OsString::from(
        base.join("empty-path").to_string_lossy().into_owned(),
    ));
    let probed = resolve_server_binary_with_managed_in(
        LanguageFamily::Python,
        &BinaryOverrides::default(),
        &base,
        Some(&expected_root),
        empty_path.clone(),
        None,
    );
    assert_eq!(
        probed.as_deref(),
        Some(bin.as_path()),
        "pool/probe resolution must find managed binary under <data>/lsp"
    );
    let without_managed = resolve_server_binary_with_managed_in(
        LanguageFamily::Python,
        &BinaryOverrides::default(),
        &base,
        None,
        empty_path.clone(),
        None,
    );
    assert_eq!(without_managed, None, "control: empty PATH has no pyright");

    let bad_override = BinaryOverrides {
        python: base.join("missing-override").to_string_lossy().into_owned(),
        ..BinaryOverrides::default()
    };
    assert_eq!(
        resolve_server_binary_with_managed_in(
            LanguageFamily::Python,
            &bad_override,
            &base,
            Some(&expected_root),
            empty_path,
            None,
        ),
        None,
        "explicit invalid override still fails closed"
    );
    let _ = std::fs::remove_dir_all(&base);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn app_install_bridge_runs_local_fake_npm_and_rejects_unknown_id() {
    use std::os::unix::fs::PermissionsExt;
    use tessari_chat_infrastructure::lsp::LspInstallDeps;

    let base = std::env::temp_dir().join(format!("lsp-app-inst-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).expect("mkdir base");
    let npm = base.join("fake-npm");
    let script = "#!/bin/sh\np=''\nwhile [ $# -gt 0 ]; do\n  if [ \"$1\" = \"--prefix\" ]; then\n    shift\n    p=\"$1\"\n    break\n  fi\n  shift\ndone\nmkdir -p \"$p/node_modules/.bin\"\nprintf '#!/bin/sh\\n' > \"$p/node_modules/.bin/pyright-langserver\"\nchmod 755 \"$p/node_modules/.bin/pyright-langserver\"\nexit 0\n";
    std::fs::write(&npm, script).expect("write fake npm");
    std::fs::set_permissions(&npm, std::fs::Permissions::from_mode(0o755)).expect("chmod npm");

    let deps = LspInstallDeps {
        npm_program: Some(npm),
        fetcher: std::sync::Arc::new(tessari_chat_infrastructure::lsp::install::RealArchiveFetcher),
        runner: std::sync::Arc::new(
            tessari_chat_infrastructure::lsp::install::ProcessCommandRunner,
        ),
        path_env: Some(std::ffi::OsString::new()),
    };
    let managed_root = base.join("lsp");
    assert_eq!(
        managed_lsp_servers_root(&base.join("engines")),
        managed_root
    );
    let bin_path = install_lsp_server_for_root(&managed_root, "python", &deps)
        .await
        .expect("python install bridge returns installed binary path");
    assert_eq!(
        Path::new(&bin_path),
        managed_root.join("python/node_modules/.bin/pyright-langserver")
    );
    assert!(Path::new(&bin_path).is_file());

    assert!(
        install_lsp_server_for_root(&managed_root, "ruby", &deps)
            .await
            .is_err(),
        "unknown server id refused"
    );
    let _ = std::fs::remove_dir_all(&base);
}
