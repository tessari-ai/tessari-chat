//! `SH3` pure parity-matrix and remote SSH tool dispatch tests.

use std::collections::BTreeSet;
use std::fs;
use std::path::PathBuf;

use tessari_chat_infrastructure::ssh_transport::SshTransportError;
use tessari_chat_infrastructure::tools::tool_specs;
use tessari_chat_storage::Storage;
use tessari_chat_types::{RemoteTarget, SshHostDraft};

use super::remote_test_support::{fake_arc, non_bash_tool_names, FakeSshTransport};

#[test]
fn sh3_tool_specs_exact_42_and_parity_matrix_all_match() {
    let specs = tool_specs();
    assert_eq!(specs.len(), 42, "expected 42 offered schemas");
    let live_names: BTreeSet<String> = specs.iter().map(|s| s.name.clone()).collect();
    assert_eq!(live_names.len(), 42);
    let matrix_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../.bgv/reports/2026-12-26-goal013-remote-tool-parity-matrix.md");
    let matrix = fs::read_to_string(&matrix_path).unwrap_or_else(|e| panic!("read matrix: {e}"));
    let rows: Vec<Vec<&str>> = matrix
        .lines()
        .filter(|l| l.starts_with("| tool-"))
        .map(|l| l.split('|').map(str::trim).collect())
        .collect();
    assert_eq!(rows.len(), 39, "matrix row count mismatch");
    let mut matrix_names = BTreeSet::new();
    for cells in &rows {
        assert_eq!(cells.len(), 9, "matrix pipe count: {cells:?}");
        let tool_name = cells[1]
            .strip_prefix("tool-")
            .unwrap_or_else(|| panic!("bad unit-id {}", cells[1]));
        assert!(
            matrix_names.insert(tool_name.to_string()),
            "dup row {tool_name}"
        );
        assert_eq!(cells[4], "yes", "row {tool_name} match not yes");
        assert!(
            cells[6].starts_with("contracts.rs/core_tool_specs"),
            "source-trail: {cells:?}"
        );
        if tool_name == "bash" {
            assert_eq!(cells[2], "ssh transport in remote_dir");
        } else {
            assert_eq!(
                cells[2], "explicit remote refusal (0 local execution)",
                "unsupported tool {tool_name}"
            );
        }
    }
    let mut live_baseline = live_names.clone();
    for ui_tool in ["sidebar_control", "open_file_in_panel", "browser_control"] {
        assert!(
            live_baseline.remove(ui_tool),
            "{ui_tool} must be present in live tools after T-27"
        );
    }
    assert_eq!(
        live_baseline.len(),
        39,
        "original 39 baseline tools must remain live"
    );
    assert_eq!(matrix_names, live_baseline);
}

#[tokio::test]
async fn sh3_execute_remote_ssh_tool_pure_dispatch_and_all_41_refusals() {
    let storage = Storage::in_memory()
        .await
        .unwrap_or_else(|e| panic!("mem storage: {e}"));
    let host = storage
        .ssh_hosts()
        .add_host(SshHostDraft {
            name: "devbox".to_string(),
            hostname: "10.9.9.9".to_string(),
            port: 22,
            username: "bob".to_string(),
            identity_file: None,
            added_from_config: false,
        })
        .await
        .unwrap_or_else(|e| panic!("seed host: {e}"));
    let svc = storage.ssh_hosts();
    let target = RemoteTarget::new(&host.id, "/srv/app").unwrap_or_else(|e| panic!("rt: {e}"));

    let fake = FakeSshTransport::with_results(vec![Ok("remote-ok\n".to_string())]);
    let tr = fake_arc(&fake);
    let ok_out = crate::remote_turn::execute_remote_ssh_tool(
        "bash",
        r#"{"command":"echo hello && pwd"}"#,
        &target,
        Some(&svc),
        &tr,
    )
    .await;
    assert_eq!(ok_out, "remote-ok\n");
    assert_eq!(fake.call_count(), 1);
    assert_eq!(
        fake.first_call(),
        (
            "bob@10.9.9.9".to_string(),
            "/srv/app".to_string(),
            "echo hello && pwd".to_string()
        )
    );

    for bad_args in [
        "not-json",
        r#"{"command":"   "}"#,
        r#"{"description":"missing cmd"}"#,
    ] {
        let out =
            crate::remote_turn::execute_remote_ssh_tool("bash", bad_args, &target, Some(&svc), &tr)
                .await;
        assert!(
            out.starts_with("error:") && out.contains("0 local commands executed"),
            "{out}"
        );
    }
    assert_eq!(
        fake.call_count(),
        1,
        "invalid bash args must call 0 transport runs"
    );

    let no_svc = crate::remote_turn::execute_remote_ssh_tool(
        "bash",
        r#"{"command":"pwd"}"#,
        &target,
        None,
        &tr,
    )
    .await;
    assert_eq!(
        no_svc,
        "error: remote SSH host unavailable for this chat (0 local commands executed)"
    );
    let unknown_target =
        RemoteTarget::new("missing-host-id", "/srv/app").unwrap_or_else(|e| panic!("rt: {e}"));
    let missing_host = crate::remote_turn::execute_remote_ssh_tool(
        "bash",
        r#"{"command":"pwd"}"#,
        &unknown_target,
        Some(&svc),
        &tr,
    )
    .await;
    assert_eq!(missing_host, no_svc);

    let fail_fake = FakeSshTransport::with_results(vec![
        Err(SshTransportError::AuthFailed {
            detail: "Permission denied".to_string(),
        }),
        Err(SshTransportError::Timeout { seconds: 10 }),
        Err(SshTransportError::Unreachable {
            detail: "Connection refused".to_string(),
        }),
        Err(SshTransportError::RemoteExit {
            code: 127,
            detail: "command not found".to_string(),
        }),
    ]);
    let fail_tr = fake_arc(&fail_fake);
    for expected_fragment in [
        "SSH authentication failed",
        "timed out",
        "unreachable",
        "code 127",
    ] {
        let out = crate::remote_turn::execute_remote_ssh_tool(
            "bash",
            r#"{"command":"touch local-sentinel"}"#,
            &target,
            Some(&svc),
            &fail_tr,
        )
        .await;
        assert!(
            out.contains("error: remote SSH execution failed")
                && out.contains(expected_fragment)
                && out.contains("0 local commands executed"),
            "failure mapping mismatch ({expected_fragment}): {out}"
        );
    }

    let names = non_bash_tool_names();
    assert_eq!(names.len(), 41);
    for name in &names {
        let out = crate::remote_turn::execute_remote_ssh_tool(
            name,
            r#"{"command":"touch local-sentinel","file_path":"local-sentinel"}"#,
            &target,
            Some(&svc),
            &tr,
        )
        .await;
        let expected = format!("error: tool '{name}' is not available for Remote SSH folders in this version; use bash over SSH or switch the chat folder back to Local (0 local commands executed)");
        assert_eq!(&out, &expected, "refusal mismatch for {name}");
    }
    assert_eq!(
        fake.call_count(),
        1,
        "41 unsupported tools called transport"
    );
}
