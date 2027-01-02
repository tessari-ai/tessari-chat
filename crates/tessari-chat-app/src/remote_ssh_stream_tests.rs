//! `SH3` real `stream_reply` integration tests for remote and local chats.

use std::fs;
use std::sync::atomic::AtomicUsize;
use std::sync::Arc;

use tessari_chat_core::engines::EngineEvent;
use tessari_chat_infrastructure::ssh_transport::SshTransportError;
use tessari_chat_storage::Storage;

use super::remote_test_support::{
    make_local_chat, non_bash_tool_names, one_tool_turn, plain_store, remote_fixture, run_turn,
    snapshot_dir_files, text_turn, tool_call_event, FakeSshTransport, ScriptedToolEngine, TempDir,
};

#[tokio::test]
async fn sh3_stream_reply_remote_bash_ok_routes_via_transport_zero_local_effects() {
    let fx = remote_fixture(
        "stream-ok",
        vec![
            one_tool_turn(
                1,
                "bash",
                r#"{"description":"pwd","command":"pwd && touch local-fallback-marker"}"#,
            ),
            text_turn("done remote"),
        ],
        FakeSshTransport::with_results(vec![Ok("remote-pwd-output\n".to_string())]),
    )
    .await;
    let before = snapshot_dir_files(&fx.local_dir);
    let errs = run_turn(&fx.store, fx.cid, "run on remote").await;
    assert!(errs.is_empty(), "stream errors: {errs:?}");
    assert_eq!(
        fx.fake.call_count(),
        1,
        "bash must run via SSH transport once"
    );
    assert_eq!(
        fx.fake.first_call(),
        (
            "bob@10.9.9.9".to_string(),
            "/srv/app".to_string(),
            "pwd && touch local-fallback-marker".to_string()
        )
    );
    assert_eq!(
        snapshot_dir_files(&fx.local_dir),
        before,
        "local project dir mutated!"
    );
    let msgs = fx
        .storage
        .chats()
        .messages(fx.cid)
        .await
        .unwrap_or_default();
    assert!(
        msgs.iter()
            .any(|m| m.content().contains("remote-pwd-output")),
        "remote stdout not fed back"
    );
    let after = fx
        .storage
        .chats()
        .get_chat(fx.cid)
        .await
        .unwrap_or_else(|e| panic!("get: {e}"));
    assert_eq!(
        after.working_dir(),
        Some(fx.local_dir.to_string_lossy().as_ref()),
        "local working_dir changed"
    );
}

#[tokio::test]
async fn sh3_stream_reply_remote_transport_failures_never_fallback_to_local() {
    let cases = vec![
        (
            "auth",
            SshTransportError::AuthFailed {
                detail: "Permission denied".to_string(),
            },
            "SSH authentication failed",
        ),
        (
            "timeout",
            SshTransportError::Timeout { seconds: 10 },
            "timed out",
        ),
        (
            "unreach",
            SshTransportError::Unreachable {
                detail: "Connection refused".to_string(),
            },
            "unreachable",
        ),
        (
            "exit1",
            SshTransportError::RemoteExit {
                code: 1,
                detail: "remote cd failed".to_string(),
            },
            "code 1",
        ),
    ];
    for (tag, transport_err, expected_text) in cases {
        let tmp_probe = TempDir::new(&format!("{tag}-p"));
        let sentinel = tmp_probe.0.join(format!("local-sentinel-{tag}"));
        let command = format!("touch '{}'", sentinel.to_string_lossy());
        let args =
            serde_json::json!({"description": "touch sentinel", "command": command}).to_string();
        let fx = remote_fixture(
            tag,
            vec![
                one_tool_turn(1, "bash", &args),
                text_turn("done after failure"),
            ],
            FakeSshTransport::with_results(vec![Err(transport_err)]),
        )
        .await;
        let before = snapshot_dir_files(&fx.local_dir);
        let errs = run_turn(&fx.store, fx.cid, "run bash remotely").await;
        assert!(
            errs.is_empty(),
            "stream-level error on tool failure {tag}: {errs:?}"
        );
        assert!(
            !sentinel.exists(),
            "local sentinel created on remote failure {tag}!"
        );
        assert_eq!(
            snapshot_dir_files(&fx.local_dir),
            before,
            "local dir mutated {tag}"
        );
        assert_eq!(
            fx.fake.call_count(),
            1,
            "transport should be attempted once {tag}"
        );
        let msgs = fx
            .storage
            .chats()
            .messages(fx.cid)
            .await
            .unwrap_or_default();
        assert!(
            msgs.iter().any(
                |m| m.content().contains("error: remote SSH execution failed")
                    && m.content().contains(expected_text)
                    && m.content().contains("0 local commands executed")
            ),
            "missing explicit remote failure row for {tag}: {:?}",
            msgs.iter()
                .map(|m| m.content().to_string())
                .collect::<Vec<_>>()
        );
    }
}

#[tokio::test]
async fn sh3_stream_reply_remote_all_41_unsupported_tools_refuse_zero_side_effects() {
    let probe = TempDir::new("all41-p");
    let sentinel_path = probe.0.join("must-never-be-written-locally.txt");
    let args = serde_json::json!({
        "file_path": sentinel_path.to_string_lossy(),
        "path": sentinel_path.to_string_lossy(),
        "command": format!("touch '{}'", sentinel_path.to_string_lossy()),
        "description": "sh3 sweep",
        "pattern": "*",
        "content": "should-not-write",
    })
    .to_string();
    let names = non_bash_tool_names();
    assert_eq!(names.len(), 41);
    let mut round_events: Vec<EngineEvent> = names
        .iter()
        .enumerate()
        .map(|(i, name)| tool_call_event(i, name, &args))
        .collect();
    round_events.push(EngineEvent::Done);
    let fx = remote_fixture(
        "all41",
        vec![round_events, text_turn("done after 41")],
        FakeSshTransport::with_results(Vec::new()),
    )
    .await;
    let before = snapshot_dir_files(&fx.local_dir);
    let errs = run_turn(&fx.store, fx.cid, "try all local-only tools on remote").await;
    assert!(errs.is_empty(), "stream errors in 41 sweep: {errs:?}");
    assert!(
        !sentinel_path.exists(),
        "sentinel written during 41-tool sweep!"
    );
    assert_eq!(
        snapshot_dir_files(&fx.local_dir),
        before,
        "local dir changed in sweep"
    );
    assert_eq!(
        fx.fake.call_count(),
        0,
        "unsupported tools reached transport"
    );
    let msgs = fx
        .storage
        .chats()
        .messages(fx.cid)
        .await
        .unwrap_or_default();
    let refusals: Vec<&str> = msgs
        .iter()
        .map(|m| m.content())
        .filter(|c| c.contains("is not available for Remote SSH folders"))
        .collect();
    assert_eq!(refusals.len(), 41, "expected 41 refusal rows: {refusals:?}");
    for name in &names {
        assert!(
            refusals
                .iter()
                .any(|r| r.starts_with(&format!("[tool {name}"))),
            "no refusal row tagged for {name}"
        );
    }
}

#[tokio::test]
async fn sh3_local_chat_still_executes_local_tools_unchanged() {
    let tmp = TempDir::new("local-ctrl");
    let local_dir = tmp.0.join("local-project");
    fs::create_dir_all(&local_dir).unwrap_or_default();
    let storage = Storage::in_memory()
        .await
        .unwrap_or_else(|e| panic!("storage: {e}"));
    let fake = FakeSshTransport::with_results(Vec::new());
    let scripts = vec![
        one_tool_turn(
            1,
            "write",
            r#"{"file_path":"local_out.txt","content":"local-ok\n"}"#,
        ),
        text_turn("wrote locally"),
    ];
    let store = plain_store(
        &storage,
        &tmp.0,
        Arc::new(ScriptedToolEngine {
            scripts,
            next_call: AtomicUsize::new(0),
        }),
        &fake,
    );
    let cid = make_local_chat(&store, &local_dir).await;
    let errs = run_turn(&store, cid, "write locally").await;
    assert!(errs.is_empty(), "local control stream errors: {errs:?}");
    assert_eq!(
        fs::read_to_string(local_dir.join("local_out.txt")).unwrap_or_default(),
        "local-ok\n"
    );
    assert_eq!(
        fake.call_count(),
        0,
        "Local chat must not use SSH transport"
    );
}
