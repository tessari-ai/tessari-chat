//! Pure unit tests for `C06` active coding-chat LSP root union, exclusion and request builder.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use tessari_chat_core::chats::ChatMode;
use tessari_chat_ui::{AppSettings, ComposerMode};

use super::diagnostics::settings_to_request;
use super::roots::{is_lsp_coding_chat, ActiveLspHandle};

fn bset(items: &[PathBuf]) -> BTreeSet<PathBuf> {
    items.iter().cloned().collect()
}

fn canon(p: &Path) -> PathBuf {
    std::fs::canonicalize(p).unwrap_or_else(|e| panic!("canonicalize {}: {e}", p.display()))
}

fn make_dirs(tag: &str, names: &[&str]) -> (PathBuf, Vec<PathBuf>) {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let base =
        std::env::temp_dir().join(format!("sg04-roots-{tag}-{}-{nanos}", std::process::id()));
    let mut out = Vec::new();
    for n in names {
        let d = base.join(n);
        std::fs::create_dir_all(&d).expect("create test root dir");
        out.push(canon(&d));
    }
    (base, out)
}

#[test]
fn lsp_roots_union_trusted_and_active_coding_workdirs_and_removes_inactive() {
    let (base, dirs) = make_dirs("union", &["trusted", "a", "b"]);
    let (trusted, work_a, work_b) = (dirs[0].clone(), dirs[1].clone(), dirs[2].clone());
    let persisted = vec![trusted.clone()];
    let handle = ActiveLspHandle::new();

    assert_eq!(
        bset(&handle.effective_roots(&persisted)),
        bset(&persisted),
        "initial effective LSP roots must equal persisted trusted set"
    );

    handle.chat_started("c1", ChatMode::Coding, ComposerMode::Auto, false, &work_a);
    let expected_one = bset(&[trusted.clone(), work_a.clone()]);
    assert_eq!(
        bset(&handle.effective_roots(&persisted)),
        expected_one,
        "lsp_roots union must equal expected trusted plus active coding workdir: {:?}",
        handle.effective_roots(&persisted)
    );

    handle.chat_started(
        "c2",
        ChatMode::Coding,
        ComposerMode::AskFirst,
        false,
        &work_b,
    );
    handle.chat_started("c3", ChatMode::Coding, ComposerMode::Auto, false, &work_a);
    let expected_both = bset(&[trusted.clone(), work_a.clone(), work_b.clone()]);
    assert_eq!(
        bset(&handle.effective_roots(&persisted)),
        expected_both,
        "lsp_roots union must equal expected with two distinct active roots"
    );

    handle.chat_stopped("c1");
    assert_eq!(
        bset(&handle.effective_roots(&persisted)),
        expected_both,
        "shared active root must remain while another active chat uses it"
    );

    handle.chat_stopped("c3");
    let expected_b_only = bset(&[trusted.clone(), work_b.clone()]);
    assert_eq!(
        bset(&handle.effective_roots(&persisted)),
        expected_b_only,
        "stopping last active user of root must remove inactive root from LSP set"
    );

    handle.chat_started("c4", ChatMode::Coding, ComposerMode::Auto, false, &trusted);
    handle.chat_stopped("c4");
    assert!(
        handle.effective_roots(&persisted).contains(&trusted),
        "persisted trusted root must never be removed by chat stop"
    );
    assert_eq!(bset(&handle.effective_roots(&persisted)), expected_b_only);

    let g = super::roots::enter_turn_lsp_roots(
        &handle,
        "c-guard",
        ChatMode::Coding,
        ComposerMode::Auto,
        false,
        &work_a,
    );
    assert!(
        handle.active_roots().contains(&work_a),
        "RAII guard registration must add active coding root"
    );
    drop(g);
    assert!(
        !handle.active_roots().contains(&work_a),
        "dropping turn guard must remove active coding root"
    );

    handle.chat_stopped("c2");
    assert_eq!(
        bset(&handle.effective_roots(&persisted)),
        bset(&persisted),
        "after all active coding chats stop only persisted trusted roots remain"
    );
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn lsp_roots_exclude_non_coding_chats() {
    let (base, dirs) = make_dirs("noncoding", &["trusted", "chatwd"]);
    let trusted = dirs[0].clone();
    let chat_wd = dirs[1].clone();
    let persisted = vec![trusted.clone()];
    let handle = ActiveLspHandle::new();

    let rejected = [
        (ChatMode::Chat, ComposerMode::Auto, false),
        (ChatMode::Chat, ComposerMode::AskFirst, false),
        (ChatMode::Coding, ComposerMode::ChatOnly, false),
        (ChatMode::Chat, ComposerMode::ChatOnly, false),
        (ChatMode::Coding, ComposerMode::Auto, true),
    ];
    for (idx, (cm, comp, remote)) in rejected.iter().copied().enumerate() {
        assert!(
            !is_lsp_coding_chat(cm, comp, remote),
            "is_lsp_coding_chat must reject non-coding/ChatOnly/remote case #{idx}"
        );
        let key = format!("nc-{idx}");
        handle.chat_started(&key, cm, comp, remote, &chat_wd);
        assert_eq!(
            bset(&handle.effective_roots(&persisted)),
            bset(&persisted),
            "non-coding chat must add 0 roots to LSP effective set (case #{idx})"
        );
        assert!(
            handle.active_roots().is_empty(),
            "non-coding chat must leave active_roots empty (case #{idx})"
        );
    }

    handle.chat_started(
        "switcher",
        ChatMode::Coding,
        ComposerMode::Auto,
        false,
        &chat_wd,
    );
    assert_eq!(handle.active_roots(), vec![chat_wd.clone()]);
    handle.chat_started(
        "switcher",
        ChatMode::Chat,
        ComposerMode::Auto,
        false,
        &chat_wd,
    );
    assert!(
        handle.active_roots().is_empty(),
        "chat switching from Coding to Chat must clear its previously active root"
    );

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn settings_to_request_union_and_non_coding_gate() {
    let (base, dirs) = make_dirs("reqgate", &["persisted", "active1", "active2", "work"]);
    let (persisted_root, a1, a2, work) = (
        dirs[0].clone(),
        dirs[1].clone(),
        dirs[2].clone(),
        dirs[3].clone(),
    );
    let mut s = AppSettings::default();
    s.lsp_diagnostics.enabled = true;
    s.lsp_diagnostics.trusted_roots = vec![persisted_root.to_string_lossy().into_owned()];
    let file_arg = work.join("src/main.rs").to_string_lossy().into_owned();
    let args_json = serde_json::json!({ "file_path": file_arg }).to_string();

    let req = settings_to_request(
        "write",
        &args_json,
        false,
        false,
        Some(&work),
        &s,
        &[a1.clone(), a2.clone(), persisted_root.clone()],
        true,
    )
    .expect("enabled coding local request with active roots must build");
    assert_eq!(
        bset(&req.trusted_roots),
        bset(&[persisted_root.clone(), a1, a2]),
        "settings_to_request must include active roots in trusted_roots union: {:?}",
        req.trusted_roots
    );
    assert_eq!(
        req.trusted_roots.len(),
        3,
        "settings_to_request must deduplicate overlapping trusted and active roots"
    );

    assert!(
        settings_to_request(
            "write",
            &args_json,
            false,
            false,
            Some(&work),
            &s,
            &[],
            false
        )
        .is_none(),
        "settings_to_request must return None for non-coding chat even when LSP enabled"
    );

    s.lsp_diagnostics.enabled = false;
    assert!(
        settings_to_request(
            "write",
            &args_json,
            false,
            false,
            Some(&work),
            &s,
            &[dirs[1].clone()],
            true,
        )
        .is_none(),
        "R-012 opt-in must still refuse request when enabled=false"
    );
    let _ = std::fs::remove_dir_all(&base);
}
