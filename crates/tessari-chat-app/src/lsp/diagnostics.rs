//! Post-edit LSP diagnostics glue and user-click LSP server install bridge (app layer).

use std::collections::HashSet;
use std::path::{Path, PathBuf};

use serde::Deserialize;
use tessari_chat_infrastructure::lsp::{
    BinaryOverrides, CheckStatus, LspPool, PostEditCheckOutcome, PostEditCheckRequest,
};
use tessari_chat_ui::{AppSettings, LspDiagnosticsSettings};

use super::roots::merge_lsp_roots;

#[derive(Debug, Deserialize)]
struct ToolPathArgs {
    file_path: Option<String>,
}

/// Pure extractor for completed `write`/`edit` tools only (remote gate lives in `settings_to_request`).
pub(crate) fn extract_post_edit_target(
    name: &str,
    arguments: &str,
    failed: bool,
) -> Option<PathBuf> {
    if failed || (name != "write" && name != "edit") {
        return None;
    }
    let parsed: ToolPathArgs = serde_json::from_str(arguments).ok()?;
    let path = parsed.file_path?;
    if path.trim().is_empty() {
        return None;
    }
    Some(PathBuf::from(path))
}

/// Pure request builder applying `enabled` and local-only (`!is_remote`) once (no duplicate gate inside).
#[expect(
    clippy::too_many_arguments,
    reason = "8-argument signature pinned by lsp/tests.rs and rootstest.rs call contracts; delegates directly to PostEditCheckRequest fields"
)]
pub(crate) fn settings_to_request(
    name: &str,
    arguments: &str,
    failed: bool,
    is_remote: bool,
    working_dir: Option<&Path>,
    settings: &AppSettings,
    extra_trusted_roots: &[PathBuf],
    is_coding_chat: bool,
) -> Option<PostEditCheckRequest> {
    if !settings.lsp_diagnostics.enabled || is_remote || !is_coding_chat {
        return None;
    }
    let target = extract_post_edit_target(name, arguments, failed)?;
    let root = working_dir?.to_path_buf();
    Some(PostEditCheckRequest {
        enabled: settings.lsp_diagnostics.enabled,
        remote: is_remote,
        workspace_root: root,
        file_path: target,
        trusted_roots: {
            let persisted: Vec<PathBuf> = settings
                .lsp_diagnostics
                .trusted_roots
                .iter()
                .map(PathBuf::from)
                .collect();
            merge_lsp_roots(&persisted, extra_trusted_roots)
        },
        overrides: overrides_from_lsp_settings(&settings.lsp_diagnostics),
    })
}

/// Pure per-turn status notice dedupe rule; issue notices (`Ready`/`Stale`) always emit.
pub(crate) fn should_emit_notice(
    outcome: &PostEditCheckOutcome,
    notified_statuses: &mut HashSet<String>,
) -> bool {
    let notice = outcome.notice.as_deref().unwrap_or("");
    if notice.is_empty() {
        return false;
    }
    match outcome.status {
        CheckStatus::NotInstalled | CheckStatus::PendingTimeout => {
            let label = notice
                .split('(')
                .nth(1)
                .and_then(|rest| rest.split(',').next())
                .unwrap_or("");
            let key = format!("{:?}:{label}", outcome.status);
            notified_statuses.insert(key)
        }
        _ => true,
    }
}

pub(crate) fn overrides_from_lsp_settings(s: &LspDiagnosticsSettings) -> BinaryOverrides {
    BinaryOverrides {
        rust: s.rust_analyzer_path.clone(),
        typescript: s.ts_server_path.clone(),
        python: s.pyright_path.clone(),
    }
}

/// Bundled tool-call context for a post-edit LSP check (keeps signature within <=7 args).
#[derive(Debug, Clone, Copy)]
pub(crate) struct PostEditToolCall<'a> {
    pub(crate) name: &'a str,
    pub(crate) arguments: &'a str,
    pub(crate) failed: bool,
    pub(crate) is_remote: bool,
    pub(crate) working_dir: Option<&'a Path>,
    pub(crate) active_lsp_roots: &'a [PathBuf],
    pub(crate) is_coding_chat: bool,
}

/// Runs one non-blocking post-edit LSP check and appends a notice to `pending_notices` when due.
pub(crate) async fn maybe_run_post_edit_lsp_check(
    pool: &LspPool,
    call: PostEditToolCall<'_>,
    settings: &AppSettings,
    pending_notices: &mut Vec<String>,
    notified_statuses: &mut HashSet<String>,
) {
    let Some(req) = settings_to_request(
        call.name,
        call.arguments,
        call.failed,
        call.is_remote,
        call.working_dir,
        settings,
        call.active_lsp_roots,
        call.is_coding_chat,
    ) else {
        return;
    };
    let outcome = pool.check_after_edit(&req).await;
    if should_emit_notice(&outcome, notified_statuses) {
        if let Some(notice) = outcome.notice {
            pending_notices.push(notice);
        }
    }
}
