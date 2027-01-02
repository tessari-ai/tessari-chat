//! In-memory active coding-chat LSP workspace roots and trusted-root union (`C06`).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};

use tessari_chat_core::chats::ChatMode;
use tessari_chat_ui::ComposerMode;

/// True only for local coding chats (`ChatMode::Coding`, not `ChatOnly`, non-remote).
pub(crate) fn is_lsp_coding_chat(
    chat_mode: ChatMode,
    composer_mode: ComposerMode,
    is_remote: bool,
) -> bool {
    chat_mode == ChatMode::Coding && composer_mode != ComposerMode::ChatOnly && !is_remote
}

/// Union of persisted trusted roots and active coding roots (sorted, deduplicated).
pub(crate) fn merge_lsp_roots(
    persisted_trusted: &[PathBuf],
    active_roots: &[PathBuf],
) -> Vec<PathBuf> {
    let mut set = std::collections::BTreeSet::new();
    for p in persisted_trusted.iter().chain(active_roots.iter()) {
        let canon = std::fs::canonicalize(p).unwrap_or_else(|_| p.clone());
        set.insert(canon);
    }
    set.into_iter().collect()
}

/// In-memory map of active chat key to its working root (never persisted).
#[derive(Debug, Default)]
pub(crate) struct ActiveLspRoots {
    by_chat: BTreeMap<String, PathBuf>,
}

impl ActiveLspRoots {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn chat_started(
        &mut self,
        chat_key: &str,
        chat_mode: ChatMode,
        composer_mode: ComposerMode,
        is_remote: bool,
        working_dir: &Path,
    ) {
        if !is_lsp_coding_chat(chat_mode, composer_mode, is_remote) {
            self.by_chat.remove(chat_key);
            return;
        }
        let root = std::fs::canonicalize(working_dir).unwrap_or_else(|_| working_dir.to_path_buf());
        self.by_chat.insert(chat_key.to_string(), root);
    }

    pub(crate) fn chat_stopped(&mut self, chat_key: &str) {
        self.by_chat.remove(chat_key);
    }

    pub(crate) fn active_roots(&self) -> Vec<PathBuf> {
        merge_lsp_roots(&[], &self.by_chat.values().cloned().collect::<Vec<_>>())
    }
}

/// Thread-safe shared handle to active LSP root registry (short sync locks only).
#[derive(Clone)]
pub(crate) struct ActiveLspHandle {
    inner: Arc<Mutex<ActiveLspRoots>>,
}

impl ActiveLspHandle {
    pub(crate) fn new() -> Self {
        Self {
            inner: Arc::new(Mutex::new(ActiveLspRoots::new())),
        }
    }

    fn lock(&self) -> MutexGuard<'_, ActiveLspRoots> {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    pub(crate) fn chat_started(
        &self,
        chat_key: &str,
        chat_mode: ChatMode,
        composer_mode: ComposerMode,
        is_remote: bool,
        working_dir: &Path,
    ) {
        self.lock()
            .chat_started(chat_key, chat_mode, composer_mode, is_remote, working_dir);
    }

    pub(crate) fn chat_stopped(&self, chat_key: &str) {
        self.lock().chat_stopped(chat_key);
    }

    pub(crate) fn active_roots(&self) -> Vec<PathBuf> {
        self.lock().active_roots()
    }

    pub(crate) fn effective_roots(&self, persisted_trusted: &[PathBuf]) -> Vec<PathBuf> {
        merge_lsp_roots(persisted_trusted, &self.active_roots())
    }
}

/// RAII guard removing the chat's active root on every stream worker exit path.
pub(crate) struct ActiveLspTurnGuard {
    handle: ActiveLspHandle,
    registered_key: Option<String>,
}

impl Drop for ActiveLspTurnGuard {
    fn drop(&mut self) {
        if let Some(key) = self.registered_key.as_deref() {
            self.handle.chat_stopped(key);
        }
    }
}

/// Enters one stream turn's active LSP root scope; non-coding turns register nothing.
pub(crate) fn enter_turn_lsp_roots(
    handle: &ActiveLspHandle,
    chat_key: &str,
    chat_mode: ChatMode,
    composer_mode: ComposerMode,
    is_remote: bool,
    working_dir: &Path,
) -> ActiveLspTurnGuard {
    let eligible = is_lsp_coding_chat(chat_mode, composer_mode, is_remote);
    handle.chat_started(chat_key, chat_mode, composer_mode, is_remote, working_dir);
    ActiveLspTurnGuard {
        handle: handle.clone(),
        registered_key: if eligible {
            Some(chat_key.to_string())
        } else {
            None
        },
    }
}
