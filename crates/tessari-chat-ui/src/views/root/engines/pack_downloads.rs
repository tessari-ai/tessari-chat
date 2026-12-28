//! Pack downloads routed exclusively through the shared downloads manager and its modal,
//! with DB-backed active-pack persistence for automatic resume on restart.

use futures::StreamExt;

use crate::app::Message;
use crate::download_history::DownloadHistoryStatus;
use crate::model_packs::pending::{
    active_pack_ids_from_keys, find_engine_pack_by_download_key, find_engine_pack_by_id,
    pack_download_key,
};

use super::*;

impl RootView {
    pub(crate) fn is_pack_download_active(
        &self,
        spec: &crate::model_packs::EnginePackSpec,
    ) -> bool {
        self.download_tasks.contains_key(&pack_download_key(spec))
    }

    /// User-initiated pack download: routes through `state.downloads` + `download_tasks`
    /// and opens the Downloads modal popup. Progress lives only in the downloads manager.
    pub(crate) fn download_engine_pack(
        &mut self,
        spec: crate::model_packs::EnginePackSpec,
        is_basalt: bool,
        cx: &mut Context<Self>,
    ) {
        self.start_pack_download(spec, is_basalt, true, cx);
    }

    /// Resumes an interrupted pack row from the Downloads modal.
    pub(crate) fn resume_pack_download_by_key(&mut self, key: &str, cx: &mut Context<Self>) {
        if let Some((spec, is_basalt)) = find_engine_pack_by_download_key(key) {
            self.start_pack_download(spec, is_basalt, true, cx);
        }
    }

    /// On app startup: re-starts persisted active packs automatically (no modal popup).
    pub(crate) fn resume_pending_pack_downloads(&mut self, cx: &mut Context<Self>) {
        let store = self.store.clone();
        cx.spawn(async move |this, cx| {
            let ids = store.load_pending_pack_ids().await;
            for id in ids {
                if let Some((spec, is_basalt)) = find_engine_pack_by_id(&id) {
                    let _ = this.update(&mut *cx, |this, cx| {
                        this.start_pack_download(spec, is_basalt, false, cx);
                    });
                }
            }
        })
        .detach();
    }

    /// Persists currently running pack ids from `download_tasks` with monotonic revision.
    pub(crate) fn persist_active_packs(&mut self, cx: &mut Context<Self>) {
        let keys: Vec<String> = self.download_tasks.keys().cloned().collect();
        let ids = active_pack_ids_from_keys(&keys);
        self.pack_pending_rev = self.pack_pending_rev.saturating_add(1);
        let rev = self.pack_pending_rev;
        let store = self.store.clone();
        cx.spawn(async move |_this, _cx| {
            let _ = store.save_pending_pack_ids(ids, rev).await;
        })
        .detach();
    }

    pub(crate) fn forget_download_error(&mut self, key: &str) -> bool {
        self.download_errors.remove(key).is_some()
    }

    pub(crate) fn download_error_for(&self, key: &str) -> Option<&str> {
        self.download_errors.get(key).map(String::as_str)
    }

    fn start_pack_download(
        &mut self,
        spec: crate::model_packs::EnginePackSpec,
        is_basalt: bool,
        open_modal: bool,
        cx: &mut Context<Self>,
    ) {
        if !crate::model_packs::pack_download_allowed(is_basalt, std::env::consts::OS) {
            return;
        }
        if open_modal {
            self.state.show_downloads = true;
        }
        let key = pack_download_key(&spec);
        // Idempotent per pack: already running -> only surface modal, never duplicate task.
        if self.download_tasks.contains_key(&key) {
            cx.notify();
            return;
        }
        self.download_errors.remove(&key);
        self.dispatch(
            Message::DownloadStarted {
                key: key.clone(),
                file_name: spec.pack_id.clone(),
                engine: if is_basalt {
                    "Basalt".to_string()
                } else {
                    "qwen4_fast".to_string()
                },
            },
            cx,
        );
        self.dispatch(
            Message::DownloadTotal {
                key: key.clone(),
                total: spec.total_bytes(),
            },
            cx,
        );

        let repo_id = spec.repo_id.clone();
        let dest_subdir = spec.dest_subdir.clone();
        // Whole pack file list goes to one store stream backed by our Downloader pack engine.
        let files: Vec<(String, u64)> = spec
            .files
            .iter()
            .map(|f| (f.relative_path.clone(), f.size_bytes))
            .collect();
        let task_key = key.clone();
        let store = self.store.clone();
        let source_label = repo_id.clone();
        let dest_rel = dest_subdir.clone();
        let task = cx.spawn(async move |this, cx| {
            let mut stream = store.download_engine_pack(&repo_id, files, dest_subdir);
            let mut finished = false;
            let mut failure: Option<String> = None;
            while let Some(ev) = stream.next().await {
                let message = match ev {
                    Ok(DownloadEvent::Total { total }) => Message::DownloadTotal {
                        key: task_key.clone(),
                        total,
                    },
                    Ok(DownloadEvent::Progress { downloaded }) => Message::DownloadProgress {
                        key: task_key.clone(),
                        downloaded,
                    },
                    Ok(DownloadEvent::Finished) => {
                        finished = true;
                        Message::DownloadFinished {
                            key: task_key.clone(),
                        }
                    }
                    Err(error) => {
                        failure = Some(error);
                        break;
                    }
                };
                let is_done_msg = matches!(message, Message::DownloadFinished { .. });
                let _ = this.update(&mut *cx, |this, cx| this.dispatch(message, cx));
                if is_done_msg {
                    break;
                }
            }
            let _ = this.update(&mut *cx, |this, cx| {
                this.download_tasks.remove(&task_key);
                let dest = this.default_dest_for_download(&dest_rel);
                if !finished {
                    this.download_errors.insert(
                        task_key.clone(),
                        failure.unwrap_or_else(|| "Download stopped before finishing".to_string()),
                    );
                    this.record_download_history(
                        &task_key,
                        DownloadHistoryStatus::Failed,
                        &source_label,
                        &dest,
                        cx,
                    );
                    cx.notify();
                } else {
                    this.record_download_history(
                        &task_key,
                        DownloadHistoryStatus::Completed,
                        &source_label,
                        &dest,
                        cx,
                    );
                }
                this.persist_active_packs(cx);
                if finished {
                    this.reload_models(cx);
                }
            });
        });
        self.download_tasks.insert(key, task);
        self.persist_active_packs(cx);
        cx.notify();
    }
}
