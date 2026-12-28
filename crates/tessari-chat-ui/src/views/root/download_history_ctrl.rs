//! RootView controller methods for DB-backed download history and confirmation delete.

use crate::app::{now_millis, Message};
use crate::download_history::{
    prepend_history_entry, remove_history_entry, DownloadHistoryEntry, DownloadHistoryStatus,
};

use super::*;

impl RootView {
    pub(crate) fn reload_download_history(&mut self, cx: &mut Context<Self>) {
        let store = self.store.clone();
        cx.spawn(async move |this, cx| {
            let entries = store.load_download_history().await;
            let root_label = store.models_root_display().await;
            let _ = this.update(&mut *cx, |this, cx| {
                this.models_root_cache = root_label;
                this.dispatch(Message::DownloadHistoryLoaded(entries), cx);
            });
        })
        .detach();
    }

    fn persist_history_snapshot(
        &mut self,
        entries: Vec<DownloadHistoryEntry>,
        cx: &mut Context<Self>,
    ) {
        self.history_write_rev = self.history_write_rev.saturating_add(1);
        let rev = self.history_write_rev;
        let store = self.store.clone();
        cx.spawn(async move |_this, _cx| {
            let _ = store.save_download_history(entries, rev).await;
        })
        .detach();
    }

    /// Records one terminal download outcome into state and into the DB history table.
    pub(crate) fn record_download_history(
        &mut self,
        key: &str,
        status: DownloadHistoryStatus,
        source_label: &str,
        dest_label: &str,
        cx: &mut Context<Self>,
    ) {
        let row = self.state.downloads.iter().find(|d| d.key == key);
        let (title, engine, downloaded, total, started) = match row {
            Some(d) => (
                d.file_name.clone(),
                d.engine.clone(),
                d.downloaded,
                d.total.unwrap_or(d.downloaded),
                d.started_millis,
            ),
            None => (key.to_string(), String::new(), 0, 0, now_millis()),
        };
        let now = now_millis();
        self.history_id_seq = self.history_id_seq.wrapping_add(1);
        let dest = if dest_label.trim().is_empty() {
            self.models_root_cache.clone()
        } else {
            dest_label.to_string()
        };
        let entry = DownloadHistoryEntry {
            id: format!("dlh-{now}-{}", self.history_id_seq),
            key: key.to_string(),
            title,
            engine,
            source: source_label.to_string(),
            dest_path: dest,
            status,
            downloaded_bytes: if status == DownloadHistoryStatus::Completed {
                total.max(downloaded)
            } else {
                downloaded
            },
            total_bytes: total.max(downloaded),
            started_at_ms: started,
            finished_at_ms: now,
        };
        let next = prepend_history_entry(&self.state.download_history, entry);
        self.dispatch(Message::DownloadHistoryLoaded(next.clone()), cx);
        self.persist_history_snapshot(next, cx);
    }

    pub(crate) fn delete_download_history_entry(&mut self, id: &str, cx: &mut Context<Self>) {
        let next = remove_history_entry(&self.state.download_history, id);
        self.dispatch(Message::DownloadHistoryLoaded(next.clone()), cx);
        self.persist_history_snapshot(next, cx);
    }

    pub(crate) fn default_dest_for_download(&self, dest_subdir_or_file: &str) -> String {
        let root = self.models_root_cache.trim_end_matches('/');
        if root.is_empty() {
            dest_subdir_or_file.to_string()
        } else if dest_subdir_or_file.is_empty() {
            root.to_string()
        } else {
            format!("{root}/{dest_subdir_or_file}")
        }
    }
}
