//! Test-only scripted pack stream logic and inherent helpers for `PackScriptStore`.

use std::collections::VecDeque;
use std::pin::Pin;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};

use futures::stream::BoxStream;
use futures::{Stream, StreamExt};

use super::pack_test_store::PackScriptStore;
use crate::download_history::DownloadHistoryEntry;
use crate::views::root::DownloadEvent;

pub(crate) type Res<T> = std::result::Result<T, String>;

pub(crate) struct PackScript {
    pub(crate) events: Vec<Res<DownloadEvent>>,
    pub(crate) hang_after: bool,
}

struct DropTrackedStream {
    inner: Pin<Box<dyn Stream<Item = Res<DownloadEvent>> + Send>>,
    drops: Arc<AtomicUsize>,
}

impl Stream for DropTrackedStream {
    type Item = Res<DownloadEvent>;
    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.inner.as_mut().poll_next(cx)
    }
}

impl Drop for DropTrackedStream {
    fn drop(&mut self) {
        self.drops.fetch_add(1, Ordering::SeqCst);
    }
}

impl PackScriptStore {
    pub(crate) fn new() -> Self {
        Self {
            inner: crate::views::test_store::FakeStore::default(),
            scripts: Mutex::new(VecDeque::new()),
            pack_calls: AtomicUsize::new(0),
            saved_packs: Mutex::new(Vec::new()),
            pending_ids: Mutex::new(Vec::new()),
            stream_drops: Arc::new(AtomicUsize::new(0)),
            last_pack_files: Mutex::new(Vec::new()),
            history_entries: Mutex::new(Vec::new()),
            saved_history: Mutex::new(Vec::new()),
        }
    }

    pub(crate) fn push_script(&self, events: Vec<Res<DownloadEvent>>, hang_after: bool) {
        if let Ok(mut q) = self.scripts.lock() {
            q.push_back(PackScript { events, hang_after });
        }
    }

    pub(crate) fn seed_history(&self, entries: Vec<DownloadHistoryEntry>) {
        if let Ok(mut h) = self.history_entries.lock() {
            *h = entries;
        }
    }

    pub(crate) fn db_history(&self) -> Vec<DownloadHistoryEntry> {
        self.history_entries
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default()
    }

    pub(crate) fn pack_stream_inner(
        &self,
        files: Vec<(String, u64)>,
    ) -> BoxStream<'static, Res<DownloadEvent>> {
        self.pack_calls.fetch_add(1, Ordering::SeqCst);
        if let Ok(mut l) = self.last_pack_files.lock() {
            l.push(files);
        }
        let script = self.scripts.lock().ok().and_then(|mut q| q.pop_front());
        match script {
            Some(sc) => {
                let base = futures::stream::iter(sc.events);
                let tail: BoxStream<'static, Res<DownloadEvent>> = if sc.hang_after {
                    futures::stream::pending().boxed()
                } else {
                    futures::stream::empty().boxed()
                };
                DropTrackedStream {
                    inner: Box::pin(base.chain(tail)),
                    drops: Arc::clone(&self.stream_drops),
                }
                .boxed()
            }
            None => {
                futures::stream::once(async { Err("no scripted pack download left".to_string()) })
                    .boxed()
            }
        }
    }

    pub(crate) fn save_packs_inner(&self, pack_ids: Vec<String>) -> Res<()> {
        if let Ok(mut log) = self.saved_packs.lock() {
            log.push(pack_ids.clone());
        }
        if let Ok(mut cur) = self.pending_ids.lock() {
            *cur = pack_ids;
        }
        Ok(())
    }

    pub(crate) fn save_history_inner(&self, entries: Vec<DownloadHistoryEntry>) -> Res<()> {
        if let Ok(mut log) = self.saved_history.lock() {
            log.push(entries.clone());
        }
        if let Ok(mut cur) = self.history_entries.lock() {
            *cur = entries;
        }
        Ok(())
    }
}
