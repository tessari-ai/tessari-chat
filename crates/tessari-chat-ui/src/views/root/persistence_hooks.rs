//! Queue persistence and live Tasks refresh hooks on `RootView` (W8e-2 `C31`/`C32`).

use tessari_chat_types::ChatId;

use crate::views::RootView;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum QueueSyncReq {
    Hydrate(ChatId, u64),
    Save,
}

impl RootView {
    /// Enqueues queue persistence into ONE sequential FIFO worker (no concurrent out-of-order writers).
    pub fn flush_send_queue_persistence(&mut self, cx: &mut gpui::Context<Self>) {
        if self.send_queue.has_dirty_snapshots() {
            self.enqueue_queue_save_op();
        }
        self.pump_queue_sync(cx);
    }

    fn enqueue_queue_save_op(&mut self) {
        if !self
            .queue_sync_reqs
            .iter()
            .any(|r| matches!(r, QueueSyncReq::Save))
        {
            self.queue_sync_reqs.push_back(QueueSyncReq::Save);
        }
    }

    /// Hydrates persisted queue once per view lifetime, strictly ordered before subsequent saves.
    pub fn hydrate_queue_for_chat(&mut self, chat_id: ChatId, cx: &mut gpui::Context<Self>) {
        if self.queue_hydrated_chats.contains(&chat_id) {
            return;
        }
        self.queue_hydrated_chats.insert(chat_id);
        let epoch = self.send_queue.local_epoch(chat_id);
        self.queue_sync_reqs
            .push_back(QueueSyncReq::Hydrate(chat_id, epoch));
        self.pump_queue_sync(cx);
    }

    fn pump_queue_sync(&mut self, cx: &mut gpui::Context<Self>) {
        if self.queue_sync_running || self.queue_sync_reqs.is_empty() {
            return;
        }
        self.queue_sync_running = true;
        let store = self.store.clone();
        cx.spawn(async move |this, cx| {
            loop {
                let next_op = this.update(&mut *cx, |this, _cx| {
                    match this.queue_sync_reqs.pop_front() {
                        Some(op) => Some(op),
                        None => {
                            this.queue_sync_running = false;
                            None
                        }
                    }
                });
                let Ok(Some(op)) = next_op else {
                    break;
                };
                match op {
                    QueueSyncReq::Hydrate(chat_id, epoch) => {
                        let loaded = store.load_send_queue_snapshot(chat_id).await;
                        let _ = this.update(&mut *cx, |this, cx| {
                            match loaded {
                                Ok(Some(snap)) => {
                                    if !matches!(
                                        this.send_queue.apply_hydrated_snapshot(
                                            chat_id, snap, epoch
                                        ),
                                        Ok(true)
                                    ) {
                                        this.send_queue.mark_for_sync(chat_id);
                                    }
                                }
                                Ok(None) => {}
                                Err(err) => {
                                    eprintln!(
                                        "queue snapshot hydrate failed for {chat_id}: {err}"
                                    );
                                }
                            }
                            if this.send_queue.has_dirty_snapshots() {
                                this.enqueue_queue_save_op();
                            }
                            cx.notify();
                        });
                    }
                    QueueSyncReq::Save => {
                        let mut retries = 0usize;
                        loop {
                            let next = this.update(&mut *cx, |this, _cx| {
                                this.send_queue.take_next_dirty_snapshot()
                            });
                            let (cid, snap) = match next {
                                Ok(Some(pair)) => pair,
                                _ => break,
                            };
                            let sent_rev = snap.revision;
                            match store.save_send_queue_snapshot(snap).await {
                                Ok(effective_rev) if effective_rev > sent_rev => {
                                    retries = retries.saturating_add(1);
                                    if retries > 4 {
                                        eprintln!(
                                            "queue snapshot save still rejected for {cid} at rev {sent_rev} (store rev {effective_rev})"
                                        );
                                        break;
                                    }
                                    let _ = this.update(&mut *cx, |this, _cx| {
                                        this.send_queue
                                            .bump_revision_floor(cid, effective_rev);
                                        this.send_queue.mark_for_sync(cid);
                                    });
                                }
                                Ok(_) => {
                                    retries = 0;
                                }
                                Err(err) => {
                                    eprintln!("queue snapshot save failed for {cid}: {err}");
                                    break;
                                }
                            }
                        }
                    }
                }
            }
        })
        .detach();
    }

    /// Periodic Tasks refresh tick guarded by current chat identity.
    pub fn on_periodic_tasks_tick(
        &mut self,
        tick_chat: Option<ChatId>,
        cx: &mut gpui::Context<Self>,
    ) {
        if tick_chat.is_none() || tick_chat != self.state.current {
            return;
        }
        if let Some(cid) = self.state.current {
            self.reload_chat_tasks_for_chat(cid, cx);
        }
    }

    /// Starts single 4-second background Tasks refresh loop (idempotent per RootView).
    pub fn start_periodic_tasks_timer(&mut self, cx: &mut gpui::Context<Self>) {
        if self.tasks_timer_started {
            return;
        }
        self.tasks_timer_started = true;
        cx.spawn(async move |this, cx| loop {
            cx.background_executor()
                .timer(std::time::Duration::from_secs(4))
                .await;
            let alive = this.update(&mut *cx, |this, cx| {
                let cur = this.state.current;
                this.on_periodic_tasks_tick(cur, cx);
            });
            if alive.is_err() {
                break;
            }
        })
        .detach();
    }
}
