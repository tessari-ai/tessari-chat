//! Queue persistence and live Tasks refresh hooks on `RootView` (W8e-2 `C31`/`C32`).

use tessari_chat_types::ChatId;

use crate::views::RootView;

impl RootView {
    /// Persists all dirty per-chat queue snapshots to store KV (monotonic revision protects order).
    pub fn flush_send_queue_persistence(&mut self, cx: &mut gpui::Context<Self>) {
        let snaps = self.send_queue.take_dirty_snapshots();
        if snaps.is_empty() {
            return;
        }
        let store = self.store.clone();
        cx.spawn(async move |_this, _cx| {
            for snap in snaps {
                let _ = store.save_send_queue_snapshot(snap).await;
            }
        })
        .detach();
    }

    /// Hydrates persisted queue for `chat_id` once per view lifetime in safe paused mode.
    pub fn hydrate_queue_for_chat(&mut self, chat_id: ChatId, cx: &mut gpui::Context<Self>) {
        if self.queue_hydrated_chats.contains(&chat_id) {
            return;
        }
        self.queue_hydrated_chats.insert(chat_id);
        let store = self.store.clone();
        cx.spawn(async move |this, cx| {
            if let Ok(Some(snap)) = store.load_send_queue_snapshot(chat_id).await {
                let _ = this.update(&mut *cx, |this, cx| {
                    let _ = this.send_queue.restore_snapshot(chat_id, snap);
                    cx.notify();
                });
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
