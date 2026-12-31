//! Test-only wrapper store holding local task KV and save log for C14 window tests (`C14`).
//! Wraps `FakeStore` so guarded `views/test_store.rs` stays byte-identical at 499 lines.

use std::collections::HashMap;
use std::sync::Mutex;

use tessari_chat_core::chats::Chat;
use tessari_chat_types::ChatId;

use super::super::test_store::FakeStore;
use crate::app::TaskItem;

pub(super) struct TasklistStore {
    pub(super) inner: FakeStore,
    pub(super) test_tasks_kv: Mutex<HashMap<ChatId, (u64, Vec<TaskItem>)>>,
    pub(super) task_saves: Mutex<Vec<(ChatId, usize)>>,
}

impl TasklistStore {
    pub(super) fn new(chat: Chat, initial_tasks: Vec<TaskItem>) -> Self {
        let mut kv = HashMap::new();
        kv.insert(chat.id(), (1, initial_tasks));
        Self {
            inner: FakeStore::with_chat_and_skills(chat, Vec::new()),
            test_tasks_kv: Mutex::new(kv),
            task_saves: Mutex::new(Vec::new()),
        }
    }

    pub(super) fn stream_calls(&self) -> usize {
        self.inner
            .stream_reply_count
            .lock()
            .map(|n| *n)
            .unwrap_or(0)
    }

    pub(super) fn saves(&self) -> Vec<(ChatId, usize)> {
        self.task_saves
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default()
    }

    pub(super) fn stored_tasks(&self, cid: ChatId) -> Vec<TaskItem> {
        self.test_tasks_kv
            .lock()
            .ok()
            .and_then(|m| m.get(&cid).map(|(_, t)| t.clone()))
            .unwrap_or_default()
    }

    pub(super) fn set_tasks_direct(&self, cid: ChatId, tasks: Vec<TaskItem>) {
        if let Ok(mut kv) = self.test_tasks_kv.lock() {
            let cur_rev = kv.get(&cid).map(|(r, _)| *r).unwrap_or(0);
            kv.insert(cid, (cur_rev.saturating_add(10), tasks));
        }
    }
}
