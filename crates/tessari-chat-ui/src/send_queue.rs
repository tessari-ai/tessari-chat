//! Pure per-`ChatId` FIFO send queue and popover action state machine.

use std::collections::{BTreeMap, VecDeque};

use tessari_chat_types::ChatId;

/// One queued composer submission with stable identity.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QueuedItem {
    /// Monotonic item id within this `SendQueue` instance.
    pub id: u64,
    /// Chat this item belongs to; drain always targets this chat.
    pub chat_id: ChatId,
    /// Message text to send through `stream_reply`.
    pub text: String,
    /// Attachment paths captured at enqueue time.
    pub attachments: Vec<String>,
    /// Optional skill instructions captured for a `/skill args` send.
    pub skill: Option<(String, String)>,
    /// True when this queue item compacts chat history instead of starting a model turn.
    pub compact: bool,
    /// Raw typed `/command args` string for slash command items; None for plain text.
    pub raw_command: Option<String>,
}

impl QueuedItem {
    /// Whether this item is a slash command rather than a plain text message.
    pub fn is_slash_command(&self) -> bool {
        self.compact || self.raw_command.is_some() || self.skill.is_some()
    }

    /// Text shown in queue rows and chat user bubbles.
    pub fn display_text(&self) -> &str {
        self.raw_command.as_deref().unwrap_or(&self.text)
    }
}

/// One persisted pending queue item (plain serde payload for KV persistence).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct QueueItemSnapshot {
    pub id: u64,
    pub chat_id: String,
    pub text: String,
    pub attachments: Vec<String>,
    pub skill: Option<(String, String)>,
    pub compact: bool,
    pub raw_command: Option<String>,
}

/// Per-chat persisted queue snapshot with monotonic revision (strict own-chat scope).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct QueueChatSnapshot {
    pub chat_id: String,
    pub revision: u64,
    pub items: Vec<QueueItemSnapshot>,
}

/// Per-chat auto-drain policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DrainMode {
    /// Drain all remaining items in FIFO order on turn completion.
    Auto,
    /// Do not auto-drain until an explicit send action resumes it.
    Paused,
    /// Dispatch at most N more items, then hold remaining tail queued.
    Batch(usize),
}

/// Side-effect-free intent emitted by queue transitions for `RootView` to execute.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum QueueEffect {
    /// Dispatch this item immediately through the real reply path.
    Start(QueuedItem),
    /// Cancel the currently running turn via `ChatStore::cancel_reply`.
    CancelActive,
}

/// Queue item or panel action kind for accessible labels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QueueActionKind {
    /// Send now action.
    SendNow,
    /// Send everything up to and including target action.
    SendUpTo,
    /// Send all action.
    SendAll,
    /// Delete item action.
    Delete,
    /// Edit item action.
    Edit,
    /// Collapse panel to pill action.
    Collapse,
    /// Expand pill to panel action.
    Expand,
}

fn item_to_snapshot(it: &QueuedItem) -> QueueItemSnapshot {
    QueueItemSnapshot {
        id: it.id,
        chat_id: it.chat_id.to_string(),
        text: it.text.clone(),
        attachments: it.attachments.clone(),
        skill: it.skill.clone(),
        compact: it.compact,
        raw_command: it.raw_command.clone(),
    }
}

struct ChatQueue {
    items: VecDeque<QueuedItem>,
    ready_now: Option<QueuedItem>,
    mode: DrainMode,
    revision: u64,
}

impl Default for ChatQueue {
    fn default() -> Self {
        Self {
            items: VecDeque::new(),
            ready_now: None,
            mode: DrainMode::Auto,
            revision: 0,
        }
    }
}

impl ChatQueue {
    fn normalize_empty(&mut self) {
        if self.items.is_empty() && self.ready_now.is_none() {
            self.mode = DrainMode::Auto;
        }
    }

    fn pop_text_first(&mut self) -> Option<QueuedItem> {
        match self.items.iter().position(|it| !it.is_slash_command()) {
            Some(pos) => self.items.remove(pos),
            None => self.items.pop_front(),
        }
    }

    fn next_start(&mut self) -> Option<QueuedItem> {
        if let Some(it) = self.ready_now.take() {
            self.normalize_empty();
            return Some(it);
        }
        match self.mode {
            DrainMode::Paused => None,
            DrainMode::Auto => {
                let it = self.pop_text_first();
                if it.is_none() {
                    self.mode = DrainMode::Auto;
                }
                it
            }
            DrainMode::Batch(n) => {
                if n == 0 {
                    self.mode = DrainMode::Paused;
                    return None;
                }
                let it = self.pop_text_first();
                if it.is_none() {
                    self.normalize_empty();
                    return None;
                }
                if n == 1 {
                    self.mode = DrainMode::Paused;
                } else {
                    self.mode = DrainMode::Batch(n.saturating_sub(1));
                }
                self.normalize_empty();
                it
            }
        }
    }
}

/// Pure in-memory per-chat send queue with loss accounting and collapse memory.
#[derive(Default)]
pub struct SendQueue {
    chats: BTreeMap<ChatId, ChatQueue>,
    terminal_locked: std::collections::BTreeSet<ChatId>,
    next_item_id: u64,
    collapsed: bool,
    enqueued_total: u64,
    last_saved_snaps: BTreeMap<ChatId, QueueChatSnapshot>,
    dispatched_total: u64,
    deleted_total: u64,
    local_epochs: BTreeMap<ChatId, u64>,
    force_sync: std::collections::BTreeSet<ChatId>,
}

impl SendQueue {
    /// Creates an empty queue with expanded popover state.
    pub fn new() -> Self {
        Self::default()
    }

    fn bump_epoch(&mut self, chat_id: ChatId) {
        let e = self.local_epochs.entry(chat_id).or_insert(0);
        *e = e.saturating_add(1);
    }

    /// Local mutation/activity epoch (never persisted; detects post-hydrate-start user activity).
    pub fn local_epoch(&self, chat_id: ChatId) -> u64 {
        self.local_epochs.get(&chat_id).copied().unwrap_or(0)
    }

    /// Records local turn/send activity on chat so an in-flight hydrate never injects stale items.
    pub fn note_chat_activity(&mut self, chat_id: ChatId) {
        self.bump_epoch(chat_id);
    }

    /// Appends an item to a chat's FIFO queue and returns its stable item id.
    /// Appends a `/compact` command item to a chat's FIFO queue.
    pub fn enqueue_compact(&mut self, chat_id: ChatId) -> u64 {
        self.enqueue_item(
            chat_id,
            "/compact".to_string(),
            Vec::new(),
            None,
            true,
            Some("/compact".to_string()),
        )
    }

    /// Appends a raw slash command item to a chat's queue.
    pub fn enqueue_command(
        &mut self,
        chat_id: ChatId,
        raw_command: String,
        attachments: Vec<String>,
    ) -> u64 {
        let text = raw_command.clone();
        self.enqueue_item(chat_id, text, attachments, None, false, Some(raw_command))
    }

    /// Edits a pending item's text in place without touching loss counters.
    pub fn edit_item(
        &mut self,
        chat_id: ChatId,
        item_id: u64,
        new_text: String,
    ) -> Result<(), String> {
        let trimmed = new_text.trim();
        if trimmed.is_empty() {
            return Err("Message text cannot be empty. Type a message or /command.".to_string());
        }
        let item = self
            .chats
            .get_mut(&chat_id)
            .and_then(|slot| slot.items.iter_mut().find(|it| it.id == item_id));
        let Some(item) = item else {
            return Err("This item is no longer in the queue.".to_string());
        };
        if item.is_slash_command() {
            if !trimmed.starts_with('/') {
                return Err("Command must start with '/' (for example /review src).".to_string());
            }
            item.text = trimmed.to_string();
            item.raw_command = Some(trimmed.to_string());
            item.compact = trimmed == "/compact";
            item.skill = None;
        } else {
            item.text = trimmed.to_string();
            item.raw_command = None;
        }
        self.bump_epoch(chat_id);
        Ok(())
    }

    /// Appends a text message item to a chat's FIFO queue.
    pub fn enqueue(
        &mut self,
        chat_id: ChatId,
        text: String,
        attachments: Vec<String>,
        skill: Option<(String, String)>,
    ) -> u64 {
        let raw_command = skill.as_ref().map(|(name, _)| format!("/{name}"));
        self.enqueue_item(chat_id, text, attachments, skill, false, raw_command)
    }

    fn enqueue_item(
        &mut self,
        chat_id: ChatId,
        text: String,
        attachments: Vec<String>,
        skill: Option<(String, String)>,
        compact: bool,
        raw_command: Option<String>,
    ) -> u64 {
        self.next_item_id = self.next_item_id.saturating_add(1);
        let id = self.next_item_id;
        let slot = self.chats.entry(chat_id).or_default();
        slot.items.push_back(QueuedItem {
            id,
            chat_id,
            text,
            attachments,
            skill,
            compact,
            raw_command,
        });
        self.enqueued_total = self.enqueued_total.saturating_add(1);
        self.bump_epoch(chat_id);
        id
    }

    /// Returns an ordered snapshot of pending items for a chat.
    pub fn items(&self, chat_id: ChatId) -> Vec<QueuedItem> {
        self.chats
            .get(&chat_id)
            .map(|slot| slot.items.iter().cloned().collect())
            .unwrap_or_default()
    }

    /// Number of visible pending items in a chat queue.
    pub fn len(&self, chat_id: ChatId) -> usize {
        self.chats.get(&chat_id).map(|s| s.items.len()).unwrap_or(0)
    }

    /// Whether a chat queue has no visible pending items.
    pub fn is_empty(&self, chat_id: ChatId) -> bool {
        self.len(chat_id) == 0
    }

    /// Current drain mode of a chat queue.
    pub fn mode(&self, chat_id: ChatId) -> DrainMode {
        self.chats
            .get(&chat_id)
            .map(|s| s.mode)
            .unwrap_or(DrainMode::Auto)
    }

    /// Item selected by `Send now` waiting for current turn quiescence.
    pub fn ready_now(&self, chat_id: ChatId) -> Option<QueuedItem> {
        self.chats.get(&chat_id).and_then(|s| s.ready_now.clone())
    }

    /// Whether the popover is manually collapsed to its pill in this session.
    pub fn collapsed(&self) -> bool {
        self.collapsed
    }

    /// Sets manual collapse state; enqueue never changes it.
    pub fn set_collapsed(&mut self, collapsed: bool) {
        self.collapsed = collapsed;
    }

    /// Applies `Send now` on item `item_id`.
    pub fn send_now(&mut self, chat_id: ChatId, item_id: u64, busy: bool) -> Vec<QueueEffect> {
        self.bump_epoch(chat_id);
        if self.terminal_locked.contains(&chat_id) {
            return Vec::new();
        }
        let Some(pos) = self.position_of(chat_id, item_id) else {
            return Vec::new();
        };
        if busy {
            let slot = self.chats.entry(chat_id).or_default();
            if let Some(cur) = slot.items.remove(pos) {
                if let Some(prev) = slot.ready_now.replace(cur) {
                    slot.items.push_front(prev);
                }
            }
            self.normalize(chat_id);
            vec![QueueEffect::CancelActive]
        } else {
            let it = self
                .chats
                .get_mut(&chat_id)
                .and_then(|s| s.items.remove(pos));
            self.normalize(chat_id);
            match it {
                Some(it) => {
                    self.dispatched_total = self.dispatched_total.saturating_add(1);
                    vec![QueueEffect::Start(it)]
                }
                None => Vec::new(),
            }
        }
    }

    /// Applies `Send up to this` (head through target inclusive, in FIFO order).
    pub fn send_up_to(&mut self, chat_id: ChatId, item_id: u64, busy: bool) -> Vec<QueueEffect> {
        let Some(pos) = self.position_of(chat_id, item_id) else {
            return Vec::new();
        };
        self.bump_epoch(chat_id);
        let slot = self.chats.entry(chat_id).or_default();
        slot.mode = DrainMode::Batch(pos.saturating_add(1));
        self.kick_if_idle(chat_id, busy)
    }

    /// Applies `Send all` (resume full FIFO auto-drain).
    pub fn send_all(&mut self, chat_id: ChatId, busy: bool) -> Vec<QueueEffect> {
        self.bump_epoch(chat_id);
        self.chats.entry(chat_id).or_default().mode = DrainMode::Auto;
        self.kick_if_idle(chat_id, busy)
    }

    /// Explicit user Pause/Resume toggle on a chat queue.
    pub fn toggle_paused(&mut self, chat_id: ChatId, busy: bool) -> Vec<QueueEffect> {
        if self.terminal_locked.contains(&chat_id) {
            return Vec::new();
        }
        self.bump_epoch(chat_id);
        if self.mode(chat_id) == DrainMode::Paused {
            self.chats.entry(chat_id).or_default().mode = DrainMode::Auto;
            self.kick_if_idle(chat_id, busy)
        } else {
            self.chats.entry(chat_id).or_default().mode = DrainMode::Paused;
            Vec::new()
        }
    }

    /// Deletes only the specified item; returns whether it was present.
    pub fn delete(&mut self, chat_id: ChatId, item_id: u64) -> bool {
        let Some(pos) = self.position_of(chat_id, item_id) else {
            return false;
        };
        if let Some(slot) = self.chats.get_mut(&chat_id) {
            slot.items.remove(pos);
            self.normalize(chat_id);
            self.deleted_total = self.deleted_total.saturating_add(1);
            self.bump_epoch(chat_id);
            return true;
        }
        false
    }

    /// Explicit Stop pause: remaining queued items wait for a user action.
    pub fn pause_for_stop(&mut self, chat_id: ChatId) {
        self.bump_epoch(chat_id);
        let slot = self.chats.entry(chat_id).or_default();
        slot.mode = DrainMode::Paused;
        slot.normalize_empty();
    }

    /// Error pause: failed turn leaves remaining items visible without auto-firing.
    pub fn pause_for_error(&mut self, chat_id: ChatId) {
        self.pause_for_stop(chat_id);
    }

    /// Called at reply stream channel close (worker quiescence).
    /// `advance` is true on normal completion AND on a turn cancelled for `Send now`
    /// (`ready_now` still runs first); false only for explicit user Stop or stream error.
    pub fn on_turn_quiesced(
        &mut self,
        chat_id: ChatId,
        normal_completion: bool,
    ) -> Option<QueueEffect> {
        if self.terminal_locked.contains(&chat_id) {
            return None;
        }
        self.bump_epoch(chat_id);
        if !normal_completion {
            let slot = self.chats.entry(chat_id).or_default();
            slot.mode = DrainMode::Paused;
            slot.normalize_empty();
            slot.ready_now.as_ref()?;
        }
        let it = self.chats.get_mut(&chat_id).and_then(|s| s.next_start())?;
        self.dispatched_total = self.dispatched_total.saturating_add(1);
        Some(QueueEffect::Start(it))
    }

    /// Starts the next eligible item immediately if UI turn slot is free.
    pub fn kick_if_idle(&mut self, chat_id: ChatId, slot_busy: bool) -> Vec<QueueEffect> {
        if slot_busy || self.terminal_locked.contains(&chat_id) {
            return Vec::new();
        }
        match self.chats.get_mut(&chat_id).and_then(|s| s.next_start()) {
            Some(it) => {
                self.bump_epoch(chat_id);
                self.dispatched_total = self.dispatched_total.saturating_add(1);
                vec![QueueEffect::Start(it)]
            }
            None => Vec::new(),
        }
    }

    /// Explicit user send action resumes auto-drain after a `Paused` hold (doc on `DrainMode::Paused`).
    pub fn clear_all_for_chat(&mut self, chat_id: ChatId) -> usize {
        self.bump_epoch(chat_id);
        let mut removed = 0usize;
        if let Some(slot) = self.chats.get_mut(&chat_id) {
            removed = removed.saturating_add(slot.items.len());
            slot.items.clear();
            if slot.ready_now.take().is_some() {
                removed = removed.saturating_add(1);
            }
        }
        if removed > 0 {
            self.deleted_total = self
                .deleted_total
                .saturating_add(u64::try_from(removed).unwrap_or(u64::MAX));
            self.normalize(chat_id);
        }
        removed
    }

    pub fn set_terminal_locked(&mut self, chat_id: ChatId, locked: bool) {
        if locked {
            self.terminal_locked.insert(chat_id);
        } else {
            self.terminal_locked.remove(&chat_id);
        }
    }

    pub fn is_terminal_locked(&self, chat_id: ChatId) -> bool {
        self.terminal_locked.contains(&chat_id)
    }

    pub fn resume_after_explicit_send(&mut self, chat_id: ChatId) {
        self.bump_epoch(chat_id);
        let slot = self.chats.entry(chat_id).or_default();
        if slot.mode == DrainMode::Paused {
            slot.mode = DrainMode::Auto;
        }
    }

    /// Removes steered plain-text items (consumed by model step boundary), keeping loss accounting.
    pub fn remove_steered_texts(&mut self, chat_id: ChatId, texts: &[String]) -> usize {
        let mut removed = 0usize;
        if let Some(slot) = self.chats.get_mut(&chat_id) {
            for text in texts {
                let pos = slot
                    .items
                    .iter()
                    .position(|it| !it.is_slash_command() && it.text.as_str() == text.as_str());
                if let Some(pos) = pos {
                    slot.items.remove(pos);
                    removed = removed.saturating_add(1);
                }
            }
        }
        if removed > 0 {
            self.bump_epoch(chat_id);
            self.dispatched_total = self
                .dispatched_total
                .saturating_add(u64::try_from(removed).unwrap_or(u64::MAX));
            self.normalize(chat_id);
        }
        removed
    }

    /// Total items ever enqueued into the queue.
    /// Removes queued items by id for one chat without dispatch (counts as deleted).
    pub fn remove_items_by_id(&mut self, chat_id: ChatId, item_ids: &[u64]) -> usize {
        let mut removed = 0usize;
        if let Some(slot) = self.chats.get_mut(&chat_id) {
            let before = slot.items.len();
            slot.items.retain(|it| !item_ids.contains(&it.id));
            removed = removed.saturating_add(before.saturating_sub(slot.items.len()));
            if slot
                .ready_now
                .as_ref()
                .is_some_and(|it| item_ids.contains(&it.id))
            {
                slot.ready_now = None;
                removed = removed.saturating_add(1);
            }
            slot.normalize_empty();
        }
        if removed > 0 {
            self.bump_epoch(chat_id);
            self.deleted_total = self
                .deleted_total
                .saturating_add(u64::try_from(removed).unwrap_or(u64::MAX));
        }
        removed
    }

    /// Snapshot of currently pending items for persistence.
    pub fn snapshot_for_chat(&self, chat_id: ChatId) -> QueueChatSnapshot {
        let (revision, items) = match self.chats.get(&chat_id) {
            Some(slot) => {
                let mut items: Vec<QueueItemSnapshot> =
                    slot.items.iter().map(item_to_snapshot).collect();
                if let Some(rn) = &slot.ready_now {
                    items.push(item_to_snapshot(rn));
                }
                (slot.revision, items)
            }
            None => (0, Vec::new()),
        };
        QueueChatSnapshot {
            chat_id: chat_id.to_string(),
            revision,
            items,
        }
    }

    pub fn has_dirty_snapshots(&self) -> bool {
        if !self.force_sync.is_empty() {
            return true;
        }
        self.chats.keys().any(|cid| {
            let items = self.snapshot_for_chat(*cid).items;
            match self.last_saved_snaps.get(cid) {
                Some(prev) => prev.items != items,
                None => !items.is_empty(),
            }
        })
    }

    /// Takes snapshots for chats modified since last sync.
    pub fn take_dirty_snapshots(&mut self) -> Vec<QueueChatSnapshot> {
        let mut out = Vec::new();
        while let Some((_, snap)) = self.take_next_dirty_snapshot() {
            out.push(snap);
        }
        out
    }

    /// Pops one dirty chat snapshot in deterministic chat_id order (sequential persistence worker).
    pub(crate) fn take_next_dirty_snapshot(&mut self) -> Option<(ChatId, QueueChatSnapshot)> {
        let mut ids: Vec<ChatId> = self.chats.keys().copied().collect();
        for cid in self.last_saved_snaps.keys() {
            if !ids.contains(cid) {
                ids.push(*cid);
            }
        }
        ids.sort();
        for cid in ids {
            let forced = self.force_sync.contains(&cid);
            let current_items = self.snapshot_for_chat(cid).items;
            let changed = forced
                || match self.last_saved_snaps.get(&cid) {
                    Some(prev) => prev.items != current_items,
                    None => !current_items.is_empty(),
                };
            if changed {
                if let Some(slot) = self.chats.get_mut(&cid) {
                    slot.revision = slot.revision.saturating_add(1);
                }
                let out = self.snapshot_for_chat(cid);
                self.last_saved_snaps.insert(cid, out.clone());
                self.force_sync.remove(&cid);
                return Some((cid, out));
            }
        }
        None
    }

    /// Raises slot revision floor from store-reported persisted revision (never lowers).
    pub fn bump_revision_floor(&mut self, chat_id: ChatId, floor_rev: u64) {
        if let Some(slot) = self.chats.get_mut(&chat_id) {
            slot.revision = slot.revision.max(floor_rev);
        }
    }

    /// Forces current in-memory state to be written on next scan (heals stale DB snapshot).
    pub fn mark_for_sync(&mut self, chat_id: ChatId) {
        self.force_sync.insert(chat_id);
    }

    /// Restores a persisted snapshot into this chat queue in safe paused mode.
    pub fn restore_snapshot(
        &mut self,
        chat_id: ChatId,
        snapshot: QueueChatSnapshot,
    ) -> Result<usize, String> {
        if snapshot.chat_id != chat_id.to_string()
            || snapshot
                .items
                .iter()
                .any(|it| it.chat_id != snapshot.chat_id)
        {
            return Err("queue snapshot chat_id does not match target chat".to_string());
        }
        if let Some(slot) = self.chats.get(&chat_id) {
            let nonempty_mem = !slot.items.is_empty() || slot.ready_now.is_some();
            if nonempty_mem && slot.revision >= snapshot.revision {
                return Ok(0);
            }
        }
        let new_items: VecDeque<QueuedItem> = snapshot
            .items
            .iter()
            .map(|it| QueuedItem {
                id: it.id,
                chat_id,
                text: it.text.clone(),
                attachments: it.attachments.clone(),
                skill: it.skill.clone(),
                compact: it.compact,
                raw_command: it.raw_command.clone(),
            })
            .collect();
        let count = new_items.len();
        let max_id = snapshot.items.iter().map(|i| i.id).max().unwrap_or(0);
        if self.next_item_id <= max_id {
            self.next_item_id = max_id.saturating_add(1);
        }
        let slot = self.chats.entry(chat_id).or_default();
        slot.items = new_items;
        slot.ready_now = None;
        slot.mode = DrainMode::Paused;
        slot.revision = slot.revision.max(snapshot.revision);
        self.enqueued_total = self
            .enqueued_total
            .saturating_add(u64::try_from(count).unwrap_or(u64::MAX));
        let snap_now = self.snapshot_for_chat(chat_id);
        self.last_saved_snaps.insert(chat_id, snap_now);
        Ok(count)
    }

    /// Applies persisted snapshot ONLY when no local mutation/turn activity happened since hydrate began.
    pub fn apply_hydrated_snapshot(
        &mut self,
        chat_id: ChatId,
        snapshot: QueueChatSnapshot,
        start_epoch: u64,
    ) -> Result<bool, String> {
        if snapshot.chat_id != chat_id.to_string()
            || snapshot
                .items
                .iter()
                .any(|it| it.chat_id != snapshot.chat_id)
        {
            return Err("queue snapshot chat_id does not match target chat".to_string());
        }
        if self.local_epoch(chat_id) != start_epoch {
            self.mark_for_sync(chat_id);
            return Ok(false);
        }
        self.restore_snapshot(chat_id, snapshot)?;
        Ok(true)
    }

    pub fn enqueued_total(&self) -> u64 {
        self.enqueued_total
    }

    /// Total items ever handed off for dispatch.
    pub fn dispatched_total(&self) -> u64 {
        self.dispatched_total
    }

    /// Total items ever deleted by user action.
    pub fn deleted_total(&self) -> u64 {
        self.deleted_total
    }

    /// Conservation check `enqueued == dispatched + deleted + still held`.
    pub fn loss_accounting_holds(&self) -> bool {
        let held: u64 = self
            .chats
            .values()
            .map(|s| {
                s.items
                    .len()
                    .saturating_add(usize::from(s.ready_now.is_some()))
            })
            .fold(0u64, |acc, n| {
                acc.saturating_add(u64::try_from(n).unwrap_or(u64::MAX))
            });
        self.enqueued_total
            == self
                .dispatched_total
                .saturating_add(self.deleted_total)
                .saturating_add(held)
    }

    fn position_of(&self, chat_id: ChatId, item_id: u64) -> Option<usize> {
        self.chats
            .get(&chat_id)?
            .items
            .iter()
            .position(|it| it.id == item_id)
    }

    fn normalize(&mut self, chat_id: ChatId) {
        if let Some(slot) = self.chats.get_mut(&chat_id) {
            slot.normalize_empty();
        }
    }
}

/// Plain rectangle in pixels for pure overlap checks without GPUI types.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RectPx {
    /// Left edge x.
    pub x: f32,
    /// Top edge y.
    pub y: f32,
    /// Width in pixels.
    pub w: f32,
    /// Height in pixels.
    pub h: f32,
}

impl RectPx {
    /// Constructs a rectangle from origin and size.
    pub fn new(x: f32, y: f32, w: f32, h: f32) -> Self {
        Self { x, y, w, h }
    }

    /// Converts GPUI `Bounds<Pixels>` to pure pixel rectangle.
    pub fn from_bounds(b: gpui::Bounds<gpui::Pixels>) -> Self {
        Self::new(
            f32::from(b.origin.x),
            f32::from(b.origin.y),
            f32::from(b.size.width),
            f32::from(b.size.height),
        )
    }
}

/// Axis-aligned rectangle intersection area in square pixels.
pub fn rect_intersection_area(a: RectPx, b: RectPx) -> f32 {
    let overlap_w = (a.x + a.w).min(b.x + b.w) - a.x.max(b.x);
    let overlap_h = (a.y + a.h).min(b.y + b.h) - a.y.max(b.y);
    overlap_w.max(0.0) * overlap_h.max(0.0)
}

/// Accessible label for clear-all queue button.
pub fn clear_queue_aria_label() -> &'static str {
    "Clear queue — remove all queued items without sending"
}

/// Non-color count pill text `Queue: N`.
pub fn queue_count_label(count: usize) -> String {
    format!("Queue: {count}")
}

/// Pill/header label including explicit paused indicator when queue mode is `Paused`.
pub fn queue_state_label(count: usize, mode: DrainMode) -> String {
    if mode == DrainMode::Paused && count > 0 {
        format!("Queue: {count} (paused)")
    } else {
        queue_count_label(count)
    }
}

/// Accessible label containing action meaning and item index.
pub fn queue_action_aria(kind: QueueActionKind, index: usize) -> String {
    match kind {
        QueueActionKind::SendNow => format!("Send now queued message at position {index}"),
        QueueActionKind::SendUpTo => {
            format!("{} (item {index})", send_up_to_tooltip())
        }
        QueueActionKind::SendAll => format!("Send all queued messages (from item {index})"),
        QueueActionKind::Delete => format!("Delete queued message at position {index}"),
        QueueActionKind::Edit => format!("Edit queued message at position {index}"),
        QueueActionKind::Collapse => format!("Collapse send queue panel ({index} queued)"),
        QueueActionKind::Expand => format!("Expand send queue panel ({index} queued)"),
    }
}

/// Exact tooltip text for the `Send up to this` action.
pub fn send_up_to_tooltip() -> &'static str {
    "Send everything up to this message"
}

/// Stable debug selector for an item action button.
pub fn queue_action_selector(kind: QueueActionKind, item_id: u64) -> String {
    let short = match kind {
        QueueActionKind::SendNow => "now",
        QueueActionKind::SendUpTo => "up",
        QueueActionKind::SendAll => "all",
        QueueActionKind::Delete => "del",
        QueueActionKind::Edit => "edit",
        QueueActionKind::Collapse => "collapse",
        QueueActionKind::Expand => "expand",
    };
    format!("queue-act-{short}-{item_id}")
}

/// Truncated single-line preview shown in a queue row.
pub fn queue_item_preview_text(item: &QueuedItem, max_chars: usize) -> String {
    item.display_text()
        .chars()
        .take(max_chars)
        .map(|ch| if ch.is_whitespace() { ' ' } else { ch })
        .collect()
}

/// Maximum popover card width in pixels.
pub fn popover_max_width_px() -> f32 {
    560.0
}

/// Maximum internal list height in pixels before scrolling.
pub fn popover_max_height_px() -> f32 {
    220.0
}

/// Whether ending a turn should leave remaining queue items paused.
/// Only an explicit human Stop button pauses the queue (C-user queue continuation rule).
pub fn pauses_queue_after_turn_end(explicit_user_stop: bool) -> bool {
    explicit_user_stop
}
