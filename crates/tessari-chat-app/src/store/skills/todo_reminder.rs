//! Staleness and loop-protected todo reminder state machine for outgoing model context (CB-02 / C02).

/// Default staleness threshold in model rounds without `todo_write` (plan default).
pub(crate) const DEFAULT_TODO_STALE_ROUNDS: u32 = 4;
/// Default max unchanged reminders before loop-protection pause (OpenCode reminder pattern default).
pub(crate) const DEFAULT_MAX_UNCHANGED_REMINDERS: u32 = 3;

pub(crate) struct TodoReminderTracker {
    pub(crate) stale_threshold: u32,
    pub(crate) max_unchanged: u32,
    pub(crate) rounds_since_update: u32,
    pub(crate) reminders_since_update: u32,
    pub(crate) initial_pending: bool,
}

impl TodoReminderTracker {
    pub(crate) fn new(stale_threshold: u32, max_unchanged: u32) -> Self {
        Self {
            stale_threshold,
            max_unchanged,
            rounds_since_update: 0,
            reminders_since_update: 0,
            initial_pending: false,
        }
    }

    pub(crate) fn with_defaults() -> Self {
        Self::new(DEFAULT_TODO_STALE_ROUNDS, DEFAULT_MAX_UNCHANGED_REMINDERS)
    }

    pub(crate) fn seed_open_tasks(&mut self, tasks: &[tessari_chat_ui::TaskItem]) {
        self.initial_pending = tasks.iter().any(|t| !t.done);
    }

    pub(crate) fn record_todo_write(&mut self) {
        self.rounds_since_update = 0;
        self.reminders_since_update = 0;
        self.initial_pending = false;
    }

    pub(crate) fn note_model_round(&mut self) {
        self.rounds_since_update = self.rounds_since_update.saturating_add(1);
    }

    pub(crate) fn reminder_text(tasks: &[tessari_chat_ui::TaskItem]) -> Option<String> {
        let open: Vec<&tessari_chat_ui::TaskItem> = tasks.iter().filter(|t| !t.done).collect();
        if open.is_empty() {
            return None;
        }
        let total = tasks.len();
        let done = total.saturating_sub(open.len());
        let mut out = format!("Todo reminder: {done}/{total} completed. Current open tasks:\n");
        for item in &open {
            out.push_str(&format!("- {}\n", item.content));
        }
        out.push_str(
            "Continue the next open task and update todo_write as items complete (only when the list changes).",
        );
        Some(out)
    }

    pub(crate) fn take_reminder(
        &mut self,
        tasks: &[tessari_chat_ui::TaskItem],
        after_compaction: bool,
    ) -> Option<String> {
        let has_open = tasks.iter().any(|t| !t.done);
        if !has_open {
            self.rounds_since_update = 0;
            self.reminders_since_update = 0;
            self.initial_pending = false;
            return None;
        }
        let due = self.initial_pending
            || after_compaction
            || self.rounds_since_update >= self.stale_threshold;
        if !due || self.reminders_since_update >= self.max_unchanged {
            return None;
        }
        self.initial_pending = false;
        self.rounds_since_update = 0;
        self.reminders_since_update = self.reminders_since_update.saturating_add(1);
        Self::reminder_text(tasks)
    }
}

#[cfg(test)]
mod unit_tests {
    use super::*;
    use tessari_chat_ui::TaskItem;

    fn items() -> Vec<TaskItem> {
        vec![
            TaskItem {
                content: "write parser spec".to_string(),
                done: false,
            },
            TaskItem {
                content: "run smoke suite".to_string(),
                done: false,
            },
            TaskItem {
                content: "install toolchain".to_string(),
                done: true,
            },
        ]
    }

    #[test]
    fn todo_reminder_staleness_and_after_compaction_carry_open_items() {
        let tasks = items();
        let mut tr = TodoReminderTracker::new(2, 3);
        // No initial seed -> not due until staleness threshold reached.
        assert!(tr.take_reminder(&tasks, false).is_none());
        tr.note_model_round();
        assert!(tr.take_reminder(&tasks, false).is_none());
        tr.note_model_round();
        let r = tr.take_reminder(&tasks, false);
        assert!(r.is_some(), "after 2 stale rounds reminder must fire");
        let text = r.unwrap_or_default();
        assert!(
            text.contains("write parser spec") && text.contains("run smoke suite"),
            "reminder lists current open tasks: {text}"
        );
        assert!(
            !text.contains("install toolchain"),
            "completed task content excluded from reminder body: {text}"
        );
        assert!(
            text.contains("2/3") || text.contains("1/3"),
            "reminder carries done/total count: {text}"
        );

        // After compaction reminder fires with current open items even below staleness rounds.
        let mut tr2 = TodoReminderTracker::new(4, 3);
        let r2 = tr2.take_reminder(&tasks, true);
        assert!(
            r2.is_some(),
            "after_compaction flag triggers reminder below threshold"
        );
        assert!(r2.unwrap_or_default().contains("run smoke suite"));
    }

    #[test]
    fn todo_reminder_loop_protection_and_todo_write_reset() {
        let tasks = items();
        let mut tr = TodoReminderTracker::new(1, 2);
        // Two reminders max without todo_write -> third suppressed by loop cap.
        assert!(tr.take_reminder(&tasks, true).is_some());
        tr.note_model_round();
        assert!(tr.take_reminder(&tasks, false).is_some());
        tr.note_model_round();
        assert!(
            tr.take_reminder(&tasks, false).is_none(),
            "loop protection pauses after max_unchanged reminders"
        );
        tr.record_todo_write();
        // After todo_write counter reset -> eligible again (initial_pending false, threshold 1 not reached yet).
        tr.note_model_round();
        assert!(
            tr.take_reminder(&tasks, false).is_some(),
            "todo_write resets loop-protection counter"
        );

        // All done -> never reminds.
        let done_all = vec![TaskItem {
            content: "done".to_string(),
            done: true,
        }];
        assert!(TodoReminderTracker::reminder_text(&done_all).is_none());
        assert!(tr.take_reminder(&done_all, true).is_none());
    }
}
