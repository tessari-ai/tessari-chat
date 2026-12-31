//! Store integration for queue steering inbox (`T-21` / `C21`): model step boundaries and non-user notices.

use tessari_chat_core::chats::Role;
use tessari_chat_infrastructure::tools::shared_jobs_arc;
use tessari_chat_ui::views::StreamEvent;

use super::{ChatId, StorageStore};
use crate::command_queue::shared::SharedSteerQueue;

/// Runs at a model step boundary inside the stream worker (never per streamed token).
/// Steers pending plain text into chat history for the immediate next model request, writes
/// non-user notices (`Role::System`) and emits a typed event so UI drops steered queue rows.
pub(crate) async fn sync_step_boundary_inbox(
    steer_queue: &SharedSteerQueue,
    settings: &tessari_chat_storage::settings::SettingsService,
    chats: &tessari_chat_storage::chats::ChatService,
    chat_id: ChatId,
    send: &(dyn Fn(std::result::Result<StreamEvent, String>) + Sync),
) -> std::result::Result<(), String> {
    match super::terminal_lock::persistence::load_terminal_lock(settings, chat_id).await {
        Ok(Some(lock)) => {
            send(Ok(StreamEvent::TerminalChatLocked {
                chat_id,
                reason: lock.reason,
            }));
            return Ok(());
        }
        Ok(None) => {}
        Err(error) => return Err(error),
    }

    let jobs = shared_jobs_arc();
    steer_queue.sync_background_jobs(&jobs.terminal_jobs_snapshot_for_owner(&chat_id.to_string()));

    let steered = steer_queue.steer_texts();
    let mut persisted_texts: Vec<String> = Vec::with_capacity(steered.len());
    for (idx, item) in steered.iter().enumerate() {
        if let Err(error) = super::stream_2::append_chat_row(
            chats,
            chat_id,
            Role::User,
            item.text().to_string(),
            0,
            0,
        )
        .await
        {
            steer_queue.return_unsteered_items(steered[idx..].to_vec());
            return Err(error);
        }
        persisted_texts.push(item.text().to_string());
    }

    for notice in steer_queue.drain_notices() {
        super::stream_2::append_chat_row(
            chats,
            chat_id,
            notice.context_role(),
            notice.context_text(),
            0,
            0,
        )
        .await?;
    }

    if !persisted_texts.is_empty() {
        send(Ok(StreamEvent::SteeredTexts {
            chat_id,
            texts: persisted_texts,
        }));
    }
    Ok(())
}

impl StorageStore {
    /// Enqueues a plain text item for steering into the current or next model turn at a step boundary.
    pub fn enqueue_steer_text(&self, text: &str) {
        let _ = self.steer_queue.enqueue(text);
    }

    /// Enqueues a slash command into the store's strictly gated FIFO command queue.
    pub fn enqueue_steer_queue_command(&self, raw_command: &str) {
        let _ = self.steer_queue.enqueue(raw_command);
    }

    /// Executes at most one queued store command iff `running_bg == 0` and `agent_busy == false`,
    /// then processes its result callback and non-user notice. Returns the result when one ran.
    pub fn pump_next_store_command<F>(&self, chat_id: ChatId, run_command: F) -> Option<String>
    where
        F: FnOnce(&str) -> String,
    {
        let owner = chat_id.to_string();
        let running_bg = shared_jobs_arc().active_count(Some(&owner));
        let cmd = self.steer_queue.claim_command(running_bg)?;
        let result = run_command(cmd.text());
        let _ = self.steer_queue.complete_command(cmd.id, &result);
        Some(result)
    }

    pub fn steer_queue_pending_count(&self) -> usize {
        self.steer_queue.pending_len()
    }

    /// Callback entry point for reporting a background job completion as a non-user notice.
    pub fn report_background_job_completion(&self, job_id: &str, state: &str, output: &str) {
        self.steer_queue
            .record_background_completion(job_id, state, output);
    }
}
