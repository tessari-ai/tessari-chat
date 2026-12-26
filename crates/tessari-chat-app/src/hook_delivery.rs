//! Delivery of hook outcomes into model notes, chat notices and persisted hook chat rows.

use futures::channel::mpsc::UnboundedSender;
use tessari_chat_infrastructure::plugins::hooks::HookOutcome;
use tessari_chat_storage::chats::ChatService;
use tessari_chat_types::ChatId;
use tessari_chat_ui::views::StreamEvent;

use crate::hook_runtime::HookRuntimeHandle;

pub(crate) async fn deliver_hook_outcome(
    out: &HookOutcome,
    notes_sink: &mut Vec<String>,
    handle: &HookRuntimeHandle,
    chats: &ChatService,
    chat_id: ChatId,
    sender: Option<&UnboundedSender<std::result::Result<StreamEvent, String>>>,
) {
    for note in &out.context_notes {
        if !note.trim().is_empty() {
            notes_sink.push(format!("<system-reminder>{note}</system-reminder>"));
        }
    }
    if let Some(tx) = sender {
        let mut sent: Vec<&str> = Vec::new();
        for notice in &out.notices {
            if sent.len() >= 3 {
                break;
            }
            if !notice.trim().is_empty() && !sent.contains(&notice.as_str()) {
                sent.push(notice.as_str());
                let _ = tx.unbounded_send(Ok(StreamEvent::PluginHookNotice(notice.clone())));
            }
        }
    }
    if handle
        .persist_emissions(chats, chat_id, &out.emissions)
        .await
    {
        if let Some(tx) = sender {
            if let Ok(fresh) = chats.get_chat(chat_id).await {
                let _ = tx.unbounded_send(Ok(StreamEvent::Chat(fresh)));
            }
        }
    }
}
