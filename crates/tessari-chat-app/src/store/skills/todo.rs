//! Persistence of per-chat todo checklists in settings KV (`chat_todo:<chat_id>`).

use tessari_chat_types::ChatId;

pub(crate) async fn save_chat_tasks(
    settings: &tessari_chat_storage::settings::SettingsService,
    chat_id: ChatId,
    tasks: &[tessari_chat_ui::TaskItem],
) -> Result<(), String> {
    let owned = tasks.to_vec();
    settings
        .set(&format!("chat_todo:{chat_id}"), &owned)
        .await
        .map_err(|e| format!("could not persist todo checklist: {e}"))
}

pub(crate) async fn load_chat_tasks(
    settings: &tessari_chat_storage::settings::SettingsService,
    chat_id: ChatId,
) -> Result<Vec<tessari_chat_ui::TaskItem>, String> {
    settings
        .get::<Vec<tessari_chat_ui::TaskItem>>(&format!("chat_todo:{chat_id}"))
        .await
        .map(|v| v.unwrap_or_default())
        .map_err(|e| format!("could not read saved todo checklist: {e}"))
}
