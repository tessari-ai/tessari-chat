//! Persistence of per-chat todo checklists in settings KV (`chat_todo:<chat_id>` plain array, revision sidecar `chat_todo_rev:<chat_id>`).

use tessari_chat_storage::settings::SettingsService;
use tessari_chat_types::ChatId;

fn list_key(chat_id: ChatId) -> String {
    format!("chat_todo:{chat_id}")
}

fn rev_key(chat_id: ChatId) -> String {
    format!("chat_todo_rev:{chat_id}")
}

async fn current_rev(settings: &SettingsService, chat_id: ChatId) -> Result<u64, String> {
    settings
        .get::<u64>(&rev_key(chat_id))
        .await
        .map(|v| v.unwrap_or(0))
        .map_err(|e| format!("could not read todo checklist revision: {e}"))
}

async fn write_tasks_inner(
    settings: &SettingsService,
    chat_id: ChatId,
    tasks: &[tessari_chat_ui::TaskItem],
    min_revision: u64,
) -> Result<u64, String> {
    let cur_rev = current_rev(settings, chat_id).await?;
    if min_revision > 0 && min_revision < cur_rev {
        return Ok(cur_rev);
    }
    let new_rev = cur_rev.saturating_add(1).max(min_revision);
    let owned = tasks.to_vec();
    settings
        .set(&list_key(chat_id), &owned)
        .await
        .map_err(|e| format!("could not persist todo checklist: {e}"))?;
    settings
        .set(&rev_key(chat_id), &new_rev)
        .await
        .map_err(|e| format!("could not persist todo revision: {e}"))?;
    Ok(new_rev)
}

pub(crate) async fn save_chat_tasks(
    settings: &SettingsService,
    chat_id: ChatId,
    tasks: &[tessari_chat_ui::TaskItem],
) -> Result<(), String> {
    write_tasks_inner(settings, chat_id, tasks, 0)
        .await
        .map(|_| ())
}

pub(crate) async fn load_chat_tasks(
    settings: &SettingsService,
    chat_id: ChatId,
) -> Result<Vec<tessari_chat_ui::TaskItem>, String> {
    settings
        .get::<Vec<tessari_chat_ui::TaskItem>>(&list_key(chat_id))
        .await
        .map(|v| v.unwrap_or_default())
        .map_err(|e| format!("could not read saved todo checklist: {e}"))
}

pub(crate) async fn save_chat_tasks_versioned(
    settings: &SettingsService,
    chat_id: ChatId,
    tasks: &[tessari_chat_ui::TaskItem],
    min_revision: u64,
) -> Result<u64, String> {
    write_tasks_inner(settings, chat_id, tasks, min_revision).await
}

pub(crate) async fn load_chat_tasks_versioned(
    settings: &SettingsService,
    chat_id: ChatId,
) -> Result<(u64, Vec<tessari_chat_ui::TaskItem>), String> {
    let tasks = load_chat_tasks(settings, chat_id).await?;
    let rev = current_rev(settings, chat_id).await?;
    Ok((rev, tasks))
}
