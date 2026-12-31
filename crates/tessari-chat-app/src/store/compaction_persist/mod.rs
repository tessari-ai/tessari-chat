//! Per-chat compaction checkpoint persistence in `SettingsService`.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::Mutex;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use tessari_chat_storage::settings::SettingsService;
use tessari_chat_types::ChatId;

use super::Compaction;

pub(crate) mod hook_budget;
pub(crate) mod policy;
mod run;

pub(crate) use run::{compact_chat_report_on_tokio, compact_history_run};

#[cfg(test)]
mod behavior_tests;
#[cfg(test)]
mod midturn_tests;
#[cfg(test)]
mod post_compact_tests;
#[cfg(test)]
mod tests;

pub(crate) const CHAT_COMPACTION_KEY_PREFIX: &str = "chat_compaction:";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct PersistedCompaction {
    pub(crate) summary: String,
    pub(crate) keep_from_unix_ms: u64,
}

#[derive(Clone)]
pub(crate) struct CompactionCheckpoints {
    pub(crate) map: Arc<Mutex<HashMap<ChatId, Compaction>>>, // bgv-allow(shared-map-lock): same store map — guard dropped before every `.await`
    settings: SettingsService,
}

impl CompactionCheckpoints {
    pub(crate) fn new(
        map: Arc<Mutex<HashMap<ChatId, Compaction>>>,
        settings: SettingsService,
    ) -> Self {
        Self { map, settings }
    }

    pub(crate) async fn persist(
        &self,
        chat_id: ChatId,
        summary: &str,
        keep_from: SystemTime,
    ) -> Result<(), String> {
        let record = PersistedCompaction {
            summary: summary.to_string(),
            keep_from_unix_ms: unix_ms(keep_from),
        };
        self.settings
            .set(&chat_compaction_key(chat_id), &record)
            .await
            .map_err(|error| {
                tracing::warn!(%error, "could not persist compaction checkpoint to settings");
                format!("failed to persist compaction checkpoint: {error}")
            })?;
        self.map
            .lock()
            .map_err(|_| "compaction checkpoint map lock poisoned".to_string())?
            .insert(
                chat_id,
                Compaction {
                    summary: record.summary,
                    keep_from,
                },
            );
        Ok(())
    }

    pub(crate) async fn ensure_loaded(
        &self,
        chat_id: ChatId,
        loaded_chats: &Arc<Mutex<HashSet<ChatId>>>,
    ) {
        let first_check = loaded_chats
            .lock()
            .map(|mut set| set.insert(chat_id))
            .unwrap_or(false);
        if !first_check {
            return;
        }
        let already_in_memory = self
            .map
            .lock()
            .ok()
            .is_some_and(|map| map.contains_key(&chat_id));
        if already_in_memory {
            return;
        }
        if let Some(saved) = load_compaction(&self.settings, chat_id).await {
            let _ = self.map.lock().map(|mut map| {
                map.entry(chat_id).or_insert(saved);
            });
        }
    }
}

fn chat_compaction_key(chat_id: ChatId) -> String {
    format!("{CHAT_COMPACTION_KEY_PREFIX}{chat_id}")
}

fn unix_ms(time: SystemTime) -> u64 {
    time.duration_since(UNIX_EPOCH)
        .ok()
        .and_then(|d| u64::try_from(d.as_millis()).ok())
        .unwrap_or(0)
}

fn from_unix_ms(ms: u64) -> Option<SystemTime> {
    UNIX_EPOCH.checked_add(Duration::from_millis(ms))
}

pub(crate) async fn load_compaction(
    settings: &SettingsService,
    chat_id: ChatId,
) -> Option<Compaction> {
    match settings
        .get::<PersistedCompaction>(&chat_compaction_key(chat_id))
        .await
    {
        Ok(Some(record)) if !record.summary.trim().is_empty() => {
            let keep_from = from_unix_ms(record.keep_from_unix_ms)?;
            Some(Compaction {
                summary: record.summary,
                keep_from,
            })
        }
        Ok(_) => None,
        Err(error) => {
            tracing::warn!(%error, "compaction checkpoint read failed");
            None
        }
    }
}

#[cfg(test)]
mod meter_tests;
