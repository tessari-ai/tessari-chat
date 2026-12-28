//! Persisted active pack download record and lookup helpers for restart resume.

use serde::{Deserialize, Serialize};

use super::{basalt_packs, qwen4_fast_packs, EnginePackSpec};

/// SettingsService key holding the active pack download list (`version` + `revision`).
pub const PENDING_PACKS_SETTING_KEY: &str = "downloads.pending_packs.v1";
/// Current schema version of `PendingPacksRecord`.
pub const PENDING_PACKS_SCHEMA_VERSION: u32 = 1;

/// Versioned JSON payload persisted in `SettingsService` for active pack downloads.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PendingPacksRecord {
    pub version: u32,
    pub revision: u64,
    pub pack_ids: Vec<String>,
}

/// Stable `state.downloads` / `download_tasks` key for one pack download.
pub fn pack_download_key(pack: &EnginePackSpec) -> String {
    format!("pack/{}", pack.dest_subdir)
}

/// Resolves a catalog pack id to `(spec, is_basalt)`; unknown ids return `None`.
pub fn find_engine_pack_by_id(pack_id: &str) -> Option<(EnginePackSpec, bool)> {
    if let Some(p) = qwen4_fast_packs()
        .into_iter()
        .find(|p| p.pack_id == pack_id)
    {
        return Some((p, false));
    }
    basalt_packs()
        .into_iter()
        .find(|p| p.pack_id == pack_id)
        .map(|p| (p, true))
}

/// Resolves a `state.downloads` key back to its pack (`pack/<dest_subdir>`).
pub fn find_engine_pack_by_download_key(key: &str) -> Option<(EnginePackSpec, bool)> {
    for (p, is_basalt) in qwen4_fast_packs()
        .into_iter()
        .map(|p| (p, false))
        .chain(basalt_packs().into_iter().map(|p| (p, true)))
    {
        if pack_download_key(&p) == key {
            return Some((p, is_basalt));
        }
    }
    None
}

/// Filters to known catalog pack ids, deduplicating while keeping first-seen order.
pub fn known_pack_ids(ids: Vec<String>) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for id in ids {
        if !out.contains(&id) && find_engine_pack_by_id(&id).is_some() {
            out.push(id);
        }
    }
    out
}

/// Extracts active catalog pack ids from a list of `download_tasks` keys.
pub fn active_pack_ids_from_keys(keys: &[String]) -> Vec<String> {
    let raw: Vec<String> = keys
        .iter()
        .filter_map(|k| find_engine_pack_by_download_key(k).map(|(p, _)| p.pack_id))
        .collect();
    known_pack_ids(raw)
}
