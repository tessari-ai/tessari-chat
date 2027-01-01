//! Session memory policy, idle config and deterministic eviction planning.

use std::time::Duration;

use tessari_chat_engine::UNIFIED_RESERVE_BYTES;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EvictPolicy {
    OnlyIfNeeded,
    Always,
    Never,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IdleTtl {
    Never,
    After(Duration),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryPolicy {
    pub idle_ttl: IdleTtl,
    pub keep_loaded: bool,
    pub coexist_budget_bytes: u64,
    pub unified_reserve_bytes: u64,
    pub evict_policy: EvictPolicy,
    pub keep_voice: bool,
    pub queue_capacity: usize,
    pub shutdown_drain_timeout: Duration,
}

impl Default for MemoryPolicy {
    fn default() -> Self {
        Self {
            idle_ttl: IdleTtl::After(Duration::from_secs(600)),
            keep_loaded: false,
            coexist_budget_bytes: 28_000_000_000,
            unified_reserve_bytes: UNIFIED_RESERVE_BYTES,
            evict_policy: EvictPolicy::OnlyIfNeeded,
            keep_voice: true,
            queue_capacity: 8,
            shutdown_drain_timeout: Duration::from_secs(5),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChatSessionInfo {
    pub id: String,
    pub bytes: Option<u64>,
    pub embedding: bool,
    pub is_voice: bool,
}

impl ChatSessionInfo {
    pub fn chat(id: &str, bytes: Option<u64>) -> Self {
        Self {
            id: id.to_string(),
            bytes,
            embedding: false,
            is_voice: false,
        }
    }

    pub fn embedding(id: &str, bytes: u64) -> Self {
        Self {
            id: id.to_string(),
            bytes: Some(bytes),
            embedding: true,
            is_voice: false,
        }
    }
}

/// Whether a session may be evicted as a non-embedding chat session by media arbitration.
pub fn can_evict_session(s: &ChatSessionInfo) -> bool {
    !s.embedding && !s.is_voice
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EvictionPlan {
    pub chat_ids: Vec<String>,
    pub evict_voice: bool,
    pub fits_after: bool,
}

pub fn eviction_plan(
    incoming_bytes: u64,
    policy: EvictPolicy,
    chat_sessions: &[ChatSessionInfo],
    voice_loaded: bool,
    keep_voice: bool,
    budget_bytes: u64,
) -> EvictionPlan {
    if policy == EvictPolicy::Never {
        let base = incoming_bytes.saturating_add(kept_non_candidate_bytes(chat_sessions));
        return EvictionPlan {
            chat_ids: Vec::new(),
            evict_voice: false,
            fits_after: base <= budget_bytes,
        };
    }
    let mut candidates: Vec<&ChatSessionInfo> = chat_sessions
        .iter()
        .filter(|s| can_evict_session(s))
        .collect();
    // Deterministic order: unknown byte size first (conservative), then descending known bytes, then id asc.
    candidates.sort_by(|a, b| {
        let ka = a.bytes.unwrap_or(u64::MAX);
        let kb = b.bytes.unwrap_or(u64::MAX);
        kb.cmp(&ka).then_with(|| a.id.cmp(&b.id))
    });
    let base_non_cand = kept_non_candidate_bytes(chat_sessions);
    let mut used = incoming_bytes.saturating_add(base_non_cand).saturating_add(
        candidates
            .iter()
            .map(|c| c.bytes.unwrap_or(0))
            .fold(0_u64, |acc, v| acc.saturating_add(v)),
    );
    let mut chat_ids = Vec::new();
    for c in &candidates {
        if policy == EvictPolicy::OnlyIfNeeded && used <= budget_bytes {
            break;
        }
        chat_ids.push(c.id.clone());
        used = used.saturating_sub(c.bytes.unwrap_or(0));
    }
    let mut evict_voice = false;
    if used > budget_bytes && voice_loaded && !keep_voice {
        evict_voice = true;
    }
    let fits_after = used <= budget_bytes;
    EvictionPlan {
        chat_ids,
        evict_voice,
        fits_after,
    }
}

fn kept_non_candidate_bytes(sessions: &[ChatSessionInfo]) -> u64 {
    sessions
        .iter()
        .filter(|s| !can_evict_session(s) && !s.is_voice)
        .map(|s| s.bytes.unwrap_or(0))
        .fold(0_u64, |acc, v| acc.saturating_add(v))
}

/// Build a default memory policy from live system RAM (`sysinfo`) minus unified reserve, falling back to struct default.
pub fn policy_for_system_ram() -> MemoryPolicy {
    let mut p = MemoryPolicy::default();
    let mut sys = sysinfo::System::new_all();
    sys.refresh_memory();
    let total = sys.total_memory();
    if total > p.unified_reserve_bytes {
        p.coexist_budget_bytes = total - p.unified_reserve_bytes;
    }
    p
}
