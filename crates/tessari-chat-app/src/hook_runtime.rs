//! Per-store declarative/command hook runtime handle (snapshot + bounded audit + per-chat memory).

use std::collections::{BTreeMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use tessari_chat_core::chats::{Chat, Role};
use tessari_chat_infrastructure::plugins::hooks::{
    evaluate_declarative, merge_hook_outcomes, parse_command_hooks_value, parse_rules_values,
    CommandHookEntry, HookAuditItem, HookEmission, HookEvalContext, HookEvent, HookOutcome,
    HookSessionState, LoadedContextTracker,
};
use tessari_chat_infrastructure::plugins::parse_plugin_dir;
use tessari_chat_storage::chats::ChatService;
use tessari_chat_storage::plugins::PluginsService;
use tessari_chat_types::ChatId;
use tessari_chat_ui::tool_blocks::{format_hook_chat_row, hook_chat_row_body};

use crate::hook_command_batch::run_matching_commands;
use crate::plugin_sync::plugin_data_dir_from_root;

const MAX_AUDIT_ITEMS: usize = 200;
const MAX_TRACKED_CHATS: usize = 512;
const MAX_PERSISTED_EMISSIONS: usize = 12;

#[derive(Debug, Clone)]
pub(crate) struct ActivePluginHooks {
    pub plugin_name: String,
    pub plugin_root: PathBuf,
    pub data_dir: PathBuf,
    pub declarative: Vec<tessari_chat_infrastructure::plugins::hooks::CompiledRule>,
    pub command_hooks: Vec<CommandHookEntry>,
}

#[derive(Debug, Default)]
pub(crate) struct HookSnapshotData {
    pub plugins: Vec<ActivePluginHooks>,
}

impl HookSnapshotData {
    pub(crate) fn is_empty(&self) -> bool {
        self.plugins
            .iter()
            .all(|p| p.declarative.is_empty() && p.command_hooks.is_empty())
    }

    fn active_unit_count(&self) -> usize {
        self.plugins
            .iter()
            .map(|p| p.declarative.len().saturating_add(p.command_hooks.len()))
            .sum()
    }
}

#[derive(Debug, Clone)]
pub(crate) struct HookEventInput {
    pub event: HookEvent,
    pub session_source: String,
    pub trigger: String,
    pub prompt: String,
    pub tool_name: String,
    pub tool_input_json: String,
    pub tool_output: String,
    pub context_text: String,
    pub last_assistant_message: String,
    pub cwd: PathBuf,
    pub mode: String,
    pub context_tokens: Option<u64>,
    pub context_window_tokens: u64,
}

impl HookEventInput {
    pub(crate) fn base(event: HookEvent, cwd: PathBuf, mode: &str) -> Self {
        Self {
            event,
            session_source: String::new(),
            trigger: String::new(),
            prompt: String::new(),
            tool_name: String::new(),
            tool_input_json: "{}".to_string(),
            tool_output: String::new(),
            context_text: String::new(),
            last_assistant_message: String::new(),
            cwd,
            mode: mode.to_string(),
            context_tokens: None,
            context_window_tokens: 0,
        }
    }

    pub(crate) fn with_trigger(mut self, trigger: &str) -> Self {
        self.trigger = trigger.to_string();
        self
    }
}

#[derive(Clone, Default)]
pub(crate) struct HookRuntimeHandle {
    pub(crate) inner: Arc<HookRuntimeInner>,
}

pub(crate) struct HookRuntimeInner {
    enabled: AtomicBool,
    pub(crate) snapshot: RwLock<Arc<HookSnapshotData>>,
    pub(crate) audit: Mutex<VecDeque<HookAuditItem>>,
    pub(crate) flags: Mutex<BTreeMap<ChatId, HookSessionState>>, // bgv-allow(shared-map-lock): per-chat hook flags, sync guard scoped and dropped before every .await, key lookup only
    pub(crate) loaded: Mutex<BTreeMap<ChatId, LoadedContextTracker>>, // bgv-allow(shared-map-lock): per-chat loaded skill tracker, sync guard scoped and dropped before every .await
    pub(crate) started: Mutex<HashSet<ChatId>>,
    pub(crate) chat_hooks_allowed: Mutex<BTreeMap<ChatId, bool>>, // bgv-allow(shared-map-lock): per-chat hook mode flag, sync guard scoped and dropped before every .await, single-key lookup/update only
}

impl Default for HookRuntimeInner {
    fn default() -> Self {
        Self {
            enabled: AtomicBool::new(true),
            snapshot: RwLock::default(),
            audit: Mutex::default(),
            flags: Mutex::default(),
            loaded: Mutex::default(),
            started: Mutex::default(),
            chat_hooks_allowed: Mutex::default(),
        }
    }
}

fn extract_injected_skill_name(content: &str) -> Option<&str> {
    let first = content.lines().next()?;
    let start = first.find("[skill ")? + "[skill ".len();
    let tail = &first[start..];
    let end = tail.find(']')?;
    let name = tail[..end].trim();
    (!name.is_empty()).then_some(name)
}

impl HookRuntimeHandle {
    pub(crate) fn set_hooks_enabled(&self, enabled: bool) {
        self.inner.enabled.store(enabled, Ordering::Relaxed);
        if !enabled {
            if let Ok(mut m) = self.inner.flags.lock() {
                m.clear();
            }
            if let Ok(mut m) = self.inner.loaded.lock() {
                m.clear();
            }
            if let Ok(mut s) = self.inner.started.lock() {
                s.clear();
            }
        }
    }

    pub(crate) fn hooks_enabled(&self) -> bool {
        self.inner.enabled.load(Ordering::Relaxed)
    }

    pub(crate) fn set_chat_hooks_allowed(&self, chat_id: ChatId, allowed: bool) {
        if let Ok(mut m) = self.inner.chat_hooks_allowed.lock() {
            if m.len() < MAX_TRACKED_CHATS || m.contains_key(&chat_id) {
                m.insert(chat_id, allowed);
            }
        }
        if !allowed {
            if let Ok(mut m) = self.inner.flags.lock() {
                m.remove(&chat_id);
            }
            if let Ok(mut m) = self.inner.loaded.lock() {
                m.remove(&chat_id);
            }
            if let Ok(mut s) = self.inner.started.lock() {
                s.remove(&chat_id);
            }
        }
    }

    pub(crate) fn chat_hooks_allowed(&self, chat_id: ChatId) -> bool {
        self.inner
            .chat_hooks_allowed
            .lock()
            .ok()
            .and_then(|m| m.get(&chat_id).copied())
            .unwrap_or(false)
    }

    pub(crate) async fn refresh(&self, svc: &PluginsService, plugins_root: &Path) -> usize {
        let Ok(rows) = svc.list().await else {
            return self
                .inner
                .snapshot
                .read()
                .map(|g| g.active_unit_count())
                .unwrap_or(0);
        };
        let mut plugins = Vec::new();
        for row in rows {
            if !row.enabled || row.archived {
                continue;
            }
            let plugin_root = PathBuf::from(&row.plugin_dir);
            let Ok(parsed) = parse_plugin_dir(&plugin_root) else {
                continue;
            };
            let (rules, _) = parse_rules_values(&parsed.declarative_rules_raw);
            let declarative: Vec<_> = rules
                .into_iter()
                .filter(|r| r.enabled_in_file && !row.disabled_hook_ids.contains(&r.id))
                .collect();
            let data_dir = plugin_data_dir_from_root(plugins_root, &row.id);
            let (commands, _, _) =
                parse_command_hooks_value(&parsed.command_hooks_raw, &plugin_root, &data_dir);
            let command_hooks: Vec<_> = commands
                .into_iter()
                .filter(|e| {
                    e.runnable
                        && row.trust_command_hooks
                        && !row.pending_capability_review
                        && !row.disabled_command_hook_keys.contains(&e.key)
                })
                .collect();
            if declarative.is_empty() && command_hooks.is_empty() {
                continue;
            }
            plugins.push(ActivePluginHooks {
                plugin_name: row.name,
                plugin_root,
                data_dir,
                declarative,
                command_hooks,
            });
        }
        let snapshot = Arc::new(HookSnapshotData { plugins });
        let count = snapshot.active_unit_count();
        if let Ok(mut guard) = self.inner.snapshot.write() {
            *guard = snapshot;
        }
        count
    }

    /// Re-arms context occupancy bands after compaction (clears all `context_*` flags).
    pub(crate) fn reset_context_band_flags(&self, chat_id: ChatId) {
        if let Ok(mut map) = self.inner.flags.lock() {
            if let Some(state) = map.get_mut(&chat_id) {
                state.flags.retain(|flag| !flag.starts_with("context_"));
            }
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.inner
            .snapshot
            .read()
            .map(|g| g.is_empty())
            .unwrap_or(true)
    }

    fn snapshot(&self) -> Arc<HookSnapshotData> {
        self.inner
            .snapshot
            .read()
            .map(|g| g.clone())
            .unwrap_or_default()
    }

    fn push_audit(&self, items: &[HookAuditItem]) {
        if items.is_empty() {
            return;
        }
        if let Ok(mut q) = self.inner.audit.lock() {
            for item in items {
                tracing::info!(
                    target: "plugin_hooks",
                    plugin = %item.plugin_name,
                    rule = %item.rule_id,
                    event = %item.event,
                    matched = item.matched,
                    downgraded = item.downgraded,
                    has_error = item.error.is_some(),
                    "plugin hook evaluated"
                );
                q.push_back(item.clone());
            }
            while q.len() > MAX_AUDIT_ITEMS {
                q.pop_front();
            }
        }
    }

    pub(crate) fn audit_snapshot(&self) -> Vec<HookAuditItem> {
        self.inner
            .audit
            .lock()
            .map(|q| q.iter().cloned().collect())
            .unwrap_or_default()
    }

    pub(crate) fn try_mark_session_started(&self, chat_id: ChatId) -> bool {
        if !self.hooks_enabled() || !self.chat_hooks_allowed(chat_id) {
            return false;
        }
        if let Ok(mut set) = self.inner.started.lock() {
            if set.contains(&chat_id) || set.len() >= MAX_TRACKED_CHATS {
                return false;
            }
            set.insert(chat_id);
            return true;
        }
        false
    }

    pub(crate) fn record_tool_outcome(
        &self,
        chat_id: ChatId,
        tool_name: &str,
        arguments_json: &str,
        output: &str,
        failed: bool,
    ) {
        if self.is_empty() || !self.hooks_enabled() || !self.chat_hooks_allowed(chat_id) {
            return;
        }
        if let Ok(mut map) = self.inner.loaded.lock() {
            if !map.contains_key(&chat_id) && map.len() >= MAX_TRACKED_CHATS {
                return;
            }
            map.entry(chat_id).or_default().record_tool_outcome(
                tool_name,
                arguments_json,
                output,
                failed,
            );
        }
    }

    pub(crate) fn record_injected_skill(&self, chat_id: ChatId, skill_name: &str) {
        if self.is_empty()
            || !self.hooks_enabled()
            || skill_name.trim().is_empty()
            || !self.chat_hooks_allowed(chat_id)
        {
            return;
        }
        if let Ok(mut map) = self.inner.loaded.lock() {
            if !map.contains_key(&chat_id) && map.len() >= MAX_TRACKED_CHATS {
                return;
            }
            map.entry(chat_id)
                .or_default()
                .record_injected_skill(skill_name);
        }
    }

    pub(crate) fn seed_injected_skills_from_messages(&self, chat_id: ChatId, chat: &Chat) {
        if self.is_empty() || !self.hooks_enabled() || !self.chat_hooks_allowed(chat_id) {
            return;
        }
        let names: Vec<String> = chat
            .messages()
            .iter()
            .filter(|m| m.role() == Role::System)
            .filter_map(|m| extract_injected_skill_name(m.content()).map(str::to_string))
            .collect();
        for name in names {
            self.record_injected_skill(chat_id, &name);
        }
    }

    pub(crate) async fn fire(&self, chat_id: ChatId, input: HookEventInput) -> HookOutcome {
        if !self.hooks_enabled() || !self.chat_hooks_allowed(chat_id) {
            return HookOutcome::default();
        }
        let snapshot = self.snapshot();
        if snapshot.is_empty() {
            return HookOutcome::default();
        }
        let mut session_state = self
            .inner
            .flags
            .lock()
            .ok()
            .and_then(|m| m.get(&chat_id).cloned())
            .unwrap_or_default();
        let tracker = self
            .inner
            .loaded
            .lock()
            .ok()
            .and_then(|m| m.get(&chat_id).cloned())
            .unwrap_or_default();

        let mut outcomes: Vec<HookOutcome> = Vec::new();
        for plugin in &snapshot.plugins {
            let ctx = HookEvalContext {
                event: input.event,
                session_source: &input.session_source,
                trigger: &input.trigger,
                prompt: &input.prompt,
                tool_name: &input.tool_name,
                tool_input_json: &input.tool_input_json,
                tool_output: &input.tool_output,
                context_text: &input.context_text,
                last_assistant_message: &input.last_assistant_message,
                cwd: &input.cwd,
                plugin_root: &plugin.plugin_root,
                mode: &input.mode,
                context_tokens: input.context_tokens,
                context_window_tokens: input.context_window_tokens,
                loaded: &tracker,
            };
            outcomes.push(evaluate_declarative(
                &plugin.declarative,
                input.event,
                &plugin.plugin_name,
                &ctx,
                &mut session_state,
                &|name| std::env::var(name).ok(),
            ));
        }
        if let Ok(mut map) = self.inner.flags.lock() {
            if map.contains_key(&chat_id) || map.len() < MAX_TRACKED_CHATS {
                map.insert(chat_id, session_state);
            }
        }

        outcomes.extend(run_matching_commands(&snapshot.plugins, chat_id, &input).await);
        let merged = merge_hook_outcomes(outcomes);
        self.push_audit(&merged.audit);
        merged
    }

    pub(crate) async fn persist_emissions(
        &self,
        chats: &ChatService,
        chat_id: ChatId,
        emissions: &[HookEmission],
    ) -> bool {
        if !self.hooks_enabled() || !self.chat_hooks_allowed(chat_id) {
            return false;
        }
        let mut wrote = false;
        for em in emissions
            .iter()
            .filter(|e| {
                !(e.kind == "context" && e.event == "SessionStart") && !e.text.trim().is_empty()
            })
            .take(MAX_PERSISTED_EMISSIONS)
        {
            let target = format!("{}:{}", em.plugin_name, em.rule_id);
            let body = hook_chat_row_body(&em.event, &em.kind, &em.text);
            let content = format_hook_chat_row(&target, &body);
            match chats
                .append_message(chat_id, Role::System, content, Vec::new())
                .await
            {
                Ok(_) => wrote = true,
                Err(err) => {
                    tracing::warn!(
                        target: "plugin_hooks",
                        chat = %chat_id,
                        error = %err,
                        "failed to persist hook chat row"
                    );
                }
            }
        }
        wrote
    }
}
