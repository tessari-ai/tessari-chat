//! Continuable owner-isolated subagent supervisor on the loaded chat engine.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use serde_json::Value;
use tessari_chat_core::chats::{ChatMessage, Role};
use tessari_chat_types::{ChatId, MessageId};
use tokio::sync::Notify;

use tessari_chat_infrastructure::tools::{
    check_subagent_model_fields, render_list_agents, render_subagent_settlement,
    validate_delegation_args, AgentListRow,
};

use crate::child_agent::{
    child_offered_tools, cleanup_child_processes, completed_turn_prefix, run_child_agent_turn,
    ChildContext, ChildTurnRequest,
};

const MAX_ACTIVE_CHILDREN: usize = 4;
const MAX_TURNS_PER_WORKER: u32 = 16;

struct SubData {
    running: bool,
    inbox: Vec<String>,
    messages: Vec<ChatMessage>,
    stop_kind: String,
    last_text: String,
    notice_sent: bool,
    turns: u32,
    suppressed: bool,
}

struct SubagentHandle {
    id: String,
    owner: String,
    label: String,
    chat_id: ChatId,
    system_text: String,
    ctx: ChildContext,
    turn_cancel: Arc<std::sync::atomic::AtomicBool>,
    turn_notify: Arc<Notify>,
    data: Mutex<SubData>,
}

pub(crate) struct SubagentSupervisor {
    entries: Mutex<Vec<Arc<SubagentHandle>>>,
    next_id: AtomicU64,
    notify: Arc<Notify>,
    stopping_owners: Mutex<std::collections::BTreeSet<String>>,
    seen_notification_ids: Mutex<std::collections::BTreeSet<String>>,
}

pub(crate) fn shared_subagents() -> Arc<SubagentSupervisor> {
    static SUP: std::sync::OnceLock<Arc<SubagentSupervisor>> = std::sync::OnceLock::new();
    Arc::clone(SUP.get_or_init(|| Arc::new(SubagentSupervisor::new())))
}

impl SubagentSupervisor {
    pub(crate) fn new() -> Self {
        Self {
            entries: Mutex::new(Vec::new()),
            next_id: AtomicU64::new(1),
            notify: Arc::new(Notify::new()),
            stopping_owners: Mutex::new(std::collections::BTreeSet::new()),
            seen_notification_ids: Mutex::new(std::collections::BTreeSet::new()),
        }
    }

    fn lock_entries(&self) -> MutexGuard<'_, Vec<Arc<SubagentHandle>>> {
        self.entries
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    pub(crate) fn spawn(
        &self,
        tool_name: &str,
        args: &Value,
        ctx: &ChildContext,
    ) -> Result<String, String> {
        validate_delegation_args(tool_name, args)?;
        if !depth_allowed(ctx.owner.as_str(), MAX_SUBAGENT_DEPTH) {
            return Err(format!(
                "subagent depth limit reached (max depth {MAX_SUBAGENT_DEPTH}); finish inline or consolidate work instead of nesting deeper"
            ));
        }
        let model_enabled = tool_name == "subagent";
        check_subagent_model_fields(args, model_enabled)?;
        if model_enabled && args.get("provider").is_some() {
            let p = args.get("provider").and_then(Value::as_str).unwrap_or("");
            let m = args.get("model").and_then(Value::as_str).unwrap_or("");
            if !ctx.allowed_routes.iter().any(|(rp, rm)| rp == p && rm == m) {
                return Err(format!(
                    "child LLM route \"{p}/{m}\" is not allowed for this Session"
                ));
            }
        }
        let owner = ctx.owner.as_str();
        {
            let entries = self.lock_entries();
            let active = entries
                .iter()
                .filter(|h| h.owner == owner)
                .filter(|h| h.data.lock().map(|d| d.running).unwrap_or(false))
                .count();
            if active >= MAX_ACTIVE_CHILDREN {
                return Err(format!(
                    "subagent limit reached (active child limit: {MAX_ACTIVE_CHILDREN}); wait for an existing child to finish or complete this work with the current agents"
                ));
            }
        }

        let n = self.next_id.fetch_add(1, Ordering::Relaxed);
        let id = format!("sa-{n}");
        let label = args
            .get("description")
            .and_then(Value::as_str)
            .unwrap_or("subagent task")
            .to_string();
        let prompt = args
            .get("prompt")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let mut initial_messages = if tool_name == "subagent_fork" {
            completed_turn_prefix(&ctx.parent_history)
        } else {
            Vec::new()
        };
        let chat_id = ChatId::new();
        let user_msg = ChatMessage::new(
            MessageId::new(),
            chat_id,
            Role::User,
            prompt,
            std::time::SystemTime::now(),
        )
        .map_err(|e| e.to_string())?;
        initial_messages.push(user_msg);

        let system_text = format!(
            "You are subagent {id} handling a delegated task for your parent agent. Work autonomously inside your working directory and finish with one concise, self-contained closing message that contains your complete result (your parent receives that closing message, not your intermediate steps). Do not spawn other subagents."
        );
        let handle = Arc::new(SubagentHandle {
            id: id.clone(),
            owner: owner.to_string(),
            label,
            chat_id,
            system_text,
            ctx: ctx.clone(),
            turn_cancel: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            turn_notify: Arc::new(Notify::new()),
            data: Mutex::new(SubData {
                running: true,
                inbox: Vec::new(),
                messages: initial_messages,
                stop_kind: "completed".to_string(),
                last_text: String::new(),
                notice_sent: false,
                turns: 0,
                suppressed: false,
            }),
        });
        self.lock_entries().push(handle.clone());
        let notify = Arc::clone(&self.notify);
        tokio::spawn(run_worker(handle, notify));
        Ok(format!("started subagent {id}"))
    }

    pub(crate) fn list_agents(&self, args: &Value, owner: &str) -> Result<String, String> {
        validate_delegation_args("list_agents", args)?;
        let scope = args
            .get("scope")
            .and_then(Value::as_str)
            .unwrap_or("children");
        let entries = self.lock_entries();
        let mut rows: Vec<AgentListRow> = Vec::new();
        for h in entries.iter().filter(|h| h.owner == owner) {
            let running = h.data.lock().map(|d| d.running).unwrap_or(false);
            rows.push(AgentListRow {
                id: h.id.clone(),
                label: h.label.clone(),
                running,
                parent: if scope == "descendants" {
                    Some(owner.to_string())
                } else {
                    None
                },
                depth: if scope == "descendants" {
                    Some(1)
                } else {
                    None
                },
            });
        }
        Ok(render_list_agents(scope, &rows))
    }

    pub(crate) fn send_message(
        &self,
        agent_id: &str,
        message: &str,
        owner: &str,
    ) -> Result<String, String> {
        validate_delegation_args(
            "send_message",
            &serde_json::json!({"agent_id": agent_id, "message": message}),
        )?;
        let handle = {
            let entries = self.lock_entries();
            entries.iter().find(|h| h.id == agent_id).cloned()
        };
        let Some(handle) = handle else {
            return Err(format!(
                "subagent \"{agent_id}\" has no supported continuation state and cannot be resumed; choose a different target"
            ));
        };
        if handle.owner != owner {
            return Err(format!(
                "subagent \"{agent_id}\" belongs to another parent session"
            ));
        }
        let start_new = {
            let mut d = handle
                .data
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            d.inbox
                .push(format!("Agent {owner} sent a message: {message}"));
            let start = !d.running;
            if start {
                d.running = true;
                d.notice_sent = false;
                handle
                    .turn_cancel
                    .store(false, std::sync::atomic::Ordering::Relaxed);
            }
            start
        };
        if start_new {
            let h = Arc::clone(&handle);
            let notify = Arc::clone(&self.notify);
            tokio::spawn(run_worker(h, notify));
        }
        Ok(format!("message delivered to agent {agent_id}"))
    }

    pub(crate) fn interrupt(&self, agent_id: &str, owner: &str) -> Result<String, String> {
        validate_delegation_args(
            "interrupt_agent",
            &serde_json::json!({"agent_id": agent_id}),
        )?;
        if agent_id == owner {
            return Err(format!("agent \"{owner}\" cannot interrupt itself"));
        }
        let handle = {
            let entries = self.lock_entries();
            entries.iter().find(|h| h.id == agent_id).cloned()
        };
        if let Some(h) = handle {
            if h.owner != owner {
                return Err(format!(
                    "subagent \"{agent_id}\" is not a live descendant of agent \"{owner}\""
                ));
            }
            h.turn_cancel
                .store(true, std::sync::atomic::Ordering::Relaxed);
            h.turn_notify.notify_waiters();
        }
        Ok(format!("interrupt requested for agent {agent_id}"))
    }

    pub(crate) fn take_settled_notices(&self, owner: &str) -> Vec<String> {
        let is_stopping = self
            .stopping_owners
            .lock()
            .map(|s| s.contains(owner))
            .unwrap_or(false);
        if is_stopping {
            return Vec::new();
        }
        let candidates: Vec<(String, String)> = {
            let entries = self.lock_entries();
            let mut out = Vec::new();
            for h in entries.iter().filter(|h| h.owner == owner) {
                if let Ok(mut d) = h.data.lock() {
                    if !d.running && !d.notice_sent && !d.suppressed {
                        d.notice_sent = true;
                        let nid = format!("{}-t{}", settlement_notification_id(&h.id), d.turns);
                        let text = render_subagent_settlement(&h.id, &d.stop_kind, &d.last_text);
                        out.push((nid, text));
                    }
                }
            }
            out
        };
        let ids: Vec<String> = candidates.iter().map(|(id, _)| id.clone()).collect();
        let mut seen = self
            .seen_notification_ids
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let fresh_ids = filter_new_notification_ids(&ids, &mut seen);
        drop(seen);
        let keep: std::collections::BTreeSet<String> = fresh_ids.into_iter().collect();
        candidates
            .into_iter()
            .filter(|(id, _)| keep.contains(id))
            .map(|(_, text)| text)
            .collect()
    }

    pub(crate) fn has_running_children(&self, owner: &str) -> bool {
        self.lock_entries()
            .iter()
            .filter(|h| h.owner == owner)
            .any(|h| h.data.lock().map(|d| d.running).unwrap_or(false))
    }

    pub(crate) fn cancel_all_for_owner(&self, owner: &str) {
        for h in self.tree_handles(owner) {
            h.turn_cancel
                .store(true, std::sync::atomic::Ordering::Relaxed);
            h.turn_notify.notify_waiters();
        }
        self.notify.notify_waiters();
    }

    pub(crate) fn cancel_all(&self) {
        let handles: Vec<_> = self.lock_entries().iter().cloned().collect();
        for h in handles {
            h.turn_cancel.store(true, Ordering::Relaxed);
            h.turn_notify.notify_waiters();
        }
        self.notify.notify_waiters();
    }

    pub(crate) fn notify(&self) -> Arc<Notify> {
        Arc::clone(&self.notify)
    }
}

async fn run_worker(handle: Arc<SubagentHandle>, notify: Arc<Notify>) {
    for turn_idx in 0..MAX_TURNS_PER_WORKER {
        let pending_input: Vec<String> = {
            let mut d = handle
                .data
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if handle.turn_cancel.load(Ordering::Relaxed) || (d.inbox.is_empty() && turn_idx > 0) {
                d.running = false;
                break;
            }
            std::mem::take(&mut d.inbox)
        };
        for text in pending_input {
            if let Ok(m) = ChatMessage::new(
                MessageId::new(),
                handle.chat_id,
                Role::User,
                text,
                std::time::SystemTime::now(),
            ) {
                if let Ok(mut d) = handle.data.lock() {
                    d.messages.push(m);
                }
            }
        }
        if let Ok(mut d) = handle.data.lock() {
            d.turns = d.turns.saturating_add(1);
        }
        let convo = handle
            .data
            .lock()
            .map(|d| d.messages.clone())
            .unwrap_or_default();
        let child_owner = format!("{}::{}", handle.owner, handle.id);
        let mut child_ctx = handle.ctx.clone();
        child_ctx.owner = child_owner.clone();
        let tools = child_offered_tools(child_ctx.mode);
        let result = run_child_agent_turn(
            &child_ctx,
            ChildTurnRequest {
                chat_id: handle.chat_id,
                convo,
                system_text: handle.system_text.clone(),
                tools,
                cancel: handle.turn_cancel.clone(),
                cancel_notify: handle.turn_notify.clone(),
                child_owner: child_owner.clone(),
            },
        )
        .await;

        cleanup_child_processes(&child_owner);
        {
            let mut d = handle
                .data
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            match result {
                Ok(out) => {
                    d.messages = out.messages;
                    d.last_text = out.text;
                    d.stop_kind = if out.cancelled {
                        "aborted".to_string()
                    } else if matches!(out.finish_reason.as_deref(), Some("length" | "max_tokens"))
                    {
                        "max-tokens".to_string()
                    } else {
                        "completed".to_string()
                    };
                }
                Err(e) => {
                    d.last_text = String::new();
                    d.stop_kind = "error".to_string();
                    tracing::debug!(subagent = %handle.id, error = %e, "subagent turn failed");
                }
            }
            // Only continue immediately when the active turn ended cleanly (not cancelled)
            let cancelled_turn = d.stop_kind == "aborted";
            d.running = !(cancelled_turn
                || d.inbox.is_empty()
                || turn_idx.saturating_add(1) >= MAX_TURNS_PER_WORKER);
        }
        if !handle.data.lock().map(|d| d.running).unwrap_or(false) {
            break;
        }
    }
    notify.notify_waiters();
}

impl SubagentSupervisor {
    fn tree_handles(&self, owner: &str) -> Vec<Arc<SubagentHandle>> {
        let prefix = format!("{owner}::");
        let mut by_id: std::collections::BTreeMap<String, Arc<SubagentHandle>> =
            std::collections::BTreeMap::new();
        {
            let entries = self.lock_entries();
            for h in entries.iter() {
                if h.owner == owner || h.owner.starts_with(&prefix) {
                    by_id.insert(h.id.clone(), Arc::clone(h));
                }
            }
        }
        by_id.into_values().collect()
    }

    #[cfg(test)]
    pub(crate) fn collect_descendant_handles_for_owner(&self, owner: &str) -> Vec<String> {
        self.tree_handles(owner)
            .into_iter()
            .map(|h| h.id.clone())
            .collect()
    }

    pub(crate) fn stop_owner_tree_quietly(&self, owner: &str) {
        {
            let mut stopping = self
                .stopping_owners
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            stopping.insert(owner.to_string());
        }
        for h in self.tree_handles(owner) {
            if let Ok(mut d) = h.data.lock() {
                d.suppressed = true;
            }
        }
        self.cancel_all_for_owner(owner);
    }

    pub(crate) fn clear_stopping_for_new_prompt(&self, owner: &str) {
        if let Ok(mut stopping) = self.stopping_owners.lock() {
            stopping.remove(owner);
        }
    }

    #[cfg(test)]
    pub(crate) fn insert_test_handle(
        &self,
        id: &str,
        owner: &str,
        running: bool,
        stop_kind: &str,
        last_text: &str,
    ) {
        let ctx = crate::b6_support::child_ctx(
            crate::b6_support::FakeEngine::new(crate::b6_support::FakeMode::Hang, vec![]),
            owner,
            tessari_chat_ui::ComposerMode::ChatOnly,
        );
        let handle = Arc::new(SubagentHandle {
            id: id.to_string(),
            owner: owner.to_string(),
            label: String::new(),
            chat_id: ChatId::new(),
            system_text: String::new(),
            ctx,
            turn_cancel: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            turn_notify: Arc::new(tokio::sync::Notify::new()),
            data: Mutex::new(SubData {
                running,
                inbox: Vec::new(),
                messages: Vec::new(),
                stop_kind: stop_kind.to_string(),
                last_text: last_text.to_string(),
                notice_sent: false,
                turns: 0,
                suppressed: false,
            }),
        });
        self.lock_entries().push(handle);
    }

    #[cfg(test)]
    pub(crate) fn turn_cancel_for_test(&self, id: &str) -> bool {
        self.lock_entries()
            .iter()
            .find(|h| h.id == id)
            .map(|h| h.turn_cancel.load(std::sync::atomic::Ordering::Relaxed))
            .unwrap_or(false)
    }

    #[cfg(test)]
    pub(crate) fn set_handle_settled_for_test(&self, id: &str, stop_kind: &str, last_text: &str) {
        for h in self.lock_entries().iter().filter(|h| h.id == id) {
            if let Ok(mut d) = h.data.lock() {
                d.running = false;
                d.stop_kind = stop_kind.to_string();
                d.last_text = last_text.to_string();
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn is_owner_stopping_for_test(&self, owner: &str) -> bool {
        self.stopping_owners
            .lock()
            .map(|s| s.contains(owner))
            .unwrap_or(false)
    }
}

pub(crate) const MAX_SUBAGENT_DEPTH: usize = 4;

pub(crate) const MAX_SEEN_NOTIFICATION_IDS: usize = 4_096;

pub(crate) fn owner_nesting_depth(owner: &str) -> usize {
    owner
        .split("::")
        .filter(|seg| {
            seg.strip_prefix("sa-").is_some_and(|suffix| {
                !suffix.is_empty() && suffix.chars().all(|c| c.is_ascii_digit())
            })
        })
        .count()
}

pub(crate) fn depth_allowed(parent_owner: &str, max_depth: usize) -> bool {
    owner_nesting_depth(parent_owner).saturating_add(1) <= max_depth
}

pub(crate) fn filter_new_notification_ids(
    ids: &[String],
    seen: &mut std::collections::BTreeSet<String>,
) -> Vec<String> {
    let mut fresh = Vec::new();
    let mut batch_seen = std::collections::BTreeSet::new();
    for id in ids {
        if seen.contains(id) || !batch_seen.insert(id.clone()) {
            continue;
        }
        while seen.len() >= MAX_SEEN_NOTIFICATION_IDS {
            let Some(oldest) = seen.iter().next().cloned() else {
                break;
            };
            seen.remove(&oldest);
        }
        seen.insert(id.clone());
        fresh.push(id.clone());
    }
    fresh
}

pub(crate) fn settlement_notification_id(child_handle_id: &str) -> String {
    format!("subagent-{child_handle_id}-settle")
}
