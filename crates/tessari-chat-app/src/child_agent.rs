//! Shared child agent turn loop reusing the parent wire/tool protocol helpers.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, SystemTime};

use tessari_chat_core::chats::{ChatMessage, Role};
use tessari_chat_core::engines::{Engine, ToolSpec};
use tessari_chat_infrastructure::engines::encode_tool_turn_record;
use tessari_chat_infrastructure::tools::{
    close_terminal_sessions_for_owner, execute_tool_session, is_delegation_tool, is_read_only,
    shared_goal_store, GoalAuthority, SubProviderInfo, ToolSessionContext,
};
use tessari_chat_types::{ChatId, EngineId, MessageId};
use tessari_chat_ui::views::StreamEvent;
use tessari_chat_ui::ComposerMode;

#[derive(Clone)]
pub(crate) struct ChildContext {
    pub engine: Arc<dyn Engine>,
    pub engine_id: EngineId,
    pub model: String,
    pub working_dir: String,
    pub mode: ComposerMode,
    pub owner: String,
    pub cancel: Arc<AtomicBool>,
    pub ui_panel_port: Option<tessari_chat_infrastructure::tools::uipanel::SharedUiPanelPort>,
    pub parent_history: Vec<ChatMessage>,
    pub skill_roots: Vec<PathBuf>,
    pub providers: Vec<SubProviderInfo>,
    pub allowed_routes: Vec<(String, String)>,
}

pub(crate) struct ChildTurnOutput {
    pub text: String,
    pub cancelled: bool,
    pub finish_reason: Option<String>,
    pub messages: Vec<ChatMessage>,
}

pub(crate) fn child_offered_tools(mode: ComposerMode) -> Vec<ToolSpec> {
    if mode == ComposerMode::ChatOnly {
        return Vec::new();
    }
    tessari_chat_infrastructure::tools::tool_specs()
        .into_iter()
        .filter(|s| {
            !is_delegation_tool(&s.name)
                && !matches!(
                    s.name.as_str(),
                    "ask_user_question" | "get_goal" | "create_goal" | "update_goal"
                )
                && (mode != ComposerMode::ReadOnly || is_read_only(&s.name))
        })
        .collect()
}

pub(crate) fn completed_turn_prefix(messages: &[ChatMessage]) -> Vec<ChatMessage> {
    let last_user = messages
        .iter()
        .rposition(|m| m.role() == Role::User)
        .unwrap_or(0);
    messages[..last_user].to_vec()
}

async fn cancel_watch(
    cancel: &AtomicBool,
    parent_cancel: &AtomicBool,
    notify: &tokio::sync::Notify,
) {
    loop {
        if cancel.load(Ordering::Relaxed) || parent_cancel.load(Ordering::Relaxed) {
            return;
        }
        let fut = notify.notified();
        let _ = tokio::time::timeout(Duration::from_millis(25), fut).await;
    }
}

pub(crate) struct ChildTurnRequest {
    pub chat_id: ChatId,
    pub convo: Vec<ChatMessage>,
    pub system_text: String,
    pub tools: Vec<ToolSpec>,
    pub cancel: Arc<AtomicBool>,
    pub cancel_notify: Arc<tokio::sync::Notify>,
    pub child_owner: String,
}

pub(crate) async fn run_child_agent_turn(
    ctx: &ChildContext,
    req: ChildTurnRequest,
) -> Result<ChildTurnOutput, String> {
    let ChildTurnRequest {
        chat_id: child_chat_id,
        mut convo,
        system_text,
        tools,
        cancel,
        cancel_notify,
        child_owner,
    } = req;
    let cancel_arc = std::sync::Arc::clone(&cancel);
    let cancel = cancel.as_ref();
    let cancel_notify = cancel_notify.as_ref();
    let child_owner = child_owner.as_str();
    let mut cwd = ctx.working_dir.clone();
    let mut last_text = String::new();
    let mut last_finish: Option<String> = None;
    let noop_send: &(dyn Fn(std::result::Result<StreamEvent, String>) + Sync) = &|_| {};

    let mut guard = crate::loop_guard::LoopGuard::new();
    loop {
        if cancel.load(Ordering::Relaxed) || ctx.cancel.load(Ordering::Relaxed) {
            return Ok(ChildTurnOutput {
                text: last_text,
                cancelled: true,
                finish_reason: last_finish,
                messages: convo,
            });
        }
        let mut req_msgs = Vec::with_capacity(convo.len() + 1);
        if let Ok(sys) = ChatMessage::new(
            MessageId::new(),
            child_chat_id,
            Role::System,
            system_text.clone(),
            SystemTime::now(),
        ) {
            req_msgs.push(sys);
        }
        req_msgs.extend(convo.iter().cloned());
        let req = tessari_chat_core::engines::ChatRequest::new(
            child_chat_id,
            ctx.engine_id.clone(),
            req_msgs,
            ctx.model.clone(),
        )
        .map_err(|e| e.to_string())?
        .with_tools(tools.clone());

        let round_fut = crate::store::stream_round(&ctx.engine, req, noop_send, cancel);
        let cancel_fut = cancel_watch(cancel, &ctx.cancel, cancel_notify);
        tokio::pin!(round_fut);
        tokio::pin!(cancel_fut);
        let outcome = tokio::select! {
            biased;
            _ = &mut cancel_fut => {
                return Ok(ChildTurnOutput {
                    text: last_text,
                    cancelled: true,
                    finish_reason: last_finish,
                    messages: convo,
                });
            }
            r = &mut round_fut => r.map_err(|e| e.to_string())?,
        };

        let triples: Vec<(String, String, String)> = outcome
            .calls
            .iter()
            .map(|c| (c.id.clone(), c.name.clone(), c.arguments.clone()))
            .collect();
        let row_text = if triples.is_empty() {
            outcome.text.clone()
        } else {
            encode_tool_turn_record(&outcome.text, &triples)
        };
        let assistant_msg = ChatMessage::new(
            MessageId::new(),
            child_chat_id,
            Role::Assistant,
            row_text,
            SystemTime::now(),
        )
        .map_err(|e| e.to_string())?;
        convo.push(assistant_msg);
        last_text = outcome.text.clone();
        last_finish = outcome.finish_reason.clone();

        if outcome.calls.is_empty() {
            return Ok(ChildTurnOutput {
                text: last_text,
                cancelled: false,
                finish_reason: last_finish,
                messages: convo,
            });
        }

        let mut notices = Vec::new();
        for call in &outcome.calls {
            if let Some(reminder) = guard.observe_call(&call.name, &call.arguments) {
                notices.push(reminder);
            }
        }
        if guard.end_step().is_some() {
            return Ok(ChildTurnOutput {
                text: last_text,
                cancelled: false,
                finish_reason: Some("repeat_loop".to_string()),
                messages: convo,
            });
        }
        for call in &outcome.calls {
            let gate = crate::tool_gate::decide_tool_gate(
                ctx.mode,
                is_read_only(&call.name),
                false,
                cancel.load(Ordering::Relaxed) || ctx.cancel.load(Ordering::Relaxed),
            );
            let output_text = if matches!(
                gate,
                crate::tool_gate::ToolGateDecision::DenyChatOnly
                    | crate::tool_gate::ToolGateDecision::DenyReadOnly
                    | crate::tool_gate::ToolGateDecision::DenyCancelled
            ) {
                gate.refusal_text().to_string()
            } else {
                let name = call.name.clone();
                let args_json = call.arguments.clone();
                let wd = cwd.clone();
                let roots = ctx.skill_roots.clone();
                let owner_s = child_owner.to_string();
                let tool_cancel = std::sync::Arc::clone(&cancel_arc);
                let ui_port_for_child_call = ctx.ui_panel_port.clone();
                let ui_owner_for_child_call = ctx.owner.clone();
                let join = tokio::task::spawn_blocking(move || {
                    let tctx = ToolSessionContext {
                        ui_panel_port: ui_port_for_child_call,
                        ui_owner_chat_id: Some(ui_owner_for_child_call.as_str()),
                        owner: Some(owner_s.as_str()),
                        image_route: None,
                        goal_authority: GoalAuthority::DirectHuman,
                        goal_store: shared_goal_store(),
                        cancel: Some(tool_cancel),
                    };
                    execute_tool_session(&name, &args_json, Some(wd.as_str()), &roots, &tctx)
                });
                let ran = tokio::select! {
                    biased;
                    _ = cancel_watch(cancel, &ctx.cancel, cancel_notify) => None,
                    r = join => Some(r.map_err(|e| e.to_string())?),
                };
                match ran {
                    None => "error: tool call aborted before dispatch".to_string(),
                    Some(joined) => {
                        if let Some(new_dir) = joined.new_working_dir {
                            cwd = new_dir;
                        }
                        if let Some(notice) = joined.deferred_notice {
                            notices.push(notice);
                        }
                        match joined.result {
                            Ok(v) => v,
                            Err(e) => format!("error: {e}"),
                        }
                    }
                }
            };
            let tool_row_text =
                crate::store::tool_result_message(&call.name, &call.arguments, &output_text);
            let tmsg = ChatMessage::new(
                MessageId::new(),
                child_chat_id,
                Role::System,
                tool_row_text,
                SystemTime::now(),
            )
            .map_err(|e| e.to_string())?;
            convo.push(tmsg);
        }
        for n in notices {
            if let Ok(nm) = ChatMessage::new(
                MessageId::new(),
                child_chat_id,
                Role::System,
                n,
                SystemTime::now(),
            ) {
                convo.push(nm);
            }
        }
    }
}

pub(crate) fn cleanup_child_processes(child_owner: &str) {
    close_terminal_sessions_for_owner(Some(child_owner));
}
