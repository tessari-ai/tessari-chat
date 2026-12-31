use crate::b6_support::{child_ctx, msg, run_rt, wait_until_calls, FakeEngine, FakeMode};

use std::sync::Arc;
use std::time::{Duration, Instant};

use serde_json::json;
use tessari_chat_core::chats::Role;
use tessari_chat_types::ChatId;
use tessari_chat_ui::ComposerMode;

use crate::child_agent::{child_offered_tools, completed_turn_prefix};
use crate::delegation_loop::{collect_subagent_turn_end, execute_delegation_loop_tool};
use crate::subagents::SubagentSupervisor;

#[test]
fn b6_subagent_spawn_delivers_exact_settlement_notice_once() {
    run_rt(async {
        tokio::time::timeout(Duration::from_secs(15), async {
            let fake = FakeEngine::new(FakeMode::Scripted, vec!["CHILD_ANSWER_77"]);
            let ctx = child_ctx(fake, "chat-owner-1", ComposerMode::Auto);
            let sup = Arc::new(SubagentSupervisor::new());
            let owner = "chat-owner-1";

            let spawned = sup.spawn("subagent", &json!({"description":"check thing","prompt":"do task"}), &ctx)
                .expect("spawn ok");
            let prefix = "started subagent ";
            assert!(spawned.starts_with(prefix), "render exact: {spawned}");
            let id = spawned[prefix.len()..].to_string();
            assert!(!id.is_empty());

            let notices = collect_subagent_turn_end(&sup, owner, &std::sync::atomic::AtomicBool::new(false), Duration::from_secs(10)).await;
            assert_eq!(
                notices,
                vec![format!(
                    "Background subagent {id} finished and will do no further work unless you send it more. Its closing message: CHILD_ANSWER_77"
                )],
                "exact createSettlementMessage text once"
            );
            assert!(sup.take_settled_notices(owner).is_empty(), "notice not delivered twice");
            assert!(!sup.has_running_children(owner));
            let listed = sup.list_agents(&json!({}), owner).expect("list ok");
            assert_eq!(listed, format!("{id} [inactive] \u{2014} check thing"));
        })
        .await
        .expect("scenario within timeout");
    });
}

#[test]
fn b6_send_message_resumes_idle_child_keeps_transcript_and_isolates_owner() {
    run_rt(async {
        tokio::time::timeout(Duration::from_secs(15), async {
            let fake = FakeEngine::new(FakeMode::Scripted, vec!["FIRST_REPLY", "SECOND_REPLY"]);
            let ctx = child_ctx(fake.clone(), "chat-owner-2", ComposerMode::Auto);
            let sup = Arc::new(SubagentSupervisor::new());
            let owner = "chat-owner-2";

            let spawned = sup.spawn("subagent", &json!({"description":"multi turn","prompt":"start"}), &ctx)
                .expect("spawn");
            let id = spawned["started subagent ".len()..].to_string();
            let first = collect_subagent_turn_end(&sup, owner, &std::sync::atomic::AtomicBool::new(false), Duration::from_secs(8)).await;
            assert_eq!(first.len(), 1);
            assert!(first[0].contains("FIRST_REPLY"), "{:?}", first);

            assert_eq!(
                sup.send_message(&id, "steer", "other-owner"),
                Err(format!("subagent \"{id}\" belongs to another parent session"))
            );
            assert_eq!(
                sup.send_message("sa-unknown-404", "hi", owner),
                Err("subagent \"sa-unknown-404\" has no supported continuation state and cannot be resumed; choose a different target".to_string())
            );

            let ack = sup.send_message(&id, "second question", owner).expect("send ok");
            assert_eq!(ack, format!("message delivered to agent {id}"));
            let second = collect_subagent_turn_end(&sup, owner, &std::sync::atomic::AtomicBool::new(false), Duration::from_secs(8)).await;
            assert_eq!(second.len(), 1);
            assert!(second[0].contains("SECOND_REPLY"), "second turn reply delivered: {:?}", second);
            assert!(second[0].contains("second question") || second[0].contains("SECOND_REPLY"));

            let lens = fake.hist_lens.lock().expect("lens");
            assert!(lens.len() >= 2 && lens[1] > lens[0], "child transcript grew on resume: {:?}", *lens);
        })
        .await
        .expect("scenario within timeout");
    });
}

#[test]
fn b6_interrupt_agent_stops_hung_child_stream_and_keeps_resumable() {
    run_rt(async {
        tokio::time::timeout(Duration::from_secs(15), async {
            let fake = FakeEngine::new(FakeMode::Hang, vec![]);
            let ctx = child_ctx(fake.clone(), "chat-owner-3", ComposerMode::Auto);
            let sup = Arc::new(SubagentSupervisor::new());
            let owner = "chat-owner-3";

            let spawned = sup.spawn("subagent", &json!({"description":"hang task","prompt":"hang"}), &ctx)
                .expect("spawn");
            let id = spawned["started subagent ".len()..].to_string();
            wait_until_calls(&fake, 1).await;

            assert_eq!(
                sup.interrupt(&id, "stranger-owner"),
                Err(format!("subagent \"{id}\" is not a live descendant of agent \"stranger-owner\""))
            );
            let ack = sup.interrupt(&id, owner).expect("interrupt accepted");
            assert_eq!(ack, format!("interrupt requested for agent {id}"));

            let notices = collect_subagent_turn_end(&sup, owner, &std::sync::atomic::AtomicBool::new(false), Duration::from_secs(6)).await;
            assert_eq!(notices.len(), 1, "interrupted child settled notice: {notices:?}");
            assert_eq!(
                notices[0],
                format!("Background subagent {id} was stopped before it finished. It left no closing message.")
            );
            assert_eq!(
                sup.interrupt("sa-not-present", owner).expect("unknown interrupt ok"),
                "interrupt requested for agent sa-not-present"
            );
        })
        .await
        .expect("scenario within timeout");
    });
}

#[test]
fn b6_child_tools_depth_cap_loop_entry_and_subagent_active_limit() {
    run_rt(async {
        tokio::time::timeout(Duration::from_secs(20), async {
            let auto_tools = child_offered_tools(ComposerMode::Auto);
            for forbidden in ["subagent", "subagent_fork", "workflow", "ask_user_question"] {
                assert!(auto_tools.iter().all(|t| t.name != forbidden), "{forbidden} excluded from child tools");
            }
            let ro_tools = child_offered_tools(ComposerMode::ReadOnly);
            assert!(ro_tools.iter().all(|t| tessari_chat_infrastructure::tools::is_read_only(&t.name)));
            assert!(!ro_tools.is_empty());

            let cid = ChatId::new();
            let hist = vec![
                msg(cid, Role::User, "first user"),
                msg(cid, Role::Assistant, "first answer"),
                msg(cid, Role::User, "current turn user"),
                msg(cid, Role::Assistant, "\u{2692} partial tool row"),
            ];
            let prefix = completed_turn_prefix(&hist);
            assert_eq!(prefix.len(), 2, "fork seed stops before current user turn");
            assert_eq!(prefix[0].content(), "first user");

            let loop_fake = FakeEngine::new(FakeMode::Scripted, vec!["LOOP_CHILD_DONE"]);
            let loop_ctx = child_ctx(loop_fake, "chat-owner-loop", ComposerMode::Auto);
            let loop_sup = Arc::new(SubagentSupervisor::new());
            let spawn_res = execute_delegation_loop_tool(
                "subagent",
                &json!({"description":"loop delegation","prompt":"work"}),
                &loop_ctx,
                &loop_sup,
            )
            .await
            .expect("loop subagent dispatch ok");
            assert!(spawn_res.starts_with("started subagent "), "loop render: {spawn_res}");
            let ln = collect_subagent_turn_end(&loop_sup, "chat-owner-loop", &std::sync::atomic::AtomicBool::new(false), Duration::from_secs(8)).await;
            assert!(ln.len() == 1 && ln[0].contains("LOOP_CHILD_DONE"));

            let cap_fake = FakeEngine::new(FakeMode::Hang, vec![]);
            let cap_ctx = child_ctx(cap_fake.clone(), "cap-owner", ComposerMode::Auto);
            let cap_sup = Arc::new(SubagentSupervisor::new());
            let mut ids = Vec::new();
            for _ in 0..4 {
                let out = cap_sup.spawn("subagent", &json!({"description":"slot","prompt":"p"}), &cap_ctx).expect("within 4 slots");
                ids.push(out["started subagent ".len()..].to_string());
            }
            let over = cap_sup.spawn("subagent", &json!({"description":"slot5","prompt":"p"}), &cap_ctx);
            assert_eq!(
                over,
                Err("subagent limit reached (active child limit: 4); wait for an existing child to finish or complete this work with the current agents".to_string())
            );
            cap_sup.cancel_all_for_owner("cap-owner");
            let cancel_deadline = Instant::now() + Duration::from_secs(2);
            while cap_sup.has_running_children("cap-owner") && Instant::now() < cancel_deadline {
                let _ = tokio::time::timeout(Duration::from_millis(25), std::future::pending::<()>()).await;
            }
            assert!(!cap_sup.has_running_children("cap-owner"), "cancel_all stops running children promptly");
            let _ = ids;
        })
        .await
        .expect("scenario within timeout");
    });
}

#[test]
fn b6_loop_fork_seeding_models_catalog_and_non_loop_fallbacks() {
    run_rt(async {
        tokio::time::timeout(Duration::from_secs(15), async {
            let engine_id = tessari_chat_types::EngineId::new("strata");
            let (providers, routes) =
                crate::delegation_loop::default_route_catalog("qwen4-35b", &engine_id, "Strata Local");
            assert_eq!(providers[0].id, "strata");
            assert_eq!(providers[0].name, "Strata Local");
            assert_eq!(routes, vec![("strata".to_string(), "qwen4-35b".to_string())]);

            let fake = FakeEngine::new(FakeMode::Scripted, vec!["R1", "R2", "R3", "R4"]);
            let mut ctx = child_ctx(fake.clone(), "fork-owner", ComposerMode::Auto);
            let cid = ChatId::new();
            ctx.parent_history = vec![
                msg(cid, Role::User, "u1"),
                msg(cid, Role::Assistant, "a1"),
                msg(cid, Role::User, "u2-current"),
                msg(cid, Role::Assistant, "a2-partial"),
            ];
            ctx.providers = providers;
            ctx.allowed_routes = routes;
            let sup = Arc::new(SubagentSupervisor::new());

            let models_out = execute_delegation_loop_tool(
                "list_subagent_models",
                &json!({}),
                &ctx,
                &sup,
            )
            .await
            .expect("list_subagent_models loop ok");
            assert_eq!(models_out, "strata \u{2014} Strata Local");
            let models_detail = execute_delegation_loop_tool(
                "list_subagent_models",
                &json!({"provider":"strata","model":"qwen4-35b"}),
                &ctx,
                &sup,
            )
            .await
            .expect("model detail ok");
            assert_eq!(models_detail, "strata/qwen4-35b \u{2014} qwen4-35b\nReasoning efforts:\n(no advertised reasoning efforts)");
            assert_eq!(
                execute_delegation_loop_tool(
                    "list_subagent_models",
                    &json!({"model":"qwen4-35b"}),
                    &ctx,
                    &sup,
                )
                .await,
                Err("`model` requires `provider`".to_string())
            );

            let plain_out = execute_delegation_loop_tool(
                "subagent",
                &json!({"description":"plain","prompt":"task plain"}),
                &ctx,
                &sup,
            )
            .await
            .expect("plain spawn");
            let plain_id = plain_out["started subagent ".len()..].to_string();
            let _ = collect_subagent_turn_end(&sup, "fork-owner", &std::sync::atomic::AtomicBool::new(false), Duration::from_secs(5)).await;

            let fork_out = execute_delegation_loop_tool(
                "subagent_fork",
                &json!({"description":"forked","prompt":"task fork"}),
                &ctx,
                &sup,
            )
            .await
            .expect("fork spawn");
            let fork_id = fork_out["started subagent ".len()..].to_string();
            let _ = collect_subagent_turn_end(&sup, "fork-owner", &std::sync::atomic::AtomicBool::new(false), Duration::from_secs(5)).await;

            let lens = fake.hist_lens.lock().expect("lens").clone();
            assert!(lens.len() >= 2, "both children called engine: {lens:?}");
            assert_eq!(lens[0], 2, "plain child: system + prompt only");
            assert_eq!(lens[1], 4, "fork child: system + 2 completed turns + prompt");

            let listed = execute_delegation_loop_tool(
                "list_agents",
                &json!({"scope":"descendants"}),
                &ctx,
                &sup,
            )
            .await
            .expect("list_agents descendants");
            assert!(listed.contains(&format!("{plain_id} [inactive] parent=fork-owner depth=1")), "{listed}");
            assert!(listed.contains(&format!("{fork_id} [inactive] parent=fork-owner depth=1")), "{listed}");

            assert_eq!(
                tessari_chat_infrastructure::tools::execute_tool("list_agents", "{}", None),
                Err("list_agents requires a calling agent (exec.agent was undefined)".to_string())
            );
            assert_eq!(
                tessari_chat_infrastructure::tools::execute_tool("list_subagent_models", "{}", None),
                Err("cannot discover child LLM routes because the `llm` service is unavailable".to_string())
            );
        })
        .await
        .expect("fork/models scenario within timeout");
    });
}

#[test]
fn subagent_cancel_all_stops_running_children_of_all_owners() {
    run_rt(async {
        tokio::time::timeout(Duration::from_secs(10), async {
            let fake = FakeEngine::new(FakeMode::Hang, vec![]);
            let ctx_a = child_ctx(fake.clone(), "owner-a", ComposerMode::Auto);
            let mut ctx_b = child_ctx(fake, "owner-b", ComposerMode::Auto);
            ctx_b.owner = "owner-b".to_string();
            let sup = Arc::new(SubagentSupervisor::new());
            sup.spawn(
                "subagent",
                &json!({"description":"a","prompt":"pa"}),
                &ctx_a,
            )
            .expect("spawn a");
            sup.spawn(
                "subagent",
                &json!({"description":"b","prompt":"pb"}),
                &ctx_b,
            )
            .expect("spawn b");
            assert!(sup.has_running_children("owner-a") && sup.has_running_children("owner-b"));
            sup.cancel_all();
            let deadline = Instant::now() + Duration::from_secs(2);
            while (sup.has_running_children("owner-a") || sup.has_running_children("owner-b"))
                && Instant::now() < deadline
            {
                let _ =
                    tokio::time::timeout(Duration::from_millis(20), std::future::pending::<()>())
                        .await;
            }
            assert!(
                !sup.has_running_children("owner-a") && !sup.has_running_children("owner-b"),
                "cancel_all stops children across every owner"
            );
        })
        .await
        .expect("cancel_all scenario within timeout");
    });
}
