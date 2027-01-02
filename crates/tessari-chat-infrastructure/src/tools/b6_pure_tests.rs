//! B6 pure schema, render, and domain validator tests (node-extracted oracles).

use serde_json::json;

use super::{
    check_subagent_model_fields, check_workflow_meta_statement, delegation_no_agent_fallback,
    is_delegation_tool, is_read_only, list_subagent_models_text, render_list_agents,
    render_subagent_settlement, render_workflow_background, render_workflow_result, tool_specs,
    validate_workflow_meta, workflow_stop_reason_error, AgentListRow, EffortInfo, SubModelInfo,
    SubProviderInfo, DSH_TOOL_SECTIONS, SUBAGENT_PROMPT_SECTION, WORKFLOW_PROMPT_SECTION,
};

const P_SUBAGENT: &str = r#"{"type":"object","properties":{"cwd":{"type":"string","description":"Initial child working directory. Relative paths use your current directory; omitted inherits it. Later directory changes in either agent are independent."},"description":{"type":"string","description":"A short (3-5 word) description of the delegated task, for display."},"prompt":{"type":"string","description":"The complete, self-contained task for the subagent. It does not share this conversation's context, so include everything it needs."},"provider":{"type":"string","description":"LLM provider route for the child. Supply together with model; omit both to use configured child defaults or inherit the parent route."},"model":{"type":"string","description":"Model id interpreted by provider. Supply together with provider; omit both to use configured child defaults or inherit the parent route."},"reasoning_effort":{"type":"string","description":"Adapter-owned reasoning effort for the effective child route. Omit to inherit a compatible configured/parent effort or use a newly selected model's default."}},"required":["description","prompt"]}"#;
const D_SUBAGENT: &str = "Delegate a self-contained task to a subagent (a separate agent that works in its own context) to offload focused, independent work \u{2014} research, a scoped implementation, an analysis \u{2014} so it does not consume this conversation's context. The subagent returns its result, not its intermediate steps. This tool starts an independently managed subagent and immediately returns its id. The runtime notifies you when it finishes. The child reports results with `send_message`; use `send_message` to steer it while running or continue its conversation after it finishes. Child LLM selection is optional. Omit `provider`, `model`, and `reasoning_effort` to use configured child defaults and inherit compatible missing values from the parent Agent. Supply `provider` and `model` together after using `list_subagent_models` to inspect advertised routes and efforts. Changing the effective route without naming an effort uses the selected model's default effort.";
const P_SUBAGENT_FORK: &str = r#"{"type":"object","properties":{"cwd":{"type":"string","description":"Initial child working directory. Relative paths use your current directory; omitted inherits it. Later directory changes in either agent are independent."},"description":{"type":"string","description":"A short (3-5 word) description of the delegated task, for display."},"prompt":{"type":"string","description":"The task for the subagent. It already sees this conversation's completed turns, so build on them freely and state only what is new."}},"required":["description","prompt"]}"#;
const D_SUBAGENT_FORK: &str = "Delegate a task to a subagent that inherits this conversation: a child agent seeded with all completed turns so far (it does not see the current in-flight turn). Use this when the subtask builds on this conversation's context \u{2014} a follow-up analysis, a review, a continuation \u{2014} without consuming this conversation's context for the work itself. You receive its result, not its intermediate steps. This tool starts an independently managed subagent and immediately returns its id. The runtime notifies you when it finishes. The child reports results with `send_message`; use `send_message` to steer it while running or continue its conversation after it finishes.";
const P_LIST_AGENTS: &str = r#"{"type":"object","properties":{"scope":{"type":"string","description":"children (default) lists direct children, which accept send_message in any status. descendants lists the whole tree below you with each entry's parent session id and depth; entries deeper than 1 accept only interrupt_agent.","enum":["children","descendants"]}}}"#;
const D_LIST_AGENTS: &str = "List subagents you started, with their ids, labels, and status. running means it is working; inactive means it is not currently working. You will be notified when a subagent finishes; there is no need to keep checking its status. Use send_message to continue the conversation.";
const P_SEND_MESSAGE: &str = r#"{"type":"object","properties":{"agent_id":{"type":"string","description":"The agent id of your direct continuable child, or your direct parent when you are a resident continuable child."},"message":{"type":"string","description":"The message to deliver to the agent."}},"required":["agent_id","message"]}"#;
const D_SEND_MESSAGE: &str = "Send a message to an agent. A working agent receives it at its next step; an idle agent starts a new turn with it. Returns delivery confirmation, not the agent's answer.";
const P_INTERRUPT_AGENT: &str = r#"{"type":"object","properties":{"agent_id":{"type":"string","description":"The id of an agent created under you: your direct child or a deeper descendant."}},"required":["agent_id"]}"#;
const D_INTERRUPT_AGENT: &str = "Ask a subagent to stop its current work. This call returns without waiting for it to stop. You can continue a local direct child's conversation later with send_message. External executions stop permanently and cannot receive follow-ups. Subagents it started will keep running.";
const P_LIST_SUBAGENT_MODELS: &str = r#"{"type":"object","properties":{"provider":{"type":"string","description":"Registered LLM provider id. Omit to list providers."},"model":{"type":"string","description":"Exact model id to inspect. Requires provider; omit to list that provider's advertised models."}}}"#;
const D_LIST_SUBAGENT_MODELS: &str = "Discover LLM routes for subagents without changing the current Agent. Call with no arguments to list registered providers, with `provider` to list its advertised models, or with `provider` and `model` to inspect that exact model and its reasoning efforts. Catalog membership is advisory: an adapter may accept an unlisted model id. Use the returned ids with a delegation tool's `provider`, `model`, and `reasoning_effort` fields.";
const P_WORKFLOW: &str = r#"{"type":"object","properties":{"script":{"type":"string","description":"The plain JavaScript body, not TypeScript and without an `export const meta` statement; top-level await is allowed. End with `return <value>`; the JSON-serializable value is this tool's result."},"meta":{"type":"object","description":"The workflow identity as plain JSON, not code.","additionalProperties":true,"properties":{"name":{"type":"string","description":"Short kebab-case workflow name."},"description":{"type":"string","description":"One-line description of what the workflow does."},"whenToUse":{"type":"string","description":"Optional guidance on when this workflow applies."},"phases":{"type":"array","description":"Optional phase declarations matched by phase() calls.","items":{"type":"object","additionalProperties":true,"properties":{"title":{"type":"string","description":"The phase title phase() calls match by exact string."},"detail":{"type":"string","description":"Optional one-line description of the phase."},"provider":{"type":"string","description":"Optional provider override this phase is expected to use."},"model":{"type":"string","description":"Optional model override this phase is expected to use."}},"required":["title"]}}},"required":["name","description"]},"args":{"type":"object","description":"Optional JSON input exposed to the script as the `args` global (wrap a bare list as a field, e.g. {\"files\": [...]}).","additionalProperties":true},"run_in_background":{"type":"boolean","description":"Run as a background job: return a job id immediately instead of waiting; the return value arrives with the completion notice."}},"required":["script","meta"]}"#;
const D_WORKFLOW: &str = "Run a JavaScript workflow script that orchestrates subagents at scale. Use this for work that fans out across many independent pieces \u{2014} an audit over many files, a migration, multi-angle research, adversarial verification of findings \u{2014} where you write the orchestration as a script instead of delegating turn by turn.\n\nScript-body hooks:\n- `agent(prompt, opts?): Promise<any>` \u{2014} run one subagent to completion. Without `opts.schema` it resolves to the child's final text; with `opts.schema` (an object-rooted JSON Schema using ONLY type/properties/required/additionalProperties/items/enum/const/oneOf) it resolves to the validated object. Resolves `null` when the child fails (filter with `.filter(Boolean)`). Other opts: `label` (display), `phase` (progress group), and independent `provider`/`model` LLM target overrides.\n- `pipeline(items, ...stages): Promise<any[]>` \u{2014} run each item through the stages independently with NO barrier between stages (prefer this for multi-stage work). Each stage receives `(prev, item, index)`. A stage throw drops that ITEM to `null` and skips its remaining stages.\n- `parallel(thunks): Promise<any[]>` \u{2014} run zero-argument functions concurrently and await ALL of them (a barrier; use only when a stage genuinely needs every prior result together). A throwing thunk resolves to `null`.\n- `phase(title)` \u{2014} start a progress phase; `log(message)` \u{2014} narrate progress; `args` \u{2014} the tool call's `args` input, verbatim.\n\nMisused hooks (bad arguments, unknown options, unsupported schemas, tripped caps) end the whole script instead of producing `null`. The script has no filesystem, network, timer, or Node.js APIs; the agents do the work.";

#[test]
fn b6_all_seven_schemas_descriptions_prompt_sections_match_node() {
    for (name, p, d) in [
        ("subagent", P_SUBAGENT, D_SUBAGENT),
        ("subagent_fork", P_SUBAGENT_FORK, D_SUBAGENT_FORK),
        ("list_agents", P_LIST_AGENTS, D_LIST_AGENTS),
        ("send_message", P_SEND_MESSAGE, D_SEND_MESSAGE),
        ("interrupt_agent", P_INTERRUPT_AGENT, D_INTERRUPT_AGENT),
        (
            "list_subagent_models",
            P_LIST_SUBAGENT_MODELS,
            D_LIST_SUBAGENT_MODELS,
        ),
        ("workflow", P_WORKFLOW, D_WORKFLOW),
    ] {
        assert!(is_delegation_tool(name));
        assert!(is_read_only(name), "{name} in Strata READ_ONLY_TOOLS");
        let s = tool_specs()
            .into_iter()
            .find(|s| s.name == name)
            .unwrap_or_else(|| panic!("missing spec {name}"));
        assert_eq!(s.parameters_json, p, "params drift for {name}");
        assert_eq!(s.description, d, "desc drift for {name}");
    }
    assert_eq!(
        tool_specs().len(),
        42,
        "35 dsh + read_skill_ref + draw_table + NotebookEdit + ReportFindings + 3 UI panel tools = 42"
    );
    assert_eq!(
        DSH_TOOL_SECTIONS.len(),
        13,
        "11 previous + tool:subagent + tool:workflow"
    );
    assert_eq!(SUBAGENT_PROMPT_SECTION, "Start independent delegations with `subagent` or `subagent_fork` together in one assistant message and continue useful work while they run. When only waiting for their results remains, end your turn instead of sleeping or polling; the next result starts a new turn.");
    assert_eq!(WORKFLOW_PROMPT_SECTION, "Use the workflow tool ONLY when the user explicitly asks for a workflow or for large multi-agent orchestration: you write a JavaScript script (the tool description documents the exact format) that fans work out across many subagents with phases and structured results. For one or two delegations, prefer plain subagent calls.");
    assert!(DSH_TOOL_SECTIONS.contains(&SUBAGENT_PROMPT_SECTION));
    assert!(DSH_TOOL_SECTIONS.contains(&WORKFLOW_PROMPT_SECTION));

    assert_eq!(
        super::describe_call(
            "subagent",
            r#"{"description":"Audit auth module","prompt":"long"}"#
        ),
        "Audit auth module"
    );
    assert_eq!(
        super::describe_call("send_message", r#"{"agent_id":"sa-1","message":"hi"}"#),
        "sa-1"
    );
    assert_eq!(
        super::describe_call("interrupt_agent", r#"{"agent_id":"sa-2"}"#),
        "sa-2"
    );
    assert_eq!(
        super::describe_call("list_subagent_models", r#"{"provider":"local"}"#),
        "local"
    );

    let no_agent =
        delegation_no_agent_fallback("subagent", &json!({"description":"d","prompt":"p"}));
    assert_eq!(
        no_agent,
        Err("subagent tool requires a calling agent (exec.agent was undefined)".to_string())
    );
    assert_eq!(
        delegation_no_agent_fallback(
            "workflow",
            &json!({"script":"return 1","meta":{"name":"a","description":"b"}})
        ),
        Err("workflow tool requires a calling agent (exec.agent was undefined)".to_string())
    );
    assert_eq!(
        delegation_no_agent_fallback("send_message", &json!({"agent_id":"a","message":"b"})),
        Err("send_message requires a calling agent (exec.agent was undefined)".to_string())
    );
    assert_eq!(
        delegation_no_agent_fallback("list_subagent_models", &json!({})),
        Err(
            "cannot discover child LLM routes because the `llm` service is unavailable".to_string()
        )
    );
    assert_eq!(
        delegation_no_agent_fallback("subagent", &json!({"description":"d"})),
        Err("invalid arguments: missing required property \"prompt\"".to_string()),
        "schema validation runs before no-agent refusal"
    );
}

#[test]
fn b6_list_agents_render_and_model_field_rules_match_source() {
    let rows = vec![
        AgentListRow {
            id: "sa-1".to_string(),
            label: "audit".to_string(),
            running: true,
            parent: Some("p-root".to_string()),
            depth: Some(1),
        },
        AgentListRow {
            id: "sa-2".to_string(),
            label: "review".to_string(),
            running: false,
            parent: Some("p-root".to_string()),
            depth: Some(2),
        },
    ];
    assert_eq!(
        render_list_agents("children", &rows),
        "sa-1 [running] \u{2014} audit\nsa-2 [inactive] \u{2014} review"
    );
    assert_eq!(
        render_list_agents("descendants", &rows),
        "sa-1 [running] parent=p-root depth=1 \u{2014} audit\nsa-2 [inactive] parent=p-root depth=2 \u{2014} review"
    );
    assert_eq!(render_list_agents("children", &[]), "(no subagents)");

    assert_eq!(
        check_subagent_model_fields(&json!({"provider":"p"}), false),
        Err("child model selection is disabled for this tool instance".to_string())
    );
    assert_eq!(
        check_subagent_model_fields(&json!({"provider":"p"}), true),
        Err("child LLM `provider` and `model` must be supplied together".to_string())
    );
    assert_eq!(
        check_subagent_model_fields(&json!({"provider":"","model":"m"}), true),
        Err("child LLM `provider` must be non-empty".to_string())
    );
    assert_eq!(
        check_subagent_model_fields(
            &json!({"provider":"p","model":"m","reasoning_effort":""}),
            true
        ),
        Err("child LLM `reasoning_effort` must be non-empty".to_string())
    );
    assert_eq!(
        check_subagent_model_fields(&json!({"provider":"p","model":"m"}), true),
        Ok(())
    );
}

#[test]
fn b6_list_subagent_models_pure_text_and_order_match_dsh() {
    let providers = vec![SubProviderInfo {
        id: "local".to_string(),
        name: "Local engine".to_string(),
        models: vec![SubModelInfo {
            id: "m1".to_string(),
            name: "Model One".to_string(),
            description: Some("fast local".to_string()),
            efforts: vec![
                EffortInfo {
                    id: "low".to_string(),
                    name: "Low".to_string(),
                    description: None,
                },
                EffortInfo {
                    id: "high".to_string(),
                    name: "High".to_string(),
                    description: Some("deep".to_string()),
                },
            ],
            default_effort: Some("low".to_string()),
        }],
    }];
    let routes = vec![("local".to_string(), "m1".to_string())];

    assert_eq!(
        list_subagent_models_text(&json!({"model":"m1"}), &providers, &routes),
        Err("`model` requires `provider`".to_string())
    );
    assert_eq!(
        list_subagent_models_text(&json!({"provider":""}), &providers, &routes),
        Err("`provider` must be non-empty".to_string())
    );
    assert_eq!(
        list_subagent_models_text(&json!({"provider":"unknown"}), &providers, &routes),
        Err("LLM provider \"unknown\" is not allowed for this Session".to_string())
    );
    assert_eq!(
        list_subagent_models_text(&json!({}), &providers, &routes).expect("providers ok"),
        "local \u{2014} Local engine"
    );
    assert_eq!(
        list_subagent_models_text(&json!({"provider":"local"}), &providers, &routes)
            .expect("models ok"),
        "local/m1 \u{2014} Model One: fast local"
    );
    assert_eq!(
        list_subagent_models_text(&json!({"provider":"local","model":"m1"}), &providers, &routes).expect("model ok"),
        "local/m1 \u{2014} Model One: fast local\nReasoning efforts:\nlow (default) \u{2014} Low\nhigh \u{2014} High: deep"
    );
    let allowed_unregistered = vec![("other".to_string(), "m9".to_string())];
    assert_eq!(
        list_subagent_models_text(
            &json!({"provider":"other"}),
            &providers,
            &allowed_unregistered
        ),
        Err("LLM provider \"other\" is not registered; available providers: (none)".to_string())
    );
}

#[test]
fn b6_workflow_meta_body_and_render_exact_strings() {
    assert_eq!(
        validate_workflow_meta(&json!(42)),
        Err("invalid meta: meta must be an object".to_string())
    );
    assert_eq!(
        validate_workflow_meta(&json!({"name":"","description":"ok","extra":1})),
        Err("invalid meta: meta.extra is not a recognized field (name/description/whenToUse/phases); meta.name must be a non-empty string".to_string())
    );
    assert_eq!(
        validate_workflow_meta(&json!({"name":"a","description":"b","phases":[{"title":""}]})),
        Err("invalid meta: meta.phases[0].title must be a non-empty string".to_string())
    );
    let valid = validate_workflow_meta(&json!({"name":"n","description":"d"})).expect("valid meta");
    assert_eq!(valid["name"], "n");

    assert_eq!(
        check_workflow_meta_statement("
  export   const meta = {};"),
        Err("workflow meta rides the `meta` request field, not the script: remove the `export const meta = {...}` statement from the body".to_string())
    );
    assert_eq!(
        check_workflow_meta_statement("const meta = 1; return meta;"),
        Ok(())
    );
    assert_eq!(check_workflow_meta_statement("return metaValue;"), Ok(()));

    let rendered = "abcdefghij".to_string();
    let out = render_workflow_result("demo", 1, &rendered, 4);
    assert_eq!(
        out,
        "workflow \"demo\" completed (1 agent).\nReturn value:\nabcd\n\u{2026} [truncated: 6 more characters]"
    );
    assert_eq!(
        render_workflow_result("demo", 2, "{\n  \"a\": 1\n}", 50_000),
        "workflow \"demo\" completed (2 agents).\nReturn value:\n{\n  \"a\": 1\n}"
    );
    assert_eq!(
        render_workflow_background("bg", "job-9"),
        "workflow \"bg\" started in the background as job job-9. Its return value arrives with the completion notice; check on it with job_output, stop it with job_kill."
    );
    assert_eq!(workflow_stop_reason_error("completed", None), None);
    assert_eq!(
        workflow_stop_reason_error("cancelled", Some("parent step aborted")),
        Some("workflow run was cancelled (parent step aborted)".to_string())
    );
    assert_eq!(
        workflow_stop_reason_error("cancelled", None),
        Some("workflow run was cancelled".to_string())
    );
    assert_eq!(
        workflow_stop_reason_error("error", None),
        Some("workflow run failed: unknown error".to_string())
    );

    assert_eq!(
        render_subagent_settlement("sa-7", "completed", "did work"),
        "Background subagent sa-7 finished and will do no further work unless you send it more. Its closing message: did work"
    );
    assert_eq!(
        render_subagent_settlement("sa-8", "aborted", ""),
        "Background subagent sa-8 was stopped before it finished. It left no closing message."
    );
    assert_eq!(
        render_subagent_settlement("sa-9", "error", "boom"),
        "Background subagent sa-9 failed before it finished. Its closing message: boom"
    );
}
