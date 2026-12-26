//! End-to-end agent loop tests driving StorageStore.stream_reply through the
//! real OpenAiCompatibleEngine against scripted loopback SSE responses and an
//! in-memory TessariKV store. Asserts wire JSON bodies, persisted DB message
//! roles/order, loop termination and cancellation.

use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{sync_channel, Receiver, SyncSender};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::Duration;

use futures::StreamExt;
use tessari_chat_app::{StorageServices, StorageStore};
use tessari_chat_core::chats::Role;
use tessari_chat_infrastructure::engines::OpenAiCompatibleEngine;
use tessari_chat_infrastructure::models_discovery::ModelDiscovery;
use tessari_chat_storage::Storage;
use tessari_chat_types::{ChatId, EngineId};
use tessari_chat_ui::views::{ChatStore, StreamEvent};
use tessari_chat_ui::{ComposerEffort, ComposerMode};

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

// Blocking I/O on a dedicated std::thread with nonblocking accept and a stop
// flag, so Drop/join never blocks if fewer requests arrive than scripted.
struct ScriptedHttp {
    base_url: String,
    bodies: Receiver<serde_json::Value>,
    stop: Arc<std::sync::atomic::AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl ScriptedHttp {
    fn finish(mut self) {
        self.stop.store(true, std::sync::atomic::Ordering::SeqCst);
        if let Some(handle) = self.handle.take() {
            handle.thread().unpark();
            let _ = handle.join();
        }
    }
}

impl Drop for ScriptedHttp {
    fn drop(&mut self) {
        self.stop.store(true, std::sync::atomic::Ordering::SeqCst);
        if let Some(handle) = self.handle.take() {
            handle.thread().unpark();
            let _ = handle.join();
        }
    }
}

fn handle_one_connection(
    mut stream: std::net::TcpStream,
    sse_body: &str,
    tx: &SyncSender<serde_json::Value>,
) -> bool {
    // macOS/BSD inherits O_NONBLOCK from the listener; restore blocking mode so
    // SO_RCVTIMEO/SO_SNDTIMEO apply and a client scheduled between connect() and
    // write() does not look like an immediate EOF.
    let _ = stream.set_nonblocking(false);
    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));
    let mut buf = Vec::new();
    let mut tmp = [0u8; 16384];
    loop {
        let n = match stream.read(&mut tmp) {
            Ok(0) => return false,
            Ok(n) => n,
            Err(error)
                if error.kind() == std::io::ErrorKind::WouldBlock
                    || error.kind() == std::io::ErrorKind::Interrupted =>
            {
                continue;
            }
            Err(_) => return false,
        };
        buf.extend_from_slice(&tmp[..n]);
        if let Some(pos) = find_subslice(&buf, b"\r\n\r\n") {
            let head = String::from_utf8_lossy(&buf[..pos]).into_owned();
            let content_len = head
                .lines()
                .find_map(|line| {
                    let (key, value) = line.split_once(':')?;
                    key.eq_ignore_ascii_case("content-length")
                        .then(|| value.trim().parse::<usize>().ok())
                        .flatten()
                })
                .unwrap_or(0);
            let body_start = pos + 4;
            while buf.len() < body_start + content_len {
                match stream.read(&mut tmp) {
                    Ok(0) => return false,
                    Ok(n) => buf.extend_from_slice(&tmp[..n]),
                    Err(error)
                        if error.kind() == std::io::ErrorKind::WouldBlock
                            || error.kind() == std::io::ErrorKind::Interrupted =>
                    {
                        continue;
                    }
                    Err(_) => return false,
                }
            }
            let Ok(body) = serde_json::from_slice::<serde_json::Value>(
                &buf[body_start..body_start + content_len],
            ) else {
                return false;
            };
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                sse_body.len(),
                sse_body
            );
            if stream.write_all(response.as_bytes()).is_err() || stream.flush().is_err() {
                return false;
            }
            let _ = tx.send(body);
            return true;
        }
    }
}

fn spawn_scripted_server(sse_bodies: Vec<String>) -> ScriptedHttp {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    listener
        .set_nonblocking(true)
        .expect("nonblocking listener");
    let addr = listener.local_addr().expect("addr");
    let (tx, rx): (SyncSender<serde_json::Value>, _) = sync_channel(64);
    let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let thread_stop = Arc::clone(&stop);
    let handle = std::thread::spawn(move || {
        let mut iter = sse_bodies.into_iter();
        let mut current = iter.next();
        while !thread_stop.load(std::sync::atomic::Ordering::SeqCst) {
            let Some(body) = current.as_deref() else {
                // All scripted responses served: exit cleanly right away.
                break;
            };
            match listener.accept() {
                Ok((stream, _)) => {
                    if handle_one_connection(stream, body, &tx) {
                        current = iter.next();
                    }
                }
                Err(_) => {
                    std::thread::park_timeout(Duration::from_millis(5));
                }
            }
        }
    });
    ScriptedHttp {
        base_url: format!("http://{addr}/v1"),
        bodies: rx,
        stop,
        handle: Some(handle),
    }
}

fn sse(json: serde_json::Value) -> String {
    format!("data: {json}\n\n")
}

fn usage(prompt_tokens: u64, completion_tokens: u64) -> String {
    sse(
        serde_json::json!({"choices":[],"usage":{"prompt_tokens":prompt_tokens,"completion_tokens":completion_tokens}}),
    )
}

fn text_turn(text: &str, finish: &str) -> String {
    [
        sse(serde_json::json!({"choices":[{"delta":{"content":text}}]})),
        sse(serde_json::json!({"choices":[{"delta":{},"finish_reason":finish}]})),
        usage(120, 12),
        "data: [DONE]\n\n".to_string(),
    ]
    .concat()
}

fn tool_turn(calls: &[(&str, &str, &str)], finish: &str) -> String {
    let mut chunks = Vec::new();
    for (index, (id, name, args)) in calls.iter().enumerate() {
        chunks.push(sse(serde_json::json!({"choices":[{"delta":{"tool_calls":[{"index":index,"id":id,"type":"function","function":{"name":name,"arguments":args}}]}}]})));
    }
    chunks.push(sse(
        serde_json::json!({"choices":[{"delta":{},"finish_reason":finish}]}),
    ));
    chunks.push(usage(150, 20));
    chunks.push("data: [DONE]\n\n".to_string());
    chunks.concat()
}

struct Harness {
    store: StorageStore,
    chat_id: ChatId,
    work_dir: PathBuf,
    root_dir: PathBuf,
}

async fn make_harness(base_url: &str, label: &str) -> Harness {
    let storage = Storage::in_memory().await.expect("in-memory storage");
    let services = StorageServices {
        chats: storage.chats(),
        skills: storage.skills(),
        engines: storage.engines(),
        model_settings: storage.model_settings(),
        settings: storage.settings(),
        mcp_servers: storage.mcp_servers(),
        cloud_providers: storage.cloud_providers(),
    };
    let root_dir =
        std::env::temp_dir().join(format!("tessari-loop-e2e-{label}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root_dir);
    std::fs::create_dir_all(&root_dir).expect("create temp root");
    let work_dir = root_dir.join("work");
    std::fs::create_dir_all(&work_dir).expect("create work dir");

    let engine = OpenAiCompatibleEngine::new(EngineId::new("openai-e2e"), base_url, "test-model")
        .expect("engine");
    let store = StorageStore::new(
        services,
        root_dir.join("engines"),
        Vec::new(),
        Arc::new(engine),
        EngineId::new("openai-e2e"),
        "test-model".to_string(),
        ModelDiscovery::default(),
    );
    let chat = store.create_chat(None).await.expect("create chat");
    store
        .set_chat_working_dir(chat.id(), work_dir.to_string_lossy().into_owned())
        .await
        .expect("set working dir");
    Harness {
        store,
        chat_id: chat.id(),
        work_dir,
        root_dir,
    }
}

async fn drain_reply(
    store: &StorageStore,
    chat_id: ChatId,
    text: &str,
    mode: ComposerMode,
    effort: ComposerEffort,
) -> Vec<Result<StreamEvent, String>> {
    let stream = store.stream_reply(chat_id, text.to_string(), Vec::new(), mode, effort, None);
    tokio::time::timeout(Duration::from_secs(15), stream.collect::<Vec<_>>())
        .await
        .expect("stream_reply finishes within 15s")
}

async fn load_messages(
    store: &StorageStore,
    chat_id: ChatId,
) -> Vec<tessari_chat_core::chats::ChatMessage> {
    store
        .load_chats()
        .await
        .expect("load chats")
        .into_iter()
        .find(|c| c.id() == chat_id)
        .expect("chat found")
        .messages()
        .to_vec()
}

fn clean_root(root: &Path) {
    let _ = std::fs::remove_dir_all(root);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_two_round_tool_loop_keeps_preamble_on_call_turn_and_tool_result_bound() {
    let mut first = sse(serde_json::json!({"choices":[{"delta":{"content":"Let me check. "}}]}));
    first.push_str(&sse(serde_json::json!({"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_r1","type":"function","function":{"name":"read","arguments":"{\"file_path\":"}}]}}]})));
    first.push_str(&sse(serde_json::json!({"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"a.txt\"}"}}]}}]})));
    first.push_str(&sse(
        serde_json::json!({"choices":[{"delta":{},"finish_reason":"tool_calls"}]}),
    ));
    first.push_str(&usage(100, 20));
    first.push_str("data: [DONE]\n\n");

    let server =
        spawn_scripted_server(vec![first, text_turn("The file says hello alpha.", "stop")]);
    let harness = make_harness(&server.base_url, "tworound").await;
    std::fs::write(harness.work_dir.join("a.txt"), "hello alpha").expect("write a.txt");

    let events = drain_reply(
        &harness.store,
        harness.chat_id,
        "read a.txt",
        ComposerMode::Auto,
        ComposerEffort::High,
    )
    .await;
    let bodies: Vec<serde_json::Value> = server.bodies.try_iter().collect();
    server.finish();

    assert!(
        events.iter().all(Result::is_ok),
        "stream errors: {events:?}"
    );
    assert_eq!(bodies.len(), 2, "exactly two model rounds expected");

    let msgs = bodies[1]["messages"].as_array().expect("messages array");
    let call_idx = msgs
        .iter()
        .position(|m| m.get("tool_calls").is_some())
        .expect("assistant tool_calls in round 2");
    assert_eq!(
        msgs[call_idx]["content"], "Let me check. ",
        "preamble belongs on tool_calls message: {msgs:?}"
    );
    let call = &msgs[call_idx]["tool_calls"][0];
    assert_eq!(call["function"]["name"], "read");
    let args_str = call["function"]["arguments"]
        .as_str()
        .expect("arguments string");
    let args: serde_json::Value = serde_json::from_str(args_str).expect("arguments valid JSON");
    assert_eq!(args["file_path"], "a.txt");
    assert_eq!(msgs[call_idx + 1]["role"], "tool");
    assert_eq!(msgs[call_idx + 1]["tool_call_id"], call["id"]);
    assert!(
        msgs[call_idx + 1]["content"]
            .as_str()
            .expect("tool content")
            .contains("hello alpha"),
        "tool result content mismatch: {}",
        msgs[call_idx + 1]["content"]
    );

    let first_non_sys = msgs
        .iter()
        .position(|m| m["role"] != "system")
        .unwrap_or(msgs.len());
    assert!(
        msgs[first_non_sys..].iter().all(|m| m["role"] != "system"),
        "late system role found: {msgs:?}"
    );

    let persisted = load_messages(&harness.store, harness.chat_id).await;
    let roles: Vec<Role> = persisted.iter().map(|m| m.role()).collect();
    assert_eq!(
        roles,
        [Role::User, Role::Assistant, Role::System, Role::Assistant],
        "persisted rows must be user -> tool_calls -> tool result -> final text: {roles:?}"
    );
    assert_eq!(persisted[3].content(), "The file says hello alpha.");
    clean_root(&harness.root_dir);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_identical_tool_loop_reminds_user_role_and_stops_cleanly_without_system_notes() {
    let server = spawn_scripted_server(
        (0..16)
            .map(|_| tool_turn(&[("call_loop", "glob", r#"{"pattern":"*"}"#)], "tool_calls"))
            .collect(),
    );
    let harness = make_harness(&server.base_url, "repeatloop").await;

    let events = drain_reply(
        &harness.store,
        harness.chat_id,
        "list files repeatedly",
        ComposerMode::Auto,
        ComposerEffort::Off,
    )
    .await;
    let bodies: Vec<serde_json::Value> = server.bodies.try_iter().collect();
    server.finish();

    assert!(
        events.iter().all(Result::is_ok),
        "unexpected stream errors (5th round?): {events:?}"
    );
    assert_eq!(
        bodies.len(),
        16,
        "loop must keep running past 4 and stop on the 16th identical request inside 60 s without a 17th round"
    );

    let last_msgs = bodies[3]["messages"]
        .as_array()
        .expect("messages in round 4");
    let last = last_msgs.last().expect("non-empty messages");
    assert_eq!(last["role"], "user", "repeat reminder arrives as role:user");
    assert!(
        last["content"]
            .as_str()
            .unwrap_or_default()
            .contains("repeating the exact same tool call"),
        "gentle reminder present in round 4 prompt: {last}"
    );

    assert_eq!(bodies[0]["chat_template_kwargs"]["enable_thinking"], false);

    let persisted = load_messages(&harness.store, harness.chat_id).await;
    for m in &persisted {
        if m.role() == Role::System {
            assert!(
                m.content().starts_with("[tool "),
                "no System stop notes in DB: {}",
                m.content()
            );
        }
    }
    let stop_notes = persisted
        .iter()
        .filter(|m| {
            m.role() == Role::Assistant
                && m.content().contains("kept")
                && m.content().contains("Say")
        })
        .count();
    assert_eq!(
        stop_notes, 1,
        "exactly one assistant stop note persisted: {persisted:?}"
    );
    let tight_notes: Vec<usize> = persisted
        .iter()
        .enumerate()
        .filter(|(_, m)| {
            m.role() == Role::Assistant && m.content().contains("16 times within 60 s")
        })
        .map(|(i, _)| i)
        .collect();
    assert_eq!(
        tight_notes.len(),
        1,
        "stop note names exact 16-in-60s contract: {persisted:?}"
    );
    let tool_rows = persisted
        .iter()
        .filter(|m| m.role() == Role::System && m.content().starts_with("[tool "))
        .count();
    assert_eq!(
        tool_rows, 15,
        "16th identical call is stopped BEFORE its tool batch runs (15 batches persisted)"
    );
    clean_root(&harness.root_dir);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_chat_only_mode_offers_zero_tools_and_answers_in_one_round() {
    let server = spawn_scripted_server(vec![text_turn("Plain answer without tools.", "stop")]);
    let harness = make_harness(&server.base_url, "chatonly").await;

    let events = drain_reply(
        &harness.store,
        harness.chat_id,
        "just chat",
        ComposerMode::ChatOnly,
        ComposerEffort::Off,
    )
    .await;
    let bodies: Vec<serde_json::Value> = server.bodies.try_iter().collect();
    server.finish();

    assert!(
        events.iter().all(Result::is_ok),
        "unexpected stream errors: {events:?}"
    );
    assert_eq!(bodies.len(), 1);
    assert!(
        bodies[0].get("tools").is_none(),
        "ChatOnly must send no tools field: {}",
        bodies[0]
    );
    if let Some(sys) = bodies[0]["messages"]
        .as_array()
        .into_iter()
        .flatten()
        .find(|m| m["role"] == "system")
    {
        let text = sys["content"].as_str().unwrap_or_default();
        assert!(
            text.contains("without tools") || text.contains("tools are disabled"),
            "ChatOnly built-in prompt must state tools disabled: {text}"
        );
        assert!(
            !text.contains("Use glob, grep and read"),
            "ChatOnly prompt must not advertise tool usage: {text}"
        );
    } else {
        panic!("built-in system prompt must be sent in ChatOnly mode");
    }
    clean_root(&harness.root_dir);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_inline_xml_tool_call_runs_and_unclosed_markup_triggers_recovery_nudge() {
    let xml = "I will read. <tool_call><function=read><parameter=file_path>notes.txt</parameter></function></tool_call>";
    let server = spawn_scripted_server(vec![
        text_turn(xml, "stop"),
        text_turn("Notes contain titanium.", "stop"),
    ]);
    let harness = make_harness(&server.base_url, "xmlround").await;
    std::fs::write(harness.work_dir.join("notes.txt"), "titanium").expect("write notes");

    let events = drain_reply(
        &harness.store,
        harness.chat_id,
        "read notes",
        ComposerMode::Auto,
        ComposerEffort::High,
    )
    .await;
    let bodies: Vec<serde_json::Value> = server.bodies.try_iter().collect();
    server.finish();

    assert!(
        events.iter().all(Result::is_ok),
        "unexpected stream errors: {events:?}"
    );
    assert_eq!(bodies.len(), 2);
    let serialized_msgs =
        serde_json::to_string(&bodies[1]["messages"]).expect("serialize messages");
    assert!(
        serialized_msgs.contains("tool_calls"),
        "inline XML became protocol tool_calls: {serialized_msgs}"
    );
    assert!(
        serialized_msgs.contains("titanium"),
        "file content reached round 2 tool message: {serialized_msgs}"
    );
    assert!(
        !serialized_msgs.contains("<tool_call>"),
        "raw XML stripped from history content"
    );

    let persisted = load_messages(&harness.store, harness.chat_id).await;
    assert_eq!(
        persisted.last().map(|m| m.content()),
        Some("Notes contain titanium.")
    );
    clean_root(&harness.root_dir);

    let server2 = spawn_scripted_server(vec![
        text_turn(
            "Trying <tool_call><function=delete_file><parameter=path>notes.txt",
            "length",
        ),
        text_turn("Understood — here is the plain answer instead.", "stop"),
    ]);
    let harness2 = make_harness(&server2.base_url, "unclosed").await;
    std::fs::write(harness2.work_dir.join("notes.txt"), "safe").expect("write notes2");

    let events2 = drain_reply(
        &harness2.store,
        harness2.chat_id,
        "handle file",
        ComposerMode::Auto,
        ComposerEffort::High,
    )
    .await;
    let bodies2: Vec<serde_json::Value> = server2.bodies.try_iter().collect();
    server2.finish();

    assert!(
        events2.iter().all(Result::is_ok),
        "unclosed recovery must not error: {events2:?}"
    );
    assert_eq!(bodies2.len(), 2);
    assert_eq!(
        std::fs::read_to_string(harness2.work_dir.join("notes.txt")).expect("notes exists"),
        "safe",
        "unclosed delete_file must never run"
    );
    let msgs2 = bodies2[1]["messages"].as_array().expect("messages round 2");
    let last2 = msgs2.last().expect("last message");
    assert_eq!(last2["role"], "user");
    assert!(
        last2["content"]
            .as_str()
            .unwrap_or_default()
            .contains("could not be read"),
        "unread correction sent to model: {last2}"
    );
    let persisted2 = load_messages(&harness2.store, harness2.chat_id).await;
    assert_eq!(
        persisted2.last().map(|m| m.content()),
        Some("Understood — here is the plain answer instead.")
    );
    clean_root(&harness2.root_dir);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_plain_length_cutoff_continues_once_and_stop_cancels_queued_ask_first_tools() {
    let server = spawn_scripted_server(vec![
        text_turn("Half of the answer", "length"),
        text_turn(" is now finished.", "stop"),
    ]);
    let harness = make_harness(&server.base_url, "cutoff").await;

    let events = drain_reply(
        &harness.store,
        harness.chat_id,
        "write long answer",
        ComposerMode::Auto,
        ComposerEffort::High,
    )
    .await;
    let bodies: Vec<serde_json::Value> = server.bodies.try_iter().collect();
    server.finish();

    assert!(
        events.iter().all(Result::is_ok),
        "unexpected stream errors: {events:?}"
    );
    assert_eq!(
        bodies.len(),
        2,
        "one continuation round after length cutoff"
    );
    let msgs = bodies[1]["messages"].as_array().expect("messages");
    let last = msgs.last().expect("last msg");
    assert_eq!(last["role"], "user");
    assert!(
        last["content"]
            .as_str()
            .unwrap_or_default()
            .contains("cut off by the output limit"),
        "cut nudge present: {last}"
    );
    clean_root(&harness.root_dir);

    let server_cancel = spawn_scripted_server(vec![tool_turn(
        &[
            ("w1", "write", r#"{"file_path":"never1.txt","content":"x"}"#),
            ("w2", "write", r#"{"file_path":"never2.txt","content":"y"}"#),
        ],
        "tool_calls",
    )]);
    let harness_c = make_harness(&server_cancel.base_url, "cancel").await;
    let mut stream = harness_c.store.stream_reply(
        harness_c.chat_id,
        "write two files".to_string(),
        Vec::new(),
        ComposerMode::AskFirst,
        ComposerEffort::High,
        None,
    );
    let mut saw_approval = false;
    let mut errors = Vec::new();
    let drain = tokio::time::timeout(Duration::from_secs(10), async {
        while let Some(item) = stream.next().await {
            match item {
                Ok(StreamEvent::ToolApproval { .. }) if !saw_approval => {
                    saw_approval = true;
                    harness_c.store.cancel_reply();
                }
                Ok(_) => {}
                Err(e) => errors.push(e),
            }
        }
    });
    drain.await.expect("cancelled stream finishes within 10s");
    server_cancel.finish();
    assert!(saw_approval, "first write tool must request approval");
    assert!(
        errors.is_empty(),
        "no extra HTTP round after Stop: {errors:?}"
    );
    assert!(
        !harness_c.work_dir.join("never1.txt").exists(),
        "f1 not written after cancel"
    );
    assert!(
        !harness_c.work_dir.join("never2.txt").exists(),
        "f2 not written after cancel"
    );
    let persisted_c = load_messages(&harness_c.store, harness_c.chat_id).await;
    let aborted_rows: Vec<&str> = persisted_c
        .iter()
        .filter(|m| {
            m.role() == Role::System
                && m.content().starts_with("[tool write ")
                && m.content()
                    .contains("error: tool call aborted before dispatch")
        })
        .map(|m| m.content())
        .collect();
    assert!(
        aborted_rows.iter().any(|c| c.contains("never1.txt"))
            && aborted_rows.iter().any(|c| c.contains("never2.txt")),
        "every unexecuted call gets its own aborted tool result (both w1 and w2): {persisted_c:?}"
    );
    clean_root(&harness_c.root_dir);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_chat_only_refuses_todo_write_with_exact_mode_refusal_and_no_ui_todo_event() {
    let server = spawn_scripted_server(vec![
        tool_turn(
            &[(
                "t1",
                "todo_write",
                r#"{"todos":[{"content":"task one","status":"in_progress"}]}"#,
            )],
            "tool_calls",
        ),
        text_turn("done in chat only", "stop"),
    ]);
    let harness = make_harness(&server.base_url, "chattodo").await;

    let events = drain_reply(
        &harness.store,
        harness.chat_id,
        "track a todo",
        ComposerMode::ChatOnly,
        ComposerEffort::Off,
    )
    .await;
    server.finish();

    assert!(
        events.iter().all(Result::is_ok),
        "no stream errors expected: {events:?}"
    );
    assert!(
        !events
            .iter()
            .any(|e| matches!(e, Ok(StreamEvent::TodoList(_)))),
        "todo_write must not emit TodoList in Chat only mode"
    );
    let persisted = load_messages(&harness.store, harness.chat_id).await;
    assert!(
        persisted.windows(2).any(|w| w[0].role() == Role::Assistant
            && w[0].content().starts_with("\u{2692} ")
            && w[1].role() == Role::System
            && w[1].content() == "[tool todo_write] error: tools are disabled in Chat only mode"),
        "expected exact Chat only refusal tool row immediately after turn row, got {persisted:?}"
    );
    clean_root(&harness.root_dir);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_stop_during_foreground_bash_aborts_promptly_and_binds_aborted_tool_result() {
    let marker = format!("h2stopbash{}marker", std::process::id());
    let command = format!(
        "python3 -c \"# {marker}\nimport signal; signal.signal(signal.SIGTERM, signal.SIG_IGN); print('READY', flush=True); signal.pause()\""
    );
    let args_json =
        serde_json::json!({"description": "long block", "command": command, "timeoutMs": 60000})
            .to_string();
    let server = spawn_scripted_server(vec![
        tool_turn(&[("bash_stop_1", "bash", &args_json)], "tool_calls"),
        text_turn("should not be called", "stop"),
    ]);
    let harness = make_harness(&server.base_url, "bashstop").await;
    let store = Arc::new(harness.store);
    let store_run = Arc::clone(&store);
    let chat_id = harness.chat_id;

    let drain = tokio::spawn(async move {
        let stream = store_run.stream_reply(
            chat_id,
            "run a command".to_string(),
            Vec::new(),
            ComposerMode::Auto,
            ComposerEffort::Off,
            None,
        );
        stream.collect::<Vec<_>>().await
    });

    let spawn_deadline = std::time::Instant::now() + Duration::from_secs(5);
    loop {
        let out = std::process::Command::new("/bin/ps")
            .args(["-Ao", "args="])
            .output()
            .expect("ps");
        let text = String::from_utf8_lossy(&out.stdout);
        if text.lines().any(|l| l.contains(&marker)) {
            break;
        }
        assert!(
            std::time::Instant::now() < spawn_deadline,
            "bash child never appeared"
        );
        tokio::time::timeout(Duration::from_millis(25), std::future::pending::<()>())
            .await
            .ok();
    }

    let started_stop = std::time::Instant::now();
    store.cancel_reply();
    let joined = tokio::time::timeout(Duration::from_secs(5), drain).await;
    // Measure surviving process BEFORE store.shutdown() so shutdown cleanup cannot absorb a failed per-call Stop kill.
    let mut remaining_before_shutdown = 1usize;
    // dsh bash-local graceMs=3000 before SIGKILL escalation for TERM-ignoring children; allow 5s for group kill + reap.
    let drain_deadline = std::time::Instant::now() + Duration::from_secs(5);
    while remaining_before_shutdown > 0 && std::time::Instant::now() < drain_deadline {
        let out = std::process::Command::new("/bin/ps")
            .args(["-Ao", "pid=,stat=,args="])
            .output()
            .expect("ps after");
        remaining_before_shutdown = String::from_utf8_lossy(&out.stdout)
            .lines()
            .filter(|l| l.contains(&marker) && !l.contains(" Z"))
            .count();
        if remaining_before_shutdown > 0 {
            tokio::time::timeout(Duration::from_millis(50), std::future::pending::<()>())
                .await
                .ok();
        }
    }
    let shutdown_res = store.shutdown().await;
    server.finish();

    assert!(
        shutdown_res.is_ok(),
        "store shutdown clean: {shutdown_res:?}"
    );
    assert!(
        joined.is_ok(),
        "Stop must finish stream within 5s of cancelling foreground bash (took {:?})",
        started_stop.elapsed()
    );
    assert_eq!(
        remaining_before_shutdown, 0,
        "no marker process survives per-call Stop before store shutdown (found {remaining_before_shutdown})"
    );

    let persisted = load_messages(&store, harness.chat_id).await;
    assert!(
        persisted.windows(2).any(|w| w[0].role() == Role::Assistant
            && w[0].content().starts_with("\u{2692} ")
            && w[1].role() == Role::System
            && w[1].content() == "[tool bash long block] error: tool call aborted before dispatch"),
        "bash call must persist aborted tool result immediately after turn row: {persisted:?}"
    );
    clean_root(&harness.root_dir);
}
