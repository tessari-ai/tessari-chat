//! End-to-end `StorageStore::stream_reply` loopback tests proving user attachments reach HTTP bodies.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures::StreamExt;
use serde_json::{json, Value};
use tessari_chat_types::CloudModelOption;
use tessari_chat_ui::views::{ChatStore, StreamEvent};
use tessari_chat_ui::{ComposerEffort, ComposerMode};

use crate::cloud_engine_test_support::{make_store, ok_or_panic, sse_chunk, sse_reply_raw, KEY};
use crate::mcp_manager_http_fixture::{LHttpReq, LHttpResp, LoopbackHttp};
use crate::store::StorageStore;

fn png_bytes() -> Vec<u8> {
    let mut png = vec![137u8, 80, 78, 71, 13, 10, 26, 10];
    png.extend_from_slice(&[0, 0, 0, 13]);
    png.extend_from_slice(b"IHDR");
    png.extend_from_slice(&32u32.to_be_bytes());
    png.extend_from_slice(&16u32.to_be_bytes());
    png.extend_from_slice(&[0, 0, 0, 0]);
    png
}

fn anth_sse_body(text: &str) -> String {
    let frame = |ty: &str, v: Value| format!("event: {ty}\ndata: {v}\n\n");
    let delta =
        json!({"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":text}});
    format!(
        "{}{}{}{}{}",
        frame(
            "message_start",
            json!({"type":"message_start","message":{"usage":{"input_tokens":10,"output_tokens":1}}})
        ),
        frame(
            "content_block_start",
            json!({"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}})
        ),
        frame("content_block_delta", delta),
        frame(
            "message_delta",
            json!({"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":5}})
        ),
        frame("message_stop", json!({"type":"message_stop"})),
    )
}

fn sse_resp(text: &str) -> LHttpResp {
    sse_reply_raw(format!("{}data: [DONE]\n\n", sse_chunk(text, Some("stop"))))
}

async fn run_reply_with_attachments(
    store: &StorageStore,
    chat_id: tessari_chat_types::ChatId,
    text: &str,
    attachments: Vec<String>,
    mode: ComposerMode,
) -> Vec<std::result::Result<StreamEvent, String>> {
    let fut = async {
        let mut s = store.stream_reply(
            chat_id,
            text.to_string(),
            attachments,
            mode,
            ComposerEffort::High,
            None,
        );
        let mut out = Vec::new();
        while let Some(ev) = s.next().await {
            out.push(ev);
            if out.len() > 400 {
                break;
            }
        }
        out
    };
    tokio::time::timeout(Duration::from_secs(20), fut)
        .await
        .unwrap_or_else(|_| panic!("stream_reply timed out"))
}

async fn setup_provider(
    store: &StorageStore,
    storage: &tessari_chat_storage::Storage,
    preset: &str,
    base_url: String,
    model_id: &str,
    explicit_images: Option<bool>,
) -> String {
    let rows = ok_or_panic(
        store
            .cloud_save({
                let mut f =
                    tessari_chat_ui::cloud_state::CloudProviderFormDraft::for_preset(preset);
                f.base_url = base_url;
                f.api_key = KEY.to_string();
                f
            })
            .await,
    )
    .await;
    let id = rows[0].id.clone();
    storage
        .cloud_providers()
        .replace_models_cache(
            &id,
            vec![CloudModelOption {
                id: model_id.to_string(),
                label: model_id.to_string(),
                context_length: Some(131072),
                owned_by: None,
                supports_images: explicit_images,
            }],
        )
        .await
        .unwrap_or_else(|e| panic!("seed models cache: {e}"));
    ok_or_panic(store.cloud_connect(id.clone(), model_id.to_string()).await).await;
    id
}

fn bodies_for_path(bodies: &[(String, String)], needle: &str) -> Vec<Value> {
    bodies
        .iter()
        .filter(|(path, _)| path.contains(needle))
        .map(|(_, body)| {
            serde_json::from_str(body).unwrap_or_else(|e| panic!("request JSON parse: {e}: {body}"))
        })
        .collect()
}

fn assert_no_stream_errors(events: &[std::result::Result<StreamEvent, String>]) {
    let errs: Vec<&String> = events.iter().filter_map(|e| e.as_ref().err()).collect();
    assert!(errs.is_empty(), "unexpected stream errors: {errs:?}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_stream_reply_openai_vision_user_image_reaches_http_body() {
    let captured: Arc<Mutex<Vec<(String, String)>>> = Arc::new(Mutex::new(Vec::new()));
    let cap = Arc::clone(&captured);
    let srv = LoopbackHttp::start(move |req: &LHttpReq| {
        cap.lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push((req.path.clone(), req.raw_body.clone()));
        sse_resp("SAW_IMAGE")
    });
    let (store, storage, tmp) = make_store().await;
    setup_provider(
        &store,
        &storage,
        "openrouter",
        srv.url("/v1"),
        "openai/gpt-4o",
        None,
    )
    .await;

    let dir = tmp.0.join("attachments");
    std::fs::create_dir_all(&dir).unwrap_or_else(|e| panic!("mkdir: {e}"));
    let img = dir.join("photo.png");
    std::fs::write(&img, png_bytes()).unwrap_or_else(|e| panic!("write png: {e}"));
    let chat = ok_or_panic(store.create_chat(None).await).await;
    let chat_id = chat.id();

    let events = run_reply_with_attachments(
        &store,
        chat_id,
        "",
        vec![img.to_string_lossy().into_owned()],
        ComposerMode::ChatOnly,
    )
    .await;

    assert_no_stream_errors(&events);
    let bodies = captured
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let json_bodies = bodies_for_path(&bodies, "chat/completions");
    assert_eq!(json_bodies.len(), 1, "one completion request expected");
    let serialized = serde_json::to_string(&json_bodies[0]).unwrap_or_default();
    assert!(
        serialized.contains(r#""image_url""#) && serialized.contains("data:image/png;base64,"),
        "user attached PNG must reach OpenAI wire body as image_url data URI: {serialized}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_stream_reply_openai_text_only_route_omits_pixels_and_sends_manifest() {
    let captured: Arc<Mutex<Vec<(String, String)>>> = Arc::new(Mutex::new(Vec::new()));
    let cap = Arc::clone(&captured);
    let srv = LoopbackHttp::start(move |req: &LHttpReq| {
        cap.lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push((req.path.clone(), req.raw_body.clone()));
        sse_resp("TEXT_ONLY_REPLY")
    });
    let (store, storage, tmp) = make_store().await;
    setup_provider(
        &store,
        &storage,
        "openrouter",
        srv.url("/v1"),
        "deepseek-chat",
        None,
    )
    .await;

    let img = tmp.0.join("picture.png");
    std::fs::write(&img, png_bytes()).unwrap_or_else(|e| panic!("write png: {e}"));
    let img_str = img.to_string_lossy().into_owned();
    let chat = ok_or_panic(store.create_chat(None).await).await;

    let events = run_reply_with_attachments(
        &store,
        chat.id(),
        "What format is this?",
        vec![img_str.clone()],
        ComposerMode::ChatOnly,
    )
    .await;

    assert_no_stream_errors(&events);
    let bodies = captured
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let json_bodies = bodies_for_path(&bodies, "chat/completions");
    let serialized = serde_json::to_string(&json_bodies[0]).unwrap_or_default();
    assert!(
        !serialized.contains(r#""image_url""#),
        "text-only model must not receive image_url: {serialized}"
    );
    assert!(
        !serialized.contains("base64"),
        "pixels leaked to text-only model: {serialized}"
    );
    assert!(
        serialized.contains(&img_str),
        "attachment path manifest missing from body: {serialized}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_stream_reply_text_file_attachment_inlines_text_on_chat_only_route() {
    let captured: Arc<Mutex<Vec<(String, String)>>> = Arc::new(Mutex::new(Vec::new()));
    let cap = Arc::clone(&captured);
    let srv = LoopbackHttp::start(move |req: &LHttpReq| {
        cap.lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push((req.path.clone(), req.raw_body.clone()));
        sse_resp("GOT_TEXT_FILE")
    });
    let (store, storage, tmp) = make_store().await;
    setup_provider(
        &store,
        &storage,
        "moonshot",
        srv.url("/v1"),
        "kimi-k2",
        None,
    )
    .await;

    let txt = tmp.0.join("spec.txt");
    std::fs::write(&txt, "SPEC_CONTENT_MARKER_ABC_4242")
        .unwrap_or_else(|e| panic!("write txt: {e}"));
    let chat = ok_or_panic(store.create_chat(None).await).await;

    let events = run_reply_with_attachments(
        &store,
        chat.id(),
        "Summarize attached file",
        vec![txt.to_string_lossy().into_owned()],
        ComposerMode::ChatOnly,
    )
    .await;

    assert_no_stream_errors(&events);
    let bodies = captured
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let json_bodies = bodies_for_path(&bodies, "chat/completions");
    let serialized = serde_json::to_string(&json_bodies[0]).unwrap_or_default();
    assert!(
        serialized.contains("SPEC_CONTENT_MARKER_ABC_4242"),
        "attached text file content missing from wire body: {serialized}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_stream_reply_anthropic_vision_user_image_reaches_messages_body() {
    let captured: Arc<Mutex<Vec<(String, String)>>> = Arc::new(Mutex::new(Vec::new()));
    let cap = Arc::clone(&captured);
    let srv = LoopbackHttp::start(move |req: &LHttpReq| {
        cap.lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push((req.path.clone(), req.raw_body.clone()));
        LHttpResp::Raw {
            status: 200,
            headers: vec![("Content-Type".to_string(), "text/event-stream".to_string())],
            body: anth_sse_body("SAW_ANTH_IMAGE").into_bytes(),
        }
    });
    let (store, storage, tmp) = make_store().await;
    setup_provider(
        &store,
        &storage,
        "anthropic",
        srv.url("/v1"),
        "claude-sonnet-4-5",
        None,
    )
    .await;

    let img = tmp.0.join("shot.png");
    std::fs::write(&img, png_bytes()).unwrap_or_else(|e| panic!("write png: {e}"));
    let chat = ok_or_panic(store.create_chat(None).await).await;

    let events = run_reply_with_attachments(
        &store,
        chat.id(),
        "Describe this image",
        vec![img.to_string_lossy().into_owned()],
        ComposerMode::ChatOnly,
    )
    .await;

    assert_no_stream_errors(&events);
    let bodies = captured
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let json_bodies = bodies_for_path(&bodies, "messages");
    assert!(
        !json_bodies.is_empty(),
        "Anthropic /messages request captured"
    );
    let serialized = serde_json::to_string(&json_bodies[0]).unwrap_or_default();
    assert!(
        serialized.contains(r#""type":"image""#),
        "Anthropic body missing image block: {serialized}"
    );
    assert!(
        serialized.contains(r#""type":"base64""#),
        "Anthropic body missing base64 source: {serialized}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_cloud_connect_vision_route_supports_read_image_tool_round() {
    let round = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let r = Arc::clone(&round);
    let captured: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let cap = Arc::clone(&captured);
    let srv = LoopbackHttp::start(move |req: &LHttpReq| {
        cap.lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(req.raw_body.clone());
        let n = r.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        if n == 0 {
            let tc = json!({
                "id": "r1", "object": "chat.completion.chunk", "created": 1, "model": "gpt-4o",
                "choices": [{"index": 0, "delta": {"tool_calls": [
                    {"index": 0, "id": "tc_img_1", "function": {"name": "read_image", "arguments": "{\"file_path\":\"img.png\"}"}}
                ]}, "finish_reason": "tool_calls"}]
            });
            sse_reply_raw(format!("data: {tc}\n\ndata: [DONE]\n\n"))
        } else {
            sse_resp("READ_IMAGE_DONE")
        }
    });
    let (store, storage, tmp) = make_store().await;
    setup_provider(
        &store,
        &storage,
        "openrouter",
        srv.url("/v1"),
        "gpt-4o",
        None,
    )
    .await;

    let work = tmp.0.join("read-img-work");
    std::fs::create_dir_all(&work).unwrap_or_else(|e| panic!("mkdir work: {e}"));
    std::fs::write(work.join("img.png"), png_bytes()).unwrap_or_else(|e| panic!("write img: {e}"));
    let chat = ok_or_panic(store.create_chat(None).await).await;
    let chat_id = chat.id();
    ok_or_panic(
        store
            .set_chat_working_dir(chat_id, work.to_string_lossy().into_owned())
            .await,
    )
    .await;

    let events = run_reply_with_attachments(
        &store,
        chat_id,
        "Read img.png with read_image",
        Vec::new(),
        ComposerMode::AskFirst,
    )
    .await;

    assert_no_stream_errors(&events);
    let bodies = captured
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    assert!(
        bodies.len() >= 2,
        "expected tool round + follow-up request, got {} requests",
        bodies.len()
    );
    let second = &bodies[1];
    assert!(
        second.contains("image/png;base64") && second.contains(r#""image_url""#),
        "read_image cached pixels must ride on the follow-up cloud request after vision connect: {second}"
    );
}

#[test]
fn test_cloud_supports_images_for_model_resolves_metadata_and_catalog_rules() {
    let models = vec![
        CloudModelOption {
            id: "explicit-no".to_string(),
            label: "explicit-no".to_string(),
            context_length: None,
            owned_by: None,
            supports_images: Some(false),
        },
        CloudModelOption {
            id: "meta-yes".to_string(),
            label: "meta-yes".to_string(),
            context_length: None,
            owned_by: None,
            supports_images: Some(true),
        },
    ];
    assert!(!crate::cloud_bridge::cloud_supports_images_for_model(
        &models,
        "openrouter",
        "explicit-no"
    ));
    assert!(crate::cloud_bridge::cloud_supports_images_for_model(
        &models,
        "openrouter",
        "meta-yes"
    ));
    assert!(crate::cloud_bridge::cloud_supports_images_for_model(
        &[],
        "openrouter",
        "openai/gpt-4o"
    ));
    assert!(!crate::cloud_bridge::cloud_supports_images_for_model(
        &[],
        "openrouter",
        "o3-mini"
    ));
    assert!(crate::cloud_bridge::cloud_supports_images_for_model(
        &[],
        "custom",
        "my-local-vlm"
    ));
}
