// b6 test support (fake Engine, runtime, context builder).
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use futures::stream::BoxStream;
use tessari_chat_core::chats::{ChatMessage, Role};
use tessari_chat_core::engines::{ChatRequest, Engine, EngineEvent};
use tessari_chat_types::{ChatId, EngineId, MessageId};
use tessari_chat_ui::ComposerMode;

use crate::child_agent::ChildContext;
use tessari_chat_infrastructure::tools::{SubModelInfo, SubProviderInfo};

pub enum FakeMode {
    Scripted,
    Hang,
}

pub struct FakeEngine {
    pub mode: FakeMode,
    pub replies: Mutex<Vec<String>>,
    pub calls: Arc<AtomicUsize>,
    pub hist_lens: Arc<Mutex<Vec<usize>>>,
}

impl FakeEngine {
    pub fn new(mode: FakeMode, replies: Vec<&str>) -> Arc<Self> {
        Arc::new(Self {
            mode,
            replies: Mutex::new(replies.into_iter().map(str::to_string).collect()),
            calls: Arc::new(AtomicUsize::new(0)),
            hist_lens: Arc::new(Mutex::new(Vec::new())),
        })
    }
}

impl Engine for FakeEngine {
    fn stream_chat(
        &self,
        request: ChatRequest,
    ) -> BoxStream<'_, tessari_chat_core::Result<EngineEvent>> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        if let Ok(mut lens) = self.hist_lens.lock() {
            lens.push(request.messages.len());
        }
        match self.mode {
            FakeMode::Scripted => {
                let text = self
                    .replies
                    .lock()
                    .map(|mut q| {
                        if q.is_empty() {
                            "FALLBACK_REPLY".to_string()
                        } else {
                            q.remove(0)
                        }
                    })
                    .unwrap_or_else(|_| "FALLBACK_REPLY".to_string());
                Box::pin(futures::stream::iter(vec![
                    Ok(EngineEvent::Token { delta: text }),
                    Ok(EngineEvent::Done),
                ]))
            }
            FakeMode::Hang => Box::pin(futures::stream::pending()),
        }
    }
}

pub fn run_rt<F: std::future::Future>(fut: F) -> F::Output {
    // bgv-allow(current-thread): scripted delegation test harness runs one deterministic async scenario on a single-thread runtime.
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("build current-thread test runtime");
    rt.block_on(fut)
}

pub fn child_ctx(engine: Arc<dyn Engine>, owner: &str, mode: ComposerMode) -> ChildContext {
    let wd = std::env::temp_dir();
    ChildContext {
        ui_panel_port: None,
        cancel: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
        engine,
        engine_id: EngineId::new("fake-engine"),
        model: "fake-model".to_string(),
        working_dir: wd.to_string_lossy().into_owned(),
        mode,
        owner: owner.to_string(),
        parent_history: vec![],
        skill_roots: vec![],
        providers: vec![SubProviderInfo {
            id: "local".to_string(),
            name: "Local".to_string(),
            models: vec![SubModelInfo {
                id: "fake-model".to_string(),
                name: "Fake Model".to_string(),
                description: None,
                efforts: vec![],
                default_effort: None,
            }],
        }],
        allowed_routes: vec![("local".to_string(), "fake-model".to_string())],
    }
}

pub fn msg(chat_id: ChatId, role: Role, text: &str) -> ChatMessage {
    ChatMessage::new(
        MessageId::new(),
        chat_id,
        role,
        text.to_string(),
        std::time::SystemTime::now(),
    )
    .expect("build test message")
}

pub async fn wait_until_calls(fake: &FakeEngine, target: usize) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
    while fake.calls.load(Ordering::SeqCst) < target && std::time::Instant::now() < deadline {
        let _ = tokio::time::timeout(
            std::time::Duration::from_millis(20),
            std::future::pending::<()>(),
        )
        .await;
    }
    assert!(
        fake.calls.load(Ordering::SeqCst) >= target,
        "expected engine calls >= {target}, got {}",
        fake.calls.load(Ordering::SeqCst)
    );
}

pub fn wait_brief(ms: u64) {
    let m = std::sync::Mutex::new(());
    let cv = std::sync::Condvar::new();
    if let Ok(g) = m.lock() {
        if let Ok(d) = cv.wait_timeout(g, std::time::Duration::from_millis(ms)) {
            drop(d);
        }
    };
}

static GLOBAL_SHUTDOWN_TEST_SERIAL: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

/// Serializes tests that trigger process-global `store.shutdown()` job/terminal kills with tests owning live jobs.
pub(crate) fn global_shutdown_test_serial() -> &'static tokio::sync::Mutex<()> {
    &GLOBAL_SHUTDOWN_TEST_SERIAL
}
