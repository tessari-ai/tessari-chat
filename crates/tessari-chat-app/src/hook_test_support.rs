//! Test support for W5 hook worker integration tests (scripted engine + real StorageStore).

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures::stream::{self, BoxStream};
use futures::StreamExt;
use serde_json::Value;
use tessari_chat_core::chats::Chat;
use tessari_chat_core::engines::{ChatRequest, Engine, EngineEvent};
use tessari_chat_storage::Storage;
use tessari_chat_types::{ChatId, EngineId};
use tessari_chat_ui::views::{ChatStore, StreamEvent};
use tessari_chat_ui::{ComposerEffort, ComposerMode};

use crate::store::{StorageServices, StorageStore};

static NEXT_DIR: AtomicU64 = AtomicU64::new(1);

pub(crate) struct TempDir(pub(crate) PathBuf);

impl TempDir {
    pub(crate) fn new(tag: &str) -> Self {
        let n = NEXT_DIR.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!("tessari-pg6-{tag}-{}-{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap_or_else(|e| panic!("mkdir: {e}"));
        Self(p)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

pub(crate) struct RecordingEngine {
    pub scripts: Mutex<VecDeque<Vec<EngineEvent>>>,
    pub calls: AtomicUsize,
    pub seen: Mutex<Vec<Vec<(String, String)>>>,
}

impl RecordingEngine {
    pub(crate) fn new(scripts: Vec<Vec<EngineEvent>>) -> Arc<Self> {
        Arc::new(Self {
            scripts: Mutex::new(scripts.into()),
            calls: AtomicUsize::new(0),
            seen: Mutex::new(Vec::new()),
        })
    }

    pub(crate) fn call_count(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }

    pub(crate) fn requests(&self) -> Vec<Vec<(String, String)>> {
        self.seen.lock().map(|s| s.clone()).unwrap_or_default()
    }

    pub(crate) fn request_text(&self, index: usize) -> String {
        self.requests()
            .get(index)
            .map(|msgs| {
                msgs.iter()
                    .map(|(_, c)| c.as_str())
                    .collect::<Vec<_>>()
                    .join("\n")
            })
            .unwrap_or_default()
    }
}

impl Engine for RecordingEngine {
    fn stream_chat(
        &self,
        request: ChatRequest,
    ) -> BoxStream<'_, tessari_chat_core::Result<EngineEvent>> {
        let idx = self.calls.fetch_add(1, Ordering::SeqCst);
        let msgs: Vec<(String, String)> = request
            .messages
            .iter()
            .map(|m| (format!("{:?}", m.role()), m.content().to_string()))
            .collect();
        if let Ok(mut seen) = self.seen.lock() {
            seen.push(msgs);
        }
        let next = self
            .scripts
            .lock()
            .ok()
            .and_then(|mut q| q.pop_front())
            .unwrap_or_else(|| {
                vec![
                    EngineEvent::Token {
                        delta: format!("fallback reply {idx}"),
                    },
                    EngineEvent::Done,
                ]
            });
        Box::pin(stream::iter(next.into_iter().map(Ok)))
    }
}

pub(crate) fn text_turn(text: &str) -> Vec<EngineEvent> {
    vec![
        EngineEvent::Token {
            delta: text.to_string(),
        },
        EngineEvent::Usage {
            prompt_tokens: 100,
            completion_tokens: 5,
            reasoning_tokens: 0,
        },
        EngineEvent::Done,
    ]
}

pub(crate) fn tool_turn(id: &str, name: &str, args: &str) -> Vec<EngineEvent> {
    vec![
        EngineEvent::ToolCall {
            id: id.to_string(),
            name: name.to_string(),
            arguments: args.to_string(),
        },
        EngineEvent::Done,
    ]
}

pub(crate) fn write_file(path: &Path, content: &str) {
    if let Some(p) = path.parent() {
        std::fs::create_dir_all(p).unwrap_or_else(|e| panic!("mkdir parent: {e}"));
    }
    std::fs::write(path, content).unwrap_or_else(|e| panic!("write {}: {e}", path.display()));
}

pub(crate) fn write_json(path: &Path, v: &Value) {
    let s = serde_json::to_string_pretty(v).unwrap_or_else(|e| panic!("json serialize: {e}"));
    write_file(path, &s);
}

pub(crate) fn make_hook_plugin(dir: &Path, plugin_name: &str, rules: Value) {
    write_json(
        &dir.join(".tessari-plugin/plugin.json"),
        &serde_json::json!({
            "name": plugin_name,
            "version": "1.0.0",
            "description": "test hook plugin",
            "tessariHooks": "./.tessari-plugin/hooks.json"
        }),
    );
    write_json(&dir.join(".tessari-plugin/hooks.json"), &rules);
    write_file(
        &dir.join("skills/alpha/SKILL.md"),
        "---\nname: alpha\ndescription: Alpha skill for hook tracking\n---\nALPHA SKILL BODY CONTENT\n",
    );
}

pub(crate) fn build_store(base: &Path, storage: &Storage, engine: Arc<dyn Engine>) -> StorageStore {
    let services = StorageServices {
        chats: storage.chats(),
        skills: storage.skills(),
        engines: storage.engines(),
        model_settings: storage.model_settings(),
        settings: storage.settings(),
        mcp_servers: storage.mcp_servers(),
        cloud_providers: storage.cloud_providers(),
    };
    StorageStore::new(
        services,
        base.join("engines"),
        vec![("installed", base.join("skills"))],
        engine,
        EngineId::new("pg6-scripted"),
        "pg6-scripted".to_string(),
        tessari_chat_infrastructure::models_discovery::ModelDiscovery::default(),
    )
    .with_plugins_service(storage.plugins())
    .with_plugins_root(base.join("plugins-home"))
}

pub(crate) async fn new_chat_with_dir(storage: &Storage, working_dir: &Path) -> Chat {
    let chat = storage
        .chats()
        .create_chat(Some("hook test chat".to_string()), None)
        .await
        .unwrap_or_else(|e| panic!("create chat: {e}"));
    let with_dir = storage
        .chats()
        .set_chat_working_dir(chat.id(), working_dir.to_string_lossy().into_owned())
        .await
        .unwrap_or_else(|e| panic!("set working dir: {e}"));
    storage
        .chats()
        .set_chat_mode(with_dir.id(), tessari_chat_core::chats::ChatMode::Coding)
        .await
        .unwrap_or_else(|e| panic!("set Coding mode for hook test: {e}"))
}

pub(crate) async fn run_turn(
    store: &StorageStore,
    chat_id: ChatId,
    prompt: &str,
    mode: ComposerMode,
) -> Vec<StreamEvent> {
    let fut = async {
        let mut stream = store.stream_reply(
            chat_id,
            prompt.to_string(),
            Vec::new(),
            mode,
            ComposerEffort::default(),
            None,
        );
        let mut out = Vec::new();
        while let Some(item) = stream.next().await {
            out.push(item.unwrap_or_else(|e| panic!("stream error item: {e}")));
        }
        out
    };
    tokio::time::timeout(Duration::from_secs(25), fut)
        .await
        .unwrap_or_else(|_| {
            panic!("worker stream did not terminate within 25s (possible stuck approval/loop)")
        })
}

pub(crate) async fn open_storage(dir: &Path) -> Storage {
    Storage::open_tessarikv(dir)
        .await
        .unwrap_or_else(|e| panic!("open storage: {e}"))
}
