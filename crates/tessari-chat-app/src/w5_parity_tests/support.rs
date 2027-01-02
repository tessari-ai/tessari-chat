//! Shared helpers for W5 `read_image` and `tool_search` parity tests.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures::stream::{self, BoxStream};
use futures::StreamExt;
use tessari_chat_core::engines::{ChatRequest, Engine, EngineEvent};
use tessari_chat_ui::views::ChatStore;
use tessari_chat_ui::ComposerMode;

use crate::store::StorageStore;

pub(super) fn png_bytes() -> Vec<u8> {
    let mut png = vec![137u8, 80, 78, 71, 13, 10, 26, 10];
    png.extend_from_slice(&[0, 0, 0, 13]);
    png.extend_from_slice(b"IHDR");
    png.extend_from_slice(&32u32.to_be_bytes());
    png.extend_from_slice(&16u32.to_be_bytes());
    png.extend_from_slice(&[0, 0, 0, 0]);
    png
}

pub(super) fn unique_tmp(tag: &str) -> PathBuf {
    static SEQ: AtomicUsize = AtomicUsize::new(1);
    let n = SEQ.fetch_add(1, Ordering::SeqCst);
    std::env::temp_dir().join(format!("w5-{tag}-{}-{n}", std::process::id()))
}

pub(super) fn exec_read_image(working_dir: &Path, args_json: &str) -> Result<String, String> {
    let store = tessari_chat_infrastructure::tools::shared_goal_store();
    let ctx = tessari_chat_infrastructure::tools::ToolSessionContext {
        ui_panel_port: None,
        ui_owner_chat_id: None,
        owner: Some("w5-read-image-test"),
        image_route: Some(tessari_chat_infrastructure::tools::ImageRouteInfo {
            model_label: "w5-vision-model".to_string(),
            supports_images: true,
        }),
        goal_authority: tessari_chat_infrastructure::tools::GoalAuthority::DirectHuman,
        goal_store: store,
        cancel: None,
    };
    tessari_chat_infrastructure::tools::execute_tool_session(
        "read_image",
        args_json,
        working_dir.to_str(),
        &[],
        &ctx,
    )
    .result
}

pub(super) struct ScriptedToolEngine {
    vision: bool,
    round_tool_names: Mutex<Vec<Vec<String>>>,
    script: Vec<(String, String)>,
}

impl ScriptedToolEngine {
    pub(super) fn round_one_tools(&self) -> Vec<String> {
        self.round_tool_names
            .lock()
            .ok()
            .and_then(|v| v.first().cloned())
            .unwrap_or_default()
    }
}

pub(super) fn scripted_engine(
    vision: bool,
    script: impl IntoIterator<Item = (String, String)>,
) -> Arc<ScriptedToolEngine> {
    Arc::new(ScriptedToolEngine {
        vision,
        round_tool_names: Mutex::new(Vec::new()),
        script: script.into_iter().collect(),
    })
}

impl Engine for ScriptedToolEngine {
    fn stream_chat(
        &self,
        request: ChatRequest,
    ) -> BoxStream<'_, tessari_chat_core::Result<EngineEvent>> {
        let names: Vec<String> = request.tools.iter().map(|t| t.name.clone()).collect();
        let n = match self.round_tool_names.lock() {
            Ok(mut v) => {
                v.push(names);
                v.len()
            }
            Err(_) => 1,
        };
        if n <= self.script.len() {
            let (name, args) = self.script[n - 1].clone();
            Box::pin(stream::iter(vec![
                Ok(EngineEvent::ToolCall {
                    id: format!("w5-call-{n}"),
                    name,
                    arguments: args,
                }),
                Ok(EngineEvent::Done),
            ]))
        } else {
            Box::pin(stream::iter(vec![
                Ok(EngineEvent::Token {
                    delta: "W5_DONE".to_string(),
                }),
                Ok(EngineEvent::Done),
            ]))
        }
    }

    fn context_window(&self) -> Option<u64> {
        None
    }

    fn supports_images(&self) -> bool {
        self.vision
    }
}

pub(super) async fn drain_stream(
    store: &StorageStore,
    chat_id: tessari_chat_types::ChatId,
    prompt: &str,
) {
    let mut s = store.stream_reply(
        chat_id,
        prompt.to_string(),
        Vec::new(),
        ComposerMode::Auto,
        Default::default(),
        None,
    );
    tokio::time::timeout(Duration::from_secs(25), async {
        while let Some(_ev) = s.next().await {}
    })
    .await
    .expect("stream drains within timeout");
}
