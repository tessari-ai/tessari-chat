//! `StorageStore` lifecycle integration test for `C06` active coding-chat LSP roots on temp dirs.

use std::collections::BTreeSet;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use futures::{stream, StreamExt};
use tessari_chat_core::chats::ChatMode;
use tessari_chat_core::engines::{ChatRequest, Engine, EngineEvent};
use tessari_chat_storage::Storage;
use tessari_chat_ui::views::{ChatStore, StreamEvent};
use tessari_chat_ui::{AppSettings, ComposerMode};

use crate::store::StorageStore;

#[derive(Clone, Copy, PartialEq, Eq)]
enum GateEnd {
    Text,
    Fail,
}

struct GateSpec {
    started: tokio::sync::oneshot::Sender<()>,
    release: tokio::sync::oneshot::Receiver<()>,
    end: GateEnd,
}

struct GateEngine {
    gates: Mutex<std::collections::HashMap<String, GateSpec>>,
}

impl GateEngine {
    fn stream_for(
        spec: GateSpec,
    ) -> futures::stream::BoxStream<'static, tessari_chat_core::Result<EngineEvent>> {
        let GateSpec {
            started,
            release,
            end,
        } = spec;
        let tail_items: Vec<tessari_chat_core::Result<EngineEvent>> = match end {
            GateEnd::Text => vec![
                Ok(EngineEvent::FinishReason {
                    reason: "stop".to_string(),
                }),
                Ok(EngineEvent::Done),
            ],
            GateEnd::Fail => Vec::new(),
        };
        let head = stream::once(async move {
            let _ = started.send(());
            let _ = release.await;
            match end {
                GateEnd::Text => Ok(EngineEvent::Token {
                    delta: "turn done".to_string(),
                }),
                GateEnd::Fail => Err(tessari_chat_core::Error::Engine(
                    "injected turn failure".to_string(),
                )),
            }
        });
        Box::pin(head.chain(stream::iter(tail_items)))
    }
}

impl Engine for GateEngine {
    fn stream_chat(
        &self,
        request: ChatRequest,
    ) -> futures::stream::BoxStream<'_, tessari_chat_core::Result<EngineEvent>> {
        let prompt = request
            .messages
            .iter()
            .rev()
            .find(|m| m.role() == tessari_chat_core::chats::Role::User)
            .map(|m| m.content().to_string());
        let next_spec = prompt.and_then(|key| {
            self.gates
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .remove(&key)
        });
        match next_spec {
            Some(spec) => Self::stream_for(spec),
            None => Box::pin(stream::iter(vec![Ok(EngineEvent::Done)])),
        }
    }

    fn context_window(&self) -> Option<u64> {
        None
    }
}

fn gate_pair(
    end: GateEnd,
) -> (
    GateSpec,
    tokio::sync::oneshot::Receiver<()>,
    tokio::sync::oneshot::Sender<()>,
) {
    let (stx, srx) = tokio::sync::oneshot::channel::<()>();
    let (rtx, rrx) = tokio::sync::oneshot::channel::<()>();
    (
        GateSpec {
            started: stx,
            release: rrx,
            end,
        },
        srx,
        rtx,
    )
}

fn bset(items: &[PathBuf]) -> BTreeSet<PathBuf> {
    items.iter().cloned().collect()
}

fn canon(p: &std::path::Path) -> PathBuf {
    std::fs::canonicalize(p).unwrap_or_else(|e| panic!("canon {}: {e}", p.display()))
}

#[test]
fn lsp_active_roots_storage_store_lifecycle_on_temp_dirs() {
    crate::runtime::tokio_runtime().block_on(async {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let base = std::env::temp_dir().join(format!("sg04-lsp-life-{}-{nanos}", std::process::id()));
        let trusted_dir = base.join("trusted");
        let code_dir = base.join("coding-wd");
        let chat_dir = base.join("plain-chat-wd");
        for d in [&trusted_dir, &code_dir, &chat_dir] {
            std::fs::create_dir_all(d).expect("create lifecycle dir");
        }
        let trusted_canon = canon(&trusted_dir);
        let code_canon = canon(&code_dir);
        let _chat_canon = canon(&chat_dir);

        let (g1, s1_start, r1) = gate_pair(GateEnd::Text);
        let (g2, s2_start, r2) = gate_pair(GateEnd::Text);
        let (g3, s3_start, r3) = gate_pair(GateEnd::Fail);
        let engine = Arc::new(GateEngine {
            gates: Mutex::new(std::collections::HashMap::from([
                ("write code".to_string(), g1),
                ("just talk".to_string(), g2),
                ("fail turn".to_string(), g3),
            ])),
        });

        let storage = Storage::in_memory().await.expect("in-memory storage");
        let engine_dyn: Arc<dyn Engine> = engine;
        let store = crate::stream_error_survival_tests::build_store_with_engine(&base, &storage, engine_dyn);

        let mut settings = AppSettings::default();
        settings.lsp_diagnostics.enabled = true;
        settings.lsp_diagnostics.trusted_roots = vec![trusted_canon.to_string_lossy().into_owned()];
        <StorageStore as ChatStore>::save_app_settings(&store, &settings)
            .await
            .expect("save app settings");

        let chat_a = <StorageStore as ChatStore>::create_chat(&store, None).await.expect("chat a");
        let cid_a = chat_a.id();
        storage.chats().set_chat_working_dir(cid_a, code_canon.to_string_lossy().into_owned()).await.expect("wd a");
        <StorageStore as ChatStore>::set_chat_mode(&store, cid_a, ChatMode::Coding).await.expect("mode a");

        let chat_b = <StorageStore as ChatStore>::create_chat(&store, None).await.expect("chat b");
        let cid_b = chat_b.id();
        storage.chats().set_chat_working_dir(cid_b, chat_dir.to_string_lossy().into_owned()).await.expect("wd b");
        <StorageStore as ChatStore>::set_chat_mode(&store, cid_b, ChatMode::Chat).await.expect("mode b");

        let trusted_slice = vec![trusted_canon.clone()];
        assert!(
            store.lsp_active_roots.active_roots().is_empty(),
            "before any turn starts active LSP roots must be empty"
        );

        let s_a = store.stream_reply(cid_a, "write code".to_string(), Vec::new(), ComposerMode::Auto, Default::default(), None);
        let h_a = tokio::spawn(async move {
            let mut s: futures::stream::BoxStream<'static, Result<StreamEvent, String>> = s_a;
            while let Some(_ev) = s.next().await {}
        });
        let s_b = store.stream_reply(cid_b, "just talk".to_string(), Vec::new(), ComposerMode::Auto, Default::default(), None);
        let h_b = tokio::spawn(async move {
            let mut s: futures::stream::BoxStream<'static, Result<StreamEvent, String>> = s_b;
            while let Some(_ev) = s.next().await {}
        });

        tokio::time::timeout(Duration::from_secs(20), s1_start).await.expect("turn a started signal").expect("s1 tx");
        tokio::time::timeout(Duration::from_secs(20), s2_start).await.expect("turn b started signal").expect("s2 tx");

        let active_while_running = bset(&store.lsp_active_roots.active_roots());
        let eff_while_running = bset(&store.lsp_active_roots.effective_roots(&trusted_slice));
        assert_eq!(
            active_while_running,
            bset(&[code_canon.clone()]),
            "active coding root must be present while coding turn is running and non-coding adds 0: {active_while_running:?}"
        );
        assert_eq!(
            eff_while_running,
            bset(&[trusted_canon.clone(), code_canon.clone()]),
            "effective LSP roots during running turns must be trusted union active coding roots"
        );

        r2.send(()).expect("release non-coding turn");
        tokio::time::timeout(Duration::from_secs(20), h_b).await.expect("non-coding task joins").expect("h_b join ok");
        assert_eq!(
            bset(&store.lsp_active_roots.active_roots()),
            bset(&[code_canon.clone()]),
            "after non-coding turn finishes active coding root must still remain"
        );

        r1.send(()).expect("release coding turn");
        tokio::time::timeout(Duration::from_secs(20), h_a).await.expect("coding task joins").expect("h_a join ok");
        assert!(
            store.lsp_active_roots.active_roots().is_empty(),
            "active coding root must be removed after coding turn finishes"
        );
        assert_eq!(bset(&store.lsp_active_roots.effective_roots(&trusted_slice)), bset(&trusted_slice));

        // Error exit path: running coding turn fails in engine -> guard Drop still removes root.
        let s_err = store.stream_reply(cid_a, "fail turn".to_string(), Vec::new(), ComposerMode::Auto, Default::default(), None);
        let h_err = tokio::spawn(async move {
            let mut s: futures::stream::BoxStream<'static, Result<StreamEvent, String>> = s_err;
            while let Some(_ev) = s.next().await {}
        });
        tokio::time::timeout(Duration::from_secs(20), s3_start).await.expect("error turn started signal").expect("s3 tx");
        assert_eq!(
            bset(&store.lsp_active_roots.active_roots()),
            bset(&[code_canon.clone()]),
            "coding root must be present during second running turn before failure"
        );
        r3.send(()).expect("release failing turn");
        tokio::time::timeout(Duration::from_secs(20), h_err).await.expect("error task joins").expect("h_err join ok");
        assert!(
            store.lsp_active_roots.active_roots().is_empty(),
            "active coding root must be removed automatically after chat turn errors or stops"
        );

        let _ = std::fs::remove_dir_all(&base);
    });
}
