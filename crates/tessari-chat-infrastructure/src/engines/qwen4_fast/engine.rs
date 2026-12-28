//! qwen4_fast OpenAI sidecar adapter managing `tools/serve.py` child process.

use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;

use tokio::process::{Child, Command};
use tokio::sync::Mutex;
use tokio::time::timeout;

use tessari_chat_core::engines::{ChatRequest, Engine, EngineEvent};
use tessari_chat_types::EngineId;

use super::super::{child_group, OpenAiCompatibleEngine};

pub struct Qwen4FastEngine {
    inner: OpenAiCompatibleEngine,
    python: PathBuf,
    serve_py: PathBuf,
    pack_root: PathBuf,
    track: String,
    port: u16,
    context_tokens: u64,
    // bgv-allow(tokio-mutex): guard spans .await only for child kill/reap lifecycle
    process: Arc<Mutex<Option<Child>>>,
    ready_timeout: Duration,
}

impl Qwen4FastEngine {
    pub fn new(
        id: EngineId,
        python: impl Into<PathBuf>,
        serve_py: impl Into<PathBuf>,
        pack_root: impl Into<PathBuf>,
        port: u16,
        track: &str,
    ) -> tessari_chat_core::Result<Self> {
        let pack_root = pack_root.into();
        let inner = OpenAiCompatibleEngine::new(
            id,
            format!("http://127.0.0.1:{port}/v1"),
            super::Q4FAST_MODEL_ID.to_string(),
        )?;
        Ok(Self {
            inner,
            python: python.into(),
            serve_py: serve_py.into(),
            pack_root,
            track: track.to_string(),
            port,
            context_tokens: super::Q4FAST_DEFAULT_CONTEXT_TOKENS,
            process: Arc::new(Mutex::new(None)),
            ready_timeout: Duration::from_secs(180),
        })
    }

    pub fn with_context_tokens(mut self, tokens: u64) -> Self {
        self.context_tokens = tokens.max(1_024);
        self
    }

    pub fn with_ready_timeout(mut self, d: Duration) -> Self {
        self.ready_timeout = d;
        self
    }

    pub async fn start(&self) -> tessari_chat_core::Result<()> {
        {
            let mut guard = self.process.lock().await;
            if let Some(existing) = guard.as_mut() {
                if matches!(existing.try_wait(), Ok(None)) {
                    return Ok(());
                }
            }
            guard.take();
        }
        if !self.serve_py.is_file() {
            return Err(tessari_chat_core::Error::Engine(format!(
                "qwen4_fast serve.py not found at {} (install qwen4_fast on Engines page)",
                self.serve_py.display()
            )));
        }
        let log_path = std::env::temp_dir().join(format!(
            "tessari-q4fast-serve-{}-{}.log",
            std::process::id(),
            self.port
        ));
        let log_file = std::fs::File::create(&log_path).map_err(|e| {
            tessari_chat_core::Error::Engine(format!(
                "create qwen4_fast server log {}: {e}",
                log_path.display()
            ))
        })?;
        let log_err = log_file.try_clone().map_err(|e| {
            tessari_chat_core::Error::Engine(format!("clone qwen4_fast server log handle: {e}"))
        })?;
        let mut command = Command::new(&self.python);
        command
            .arg(&self.serve_py)
            .args(super::q4fast_serve_args(
                self.port,
                &self.pack_root,
                &self.track,
            ))
            .arg("--max-seq")
            .arg(self.context_tokens.to_string())
            .stdin(Stdio::null())
            .stdout(Stdio::from(log_file))
            .stderr(Stdio::from(log_err))
            .kill_on_drop(true);
        #[cfg(unix)]
        command.process_group(0);
        let mut process = command.spawn().map_err(|e| {
            tessari_chat_core::Error::Engine(format!("spawn qwen4_fast serve.py: {e}"))
        })?;

        let health_url = format!("http://127.0.0.1:{}/health", self.port);
        let client = reqwest::Client::new();
        let wait = timeout(self.ready_timeout, async {
            loop {
                if let Ok(Some(status)) = process.try_wait() {
                    return Err(format!(
                        "qwen4_fast serve.py exited before becoming ready: {status}{} (log: {})",
                        serve_log_tail(&log_path),
                        log_path.display()
                    ));
                }
                if let Ok(resp) = client.get(&health_url).send().await {
                    if resp.status().is_success() {
                        return Ok(());
                    }
                }
                tokio::time::sleep(Duration::from_millis(300)).await;
            }
        })
        .await;
        match wait {
            Ok(Ok(())) => {
                *self.process.lock().await = Some(process);
                Ok(())
            }
            Ok(Err(msg)) => {
                child_group::stop_child_group(&mut process).await;
                Err(tessari_chat_core::Error::Engine(msg))
            }
            Err(_) => {
                child_group::stop_child_group(&mut process).await;
                Err(tessari_chat_core::Error::Engine(format!(
                    "qwen4_fast server did not become ready in time{} (log: {})",
                    serve_log_tail(&log_path),
                    log_path.display()
                )))
            }
        }
    }

    pub async fn stop(&self) {
        if let Some(mut process) = self.process.lock().await.take() {
            child_group::stop_child_group(&mut process).await;
        }
    }

    pub fn port(&self) -> u16 {
        self.port
    }

    pub fn track(&self) -> &str {
        &self.track
    }

    pub fn serve_py_path(&self) -> &Path {
        &self.serve_py
    }
}

fn serve_log_tail(path: &Path) -> String {
    match std::fs::read(path) {
        Ok(bytes) if !bytes.is_empty() => {
            let start = bytes.len().saturating_sub(4096);
            let tail = String::from_utf8_lossy(&bytes[start..]);
            let trimmed = tail.trim();
            if trimmed.is_empty() {
                String::new()
            } else {
                format!("\n{trimmed}")
            }
        }
        _ => String::new(),
    }
}

impl Drop for Qwen4FastEngine {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.process.try_lock() {
            if let Some(mut child) = guard.take() {
                child_group::kill_group_now(&mut child);
            }
        }
    }
}

impl Engine for Qwen4FastEngine {
    fn stream_chat(
        &self,
        request: ChatRequest,
    ) -> futures::stream::BoxStream<'_, tessari_chat_core::Result<EngineEvent>> {
        self.inner.stream_chat(request)
    }

    fn context_window(&self) -> Option<u64> {
        Some(self.context_tokens)
    }

    fn supports_images(&self) -> bool {
        false
    }

    fn shutdown(&self) -> futures::future::BoxFuture<'_, ()> {
        Box::pin(async move { self.stop().await })
    }
}
