//! Basalt OpenAI sidecar adapter (`basalt serve --config <json>` on loopback).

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

pub struct BasaltEngine {
    inner: OpenAiCompatibleEngine,
    basalt_bin: PathBuf,
    config_path: PathBuf,
    port: u16,
    // bgv-allow(tokio-mutex): guard spans .await only for child kill/reap lifecycle
    process: Arc<Mutex<Option<Child>>>,
    ready_timeout: Duration,
}

impl BasaltEngine {
    pub fn new(
        id: EngineId,
        basalt_bin: impl Into<PathBuf>,
        config_path: impl Into<PathBuf>,
        port: u16,
    ) -> tessari_chat_core::Result<Self> {
        let inner = OpenAiCompatibleEngine::new(
            id,
            format!("http://127.0.0.1:{port}/v1"),
            super::BASALT_MODEL_ALIAS.to_string(),
        )?;
        Ok(Self {
            inner,
            basalt_bin: basalt_bin.into(),
            config_path: config_path.into(),
            port,
            process: Arc::new(Mutex::new(None)),
            ready_timeout: Duration::from_secs(300),
        })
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
        let mut command = Command::new(&self.basalt_bin);
        command
            .arg("serve")
            .arg("--config")
            .arg(&self.config_path)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .kill_on_drop(true);
        #[cfg(unix)]
        command.process_group(0);
        let mut process = command
            .spawn()
            .map_err(|e| tessari_chat_core::Error::Engine(format!("spawn basalt serve: {e}")))?;

        let health_url = format!("http://127.0.0.1:{}/health", self.port);
        #[derive(serde::Deserialize)]
        struct BasaltHealth {
            loaded: Option<bool>,
        }
        let client = reqwest::Client::new();
        let wait = timeout(self.ready_timeout, async {
            loop {
                if let Ok(Some(status)) = process.try_wait() {
                    return Err(format!("basalt serve exited before model loaded: {status}"));
                }
                if let Ok(resp) = client.get(&health_url).send().await {
                    if resp.status().is_success() {
                        if let Ok(h) = resp.json::<BasaltHealth>().await {
                            if h.loaded == Some(true) {
                                return Ok(());
                            }
                        }
                    }
                }
                tokio::time::sleep(Duration::from_millis(400)).await;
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
                Err(tessari_chat_core::Error::Engine(
                    "basalt serve /health did not report loaded=true in time".to_string(),
                ))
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

    pub fn config_path(&self) -> &Path {
        &self.config_path
    }
}

impl Drop for BasaltEngine {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.process.try_lock() {
            if let Some(mut child) = guard.take() {
                child_group::kill_group_now(&mut child);
            }
        }
    }
}

impl Engine for BasaltEngine {
    fn stream_chat(
        &self,
        request: ChatRequest,
    ) -> futures::stream::BoxStream<'_, tessari_chat_core::Result<EngineEvent>> {
        self.inner.stream_chat(request)
    }

    fn context_window(&self) -> Option<u64> {
        self.inner.context_window()
    }

    fn shutdown(&self) -> futures::future::BoxFuture<'_, ()> {
        Box::pin(async move { self.stop().await })
    }
}
