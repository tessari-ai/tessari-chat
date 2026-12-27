//! llama.cpp sidecar engine: manages a `llama-server` process and talks to it
//! over its OpenAI-compatible endpoint.

use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;

use tokio::process::{Child, Command};
use tokio::sync::Mutex;
use tokio::time::timeout;

use tessari_chat_core::engines::{DrafterSpec, MemoryPlacement};

use super::OpenAiCompatibleEngine;

/// How long we wait for the server to answer its port.
const START_TIMEOUT: Duration = Duration::from_secs(60);

/// An engine backed by a managed `llama-server` child process.
pub struct LlamaCppEngine {
    process: Arc<Mutex<Option<Child>>>,
    server_binary: PathBuf,
    model_path: PathBuf,
    port: u16,
    placement: MemoryPlacement,
    drafter: Option<DrafterSpec>,
    mmproj: Option<PathBuf>,
    inner: OpenAiCompatibleEngine,
}

impl LlamaCppEngine {
    /// Composes the engine around a server binary, a GGUF model and a loopback port.
    pub fn new(
        id: tessari_chat_types::EngineId,
        server_binary: impl Into<PathBuf>,
        model_path: impl Into<PathBuf>,
        port: u16,
    ) -> tessari_chat_core::Result<Self> {
        let model_path = model_path.into();
        if !model_path.as_path().exists() {
            return Err(tessari_chat_core::Error::Validation(
                "llama.cpp model file does not exist",
            ));
        }
        let model_name = model_path
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("model")
            .to_string();
        let inner =
            OpenAiCompatibleEngine::new(id, format!("http://127.0.0.1:{port}/v1"), model_name)?;
        Ok(Self {
            process: Arc::new(Mutex::new(None)),
            server_binary: server_binary.into(),
            model_path,
            port,
            placement: MemoryPlacement::default(),
            drafter: None,
            mmproj: None,
            inner,
        })
    }

    /// Sets the memory placement policy (GPU layers / RAM pinning / SSD spill).
    pub fn with_placement(mut self, placement: MemoryPlacement) -> Self {
        self.placement = placement;
        self
    }

    /// Attaches a draft model for speculative decoding (`--spec-draft-model`).
    pub fn with_drafter(mut self, drafter: DrafterSpec) -> Self {
        self.drafter = Some(drafter);
        self
    }

    /// Attaches the model's vision projector (`--mmproj`).
    pub fn with_mmproj(mut self, mmproj: impl Into<PathBuf>) -> Self {
        self.mmproj = Some(mmproj.into());
        self
    }

    /// llama-server arguments for the current model and placement.
    fn server_args(&self) -> Vec<String> {
        let mut args = vec![
            "--model".to_string(),
            self.model_path.to_string_lossy().into_owned(),
            "--port".to_string(),
            self.port.to_string(),
            "--host".to_string(),
            "127.0.0.1".to_string(),
            "--jinja".to_string(),
            "--n-gpu-layers".to_string(),
            self.placement.gpu_layers.as_flag_value(),
            "-c".to_string(),
            self.placement.context_tokens.to_string(),
            "-t".to_string(),
            self.placement.threads.to_string(),
        ];
        if self.placement.keep_in_ram {
            args.push("--mlock".to_string());
        }
        if !self.placement.allow_ssd_spill {
            args.push("--no-mmap".to_string());
        }
        if self.placement.cache_type_k != tessari_chat_core::engines::CacheType::F16 {
            args.push("--cache-type-k".to_string());
            args.push(self.placement.cache_type_k.as_flag_value().to_string());
        }
        if self.placement.cache_type_v != tessari_chat_core::engines::CacheType::F16 {
            args.push("--cache-type-v".to_string());
            args.push(self.placement.cache_type_v.as_flag_value().to_string());
        }
        if self.placement.flash_attention {
            args.push("--flash-attn".to_string());
        }
        if self.placement.moe_cache_mib > 0 {
            args.push("--moe-cache-mib".to_string());
            args.push(self.placement.moe_cache_mib.to_string());
        }
        if self.placement.experts_in_ram {
            args.push("--override-tensor".to_string());
            args.push(r".*\.ffn_.*_exps\.=CPU".to_string());
        }
        if let Some(drafter) = &self.drafter {
            args.push("--spec-draft-model".to_string());
            args.push(drafter.model.clone());
            args.push("--spec-draft-n-max".to_string());
            args.push(drafter.draft_tokens.to_string());
        }
        if let Some(mmproj) = &self.mmproj {
            args.push("--mmproj".to_string());
            args.push(mmproj.to_string_lossy().into_owned());
        }
        args
    }

    /// Server binary path this engine manages.
    pub fn server_binary(&self) -> &Path {
        &self.server_binary
    }

    /// Starts the server process and waits for its endpoint to accept connections.
    pub async fn start(&self) -> tessari_chat_core::Result<()> {
        // A leftover sidecar (ours) or a foreign process may hold the port;
        // reclaim gives a clear error instead of a silent readiness timeout.
        super::sidecar::reclaim_loopback_port(self.port)
            .await
            .map_err(tessari_chat_core::Error::Engine)?;
        let mut command = Command::new(&self.server_binary);
        command
            .args(self.server_args())
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let mut process = command
            .spawn()
            .map_err(|error| tessari_chat_core::Error::Engine(error.to_string()))?;

        let ready = timeout(START_TIMEOUT, self.wait_ready()).await;
        match ready {
            Ok(Ok(())) => {
                *self.process.lock().await = Some(process);
                Ok(())
            }
            Ok(Err(error)) => {
                let detail = Self::drain_stderr(&mut process).await;
                let _ = process.kill().await;
                Err(Self::with_stderr(error, detail))
            }
            Err(_) => {
                let detail = Self::drain_stderr(&mut process).await;
                let _ = process.kill().await;
                Err(Self::with_stderr(
                    tessari_chat_core::Error::Engine(
                        "llama-server did not become ready in time".to_string(),
                    ),
                    detail,
                ))
            }
        }
    }

    /// Reads whatever the server printed to stderr after a failed start
    /// (an unknown flag, a bind error, a missing dylib) so the launch error
    /// names the cause instead of leaving a silent hang.
    async fn drain_stderr(process: &mut tokio::process::Child) -> Option<String> {
        use tokio::io::AsyncReadExt as _;
        let mut stderr = process.stderr.take()?;
        let mut buffer = Vec::new();
        let _ = tokio::time::timeout(Duration::from_secs(2), stderr.read_to_end(&mut buffer)).await;
        let text = String::from_utf8_lossy(&buffer);
        let tail = text.lines().rev().take(4).collect::<Vec<_>>();
        let detail = tail.into_iter().rev().collect::<Vec<_>>().join("\n");
        (!detail.trim().is_empty()).then_some(detail)
    }

    /// Appends the captured stderr tail to a launch error. The incoming
    /// error is already `Error::Engine` from the readiness paths — wrapping
    /// it again would display the "engine error:" prefix twice.
    fn with_stderr(
        error: tessari_chat_core::Error,
        detail: Option<String>,
    ) -> tessari_chat_core::Error {
        let Some(detail) = detail else {
            return error;
        };
        match error {
            tessari_chat_core::Error::Engine(message) => {
                tessari_chat_core::Error::Engine(format!("{message}: {detail}"))
            }
            other => other,
        }
    }

    /// Stops the managed server process.
    pub async fn stop(&self) {
        if let Some(mut process) = self.process.lock().await.take() {
            let _ = process.kill().await;
        }
    }

    async fn wait_ready(&self) -> tessari_chat_core::Result<()> {
        let url = format!("http://127.0.0.1:{}/health", self.port);
        loop {
            match reqwest::Client::new().get(&url).send().await {
                Ok(response) if response.status().is_success() => return Ok(()),
                _ => tokio::time::sleep(Duration::from_millis(250)).await,
            }
        }
    }
}

impl tessari_chat_core::engines::Engine for LlamaCppEngine {
    fn stream_chat(
        &self,
        request: tessari_chat_core::engines::ChatRequest,
    ) -> futures::stream::BoxStream<
        '_,
        tessari_chat_core::Result<tessari_chat_core::engines::EngineEvent>,
    > {
        self.inner.stream_chat(request)
    }

    fn context_window(&self) -> Option<u64> {
        Some(u64::from(self.placement.context_tokens))
    }

    fn shutdown(&self) -> futures::future::BoxFuture<'_, ()> {
        Box::pin(async move {
            self.stop().await;
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn server_args_encode_placement() {
        let model = std::env::temp_dir().join(format!("tessari-args-{}.gguf", std::process::id()));
        std::fs::write(&model, b"gguf").unwrap();
        let mut engine = LlamaCppEngine::new(
            tessari_chat_types::EngineId::new("t"),
            "/bin/llama-server",
            &model,
            8080,
        )
        .unwrap();
        engine.placement = MemoryPlacement {
            gpu_layers: tessari_chat_core::engines::GpuLayers::Count(20),
            context_tokens: 16384,
            threads: 6,
            keep_in_ram: true,
            allow_ssd_spill: false,
            cache_type_k: tessari_chat_core::engines::CacheType::Q8_0,
            cache_type_v: tessari_chat_core::engines::CacheType::Q4_0,
            flash_attention: true,
            moe_cache_mib: 1024,
            experts_in_ram: true,
        };
        let args = engine.server_args();
        let flag = |name: &str| {
            args.iter()
                .position(|arg| arg == name)
                .and_then(|index| args.get(index + 1))
                .cloned()
                .unwrap_or_default()
        };
        assert_eq!(flag("--n-gpu-layers"), "20");
        assert_eq!(flag("-c"), "16384");
        assert_eq!(flag("-t"), "6");
        assert_eq!(flag("--cache-type-k"), "q8_0");
        assert_eq!(flag("--cache-type-v"), "q4_0");
        assert_eq!(flag("--moe-cache-mib"), "1024");
        assert_eq!(flag("--override-tensor"), r".*\.ffn_.*_exps\.=CPU");
        assert!(args.iter().any(|arg| arg == "--mlock"));
        assert!(args.iter().any(|arg| arg == "--no-mmap"));
        assert!(args.iter().any(|arg| arg == "--flash-attn"));
        // No drafter attached: speculative flags stay absent.
        assert!(!args.iter().any(|arg| arg == "--spec-draft-model"));
    }

    #[test]
    fn server_args_encode_turbo_kv_flags() {
        use tessari_chat_core::engines::CacheType;
        let model = std::env::temp_dir().join(format!("tessari-turbo-{}.gguf", std::process::id()));
        std::fs::write(&model, b"gguf").unwrap();
        for (kv, expected) in [(CacheType::Turbo3, "turbo3"), (CacheType::Turbo4, "turbo4")] {
            let mut engine = LlamaCppEngine::new(
                tessari_chat_types::EngineId::new("tq"),
                "/bin/llama-server",
                &model,
                47996,
            )
            .unwrap();
            let mut p = MemoryPlacement::balanced();
            p.cache_type_k = kv;
            p.cache_type_v = kv;
            p.flash_attention = true;
            engine.placement = p;
            let args = engine.server_args();
            let flag_val = |name: &str| {
                args.iter()
                    .position(|arg| arg == name)
                    .and_then(|i| args.get(i + 1))
                    .map(String::as_str)
            };
            assert_eq!(flag_val("--cache-type-k"), Some(expected));
            assert_eq!(flag_val("--cache-type-v"), Some(expected));
            assert!(args.iter().any(|a| a == "--flash-attn"));
        }
        std::fs::remove_file(&model).ok();
    }

    #[test]
    fn server_args_encode_drafter() {
        let model = std::env::temp_dir().join(format!("tessari-draft-{}.gguf", std::process::id()));
        std::fs::write(&model, b"gguf").unwrap();
        let engine = LlamaCppEngine::new(
            tessari_chat_types::EngineId::new("t"),
            "/bin/llama-server",
            &model,
            8080,
        )
        .unwrap()
        .with_drafter(DrafterSpec {
            model: "/models/draft.gguf".to_string(),
            draft_tokens: 8,
        });
        let args = engine.server_args();
        let flag = |name: &str| {
            args.iter()
                .position(|arg| arg == name)
                .and_then(|index| args.get(index + 1))
                .cloned()
                .unwrap_or_default()
        };
        assert_eq!(flag("--spec-draft-model"), "/models/draft.gguf");
        assert_eq!(flag("--spec-draft-n-max"), "8");
    }

    #[test]
    fn test_server_args_mmproj_flag_present_only_with_mmproj() {
        let model =
            std::env::temp_dir().join(format!("tessari-mmproj-{}.gguf", std::process::id()));
        std::fs::write(&model, b"gguf").expect("write model");
        let base = LlamaCppEngine::new(
            tessari_chat_types::EngineId::new("t"),
            "/bin/llama-server",
            &model,
            8080,
        )
        .expect("engine")
        .server_args();
        assert!(!base.iter().any(|a| a == "--mmproj"));

        let with = LlamaCppEngine::new(
            tessari_chat_types::EngineId::new("t"),
            "/bin/llama-server",
            &model,
            8080,
        )
        .expect("engine")
        .with_mmproj("/models/m/mmproj-Q8_0.gguf")
        .server_args();
        let idx = with
            .iter()
            .position(|a| a == "--mmproj")
            .expect("--mmproj flag");
        assert_eq!(
            with.get(idx + 1).map(String::as_str),
            Some("/models/m/mmproj-Q8_0.gguf")
        );

        let _ = std::fs::remove_file(&model);
    }

    #[test]
    fn rejects_missing_model_file() {
        let result = LlamaCppEngine::new(
            tessari_chat_types::EngineId::new("llamacpp"),
            "/nonexistent/llama-server",
            "/nonexistent/model.gguf",
            8080,
        );
        assert!(matches!(
            result,
            Err(tessari_chat_core::Error::Validation(_))
        ));
    }
}
