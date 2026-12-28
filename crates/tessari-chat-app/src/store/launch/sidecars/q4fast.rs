//! Store launch helper for local qwen4_fast pack roots.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use tessari_chat_core::engines::Engine;
use tessari_chat_infrastructure::engines::qwen4_fast::{
    ensure_q4fast_python_deps, is_q4fast_pack_dir, q4fast_serve_py, q4fast_track_for_os,
    Qwen4FastEngine, Q4FAST_DEFAULT_CONTEXT_TOKENS,
};
use tessari_chat_infrastructure::engines::strata_engine::RealStrataInstallIo;
use tessari_chat_types::EngineId;

use super::pick_free_loopback_port;

async fn resolve_runtime_python(engines_root: &Path) -> Result<PathBuf, String> {
    // Healthy venv probe returns in milliseconds without pip; broken venvs (such as
    // tokenizers 1.x without classic API) self-heal to pinned tokenizers<1.0 on launch.
    ensure_q4fast_python_deps(engines_root, &RealStrataInstallIo)
        .await
        .map_err(|e| format!("qwen4_fast Python environment repair failed: {e}"))
}

pub(crate) async fn launch_q4fast_pack(
    pack_root: &str,
    engines_root: &Path,
    context_tokens: u64,
) -> Result<(Arc<dyn Engine>, String), String> {
    let pack_path = Path::new(pack_root);
    if !is_q4fast_pack_dir(pack_path) {
        return Err(format!(
            "qwen4_fast pack is incomplete or missing tokenizer - click Install on Engines -> qwen4_fast and download the pack tab: {pack_root}"
        ));
    }
    let serve_py = q4fast_serve_py(engines_root);
    if !serve_py.is_file() {
        return Err(
            "qwen4_fast runtime is not installed - click Install on Engines -> qwen4_fast"
                .to_string(),
        );
    }
    let python = resolve_runtime_python(engines_root).await?;
    let port = pick_free_loopback_port()?;
    let track = q4fast_track_for_os(std::env::consts::OS);
    let context_tokens = if context_tokens == 0 {
        Q4FAST_DEFAULT_CONTEXT_TOKENS
    } else {
        context_tokens
    };
    let engine = Qwen4FastEngine::new(
        EngineId::new("qwen4_fast"),
        python,
        serve_py,
        pack_path,
        port,
        track,
    )
    .map_err(|e| e.to_string())?
    .with_context_tokens(context_tokens);
    engine.start().await.map_err(|e| e.to_string())?;
    let label = pack_path
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "qwen4_fast".to_string());
    Ok((Arc::new(engine), label))
}
