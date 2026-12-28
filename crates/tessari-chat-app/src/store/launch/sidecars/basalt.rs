//! Store launch helper for local Basalt `.basalt` pack files.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use tessari_chat_core::engines::Engine;
use tessari_chat_infrastructure::engines::basalt::{
    basalt_binary, basalt_managed_root, basalt_supported_platform, build_basalt_config_json,
    installed_basalt_version, BasaltEngine, BASALT_MODEL_ALIAS,
};
use tessari_chat_infrastructure::engines::strata_engine::{RealStrataInstallIo, StrataInstallIo};
use tessari_chat_types::EngineId;

use super::pick_free_loopback_port;

fn resolve_installed_bin(engines_root: &Path) -> Result<PathBuf, String> {
    let os = std::env::consts::OS;
    if let Some(ver) = installed_basalt_version(engines_root) {
        let name = if os == "windows" {
            "basalt.exe"
        } else {
            "basalt"
        };
        let in_version = basalt_managed_root(engines_root)
            .join("versions")
            .join(ver)
            .join("bin")
            .join(name);
        if in_version.is_file() {
            return Ok(in_version);
        }
    }
    let current_bin = basalt_binary(engines_root, os);
    if current_bin.is_file() {
        return Ok(current_bin);
    }
    Err("Basalt engine is not installed - click Install on Engines -> Basalt".to_string())
}

pub(crate) async fn launch_basalt_pack(
    basalt_file: &str,
    engines_root: &Path,
    context_tokens: u64,
) -> Result<(Arc<dyn Engine>, String), String> {
    if !basalt_supported_platform(std::env::consts::OS) {
        return Err(
            "Basalt cannot run on macOS: Basalt runs on NVIDIA Blackwell GPUs on Windows or Linux (not supported on macOS)"
                .to_string(),
        );
    }
    let abs_model = std::fs::canonicalize(basalt_file)
        .map_err(|e| format!("Basalt pack file not found at {basalt_file}: {e}"))?;
    if !basalt_file.to_ascii_lowercase().ends_with(".basalt") {
        return Err(format!(
            "Basalt model must be a .basalt pack file: {basalt_file}"
        ));
    }
    let bin = resolve_installed_bin(engines_root)?;
    let port = pick_free_loopback_port()?;
    let cfg_json = build_basalt_config_json(&abs_model, BASALT_MODEL_ALIAS, port, context_tokens)?;
    let runtime_dir = engines_root.join(".basalt-runtime");
    tokio::fs::create_dir_all(&runtime_dir)
        .await
        .map_err(|e| format!("create Basalt runtime dir: {e}"))?;
    let cfg_path = runtime_dir.join(format!("config-{port}.json"));
    tokio::fs::write(&cfg_path, cfg_json)
        .await
        .map_err(|e| format!("write Basalt config {}: {e}", cfg_path.display()))?;

    let mut env = BTreeMap::new();
    if let Ok(cur) = std::env::var("PATH") {
        env.insert("PATH".to_string(), cur);
    }
    let io = RealStrataInstallIo;
    let check = io
        .run_program(
            &bin,
            &[
                "config".to_string(),
                "check".to_string(),
                cfg_path.to_string_lossy().into_owned(),
            ],
            &env,
            120,
        )
        .await
        .map_err(|e| format!("Basalt config check failed to run: {e}"))?;
    if !check.success {
        return Err(format!("Basalt config check failed: {}", check.stderr_tail));
    }

    let engine = BasaltEngine::new(EngineId::new("basalt"), &bin, &cfg_path, port)
        .map_err(|e| e.to_string())?;
    engine.start().await.map_err(|e| e.to_string())?;
    let stem = abs_model
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "Basalt model".to_string());
    Ok((Arc::new(engine), format!("{stem} (Basalt)")))
}
