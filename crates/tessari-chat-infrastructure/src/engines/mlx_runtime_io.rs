//! Async IO adapters and seams for MLX Python probing and bounded command execution.

use std::path::Path;
use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use tokio::io::AsyncReadExt;

use super::mlx_runtime::{
    parse_python_probe, sort_pyenv_versions_desc, PythonProbe, PROBE_PYTHON_CODE,
};
use crate::mcp::stdio::safe_base_env;

/// Maximum stderr tail kept for pip/venv error messages (8 KiB).
pub const MAX_MLX_STDERR_BYTES: u64 = 8_192;
/// Timeout budget for pip install of `mlx-lm` into managed venv (10 min).
pub const PIP_MLX_TIMEOUT_SECS: u64 = 600;
/// Timeout budget for creating a Python venv (180 s).
pub const VENV_CREATE_TIMEOUT_SECS: u64 = 180;

/// Seam probing a Python interpreter for version / `mlx_lm` / `venv`.
#[async_trait]
pub trait MlxRuntimeProbe: Send + Sync {
    async fn probe(&self, python: &Path) -> Option<PythonProbe>;
}

/// Production probe executing `python -c PROBE_PYTHON_CODE` with bounded 5 s timeout.
#[derive(Debug, Default)]
pub struct RealMlxProbe;

#[async_trait]
impl MlxRuntimeProbe for RealMlxProbe {
    async fn probe(&self, python: &Path) -> Option<PythonProbe> {
        if !python.is_file() {
            return None;
        }
        let mut cmd = tokio::process::Command::new(python);
        cmd.arg("-c")
            .arg(PROBE_PYTHON_CODE)
            .env_clear()
            .envs(safe_base_env())
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true);
        let out = tokio::time::timeout(Duration::from_secs(5), cmd.output())
            .await
            .ok()?
            .ok()?;
        if !out.status.success() {
            return None;
        }
        parse_python_probe(&String::from_utf8_lossy(&out.stdout))
    }
}

/// Captured outcome of one bounded command run for MLX install.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MlxRunOut {
    pub success: bool,
    pub code: Option<i32>,
    pub stderr_tail: String,
}

/// Bounded command runner seam (no shell strings; argv-only).
#[async_trait]
pub trait MlxCommandRunner: Send + Sync {
    async fn run(
        &self,
        program: &Path,
        args: &[String],
        timeout: Duration,
    ) -> Result<MlxRunOut, String>;
}

/// Production tokio subprocess runner: scrubbed safe base env (keeps HOME), process group, timeout kill.
#[derive(Debug, Default)]
pub struct ProcessMlxRunner;

#[async_trait]
impl MlxCommandRunner for ProcessMlxRunner {
    async fn run(
        &self,
        program: &Path,
        args: &[String],
        timeout: Duration,
    ) -> Result<MlxRunOut, String> {
        let mut cmd = tokio::process::Command::new(program);
        cmd.args(args)
            .env_clear()
            .envs(safe_base_env())
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        #[cfg(unix)]
        cmd.process_group(0);
        let mut child = cmd
            .spawn()
            .map_err(|e| format!("spawn {}: {e}", program.display()))?;
        let mut stderr = child.stderr.take();
        let work = async {
            let mut bytes = Vec::new();
            if let Some(s) = stderr.as_mut() {
                let _ = s.take(MAX_MLX_STDERR_BYTES).read_to_end(&mut bytes).await;
            }
            let status = child.wait().await?;
            Ok::<_, std::io::Error>((status, bytes))
        };
        match tokio::time::timeout(timeout, work).await {
            Ok(res) => {
                let (status, bytes) = res.map_err(|e| format!("io {}: {e}", program.display()))?;
                Ok(MlxRunOut {
                    success: status.success(),
                    code: status.code(),
                    stderr_tail: String::from_utf8_lossy(&bytes).trim().to_string(),
                })
            }
            Err(_) => {
                let _ = child.start_kill();
                let _ = tokio::time::timeout(Duration::from_secs(3), child.wait()).await;
                Err(format!(
                    "command timed out after {}s: {}",
                    timeout.as_secs(),
                    program.display()
                ))
            }
        }
    }
}

/// Grouped MLX install/probe dependencies (`real()` in production, hermetic fakes in tests).
#[derive(Clone)]
pub struct MlxInstallDeps {
    pub probe: Arc<dyn MlxRuntimeProbe>,
    pub runner: Arc<dyn MlxCommandRunner>,
}

impl MlxInstallDeps {
    pub fn real() -> Self {
        Self {
            probe: Arc::new(RealMlxProbe),
            runner: Arc::new(ProcessMlxRunner),
        }
    }
}

/// Lists pyenv version directory names that contain `bin/python3` (sorted descending).
pub async fn list_pyenv_version_names(home: Option<&Path>) -> Vec<String> {
    let Some(home) = home else {
        return Vec::new();
    };
    let base = home.join(".pyenv/versions");
    let Ok(mut rd) = tokio::fs::read_dir(&base).await else {
        return Vec::new();
    };
    let mut out = Vec::new();
    while let Ok(Some(entry)) = rd.next_entry().await {
        let p = entry.path().join("bin/python3");
        if p.is_file() {
            if let Some(name) = entry.file_name().to_str() {
                out.push(name.to_string());
            }
        }
    }
    sort_pyenv_versions_desc(&out)
}

#[cfg(test)]
#[path = "mlx_runtime_io_tests.rs"]
mod mlx_runtime_io_tests;
