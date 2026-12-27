//! User-initiated LSP server installer (runs only on explicit `Install` click, never on edit).

use std::ffi::OsString;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use tokio::io::AsyncReadExt;

use crate::lsp::error::{LspError, LspResult};
use crate::lsp::servers::is_executable_file;
use crate::lsp::session_util::kill_process_group;

use crate::mcp::stdio::safe_base_env;

pub use crate::lsp::install_recipe::{
    find_program_on_path, managed_binary_path, npm_install_args, probe_server_binary,
    rust_analyzer_asset_name, rust_analyzer_download_url, LspServerKind,
};

/// Maximum compressed `rust-analyzer` archive download size (64 MiB).
pub const MAX_RA_ARCHIVE_BYTES: usize = 64 * 1024 * 1024;
/// Maximum decompressed `rust-analyzer` binary size (256 MiB).
pub const MAX_RA_BINARY_BYTES: usize = 256 * 1024 * 1024;
/// Maximum npm stderr tail retained for error reporting (8 KiB).
pub const MAX_STDERR_BYTES: u64 = 8_192;
/// Bounded timeout for an explicit npm install invoked by user click (240 s).
pub const NPM_INSTALL_TIMEOUT_SECS: u64 = 240;

/// Decompresses gzip bytes bounded by `max_bytes` (refuses payload exceeding cap).
pub fn gunzip_bounded(bytes: &[u8], max_bytes: usize) -> LspResult<Vec<u8>> {
    let limit = u64::try_from(max_bytes.saturating_add(1)).unwrap_or(u64::MAX);
    let mut dec = flate2::read::GzDecoder::new(bytes).take(limit);
    let mut out = Vec::new();
    dec.read_to_end(&mut out).map_err(LspError::Io)?;
    if out.len() > max_bytes {
        return Err(LspError::Protocol(
            "decompressed binary exceeds installer size cap".to_string(),
        ));
    }
    Ok(out)
}

/// Bounded archive download seam (real HTTP for production, local fixture in tests).
#[async_trait]
pub trait LspArchiveFetcher: Send + Sync {
    /// Downloads `url` and refuses bodies above `max_bytes`.
    async fn fetch(&self, url: &str, max_bytes: usize) -> LspResult<Vec<u8>>;
}

/// Real HTTPS downloader with connect/total timeouts and bounded redirect count.
#[derive(Debug, Default)]
pub struct RealArchiveFetcher;

#[async_trait]
impl LspArchiveFetcher for RealArchiveFetcher {
    async fn fetch(&self, url: &str, max_bytes: usize) -> LspResult<Vec<u8>> {
        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(20))
            .timeout(Duration::from_secs(180))
            .redirect(reqwest::redirect::Policy::limited(5))
            .build()
            .map_err(|e| LspError::Protocol(format!("http client build failed: {e}")))?;
        let resp = client
            .get(url)
            .send()
            .await
            .map_err(|e| LspError::Protocol(format!("download request failed: {e}")))?;
        let status = resp.status();
        if !status.is_success() {
            return Err(LspError::Protocol(format!(
                "download failed with HTTP status {status}"
            )));
        }
        if let Some(len) = resp.content_length() {
            if usize::try_from(len).map_or(true, |n| n > max_bytes) {
                return Err(LspError::Protocol(
                    "download size exceeds installer archive cap".to_string(),
                ));
            }
        }
        let bytes = resp
            .bytes()
            .await
            .map_err(|e| LspError::Protocol(format!("download body failed: {e}")))?;
        if bytes.len() > max_bytes {
            return Err(LspError::Protocol(
                "downloaded archive exceeds installer cap".to_string(),
            ));
        }
        Ok(bytes.to_vec())
    }
}

/// Captured outcome of one bounded subprocess run.
#[derive(Debug, Clone)]
pub struct LspCommandOutput {
    /// Whether process exited with success code 0.
    pub success: bool,
    /// Exit code when known.
    pub code: Option<i32>,
    /// Tail of stderr (bounded to `MAX_STDERR_BYTES`) for diagnostics.
    pub stderr_tail: String,
}

/// Bounded command runner seam (real subprocess in prod/tests, injectable fake if needed).
#[async_trait]
pub trait LspCommandRunner: Send + Sync {
    /// Runs `program` with argv `args` (never a shell), bounded by `timeout`.
    async fn run(
        &self,
        program: &Path,
        args: &[String],
        cwd: &Path,
        timeout: Duration,
        path_env: Option<&OsString>,
    ) -> LspResult<LspCommandOutput>;
}

/// Real tokio subprocess runner: argv-only, scrubbed env, process-group kill on timeout.
#[derive(Debug, Default)]
pub struct ProcessCommandRunner;

#[async_trait]
impl LspCommandRunner for ProcessCommandRunner {
    async fn run(
        &self,
        program: &Path,
        args: &[String],
        cwd: &Path,
        timeout: Duration,
        path_env: Option<&OsString>,
    ) -> LspResult<LspCommandOutput> {
        let mut env = safe_base_env();
        let aug_path = tessari_chat_constants::lsp_dir::lsp_augmented_path(path_env.cloned());
        env.insert("PATH".to_string(), aug_path.to_string_lossy().into_owned());
        let mut cmd = tokio::process::Command::new(program);
        cmd.args(args)
            .current_dir(cwd)
            .env_clear()
            .envs(env)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        #[cfg(unix)]
        cmd.process_group(0);
        let mut child = cmd.spawn().map_err(LspError::Io)?;
        let pgid = child.id().and_then(|id| i32::try_from(id).ok());
        let mut stderr = child.stderr.take();
        let run_body = async {
            let mut err_bytes = Vec::new();
            if let Some(s) = stderr.as_mut() {
                let _ = s.take(MAX_STDERR_BYTES).read_to_end(&mut err_bytes).await;
            }
            let status = child.wait().await?;
            Ok::<_, std::io::Error>((status, err_bytes))
        };
        match tokio::time::timeout(timeout, run_body).await {
            Ok(res) => {
                let (status, err_bytes) = res.map_err(LspError::Io)?;
                Ok(LspCommandOutput {
                    success: status.success(),
                    code: status.code(),
                    stderr_tail: String::from_utf8_lossy(&err_bytes).trim().to_string(),
                })
            }
            Err(_) => {
                kill_process_group(pgid);
                let _ = child.start_kill();
                let _ = tokio::time::timeout(Duration::from_secs(3), child.wait()).await;
                Err(LspError::Timeout { op: "lsp-install" })
            }
        }
    }
}

/// Injectable seams for installer (production uses `real()`; tests inject local fixtures).
#[derive(Clone)]
pub struct LspInstallDeps {
    /// Explicit npm binary path (`None` = resolve on PATH/system npm locations).
    pub npm_program: Option<PathBuf>,
    /// Archive fetcher implementation.
    pub fetcher: Arc<dyn LspArchiveFetcher>,
    /// Command runner implementation.
    pub runner: Arc<dyn LspCommandRunner>,
    /// Override PATH env for npm probe (`None` = host PATH + system fallbacks).
    pub path_env: Option<OsString>,
}

impl LspInstallDeps {
    /// Production dependencies: real HTTPS fetcher, real subprocess runner, system npm.
    pub fn real() -> Self {
        Self {
            npm_program: None,
            fetcher: Arc::new(RealArchiveFetcher),
            runner: Arc::new(ProcessCommandRunner),
            path_env: None,
        }
    }
}

/// Installs `kind` into app-managed `managed_root` using real system/npm/network seams.
pub async fn install_lsp_server(kind: LspServerKind, managed_root: &Path) -> LspResult<PathBuf> {
    install_lsp_server_with(kind, managed_root, &LspInstallDeps::real()).await
}

/// Installs `kind` with injected seams. Only called on explicit user `Install` action.
pub async fn install_lsp_server_with(
    kind: LspServerKind,
    managed_root: &Path,
    deps: &LspInstallDeps,
) -> LspResult<PathBuf> {
    match kind {
        LspServerKind::RustAnalyzer => {
            let url = rust_analyzer_download_url(std::env::consts::ARCH)?;
            let archive = deps.fetcher.fetch(&url, MAX_RA_ARCHIVE_BYTES).await?;
            let raw =
                tokio::task::spawn_blocking(move || gunzip_bounded(&archive, MAX_RA_BINARY_BYTES))
                    .await
                    .map_err(|e| LspError::Protocol(format!("gunzip task join failed: {e}")))??;
            let target = managed_binary_path(managed_root, kind);
            write_executable_atomic(&target, &raw).await?;
            if !is_executable_file(&target) {
                return Err(LspError::Protocol(
                    "installed rust-analyzer file is not executable".to_string(),
                ));
            }
            Ok(target)
        }
        LspServerKind::TypeScript | LspServerKind::Pyright => {
            let npm = find_npm_for_install(deps).ok_or_else(|| {
                LspError::Spawn(
                    "npm not found on PATH (Node.js with npm is required to install this language server); install Node.js first"
                        .to_string(),
                )
            })?;
            tokio::fs::create_dir_all(managed_root)
                .await
                .map_err(LspError::Io)?;
            let prefix_dir = managed_root.join(kind.subdir());
            tokio::fs::create_dir_all(&prefix_dir)
                .await
                .map_err(LspError::Io)?;
            let args = npm_install_args(&prefix_dir, kind);
            let out = deps
                .runner
                .run(
                    &npm,
                    &args,
                    managed_root,
                    Duration::from_secs(NPM_INSTALL_TIMEOUT_SECS),
                    deps.path_env.as_ref(),
                )
                .await?;
            let binary = managed_binary_path(managed_root, kind);
            if !out.success {
                let _ = tokio::fs::remove_file(&binary).await;
                let code_str = out
                    .code
                    .map_or_else(|| "signal".to_string(), |c| c.to_string());
                return Err(LspError::Protocol(format!(
                    "npm install {} failed (exit {code_str}): {}",
                    kind.server_label(),
                    out.stderr_tail
                )));
            }
            if !is_executable_file(&binary) {
                return Err(LspError::Protocol(format!(
                    "npm reported success but binary is missing or not executable at {}",
                    binary.display()
                )));
            }
            Ok(binary)
        }
    }
}

fn find_npm_for_install(deps: &LspInstallDeps) -> Option<PathBuf> {
    if let Some(p) = &deps.npm_program {
        return if is_executable_file(p) {
            Some(p.clone())
        } else {
            None
        };
    }
    find_program_on_path("npm", deps.path_env.clone(), deps.path_env.is_none())
}

async fn write_executable_atomic(target: &Path, raw: &[u8]) -> LspResult<()> {
    let parent = target
        .parent()
        .ok_or_else(|| LspError::Protocol("install target has no parent directory".to_string()))?;
    tokio::fs::create_dir_all(parent)
        .await
        .map_err(LspError::Io)?;
    let tmp = parent.join(format!(".lsp-install-{}.tmp", std::process::id()));
    let result: LspResult<()> = async {
        tokio::fs::write(&tmp, raw).await.map_err(LspError::Io)?;
        set_executable_mode(&tmp)?;
        tokio::fs::rename(&tmp, target).await.map_err(LspError::Io)
    }
    .await;
    if result.is_err() {
        let _ = tokio::fs::remove_file(&tmp).await;
    }
    result
}

pub(crate) fn set_executable_mode(path: &Path) -> LspResult<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755))
            .map_err(LspError::Io)?;
    }
    Ok(())
}

#[cfg(test)]
#[path = "install_tests.rs"]
mod install_tests;
