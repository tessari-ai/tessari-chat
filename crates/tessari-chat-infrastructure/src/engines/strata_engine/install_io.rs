//! IO seams and real reqwest/tokio process adapter for managed Strata install.

use std::collections::BTreeMap;
use std::path::Path;
use std::time::Duration;

use async_trait::async_trait;

const STDERR_CAP: usize = 8192;

/// Bounded result of an external helper command (`tar` or `strata update --check`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StrataCmdOut {
    pub success: bool,
    pub stderr_tail: String,
}

/// IO seams for download and subprocess execution (mocked offline in unit tests).
#[async_trait]
pub trait StrataInstallIo: Send + Sync {
    async fn fetch_to_file(
        &self,
        url: &str,
        dest: &Path,
        max_bytes: u64,
        timeout_secs: u64,
    ) -> Result<(), String>;

    async fn run_program(
        &self,
        program: &Path,
        args: &[String],
        extra_env: &BTreeMap<String, String>,
        timeout_secs: u64,
    ) -> Result<StrataCmdOut, String>;
}

/// Real reqwest + tokio process adapter (runs inside caller's tokio runtime / store bridge).
pub struct RealStrataInstallIo;

#[async_trait]
impl StrataInstallIo for RealStrataInstallIo {
    async fn fetch_to_file(
        &self,
        url: &str,
        dest: &Path,
        max_bytes: u64,
        timeout_secs: u64,
    ) -> Result<(), String> {
        let work = async {
            let client = reqwest::Client::builder()
                .connect_timeout(Duration::from_secs(15))
                .build()
                .map_err(|e| format!("http client init: {e}"))?;
            let resp = client
                .get(url)
                .header(reqwest::header::USER_AGENT, "tessari-chat-engine-install")
                .send()
                .await
                .map_err(|e| format!("download {url}: {e}"))?;
            if !resp.status().is_success() {
                return Err(format!("download {url}: HTTP {}", resp.status()));
            }
            let bytes = resp
                .bytes()
                .await
                .map_err(|e| format!("read response body: {e}"))?;
            if u64::try_from(bytes.len()).unwrap_or(u64::MAX) > max_bytes {
                return Err(format!(
                    "download {url} exceeded size cap {max_bytes} bytes"
                ));
            }
            tokio::fs::write(dest, &bytes)
                .await
                .map_err(|e| format!("write {}: {e}", dest.display()))
        };
        tokio::time::timeout(Duration::from_secs(timeout_secs), work)
            .await
            .map_err(|_| format!("download timed out after {timeout_secs}s: {url}"))?
    }

    async fn run_program(
        &self,
        program: &Path,
        args: &[String],
        extra_env: &BTreeMap<String, String>,
        timeout_secs: u64,
    ) -> Result<StrataCmdOut, String> {
        let mut env = crate::mcp::stdio::safe_base_env();
        for (k, v) in extra_env {
            env.insert(k.clone(), v.clone());
        }
        let mut cmd = tokio::process::Command::new(program);
        cmd.args(args)
            .env_clear()
            .envs(&env)
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .kill_on_drop(true);
        #[cfg(unix)]
        {
            cmd.process_group(0);
        }
        match tokio::time::timeout(Duration::from_secs(timeout_secs), cmd.output()).await {
            Ok(Ok(out)) => {
                let text = String::from_utf8_lossy(&out.stderr);
                let chars: Vec<char> = text.chars().collect();
                let start_idx = chars.len().saturating_sub(STDERR_CAP);
                let tail: String = chars[start_idx..].iter().collect();
                Ok(StrataCmdOut {
                    success: out.status.success(),
                    stderr_tail: tail,
                })
            }
            Ok(Err(e)) => Err(format!("failed to start {}: {e}", program.display())),
            Err(_) => Err(format!(
                "timed out after {timeout_secs}s running {}",
                program.display()
            )),
        }
    }
}
