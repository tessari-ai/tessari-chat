//! Isolated Python venv (`qwen4-fast-venv`) dependency setup for `qwen4_fast` serve.py.

use std::path::{Path, PathBuf};

use crate::engines::strata_engine::StrataInstallIo;

use super::{q4fast_venv_dir, venv_python_path};

/// Classic `tokenizers` (<1.0) API check matching `serve.py` (`token_to_id`, `encode`).
/// Import-only probes wrongly accept `tokenizers` 1.x whose Tokenizer lacks these methods.
pub const Q4FAST_VENV_PROBE_CODE: &str = "import jinja2; from tokenizers import Tokenizer; assert hasattr(Tokenizer, 'token_to_id') and hasattr(Tokenizer, 'encode'); print('ok')";

pub async fn ensure_q4fast_python_deps(
    engines_root: &Path,
    io: &dyn StrataInstallIo,
) -> Result<PathBuf, String> {
    ensure_q4fast_python_deps_for(engines_root, std::env::consts::OS, io).await
}

async fn ensure_q4fast_python_deps_for(
    engines_root: &Path,
    os: &str,
    io: &dyn StrataInstallIo,
) -> Result<PathBuf, String> {
    let venv_dir = q4fast_venv_dir(engines_root);
    let venv_py = venv_python_path(&venv_dir, os);
    let mut env = std::collections::BTreeMap::new();
    env.insert("PATH".to_string(), augmented_path_env());
    let probe_args = vec!["-c".to_string(), Q4FAST_VENV_PROBE_CODE.to_string()];
    if io
        .run_program(&venv_py, &probe_args, &env, 30)
        .await
        .map(|o| o.success)
        .unwrap_or(false)
    {
        return Ok(venv_py);
    }
    let home = std::env::var_os("HOME").map(PathBuf::from);
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Some(custom) = std::env::var_os("TESSARI_CHAT_PYTHON") {
        candidates.push(PathBuf::from(custom));
    }
    let mlx_py = super::super::mlx_runtime::managed_venv_python(engines_root);
    if mlx_py.is_file() {
        candidates.push(mlx_py);
    }
    candidates.extend(super::super::mlx_runtime::candidate_python_paths(
        home.as_deref(),
        std::env::var_os("PATH").as_deref(),
        &[],
    ));
    let mut last_err = String::from("no candidate Python interpreter accepted");
    for cand in candidates {
        let venv_args = vec![
            "-m".to_string(),
            "venv".to_string(),
            venv_dir.to_string_lossy().into_owned(),
        ];
        let made = io.run_program(&cand, &venv_args, &env, 180).await?;
        if !made.success {
            last_err = made.stderr_tail;
            continue;
        }
        let pip_args = vec![
            "-m".to_string(),
            "pip".to_string(),
            "install".to_string(),
            "--disable-pip-version-check".to_string(),
            "--prefer-binary".to_string(),
            "tokenizers<1.0".to_string(),
            "jinja2".to_string(),
        ];
        let pip = io.run_program(&venv_py, &pip_args, &env, 300).await?;
        if !pip.success {
            last_err = pip.stderr_tail;
            continue;
        }
        let after = io.run_program(&venv_py, &probe_args, &env, 30).await;
        if after.map(|o| o.success).unwrap_or(false) {
            return Ok(venv_py);
        }
        last_err = "pip finished but tokenizers/jinja2 API probe still failed".to_string();
    }
    Err(format!(
        "failed to install qwen4_fast Python deps (tokenizers<1.0, jinja2): {last_err}"
    ))
}

fn augmented_path_env() -> String {
    let mut parts: Vec<String> = Vec::new();
    if let Some(home) = std::env::var_os("HOME") {
        let h = PathBuf::from(home);
        for sub in [".local/bin", ".cargo/bin", ".pyenv/shims"] {
            parts.push(h.join(sub).to_string_lossy().into_owned());
        }
    }
    parts.push("/opt/homebrew/bin".to_string());
    parts.push("/usr/local/bin".to_string());
    if let Some(cur) = std::env::var_os("PATH") {
        parts.extend(std::env::split_paths(&cur).map(|p| p.to_string_lossy().into_owned()));
    }
    parts.join(if cfg!(windows) { ";" } else { ":" })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engines::install_test_io::FakeInstallIo;

    #[test]
    fn test_venv_probe_checks_token_to_id_and_encode_not_just_import() {
        assert!(
            Q4FAST_VENV_PROBE_CODE.contains("token_to_id"),
            "probe checks token_to_id: {Q4FAST_VENV_PROBE_CODE}"
        );
        assert!(
            Q4FAST_VENV_PROBE_CODE.contains("encode"),
            "probe checks encode: {Q4FAST_VENV_PROBE_CODE}"
        );
    }

    #[tokio::test]
    async fn test_venv_pip_pins_tokenizers_below_1_and_prefer_binary_and_verifies_after_pip() {
        let dir = std::env::temp_dir().join(format!("q4f-venv-pin-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let io = FakeInstallIo::new();
        let res = ensure_q4fast_python_deps(&dir, &io).await;
        assert!(res.is_ok(), "healthy post-pip env returns Ok: {res:?}");
        let calls = io.recorded_calls();
        let pip_call = calls
            .iter()
            .find(|c| c.contains(" pip install"))
            .expect("pip install recorded");
        assert!(
            pip_call.contains("tokenizers<1.0"),
            "pip pins tokenizers<1.0: {pip_call}"
        );
        assert!(
            pip_call.contains("--prefer-binary"),
            "pip uses --prefer-binary: {pip_call}"
        );

        let mut bad_io = FakeInstallIo::new();
        bad_io.probe_after_pip_ok = Some(false);
        let bad = ensure_q4fast_python_deps(&dir, &bad_io).await;
        assert!(
            bad.is_err(),
            "post-pip probe failure must fail setup instead of returning broken venv"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
