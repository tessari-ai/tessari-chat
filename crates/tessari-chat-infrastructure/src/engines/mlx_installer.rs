//! MLX Python runtime resolution and install orchestration over injected probe/runner seams.

use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::time::Duration;

use super::mlx_runtime::{
    candidate_python_paths, managed_mlx_venv_dir, managed_venv_python, plan_mlx_install,
    MlxInstallPlan, MlxPythonInfo,
};
use super::mlx_runtime_io::{
    list_pyenv_version_names, MlxCommandRunner, MlxInstallDeps, MlxRuntimeProbe, RealMlxProbe,
    PIP_MLX_TIMEOUT_SECS, VENV_CREATE_TIMEOUT_SECS,
};

/// Resolves a Python interpreter that already has `mlx_lm` (env override -> managed venv -> candidates).
pub async fn resolve_mlx_runtime_with(
    engines_root: &Path,
    home: Option<&Path>,
    path_env: Option<&OsStr>,
    env_override: Option<PathBuf>,
    probe: &dyn MlxRuntimeProbe,
) -> Option<MlxPythonInfo> {
    let pyenv_names = list_pyenv_version_names(home).await;
    let mut ordered: Vec<PathBuf> = Vec::new();
    let mut push = |p: PathBuf| {
        if !ordered.contains(&p) {
            ordered.push(p);
        }
    };
    if let Some(e) = env_override {
        push(e);
    }
    push(managed_venv_python(engines_root));
    for p in candidate_python_paths(home, path_env, &pyenv_names) {
        push(p);
    }
    for candidate in ordered {
        if let Some(pr) = probe.probe(&candidate).await {
            if pr.has_mlx() {
                if let Some(version) = pr.mlx_version {
                    return Some(MlxPythonInfo {
                        python: candidate,
                        version,
                    });
                }
            }
        }
    }
    None
}

async fn find_existing_external_mlx(
    home: Option<&Path>,
    path_env: Option<&OsStr>,
    probe: &dyn MlxRuntimeProbe,
    exclude: &Path,
) -> Option<MlxPythonInfo> {
    let pyenv_names = list_pyenv_version_names(home).await;
    for p in candidate_python_paths(home, path_env, &pyenv_names) {
        if p == exclude {
            continue;
        }
        if let Some(pr) = probe.probe(&p).await {
            if pr.has_mlx() {
                if let Some(version) = pr.mlx_version {
                    return Some(MlxPythonInfo {
                        python: p.clone(),
                        version,
                    });
                }
            }
        }
    }
    None
}

async fn find_base_python_for_venv(
    home: Option<&Path>,
    path_env: Option<&OsStr>,
    probe: &dyn MlxRuntimeProbe,
) -> Option<PathBuf> {
    let pyenv_names = list_pyenv_version_names(home).await;
    for p in candidate_python_paths(home, path_env, &pyenv_names) {
        if let Some(pr) = probe.probe(&p).await {
            if pr.supports_base_venv() {
                return Some(p);
            }
        }
    }
    None
}

async fn run_pip_install_mlx(runner: &dyn MlxCommandRunner, py: &Path) -> Result<(), String> {
    let args: Vec<String> = [
        "-m",
        "pip",
        "install",
        "--upgrade",
        "--disable-pip-version-check",
        "mlx-lm",
    ]
    .iter()
    .map(|s| (*s).to_string())
    .collect();
    let out = runner
        .run(py, &args, Duration::from_secs(PIP_MLX_TIMEOUT_SECS))
        .await?;
    if !out.success {
        let code_str = out
            .code
            .map_or_else(|| "signal".to_string(), |c| c.to_string());
        return Err(format!(
            "pip install mlx-lm failed (exit {code_str}): {}",
            out.stderr_tail
        ));
    }
    Ok(())
}

async fn pip_install_and_probe(
    deps: &MlxInstallDeps,
    py: &Path,
    source_label: String,
) -> Result<MlxInstallOutcome, String> {
    run_pip_install_mlx(&*deps.runner, py).await?;
    let pr = deps
        .probe
        .probe(py)
        .await
        .filter(|p| p.has_mlx())
        .ok_or_else(|| {
            "pip reported success but mlx-lm is not importable in managed venv".to_string()
        })?;
    let Some(version) = pr.mlx_version else {
        return Err("mlx-lm version missing after install".to_string());
    };
    Ok(MlxInstallOutcome {
        info: MlxPythonInfo {
            python: py.to_path_buf(),
            version,
        },
        source_label,
    })
}

/// Production wrapper for `resolve_mlx_runtime_with` reading process env.
pub async fn resolve_mlx_runtime(engines_root: &Path) -> Option<MlxPythonInfo> {
    let deps = RealMlxProbe;
    resolve_mlx_runtime_with(
        engines_root,
        std::env::var_os("HOME").map(PathBuf::from).as_deref(),
        std::env::var_os("PATH").as_deref(),
        std::env::var_os("TESSARI_CHAT_PYTHON").map(PathBuf::from),
        &deps,
    )
    .await
}

/// Outcome of a successful MLX install step (resolved runtime + registration source label).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MlxInstallOutcome {
    pub info: MlxPythonInfo,
    pub source_label: String,
}

/// Hermetic install implementation seam (`deps` provide probe + runner).
pub async fn install_mlx_runtime_with(
    engines_root: &Path,
    home: Option<&Path>,
    path_env: Option<&OsStr>,
    deps: &MlxInstallDeps,
) -> Result<MlxInstallOutcome, String> {
    let managed_py = managed_venv_python(engines_root);
    let managed_present = deps.probe.probe(&managed_py).await.is_some();
    let existing = find_existing_external_mlx(home, path_env, &*deps.probe, &managed_py).await;
    match plan_mlx_install(
        managed_present,
        existing.as_ref().map(|i| i.python.as_path()),
    ) {
        MlxInstallPlan::UseExisting(_) => {
            let Some(info) = existing else {
                return Err(
                    "selected existing MLX runtime disappeared before registration".to_string(),
                );
            };
            Ok(MlxInstallOutcome {
                info,
                source_label: "existing python with mlx-lm (already installed)".to_string(),
            })
        }
        MlxInstallPlan::UpdateManagedVenv => {
            pip_install_and_probe(
                deps,
                &managed_py,
                "managed venv (pip mlx-lm update)".to_string(),
            )
            .await
        }
        MlxInstallPlan::CreateManagedVenv => {
            let base = find_base_python_for_venv(home, path_env, &*deps.probe)
                .await
                .ok_or_else(|| {
                    "no Python >=3.11 with venv module found on this Mac (system /usr/bin/python3 is too old for mlx-lm >=3.11)".to_string()
                })?;
            let venv_dir = managed_mlx_venv_dir(engines_root);
            let venv_args: Vec<String> = vec![
                "-m".to_string(),
                "venv".to_string(),
                venv_dir.to_string_lossy().into_owned(),
            ];
            let out = deps
                .runner
                .run(
                    &base,
                    &venv_args,
                    Duration::from_secs(VENV_CREATE_TIMEOUT_SECS),
                )
                .await
                .map_err(|e| format!("python -m venv error: {e}"))?;
            if !out.success {
                let code_str = out
                    .code
                    .map_or_else(|| "signal".to_string(), |c| c.to_string());
                return Err(format!(
                    "python -m venv failed (exit {code_str}): {}",
                    out.stderr_tail
                ));
            }
            pip_install_and_probe(
                deps,
                &managed_py,
                format!("managed venv pip: {}", venv_dir.display()),
            )
            .await
        }
    }
}
