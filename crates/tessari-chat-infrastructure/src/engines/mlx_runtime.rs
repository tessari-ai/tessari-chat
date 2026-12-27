//! Pure MLX Python probe parsing, candidate ordering and install-plan selection.

use std::ffi::OsStr;
use std::path::{Path, PathBuf};

/// Minimum Python required by current `mlx-lm` / `mlx` on PyPI (`>=3.11`).
pub const MIN_MLX_PYTHON_MAJOR: u32 = 3;
pub const MIN_MLX_PYTHON_MINOR: u32 = 11;

/// Python probe script printing `<maj>.<min>|<mlx_version_or_empty>|<venv_0_or_1>`.
pub const PROBE_PYTHON_CODE: &str = "import sys, importlib.util as u, importlib.metadata as m; ok = u.find_spec('mlx_lm') is not None; v = m.version('mlx-lm') if ok else ''; print(f'{sys.version_info[0]}.{sys.version_info[1]}|{v}|{1 if u.find_spec(\"venv\") is not None else 0}')";

/// Parsed result of one Python interpreter probe.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PythonProbe {
    pub major: u32,
    pub minor: u32,
    pub mlx_version: Option<String>,
    pub venv_ok: bool,
}

impl PythonProbe {
    /// True when this Python can import `mlx_lm` and meets the >=3.11 floor.
    pub fn has_mlx(&self) -> bool {
        self.mlx_version.is_some() && supports_mlx_python(self.major, self.minor)
    }

    /// True when this Python is suitable to create an isolated venv for `mlx-lm`.
    pub fn supports_base_venv(&self) -> bool {
        self.venv_ok && supports_mlx_python(self.major, self.minor)
    }
}

/// Resolved MLX-capable Python interpreter info.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MlxPythonInfo {
    pub python: PathBuf,
    pub version: String,
}

/// Pure version floor check for `mlx` (`>=3.11`).
pub fn supports_mlx_python(major: u32, minor: u32) -> bool {
    major > MIN_MLX_PYTHON_MAJOR || (major == MIN_MLX_PYTHON_MAJOR && minor >= MIN_MLX_PYTHON_MINOR)
}

/// Parses first non-empty line `<major.minor>|<mlx_version_or_empty>|<0|1>`; `None` on malformed input.
pub fn parse_python_probe(stdout: &str) -> Option<PythonProbe> {
    let line = stdout.trim().lines().next()?.trim();
    let mut parts = line.split('|');
    let ver = parts.next()?;
    let mlx = parts.next()?;
    let venv = parts.next()?;
    if parts.next().is_some() {
        return None;
    }
    let (maj_s, min_s) = ver.trim().split_once('.')?;
    let major = maj_s.parse::<u32>().ok()?;
    let minor = min_s.parse::<u32>().ok()?;
    let mlx_version = if mlx.trim().is_empty() {
        None
    } else {
        Some(mlx.trim().to_string())
    };
    let venv_ok = match venv.trim() {
        "1" => true,
        "0" => false,
        _ => return None,
    };
    Some(PythonProbe {
        major,
        minor,
        mlx_version,
        venv_ok,
    })
}

/// Managed venv directory under `<engines_root>/mlx-venv`.
pub fn managed_mlx_venv_dir(engines_root: &Path) -> PathBuf {
    engines_root.join("mlx-venv")
}

/// Managed venv Python interpreter path (`<engines_root>/mlx-venv/bin/python3`).
pub fn managed_venv_python(engines_root: &Path) -> PathBuf {
    managed_mlx_venv_dir(engines_root)
        .join("bin")
        .join("python3")
}

/// Sorts version directory names descending by numeric dot components (`3.11.4` > `3.9.16`).
pub fn sort_pyenv_versions_desc(versions: &[String]) -> Vec<String> {
    fn parts(v: &str) -> Vec<u64> {
        v.split('.').filter_map(|s| s.parse::<u64>().ok()).collect()
    }
    let mut out = versions.to_vec();
    out.sort_by(|a, b| parts(b).cmp(&parts(a)).then_with(|| b.cmp(a)));
    out
}

/// Ordered candidate Python interpreter paths (versioned homebrew/pyenv before PATH `/usr/bin`, deduped).
pub fn candidate_python_paths(
    home: Option<&Path>,
    path_env: Option<&OsStr>,
    pyenv_versions: &[String],
) -> Vec<PathBuf> {
    let mut out: Vec<PathBuf> = Vec::new();
    let mut push = |p: PathBuf| {
        if !out.contains(&p) {
            out.push(p);
        }
    };
    for prefix in ["/opt/homebrew/bin", "/usr/local/bin"] {
        for name in ["python3.13", "python3.12", "python3.11"] {
            push(Path::new(prefix).join(name));
        }
    }
    if let Some(h) = home {
        for v in sort_pyenv_versions_desc(pyenv_versions) {
            push(h.join(".pyenv/versions").join(v).join("bin/python3"));
        }
        push(h.join(".pyenv/shims/python3"));
        push(h.join(".local/bin/python3"));
    }
    push(PathBuf::from("/opt/homebrew/bin/python3"));
    push(PathBuf::from("/usr/local/bin/python3"));
    if let Some(pe) = path_env {
        for dir in std::env::split_paths(pe) {
            if !dir.as_os_str().is_empty() {
                push(dir.join("python3"));
            }
        }
    }
    push(PathBuf::from("/usr/bin/python3"));
    out
}

/// Explicit install decision from managed venv presence and an already-working external runtime.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MlxInstallPlan {
    UpdateManagedVenv,
    UseExisting(PathBuf),
    CreateManagedVenv,
}

/// Chooses install plan: update managed venv if present; else adopt working existing Python; else create venv.
pub fn plan_mlx_install(
    venv_probe_present: bool,
    existing_mlx_python: Option<&Path>,
) -> MlxInstallPlan {
    if venv_probe_present {
        MlxInstallPlan::UpdateManagedVenv
    } else if let Some(p) = existing_mlx_python {
        MlxInstallPlan::UseExisting(p.to_path_buf())
    } else {
        MlxInstallPlan::CreateManagedVenv
    }
}

#[cfg(test)]
#[path = "mlx_runtime_tests.rs"]
mod mlx_runtime_tests;
