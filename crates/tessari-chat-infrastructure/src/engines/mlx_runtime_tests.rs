//! Pure unit tests for MLX Python probe parsing, candidate order and install planning.

use super::*;
use std::ffi::OsStr;
use std::path::{Path, PathBuf};

#[test]
fn test_parse_python_probe_valid_missing_and_malformed_rows() {
    let p = parse_python_probe("3.11|0.32.2|1\n").expect("valid probe line");
    assert_eq!(p.major, 11 - 8);
    assert_eq!(p.minor, 11);
    assert_eq!(p.mlx_version.as_deref(), Some("0.32.2"));
    assert!(p.venv_ok && p.has_mlx() && p.supports_base_venv());

    let no_mlx = parse_python_probe("3.12||1").expect("no mlx variant");
    assert_eq!(no_mlx.mlx_version, None);
    assert!(!no_mlx.has_mlx());
    assert!(no_mlx.supports_base_venv());

    let py39 = parse_python_probe("3.9||1").expect("py3.9 probe");
    assert!(!supports_mlx_python(py39.major, py39.minor));
    assert!(!py39.supports_base_venv());

    assert_eq!(parse_python_probe(""), None);
    assert_eq!(parse_python_probe("garbage"), None);
    assert_eq!(parse_python_probe("3.x|0.1|1"), None);
}

#[test]
fn test_candidate_python_paths_put_versioned_runtimes_before_usr_bin_deduped() {
    let home = Path::new("/tmp/fake-home");
    let pyenvs = vec![
        "3.9.16".to_string(),
        "3.11.4".to_string(),
        "3.10.11".to_string(),
    ];
    let paths = candidate_python_paths(
        Some(home),
        Some(OsStr::new("/usr/bin:/opt/homebrew/bin")),
        &pyenvs,
    );
    assert!(!paths.is_empty(), "candidate list must not be empty");
    let pos = |needle: &Path| paths.iter().position(|p| p == needle).unwrap_or(usize::MAX);
    let hb313 = pos(&PathBuf::from("/opt/homebrew/bin/python3.13"));
    let pyenv311 = pos(&home.join(".pyenv/versions/3.11.4/bin/python3"));
    let pyenv39 = pos(&home.join(".pyenv/versions/3.9.16/bin/python3"));
    let usr_bin = pos(&PathBuf::from("/usr/bin/python3"));
    assert!(hb313 < pyenv311, "homebrew 3.13 before pyenv 3.11");
    assert!(
        pyenv311 < pyenv39,
        "pyenv versions sorted descending (3.11 before 3.9)"
    );
    assert!(
        pyenv39 < usr_bin && hb313 < usr_bin,
        "all versioned/homebrew candidates come before /usr/bin/python3: {paths:?}"
    );

    let mut uniq = paths.clone();
    uniq.sort();
    uniq.dedup();
    assert_eq!(
        uniq.len(),
        paths.len(),
        "candidate list has no duplicate paths"
    );
}

#[test]
fn test_plan_mlx_install_branches_venv_existing_new() {
    let venv = Path::new("/tmp/data/engines/mlx-venv");
    assert_eq!(
        plan_mlx_install(true, None),
        MlxInstallPlan::UpdateManagedVenv
    );
    let existing = Path::new("/home/u/.pyenv/versions/3.11.4/bin/python3");
    assert_eq!(
        plan_mlx_install(false, Some(existing)),
        MlxInstallPlan::UseExisting(existing.to_path_buf())
    );
    assert_eq!(
        plan_mlx_install(false, None),
        MlxInstallPlan::CreateManagedVenv
    );
    assert_eq!(
        managed_venv_python(Path::new("/tmp/data/engines")),
        venv.join("bin/python3")
    );
}
