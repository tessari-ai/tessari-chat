//! Hermetic offline tests for store MLX runtime resolution, install and Engines status merge.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use tessari_chat_infrastructure::engines::mlx_runtime::managed_venv_python;
use tessari_chat_infrastructure::engines::mlx_runtime_io::{
    MlxCommandRunner, MlxRunOut, MlxRuntimeProbe,
};
use tessari_chat_infrastructure::engines::{MlxInstallDeps, PythonProbe};
use tessari_chat_storage::engines::EngineKind;

use crate::hook_test_support::{build_store, open_storage, RecordingEngine, TempDir};
use crate::StorageStore;

struct FakeWorld {
    home: PathBuf,
    base_python: PathBuf,
    pyenv_python: Option<PathBuf>,
    pyenv_mlx_ver: Option<String>,
    pip_installed: AtomicBool,
    runner_calls: AtomicUsize,
    pip_failure_stderr: Option<String>,
    venv_dir: PathBuf,
}

struct FakeProbe {
    world: Arc<FakeWorld>,
}

#[async_trait]
impl MlxRuntimeProbe for FakeProbe {
    async fn probe(&self, python: &Path) -> Option<PythonProbe> {
        tokio::time::sleep(Duration::from_millis(1)).await;
        if python != Path::new("/usr/bin/python3") && !python.is_file() {
            return None;
        }
        if python == Path::new("/usr/bin/python3") {
            return Some(probe(3, 9, None, true));
        }
        if python == self.world.base_python {
            return Some(probe(3, 13, None, true));
        }
        if let Some(py) = &self.world.pyenv_python {
            if python == py {
                return Some(probe(3, 11, self.world.pyenv_mlx_ver.as_deref(), true));
            }
        }
        if python.starts_with(&self.world.venv_dir) {
            let ver = if self.world.pip_installed.load(Ordering::Relaxed) {
                Some("0.32.2")
            } else {
                None
            };
            return Some(probe(3, 13, ver, true));
        }
        None
    }
}

struct FakeRunner {
    world: Arc<FakeWorld>,
}

#[async_trait]
impl MlxCommandRunner for FakeRunner {
    async fn run(
        &self,
        _program: &Path,
        args: &[String],
        _timeout: Duration,
    ) -> Result<MlxRunOut, String> {
        tokio::time::sleep(Duration::from_millis(1)).await;
        self.world.runner_calls.fetch_add(1, Ordering::Relaxed);
        if args.iter().any(|a| a == "venv") {
            let py = self.world.venv_dir.join("bin/python3");
            if let Some(parent) = py.parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            let _ = std::fs::write(&py, b"#!/bin/sh\n");
            return Ok(ok_run());
        }
        if args.iter().any(|a| a == "pip") {
            if let Some(err_text) = &self.world.pip_failure_stderr {
                return Ok(MlxRunOut {
                    success: false,
                    code: Some(1),
                    stderr_tail: err_text.clone(),
                });
            }
            self.world.pip_installed.store(true, Ordering::Relaxed);
            return Ok(ok_run());
        }
        Ok(ok_run())
    }
}

fn ok_run() -> MlxRunOut {
    MlxRunOut {
        success: true,
        code: Some(0),
        stderr_tail: String::new(),
    }
}

fn world_for(dir: &TempDir) -> Arc<FakeWorld> {
    let home = dir.0.join("test-home");
    let base_py = home.join(".pyenv/versions/3.12.8/bin/python3");
    std::fs::create_dir_all(base_py.parent().unwrap_or(&home)).expect("mkdir base py");
    std::fs::write(&base_py, b"#!/bin/sh\n").expect("write fake base python");
    Arc::new(FakeWorld {
        home,
        base_python: base_py,
        pyenv_python: None,
        pyenv_mlx_ver: None,
        pip_installed: AtomicBool::new(false),
        runner_calls: AtomicUsize::new(0),
        pip_failure_stderr: None,
        venv_dir: dir.0.join("engines/mlx-venv"),
    })
}

fn deps_for(world: &Arc<FakeWorld>) -> MlxInstallDeps {
    MlxInstallDeps {
        probe: Arc::new(FakeProbe {
            world: world.clone(),
        }),
        runner: Arc::new(FakeRunner {
            world: world.clone(),
        }),
    }
}

fn probe(major: u32, minor: u32, mlx: Option<&str>, venv_ok: bool) -> PythonProbe {
    PythonProbe {
        major,
        minor,
        mlx_version: mlx.map(str::to_string),
        venv_ok,
    }
}

async fn make_store(base: &Path) -> (StorageStore, tessari_chat_storage::Storage) {
    let storage = open_storage(&base.join("db")).await;
    let engine = RecordingEngine::new(Vec::new());
    let store = build_store(base, &storage, engine);
    (store, storage)
}

#[test]
fn test_resolve_mlx_skips_system_python39_and_picks_pyenv_mlx() {
    assert!(tokio::runtime::Handle::try_current().is_err());
    let dir = TempDir::new("mlx-resolve-hermetic");
    let mut w = world_for(&dir);
    let home = w.home.clone();
    let pyenv_bin = home.join(".pyenv/versions/3.11.4/bin/python3");
    std::fs::create_dir_all(pyenv_bin.parent().unwrap_or(&home)).expect("mkdir pyenv");
    std::fs::write(&pyenv_bin, b"#!/bin/sh\n").expect("write pyenv file");
    Arc::get_mut(&mut w).expect("unique").pyenv_python = Some(pyenv_bin.clone());
    Arc::get_mut(&mut w).expect("unique").pyenv_mlx_ver = Some("0.32.2".to_string());

    let got = crate::runtime::tokio_runtime().block_on(
        tessari_chat_infrastructure::engines::resolve_mlx_runtime_with(
            &dir.0.join("engines"),
            Some(&home),
            Some(std::ffi::OsStr::new("/usr/bin:/bin")),
            None,
            &FakeProbe { world: w },
        ),
    );
    let info = got.expect("must find pyenv 3.11 runtime with mlx_lm");
    assert_eq!(info.python, pyenv_bin);
    assert_eq!(info.version, "0.32.2");
}

#[test]
fn test_install_mlx_creates_managed_venv_and_records_python_path_off_runtime() {
    assert!(tokio::runtime::Handle::try_current().is_err());
    let dir = TempDir::new("mlx-store-install");
    let (store, storage) = crate::runtime::tokio_runtime().block_on(make_store(&dir.0));
    let world = world_for(&dir);
    let home = world.home.clone();
    let res = futures::executor::block_on(
        store.install_mlx_with_mlx_deps_for_home(deps_for(&world), Some(home)),
    );
    let rows = res.expect("managed venv install must succeed with fake seams");
    let expected_py = managed_venv_python(&dir.0.join("engines"));
    let item = rows
        .iter()
        .find(|r| r.id == "mlx")
        .expect("returned registry contains mlx row");
    assert_eq!(item.install_path, expected_py.to_string_lossy());
    assert!(item.version.contains("0.32.2"));

    let rec = crate::runtime::tokio_runtime()
        .block_on(storage.engines().get("mlx"))
        .expect("db get ok")
        .expect("db mlx row written");
    assert!(
        !rec.install_path.is_empty(),
        "DB install_path must be non-empty python path"
    );
    assert_eq!(rec.install_path, expected_py.to_string_lossy());
    drop(store);
    drop(storage);
}

#[test]
fn test_install_mlx_failure_surfaces_real_pip_stderr_tail() {
    let dir = TempDir::new("mlx-store-pip-fail");
    let (store, storage) = crate::runtime::tokio_runtime().block_on(make_store(&dir.0));
    let mut w = world_for(&dir);
    Arc::get_mut(&mut w).expect("unique").pip_failure_stderr =
        Some("ERROR: Package mlx-lm wheel build failed: clang missing".to_string());
    let home = w.home.clone();
    let err = futures::executor::block_on(
        store.install_mlx_with_mlx_deps_for_home(deps_for(&w), Some(home)),
    )
    .expect_err("failing pip must return Err");
    assert!(
        err.contains("wheel build failed: clang missing"),
        "error string must surface actual pip stderr tail, got: {err}"
    );
    drop(store);
    drop(storage);
}

#[test]
fn test_load_engines_shows_detected_existing_runtime_over_empty_db_row_off_runtime() {
    assert!(tokio::runtime::Handle::try_current().is_err());
    let dir = TempDir::new("mlx-store-status");
    let (store, storage) = crate::runtime::tokio_runtime().block_on(make_store(&dir.0));
    crate::runtime::tokio_runtime()
        .block_on(storage.engines().register(
            "mlx".to_string(),
            EngineKind::Language,
            "stale".to_string(),
            String::new(),
            "old pip".to_string(),
        ))
        .expect("seed stale mlx row");

    let mut w = world_for(&dir);
    let home = w.home.clone();
    let real_py = home.join(".pyenv/versions/3.11.4/bin/python3");
    std::fs::create_dir_all(real_py.parent().unwrap_or(&home)).expect("mkdir pyenv");
    std::fs::write(&real_py, b"#!/bin/sh\n").expect("write pyenv");
    Arc::get_mut(&mut w).expect("unique").pyenv_python = Some(real_py.clone());
    Arc::get_mut(&mut w).expect("unique").pyenv_mlx_ver = Some("0.32.2".to_string());

    let rows = futures::executor::block_on(
        store.load_engines_with_mlx_deps_for_home(deps_for(&w), Some(home)),
    )
    .expect("load_engines succeeds off runtime");
    let mlx_rows: Vec<_> = rows.iter().filter(|r| r.id == "mlx").collect();
    assert_eq!(mlx_rows.len(), 1, "exactly one mlx row after merge");
    assert_eq!(mlx_rows[0].install_path, real_py.to_string_lossy());
    assert_eq!(mlx_rows[0].version, "mlx-lm 0.32.2");
    drop(store);
    drop(storage);
}

#[test]
fn test_install_mlx_adopts_existing_working_runtime_without_pip() {
    let dir = TempDir::new("mlx-store-adopt");
    let (store, storage) = crate::runtime::tokio_runtime().block_on(make_store(&dir.0));
    let mut w = world_for(&dir);
    let home = w.home.clone();
    let real_py = home.join(".pyenv/versions/3.11.4/bin/python3");
    std::fs::create_dir_all(real_py.parent().unwrap_or(&home)).expect("mkdir pyenv");
    std::fs::write(&real_py, b"#!/bin/sh\n").expect("write pyenv");
    Arc::get_mut(&mut w).expect("unique").pyenv_python = Some(real_py.clone());
    Arc::get_mut(&mut w).expect("unique").pyenv_mlx_ver = Some("0.32.2".to_string());

    let rows = futures::executor::block_on(
        store.install_mlx_with_mlx_deps_for_home(deps_for(&w), Some(home)),
    )
    .expect("adopt existing runtime succeeds");
    let item = rows
        .iter()
        .find(|r| r.id == "mlx")
        .expect("mlx row present");
    assert_eq!(item.install_path, real_py.to_string_lossy());
    assert_eq!(
        w.runner_calls.load(Ordering::Relaxed),
        0,
        "adopting already-working runtime must not run pip download"
    );
    drop(store);
    drop(storage);
}
