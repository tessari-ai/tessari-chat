//! Pure LSP install recipes, binary locations and installed-binary probing.

use std::ffi::OsString;
use std::path::{Path, PathBuf};

use crate::lsp::error::{LspError, LspResult};
use crate::lsp::servers::{
    is_executable_file, resolve_server_binary_in, BinaryOverrides, LanguageFamily,
};

/// Installable language-server variants shown in Settings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LspServerKind {
    /// Rust `rust-analyzer` (standalone release binary).
    RustAnalyzer,
    /// TypeScript/JavaScript `typescript-language-server` (npm local prefix with `typescript`).
    TypeScript,
    /// Python `pyright` (npm local prefix providing `pyright-langserver`).
    Pyright,
}

impl LspServerKind {
    /// Ordered list rendered in the LSP settings card.
    pub const ALL: [Self; 3] = [Self::RustAnalyzer, Self::TypeScript, Self::Pyright];

    /// Stable string identifier used across UI/store boundary.
    pub fn id(self) -> &'static str {
        match self {
            Self::RustAnalyzer => "rust",
            Self::TypeScript => "typescript",
            Self::Pyright => "python",
        }
    }

    /// Parses `id()` string back to kind.
    pub fn from_id(id: &str) -> Option<Self> {
        match id {
            "rust" => Some(Self::RustAnalyzer),
            "typescript" => Some(Self::TypeScript),
            "python" => Some(Self::Pyright),
            _ => None,
        }
    }

    /// Human language label for UI row title.
    pub fn language_label(self) -> &'static str {
        match self {
            Self::RustAnalyzer => "Rust",
            Self::TypeScript => "TypeScript / JavaScript",
            Self::Pyright => "Python",
        }
    }

    /// Server package/binary label.
    pub fn server_label(self) -> &'static str {
        match self {
            Self::RustAnalyzer => "rust-analyzer",
            Self::TypeScript => "typescript-language-server",
            Self::Pyright => "pyright",
        }
    }

    /// Language family used by post-edit pool resolution.
    pub fn family(self) -> LanguageFamily {
        match self {
            Self::RustAnalyzer => LanguageFamily::Rust,
            Self::TypeScript => LanguageFamily::TypeScript,
            Self::Pyright => LanguageFamily::Python,
        }
    }

    /// Subdirectory under `<app base>/lsp/` for this install.
    pub fn subdir(self) -> &'static str {
        match self {
            Self::RustAnalyzer => "rust-analyzer",
            Self::TypeScript => "typescript",
            Self::Pyright => "python",
        }
    }

    /// Relative path from `managed_root` to installed binary.
    pub fn managed_binary_rel(self) -> PathBuf {
        tessari_chat_constants::lsp_dir::lsp_managed_binary_rel(self.id()).unwrap_or_default()
    }

    /// Npm package specs installed with `--prefix` (empty for non-npm Rust binary).
    /// TypeScript stays pinned to classic JS `tsserver` 5.x because npm `typescript` latest (7.x)
    /// no longer ships `lib/tsserver.js`, which `typescript-language-server` requires for bundled fallback.
    pub fn npm_packages(self) -> &'static [&'static str] {
        match self {
            Self::RustAnalyzer => &[],
            Self::TypeScript => &["typescript@5.9.3", "typescript-language-server"],
            Self::Pyright => &["pyright"],
        }
    }
}

/// Absolute path of the app-managed binary for `kind` under `managed_root`.
pub fn managed_binary_path(managed_root: &Path, kind: LspServerKind) -> PathBuf {
    managed_root.join(kind.managed_binary_rel())
}

/// Builds exact npm argv (no shell string) with lifecycle scripts disabled.
pub fn npm_install_args(prefix: &Path, kind: LspServerKind) -> Vec<String> {
    let mut args = vec![
        "install".to_string(),
        "--prefix".to_string(),
        prefix.to_string_lossy().into_owned(),
        "--no-audit".to_string(),
        "--no-fund".to_string(),
        "--ignore-scripts".to_string(),
    ];
    for p in kind.npm_packages() {
        args.push((*p).to_string());
    }
    args
}

/// Official release asset file name for `rust-analyzer` on macOS `arch`.
pub fn rust_analyzer_asset_name(arch: &str) -> LspResult<String> {
    match arch {
        "aarch64" => Ok("rust-analyzer-aarch64-apple-darwin.gz".to_string()),
        "x86_64" => Ok("rust-analyzer-x86_64-apple-darwin.gz".to_string()),
        other => Err(LspError::Protocol(format!(
            "unsupported architecture for rust-analyzer install: {other}"
        ))),
    }
}

/// Official release download URL for `rust-analyzer` on macOS `arch`.
pub fn rust_analyzer_download_url(arch: &str) -> LspResult<String> {
    Ok(format!(
        "https://github.com/rust-lang/rust-analyzer/releases/latest/download/{}",
        rust_analyzer_asset_name(arch)?
    ))
}

/// Finds an executable program in explicit `path_env` (plus Homebrew/local bin when `include_defaults`).
pub fn find_program_on_path(
    name: &str,
    path_env: Option<OsString>,
    include_defaults: bool,
) -> Option<PathBuf> {
    let mut dirs: Vec<PathBuf> = match path_env {
        Some(os) => std::env::split_paths(&os)
            .filter(|d| !d.as_os_str().is_empty())
            .collect(),
        None => Vec::new(),
    };
    if include_defaults {
        dirs.push(PathBuf::from("/opt/homebrew/bin"));
        dirs.push(PathBuf::from("/usr/local/bin"));
    }
    for d in dirs {
        let p = d.join(name);
        if is_executable_file(&p) {
            return Some(p);
        }
    }
    None
}

/// Probes installed server binary (override -> PATH/project-style prefix -> managed install).
pub fn probe_server_binary(
    kind: LspServerKind,
    overrides: &BinaryOverrides,
    managed_root: &Path,
) -> Option<PathBuf> {
    probe_server_binary_in(
        kind,
        overrides,
        managed_root,
        Some(tessari_chat_constants::lsp_dir::lsp_augmented_path(
            std::env::var_os("PATH"),
        )),
        std::env::var_os("HOME").map(PathBuf::from),
    )
}

pub(crate) fn probe_server_binary_in(
    kind: LspServerKind,
    overrides: &BinaryOverrides,
    managed_root: &Path,
    path_env: Option<OsString>,
    home_dir: Option<PathBuf>,
) -> Option<PathBuf> {
    let prefix_dir = managed_root.join(kind.subdir());
    let from_standard =
        resolve_server_binary_in(kind.family(), overrides, &prefix_dir, path_env, home_dir);
    if from_standard.is_some() {
        return from_standard;
    }
    if overrides.for_family(kind.family()).trim().is_empty() {
        let managed = managed_binary_path(managed_root, kind);
        if is_executable_file(&managed) {
            return Some(managed);
        }
    }
    None
}
