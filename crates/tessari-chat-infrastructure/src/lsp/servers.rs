//! Language-server families and already-installed binary resolution.

use std::ffi::OsString;
use std::path::{Path, PathBuf};

use serde_json::{json, Value};

/// Supported language-server families (user directive scope: Rust, Node/TS, Python).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LanguageFamily {
    /// Rust (`rust-analyzer`).
    Rust,
    /// Node/TypeScript/JavaScript (`typescript-language-server`).
    TypeScript,
    /// Python (`pyright-langserver`, `basedpyright-langserver` fallback).
    Python,
}

impl LanguageFamily {
    /// Maps a file extension to its language family (`None` for unsupported files).
    pub fn from_path(path: &Path) -> Option<Self> {
        let ext = path.extension()?.to_str()?.to_ascii_lowercase();
        match ext.as_str() {
            "rs" => Some(Self::Rust),
            "ts" | "tsx" | "js" | "jsx" | "mjs" | "cjs" => Some(Self::TypeScript),
            "py" => Some(Self::Python),
            _ => None,
        }
    }

    /// LSP `languageId` for `didOpen`.
    pub fn language_id(self) -> &'static str {
        match self {
            Self::Rust => "rust",
            Self::TypeScript => "typescript",
            Self::Python => "python",
        }
    }

    /// Short label shown in diagnostics status.
    pub fn server_label(self) -> &'static str {
        match self {
            Self::Rust => "rust-analyzer",
            Self::TypeScript => "typescript-language-server",
            Self::Python => "pyright-langserver",
        }
    }

    /// Ordered default program names searched on `PATH`.
    pub fn candidate_programs(self) -> &'static [&'static str] {
        match self {
            Self::Rust => &["rust-analyzer"],
            Self::TypeScript => &["typescript-language-server"],
            Self::Python => &["pyright-langserver", "basedpyright-langserver"],
        }
    }

    /// Fixed stdio CLI arguments (never shell-evaluated).
    pub fn args(self) -> &'static [&'static str] {
        match self {
            Self::Rust => &[],
            Self::TypeScript => &["--stdio"],
            Self::Python => &["--stdio"],
        }
    }

    /// Default `initializationOptions`: `checkOnSave: false` for rust-analyzer so edits
    /// pull native diagnostics without spawning flycheck `cargo check` storms.
    pub fn initialization_options(self) -> Value {
        match self {
            Self::Rust => json!({"checkOnSave": false}),
            Self::TypeScript | Self::Python => Value::Null,
        }
    }
}

/// Optional user-configured absolute binary path overrides (`""` = auto resolve).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BinaryOverrides {
    /// Override path for `rust-analyzer`.
    pub rust: String,
    /// Override path for `typescript-language-server`.
    pub typescript: String,
    /// Override path for Python language server.
    pub python: String,
}

impl BinaryOverrides {
    /// Returns override string for a family.
    pub fn for_family(&self, family: LanguageFamily) -> &str {
        match family {
            LanguageFamily::Rust => &self.rust,
            LanguageFamily::TypeScript => &self.typescript,
            LanguageFamily::Python => &self.python,
        }
    }
}

/// Resolves an already-installed server binary on the real host environment.
/// Never downloads binaries and never runs `npx`.
pub fn resolve_server_binary(
    family: LanguageFamily,
    overrides: &BinaryOverrides,
    workspace_root: &Path,
) -> Option<PathBuf> {
    resolve_server_binary_in(
        family,
        overrides,
        workspace_root,
        Some(tessari_chat_constants::lsp_dir::lsp_augmented_path(
            std::env::var_os("PATH"),
        )),
        std::env::var_os("HOME").map(PathBuf::from),
    )
}

/// Resolves a server binary: override/standard lookup first, then managed install root.
pub fn resolve_server_binary_with_managed(
    family: LanguageFamily,
    overrides: &BinaryOverrides,
    workspace_root: &Path,
    managed_root: Option<&Path>,
) -> Option<PathBuf> {
    resolve_server_binary_with_managed_in(
        family,
        overrides,
        workspace_root,
        managed_root,
        Some(tessari_chat_constants::lsp_dir::lsp_augmented_path(
            std::env::var_os("PATH"),
        )),
        std::env::var_os("HOME").map(PathBuf::from),
    )
}

/// Injectable-env variant of `resolve_server_binary_with_managed` for deterministic tests.
pub fn resolve_server_binary_with_managed_in(
    family: LanguageFamily,
    overrides: &BinaryOverrides,
    workspace_root: &Path,
    managed_root: Option<&Path>,
    path_env: Option<OsString>,
    home_dir: Option<PathBuf>,
) -> Option<PathBuf> {
    if let Some(from_std) =
        resolve_server_binary_in(family, overrides, workspace_root, path_env, home_dir)
    {
        return Some(from_std);
    }
    if overrides.for_family(family).trim().is_empty() {
        if let Some(root) = managed_root {
            let server_id = match family {
                LanguageFamily::Rust => "rust",
                LanguageFamily::TypeScript => "typescript",
                LanguageFamily::Python => "python",
            };
            if let Some(managed) =
                tessari_chat_constants::lsp_dir::lsp_managed_binary_path(root, server_id)
            {
                if is_executable_file(&managed) {
                    return Some(managed);
                }
            }
        }
    }
    None
}

pub(crate) fn resolve_server_binary_in(
    family: LanguageFamily,
    overrides: &BinaryOverrides,
    workspace_root: &Path,
    path_env: Option<OsString>,
    home_dir: Option<PathBuf>,
) -> Option<PathBuf> {
    let override_path = overrides.for_family(family).trim();
    if !override_path.is_empty() {
        let candidate = PathBuf::from(override_path);
        return if candidate.is_absolute() && is_executable_file(&candidate) {
            Some(candidate)
        } else {
            None
        };
    }
    if family == LanguageFamily::TypeScript {
        let project_bin = workspace_root.join("node_modules/.bin/typescript-language-server");
        if is_executable_file(&project_bin) {
            return Some(project_bin);
        }
    }
    if let Some(path_os) = path_env {
        for dir in std::env::split_paths(&path_os) {
            if dir.as_os_str().is_empty() {
                continue;
            }
            for program in family.candidate_programs() {
                let candidate = dir.join(program);
                if is_executable_file(&candidate) {
                    return Some(candidate);
                }
            }
        }
    }
    if family == LanguageFamily::Rust {
        if let Some(home) = home_dir {
            let cargo_bin = home.join(".cargo/bin/rust-analyzer");
            if is_executable_file(&cargo_bin) {
                return Some(cargo_bin);
            }
        }
    }
    None
}

pub(crate) fn is_executable_file(path: &Path) -> bool {
    let Ok(meta) = std::fs::metadata(path) else {
        return false;
    };
    if !meta.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        meta.permissions().mode() & 0o111 != 0
    }
    #[cfg(not(unix))]
    {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    struct TempDir(PathBuf);
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn temp_dir(tag: &str) -> TempDir {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let p = std::env::temp_dir().join(format!(
            "tessari-lsp-srv-{tag}-{}-{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&p).expect("create temp dir");
        TempDir(p)
    }

    #[cfg(unix)]
    fn make_exec(path: &Path) {
        use std::os::unix::fs::PermissionsExt;
        fs::write(path, "#!/bin/sh\nexit 0\n").expect("write fake binary");
        fs::set_permissions(path, fs::Permissions::from_mode(0o755)).expect("chmod");
    }

    #[cfg(unix)]
    fn make_non_exec(path: &Path) {
        use std::os::unix::fs::PermissionsExt;
        fs::write(path, "#!/bin/sh\nexit 0\n").expect("write fake script");
        fs::set_permissions(path, fs::Permissions::from_mode(0o644)).expect("chmod");
    }

    #[test]
    fn family_mapping_and_static_contracts() {
        assert_eq!(
            LanguageFamily::from_path(Path::new("src/main.rs")),
            Some(LanguageFamily::Rust)
        );
        assert_eq!(
            LanguageFamily::from_path(Path::new("a/b.ts")),
            Some(LanguageFamily::TypeScript)
        );
        assert_eq!(
            LanguageFamily::from_path(Path::new("a/b.TSX")),
            Some(LanguageFamily::TypeScript)
        );
        assert_eq!(
            LanguageFamily::from_path(Path::new("a/b.jsx")),
            Some(LanguageFamily::TypeScript)
        );
        assert_eq!(
            LanguageFamily::from_path(Path::new("x.py")),
            Some(LanguageFamily::Python)
        );
        assert_eq!(LanguageFamily::from_path(Path::new("README.md")), None);
        assert_eq!(LanguageFamily::Rust.language_id(), "rust");
        assert_eq!(LanguageFamily::TypeScript.args(), &["--stdio"]);
        assert_eq!(
            LanguageFamily::Python.candidate_programs(),
            &["pyright-langserver", "basedpyright-langserver"]
        );
        assert_eq!(
            LanguageFamily::Rust.initialization_options(),
            json!({"checkOnSave": false})
        );
    }

    #[cfg(unix)]
    #[test]
    fn explicit_override_requires_absolute_existing_executable_without_fallback() {
        let dir = temp_dir("override");
        let bin_dir = dir.0.join("bin");
        fs::create_dir_all(&bin_dir).expect("bin dir");
        let on_path = bin_dir.join("rust-analyzer");
        make_exec(&on_path);
        let path_env = Some(OsString::from(bin_dir.to_string_lossy().into_owned()));

        let bad_ov = BinaryOverrides {
            rust: "relative/rust-analyzer".to_string(),
            ..Default::default()
        };
        assert_eq!(
            resolve_server_binary_in(
                LanguageFamily::Rust,
                &bad_ov,
                &dir.0,
                path_env.clone(),
                None
            ),
            None,
            "relative override must not fall back to PATH"
        );

        let missing_ov = BinaryOverrides {
            rust: dir.0.join("nope").to_string_lossy().into_owned(),
            ..Default::default()
        };
        assert_eq!(
            resolve_server_binary_in(
                LanguageFamily::Rust,
                &missing_ov,
                &dir.0,
                path_env.clone(),
                None
            ),
            None,
            "missing override must fail closed"
        );

        let non_exec = dir.0.join("plain");
        make_non_exec(&non_exec);
        let non_exec_ov = BinaryOverrides {
            rust: non_exec.to_string_lossy().into_owned(),
            ..Default::default()
        };
        assert_eq!(
            resolve_server_binary_in(
                LanguageFamily::Rust,
                &non_exec_ov,
                &dir.0,
                path_env.clone(),
                None
            ),
            None
        );

        let good_ov = BinaryOverrides {
            rust: on_path.to_string_lossy().into_owned(),
            ..Default::default()
        };
        assert_eq!(
            resolve_server_binary_in(LanguageFamily::Rust, &good_ov, &dir.0, None, None),
            Some(on_path)
        );
    }

    #[cfg(unix)]
    #[test]
    fn typescript_prefers_project_local_bin_then_path_and_python_fallback_order() {
        let dir = temp_dir("ts");
        let proj_bin = dir.0.join("node_modules/.bin");
        let path_bin = dir.0.join("global-bin");
        fs::create_dir_all(&proj_bin).expect("proj bin");
        fs::create_dir_all(&path_bin).expect("path bin");
        let global_ts = path_bin.join("typescript-language-server");
        make_exec(&global_ts);
        let path_env = Some(OsString::from(path_bin.to_string_lossy().into_owned()));
        let overrides = BinaryOverrides::default();

        assert_eq!(
            resolve_server_binary_in(
                LanguageFamily::TypeScript,
                &overrides,
                &dir.0,
                path_env.clone(),
                None
            ),
            Some(global_ts.clone())
        );
        let local_ts = proj_bin.join("typescript-language-server");
        make_exec(&local_ts);
        assert_eq!(
            resolve_server_binary_in(
                LanguageFamily::TypeScript,
                &overrides,
                &dir.0,
                path_env.clone(),
                None
            ),
            Some(local_ts)
        );

        let pyright = path_bin.join("pyright-langserver");
        assert_eq!(
            resolve_server_binary_in(
                LanguageFamily::Python,
                &overrides,
                &dir.0,
                path_env.clone(),
                None
            ),
            None
        );
        make_exec(&pyright);
        assert_eq!(
            resolve_server_binary_in(
                LanguageFamily::Python,
                &overrides,
                &dir.0,
                path_env.clone(),
                None
            ),
            Some(pyright.clone())
        );
        fs::remove_file(&pyright).expect("remove pyright");
        let based = path_bin.join("basedpyright-langserver");
        make_exec(&based);
        assert_eq!(
            resolve_server_binary_in(LanguageFamily::Python, &overrides, &dir.0, path_env, None),
            Some(based)
        );
    }

    #[cfg(unix)]
    #[test]
    fn non_executable_path_entry_is_not_selected_and_home_cargo_fallback_works() {
        let dir = temp_dir("nonexec");
        let path_bin = dir.0.join("pathbin");
        let cargo_bin = dir.0.join("home/.cargo/bin");
        fs::create_dir_all(&path_bin).expect("pathbin");
        fs::create_dir_all(&cargo_bin).expect("cargobin");
        make_non_exec(&path_bin.join("rust-analyzer"));
        let path_env = Some(OsString::from(path_bin.to_string_lossy().into_owned()));
        assert_eq!(
            resolve_server_binary_in(
                LanguageFamily::Rust,
                &BinaryOverrides::default(),
                &dir.0,
                path_env.clone(),
                Some(dir.0.join("home"))
            ),
            None
        );
        let cargo_ra = cargo_bin.join("rust-analyzer");
        make_exec(&cargo_ra);
        assert_eq!(
            resolve_server_binary_in(
                LanguageFamily::Rust,
                &BinaryOverrides::default(),
                &dir.0,
                path_env,
                Some(dir.0.join("home"))
            ),
            Some(cargo_ra)
        );
    }
}
