//! Local model discovery: find models installed by other programs.

use std::path::{Path, PathBuf};

/// Which program's layout a discovered model comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelSource {
    /// LM Studio (`~/.lmstudio/models/<publisher>/<model>/`).
    LmStudio,
    /// Ollama (`~/.ollama/models/blobs/` with manifest names).
    Ollama,
    /// A plain folder of models (e.g. strata's `/opt/work/llms/strata`).
    Folder,
    /// tessari-chat's own models dir.
    Tessari,
}

impl ModelSource {
    /// Stable display name.
    pub fn as_str(&self) -> &'static str {
        match self {
            ModelSource::LmStudio => "lm-studio",
            ModelSource::Ollama => "ollama",
            ModelSource::Folder => "folder",
            ModelSource::Tessari => "tessari",
        }
    }
}

/// A model file found on this machine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiscoveredModel {
    /// Display name (derived from the path).
    pub name: String,
    /// Absolute path to the model file.
    pub path: PathBuf,
    /// Which layout it was found under.
    pub source: ModelSource,
    /// File size in bytes.
    pub size_bytes: u64,
    /// Publisher from the GGUF header (`general.author`/`organization`).
    pub publisher: Option<String>,
}

/// Scans known layouts for model files (GGUF, Safetensors).
#[derive(Clone)]
pub struct ModelDiscovery {
    roots: Vec<(PathBuf, ModelSource)>,
    /// The app's own models directory (downloads land here).
    tessari_root: Option<PathBuf>,
}

impl Default for ModelDiscovery {
    fn default() -> Self {
        let home = std::env::var_os("HOME").map(PathBuf::from);
        let mut roots = Vec::new();
        let mut tessari_root = None;
        if let Some(home) = home {
            roots.push((home.join(".lmstudio/models"), ModelSource::LmStudio));
            roots.push((home.join(".ollama/models"), ModelSource::Ollama));
            let own = home
                .join(tessari_chat_constants::DEFAULT_DATA_ROOT)
                .join(tessari_chat_constants::DEFAULT_MODELS_DIR);
            tessari_root = Some(own.clone());
            roots.push((own, ModelSource::Tessari));
        }
        Self {
            roots,
            tessari_root,
        }
    }
}

impl ModelDiscovery {
    /// Adds an extra folder to scan (e.g. strata's model directory).
    pub fn with_folder(mut self, path: impl Into<PathBuf>) -> Self {
        self.roots.push((path.into(), ModelSource::Folder));
        self
    }

    /// Builds a discovery rooted only at `tessari_root` (no LM Studio/Ollama roots), for isolated roots and tests.
    pub fn with_only_tessari_root(tessari_root: PathBuf) -> Self {
        Self {
            roots: vec![(tessari_root.clone(), ModelSource::Tessari)],
            tessari_root: Some(tessari_root),
        }
    }

    /// Returns a discovery whose own models root and `ModelSource::Tessari` scan root are `root`.
    pub fn with_models_root_path(&self, root: PathBuf) -> Self {
        let mut roots: Vec<(PathBuf, ModelSource)> = self
            .roots
            .iter()
            .filter(|(_, source)| *source != ModelSource::Tessari)
            .cloned()
            .collect();
        roots.push((root.clone(), ModelSource::Tessari));
        Self {
            roots,
            tessari_root: Some(root),
        }
    }

    /// The app's own models directory, where downloads are saved.
    pub fn tessari_root(&self) -> Option<&std::path::Path> {
        self.tessari_root.as_deref()
    }

    /// Scans every configured root; unreadable roots are skipped.
    pub fn scan(&self) -> Vec<DiscoveredModel> {
        let mut found = Vec::new();
        for (root, source) in &self.roots {
            collect_models(root, *source, &mut found, root);
        }
        found.sort_by(|a, b| a.name.cmp(&b.name));
        found
    }
}

/// Deduplicates discovered models by canonical filesystem path, keeping first occurrence.
pub fn dedup_discovered_models(items: Vec<DiscoveredModel>) -> Vec<DiscoveredModel> {
    let mut seen = std::collections::HashSet::new();
    let mut out = Vec::with_capacity(items.len());
    for m in items {
        let key = std::fs::canonicalize(&m.path).unwrap_or_else(|_| m.path.clone());
        if seen.insert(key) {
            out.push(m);
        }
    }
    out
}

fn collect_models(
    dir: &Path,
    source: ModelSource,
    out: &mut Vec<DiscoveredModel>,
    scan_root: &Path,
) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    if crate::engines::qwen4_fast::is_q4fast_pack_dir(dir) {
        let name = dir
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| dir.display().to_string());
        out.push(DiscoveredModel {
            name,
            path: dir.to_path_buf(),
            source,
            size_bytes: pack_dir_size_bytes(dir),
            publisher: None,
        });
        return;
    }
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            // Media model sections (`models/media/...`) belong to Media Studio,
            // never to chat model discovery (local rule R-007).
            if dir == scan_root && path.file_name().is_some_and(|name| name == "media") {
                continue;
            }
            collect_models(&path, source, out, scan_root);
        } else if is_model_file(&path) {
            let name = path
                .file_stem()
                .map(|stem| stem.to_string_lossy().into_owned())
                .unwrap_or_else(|| path.display().to_string());
            let size_bytes = entry.metadata().map(|m| m.len()).unwrap_or(0);
            let is_gguf = path
                .extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
            let publisher = if is_gguf {
                crate::gguf_meta::read_publisher(&path)
            } else {
                None
            };
            out.push(DiscoveredModel {
                name,
                path,
                source,
                size_bytes,
                publisher,
            });
        }
    }
}

fn pack_dir_size_bytes(pack_dir: &Path) -> u64 {
    let mut sum: u64 = 0;
    for sub in ["iq3_xxs", "tokenizer-compat"] {
        if let Ok(rd) = std::fs::read_dir(pack_dir.join(sub)) {
            for entry in rd.flatten() {
                if let Ok(meta) = entry.metadata() {
                    if meta.is_file() {
                        sum = sum.saturating_add(meta.len());
                    }
                }
            }
        }
    }
    sum
}

fn is_model_file(path: &Path) -> bool {
    path.extension()
        .map(|ext| {
            let ext = ext.to_string_lossy().to_lowercase();
            ext == "gguf" || ext == "safetensors" || ext == "strata" || ext == "basalt"
        })
        .unwrap_or(false)
}

#[cfg(test)]
#[path = "models_discovery/scoped_tests.rs"]
mod scoped_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_models_in_lmstudio_layout() {
        let root = std::env::temp_dir().join(format!("tessari-discovery-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let model_dir = root.join(".lmstudio/models/publisher/Some-Model");
        std::fs::create_dir_all(&model_dir).unwrap();
        std::fs::write(model_dir.join("model.gguf"), b"gguf").unwrap();
        std::fs::write(model_dir.join("notes.txt"), b"nope").unwrap();

        let discovery = ModelDiscovery::default().with_folder(&root);
        let found = discovery.scan();
        assert!(found
            .iter()
            .any(|model| model.source == ModelSource::Folder && model.name == "model"));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn ignores_non_model_files() {
        assert!(!is_model_file(Path::new("readme.md")));
        assert!(is_model_file(Path::new("model.GGUF")));
        assert!(is_model_file(Path::new("weights.safetensors")));
        assert!(is_model_file(Path::new("pack.strata")));
    }
    #[test]
    fn with_models_root_path_swaps_only_tessari_root_and_never_duplicates_it() {
        static C: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let n = C.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let base = std::env::temp_dir().join(format!("tessari-md-swap-{}-{n}", std::process::id()));
        let dir_a = base.join("models-a");
        let dir_b = base.join("models-b");
        let dir_extra = base.join("extra-strata");
        for (d, f) in [
            (&dir_a, "only_a.gguf"),
            (&dir_b, "only_b.gguf"),
            (&dir_extra, "extra.gguf"),
        ] {
            std::fs::create_dir_all(d).unwrap_or_else(|e| panic!("mkdir {d:?}: {e}"));
            std::fs::write(d.join(f), b"gguf").unwrap_or_else(|e| panic!("write {f}: {e}"));
        }

        let disc = ModelDiscovery::with_only_tessari_root(dir_a.clone()).with_folder(&dir_extra);
        let swapped = disc.with_models_root_path(dir_b.clone());
        assert_eq!(
            swapped.tessari_root(),
            Some(dir_b.as_path()),
            "tessari_root updated"
        );
        let tessari_roots: Vec<_> = swapped
            .roots
            .iter()
            .filter(|(_, s)| *s == ModelSource::Tessari)
            .collect();
        assert_eq!(
            tessari_roots.len(),
            1,
            "exactly one Tessari root after swap"
        );
        assert_eq!(tessari_roots[0].0, dir_b);

        let found = swapped.scan();
        assert!(
            found
                .iter()
                .any(|m| m.name == "only_b" && m.source == ModelSource::Tessari),
            "scan finds model in override root"
        );
        assert!(
            !found
                .iter()
                .any(|m| m.name == "only_a" && m.source == ModelSource::Tessari),
            "scan no longer scans replaced default Tessari root"
        );
        assert!(
            found
                .iter()
                .any(|m| m.name == "extra" && m.source == ModelSource::Folder),
            "external Folder root preserved"
        );

        let swapped_back = swapped.with_models_root_path(dir_a.clone());
        assert_eq!(
            swapped_back
                .roots
                .iter()
                .filter(|(_, s)| *s == ModelSource::Tessari)
                .count(),
            1,
            "repeated swaps still leave exactly one Tessari root"
        );
        assert_eq!(swapped_back.tessari_root(), Some(dir_a.as_path()));
        let _ = std::fs::remove_dir_all(&base);
    }
}
