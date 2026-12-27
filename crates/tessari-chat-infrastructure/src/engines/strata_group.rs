//! Grouping of downloaded Strata model folders into one model entry each.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use crate::engines::strata_models::is_strata_sidecar;
use crate::models_discovery::DiscoveredModel;

/// Groups weight files inside `<models_root>/strata/<model_folder>/` into one
/// `DiscoveredModel` per model folder (path = model folder); leaves everything
/// outside `strata_root` (and loose files directly in it) untouched. A folder
/// holding no non-sidecar weight files produces no row.
pub fn group_strata_download_folders(
    strata_root: &Path,
    files: Vec<DiscoveredModel>,
) -> Vec<DiscoveredModel> {
    let mut by_folder: BTreeMap<PathBuf, Vec<DiscoveredModel>> = BTreeMap::new();
    let mut passthrough = Vec::new();
    for file in files {
        let key = file.path.strip_prefix(strata_root).ok().and_then(|rel| {
            let mut comps = rel.components();
            let first = comps.next()?;
            comps.next()?;
            match first {
                std::path::Component::Normal(name) => Some(strata_root.join(name)),
                _ => None,
            }
        });
        match key {
            Some(folder) => by_folder.entry(folder).or_default().push(file),
            None => passthrough.push(file),
        }
    }

    let mut out = passthrough;
    for (folder, members) in by_folder {
        let weights: Vec<&DiscoveredModel> = members
            .iter()
            .filter(|m| {
                !is_strata_sidecar(
                    m.path
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or_default(),
                )
            })
            .collect();
        let Some(first) = weights.first().copied() else {
            continue;
        };
        let size_bytes = members
            .iter()
            .fold(0u64, |acc, m| acc.saturating_add(m.size_bytes));
        let publisher = weights.iter().find_map(|m| m.publisher.clone());
        let name = folder
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| folder.to_string_lossy().into_owned());
        out.push(DiscoveredModel {
            name,
            path: folder,
            source: first.source,
            size_bytes,
            publisher,
        });
    }
    out
}

/// Resolves the outer Strata download model folder (`<strata_root>/<folder>`) from
/// file paths named in a Strata run-config `args` list, when they live there.
pub fn model_folder_for_strata_args(strata_root: &Path, args: &[String]) -> Option<PathBuf> {
    let mut found: Vec<PathBuf> = Vec::new();
    for arg in args {
        let path = Path::new(arg);
        if let Ok(rel) = path.strip_prefix(strata_root) {
            let mut comps = rel.components();
            if let (Some(std::path::Component::Normal(name)), Some(_)) =
                (comps.next(), comps.next())
            {
                let folder = strata_root.join(name);
                if !found.contains(&folder) {
                    found.push(folder);
                }
            }
        }
    }
    found.into_iter().next()
}

fn dir_has_strata_pack(dir: &Path) -> bool {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return false;
    };
    entries.flatten().any(|entry| {
        let path = entry.path();
        path.is_file()
            && path
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("strata"))
            && !is_strata_sidecar(
                path.file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or_default(),
            )
    })
}

/// True when `dir` is a downloaded Strata model folder (parent directory named
/// `strata` or a non-sidecar `.strata` pack inside `dir` or one level below it,
/// such as `<model_folder>/<family>/`).
pub fn is_strata_model_dir(dir: &Path) -> bool {
    if !dir.is_dir() {
        return false;
    }
    if dir
        .parent()
        .and_then(|p| p.file_name())
        .is_some_and(|n| n.to_string_lossy().eq_ignore_ascii_case("strata"))
    {
        return true;
    }
    if dir_has_strata_pack(dir) {
        return true;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return false;
    };
    entries
        .flatten()
        .take(64)
        .map(|entry| entry.path())
        .filter(|path| path.is_dir())
        .any(|sub| dir_has_strata_pack(&sub))
}

#[cfg(test)]
#[path = "strata_group_tests.rs"]
mod tests;
