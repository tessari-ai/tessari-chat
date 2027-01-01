//! Versioned gallery manifest and manifest-only, non-symlink file operations.

use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use super::model::ModalityTab;

pub const GALLERY_INDEX_VERSION: u32 = 1;

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GalleryItem {
    pub id: String,
    pub job_id: String,
    pub path: PathBuf,
    pub thumb_path: Option<PathBuf>,
    pub poster_path: Option<PathBuf>,
    pub prompt: String,
    pub negative_prompt: Option<String>,
    pub batch_seed: u64,
    pub item_seed: u64,
    pub item_index: u32,
    pub width: u32,
    pub height: u32,
    pub steps: u32,
    pub cfg: f64,
    pub model_label: String,
    pub quant_label: String,
    pub lora_label: String,
    pub style_text: String,
    pub anchor_label: String,
    pub duration_sec: f64,
    pub modality: ModalityTab,
    pub is_complete: bool,
    pub pinned: bool,
    pub archived: bool,
    pub sample_rate: Option<u32>,
    pub channels: Option<u16>,
}

impl GalleryItem {
    pub fn new_artifact(id: &str, path: PathBuf, modality: ModalityTab) -> Self {
        Self {
            id: id.to_string(),
            job_id: id.to_string(),
            path,
            thumb_path: None,
            poster_path: None,
            prompt: "sample prompt".to_string(),
            negative_prompt: None,
            batch_seed: 100,
            item_seed: 100,
            item_index: 0,
            width: 1024,
            height: 1024,
            steps: 20,
            cfg: 1.0,
            model_label: "model".to_string(),
            quant_label: "Q5_K_M".to_string(),
            lora_label: "None".to_string(),
            style_text: String::new(),
            anchor_label: "None".to_string(),
            duration_sec: 0.0,
            modality,
            is_complete: true,
            pinned: false,
            archived: false,
            sample_rate: None,
            channels: None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GalleryManifest {
    pub schema_version: u32,
    pub items: Vec<GalleryItem>,
}

impl Default for GalleryManifest {
    fn default() -> Self {
        Self {
            schema_version: GALLERY_INDEX_VERSION,
            items: Vec::new(),
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DeleteReport {
    pub deleted_ids: Vec<String>,
    pub refused: Vec<(String, String)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CopyOutcome {
    Copied(u64),
    SameAsSourceSkipped,
}

pub fn manifest_path(root: &Path) -> PathBuf {
    root.join("gallery_index.json")
}

pub fn load_manifest(root: &Path) -> GalleryManifest {
    std::fs::read(manifest_path(root))
        .ok()
        .and_then(|b| serde_json::from_slice::<GalleryManifest>(&b).ok())
        .filter(|m| m.schema_version == GALLERY_INDEX_VERSION)
        .unwrap_or_default()
}

pub fn save_manifest(root: &Path, manifest: &GalleryManifest) -> Result<(), String> {
    std::fs::create_dir_all(root).map_err(|e| e.to_string())?;
    let bytes = serde_json::to_vec_pretty(manifest).map_err(|e| e.to_string())?;
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = root.join(format!(
        ".gallery_index.json.tmp-{}-{seq}",
        std::process::id()
    ));
    std::fs::write(&tmp, &bytes).map_err(|e| e.to_string())?;
    if let Err(e) = std::fs::rename(&tmp, manifest_path(root)) {
        let _ = std::fs::remove_file(&tmp);
        return Err(e.to_string());
    }
    Ok(())
}

fn parent_inside_root(path: &Path, canon_root: &Path) -> bool {
    path.parent()
        .and_then(|p| p.canonicalize().ok())
        .map(|cp| cp.starts_with(canon_root))
        .unwrap_or(false)
}

fn is_regular_non_symlink(path: &Path) -> bool {
    std::fs::symlink_metadata(path)
        .map(|m| m.is_file())
        .unwrap_or(false)
}

fn remove_regular_companion(path: &Path, canon_root: &Path) {
    if is_regular_non_symlink(path) && parent_inside_root(path, canon_root) {
        let _ = std::fs::remove_file(path);
    }
}

pub fn delete_items_safe(
    root: &Path,
    manifest: &mut GalleryManifest,
    ids: &[String],
) -> DeleteReport {
    let mut report = DeleteReport::default();
    let canon_root = match root.canonicalize() {
        Ok(c) => c,
        Err(e) => {
            for id in ids {
                report
                    .refused
                    .push((id.clone(), format!("gallery root unavailable: {e}")));
            }
            return report;
        }
    };
    for id in ids {
        let Some(idx) = manifest.items.iter().position(|it| &it.id == id) else {
            report
                .refused
                .push((id.clone(), "not in gallery manifest".to_string()));
            continue;
        };
        let item = manifest.items[idx].clone();
        let target = item.path;
        if std::fs::symlink_metadata(&target)
            .map(|m| m.file_type().is_symlink())
            .unwrap_or(false)
        {
            report
                .refused
                .push((id.clone(), "refusing to delete symlink".to_string()));
            continue;
        }
        if !parent_inside_root(&target, &canon_root) {
            report
                .refused
                .push((id.clone(), "path outside gallery root".to_string()));
            continue;
        }
        if is_regular_non_symlink(&target) {
            if let Err(e) = std::fs::remove_file(&target) {
                report
                    .refused
                    .push((id.clone(), format!("remove failed: {e}")));
                continue;
            }
        }
        if let Some(tp) = &item.thumb_path {
            remove_regular_companion(tp, &canon_root);
        }
        if let Some(pp) = &item.poster_path {
            remove_regular_companion(pp, &canon_root);
        }
        remove_regular_companion(&target.with_extension("recipe.json"), &canon_root);
        remove_regular_companion(&target.with_extension("meta.json"), &canon_root);
        manifest.items.remove(idx);
        report.deleted_ids.push(id.clone());
    }
    let _ = save_manifest(root, manifest);
    report
}

pub fn merge_gallery_flags(
    manifest: &mut GalleryManifest,
    flags: &[(String, bool, bool)],
) -> usize {
    let lookup: std::collections::HashMap<&str, (bool, bool)> = flags
        .iter()
        .map(|(id, p, a)| (id.as_str(), (*p, *a)))
        .collect();
    let mut changed = 0usize;
    for item in &mut manifest.items {
        if let Some(&(p, a)) = lookup.get(item.id.as_str()) {
            if item.pinned != p || item.archived != a {
                item.pinned = p;
                item.archived = a;
                changed = changed.saturating_add(1);
            }
        }
    }
    changed
}

pub fn copy_export_bytes(src: &Path, dest: &Path) -> Result<CopyOutcome, String> {
    let same = src == dest
        || match (src.canonicalize(), dest.canonicalize()) {
            (Ok(a), Ok(b)) => a == b,
            _ => false,
        };
    if same {
        return Ok(CopyOutcome::SameAsSourceSkipped);
    }
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let n = std::fs::copy(src, dest).map_err(|e| e.to_string())?;
    Ok(CopyOutcome::Copied(n))
}
