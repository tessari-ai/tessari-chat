//! Lazy zip builder (worker-executed; entries restricted to selected completed manifest items).

use std::fs::File;
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use super::manifest::GalleryManifest;

static ZIP_SEQ: AtomicU64 = AtomicU64::new(1);

pub fn build_zip_for_items(
    out_zip: &Path,
    manifest: &GalleryManifest,
    ids: &[String],
) -> Result<usize, String> {
    let selected: Vec<_> = manifest
        .items
        .iter()
        .filter(|it| ids.contains(&it.id) && it.is_complete)
        .filter(|it| {
            std::fs::symlink_metadata(&it.path)
                .map(|m| m.is_file())
                .unwrap_or(false)
        })
        .collect();
    let parent = out_zip
        .parent()
        .ok_or_else(|| "zip destination has no parent directory".to_string())?;
    std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    let seq = ZIP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = parent.join(format!(".zip-build-{}-{seq}.zip", std::process::id()));
    let f = File::create(&tmp).map_err(|e| e.to_string())?;
    let mut zw = zip::ZipWriter::new(f);
    let opts = zip::write::SimpleFileOptions::default()
        .compression_method(zip::CompressionMethod::Deflated);
    for (idx, it) in selected.iter().enumerate() {
        let ext = it
            .path
            .extension()
            .map(|e| {
                e.to_string_lossy()
                    .chars()
                    .filter(|c| c.is_ascii_alphanumeric())
                    .collect::<String>()
            })
            .filter(|e| !e.is_empty())
            .unwrap_or_else(|| "png".to_string());
        let entry_name = format!("{:02}-{}.{}", idx + 1, sanitize_zip_stem(&it.id), ext);
        let bytes = std::fs::read(&it.path).map_err(|e| e.to_string())?;
        zw.start_file(&entry_name, opts)
            .map_err(|e| e.to_string())?;
        zw.write_all(&bytes).map_err(|e| e.to_string())?;
    }
    zw.finish().map_err(|e| e.to_string())?;
    if let Err(e) = std::fs::rename(&tmp, out_zip) {
        let _ = std::fs::remove_file(&tmp);
        return Err(e.to_string());
    }
    Ok(selected.len())
}

pub fn sanitize_zip_stem(id: &str) -> String {
    let clean: String = id
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
        .take(24)
        .collect();
    if clean.is_empty() {
        "item".to_string()
    } else {
        clean
    }
}
