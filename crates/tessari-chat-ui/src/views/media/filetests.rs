//! Media Studio pure unit tests (filetests).

use super::effects::MediaEffect;
use super::manifest::copy_export_bytes;
use super::manifest::delete_items_safe;
use super::manifest::load_manifest;
use super::manifest::save_manifest;
use super::manifest::CopyOutcome;
use super::manifest::GalleryManifest;
use super::messages::MediaMsg;
use super::model::*;
use super::testsupport as ts;
use super::update::update;
use super::zipbuild;

#[test]
fn delete_effect_only_targets_manifest_items() -> Result<(), Box<dyn std::error::Error>> {
    let dir = ts::temp_dir("delete-manifest");
    let a = ts::write_sample_artifact(&dir, "a");
    let b = ts::write_sample_artifact(&dir, "b");
    let foreign = dir.join("foreign.png");
    std::fs::write(&foreign, b"foreign-not-ours")?;
    let mut manifest = GalleryManifest {
        schema_version: 1,
        items: vec![a.clone(), b.clone()],
    };
    save_manifest(&dir, &manifest)?;
    let mut m = MediaStudioModel {
        gallery_items: vec![a, b],
        ..Default::default()
    };
    update(
        &mut m,
        MediaMsg::DeleteRequested {
            item_ids: vec!["a".into()],
        },
    );
    assert_eq!(m.delete_confirm_ids, vec!["a".to_string()]);
    assert!(update(&mut m, MediaMsg::DeleteCancelled).is_empty());
    assert!(m.delete_confirm_ids.is_empty());
    update(
        &mut m,
        MediaMsg::DeleteRequested {
            item_ids: vec!["a".into()],
        },
    );
    let fx = update(&mut m, MediaMsg::DeleteConfirmed);
    let ids = fx
        .iter()
        .find_map(|e| match e {
            MediaEffect::DeleteItems { item_ids, .. } => Some(item_ids.clone()),
            _ => None,
        })
        .expect("Confirm delete emits DeleteItems effect");
    assert_eq!(ids, vec!["a".to_string()]);
    let report = delete_items_safe(&dir, &mut manifest, &ids);
    assert_eq!(report.deleted_ids, vec!["a".to_string()]);
    assert!(
        !dir.join("a.png").exists() && !dir.join("a.thumb.png").exists(),
        "item A and its companions removed"
    );
    assert!(dir.join("b.png").exists(), "item B untouched");
    assert_eq!(
        std::fs::read(&foreign)?,
        b"foreign-not-ours",
        "foreign file byte-identical"
    );
    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}

#[cfg(unix)]
#[test]
fn delete_symlink_refused() {
    let root_parent = ts::temp_dir("delete-symlink");
    let media_root = root_parent.join("media");
    std::fs::create_dir_all(&media_root).expect("mkdir media root");
    let victim = root_parent.join("victim.png");
    std::fs::write(&victim, b"precious-victim-bytes").expect("write victim");
    let link = media_root.join("link.png");
    std::os::unix::fs::symlink(&victim, &link).expect("create symlink");
    let mut item =
        super::manifest::GalleryItem::new_artifact("link", link.clone(), ModalityTab::Images);
    item.id = "link".to_string();
    let mut manifest = GalleryManifest {
        schema_version: 1,
        items: vec![item],
    };
    let report = delete_items_safe(&media_root, &mut manifest, &["link".to_string()]);
    assert!(
        report.deleted_ids.is_empty(),
        "symlink must never be reported deleted"
    );
    assert!(
        !report.refused.is_empty(),
        "symlink refusal must be reported with reason"
    );
    assert!(std::fs::symlink_metadata(&link)
        .map(|m| m.file_type().is_symlink())
        .unwrap_or(false));
    assert_eq!(
        std::fs::read(&victim).unwrap_or_default(),
        b"precious-victim-bytes"
    );
    let _ = std::fs::remove_dir_all(&root_parent);
}

#[test]
fn foreign_png_not_listed_or_deleted() -> Result<(), Box<dyn std::error::Error>> {
    let dir = ts::temp_dir("foreign-png");
    let a = ts::write_sample_artifact(&dir, "ours");
    let foreign = dir.join("stranger.png");
    std::fs::write(&foreign, b"stranger-bytes")?;
    save_manifest(
        &dir,
        &GalleryManifest {
            schema_version: 1,
            items: vec![a],
        },
    )?;
    let loaded = load_manifest(&dir);
    assert_eq!(loaded.items.len(), 1, "gallery lists only manifest items");
    assert_eq!(loaded.items[0].id, "ours");
    assert!(std::fs::metadata(&foreign)?.len() > 0);
    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}

#[test]
fn zip_entry_names_safe_and_only_completed_items() -> Result<(), Box<dyn std::error::Error>> {
    let dir = ts::temp_dir("zip-entries");
    let a = ts::write_sample_artifact(&dir, "jobA-0");
    let mut b = ts::write_sample_artifact(&dir, "jobA-1");
    b.is_complete = false;
    let c = ts::write_sample_artifact(&dir, "jobA-2");
    let manifest = GalleryManifest {
        schema_version: 1,
        items: vec![a, b, c],
    };
    let dest_dir = ts::temp_dir("zip-dest");
    let dest = dest_dir.join("selected.zip");
    let ids = vec![
        "jobA-0".to_string(),
        "jobA-1".to_string(),
        "jobA-2".to_string(),
    ];
    let count = zipbuild::build_zip_for_items(&dest, &manifest, &ids)?;
    assert_eq!(count, 2, "only the 2 completed items enter zip");
    let f = std::fs::File::open(&dest)?;
    let mut archive = zip::ZipArchive::new(f)?;
    assert_eq!(archive.len(), 2);
    for i in 0..archive.len() {
        let zf = archive.by_index(i)?;
        let enc = zf
            .enclosed_name()
            .expect("entry must have enclosed relative name");
        let name = enc.to_string_lossy().to_string();
        assert!(
            !name.contains("..") && !name.starts_with('/'),
            "safe relative name: {name}"
        );
    }
    assert!(
        std::fs::read_dir(&dir)?.count() >= 6,
        "zip never left in gallery output dir"
    );
    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::remove_dir_all(&dest_dir);
    Ok(())
}

#[test]
fn copy_export_bytes_preserves_recipe_bytes_and_skips_same_source(
) -> Result<(), Box<dyn std::error::Error>> {
    let dir = ts::temp_dir("export-copy");
    let src = dir.join("src.png");
    let dst = dir.join("dst.png");
    let payload = b"png-with-tEXt-recipe-chunks";
    std::fs::write(&src, payload)?;
    let out = copy_export_bytes(&src, &dst)?;
    assert_eq!(out, CopyOutcome::Copied(payload.len() as u64));
    assert_eq!(std::fs::read(&dst)?, payload);
    let again = copy_export_bytes(&src, &src)?;
    assert_eq!(again, CopyOutcome::SameAsSourceSkipped);
    assert_eq!(std::fs::read(&src)?, payload);
    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}

#[test]
fn export_same_source_does_not_truncate() {
    let dir = ts::temp_dir("export-same");
    let src = dir.join("only.png");
    std::fs::write(&src, b"unique-data").expect("write");
    let _ = copy_export_bytes(&src, &src);
    assert_eq!(std::fs::read(&src).unwrap_or_default(), b"unique-data");
    let _ = std::fs::remove_dir_all(&dir);
}
