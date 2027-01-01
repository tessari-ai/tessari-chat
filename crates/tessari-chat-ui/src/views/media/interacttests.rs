//! W010-C GPUI window tests for viewer reuse/edit, empty CTA, delete and reference limit.

use std::path::PathBuf;

use gpui::TestAppContext;
use tessari_chat_engine::contract::{Modality, TaskKind};
use tessari_chat_engine::fit::FitLevel;

use super::effects::{MediaEffect, SavePurpose};
use super::manifest::{
    delete_items_safe, load_manifest, save_manifest, GalleryManifest, GALLERY_INDEX_VERSION,
};
use super::messages::MediaMsg;
use super::model::{ModalityTab, SeedMode, StudioMode};
use super::{testsupport as ts, text, windowhelp as wh};

#[gpui::test]
fn viewer_reuse_settings_uses_batch_seed_and_edit_switches_mode(cx: &mut TestAppContext) {
    let (view, vtc, rec) = wh::mount_rec(cx);
    let dir = ts::temp_dir("vreuse");
    let item = wh::sample_item("g1", &dir, ModalityTab::Images, 4242, 555);
    let mut m = ts::ready_image(FitLevel::Good);
    m.draft_mut().seed = SeedMode::Fixed(999);
    wh::set_model(&view, vtc, m);
    wh::send_loaded(&view, vtc, vec![item.clone()]);
    wh::click(vtc, "media-open-g1");
    assert!(vtc.debug_bounds("media-viewer-card").is_some());
    assert!(vtc.debug_bounds("media-recipe-prompt").is_some());
    assert!(vtc.debug_bounds("media-recipe-seeds").is_some());

    wh::click(vtc, "media-reuse-settings");
    view.read_with(vtc, |v, _| {
        let d = v.media.model.draft();
        assert_eq!(d.seed, SeedMode::Fixed(4242), "batch_seed not item_seed");
        assert_eq!(d.prompt, item.prompt);
        assert_eq!(d.width, 1024);
        assert_eq!(d.height, 1280);
        assert_eq!(d.steps, 8);
    });
    wh::click(vtc, "media-edit-image");
    view.read_with(vtc, |v, _| {
        assert_eq!(v.media.model.mode, StudioMode::EditImage);
        assert_eq!(
            v.media.model.draft().source_images.first(),
            Some(&item.path)
        );
    });

    rec.clear();
    view.update(vtc, |v, cx| {
        v.apply_media_async(MediaMsg::ExportZipPressed, cx)
    });
    assert!(rec
        .effects()
        .iter()
        .any(|e| matches!(e, MediaEffect::PromptSavePath(SavePurpose::ExportZip))));
    assert!(vtc.debug_bounds("media-download-all-zip").is_some());
    let _ = std::fs::remove_dir_all(&dir);
}

#[gpui::test]
fn empty_state_cta_text_matches_model_installed_state(cx: &mut TestAppContext) {
    let (view, vtc, rec) = wh::mount_rec(cx);
    vtc.simulate_accessibility_activation();
    let remote = ts::make_row(
        "rem-cta",
        Modality::Image,
        vec![TaskKind::TextToImage],
        true,
        FitLevel::Good,
        Vec::new(),
    );
    let mut m1 = ts::ready_model(remote);
    m1.gallery_items.clear();
    wh::set_model(&view, vtc, m1);
    wh::draw(vtc);
    let j1 = vtc.update(|w, _| w.debug_a11y_tree_json().unwrap_or_default());
    assert!(j1.contains("Download"), "CTA label Download in a11y tree");
    assert!(vtc.debug_bounds("media-empty-cta").is_some());
    rec.clear();
    wh::click(vtc, "media-empty-cta");
    assert!(rec
        .effects()
        .iter()
        .any(|e| matches!(e, MediaEffect::StartModelDownload(_))));

    let local = ts::make_row(
        "loc-cta",
        Modality::Image,
        vec![TaskKind::TextToImage],
        false,
        FitLevel::Good,
        Vec::new(),
    );
    let mut m2 = ts::ready_model(local);
    m2.gallery_items.clear();
    wh::set_model(&view, vtc, m2);
    wh::draw(vtc);
    let j2 = vtc.update(|w, _| w.debug_a11y_tree_json().unwrap_or_default());
    assert!(j2.contains("Select"), "CTA label Select in a11y tree");
    rec.clear();
    wh::click(vtc, "media-empty-cta");
    assert!(!rec
        .effects()
        .iter()
        .any(|e| matches!(e, MediaEffect::StartModelDownload(_))));
}

#[gpui::test]
fn gallery_delete_confirmation_and_manifest_only_in_window(cx: &mut TestAppContext) {
    let (view, vtc, rec) = wh::mount_rec(cx);
    let dir = ts::temp_dir("gdelwin");
    let i1 = wh::sample_item("g1", &dir, ModalityTab::Images, 10, 11);
    let i2 = wh::sample_item("g2", &dir, ModalityTab::Images, 10, 12);
    std::fs::write(dir.join("foreign.png"), wh::TINY_PNG).expect("foreign fixture");
    let manifest = GalleryManifest {
        schema_version: GALLERY_INDEX_VERSION,
        items: vec![i1.clone(), i2.clone()],
    };
    save_manifest(&dir, &manifest).expect("save fixture manifest");
    wh::set_model(&view, vtc, ts::ready_image(FitLevel::Good));
    wh::send_loaded(&view, vtc, vec![i1, i2]);
    wh::click(vtc, "media-open-g1");

    wh::click(vtc, "media-delete");
    assert!(vtc.debug_bounds("media-delete-confirm-dialog").is_some());
    assert_eq!(
        view.read_with(vtc, |v, _| v.media.model.delete_confirm_ids.clone()),
        vec!["g1".to_string()]
    );
    wh::click(vtc, "media-delete-cancel");
    assert!(vtc.debug_bounds("media-delete-confirm-dialog").is_none());
    assert!(!rec
        .effects()
        .iter()
        .any(|e| matches!(e, MediaEffect::DeleteItems { .. })));
    assert!(dir.join("g1.png").exists() && dir.join("g2.png").exists());

    wh::click(vtc, "media-delete");
    rec.clear();
    wh::click(vtc, "media-delete-confirm");
    assert!(vtc.debug_bounds("media-delete-confirm-dialog").is_none());
    let ids = rec
        .effects()
        .into_iter()
        .find_map(|e| match e {
            MediaEffect::DeleteItems { item_ids, .. } => Some(item_ids),
            _ => None,
        })
        .expect("DeleteItems effect emitted after Confirm delete");
    assert_eq!(ids, vec!["g1".to_string()]);
    let mut disk_m = load_manifest(&dir);
    let rep = delete_items_safe(&dir, &mut disk_m, &ids);
    assert_eq!(rep.deleted_ids, vec!["g1".to_string()]);
    assert!(!dir.join("g1.png").exists());
    assert!(dir.join("g2.png").exists(), "other manifest item untouched");
    assert!(dir.join("foreign.png").exists(), "foreign file untouched");
    assert_eq!(load_manifest(&dir).items.len(), 1);

    view.update(vtc, |v, cx| {
        v.apply_media_async(
            MediaMsg::DeleteRequested {
                item_ids: vec!["foreign-not-in-manifest".to_string(), "g2".to_string()],
            },
            cx,
        )
    });
    assert_eq!(
        view.read_with(vtc, |v, _| v.media.model.delete_confirm_ids.clone()),
        vec!["g2".to_string()]
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[gpui::test]
fn viewer_reference_limit_keeps_existing_in_window(cx: &mut TestAppContext) {
    let (view, vtc, _rec) = wh::mount_rec(cx);
    let dir = ts::temp_dir("vreflim");
    let item = wh::sample_item("g9", &dir, ModalityTab::Images, 10, 11);
    let row = ts::make_row(
        "qwen-edit",
        Modality::Image,
        vec![TaskKind::TextToImage, TaskKind::ImageEdit],
        false,
        FitLevel::Good,
        Vec::new(),
    );
    let mut m = ts::ready_model(row);
    m.modality = ModalityTab::Images;
    m.mode = StudioMode::EditImage;
    m.last_modes[0] = StudioMode::EditImage;
    let existing = vec![
        PathBuf::from("/tmp/ref-a.png"),
        PathBuf::from("/tmp/ref-b.png"),
        PathBuf::from("/tmp/ref-c.png"),
    ];
    m.draft_mut().source_images = existing.clone();
    wh::set_model(&view, vtc, m);
    wh::send_loaded(&view, vtc, vec![item]);
    wh::click(vtc, "media-open-g9");
    assert!(vtc.debug_bounds("media-use-reference").is_some());

    wh::click(vtc, "media-use-reference");
    view.read_with(vtc, |v, _| {
        assert_eq!(v.media.model.draft().source_images, existing);
        assert_eq!(
            v.media.model.inline_error.as_deref(),
            Some(text::REF_LIMIT_3_MSG)
        );
    });
    let _ = std::fs::remove_dir_all(&dir);
}
