//! Pure unit tests for gallery helpers plus pin/archive flag persistence wiring.

use gpui::TestAppContext;
use tessari_chat_engine::fit::FitLevel;

use super::manifest::{merge_gallery_flags, GalleryManifest, GALLERY_INDEX_VERSION};
use super::model::ModalityTab;
use super::{gallery, playview, testsupport as ts, windowhelp as wh};

#[test]
fn gallery_page_ids_pages_by_sixty_with_stable_ids() {
    let ids: Vec<String> = (0..65).map(|i| format!("item-{i}")).collect();

    let p0 = gallery::gallery_page_ids(&ids, 0);
    let p1 = gallery::gallery_page_ids(&ids, 1);
    let p2 = gallery::gallery_page_ids(&ids, 2);

    assert_eq!(p0.len(), 60);
    assert_eq!(p0.first().map(String::as_str), Some("item-0"));
    assert_eq!(p0.last().map(String::as_str), Some("item-59"));
    assert_eq!(p1, ids[60..].to_vec());
    assert_eq!(p1.len(), 5);
    assert!(p2.is_empty());
}

#[test]
fn series_header_eta_thumb_and_scrub_helpers_follow_recipe() {
    let dir = ts::temp_dir("ghelpers");
    let mut m = ts::ready_image(FitLevel::Good);
    let it1 = wh::sample_item("h1", &dir, ModalityTab::Images, 4242, 4243);
    let mut it2 = wh::sample_item("h2", &dir, ModalityTab::Images, 4242, 4243);
    it2.item_seed = 4242;
    m.gallery_items = vec![it1.clone(), it2];

    assert_eq!(
        gallery::series_header_text(&m),
        "Shot 2/2 · 2 ready · seed 4242 · qwen-image-2.1 Display"
    );
    assert_eq!(gallery::eta_text(2, 8, 4), Some("ETA ~12s".to_string()));
    assert_eq!(gallery::eta_text(0, 8, 4), None);
    assert_eq!(gallery::eta_text(2, 0, 4), None);
    assert_eq!(gallery::eta_text(2, 8, 0), None);

    let mut broken_thumb = it1.clone();
    broken_thumb.thumb_path = Some(dir.join("missing-thumb.png"));
    assert_eq!(
        gallery::thumb_path_for(&broken_thumb),
        Some(it1.path.clone())
    );
    broken_thumb.path = dir.join("does-not-exist.png");
    assert_eq!(gallery::thumb_path_for(&broken_thumb), None);
    assert_eq!(playview::max_scrub_ms(2.5), 2500);
    assert_eq!(playview::max_scrub_ms(0.0), 0);
    assert_eq!(playview::max_scrub_ms(f64::NAN), 0);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn merge_gallery_flags_updates_only_known_items_without_adding_foreign() {
    let dir = ts::temp_dir("gmerge");
    let i1 = wh::sample_item("m1", &dir, ModalityTab::Images, 10, 11);
    let i2 = wh::sample_item("m2", &dir, ModalityTab::Images, 10, 11);
    let mut manifest = GalleryManifest {
        schema_version: GALLERY_INDEX_VERSION,
        items: vec![i1, i2],
    };
    let flags = vec![
        ("m1".to_string(), true, true),
        ("foreign".to_string(), true, true),
    ];

    let changed = merge_gallery_flags(&mut manifest, &flags);

    assert_eq!(changed, 1);
    assert_eq!(manifest.items.len(), 2);
    assert!(manifest.items[0].pinned && manifest.items[0].archived);
    assert!(!manifest.items[1].pinned && !manifest.items[1].archived);

    let _ = std::fs::remove_dir_all(&dir);
}

#[gpui::test]
fn pin_archive_and_filter_sync_flags_to_runtime_port(cx: &mut TestAppContext) {
    let (view, vtc, rec) = wh::mount_rec(cx);
    let dir = ts::temp_dir("gpinsync");
    let i1 = wh::sample_item("p1", &dir, ModalityTab::Images, 77, 78);
    let i2 = wh::sample_item("p2", &dir, ModalityTab::Images, 77, 79);
    let mut m = ts::ready_image(FitLevel::Good);
    m.gallery_items = vec![i1.clone(), i2.clone()];
    wh::set_model(&view, vtc, m);
    wh::send_loaded(&view, vtc, vec![i1, i2]);
    wh::click(vtc, "media-open-p1");
    assert!(vtc.debug_bounds("media-viewer-card").is_some());

    wh::click(vtc, "media-pin");
    let pinned_now = view.read_with(vtc, |v, _| {
        v.media
            .model
            .gallery_items
            .iter()
            .find(|i| i.id == "p1")
            .map(|i| i.pinned)
            .unwrap_or(false)
    });
    assert!(pinned_now);
    assert!(rec
        .flags
        .lock()
        .map(|g| g.contains(&("p1".to_string(), true, false)))
        .unwrap_or(false));

    wh::click(vtc, "media-archive");
    assert!(rec
        .flags
        .lock()
        .map(|g| g.contains(&("p1".to_string(), true, true)))
        .unwrap_or(false));

    wh::click(vtc, "media-filter-pinned");
    let filtered = view.read_with(vtc, |v, _| v.media.model.filtered_gallery_ids(false));
    assert_eq!(filtered, vec!["p1".to_string()]);

    wh::click(vtc, "media-filter-all");
    let _ = std::fs::remove_dir_all(&dir);
}
