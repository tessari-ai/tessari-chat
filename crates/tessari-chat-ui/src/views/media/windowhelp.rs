//! Shared GPUI window-test harness for Media Studio W010-C (isolated FakeStore + recording port).

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use gpui::{TestAppContext, VisualTestContext};

use crate::views::test_store::FakeStore;
use crate::views::RootView;

use super::effects::MediaEffect;
use super::manifest::GalleryItem;
use super::messages::MediaMsg;
use super::model::{MediaStudioModel, ModalityTab};
use super::ports::{MediaEventSink, MediaRuntimePort};

pub const TINY_PNG: &[u8] = &[
    137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0, 1, 0, 0, 0, 1, 8, 2, 0,
    0, 0, 144, 119, 83, 222, 0, 0, 0, 12, 73, 68, 65, 84, 120, 156, 99, 216, 18, 101, 3, 0, 3, 16,
    1, 75, 185, 250, 172, 185, 0, 0, 0, 0, 73, 69, 78, 68, 174, 66, 96, 130,
];

#[derive(Clone, Default)]
pub struct SharedRec {
    pub fx: Arc<Mutex<Vec<MediaEffect>>>,
    pub flags: Arc<Mutex<Vec<(String, bool, bool)>>>,
    pub persist_count: Arc<Mutex<u32>>,
}

impl SharedRec {
    pub fn effects(&self) -> Vec<MediaEffect> {
        self.fx.lock().map(|g| g.clone()).unwrap_or_default()
    }

    pub fn clear(&self) {
        if let Ok(mut g) = self.fx.lock() {
            g.clear();
        }
    }

    pub fn has_download_or_export(&self) -> bool {
        self.effects().iter().any(|e| {
            matches!(
                e,
                MediaEffect::StartModelDownload(_) | MediaEffect::BuildZip { .. }
            )
        })
    }
}

struct RecPort {
    rec: SharedRec,
}

impl MediaRuntimePort for RecPort {
    fn execute(&self, effect: MediaEffect, _sink: MediaEventSink) {
        if let Ok(mut g) = self.rec.fx.lock() {
            g.push(effect);
        }
    }

    fn persist_settings(&self, _settings: super::store::StudioPersistedSettings) {
        if let Ok(mut n) = self.rec.persist_count.lock() {
            *n = n.saturating_add(1);
        }
    }

    fn sync_gallery_flags(&self, items: &[GalleryItem]) {
        if let Ok(mut g) = self.rec.flags.lock() {
            *g = items
                .iter()
                .map(|i| (i.id.clone(), i.pinned, i.archived))
                .collect();
        }
    }
}

pub fn draw(vtc: &mut VisualTestContext) {
    vtc.update(|w, cx| {
        w.draw(cx).clear(cx);
    });
}

pub fn click(vtc: &mut VisualTestContext, sel: &'static str) {
    let b = vtc
        .debug_bounds(sel)
        .unwrap_or_else(|| panic!("selector {sel} must be rendered"));
    let vp = vtc.update(|w, _| w.viewport_size());
    let c = b.center();
    assert!(
        f32::from(c.x) >= 0.0
            && f32::from(c.x) < f32::from(vp.width)
            && f32::from(c.y) >= 0.0
            && f32::from(c.y) < f32::from(vp.height),
        "selector {sel} center ({:?}, {:?}) inside viewport {vp:?}",
        f32::from(c.x),
        f32::from(c.y)
    );
    vtc.simulate_click(c, gpui::Modifiers::default());
    vtc.run_until_parked();
    draw(vtc);
}

pub fn set_model(view: &gpui::Entity<RootView>, vtc: &mut VisualTestContext, m: MediaStudioModel) {
    view.update(vtc, |v, cx| {
        v.media.model = m;
        cx.notify();
    });
    vtc.run_until_parked();
    draw(vtc);
}

pub fn mount_rec(
    cx: &mut TestAppContext,
) -> (gpui::Entity<RootView>, &mut VisualTestContext, SharedRec) {
    let rec = SharedRec::default();
    cx.update(gpui_component::init);
    let store = Arc::new(FakeStore::default());
    let (view, vtc) = cx.add_window_view(move |w, cx| RootView::new(store, w, cx));
    vtc.run_until_parked();
    vtc.simulate_resize(gpui::size(gpui::px(1600.0), gpui::px(2400.0)));
    vtc.run_until_parked();
    draw(vtc);
    view.update(vtc, |v, cx| {
        v.attach_media_runtime(Arc::new(RecPort { rec: rec.clone() }), cx);
    });
    click(vtc, "new-media-trigger");
    click(vtc, "new-media-item-photo");
    (view, vtc, rec)
}

pub fn sample_item(
    id: &str,
    dir: &Path,
    modality: ModalityTab,
    batch_seed: u64,
    item_seed: u64,
) -> GalleryItem {
    let path: PathBuf = dir.join(format!("{id}.png"));
    let thumb = dir.join(format!("{id}.thumb.png"));
    std::fs::write(&path, TINY_PNG).expect("write 1x1 png artifact");
    std::fs::write(&thumb, TINY_PNG).expect("write 1x1 png thumb");
    let mut it = GalleryItem::new_artifact(id, path, modality);
    it.job_id = "job-42".to_string();
    it.thumb_path = Some(thumb);
    it.prompt = format!("Prompt for {id}");
    it.batch_seed = batch_seed;
    it.item_seed = item_seed;
    it.width = 1024;
    it.height = 1280;
    it.steps = 8;
    it.cfg = 1.0;
    it.model_label = "Qwen Image 2.1".to_string();
    it
}

pub fn send_loaded(
    view: &gpui::Entity<RootView>,
    vtc: &mut VisualTestContext,
    items: Vec<GalleryItem>,
) {
    view.update(vtc, |v, cx| {
        v.apply_media_async(MediaMsg::GalleryLoaded(items), cx)
    });
    vtc.run_until_parked();
    draw(vtc);
}
