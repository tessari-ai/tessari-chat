//! Effect/runtime ports and DB-independent mirror boundary (pure traits and types).

use std::sync::Arc;

use super::effects::MediaEffect;
use super::manifest::GalleryItem;
use super::messages::MediaMsg;
use super::store::StudioPersistedSettings;

pub type MediaEventSink = Arc<dyn Fn(MediaMsg) + Send + Sync>;

pub trait MediaRuntimePort: Send + Sync {
    fn execute(&self, effect: MediaEffect, sink: MediaEventSink);
    fn persist_settings(&self, _settings: StudioPersistedSettings) {}
    fn sync_gallery_flags(&self, _items: &[GalleryItem]) {}
}

pub trait GalleryMirrorPort: Send + Sync {
    fn mirror_upsert(&self, items: &[GalleryItem]) -> Result<(), String>;
}

pub struct NoopGalleryMirror;

impl GalleryMirrorPort for NoopGalleryMirror {
    fn mirror_upsert(&self, _items: &[GalleryItem]) -> Result<(), String> {
        Ok(())
    }
}

pub fn mirror_notice_for(result: &Result<(), String>) -> Option<String> {
    match result {
        Ok(()) => None,
        Err(reason) => Some(format!(
            "Gallery database mirror unavailable ({reason}); files are saved locally in your media folder."
        )),
    }
}
