//! Recording `MediaBackend` decorator: persists `Artifact`s into gallery manifest and streams progress.

use std::path::PathBuf;
use std::sync::Arc;

use tessari_chat_engine::backend::MediaBackend;
use tessari_chat_engine::cancel::CancelToken;
use tessari_chat_engine::contract::{Artifact, JobRequest, RunOutcome};
use tessari_chat_engine::progress::{ProgressSink, ProgressSnapshot};

use tessari_chat_ui::views::media::manifest::{load_manifest, save_manifest, GalleryItem};
use tessari_chat_ui::views::media::messages::MediaMsg;

use super::recipe::{build_gallery_item, persist_artifact_files, ArtifactPlacement};
use super::{BridgeEmitter, JobMap};

pub(crate) struct RecordingBackend {
    inner: Box<dyn MediaBackend + Send>,
    gallery_root: PathBuf,
    model_label: String,
    quant_label: String,
    emit: BridgeEmitter,
    jobs: JobMap,
}

impl RecordingBackend {
    pub(crate) fn new(
        inner: Box<dyn MediaBackend + Send>,
        gallery_root: PathBuf,
        model_label: String,
        quant_label: String,
        emit: BridgeEmitter,
        jobs: JobMap,
    ) -> Self {
        Self {
            inner,
            gallery_root,
            model_label,
            quant_label,
            emit,
            jobs,
        }
    }

    fn record_artifacts(&self, request: &JobRequest, arts: &[Artifact]) {
        if arts.is_empty() {
            return;
        }
        let job_id_str = request.job_id.as_str().to_string();
        let base_idx = self
            .jobs
            .lock()
            .ok()
            .and_then(|m| m.get(&job_id_str).map(|t| t.done))
            .unwrap_or(0);
        let mut added: Vec<GalleryItem> = Vec::with_capacity(arts.len());
        for (offset, art) in arts.iter().enumerate() {
            let idx = base_idx.saturating_add(u32::try_from(offset).unwrap_or(u32::MAX));
            let item_res = persist_artifact_files(art, &self.gallery_root).map(|(p, th, po)| {
                build_gallery_item(
                    art,
                    request,
                    &self.model_label,
                    &self.quant_label,
                    &ArtifactPlacement {
                        path: p,
                        thumb_path: th,
                        poster_path: po,
                        item_index: idx,
                    },
                )
            });
            match item_res {
                Ok(it) => added.push(it),
                Err(reason) => self.emit.send(MediaMsg::EffectNotice(format!(
                    "Artifact {} could not be indexed into gallery: {reason}",
                    art.id
                ))),
            }
        }
        if added.is_empty() {
            return;
        }
        if let Ok(mut m) = self.jobs.lock() {
            if let Some(t) = m.get_mut(&job_id_str) {
                t.done = t
                    .done
                    .saturating_add(u32::try_from(added.len()).unwrap_or(u32::MAX));
            }
        }
        let mut manifest = load_manifest(&self.gallery_root);
        for it in added {
            if let Some(existing) = manifest.items.iter_mut().find(|e| e.id == it.id) {
                let mut merged = it;
                merged.pinned = existing.pinned;
                merged.archived = existing.archived;
                *existing = merged;
            } else {
                manifest.items.push(it);
            }
        }
        match save_manifest(&self.gallery_root, &manifest) {
            Ok(()) => self.emit.send(MediaMsg::GalleryLoaded(manifest.items)),
            Err(e) => self.emit.send(MediaMsg::EffectNotice(format!(
                "Gallery manifest save failed ({e}); generated files are on disk."
            ))),
        }
    }
}

struct FwdProgress<'a> {
    inner: &'a mut dyn ProgressSink,
    job_id: String,
    jobs: JobMap,
    emit: BridgeEmitter,
}

impl ProgressSink for FwdProgress<'_> {
    fn report(&mut self, snapshot: ProgressSnapshot) {
        self.inner.report(snapshot.clone());
        let track = self
            .jobs
            .lock()
            .ok()
            .and_then(|m| m.get(&self.job_id).copied());
        if let Some(t) = track {
            self.emit.send(MediaMsg::JobProgress {
                operation_id: t.op_id,
                step: snapshot.step.unwrap_or(0),
                total_steps: snapshot.total_steps.unwrap_or(0),
                stage: if snapshot.message.trim().is_empty() {
                    format!("{:?}", snapshot.stage)
                } else {
                    snapshot.message.clone()
                },
                completed_items: t.done,
                total_items: t.runs,
            });
        }
    }
}

impl MediaBackend for RecordingBackend {
    fn descriptor_id(&self) -> &str {
        self.inner.descriptor_id()
    }
    fn family_id(&self) -> &tessari_chat_engine::contract::FamilyId {
        self.inner.family_id()
    }
    fn modality(&self) -> tessari_chat_engine::contract::Modality {
        self.inner.modality()
    }
    fn estimated_resident_bytes(&self) -> u64 {
        self.inner.estimated_resident_bytes()
    }
    fn run(
        &mut self,
        request: &JobRequest,
        cancel: &CancelToken,
        progress: &mut dyn ProgressSink,
    ) -> tessari_chat_engine::Result<RunOutcome> {
        let mut fwd = FwdProgress {
            inner: progress,
            job_id: request.job_id.as_str().to_string(),
            jobs: Arc::clone(&self.jobs),
            emit: self.emit.clone(),
        };
        let outcome = self.inner.run(request, cancel, &mut fwd)?;
        drop(fwd);
        self.record_artifacts(request, outcome.all_artifacts());
        Ok(outcome)
    }
}
