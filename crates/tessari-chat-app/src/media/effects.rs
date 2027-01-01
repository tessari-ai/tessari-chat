//! Effect dispatcher for Media Studio running on `tokio_runtime` (never on UI thread).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use tessari_chat_ui::views::media::effects::MediaEffect;
use tessari_chat_ui::views::media::manifest::load_manifest;
use tessari_chat_ui::views::media::messages::MediaMsg;
use tessari_chat_ui::views::media::store::{save_settings, StudioPersistedSettings};

use crate::runtime::tokio_runtime;

use super::{compose, download, exports, host, player, watch, MediaBridge};

pub(crate) fn execute(b: &Arc<MediaBridge>, effect: MediaEffect) {
    match effect {
        MediaEffect::LoadHostModel { spec, .. } => {
            let req = tessari_chat_daemons::media::LoadRequestSpec {
                label: spec.label,
                family_id: spec.family_id,
                model_id: spec.model_id,
                modality: spec.modality,
                estimated_bytes: spec.estimated_bytes,
                files: spec.files,
            };
            watch::send_host(b, watch::HostCmd::Load(req));
        }
        MediaEffect::UnloadHostModel => watch::send_host(b, watch::HostCmd::Unload),
        MediaEffect::SetHostKeepLoaded(keep) => {
            watch::send_host(b, watch::HostCmd::KeepLoaded(keep));
        }
        MediaEffect::SubmitJob {
            operation_id, job, ..
        } => watch::send_host(b, watch::HostCmd::Submit { operation_id, job }),
        MediaEffect::CancelJob { job_id, .. } => {
            watch::send_host(b, watch::HostCmd::Cancel(job_id));
        }
        MediaEffect::ComposePrompt(spec) => {
            let cancel = Arc::new(AtomicBool::new(false));
            if let Ok(mut m) = b.compose_cancel.lock() {
                m.insert(spec.operation_id, Arc::clone(&cancel));
            }
            let store = Arc::clone(&b.store);
            let emit = b.emit.clone();
            let map = Arc::clone(&b.compose_cancel);
            let op = spec.operation_id;
            tokio_runtime().spawn(async move {
                let result = compose::run_compose(store, spec, cancel).await;
                if let Ok(mut m) = map.lock() {
                    m.remove(&op);
                }
                emit.send(MediaMsg::ComposeFinished {
                    operation_id: op,
                    result,
                });
            });
        }
        MediaEffect::CancelCompose(op_id) => {
            if let Ok(m) = b.compose_cancel.lock() {
                if let Some(flag) = m.get(&op_id) {
                    flag.store(true, Ordering::Relaxed);
                }
            }
        }
        MediaEffect::PersistSettings => {
            // Executed with payload through `MediaRuntimePort::persist_settings`.
        }
        MediaEffect::LoadGallery => {
            let emit = b.emit.clone();
            let root = b.gallery_root.clone();
            tokio_runtime().spawn(async move {
                let items = tokio::task::spawn_blocking(move || load_manifest(&root).items)
                    .await
                    .unwrap_or_default();
                emit.send(MediaMsg::GalleryLoaded(items));
            });
        }
        MediaEffect::DeleteItems { item_ids, .. } => exports::delete_items(b, item_ids),
        MediaEffect::BuildZip { item_ids, dest, .. } => exports::build_zip(b, item_ids, dest),
        MediaEffect::CopyExport { item_id, dest, .. } => exports::copy_export(b, item_id, dest),
        MediaEffect::ToggleAudioPlayback { .. }
        | MediaEffect::StopAudioPlayback
        | MediaEffect::SetPlayerLoop(_) => {
            if let Err(e) = player::handle_audio_effect(&b.player, &effect) {
                b.emit.send(MediaMsg::EffectNotice(e));
            }
        }
        MediaEffect::ExtractVideoFrame {
            item_id,
            path,
            seconds_milli,
            ..
        } => exports::extract_frame(b, item_id, path, seconds_milli),
        MediaEffect::StartModelDownload(spec) => {
            let flag = Arc::new(AtomicBool::new(false));
            if let Ok(mut g) = b.download_cancel.lock() {
                *g = Arc::clone(&flag);
            }
            let store = Arc::clone(&b.store);
            let mr = b.models_root_path();
            let emit = b.emit.clone();
            tokio_runtime().spawn(async move {
                download::run_download(store, mr, spec, flag, emit).await;
            });
        }
        MediaEffect::CancelModelDownload => {
            if let Ok(g) = b.download_cancel.lock() {
                g.store(true, Ordering::Relaxed);
            }
        }
        MediaEffect::ScanLocalMediaFolders => {
            let store = Arc::clone(&b.store);
            let shared_mr = Arc::clone(&b.models_root);
            let emit = b.emit.clone();
            tokio_runtime().spawn(async move {
                let mr = store.media_models_root();
                if let Ok(mut g) = shared_mr.write() {
                    *g = mr.clone();
                }
                if let Ok(rows) =
                    tokio::task::spawn_blocking(move || host::build_catalog(&mr)).await
                {
                    emit.send(MediaMsg::CatalogLoaded { rows });
                }
            });
        }
        MediaEffect::RevealPath(_)
        | MediaEffect::OpenExternalPath(_)
        | MediaEffect::PromptPaths(_)
        | MediaEffect::PromptSavePath(_) => {
            // Handled by `RootView::run_platform_effect` when dispatched from a window click.
        }
    }
}

pub(crate) fn persist_settings_async(b: &Arc<MediaBridge>, settings: &StudioPersistedSettings) {
    let p = b.settings_path.clone();
    let settings = settings.clone();
    let emit = b.emit.clone();
    tokio_runtime().spawn(async move {
        let res = tokio::task::spawn_blocking(move || save_settings(&p, &settings)).await;
        let out = match res {
            Ok(Ok(())) => MediaMsg::PersistResult {
                ok: true,
                message: None,
            },
            Ok(Err(e)) => MediaMsg::PersistResult {
                ok: false,
                message: Some(format!("Settings save failed: {e}")),
            },
            Err(e) => MediaMsg::PersistResult {
                ok: false,
                message: Some(format!("Settings save task failed: {e}")),
            },
        };
        emit.send(out);
    });
}
