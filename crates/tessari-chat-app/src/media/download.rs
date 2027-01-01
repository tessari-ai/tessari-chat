//! Media model download effect execution through `StorageStore::download_media_model`.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use futures::StreamExt;
use tessari_chat_types::media_models::{MediaModelRole, MediaModelSection};
use tessari_chat_ui::views::media::effects::ModelDownloadSpec;
use tessari_chat_ui::views::media::messages::MediaMsg;
use tessari_chat_ui::views::DownloadEvent;

use crate::store::StorageStore;

use super::BridgeEmitter;

pub(crate) fn section_and_role_for(
    spec: &ModelDownloadSpec,
) -> (MediaModelSection, MediaModelRole) {
    let fid = spec.family_id.to_ascii_lowercase();
    let file = spec.file.to_ascii_lowercase();
    if fid.contains("tts") || fid.contains("chatterbox") || fid.contains("speech") {
        return (MediaModelSection::Speech, MediaModelRole::SpeechWeights);
    }
    if fid.contains("sfx") || fid.contains("stable-audio") {
        return (MediaModelSection::Audio, MediaModelRole::SfxCheckpoint);
    }
    if fid.contains("ace") || fid.contains("music") {
        return (MediaModelSection::Audio, MediaModelRole::MusicCheckpoint);
    }
    let role = if file.contains("lora") {
        MediaModelRole::Lora
    } else if file.contains("vae") {
        MediaModelRole::Vae
    } else if file.contains("t5")
        || file.contains("text")
        || file.contains("clip")
        || file.contains("qwen3")
    {
        MediaModelRole::TextEncoder
    } else {
        MediaModelRole::DiffusionModel
    };
    let section = if fid.contains("wan") || fid.contains("video") {
        MediaModelSection::Video
    } else {
        MediaModelSection::Photo
    };
    (section, role)
}

pub(crate) async fn run_download(
    store: Arc<StorageStore>,
    models_root: PathBuf,
    spec: ModelDownloadSpec,
    cancel: Arc<AtomicBool>,
    emit: BridgeEmitter,
) {
    let (section, role) = section_and_role_for(&spec);
    let stream_res = store.download_media_model(&spec.repo, &spec.file, models_root, section, role);
    let mut stream = match stream_res {
        Ok(s) => s,
        Err(message) => {
            emit.send(MediaMsg::DownloadFinished {
                key: spec.key.clone(),
                ok: false,
                message,
            });
            return;
        }
    };

    let mut total: u64 = 0;
    let mut saw_finished = false;
    while let Some(ev) = stream.next().await {
        if cancel.load(Ordering::Relaxed) {
            return;
        }
        match ev {
            Ok(DownloadEvent::Total { total: t }) => {
                total = t;
            }
            Ok(DownloadEvent::Progress { downloaded }) => {
                let label = if total > 0 {
                    let pct = downloaded.saturating_mul(100) / total.max(1);
                    format!("{} · {}%", spec.file, pct.min(100))
                } else {
                    format!("{} · {} bytes", spec.file, downloaded)
                };
                emit.send(MediaMsg::DownloadProgress {
                    key: spec.key.clone(),
                    label,
                });
            }
            Ok(DownloadEvent::Finished) => {
                saw_finished = true;
                break;
            }
            Err(message) => {
                emit.send(MediaMsg::DownloadFinished {
                    key: spec.key.clone(),
                    ok: false,
                    message: format!("Download failed for {}: {message}", spec.file),
                });
                return;
            }
        }
    }

    if cancel.load(Ordering::Relaxed) {
        return;
    }
    if saw_finished {
        emit.send(MediaMsg::DownloadFinished {
            key: spec.key.clone(),
            ok: true,
            message: format!(
                "Downloaded {} into {} / {}.",
                spec.file,
                section.label(),
                role.label()
            ),
        });
    } else {
        emit.send(MediaMsg::DownloadFinished {
            key: spec.key.clone(),
            ok: false,
            message: format!(
                "Download of {} ended without a completion signal.",
                spec.file
            ),
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn section_and_role_mapping_always_satisfies_fits_section() -> Result<(), String> {
        let cases = [
            ("qwen3-tts-base", "weights.gguf", MediaModelSection::Speech),
            ("chatterbox", "t3.safetensors", MediaModelSection::Speech),
            ("stable-audio-sfx", "sfx.gguf", MediaModelSection::Audio),
            ("ace-step", "music.gguf", MediaModelSection::Audio),
            (
                "qwen-image-2.1",
                "qwen-image-q5.gguf",
                MediaModelSection::Photo,
            ),
            ("wan-2.1", "wan-vae.safetensors", MediaModelSection::Video),
        ];
        for (fid, file, expected_section) in cases {
            let spec = ModelDownloadSpec {
                key: format!("{fid}:q5"),
                family_id: fid.to_string(),
                quant_id: "q5".to_string(),
                repo: "org/repo".to_string(),
                file: file.to_string(),
                sha256: None,
            };
            let (sec, role) = section_and_role_for(&spec);
            assert_eq!(sec, expected_section, "family {fid}");
            assert!(
                role.fits_section(sec),
                "role {role:?} must fit section {sec:?}"
            );
        }
        Ok(())
    }
}
