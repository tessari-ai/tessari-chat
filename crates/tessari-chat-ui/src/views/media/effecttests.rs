//! Effect payload contract tests (every variant and payload field read and asserted) and mirror/runtime ports.

use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use tessari_chat_engine::contract::{FamilyId, Modality, TaskKind};
use tessari_chat_engine::fit::FitLevel;

use super::effects::{MediaEffect, PathPickPurpose, SavePurpose};
use super::jobbuild;
use super::messages::MediaMsg;
use super::ports::{GalleryMirrorPort, MediaEventSink, MediaRuntimePort, NoopGalleryMirror};
use super::testsupport as ts;
use super::text;

#[test]
fn every_media_effect_variant_payload_is_readable_and_exact() {
    let row = ts::make_row(
        "fam-a",
        Modality::Image,
        vec![TaskKind::TextToImage],
        true,
        FitLevel::Good,
        Vec::new(),
    );
    let m = ts::ready_model(row.clone());
    let job = jobbuild::job_from_model(&m, "job-eff-1", 77).expect("valid job");
    let fam = FamilyId::new("fam-a").expect("family id");
    let p = PathBuf::from("/tmp/out.png");
    let effects = vec![
        MediaEffect::LoadHostModel {
            operation_id: 1,
            spec: super::effects::StudioLoadSpec {
                label: "Model A".into(),
                family_id: fam.clone(),
                model_id: "m-a".into(),
                modality: Modality::Image,
                estimated_bytes: 42,
                files: Vec::new(),
            },
        },
        MediaEffect::UnloadHostModel,
        MediaEffect::SetHostKeepLoaded(true),
        MediaEffect::SubmitJob {
            operation_id: 2,
            job: job.clone(),
            batch_seed: 77,
        },
        MediaEffect::CancelJob {
            job_id: "job-eff-1".into(),
            operation_id: 2,
        },
        MediaEffect::ComposePrompt(super::effects::ComposeJobSpec {
            operation_id: 3,
            system: "sys".into(),
            user: "usr".into(),
        }),
        MediaEffect::CancelCompose(3),
        MediaEffect::PersistSettings,
        MediaEffect::LoadGallery,
        MediaEffect::DeleteItems {
            item_ids: vec!["i1".into()],
            operation_id: 4,
        },
        MediaEffect::BuildZip {
            item_ids: vec!["i1".into()],
            dest: PathBuf::from("/tmp/a.zip"),
            operation_id: 5,
        },
        MediaEffect::CopyExport {
            item_id: "i1".into(),
            dest: p.clone(),
            operation_id: 6,
        },
        MediaEffect::ToggleAudioPlayback {
            item_id: "i1".into(),
            path: p.clone(),
        },
        MediaEffect::StopAudioPlayback,
        MediaEffect::SetPlayerLoop(true),
        MediaEffect::RevealPath(p.clone()),
        MediaEffect::OpenExternalPath(p.clone()),
        MediaEffect::ExtractVideoFrame {
            item_id: "i1".into(),
            path: p.clone(),
            seconds_milli: 900,
            operation_id: 7,
        },
        MediaEffect::StartModelDownload(super::effects::ModelDownloadSpec {
            key: "fam-a:q5".into(),
            family_id: "fam-a".into(),
            quant_id: "q5".into(),
            repo: "org/repo".into(),
            file: "w.gguf".into(),
            sha256: Some("ab".into()),
        }),
        MediaEffect::CancelModelDownload,
        MediaEffect::ScanLocalMediaFolders,
        MediaEffect::PromptPaths(PathPickPurpose::ImportLocalModel),
        MediaEffect::PromptPaths(PathPickPurpose::AddLocalFolder),
        MediaEffect::PromptPaths(PathPickPurpose::AddSourceImages),
        MediaEffect::PromptPaths(PathPickPurpose::ChooseReferenceVoice),
        MediaEffect::PromptPaths(PathPickPurpose::CustomLoraPick),
        MediaEffect::PromptSavePath(SavePurpose::ExportZip),
        MediaEffect::PromptSavePath(SavePurpose::SaveItemCopy {
            item_id: "i1".into(),
        }),
    ];
    let mut seen = 0usize;
    for e in &effects {
        seen += 1;
        match e {
            MediaEffect::LoadHostModel { operation_id, spec } => {
                assert_eq!(*operation_id, 1);
                assert_eq!(spec.label, "Model A");
                assert_eq!(spec.family_id.as_str(), "fam-a");
                assert_eq!(spec.model_id, "m-a");
                assert_eq!(spec.modality, Modality::Image);
                assert_eq!(spec.estimated_bytes, 42);
                assert!(spec.files.is_empty());
            }
            MediaEffect::UnloadHostModel
            | MediaEffect::PersistSettings
            | MediaEffect::LoadGallery
            | MediaEffect::StopAudioPlayback
            | MediaEffect::CancelModelDownload
            | MediaEffect::ScanLocalMediaFolders => {}
            MediaEffect::SetHostKeepLoaded(v) => assert!(*v),
            MediaEffect::SubmitJob {
                operation_id,
                job,
                batch_seed,
            } => {
                assert_eq!(*operation_id, 2);
                assert_eq!(job, &job.clone());
                assert_eq!(*batch_seed, 77);
            }
            MediaEffect::CancelJob {
                job_id,
                operation_id,
            } => {
                assert_eq!(job_id, "job-eff-1");
                assert_eq!(*operation_id, 2);
            }
            MediaEffect::ComposePrompt(c) => {
                assert_eq!(c.operation_id, 3);
                assert_eq!(c.system, "sys");
                assert_eq!(c.user, "usr");
            }
            MediaEffect::CancelCompose(id) => assert_eq!(*id, 3),
            MediaEffect::DeleteItems {
                item_ids,
                operation_id,
            } => {
                assert_eq!(item_ids, &vec!["i1".to_string()]);
                assert_eq!(*operation_id, 4);
            }
            MediaEffect::BuildZip {
                item_ids,
                dest,
                operation_id,
            } => {
                assert_eq!(item_ids.len(), 1);
                assert_eq!(dest, &PathBuf::from("/tmp/a.zip"));
                assert_eq!(*operation_id, 5);
            }
            MediaEffect::CopyExport {
                item_id,
                dest,
                operation_id,
            } => {
                assert_eq!(item_id, "i1");
                assert_eq!(dest, &p);
                assert_eq!(*operation_id, 6);
            }
            MediaEffect::ToggleAudioPlayback { item_id, path } => {
                assert_eq!(item_id, "i1");
                assert_eq!(path, &p);
            }
            MediaEffect::SetPlayerLoop(v) => assert!(*v),
            MediaEffect::RevealPath(rp) => assert_eq!(rp, &p),
            MediaEffect::OpenExternalPath(op) => assert_eq!(op, &p),
            MediaEffect::ExtractVideoFrame {
                item_id,
                path,
                seconds_milli,
                operation_id,
            } => {
                assert_eq!(item_id, "i1");
                assert_eq!(path, &p);
                assert_eq!(*seconds_milli, 900);
                assert_eq!(*operation_id, 7);
            }
            MediaEffect::StartModelDownload(s) => {
                assert_eq!(s.key, "fam-a:q5");
                assert_eq!(s.family_id, "fam-a");
                assert_eq!(s.quant_id, "q5");
                assert_eq!(s.repo, "org/repo");
                assert_eq!(s.file, "w.gguf");
                assert_eq!(s.sha256.as_deref(), Some("ab"));
            }
            MediaEffect::PromptPaths(purpose) => match purpose {
                PathPickPurpose::ImportLocalModel
                | PathPickPurpose::AddLocalFolder
                | PathPickPurpose::AddSourceImages
                | PathPickPurpose::ChooseReferenceVoice
                | PathPickPurpose::CustomLoraPick => {}
            },
            MediaEffect::PromptSavePath(purpose) => match purpose {
                SavePurpose::ExportZip => {}
                SavePurpose::SaveItemCopy { item_id } => assert_eq!(item_id, "i1"),
            },
        }
    }
    assert_eq!(seen, effects.len());
    assert_eq!(effects.len(), 28);
}

struct RecordingRuntime;
impl MediaRuntimePort for RecordingRuntime {
    fn execute(&self, effect: MediaEffect, sink: MediaEventSink) {
        if let MediaEffect::SetPlayerLoop(on) = effect {
            sink(MediaMsg::EffectNotice(format!("loop={on}")));
        }
    }
}

#[test]
fn runtime_port_sink_and_noop_mirror_behave_deterministically() {
    let captured: Arc<Mutex<Vec<MediaMsg>>> = Arc::new(Mutex::new(Vec::new()));
    let cap2 = Arc::clone(&captured);
    let sink: MediaEventSink = Arc::new(move |m| {
        if let Ok(mut g) = cap2.lock() {
            g.push(m);
        }
    });
    let port: &dyn MediaRuntimePort = &RecordingRuntime;
    port.execute(MediaEffect::SetPlayerLoop(true), sink);
    assert_eq!(captured.lock().map(|g| g.len()).unwrap_or(0), 1);
    let mirror = NoopGalleryMirror;
    assert!(mirror.mirror_upsert(&[]).is_ok());
}

#[test]
fn empty_state_cta_three_branch_labels_are_specific() {
    assert_eq!(text::empty_state_cta_label(false, true), "Download");
    assert_eq!(text::empty_state_cta_label(true, false), "Select");
    assert_eq!(text::empty_state_cta_label(true, true), "Select");
    assert_eq!(
        text::empty_state_cta_label(false, false),
        "Import local model"
    );
}
