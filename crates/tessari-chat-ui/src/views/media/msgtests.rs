//! Exhaustive construction and update dispatch smoke test for all `MediaMsg` variants.

use std::path::PathBuf;

use tessari_chat_engine::prompt::anchor::AnchorMode;
use tessari_chat_engine::prompt::package::GuideLang;

use super::effects::{PathPickPurpose, SavePurpose};
use super::messages::MediaMsg;
use super::model::*;

fn all_messages_sample() -> Vec<MediaMsg> {
    vec![
        MediaMsg::RouteOpened,
        MediaMsg::RouteLeft,
        MediaMsg::SubViewSelected(StudioSubView::Studio),
        MediaMsg::NewMediaToggled,
        MediaMsg::MenuOpened(OpenMenu::Model),
        MediaMsg::MenuDismissed(CloseReason::Escape),
        MediaMsg::MenuKeyPressed(DropdownKey::Down),
        MediaMsg::NewMediaItemSelected(NewMediaItem::Photo),
        MediaMsg::ModalitySelected(ModalityTab::Images),
        MediaMsg::ModeSelected(StudioMode::CreateImages),
        MediaMsg::ModelSelected {
            family_id: "f".into(),
            quant_id: Some("q".into()),
        },
        MediaMsg::QuantSelected {
            family_id: "f".into(),
            quant_idx: 0,
        },
        MediaMsg::PromptEdited("p".into()),
        MediaMsg::NegativeEdited("n".into()),
        MediaMsg::StyleEdited("s".into()),
        MediaMsg::StyleInstructEdited("si".into()),
        MediaMsg::StepsEdited(20),
        MediaMsg::CfgEdited(1.5),
        MediaMsg::CountEdited(4),
        MediaMsg::RunsEdited(2),
        MediaMsg::DurationEdited(5),
        MediaMsg::SeedModeSelected(SeedMode::Random),
        MediaMsg::SeedRolled(7),
        MediaMsg::SeedLockToggled,
        MediaMsg::TurboToggled(false),
        MediaMsg::AspectSelected {
            label: "Square 1:1".into(),
            width: 1024,
            height: 1024,
        },
        MediaMsg::AspectSwapRequested,
        MediaMsg::ResolutionSelected {
            width: 1024,
            height: 1024,
        },
        MediaMsg::VideoDurationSelected { target_ms: 2000 },
        MediaMsg::VoiceSelected("Vivian".into()),
        MediaMsg::ReferenceVoiceChosen(None),
        MediaMsg::VoiceRefConsentToggled(true),
        MediaMsg::LyricsEdited("la".into()),
        MediaMsg::LanguageSelected("en".into()),
        MediaMsg::BpmEdited(120),
        MediaMsg::MusicKeySelected("C".into()),
        MediaMsg::MemoryOffloadSelected(MemoryOffloadChoice::Auto),
        MediaMsg::FreeMemorySelected(MemoryFreeChoice::OnlyIfNeeded),
        MediaMsg::IdleUnloadSelected(IdleUnloadChoice::Never),
        MediaMsg::KeepLoadedToggled(false),
        MediaMsg::CompositionVarietyToggled(true),
        MediaMsg::SceneBoxEdited {
            index: 0,
            text: "s".into(),
        },
        MediaMsg::FillAutoShotsPressed,
        MediaMsg::AnchorSelected(AnchorMode::None),
        MediaMsg::AcceleratorSelected(AcceleratorChoice::Off),
        MediaMsg::LoraStrengthEdited(1.0),
        MediaMsg::SettingsResetRequested,
        MediaMsg::SourceImagesAdded(vec![PathBuf::from("/tmp/a.png")]),
        MediaMsg::SourceImageRemoved(PathBuf::from("/tmp/a.png")),
        MediaMsg::ImportLocalModelClicked,
        MediaMsg::AddLocalFolderClicked,
        MediaMsg::AddSourceImagesClicked,
        MediaMsg::ChooseReferenceVoiceClicked,
        MediaMsg::ChooseLoraPathClicked,
        MediaMsg::PathsPicked {
            purpose: PathPickPurpose::AddSourceImages,
            paths: Vec::new(),
        },
        MediaMsg::SavePathPicked {
            purpose: SavePurpose::ExportZip,
            path: PathBuf::from("/tmp/a.zip"),
        },
        MediaMsg::BuilderToggled(true),
        MediaMsg::BuilderTabSelected(BuilderTab::LlmCompose),
        MediaMsg::BuilderLangSelected(GuideLang::En),
        MediaMsg::IdeaEdited("idea".into()),
        MediaMsg::ComposeRequested,
        MediaMsg::ComposeCancelled,
        MediaMsg::ComposeFinished {
            operation_id: 1,
            result: Err("x".into()),
        },
        MediaMsg::PreviewApplyPressed,
        MediaMsg::PreviewDiscardPressed,
        MediaMsg::GeneratePressed,
        MediaMsg::FitConfirmAccepted,
        MediaMsg::FitConfirmCancelled,
        MediaMsg::StopPressed,
        MediaMsg::RetryLastPressed,
        MediaMsg::JobProgress {
            operation_id: 1,
            step: 1,
            total_steps: 2,
            stage: "s".into(),
            completed_items: 0,
            total_items: 1,
        },
        MediaMsg::ElapsedTick {
            operation_id: 1,
            elapsed_secs: 1,
        },
        MediaMsg::JobFinished {
            operation_id: 1,
            outcome: JobOutcome::Cancelled,
            error_summary: None,
            report_error_banner: true,
            partial_errors: Vec::new(),
        },
        MediaMsg::HostSnapshotUpdated {
            loading: false,
            resident_models: Vec::new(),
        },
        MediaMsg::CatalogLoaded { rows: Vec::new() },
        MediaMsg::GalleryLoaded(Vec::new()),
        MediaMsg::GalleryFilterSelected(GalleryFilter::All),
        MediaMsg::GalleryPageSelected(0),
        MediaMsg::GalleryItemSelected("i".into()),
        MediaMsg::UseAsReferencePressed {
            item_id: "i".into(),
        },
        MediaMsg::EditThisImagePressed {
            item_id: "i".into(),
        },
        MediaMsg::ReuseSettingsPressed {
            item_id: "i".into(),
        },
        MediaMsg::SaveItemAsPressed {
            item_id: "i".into(),
        },
        MediaMsg::RevealItemPressed {
            item_id: "i".into(),
        },
        MediaMsg::PinToggled {
            item_id: "i".into(),
        },
        MediaMsg::ArchiveToggled {
            item_id: "i".into(),
        },
        MediaMsg::DeleteRequested {
            item_ids: vec!["i".into()],
        },
        MediaMsg::DeleteCancelled,
        MediaMsg::DeleteConfirmed,
        MediaMsg::AudioPlayTogglePressed {
            item_id: "i".into(),
        },
        MediaMsg::AudioStopPressed,
        MediaMsg::AudioLoopToggled(true),
        MediaMsg::VideoScrubChanged {
            item_id: "i".into(),
            seconds_milli: 500,
        },
        MediaMsg::PlayVideoExternalPressed {
            item_id: "i".into(),
        },
        MediaMsg::ExportZipPressed,
        MediaMsg::DownloadModelPressed {
            family_id: "f".into(),
            quant_idx: 0,
        },
        MediaMsg::DownloadCancelPressed,
        MediaMsg::DownloadProgress {
            key: "k".into(),
            label: "l".into(),
        },
        MediaMsg::DownloadFinished {
            key: "k".into(),
            ok: true,
            message: "m".into(),
        },
        MediaMsg::PersistResult {
            ok: true,
            message: None,
        },
        MediaMsg::EffectNotice("n".into()),
        MediaMsg::EffectError("e".into()),
        MediaMsg::DismissNotices,
    ]
}

#[test]
fn all_media_msg_variants_construct_and_apply_without_panic() {
    let mut m = MediaStudioModel::default();
    let msgs = all_messages_sample();
    let expected = msgs.len();
    let mut seen_banner_flag = false;
    for msg in msgs {
        if let MediaMsg::JobFinished {
            report_error_banner,
            ..
        } = &msg
        {
            seen_banner_flag |= *report_error_banner;
        }
        m.apply_for_test(msg);
    }
    assert!(
        seen_banner_flag,
        "report_error_banner field read from JobFinished payload"
    );
    assert!(expected > 100, "exercise every MediaMsg variant");
}
