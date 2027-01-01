//! Pure contract tests for domain enums, options, model methods and runtime ports.

use std::path::PathBuf;

use tessari_chat_engine::contract::{Modality, TaskKind};
use tessari_chat_engine::fit::FitLevel;
use tessari_chat_engine::memory::OffloadMode;
use tessari_chat_engine::prompt::package::GuideLang;

use super::effects::MediaEffect;
use super::messages::MediaMsg;
use super::model::*;
use super::options::PromptLang;
use super::testsupport as ts;

#[test]
fn modality_mode_and_phase_labels_match_contract() {
    let tabs = ModalityTab::all();
    assert_eq!(tabs.map(|t| t.label()), ["Images", "Videos", "Audios"]);
    assert_eq!(tabs.map(|t| t.idx()), [0, 1, 2]);
    assert_eq!(
        tabs.map(|t| t.default_mode()),
        [
            StudioMode::CreateImages,
            StudioMode::CreateVideo,
            StudioMode::TextToSpeech
        ]
    );
    assert_eq!(StudioMode::CreateImages.icon_stem(), "image");
    assert_eq!(StudioMode::Music.icon_stem(), "music");
    assert!(StudioMode::EditImage.requires_source_images());
    assert!(StudioMode::EditVideo.requires_source_images());
    assert!(!StudioMode::CreateImages.requires_source_images());
    assert_eq!(FitBadgeKind::from_level(FitLevel::Good).label(), "Good fit");
    assert_eq!(
        FitBadgeKind::from_level(FitLevel::Maybe).label(),
        "Might fit"
    );
    assert_eq!(FitBadgeKind::from_level(FitLevel::No).label(), "Won't fit");
    assert_eq!(GalleryFilter::Pinned.label(), "Pinned");
    assert_eq!(GalleryFilter::Archived.label(), "Archived");
    assert_eq!(GalleryFilter::All.label(), "All");
    assert_eq!(BuilderTab::ManualTemplates.label(), "Manual templates");
    assert_eq!(BuilderTab::LlmCompose.label(), "LLM compose");
    let phases = [
        JobPhase::Idle,
        JobPhase::Running,
        JobPhase::Stopping,
        JobPhase::Completed,
        JobPhase::Failed,
    ];
    assert_eq!(
        phases.map(|p| p.is_active()),
        [false, true, true, false, false]
    );
}

#[test]
fn option_choices_expose_expected_labels_seconds_and_engine_modes() {
    assert_eq!(PromptLang::En.label(), "EN");
    assert_eq!(PromptLang::Ru.label(), "RU");
    assert_eq!(PromptLang::En.to_guide_lang(), GuideLang::En);
    assert_eq!(PromptLang::Ru.to_guide_lang(), GuideLang::Ru);
    assert_eq!(
        MemoryOffloadChoice::all().map(|c| c.label()),
        ["Auto", "Full GPU", "Group offload", "Model offload"]
    );
    assert_eq!(
        MemoryOffloadChoice::Auto.to_engine_mode(),
        OffloadMode::Auto
    );
    assert_eq!(
        MemoryOffloadChoice::FullGpu.to_engine_mode(),
        OffloadMode::None
    );
    assert_eq!(
        MemoryOffloadChoice::GroupOffload.to_engine_mode(),
        OffloadMode::Group
    );
    assert_eq!(
        MemoryOffloadChoice::ModelOffload.to_engine_mode(),
        OffloadMode::Model
    );
    assert_eq!(
        MemoryFreeChoice::all().map(|c| c.label()),
        ["Only if needed", "Always", "Never"]
    );
    assert_eq!(
        IdleUnloadChoice::all().map(|c| c.label()),
        ["Never", "1 min", "5 min", "10 min", "30 min"]
    );
    assert_eq!(IdleUnloadChoice::Never.seconds(), None);
    assert_eq!(IdleUnloadChoice::M1.seconds(), Some(60));
    assert_eq!(IdleUnloadChoice::M5.seconds(), Some(300));
    assert_eq!(IdleUnloadChoice::M10.seconds(), Some(600));
    assert_eq!(IdleUnloadChoice::M30.seconds(), Some(1800));
    assert_eq!(AcceleratorChoice::Off.label(), "Off");
    assert_eq!(
        AcceleratorChoice::Turbo8Step.label(),
        "ChatR Labs Turbo 8-step"
    );
    assert_eq!(
        AcceleratorChoice::CustomLora(PathBuf::from("/tmp/a")).label(),
        "Custom LoRA"
    );
}

#[test]
fn catalog_row_capabilities_and_memory_labels_are_consistent() {
    let local = ts::make_row(
        "loc",
        Modality::Image,
        vec![TaskKind::TextToImage],
        false,
        FitLevel::Good,
        Vec::new(),
    );
    let remote = ts::make_row(
        "rem",
        Modality::Image,
        vec![TaskKind::TextToImage],
        true,
        FitLevel::Good,
        Vec::new(),
    );
    assert!(local.host_loadable);
    assert!(!local.can_download());
    assert!(remote.can_download());
    let mut m = ts::ready_model(local);
    assert_eq!(m.catalog[0].memory_state_label(&m), "Unloaded");
    m.host_loading = true;
    assert_eq!(m.catalog[0].memory_state_label(&m), "Loading…");
    m.host_loading = false;
    m.resident_models = vec![m.catalog[0].descriptor.model_id.clone()];
    assert_eq!(m.catalog[0].memory_state_label(&m), "Loaded · idle");
    if let Some(r) = m.selected_catalog_row_mut() {
        r.quant_idx = 0;
    }
    assert_eq!(m.catalog[0].quant_idx, 0);
}

#[test]
fn open_menu_subview_and_media_msg_variants_construct_and_apply() {
    let menus = [
        OpenMenu::NewMedia,
        OpenMenu::Mode,
        OpenMenu::Model,
        OpenMenu::Aspect,
        OpenMenu::Resolution,
        OpenMenu::Duration,
        OpenMenu::Voice,
        OpenMenu::Language,
        OpenMenu::Key,
        OpenMenu::Memory,
        OpenMenu::FreeMemory,
        OpenMenu::IdleUnload,
        OpenMenu::Accelerator,
    ];
    assert_eq!(menus.len(), 13);
    let mut m = MediaStudioModel::default();
    m.apply_for_test(MediaMsg::SubViewSelected(StudioSubView::Settings));
    assert_eq!(m.sub_view, StudioSubView::Settings);
    let succeeded_fx = m.apply_for_test(MediaMsg::JobFinished {
        operation_id: m.active_op_id,
        outcome: JobOutcome::Succeeded,
        error_summary: None,
        report_error_banner: false,
        partial_errors: Vec::new(),
    });
    assert!(succeeded_fx
        .iter()
        .any(|e| matches!(e, MediaEffect::LoadGallery)));
}
