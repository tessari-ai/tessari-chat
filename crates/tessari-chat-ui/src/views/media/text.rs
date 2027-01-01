//! Centralized Media Studio UI copy (English matching app convention, zero emoji / VS16).

use super::model::{DisabledReason, ModalityTab};

pub const NEW_MEDIA: &str = "New media";
pub const STUDIO_TITLE: &str = "Media Studio";
pub const PROMPT_BUILDER: &str = "Prompt builder";
pub const SETTINGS_TITLE: &str = "Media settings";
pub const ADVANCED_TITLE: &str = "Advanced";
pub const MEMORY_TITLE: &str = "Memory";
pub const GENERATE: &str = "Generate";
pub const STOP: &str = "Stop";
pub const STOPPING: &str = "Stopping…";
pub const CANCEL: &str = "Cancel";
pub const APPLY_TO_STUDIO: &str = "Apply to studio";
pub const RETRY: &str = "Retry";
pub const DOWNLOAD: &str = "Download";
pub const SELECT: &str = "Select";
pub const USE_LOCAL: &str = "Use local";
pub const IMPORT_LOCAL_MODEL: &str = "Import local model…";
pub const ADD_LOCAL_FOLDER: &str = "Add local folder…";
pub const DOWNLOAD_ALL_ZIP: &str = "Download all (.zip)";
pub const OPEN_MEDIA_SETTINGS: &str = "Open Media settings";
pub const RESET: &str = "Reset";
pub const AVAILABLE_SECTION: &str = "AVAILABLE";
pub const NO_PROMPT_REASON: &str = "Enter a prompt above to enable Generate.";
pub const LOCAL_ONLY_NO_DOWNLOAD: &str =
    "This quant is local-only: internet Download is not available. Import local weights instead.";
pub const REF_LIMIT_3_MSG: &str = "Up to 3 reference images";
pub const BATCH_LIMIT_50_MSG: &str = "Batch edit supports up to 50 photos";

pub fn empty_state_title(modality: ModalityTab) -> &'static str {
    match modality {
        ModalityTab::Images => "No images yet",
        ModalityTab::Videos => "No videos yet",
        ModalityTab::Audios => "No clips yet",
    }
}

pub fn empty_state_reason(modality: ModalityTab) -> &'static str {
    match modality {
        ModalityTab::Images => "Select an image model to start.",
        ModalityTab::Videos => "Select a video model to start.",
        ModalityTab::Audios => "Select an audio model to start.",
    }
}

/// 3-part empty-state CTA label: Download only when model downloadable and not installed.
pub fn empty_state_cta_label(model_installed_or_local: bool, can_download: bool) -> &'static str {
    if !model_installed_or_local && can_download {
        DOWNLOAD
    } else if model_installed_or_local {
        SELECT
    } else {
        "Import local model"
    }
}

pub fn disabled_text(reason: DisabledReason) -> &'static str {
    reason.message()
}

pub fn fit_confirm_text(model_label: &str) -> String {
    format!(
        "Model may not fit memory: {model_label} is marked Won't fit for the current coexist budget. Free chat memory or choose a smaller quant, or confirm to try loading it."
    )
}

/// Stable list of representative user strings checked for emoji/VS16 by unit tests.
pub fn all_user_strings() -> Vec<String> {
    let mut v: Vec<String> = vec![
        MEMORY_TITLE.to_string(),
        CANCEL.to_string(),
        RETRY.to_string(),
        DOWNLOAD.to_string(),
        SELECT.to_string(),
        USE_LOCAL.to_string(),
        RESET.to_string(),
        AVAILABLE_SECTION.to_string(),
        NO_PROMPT_REASON.to_string(),
        NEW_MEDIA.to_string(),
        STUDIO_TITLE.to_string(),
        PROMPT_BUILDER.to_string(),
        SETTINGS_TITLE.to_string(),
        ADVANCED_TITLE.to_string(),
        GENERATE.to_string(),
        STOP.to_string(),
        STOPPING.to_string(),
        APPLY_TO_STUDIO.to_string(),
        DOWNLOAD_ALL_ZIP.to_string(),
        IMPORT_LOCAL_MODEL.to_string(),
        ADD_LOCAL_FOLDER.to_string(),
        LOCAL_ONLY_NO_DOWNLOAD.to_string(),
        REF_LIMIT_3_MSG.to_string(),
        BATCH_LIMIT_50_MSG.to_string(),
        open_media_settings_label().to_string(),
        empty_state_title(ModalityTab::Images).to_string(),
        empty_state_reason(ModalityTab::Images).to_string(),
        empty_state_title(ModalityTab::Videos).to_string(),
        empty_state_title(ModalityTab::Audios).to_string(),
    ];
    for d in [
        DisabledReason::NoEngine,
        DisabledReason::NoModel,
        DisabledReason::ModelLoading,
        DisabledReason::NeedsVoiceRef,
        DisabledReason::PromptEmpty,
    ] {
        v.push(d.message().to_string());
        v.push(d.code().to_string());
    }
    for m in super::model::StudioMode::all_for_tab(ModalityTab::Images)
        .into_iter()
        .chain(super::model::StudioMode::all_for_tab(ModalityTab::Videos))
        .chain(super::model::StudioMode::all_for_tab(ModalityTab::Audios))
    {
        v.push(m.label().to_string());
        v.push(m.description().to_string());
    }
    for item in super::model::NewMediaItem::all() {
        v.push(item.label().to_string());
        v.push(item.description().to_string());
    }
    v.push(fit_confirm_text("Test model"));
    v
}

fn open_media_settings_label() -> &'static str {
    OPEN_MEDIA_SETTINGS
}
