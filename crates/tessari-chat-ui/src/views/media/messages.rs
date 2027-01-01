//! Exhaustive typed intents (`MediaMsg`) for Media Studio Model–Messages–Update.

use std::path::PathBuf;
use tessari_chat_engine::prompt::anchor::AnchorMode;

use super::effects::{PathPickPurpose, SavePurpose};
use super::manifest::GalleryItem;
use super::model::{
    AcceleratorChoice, BuilderTab, CloseReason, DropdownKey, JobOutcome, MediaStudioModel,
    ModalityTab, NewMediaItem, OpenMenu, SeedMode, StudioMode, StudioSubView,
};

#[derive(Clone, Debug)]
pub enum MediaMsg {
    RouteOpened,
    RouteLeft,
    SubViewSelected(StudioSubView),
    NewMediaToggled,
    MenuOpened(OpenMenu),
    MenuDismissed(CloseReason),
    MenuKeyPressed(DropdownKey),
    NewMediaItemSelected(NewMediaItem),
    ModalitySelected(ModalityTab),
    ModeSelected(StudioMode),
    ModelSelected {
        family_id: String,
        quant_id: Option<String>,
    },
    QuantSelected {
        family_id: String,
        quant_idx: usize,
    },
    PromptEdited(String),
    NegativeEdited(String),
    StyleEdited(String),
    StyleInstructEdited(String),
    StepsEdited(u32),
    CfgEdited(f64),
    CountEdited(u32),
    RunsEdited(u32),
    DurationEdited(u32),
    SeedModeSelected(SeedMode),
    SeedRolled(u64),
    SeedLockToggled,
    TurboToggled(bool),
    AspectSelected {
        label: String,
        width: u32,
        height: u32,
    },
    AspectSwapRequested,
    ResolutionSelected {
        width: u32,
        height: u32,
    },
    VideoDurationSelected {
        target_ms: u32,
    },
    VoiceSelected(String),
    ReferenceVoiceChosen(Option<PathBuf>),
    VoiceRefConsentToggled(bool),
    LyricsEdited(String),
    LanguageSelected(String),
    BpmEdited(u32),
    MusicKeySelected(String),
    MemoryOffloadSelected(super::model::MemoryOffloadChoice),
    FreeMemorySelected(super::model::MemoryFreeChoice),
    IdleUnloadSelected(super::model::IdleUnloadChoice),
    KeepLoadedToggled(bool),
    CompositionVarietyToggled(bool),
    SceneBoxEdited {
        index: usize,
        text: String,
    },
    FillAutoShotsPressed,
    AnchorSelected(AnchorMode),
    AcceleratorSelected(AcceleratorChoice),
    LoraStrengthEdited(f64),
    SettingsResetRequested,
    SourceImagesAdded(Vec<PathBuf>),
    SourceImageRemoved(PathBuf),
    ImportLocalModelClicked,
    AddLocalFolderClicked,
    AddSourceImagesClicked,
    ChooseReferenceVoiceClicked,
    ChooseLoraPathClicked,
    PathsPicked {
        purpose: PathPickPurpose,
        paths: Vec<PathBuf>,
    },
    SavePathPicked {
        purpose: SavePurpose,
        path: PathBuf,
    },
    BuilderToggled(bool),
    BuilderTabSelected(BuilderTab),
    BuilderLangSelected(tessari_chat_engine::prompt::package::GuideLang),
    IdeaEdited(String),
    ComposeRequested,
    ComposeCancelled,
    ComposeFinished {
        operation_id: u64,
        result: Result<String, String>,
    },
    PreviewApplyPressed,
    PreviewDiscardPressed,
    GeneratePressed,
    FitConfirmAccepted,
    FitConfirmCancelled,
    StopPressed,
    RetryLastPressed,
    JobProgress {
        operation_id: u64,
        step: u32,
        total_steps: u32,
        stage: String,
        completed_items: u32,
        total_items: u32,
    },
    ElapsedTick {
        operation_id: u64,
        elapsed_secs: u64,
    },
    JobFinished {
        operation_id: u64,
        outcome: JobOutcome,
        error_summary: Option<String>,
        report_error_banner: bool,
        partial_errors: Vec<String>,
    },
    HostSnapshotUpdated {
        loading: bool,
        resident_models: Vec<String>,
    },
    CatalogLoaded {
        rows: Vec<super::model::CatalogRow>,
    },
    GalleryLoaded(Vec<GalleryItem>),
    GalleryFilterSelected(super::model::GalleryFilter),
    GalleryPageSelected(usize),
    GalleryItemSelected(String),
    UseAsReferencePressed {
        item_id: String,
    },
    EditThisImagePressed {
        item_id: String,
    },
    ReuseSettingsPressed {
        item_id: String,
    },
    SaveItemAsPressed {
        item_id: String,
    },
    RevealItemPressed {
        item_id: String,
    },
    PinToggled {
        item_id: String,
    },
    ArchiveToggled {
        item_id: String,
    },
    DeleteRequested {
        item_ids: Vec<String>,
    },
    DeleteCancelled,
    DeleteConfirmed,
    AudioPlayTogglePressed {
        item_id: String,
    },
    AudioStopPressed,
    AudioLoopToggled(bool),
    VideoScrubChanged {
        item_id: String,
        seconds_milli: u32,
    },
    PlayVideoExternalPressed {
        item_id: String,
    },
    ExportZipPressed,
    DownloadModelPressed {
        family_id: String,
        quant_idx: usize,
    },
    DownloadCancelPressed,
    DownloadProgress {
        key: String,
        label: String,
    },
    DownloadFinished {
        key: String,
        ok: bool,
        message: String,
    },
    PersistResult {
        ok: bool,
        message: Option<String>,
    },
    EffectNotice(String),
    EffectError(String),
    DismissNotices,
}

impl MediaStudioModel {
    /// Convenience test/tooling helper: apply a message through the pure update entry point.
    pub fn apply_for_test(&mut self, msg: MediaMsg) -> Vec<super::effects::MediaEffect> {
        super::update::update(self, msg)
    }
}
