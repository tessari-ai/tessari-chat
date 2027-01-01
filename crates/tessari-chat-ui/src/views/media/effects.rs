//! Typed pure effect commands emitted by Media Studio `update` (executed outside pure core).

use std::path::PathBuf;
use tessari_chat_engine::contract::{FamilyId, Modality, ModelFileSpec};
use tessari_chat_engine::session::MediaJob;

#[derive(Clone, Debug)]
pub struct StudioLoadSpec {
    pub label: String,
    pub family_id: FamilyId,
    pub model_id: String,
    pub modality: Modality,
    pub estimated_bytes: u64,
    pub files: Vec<ModelFileSpec>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ComposeJobSpec {
    pub operation_id: u64,
    pub system: String,
    pub user: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelDownloadSpec {
    pub key: String,
    pub family_id: String,
    pub quant_id: String,
    pub repo: String,
    pub file: String,
    pub sha256: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PathPickPurpose {
    ImportLocalModel,
    AddLocalFolder,
    AddSourceImages,
    ChooseReferenceVoice,
    CustomLoraPick,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SavePurpose {
    ExportZip,
    SaveItemCopy { item_id: String },
}

#[derive(Clone, Debug)]
pub enum MediaEffect {
    LoadHostModel {
        operation_id: u64,
        spec: StudioLoadSpec,
    },
    UnloadHostModel,
    SetHostKeepLoaded(bool),
    SubmitJob {
        operation_id: u64,
        job: MediaJob,
        batch_seed: u64,
    },
    CancelJob {
        job_id: String,
        operation_id: u64,
    },
    ComposePrompt(ComposeJobSpec),
    CancelCompose(u64),
    PersistSettings,
    LoadGallery,
    DeleteItems {
        item_ids: Vec<String>,
        operation_id: u64,
    },
    BuildZip {
        item_ids: Vec<String>,
        dest: PathBuf,
        operation_id: u64,
    },
    CopyExport {
        item_id: String,
        dest: PathBuf,
        operation_id: u64,
    },
    ToggleAudioPlayback {
        item_id: String,
        path: PathBuf,
    },
    StopAudioPlayback,
    SetPlayerLoop(bool),
    RevealPath(PathBuf),
    OpenExternalPath(PathBuf),
    ExtractVideoFrame {
        item_id: String,
        path: PathBuf,
        seconds_milli: u32,
        operation_id: u64,
    },
    StartModelDownload(ModelDownloadSpec),
    CancelModelDownload,
    ScanLocalMediaFolders,
    PromptPaths(PathPickPurpose),
    PromptSavePath(SavePurpose),
}
