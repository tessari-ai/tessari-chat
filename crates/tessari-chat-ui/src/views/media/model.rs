//! Media Studio central state struct and catalog row type (pure).

pub(crate) use super::modes::{ModalityTab, StudioMode};
pub(crate) use super::navtypes::{
    BuilderTab, CloseReason, DropdownKey, FitBadgeKind, GalleryFilter, JobOutcome, JobPhase,
    NewMediaItem, OpenMenu, StudioSubView,
};
pub(crate) use super::options::{
    AcceleratorChoice, DisabledReason, IdleUnloadChoice, JobPlanSummary, MemoryFreeChoice,
    MemoryOffloadChoice, SeedMode,
};

use std::path::PathBuf;
use tessari_chat_engine::catalog::{QuantOption, QuantSourceKind};
use tessari_chat_engine::contract::ModelDescriptor;
use tessari_chat_engine::memory::MediaFitVerdict;
use tessari_chat_engine::prompt::package::GuideLang;

use super::draft::DraftForm;
use super::manifest::GalleryItem;

#[derive(Clone, Debug)]
pub struct CatalogRow {
    pub descriptor: ModelDescriptor,
    pub quants: Vec<QuantOption>,
    pub quant_idx: usize,
    pub installed_locally: bool,
    pub local_paths: Vec<PathBuf>,
    pub fit: MediaFitVerdict,
    pub host_loadable: bool,
}

impl CatalogRow {
    pub fn current_quant(&self) -> Option<&QuantOption> {
        self.quants.get(self.quant_idx)
    }
    pub fn can_download(&self) -> bool {
        !self.installed_locally
            && self
                .current_quant()
                .map(|q| matches!(q.source_kind, QuantSourceKind::RemoteDownload))
                .unwrap_or(false)
    }
    pub fn fit_badge(&self) -> FitBadgeKind {
        FitBadgeKind::from_level(self.fit.level)
    }
    pub fn memory_state_label(&self, model: &MediaStudioModel) -> String {
        if model.host_loading {
            "Loading…".to_string()
        } else if model
            .resident_models
            .iter()
            .any(|m| m == &self.descriptor.model_id || m == &self.descriptor.display_name)
        {
            "Loaded · idle".to_string()
        } else {
            "Unloaded".to_string()
        }
    }
}

#[derive(Clone, Debug)]
pub struct MediaStudioModel {
    pub route_active: bool,
    pub sub_view: StudioSubView,
    pub modality: ModalityTab,
    pub mode: StudioMode,
    pub last_modes: [StudioMode; 3],
    pub drafts: [DraftForm; 3],
    pub open_menu: Option<OpenMenu>,
    pub menu_highlight: usize,
    pub last_close_reason: Option<CloseReason>,
    pub return_focus_to_trigger: bool,
    pub builder_open: bool,
    pub builder_tab: BuilderTab,
    pub builder_lang: GuideLang,
    pub idea: String,
    pub builder_error: Option<String>,
    pub builder_preview: Option<tessari_chat_engine::prompt::PhotoPromptPackage>,
    pub composing: bool,
    pub compose_op_id: u64,
    pub op_counter: u64,
    pub active_op_id: u64,
    pub phase: JobPhase,
    pub active_job_id: Option<String>,
    pub active_batch_seed: u64,
    pub completed_items: u32,
    pub total_items: u32,
    pub progress_step: u32,
    pub progress_total_steps: u32,
    pub stage_label: String,
    pub elapsed_secs: u64,
    pub error_banner: Option<String>,
    pub inline_error: Option<String>,
    pub settings_notice: Option<String>,
    pub notice: Option<String>,
    pub partial_error_count: u32,
    pub last_plan: Option<JobPlanSummary>,
    pub runtime_connected: bool,
    pub host_loading: bool,
    pub resident_models: Vec<String>,
    pub catalog: Vec<CatalogRow>,
    pub selected_family_id: Option<String>,
    pub fit_confirm_open: bool,
    pub confirm_batch_seed: u64,
    pub gallery_items: Vec<GalleryItem>,
    pub gallery_filter: GalleryFilter,
    pub gallery_page: usize,
    pub selected_item_id: Option<String>,
    pub delete_confirm_ids: Vec<String>,
    pub audio_playing_id: Option<String>,
    pub audio_loop: bool,
    pub video_scrub_ms: u32,
    pub download_key: Option<String>,
    pub download_label: String,
}

impl Default for MediaStudioModel {
    fn default() -> Self {
        Self {
            route_active: false,
            sub_view: StudioSubView::Studio,
            modality: ModalityTab::Images,
            mode: StudioMode::CreateImages,
            last_modes: [
                StudioMode::CreateImages,
                StudioMode::CreateVideo,
                StudioMode::TextToSpeech,
            ],
            drafts: [
                DraftForm::default_for_tab(ModalityTab::Images),
                DraftForm::default_for_tab(ModalityTab::Videos),
                DraftForm::default_for_tab(ModalityTab::Audios),
            ],
            open_menu: None,
            menu_highlight: 0,
            last_close_reason: None,
            return_focus_to_trigger: false,
            builder_open: false,
            builder_tab: BuilderTab::LlmCompose,
            builder_lang: GuideLang::En,
            idea: String::new(),
            builder_error: None,
            builder_preview: None,
            composing: false,
            compose_op_id: 0,
            op_counter: 0,
            active_op_id: 0,
            phase: JobPhase::Idle,
            active_job_id: None,
            active_batch_seed: 0,
            completed_items: 0,
            total_items: 0,
            progress_step: 0,
            progress_total_steps: 0,
            stage_label: "Idle".to_string(),
            elapsed_secs: 0,
            error_banner: None,
            inline_error: None,
            settings_notice: None,
            notice: None,
            partial_error_count: 0,
            last_plan: None,
            runtime_connected: true,
            host_loading: false,
            resident_models: Vec::new(),
            catalog: Vec::new(),
            selected_family_id: None,
            fit_confirm_open: false,
            confirm_batch_seed: 0,
            gallery_items: Vec::new(),
            gallery_filter: GalleryFilter::All,
            gallery_page: 0,
            selected_item_id: None,
            delete_confirm_ids: Vec::new(),
            audio_playing_id: None,
            audio_loop: false,
            video_scrub_ms: 0,
            download_key: None,
            download_label: String::new(),
        }
    }
}

impl MediaStudioModel {
    pub fn draft(&self) -> &DraftForm {
        match self.modality {
            ModalityTab::Images => &self.drafts[0],
            ModalityTab::Videos => &self.drafts[1],
            ModalityTab::Audios => &self.drafts[2],
        }
    }
    pub fn draft_mut(&mut self) -> &mut DraftForm {
        match self.modality {
            ModalityTab::Images => &mut self.drafts[0],
            ModalityTab::Videos => &mut self.drafts[1],
            ModalityTab::Audios => &mut self.drafts[2],
        }
    }
    pub fn new_media_open(&self) -> bool {
        self.open_menu == Some(OpenMenu::NewMedia)
    }
    pub fn selected_catalog_row(&self) -> Option<&CatalogRow> {
        self.selected_family_id.as_ref().and_then(|fid| {
            self.catalog
                .iter()
                .find(|r| r.descriptor.family_id.as_str() == fid.as_str())
        })
    }
    pub fn selected_catalog_row_mut(&mut self) -> Option<&mut CatalogRow> {
        let fid = self.selected_family_id.clone()?;
        self.catalog
            .iter_mut()
            .find(|r| r.descriptor.family_id.as_str() == fid.as_str())
    }
    pub fn disabled_reason(&self) -> Option<DisabledReason> {
        super::draft::disabled_reason(self)
    }
    pub fn filtered_gallery_ids(&self, completed_only: bool) -> Vec<String> {
        self.gallery_items
            .iter()
            .filter(|it| {
                (!completed_only || it.is_complete)
                    && match self.gallery_filter {
                        GalleryFilter::All => true,
                        GalleryFilter::Pinned => it.pinned,
                        GalleryFilter::Archived => it.archived,
                    }
            })
            .map(|it| it.id.clone())
            .collect()
    }
}
