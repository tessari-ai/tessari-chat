//! Typed media section and checkpoint role placement helpers.

use tessari_chat_engine::contract::{ModelDescriptor, TaskKind};
use tessari_chat_types::media_models::{MediaModelRole, MediaModelSection};

use super::model::{CatalogRow, ModalityTab, NewMediaItem, StudioMode};

/// Primary checkpoint roles in deterministic display order inside each media section.
pub const CHECKPOINT_ROLES: [MediaModelRole; 4] = [
    MediaModelRole::DiffusionModel,
    MediaModelRole::SpeechWeights,
    MediaModelRole::MusicCheckpoint,
    MediaModelRole::SfxCheckpoint,
];

/// Maps a generation task to its owning `MediaModelSection`.
pub fn section_for_task(task: TaskKind) -> MediaModelSection {
    match task {
        TaskKind::TextToImage
        | TaskKind::ImageEdit
        | TaskKind::ImageReference
        | TaskKind::ImageTransform => MediaModelSection::Photo,
        TaskKind::TextToVideo | TaskKind::VideoEdit => MediaModelSection::Video,
        TaskKind::TextToSpeech | TaskKind::VoiceClone | TaskKind::VoiceDesign => {
            MediaModelSection::Speech
        }
        TaskKind::TextToMusic | TaskKind::SoundEffect => MediaModelSection::Audio,
    }
}

/// Maps a generation task to its primary checkpoint `MediaModelRole`.
pub fn checkpoint_role_for_task(task: TaskKind) -> MediaModelRole {
    match task {
        TaskKind::TextToSpeech | TaskKind::VoiceClone | TaskKind::VoiceDesign => {
            MediaModelRole::SpeechWeights
        }
        TaskKind::TextToMusic => MediaModelRole::MusicCheckpoint,
        TaskKind::SoundEffect => MediaModelRole::SfxCheckpoint,
        TaskKind::TextToImage
        | TaskKind::ImageEdit
        | TaskKind::ImageReference
        | TaskKind::ImageTransform
        | TaskKind::TextToVideo
        | TaskKind::VideoEdit => MediaModelRole::DiffusionModel,
    }
}

/// Typed section of a `StudioMode` via its canonical task kind.
pub fn section_for_mode(mode: StudioMode) -> MediaModelSection {
    section_for_task(mode.task_kind())
}

/// Primary checkpoint role of a `StudioMode` via its canonical task kind.
pub fn checkpoint_role_for_mode(mode: StudioMode) -> MediaModelRole {
    checkpoint_role_for_task(mode.task_kind())
}

/// Typed `(section, checkpoint role)` placement of a `StudioMode`.
pub fn typed_placement_for_mode(mode: StudioMode) -> (MediaModelSection, MediaModelRole) {
    (section_for_mode(mode), checkpoint_role_for_mode(mode))
}

/// Typed `(section, checkpoint role)` placement of a `New media` menu item.
pub fn placement_for_new_media_item(item: NewMediaItem) -> (MediaModelSection, MediaModelRole) {
    typed_placement_for_mode(item.target_mode())
}

/// Typed placement of a `ModelDescriptor` (`None` iff its task list is empty).
pub fn descriptor_typed_placement(
    desc: &ModelDescriptor,
) -> Option<(MediaModelSection, MediaModelRole)> {
    let task = *desc.tasks.first()?;
    Some((section_for_task(task), checkpoint_role_for_task(task)))
}

/// Static semantic group selector for a media section group container (zero string leaks).
pub fn section_group_selector(section: MediaModelSection) -> &'static str {
    match section {
        MediaModelSection::Photo => "media-section-group-photo",
        MediaModelSection::Video => "media-section-group-video",
        MediaModelSection::Audio => "media-section-group-audio",
        MediaModelSection::Speech => "media-section-group-speech",
        MediaModelSection::Other => "media-section-group-other",
    }
}

fn tab_sections(tab: ModalityTab) -> &'static [MediaModelSection] {
    match tab {
        ModalityTab::Images => &[MediaModelSection::Photo],
        ModalityTab::Videos => &[MediaModelSection::Video],
        ModalityTab::Audios => &[MediaModelSection::Audio, MediaModelSection::Speech],
    }
}

/// Section order for `tab` with the current `mode`'s section first, then canonical section order.
pub fn section_order(tab: ModalityTab, mode: StudioMode) -> Vec<MediaModelSection> {
    let mut order = Vec::new();
    let current = section_for_mode(mode);
    let allowed = tab_sections(tab);
    if allowed.contains(&current) {
        order.push(current);
    }
    for section in MediaModelSection::all() {
        if allowed.contains(&section) && !order.contains(&section) {
            order.push(section);
        }
    }
    order
}

/// Groups catalog row indices into non-empty `(section, (checkpoint role, row indices))` groups.
pub type CatalogSectionGroup = (MediaModelSection, Vec<(MediaModelRole, Vec<usize>)>);

pub fn catalog_sections(
    rows: &[CatalogRow],
    tab: ModalityTab,
    mode: StudioMode,
) -> Vec<CatalogSectionGroup> {
    let mut out = Vec::new();
    for section in section_order(tab, mode) {
        let mut role_groups = Vec::new();
        for role in CHECKPOINT_ROLES {
            let idxs: Vec<usize> = rows
                .iter()
                .enumerate()
                .filter(|(_, row)| {
                    descriptor_typed_placement(&row.descriptor) == Some((section, role))
                })
                .map(|(i, _)| i)
                .collect();
            if !idxs.is_empty() {
                role_groups.push((role, idxs));
            }
        }
        if !role_groups.is_empty() {
            out.push((section, role_groups));
        }
    }
    out
}
