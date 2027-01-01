//! Shared test builders for Media Studio pure unit tests (no external crates or live data roots).

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use tessari_chat_engine::catalog::{QuantOption, QuantSourceKind};
use tessari_chat_engine::contract::{
    ControlGroup, ControlSpec, ControlType, Modality, ModelDescriptor, TaskKind,
};
use tessari_chat_engine::fit::{FitLevel, OffloadPolicy};
use tessari_chat_engine::memory::{FitReasonCode, MediaFitVerdict};

use super::effects::MediaEffect;
use super::manifest::GalleryItem;
use super::model::{CatalogRow, MediaStudioModel, ModalityTab};

static DIR_SEQ: AtomicU64 = AtomicU64::new(1);

pub fn simple_controls(keys: &[&str]) -> Vec<ControlSpec> {
    keys.iter()
        .map(|k| ControlSpec {
            key: (*k).to_string(),
            label: (*k).to_string(),
            group: ControlGroup::Prompt,
            control: ControlType::Toggle { default: true },
        })
        .collect()
}

pub fn make_row(
    family: &str,
    modality: Modality,
    tasks: Vec<TaskKind>,
    remote: bool,
    fit: FitLevel,
    controls: Vec<ControlSpec>,
) -> CatalogRow {
    let q = QuantOption {
        id: "q5".to_string(),
        label: "Q5_K_M".to_string(),
        file_name: Some("weights-q5.gguf".to_string()),
        bytes: 4_000_000_000,
        sha256: None,
        download_url: if remote {
            Some("org/repo/weights-q5.gguf".to_string())
        } else {
            None
        },
        source_kind: if remote {
            QuantSourceKind::RemoteDownload
        } else {
            QuantSourceKind::LocalOnly
        },
    };
    let desc = ModelDescriptor {
        family_id: tessari_chat_engine::contract::FamilyId::new(family).expect("valid family id"),
        model_id: format!("{family}-model"),
        display_name: format!("{family} Display"),
        description: "Test model description".to_string(),
        modality,
        tasks,
        slots: Vec::new(),
        rules: Vec::new(),
        controls,
        quants: Vec::new(),
        default_quant_id: Some("q5".to_string()),
        license: "Test License".to_string(),
        attribution: "Test Attribution".to_string(),
        is_community_user_import: false,
    };
    CatalogRow {
        descriptor: desc,
        quants: vec![q],
        quant_idx: 0,
        installed_locally: !remote,
        local_paths: if remote {
            Vec::new()
        } else {
            vec![PathBuf::from(format!("/tmp/{family}-weights.gguf"))]
        },
        fit: MediaFitVerdict {
            level: fit,
            reason_code: FitReasonCode::FitsFully,
            required_bytes: 4_000_000_000,
            budget_bytes: 28_000_000_000,
            policy: OffloadPolicy::FullGpu,
            explanation: "test fit verdict".to_string(),
        },
        host_loadable: true,
    }
}

pub fn ready_model(row: CatalogRow) -> MediaStudioModel {
    let tab = match row.descriptor.modality {
        Modality::Image => ModalityTab::Images,
        Modality::Video => ModalityTab::Videos,
        Modality::Audio => ModalityTab::Audios,
    };
    let fid = row.descriptor.family_id.as_str().to_string();
    let mut m = MediaStudioModel {
        modality: tab,
        mode: tab.default_mode(),
        selected_family_id: Some(fid),
        catalog: vec![row],
        ..Default::default()
    };
    m.draft_mut().prompt = "A lighthouse at dusk".to_string();
    m
}

pub fn temp_dir(tag: &str) -> PathBuf {
    let n = DIR_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("tessari-w010-{tag}-{}-{n}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

pub fn write_sample_artifact(dir: &Path, id: &str) -> GalleryItem {
    let png = dir.join(format!("{id}.png"));
    let thumb = dir.join(format!("{id}.thumb.png"));
    std::fs::write(&png, format!("pixel-bytes-{id}")).expect("write png fixture");
    std::fs::write(&thumb, format!("thumb-bytes-{id}")).expect("write thumb fixture");
    std::fs::write(dir.join(format!("{id}.recipe.json")), b"{}").expect("write recipe fixture");
    std::fs::write(dir.join(format!("{id}.meta.json")), b"{}").expect("write meta fixture");
    let mut item = GalleryItem::new_artifact(id, png, ModalityTab::Images);
    item.thumb_path = Some(thumb);
    item
}

pub fn main_block_text() -> &'static str {
    "Full-body shot, head-to-toe view, off-center subject, 35mm lens.\n\n\
SUBJECT: 24-year-old adult woman with balanced natural jawline and rounded chin.\n\n\
OUTFIT & ACCESSORIES: waist-length wool coat ending at the hip bone.\n\n\
LOCATION & PROPS: sunlit loft apartment with wooden floor and large window.\n\n\
LIGHTING: soft window daylight from the left, gentle warm rim light.\n\n\
STYLE & REALISM: photorealistic editorial photograph, visible fine pores, soft natural skin texture without over-sharpening or speckled artifacts."
}

pub fn valid_package_text() -> String {
    let m = main_block_text();
    format!(
        "1. Tab: Generate\n2. Mode: Фотосессия (разные планы)\n3. Count: 20\n4. Settings: Instagram 4:5 (1024×1280) | Model: Qwen-Image-2.1 Omni Q5_K_M | Turbo: ON (8 steps, CFG 1.0)\n5. MAIN PROMPT\n```\n{m}\n```\n6. SERIES STYLE\n```\nKodak Portra 400, 50mm lens, natural window light\n```\n7. SCENE / EDIT BOXES\n```\n```\n8. NEGATIVE PROMPT: not used — leave the field empty\n9. SERIES ANCHOR\n```\nБез референса (по описанию)\n```\n"
    )
}

use super::messages::MediaMsg;
use super::update::update;

pub fn ready_image(fit: FitLevel) -> MediaStudioModel {
    ready_model(make_row(
        "qwen-image-2.1",
        Modality::Image,
        vec![TaskKind::TextToImage, TaskKind::ImageEdit],
        false,
        fit,
        Vec::new(),
    ))
}

pub fn start_running_job(m: &mut MediaStudioModel) -> u64 {
    update(m, MediaMsg::GeneratePressed);
    m.active_op_id
}

pub fn prepared_compose_model() -> MediaStudioModel {
    let mut m = ready_model(make_row(
        "qwen",
        Modality::Image,
        vec![TaskKind::TextToImage],
        false,
        FitLevel::Good,
        Vec::new(),
    ));
    update(&mut m, MediaMsg::BuilderToggled(true));
    update(&mut m, MediaMsg::PromptEdited("user draft before".into()));
    update(&mut m, MediaMsg::IdeaEdited("portrait in studio".into()));
    m
}

pub fn compose_op_id(fx: &[MediaEffect]) -> u64 {
    fx.iter()
        .find_map(|e| match e {
            MediaEffect::ComposePrompt(c) => Some(c.operation_id),
            _ => None,
        })
        .expect("ComposePrompt effect emitted")
}
