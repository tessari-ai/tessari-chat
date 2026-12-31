//! `FamilyPlugin` and `ModelInstance` adapter for Qwen-Image-2.1 photo family.

use std::path::{Path, PathBuf};

use crate::contract::{
    validate_files_for_slots, FamilyId, JobRequest, Modality, ModelDescriptor, ModelFileSpec,
    RunOutcome, RuntimeCapabilities, SlotRequirementRule, TaskKind, WeightFormat, WeightRole,
    WeightSlotSpec,
};
use crate::error::{Error, Result};
use crate::progress::ProgressSink;
use crate::registry::{FamilyPlugin, LoadContext, ModelInstance};

use super::catalog::QWEN21_FAMILY_ID;
use super::paths::{default_tokenizer_json, Qwen21ModelPaths};
use super::pipeline::{Qwen21EngineConfig, Qwen21PhotoEngine};

pub(crate) use super::job_map::{photo_plan_from_job_request, series_outcome_to_run_outcome};

/// Built-in plugin descriptor and loader for Qwen-Image-2.1 image family.
pub struct Qwen21FamilyPlugin {
    desc: ModelDescriptor,
}

fn qwen21_slots() -> Vec<WeightSlotSpec> {
    vec![
        WeightSlotSpec::new("dit", WeightRole::Denoiser, true, vec![WeightFormat::Gguf]),
        WeightSlotSpec::new(
            "text_encoder",
            WeightRole::TextEncoder,
            true,
            vec![WeightFormat::Safetensors],
        ),
        WeightSlotSpec::new(
            "vae",
            WeightRole::Vae,
            true,
            vec![WeightFormat::Safetensors],
        ),
        WeightSlotSpec::new(
            "lora",
            WeightRole::LoraAdapter,
            false,
            vec![WeightFormat::Safetensors],
        )
        .with_file_bounds(0, 8),
    ]
}

impl Qwen21FamilyPlugin {
    /// Construct plugin with a validated `ModelDescriptor` (no tensor weights touched).
    pub fn new() -> Result<Self> {
        let tasks = vec![
            TaskKind::TextToImage,
            TaskKind::ImageEdit,
            TaskKind::ImageReference,
        ];
        let rules = tasks
            .iter()
            .map(|&task| SlotRequirementRule {
                task,
                required_slots: vec![
                    "dit".to_string(),
                    "text_encoder".to_string(),
                    "vae".to_string(),
                ],
            })
            .collect();
        let desc = ModelDescriptor {
            family_id: FamilyId::new(QWEN21_FAMILY_ID)?,
            model_id: "qwen-image-2.1-photo".to_string(),
            display_name: "Qwen-Image 2.1 (Photo)".to_string(),
            description: "Qwen-Image-2.1 native photo generation, reference and edit".to_string(),
            modality: Modality::Image,
            tasks,
            slots: qwen21_slots(),
            rules,
            controls: Vec::new(),
            quants: Vec::new(),
            default_quant_id: None,
            license: "Apache-2.0".to_string(),
            attribution: "Qwen-Image-2.1 checkpoint".to_string(),
            is_community_user_import: false,
        };
        desc.validate()?;
        Ok(Self { desc })
    }
}

/// Validate a `ModelFileSpec` bundle and map component roles to `Qwen21ModelPaths`.
pub fn model_paths_from_files(files: &[ModelFileSpec]) -> Result<Qwen21ModelPaths> {
    let slots = qwen21_slots();
    validate_files_for_slots(&slots, files)?;
    let mut dit: Option<PathBuf> = None;
    let mut te: Option<PathBuf> = None;
    let mut vae: Option<PathBuf> = None;
    let mut lora_dir: Option<PathBuf> = None;
    for f in files {
        let role = slots.iter().find(|s| s.key == f.slot_key).map(|s| s.role);
        match role {
            Some(WeightRole::Denoiser) => dit = Some(f.path.clone()),
            Some(WeightRole::TextEncoder) => te = Some(f.path.clone()),
            Some(WeightRole::Vae) => vae = Some(f.path.clone()),
            Some(WeightRole::LoraAdapter) => {
                lora_dir = f.path.parent().map(|p| p.to_path_buf());
            }
            _ => {}
        }
    }
    let te_safetensors = te.ok_or_else(|| Error::WeightsNotFound {
        name: "text_encoder slot".to_string(),
    })?;
    let root_hint = match te_safetensors.parent() {
        Some(p) => p,
        None => Path::new(""),
    };
    let tokenizer_json = default_tokenizer_json(root_hint);
    Ok(Qwen21ModelPaths {
        dit_gguf: dit.ok_or_else(|| Error::WeightsNotFound {
            name: "dit slot".to_string(),
        })?,
        te_safetensors,
        vae_safetensors: vae.ok_or_else(|| Error::WeightsNotFound {
            name: "vae slot".to_string(),
        })?,
        tokenizer_json,
        loras_dir_hint: lora_dir,
    })
}

impl FamilyPlugin for Qwen21FamilyPlugin {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.desc
    }

    fn load(&self, files: &[ModelFileSpec], ctx: &LoadContext) -> Result<Box<dyn ModelInstance>> {
        let paths = model_paths_from_files(files)?;
        Ok(Box::new(Qwen21Instance {
            id: self.desc.family_id.clone(),
            caps: RuntimeCapabilities {
                available_tasks: self.desc.tasks.clone(),
                max_batch: 1,
                supports_cancel: true,
            },
            paths,
            device: ctx.device.clone(),
            engine: None,
            output_dir: std::env::temp_dir().join("tessari-qwen21-instance"),
        }))
    }
}

/// Loaded Qwen-Image-2.1 instance handle (lazy `Qwen21PhotoEngine` creation on first valid run).
pub struct Qwen21Instance {
    id: FamilyId,
    caps: RuntimeCapabilities,
    paths: Qwen21ModelPaths,
    device: candle_core::Device,
    engine: Option<Qwen21PhotoEngine>,
    output_dir: PathBuf,
}

impl Qwen21Instance {
    /// Validated component paths mapped from `ModelFileSpec` slots/roles.
    pub fn paths(&self) -> &Qwen21ModelPaths {
        &self.paths
    }

    /// Set directory where generated PNG outputs of `run` are saved.
    pub fn set_output_dir(&mut self, dir: PathBuf) {
        self.output_dir = dir;
    }
}

impl ModelInstance for Qwen21Instance {
    fn family_id(&self) -> &FamilyId {
        &self.id
    }

    fn capabilities(&self) -> &RuntimeCapabilities {
        &self.caps
    }

    fn resident_bytes(&self) -> u64 {
        self.engine
            .as_ref()
            .map(|e| e.resident_bytes())
            .unwrap_or(0)
    }

    fn run(
        &mut self,
        request: &JobRequest,
        cancel: &crate::CancelToken,
        progress: &mut dyn ProgressSink,
    ) -> Result<RunOutcome> {
        self.validate_runtime_request(request)?;
        cancel.check()?;
        if request.task != TaskKind::TextToImage {
            return Err(Error::validation(
                "edit/reference tasks require explicit reference image paths via Qwen21PhotoEngine::render_series",
            ));
        }
        let plan = photo_plan_from_job_request(request, &self.output_dir)?;
        if self.engine.is_none() {
            let cfg = Qwen21EngineConfig {
                device: Some(self.device.clone()),
                ..Qwen21EngineConfig::default()
            };
            self.engine = Some(Qwen21PhotoEngine::load(&self.paths, cfg)?);
        }
        let mut eng = self
            .engine
            .take()
            .ok_or_else(|| Error::conflict("engine missing after load"))?;
        let res = eng.render_series(plan, cancel, progress);
        self.engine = Some(eng);
        let outcome = res?;
        series_outcome_to_run_outcome(&outcome)
    }
}
