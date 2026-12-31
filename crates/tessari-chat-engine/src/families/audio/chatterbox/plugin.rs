//! `FamilyPlugin` and `ModelInstance` adapter plus declarative `ControlSpec` list for Chatterbox TTS.

use std::path::PathBuf;

use crate::contract::{
    validate_files_for_slots, Artifact, ArtifactKind, FamilyId, JobRequest, MediaMeta,
    ModelDescriptor, ModelFileSpec, RunOutcome, RuntimeCapabilities, SlotRequirementRule, TaskKind,
};
use crate::error::{Error, Result};
use crate::progress::ProgressSink;
use crate::registry::{FamilyPlugin, LoadContext, ModelInstance};

pub use super::controls::chatterbox_control_specs;
use super::controls::chatterbox_slots;
use super::pipeline::{ChatterboxPaths, ChatterboxTtsEngine};
use super::request::TtsRequest;

/// Stable family identifier for Chatterbox Multilingual TTS.
pub const CHATTERBOX_FAMILY_ID: &str = "chatterbox-mtl";

/// Maps four model weight file slots (`t3`, `s3gen`, `ve`, `conds`) to `ChatterboxPaths` without file I/O.
pub fn model_paths_from_files(files: &[ModelFileSpec]) -> Result<ChatterboxPaths> {
    let slots = chatterbox_slots();
    validate_files_for_slots(&slots, files)?;
    let mut t3: Option<PathBuf> = None;
    let mut s3gen: Option<PathBuf> = None;
    let mut ve: Option<PathBuf> = None;
    let mut conds: Option<PathBuf> = None;
    for f in files {
        match f.slot_key.as_str() {
            "t3" => t3 = Some(f.path.clone()),
            "s3gen" => s3gen = Some(f.path.clone()),
            "ve" => ve = Some(f.path.clone()),
            "conds" => conds = Some(f.path.clone()),
            _ => {}
        }
    }
    let t3_safetensors = t3.ok_or_else(|| Error::WeightsNotFound {
        name: "t3 slot".to_string(),
    })?;
    let tok_dir = t3_safetensors
        .parent()
        .map(|p| p.to_path_buf())
        .unwrap_or_default();
    Ok(ChatterboxPaths {
        t3_safetensors,
        s3gen_pt: s3gen.ok_or_else(|| Error::WeightsNotFound {
            name: "s3gen slot".into(),
        })?,
        ve_pt: ve.ok_or_else(|| Error::WeightsNotFound {
            name: "ve slot".into(),
        })?,
        conds_pt: conds.ok_or_else(|| Error::WeightsNotFound {
            name: "conds slot".into(),
        })?,
        tokenizer_json: tok_dir.join("grapheme_mtl_merged_expanded_v1.json"),
    })
}

/// Built-in plugin descriptor and lazy loader for Chatterbox Multilingual TTS.
#[derive(Debug)]
pub struct ChatterboxFamilyPlugin {
    pub(crate) desc: ModelDescriptor,
}

impl ChatterboxFamilyPlugin {
    /// Constructs plugin with validated `ModelDescriptor` (touches no tensor weights).
    pub fn new() -> Result<Self> {
        let tasks = vec![TaskKind::TextToSpeech];
        let rules = tasks
            .iter()
            .map(|&task| SlotRequirementRule {
                task,
                required_slots: vec![
                    "t3".to_string(),
                    "s3gen".to_string(),
                    "ve".to_string(),
                    "conds".to_string(),
                ],
            })
            .collect();
        let desc = ModelDescriptor {
            family_id: FamilyId::new(CHATTERBOX_FAMILY_ID)?,
            model_id: "chatterbox-multilingual".to_string(),
            display_name: "Chatterbox Multilingual TTS".to_string(),
            description: "Native Rust Chatterbox multilingual TTS with consent-gated voice cloning"
                .to_string(),
            modality: crate::contract::Modality::Audio,
            tasks,
            slots: chatterbox_slots(),
            rules,
            controls: chatterbox_control_specs(),
            quants: Vec::new(),
            default_quant_id: None,
            license: "Code MIT; weights ResembleAI terms (user-supplied local weights)".to_string(),
            attribution: "Resemble AI Chatterbox Multilingual".to_string(),
            is_community_user_import: false,
        };
        desc.validate()?;
        Ok(Self { desc })
    }
}

impl FamilyPlugin for ChatterboxFamilyPlugin {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.desc
    }

    fn load(&self, files: &[ModelFileSpec], ctx: &LoadContext) -> Result<Box<dyn ModelInstance>> {
        let paths = model_paths_from_files(files)?;
        Ok(Box::new(ChatterboxInstance {
            id: self.desc.family_id.clone(),
            caps: RuntimeCapabilities {
                available_tasks: self.desc.tasks.clone(),
                max_batch: 1,
                supports_cancel: true,
            },
            paths,
            device: ctx.device.clone(),
            engine: None,
            output_dir: std::env::temp_dir().join("tessari-chatterbox-instance"),
        }))
    }
}

/// Loaded Chatterbox instance handle with lazy `ChatterboxTtsEngine` initialization on valid runs.
#[derive(Debug)]
pub struct ChatterboxInstance {
    pub(crate) id: FamilyId,
    pub(crate) caps: RuntimeCapabilities,
    pub(crate) paths: ChatterboxPaths,
    pub(crate) device: candle_core::Device,
    pub(crate) engine: Option<ChatterboxTtsEngine>,
    pub(crate) output_dir: PathBuf,
}

impl ChatterboxInstance {
    /// Sets directory where instance `run` saves WAV and sidecar artifacts.
    pub fn set_output_dir(&mut self, dir: PathBuf) {
        self.output_dir = dir;
    }
}

impl ModelInstance for ChatterboxInstance {
    fn family_id(&self) -> &FamilyId {
        &self.id
    }

    fn capabilities(&self) -> &RuntimeCapabilities {
        &self.caps
    }

    fn resident_bytes(&self) -> u64 {
        self.engine.as_ref().map_or(0, |e| e.resident_bytes())
    }

    fn run(
        &mut self,
        request: &JobRequest,
        cancel: &crate::cancel::CancelToken,
        progress: &mut dyn ProgressSink,
    ) -> Result<RunOutcome> {
        self.validate_runtime_request(request)?;
        cancel.check()?;
        if request.task != TaskKind::TextToSpeech {
            return Err(Error::validation(
                "voice cloning via instance requires explicit consent via ChatterboxTtsEngine TtsRequest",
            ));
        }
        let sp = match &request.payload {
            crate::contract::JobPayload::Speech(s) => s,
            _ => {
                return Err(Error::validation(
                    "Chatterbox TextToSpeech requires Speech job payload",
                ));
            }
        };
        let seed = sp.seed.resolve_batch_seed()?;
        let mut req = TtsRequest::from_speech_params(sp);
        req.speech.seed = crate::job::SeedSpec::Fixed(seed);
        if self.engine.is_none() {
            let mut eng = ChatterboxTtsEngine::load(&self.paths, Some(self.device.clone()))?;
            eng.set_output_dir(self.output_dir.clone());
            self.engine = Some(eng);
        }
        let eng = self
            .engine
            .as_mut()
            .ok_or_else(|| Error::conflict("chatterbox engine missing after load"))?;
        let art = eng.generate(&req, cancel, progress)?;
        let duration_ms =
            num_traits::ToPrimitive::to_u64(&(art.duration_sec * 1000.0).round()).unwrap_or(0);
        let samples = num_traits::ToPrimitive::to_u64(
            &(art.duration_sec * f64::from(art.sample_rate)).round(),
        )
        .unwrap_or(0);
        Ok(RunOutcome::Completed {
            artifacts: vec![Artifact {
                id: uuid::Uuid::new_v4().simple().to_string(),
                kind: ArtifactKind::Audio,
                path: art.path,
                thumb_path: None,
                recipe_path: art.sidecar_path,
                batch_seed: seed,
                item_seed: seed,
                duration_ms,
                sha256: art.sha256,
                meta: MediaMeta::Audio {
                    sample_rate: art.sample_rate,
                    channels: art.channels,
                    samples,
                },
            }],
        })
    }
}
