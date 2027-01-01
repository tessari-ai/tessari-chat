//! Lazy ModelInstance and job-request mapper for Qwen3-TTS family.

use std::path::PathBuf;

use candle_core::Device;
use num_traits::ToPrimitive;

use crate::cancel::CancelToken;
use crate::contract::{
    Artifact, ArtifactKind, FamilyId, JobPayload, JobRequest, MediaMeta, RunOutcome,
    RuntimeCapabilities, TaskKind,
};
use crate::error::{Error, Result};
use crate::job::SeedSpec;
use crate::progress::ProgressSink;
use crate::registry::ModelInstance;

use super::config::{TtsModelType, DEFAULT_SPEAKER_LABEL};
use super::descriptor::{
    normalize_speaker, qwen3_base_descriptor, qwen3_customvoice_descriptor,
    qwen3_voicedesign_descriptor,
};
use super::pipeline::{Qwen3TtsEngine, Qwen3TtsModelInfo, Qwen3TtsPaths};
use super::request::Qwen3TtsRequest;
use super::sidecar::sha256_file_hex;

/// Lazy `ModelInstance` handle for Qwen3-TTS jobs backed by `Qwen3TtsEngine`.
pub struct Qwen3Instance {
    pub(crate) id: FamilyId,
    pub(crate) caps: RuntimeCapabilities,
    pub(crate) gguf_path: PathBuf,
    pub(crate) variant: TtsModelType,
    pub(crate) device: Device,
    pub(crate) resident: u64,
    pub(crate) output_dir: PathBuf,
    pub(crate) engine: Option<Qwen3TtsEngine>,
}

impl Qwen3Instance {
    /// Constructs an unloaded lazy instance handle that touches weights only after preflight validation succeeds.
    pub fn new_lazy(
        id: FamilyId,
        caps: RuntimeCapabilities,
        gguf_path: PathBuf,
        variant: TtsModelType,
        device: Device,
    ) -> Self {
        Self {
            id,
            caps,
            gguf_path,
            variant,
            device,
            resident: 0,
            output_dir: std::env::temp_dir().join("tessari-qwen3-instance"),
            engine: None,
        }
    }

    /// Sets the directory into which generated WAV and sidecar files are committed.
    pub fn set_output_dir(&mut self, dir: PathBuf) {
        self.output_dir = dir.clone();
        if let Some(eng) = self.engine.as_mut() {
            eng.set_output_dir(dir);
        }
    }

    /// Returns true while no model weights have been loaded into memory.
    pub fn engine_not_loaded(&self) -> bool {
        self.engine.is_none()
    }

    fn descriptor(&self) -> Result<crate::contract::ModelDescriptor> {
        match self.variant {
            TtsModelType::CustomVoice => Ok(qwen3_customvoice_descriptor()?),
            TtsModelType::Base => Ok(qwen3_base_descriptor()?),
            TtsModelType::VoiceDesign => Ok(qwen3_voicedesign_descriptor()?),
        }
    }
}

/// Maps and validates a text speech `JobRequest` into a `Qwen3TtsRequest` (refuses clone tasks and non-Speech payloads).
pub fn qwen3_request_from_job(job: &JobRequest) -> Result<Qwen3TtsRequest> {
    if !matches!(job.task, TaskKind::TextToSpeech | TaskKind::VoiceDesign) {
        return Err(Error::validation(format!(
            "job task {} unsupported by Qwen3 TTS text synthesis mapper",
            job.task.code()
        )));
    }
    let sp = match &job.payload {
        JobPayload::Speech(s) => s,
        _ => return Err(Error::validation("Qwen3 TTS job requires a Speech payload")),
    };
    sp.validate()?;
    let speaker = match &sp.voice {
        Some(v) if !v.trim().is_empty() => Some(normalize_speaker(v)?),
        _ => None,
    };
    let language = if sp.language.trim().is_empty() {
        "auto".to_string()
    } else {
        sp.language.clone()
    };
    let instruct = sp.style_instruct.clone().filter(|s| !s.trim().is_empty());
    let temperature = if sp.temperature.is_finite() && sp.temperature > 0.0 {
        sp.temperature.to_f32().unwrap_or(0.9)
    } else {
        0.9
    };
    let sampling = crate::families::audio::qwen3_tts::SamplingParams {
        temperature,
        ..crate::families::audio::qwen3_tts::SamplingParams::default()
    };
    Ok(Qwen3TtsRequest {
        text: sp.text.clone(),
        language,
        speaker,
        instruct,
        seed: sp.seed,
        sampling,
        ..Qwen3TtsRequest::default()
    })
}

impl ModelInstance for Qwen3Instance {
    fn family_id(&self) -> &FamilyId {
        &self.id
    }

    fn capabilities(&self) -> &RuntimeCapabilities {
        &self.caps
    }

    fn resident_bytes(&self) -> u64 {
        self.resident
    }

    fn validate_runtime_request(&self, request: &JobRequest) -> Result<()> {
        if request.family_id != self.id {
            return Err(Error::validation(
                "job family_id does not match Qwen3 instance",
            ));
        }
        if !self.caps.available_tasks.contains(&request.task) {
            return Err(Error::Unsupported {
                feature: format!(
                    "task {} not supported by Qwen3 instance",
                    request.task.code()
                ),
            });
        }
        let _ = qwen3_request_from_job(request)?;
        Ok(())
    }

    fn run(
        &mut self,
        request: &JobRequest,
        cancel: &CancelToken,
        progress: &mut dyn ProgressSink,
    ) -> Result<RunOutcome> {
        self.validate_runtime_request(request)?;
        cancel.check()?;
        let mut req = qwen3_request_from_job(request)?;
        if self.variant == TtsModelType::CustomVoice && req.speaker.is_none() {
            req.speaker = Some(DEFAULT_SPEAKER_LABEL.to_string());
        }
        let seed = req.seed.resolve_batch_seed()?;
        req.seed = SeedSpec::Fixed(seed);

        if self.engine.is_none() {
            let desc = self.descriptor()?;
            let weights_sha256 = sha256_file_hex(&self.gguf_path)?;
            let info = Qwen3TtsModelInfo {
                variant: self.variant,
                model_name: desc.display_name.clone(),
                source_repo: "audio-cpp/audio.cpp-gguf".to_string(),
                source_url: "https://huggingface.co/audio-cpp/audio.cpp-gguf".to_string(),
                weights_sha256,
                attribution: desc.attribution.clone(),
                licence: desc.license.clone(),
            };
            let paths = Qwen3TtsPaths {
                model_gguf: self.gguf_path.clone(),
            };
            let eng = Qwen3TtsEngine::new(
                paths,
                info,
                self.output_dir.clone(),
                Some(self.device.clone()),
            )?;
            self.engine = Some(eng);
            self.resident = std::fs::metadata(&self.gguf_path)
                .map(|m| m.len())
                .unwrap_or(0);
        }
        let eng = self
            .engine
            .as_mut()
            .ok_or_else(|| Error::conflict("qwen3 engine missing after lazy init"))?;
        let art = eng.generate_qwen3(&req, cancel, progress)?;
        let duration_ms = (art.duration_sec * 1000.0).round().to_u64().unwrap_or(0);
        let samples = (art.duration_sec * f64::from(art.sample_rate))
            .round()
            .to_u64()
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
