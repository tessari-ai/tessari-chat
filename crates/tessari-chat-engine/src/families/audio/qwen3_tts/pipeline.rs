//! Lazy phase-unload Qwen3-TTS engine and common speech backend adapter.

use std::path::PathBuf;

use candle_core::Device;
use num_traits::ToPrimitive;

use crate::cancel::CancelToken;
use crate::error::{Error, Result};
use crate::families::audio::chatterbox::pipeline::TtsBackend;
use crate::families::audio::chatterbox::request::TtsRequest;
use crate::families::audio::chatterbox::sidecar::AudioArtifact;
use crate::families::audio::wav_io::MAX_AUDIO_FILE_BYTES;
use crate::progress::{ProgressSink, ProgressSnapshot, Stage};
use crate::weights::gguf::PackedGguf;

use super::condition::canonical_speaker;
use super::config::{TtsModelType, DEFAULT_SPEAKER_LABEL};
pub use super::request::Qwen3TtsRequest;
use super::runtime::{Qwen3PhaseStats, Qwen3RunOutcome};
use super::sampling::SamplingParams;
use super::sidecar::{commit_wav_and_sidecar, sha256_file_hex, OutputMeta};

#[derive(Clone, Debug)]
pub struct Qwen3TtsPaths {
    pub model_gguf: PathBuf,
}

#[derive(Clone, Debug)]
pub struct Qwen3TtsModelInfo {
    pub variant: TtsModelType,
    pub model_name: String,
    pub source_repo: String,
    pub source_url: String,
    pub weights_sha256: String,
    pub attribution: String,
    pub licence: String,
}

type FakeFn = dyn FnMut(&Qwen3TtsRequest, &CancelToken, &mut dyn ProgressSink) -> Result<(Vec<f32>, u32)>
    + Send;

pub struct Qwen3TtsEngine {
    paths: Qwen3TtsPaths,
    info: Qwen3TtsModelInfo,
    output_dir: PathBuf,
    device: Device,
    pub last_phase_stats: Qwen3PhaseStats,
    packed_cache: Option<PackedGguf>,
    fake: Option<Box<FakeFn>>,
}

impl Qwen3TtsEngine {
    pub fn new(
        paths: Qwen3TtsPaths,
        info: Qwen3TtsModelInfo,
        output_dir: PathBuf,
        device: Option<Device>,
    ) -> Result<Self> {
        let dev = device.unwrap_or_else(|| crate::metal_device(0).unwrap_or(Device::Cpu));
        Ok(Self {
            paths,
            info,
            output_dir,
            device: dev,
            last_phase_stats: Qwen3PhaseStats::default(),
            packed_cache: None,
            fake: None,
        })
    }

    #[cfg(test)]
    pub(crate) fn new_with_fake<F>(
        paths: Qwen3TtsPaths,
        info: Qwen3TtsModelInfo,
        output_dir: PathBuf,
        fake: F,
    ) -> Self
    where
        F: FnMut(&Qwen3TtsRequest, &CancelToken, &mut dyn ProgressSink) -> Result<(Vec<f32>, u32)>
            + Send
            + 'static,
    {
        Self {
            paths,
            info,
            output_dir,
            device: Device::Cpu,
            last_phase_stats: Qwen3PhaseStats::default(),
            packed_cache: None,
            fake: Some(Box::new(fake)),
        }
    }

    pub fn set_output_dir(&mut self, dir: PathBuf) {
        self.output_dir = dir;
    }

    pub fn validate_request(&self, req: &Qwen3TtsRequest) -> Result<()> {
        req.validate_for_variant(self.info.variant)?;
        if self.fake.is_none() && !self.paths.model_gguf.is_file() {
            return Err(Error::WeightsNotFound {
                name: self.paths.model_gguf.display().to_string(),
            });
        }
        if self.output_dir.exists() && !self.output_dir.is_dir() {
            return Err(Error::validation(
                "output_dir exists and is not a directory",
            ));
        }
        Ok(())
    }

    pub fn generate_qwen3(
        &mut self,
        req: &Qwen3TtsRequest,
        cancel: &CancelToken,
        progress: &mut dyn ProgressSink,
    ) -> Result<AudioArtifact> {
        cancel.check()?;
        self.validate_request(req)?;
        cancel.check()?;
        let seed = req.seed.resolve_batch_seed()?;
        let voice_ref_sha256 = match (&self.info.variant, &req.voice_ref) {
            (TtsModelType::Base, Some(p)) => {
                if std::fs::metadata(p)?.len() > MAX_AUDIO_FILE_BYTES {
                    return Err(Error::validation("reference audio exceeds size cap"));
                }
                Some(sha256_file_hex(p)?)
            }
            _ => None,
        };
        progress.report(ProgressSnapshot::indeterminate(
            Stage::PlanningCodes,
            "qwen3-tts planning speech codes",
        ));
        cancel.check()?;
        let (wav, sr, language_used) = if let Some(fake) = self.fake.as_mut() {
            let (w, sr) = fake(req, cancel, progress)?;
            self.last_phase_stats = Qwen3PhaseStats::default();
            (w, sr, req.language.clone())
        } else {
            if self.packed_cache.is_none() {
                self.packed_cache = Some(PackedGguf::open(&self.paths.model_gguf)?);
            }
            let out: Qwen3RunOutcome = {
                let packed_ref = self
                    .packed_cache
                    .as_ref()
                    .ok_or_else(|| Error::validation("packed header cache missing after init"))?;
                super::runtime::run_real_waveform(packed_ref, req, &self.device, cancel, progress)?
            };
            self.last_phase_stats = out.stats;
            (out.samples, out.sample_rate, out.language)
        };
        cancel.check()?;
        let voice = match self.info.variant {
            TtsModelType::CustomVoice => {
                canonical_speaker(req.speaker.as_deref().unwrap_or(DEFAULT_SPEAKER_LABEL))?
            }
            TtsModelType::Base => "x_vector_clone".to_string(),
            TtsModelType::VoiceDesign => "voice_design".to_string(),
        };
        let variant_tag = match self.info.variant {
            TtsModelType::CustomVoice => "custom_voice",
            TtsModelType::Base => "base",
            TtsModelType::VoiceDesign => "voice_design",
        };
        let meta = OutputMeta {
            voice,
            instruct: req.instruct.clone(),
            language: language_used,
            seed,
            model: self.info.model_name.clone(),
            variant: variant_tag.to_string(),
            source_repo: self.info.source_repo.clone(),
            source_url: self.info.source_url.clone(),
            weights_sha256: self.info.weights_sha256.clone(),
            attribution: self.info.attribution.clone(),
            licence: self.info.licence.clone(),
            consent_confirmed: req.consent_confirmed,
            voice_ref_sha256,
        };
        let stem = uuid::Uuid::new_v4().simple().to_string();
        commit_wav_and_sidecar(&self.output_dir, &stem, &wav, sr, &meta, cancel)
    }
}

fn f32_of(v: f64) -> Result<f32> {
    v.to_f32()
        .ok_or_else(|| Error::validation("f64 to f32 conversion failed"))
}

fn request_from_common(req: &TtsRequest, variant: TtsModelType) -> Result<Qwen3TtsRequest> {
    let base = Qwen3TtsRequest::default();
    let temp = f32_of(req.speech.temperature)?;
    let max_tokens = match req.max_new_tokens {
        Some(n) => {
            usize::try_from(n).map_err(|_| Error::validation("max_new_tokens usize overflow"))?
        }
        None => base.max_new_tokens,
    };
    let sampling = SamplingParams {
        temperature: temp,
        top_p: f32_of(req.top_p)?,
        repetition_penalty: f32_of(req.repetition_penalty)?,
        ..base.sampling
    };
    let (speaker, voice_ref) = match variant {
        TtsModelType::CustomVoice => {
            let sp = match req.speech.voice.as_deref() {
                None | Some("default") => DEFAULT_SPEAKER_LABEL.to_string(),
                Some(s) => s.to_string(),
            };
            (Some(sp), None)
        }
        TtsModelType::Base => (None, req.ref_audio.clone()),
        TtsModelType::VoiceDesign => (None, None),
    };
    Ok(Qwen3TtsRequest {
        text: req.speech.text.clone(),
        language: req.speech.language.clone(),
        speaker,
        instruct: req.speech.style_instruct.clone(),
        voice_ref,
        consent_confirmed: req.consent_confirmed,
        seed: req.speech.seed,
        sampling,
        max_new_tokens: max_tokens,
        ..base
    })
}

impl TtsBackend for Qwen3TtsEngine {
    fn generate(
        &mut self,
        req: &TtsRequest,
        cancel: &CancelToken,
        progress: &mut dyn ProgressSink,
    ) -> Result<AudioArtifact> {
        let q = request_from_common(req, self.info.variant)?;
        self.generate_qwen3(&q, cancel, progress)
    }
}
