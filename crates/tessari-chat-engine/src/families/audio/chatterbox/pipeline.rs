//! Chatterbox TTS pipeline (`ChatterboxTtsEngine`), local weight paths and progress/cancellation stages.

use std::path::{Path, PathBuf};

use candle_core::{Device, Tensor};
use num_traits::ToPrimitive;

use super::camp::CampPlus;
use super::conds::DefaultConditionals;
use super::request::TtsRequest;
use super::s3gen::FlowModel;
use super::s3tok::S3TokenizerModel;
use super::sidecar::{write_audio_outputs, AudioArtifact, SidecarRecord};
use super::t3::sampling::SamplingParams;
use super::t3::{T3Talker, T3TalkerParams};
use super::tokenizer::MtlTokenizer;
use super::ve::VoiceEncoder;
use super::vocoder::HiftVocoder;
use crate::cancel::CancelToken;
use crate::error::{Error, Result};
use crate::progress::{ProgressSink, ProgressSnapshot, Stage};

pub use super::paths::ChatterboxPaths;

/// Shared speech backend trait (uses engine's real `ProgressSink`).
pub trait TtsBackend {
    /// Synthesizes speech into a committed WAV plus provenance sidecar honoring cancellation/progress.
    fn generate(
        &mut self,
        req: &TtsRequest,
        cancel: &CancelToken,
        progress: &mut dyn ProgressSink,
    ) -> Result<AudioArtifact>;
}

/// Chatterbox TTS engine holding paths and lazily loaded components (consent/cancel checks run before loading).
#[derive(Debug)]
pub struct ChatterboxTtsEngine {
    pub(crate) paths: ChatterboxPaths,
    pub(crate) device: Device,
    pub(crate) output_dir: PathBuf,
    pub(crate) resident_est: u64,
    pub(crate) tokenizer: Option<MtlTokenizer>,
    pub(crate) default_conds: Option<DefaultConditionals>,
    pub(crate) t3: Option<T3Talker>,
    pub(crate) flow: Option<FlowModel>,
    pub(crate) vocoder: Option<HiftVocoder>,
    pub(crate) ve: Option<VoiceEncoder>,
    pub(crate) s3tok: Option<S3TokenizerModel>,
    pub(crate) camp: Option<CampPlus>,
}

impl ChatterboxTtsEngine {
    /// Validates component file paths and constructs lazy engine handle (no tensor weights loaded yet).
    pub fn load(paths: &ChatterboxPaths, device: Option<Device>) -> Result<Self> {
        paths.validate_existing()?;
        let dev = device.unwrap_or_else(|| crate::metal_device(0).unwrap_or(Device::Cpu));
        Ok(Self {
            paths: paths.clone(),
            device: dev,
            output_dir: std::env::temp_dir().join("tessari-chatterbox-tts"),
            resident_est: 0,
            tokenizer: None,
            default_conds: None,
            t3: None,
            flow: None,
            vocoder: None,
            ve: None,
            s3tok: None,
            camp: None,
        })
    }

    /// Explicitly preloads heavy synthesis components onto the engine device.
    pub fn warmup(&mut self) -> Result<()> {
        self.ensure_t3()?;
        self.ensure_flow()?;
        self.ensure_vocoder()?;
        Ok(())
    }

    /// Sets directory where generated WAV and sidecar files are written.
    pub fn set_output_dir(&mut self, dir: PathBuf) {
        self.output_dir = dir;
    }

    /// Returns configured output directory.
    pub fn output_dir(&self) -> &Path {
        &self.output_dir
    }

    /// Estimated resident parameter memory bytes currently held by loaded components.
    pub fn resident_bytes(&self) -> u64 {
        self.resident_est
    }

    /// Pre-flight validation of request and output target without loading tensor weights.
    pub fn validate_request(&self, req: &TtsRequest) -> Result<()> {
        req.validate()?;
        if self.output_dir.exists() && !self.output_dir.is_dir() {
            return Err(Error::validation(
                "output_dir exists and is not a directory",
            ));
        }
        Ok(())
    }

    /// Synthesizes speech honoring consent gate, cancellation and progress reporting.
    pub fn generate(
        &mut self,
        req: &TtsRequest,
        cancel: &CancelToken,
        progress: &mut dyn ProgressSink,
    ) -> Result<AudioArtifact> {
        cancel.check()?;
        self.validate_request(req)?;
        cancel.check()?;

        progress.report(ProgressSnapshot::indeterminate(
            Stage::LoadingModel,
            "loading tokenizer and conditionals",
        ));
        if self.tokenizer.is_none() {
            self.tokenizer = Some(MtlTokenizer::from_file(&self.paths.tokenizer_json)?);
        }
        let seed = req.speech.seed.resolve_batch_seed()?;
        let sp = req.sampling_params()?;
        let temp = f32_of(req.speech.temperature, "temperature")?;
        let max_new_u32 = req.max_new_tokens.unwrap_or(1_000);
        let params = T3TalkerParams {
            sampling: SamplingParams {
                temperature: temp,
                ..sp
            },
            cfg_weight: f32_of(req.speech.cfg_weight, "cfg_weight")?,
            max_new_tokens: usize::try_from(max_new_u32).unwrap_or(1_000),
            seed,
        };

        let lc = req.speech.language.to_lowercase();
        let norm_text = super::tokenizer::punc::punc_norm(&req.speech.text);
        let raw_ids = self
            .tokenizer
            .as_ref()
            .ok_or_else(|| Error::conflict("tokenizer not loaded"))?
            .text_to_tokens(&norm_text, Some(&lc))?;
        if raw_ids.is_empty() {
            return Err(Error::validation("tokenizer produced zero tokens"));
        }
        let mut padded = Vec::with_capacity(raw_ids.len() + 2);
        padded.push(255i64);
        padded.extend_from_slice(&raw_ids);
        padded.push(0i64);
        cancel.check()?;

        let (t3_cond, gen_cond) = self.prepare_conditionals(req, cancel, progress)?;
        self.ensure_t3()?;
        cancel.check()?;
        self.ensure_flow()?;
        cancel.check()?;
        self.ensure_vocoder()?;
        cancel.check()?;

        let flow_seed = seed.wrapping_add(0x517c_c1b7_3d2e_u64);
        let voc_seed = seed.wrapping_add(0xa076_1d64_78bd_u64);
        let t3_ref = self
            .t3
            .as_ref()
            .ok_or_else(|| Error::conflict("t3 not loaded"))?;
        let flow_ref = self
            .flow
            .as_ref()
            .ok_or_else(|| Error::conflict("flow not loaded"))?;
        let voc_ref = self
            .vocoder
            .as_ref()
            .ok_or_else(|| Error::conflict("vocoder not loaded"))?;

        let do_tokens = move |c: &CancelToken, p: &mut dyn ProgressSink| -> Result<Vec<i64>> {
            t3_ref.generate_tokens_with_progress(&t3_cond, &padded, &params, c, p)
        };
        let do_flow =
            move |tokens: &[i64], c: &CancelToken, p: &mut dyn ProgressSink| -> Result<Tensor> {
                flow_ref.inference(tokens, &gen_cond, flow_seed, 10, c, p)
            };
        let do_wav =
            move |mel: &Tensor, c: &CancelToken, p: &mut dyn ProgressSink| -> Result<Vec<f32>> {
                c.check()?;
                p.report(ProgressSnapshot::indeterminate(
                    Stage::DecodingVae,
                    "HiFT vocoder",
                ));
                c.check()?;
                let mut w = voc_ref.inference(mel, voc_seed)?;
                super::vocoder::apply_trim_fade(&mut w);
                c.check()?;
                Ok(w)
            };

        let samples = run_cancellable_stages(cancel, progress, do_tokens, do_flow, do_wav)?;
        cancel.check()?;
        if samples.is_empty() || !samples.iter().all(|s| s.is_finite()) {
            return Err(Error::validation(
                "synthesized waveform is empty or non-finite",
            ));
        }
        let ref_sha = match &req.ref_audio {
            Some(p) => Some(crate::media_io::sha256_file_hex(p)?),
            None => None,
        };
        let est_dur = samples.len().to_f64().unwrap_or(0.0) / 24_000.0f64;
        let record = SidecarRecord::from_request(req, seed, est_dur, "", ref_sha);
        progress.report(ProgressSnapshot::indeterminate(
            Stage::Saving,
            "saving WAV and sidecar",
        ));
        let art = write_synthesized_artifact(&self.output_dir, &samples, 24_000, record, cancel)?;
        progress.report(ProgressSnapshot::indeterminate(
            Stage::Done,
            "synthesis complete",
        ));
        Ok(art)
    }

    /// Closure-callback convenience wrapper delegating to `generate` (shared logic).
    pub fn generate_with_callback<F: FnMut(ProgressSnapshot)>(
        &mut self,
        req: &TtsRequest,
        cancel: &CancelToken,
        cb: &mut F,
    ) -> Result<AudioArtifact> {
        self.generate(req, cancel, cb)
    }
}

impl TtsBackend for ChatterboxTtsEngine {
    fn generate(
        &mut self,
        req: &TtsRequest,
        cancel: &CancelToken,
        progress: &mut dyn ProgressSink,
    ) -> Result<AudioArtifact> {
        ChatterboxTtsEngine::generate(self, req, cancel, progress)
    }
}

pub(crate) fn f32_of(v: f64, name: &str) -> Result<f32> {
    let f = v
        .to_f32()
        .ok_or_else(|| Error::validation(format!("{name} f32 conversion failed")))?;
    if !f.is_finite() {
        return Err(Error::validation(format!("{name} must be finite")));
    }
    Ok(f)
}

/// Runs cancellable token -> flow -> vocoder stages, checking cancellation between every stage.
pub(crate) fn run_cancellable_stages<T, M, W>(
    cancel: &CancelToken,
    progress: &mut dyn ProgressSink,
    do_tokens: T,
    do_flow: M,
    do_wav: W,
) -> Result<Vec<f32>>
where
    T: FnOnce(&CancelToken, &mut dyn ProgressSink) -> Result<Vec<i64>>,
    M: FnOnce(&[i64], &CancelToken, &mut dyn ProgressSink) -> Result<Tensor>,
    W: FnOnce(&Tensor, &CancelToken, &mut dyn ProgressSink) -> Result<Vec<f32>>,
{
    cancel.check()?;
    let tokens = do_tokens(cancel, progress)?;
    cancel.check()?;
    if tokens.is_empty() {
        return Err(Error::validation("token stage returned zero speech tokens"));
    }
    let mel = do_flow(&tokens, cancel, progress)?;
    cancel.check()?;
    let wav = do_wav(&mel, cancel, progress)?;
    cancel.check()?;
    Ok(wav)
}

/// Builds a `SidecarRecord` then writes WAV and sidecar via staged rename commit.
pub(crate) fn write_synthesized_artifact(
    output_dir: &Path,
    samples: &[f32],
    sample_rate: u32,
    record: SidecarRecord,
    cancel: &CancelToken,
) -> Result<AudioArtifact> {
    write_audio_outputs(output_dir, samples, sample_rate, record, cancel)
}
