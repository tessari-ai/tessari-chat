//! Sequential memory-bounded music synthesis phases for `AceStepMusicEngine`.

use std::cell::RefCell;

use candle_core::{Device, Tensor};
use num_traits::ToPrimitive;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use crate::cancel::CancelToken;
use crate::error::{Error, Result};
use crate::nn::Qwen3Model;
use crate::progress::ProgressSink;
use crate::weights::{SafetensorsSource, StrictLoadTracker};

use super::config::latent_frames_for_seconds;
use super::keymap::{plan_strict_load, AioBucket, AioStrictPlan};
use super::ode::simple_flow_sigmas;
use super::pipeline::{run_music_phases, AceStepMusicEngine, MusicPhaseHooks, PhaseStep};
use super::planner::AudioCodePlanner;
use super::prompt::TokenizedPrompts;
use super::request::MusicRequest;
use crate::families::audio::chatterbox::sidecar::AudioArtifact;

pub(crate) const DIT_MODEL_BUCKETS: [AioBucket; 5] = [
    AioBucket::DitDecoder,
    AioBucket::DitConditionEncoder,
    AioBucket::DitAudioTokenizer,
    AioBucket::DitAudioDetokenizer,
    AioBucket::DitNullCondition,
];

pub(crate) fn deterministic_normal_latents(
    length: usize,
    seed: u64,
    device: &Device,
) -> Result<Tensor> {
    if length == 0 {
        return Err(Error::validation("latent length must be positive"));
    }
    let n = 64usize
        .checked_mul(length)
        .ok_or_else(|| Error::validation("latent element count overflow"))?;
    let mut rng = StdRng::seed_from_u64(super::sample::substream_seed(
        seed,
        super::sample::NOISE_STREAM_DOMAIN,
    ));
    let mut vals = Vec::with_capacity(n);
    while vals.len() < n {
        let u1 = (1.0 - rng.gen::<f64>()).max(1e-12);
        let u2: f64 = rng.gen::<f64>();
        let radius = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        for v in [radius * theta.cos(), radius * theta.sin()] {
            if vals.len() < n {
                vals.push(
                    v.to_f32()
                        .ok_or_else(|| Error::validation("normal sample f32 conversion"))?,
                );
            }
        }
    }
    Ok(Tensor::from_vec(vals, (1, 64, length), device)?)
}

type PhaseHookFn<'a> = Box<dyn FnMut(&CancelToken, &mut dyn ProgressSink) -> Result<()> + 'a>;

pub(crate) fn phase_compute_device(base: &candle_core::Device) -> Result<candle_core::Device> {
    if matches!(base, candle_core::Device::Metal(_)) {
        crate::metal_device(0)
    } else {
        Ok(base.clone())
    }
}

pub(crate) struct PhaseCtx {
    pub(crate) plan: AioStrictPlan,
    pub(crate) top_trk: StrictLoadTracker,
    pub(crate) resolved_seed: u64,
    pub(crate) lm06: Option<Qwen3Model>,
    pub(crate) planner: Option<AudioCodePlanner>,
    pub(crate) cur_dev: Option<candle_core::Device>,
    pub(crate) ids: Option<TokenizedPrompts>,
    pub(crate) pos_ids: Vec<u32>,
    pub(crate) neg_ids: Vec<u32>,
    pub(crate) base_out: Option<Tensor>,
    pub(crate) lyric_emb: Option<Tensor>,
    pub(crate) codes: Option<Vec<u32>>,
    pub(crate) length: usize,
    pub(crate) refer: Option<Tensor>,
    pub(crate) dit: Option<super::dit::AceStepConditionModel>,
    pub(crate) latents: Option<Tensor>,
    pub(crate) vae: Option<super::vae::VaeDecoder>,
    pub(crate) interleaved: Option<Vec<f32>>,
    pub(crate) artifact: Option<AudioArtifact>,
}

/// Runs the real nine-phase music generation pipeline and commits WAV + sidecar artifacts.
pub(crate) fn generate_music(
    engine: &AceStepMusicEngine,
    req: &MusicRequest,
    cancel: &CancelToken,
    progress: &mut dyn ProgressSink,
) -> Result<AudioArtifact> {
    cancel.check()?;
    let source = SafetensorsSource::open(&engine.paths.aio_path)?;
    let plan = plan_strict_load(&source.keys())?;
    let top_trk = plan.new_tracker();
    let length = latent_frames_for_seconds(req.duration_sec)?;
    let resolved_seed = req.seed.resolve_batch_seed()?;
    let steps_usize = usize::try_from(req.steps)
        .map_err(|_| Error::validation("steps u32 to usize conversion"))?;
    if steps_usize == 0 {
        return Err(Error::validation("steps must be positive"));
    }
    let sigmas = simple_flow_sigmas(steps_usize, 3.0)?;
    let dev = &engine.device;

    let ctx_cell = RefCell::new(PhaseCtx {
        plan,
        top_trk,
        resolved_seed,
        lm06: None,
        planner: None,
        cur_dev: None,
        ids: None,
        pos_ids: Vec::new(),
        neg_ids: Vec::new(),
        base_out: None,
        lyric_emb: None,
        codes: None,
        length,
        refer: None,
        dit: None,
        latents: None,
        vae: None,
        interleaved: None,
        artifact: None,
    });

    let s1 = &source;
    let s2 = &source;
    let s3 = &source;
    let s4 = &source;
    let c1 = &ctx_cell;
    let c2 = &ctx_cell;
    let c3 = &ctx_cell;
    let c4 = &ctx_cell;
    let c5 = &ctx_cell;
    let c6 = &ctx_cell;
    let c7 = &ctx_cell;
    let c8 = &ctx_cell;
    let c9 = &ctx_cell;

    let mut entries: Vec<(PhaseStep, PhaseHookFn<'_>)> = vec![
        (
            PhaseStep::Condition,
            Box::new(move |c: &CancelToken, p: &mut dyn ProgressSink| {
                super::encode::run_condition_phase(c1, s1, engine, req, c, p)
            }),
        ),
        (
            PhaseStep::Planner,
            Box::new(move |c: &CancelToken, p: &mut dyn ProgressSink| {
                super::encode::run_planner_phase(c2, s2, req, c, p, dev)
            }),
        ),
        (
            PhaseStep::DropPlanner,
            Box::new(move |_c: &CancelToken, _p: &mut dyn ProgressSink| {
                super::encode::run_drop_planner_phase(c3)
            }),
        ),
        (
            PhaseStep::DitLoad,
            Box::new(move |_c: &CancelToken, p: &mut dyn ProgressSink| {
                super::denoise::run_dit_load(c4, s3, p, dev)
            }),
        ),
        (
            PhaseStep::DitSample,
            Box::new(move |c: &CancelToken, p: &mut dyn ProgressSink| {
                super::denoise::run_dit_sample(c5, req, &sigmas, c, p, dev)
            }),
        ),
        (
            PhaseStep::DropDit,
            Box::new(move |_c: &CancelToken, _p: &mut dyn ProgressSink| {
                super::denoise::run_drop_dit(c6)
            }),
        ),
        (
            PhaseStep::VaeLoad,
            Box::new(move |_c: &CancelToken, p: &mut dyn ProgressSink| {
                super::denoise::run_vae_load(c7, s4, p, dev)
            }),
        ),
        (
            PhaseStep::VaeDecode,
            Box::new(move |c: &CancelToken, p: &mut dyn ProgressSink| {
                super::denoise::run_vae_decode(c8, c, p)
            }),
        ),
        (
            PhaseStep::Commit,
            Box::new(move |_c: &CancelToken, p: &mut dyn ProgressSink| {
                super::denoise::run_commit(c9, engine, req, p)
            }),
        ),
    ];

    let mut hooks = MusicPhaseHooks {
        entries: std::mem::take(&mut entries),
    };
    run_music_phases(&mut hooks, cancel, progress)?;
    cancel.check()?;
    let mut st = ctx_cell.borrow_mut();
    st.artifact
        .take()
        .ok_or_else(|| Error::conflict("music phases finished without committed artifact"))
}
