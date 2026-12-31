//! Read-only VE speaker-similarity report on produced Chatterbox smoke clips (`#[ignore]` helper).

use serde::Serialize;

use super::pipeline::ChatterboxPaths;
use super::prepare::ve_speaker_embedding_from_16k;
use super::smoke_help_tests::{cosine, only_wav_in, ref_wav_copy, smoke_root, write_pretty_json};
use super::ve::VoiceEncoder;
use crate::error::Result;
use crate::families::audio::{resample, wav_io};

#[derive(Serialize)]
struct VeSimilarityReport {
    clone_cos_vs_ref: f64,
    default_cos_vs_ref: f64,
    ref_self_cos: f64,
    ref_embedding: Vec<f32>,
    clone_embedding: Vec<f32>,
    default_embedding: Vec<f32>,
    ref_wav_path: String,
    clone_wav_path: String,
    default_wav_path: String,
}

fn embed_ve_for_path(ve: &VoiceEncoder, path: &std::path::Path) -> Result<Vec<f32>> {
    let pcm = wav_io::read_wav(path)?;
    let r16 = if pcm.sample_rate != 16_000 {
        resample::resample_linear(&pcm.samples, pcm.sample_rate, 16_000)?
    } else {
        pcm.samples
    };
    ve_speaker_embedding_from_16k(ve, &r16)
}

#[test]
#[ignore = "VE speaker similarity report (run after ru_default and ru_voice_clone smokes)"]
fn chatterbox_ve_similarity_report() -> Result<()> {
    let default_wav = only_wav_in(&smoke_root().join("ru_default"))?;
    let clone_wav = only_wav_in(&smoke_root().join("ru_voice_clone"))?;
    let ref_wav = ref_wav_copy()?;

    let paths = ChatterboxPaths::default_local()?;
    let ve = VoiceEncoder::load_from_pt(&paths.ve_pt, &candle_core::Device::Cpu)?;

    let default_emb = embed_ve_for_path(&ve, &default_wav)?;
    let clone_emb = embed_ve_for_path(&ve, &clone_wav)?;
    let ref_emb = embed_ve_for_path(&ve, &ref_wav)?;

    let clone_cos = cosine(&clone_emb, &ref_emb)?;
    let default_cos = cosine(&default_emb, &ref_emb)?;
    let ref_self_cos = cosine(&ref_emb, &ref_emb)?;

    if clone_cos < 0.6 || clone_cos <= default_cos || (ref_self_cos - 1.0).abs() > 1e-6 {
        return Err(crate::error::Error::validation(format!(
            "VE similarity check failed: clone={clone_cos}, default={default_cos}"
        )));
    }

    write_pretty_json(
        &smoke_root().join("ve_similarity.json"),
        &VeSimilarityReport {
            clone_cos_vs_ref: clone_cos,
            default_cos_vs_ref: default_cos,
            ref_self_cos,
            ref_embedding: ref_emb,
            clone_embedding: clone_emb,
            default_embedding: default_emb,
            ref_wav_path: ref_wav.display().to_string(),
            clone_wav_path: clone_wav.display().to_string(),
            default_wav_path: default_wav.display().to_string(),
        },
    )?;
    Ok(())
}
