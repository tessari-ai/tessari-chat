//! Typed music provenance sidecar and staged float32 WAV + JSON writer with integrity digest.

use std::path::{Path, PathBuf};

use num_traits::ToPrimitive;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::{Error, Result};

use super::config::{MODEL_ATTRIBUTION, MODEL_LICENSE_ATTRIBUTION};
use super::request::MusicRequest;

/// Recipe, provenance, licence and integrity record saved next to each committed WAV file.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MusicSidecarRecord {
    /// Native sample rate in Hz (`48000`).
    pub sample_rate: u32,
    /// Output channel count (`2` stereo).
    pub channels: u16,
    /// Committed waveform duration in seconds.
    pub duration_sec: f64,
    /// Committed waveform duration rounded to integer milliseconds.
    pub duration_ms: u64,
    /// Requested duration in seconds before latent frame rounding.
    pub requested_duration_sec: f64,
    /// Input tags prompt.
    pub tags: String,
    /// Input lyrics prompt.
    pub lyrics: String,
    /// Lyric language code.
    pub language: String,
    /// Requested BPM when set.
    pub bpm: Option<u32>,
    /// Requested key scale string when set.
    pub keyscale: Option<String>,
    /// Time signature string.
    pub timesignature: String,
    /// Outer denoising steps executed.
    pub steps: u32,
    /// Resolved random seed used for sampling.
    pub seed: u64,
    /// Model identity string.
    pub model: String,
    /// Engine identifier (`tessari-chat-engine`).
    pub generator: String,
    /// Verified licence attribution string.
    pub licence: String,
    /// Model attribution string.
    pub model_attribution: String,
    /// Alias attribution field carrying the same model attribution text.
    pub attribution: String,
    /// Always `true` provenance flag for synthetic audio.
    pub synthetic_media: bool,
    /// Hex SHA-256 of committed WAV bytes.
    pub sha256_wav: String,
}

fn hound_err(e: hound::Error) -> Error {
    Error::Io(std::io::Error::other(e.to_string()))
}

fn write_float_wav_tmp(
    path: &Path,
    samples: &[f32],
    sample_rate: u32,
    channels: u16,
) -> Result<()> {
    let spec = hound::WavSpec {
        channels,
        sample_rate,
        bits_per_sample: 32,
        sample_format: hound::SampleFormat::Float,
    };
    let mut writer = hound::WavWriter::create(path, spec).map_err(hound_err)?;
    for &s in samples {
        writer.write_sample(s).map_err(hound_err)?;
    }
    writer.finalize().map_err(hound_err)
}

/// Writes stereo (or mono) float32 WAV and JSON sidecar via staged temp files and same-directory rename.
pub fn write_music_artifacts(
    output_dir: &Path,
    samples_interleaved: &[f32],
    sample_rate: u32,
    channels: u16,
    req: &MusicRequest,
    resolved_seed: u64,
) -> Result<crate::families::audio::chatterbox::sidecar::AudioArtifact> {
    if sample_rate == 0 {
        return Err(Error::validation("WAV sample rate must be positive"));
    }
    if channels != 1 && channels != 2 {
        return Err(Error::validation("WAV channels must be 1 or 2"));
    }
    let ch_usize = usize::from(channels);
    if samples_interleaved.is_empty() || !samples_interleaved.len().is_multiple_of(ch_usize) {
        return Err(Error::validation(
            "samples must be non-empty and divisible by channels",
        ));
    }
    if !samples_interleaved.iter().all(|s| s.is_finite()) {
        return Err(Error::validation("refusing non-finite waveform samples"));
    }
    req.validate()?;
    let frames = samples_interleaved.len() / ch_usize;
    let frames_f = frames
        .to_f64()
        .ok_or_else(|| Error::validation("frames f64"))?;
    let sr_f = sample_rate
        .to_f64()
        .ok_or_else(|| Error::validation("sample_rate f64"))?;
    let duration_sec = frames_f / sr_f;
    let duration_ms = (duration_sec * 1000.0).round().to_u64().unwrap_or(0);

    std::fs::create_dir_all(output_dir)?;
    let id = uuid::Uuid::new_v4().simple().to_string();
    let suffix = uuid::Uuid::new_v4().simple().to_string();
    let wav_path: PathBuf = output_dir.join(format!("{id}.wav"));
    let json_path: PathBuf = output_dir.join(format!("{id}.json"));
    let wav_tmp: PathBuf = output_dir.join(format!(".tmp_{suffix}.wav"));
    let json_tmp: PathBuf = output_dir.join(format!(".tmp_{suffix}.json"));

    let staged = (|| -> Result<String> {
        write_float_wav_tmp(&wav_tmp, samples_interleaved, sample_rate, channels)?;
        let bytes = std::fs::read(&wav_tmp)?;
        let sha = Sha256::digest(&bytes)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>();
        let rec = MusicSidecarRecord {
            sample_rate,
            channels,
            duration_sec,
            duration_ms,
            requested_duration_sec: req.duration_sec,
            tags: req.tags.clone(),
            lyrics: req.lyrics.clone(),
            language: req.language.clone(),
            bpm: req.bpm,
            keyscale: req.keyscale.as_ref().map(|k| k.as_str().to_string()),
            timesignature: req.timesignature.clone(),
            steps: req.steps,
            seed: resolved_seed,
            model: "ace_step_1.5_turbo".to_string(),
            generator: "tessari-chat-engine".to_string(),
            licence: MODEL_LICENSE_ATTRIBUTION.to_string(),
            model_attribution: MODEL_ATTRIBUTION.to_string(),
            attribution: MODEL_ATTRIBUTION.to_string(),
            synthetic_media: true,
            sha256_wav: sha.clone(),
        };
        let jbytes = serde_json::to_vec_pretty(&rec)
            .map_err(|e| Error::validation(format!("sidecar json: {e}")))?;
        std::fs::write(&json_tmp, jbytes)?;
        Ok(sha)
    })();

    let sha_hex = match staged {
        Ok(s) => s,
        Err(e) => {
            let _ = std::fs::remove_file(&wav_tmp);
            let _ = std::fs::remove_file(&json_tmp);
            return Err(e);
        }
    };

    if let Err(e) = std::fs::rename(&wav_tmp, &wav_path) {
        let _ = std::fs::remove_file(&wav_tmp);
        let _ = std::fs::remove_file(&json_tmp);
        return Err(Error::Io(e));
    }
    if let Err(e) = std::fs::rename(&json_tmp, &json_path) {
        let _ = std::fs::remove_file(&wav_path);
        let _ = std::fs::remove_file(&json_tmp);
        return Err(Error::Io(e));
    }

    Ok(crate::families::audio::chatterbox::sidecar::AudioArtifact {
        path: wav_path,
        sample_rate,
        channels,
        duration_sec,
        sha256: sha_hex,
        sidecar_path: json_path,
    })
}
