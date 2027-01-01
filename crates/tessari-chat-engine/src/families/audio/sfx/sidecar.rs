//! Staged-rename stereo WAV and JSON sidecar writer for SFX outputs with attribution and licence notice.

use std::path::Path;

use num_traits::ToPrimitive;
use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};
use crate::families::audio::chatterbox::AudioArtifact;
use crate::families::audio::qwen3_tts::sha256_file_hex;

/// Full display name of the SFX weights license.
pub const SFX_LICENSE_NAME: &str = "Stability AI Community License (stable-audio-community)";
/// Public URL of the SFX weights license terms.
pub const SFX_LICENSE_URL: &str = "https://stability.ai/community-license";
/// Required attribution line for SFX outputs.
pub const SFX_ATTRIBUTION: &str = "Stability AI — Stable Audio 3 Small SFX";
/// Commercial revenue threshold notice included in descriptions and sidecars.
pub const SFX_LICENSE_NOTICE: &str = "Free for research, non-commercial use and commercial use by entities with annual revenue less than US $1,000,000; entities with annual revenue of US $1,000,000 or more require a separate Stability AI Enterprise License.";

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
/// Typed JSON sidecar metadata written alongside every SFX WAV file.
pub struct SfxSidecarRecord {
    /// Audio sample rate in hertz.
    pub sample_rate: u32,
    /// Number of interleaved audio channels.
    pub channels: u16,
    /// Duration in seconds for this record or request (always explicit).
    pub duration_sec: f64,
    /// Original requested duration in seconds before clamping.
    pub requested_duration_sec: f64,
    /// Text prompt describing the content to synthesize.
    pub prompt: String,
    /// Optional negative prompt describing features to avoid.
    pub negative_prompt: Option<String>,
    /// Number of denoising solver steps.
    pub steps: u32,
    /// Guidance scale applied to velocity predictions.
    pub guidance_scale: f32,
    /// Adaptive projected guidance strength factor.
    pub apg_scale: f32,
    /// Seed policy used to draw initial noise deterministically.
    pub seed: u64,
    /// Model identifier recorded in the output sidecar.
    pub model: String,
    /// Model author attribution string.
    pub attribution: String,
    /// Human-readable license name.
    pub licence: String,
    /// License reference URL.
    pub licence_url: String,
    /// License revenue threshold notice text.
    pub licence_notice: String,
    /// True marker indicating synthetically generated audio.
    pub synthetic_media: bool,
    /// Lowercase hex SHA-256 digest of the committed WAV file bytes.
    pub sha256_wav: String,
    /// Generator implementation identifier.
    pub generator: String,
}

impl Default for SfxSidecarRecord {
    fn default() -> Self {
        Self {
            sample_rate: 44_100,
            channels: 2,
            duration_sec: 5.0,
            requested_duration_sec: 5.0,
            prompt: String::new(),
            negative_prompt: None,
            steps: 8,
            guidance_scale: 1.0,
            apg_scale: 1.0,
            seed: 42,
            model: "stable-audio-3-small-sfx".to_string(),
            attribution: SFX_ATTRIBUTION.to_string(),
            licence: SFX_LICENSE_NAME.to_string(),
            licence_url: SFX_LICENSE_URL.to_string(),
            licence_notice: SFX_LICENSE_NOTICE.to_string(),
            synthetic_media: true,
            sha256_wav: String::new(),
            generator: "tessari-chat-engine/sfx".to_string(),
        }
    }
}

/// Writes interleaved 32-bit float WAV and typed JSON sidecar via staged temp files and single rename (validated before FS writes).
pub fn write_sfx_outputs_atomic(
    output_dir: &Path,
    samples: &[f32],
    sample_rate: u32,
    channels: u16,
    mut record: SfxSidecarRecord,
) -> Result<(AudioArtifact, SfxSidecarRecord)> {
    let ch = usize::from(channels);
    if sample_rate == 0 || channels == 0 {
        return Err(Error::validation(
            "WAV sample_rate and channels must be positive",
        ));
    }
    if samples.is_empty() {
        return Err(Error::validation("refusing to write empty WAV"));
    }
    if !samples.len().is_multiple_of(ch) {
        return Err(Error::validation(
            "sample count is not a whole number of frames",
        ));
    }
    if !samples.iter().all(|s| s.is_finite()) {
        return Err(Error::validation(
            "refusing to write non-finite samples to WAV",
        ));
    }

    std::fs::create_dir_all(output_dir)?;
    let id = uuid::Uuid::new_v4().simple().to_string();
    let tmp_wav = output_dir.join(format!(".tmp_{id}.wav"));
    let tmp_json = output_dir.join(format!(".tmp_{id}.json"));
    let final_wav = output_dir.join(format!("{id}.wav"));
    let final_json = output_dir.join(format!("{id}.json"));

    let write_res = write_float_wav_tmp(&tmp_wav, samples, sample_rate, channels)
        .and_then(|()| std::fs::rename(&tmp_wav, &final_wav).map_err(Error::from));
    if let Err(e) = write_res {
        let _ = std::fs::remove_file(&tmp_wav);
        let _ = std::fs::remove_file(&final_wav);
        return Err(e);
    }

    let commit_res = (|| -> Result<SfxSidecarRecord> {
        let sha = sha256_file_hex(&final_wav)?;
        record.channels = channels;
        record.sample_rate = sample_rate;
        record.synthetic_media = true;
        record.sha256_wav = sha;
        let json_bytes = serde_json::to_vec_pretty(&record)
            .map_err(|e| Error::validation(format!("serialize SFX sidecar failed: {e}")))?;
        std::fs::write(&tmp_json, &json_bytes)?;
        std::fs::rename(&tmp_json, &final_json)?;
        Ok(record)
    })();

    let committed_record = match commit_res {
        Ok(rec) => rec,
        Err(e) => {
            let _ = std::fs::remove_file(&tmp_json);
            let _ = std::fs::remove_file(&final_json);
            let _ = std::fs::remove_file(&final_wav);
            return Err(e);
        }
    };

    let frames = samples.len() / ch;
    let frames_f64 = frames.to_f64().unwrap_or(0.0);
    let art = AudioArtifact {
        path: final_wav,
        sample_rate,
        channels,
        duration_sec: frames_f64 / f64::from(sample_rate),
        sha256: committed_record.sha256_wav.clone(),
        sidecar_path: final_json,
    };
    Ok((art, committed_record))
}

fn write_float_wav_tmp(
    tmp_path: &Path,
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
    let mut writer = hound::WavWriter::create(tmp_path, spec)
        .map_err(|e| Error::validation(format!("cannot create WAV temp file: {e}")))?;
    for &s in samples {
        writer
            .write_sample(s)
            .map_err(|e| Error::validation(format!("WAV sample write failed: {e}")))?;
    }
    writer
        .finalize()
        .map_err(|e| Error::validation(format!("WAV finalize failed: {e}")))?;
    Ok(())
}
