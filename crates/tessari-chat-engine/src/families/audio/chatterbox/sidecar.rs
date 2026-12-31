//! Audio artifact descriptor and staged rename JSON sidecar writer with provenance metadata.

use std::path::{Path, PathBuf};

use num_traits::ToPrimitive;
use serde::{Deserialize, Serialize};

use super::request::TtsRequest;
use crate::cancel::CancelToken;
use crate::error::{Error, Result};

/// Generated speech artifact with committed WAV path, sidecar JSON path and integrity hash.
#[derive(Debug, Clone, PartialEq)]
pub struct AudioArtifact {
    /// Final WAV file path (`<uuid>.wav` inside output directory).
    pub path: PathBuf,
    /// Sample rate in Hz (`24000`).
    pub sample_rate: u32,
    /// Channel count (`1` mono).
    pub channels: u16,
    /// Duration in seconds computed from sample count.
    pub duration_sec: f64,
    /// Hex SHA-256 digest of the committed WAV file bytes.
    pub sha256: String,
    /// Sidecar JSON path written via staged rename next to the WAV.
    pub sidecar_path: PathBuf,
}

/// Provenance and synthesis-parameter sidecar record persisted next to each WAV.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SidecarRecord {
    /// Sample rate in Hz.
    pub sample_rate: u32,
    /// Channel count.
    pub channels: u16,
    /// Duration in seconds.
    pub duration_sec: f64,
    /// Duration in integer milliseconds.
    pub duration_ms: u64,
    /// Input synthesis text.
    pub text: String,
    /// Language code.
    pub language: String,
    /// Model identity string.
    pub model: String,
    /// Resolved random seed.
    pub seed: u64,
    /// Emotion exaggeration parameter.
    pub exaggeration: f64,
    /// Classifier-free guidance weight.
    pub cfg_weight: f64,
    /// Sampling temperature.
    pub temperature: f64,
    /// Whether an external reference voice clip conditioned this synthesis.
    pub used_voice_ref: bool,
    /// SHA-256 hex of reference WAV bytes when `used_voice_ref` is true, otherwise `None`.
    pub voice_ref_sha256: Option<String>,
    /// Explicit consent flag from request.
    pub consent_confirmed: bool,
    /// Generating engine identifier (`tessari-chat-engine`).
    pub generator: String,
    /// Always `true` provenance marker for synthetic speech.
    pub synthetic_media: bool,
    /// Hex SHA-256 of committed WAV bytes (verified by external verifier).
    pub sha256_wav: String,
    /// Code/model licence attribution note.
    pub licence: String,
    /// Model attribution string.
    pub model_attribution: String,
    /// Watermark provenance note (sidecar provenance used instead of embedded watermark).
    pub watermark: String,
}

impl SidecarRecord {
    /// Constructs a provenance sidecar record from request, resolved seed and WAV hash metadata.
    pub fn from_request(
        req: &TtsRequest,
        seed: u64,
        duration_sec: f64,
        sha256_wav: &str,
        voice_ref_sha256: Option<String>,
    ) -> Self {
        let duration_ms = (duration_sec * 1000.0).round().to_u64().unwrap_or(0);
        Self {
            sample_rate: 24_000,
            channels: 1,
            duration_sec,
            duration_ms,
            text: req.speech.text.clone(),
            language: req.speech.language.clone(),
            model: "chatterbox-multilingual".to_string(),
            seed,
            exaggeration: req.speech.exaggeration,
            cfg_weight: req.speech.cfg_weight,
            temperature: req.speech.temperature,
            used_voice_ref: req.ref_audio.is_some(),
            voice_ref_sha256,
            consent_confirmed: req.consent_confirmed,
            generator: "tessari-chat-engine".to_string(),
            synthetic_media: true,
            sha256_wav: sha256_wav.to_string(),
            licence:
                "Chatterbox Multilingual — code MIT, weights ResembleAI terms; user-supplied local weights"
                    .to_string(),
            model_attribution: "Resemble AI Chatterbox Multilingual".to_string(),
            watermark: "none-sidecar-provenance".to_string(),
        }
    }
}

/// Allocates collision-free `<uuid>.wav` and `<uuid>.json` paths directly inside `output_dir`.
pub(crate) fn allocate_output_paths(output_dir: &Path) -> Result<(PathBuf, PathBuf)> {
    if output_dir.as_os_str().is_empty() {
        return Err(Error::validation("output_dir must not be empty"));
    }
    let id = uuid::Uuid::new_v4().simple().to_string();
    let wav = output_dir.join(format!("{id}.wav"));
    let json = output_dir.join(format!("{id}.json"));
    Ok((wav, json))
}

/// Writes WAV and sidecar JSON via temp files then staged rename after cancellation/finite checks.
pub(crate) fn write_audio_outputs(
    output_dir: &Path,
    samples: &[f32],
    sample_rate: u32,
    mut record: SidecarRecord,
    cancel: &CancelToken,
) -> Result<AudioArtifact> {
    cancel.check()?;
    if sample_rate == 0 || samples.is_empty() {
        return Err(Error::validation(
            "refusing empty waveform or zero sample rate",
        ));
    }
    if !samples.iter().all(|s| s.is_finite()) {
        return Err(Error::validation("refusing non-finite waveform samples"));
    }
    std::fs::create_dir_all(output_dir)?;
    let (wav_path, json_path) = allocate_output_paths(output_dir)?;
    let suffix = uuid::Uuid::new_v4().simple().to_string();
    let wav_tmp = output_dir.join(format!(".tmp_{suffix}.wav"));
    let json_tmp = output_dir.join(format!(".tmp_{suffix}.json"));

    let result = write_pair_tmp(
        &wav_tmp,
        &json_tmp,
        samples,
        sample_rate,
        &mut record,
        cancel,
    );
    if let Err(e) = result {
        let _ = std::fs::remove_file(&wav_tmp);
        let _ = std::fs::remove_file(&json_tmp);
        return Err(e);
    }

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

    Ok(AudioArtifact {
        path: wav_path,
        sample_rate,
        channels: 1,
        duration_sec: record.duration_sec,
        sha256: record.sha256_wav,
        sidecar_path: json_path,
    })
}

fn write_pair_tmp(
    wav_tmp: &Path,
    json_tmp: &Path,
    samples: &[f32],
    sample_rate: u32,
    record: &mut SidecarRecord,
    cancel: &CancelToken,
) -> Result<()> {
    super::super::wav_io::write_wav_f32(wav_tmp, samples, sample_rate)?;
    let bytes = std::fs::read(wav_tmp)?;
    let digest = sha256_hex(&bytes);
    let dur_sec = samples.len().to_f64().unwrap_or(0.0) / sample_rate.to_f64().unwrap_or(1.0);
    record.sha256_wav = digest;
    record.sample_rate = sample_rate;
    record.channels = 1;
    record.duration_sec = dur_sec;
    record.duration_ms = (dur_sec * 1000.0).round().to_u64().unwrap_or(0);
    let json_bytes = serde_json::to_vec_pretty(record)
        .map_err(|e| Error::validation(format!("sidecar serialization failed: {e}")))?;
    std::fs::write(json_tmp, json_bytes)?;
    cancel.check()?;
    Ok(())
}

fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    let h = Sha256::digest(bytes);
    h.iter().map(|b| format!("{b:02x}")).collect()
}
