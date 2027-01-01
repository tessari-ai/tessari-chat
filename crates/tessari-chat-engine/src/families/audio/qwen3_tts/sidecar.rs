//! Qwen3-TTS typed provenance sidecar and staged-rename WAV/JSON commit writer.

use std::io::Read as _;
use std::path::{Path, PathBuf};

use num_traits::ToPrimitive;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::cancel::CancelToken;
use crate::error::{Error, Result};
use crate::families::audio::chatterbox::sidecar::AudioArtifact;
use crate::families::audio::wav_io;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Qwen3TtsSidecar {
    pub voice: String,
    pub instruct: Option<String>,
    pub language: String,
    pub seed: u64,
    pub sample_rate: u32,
    pub channels: u16,
    pub duration_s: f64,
    pub model: String,
    pub variant: String,
    pub source_repo: String,
    pub source_url: String,
    pub weights_sha256: String,
    pub attribution: String,
    pub licence: String,
    pub synthetic_media: bool,
    pub consent_confirmed: bool,
    pub voice_ref_sha256: Option<String>,
    pub sha256_wav: String,
    pub mode: String,
    pub used_voice_ref: bool,
    pub x_vector_only: bool,
}

impl Qwen3TtsSidecar {
    pub fn build(
        meta: &OutputMeta,
        sample_rate: u32,
        sample_count: usize,
        sha256_wav: &str,
    ) -> Result<Self> {
        if sample_rate == 0 || sample_count == 0 || sha256_wav.is_empty() {
            return Err(Error::validation(
                "sidecar requires non-empty audio and hash",
            ));
        }
        let n_f = sample_count
            .to_f64()
            .ok_or_else(|| Error::validation("sample count to f64 failed"))?;
        Ok(Self {
            voice: meta.voice.clone(),
            instruct: meta.instruct.clone(),
            language: meta.language.clone(),
            seed: meta.seed,
            sample_rate,
            channels: 1,
            duration_s: n_f / f64::from(sample_rate),
            model: meta.model.clone(),
            variant: meta.variant.clone(),
            source_repo: meta.source_repo.clone(),
            source_url: meta.source_url.clone(),
            weights_sha256: meta.weights_sha256.clone(),
            attribution: meta.attribution.clone(),
            licence: meta.licence.clone(),
            synthetic_media: true,
            consent_confirmed: meta.consent_confirmed,
            voice_ref_sha256: meta.voice_ref_sha256.clone(),
            sha256_wav: sha256_wav.to_string(),
            mode: if meta.variant == "base" && meta.voice_ref_sha256.is_some() {
                "x_vector_only_base_clone".to_string()
            } else {
                meta.variant.clone()
            },
            used_voice_ref: meta.voice_ref_sha256.is_some(),
            x_vector_only: meta.variant == "base",
        })
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct OutputMeta {
    pub voice: String,
    pub instruct: Option<String>,
    pub language: String,
    pub seed: u64,
    pub model: String,
    pub variant: String,
    pub source_repo: String,
    pub source_url: String,
    pub weights_sha256: String,
    pub attribution: String,
    pub licence: String,
    pub consent_confirmed: bool,
    pub voice_ref_sha256: Option<String>,
}

pub fn sha256_bytes_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut s = String::with_capacity(64);
    for b in digest.iter() {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

pub fn sha256_file_hex(path: &Path) -> Result<String> {
    let mut file = std::fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1024 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let digest = hasher.finalize();
    let mut s = String::with_capacity(64);
    for b in digest.iter() {
        s.push_str(&format!("{b:02x}"));
    }
    Ok(s)
}

struct StagingCleanup {
    wav: PathBuf,
    json: PathBuf,
    active: bool,
}

impl Drop for StagingCleanup {
    fn drop(&mut self) {
        if self.active {
            let _ = std::fs::remove_file(&self.wav);
            let _ = std::fs::remove_file(&self.json);
        }
    }
}

pub fn commit_wav_and_sidecar(
    out_dir: &Path,
    stem: &str,
    samples: &[f32],
    sample_rate: u32,
    meta: &OutputMeta,
    cancel: &CancelToken,
) -> Result<AudioArtifact> {
    cancel.check()?;
    if stem.is_empty()
        || !stem
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
    {
        return Err(Error::validation("invalid output stem characters"));
    }
    if sample_rate == 0 || samples.is_empty() || samples.iter().any(|v| !v.is_finite()) {
        return Err(Error::validation(
            "invalid samples or sample_rate for output",
        ));
    }
    let wav_final = out_dir.join(format!("{stem}.wav"));
    let json_final = out_dir.join(format!("{stem}.json"));
    if wav_final.exists() || json_final.exists() {
        return Err(Error::Conflict {
            message: "target WAV or sidecar already exists".to_string(),
        });
    }
    cancel.check()?;
    std::fs::create_dir_all(out_dir)?;
    let tag = uuid::Uuid::new_v4().simple().to_string();
    let wav_tmp = out_dir.join(format!(".partial_{stem}_{tag}.wav"));
    let json_tmp = out_dir.join(format!(".partial_{stem}_{tag}.json"));
    let mut guard = StagingCleanup {
        wav: wav_tmp.clone(),
        json: json_tmp.clone(),
        active: true,
    };

    wav_io::write_wav_f32(&wav_tmp, samples, sample_rate)?;
    cancel.check()?;
    let wav_bytes = std::fs::read(&wav_tmp)?;
    let sha = sha256_bytes_hex(&wav_bytes);
    let sidecar = Qwen3TtsSidecar::build(meta, sample_rate, samples.len(), &sha)?;
    let json_bytes = serde_json::to_vec_pretty(&sidecar)
        .map_err(|e| Error::validation(format!("sidecar serialization failed: {e}")))?;
    std::fs::write(&json_tmp, &json_bytes)?;
    std::fs::File::open(&wav_tmp)?.sync_all()?;
    std::fs::File::open(&json_tmp)?.sync_all()?;

    cancel.check()?;
    std::fs::rename(&wav_tmp, &wav_final)?;
    if let Err(e) = std::fs::rename(&json_tmp, &json_final) {
        let _ = std::fs::remove_file(&wav_final);
        return Err(Error::Io(e));
    }
    guard.active = false;

    Ok(AudioArtifact {
        path: wav_final,
        sample_rate,
        channels: 1,
        duration_sec: sidecar.duration_s,
        sha256: sha,
        sidecar_path: json_final,
    })
}
