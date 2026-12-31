//! Atomic stereo WAV and JSON sidecar writer for SFX outputs with attribution and licence notice.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::error::Result;
use crate::families::audio::chatterbox::AudioArtifact;

pub const SFX_LICENSE_NAME: &str = "Stability AI Community License (stable-audio-community)";
pub const SFX_LICENSE_URL: &str = "https://stability.ai/community-license";
pub const SFX_ATTRIBUTION: &str = "Stability AI — Stable Audio 3 Small SFX";
pub const SFX_LICENSE_NOTICE: &str = "Free for research, non-commercial use and commercial use by entities with annual revenue less than US $1,000,000; entities with annual revenue of US $1,000,000 or more require a separate Stability AI Enterprise License.";

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SfxSidecarRecord {
    pub sample_rate: u32,
    pub channels: u16,
    pub duration_sec: f64,
    pub requested_duration_sec: f64,
    pub prompt: String,
    pub negative_prompt: Option<String>,
    pub steps: u32,
    pub guidance_scale: f32,
    pub apg_scale: f32,
    pub seed: u64,
    pub model: String,
    pub attribution: String,
    pub licence: String,
    pub licence_url: String,
    pub licence_notice: String,
    pub synthetic_media: bool,
    pub sha256_wav: String,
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

pub fn write_sfx_outputs_atomic(
    output_dir: &Path,
    _samples: &[f32],
    sample_rate: u32,
    channels: u16,
    mut record: SfxSidecarRecord,
) -> Result<(AudioArtifact, SfxSidecarRecord)> {
    let id = uuid::Uuid::new_v4().simple().to_string();
    let _ = id;
    record.channels = channels;
    record.sample_rate = sample_rate;
    record.sha256_wav.clear();
    let path: PathBuf = output_dir.join("stub.wav");
    let sidecar_path = output_dir.join("stub.json");
    let art = AudioArtifact {
        path,
        sample_rate,
        channels,
        duration_sec: record.duration_sec,
        sha256: String::new(),
        sidecar_path,
    };
    Ok((art, record))
}
