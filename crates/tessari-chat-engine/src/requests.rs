//! Typed backend-neutral photo, video and audio request payloads.

use serde::{Deserialize, Serialize};

use crate::contract::{ImageParams, JobPayload, MusicParams, SfxParams, SpeechParams, VideoParams};
use crate::error::Result;
use crate::job::SeedSpec;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PhotoMode {
    TextToImage,
    ImageEdit,
    Reference,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VideoMode {
    TextToVideo,
    EditVideo,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AudioMode {
    Speech,
    Music,
    SoundEffect,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PhotoRequest {
    pub mode: PhotoMode,
    pub prompt: String,
    pub negative_prompt: Option<String>,
    pub width: u32,
    pub height: u32,
    pub steps: u32,
    pub cfg: f64,
    pub seed: SeedSpec,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VideoRequest {
    pub mode: VideoMode,
    pub prompt: String,
    pub negative_prompt: Option<String>,
    pub width: u32,
    pub height: u32,
    pub frames: u32,
    pub fps: u32,
    pub steps: u32,
    pub cfg: f64,
    pub seed: SeedSpec,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AudioRequest {
    pub mode: AudioMode,
    pub text_or_prompt: String,
    pub language: Option<String>,
    pub voice: Option<String>,
    pub style_instruct: Option<String>,
    pub duration_sec: Option<f64>,
    pub steps: u32,
    pub seed: SeedSpec,
}

impl PhotoRequest {
    pub fn to_payload(&self) -> Result<JobPayload> {
        let p = JobPayload::Image(ImageParams {
            prompt: self.prompt.clone(),
            negative_prompt: self.negative_prompt.clone(),
            width: self.width,
            height: self.height,
            steps: self.steps,
            cfg: self.cfg,
            seed: self.seed,
            variations: 1,
        });
        p.validate()?;
        Ok(p)
    }
}

impl VideoRequest {
    pub fn to_payload(&self) -> Result<JobPayload> {
        let p = JobPayload::Video(VideoParams {
            prompt: self.prompt.clone(),
            negative_prompt: self.negative_prompt.clone(),
            width: self.width,
            height: self.height,
            frames: self.frames,
            fps: self.fps,
            steps: self.steps,
            cfg: self.cfg,
            seed: self.seed,
        });
        p.validate()?;
        Ok(p)
    }
}

impl AudioRequest {
    pub fn to_payload(&self) -> Result<JobPayload> {
        let p = match self.mode {
            AudioMode::Speech => JobPayload::Speech(SpeechParams {
                text: self.text_or_prompt.clone(),
                language: self.language.clone().unwrap_or_else(|| "auto".to_string()),
                voice: self.voice.clone(),
                style_instruct: self.style_instruct.clone(),
                exaggeration: 0.5,
                cfg_weight: 0.5,
                temperature: 0.8,
                seed: self.seed,
            }),
            AudioMode::Music => JobPayload::Music(MusicParams {
                tags: self.text_or_prompt.clone(),
                lyrics: String::new(),
                language: self.language.clone().unwrap_or_else(|| "en".to_string()),
                duration_sec: self.duration_sec.unwrap_or(15.0),
                bpm: None,
                keyscale: None,
                timesignature: None,
                steps: if self.steps == 0 { 30 } else { self.steps },
                seed: self.seed,
            }),
            AudioMode::SoundEffect => JobPayload::Sfx(SfxParams {
                prompt: self.text_or_prompt.clone(),
                negative_prompt: None,
                duration_sec: self.duration_sec.unwrap_or(5.0),
                steps: if self.steps == 0 { 8 } else { self.steps },
                seed: self.seed,
            }),
        };
        p.validate()?;
        Ok(p)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::Error;

    #[test]
    fn photo_video_audio_requests_convert_to_exact_typed_payloads() -> Result<()> {
        let p = PhotoRequest {
            mode: PhotoMode::TextToImage,
            prompt: "portrait".into(),
            negative_prompt: None,
            width: 1024,
            height: 1024,
            steps: 20,
            cfg: 4.0,
            seed: SeedSpec::Fixed(7),
        };
        assert!(matches!(
            p.to_payload()?,
            JobPayload::Image(ImageParams {
                width: 1024,
                variations: 1,
                ..
            })
        ));
        let v = VideoRequest {
            mode: VideoMode::EditVideo,
            prompt: "move".into(),
            negative_prompt: None,
            width: 512,
            height: 512,
            frames: 33,
            fps: 16,
            steps: 8,
            cfg: 4.0,
            seed: SeedSpec::Fixed(1),
        };
        assert!(matches!(
            v.to_payload()?,
            JobPayload::Video(VideoParams {
                frames: 33,
                fps: 16,
                ..
            })
        ));
        let s = AudioRequest {
            mode: AudioMode::Speech,
            text_or_prompt: "Привет".into(),
            language: Some("ru".into()),
            voice: Some("vivian".into()),
            style_instruct: Some("Calm and warm".into()),
            duration_sec: None,
            steps: 0,
            seed: SeedSpec::Fixed(42),
        };
        match s.to_payload()? {
            JobPayload::Speech(SpeechParams {
                language,
                voice,
                style_instruct,
                ..
            }) => {
                assert_eq!(language, "ru");
                assert_eq!(voice.as_deref(), Some("vivian"));
                assert_eq!(style_instruct.as_deref(), Some("Calm and warm"));
            }
            other => {
                return Err(Error::validation(format!(
                    "expected Speech payload, got {other:?}"
                )))
            }
        }
        let fx = AudioRequest {
            mode: AudioMode::SoundEffect,
            text_or_prompt: "chime".into(),
            language: None,
            voice: None,
            style_instruct: None,
            duration_sec: Some(5.0),
            steps: 8,
            seed: SeedSpec::Fixed(42),
        };
        assert!(matches!(
            fx.to_payload()?,
            JobPayload::Sfx(SfxParams {
                duration_sec: 5.0,
                ..
            })
        ));
        let m = AudioRequest {
            mode: AudioMode::Music,
            text_or_prompt: "synthwave".into(),
            language: Some("en".into()),
            voice: None,
            style_instruct: None,
            duration_sec: Some(15.0),
            steps: 30,
            seed: SeedSpec::Fixed(3),
        };
        assert!(matches!(
            m.to_payload()?,
            JobPayload::Music(MusicParams {
                duration_sec: 15.0,
                ..
            })
        ));
        Ok(())
    }
}
