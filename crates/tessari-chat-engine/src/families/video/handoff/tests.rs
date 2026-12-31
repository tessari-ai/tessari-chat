//! Non-ignored Handoff surface compile/runtime unit test (`w007_handoff_types_unit`).

use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use candle_core::Device;

use super::{VideoArtifact, VideoBackend, VideoMode, VideoRequest, WanT2VEngine, WanVaceEngine};
use crate::error::{Error, Result};
use crate::job::SeedSpec;
use crate::media_io::container::{probe_video, VideoEncoder};
use crate::media_io::extract_video_frame;
use crate::prompt::RuleSelection;

struct TmpDir(PathBuf);
impl Drop for TmpDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn assert_backend<T: VideoBackend>(_: &T) {}

#[test]
fn w007_handoff_types_unit() -> Result<()> {
    let def_t = VideoRequest::default();
    assert_eq!(def_t.mode, VideoMode::TextToVideo);
    assert_eq!(def_t.fps, 16);
    assert_eq!(def_t.steps, 8);
    assert!((def_t.cfg - 1.0).abs() < 1e-6);

    let req_t = VideoRequest::for_mode(VideoMode::TextToVideo);
    let req_e = VideoRequest::for_mode(VideoMode::EditVideo);
    assert_eq!(req_e.mode, VideoMode::EditVideo);
    assert_eq!(req_e.fps, 16);
    assert_eq!(req_e.steps, 16);
    assert!((req_e.cfg - 4.0).abs() < 1e-6);

    // Compile-time field types verification (typed bindings).
    let _: VideoMode = req_t.mode;
    let _: &str = req_t.prompt.as_str();
    let _: &str = req_t.negative_prompt.as_str();
    let _: &str = req_t.style.as_str();
    let _: Option<RuleSelection> = req_e.composition_rules.clone();
    let _: u32 = req_e.width;
    let _: u32 = req_e.height;
    let _: u32 = req_e.frames;
    let _: u32 = req_e.fps;
    let _: u32 = req_e.steps;
    let _: f32 = req_e.cfg;
    let _: SeedSpec = req_e.seed;
    let _: Option<PathBuf> = req_e.source_video.clone();
    let _: Option<PathBuf> = req_e.reference_image.clone();

    // Engine default-style constructors and getters + VideoBackend impl bound.
    let eng_t = WanT2VEngine::new(Device::Cpu);
    let eng_v = WanVaceEngine::new(Device::Cpu);
    assert_backend(&eng_t);
    assert_backend(&eng_v);
    assert!(matches!(eng_t.device(), Device::Cpu));
    assert!(matches!(eng_v.device(), Device::Cpu));

    // Typed VideoArtifact field types check via dummy value (no file access).
    let sample_art = VideoArtifact {
        mp4_path: PathBuf::from("/tmp/x.mp4"),
        poster_png_path: PathBuf::from("/tmp/x_p.png"),
        thumb_png_path: PathBuf::from("/tmp/x_t.png"),
        recipe_json_path: PathBuf::from("/tmp/x.json"),
        width: 64,
        height: 64,
        frames: 13,
        fps: 16,
        sha256: "ab".to_string(),
        duration_ms: 813,
    };
    let _: &PathBuf = &sample_art.mp4_path;
    assert_eq!(sample_art.duration_ms, 813);

    // Tiny procedural clip encoded with our VideoEncoder -> probe_video and extract_video_frame.
    let ns = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|e| Error::validation(format!("clock: {e}")))?
        .as_nanos();
    let dir =
        TmpDir(std::env::temp_dir().join(format!("w007_handoff_unit_{}_{ns}", std::process::id())));
    fs::create_dir_all(&dir.0)?;
    let roots = vec![dir.0.clone()];
    let frames: u32 = 13;
    let rgb = vec![96u8; 64 * 64 * 3 * frames as usize];
    let mp4 = dir.0.join("handoff tiny clip.mp4");
    VideoEncoder::new(64, 64, 16)?.encode_mp4(
        &rgb,
        frames,
        &mp4,
        &roots,
        &crate::cancel::CancelToken::new(),
    )?;

    let pr = probe_video(&mp4, &roots)?;
    assert_eq!((pr.width, pr.height, pr.nb_read_frames), (64, 64, 13));
    let img = extract_video_frame(&mp4, 3)?;
    assert_eq!((img.width(), img.height()), (64, 64));
    Ok(())
}
