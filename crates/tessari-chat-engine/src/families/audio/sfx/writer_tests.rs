//! Cluster SFX-G staged-rename WAV and sidecar writer tests.

use crate::error::Error;
use crate::families::audio::qwen3_tts::{sha256_bytes_hex, sha256_file_hex};

use super::config::StableAudioConfig;
use super::sidecar::{write_sfx_outputs_atomic, SfxSidecarRecord};

type Res<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[test]
fn atomic_writer_stereo_wav_sidecar_sha_and_typed_record() -> Res<()> {
    let cfg = StableAudioConfig::from_json_bytes(include_bytes!("fixtures/model_config.json"))?;
    let dir = std::env::temp_dir().join(format!("sfx-wav-{}", uuid::Uuid::new_v4().simple()));
    std::fs::create_dir_all(&dir)?;

    let mut samples = Vec::new();
    for _ in 0..500 {
        samples.push(0.25f32);
        samples.push(-0.25f32);
    }
    samples[0] = 2.5f32;
    let rec = SfxSidecarRecord {
        prompt: "metallic chime".to_string(),
        duration_sec: 5.25,
        requested_duration_sec: 5.25,
        seed: 42,
        ..Default::default()
    };

    let (art, sidecar) = write_sfx_outputs_atomic(&dir, &samples, cfg.sample_rate, 2, rec)?;
    assert!(
        art.path.is_file() && art.sidecar_path.is_file(),
        "writer must create final WAV and JSON files"
    );
    assert_eq!(art.channels, 2);
    assert_eq!(art.sample_rate, cfg.sample_rate);
    assert_eq!(sidecar.sha256_wav, art.sha256);
    let disk_sha = sha256_file_hex(&art.path)?;
    assert_eq!(
        sidecar.sha256_wav, disk_sha,
        "sidecar sha256_wav must equal actual file sha256"
    );
    let bytes = std::fs::read(&art.path)?;
    assert_eq!(
        art.sha256,
        sha256_bytes_hex(&bytes),
        "independent byte hash must match"
    );

    let reader = hound::WavReader::open(&art.path).map_err(|e| format!("wav open: {e}"))?;
    let spec = reader.spec();
    assert_eq!(spec.channels, 2);
    assert_eq!(spec.sample_rate, cfg.sample_rate);
    assert_eq!(spec.bits_per_sample, 32);
    assert_eq!(spec.sample_format, hound::SampleFormat::Float);
    let mut reader = reader;
    let decoded: Vec<f32> = reader
        .samples::<f32>()
        .map(|s| s.map_err(|e| format!("wav read: {e}")))
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| e.to_string())?;
    assert_eq!(decoded.len(), samples.len());
    assert_eq!(decoded[1], -0.25);

    let text = std::fs::read_to_string(&art.sidecar_path)?;
    let parsed: SfxSidecarRecord = serde_json::from_str(&text)?;
    assert_eq!(parsed.sha256_wav, art.sha256);
    assert!(parsed.synthetic_media);
    assert!(parsed.attribution.contains("Stability AI"));
    assert!(!parsed.licence.is_empty());
    assert!(parsed.licence_url.starts_with("https://"));
    assert!(parsed.licence_notice.contains("1,000,000"));
    assert_eq!(parsed.duration_sec, 5.25);
    assert_eq!(parsed.seed, 42);

    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}

#[test]
fn atomic_writer_refuses_nonfinite_and_leaves_dir_empty() -> Res<()> {
    let dir = std::env::temp_dir().join(format!("sfx-badwav-{}", uuid::Uuid::new_v4().simple()));
    std::fs::create_dir_all(&dir)?;

    let r_nan = write_sfx_outputs_atomic(
        &dir,
        &[0.1, f32::NAN, 0.2],
        44_100,
        2,
        SfxSidecarRecord::default(),
    );
    assert!(matches!(r_nan, Err(Error::Validation { .. })));
    assert_eq!(std::fs::read_dir(&dir)?.count(), 0);

    let r_inf = write_sfx_outputs_atomic(
        &dir,
        &[0.1, f32::INFINITY],
        44_100,
        2,
        SfxSidecarRecord::default(),
    );
    assert!(matches!(r_inf, Err(Error::Validation { .. })));
    assert_eq!(std::fs::read_dir(&dir)?.count(), 0);

    let r_empty = write_sfx_outputs_atomic(&dir, &[], 44_100, 2, SfxSidecarRecord::default());
    assert!(matches!(r_empty, Err(Error::Validation { .. })));
    assert_eq!(std::fs::read_dir(&dir)?.count(), 0);

    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}
