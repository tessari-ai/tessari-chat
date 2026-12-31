//! Unit tests for bounded WAV IO, MP3 decode, hostile headers and output path safety.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use super::wav_io::{
    check_decode_limits, read_audio, read_wav, unique_wav_path, write_wav_f32, AudioPcm,
    MAX_AUDIO_DURATION_SECS, MAX_AUDIO_FILE_BYTES,
};
use crate::error::ErrorCategory;

struct ScratchDir(PathBuf);

impl ScratchDir {
    fn new(tag: &str) -> Self {
        let p =
            std::env::temp_dir().join(format!("tch_w005_{tag}_{}", uuid::Uuid::new_v4().simple()));
        std::fs::create_dir_all(&p).expect("create scratch dir");
        Self(p)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for ScratchDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn test_audio_wav_f32_roundtrip_within_1e_6_and_hound_readable() {
    let dir = ScratchDir::new("wav_f32");
    let wav_path = dir.path().join("tone.wav");
    let mut state: u64 = 42;
    let samples: Vec<f32> = (0..4_096)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            (((state >> 32) as i32) as f32) / 2_147_483_648.0 * 0.8
        })
        .collect();

    let wr = write_wav_f32(&wav_path, &samples, 24_000);
    assert!(wr.is_ok(), "write_wav_f32 failed: {wr:?}");
    assert!(
        wav_path.is_file(),
        "WAV file must exist on disk after write"
    );

    let mut hreader = hound::WavReader::open(&wav_path).expect("hound opens emitted WAV");
    let spec = hreader.spec();
    assert_eq!(spec.channels, 1);
    assert_eq!(spec.sample_rate, 24_000);
    assert_eq!(spec.bits_per_sample, 32);
    assert_eq!(spec.sample_format, hound::SampleFormat::Float);
    let hvals: Vec<f32> = hreader
        .samples::<f32>()
        .map(|s| s.expect("hound f32 sample"))
        .collect();
    assert_eq!(hvals.len(), samples.len());

    let pcm: AudioPcm = read_wav(&wav_path).expect("read_wav reads emitted WAV");
    assert_eq!(pcm.sample_rate, 24_000);
    assert_eq!(pcm.samples.len(), samples.len());
    for (a, b) in pcm.samples.iter().zip(samples.iter()) {
        assert!(
            (a - b).abs() < 1e-6,
            "roundtrip sample diff {}",
            (a - b).abs()
        );
    }
}

#[test]
fn test_audio_wav_i16_read_scaling_max_convention() {
    let dir = ScratchDir::new("wav_i16");
    let wav_path = dir.path().join("i16.wav");
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: 24_000,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut w = hound::WavWriter::create(&wav_path, spec).expect("create i16 wav");
    for v in [0i16, 32_767, -32_768, 16_384, -16_384] {
        w.write_sample(v).expect("write i16 sample");
    }
    w.finalize().expect("finalize i16 wav");

    let pcm = read_wav(&wav_path).expect("read_wav i16");
    let expected = [0.0, 32_767.0 / 32_768.0, -1.0, 16_384.0 / 32_768.0, -0.5];
    assert_eq!(pcm.samples.len(), expected.len());
    for (got, exp) in pcm.samples.iter().zip(expected.iter()) {
        assert!(
            (got - exp).abs() < 1e-6,
            "i16 scaling mismatch {got} vs {exp}"
        );
    }
    assert!((1.0 - pcm.samples[1]).abs() < 1.0 / 32_767.0);
}

#[test]
fn test_audio_wav_rejects_non_finite_samples_without_files() {
    let dir = ScratchDir::new("wav_nan");
    for (idx, bad) in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY]
        .into_iter()
        .enumerate()
    {
        let target = dir.path().join(format!("bad_{idx}.wav"));
        let res = write_wav_f32(&target, &[0.1, bad, -0.2], 24_000);
        assert!(res.is_err(), "non-finite sample {bad} must be refused");
        assert_eq!(res.unwrap_err().category(), ErrorCategory::Validation);
        assert!(
            !target.exists(),
            "refused write left file {}",
            target.display()
        );
    }
    let count = std::fs::read_dir(dir.path()).expect("list dir").count();
    assert_eq!(count, 0, "zero files must remain in scratch dir");
}

#[test]
fn test_audio_decode_bomb_header_guard_on_pure_seam() {
    assert!(check_decode_limits(48_000, 24_000, 24_000, 1).is_ok());
    let max_frames = MAX_AUDIO_DURATION_SECS * 24_000;
    assert!(check_decode_limits(48_000, max_frames, 24_000, 1).is_ok());
    assert!(check_decode_limits(MAX_AUDIO_FILE_BYTES, 24_000, 24_000, 1).is_ok());

    let cases = [
        (MAX_AUDIO_FILE_BYTES + 1, 24_000, 24_000, 1u16),
        (1_024, u64::MAX, 24_000, 1u16),
        (2_048, max_frames + 1, 24_000, 1u16),
        (2_048, 600, 0, 1u16),
        (2_048, 600, 24_000, 0u16),
    ];
    for (fb, frames, sr, ch) in cases {
        let r = check_decode_limits(fb, frames, sr, ch);
        assert!(
            r.is_err(),
            "hostile header ({fb}, {frames}, {sr}, {ch}) accepted"
        );
        assert_eq!(r.unwrap_err().category(), ErrorCategory::Validation);
    }
    assert!(check_decode_limits(48_000, 24_000, 24_000, 1).is_ok());
}

#[test]
fn test_audio_hostile_wav_file_refused_and_valid_decode_recovers() {
    let dir = ScratchDir::new("hostile_wav");
    let good = dir.path().join("good.wav");
    write_wav_f32(&good, &[0.1, -0.2, 0.3, -0.4], 24_000).expect("write valid wav");
    assert!(read_wav(&good).is_ok(), "baseline valid wav must decode");

    let hostile = dir.path().join("hostile.wav");
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&40u32.to_le_bytes());
    bytes.extend_from_slice(b"WAVEfmt ");
    bytes.extend_from_slice(&16u32.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&24_000u32.to_le_bytes());
    bytes.extend_from_slice(&48_000u32.to_le_bytes());
    bytes.extend_from_slice(&2u16.to_le_bytes());
    bytes.extend_from_slice(&16u16.to_le_bytes());
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&0x7FFF_FFF0u32.to_le_bytes());
    std::fs::write(&hostile, &bytes).expect("write hostile header");

    let hr = read_wav(&hostile);
    assert!(hr.is_err(), "hostile huge data chunk header accepted");
    assert_eq!(hr.unwrap_err().category(), ErrorCategory::Validation);
    assert!(
        read_wav(&good).is_ok(),
        "decode recovers after refusing hostile header"
    );
}

#[test]
fn test_audio_mp3_fixture_decodes_to_finite_non_silent_mono() {
    let dir = ScratchDir::new("mp3_decode");
    let mp3_path = dir.path().join("tone.mp3");
    std::fs::write(
        &mp3_path,
        include_bytes!("chatterbox/fixtures/tone_test.mp3"),
    )
    .expect("write embedded mp3 fixture");

    let decoded = read_audio(&mp3_path);
    assert!(decoded.is_ok(), "mp3 fixture decode failed: {decoded:?}");
    let pcm = decoded.unwrap_or(AudioPcm {
        samples: Vec::new(),
        sample_rate: 0,
    });
    assert_eq!(pcm.sample_rate, 24_000, "mp3 stream sample rate");
    assert!(
        pcm.samples.len() >= 28_000 && pcm.samples.len() <= 44_000,
        "unexpected mp3 sample count {}",
        pcm.samples.len()
    );
    assert!(
        pcm.samples.iter().all(|s| s.is_finite()),
        "mp3 samples finite"
    );
    let n = pcm.samples.len().max(1) as f32;
    let rms = (pcm.samples.iter().map(|s| s * s).sum::<f32>() / n).sqrt();
    assert!(rms > 0.05, "decoded mp3 must be non-silent, rms={rms}");
}

#[test]
fn test_audio_unique_wav_path_is_unique_uuid_without_separators() {
    let out_dir = Path::new("/tmp/chatterbox_out_test");
    let mut names = BTreeSet::new();
    for _ in 0..8 {
        let p = unique_wav_path(out_dir);
        assert_eq!(p.parent(), Some(out_dir));
        assert_eq!(p.extension().and_then(|s| s.to_str()), Some("wav"));
        let name = p
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or_default()
            .to_string();
        assert!(!name.contains("..") && !name.contains('/'));
        assert!(names.insert(p), "duplicate generated filename {name}");
    }
    assert_eq!(names.len(), 8);
}
