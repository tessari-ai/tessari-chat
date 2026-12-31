//! Audio file reading and safe temporary-then-rename WAV writing with bounded decode guards.

use std::io::Read as _;
use std::path::{Path, PathBuf};

use num_traits::ToPrimitive;

use super::decode::decode_audio;
use crate::error::{Error, Result};

/// Maximum compressed or WAV input file size accepted for decoding (100 MiB).
pub const MAX_AUDIO_FILE_BYTES: u64 = 100 * 1024 * 1024;
/// Maximum decoded audio duration accepted from an input container (10 minutes).
pub const MAX_AUDIO_DURATION_SECS: u64 = 600;

/// Mono floating-point audio waveform with sample rate.
#[derive(Debug, Clone, PartialEq)]
pub struct AudioPcm {
    /// Mono waveform samples in normalized float range.
    pub samples: Vec<f32>,
    /// Sample rate in hertz.
    pub sample_rate: u32,
}

/// Writes mono 32-bit float WAV safely via a temporary file and final rename commit step.
///
/// Refuses non-finite samples and zero sample rate before touching the filesystem.
pub fn write_wav_f32(path: &Path, samples: &[f32], sample_rate: u32) -> Result<()> {
    if sample_rate == 0 {
        return Err(Error::validation("WAV sample rate must be positive"));
    }
    if samples.is_empty() {
        return Err(Error::validation("refusing to write empty WAV"));
    }
    if !samples.iter().all(|s| s.is_finite()) {
        return Err(Error::validation(
            "refusing to write non-finite samples to WAV",
        ));
    }
    let parent = match path.parent() {
        Some(p) => p,
        None => Path::new("."),
    };
    std::fs::create_dir_all(parent)?;
    let tmp_path = parent.join(format!(".tmp_{}.wav", uuid::Uuid::new_v4().simple()));
    let write_res = write_wav_tmp(&tmp_path, samples, sample_rate);
    if let Err(e) = write_res {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(e);
    }
    if let Err(e) = std::fs::rename(&tmp_path, path) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(Error::Io(e));
    }
    Ok(())
}

fn write_wav_tmp(tmp_path: &Path, samples: &[f32], sample_rate: u32) -> Result<()> {
    let spec = hound::WavSpec {
        channels: 1,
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

/// Reads a RIFF/WAV file into mono float samples (`i16` scaled by `1/32768`).
pub fn read_wav(path: &Path) -> Result<AudioPcm> {
    let file_bytes = std::fs::metadata(path)?.len();
    check_decode_limits(file_bytes, 0, 24_000, 1)?;

    let mut reader = hound::WavReader::open(path)
        .map_err(|e| Error::validation(format!("invalid WAV header: {e}")))?;
    let spec = reader.spec();
    if spec.sample_rate == 0 || spec.channels == 0 {
        return Err(Error::validation(
            "WAV header has zero sample rate or channels",
        ));
    }
    let declared_frames = u64::from(reader.duration());
    check_decode_limits(file_bytes, declared_frames, spec.sample_rate, spec.channels)?;

    let mut values = Vec::new();
    match spec.sample_format {
        hound::SampleFormat::Float => {
            for s in reader.samples::<f32>() {
                let v = s.map_err(|e| Error::validation(format!("WAV float decode error: {e}")))?;
                if !v.is_finite() {
                    return Err(Error::validation("WAV contains non-finite float sample"));
                }
                values.push(v);
            }
        }
        hound::SampleFormat::Int if spec.bits_per_sample <= 16 => {
            for s in reader.samples::<i16>() {
                let v = s.map_err(|e| Error::validation(format!("WAV i16 decode error: {e}")))?;
                values.push(f32::from(v) / 32_768.0);
            }
        }
        hound::SampleFormat::Int => {
            let mut scale = 1.0f32;
            for _ in 0..spec.bits_per_sample.saturating_sub(1).min(31) {
                scale *= 2.0;
            }
            for s in reader.samples::<i32>() {
                let v = s.map_err(|e| Error::validation(format!("WAV i32 decode error: {e}")))?;
                values.push(v.to_f32().unwrap_or(0.0) / scale);
            }
        }
    }

    let n_ch = usize::from(spec.channels);
    let mono = if n_ch == 1 {
        values
    } else {
        if !values.len().is_multiple_of(n_ch) {
            return Err(Error::validation(
                "WAV interleaved sample count not divisible by channels",
            ));
        }
        let denom = n_ch.to_f32().unwrap_or(1.0);
        values
            .chunks_exact(n_ch)
            .map(|c| c.iter().copied().sum::<f32>() / denom)
            .collect()
    };
    let out_len =
        u64::try_from(mono.len()).map_err(|_| Error::validation("sample count overflow"))?;
    check_decode_limits(file_bytes, out_len, spec.sample_rate, 1)?;
    Ok(AudioPcm {
        samples: mono,
        sample_rate: spec.sample_rate,
    })
}

/// Decodes a local audio file (WAV, MP3 or MP4/M4A) into bounded mono float PCM.
pub fn read_audio(path: &Path) -> Result<AudioPcm> {
    let file_bytes = std::fs::metadata(path)?.len();
    check_decode_limits(file_bytes, 0, 24_000, 1)?;
    let mut f = std::fs::File::open(path)?;
    let mut head = [0u8; 12];
    let n = f.read(&mut head)?;
    drop(f);
    let is_riff = n >= 12 && &head[..4] == b"RIFF";
    let wav_ext = path
        .extension()
        .and_then(|s| s.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("wav"));
    if is_riff || wav_ext {
        read_wav(path)
    } else {
        decode_audio(path)
    }
}

/// Pure pre-allocation guard checking byte size, channel count and duration bounds.
///
/// `claimed_frames` counts sample frames per channel. Returns `ErrorCategory::Validation`
/// on any cap violation and never allocates memory.
pub fn check_decode_limits(
    file_bytes: u64,
    claimed_frames: u64,
    sample_rate: u32,
    channels: u16,
) -> Result<()> {
    if sample_rate == 0 || channels == 0 {
        return Err(Error::validation(
            "zero sample rate or channel count in header",
        ));
    }
    if file_bytes > MAX_AUDIO_FILE_BYTES {
        return Err(Error::validation("audio input exceeds 100 MiB file cap"));
    }
    let max_frames = MAX_AUDIO_DURATION_SECS
        .checked_mul(u64::from(sample_rate))
        .ok_or_else(|| Error::validation("max duration frame computation overflow"))?;
    if claimed_frames > max_frames {
        return Err(Error::validation(
            "audio input exceeds 10 minute duration cap",
        ));
    }
    Ok(())
}

/// Builds a collision-free `.wav` path directly inside `output_dir` with a random UUID name.
pub fn unique_wav_path(output_dir: &Path) -> PathBuf {
    output_dir.join(format!("{}.wav", uuid::Uuid::new_v4().simple()))
}
