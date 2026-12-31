//! Container/codec audio decoding via pure-Rust Symphonia streams with per-packet budget checks.

use std::path::Path;

use num_traits::ToPrimitive;
use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::DecoderOptions;
use symphonia::core::errors::Error as SymError;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::{MediaSourceStream, MediaSourceStreamOptions};
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;

use super::wav_io::{check_decode_limits, AudioPcm};
use crate::error::{Error, Result};

/// Decodes a non-RIFF local audio stream to mono float PCM with `<=10 min` decoded cap.
pub fn decode_audio(path: &Path) -> Result<AudioPcm> {
    let file_bytes = std::fs::metadata(path)?.len();
    check_decode_limits(file_bytes, 0, 24_000, 1)?;

    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|s| s.to_str()) {
        hint.with_extension(ext);
    }
    let file = std::fs::File::open(path)?;
    let mss = MediaSourceStream::new(Box::new(file), MediaSourceStreamOptions::default());
    let probed = symphonia::default::get_probe()
        .format(
            &hint,
            mss,
            &FormatOptions::default(),
            &MetadataOptions::default(),
        )
        .map_err(|e| Error::validation(format!("audio container probe failed: {e}")))?;
    let mut format = probed.format;

    let (track_id, track_params, track_sr) = {
        let track = format
            .tracks()
            .iter()
            .find(|t| t.codec_params.sample_rate.is_some())
            .ok_or_else(|| Error::validation("no decodable audio track in container"))?;
        (
            track.id,
            track.codec_params.clone(),
            track.codec_params.sample_rate,
        )
    };
    let mut decoder = symphonia::default::get_codecs()
        .make(&track_params, &DecoderOptions::default())
        .map_err(|e| Error::validation(format!("cannot initialize audio decoder: {e}")))?;

    let mut out_samples: Vec<f32> = Vec::new();
    let mut total_frames: u64 = 0;
    let mut sample_rate: u32 = track_sr.unwrap_or(0);
    let mut packets_read: u32 = 0;

    loop {
        let packet = match format.next_packet() {
            Ok(p) => p,
            Err(SymError::IoError(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(SymError::ResetRequired) => {
                return Err(Error::validation("audio stream required mid-file reset"));
            }
            Err(e) => return Err(Error::validation(format!("audio packet read failed: {e}"))),
        };
        packets_read = packets_read.saturating_add(1);
        if packets_read > 5_000_000 {
            return Err(Error::validation(
                "audio stream exceeded packet count safety cap",
            ));
        }
        if packet.track_id() != track_id {
            continue;
        }
        let decoded = match decoder.decode(&packet) {
            Ok(d) => d,
            Err(SymError::DecodeError(_)) => continue,
            Err(e) => return Err(Error::validation(format!("audio frame decode failed: {e}"))),
        };
        let spec = *decoded.spec();
        if spec.rate == 0 || spec.channels.count() == 0 {
            return Err(Error::validation(
                "decoded audio frame has invalid rate or channels",
            ));
        }
        let src_frames = decoded.frames();
        let frames_here = u64::try_from(src_frames)
            .map_err(|_| Error::validation("decoded frame count overflow"))?;
        total_frames = total_frames
            .checked_add(frames_here)
            .ok_or_else(|| Error::validation("total decoded frames overflow"))?;
        check_decode_limits(file_bytes, total_frames, spec.rate, 1)?;

        let cap_u64 = u64::try_from(decoded.capacity())
            .map_err(|_| Error::validation("decoded capacity conversion failed"))?;
        let mut sbuf = SampleBuffer::<f32>::new(cap_u64, spec);
        sbuf.copy_interleaved_ref(decoded);
        let interleaved = sbuf.samples();
        let n_ch = spec.channels.count();
        let n_fr = decoded_frames_from_buffer(interleaved.len(), n_ch)?;
        if n_fr != src_frames {
            return Err(Error::validation("sample buffer frame count mismatch"));
        }
        let inv_ch = 1.0f32
            / n_ch
                .to_f32()
                .ok_or_else(|| Error::validation("channel count f32 overflow"))?;
        out_samples.reserve(n_fr);
        for frame in interleaved.chunks_exact(n_ch) {
            let mean = frame.iter().copied().sum::<f32>() * inv_ch;
            if !mean.is_finite() {
                return Err(Error::validation(
                    "decoded audio produced non-finite sample",
                ));
            }
            out_samples.push(mean);
        }
        sample_rate = spec.rate;
    }

    if out_samples.is_empty() || sample_rate == 0 {
        return Err(Error::validation(
            "decoded audio stream produced zero samples",
        ));
    }
    Ok(AudioPcm {
        samples: out_samples,
        sample_rate,
    })
}

fn decoded_frames_from_buffer(total_samples: usize, channels: usize) -> Result<usize> {
    if channels == 0 || !total_samples.is_multiple_of(channels) {
        return Err(Error::validation(
            "decoded interleaved buffer not divisible by channels",
        ));
    }
    Ok(total_samples / channels)
}
