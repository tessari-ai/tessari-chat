//! Temporal window schedules and peak-window budget bounds for chunked encode and decode.

use crate::error::{Error, Result};

use super::config::validate_frames_4k_plus_1;

/// Maximum number of latent frames in one outer decode window.
pub const MAX_CHUNK_LATENT_FRAMES: usize = 2;

/// Computes `(start, end)` pixel frame slices `[0:1]` then length-2 slices over a `4k + 1` frame count.
pub fn encode_chunk_slices(pixel_frames: usize) -> Result<Vec<(usize, usize)>> {
    let t = validate_frames_4k_plus_1(pixel_frames)?;
    let mut out = vec![(0usize, 1usize)];
    let mut start = 1usize;
    while start < t {
        let end = start
            .checked_add(2)
            .ok_or_else(|| Error::validation("encode chunk bound overflow"))?
            .min(t);
        if end <= start {
            return Err(Error::validation("invalid encode chunk window"));
        }
        out.push((start, end));
        start = end;
    }
    Ok(out)
}

/// Computes `(start, end)` latent frame slices `[0:1]` then length-`<=2` slices for `latent_frames`.
pub fn decode_chunk_slices(latent_frames: usize) -> Result<Vec<(usize, usize)>> {
    if latent_frames == 0 {
        return Err(Error::validation("latent_frames must be positive"));
    }
    let mut out = vec![(0usize, 1usize)];
    let mut start = 1usize;
    while start < latent_frames {
        let end = start
            .checked_add(2)
            .ok_or_else(|| Error::validation("decode chunk bound overflow"))?
            .min(latent_frames);
        if end <= start {
            return Err(Error::validation("invalid decode chunk window"));
        }
        out.push((start, end));
        start = end;
    }
    Ok(out)
}

pub(crate) fn peak_window_latent_frames(slices: &[(usize, usize)]) -> usize {
    let mut peak = 0usize;
    for &(s, e) in slices {
        peak = peak.max(e.saturating_sub(s));
    }
    peak
}
