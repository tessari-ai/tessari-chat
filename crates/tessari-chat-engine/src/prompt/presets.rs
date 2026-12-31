//! Size presets, duration presets and auto-latent size scaling.

use num_traits::ToPrimitive;

use super::data;

pub use super::data::VIDEO_EDIT_SIZES;

/// Exact preset lookup in `SIZES` returning `(width, height)`.
pub fn find_size_dims(size_label: &str) -> Option<(u32, u32)> {
    data::SIZES
        .iter()
        .find(|(label, _, _)| *label == size_label)
        .map(|(_, w, h)| (*w, *h))
}

/// Reference `_auto_latent_size`: preset lookup or ~1 MP scale keeping aspect rounded to /32 min 64.
pub fn auto_latent_size(size_label: &str, orig_w: u32, orig_h: u32) -> (u32, u32) {
    if let Some((w, h)) = find_size_dims(size_label) {
        return (w, h);
    }
    let area = u64::from(orig_w).saturating_mul(u64::from(orig_h)).max(1);
    let area_f = area.to_f64().unwrap_or(1.0);
    let scale = (1_048_576.0_f64 / area_f).powf(0.5);
    let w_est = (f64::from(orig_w) * scale).trunc().to_u64().unwrap_or(0);
    let h_est = (f64::from(orig_h) * scale).trunc().to_u64().unwrap_or(0);
    let w_dim = ((w_est / 32) * 32).max(64);
    let h_dim = ((h_est / 32) * 32).max(64);
    (
        u32::try_from(w_dim).unwrap_or(64),
        u32::try_from(h_dim).unwrap_or(64),
    )
}

/// Lookup video size `(width, height)` by exact label in `VIDEO_SIZES`.
pub fn find_video_size(size_label: &str) -> Option<(u32, u32)> {
    data::VIDEO_SIZES
        .iter()
        .find(|(label, _, _)| *label == size_label)
        .map(|(_, w, h)| (*w, *h))
}

/// Lookup Wan duration frame count by exact label in `VIDEO_DURATIONS` (`33`, `49`, `81`).
pub fn find_video_duration_frames(duration_label: &str) -> Option<u32> {
    data::VIDEO_DURATIONS
        .iter()
        .find(|(label, _)| *label == duration_label)
        .map(|(_, frames)| *frames)
}
