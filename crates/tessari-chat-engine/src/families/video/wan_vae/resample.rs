//! Spatial and temporal resampling with exact streaming cache state transitions.

use candle_core::Tensor;

use crate::error::{Error, Result};

use super::blocks::{
    conv2d_run, conv3d_causal_raw, from_frame_batch, to_frame_batch, CacheEntry, StreamState,
    CACHE_T,
};
use super::plan::{ResampleMode, ResampleSpec};
use super::weights::WanVaeWeights;

fn last_frames(x: &Tensor, n: usize) -> Result<Tensor> {
    let t = x.dims()[2];
    let len = t.min(n);
    Ok(x.narrow(2, t - len, len)?.contiguous()?)
}

/// Interleaves first and second channel halves of `time_conv` output into alternating time frames.
pub(crate) fn interleave_time_halves(tc: &Tensor) -> Result<Tensor> {
    let d = tc.dims();
    if d.len() != 5 || d[1] < 2 || !d[1].is_multiple_of(2) {
        return Err(Error::validation(
            "interleave_time_halves expects [B, 2C, T, H, W]",
        ));
    }
    let (bd, c, t, h, w) = (d[0], d[1] / 2, d[2], d[3], d[4]);
    let first_half = tc.narrow(1, 0, c)?;
    let second_half = tc.narrow(1, c, c)?;
    let out_t = t
        .checked_mul(2)
        .ok_or_else(|| Error::validation("interleaved time length overflow"))?;
    Ok(Tensor::stack(&[&first_half, &second_half], 3)?.reshape((bd, c, out_t, h, w))?)
}

pub(crate) fn resample_spatial(
    wt: &WanVaeWeights,
    spec: &ResampleSpec,
    x: &Tensor,
) -> Result<Tensor> {
    super::blocks::ensure_channels(x, spec.spatial.in_c, &spec.prefix)?;
    let (x4, b, t) = to_frame_batch(x)?;
    let y4 = match spec.mode {
        ResampleMode::Upsample2d | ResampleMode::Upsample3d => {
            let d = x4.dims();
            let out_h = d[2]
                .checked_mul(2)
                .ok_or_else(|| Error::validation("upsample height overflow"))?;
            let out_w = d[3]
                .checked_mul(2)
                .ok_or_else(|| Error::validation("upsample width overflow"))?;
            let up4 = x4.upsample_nearest2d(out_h, out_w)?;
            conv2d_run(wt, &spec.spatial, &up4)?
        }
        ResampleMode::Downsample2d | ResampleMode::Downsample3d => {
            conv2d_run(wt, &spec.spatial, &x4)?
        }
    };
    from_frame_batch(&y4, b, t)
}

pub(crate) fn resample_down(
    wt: &WanVaeWeights,
    spec: &ResampleSpec,
    x: &Tensor,
    stream: &mut Option<StreamState>,
    final_flag: bool,
) -> Result<Option<Tensor>> {
    let mut cur = resample_spatial(wt, spec, x)?;
    if spec.mode != ResampleMode::Downsample3d {
        return Ok(Some(cur));
    }
    let Some(st) = stream.as_mut() else {
        return Ok(Some(cur));
    };
    let tc_spec = spec
        .time_conv
        .as_ref()
        .ok_or_else(|| Error::validation("downsample3d missing time_conv spec"))?;
    let idx = st.feat_idx;
    if idx.checked_add(1).is_none() || idx + 1 >= st.slots.len() {
        return Err(Error::validation(
            "downsample3d cache slot index out of bounds",
        ));
    }
    if st.slots[idx].is_none() {
        st.slots[idx] = Some(CacheEntry::Tensor(cur.clone()));
        st.feat_idx = idx
            .checked_add(2)
            .ok_or_else(|| Error::validation("feat_idx overflow"))?;
        return Ok(Some(cur));
    }

    let prev_last = match st.slots[idx].take() {
        Some(CacheEntry::Tensor(prev_sp)) => {
            let pt = prev_sp.dims()[2];
            prev_sp.narrow(2, pt - 1, 1)?
        }
        _ => return Err(Error::validation("downsample3d cache slot expected tensor")),
    };
    let cur_t = cur.dims()[2];
    let cache_x = cur.narrow(2, cur_t - 1, 1)?.contiguous()?;
    let cat_in = Tensor::cat(&[&prev_last, &cur], 2)?;
    cur = conv3d_causal_raw(&cat_in, None, wt, tc_spec)?;
    st.slots[idx] = Some(CacheEntry::Tensor(cache_x));

    match st.slots[idx + 1].take() {
        None => {}
        Some(CacheEntry::Tensor(deferred)) => {
            cur = Tensor::cat(&[&deferred, &cur], 2)?;
        }
        Some(CacheEntry::Rep) => {
            return Err(Error::validation(
                "unexpected Rep in deferred downsample slot",
            ));
        }
    }
    st.feat_idx = idx
        .checked_add(2)
        .ok_or_else(|| Error::validation("feat_idx overflow"))?;

    if cur.dims()[2] == 1 && !final_flag {
        st.slots[idx + 1] = Some(CacheEntry::Tensor(cur));
        return Ok(None);
    }
    Ok(Some(cur))
}

pub(crate) fn resample_up(
    wt: &WanVaeWeights,
    spec: &ResampleSpec,
    x: &Tensor,
    stream: &mut Option<StreamState>,
) -> Result<Tensor> {
    let mut cur = x.clone();
    if spec.mode == ResampleMode::Upsample3d {
        let tc_spec = spec
            .time_conv
            .as_ref()
            .ok_or_else(|| Error::validation("upsample3d missing time_conv spec"))?;
        if let Some(st) = stream.as_mut() {
            let idx = st.feat_idx;
            let slot_entry = st
                .slots
                .get_mut(idx)
                .ok_or_else(|| Error::validation("upsample3d cache slot index out of bounds"))?;
            match slot_entry {
                None => {
                    *slot_entry = Some(CacheEntry::Rep);
                    st.feat_idx = idx
                        .checked_add(1)
                        .ok_or_else(|| Error::validation("feat_idx overflow"))?;
                }
                Some(entry) => {
                    let cache_x = last_frames(x, CACHE_T)?;
                    let tc_out = match &*entry {
                        CacheEntry::Rep => conv3d_causal_raw(x, None, wt, tc_spec)?,
                        CacheEntry::Tensor(prev) => conv3d_causal_raw(x, Some(prev), wt, tc_spec)?,
                    };
                    st.slots[idx] = Some(CacheEntry::Tensor(cache_x));
                    st.feat_idx = idx
                        .checked_add(1)
                        .ok_or_else(|| Error::validation("feat_idx overflow"))?;
                    cur = interleave_time_halves(&tc_out)?;
                }
            }
        }
    }
    resample_spatial(wt, spec, &cur)
}
