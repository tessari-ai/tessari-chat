//! Streaming `Encoder3d` pass with temporal feature cache and deferred downsample slots.

use candle_core::Tensor;

use crate::error::Result;

use super::blocks::{attention_block, cached_causal_conv, residual_block, rms_norm, StreamState};
use super::plan::{DownLayer, VaePlan};
use super::resample::resample_down;
use super::weights::WanVaeWeights;

pub(crate) fn run_encoder(
    plan: &VaePlan,
    wt: &WanVaeWeights,
    x: &Tensor,
    stream: &mut Option<StreamState>,
    final_flag: bool,
) -> Result<Option<Tensor>> {
    if let Some(st) = stream.as_mut() {
        st.feat_idx = 0;
    }
    let mut cur = cached_causal_conv(wt, &plan.encoder.conv1, x, stream)?;
    for layer in &plan.encoder.downsamples {
        match layer {
            DownLayer::Res(r) => {
                cur = residual_block(wt, r, &cur, stream)?;
            }
            DownLayer::Resample(rs) => match resample_down(wt, rs, &cur, stream, final_flag)? {
                Some(y) => cur = y,
                None => return Ok(None),
            },
        }
    }
    cur = residual_block(wt, &plan.encoder.middle0, &cur, stream)?;
    cur = attention_block(wt, &plan.encoder.middle1, &cur)?;
    cur = residual_block(wt, &plan.encoder.middle2, &cur, stream)?;
    let hn = rms_norm(&cur, wt.get(&plan.encoder.head_gamma_key)?)?.silu()?;
    let out = cached_causal_conv(wt, &plan.encoder.head_conv, &hn, stream)?;
    Ok(Some(out))
}
