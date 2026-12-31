//! Streaming `Decoder3d` pass with recursive `run_up` pair splitting and bounded output windows.

use candle_core::Tensor;

use crate::error::{Error, Result};

use super::blocks::{attention_block, cached_causal_conv, residual_block, rms_norm, StreamState};
use super::plan::{ResampleMode, UpLayer, VaePlan};
use super::resample::resample_up;
use super::weights::WanVaeWeights;

fn run_up(
    plan: &VaePlan,
    wt: &WanVaeWeights,
    layer_idx: usize,
    x: Tensor,
    stream: &mut Option<StreamState>,
    out_chunks: &mut Vec<Tensor>,
) -> Result<()> {
    if layer_idx >= plan.decoder.upsamples.len() {
        let hn = rms_norm(&x, wt.get(&plan.decoder.head_gamma_key)?)?.silu()?;
        let out = cached_causal_conv(wt, &plan.decoder.head_conv, &hn, stream)?;
        out_chunks.push(out);
        return Ok(());
    }
    let (cur, is_up3) = match &plan.decoder.upsamples[layer_idx] {
        UpLayer::Res(r) => (residual_block(wt, r, &x, stream)?, false),
        UpLayer::Resample(rs) => (
            resample_up(wt, rs, &x, stream)?,
            rs.mode == ResampleMode::Upsample3d,
        ),
    };

    if is_up3 && cur.dims()[2] > 2 {
        let base_idx = stream.as_ref().map(|st| st.feat_idx).unwrap_or(0);
        let t = cur.dims()[2];
        for frame_idx in (0..t).step_by(2) {
            let clen = (t - frame_idx).min(2);
            let chunk = cur.narrow(2, frame_idx, clen)?;
            if let Some(st) = stream.as_mut() {
                st.feat_idx = base_idx;
            }
            run_up(plan, wt, layer_idx + 1, chunk, stream, out_chunks)?;
        }
        return Ok(());
    }

    run_up(plan, wt, layer_idx + 1, cur, stream, out_chunks)
}

pub(crate) fn run_decoder(
    plan: &VaePlan,
    wt: &WanVaeWeights,
    x: &Tensor,
    stream: &mut Option<StreamState>,
) -> Result<Vec<Tensor>> {
    if let Some(st) = stream.as_mut() {
        st.feat_idx = 0;
    }
    let c1 = cached_causal_conv(wt, &plan.decoder.conv1, x, stream)?;
    let m0 = residual_block(wt, &plan.decoder.middle0, &c1, stream)?;
    let m1 = attention_block(wt, &plan.decoder.middle1, &m0)?;
    let m2 = residual_block(wt, &plan.decoder.middle2, &m1, stream)?;
    let mut out_chunks = Vec::new();
    run_up(plan, wt, 0, m2, stream, &mut out_chunks)?;
    Ok(out_chunks)
}

/// Explicit stateful decoder stream driving `decode_chunk_slices` windows one by one.
pub(crate) struct DecoderStream {
    xc: Tensor,
    stream_state: Option<StreamState>,
    slices: Vec<(usize, usize)>,
    next_chunk: usize,
    out_chunks: Vec<Tensor>,
}

impl DecoderStream {
    pub(crate) fn new(
        plan: &VaePlan,
        wt: &WanVaeWeights,
        z_mu: &Tensor,
        slices: Vec<(usize, usize)>,
    ) -> Result<Self> {
        let xc = super::blocks::conv3d_causal_raw(z_mu, None, wt, &plan.conv2)?;
        let stream_state = if slices.len() > 1 {
            Some(StreamState::new(super::topology::decoder_cache_slots(
                &plan.decoder,
            )))
        } else {
            None
        };
        Ok(Self {
            xc,
            stream_state,
            slices,
            next_chunk: 0,
            out_chunks: Vec::new(),
        })
    }

    pub(crate) fn push_next_window(&mut self, plan: &VaePlan, wt: &WanVaeWeights) -> Result<bool> {
        if self.next_chunk >= self.slices.len() {
            return Ok(false);
        }
        let (s, e) = self.slices[self.next_chunk];
        let xs = self.xc.narrow(2, s, e - s)?;
        let produced = run_decoder(plan, wt, &xs, &mut self.stream_state)?;
        self.out_chunks.extend(produced);
        self.next_chunk = self
            .next_chunk
            .checked_add(1)
            .ok_or_else(|| Error::validation("chunk index overflow"))?;
        Ok(true)
    }

    pub(crate) fn out_chunk_count(&self) -> usize {
        self.out_chunks.len()
    }

    pub(crate) fn into_raw_output(self) -> Result<Tensor> {
        if self.out_chunks.is_empty() {
            return Err(Error::validation(
                "decoder stream produced no output chunks",
            ));
        }
        let refs: Vec<&Tensor> = self.out_chunks.iter().collect();
        Ok(Tensor::cat(&refs, 2)?)
    }
}
