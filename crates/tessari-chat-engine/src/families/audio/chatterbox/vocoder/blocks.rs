//! HiFT residual block (Snake activation + dilated weight-normed convs) and source downsampler structs.

use candle_core::Tensor;

use crate::error::Result;
use crate::families::audio::chatterbox::ops::{snake_act, ConvW};

#[derive(Debug)]
pub(crate) struct ResConvTriple {
    pub c1: ConvW,
    pub a1: Tensor,
    pub c2: ConvW,
    pub a2: Tensor,
    pub dil: usize,
    pub k: usize,
}

#[derive(Debug)]
pub(crate) struct ResBlockW {
    pub items: Vec<ResConvTriple>,
}

impl ResBlockW {
    pub(crate) fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let mut cur = x.clone();
        for it in &self.items {
            let xt = snake_act(&cur, &it.a1)?;
            let pad1 = (it.k * it.dil - it.dil) / 2;
            let conv1 = it.c1.conv1d(&xt, 1, pad1, it.dil)?;
            let act2 = snake_act(&conv1, &it.a2)?;
            let pad2 = (it.k - 1) / 2;
            let conv2 = it.c2.conv1d(&act2, 1, pad2, 1)?;
            cur = cur.broadcast_add(&conv2)?;
        }
        Ok(cur)
    }
}

#[derive(Debug)]
pub(crate) struct SourceDownW {
    pub cw: ConvW,
    pub stride: usize,
    pub pad: usize,
}

impl SourceDownW {
    pub(crate) fn apply(&self, x: &Tensor) -> Result<Tensor> {
        self.cw.conv1d(x, self.stride, self.pad, 1)
    }
}
