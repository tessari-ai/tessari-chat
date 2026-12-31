//! F0 pitch predictor (5 weight-normed Conv1d+ELU layers and linear absolute projection).

use candle_core::Tensor;

use crate::error::{Error, Result};
use crate::families::audio::chatterbox::ops::{elu_s, linear, ConvW};

#[derive(Debug)]
pub(crate) struct F0Predictor {
    pub convs: Vec<ConvW>,
    pub clf_w: Tensor,
    pub clf_b: Tensor,
}

impl F0Predictor {
    /// Predicts fundamental frequency `[B, T]` from mel `x` `[B, 80, T]` (`abs(linear(elu(conv chain)))`).
    pub(crate) fn predict(&self, x: &Tensor) -> Result<Tensor> {
        if x.dims().len() != 3 || self.convs.len() != 5 {
            return Err(Error::validation(
                "F0Predictor expects 5 convs and 3D mel input",
            ));
        }
        let mut h = x.clone();
        for cw in &self.convs {
            let c = cw.conv1d(&h, 1, 1, 1)?;
            h = elu_s(&c)?;
        }
        let ht = h.transpose(1, 2)?.contiguous()?;
        let y = linear(&ht, &self.clf_w, Some(&self.clf_b))?.squeeze(2)?;
        Ok(y.abs()?)
    }
}
