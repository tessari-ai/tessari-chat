//! Recurrent LSTM cell and multi-layer sequence recurrence with `i, f, g, o` gate order.

use candle_core::{DType, Tensor};

use crate::error::{Error, Result};

/// Weight tensors of one LSTM layer (gate-major rows `i, f, g, o`).
#[derive(Debug, Clone)]
pub struct LstmLayerWeights {
    /// Input-to-hidden weight `[4*H, input]`.
    pub w_ih: Tensor,
    /// Hidden-to-hidden weight `[4*H, H]`.
    pub w_hh: Tensor,
    /// Input projection bias `[4*H]`.
    pub b_ih: Tensor,
    /// Recurrent hidden bias `[4*H]`.
    pub b_hh: Tensor,
}

/// Outputs of a stacked LSTM forward pass.
#[derive(Debug, Clone)]
pub struct LstmSequenceOutput {
    /// Full sequence output of the last layer with shape `[B, T, H]`.
    pub seq_last: Tensor,
    /// Final hidden state per layer (`num_layers` tensors of shape `[B, H]`).
    pub h_last: Vec<Tensor>,
    /// Final cell state per layer (`num_layers` tensors of shape `[B, H]`).
    pub c_last: Vec<Tensor>,
}

fn sigmoid_t(t: &Tensor) -> candle_core::Result<Tensor> {
    t.neg()?.exp()?.affine(1.0, 1.0)?.recip()
}

/// Executes one recurrent LSTM step with both biases summed and gate order `i, f, g, o`.
pub fn lstm_cell_step(
    x: &Tensor,
    h_prev: &Tensor,
    c_prev: &Tensor,
    weights: &LstmLayerWeights,
    hidden: usize,
) -> Result<(Tensor, Tensor)> {
    if hidden == 0
        || x.dims().len() != 2
        || h_prev.dims() != [x.dims()[0], hidden]
        || c_prev.dims() != [x.dims()[0], hidden]
    {
        return Err(Error::validation("lstm_cell_step shape mismatch"));
    }
    let gates = x
        .matmul(&weights.w_ih.t()?)?
        .broadcast_add(&weights.b_ih)?
        .broadcast_add(
            &h_prev
                .matmul(&weights.w_hh.t()?)?
                .broadcast_add(&weights.b_hh)?,
        )?;
    let h2 = hidden
        .checked_mul(2)
        .ok_or_else(|| Error::validation("hidden*2 overflow"))?;
    let h3 = hidden
        .checked_mul(3)
        .ok_or_else(|| Error::validation("hidden*3 overflow"))?;
    let gi = sigmoid_t(&gates.narrow(1, 0, hidden)?)?;
    let gf = sigmoid_t(&gates.narrow(1, hidden, hidden)?)?;
    let gg = gates.narrow(1, h2, hidden)?.tanh()?;
    let go = sigmoid_t(&gates.narrow(1, h3, hidden)?)?;
    let c_new = gf
        .broadcast_mul(c_prev)?
        .broadcast_add(&gi.broadcast_mul(&gg)?)?;
    let h_new = go.broadcast_mul(&c_new.tanh()?)?;
    Ok((h_new, c_new))
}

/// Runs stacked LSTM layers over a batch-first sequence tensor of shape `[B, T, I]`.
pub fn lstm_sequence_forward(
    layers: &[LstmLayerWeights],
    x: &Tensor,
    hidden: usize,
) -> Result<LstmSequenceOutput> {
    let dims = x.dims();
    if layers.is_empty() || hidden == 0 || dims.len() != 3 || dims[1] == 0 {
        return Err(Error::validation(
            "lstm_sequence_forward requires non-empty layers and [B,T,I] input",
        ));
    }
    let (b_sz, t_len) = (dims[0], dims[1]);
    let mut cur_x = x.clone();
    let mut h_last = Vec::with_capacity(layers.len());
    let mut c_last = Vec::with_capacity(layers.len());
    for lw in layers {
        let mut h = Tensor::zeros((b_sz, hidden), DType::F32, x.device())?;
        let mut c = Tensor::zeros((b_sz, hidden), DType::F32, x.device())?;
        let mut steps = Vec::with_capacity(t_len);
        for t in 0..t_len {
            let xt = cur_x.narrow(1, t, 1)?.squeeze(1)?.contiguous()?;
            let (hn, cn) = lstm_cell_step(&xt, &h, &c, lw, hidden)?;
            h = hn;
            c = cn;
            steps.push(h.unsqueeze(1)?);
        }
        cur_x = Tensor::cat(&steps, 1)?;
        h_last.push(h);
        c_last.push(c);
    }
    Ok(LstmSequenceOutput {
        seq_last: cur_x,
        h_last,
        c_last,
    })
}
