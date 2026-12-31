//! 2D matrix multiply with optional bias over vision weight tensors (weights reshaped to 2D, contiguous).

use candle_core::{DType, Tensor};

use crate::error::{Error, Result};

/// `x` (`[rows, in]`) times `w` (`[..., out*in]` reshaped `[out, in]`) transposed plus optional `bias` (`[out]`).
pub(crate) fn matmul_bias(x: &Tensor, w: &Tensor, bias: Option<&Tensor>) -> Result<Tensor> {
    if x.rank() != 2 || w.rank() < 2 || w.elem_count() == 0 {
        return Err(Error::validation(
            "matmul_bias expects 2D x and non-empty weight",
        ));
    }
    let out_c = w.dims()[0];
    let in_c = w
        .elem_count()
        .checked_div(out_c)
        .ok_or_else(|| Error::validation("matmul weight div failed"))?;
    if x.dims()[1] != in_c {
        return Err(Error::validation(format!(
            "matmul input cols {} != weight in_features {in_c}",
            x.dims()[1]
        )));
    }
    let w2 = w
        .to_dtype(DType::F32)?
        .to_device(x.device())?
        .reshape((out_c, in_c))?
        .contiguous()?;
    let wt = w2.t()?.contiguous()?;
    let mut y = x.to_dtype(DType::F32)?.contiguous()?.matmul(&wt)?;
    if let Some(b) = bias {
        let bt = b
            .to_dtype(DType::F32)?
            .to_device(y.device())?
            .reshape((1usize, b.elem_count()))?;
        y = y.broadcast_add(&bt)?;
    }
    Ok(y)
}
