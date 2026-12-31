//! Qwen3-VL `PatchMerger` (`merger` pre-patch LayerNorm vs `deepstack` post-shuffle LayerNorm, erf GELU).

use std::collections::BTreeMap;

use candle_core::Tensor;

use super::super::norm::layer_norm_last_dim;
use super::linear::matmul_bias;
use crate::error::{Error, Result};

/// Forward `PatchMerger` on 2D patch rows `input_2d` (`[num_patches, hidden]`).
pub(crate) fn patch_merger(
    tensors: &BTreeMap<String, Tensor>,
    prefix: &str,
    input_2d: &Tensor,
    postshuffle_norm: bool,
    eps: f64,
    merge_area: usize,
) -> Result<Tensor> {
    if input_2d.rank() != 2 || merge_area == 0 {
        return Err(Error::validation(
            "patch_merger expects 2D input and merge_area > 0",
        ));
    }
    let n_patches = input_2d.dims()[0];
    if !n_patches.is_multiple_of(merge_area) {
        return Err(Error::validation(
            "merger input patch count not divisible by merge_area",
        ));
    }
    let m_rows = n_patches / merge_area;

    let norm_w = tensors
        .get(&format!("{prefix}.norm.weight"))
        .ok_or_else(|| Error::WeightsInvalid {
            detail: format!("missing {prefix}.norm.weight"),
        })?;
    let norm_b =
        tensors
            .get(&format!("{prefix}.norm.bias"))
            .ok_or_else(|| Error::WeightsInvalid {
                detail: format!("missing {prefix}.norm.bias"),
            })?;
    let fc1_w = tensors
        .get(&format!("{prefix}.linear_fc1.weight"))
        .ok_or_else(|| Error::WeightsInvalid {
            detail: format!("missing {prefix}.linear_fc1.weight"),
        })?;
    if fc1_w.rank() != 2 {
        return Err(Error::WeightsInvalid {
            detail: format!("{prefix}.linear_fc1.weight must be 2D"),
        });
    }
    let merged_dim = fc1_w.dims()[1];
    let expected_merged = input_2d.dims()[1]
        .checked_mul(merge_area)
        .ok_or_else(|| Error::validation("merger merged_dim overflow"))?;
    if merged_dim != expected_merged {
        return Err(Error::WeightsInvalid {
            detail: format!(
                "{prefix} fc1 input {merged_dim} != hidden*merge_area {expected_merged}"
            ),
        });
    }

    let xn = if postshuffle_norm {
        let xm = input_2d
            .contiguous()?
            .reshape((m_rows, merged_dim))?
            .contiguous()?;
        layer_norm_last_dim(&xm, norm_w, norm_b, eps)?
    } else {
        let xn_per = layer_norm_last_dim(input_2d, norm_w, norm_b, eps)?;
        xn_per.reshape((m_rows, merged_dim))?.contiguous()?
    };

    let fc1 = linear_matmul(tensors, &format!("{prefix}.linear_fc1"), &xn)?;
    let act = fc1.gelu_erf()?;
    linear_matmul(tensors, &format!("{prefix}.linear_fc2"), &act)
}

fn linear_matmul(tensors: &BTreeMap<String, Tensor>, prefix: &str, x: &Tensor) -> Result<Tensor> {
    let w = tensors
        .get(&format!("{prefix}.weight"))
        .ok_or_else(|| Error::WeightsInvalid {
            detail: format!("missing {prefix}.weight"),
        })?;
    let b = tensors
        .get(&format!("{prefix}.bias"))
        .ok_or_else(|| Error::WeightsInvalid {
            detail: format!("missing {prefix}.bias"),
        })?;
    matmul_bias(x, w, Some(b))
}
