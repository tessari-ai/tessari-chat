//! Pure joint sequence assembly from projected text/context and flattened image latents.

use candle_core::{DType, Device, Tensor};

use crate::error::{Error, Result};
use crate::families::image::qwen_te::rows::{gather_rows, scatter_replace_rows};

/// Expand `text_proj` rows by `repeats` and place `img_proj_all` rows into expanded `true` positions.
pub(crate) fn assemble_joint(
    text_proj: &Tensor,
    img_proj_all: &Tensor,
    expanded_joint_mask: &[bool],
    repeats: &[usize],
) -> Result<Tensor> {
    if text_proj.rank() != 2 || img_proj_all.rank() != 2 {
        return Err(Error::validation(
            "assemble_joint expects 2D text and image tensors",
        ));
    }
    let ctx_len = text_proj.dims()[0];
    let dim = text_proj.dims()[1];
    if repeats.len() < ctx_len || img_proj_all.dims()[1] != dim {
        return Err(Error::validation(
            "assemble_joint repeats/dim mismatch with text_proj",
        ));
    }
    let target_slots = repeats.len() - ctx_len;
    let zeros = Tensor::from_vec(
        vec![0.0f32; target_slots * dim],
        (target_slots, dim),
        &Device::Cpu,
    )?
    .to_device(text_proj.device())?
    .to_dtype(DType::F32)?;
    let text_dtype = text_proj.dtype();
    let zeros_t = zeros.to_dtype(text_dtype)?;
    let base = Tensor::cat(&[text_proj, &zeros_t], 0usize)?;

    let mut pick = Vec::new();
    for (r, &rep) in repeats.iter().enumerate() {
        for _ in 0..rep {
            pick.push(u32::try_from(r).map_err(|_| Error::validation("row index u32"))?);
        }
    }
    let expanded = gather_rows(&base, &pick)?;
    if expanded.dims()[0] != expanded_joint_mask.len() {
        return Err(Error::validation(format!(
            "expanded rows {} != expanded_joint_mask len {}",
            expanded.dims()[0],
            expanded_joint_mask.len()
        )));
    }
    let img_positions: Vec<usize> = expanded_joint_mask
        .iter()
        .enumerate()
        .filter_map(|(i, &m)| if m { Some(i) } else { None })
        .collect();
    scatter_replace_rows(&expanded, &img_positions, img_proj_all)
}
