//! `embed_tokens` INT8 row dequantization and inverse convrot Hadamard handling.

use std::collections::{BTreeMap, BTreeSet};

use candle_core::{DType, Device, Tensor};
use safetensors::Dtype;

use crate::error::{Error, Result};
use crate::weights::convrot::{parse_comfy_quant, rotate_activation_groups, validate_group_size};
use crate::weights::safetensors::SafetensorsSource;

/// Dequantize one I8 row of bytes with a single tensorwise row scale (`f32(i8(b)) * scale`).
pub(crate) fn dequantize_i8_row_bytes(q_bytes: &[u8], scale: f32) -> Vec<f32> {
    q_bytes
        .iter()
        .map(|&b| f32::from(i8::from_le_bytes([b])) * scale)
        .collect()
}

/// Undo convrot rotation on dequantized embedding rows (`R` symmetric involutory Hadamard `G`).
pub(crate) fn invert_embed_rotation(
    rows: &Tensor,
    convrot: bool,
    group_size: usize,
) -> Result<Tensor> {
    if convrot {
        rotate_activation_groups(rows, group_size)
    } else {
        Ok(rows.clone())
    }
}

/// Load unique `input_ids` rows of `model.embed_tokens.weight` via bounded byte seeks and invert Hadamard.
///
/// Returns F32 tensor `[1, seq_len, hidden]` on `device`.
pub(crate) fn lookup_embed_tokens(
    source: &SafetensorsSource,
    input_ids: &[u32],
    device: &Device,
) -> Result<Tensor> {
    let wkey = "model.embed_tokens.weight";
    let skey = "model.embed_tokens.weight_scale";
    let cq_key = "model.embed_tokens.comfy_quant";
    if source.dtype(wkey)? != Dtype::I8 {
        return Err(Error::WeightsInvalid {
            detail: "model.embed_tokens.weight expected I8 convrot storage dtype".to_string(),
        });
    }
    let dims = source.shape(wkey)?;
    if dims.len() != 2 || dims[0] == 0 || dims[1] == 0 {
        return Err(Error::WeightsInvalid {
            detail: "embed_tokens weight shape must be [vocab, hidden] non-empty".to_string(),
        });
    }
    let vocab = dims[0];
    let hidden = dims[1];
    if input_ids.is_empty() {
        return Err(Error::validation(
            "input_ids must not be empty for embedding lookup",
        ));
    }
    let vocab_u64 = u64::try_from(vocab).map_err(|_| Error::validation("vocab u64"))?;
    let hidden_u64 = u64::try_from(hidden).map_err(|_| Error::validation("hidden u64"))?;

    let cq_cfg = parse_comfy_quant(&source.raw_bytes(cq_key)?)?;
    let convrot = cq_cfg.convrot.unwrap_or(false);
    let group_size = cq_cfg.convrot_groupsize.unwrap_or(256);
    if convrot {
        validate_group_size(group_size, hidden)?;
    }

    let scales: Vec<f32> = source
        .tensor_as(skey, DType::F32, &Device::Cpu)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    if scales.len() != vocab {
        return Err(Error::WeightsInvalid {
            detail: format!("embed weight_scale count {} != vocab {vocab}", scales.len()),
        });
    }

    let unique: BTreeSet<u32> = input_ids.iter().copied().collect();
    for &tid in &unique {
        if u64::from(tid) >= vocab_u64 {
            return Err(Error::validation(format!(
                "token id {tid} out of vocab range {vocab}"
            )));
        }
    }

    let cap = unique
        .len()
        .checked_mul(hidden)
        .ok_or_else(|| Error::validation("embed row buffer capacity overflow"))?;
    let mut flat = Vec::with_capacity(cap);
    let mut row_index: BTreeMap<u32, usize> = BTreeMap::new();
    for (u_idx, &tid) in unique.iter().enumerate() {
        let byte_off = u64::from(tid)
            .checked_mul(hidden_u64)
            .ok_or_else(|| Error::validation("embed row byte offset overflow"))?;
        let raw = source.raw_bytes_range(wkey, byte_off, hidden_u64)?;
        let tid_usize = usize::try_from(tid).map_err(|_| Error::validation("token id usize"))?;
        let scale = *scales
            .get(tid_usize)
            .ok_or_else(|| Error::validation("scale index"))?;
        flat.extend_from_slice(&dequantize_i8_row_bytes(&raw, scale));
        row_index.insert(tid, u_idx);
    }

    let u_count = row_index.len();
    let rows = Tensor::from_vec(flat, (u_count, hidden), &Device::Cpu)?.to_device(device)?;
    let unrot = invert_embed_rotation(&rows, convrot, group_size)?;

    let mut seq_indices = Vec::with_capacity(input_ids.len());
    for &id in input_ids {
        let ui = row_index
            .get(&id)
            .copied()
            .ok_or_else(|| Error::validation("token missing from unique row map"))?;
        seq_indices
            .push(u32::try_from(ui).map_err(|_| Error::validation("unique index u32 overflow"))?);
    }
    let idx_t = Tensor::from_vec(seq_indices, input_ids.len(), &Device::Cpu)?.to_device(device)?;
    let gathered = unrot.index_select(&idx_t, 0usize)?.contiguous()?;
    Ok(gathered.reshape((1usize, input_ids.len(), hidden))?)
}
