//! Pure row gather, replace and masked-add helpers via `index_select` (no in-place tensor mutation).

use candle_core::{Device, Tensor};

use crate::error::{Error, Result};

/// Gather rows of 2D `x` (`[rows, cols]`) in order of `indices` (`u32` indices on `x.device()`).
pub(crate) fn gather_rows(x: &Tensor, indices: &[u32]) -> Result<Tensor> {
    if x.rank() != 2 {
        return Err(Error::validation("gather_rows expects 2D tensor"));
    }
    if indices.is_empty() {
        return Ok(x.narrow(0usize, 0, 0)?.contiguous()?);
    }
    let idx_t =
        Tensor::from_vec(indices.to_vec(), indices.len(), &Device::Cpu)?.to_device(x.device())?;
    let xc = x.contiguous()?;
    Ok(xc.index_select(&idx_t, 0usize)?.contiguous()?)
}

fn validate_slots(
    seq: usize,
    slot_positions: &[usize],
    cols_values: usize,
    cols_x: usize,
) -> Result<()> {
    if cols_values != cols_x {
        return Err(Error::validation(format!(
            "row helper column mismatch: values {cols_values} vs x {cols_x}"
        )));
    }
    let mut seen = std::collections::BTreeSet::new();
    for &p in slot_positions {
        if p >= seq {
            return Err(Error::validation(format!(
                "slot position {p} out of bounds (seq {seq})"
            )));
        }
        if !seen.insert(p) {
            return Err(Error::validation(format!("duplicate slot position {p}")));
        }
    }
    Ok(())
}

/// Replace rows of 2D `x` at `slot_positions` with rows of `values_2d` in order.
pub(crate) fn scatter_replace_rows(
    x: &Tensor,
    slot_positions: &[usize],
    values_2d: &Tensor,
) -> Result<Tensor> {
    if x.rank() != 2 || values_2d.rank() != 2 {
        return Err(Error::validation("scatter_replace_rows expects 2D tensors"));
    }
    let seq = x.dims()[0];
    if values_2d.dims()[0] != slot_positions.len() {
        return Err(Error::validation(format!(
            "replacement row count mismatch: {} values rows for {} slot positions",
            values_2d.dims()[0],
            slot_positions.len()
        )));
    }
    validate_slots(seq, slot_positions, values_2d.dims()[1], x.dims()[1])?;
    if slot_positions.is_empty() {
        return Ok(x.clone());
    }
    let pool = Tensor::cat(&[x, values_2d], 0usize)?;
    let mut pick = Vec::with_capacity(seq);
    let mut map = vec![None; seq];
    for (k, &p) in slot_positions.iter().enumerate() {
        map[p] = Some(seq + k);
    }
    for (p, entry) in map.iter().enumerate() {
        let src = entry.unwrap_or(p);
        pick.push(u32::try_from(src).map_err(|_| Error::validation("row index u32 overflow"))?);
    }
    gather_rows(&pool, &pick)
}

/// Add `values_2d` rows into `x` (`[1, seq, cols]` or 2D) at `slot_positions`, leaving other rows unchanged.
pub(crate) fn add_at_positions(
    x: &Tensor,
    slot_positions: &[usize],
    values_2d: &Tensor,
) -> Result<Tensor> {
    let (x2, was_3d) = match x.rank() {
        2 => (x.clone(), false),
        3 if x.dims()[0] == 1 => (x.squeeze(0usize)?.contiguous()?, true),
        _ => {
            return Err(Error::validation(
                "add_at_positions expects [1, seq, C] or 2D input",
            ))
        }
    };
    if values_2d.rank() != 2 {
        return Err(Error::validation("values_2d must be 2D"));
    }
    let seq = x2.dims()[0];
    if values_2d.dims()[0] != slot_positions.len() {
        return Err(Error::validation(format!(
            "masked add row count mismatch: {} values rows for {} slots",
            values_2d.dims()[0],
            slot_positions.len()
        )));
    }
    validate_slots(seq, slot_positions, values_2d.dims()[1], x2.dims()[1])?;
    if slot_positions.is_empty() {
        return Ok(x.clone());
    }
    let zero_row = values_2d.narrow(0usize, 0, 1)?.affine(0.0, 0.0)?;
    let pool = Tensor::cat(&[&zero_row, values_2d], 0usize)?;
    let mut pick = vec![0u32; seq];
    for (k, &p) in slot_positions.iter().enumerate() {
        let idx = k
            .checked_add(1)
            .ok_or_else(|| Error::validation("slot offset overflow"))?;
        pick[p] = u32::try_from(idx).map_err(|_| Error::validation("slot u32 overflow"))?;
    }
    let aligned = gather_rows(&pool, &pick)?;
    let sum = x2.broadcast_add(&aligned)?;
    if was_3d {
        Ok(sum.unsqueeze(0usize)?.contiguous()?)
    } else {
        Ok(sum.contiguous()?)
    }
}
