//! Stride-aware contiguous byte gather using iterative odometer (no recursion).

use crate::error::Result;

use super::types::TensorRebuildSpec;
use crate::weights::common::weights_err;

fn is_contiguous(shape: &[usize], strides: &[usize]) -> bool {
    let mut expected = 1usize;
    for i in (0..shape.len()).rev() {
        if shape[i] > 1 && strides[i] != expected {
            return false;
        }
        expected = expected.saturating_mul(shape[i]);
    }
    true
}

pub(crate) fn gather_contiguous_bytes(
    storage: &[u8],
    elem_size: usize,
    spec: &TensorRebuildSpec,
) -> Result<Vec<u8>> {
    if shape_elem_count(&spec.shape)? == 0 {
        if spec.offset > storage.len() / elem_size {
            return Err(weights_err("empty tensor storage_offset out of range"));
        }
        return Ok(Vec::new());
    }
    let numel_out = shape_elem_count(&spec.shape)?;
    let total_out_bytes = numel_out
        .checked_mul(elem_size)
        .ok_or_else(|| weights_err("output tensor byte size overflow"))?;

    if is_contiguous(&spec.shape, &spec.strides) {
        let start = spec
            .offset
            .checked_mul(elem_size)
            .ok_or_else(|| weights_err("storage start byte offset overflow"))?;
        let end = start
            .checked_add(total_out_bytes)
            .ok_or_else(|| weights_err("storage end byte offset overflow"))?;
        if end > storage.len() {
            return Err(weights_err(format!(
                "contiguous tensor range [{start}, {end}) exceeds storage bytes {}",
                storage.len()
            )));
        }
        return storage
            .get(start..end)
            .map(<[u8]>::to_vec)
            .ok_or_else(|| weights_err("slice out of range"));
    }

    // Non-contiguous gather via iterative odometer over indices of each axis.
    let mut byte_strides = Vec::with_capacity(spec.strides.len());
    for s in &spec.strides {
        byte_strides.push(
            s.checked_mul(elem_size)
                .ok_or_else(|| weights_err("byte stride overflow"))?,
        );
    }
    let base_byte = spec
        .offset
        .checked_mul(elem_size)
        .ok_or_else(|| weights_err("base byte offset overflow"))?;
    let mut indices = vec![0usize; spec.shape.len()];
    let mut out = vec![0u8; total_out_bytes];
    let mut out_pos = 0usize;

    for _ in 0..numel_out {
        let mut src_pos = base_byte;
        for d in 0..spec.shape.len() {
            let contrib = indices[d]
                .checked_mul(byte_strides[d])
                .ok_or_else(|| weights_err("stride contribution overflow"))?;
            src_pos = src_pos
                .checked_add(contrib)
                .ok_or_else(|| weights_err("storage byte position overflow"))?;
        }
        let src_end = src_pos
            .checked_add(elem_size)
            .ok_or_else(|| weights_err("element end byte overflow"))?;
        let dst_end = out_pos
            .checked_add(elem_size)
            .ok_or_else(|| weights_err("dest byte position overflow"))?;
        let src_slice = storage
            .get(src_pos..src_end)
            .ok_or_else(|| weights_err("strided read exceeds storage byte length"))?;
        let dst_slice = out
            .get_mut(out_pos..dst_end)
            .ok_or_else(|| weights_err("output buffer index out of range"))?;
        dst_slice.copy_from_slice(src_slice);
        out_pos = dst_end;

        // Advance odometer from innermost axis outward.
        let mut carry = true;
        for d in (0..indices.len()).rev() {
            if !carry {
                break;
            }
            indices[d] = indices[d]
                .checked_add(1)
                .ok_or_else(|| weights_err("odometer index overflow"))?;
            if indices[d] < spec.shape[d] {
                carry = false;
            } else {
                indices[d] = 0;
            }
        }
    }
    Ok(out)
}

fn shape_elem_count(shape: &[usize]) -> Result<usize> {
    let mut n = 1usize;
    for d in shape {
        n = n
            .checked_mul(*d)
            .ok_or_else(|| weights_err("shape element count overflow"))?;
    }
    Ok(n)
}
