//! Normalized H4 Kronecker power Hadamard rotations.

use candle_core::Tensor;
use num_traits::ToPrimitive;

use crate::error::Result;
use crate::weights::common::weights_err;

/// H4 base matrix: symmetric, involutory and orthogonal.
const H4: [[f64; 4]; 4] = [
    [0.5, 0.5, 0.5, -0.5],
    [0.5, 0.5, -0.5, 0.5],
    [0.5, -0.5, 0.5, 0.5],
    [-0.5, 0.5, 0.5, 0.5],
];

/// Validate group size in {1, 4, 16, 64, 256} dividing `in_features`.
pub fn validate_group_size(group_size: usize, in_features: usize) -> Result<()> {
    if !matches!(group_size, 1 | 4 | 16 | 64 | 256) {
        return Err(weights_err(format!(
            "convrot group size {group_size} must be a power of four in 1, 4, 16, 64, 256"
        )));
    }
    if in_features == 0 || !in_features.is_multiple_of(group_size) {
        return Err(weights_err(format!(
            "convrot group size {group_size} does not divide in_features {in_features}"
        )));
    }
    Ok(())
}

/// Normalized Kronecker power H4^{⊗ n} flattened row-major (G x G).
pub fn hadamard_normalized(group_size: usize) -> Result<Vec<f32>> {
    validate_group_size(group_size, group_size)?;
    if group_size == 1 {
        return Ok(vec![1.0]);
    }
    let mut cur: Vec<Vec<f64>> = vec![vec![1.0]];
    while cur.len() < group_size {
        let n = cur.len();
        let next_n = n
            .checked_mul(4)
            .ok_or_else(|| weights_err("hadamard size overflow"))?;
        let mut next: Vec<Vec<f64>> = Vec::with_capacity(next_n);
        // Kronecker (cur ⊗ H4): row index r*4+ir, col index c*4+ic.
        for cur_row in cur.iter() {
            for h_row in H4.iter() {
                let row: Vec<f64> = cur_row
                    .iter()
                    .flat_map(|&v| h_row.iter().map(move |&h| v * h))
                    .collect();
                next.push(row);
            }
        }
        cur = next;
    }
    cur.into_iter()
        .flatten()
        .map(|v| {
            v.to_f32()
                .ok_or_else(|| weights_err("hadamard f32 conversion failed"))
        })
        .collect()
}

/// Rotate every contiguous group of size `group_size` along last dimension of `x` by H_G.
pub fn rotate_activation_groups(x: &Tensor, group_size: usize) -> Result<Tensor> {
    let in_features = x
        .dims()
        .last()
        .copied()
        .ok_or_else(|| weights_err("rotate_activation_groups requires rank >= 1"))?;
    validate_group_size(group_size, in_features)?;
    if group_size == 1 {
        return Ok(x.clone());
    }
    let rows = x
        .elem_count()
        .checked_div(group_size)
        .ok_or_else(|| weights_err("activation group rows div failed"))?;
    let flat = x.reshape((rows, group_size))?;
    let h_vals = hadamard_normalized(group_size)?;
    // Build H on CPU then move to x device to ensure dtype/device align with x
    let h_cpu = Tensor::from_vec(h_vals, (group_size, group_size), &candle_core::Device::Cpu)?;
    let ht = h_cpu.to_device(x.device())?.to_dtype(x.dtype())?;
    let out = flat.matmul(&ht)?;
    Ok(out.reshape(x.shape().clone())?)
}
