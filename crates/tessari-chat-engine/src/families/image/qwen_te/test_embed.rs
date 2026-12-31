//! INT8 signed row dequant and inverse Hadamard (`embed_tokens` convrot) unit tests.

use candle_core::{Device, Tensor};
use num_traits::ToPrimitive;

use super::embed::{dequantize_i8_row_bytes, invert_embed_rotation};
use crate::error::{Error, Result};
use crate::weights::convrot::rotate_activation_groups;

fn max_diff(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| f64::from((x - y).abs()))
        .fold(0.0f64, f64::max)
}

#[test]
fn te_dequantize_i8_row_signed_bytes_exact() -> Result<()> {
    let got = dequantize_i8_row_bytes(&[0x00, 0x01, 0xFF, 0x80, 0x7F], 0.5);
    assert_eq!(got, vec![0.0, 0.5, -0.5, -64.0, 63.5]);
    Ok(())
}

#[test]
fn te_inverse_hadamard_recovers_e_and_missing_rotation_fails() -> Result<()> {
    for (rows, group) in [(5usize, 4usize), (3usize, 256usize)] {
        let cols = group;
        let mut vals = Vec::with_capacity(rows * cols);
        for r in 0..rows {
            for c in 0..cols {
                let u = (r * 31 + c * 17 + 3) % 97;
                let f = u.to_f32().ok_or_else(|| Error::validation("u to f32"))?;
                vals.push(f * 0.03125 - 1.5);
            }
        }
        let e = Tensor::from_vec(vals, (rows, cols), &Device::Cpu)?;
        let e_rot = rotate_activation_groups(&e, group)?;
        let recovered = invert_embed_rotation(&e_rot, true, group)?;
        let e_vec = e.flatten_all()?.to_vec1::<f32>()?;
        let rec_vec = recovered.flatten_all()?.to_vec1::<f32>()?;
        let d_rec = max_diff(&rec_vec, &e_vec);
        assert!(
            d_rec < 1e-4,
            "inverse Hadamard recovery diff {d_rec} >= 1e-4 (rows={rows}, G={group})"
        );

        let missing = invert_embed_rotation(&e_rot, false, group)?;
        let d_miss = max_diff(&missing.flatten_all()?.to_vec1::<f32>()?, &e_vec);
        assert!(
            d_miss > 1e-2,
            "missing inverse rotation must differ > 1e-2, got {d_miss}"
        );
    }
    Ok(())
}
