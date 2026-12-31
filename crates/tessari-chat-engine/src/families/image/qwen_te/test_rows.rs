//! Pure row gather/replace/add helpers tested on hand-computed matrices.

use candle_core::{Device, Tensor};

use super::rows::{add_at_positions, gather_rows, scatter_replace_rows};
use crate::error::{Error, Result};

fn to_rows(t: &Tensor) -> Result<Vec<Vec<f32>>> {
    Ok(t.to_vec2::<f32>()?)
}

#[test]
fn te_gather_rows_exact_order_with_duplicates() -> Result<()> {
    let x = Tensor::from_vec(
        vec![10.0f32, 11.0, 20.0, 21.0, 30.0, 31.0],
        (3usize, 2usize),
        &Device::Cpu,
    )?;
    let got = gather_rows(&x, &[2, 0, 2])?;
    assert_eq!(
        to_rows(&got)?,
        vec![vec![30.0, 31.0], vec![10.0, 11.0], vec![30.0, 31.0]]
    );
    Ok(())
}

#[test]
fn te_scatter_replace_rows_exact_and_refusal() -> Result<()> {
    let x = Tensor::from_vec(
        vec![10.0f32, 11.0, 20.0, 21.0, 30.0, 31.0],
        (3usize, 2usize),
        &Device::Cpu,
    )?;
    let vals = Tensor::from_vec(
        vec![100.0f32, 101.0, 200.0, 201.0],
        (2usize, 2usize),
        &Device::Cpu,
    )?;
    let got = scatter_replace_rows(&x, &[0, 2], &vals)?;
    assert_eq!(
        to_rows(&got)?,
        vec![vec![100.0, 101.0], vec![20.0, 21.0], vec![200.0, 201.0]]
    );

    let one_row = Tensor::from_vec(vec![5.0f32, 6.0], (1usize, 2usize), &Device::Cpu)?;
    let bad = scatter_replace_rows(&x, &[0, 2], &one_row);
    assert!(
        matches!(bad, Err(Error::Validation { .. })),
        "wrong replacement row count must fail with Validation, got {bad:?}"
    );
    Ok(())
}

#[test]
fn te_add_at_positions_masked_add_exact() -> Result<()> {
    let x = Tensor::from_vec(
        vec![10.0f32, 11.0, 20.0, 21.0, 30.0, 31.0],
        (1usize, 3usize, 2usize),
        &Device::Cpu,
    )?;
    let vals = Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0], (2usize, 2usize), &Device::Cpu)?;
    let got = add_at_positions(&x, &[0, 2], &vals)?;
    assert_eq!(got.dims(), &[1, 3, 2]);
    let flat = got.reshape((3usize, 2usize))?.to_vec2::<f32>()?;
    assert_eq!(
        flat,
        vec![vec![11.0, 13.0], vec![20.0, 21.0], vec![33.0, 35.0]]
    );

    let bad = add_at_positions(&x, &[0, 1], &vals.narrow(0usize, 0, 1)?);
    assert!(matches!(bad, Err(Error::Validation { .. })));
    Ok(())
}
