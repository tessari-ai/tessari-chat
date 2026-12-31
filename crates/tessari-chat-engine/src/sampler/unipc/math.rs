//! Pure f32 UniPC marginal schedule math and B(h) coefficients (`predict_x0 = true`).
//!
//! Marginals and coefficients are computed in `f32` matching the reference `uni_pc`
//! pipeline (`timesteps` and `marginal_*` tensors in `float32`): at small `t`, f32
//! `1 - exp(2*log_mean_coeff)` rounding is part of reference `uni_pc` numerics.

use crate::error::{Error, Result};

use super::UniPcVariant;

pub(super) struct BhCoeffs {
    pub b_h: f32,
    pub h_phi_1: f32,
    pub rhos_p: Vec<f32>,
    pub rhos_c: Vec<f32>,
}

pub(super) fn log_mean_coeff(t: f32) -> f32 {
    0.5 * (1.0 / (t * t + 1.0)).ln()
}

pub(super) fn marginal_alpha(t: f32) -> f32 {
    log_mean_coeff(t).exp()
}

fn log_std(t: f32) -> f32 {
    let lmc = log_mean_coeff(t);
    0.5 * (1.0 - (2.0 * lmc).exp()).max(0.0).ln()
}

pub(super) fn marginal_std(t: f32) -> f32 {
    log_std(t).exp()
}

pub(super) fn marginal_lambda(t: f32) -> f32 {
    log_mean_coeff(t) - log_std(t)
}

pub(super) fn bh_coeffs(
    order: usize,
    variant: UniPcVariant,
    rks_with_one: &[f32],
    h: f32,
) -> Result<BhCoeffs> {
    if order == 0 || rks_with_one.len() != order {
        return Err(Error::validation(
            "UniPC rks length must equal positive order",
        ));
    }
    if !h.is_finite() {
        return Err(Error::validation("UniPC h step must be finite"));
    }
    let hh = -h;
    if order == 1 {
        let h_phi_1 = hh.exp_m1();
        let b_h = match variant {
            UniPcVariant::Bh1 => hh,
            UniPcVariant::Bh2 => h_phi_1,
        };
        return Ok(BhCoeffs {
            b_h,
            h_phi_1,
            rhos_p: Vec::new(),
            rhos_c: vec![0.5],
        });
    }
    if hh.abs() < 1e-30 {
        return Err(Error::validation(
            "UniPC hh step must be non-zero for order >= 2",
        ));
    }
    let h_phi_1 = hh.exp_m1();
    let mut h_phi_k = h_phi_1 / hh - 1.0;
    let mut factorial_i = 1.0f32;
    let b_h = match variant {
        UniPcVariant::Bh1 => hh,
        UniPcVariant::Bh2 => hh.exp_m1(),
    };

    let mut r_mat: Vec<Vec<f32>> = Vec::with_capacity(order);
    let mut b_vec: Vec<f32> = Vec::with_capacity(order);
    for i in 1..=order {
        let exp_pow = i32::try_from(i - 1).map_err(|_| Error::validation("order pow overflow"))?;
        let row: Vec<f32> = rks_with_one.iter().map(|r| r.powi(exp_pow)).collect();
        r_mat.push(row);
        b_vec.push(h_phi_k * factorial_i / b_h);
        let ip1 =
            i16::try_from(i + 1).map_err(|_| Error::validation("order factorial overflow"))?;
        factorial_i *= f32::from(ip1);
        h_phi_k = h_phi_k / hh - 1.0 / factorial_i;
    }

    let rhos_c = if order == 1 {
        vec![0.5]
    } else {
        solve_square(&r_mat, order, &b_vec)?
    };
    let rhos_p = if order <= 1 {
        Vec::new()
    } else if order == 2 {
        vec![0.5]
    } else {
        solve_square(&r_mat, order - 1, &b_vec)?
    };

    Ok(BhCoeffs {
        b_h,
        h_phi_1,
        rhos_p,
        rhos_c,
    })
}

fn solve_square(m: &[Vec<f32>], n: usize, b: &[f32]) -> Result<Vec<f32>> {
    if n == 0 || b.len() < n || m.len() < n {
        return Err(Error::validation("linear solve dimensions invalid"));
    }
    let mut aug: Vec<Vec<f32>> = Vec::with_capacity(n);
    for (src_row, &bv) in m.iter().take(n).zip(b.iter().take(n)) {
        if src_row.len() < n {
            return Err(Error::validation("solve matrix row too short"));
        }
        let mut row = src_row[..n].to_vec();
        row.push(bv);
        aug.push(row);
    }

    for col in 0..n {
        let tail_rows = aug
            .get(col..)
            .ok_or_else(|| Error::validation("solve slice"))?;
        let best_rel = tail_rows
            .iter()
            .enumerate()
            .max_by(|(_, ra), (_, rb)| {
                ra[col]
                    .abs()
                    .partial_cmp(&rb[col].abs())
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .map(|(i, _)| i)
            .ok_or_else(|| Error::validation("solve pivot search empty"))?;
        let piv_row = col
            .checked_add(best_rel)
            .ok_or_else(|| Error::validation("pivot row index overflow"))?;
        let piv_val = aug
            .get(piv_row)
            .and_then(|row| row.get(col))
            .copied()
            .ok_or_else(|| Error::validation("pivot lookup"))?;
        if piv_val.abs() < 1e-30 {
            return Err(Error::validation("UniPC B(h) matrix singular pivot"));
        }
        aug.swap(col, piv_row);

        let pivot_vals: Vec<f32> = aug[col][col..=n].to_vec();
        let pivot_head = pivot_vals[0];
        let rest = aug
            .get_mut(col + 1..)
            .ok_or_else(|| Error::validation("solve rows slice"))?;
        for target in rest.iter_mut() {
            let factor = target[col] / pivot_head;
            for (dst, &pv) in target[col..=n].iter_mut().zip(pivot_vals.iter()) {
                *dst -= factor * pv;
            }
        }
    }

    let mut x = vec![0.0f32; n];
    for r in (0..n).rev() {
        let row = &aug[r];
        let sum: f32 = ((r + 1)..n).map(|c| row[c] * x[c]).sum();
        x[r] = (row[n] - sum) / row[r];
    }
    Ok(x)
}
