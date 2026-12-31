//! Integer im2col tile planner under an explicit byte budget.

use crate::error::{Error, Result};

pub(crate) fn plan_im2col_band_windows(
    b: usize,
    h_out: usize,
    row_im2col_bytes: usize,
    budget_bytes: usize,
) -> Result<Vec<(usize, usize, usize, usize)>> {
    if b == 0 || h_out == 0 || row_im2col_bytes == 0 {
        return Err(Error::validation("im2col band dims must be positive"));
    }
    if budget_bytes < row_im2col_bytes {
        return Err(Error::OutOfMemory {
            detail: format!("im2col one output row {row_im2col_bytes} bytes exceeds budget {budget_bytes} bytes"),
        });
    }
    let per_b_rows = budget_bytes / row_im2col_bytes;
    let b_sub = b.min(4).min(per_b_rows).max(1);
    let bh = (per_b_rows / b_sub).max(1).min(h_out);
    let prod_bytes = b_sub
        .checked_mul(bh)
        .and_then(|v| v.checked_mul(row_im2col_bytes))
        .ok_or_else(|| Error::validation("im2col tile byte count overflow"))?;
    if prod_bytes > budget_bytes {
        return Err(Error::OutOfMemory {
            detail: format!("im2col planned tile {prod_bytes} exceeds budget {budget_bytes}"),
        });
    }
    let mut out = Vec::new();
    let mut b0 = 0usize;
    while b0 < b {
        let bl = (b - b0).min(b_sub);
        let mut y0 = 0usize;
        while y0 < h_out {
            let yl = (h_out - y0).min(bh);
            out.push((b0, bl, y0, yl));
            y0 = y0
                .checked_add(yl)
                .ok_or_else(|| Error::validation("y0 overflow"))?;
        }
        b0 = b0
            .checked_add(bl)
            .ok_or_else(|| Error::validation("b0 overflow"))?;
    }
    Ok(out)
}
