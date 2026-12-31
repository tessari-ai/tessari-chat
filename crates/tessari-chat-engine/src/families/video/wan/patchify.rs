//! Patchify/unpatchify token-to-latent layout mapping.

use candle_core::Tensor;

use crate::error::{Error, Result};

pub(crate) fn unpatchify_tokens(
    x_tokens: &Tensor,
    grid: (usize, usize, usize),
    patch_size: [usize; 3],
    out_c: usize,
) -> Result<Tensor> {
    let d = x_tokens.dims();
    if d.len() != 3 || out_c == 0 {
        return Err(Error::validation(
            "unpatchify expects rank-3 tokens and positive out_c",
        ));
    }
    let (tg, hg, wg) = grid;
    let [pt, ph, pw] = patch_size;
    if tg == 0 || hg == 0 || wg == 0 || pt == 0 || ph == 0 || pw == 0 {
        return Err(Error::validation(
            "unpatchify grid/patch dims must be positive",
        ));
    }
    let l_expect = tg
        .checked_mul(hg)
        .and_then(|v| v.checked_mul(wg))
        .ok_or_else(|| Error::validation("unpatchify L overflow"))?;
    let feat_expect = pt
        .checked_mul(ph)
        .and_then(|v| v.checked_mul(pw))
        .and_then(|v| v.checked_mul(out_c))
        .ok_or_else(|| Error::validation("unpatchify feature count overflow"))?;
    if d[1] != l_expect || d[2] != feat_expect {
        return Err(Error::validation(format!(
            "unpatchify token dims {:?} != expected [{}, {feat_expect}]",
            d, l_expect
        )));
    }
    let b = d[0];
    let u = x_tokens.reshape(vec![b, tg, hg, wg, pt, ph, pw, out_c])?;
    // Input axes: 0=b, 1=f(t), 2=h, 3=w, 4=p(pt), 5=q(ph), 6=r(pw), 7=c(out_c).
    // Target order (b, c, f, p, h, q, w, r) = axes (0, 7, 1, 4, 2, 5, 3, 6).
    let perm = u.permute([0usize, 7, 1, 4, 2, 5, 3, 6])?.contiguous()?;
    let out_t = tg
        .checked_mul(pt)
        .ok_or_else(|| Error::validation("T out overflow"))?;
    let out_h = hg
        .checked_mul(ph)
        .ok_or_else(|| Error::validation("H out overflow"))?;
    let out_w = wg
        .checked_mul(pw)
        .ok_or_else(|| Error::validation("W out overflow"))?;
    Ok(perm.reshape(vec![b, out_c, out_t, out_h, out_w])?)
}
