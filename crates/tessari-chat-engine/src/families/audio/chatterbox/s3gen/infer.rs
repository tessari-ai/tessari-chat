//! Encoder conditioning and Euler CFM inference methods for `FlowModel`.

use candle_core::{DType, Tensor};
use num_traits::ToPrimitive;
use rand::{rngs::StdRng, Rng, SeedableRng};

use super::{encoder, solver, FlowModel};
use crate::cancel::CancelToken;
use crate::error::{Error, Result};
use crate::families::audio::chatterbox::conds::GenConditionals;
use crate::families::audio::chatterbox::ops::l2_normalize_rows;
use crate::progress::ProgressSink;

fn embed_ids_2d(table: &Tensor, ids: &[i64], rows: usize, cols: usize) -> Result<Tensor> {
    let mut uids = Vec::with_capacity(ids.len());
    for &id in ids {
        if id < 0 || usize::try_from(id).map_or(true, |u| u >= table.dims()[0]) {
            return Err(Error::validation("flow token id out of vocabulary bounds"));
        }
        uids.push(u32::try_from(id).map_err(|_| Error::validation("token u32"))?);
    }
    let t = Tensor::from_vec(uids, ids.len(), table.device())?;
    Ok(table
        .index_select(&t, 0)?
        .reshape((rows, cols, table.dims()[1]))?)
}

impl FlowModel {
    fn encode_mu_parts(
        &self,
        token_ids: &[i64],
        token_len: usize,
        ref_cond: &GenConditionals,
        finalize: bool,
    ) -> Result<(Tensor, Tensor, Tensor, Tensor, usize, usize)> {
        let emb = ref_cond
            .embedding
            .to_device(&self.device)?
            .to_dtype(DType::F32)?;
        let emb_norm = l2_normalize_rows(&emb, 1)?;
        let spks = self.spk_affine.apply(&emb_norm)?;

        let pt = ref_cond.prompt_token.to_device(&self.device)?;
        if pt.dims().len() != 2 || pt.dims()[0] != 1 {
            return Err(Error::validation("flow prompt_token must be [1, T_p]"));
        }
        let pf = ref_cond
            .prompt_feat
            .to_device(&self.device)?
            .to_dtype(DType::F32)?;
        if pf.dims().len() != 3 || pf.dims()[0] != 1 || pf.dims()[2] != 80 {
            return Err(Error::validation("flow prompt_feat must be [1, T_mel, 80]"));
        }
        let ptl = ref_cond
            .prompt_token_len
            .flatten_all()?
            .to_vec1::<i64>()?
            .first()
            .copied()
            .unwrap_or_else(|| i64::try_from(pt.dims()[1]).unwrap_or(0));
        let tok_len_i64 =
            i64::try_from(token_len).map_err(|_| Error::validation("token_len i64 overflow"))?;
        let full_tok: Vec<i64> = pt
            .to_vec2::<i64>()?
            .into_iter()
            .flatten()
            .chain(token_ids.iter().copied())
            .collect();
        let n_tok = full_tok.len();
        let tok_emb_rows = embed_ids_2d(
            &self.input_embedding.to_device(&self.device)?,
            &full_tok,
            1,
            n_tok,
        )?;

        let combined_len = ptl.saturating_add(tok_len_i64);
        let tok_mask = encoder::non_pad_mask_f32(
            &[combined_len.to_f32().unwrap_or(0.0)],
            n_tok,
            &self.device,
        )?
        .reshape((1, n_tok, 1))?;
        let tok_in = tok_emb_rows.broadcast_mul(&tok_mask)?;

        let (h_enc, h_masks) = self.encoder.forward(&tok_in, &[combined_len])?;
        let h_enc = if !finalize {
            let trim = 3 * 2;
            let cur = h_enc.dims()[1];
            if cur <= trim {
                return Err(Error::validation(
                    "flow sequence too short for pre-lookahead trim",
                ));
            }
            h_enc.narrow(1, 0, cur - trim)?.contiguous()?
        } else {
            h_enc
        };
        let h = self.encoder_proj.apply(&h_enc)?;

        let mel_len1 = pf.dims()[1];
        let total_mel = h.dims()[1];
        let mel_len2 = total_mel
            .checked_sub(mel_len1)
            .ok_or_else(|| Error::validation("encoded mel length shorter than prompt mel"))?;
        let h_len_vals = h_masks.flatten_all()?.to_vec1::<f32>()?;
        let h_len_sum: f32 = h_len_vals.iter().sum();
        let out_mask = encoder::non_pad_mask_f32(&[h_len_sum], total_mel, &self.device)?;

        let pf_t = pf.transpose(1, 2)?.contiguous()?;
        let tail_zero = Tensor::zeros((1, 80, mel_len2), DType::F32, &self.device)?;
        let cond = Tensor::cat(&[&pf_t, &tail_zero], 2)?.contiguous()?;
        let mu = h.transpose(1, 2)?.contiguous()?;
        Ok((mu, out_mask, spks, cond, mel_len1, mel_len2))
    }

    /// Builds encoder mel conditioning `mu` `[1, 80, T_total]`, mask `[1, 1, T_total]` and `(mel_len1, mel_len2)`.
    pub fn encode_mu(
        &self,
        token_ids: &[i64],
        token_len: usize,
        ref_cond: &GenConditionals,
        finalize: bool,
    ) -> Result<(Tensor, Tensor, usize, usize)> {
        let (mu, mask, _spks, _cond, l1, l2) =
            self.encode_mu_parts(token_ids, token_len, ref_cond, finalize)?;
        Ok((mu, mask, l1, l2))
    }

    /// Runs single velocity estimator call used by `solve_euler` (public for deterministic golden check).
    pub fn estimator_forward(
        &self,
        x: &Tensor,
        mask: &Tensor,
        mu: &Tensor,
        t: &Tensor,
        spks: &Tensor,
        cond: &Tensor,
    ) -> Result<Tensor> {
        self.estimator.forward(x, mask, mu, t, spks, cond)
    }

    /// Runs Euler CFM solver on explicit initial noise `x_init` and `t_span` with classifier-free guidance.
    #[expect(
        clippy::too_many_arguments,
        reason = "Explicit tensor args mirror reference solve_euler API used by golden test"
    )]
    pub fn solve_euler_with(
        &self,
        x_init: &Tensor,
        t_span: &[f32],
        mu: &Tensor,
        mask: &Tensor,
        spks: &Tensor,
        cond: &Tensor,
        cfg_rate: f32,
        cancel: &CancelToken,
        progress: &mut dyn ProgressSink,
    ) -> Result<Tensor> {
        solver::solve_euler_tensors(
            &self.estimator,
            &x_init.to_device(&self.device)?,
            t_span,
            &mu.to_device(&self.device)?,
            &mask.to_device(&self.device)?,
            &spks.to_device(&self.device)?,
            &cond.to_device(&self.device)?,
            cfg_rate,
            cancel,
            progress,
        )
    }

    /// Runs full token-to-mel inference (`finalize=true` and cosine Euler ODE steps) returning `[1, 80, T_new]`.
    pub fn inference(
        &self,
        token_ids: &[i64],
        ref_cond: &GenConditionals,
        seed: u64,
        n_timesteps: usize,
        cancel: &CancelToken,
        progress: &mut dyn ProgressSink,
    ) -> Result<Tensor> {
        if token_ids.is_empty() || n_timesteps == 0 {
            return Err(Error::validation(
                "token_ids and n_timesteps must be non-empty",
            ));
        }
        let (mu, mask, spks, cond, mel_len1, mel_len2) =
            self.encode_mu_parts(token_ids, token_ids.len(), ref_cond, true)?;
        let numel = mu.elem_count();
        let mut rng = StdRng::seed_from_u64(seed);
        let mut z = Vec::with_capacity(numel);
        while z.len() < numel {
            let u1: f64 = rng.gen_range(1e-12f64..1.0f64);
            let u2: f64 = rng.gen_range(0.0f64..1.0f64);
            let r = (-2.0 * u1.ln()).sqrt();
            let th = 2.0 * std::f64::consts::PI * u2;
            z.push(ToPrimitive::to_f32(&(r * th.cos())).unwrap_or(0.0));
            if z.len() < numel {
                z.push(ToPrimitive::to_f32(&(r * th.sin())).unwrap_or(0.0));
            }
        }
        let x_init = Tensor::from_vec(z, mu.shape(), &self.device)?;
        let t_span = solver::cosine_t_span(n_timesteps)?;
        let feat = solver::solve_euler_tensors(
            &self.estimator,
            &x_init,
            &t_span,
            &mu,
            &mask,
            &spks,
            &cond,
            0.7,
            cancel,
            progress,
        )?;
        Ok(feat.narrow(2, mel_len1, mel_len2)?.contiguous()?)
    }
}
