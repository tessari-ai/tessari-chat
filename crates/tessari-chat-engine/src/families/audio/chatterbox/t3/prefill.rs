//! T3 text/speech embeddings, conditioning preparation and cached decoder forward pass.

use candle_core::{DType, Tensor};

use super::super::conds::T3Conditionals;
use super::{block, cache, T3StepOut, T3Talker};
use crate::error::{Error, Result};

fn pos_ids_i64(n: usize) -> Result<Vec<i64>> {
    (0..n)
        .map(|i| i64::try_from(i).map_err(|_| Error::validation("position index i64 overflow")))
        .collect()
}

impl T3Talker {
    fn embed_ids_row_major(&self, ids: &[i64], table: &Tensor) -> Result<Tensor> {
        let v_max = table.dims()[0];
        let mut uids = Vec::with_capacity(ids.len());
        for &id in ids {
            let ok = usize::try_from(id).map(|u| u < v_max).unwrap_or(false);
            if !ok {
                return Err(Error::validation(
                    "embedding token id out of vocabulary bounds",
                ));
            }
            uids.push(u32::try_from(id).map_err(|_| Error::validation("token id u32 conversion"))?);
        }
        let n = uids.len();
        if n == 0 {
            return Err(Error::validation(
                "empty token id sequence for embedding lookup",
            ));
        }
        let idx_t = Tensor::from_vec(uids, n, &self.device)?;
        Ok(table.index_select(&idx_t, 0)?)
    }

    /// Prepares non-text conditioning embeddings of shape `[B, len_cond, 1024]`.
    pub fn prepare_conditioning(&self, cond: &T3Conditionals) -> Result<Tensor> {
        let prompt_emb = match (
            &cond.cond_prompt_speech_emb,
            &cond.cond_prompt_speech_tokens,
        ) {
            (Some(emb), _) => Some(emb.to_device(&self.device)?),
            (None, tok) => Some(self.speech_token_embeddings(tok)?),
        };
        super::cond::cond_encoder_forward(&self.cond_w, cond, prompt_emb.as_ref())
    }

    pub(crate) fn speech_token_embeddings(&self, tokens_2d: &Tensor) -> Result<Tensor> {
        let t64 = tokens_2d.to_dtype(DType::I64)?.to_vec2::<i64>()?;
        let b = t64.len();
        let l = t64.first().map_or(0, |r| r.len());
        if b == 0 || l == 0 {
            return Err(Error::validation("empty tokens_2d"));
        }
        let flat: Vec<i64> = t64.iter().flatten().copied().collect();
        let e_rows = self.embed_ids_row_major(&flat, &self.speech_emb_w)?;
        let p_rows = self.embed_ids_row_major(&pos_ids_i64(l)?, &self.speech_pos_w)?;
        Ok(e_rows
            .reshape((b, l, self.cfg.hidden))?
            .broadcast_add(&p_rows.reshape((1, l, self.cfg.hidden))?)?)
    }

    pub(crate) fn speech_token_embeddings_at(
        &self,
        token: i64,
        pos_index: usize,
        batch: usize,
    ) -> Result<Tensor> {
        if batch == 0 {
            return Err(Error::validation("batch must be positive"));
        }
        let pos_i =
            i64::try_from(pos_index).map_err(|_| Error::validation("pos_index i64 overflow"))?;
        let e = self.embed_ids_row_major(&[token], &self.speech_emb_w)?;
        let p = self.embed_ids_row_major(&[pos_i], &self.speech_pos_w)?;
        let row = e.broadcast_add(&p)?;
        let rows: Vec<Tensor> = (0..batch).map(|_| row.clone()).collect();
        Ok(Tensor::stack(&rows, 0)?)
    }

    /// Builds full initial prefill embeddings including extra BOS slot: shape `[2, seq0, 1024]`.
    pub fn build_prefill_embeds(
        &self,
        cond: &T3Conditionals,
        text_tokens: &[i64],
        cfg_weight: f32,
    ) -> Result<(Tensor, usize)> {
        if text_tokens.is_empty() || !cfg_weight.is_finite() {
            return Err(Error::validation(
                "text_tokens must be non-empty and cfg_weight finite",
            ));
        }
        let cond_emb = self.prepare_conditioning(cond)?;
        let len_cond = cond_emb.dims()[1];
        let cond_2 = if cond_emb.dims()[0] == 2 {
            cond_emb
        } else if cond_emb.dims()[0] == 1 {
            Tensor::cat(&[cond_emb.clone(), cond_emb], 0)?
        } else {
            return Err(Error::validation("cond_emb batch must be 1 or 2"));
        };
        let l_text = text_tokens.len();
        let txt_rows = self.embed_ids_row_major(text_tokens, &self.text_emb_w)?;
        let tpos_rows = self.embed_ids_row_major(&pos_ids_i64(l_text)?, &self.text_pos_w)?;
        let t0 = txt_rows.broadcast_add(&tpos_rows)?;
        let t1 = if cfg_weight > 0.0 {
            Tensor::zeros((l_text, self.cfg.hidden), DType::F32, &self.device)?
                .broadcast_add(&tpos_rows)?
        } else {
            t0.clone()
        };
        let sp_emb =
            self.embed_ids_row_major(&[self.cfg.start_speech_token], &self.speech_emb_w)?;
        let sp_pos0 = self.embed_ids_row_major(&[0], &self.speech_pos_w)?;
        let se = sp_emb.broadcast_add(&sp_pos0)?;

        let ce0 = cond_2.narrow(0, 0, 1)?.squeeze(0)?;
        let ce1 = cond_2.narrow(0, 1, 1)?.squeeze(0)?;
        let row0 = Tensor::cat(&[ce0, t0.clone(), se.clone()], 0)?;
        let row1 = Tensor::cat(&[ce1, t1, se.clone()], 0)?;
        let embeds_2 = Tensor::stack(&[row0, row1], 0)?;

        let bos_2 = Tensor::cat(&[se.clone(), se], 0)?.unsqueeze(1)?;
        let inputs_embeds = Tensor::cat(&[embeds_2, bos_2], 1)?;
        Ok((inputs_embeds, len_cond))
    }

    /// Runs decoder on input embeddings with optional past KV cache and returns last-position logits.
    pub fn forward_embeds(
        &self,
        inputs_embeds: &Tensor,
        past: Option<&cache::T3KvCache>,
        track_alignment_heads: bool,
    ) -> Result<T3StepOut> {
        let track_slice = [(12usize, 15usize), (13, 11), (9, 2)];
        let track_opt = if track_alignment_heads {
            Some(track_slice.as_slice())
        } else {
            None
        };
        let core = block::decoder_forward(
            &self.blocks,
            &self.final_norm_w,
            &self.cfg,
            inputs_embeds,
            past,
            track_opt,
        )?;
        let q_len = core.last_hidden.dims()[1];
        if q_len == 0 {
            return Err(Error::validation("empty hidden sequence in forward_embeds"));
        }
        let last_h = core
            .last_hidden
            .narrow(1, q_len - 1, 1)?
            .squeeze(1)?
            .contiguous()?;
        let logits_t = last_h.matmul(&self.speech_head_w.t()?)?.to_vec2::<f32>()?;
        let kv_len = core.cache.layers.first().map_or(q_len, |l| l.k.dims()[2]);
        Ok(T3StepOut {
            logits_last: logits_t,
            cache: core.cache,
            tracked_mats: core.tracked_attn,
            q_len,
            kv_len,
        })
    }
}
