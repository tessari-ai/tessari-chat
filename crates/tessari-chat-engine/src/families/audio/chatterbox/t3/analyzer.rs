//! Streaming text-speech alignment analyzer for multilingual generation integrity.

use num_traits::ToPrimitive;

use crate::error::{Error, Result};

/// Per-step alignment diagnostics and EOS control flags.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AlignmentStepInfo {
    /// Argmax position of the latest unmasked attention chunk row.
    pub cur_text_posn: usize,
    /// Monotonic text position estimate after continuity gating.
    pub text_position: i64,
    /// Whether initial alignment did not yet pass start confidence checks.
    pub false_start: bool,
    /// Whether completion tail attention persisted at least threshold duration.
    pub long_tail: bool,
    /// Whether post-completion attention repeated earlier text positions.
    pub alignment_repetition: bool,
    /// Whether token repetition was detected on recent emitted tokens.
    pub token_repetition: bool,
    /// Whether current alignment jump violated the allowed continuity window.
    pub discontinuity: bool,
    /// Whether speech alignment has passed initial false-start gating.
    pub started: bool,
    /// Whether text has reached the completion threshold.
    pub complete: bool,
    /// Whether EOS was suppressed on this step because text is incomplete.
    pub suppressed_eos: bool,
    /// Whether all logits were overwritten to force EOS on this step.
    pub forced_eos: bool,
}

/// Stateful streaming alignment tracker accumulating text-slice attention rows per emitted token.
#[derive(Debug)]
pub struct AlignmentStreamAnalyzer {
    slice_i: usize,
    slice_j: usize,
    eos_idx: usize,
    alignment: Vec<Vec<f32>>,
    curr_frame_pos: usize,
    text_position: i64,
    started: bool,
    started_at: Option<usize>,
    complete: bool,
    completed_at: Option<usize>,
    generated_tokens: Vec<i64>,
}

impl AlignmentStreamAnalyzer {
    /// Creates a new analyzer over text token slice `[len_cond, len_cond + text_tokens_len)` and EOS logit index.
    pub fn new(text_tokens_len: usize, len_cond: usize, eos_idx: usize) -> Self {
        Self {
            slice_i: len_cond,
            slice_j: len_cond.saturating_add(text_tokens_len),
            eos_idx,
            alignment: Vec::new(),
            curr_frame_pos: 0,
            text_position: 0,
            started: false,
            started_at: None,
            complete: false,
            completed_at: None,
            generated_tokens: Vec::new(),
        }
    }

    /// Current number of accumulated alignment rows.
    pub fn accumulated_rows(&self) -> usize {
        self.alignment.len()
    }

    /// Updates alignment state from captured attention matrices and returns modified CFG logits plus flags.
    pub fn step(
        &mut self,
        logits: &[f32],
        next_token: Option<i64>,
        spied_mats: &[Vec<f32>],
        q_len: usize,
        kv_len: usize,
    ) -> Result<(Vec<f32>, AlignmentStepInfo)> {
        let s_cols = self
            .slice_j
            .checked_sub(self.slice_i)
            .ok_or_else(|| Error::validation("invalid text_tokens_slice"))?;
        if s_cols == 0
            || q_len == 0
            || spied_mats.is_empty()
            || self.slice_j > kv_len
            || self.eos_idx >= logits.len()
        {
            return Err(Error::validation(
                "analyzer step invalid dimensions or spied matrices",
            ));
        }
        let mat_elems = q_len
            .checked_mul(kv_len)
            .ok_or_else(|| Error::validation("attention matrix size overflow"))?;
        if spied_mats.iter().any(|m| m.len() != mat_elems) {
            return Err(Error::validation(
                "spied attention matrix length != q_len * kv_len",
            ));
        }

        let n_m = spied_mats.len().to_f32().unwrap_or(1.0);
        let row_start = if self.curr_frame_pos == 0 {
            if self.slice_j >= q_len {
                return Err(Error::validation("initial alignment chunk would be empty"));
            }
            self.slice_j
        } else {
            0
        };

        let mut chunk_rows: Vec<Vec<f32>> = Vec::with_capacity(q_len.saturating_sub(row_start));
        for r in row_start..q_len {
            let mut row = vec![0.0f32; s_cols];
            for (c, slot) in row.iter_mut().enumerate().take(s_cols) {
                if c <= self.curr_frame_pos {
                    let col = self.slice_i + c;
                    let sum: f32 = spied_mats.iter().map(|m| m[r * kv_len + col]).sum();
                    *slot = sum / n_m;
                }
            }
            self.alignment.push(row.clone());
            chunk_rows.push(row);
        }

        let last_row = chunk_rows
            .last()
            .ok_or_else(|| Error::validation("empty chunk rows in analyzer step"))?;
        let mut cur_pos = 0usize;
        let mut best_val = last_row[0];
        for (idx, &v) in last_row.iter().enumerate().skip(1) {
            if v > best_val {
                best_val = v;
                cur_pos = idx;
            }
        }
        let cur_i64 = cur_pos.to_i64().unwrap_or(0);
        let s_i64 = s_cols.to_i64().unwrap_or(0);
        let diff = cur_i64 - self.text_position;
        let discontinuity = !(diff > -4 && diff < 7);
        if !discontinuity {
            self.text_position = cur_i64;
        }

        let t_rows = self.alignment.len();
        let mut max_last2 = f32::NEG_INFINITY;
        let r0_last = t_rows.saturating_sub(2);
        let c0_last = s_cols.saturating_sub(2);
        for r_row in self.alignment.iter().take(t_rows).skip(r0_last) {
            for &v in &r_row[c0_last..] {
                max_last2 = max_last2.max(v);
            }
        }
        let mut max_first4 = f32::NEG_INFINITY;
        let c_end4 = s_cols.min(4);
        for r_row in self.alignment.iter().take(t_rows) {
            for &v in &r_row[..c_end4] {
                max_first4 = max_first4.max(v);
            }
        }
        let false_start_now = !self.started && (max_last2 > 0.1 || max_first4 < 0.5);
        self.started = !false_start_now;
        if self.started && self.started_at.is_none() {
            self.started_at = Some(t_rows);
        }

        self.complete = self.complete || self.text_position >= (s_i64 - 3);
        if self.complete && self.completed_at.is_none() {
            self.completed_at = Some(t_rows);
        }
        let ca = match self.completed_at {
            Some(v) => v.min(t_rows),
            None => t_rows,
        };

        let n_tail_cols = s_cols.min(3);
        let mut col_sums = [0.0f64; 3];
        for r_row in self.alignment.iter().take(t_rows).skip(ca) {
            for (cell, cs) in r_row[s_cols - n_tail_cols..]
                .iter()
                .zip(col_sums.iter_mut())
            {
                *cs += f64::from(*cell);
            }
        }
        let max_col_sum = col_sums[..n_tail_cols]
            .iter()
            .copied()
            .fold(0.0f64, f64::max);
        let long_tail = self.complete && max_col_sum >= 5.0;

        let col_end_rep = s_cols.saturating_sub(5);
        let mut sum_row_max = 0.0f64;
        for r_row in self.alignment.iter().take(t_rows).skip(ca) {
            let mut rm = f64::NEG_INFINITY;
            for &v in &r_row[..col_end_rep] {
                let fv = f64::from(v);
                if fv > rm {
                    rm = fv;
                }
            }
            if rm.is_finite() {
                sum_row_max += rm;
            }
        }
        let alignment_repetition = self.complete && sum_row_max > 5.0;

        if let Some(tok) = next_token {
            self.generated_tokens.push(tok);
            if self.generated_tokens.len() > 8 {
                self.generated_tokens.remove(0);
            }
        }
        let nt_len = self.generated_tokens.len();
        let token_repetition =
            nt_len >= 3 && self.generated_tokens[nt_len - 2] == self.generated_tokens[nt_len - 1];

        let mut out = logits.to_vec();
        let suppressed_eos = cur_i64 < (s_i64 - 3) && s_cols > 5;
        if suppressed_eos {
            out[self.eos_idx] = -32_768.0;
        }
        let forced_eos = long_tail || alignment_repetition || token_repetition;
        if forced_eos {
            for v in &mut out {
                *v = -32_768.0;
            }
            out[self.eos_idx] = 32_768.0;
        }

        self.curr_frame_pos = self.curr_frame_pos.saturating_add(1);
        Ok((
            out,
            AlignmentStepInfo {
                cur_text_posn: cur_pos,
                text_position: self.text_position,
                false_start: false_start_now,
                long_tail,
                alignment_repetition,
                token_repetition,
                discontinuity,
                started: self.started,
                complete: self.complete,
                suppressed_eos,
                forced_eos,
            },
        ))
    }
}
