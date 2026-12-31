//! Reference-audio conditionals preparation and lazy component loaders for `ChatterboxTtsEngine`.

use candle_core::{DType, Device, Tensor};

use super::camp::CampPlus;
use super::conds::{
    dec_cond_prefix, enc_cond_prefix, slice_embed_ref_prompt_tokens, DefaultConditionals,
    GenConditionals, T3Conditionals,
};
use super::pipeline::{f32_of, ChatterboxTtsEngine};
use super::request::TtsRequest;
use super::s3gen::FlowModel;
use super::s3tok::S3TokenizerModel;
use super::t3::T3Talker;
use super::ve::VoiceEncoder;
use super::vocoder::HiftVocoder;
use crate::cancel::CancelToken;
use crate::error::{Error, Result};
use crate::families::audio::{mel, resample, wav_io};
use crate::progress::{ProgressSink, ProgressSnapshot, Stage};

fn band_major_to_time_major(rows: &[Vec<f32>]) -> Vec<f32> {
    if rows.is_empty() {
        return Vec::new();
    }
    let t = rows[0].len();
    let mut out = vec![0.0f32; t * rows.len()];
    for (b, row) in rows.iter().enumerate() {
        for (ti, &v) in row.iter().enumerate() {
            out[ti * rows.len() + b] = v;
        }
    }
    out
}

/// Computes the 256-d VE speaker embedding from a 16 kHz mono waveform (shared by conditioning and report).
pub(crate) fn ve_speaker_embedding_from_16k(ve: &VoiceEncoder, wav16: &[f32]) -> Result<Vec<f32>> {
    let (s, e) = mel::trim_indices_top_db(wav16, 20.0);
    if e <= s {
        return Err(Error::validation(
            "reference audio empty after silence trim",
        ));
    }
    let mels = mel::ve_mel(&wav16[s..e])?;
    if mels.is_empty() || mels[0].is_empty() {
        return Err(Error::validation("VE mel produced zero frames"));
    }
    let t_mel = mels[0].len();
    let tm = band_major_to_time_major(&mels);
    ve.embed_mel_time_major(&tm, t_mel)
}

impl ChatterboxTtsEngine {
    fn file_size_of(p: &std::path::Path) -> u64 {
        std::fs::metadata(p).map(|m| m.len()).unwrap_or(0)
    }

    pub(crate) fn ensure_t3(&mut self) -> Result<()> {
        if self.t3.is_none() {
            let m = Self::file_size_of(&self.paths.t3_safetensors);
            self.t3 = Some(T3Talker::load_from_safetensors(
                &self.paths.t3_safetensors,
                &self.device,
            )?);
            self.resident_est = self.resident_est.saturating_add(m);
        }
        Ok(())
    }

    pub(crate) fn ensure_flow(&mut self) -> Result<()> {
        if self.flow.is_none() {
            let m = Self::file_size_of(&self.paths.s3gen_pt);
            self.flow = Some(FlowModel::load_from_s3gen_pt(
                &self.paths.s3gen_pt,
                &self.device,
            )?);
            self.resident_est = self.resident_est.saturating_add(m);
        }
        Ok(())
    }

    pub(crate) fn ensure_vocoder(&mut self) -> Result<()> {
        if self.vocoder.is_none() {
            let m = Self::file_size_of(&self.paths.s3gen_pt);
            self.vocoder = Some(HiftVocoder::load_from_s3gen_pt(
                &self.paths.s3gen_pt,
                &Device::Cpu,
            )?);
            self.resident_est = self.resident_est.saturating_add(m);
        }
        Ok(())
    }

    fn ensure_ve(&mut self) -> Result<()> {
        if self.ve.is_none() {
            let m = Self::file_size_of(&self.paths.ve_pt);
            self.ve = Some(VoiceEncoder::load_from_pt(&self.paths.ve_pt, &Device::Cpu)?);
            self.resident_est = self.resident_est.saturating_add(m);
        }
        Ok(())
    }

    fn ensure_s3tok(&mut self) -> Result<()> {
        if self.s3tok.is_none() {
            self.s3tok = Some(S3TokenizerModel::load_from_s3gen_pt(
                &self.paths.s3gen_pt,
                &Device::Cpu,
            )?);
        }
        Ok(())
    }

    fn ensure_camp(&mut self) -> Result<()> {
        if self.camp.is_none() {
            self.camp = Some(CampPlus::load_from_s3gen_pt(
                &self.paths.s3gen_pt,
                &Device::Cpu,
            )?);
        }
        Ok(())
    }

    pub(crate) fn prepare_conditionals(
        &mut self,
        req: &TtsRequest,
        cancel: &CancelToken,
        progress: &mut dyn ProgressSink,
    ) -> Result<(T3Conditionals, GenConditionals)> {
        let exag = f32_of(req.speech.exaggeration, "exaggeration")?;
        cancel.check()?;
        if req.ref_audio.is_none() {
            if self.default_conds.is_none() {
                self.default_conds = Some(DefaultConditionals::load_from_pt(
                    &self.paths.conds_pt,
                    &self.device,
                )?);
            }
            let dc = self
                .default_conds
                .as_ref()
                .ok_or_else(|| Error::conflict("default conditionals not loaded"))?
                .with_exaggeration(exag)?;
            return Ok((dc.t3, dc.gen));
        }

        let ref_path = req
            .ref_audio
            .as_ref()
            .ok_or_else(|| Error::validation("missing ref_audio path"))?;
        progress.report(ProgressSnapshot::indeterminate(
            Stage::EncodingPrompt,
            "decoding reference audio",
        ));
        let pcm = wav_io::read_audio(ref_path)?;
        if pcm.samples.is_empty() {
            return Err(Error::validation("decoded reference audio is empty"));
        }
        let src_sr = pcm.sample_rate;
        let ref24 = if src_sr != 24_000 {
            resample::resample_linear(&pcm.samples, src_sr, 24_000)?
        } else {
            pcm.samples.clone()
        };
        let ref16_full = if src_sr != 16_000 {
            resample::resample_linear(&pcm.samples, src_sr, 16_000)?
        } else {
            pcm.samples.clone()
        };
        cancel.check()?;

        self.ensure_ve()?;
        self.ensure_s3tok()?;
        self.ensure_camp()?;
        cancel.check()?;

        let ref24_trim = dec_cond_prefix(&ref24);
        let ref16_enc_slice = enc_cond_prefix(&ref16_full);
        let r16_for_s3 = resample::resample_linear(ref24_trim, 24_000, 16_000)?;

        let ve_emb = {
            let ve = self
                .ve
                .as_ref()
                .ok_or_else(|| Error::conflict("ve not loaded"))?;
            ve_speaker_embedding_from_16k(ve, &ref16_full)?
        };
        let speaker_emb = Tensor::from_vec(ve_emb, (1, 256), &self.device)?.to_dtype(DType::F32)?;

        let (t3_toks, raw_ref_tokens) = {
            let s3tok = self
                .s3tok
                .as_ref()
                .ok_or_else(|| Error::conflict("s3tok not loaded"))?;
            let t3_tokens = s3tok.encode_wav(ref16_enc_slice, Some(150))?.tokens;
            let ref_tokens = s3tok.encode_wav(&r16_for_s3, None)?.tokens;
            (t3_tokens, ref_tokens)
        };
        let t3_len = t3_toks.len();
        if t3_len == 0 {
            return Err(Error::validation("s3tok produced zero T3 prompt tokens"));
        }
        let cond_prompt_speech_tokens =
            Tensor::from_vec(t3_toks, (1, t3_len), &Device::Cpu)?.to_device(&self.device)?;

        let mels24 = mel::s3gen_mel(ref24_trim)?;
        if mels24.is_empty() || mels24[0].is_empty() {
            return Err(Error::validation(
                "s3gen mel produced zero frames on reference",
            ));
        }
        let t_mel = mels24[0].len();
        let tm24 = band_major_to_time_major(&mels24);
        let prompt_feat =
            Tensor::from_vec(tm24, (1, t_mel, 80), &Device::Cpu)?.to_device(&self.device)?;

        let (cropped, plen_usize) = slice_embed_ref_prompt_tokens(&raw_ref_tokens, t_mel);
        let c_len = cropped.len();
        if c_len == 0 {
            return Err(Error::validation(
                "empty flow prompt tokens after mel alignment crop",
            ));
        }
        let prompt_token =
            Tensor::from_vec(cropped, (1, c_len), &Device::Cpu)?.to_device(&self.device)?;
        let plen_i64 =
            i64::try_from(plen_usize).map_err(|_| Error::validation("prompt len i64"))?;
        let prompt_token_len =
            Tensor::from_vec(vec![plen_i64], 1, &Device::Cpu)?.to_device(&self.device)?;

        let emb192 = {
            let camp = self
                .camp
                .as_ref()
                .ok_or_else(|| Error::conflict("camp not loaded"))?;
            camp.embed_16k(&r16_for_s3)?
        };
        let embedding = Tensor::from_vec(emb192, (1, 192), &self.device)?.to_dtype(DType::F32)?;

        cancel.check()?;
        let t3_cond = T3Conditionals {
            speaker_emb,
            clap_emb: None,
            cond_prompt_speech_tokens,
            cond_prompt_speech_emb: None,
            emotion_adv: Tensor::full(exag, (1, 1, 1), &self.device)?.to_dtype(DType::F32)?,
        };
        let gen_cond = GenConditionals {
            prompt_token,
            prompt_token_len,
            prompt_feat,
            prompt_feat_len: None,
            embedding,
        };
        Ok((t3_cond, gen_cond))
    }
}
