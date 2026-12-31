//! Speech tokenizer (12 Hz codec) config types, weight bundles and offline decoder entry.

use serde::Deserialize;

use candle_core::{Device, Tensor};

use crate::error::{Error, Result};
use crate::weights::gguf::GgufSource;

use super::{layers, loader};

fn prod_usize(xs: &[usize]) -> Option<usize> {
    xs.iter().try_fold(1usize, |acc, &v| acc.checked_mul(v))
}

fn default_codec_eps() -> f32 {
    1e-5
}

fn default_codec_theta() -> f32 {
    10_000.0
}

/// Inner `decoder_config` section of `speech_tokenizer/config.json`.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct SpeechDecoderConfig {
    pub num_quantizers: usize,
    pub num_semantic_quantizers: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub hidden_size: usize,
    pub latent_dim: usize,
    pub codebook_size: usize,
    pub codebook_dim: usize,
    pub vector_quantization_hidden_dimension: usize,
    pub sliding_window: usize,
    pub upsample_rates: Vec<usize>,
    pub upsampling_ratios: Vec<usize>,
    #[serde(default = "default_codec_eps")]
    pub rms_norm_eps: f32,
    #[serde(default = "default_codec_theta")]
    pub rope_theta: f32,
}

/// Parsed `speech_tokenizer/config.json` sidecar config for the 12 Hz codec.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct SpeechTokenizerConfig {
    pub model_type: String,
    pub input_sample_rate: u32,
    pub output_sample_rate: u32,
    pub decode_upsample_rate: usize,
    pub encode_downsample_rate: usize,
    pub decoder_config: SpeechDecoderConfig,
}

impl SpeechTokenizerConfig {
    /// Parse and validate `speech_tokenizer/config.json` bytes from embedded sidecar.
    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self> {
        let cfg: Self = serde_json::from_slice(bytes)
            .map_err(|e| Error::validation(format!("invalid speech_tokenizer config.json: {e}")))?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Cross-field validation of sample rate, upsample ratio and quantizer geometry.
    pub fn validate(&self) -> Result<()> {
        if self.model_type != "qwen3_tts_tokenizer_12hz" {
            return Err(Error::validation(format!(
                "speech tokenizer model_type must be qwen3_tts_tokenizer_12hz, got '{}'",
                self.model_type
            )));
        }
        if self.output_sample_rate != 24_000 || self.input_sample_rate != 24_000 {
            return Err(Error::validation(
                "speech tokenizer sample rates must be 24000 Hz",
            ));
        }
        if self.decode_upsample_rate == 0 || self.encode_downsample_rate == 0 {
            return Err(Error::validation(
                "codec upsample/downsample rates must be positive",
            ));
        }
        let dec = &self.decoder_config;
        if dec.upsample_rates.is_empty() || dec.upsampling_ratios.is_empty() {
            return Err(Error::validation(
                "upsample_rates/upsampling_ratios must be non-empty",
            ));
        }
        let ur = prod_usize(&dec.upsample_rates)
            .ok_or_else(|| Error::validation("upsample_rates product overflow"))?;
        let up = prod_usize(&dec.upsampling_ratios)
            .ok_or_else(|| Error::validation("upsampling_ratios product overflow"))?;
        let total = ur
            .checked_mul(up)
            .ok_or_else(|| Error::validation("combined upsample product overflow"))?;
        if total != self.decode_upsample_rate {
            return Err(Error::validation(
                "prod(upsampling_ratios)*prod(upsample_rates) != decode_upsample_rate",
            ));
        }
        let rate_lhs = u64::from(self.output_sample_rate)
            .checked_mul(2)
            .ok_or_else(|| Error::validation("rate overflow"))?;
        let hop_u64 = u64::try_from(self.decode_upsample_rate)
            .map_err(|_| Error::validation("decode_upsample_rate overflow"))?;
        let rate_rhs = hop_u64
            .checked_mul(25)
            .ok_or_else(|| Error::validation("rate rhs overflow"))?;
        if rate_lhs != rate_rhs {
            return Err(Error::validation(
                "codec frame rate must be 12.5 Hz (24000/1920)",
            ));
        }
        if dec.num_semantic_quantizers == 0 || dec.num_quantizers <= dec.num_semantic_quantizers {
            return Err(Error::validation(
                "num_quantizers must exceed num_semantic_quantizers >= 1",
            ));
        }
        if dec.num_hidden_layers == 0
            || dec.num_attention_heads == 0
            || dec.num_key_value_heads == 0
        {
            return Err(Error::validation(
                "codec transformer dimensions must be positive",
            ));
        }
        Ok(())
    }
}

/// Normalized RVQ codebook tables and output projection matrices.
pub struct QuantizerTables {
    pub(crate) rvq_first: Vec<Tensor>,
    pub(crate) rvq_rest: Vec<Tensor>,
    pub(crate) out_first_w: Tensor,
    pub(crate) out_rest_w: Tensor,
}

impl QuantizerTables {
    /// Decode flat row-major codes `[T, Q]` into `[T, hidden_size]` quantizer embeddings.
    pub fn decode(
        &self,
        codes: &[u32],
        t_len: usize,
        cfg: &SpeechTokenizerConfig,
    ) -> Result<Tensor> {
        layers::quantizer_decode(self, codes, t_len, cfg)
    }
}

/// ConvNeXt upsample stage weights (11 tensors).
pub struct CodecUpsample {
    pub(crate) up_w: Tensor,
    pub(crate) up_b: Tensor,
    pub(crate) dw_w: Tensor,
    pub(crate) dw_b: Tensor,
    pub(crate) ln_w: Tensor,
    pub(crate) ln_b: Tensor,
    pub(crate) pw1_w: Tensor,
    pub(crate) pw1_b: Tensor,
    pub(crate) pw2_w: Tensor,
    pub(crate) pw2_b: Tensor,
    pub(crate) gamma: Tensor,
}

/// Residual unit weights (`act1`/`act2` alpha/beta + two convs, 8 tensors).
pub struct CodecResUnit {
    pub(crate) a1: Tensor,
    pub(crate) b1: Tensor,
    pub(crate) a2: Tensor,
    pub(crate) b2: Tensor,
    pub(crate) c1_w: Tensor,
    pub(crate) c1_b: Tensor,
    pub(crate) c2_w: Tensor,
    pub(crate) c2_b: Tensor,
}

/// Snake + ConvTranspose1d block with residual units (4 + units tensors).
pub struct CodecResBlock {
    pub(crate) alpha0: Tensor,
    pub(crate) beta0: Tensor,
    pub(crate) up_w: Tensor,
    pub(crate) up_b: Tensor,
    pub(crate) units: Vec<CodecResUnit>,
}

/// Full offline 12 Hz decoder weight bundle (maps 269 expected codec keys 1:1).
pub struct CodecWeights {
    pub(crate) quant: QuantizerTables,
    pub(crate) pre_conv_w: Tensor,
    pub(crate) pre_conv_b: Tensor,
    pub(crate) in_proj_w: Tensor,
    pub(crate) in_proj_b: Tensor,
    pub(crate) ln1: Vec<Tensor>,
    pub(crate) ln2: Vec<Tensor>,
    pub(crate) qw: Vec<Tensor>,
    pub(crate) kw: Vec<Tensor>,
    pub(crate) vw: Vec<Tensor>,
    pub(crate) ow: Vec<Tensor>,
    pub(crate) ascale: Vec<Tensor>,
    pub(crate) gate: Vec<Tensor>,
    pub(crate) up: Vec<Tensor>,
    pub(crate) down: Vec<Tensor>,
    pub(crate) mscale: Vec<Tensor>,
    pub(crate) post_norm: Tensor,
    pub(crate) out_proj_w: Tensor,
    pub(crate) out_proj_b: Tensor,
    pub(crate) upsamples: Vec<CodecUpsample>,
    pub(crate) dec0_w: Tensor,
    pub(crate) dec0_b: Tensor,
    pub(crate) blocks: Vec<CodecResBlock>,
    pub(crate) final_alpha: Tensor,
    pub(crate) final_beta: Tensor,
    pub(crate) final_w: Tensor,
    pub(crate) final_b: Tensor,
}

/// Offline pure-Rust 12 Hz Qwen3-TTS audio tokenizer decoder.
pub struct Qwen3CodecDecoder {
    pub cfg: SpeechTokenizerConfig,
    pub(crate) w: CodecWeights,
}

impl Qwen3CodecDecoder {
    /// Construct decoder from explicit weight bundle.
    pub fn new(cfg: SpeechTokenizerConfig, w: CodecWeights) -> Self {
        Self { cfg, w }
    }

    /// Load offline decoder weights from packed GGUF source (`speech_tokenizer_weights/` namespace).
    pub fn from_source(
        source: &GgufSource,
        cfg: SpeechTokenizerConfig,
        device: &Device,
    ) -> Result<Self> {
        let w = loader::load_codec_weights(source, &cfg, device)?;
        Ok(Self { cfg, w })
    }

    /// Decode `[T, num_quantizers]` flat codes to mono float waveform of `T * decode_upsample_rate` samples.
    pub fn decode_codes(
        &self,
        codes: &[u32],
        t_len: usize,
        cancel: &dyn Fn() -> Result<()>,
    ) -> Result<Vec<f32>> {
        layers::codec_graph(&self.w, &self.cfg, codes, t_len, cancel)
    }
}
