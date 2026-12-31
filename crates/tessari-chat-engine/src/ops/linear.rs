//! `LinearLayer` with non-merging summed LoRA residuals over Dense or GGUF `QMatMul` base.

use candle_core::quantized::{GgmlDType, QMatMul};
use candle_core::{DType, Device, Module, Shape, Tensor};

use crate::error::{Error, Result};
use crate::weights::common::weights_err;
use crate::weights::gguf::GgufSource;
use crate::weights::lora::{LoraAdapter, LoraModel};
use crate::weights::safetensors::SafetensorsSource;

/// Trait abstracting checkpoint weight sources usable by linear projections.
pub trait LinearWeightSource {
    /// Load quantized linear weight as `QMatMul` (GGUF sources).
    fn qmatmul(&self, name: &str, device: &Device) -> Result<QMatMul>;
    /// Load tensor as candle `DType` on `device`.
    fn tensor_as(&self, name: &str, dtype: DType, device: &Device) -> Result<Tensor>;
    /// Whether the exact tensor name exists in source.
    fn contains_weight(&self, name: &str) -> bool;
}

impl LinearWeightSource for GgufSource {
    fn qmatmul(&self, name: &str, device: &Device) -> Result<QMatMul> {
        GgufSource::qmatmul(self, name, device)
    }

    fn tensor_as(&self, name: &str, dtype: DType, device: &Device) -> Result<Tensor> {
        GgufSource::tensor_as(self, name, dtype, device)
    }

    fn contains_weight(&self, name: &str) -> bool {
        self.directory().tensors.contains_key(name)
    }
}

impl LinearWeightSource for SafetensorsSource {
    fn qmatmul(&self, name: &str, _device: &Device) -> Result<QMatMul> {
        Err(Error::Unsupported {
            feature: format!("safetensors tensor '{name}' is dense, not GGUF QMatMul"),
        })
    }

    fn tensor_as(&self, name: &str, dtype: DType, device: &Device) -> Result<Tensor> {
        SafetensorsSource::tensor_as(self, name, dtype, device)
    }

    fn contains_weight(&self, name: &str) -> bool {
        self.contains(name)
    }
}

/// Base linear computation kind (quantized base weights never dequantized to f32 residency).
#[derive(Clone, Debug)]
pub enum LinearKind {
    /// Dense weight `[out, in]` with optional bias `[out]`.
    Dense {
        /// Dense weight tensor `[out, in]`.
        weight: Tensor,
        /// Embedded dense bias `[out]`, used when `LinearLayer.bias` is `None`.
        bias: Option<Tensor>,
    },
    /// Quantized candle `QMatMul` base.
    Quant(QMatMul),
}

/// Linear layer with non-recursive `Vec<LoraAdapter>` residuals and optional bias diff.
#[derive(Clone, Debug)]
pub struct LinearLayer {
    /// Base linear computation kind (dense or quantized `QMatMul`).
    pub kind: LinearKind,
    /// Non-merging LoRA residuals summed onto the base output.
    pub adapters: Vec<LoraAdapter>,
    /// Explicit layer bias overriding embedded `LinearKind::Dense` bias when set.
    pub bias: Option<Tensor>,
    /// LoRA `.diff_b` additive bias delta applied after base bias.
    pub bias_diff: Option<Tensor>,
}

impl LinearLayer {
    /// Creates a `LinearLayer` from base `kind` and LoRA `adapters` (no bias/diff).
    pub fn new(kind: LinearKind, adapters: Vec<LoraAdapter>) -> Self {
        Self {
            kind,
            adapters,
            bias: None,
            bias_diff: None,
        }
    }

    /// Sets LoRA `.diff_b` bias delta on this layer.
    pub fn with_bias_diff(mut self, diff: Tensor) -> Self {
        self.bias_diff = Some(diff);
        self
    }

    /// Sets explicit layer bias on this layer.
    pub fn with_bias(mut self, bias: Tensor) -> Self {
        self.bias = Some(bias);
        self
    }

    /// Build from a GGUF source (quantized -> `Quant`, F32/F16/BF16 -> `Dense`) and optional `LoraModel`.
    pub fn from_gguf_source(
        source: &GgufSource,
        weight_name: &str,
        bias_name: Option<&str>,
        device: &Device,
        lora: Option<&LoraModel>,
    ) -> Result<Self> {
        let info = source.directory().tensor_info(weight_name)?;
        let kind = match info.dtype {
            GgmlDType::F32 | GgmlDType::F16 | GgmlDType::BF16 => LinearKind::Dense {
                weight: source.tensor_as(weight_name, DType::F32, device)?,
                bias: None,
            },
            _ => LinearKind::Quant(source.qmatmul(weight_name, device)?),
        };
        let mut layer = LinearLayer::new(kind, Vec::new());
        if let Some(bn) = bias_name {
            layer.bias = Some(source.tensor_as(bn, DType::F32, device)?);
        }
        if let Some(m) = lora {
            layer.adapters = m.adapters_for_weight(weight_name);
            if let Some(bn) = bias_name {
                layer.bias_diff = m.bias_diff_for_bias(bn);
            }
        }
        Ok(layer)
    }

    fn effective_bias(&self) -> Option<&Tensor> {
        if self.bias.is_some() {
            self.bias.as_ref()
        } else if let LinearKind::Dense { bias, .. } = &self.kind {
            bias.as_ref()
        } else {
            None
        }
    }

    /// Forward `x` (`[..., in_features]`) applying base linear then summed LoRA residuals.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let dims = x.dims();
        let last = dims
            .last()
            .copied()
            .ok_or_else(|| weights_err("linear input must have rank >= 1"))?;
        if last == 0 {
            return Err(weights_err("linear input in_features must be positive"));
        }
        let in_features = last;
        let rows = x
            .elem_count()
            .checked_div(in_features)
            .ok_or_else(|| weights_err("linear input row count division failed"))?;
        let x2 = x.reshape((rows, in_features))?;

        let mut y2 = match &self.kind {
            LinearKind::Dense { weight, .. } => {
                if weight.rank() != 2 || weight.dims()[1] != in_features {
                    return Err(weights_err(format!(
                        "dense weight shape {:?} mismatches input in_features {in_features}",
                        weight.dims()
                    )));
                }
                let wdt = weight.dtype();
                let xx = x2.to_dtype(wdt)?;
                let wt = weight.t()?;
                xx.matmul(&wt)?
            }
            LinearKind::Quant(qm) => Module::forward(qm, &x2)?,
        };

        let out_cols = y2
            .dims()
            .get(1)
            .copied()
            .ok_or_else(|| weights_err("linear base output must be 2D"))?;
        let compute_dtype = y2.dtype();

        if let Some(b_extra) = self.effective_bias() {
            let bb = b_extra.to_dtype(compute_dtype)?.to_device(y2.device())?;
            if bb.elem_count() != out_cols {
                return Err(weights_err("linear bias element count mismatch"));
            }
            y2 = y2.broadcast_add(&bb)?;
        }

        if let Some(bd) = &self.bias_diff {
            let bdf = bd
                .flatten_all()?
                .to_device(y2.device())?
                .to_dtype(compute_dtype)?;
            if bdf.elem_count() != out_cols {
                return Err(weights_err(
                    "LoRA bias_diff size does not match output columns",
                ));
            }
            y2 = y2.broadcast_add(&bdf)?;
        }

        let x2c = x2.to_device(y2.device())?.to_dtype(compute_dtype)?;
        for ad in &self.adapters {
            let dd = ad.down.dims();
            if dd.len() != 2 || dd.get(1).copied() != Some(in_features) || dd[0] == 0 {
                return Err(weights_err(format!(
                    "LoRA adapter down shape {dd:?} mismatches input in_features {in_features}"
                )));
            }
            let ud = ad.up.dims();
            if ud.len() != 2 || ud[1] != dd[0] || ud[0] != out_cols {
                return Err(weights_err(format!(
                    "LoRA adapter up shape {ud:?} mismatches rank {} or output {out_cols}",
                    dd[0]
                )));
            }
            let d_t = ad
                .down
                .to_dtype(compute_dtype)?
                .to_device(y2.device())?
                .t()?;
            let h = x2c.matmul(&d_t)?;
            let u_t = ad.up.to_dtype(compute_dtype)?.to_device(y2.device())?.t()?;
            let r = h.matmul(&u_t)?.affine(f64::from(ad.scale), 0.0)?;
            y2 = y2.broadcast_add(&r)?;
        }

        let prefix_len = dims.len().saturating_sub(1);
        let mut out_dims = dims[..prefix_len].to_vec();
        out_dims.push(out_cols);
        Ok(y2.to_dtype(x.dtype())?.reshape(Shape::from(out_dims))?)
    }
}
