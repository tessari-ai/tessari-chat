//! `RotatedInt8Linear`: CPU-resident quantized weights, transient on-device dequant per forward.

use candle_core::{DType, Shape, Tensor};
use safetensors::Dtype;

use crate::error::Result;
use crate::weights::common::weights_err;
use crate::weights::safetensors::SafetensorsSource;

use super::hadamard::{rotate_activation_groups, validate_group_size};
use super::quant::{
    dequantize_signed_rows, int8_matmul_rowwise, parse_comfy_quant, quantize_activation_rows,
    ComfyQuantConfig,
};

/// Linear layer holding I8 weights and F32 row scales on CPU (no full BF16/F32 weight residency).
#[derive(Clone, Debug)]
pub struct RotatedInt8Linear {
    q_bytes: Vec<u8>,
    row_scales: Vec<f32>,
    in_features: usize,
    out_features: usize,
    group_size: usize,
    compute_dtype: DType,
}

impl RotatedInt8Linear {
    /// Builds from raw I8 weight bytes, row scales, dimensions and quantization config.
    pub fn from_parts(
        q_weight_bytes: &[u8],
        row_scales: &[f32],
        out_features: usize,
        in_features: usize,
        config: &ComfyQuantConfig,
        compute_dtype: DType,
    ) -> Result<Self> {
        if config.format != "int8_tensorwise" {
            return Err(weights_err(format!(
                "unsupported comfy_quant format '{}', expected int8_tensorwise",
                config.format
            )));
        }
        let expected = out_features
            .checked_mul(in_features)
            .ok_or_else(|| weights_err("linear size overflow"))?;
        if out_features == 0 || in_features == 0 || q_weight_bytes.len() != expected {
            return Err(weights_err(
                "q_weight byte length does not match dimensions",
            ));
        }
        if row_scales.len() != out_features {
            return Err(weights_err("row scale count does not match out_features"));
        }
        let group_size = if config.convrot.unwrap_or(false) {
            let g = config.convrot_groupsize.unwrap_or(256);
            validate_group_size(g, in_features)?;
            g
        } else {
            0
        };
        Ok(Self {
            q_bytes: q_weight_bytes.to_vec(),
            row_scales: row_scales.to_vec(),
            in_features,
            out_features,
            group_size,
            compute_dtype,
        })
    }

    /// Loads `<prefix>.weight`, quantization metadata tensor and `.weight_scale`/`.scale_weight`.
    pub fn from_safetensors(
        source: &SafetensorsSource,
        prefix: &str,
        compute_dtype: DType,
    ) -> Result<Self> {
        let w_key = format!("{prefix}.weight");
        if source.dtype(&w_key)? != Dtype::I8 {
            return Err(weights_err(format!("'{w_key}' dtype is not I8")));
        }
        let dims = source.shape(&w_key)?;
        if dims.len() != 2 {
            return Err(weights_err(format!("'{w_key}' shape {dims:?} is not 2D")));
        }
        let out_features = dims[0];
        let in_features = dims[1];

        let cq_key = format!("{prefix}.comfy_quant");
        if source.dtype(&cq_key)? != Dtype::U8 {
            return Err(weights_err(format!("'{cq_key}' dtype is not U8")));
        }
        let cfg = parse_comfy_quant(&source.raw_bytes(&cq_key)?)?;

        let ws_key = format!("{prefix}.weight_scale");
        let sw_key = format!("{prefix}.scale_weight");
        let sk = if source.contains(&ws_key) {
            ws_key
        } else if source.contains(&sw_key) {
            sw_key
        } else {
            return Err(crate::error::Error::WeightsNotFound {
                name: format!("{ws_key} or {sw_key}"),
            });
        };
        let row_scales = source
            .tensor_as(&sk, DType::F32, &candle_core::Device::Cpu)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let q_bytes = source.raw_bytes(&w_key)?;
        Self::from_parts(
            &q_bytes,
            &row_scales,
            out_features,
            in_features,
            &cfg,
            compute_dtype,
        )
    }

    /// Input feature dimension.
    pub fn in_features(&self) -> usize {
        self.in_features
    }

    /// Output feature dimension.
    pub fn out_features(&self) -> usize {
        self.out_features
    }

    /// Hadamard group size (`0` when `convrot` is disabled).
    pub fn group_size(&self) -> usize {
        self.group_size
    }

    /// Quantized weight byte length (`in_features * out_features`).
    pub fn quantized_byte_len(&self) -> usize {
        self.q_bytes.len()
    }

    /// CPU-resident bytes held on this struct (`i8` weights + `f32` row scales).
    pub fn resident_cpu_bytes(&self) -> usize {
        self.q_bytes
            .len()
            .saturating_add(self.row_scales.len().saturating_mul(4))
    }

    fn check_and_flatten_input(&self, x: &Tensor) -> Result<(Vec<usize>, usize, Tensor)> {
        let dims = x.dims();
        let last = dims
            .last()
            .copied()
            .ok_or_else(|| weights_err("linear input must have rank >= 1"))?;
        if last != self.in_features || self.in_features == 0 {
            return Err(weights_err(format!(
                "input last dim {last} != layer in_features {}",
                self.in_features
            )));
        }
        let rows = x
            .elem_count()
            .checked_div(self.in_features)
            .ok_or_else(|| weights_err("input rows division failed"))?;
        let flat = x.reshape((rows, self.in_features))?;
        Ok((dims.to_vec(), rows, flat))
    }

    fn out_shape(&self, orig_dims: &[usize]) -> Vec<usize> {
        let prefix_len = orig_dims.len().saturating_sub(1);
        let mut out = orig_dims[..prefix_len].to_vec();
        out.push(self.out_features);
        out
    }

    /// Forward via group-rotated activations and transient dequantized weight matmul on device.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (orig_dims, _rows, x_flat) = self.check_and_flatten_input(x)?;
        let compute = x_flat.to_dtype(self.compute_dtype)?;
        let x_rot = if self.group_size > 0 {
            rotate_activation_groups(&compute, self.group_size)?
        } else {
            compute
        };

        // Transient one-layer dequantized weight on device, dropped before return.
        let w_deq = dequantize_signed_rows(
            &self.q_bytes,
            &self.row_scales,
            self.out_features,
            self.in_features,
            self.compute_dtype,
            x.device(),
        )?;
        let wt = w_deq.t()?;
        let y = x_rot.matmul(&wt)?;
        drop(wt);
        drop(w_deq);
        // Release transient weight matrices from candle Metal buffer pool & residency set now.
        x.device().synchronize()?;

        let out_shape = self.out_shape(&orig_dims);
        Ok(y.reshape(Shape::from(out_shape))?.to_dtype(x.dtype())?)
    }

    /// Integer activation quantization and I32 accumulation forward on CPU math.
    pub fn forward_quantized_i32(&self, x: &Tensor) -> Result<Tensor> {
        let (orig_dims, rows, x_flat) = self.check_and_flatten_input(x)?;
        let vals: Vec<f32> = x_flat
            .to_device(&candle_core::Device::Cpu)?
            .to_dtype(DType::F32)?
            .to_vec2::<f32>()?
            .into_iter()
            .flatten()
            .collect();
        let (q_x, sx) = quantize_activation_rows(
            &vals,
            rows,
            self.in_features,
            self.group_size,
            self.group_size > 0,
        )?;
        let q_weight_i8: Vec<i8> = self
            .q_bytes
            .iter()
            .map(|b| i8::from_le_bytes([*b]))
            .collect();
        let y_vals = int8_matmul_rowwise(
            &q_x,
            &q_weight_i8,
            &sx,
            &self.row_scales,
            rows,
            self.out_features,
            self.in_features,
        )?;
        let out_shape = self.out_shape(&orig_dims);
        Ok(Tensor::from_vec(y_vals, Shape::from(out_shape), x.device())?.to_dtype(x.dtype())?)
    }
}
