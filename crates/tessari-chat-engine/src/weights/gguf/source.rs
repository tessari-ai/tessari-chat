//! Per-tensor seek reader bridging GGUF files into candle tensors and QMatMul.

use std::fs::File;
use std::path::{Path, PathBuf};

use candle_core::quantized::gguf_file::TensorInfo as CandleGgufTensorInfo;
use candle_core::quantized::{QMatMul, QTensor};
use candle_core::{DType, Device, Shape, Tensor};

use crate::error::{Error, Result};

use super::types::GgufDirectory;

/// Read-only GGUF file handle metadata; opens file per tensor seek read.
#[derive(Clone, Debug)]
pub struct GgufSource {
    path: PathBuf,
    directory: GgufDirectory,
}

impl GgufSource {
    /// Open a GGUF file and parse its validated header directory.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let p = path.as_ref();
        let mut f = File::open(p)?;
        let directory = GgufDirectory::read_from(&mut f)?;
        Ok(Self {
            path: p.to_path_buf(),
            directory,
        })
    }

    /// Build a `GgufSource` over an already-validated logical-name directory.
    pub(crate) fn from_directory(path: PathBuf, directory: GgufDirectory) -> Result<Self> {
        use super::types::GGUF_MAX_SINGLE_TENSOR_BYTES;
        use crate::weights::common::weights_err;

        if directory.alignment == 0 || !directory.alignment.is_power_of_two() {
            return Err(weights_err("invalid directory alignment"));
        }
        let f = File::open(&path)?;
        let file_len = f.metadata()?.len();
        if directory.data_offset > file_len {
            return Err(weights_err("directory data_offset past EOF"));
        }
        for info in directory.tensors.values() {
            if info.absolute_offset < directory.data_offset {
                return Err(weights_err("tensor offset before data section"));
            }
            let expect_abs = directory
                .data_offset
                .checked_add(info.rel_offset)
                .ok_or_else(|| weights_err("tensor offset overflow"))?;
            if info.absolute_offset != expect_abs {
                return Err(weights_err("absolute_offset inconsistent with rel_offset"));
            }
            let mut n_elems = 1usize;
            for d in &info.shape {
                n_elems = n_elems
                    .checked_mul(*d)
                    .ok_or_else(|| weights_err("tensor shape overflow"))?;
            }
            let block = info.dtype.block_size();
            if block == 0 || !n_elems.is_multiple_of(block) {
                return Err(weights_err("tensor shape not divisible by block size"));
            }
            let size_usize = (n_elems / block)
                .checked_mul(info.dtype.type_size())
                .ok_or_else(|| weights_err("tensor size overflow"))?;
            let expected_bytes =
                u64::try_from(size_usize).map_err(|_| weights_err("tensor size u64 overflow"))?;
            if expected_bytes != info.size_bytes || info.size_bytes > GGUF_MAX_SINGLE_TENSOR_BYTES {
                return Err(weights_err("tensor size_bytes mismatch or exceeds cap"));
            }
            let end = info
                .absolute_offset
                .checked_add(info.size_bytes)
                .ok_or_else(|| weights_err("tensor end overflow"))?;
            if end > file_len {
                return Err(weights_err("tensor range past EOF"));
            }
        }
        Ok(Self { path, directory })
    }

    /// Parsed GGUF header directory.
    pub fn directory(&self) -> &GgufDirectory {
        &self.directory
    }

    /// Path to the underlying `.gguf` file.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Sorted tensor names present in the GGUF directory.
    pub fn keys(&self) -> Vec<String> {
        self.directory.keys()
    }

    /// Read exact raw on-disk tensor payload bytes (quantized blocks or floats).
    pub fn raw_tensor_bytes(&self, name: &str) -> Result<Vec<u8>> {
        let info = self.directory.tensor_info(name)?;
        crate::weights::common::read_range_at(&self.path, info.absolute_offset, info.size_bytes)
    }

    /// Load one tensor into a candle `QTensor` on `device` via candle's per-tensor reader.
    pub fn qtensor(&self, name: &str, device: &Device) -> Result<QTensor> {
        let info = self.directory.tensor_info(name)?;
        let mut f = File::open(&self.path)?;
        let ti = CandleGgufTensorInfo {
            ggml_dtype: info.dtype,
            shape: Shape::from(info.shape.clone()),
            offset: info.rel_offset,
        };
        ti.read(&mut f, self.directory.data_offset, device)
            .map_err(Error::from)
    }

    /// Build a candle `QMatMul` for a quantized linear weight tensor.
    pub fn qmatmul(&self, name: &str, device: &Device) -> Result<QMatMul> {
        QMatMul::from_qtensor(self.qtensor(name, device)?).map_err(Error::from)
    }

    /// Load an F32/F16/BF16 tensor (or dequantize a quantized tensor) to `DType::F32`.
    pub fn tensor(&self, name: &str, device: &Device) -> Result<Tensor> {
        let info = self.directory.tensor_info(name)?;
        let shape = Shape::from(info.shape.clone());
        use candle_core::quantized::GgmlDType;
        match info.dtype {
            GgmlDType::F32 => {
                let b = self.raw_tensor_bytes(name)?;
                crate::weights::bytes::tensor_from_f32_le(&b, shape, device)
            }
            GgmlDType::F16 => {
                let b = self.raw_tensor_bytes(name)?;
                crate::weights::bytes::tensor_from_f16_le(&b, shape, device)?
                    .to_dtype(DType::F32)
                    .map_err(Error::from)
            }
            GgmlDType::BF16 => {
                let b = self.raw_tensor_bytes(name)?;
                crate::weights::bytes::tensor_from_bf16_le(&b, shape, device)?
                    .to_dtype(DType::F32)
                    .map_err(Error::from)
            }
            _ => {
                let qt = self.qtensor(name, device)?;
                Ok(qt.dequantize(device)?.to_dtype(DType::F32)?)
            }
        }
    }

    /// Load tensor and convert to requested candle `DType` on `device`.
    pub fn tensor_as(&self, name: &str, dtype: DType, device: &Device) -> Result<Tensor> {
        Ok(self.tensor(name, device)?.to_dtype(dtype)?)
    }
}
