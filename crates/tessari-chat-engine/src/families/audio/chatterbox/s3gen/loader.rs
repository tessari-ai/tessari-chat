//! Shared `PtCheckpoint` tensor loader recording every consumed key under `StrictLoadTracker`.

use candle_core::{DType, Device, Tensor};

use crate::error::Result;
use crate::families::audio::chatterbox::ops::{ConvW, LinW, LnW};
use crate::weights::{PtCheckpoint, StrictLoadTracker};

pub(crate) struct PtLoader<'a> {
    pt: &'a PtCheckpoint,
    tr: &'a mut StrictLoadTracker,
    dev: Device,
}

impl<'a> PtLoader<'a> {
    pub(crate) fn new(pt: &'a PtCheckpoint, tr: &'a mut StrictLoadTracker, dev: &Device) -> Self {
        Self {
            pt,
            tr,
            dev: dev.clone(),
        }
    }

    pub(crate) fn tensor(&mut self, full_key: &str) -> Result<Tensor> {
        let t = self.pt.tensor(full_key, &self.dev)?.to_dtype(DType::F32)?;
        self.tr.record_loaded(full_key)?;
        Ok(t)
    }

    pub(crate) fn lin(&mut self, prefix: &str, with_bias: bool) -> Result<LinW> {
        let w = self.tensor(&format!("{prefix}.weight"))?;
        let b = if with_bias {
            Some(self.tensor(&format!("{prefix}.bias"))?)
        } else {
            None
        };
        Ok(LinW { w, b })
    }

    pub(crate) fn conv(&mut self, prefix: &str, with_bias: bool) -> Result<ConvW> {
        let w = self.tensor(&format!("{prefix}.weight"))?;
        let b = if with_bias {
            Some(self.tensor(&format!("{prefix}.bias"))?)
        } else {
            None
        };
        Ok(ConvW { w, b })
    }

    pub(crate) fn ln(&mut self, prefix: &str, eps: f64) -> Result<LnW> {
        let w = self.tensor(&format!("{prefix}.weight"))?;
        let b = self.tensor(&format!("{prefix}.bias"))?;
        Ok(LnW { w, b, eps })
    }
}
