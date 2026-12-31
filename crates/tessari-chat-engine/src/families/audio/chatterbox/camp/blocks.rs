//! CAMPPlus building blocks: FCM head, TDNN, CAM-dense layers, transit and pooling.

use candle_core::{DType, Device, Tensor};
use num_traits::ToPrimitive;

use crate::error::{Error, Result};
use crate::families::audio::chatterbox::ops::{conv2d_op, sigmoid_s, BnW, ConvW};

#[derive(Debug)]
pub(crate) struct Res2d {
    pub c1: ConvW,
    pub bn1: BnW,
    pub c2: ConvW,
    pub bn2: BnW,
    pub shortcut: Option<(ConvW, BnW)>,
    pub sh: usize,
}

impl Res2d {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let h = conv2d_op(x, &self.c1.w, None, self.sh, 1, 1)?;
        let h = self.bn1.apply_2d(&h)?.relu()?;
        let h2 = conv2d_op(&h, &self.c2.w, None, 1, 1, 1)?;
        let h2 = self.bn2.apply_2d(&h2)?;
        let sc = match &self.shortcut {
            Some((cw, bns)) => {
                let s = conv2d_op(x, &cw.w, None, self.sh, 1, 0)?;
                bns.apply_2d(&s)?
            }
            None => x.clone(),
        };
        Ok(h2.broadcast_add(&sc)?.relu()?)
    }
}

#[derive(Debug)]
pub(crate) struct HeadW {
    pub c1: ConvW,
    pub bn1: BnW,
    pub layer1: Vec<Res2d>,
    pub layer2: Vec<Res2d>,
    pub c2: ConvW,
    pub bn2: BnW,
}

impl HeadW {
    pub(crate) fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let d = x.dims();
        if d.len() != 3 {
            return Err(Error::validation("FCM head expects 3D [B, F, T] input"));
        }
        let mut h = x.unsqueeze(1)?.contiguous()?; // [B, 1, F, T]
        h = conv2d_op(&h, &self.c1.w, None, 1, 1, 1)?;
        h = self.bn1.apply_2d(&h)?.relu()?;
        for r in &self.layer1 {
            h = r.forward(&h)?;
        }
        for r in &self.layer2 {
            h = r.forward(&h)?;
        }
        h = conv2d_op(&h, &self.c2.w, None, 2, 1, 1)?;
        h = self.bn2.apply_2d(&h)?.relu()?;
        h = h.contiguous()?;
        let hd = h.dims();
        Ok(h.reshape((hd[0], hd[1] * hd[2], hd[3]))?)
    }
}

#[derive(Debug)]
pub(crate) struct TdnnLayerW {
    pub conv: ConvW,
    pub bn: BnW,
    pub stride: usize,
    pub pad: usize,
    pub dil: usize,
}

impl TdnnLayerW {
    pub(crate) fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let c = self.conv.conv1d(x, self.stride, self.pad, self.dil)?;
        Ok(self.bn.apply_1d(&c)?.relu()?)
    }
}

#[derive(Debug)]
pub(crate) struct CamLayerW {
    pub linear_local: ConvW,
    pub linear1: ConvW,
    pub linear2: ConvW,
    pub dil: usize,
    pub pad: usize,
}

fn seg_pool_host(x: &Tensor) -> Result<Tensor> {
    let d = x.dims();
    let (b_sz, c_ch, t_len) = (d[0], d[1], d[2]);
    let xc = x
        .to_device(&Device::Cpu)?
        .to_dtype(DType::F32)?
        .contiguous()?;
    let xv = xc.flatten_all()?.to_vec1::<f32>()?;
    let mut out = vec![0.0f32; b_sz * c_ch * t_len];
    for b in 0..b_sz {
        for c in 0..c_ch {
            let base = (b * c_ch + c) * t_len;
            for s in (0..t_len).step_by(100) {
                let e = (s + 100).min(t_len);
                let mut sum = 0.0f32;
                for t in s..e {
                    sum += xv[base + t];
                }
                let cnt = (e - s).to_f32().unwrap_or(1.0);
                let mean_v = sum / cnt;
                for t in s..e {
                    out[base + t] = mean_v;
                }
            }
        }
    }
    Ok(Tensor::from_vec(out, (b_sz, c_ch, t_len), x.device())?)
}

impl CamLayerW {
    pub(crate) fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let y = self.linear_local.conv1d(x, 1, self.pad, self.dil)?;
        let mean_t = x.mean_keepdim(candle_core::D::Minus1)?;
        let seg = seg_pool_host(x)?;
        let ctx = mean_t.broadcast_add(&seg)?;
        let c1 = self.linear1.conv1d(&ctx, 1, 0, 1)?.relu()?;
        let m = sigmoid_s(&self.linear2.conv1d(&c1, 1, 0, 1)?)?;
        Ok(y.broadcast_mul(&m)?)
    }
}

#[derive(Debug)]
pub(crate) struct CamDenseLayerW {
    pub bn1: BnW,
    pub conv1: ConvW,
    pub bn2: BnW,
    pub cam: CamLayerW,
}

impl CamDenseLayerW {
    pub(crate) fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let n1 = self.bn1.apply_1d(x)?.relu()?;
        let l1 = self.conv1.conv1d(&n1, 1, 0, 1)?;
        let n2 = self.bn2.apply_1d(&l1)?.relu()?;
        self.cam.forward(&n2)
    }
}

#[derive(Debug)]
pub(crate) struct CamDenseBlockW {
    pub layers: Vec<CamDenseLayerW>,
}

impl CamDenseBlockW {
    pub(crate) fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let mut cur = x.clone();
        for layer in &self.layers {
            let o = layer.forward(&cur)?;
            cur = Tensor::cat(&[&cur, &o], 1)?;
        }
        Ok(cur)
    }
}

#[derive(Debug)]
pub(crate) struct TransitW {
    pub bn: BnW,
    pub conv: ConvW,
}

impl TransitW {
    pub(crate) fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let n = self.bn.apply_1d(x)?.relu()?;
        self.conv.conv1d(&n, 1, 0, 1)
    }
}

#[derive(Debug)]
pub(crate) struct StatsDenseW {
    pub out_bn: BnW,
    pub dense_conv: ConvW,
    pub dense_bn: BnW,
}

impl StatsDenseW {
    pub(crate) fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let h = self.out_bn.apply_1d(x)?.relu()?;
        let t_len = h.dims()[2];
        if t_len < 2 {
            return Err(Error::validation("StatsPool needs at least 2 time frames"));
        }
        let mean2 = h.mean_keepdim(candle_core::D::Minus1)?.squeeze(2)?;
        let var_sum = h
            .broadcast_sub(&mean2.unsqueeze(2)?)?
            .sqr()?
            .sum_keepdim(candle_core::D::Minus1)?;
        let denom = (t_len - 1).to_f64().unwrap_or(1.0);
        let std2 = var_sum.affine(1.0 / denom, 0.0)?.sqrt()?.squeeze(2)?;
        let stats = Tensor::cat(&[mean2, std2], 1)?; // [B, 2*C] with mean first, std second
        let stats_3d = stats.unsqueeze(2)?.contiguous()?;
        let c = self.dense_conv.conv1d(&stats_3d, 1, 0, 1)?;
        let b = self.dense_bn.apply_1d(&c)?;
        Ok(b.squeeze(2)?)
    }
}
