//! Causal U-Net style CFM velocity estimator with resnet and transformer stages.

use candle_core::{DType, Device, Tensor};

use super::blocks::sinusoidal_time_emb_on;
use super::loader::PtLoader;
use super::transformer::BasicTfBlock;
use crate::error::{Error, Result};
use crate::families::audio::chatterbox::ops::{mish, pad1d_zeros, ConvW, LinW, LnW};

#[derive(Debug)]
pub(crate) struct ResnetW {
    pub b1_c: ConvW,
    pub b1_n: LnW,
    pub b2_c: ConvW,
    pub b2_n: LnW,
    pub mlp: LinW,
    pub res_c: ConvW,
}

impl ResnetW {
    fn causal_block(cw: &ConvW, nw: &LnW, x: &Tensor, mask: &Tensor) -> Result<Tensor> {
        let xm = x.broadcast_mul(mask)?;
        let xp = pad1d_zeros(&xm, 2, 0)?;
        let conv = cw.conv1d(&xp, 1, 0, 1)?.transpose(1, 2)?;
        let normed = nw.apply(&conv)?.transpose(1, 2)?;
        let act = mish(&normed)?;
        Ok(act.broadcast_mul(mask)?)
    }

    pub(crate) fn forward(&self, x: &Tensor, mask: &Tensor, t_emb: &Tensor) -> Result<Tensor> {
        let h1 = Self::causal_block(&self.b1_c, &self.b1_n, x, mask)?;
        let mt = self.mlp.apply(&mish(t_emb)?)?.unsqueeze(2)?;
        let h_mid = h1.broadcast_add(&mt)?;
        let h2 = Self::causal_block(&self.b2_c, &self.b2_n, &h_mid, mask)?;
        let xm = x.broadcast_mul(mask)?;
        let rc = self.res_c.conv1d(&xm, 1, 0, 1)?;
        Ok(h2.broadcast_add(&rc)?)
    }
}

#[derive(Debug)]
pub(crate) struct DownStage {
    pub resnet: ResnetW,
    pub tfs: Vec<BasicTfBlock>,
    pub downsample: ConvW,
}

#[derive(Debug)]
pub(crate) struct MidStage {
    pub resnet: ResnetW,
    pub tfs: Vec<BasicTfBlock>,
}

#[derive(Debug)]
pub(crate) struct UpStage {
    pub resnet: ResnetW,
    pub tfs: Vec<BasicTfBlock>,
    pub upsample: ConvW,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct EstDims {
    pub mel_c: usize,
    pub t_sin_dim: usize,
    pub heads: usize,
    pub head_dim: usize,
}

/// Loaded CFM velocity estimator weights and block layout.
#[derive(Debug)]
pub struct ConditionalEstimator {
    pub(crate) dims: EstDims,
    pub(crate) time_l1: LinW,
    pub(crate) time_l2: LinW,
    pub(crate) down_blocks: Vec<DownStage>,
    pub(crate) mid_blocks: Vec<MidStage>,
    pub(crate) up_blocks: Vec<UpStage>,
    pub(crate) fb_c: ConvW,
    pub(crate) fb_n: LnW,
    pub(crate) final_proj: ConvW,
}

fn load_resnet(pl: &mut PtLoader<'_>, prefix: &str) -> Result<ResnetW> {
    Ok(ResnetW {
        b1_c: pl.conv(&format!("{prefix}.block1.block.0"), true)?,
        b1_n: pl.ln(&format!("{prefix}.block1.block.2"), 1e-5)?,
        b2_c: pl.conv(&format!("{prefix}.block2.block.0"), true)?,
        b2_n: pl.ln(&format!("{prefix}.block2.block.2"), 1e-5)?,
        mlp: pl.lin(&format!("{prefix}.mlp.1"), true)?,
        res_c: pl.conv(&format!("{prefix}.res_conv"), true)?,
    })
}

fn load_tfs(
    pl: &mut PtLoader<'_>,
    prefix: &str,
    count: usize,
    heads: usize,
    head_dim: usize,
) -> Result<Vec<BasicTfBlock>> {
    let mut out = Vec::with_capacity(count);
    for j in 0..count {
        let p = format!("{prefix}.{j}");
        out.push(BasicTfBlock {
            norm1: pl.ln(&format!("{p}.norm1"), 1e-5)?,
            to_q: pl.lin(&format!("{p}.attn1.to_q"), false)?,
            to_k: pl.lin(&format!("{p}.attn1.to_k"), false)?,
            to_v: pl.lin(&format!("{p}.attn1.to_v"), false)?,
            to_out: pl.lin(&format!("{p}.attn1.to_out.0"), true)?,
            norm3: pl.ln(&format!("{p}.norm3"), 1e-5)?,
            ff_proj: pl.lin(&format!("{p}.ff.net.0.proj"), true)?,
            ff_out: pl.lin(&format!("{p}.ff.net.2"), true)?,
            heads,
            head_dim,
        });
    }
    Ok(out)
}

fn run_tf_list(x: &Tensor, mask: &Tensor, tfs: &[BasicTfBlock]) -> Result<Tensor> {
    let bias = BasicTfBlock::mask_to_attn_bias(mask)?;
    let mut h = x.transpose(1, 2)?.contiguous()?;
    for tf in tfs {
        h = tf.forward(&h, &bias)?;
    }
    Ok(h.transpose(1, 2)?.contiguous()?)
}

impl ConditionalEstimator {
    pub(crate) fn load_from_pt(pl: &mut PtLoader<'_>) -> Result<Self> {
        let dims = EstDims {
            mel_c: 80,
            t_sin_dim: 320,
            heads: 8,
            head_dim: 64,
        };
        let ep = "flow.decoder.estimator";
        let time_l1 = pl.lin(&format!("{ep}.time_mlp.linear_1"), true)?;
        let time_l2 = pl.lin(&format!("{ep}.time_mlp.linear_2"), true)?;

        let mut down_blocks = Vec::with_capacity(1);
        for i in 0..1 {
            let dp = format!("{ep}.down_blocks.{i}");
            down_blocks.push(DownStage {
                resnet: load_resnet(pl, &format!("{dp}.0"))?,
                tfs: load_tfs(pl, &format!("{dp}.1"), 4, dims.heads, dims.head_dim)?,
                downsample: pl.conv(&format!("{dp}.2"), true)?,
            });
        }

        let mut mid_blocks = Vec::with_capacity(12);
        for m in 0..12 {
            let mp = format!("{ep}.mid_blocks.{m}");
            mid_blocks.push(MidStage {
                resnet: load_resnet(pl, &format!("{mp}.0"))?,
                tfs: load_tfs(pl, &format!("{mp}.1"), 4, dims.heads, dims.head_dim)?,
            });
        }

        let mut up_blocks = Vec::with_capacity(1);
        for i in 0..1 {
            let up = format!("{ep}.up_blocks.{i}");
            up_blocks.push(UpStage {
                resnet: load_resnet(pl, &format!("{up}.0"))?,
                tfs: load_tfs(pl, &format!("{up}.1"), 4, dims.heads, dims.head_dim)?,
                upsample: pl.conv(&format!("{up}.2"), true)?,
            });
        }

        Ok(Self {
            dims,
            time_l1,
            time_l2,
            down_blocks,
            mid_blocks,
            up_blocks,
            fb_c: pl.conv(&format!("{ep}.final_block.block.0"), true)?,
            fb_n: pl.ln(&format!("{ep}.final_block.block.2"), 1e-5)?,
            final_proj: pl.conv(&format!("{ep}.final_proj"), true)?,
        })
    }

    /// Builds tiny random-weight estimator for non-ignored structural unit tests.
    #[cfg(test)]
    pub(crate) fn synthetic_for_test(device: &Device) -> Result<Self> {
        super::etest::build_tiny_estimator(device)
    }

    fn time_embedding(&self, t: &Tensor, device: &Device) -> Result<Tensor> {
        let tv: Vec<f32> = if t.dims().is_empty() {
            vec![t.to_scalar::<f32>()?]
        } else {
            t.flatten_all()?.to_vec1::<f32>()?
        };
        let sin_emb = sinusoidal_time_emb_on(&tv, self.dims.t_sin_dim, 1000.0, device)?;
        let h = self.time_l1.apply(&sin_emb)?.silu()?;
        self.time_l2.apply(&h)
    }

    /// Computes velocity field on `[B, C, T]` tensors from packed `x, mu, spks, cond` and time embedding `t`.
    pub fn forward(
        &self,
        x: &Tensor,
        mask: &Tensor,
        mu: &Tensor,
        t: &Tensor,
        spks: &Tensor,
        cond: &Tensor,
    ) -> Result<Tensor> {
        let xd = x.dims();
        if xd.len() != 3 || xd[1] != self.dims.mel_c {
            return Err(Error::validation(
                "estimator x must have shape [B, mel_c, T]",
            ));
        }
        let (b_sz, c_m, t_len) = (xd[0], xd[1], xd[2]);
        let device = x.device().clone();
        let t_emb = self.time_embedding(t, &device)?;

        let mut packed = Tensor::cat(&[x, mu], 1)?;
        let sc = spks.dims()[spks.dims().len() - 1];
        if sc != c_m {
            return Err(Error::validation(
                "estimator spks last dim must equal mel_c",
            ));
        }
        let spk_3d = if spks.dims().len() == 2 {
            spks.reshape((spks.dims()[0], sc, 1))?
        } else {
            spks.clone()
        };
        let expand_zeros = Tensor::zeros((b_sz, sc, t_len), DType::F32, &device)?;
        let spk_rep = spk_3d.broadcast_add(&expand_zeros)?;
        packed = Tensor::cat(&[&packed, &spk_rep, cond], 1)?;

        let mut masks: Vec<Tensor> = vec![mask.to_dtype(DType::F32)?];
        let mut hiddens: Vec<Tensor> = Vec::new();
        let mut h = packed;

        for db in &self.down_blocks {
            let mask_down = masks
                .last()
                .cloned()
                .ok_or_else(|| Error::validation("empty masks stack"))?;
            h = db.resnet.forward(&h, &mask_down, &t_emb)?;
            h = run_tf_list(&h, &mask_down, &db.tfs)?;
            hiddens.push(h.clone());
            let hm = h.broadcast_mul(&mask_down)?;
            let hp = pad1d_zeros(&hm, 2, 0)?;
            h = db.downsample.conv1d(&hp, 1, 0, 1)?;
            let m_next = mask_down;
            masks.push(m_next);
        }
        if !masks.is_empty() {
            masks.pop();
        }

        let mask_mid = masks
            .last()
            .cloned()
            .ok_or_else(|| Error::validation("empty mask_mid"))?;
        for mb in &self.mid_blocks {
            h = mb.resnet.forward(&h, &mask_mid, &t_emb)?;
            h = run_tf_list(&h, &mask_mid, &mb.tfs)?;
        }

        for ub in &self.up_blocks {
            let mask_up = masks
                .pop()
                .ok_or_else(|| Error::validation("empty mask_up stack"))?;
            let skip = hiddens
                .pop()
                .ok_or_else(|| Error::validation("empty hiddens stack"))?;
            let sk_len = skip.dims()[2];
            let h_crop = h.narrow(2, 0, sk_len)?;
            let cat_skip = Tensor::cat(&[&h_crop, &skip], 1)?;
            h = ub.resnet.forward(&cat_skip, &mask_up, &t_emb)?;
            h = run_tf_list(&h, &mask_up, &ub.tfs)?;
            let hm = h.broadcast_mul(&mask_up)?;
            let hp = pad1d_zeros(&hm, 2, 0)?;
            h = ub.upsample.conv1d(&hp, 1, 0, 1)?;
        }

        let mf = mask.to_dtype(DType::F32)?;
        let xf = h.broadcast_mul(&mf)?;
        let xfp = pad1d_zeros(&xf, 2, 0)?;
        let fc = self.fb_c.conv1d(&xfp, 1, 0, 1)?.transpose(1, 2)?;
        let fnorm = self.fb_n.apply(&fc)?.transpose(1, 2)?;
        let fact = mish(&fnorm)?.broadcast_mul(&mf)?;
        let out = self.final_proj.conv1d(&fact, 1, 0, 1)?;
        Ok(out.broadcast_mul(&mf)?)
    }
}
