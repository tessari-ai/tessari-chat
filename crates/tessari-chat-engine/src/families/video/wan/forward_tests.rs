//! Patchify layout, modulation gate and LoRA linear delta tests on tiny models.

use candle_core::{DType, Device, Tensor};

use super::config::WanDitConfig;
use super::support::{max_abs_diff, t_f32};
use super::WanDit;
use crate::error::Result;
use crate::ops::{LinearKind, LinearLayer};
use crate::weights::lora::LoraAdapter;

#[test]
fn wan_patch_embedding_2x2_patch_channel_and_token_layout() -> Result<()> {
    // Construct minimal patch conv: in_c=1, dim=4 out channels selecting 4 patch pixels (0,0),(0,1),(1,0),(1,1).
    let dev = Device::Cpu;
    let mut cfg = WanDitConfig::tiny();
    cfg.in_dim = 1;
    cfg.out_dim = 1;
    cfg.dim = 4;
    cfg.ffn_dim = 8;
    cfg.num_heads = 2;
    cfg.text_dim = 4;
    cfg.freq_dim = 4;

    let mut wvals = vec![0.0f32; 4 * 4];
    // weight layout [O=4, I=1, kt=1, kh=2, kw=2]: row o has 4 spatial taps at indices o*4 + (kh*2 + kw).
    for (o, pos) in [(0usize, 0usize), (1, 1), (2, 2), (3, 3)].iter() {
        wvals[o * 4 + pos] = 1.0;
    }
    let patch_w = t_f32(wvals, &[4, 1, 1, 2, 2], &dev)?;
    let top = super::dit::TopWeights {
        patch_w,
        patch_b: t_f32(vec![0.0f32; 4], &[4], &dev)?,
        te0: zero_lin(4, 4, &dev)?,
        te2: zero_lin(4, 4, &dev)?,
        ti0: zero_lin(4, 4, &dev)?,
        ti2: zero_lin(4, 4, &dev)?,
        tp1: zero_lin(4, 24, &dev)?,
        head_modulation: t_f32(vec![0.0f32; 8], &[1, 2, 4], &dev)?,
        head_linear: zero_lin(4, 4, &dev)?,
    };
    let dit = WanDit::from_parts(cfg, dev.clone(), Vec::new(), top, 0.0)?;
    let x = t_f32(vec![1.0f32, 2.0, 3.0, 4.0], &[1, 1, 1, 2, 2], &dev)?;
    let (tokens, grid) = dit.patch_embed(&x)?;
    assert_eq!(grid, (1, 1, 1));
    let tv = tokens.flatten_all()?.to_vec1::<f32>()?;
    assert_eq!(
        tv,
        vec![1.0, 2.0, 3.0, 4.0],
        "patch tokens must preserve t,h,w spatial flatten order"
    );
    Ok(())
}

fn zero_lin(i: usize, o: usize, dev: &Device) -> Result<LinearLayer> {
    Ok(LinearLayer {
        kind: crate::ops::LinearKind::Dense {
            weight: Tensor::zeros((o, i), DType::F32, dev)?,
            bias: None,
        },
        adapters: Vec::new(),
        bias: Some(Tensor::zeros(o, DType::F32, dev)?),
        bias_diff: None,
    })
}

#[test]
fn wan_lora_linear_literal_strength_delta_and_zero_bypass() -> Result<()> {
    let dev = Device::Cpu;
    // Base linear: x=[1,2] @ w^T where w=[[1,0],[0,1]] -> [1,2]; bias 0.
    let w = t_f32(vec![1.0f32, 0.0, 0.0, 1.0], &[2, 2], &dev)?;
    let down = t_f32(vec![1.0f32, 1.0, 2.0, 0.5], &[2, 2], &dev)?; // rank=2, in=2
    let up = t_f32(vec![1.0f32, 0.0, 0.5, 1.0], &[2, 2], &dev)?; // out=2, rank=2
    let x = t_f32(vec![1.0f32, 2.0], (1usize, 2usize), &dev)?;

    let base_lin = LinearLayer::new(
        LinearKind::Dense {
            weight: w.clone(),
            bias: None,
        },
        Vec::new(),
    );
    let y_base = base_lin.forward(&x)?;

    // Adapters scale = strength * (alpha/rank) = strength (alpha=rank) -> at strength=1 exact lora delta.
    let ad_full = LoraAdapter {
        down: down.clone(),
        up: up.clone(),
        scale: 1.0,
    };
    let lin_full = LinearLayer::new(
        LinearKind::Dense {
            weight: w.clone(),
            bias: None,
        },
        vec![ad_full],
    );
    let y_full = lin_full.forward(&x)?;
    // Expected lora delta: down @ x^T -> [1+2, 2+1] = [3, 3] -> up @ [3,3] -> [3, 1.5+3=4.5] -> y=[1+3, 2+4.5]=[4, 6.5]
    let yf = y_full.flatten_all()?.to_vec1::<f32>()?;
    assert!(
        (yf[0] - 4.0).abs() < 1e-5 && (yf[1] - 6.5).abs() < 1e-5,
        "LoRA literal output {yf:?} != [4, 6.5]"
    );

    // Strength=0 adapter (scale=0) must yield base output EXACTLY.
    let ad_zero = LoraAdapter {
        down,
        up,
        scale: 0.0,
    };
    let lin_zero = LinearLayer::new(
        LinearKind::Dense {
            weight: w,
            bias: None,
        },
        vec![ad_zero],
    );
    let y_zero = lin_zero.forward(&x)?;
    assert!(
        max_abs_diff(&y_zero, &y_base)? == 0.0,
        "scale=0 adapter must equal base exactly"
    );
    Ok(())
}
