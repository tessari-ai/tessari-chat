//! Topology assembly from `WanVaeConfig` into ordered module lists.

use super::config::WanVaeConfig;
use super::plan::{
    AttentionSpec, CausalConvSpec, Conv2dSpec, DecoderPlan, DownLayer, EncoderPlan, ResampleMode,
    ResampleSpec, ResidualSpec, UpLayer, VaePlan,
};

fn res_spec(prefix: &str, in_c: usize, out_c: usize) -> ResidualSpec {
    ResidualSpec {
        prefix: prefix.to_string(),
        in_c,
        out_c,
        c1: CausalConvSpec::new(format!("{prefix}.residual.2"), in_c, out_c, 3),
        c2: CausalConvSpec::new(format!("{prefix}.residual.6"), out_c, out_c, 3),
        norm0_gamma: format!("{prefix}.residual.0.gamma"),
        norm1_gamma: format!("{prefix}.residual.3.gamma"),
        shortcut: if in_c != out_c {
            Some(CausalConvSpec::new(
                format!("{prefix}.shortcut"),
                in_c,
                out_c,
                1,
            ))
        } else {
            None
        },
    }
}

fn att_spec(prefix: &str, dim: usize) -> AttentionSpec {
    AttentionSpec {
        prefix: prefix.to_string(),
        dim,
        norm_gamma: format!("{prefix}.norm.gamma"),
        qkv: Conv2dSpec {
            prefix: format!("{prefix}.to_qkv"),
            in_c: dim,
            out_c: dim * 3,
            kernel: 1,
            stride: 1,
            pad: 0,
            bottom_right_extra_pad: false,
        },
        proj: Conv2dSpec {
            prefix: format!("{prefix}.proj"),
            in_c: dim,
            out_c: dim,
            kernel: 1,
            stride: 1,
            pad: 0,
            bottom_right_extra_pad: false,
        },
    }
}

fn rs_spec(prefix: &str, dim: usize, mode: ResampleMode) -> ResampleSpec {
    let down = matches!(
        mode,
        ResampleMode::Downsample2d | ResampleMode::Downsample3d
    );
    let spatial = if down {
        Conv2dSpec {
            prefix: format!("{prefix}.resample.1"),
            in_c: dim,
            out_c: dim,
            kernel: 3,
            stride: 2,
            pad: 0,
            bottom_right_extra_pad: true,
        }
    } else {
        Conv2dSpec {
            prefix: format!("{prefix}.resample.1"),
            in_c: dim,
            out_c: dim / 2,
            kernel: 3,
            stride: 1,
            pad: 1,
            bottom_right_extra_pad: false,
        }
    };
    let time_conv = match mode {
        ResampleMode::Downsample3d => Some(CausalConvSpec {
            prefix: format!("{prefix}.time_conv"),
            in_c: dim,
            out_c: dim,
            kt: 3,
            stride_t: 2,
            stride_hw: 1,
            pad_hw: 0,
            causal_left_pad: 0,
        }),
        ResampleMode::Upsample3d => Some(CausalConvSpec {
            prefix: format!("{prefix}.time_conv"),
            in_c: dim,
            out_c: dim * 2,
            kt: 3,
            stride_t: 1,
            stride_hw: 1,
            pad_hw: 0,
            causal_left_pad: 2,
        }),
        _ => None,
    };
    ResampleSpec {
        prefix: prefix.to_string(),
        mode,
        spatial,
        time_conv,
    }
}

/// Builds the full module topology for `cfg`.
pub(crate) fn build_plan(cfg: &WanVaeConfig) -> VaePlan {
    let m = cfg.dim;
    let dm = cfg.dim_mult;
    let ed = [m, m * dm[0], m * dm[1], m * dm[2], m * dm[3]];
    let mut downs = Vec::new();
    let mut idx = 0usize;
    for i in 0..4 {
        let mut in_d = ed[i];
        let out_d = ed[i + 1];
        for _ in 0..cfg.num_res_blocks {
            downs.push(DownLayer::Res(res_spec(
                &format!("encoder.downsamples.{idx}"),
                in_d,
                out_d,
            )));
            in_d = out_d;
            idx += 1;
        }
        if i < 3 {
            let mode = if cfg.temperal_downsample[i] {
                ResampleMode::Downsample3d
            } else {
                ResampleMode::Downsample2d
            };
            downs.push(DownLayer::Resample(rs_spec(
                &format!("encoder.downsamples.{idx}"),
                out_d,
                mode,
            )));
            idx += 1;
        }
    }
    let encoder = EncoderPlan {
        conv1: CausalConvSpec::new("encoder.conv1".to_string(), cfg.image_channels, ed[0], 3),
        downsamples: downs,
        middle0: res_spec("encoder.middle.0", ed[4], ed[4]),
        middle1: att_spec("encoder.middle.1", ed[4]),
        middle2: res_spec("encoder.middle.2", ed[4], ed[4]),
        head_gamma_key: "encoder.head.0.gamma".to_string(),
        head_conv: CausalConvSpec::new("encoder.head.2".to_string(), ed[4], cfg.z_dim * 2, 3),
    };

    let dd = [m * dm[3], m * dm[3], m * dm[2], m * dm[1], m * dm[0]];
    let t_ups = cfg.temperal_upsample();
    let mut ups = Vec::new();
    let mut uidx = 0usize;
    for i in 0..4 {
        let mut in_d = if i >= 1 { dd[i] / 2 } else { dd[i] };
        let out_d = dd[i + 1];
        for _ in 0..cfg.num_res_blocks + 1 {
            ups.push(UpLayer::Res(res_spec(
                &format!("decoder.upsamples.{uidx}"),
                in_d,
                out_d,
            )));
            in_d = out_d;
            uidx += 1;
        }
        if i < 3 {
            let mode = if t_ups[i] {
                ResampleMode::Upsample3d
            } else {
                ResampleMode::Upsample2d
            };
            ups.push(UpLayer::Resample(rs_spec(
                &format!("decoder.upsamples.{uidx}"),
                out_d,
                mode,
            )));
            uidx += 1;
        }
    }
    let decoder = DecoderPlan {
        conv1: CausalConvSpec::new("decoder.conv1".to_string(), cfg.z_dim, dd[0], 3),
        middle0: res_spec("decoder.middle.0", dd[0], dd[0]),
        middle1: att_spec("decoder.middle.1", dd[0]),
        middle2: res_spec("decoder.middle.2", dd[0], dd[0]),
        upsamples: ups,
        head_gamma_key: "decoder.head.0.gamma".to_string(),
        head_conv: CausalConvSpec::new(
            "decoder.head.2".to_string(),
            dd[4],
            cfg.conv_out_channels,
            3,
        ),
    };

    VaePlan {
        encoder,
        decoder,
        conv1: CausalConvSpec::new("conv1".to_string(), cfg.z_dim * 2, cfg.z_dim * 2, 1),
        conv2: CausalConvSpec::new("conv2".to_string(), cfg.z_dim, cfg.z_dim, 1),
    }
}
