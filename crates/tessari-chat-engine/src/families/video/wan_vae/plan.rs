//! Mechanical module topology, expected tensor shapes and cache slot counts.

/// Causal 3D convolution specification (temporal left pad handled explicitly outside conv taps).
#[derive(Clone, Debug)]
pub(crate) struct CausalConvSpec {
    pub prefix: String,
    pub in_c: usize,
    pub out_c: usize,
    pub kt: usize,
    pub stride_t: usize,
    pub stride_hw: usize,
    pub pad_hw: usize,
    pub causal_left_pad: usize,
}

impl CausalConvSpec {
    pub(crate) fn new(prefix: String, in_c: usize, out_c: usize, kt: usize) -> Self {
        Self {
            prefix,
            in_c,
            out_c,
            kt,
            stride_t: 1,
            stride_hw: 1,
            pad_hw: if kt == 1 { 0 } else { 1 },
            causal_left_pad: if kt == 1 { 0 } else { kt - 1 },
        }
    }

    pub(crate) fn kernel_dims(&self) -> (usize, usize, usize) {
        let kh = if self.kt == 1 || self.pad_hw == 0 {
            1
        } else {
            3
        };
        (self.kt, kh, kh)
    }

    pub(crate) fn spatial_only_weight_shape(&self) -> Vec<usize> {
        let (kt, kh, kw) = self.kernel_dims();
        vec![self.out_c, self.in_c, kt, kh, kw]
    }
}

/// 2D spatial convolution specification.
#[derive(Clone, Debug)]
pub(crate) struct Conv2dSpec {
    pub prefix: String,
    pub in_c: usize,
    pub out_c: usize,
    pub kernel: usize,
    pub stride: usize,
    pub pad: usize,
    pub bottom_right_extra_pad: bool,
}

impl Conv2dSpec {
    pub(crate) fn weight_shape(&self) -> Vec<usize> {
        vec![self.out_c, self.in_c, self.kernel, self.kernel]
    }
}

/// Residual block specification.
#[derive(Clone, Debug)]
pub(crate) struct ResidualSpec {
    pub prefix: String,
    pub in_c: usize,
    pub out_c: usize,
    pub c1: CausalConvSpec,
    pub c2: CausalConvSpec,
    pub norm0_gamma: String,
    pub norm1_gamma: String,
    pub shortcut: Option<CausalConvSpec>,
}

/// Spatial single-head self-attention block specification.
#[derive(Clone, Debug)]
pub(crate) struct AttentionSpec {
    pub prefix: String,
    pub dim: usize,
    pub norm_gamma: String,
    pub qkv: Conv2dSpec,
    pub proj: Conv2dSpec,
}

/// Spatial/temporal resample mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ResampleMode {
    Upsample2d,
    Upsample3d,
    Downsample2d,
    Downsample3d,
}

/// Resample module specification.
#[derive(Clone, Debug)]
pub(crate) struct ResampleSpec {
    pub prefix: String,
    pub mode: ResampleMode,
    pub spatial: Conv2dSpec,
    pub time_conv: Option<CausalConvSpec>,
}

impl ResampleSpec {
    #[cfg(test)]
    #[cfg(test)]
    #[cfg(test)]
    pub(crate) fn mode_str(&self) -> &'static str {
        match self.mode {
            ResampleMode::Upsample2d => "upsample2d",
            ResampleMode::Upsample3d => "upsample3d",
            ResampleMode::Downsample2d => "downsample2d",
            ResampleMode::Downsample3d => "downsample3d",
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) enum DownLayer {
    Res(ResidualSpec),
    Resample(ResampleSpec),
}

#[derive(Clone, Debug)]
pub(crate) enum UpLayer {
    Res(ResidualSpec),
    Resample(ResampleSpec),
}

#[derive(Clone, Debug)]
pub(crate) struct EncoderPlan {
    pub conv1: CausalConvSpec,
    pub downsamples: Vec<DownLayer>,
    pub middle0: ResidualSpec,
    pub middle1: AttentionSpec,
    pub middle2: ResidualSpec,
    pub head_gamma_key: String,
    pub head_conv: CausalConvSpec,
}

#[derive(Clone, Debug)]
pub(crate) struct DecoderPlan {
    pub conv1: CausalConvSpec,
    pub middle0: ResidualSpec,
    pub middle1: AttentionSpec,
    pub middle2: ResidualSpec,
    pub upsamples: Vec<UpLayer>,
    pub head_gamma_key: String,
    pub head_conv: CausalConvSpec,
}

#[derive(Clone, Debug)]
pub(crate) struct VaePlan {
    pub encoder: EncoderPlan,
    pub decoder: DecoderPlan,
    pub conv1: CausalConvSpec,
    pub conv2: CausalConvSpec,
}
