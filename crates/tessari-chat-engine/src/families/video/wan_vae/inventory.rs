//! Test-only export of module inventory rows for topology parity checks.

use super::plan::{
    AttentionSpec, CausalConvSpec, Conv2dSpec, DownLayer, ResampleSpec, ResidualSpec, UpLayer,
    VaePlan,
};

#[derive(Debug, Clone, serde::Serialize)]
pub(crate) struct ModuleRow {
    pub name: String,
    pub class: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub r#in: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub out: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kernel: Option<Vec<usize>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stride: Option<Vec<usize>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub padding: Option<Vec<usize>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mode: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub has_time_conv: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub has_conv1: Option<bool>,
}

fn base(name: &str, class: &str) -> ModuleRow {
    ModuleRow {
        name: name.to_string(),
        class: class.to_string(),
        r#in: None,
        out: None,
        kernel: None,
        stride: None,
        padding: None,
        mode: None,
        has_time_conv: None,
        has_conv1: None,
    }
}

fn row_c3(s: &CausalConvSpec) -> ModuleRow {
    let mut r = base(&s.prefix, "CausalConv3d");
    r.r#in = Some(s.in_c);
    r.out = Some(s.out_c);
    r.kernel = Some(vec![
        s.kernel_dims().0,
        s.kernel_dims().1,
        s.kernel_dims().2,
    ]);
    r.stride = Some(vec![s.stride_t, s.stride_hw, s.stride_hw]);
    r.padding = Some(vec![0, s.pad_hw, s.pad_hw]);
    r
}

fn row_c2(s: &Conv2dSpec) -> ModuleRow {
    let mut r = base(&s.prefix, "Conv2d");
    r.r#in = Some(s.in_c);
    r.out = Some(s.out_c);
    r.kernel = Some(vec![s.kernel, s.kernel]);
    r.stride = Some(vec![s.stride, s.stride]);
    r.padding = Some(vec![s.pad, s.pad]);
    r
}

fn row_norm(name: &str) -> ModuleRow {
    base(name, "RMS_norm")
}

fn push_res(out: &mut Vec<ModuleRow>, r: &ResidualSpec) {
    out.push(row_norm(&format!("{}.residual.0", r.prefix)));
    out.push(row_c3(&r.c1));
    out.push(row_norm(&format!("{}.residual.3", r.prefix)));
    out.push(row_c3(&r.c2));
    if let Some(sc) = &r.shortcut {
        out.push(row_c3(sc));
    }
}

fn push_att(out: &mut Vec<ModuleRow>, a: &AttentionSpec) {
    out.push(base(&a.prefix, "AttentionBlock"));
    out.push(row_norm(&format!("{}.norm", a.prefix)));
    out.push(row_c2(&a.qkv));
    out.push(row_c2(&a.proj));
}

fn push_rs(out: &mut Vec<ModuleRow>, r: &ResampleSpec) {
    let mut row = base(&r.prefix, "Resample");
    row.mode = Some(r.mode_str().to_string());
    row.has_time_conv = Some(r.time_conv.is_some());
    row.has_conv1 = Some(false);
    out.push(row);
    out.push(row_c2(&r.spatial));
    if let Some(tc) = &r.time_conv {
        out.push(row_c3(tc));
    }
}

pub(crate) fn module_rows(plan: &VaePlan) -> Vec<ModuleRow> {
    let mut out = Vec::with_capacity(131);
    out.push(row_c3(&plan.conv1));
    out.push(row_c3(&plan.conv2));

    out.push(row_c3(&plan.encoder.conv1));
    for d in &plan.encoder.downsamples {
        match d {
            DownLayer::Res(r) => push_res(&mut out, r),
            DownLayer::Resample(r) => push_rs(&mut out, r),
        }
    }
    push_res(&mut out, &plan.encoder.middle0);
    push_att(&mut out, &plan.encoder.middle1);
    push_res(&mut out, &plan.encoder.middle2);
    out.push(row_norm("encoder.head.0"));
    out.push(row_c3(&plan.encoder.head_conv));

    out.push(row_c3(&plan.decoder.conv1));
    push_res(&mut out, &plan.decoder.middle0);
    push_att(&mut out, &plan.decoder.middle1);
    push_res(&mut out, &plan.decoder.middle2);
    for u in &plan.decoder.upsamples {
        match u {
            UpLayer::Res(r) => push_res(&mut out, r),
            UpLayer::Resample(r) => push_rs(&mut out, r),
        }
    }
    out.push(row_norm("decoder.head.0"));
    out.push(row_c3(&plan.decoder.head_conv));
    out
}
