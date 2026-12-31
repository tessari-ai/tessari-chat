//! Parameter shape inventory and temporal feature cache slot budgeting from topology specs.

use std::collections::BTreeMap;

use super::assembly::build_plan;
use super::config::WanVaeConfig;
use super::plan::{
    AttentionSpec, CausalConvSpec, Conv2dSpec, DecoderPlan, DownLayer, EncoderPlan, ResampleMode,
    ResampleSpec, ResidualSpec, UpLayer,
};

fn put_conv3(map: &mut BTreeMap<String, Vec<usize>>, s: &CausalConvSpec) {
    map.insert(
        format!("{}.weight", s.prefix),
        s.spatial_only_weight_shape(),
    );
    map.insert(format!("{}.bias", s.prefix), vec![s.out_c]);
}

fn put_conv2(map: &mut BTreeMap<String, Vec<usize>>, s: &Conv2dSpec) {
    map.insert(format!("{}.weight", s.prefix), s.weight_shape());
    map.insert(format!("{}.bias", s.prefix), vec![s.out_c]);
}

fn put_res(map: &mut BTreeMap<String, Vec<usize>>, r: &ResidualSpec) {
    map.insert(r.norm0_gamma.clone(), vec![r.in_c, 1, 1, 1]);
    put_conv3(map, &r.c1);
    map.insert(r.norm1_gamma.clone(), vec![r.out_c, 1, 1, 1]);
    put_conv3(map, &r.c2);
    if let Some(sc) = &r.shortcut {
        put_conv3(map, sc);
    }
}

fn put_att(map: &mut BTreeMap<String, Vec<usize>>, a: &AttentionSpec) {
    map.insert(a.norm_gamma.clone(), vec![a.dim, 1, 1]);
    put_conv2(map, &a.qkv);
    put_conv2(map, &a.proj);
}

fn put_rs(map: &mut BTreeMap<String, Vec<usize>>, r: &ResampleSpec) {
    put_conv2(map, &r.spatial);
    if let Some(tc) = &r.time_conv {
        put_conv3(map, tc);
    }
}

/// Expected parameter key -> shape inventory derived from the topology specs.
pub(crate) fn expected_param_shapes(cfg: &WanVaeConfig) -> BTreeMap<String, Vec<usize>> {
    let plan = build_plan(cfg);
    let mut map = BTreeMap::new();
    put_conv3(&mut map, &plan.conv1);
    put_conv3(&mut map, &plan.conv2);
    put_conv3(&mut map, &plan.encoder.conv1);
    for d in &plan.encoder.downsamples {
        match d {
            DownLayer::Res(r) => put_res(&mut map, r),
            DownLayer::Resample(r) => put_rs(&mut map, r),
        }
    }
    put_res(&mut map, &plan.encoder.middle0);
    put_att(&mut map, &plan.encoder.middle1);
    put_res(&mut map, &plan.encoder.middle2);
    map.insert(
        plan.encoder.head_gamma_key.clone(),
        vec![plan.encoder.head_conv.in_c, 1, 1, 1],
    );
    put_conv3(&mut map, &plan.encoder.head_conv);

    put_conv3(&mut map, &plan.decoder.conv1);
    put_res(&mut map, &plan.decoder.middle0);
    put_att(&mut map, &plan.decoder.middle1);
    put_res(&mut map, &plan.decoder.middle2);
    for u in &plan.decoder.upsamples {
        match u {
            UpLayer::Res(r) => put_res(&mut map, r),
            UpLayer::Resample(r) => put_rs(&mut map, r),
        }
    }
    map.insert(
        plan.decoder.head_gamma_key.clone(),
        vec![plan.decoder.head_conv.in_c, 1, 1, 1],
    );
    put_conv3(&mut map, &plan.decoder.head_conv);
    map
}

fn res_slots(r: &ResidualSpec) -> usize {
    2 + usize::from(r.shortcut.is_some())
}

pub(crate) fn encoder_cache_slots(plan: &EncoderPlan) -> usize {
    let mut n = 2 + res_slots(&plan.middle0) + res_slots(&plan.middle2);
    for d in &plan.downsamples {
        n += match d {
            DownLayer::Res(r) => res_slots(r),
            DownLayer::Resample(r) => {
                if matches!(r.mode, ResampleMode::Downsample3d) {
                    2
                } else {
                    0
                }
            }
        };
    }
    n
}

pub(crate) fn decoder_cache_slots(plan: &DecoderPlan) -> usize {
    let mut n = 2 + res_slots(&plan.middle0) + res_slots(&plan.middle2);
    for u in &plan.upsamples {
        n += match u {
            UpLayer::Res(r) => res_slots(r),
            UpLayer::Resample(r) => {
                if matches!(r.mode, ResampleMode::Upsample3d) {
                    1
                } else {
                    0
                }
            }
        };
    }
    n
}
