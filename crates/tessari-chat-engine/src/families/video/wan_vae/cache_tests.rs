//! Deterministic literal tests for resample cache state machines and pixel post-scale clamp.

use std::collections::HashMap;

use candle_core::{Device, Tensor};

use super::blocks::{conv3d_causal_raw, CacheEntry, StreamState, CACHE_T};
use super::plan::{CausalConvSpec, Conv2dSpec, ResampleMode, ResampleSpec};
use super::resample::{interleave_time_halves, resample_down, resample_spatial, resample_up};
use super::support::max_abs_diff;
use super::weights::WanVaeWeights;
use crate::error::{Error, Result};

#[test]
fn wan_vae_upsample3d_rep_and_cache_transition_literal() -> Result<()> {
    let dev = Device::Cpu;
    let prefix = "test_up";
    let spatial_prefix = format!("{prefix}.resample.1");
    let tc_prefix = format!("{prefix}.time_conv");

    let mut wsp = vec![0.0f32; 2 * 2 * 3 * 3];
    for c in 0..2 {
        let idx = ((c * 2 + c) * 3 + 1) * 3 + 1;
        wsp[idx] = 1.0;
    }
    let wsp_t = Tensor::from_vec(wsp, (2usize, 2usize, 3usize, 3usize), &dev)?;
    let bsp_t = Tensor::from_vec(vec![0.0f32; 2], 2usize, &dev)?;

    let wtc: Vec<f32> = (0..4 * 2 * 3)
        .map(|i| (i % 5) as f32 * 0.04 + 0.05)
        .collect();
    let wtc_t = Tensor::from_vec(wtc, (4usize, 2usize, 3usize, 1usize, 1usize), &dev)?;
    let btc_t = Tensor::from_vec(vec![0.01f32; 4], 4usize, &dev)?;

    let mut map = HashMap::new();
    map.insert(format!("{spatial_prefix}.weight"), wsp_t);
    map.insert(format!("{spatial_prefix}.bias"), bsp_t);
    map.insert(format!("{tc_prefix}.weight"), wtc_t);
    map.insert(format!("{tc_prefix}.bias"), btc_t);
    let wt = WanVaeWeights::new(map);

    let tc_spec = CausalConvSpec {
        prefix: tc_prefix.clone(),
        in_c: 2,
        out_c: 4,
        kt: 3,
        stride_t: 1,
        stride_hw: 1,
        pad_hw: 0,
        causal_left_pad: 2,
    };
    let spec = ResampleSpec {
        prefix: prefix.to_string(),
        mode: ResampleMode::Upsample3d,
        spatial: Conv2dSpec {
            prefix: spatial_prefix,
            in_c: 2,
            out_c: 2,
            kernel: 3,
            stride: 1,
            pad: 1,
            bottom_right_extra_pad: false,
        },
        time_conv: Some(tc_spec.clone()),
    };

    let x0 = Tensor::from_vec(
        (0..2 * 2 * 4 * 4)
            .map(|i| (i % 11) as f32 * 0.1)
            .collect::<Vec<f32>>(),
        (1usize, 2usize, 2usize, 4usize, 4usize),
        &dev,
    )?;
    let mut stream: Option<StreamState> = Some(StreamState::new(1));

    let y0 = resample_up(&wt, &spec, &x0, &mut stream)?;
    assert_eq!(
        y0.dims()[2],
        2,
        "Rep first chunk must skip time_conv and keep input time length"
    );
    let y0_want = resample_spatial(&wt, &spec, &x0)?;
    assert!(max_abs_diff(&y0, &y0_want)? < 1e-5);
    {
        let st = stream
            .as_ref()
            .ok_or_else(|| Error::validation("stream missing"))?;
        assert_eq!(st.feat_idx, 1);
        assert!(
            matches!(st.slots[0].as_ref(), Some(CacheEntry::Rep)),
            "slot must hold Rep marker after first touch"
        );
    }

    // Next outer latent chunk: decoder resets module slot cursor while keeping cache slots.
    if let Some(st) = stream.as_mut() {
        st.feat_idx = 0;
    }
    let x1 = Tensor::from_vec(
        (0..2 * 2 * 4 * 4)
            .map(|i| (i % 13) as f32 * 0.07 - 0.3)
            .collect::<Vec<f32>>(),
        (1usize, 2usize, 2usize, 4usize, 4usize),
        &dev,
    )?;
    let y1 = resample_up(&wt, &spec, &x1, &mut stream)?;
    assert_eq!(
        y1.dims()[2],
        4,
        "Rep follow-up runs time_conv and doubles time via interleave"
    );
    let tc1_want = conv3d_causal_raw(&x1, None, &wt, &tc_spec)?;
    let exp1 = resample_spatial(&wt, &spec, &interleave_time_halves(&tc1_want)?)?;
    assert!(max_abs_diff(&y1, &exp1)? < 1e-5);
    {
        let st = stream
            .as_ref()
            .ok_or_else(|| Error::validation("stream missing"))?;
        assert_eq!(st.feat_idx, 1);
        assert!(
            matches!(st.slots[0].as_ref(), Some(CacheEntry::Tensor(_))),
            "Rep must transition to Tensor cache"
        );
    }

    // Third chunk uses cached Tensor prev input frames as temporal context.
    if let Some(st) = stream.as_mut() {
        st.feat_idx = 0;
    }
    let x2 = Tensor::from_vec(
        (0..2 * 2 * 4 * 4)
            .map(|i| (i % 17) as f32 * 0.05 - 0.2)
            .collect::<Vec<f32>>(),
        (1usize, 2usize, 2usize, 4usize, 4usize),
        &dev,
    )?;
    let y2 = resample_up(&wt, &spec, &x2, &mut stream)?;
    let prev_want = x1.narrow(2, x1.dims()[2] - CACHE_T, CACHE_T)?;
    let tc2_want = conv3d_causal_raw(&x2, Some(&prev_want), &wt, &tc_spec)?;
    let exp2 = resample_spatial(&wt, &spec, &interleave_time_halves(&tc2_want)?)?;
    assert!(max_abs_diff(&y2, &exp2)? < 1e-5);

    // Control arm: zero-cache conv must differ, proving cache context really entered output.
    let tc2_nc = conv3d_causal_raw(&x2, None, &wt, &tc_spec)?;
    let exp2_nc = resample_spatial(&wt, &spec, &interleave_time_halves(&tc2_nc)?)?;
    assert!(
        max_abs_diff(&y2, &exp2_nc)? > 1e-4,
        "prev cache did not influence output"
    );
    Ok(())
}

#[test]
fn wan_vae_downsample3d_deferred_slot_state_machine_literal() -> Result<()> {
    let dev = Device::Cpu;
    let prefix = "test_dn";
    let spatial_prefix = format!("{prefix}.resample.1");
    let tc_prefix = format!("{prefix}.time_conv");

    let wsp: Vec<f32> = (0..2 * 2 * 3 * 3).map(|i| (i % 7) as f32 * 0.03).collect();
    let wtc: Vec<f32> = (0..2 * 2 * 3)
        .map(|i| (i % 5) as f32 * 0.03 + 0.02)
        .collect();
    let mut map = HashMap::new();
    map.insert(
        format!("{spatial_prefix}.weight"),
        Tensor::from_vec(wsp, (2usize, 2usize, 3usize, 3usize), &dev)?,
    );
    map.insert(
        format!("{spatial_prefix}.bias"),
        Tensor::from_vec(vec![0.01f32; 2], 2usize, &dev)?,
    );
    map.insert(
        format!("{tc_prefix}.weight"),
        Tensor::from_vec(wtc, (2usize, 2usize, 3usize, 1usize, 1usize), &dev)?,
    );
    map.insert(
        format!("{tc_prefix}.bias"),
        Tensor::from_vec(vec![0.01f32; 2], 2usize, &dev)?,
    );
    let wt = WanVaeWeights::new(map);

    let spec = ResampleSpec {
        prefix: prefix.to_string(),
        mode: ResampleMode::Downsample3d,
        spatial: Conv2dSpec {
            prefix: spatial_prefix,
            in_c: 2,
            out_c: 2,
            kernel: 3,
            stride: 2,
            pad: 0,
            bottom_right_extra_pad: true,
        },
        time_conv: Some(CausalConvSpec {
            prefix: tc_prefix,
            in_c: 2,
            out_c: 2,
            kt: 3,
            stride_t: 2,
            stride_hw: 1,
            pad_hw: 0,
            causal_left_pad: 0,
        }),
    };

    let x0 = Tensor::from_vec(
        vec![0.3f32; 2 * 4 * 4],
        (1usize, 2usize, 1usize, 4usize, 4usize),
        &dev,
    )?;
    let x1 = Tensor::from_vec(
        vec![0.5f32; 2 * 2 * 4 * 4],
        (1usize, 2usize, 2usize, 4usize, 4usize),
        &dev,
    )?;
    let x2 = Tensor::from_vec(
        vec![0.7f32; 2 * 2 * 4 * 4],
        (1usize, 2usize, 2usize, 4usize, 4usize),
        &dev,
    )?;

    let mut stream: Option<StreamState> = Some(StreamState::new(2));
    let r0 = resample_down(&wt, &spec, &x0, &mut stream, false)?;
    let y0 = r0.ok_or_else(|| Error::validation("first downsample3d touch must return frame"))?;
    assert_eq!(y0.dims()[2], 1);
    {
        let st = stream
            .as_ref()
            .ok_or_else(|| Error::validation("stream missing"))?;
        assert_eq!(st.feat_idx, 2, "downsample3d advances feat_idx by 2 slots");
        assert!(st.slots[0].is_some() && st.slots[1].is_none());
    }

    if let Some(st) = stream.as_mut() {
        st.feat_idx = 0;
    }
    let r1 = resample_down(&wt, &spec, &x1, &mut stream, false)?;
    assert!(
        r1.is_none(),
        "non-final 1-frame time_conv output must defer into idx+1 slot"
    );
    {
        let st = stream
            .as_ref()
            .ok_or_else(|| Error::validation("stream missing"))?;
        assert!(st.slots[1].is_some(), "deferred frame stored in slot idx+1");
        assert_eq!(st.feat_idx, 2);
    }

    if let Some(st) = stream.as_mut() {
        st.feat_idx = 0;
    }
    let r2 = resample_down(&wt, &spec, &x2, &mut stream, true)?;
    let y2 =
        r2.ok_or_else(|| Error::validation("deferred frame must be emitted on following chunk"))?;
    assert_eq!(
        y2.dims()[2],
        2,
        "deferred 1 frame plus new 1 frame concatenated"
    );
    {
        let st = stream
            .as_ref()
            .ok_or_else(|| Error::validation("stream missing"))?;
        assert!(
            st.slots[1].is_none(),
            "deferred slot cleared after consumption"
        );
    }

    // Final-flag branch: 1-frame output on final chunk is NOT deferred.
    let mut stream_f: Option<StreamState> = Some(StreamState::new(2));
    let _ = resample_down(&wt, &spec, &x0, &mut stream_f, false)?;
    if let Some(st) = stream_f.as_mut() {
        st.feat_idx = 0;
    }
    let rf = resample_down(&wt, &spec, &x1, &mut stream_f, true)?;
    let yf = rf.ok_or_else(|| Error::validation("final chunk must emit directly"))?;
    assert_eq!(yf.dims()[2], 1);
    let stf = stream_f
        .as_ref()
        .ok_or_else(|| Error::validation("stream missing"))?;
    assert!(
        stf.slots[1].is_none(),
        "final chunk leaves deferred slot empty"
    );
    Ok(())
}
