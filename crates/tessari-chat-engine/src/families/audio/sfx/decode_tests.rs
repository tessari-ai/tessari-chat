//! Cluster SFX-F stitch packing, midpoint shape flow and full tiny SAME decode tests.

use candle_core::Device;

use crate::error::Error;

use super::autoencoder::{decode_sfx_latents, same_decode_chunk, same_transformer_stack};
use super::geometry::{decode_starts, same_block_tokens, stitch_chunks, SfxSameConfig};
use super::sameweights::SfxSameDecoderWeights;
use super::testkit::{make_same_layer_w, same_cfg_tiny, tconst};

type Res<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn tiny_stitch_cfg() -> SfxSameConfig {
    let mut cfg = same_cfg_tiny();
    cfg.stride = 2;
    cfg.patch_size = 2;
    cfg.downsampling_ratio = 4;
    cfg.mapping_out_channels = cfg.audio_channels * cfg.patch_size;
    cfg
}

#[test]
fn stitch_300_unique_chunks_exact_assignment_and_coverage() -> Res<()> {
    let cfg = tiny_stitch_cfg();
    let lt = 300;
    let starts = decode_starts(lt, true)?;
    assert_eq!(starts, vec![0, 96, 172]);

    let fpc = 128 * cfg.downsampling_ratio; // 512
    let chunks = vec![
        vec![1.0f32; fpc * 2],
        vec![2.0f32; fpc * 2],
        vec![3.0f32; fpc * 2],
    ];
    let out = stitch_chunks(&chunks, &cfg, 1, &starts, lt, true)?;
    let total_frames = lt * cfg.downsampling_ratio; // 1200
    assert_eq!(out.len(), total_frames * cfg.audio_channels);

    // Expected derived independently from boundary ranges (ratio=4 -> overlap half = 64 frames):
    // ch0 writes dst [0, 448), ch1 dst [448, 832), ch2 dst [752, 1200) (last chunk assigns over overlap).
    // Full coverage: [0,448)->1, [448,752)->2, [752,1200)->3.
    let mut expected = vec![0.0f32; total_frames * cfg.audio_channels];
    for (i, v) in expected.iter_mut().enumerate() {
        let frame = i / cfg.audio_channels;
        *v = if frame < 448 {
            1.0
        } else if frame < 752 {
            2.0
        } else {
            3.0
        };
    }
    assert_eq!(
        out, expected,
        "stitched assignment must match exact left/right/out_start ranges"
    );
    assert!(
        out.iter().all(|&v| v == 1.0 || v == 2.0 || v == 3.0),
        "no unfilled zeros and no blending"
    );
    Ok(())
}

#[test]
fn stitch_sweep_zero_gaps_and_channel_interleave() -> Res<()> {
    let cfg = tiny_stitch_cfg();
    for lt in [128usize, 129, 200, 256, 300, 301, 500] {
        let starts = decode_starts(lt, true)?;
        let fpc = 128 * cfg.downsampling_ratio;
        let chunks: Vec<Vec<f32>> = (0..starts.len())
            .map(|i| {
                let tag = num_traits::ToPrimitive::to_f32(&(i + 1)).unwrap_or(1.0);
                vec![tag; fpc * cfg.audio_channels]
            })
            .collect();
        let out = stitch_chunks(&chunks, &cfg, 1, &starts, lt, true)?;
        assert_eq!(
            out.len(),
            lt * cfg.downsampling_ratio * cfg.audio_channels,
            "lt={lt}"
        );
        assert!(
            out.iter()
                .all(|&v| v >= 1.0 && v.fract() == 0.0 && v <= 10.0),
            "all frames covered with integer chunk tags (no gaps/blends) for lt={lt}"
        );
    }

    let single = vec![vec![
        1.0f32;
        120 * cfg.downsampling_ratio * cfg.audio_channels
    ]];
    let st_one = vec![0usize];
    let o1 = stitch_chunks(&single, &cfg, 1, &st_one, 120, true)?;
    assert_eq!(o1.len(), 120 * cfg.downsampling_ratio * cfg.audio_channels);
    assert!(o1.iter().all(|&v| v == 1.0));

    let fpc4 = 4 * cfg.downsampling_ratio;
    let ch0 = vec![11.0f32; fpc4];
    let ch1 = vec![22.0f32; fpc4];
    let mut planar = ch0;
    planar.extend(ch1);
    let oi = stitch_chunks(&[planar], &cfg, 1, &st_one, 4, false)?;
    assert_eq!(oi.len(), 4 * cfg.downsampling_ratio * cfg.audio_channels);
    for k in 0..4 {
        assert_eq!(oi[2 * k], 11.0, "interleaved channel 0 at frame {k}");
        assert_eq!(oi[2 * k + 1], 22.0, "interleaved channel 1 at frame {k}");
    }
    Ok(())
}

#[test]
fn stitch_last_chunk_out_start_and_trim_exact() -> Res<()> {
    let cfg = tiny_stitch_cfg();
    let lt = 201;
    let starts = decode_starts(lt, true)?;
    assert_eq!(starts, vec![0, 73]);
    let fpc = 128 * cfg.downsampling_ratio;
    let chunks = vec![
        vec![1.0f32; fpc * cfg.audio_channels],
        vec![2.0f32; fpc * cfg.audio_channels],
    ];
    let out = stitch_chunks(&chunks, &cfg, 1, &starts, lt, true)?;
    let total_frames = lt * cfg.downsampling_ratio; // 804
    assert_eq!(out.len(), total_frames * cfg.audio_channels);
    // last out_start = total_frames - fpc = 292, left = 64 -> dst start = 356; right = fpc -> dst end = 804.
    // ch0 dst [0,448)->1, ch1 dst [356,804)->2 -> merged: [0,356)->1, [356,804)->2.
    let mut expected = vec![0.0f32; out.len()];
    for (i, v) in expected.iter_mut().enumerate() {
        let frame = i / cfg.audio_channels;
        *v = if frame < 356 { 1.0 } else { 2.0 };
    }
    assert_eq!(out, expected);
    Ok(())
}

#[test]
fn midpoint_and_nonmidpoint_and_medium_stack_restore_shape() -> Res<()> {
    let dev = Device::Cpu;
    let mut cfg = same_cfg_tiny();
    cfg.dim = 16;
    cfg.num_heads = 2;
    cfg.head_dim = 8;
    cfg.rope_dims = 4;
    cfg.inner_dim = 48;
    cfg.depth = 4;
    cfg.stride = 2;
    cfg.chunk_size = 4;

    let gl = 6;
    let l_total = gl * (cfg.stride + 1);
    assert_eq!(l_total, 18);
    assert_eq!(same_block_tokens(&cfg, gl)?, 6);
    assert_eq!(same_block_tokens(&cfg, gl)? / 2, 3);

    let layers = vec![
        make_same_layer_w(&cfg, 1, &dev)?,
        make_same_layer_w(&cfg, 2, &dev)?,
        make_same_layer_w(&cfg, 3, &dev)?,
        make_same_layer_w(&cfg, 4, &dev)?,
    ];
    let hidden = tconst(0.25, &[1, l_total, cfg.dim], &dev)?;

    let out_mid = same_transformer_stack(&hidden, &layers, &cfg)?;
    assert_eq!(
        out_mid.dims(),
        &[1, 18, 16],
        "midpoint stack must restore [B, graph_latents*(stride+1), dim]"
    );
    let v = out_mid.flatten_all()?.to_vec1::<f32>()?;
    assert_eq!(v.len(), 18 * 16);
    assert!(v.iter().all(|x| x.is_finite()));

    let mut plain = cfg.clone();
    plain.midpoint_shift = false;
    let out_plain = same_transformer_stack(&hidden, &layers, &plain)?;
    assert_eq!(out_plain.dims(), &[1, 18, 16]);

    let mut med = cfg.clone();
    med.medium_architecture = true;
    med.sin_blocks_last = 1;
    let out_med = same_transformer_stack(&hidden, &layers, &med)?;
    assert_eq!(out_med.dims(), &[1, 18, 16]);
    let mv = out_med.flatten_all()?.to_vec1::<f32>()?;
    assert!(mv.iter().all(|x| x.is_finite()));

    let bad_h = tconst(0.2, &[1, 17, cfg.dim], &dev)?;
    assert!(same_transformer_stack(&bad_h, &layers, &cfg).is_err());
    Ok(())
}

fn build_tiny_same_w(cfg: &SfxSameConfig, dev: &Device) -> Res<SfxSameDecoderWeights> {
    let d = cfg.dim;
    let l = cfg.latent_dim;
    let kernel = if cfg.conv_mapping { 3 } else { 1 };
    let mut layers = Vec::new();
    for i in 0..cfg.depth {
        layers.push(make_same_layer_w(cfg, 20 + i, dev)?);
    }
    Ok(SfxSameDecoderWeights {
        running_std: tconst(1.25, &[1], dev)?,
        decoder_in_w: tconst(0.08, &[d, l], dev)?,
        decoder_in_b: tconst(0.02, &[d], dev)?,
        new_tokens: tconst(0.1, &[d], dev)?,
        layers,
        mapping_w: tconst(0.05, &[cfg.mapping_out_channels, d, kernel], dev)?,
        mapping_b: tconst(0.01, &[cfg.mapping_out_channels], dev)?,
    })
}

#[test]
fn same_decode_chunk_shape_finite_and_cancel() -> Res<()> {
    let dev = Device::Cpu;
    let cfg = same_cfg_tiny();
    let w = build_tiny_same_w(&cfg, &dev)?;
    let gl = 6;
    let lat = tconst(0.2, &[1, cfg.latent_dim, gl], &dev)?;

    let out = same_decode_chunk(&lat, (gl, 5), &cfg, &w, Some(42), &|| false)?;
    let expected_frames = gl * cfg.downsampling_ratio;
    assert_eq!(out.dims(), &[1, cfg.audio_channels, expected_frames]);
    let v1 = out.flatten_all()?.to_vec1::<f32>()?;
    assert_eq!(v1.len(), cfg.audio_channels * expected_frames);
    assert!(v1.iter().all(|x| x.is_finite()));
    assert!(v1.iter().any(|&x| x != 0.0));

    let out2 = same_decode_chunk(&lat, (gl, 5), &cfg, &w, Some(42), &|| false)?;
    let v2 = out2.flatten_all()?.to_vec1::<f32>()?;
    assert_eq!(
        v1, v2,
        "same noise seed must give bit-identical decode chunk"
    );

    let out_none = same_decode_chunk(&lat, (gl, 5), &cfg, &w, None, &|| false)?;
    assert_eq!(out_none.dims(), out.dims());
    assert!(out_none
        .flatten_all()?
        .to_vec1::<f32>()?
        .iter()
        .all(|x| x.is_finite()));

    let cancelled = same_decode_chunk(&lat, (gl, 5), &cfg, &w, Some(42), &|| true);
    assert!(matches!(cancelled, Err(Error::Cancelled)));
    Ok(())
}

#[test]
fn decode_sfx_latents_full_length_and_pre_cancel() -> Res<()> {
    let dev = Device::Cpu;
    let cfg = same_cfg_tiny();
    let w = build_tiny_same_w(&cfg, &dev)?;

    let lat_small = tconst(0.15, &[1, cfg.latent_dim, 6], &dev)?;
    let o_small = decode_sfx_latents(&lat_small, 6, true, &cfg, &w, 7, &|| false)?;
    assert_eq!(o_small.len(), 1);
    assert_eq!(
        o_small[0].len(),
        6 * cfg.downsampling_ratio * cfg.audio_channels
    );
    assert!(o_small[0].iter().all(|x| x.is_finite()));

    let lt = 130;
    let lat_long = tconst(0.12, &[1, cfg.latent_dim, lt], &dev)?;
    let o_long = decode_sfx_latents(&lat_long, lt, true, &cfg, &w, 7, &|| false)?;
    assert_eq!(o_long.len(), 1);
    let total_frames = lt * cfg.downsampling_ratio;
    assert_eq!(o_long[0].len(), cfg.audio_channels * total_frames);
    assert!(o_long[0].iter().all(|x| x.is_finite()));

    let cancel = decode_sfx_latents(&lat_small, 6, true, &cfg, &w, 7, &|| true);
    assert!(
        matches!(cancel, Err(Error::Cancelled)),
        "pre-cancelled decode must return Error::Cancelled before compute"
    );
    Ok(())
}
