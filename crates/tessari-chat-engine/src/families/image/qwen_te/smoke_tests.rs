//! Real-weight Qwen3-VL streaming TE smoke on Metal (`smoke_` prefix, `#[ignore]` by default).

use std::path::PathBuf;
use std::time::Instant;

use candle_core::Device;
use image::{ImageBuffer, Rgb, RgbImage};
use num_traits::ToPrimitive;

use super::config::{TeLoadEvent, TeTextConfig};
use super::preprocess::{
    smart_resize, TE_IMAGE_FACTOR, TE_MAX_PIXELS, TE_MERGE_SIZE, TE_MIN_PIXELS, TE_PATCH_SIZE,
};
use super::Qwen3VlEncoder;
use crate::error::{Error, Result};
use crate::metal_device;
use crate::CancelToken;

const TE_WEIGHTS: &str =
    "/Users/boogvar/.tessari.ai/tessari-chat/models/media/photo/text_encoders/qwen3vl_8b_int8_convrot.safetensors";
const HF_TOKENIZER_JSON: &str = "/Users/boogvar/.cache/huggingface/hub/models--Qwen--Qwen-Image-2.1/snapshots/d26bb61231c349cf6b7896fa83353113880e1ba3/processor/tokenizer.json";

fn f64_of(n: usize) -> Result<f64> {
    n.to_f64()
        .ok_or_else(|| Error::validation("usize to f64 conversion overflow"))
}

fn stddev_of(vals: &[f32]) -> Result<f64> {
    if vals.is_empty() || !vals.iter().all(|v| v.is_finite()) {
        return Err(Error::validation("embeds empty or non-finite"));
    }
    let n = f64_of(vals.len())?;
    let sum: f64 = vals.iter().map(|&v| f64::from(v)).sum();
    let mean = sum / n;
    let var: f64 = vals
        .iter()
        .map(|&v| (f64::from(v) - mean).powi(2))
        .sum::<f64>()
        / n;
    Ok(var.sqrt())
}

fn layer_events(num_layers: usize) -> Vec<TeLoadEvent> {
    let mut out = Vec::with_capacity(num_layers.saturating_mul(2));
    for i in 0..num_layers {
        out.push(TeLoadEvent::LayerLoad(i));
        out.push(TeLoadEvent::LayerDrop(i));
    }
    out
}

#[test]
#[ignore = "live real-weight Qwen3-VL TE on Metal; run in isolated RSS-monitored process"]
fn smoke_qwen_te_forward_live() -> Result<()> {
    let te_path = PathBuf::from(TE_WEIGHTS);
    let tok_path = PathBuf::from(HF_TOKENIZER_JSON);
    assert!(
        te_path.is_file(),
        "missing TE weights {}",
        te_path.display()
    );
    assert!(
        tok_path.is_file(),
        "missing tokenizer {}",
        tok_path.display()
    );

    let cfg = TeTextConfig::qwen21_default();
    let device: Device = metal_device(0)?;
    let mut enc = Qwen3VlEncoder::load(&te_path, &tok_path, &device)?;
    let cancel = CancelToken::new();
    let drop_idx_expected = enc.drop_idx();
    assert_eq!(drop_idx_expected, 14, "_drop_idx must be 14");

    // T2I: 0 images -> no Vision events, exactly 2*num_layers layer load/drop events.
    let mut ev_t2i = Vec::new();
    let t0 = Instant::now();
    let cond_t2i = enc.encode_with_hook(
        "A cozy cabin in snowy mountains at dawn, photorealistic",
        &[],
        &cancel,
        &mut |e| ev_t2i.push(e),
    )?;
    let t2i_wall = t0.elapsed().as_secs_f64();

    let expected_t2i = layer_events(cfg.num_hidden_layers);
    assert_eq!(
        ev_t2i, expected_t2i,
        "T2I streaming event sequence mismatch"
    );
    assert!(!ev_t2i
        .iter()
        .any(|e| matches!(e, TeLoadEvent::VisionLoad | TeLoadEvent::VisionDrop)));
    assert_eq!(cond_t2i.drop_idx, drop_idx_expected);
    let dims_t2i = cond_t2i.embeds.dims().to_vec();
    assert_eq!(dims_t2i.len(), 2, "T2I embeds must be 2D [seq_out, hidden]");
    assert_eq!(dims_t2i[1], cfg.hidden_size);
    assert!(dims_t2i[0] > 10, "T2I seq_out {} too small", dims_t2i[0]);
    assert_eq!(cond_t2i.image_pad_mask.len(), dims_t2i[0]);
    assert!(cond_t2i.image_pad_mask.iter().all(|m| !*m));
    let t2i_vec: Vec<f32> = cond_t2i
        .embeds
        .to_device(&Device::Cpu)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let t2i_sd = stddev_of(&t2i_vec)?;
    assert!(t2i_sd > 0.05, "T2I embeds stddev {t2i_sd} <= 0.05");
    drop(cond_t2i);

    // TI2I: 1 synthetic RGB 128x96 -> VisionLoad, VisionDrop before LayerLoad(0); exact VL pad count.
    let img: RgbImage = ImageBuffer::from_fn(128, 96, |x, y| {
        let r = u8::try_from((x.wrapping_mul(3) + y) % 250).unwrap_or(0);
        let g = u8::try_from((y.wrapping_mul(5) + 17) % 250).unwrap_or(0);
        let b = u8::try_from((x.wrapping_add(y.wrapping_mul(2))) % 240).unwrap_or(0);
        Rgb([r, g, b])
    });
    let (w_bar, h_bar) = smart_resize(96, 128, TE_IMAGE_FACTOR, TE_MIN_PIXELS, TE_MAX_PIXELS)?;
    let grid_h = h_bar / TE_PATCH_SIZE;
    let grid_w = w_bar / TE_PATCH_SIZE;
    let expected_slots_u64 = u64::from(grid_h / TE_MERGE_SIZE)
        .checked_mul(u64::from(grid_w / TE_MERGE_SIZE))
        .ok_or_else(|| Error::validation("expected VL slots overflow"))?;
    let expected_slots = usize::try_from(expected_slots_u64)
        .map_err(|_| Error::validation("expected slots usize overflow"))?;
    assert_eq!(
        expected_slots, 70,
        "smart_resize of 128x96 must produce 224x320 -> 70 merged VL slots"
    );

    let mut ev_ti2i = Vec::new();
    let t1 = Instant::now();
    let cond_ti2i = enc.encode_rgb_images(
        "Describe the main object and colors in this image.",
        std::slice::from_ref(&img),
        &cancel,
        &mut |e| ev_ti2i.push(e),
    )?;
    let ti2i_wall = t1.elapsed().as_secs_f64();

    let mut expected_ti2i = vec![TeLoadEvent::VisionLoad, TeLoadEvent::VisionDrop];
    expected_ti2i.extend(layer_events(cfg.num_hidden_layers));
    assert_eq!(ev_ti2i.len(), 74, "TI2I must emit 74 events");
    assert_eq!(
        ev_ti2i, expected_ti2i,
        "TI2I streaming event sequence mismatch"
    );

    assert_eq!(cond_ti2i.drop_idx, drop_idx_expected);
    let dims_ti2i = cond_ti2i.embeds.dims().to_vec();
    assert_eq!(dims_ti2i.len(), 2);
    assert_eq!(dims_ti2i[1], cfg.hidden_size);
    assert!(
        dims_ti2i[0] > dims_t2i[0],
        "TI2I seq_out must exceed T2I seq_out"
    );
    assert_eq!(cond_ti2i.image_pad_mask.len(), dims_ti2i[0]);
    let ti2i_pad = cond_ti2i.image_pad_mask.iter().filter(|&&m| m).count();
    assert_eq!(
        ti2i_pad, expected_slots,
        "TI2I image_pad_mask count after drop_idx mismatch"
    );
    let ti2i_vec: Vec<f32> = cond_ti2i
        .embeds
        .to_device(&Device::Cpu)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let ti2i_sd = stddev_of(&ti2i_vec)?;
    assert!(ti2i_sd > 0.05, "TI2I embeds stddev {ti2i_sd} <= 0.05");

    println!(
        "TE_SMOKE_METRICS t2i_seq_out={} t2i_stddev={t2i_sd:.6} ti2i_seq_out={} ti2i_stddev={ti2i_sd:.6} ti2i_pad_count={ti2i_pad} expected_pad_count={expected_slots} drop_idx={drop_idx_expected} t2i_wall_s={t2i_wall:.3} ti2i_wall_s={ti2i_wall:.3} total_wall_s={:.3}",
        dims_t2i[0],
        dims_ti2i[0],
        t2i_wall + ti2i_wall
    );
    Ok(())
}
