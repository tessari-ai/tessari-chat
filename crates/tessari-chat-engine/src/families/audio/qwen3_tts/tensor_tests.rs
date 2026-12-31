//! Unit tests for talker KV parity, text/frame embeddings and first-code loop.

use std::cell::Cell;

use candle_core::{Device, Tensor};

use crate::error::{Error, Result};
use crate::nn::Qwen3LayerWeights;

use super::talker::{frame_embedding, run_talker_first_code_loop};
use super::{Qwen3TtsConfig, SamplingParams, SpeechTokenizerConfig};

pub(super) type Res<T> = std::result::Result<T, Box<dyn std::error::Error>>;

pub(super) fn is_val<T: std::fmt::Debug>(r: Result<T>) -> bool {
    matches!(r, Err(Error::Validation { .. }))
}

pub(super) fn tm(out_c: usize, in_c: usize, seed: usize, dev: &Device) -> Result<Tensor> {
    let mut v = Vec::with_capacity(out_c * in_c);
    for i in 0..out_c * in_c {
        v.push(((i + seed * 13) as f32 * 0.17).sin() * 0.3);
    }
    Ok(Tensor::from_vec(v, (out_c, in_c), dev)?)
}

pub(super) fn vec1(n: usize, val: f32, dev: &Device) -> Result<Tensor> {
    Ok(Tensor::from_vec(vec![val; n], (n,), dev)?)
}

pub(super) fn lweights(
    h: usize,
    q_w: usize,
    kv_w: usize,
    inter: usize,
    seed: usize,
    dev: &Device,
) -> Res<Qwen3LayerWeights> {
    Ok(Qwen3LayerWeights {
        input_ln: vec1(h, 1.0, dev)?,
        post_ln: vec1(h, 1.0, dev)?,
        q_proj: tm(q_w, h, seed + 1, dev)?,
        k_proj: tm(kv_w, h, seed + 2, dev)?,
        v_proj: tm(kv_w, h, seed + 3, dev)?,
        o_proj: tm(h, q_w, seed + 4, dev)?,
        q_norm: vec1(8, 1.0, dev)?,
        k_norm: vec1(8, 1.0, dev)?,
        gate_proj: tm(inter, h, seed + 5, dev)?,
        up_proj: tm(inter, h, seed + 6, dev)?,
        down_proj: tm(h, inter, seed + 7, dev)?,
    })
}

fn toy_tables(dev: &Device) -> Res<(Tensor, Vec<Tensor>)> {
    let mut c = Vec::new();
    for i in 0..32usize {
        c.extend([10.0 * i as f32, 10.0 * i as f32 + 1.0]);
    }
    let ce = Tensor::from_vec(c, (32, 2), dev)?;
    let mut tables = Vec::new();
    for g in 0..3usize {
        let mut tv = Vec::new();
        let base = ((g + 1) * 1000) as f32;
        for i in 0..32usize {
            let x = i as f32;
            tv.extend([base + 100.0 * x, base + 100.0 * x + 2.0]);
        }
        tables.push(Tensor::from_vec(tv, (32, 2), dev)?);
    }
    Ok((ce, tables))
}

#[test]
fn tensor_frame_embedding_exact_group_sum_and_literals() -> Res<()> {
    let dev = Device::Cpu;
    let (ce, tabs) = toy_tables(&dev)?;
    let th = Tensor::from_vec(vec![1.0f32, 2.0], (2,), &dev)?;
    let out = frame_embedding(&th, &[2, 5, 7, 3], &ce, &tabs)?;
    let v = out.to_vec1::<f32>()?;
    assert_eq!(v.len(), 2);
    assert_eq!(v[0], 7521.0, "1 + 20 + 1500 + 2700 + 3300 = 7521");
    assert_eq!(
        v[1],
        2.0 + 21.0 + 1502.0 + 2702.0 + 3302.0,
        "second coordinate exact sum"
    );
    Ok(())
}

#[test]
fn tensor_refuses_bad_frame_codes_and_zero_loop_budget() -> Res<()> {
    let dev = Device::Cpu;
    let (ce, tabs) = toy_tables(&dev)?;
    let t = vec1(2, 1.0, &dev)?;
    assert!(is_val(frame_embedding(&t, &[1, 2], &ce, &tabs)));
    assert!(is_val(frame_embedding(&t, &[40, 1, 2, 3], &ce, &tabs)));
    assert!(is_val(run_talker_first_code_loop(
        0,
        1040,
        20,
        &SamplingParams::default(),
        1,
        &|| Ok(()),
        &|_, _| Ok(vec![]),
        &|_, _| Ok(())
    )));
    Ok(())
}

#[test]
fn tensor_first_code_loop_eos_suppression_cap_and_codebook_bound() -> Res<()> {
    let vocab = 1040usize;
    let sp = SamplingParams {
        do_sample: false,
        ..SamplingParams::default()
    };
    let mk_logits = || -> Vec<f32> {
        let mut l = vec![-50.0f32; vocab];
        l[3] = 30.0;
        l[500] = 100.0;
        l[20] = 999.0;
        l
    };
    let calls = Cell::new(0usize);
    let codes = run_talker_first_code_loop(
        20,
        vocab,
        20,
        &sp,
        7,
        &|| Ok(()),
        &|_, _| Ok(mk_logits()),
        &|_, _| {
            calls.set(calls.get() + 1);
            Ok(())
        },
    )?;
    assert_eq!(codes, vec![3, 3]);
    assert_eq!(calls.get(), 2);
    assert!(codes.iter().all(|&c| c < 16));

    let cap_calls = Cell::new(0usize);
    let capped = run_talker_first_code_loop(
        3,
        vocab,
        20,
        &sp,
        7,
        &|| Ok(()),
        &|_, _| {
            let mut l = vec![-50.0f32; vocab];
            l[4] = 50.0;
            Ok(l)
        },
        &|_, _| {
            cap_calls.set(cap_calls.get() + 1);
            Ok(())
        },
    )?;
    assert_eq!(capped, vec![4, 4]);
    assert_eq!(cap_calls.get(), 2);

    let cfg = Qwen3TtsConfig::from_json_bytes(include_bytes!("fixtures/customvoice_config.json"))?;
    let st = SpeechTokenizerConfig::from_json_bytes(include_bytes!(
        "fixtures/speech_tokenizer_config.json"
    ))?;
    assert_eq!(
        cfg.talker_config.vocab_size - 1024,
        st.decoder_config.codebook_size
    );
    Ok(())
}

#[test]
fn tensor_first_code_loop_cancel_before_extra_steps() {
    let checks = Cell::new(0usize);
    let logit_calls = Cell::new(0usize);
    let code_calls = Cell::new(0usize);
    let r = run_talker_first_code_loop(
        10,
        1040,
        20,
        &SamplingParams::default(),
        1,
        &|| {
            let stop = checks.get() >= 2;
            checks.set(checks.get() + 1);
            if stop {
                Err(Error::Cancelled)
            } else {
                Ok(())
            }
        },
        &|_, _| {
            logit_calls.set(logit_calls.get() + 1);
            let mut l = vec![-10.0f32; 1040];
            l[5] = 5.0;
            Ok(l)
        },
        &|_, _| {
            code_calls.set(code_calls.get() + 1);
            Ok(())
        },
    );
    assert!(
        matches!(r, Err(Error::Cancelled)),
        "expected Cancelled, got {r:?}"
    );
    assert_eq!(logit_calls.get(), 2);
    assert_eq!(code_calls.get(), 2);
}
