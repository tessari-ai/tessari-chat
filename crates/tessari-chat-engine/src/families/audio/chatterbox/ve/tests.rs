//! Unit tests for LSTM recurrence, partial window layout and speaker encoder key accounting.

use candle_core::{Device, Tensor};
use serde::Deserialize;

use super::lstm::{lstm_cell_step, lstm_sequence_forward, LstmLayerWeights};
use super::{expected_ve_tensor_keys, partial_window_layout, validate_ve_key_set};
use crate::error::ErrorCategory;
use crate::weights::StrictLoadTracker;

#[derive(Deserialize)]
struct LstmFixture {
    multi_layer: MultiLayerSpec,
    single_step_cell: CellSpec,
}

#[derive(Deserialize)]
struct MultiLayerSpec {
    x_seq: Vec<Vec<Vec<f32>>>,
    expected_out_seq: Vec<Vec<Vec<f32>>>,
    expected_hn: Vec<Vec<Vec<f32>>>,
    expected_cn: Vec<Vec<Vec<f32>>>,
    params: std::collections::BTreeMap<String, serde_json::Value>,
}

#[derive(Deserialize)]
struct CellSpec {
    weight_ih: Vec<Vec<f32>>,
    weight_hh: Vec<Vec<f32>>,
    bias_ih: Vec<f32>,
    bias_hh: Vec<f32>,
    x: Vec<Vec<f32>>,
    h_prev: Vec<Vec<f32>>,
    c_prev: Vec<Vec<f32>>,
    expected_h_new: Vec<Vec<f32>>,
    expected_c_new: Vec<Vec<f32>>,
}

fn lstm_fixture() -> LstmFixture {
    serde_json::from_str(include_str!("../fixtures/ve_lstm_unit_fixture.json"))
        .expect("ve lstm fixture parses")
}

fn max_abs_diff_2d(a: &[Vec<f32>], b: &[Vec<f32>]) -> f32 {
    a.iter()
        .zip(b.iter())
        .flat_map(|(ra, rb)| ra.iter().zip(rb.iter()))
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

#[test]
fn chatterbox_ve_partial_window_layout_matches_reference_cases() {
    let raw = include_str!("../fixtures/s3tok_golden_fixture.json");
    let v: serde_json::Value = serde_json::from_str(raw).expect("s3 fixture json parses");
    let cases = v["partial_window_step77_cases"]
        .as_object()
        .expect("partial cases object");
    assert!(cases.len() >= 8);
    for (k, pair) in cases {
        let n_frames: usize = k.parse().expect("frame count key integer");
        let exp_n = pair[0].as_u64().expect("n_partials integer") as usize;
        let exp_target = pair[1].as_u64().expect("target integer") as usize;
        let got = partial_window_layout(n_frames);
        assert!(
            got.is_ok(),
            "partial_window_layout({n_frames}) err: {got:?}"
        );
        assert_eq!(
            got.unwrap_or_default(),
            (exp_n, exp_target),
            "frames={n_frames}"
        );
    }
}

#[test]
fn chatterbox_ve_lstm_single_step_non_symmetric_gates_match_reference() {
    let f = lstm_fixture();
    let c = f.single_step_cell;
    let dev = Device::Cpu;
    let t2 = |rows: &[Vec<f32>]| -> Tensor {
        let flat: Vec<f32> = rows.iter().flatten().copied().collect();
        Tensor::from_vec(flat, (rows.len(), rows[0].len()), &dev).expect("2d tensor from vec")
    };
    let w = LstmLayerWeights {
        w_ih: t2(&c.weight_ih),
        w_hh: t2(&c.weight_hh),
        b_ih: Tensor::from_vec(c.bias_ih.clone(), c.bias_ih.len(), &dev).expect("b_ih tensor"),
        b_hh: Tensor::from_vec(c.bias_hh.clone(), c.bias_hh.len(), &dev).expect("b_hh tensor"),
    };
    let x = t2(&c.x);
    let hp = t2(&c.h_prev);
    let cp = t2(&c.c_prev);
    let out = lstm_cell_step(&x, &hp, &cp, &w, 2);
    assert!(out.is_ok(), "lstm_cell_step failed: {out:?}");
    let (h_n, c_n) = out.expect("step tensors");
    let h_got = h_n.to_vec2::<f32>().expect("h vec2");
    let c_got = c_n.to_vec2::<f32>().expect("c vec2");
    let dh = max_abs_diff_2d(&h_got, &c.expected_h_new);
    let dc = max_abs_diff_2d(&c_got, &c.expected_c_new);
    assert!(
        dh < 1e-5 && dc < 1e-5,
        "single-step gate mismatch dh={dh} dc={dc}"
    );
}

#[test]
fn chatterbox_ve_lstm_multi_layer_sequence_matches_reference() {
    let f = lstm_fixture();
    let m = f.multi_layer;
    let dev = Device::Cpu;
    let mut layers = Vec::new();
    for l in 0..2 {
        let to_t = |key: &str| -> Tensor {
            let rows: Vec<Vec<f32>> =
                serde_json::from_value(m.params[key].clone()).expect("2d f32 vec");
            let flat: Vec<f32> = rows.iter().flatten().copied().collect();
            Tensor::from_vec(flat, (rows.len(), rows[0].len()), &dev).expect("w tensor")
        };
        let to_b = |key: &str| -> Tensor {
            let vals: Vec<f32> = serde_json::from_value(m.params[key].clone()).expect("bias vec");
            let n = vals.len();
            Tensor::from_vec(vals, n, &dev).expect("b tensor")
        };
        layers.push(LstmLayerWeights {
            w_ih: to_t(&format!("weight_ih_l{l}")),
            w_hh: to_t(&format!("weight_hh_l{l}")),
            b_ih: to_b(&format!("bias_ih_l{l}")),
            b_hh: to_b(&format!("bias_hh_l{l}")),
        });
    }
    let x_flat: Vec<f32> = m.x_seq.iter().flatten().flatten().copied().collect();
    let x = Tensor::from_vec(x_flat, (2, 5, 3), &dev).expect("x tensor");
    let out = lstm_sequence_forward(&layers, &x, 4);
    assert!(out.is_ok(), "lstm_sequence_forward failed: {out:?}");
    let out = out.expect("lstm out");
    let seq3 = out.seq_last.to_vec3::<f32>().expect("seq3");
    let exp_seq = &m.expected_out_seq;
    let mut max_d = 0.0f32;
    for b in 0..2 {
        for t in 0..5 {
            for h in 0..4 {
                max_d = max_d.max((seq3[b][t][h] - exp_seq[b][t][h]).abs());
            }
        }
    }
    assert_eq!(out.h_last.len(), 2);
    assert_eq!(out.c_last.len(), 2);
    let mut dh = 0.0f32;
    let mut dc = 0.0f32;
    for l in 0..2 {
        let hg = out.h_last[l].to_vec2::<f32>().expect("h2");
        let cg = out.c_last[l].to_vec2::<f32>().expect("c2");
        dh = dh.max(max_abs_diff_2d(&hg, &m.expected_hn[l]));
        dc = dc.max(max_abs_diff_2d(&cg, &m.expected_cn[l]));
    }
    assert!(
        max_d < 1e-4 && dh < 1e-4 && dc < 1e-4,
        "lstm seq diffs seq={max_d} h={dh} c={dc}"
    );
}

#[test]
fn chatterbox_ve_key_set_validation_and_tracker_16() {
    let expected = expected_ve_tensor_keys();
    assert_eq!(expected.len(), 16);
    assert!(validate_ve_key_set(&expected).is_ok());

    let mut missing = expected.clone();
    missing.remove("lstm.weight_ih_l2");
    let r_missing = validate_ve_key_set(&missing);
    assert!(
        r_missing.is_err(),
        "missing key must be refused by validate_ve_key_set"
    );
    assert_eq!(r_missing.unwrap_err().category(), ErrorCategory::Validation);

    let mut extra = expected.clone();
    extra.insert("lstm.unexpected_l3".to_string());
    assert!(
        validate_ve_key_set(&extra).is_err(),
        "extra key must be refused"
    );

    let source = expected.clone();
    let mut tr = StrictLoadTracker::new(expected.clone(), source.clone());
    for k in expected.iter().take(14) {
        tr.record_loaded(k).expect("record expected key");
    }
    assert!(
        tr.finish(&[]).is_err(),
        "tracker must refuse 14/16 loaded keys"
    );
    for k in expected.iter().skip(14) {
        tr.record_loaded(k).expect("record remaining key");
    }
    assert_eq!(tr.loaded_count(), 16);
    assert!(
        tr.finish(&[]).is_ok(),
        "tracker accepts complete 16/16 load"
    );

    let mut source_with_extra = source;
    source_with_extra.insert("unused_extra_weight".to_string());
    let mut tr2 = StrictLoadTracker::new(expected, source_with_extra);
    for k in expected_ve_tensor_keys().iter() {
        let _ = tr2.record_loaded(k);
    }
    assert!(
        tr2.finish(&[]).is_err(),
        "unused extra source weight must fail strict finish"
    );
}
