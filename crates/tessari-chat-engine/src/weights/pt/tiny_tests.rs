//! Synthetic `tiny_layout.pt` stride/offset/dtype/state traversal tests (RED B).

use std::path::PathBuf;

use candle_core::{DType, Device};

use crate::error::Error;

use super::checkpoint::PtCheckpoint;
use crate::weights::test_support::{unique_temp_dir, write_bytes};

fn tiny_pt_path(tag: &str) -> PathBuf {
    let bytes = include_bytes!("fixtures/tiny_layout.pt");
    write_bytes(&unique_temp_dir(tag).join("tiny_layout.pt"), bytes)
}

#[test]
fn tiny_pt_offset_strides_and_dtypes_exact() {
    let path = tiny_pt_path("tiny_open");
    assert!(path.is_file());
    assert!(path.metadata().map(|m| m.len() < 200_000).unwrap_or(false));
    let ck = PtCheckpoint::open(&path);
    assert!(
        ck.is_ok(),
        "PtCheckpoint::open on tiny fixture failed: {ck:?}"
    );
    let ck = ck.expect("checked open");

    let s0 = ck.tensor_spec("offset_view");
    assert!(s0.is_ok(), "tensor_spec offset_view failed: {s0:?}");
    let s0 = s0.expect("s0");
    assert_eq!(s0.shape, vec![2, 3]);
    assert_eq!(s0.strides, vec![1, 2]);
    assert_eq!(s0.offset, 2);
    assert_eq!(s0.storage_key, "0");

    let expected_f32: Vec<f32> = vec![10.0, 12.0, 14.0, 11.0, 13.0, 15.0];
    let expected_raw: Vec<u8> = expected_f32.iter().flat_map(|v| v.to_le_bytes()).collect();
    let raw = ck.raw_tensor_bytes("offset_view");
    assert_eq!(
        raw.expect("raw offset_view"),
        expected_raw,
        "contiguous gather bytes mismatch"
    );

    let t0 = ck.tensor("offset_view", &Device::Cpu);
    assert!(t0.is_ok(), "tensor load offset_view failed: {t0:?}");
    let t0 = t0.expect("t0");
    assert_eq!(t0.dtype(), DType::F32);
    assert_eq!(
        t0.to_vec2::<f32>().expect("vec2"),
        vec![vec![10.0, 12.0, 14.0], vec![11.0, 13.0, 15.0]]
    );

    let sb = ck.tensor_spec("vec_bf16").expect("bf16 spec");
    assert_eq!(sb.shape, vec![4]);
    assert_eq!(sb.strides, vec![1]);
    assert_eq!(sb.offset, 1);
    let tb = ck.tensor("vec_bf16", &Device::Cpu).expect("bf16 tensor");
    assert_eq!(tb.dtype(), DType::BF16);
    let tb_f32: Vec<f32> = tb
        .to_dtype(DType::F32)
        .expect("to f32")
        .to_vec1()
        .expect("vec1");
    assert_eq!(tb_f32, vec![1.5, -2.25, 3.5, -4.0]);

    let si = ck.tensor_spec("ids").expect("ids spec");
    assert_eq!(si.shape, vec![2, 2]);
    assert_eq!(si.strides, vec![3, 1]);
    assert_eq!(si.offset, 1);
    let ti = ck.tensor("ids", &Device::Cpu).expect("ids tensor");
    assert_eq!(ti.dtype(), DType::I64);
    assert_eq!(
        ti.to_vec2::<i64>().expect("vec2 i64"),
        vec![vec![101, 102], vec![104, 105]]
    );
}

#[test]
fn tiny_pt_nested_dict_and_instance_state_and_paths() {
    let path = tiny_pt_path("tiny_nested");
    let ck = PtCheckpoint::open(&path).expect("open tiny");
    let nested = ck
        .tensor("nested.inner", &Device::Cpu)
        .expect("nested.inner tensor");
    assert_eq!(
        nested.to_vec1::<f32>().expect("nested vec"),
        vec![7.0, 8.0, 9.0]
    );

    let via_seg = ck
        .tensor_segments(&["nested", "inner"], &Device::Cpu)
        .expect("tensor via segments");
    assert_eq!(
        via_seg.to_vec1::<f32>().expect("seg vec"),
        vec![7.0, 8.0, 9.0]
    );

    let left = ck
        .tensor("state_obj.left", &Device::Cpu)
        .expect("Instance BUILD state tensor");
    assert_eq!(left.to_vec1::<f32>().expect("left vec"), vec![0.5, -0.5]);

    let mut paths = ck.tensor_paths();
    paths.sort();
    assert_eq!(
        paths,
        vec![
            "ids".to_string(),
            "nested.inner".to_string(),
            "offset_view".to_string(),
            "state_obj.left".to_string(),
            "vec_bf16".to_string(),
        ]
    );

    assert!(matches!(
        ck.tensor("does.not.exist", &Device::Cpu),
        Err(Error::WeightsNotFound { .. })
    ));
}
