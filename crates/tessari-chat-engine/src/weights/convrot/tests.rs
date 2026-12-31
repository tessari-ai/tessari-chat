//! INT8 convrot Hadamard oracles and group size tests.

use candle_core::{Device, Tensor};
use serde::Deserialize;

use super::{hadamard_normalized, rotate_activation_groups, validate_group_size};
use crate::error::Error;

#[test]
fn group_size_validation_matches_sd_cpp_rules() {
    for (g, inf) in [
        (1usize, 64usize),
        (4, 64),
        (16, 64),
        (64, 64),
        (256, 256),
        (16, 4096),
    ] {
        assert!(
            validate_group_size(g, inf).is_ok(),
            "group {g} should divide {inf}"
        );
    }
    for (g, inf) in [
        (0usize, 64usize),
        (2, 64),
        (3, 64),
        (8, 64),
        (32, 64),
        (512, 512),
        (16, 60),
    ] {
        match validate_group_size(g, inf) {
            Err(Error::WeightsInvalid { detail }) => {
                assert!(
                    detail.contains("group size"),
                    "group ({g},{inf}) reason: {detail}"
                );
            }
            other => panic!("expected group size refusal for ({g},{inf}), got {other:?}"),
        }
    }
}

#[test]
fn hadamard_h4_h16_integer_oracles_and_h64_orthogonality() {
    #[derive(Deserialize)]
    struct Oracles {
        h4_scaled_by_2: Vec<Vec<i64>>,
        h16_scaled_by_4: Vec<Vec<i64>>,
    }
    let o: Oracles =
        serde_json::from_str(include_str!("fixtures/hadamard_int_oracles.json")).expect("oracles");
    for (g, scale, rows) in [
        (4usize, 2.0f32, &o.h4_scaled_by_2),
        (16usize, 4.0f32, &o.h16_scaled_by_4),
    ] {
        let h = hadamard_normalized(g).expect("hadamard matrix");
        assert_eq!(h.len(), g * g);
        for r in 0..g {
            for c in 0..g {
                let want = rows[r][c] as f32;
                let got = h[r * g + c] * scale;
                assert!(
                    (got - want).abs() < 1e-5,
                    "H{g}[{r},{c}] scaled={got}, want {want}"
                );
            }
        }
    }

    // H64 orthogonality H @ H^T == I64 within 1e-5
    let h64 = hadamard_normalized(64).expect("h64");
    let ht = Tensor::from_vec(h64, (64, 64), &Device::Cpu).expect("h64 tensor");
    let prod = ht
        .matmul(&ht.t().expect("t"))
        .expect("h*h^T")
        .to_vec2::<f32>()
        .expect("vec2");
    for (r_idx, prow) in prod.iter().enumerate() {
        for (c_idx, &val) in prow.iter().enumerate() {
            let expected = if r_idx == c_idx { 1.0 } else { 0.0 };
            assert!(
                (val - expected).abs() < 1e-5,
                "H64 orthogonality at ({r_idx},{c_idx}): {val}"
            );
        }
    }
}

#[test]
fn hadamard_groupwise_rotation_preserves_group_independence_and_involution() {
    let x2 = Tensor::from_vec(vec![1.0f32, 2.0, 4.0, 8.0], (1, 4), &Device::Cpu).expect("x2");
    let r2 = rotate_activation_groups(&x2, 4)
        .expect("rot2")
        .to_vec2::<f32>()
        .expect("v2");
    assert_eq!(r2, vec![vec![-0.5, 3.5, 5.5, 6.5]]);
    let back = rotate_activation_groups(&rot_of_x2_again(&x2), 4).expect("involution check");
    assert_eq!(
        back.to_vec2::<f32>().expect("v"),
        vec![vec![1.0, 2.0, 4.0, 8.0]]
    );

    // Group independence: perturbing col 0 affects only group 0 cols 0..4, never cols 4..8
    let base = vec![0.0f32; 8];
    let mut pert = base.clone();
    pert[0] = 4.0;
    let b_t = Tensor::from_vec(base, (1, 8), &Device::Cpu).expect("b");
    let p_t = Tensor::from_vec(pert, (1, 8), &Device::Cpu).expect("p");
    let rb = rotate_activation_groups(&b_t, 4)
        .expect("rb")
        .flatten_all()
        .expect("fl")
        .to_vec1::<f32>()
        .expect("v");
    let rp = rotate_activation_groups(&p_t, 4)
        .expect("rp")
        .flatten_all()
        .expect("fl")
        .to_vec1::<f32>()
        .expect("v");
    assert!(
        rp[0..4].iter().any(|v| v.abs() > 0.1),
        "group 0 must change"
    );
    assert!(
        rp[4..8]
            .iter()
            .zip(&rb[4..8])
            .all(|(x, y)| (x - y).abs() < 1e-7),
        "group 1 must not leak"
    );
}

fn rot_of_x2_again(x: &Tensor) -> Tensor {
    rotate_activation_groups(x, 4).expect("first rotation")
}
