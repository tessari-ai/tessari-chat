//! Metal-backend numerical parity tests for SFX attention primitives.

#[test]
fn t5_attention_metal_matches_cpu_on_transposed_gqa_inputs(
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    use candle_core::{Device, Tensor};

    use crate::families::audio::sfx::{key_padding_mask_2d, t5_attention, T5GemmaConfig};

    let cfg = T5GemmaConfig {
        hidden_size: 64,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 16,
        intermediate_size: 128,
        num_hidden_layers: 1,
        vocab_size: 256,
        rms_norm_eps: 1e-6,
        rope_theta: 10000.0,
        query_pre_attn_scalar: 16.0,
        attn_logit_softcap: 50.0,
        t5_pad_token_id: 0,
    };
    let cpu = Device::Cpu;
    let mdev = crate::metal_device(0)?;
    assert!(matches!(mdev, Device::Metal(_)), "Metal device required");

    for kv_heads in [2usize, 4usize] {
        let cfg_i = T5GemmaConfig {
            num_key_value_heads: kv_heads,
            ..cfg.clone()
        };
        let (b, l, h, hd) = (1usize, 8usize, 4usize, 16usize);
        let mk_qkv =
            |dev: &Device| -> std::result::Result<(Tensor, Tensor, Tensor), candle_core::Error> {
                let qv: Vec<f32> = (0..b * l * h * hd)
                    .map(|i| (f32::from(u8::try_from(i % 37).unwrap_or(0)) - 18.0) * 0.03)
                    .collect();
                let kv: Vec<f32> = (0..b * l * kv_heads * hd)
                    .map(|i| (f32::from(u8::try_from(i % 29).unwrap_or(0)) - 14.0) * 0.04)
                    .collect();
                let q = Tensor::from_vec(qv, (b, l, h, hd), dev)?.transpose(1, 2)?;
                let k = Tensor::from_vec(kv.clone(), (b, l, kv_heads, hd), dev)?.transpose(1, 2)?;
                let v = Tensor::from_vec(kv, (b, l, kv_heads, hd), dev)?.transpose(1, 2)?;
                Ok((q, k, v))
            };
        let (qc, kc, vc) = mk_qkv(&cpu)?;
        let (qm, km, vm) = mk_qkv(&mdev)?;
        assert!(
            !vm.is_contiguous(),
            "test must feed non-contiguous V layout"
        );
        let mask_cpu = key_padding_mask_2d(l, 6, &cpu)?;
        let mask_metal = key_padding_mask_2d(l, 6, &mdev)?;
        let (out_cpu, _) = t5_attention(&qc, &kc, &vc, &cfg_i, Some(&mask_cpu))?;
        let res_metal = t5_attention(&qm, &km, &vm, &cfg_i, Some(&mask_metal));
        assert!(
            res_metal.is_ok(),
            "t5_attention on Metal must handle non-contiguous transposed q/k/v (got {:?})",
            res_metal.err()
        );
        let (out_m, _) = res_metal?;
        let a = out_cpu.to_device(&cpu)?.flatten_all()?.to_vec1::<f32>()?;
        let bvec = out_m.to_device(&cpu)?.flatten_all()?.to_vec1::<f32>()?;
        assert_eq!(a.len(), bvec.len());
        for (x, y) in a.iter().zip(bvec.iter()) {
            assert!(
                (x - y).abs() < 1e-4,
                "Metal vs CPU t5_attention diff {x} vs {y}"
            );
        }
    }
    Ok(())
}
