//! DiT config defaults, GGUF directory shape derivation and 3D position/metadata literals.

use std::collections::BTreeMap;

use candle_core::quantized::GgmlDType;

use super::kv_cache::prefix_segments;
use super::rope::{build_token_metadata, expand_vlm_slots, position_indices};
use super::test_support::{expected_entries, expected_key_set, tiny_config};
use super::DiTConfig;
use crate::error::{Error, Result};
use crate::weights::{GgufDirectory, GgufTensorInfo, GgufValue};

#[test]
fn dit_config_defaults_and_expected_key_plan() -> Result<()> {
    let cfg = DiTConfig::qwen21_default();
    cfg.validate()?;
    assert_eq!(cfg.num_layers, 32);
    assert_eq!(cfg.dim, 4096);
    assert_eq!(cfg.heads, 32);
    assert_eq!(cfg.head_dim, 128);
    assert_eq!(cfg.in_channels, 64);
    assert_eq!(cfg.out_channels, 64);
    assert_eq!(cfg.context_in_dim, 4096);
    assert_eq!(cfg.mlp_ratio, 3);
    assert_eq!(cfg.patch_size, 1);
    assert_eq!(cfg.axes_dims_rope, [16, 56, 56]);
    assert!(cfg.causal_condition);

    let keys = cfg.expected_weight_keys();
    assert_eq!(keys, expected_key_set(&cfg));
    assert_eq!(keys.len(), 297);
    assert!(keys.iter().all(|k| !k.ends_with(".bias")));

    let tc = tiny_config();
    tc.validate()?;
    assert_eq!(tc.expected_weight_keys(), expected_key_set(&tc));
    assert_eq!(tc.expected_weight_keys().len(), 27);
    Ok(())
}

fn synthetic_gguf_dir(entries: &[(String, Vec<usize>)]) -> GgufDirectory {
    let mut tensors = BTreeMap::new();
    for (name, shape) in entries {
        tensors.insert(
            name.clone(),
            GgufTensorInfo {
                name: name.clone(),
                dtype: GgmlDType::F32,
                shape: shape.clone(),
                rel_offset: 0,
                absolute_offset: 0,
                size_bytes: 0,
            },
        );
    }
    GgufDirectory {
        version: 3,
        metadata: BTreeMap::<String, GgufValue>::new(),
        tensors,
        alignment: 32,
        data_offset: 0,
    }
}

#[test]
fn dit_config_from_gguf_directory_derives_and_rejects_holes() -> Result<()> {
    let c = DiTConfig {
        patch_size: 1,
        in_channels: 64,
        out_channels: 64,
        dim: 128,
        heads: 1,
        head_dim: 128,
        num_layers: 3,
        context_in_dim: 128,
        mlp_ratio: 3,
        axes_dims_rope: [16, 56, 56],
        eps: 1e-6,
        rope_theta: 10_000.0,
        causal_condition: true,
    };
    let mut entries = expected_entries(&c);
    entries.reverse();
    let dir = synthetic_gguf_dir(&entries);
    let got = DiTConfig::from_gguf_directory(&dir)?;
    assert_eq!(got, c);

    let mut holed = entries.clone();
    holed.retain(|(k, _)| k != "transformer_blocks.2.attn.to_q.weight");
    let hdir = synthetic_gguf_dir(&holed);
    match DiTConfig::from_gguf_directory(&hdir) {
        Err(e) => assert!(
            e.to_string().contains("transformer_blocks.2"),
            "refusal: {e}"
        ),
        Ok(_) => return Err(Error::conflict("hole in block keys accepted unexpectedly")),
    }
    Ok(())
}

#[test]
fn dit_rope_positions_metadata_segments_exact_literals() -> Result<()> {
    let (expanded, repeats) = expand_vlm_slots(&[false, false, true, false], 4)?;
    assert_eq!(repeats, vec![1usize, 1, 4, 1, 4]);
    let expected_expanded = [
        false, false, true, true, true, true, false, true, true, true, true,
    ];
    assert_eq!(expanded, expected_expanded.to_vec());

    let shapes = [[1u32, 2, 2], [1u32, 2, 2]];
    let (ids, tmask) = build_token_metadata(&expanded, &shapes)?;
    assert_eq!(ids, vec![-1, -1, 0, 0, 0, 0, -1, 1, 1, 1, 1]);
    assert_eq!(
        tmask,
        vec![false, false, false, false, false, false, false, true, true, true, true]
    );
    let segs = prefix_segments(&ids, 7)?;
    use super::kv_cache::PrefixSegment as S;
    let expected_segs = [
        S {
            start: 0,
            end: 2,
            is_text: true,
        },
        S {
            start: 2,
            end: 6,
            is_text: false,
        },
        S {
            start: 6,
            end: 7,
            is_text: true,
        },
    ];
    assert_eq!(segs, expected_segs.to_vec());

    let pos = position_indices(&expanded, &shapes)?;
    let expected_pos = vec![
        (0, 0, 0),
        (1, 1, 1),
        (2, -1, -1),
        (2, -1, 0),
        (2, 0, -1),
        (2, 0, 0),
        (4, 4, 4),
        (5, -1, -1),
        (5, -1, 0),
        (5, 0, -1),
        (5, 0, 0),
    ];
    assert_eq!(pos, expected_pos, "3D positions literal mismatch");

    let adj_mask = [false, true, true, true, true, true, true, true, true];
    let (adj_ids, adj_tm) = build_token_metadata(&adj_mask, &shapes)?;
    assert_eq!(adj_ids, vec![-1, 0, 0, 0, 0, 1, 1, 1, 1]);
    assert_eq!(
        adj_tm,
        vec![false, false, false, false, false, true, true, true, true]
    );
    Ok(())
}
