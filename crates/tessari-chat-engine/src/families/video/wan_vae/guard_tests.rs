//! Key accounting, module topology fidelity, cache slot and strict tracker guard tests.

use std::collections::{BTreeMap, BTreeSet};

use candle_core::Device;
use serde_json::Value;

use super::assembly::build_plan;
use super::config::WanVaeConfig;
use super::inventory::module_rows;
use super::model::WanVae;
use super::support::{
    independent_param_spec, make_temp_dir, write_synthetic_vae_file, REAL_VAE_ST,
};
use super::support::{max_abs_diff, t_f32};
use super::topology::{decoder_cache_slots, encoder_cache_slots, expected_param_shapes};
use crate::error::{Error, Result};
use crate::weights::safetensors::SafetensorsSource;
use crate::weights::tracker::StrictLoadTracker;

fn fixture_keys_doc() -> Result<Value> {
    serde_json::from_str(include_str!("fixtures/vae_keys_194.json"))
        .map_err(|e| Error::validation(format!("vae_keys fixture parse: {e}")))
}

fn fixture_key_map(doc: &Value) -> Result<BTreeMap<String, Vec<usize>>> {
    let mut map = BTreeMap::new();
    for item in doc["keys"].as_array().into_iter().flatten() {
        let name = item["name"].as_str().unwrap_or("").to_string();
        assert_eq!(item["dtype"].as_str(), Some("BF16"));
        let shape: Vec<usize> = serde_json::from_value(item["shape"].clone())
            .map_err(|e| Error::validation(format!("shape: {e}")))?;
        map.insert(name, shape);
    }
    Ok(map)
}

#[test]
fn wan_vae_module_plan_matches_independent_131_module_tree() -> Result<()> {
    let plan = build_plan(&WanVaeConfig::wan_2_1());
    let rows = module_rows(&plan);
    assert_eq!(
        rows.len(),
        131,
        "expected 131 module rows, got {}",
        rows.len()
    );
    let exp: Vec<Value> =
        serde_json::from_str(include_str!("fixtures/vae_module_tree_snapshot.json"))
            .map_err(|e| Error::validation(format!("module snapshot parse: {e}")))?;
    assert_eq!(exp.len(), 131);
    let mut exp_map = BTreeMap::new();
    for v in exp {
        exp_map.insert(v["name"].as_str().unwrap_or("").to_string(), v);
    }
    let mut got_map = BTreeMap::new();
    for r in rows {
        let val = serde_json::to_value(&r)
            .map_err(|e| Error::validation(format!("serialize row: {e}")))?;
        let name = val["name"].as_str().unwrap_or("").to_string();
        assert!(
            got_map.insert(name.clone(), val).is_none(),
            "duplicate row {name}"
        );
    }
    assert_eq!(got_map.len(), 131);
    for (name, ev) in &exp_map {
        let gv = got_map
            .get(name)
            .ok_or_else(|| Error::validation(format!("missing module row {name}")))?;
        assert_eq!(gv, ev, "module row mismatch for {name}");
    }
    Ok(())
}

#[test]
fn wan_vae_194_expected_param_shapes_match_real_header_fixture() -> Result<()> {
    let doc = fixture_keys_doc()?;
    assert_eq!(doc["count"].as_u64(), Some(194));
    let fixture_map = fixture_key_map(&doc)?;
    assert_eq!(fixture_map.len(), 194);

    let got = expected_param_shapes(&WanVaeConfig::wan_2_1());
    assert_eq!(
        got, fixture_map,
        "prod expected_param_shapes != real 194 checkpoint header"
    );
    let indep: BTreeMap<String, Vec<usize>> = independent_param_spec(&WanVaeConfig::wan_2_1())
        .into_iter()
        .collect();
    assert_eq!(
        indep, fixture_map,
        "independent formula spec != real 194 checkpoint header"
    );

    assert_eq!(
        fixture_map
            .keys()
            .filter(|k| k.ends_with(".weight"))
            .count(),
        71
    );
    assert_eq!(
        fixture_map.keys().filter(|k| k.ends_with(".bias")).count(),
        71
    );
    assert_eq!(
        fixture_map.keys().filter(|k| k.ends_with(".gamma")).count(),
        52
    );
    let g3: Vec<&String> = fixture_map
        .iter()
        .filter(|(_, s)| s.as_slice() == [384, 1, 1])
        .map(|(k, _)| k)
        .collect();
    assert_eq!(
        g3,
        vec!["decoder.middle.1.norm.gamma", "encoder.middle.1.norm.gamma"]
    );

    let expected: BTreeSet<String> = got.keys().cloned().collect();
    let src_set: BTreeSet<String> = fixture_map.keys().cloned().collect();
    let mut ok_tr = StrictLoadTracker::new(expected.clone(), src_set.clone());
    for k in got.keys() {
        ok_tr.record_loaded(k)?;
    }
    assert_eq!(ok_tr.loaded_count(), 194);
    ok_tr.finish(&[])?;

    let mut missing_tr = StrictLoadTracker::new(expected.clone(), src_set.clone());
    for k in got.keys().take(193) {
        missing_tr.record_loaded(k)?;
    }
    assert!(
        missing_tr.finish(&[]).is_err(),
        "193/194 loaded must fail finish"
    );

    let mut extra_expected = expected;
    extra_expected.remove("conv2.bias");
    let mut unacc_tr = StrictLoadTracker::new(extra_expected, src_set);
    for k in got.keys().filter(|k| k.as_str() != "conv2.bias") {
        unacc_tr.record_loaded(k)?;
    }
    assert!(
        unacc_tr.finish(&[]).is_err(),
        "unaccounted conv2.bias must fail finish"
    );
    Ok(())
}

#[test]
fn wan_vae_real_checkpoint_header_matches_194_keys_and_shapes() -> Result<()> {
    let source = SafetensorsSource::open(REAL_VAE_ST)?;
    let fixture_map = fixture_key_map(&fixture_keys_doc()?)?;
    assert_eq!(source.keys().len(), 194);
    let src_sorted: BTreeSet<String> = source.keys().into_iter().collect();
    let want_set: BTreeSet<String> = fixture_map.keys().cloned().collect();
    assert_eq!(src_sorted, want_set);
    for (k, sh) in &fixture_map {
        assert_eq!(source.shape(k)?.to_vec(), *sh, "shape mismatch for {k}");
    }
    Ok(())
}

#[test]
fn wan_vae_cache_slot_counts_match_module_inventory_literals() -> Result<()> {
    let plan = build_plan(&WanVaeConfig::wan_2_1());
    assert_eq!(plan.encoder.downsamples.len(), 11);
    assert_eq!(plan.decoder.upsamples.len(), 15);
    assert_eq!(encoder_cache_slots(&plan.encoder), 28);
    assert_eq!(decoder_cache_slots(&plan.decoder), 33);

    let tree: Vec<Value> =
        serde_json::from_str(include_str!("fixtures/vae_module_tree_snapshot.json"))
            .map_err(|e| Error::validation(format!("tree parse: {e}")))?;
    let mut c3d_enc = 0usize;
    let mut d3_enc = 0usize;
    let mut c3d_dec = 0usize;
    for m in tree {
        let n = m["name"].as_str().unwrap_or("");
        let cls = m["class"].as_str().unwrap_or("");
        if cls == "CausalConv3d" && n.starts_with("encoder.") {
            c3d_enc += 1;
        }
        if cls == "Resample"
            && n.starts_with("encoder.")
            && m["mode"].as_str() == Some("downsample3d")
        {
            d3_enc += 1;
        }
        if cls == "CausalConv3d" && n.starts_with("decoder.") {
            c3d_dec += 1;
        }
    }
    assert_eq!(encoder_cache_slots(&plan.encoder), c3d_enc + d3_enc);
    assert_eq!(decoder_cache_slots(&plan.decoder), c3d_dec);
    Ok(())
}

#[test]
fn wan_vae_strict_load_refuses_missing_or_extra_tensor_keys() -> Result<()> {
    let tmp = make_temp_dir()?;
    let cfg = WanVaeConfig::tiny();
    let ok_p = write_synthetic_vae_file(&tmp.0, &cfg, None, false)?;
    assert!(WanVae::load(&SafetensorsSource::open(&ok_p)?, cfg.clone(), Device::Cpu).is_ok());

    let tmp_miss = make_temp_dir()?;
    let miss_key = independent_param_spec(&cfg)[3].0.clone();
    let miss_p = write_synthetic_vae_file(&tmp_miss.0, &cfg, Some(&miss_key), false)?;
    assert!(
        WanVae::load(&SafetensorsSource::open(&miss_p)?, cfg.clone(), Device::Cpu).is_err(),
        "missing key {miss_key} must fail load"
    );

    let tmp_extra = make_temp_dir()?;
    let extra_p = write_synthetic_vae_file(&tmp_extra.0, &cfg, None, true)?;
    assert!(
        WanVae::load(&SafetensorsSource::open(&extra_p)?, cfg, Device::Cpu).is_err(),
        "extra key must fail load"
    );
    Ok(())
}

#[test]
fn wan_vae_independent_tiny_spec_is_internally_consistent() -> Result<()> {
    let tiny_spec = independent_param_spec(&WanVaeConfig::tiny());
    let map: BTreeMap<_, _> = tiny_spec.iter().cloned().collect();
    assert_eq!(
        map.len(),
        tiny_spec.len(),
        "independent tiny spec has duplicate keys"
    );
    assert_eq!(expected_param_shapes(&WanVaeConfig::tiny()), map);
    assert_eq!(
        map.get("decoder.conv1.weight").map(Vec::as_slice),
        Some([16usize, 2, 3, 3, 3].as_slice())
    );
    Ok(())
}

#[test]
fn wan_vae_process_latent_non_16_width_refused_and_16_width_ok() -> Result<()> {
    let dev = Device::Cpu;
    let z16 = t_f32(vec![0.25f32; 16 * 2], &[1, 16, 2, 1, 1], &dev)?;
    let zn = WanVae::process_latent_in(&z16)?;
    let back = WanVae::process_latent_out(&zn)?;
    assert!(max_abs_diff(&z16, &back)? < 1e-5);
    let z_bad = t_f32(vec![0.25f32; 8], &[1, 4, 2, 1, 1], &dev)?;
    assert!(
        WanVae::process_latent_in(&z_bad).is_err(),
        "non-16 channel width must refuse"
    );
    assert!(WanVae::process_latent_out(&z_bad).is_err());
    Ok(())
}
