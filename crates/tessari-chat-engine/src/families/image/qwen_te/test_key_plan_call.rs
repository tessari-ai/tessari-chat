//! Call-scoped strict TE key plan regression tests (T2I skips vision cleanly; TI2I requires all vision).

use std::collections::BTreeSet;

use serde::Deserialize;

use super::config::TeLoadEvent;
use super::key_plan::{
    te_call_allow_unused_prefixes, te_call_expected_keys, te_expected_loaded_keys,
    TE_UNUSED_ALLOW_PREFIXES, TE_VISUAL_KEY_PREFIX,
};
use super::stream::{run_te_phases, TePhaseCallbacks};
use crate::error::{Error, Result};
use crate::weights::StrictLoadTracker;

#[derive(Debug, Deserialize)]
struct TeKeysFile {
    total_keys: usize,
    keys: Vec<String>,
}

fn load_fixture_key_set() -> Result<BTreeSet<String>> {
    let fx: TeKeysFile = serde_json::from_str(include_str!("fixtures/te_keys_fixture.json"))
        .map_err(|e| Error::validation(format!("parse te_keys_fixture: {e}")))?;
    assert_eq!(fx.total_keys, 1258);
    Ok(fx.keys.into_iter().collect())
}

fn is_base_unused(k: &str) -> bool {
    k.starts_with("lm_head.") || k == "model.norm.weight"
}

fn is_skip_for_t2i(k: &str) -> bool {
    k.starts_with(TE_VISUAL_KEY_PREFIX) || is_base_unused(k)
}

fn build_tracked_call(
    all: &BTreeSet<String>,
    has_vision: bool,
) -> Result<(StrictLoadTracker, usize, Vec<&'static str>)> {
    let expected = te_call_expected_keys(all, has_vision)?;
    let count = expected.len();
    let allow = te_call_allow_unused_prefixes(has_vision);
    Ok((StrictLoadTracker::new(expected, all.clone()), count, allow))
}

fn record_where(
    tracker: &mut StrictLoadTracker,
    all: &BTreeSet<String>,
    keep: impl Fn(&str) -> bool,
) -> Result<usize> {
    let mut n = 0usize;
    for k in all.iter().filter(|k| keep(k)) {
        tracker.record_loaded(k)?;
        n = n
            .checked_add(1)
            .ok_or_else(|| Error::validation("recorded count overflow"))?;
    }
    Ok(n)
}

fn expect_weights_refusal(res: Result<()>, parts: &[&str]) -> Result<()> {
    match res {
        Err(Error::WeightsInvalid { detail }) => {
            for p in parts {
                assert!(detail.contains(p), "refusal '{detail}' lacks '{p}'");
            }
            Ok(())
        }
        other => Err(Error::conflict(format!(
            "expected WeightsInvalid refusal with {parts:?}, got {other:?}"
        ))),
    }
}

#[test]
fn te_t2i_call_tracker_passes_with_all_nonvisual_loaded_and_no_vision() -> Result<()> {
    let all = load_fixture_key_set()?;
    let expected = te_call_expected_keys(&all, false)?;
    assert_eq!(
        expected.len(),
        903,
        "T2I expected must be 903 non-visual keys"
    );
    assert_eq!(
        expected
            .iter()
            .filter(|k| k.starts_with("model.layers."))
            .count(),
        900
    );
    assert_eq!(
        expected
            .iter()
            .filter(|k| k.starts_with("model.embed_tokens."))
            .count(),
        3
    );
    assert!(expected
        .iter()
        .all(|k| !k.starts_with(TE_VISUAL_KEY_PREFIX)));

    let allow = te_call_allow_unused_prefixes(false);
    assert_eq!(allow.len(), 3);
    for p in TE_UNUSED_ALLOW_PREFIXES {
        assert!(allow.contains(p));
    }
    assert!(allow.contains(&TE_VISUAL_KEY_PREFIX));

    let mut tracker = StrictLoadTracker::new(expected, all.clone());
    assert_eq!(
        record_where(&mut tracker, &all, |k| !is_skip_for_t2i(k))?,
        903
    );
    tracker.finish(&allow)?;
    assert_eq!(tracker.loaded_count(), 903);
    Ok(())
}

#[test]
fn te_t2i_call_tracker_still_strict_on_text_keys_and_orphans() -> Result<()> {
    let all = load_fixture_key_set()?;
    let (mut t_emb, _, allow_t2i) = build_tracked_call(&all, false)?;
    record_where(&mut t_emb, &all, |k| {
        k != "model.embed_tokens.weight" && !is_skip_for_t2i(k)
    })?;
    expect_weights_refusal(
        t_emb.finish(&allow_t2i),
        &[
            "missing 1 expected model weights",
            "model.embed_tokens.weight",
        ],
    )?;

    let skip_layer_key = "model.layers.13.mlp.down_proj.comfy_quant";
    assert!(all.contains(skip_layer_key));
    let (mut t_layer, _, _) = build_tracked_call(&all, false)?;
    record_where(&mut t_layer, &all, |k| {
        k != skip_layer_key && !is_skip_for_t2i(k)
    })?;
    expect_weights_refusal(t_layer.finish(&allow_t2i), &[skip_layer_key])?;

    // Orphan outside expected: production loader records only expected keys -> refused as unused.
    let exp_903 = te_call_expected_keys(&all, false)?;
    let mut src_orphan = all.clone();
    let orphan = "model.unexpected_orphan.weight";
    src_orphan.insert(orphan.to_string());
    let mut t_orph = StrictLoadTracker::new(exp_903.clone(), src_orphan.clone());
    assert_eq!(
        record_where(&mut t_orph, &src_orphan, |k| exp_903.contains(k))?,
        903
    );
    expect_weights_refusal(t_orph.finish(&allow_t2i), &["unused", orphan])?;

    // Extra layer-prefixed source key enters planner expected (source - exact4) but not the fixed
    // 25-key layer_source_keys list, so the real loader never records it -> still refused by finish.
    let extra = "model.layers.0.unknown_extra.weight";
    let mut src_extra = all.clone();
    src_extra.insert(extra.to_string());
    let (mut t_extra, _, allow_extra) = build_tracked_call(&src_extra, false)?;
    record_where(&mut t_extra, &src_extra, |k| {
        !is_skip_for_t2i(k) && k != extra
    })?;
    expect_weights_refusal(t_extra.finish(&allow_extra), &[extra])
}

#[test]
fn te_ti2i_call_tracker_requires_all_1254_and_every_visual_key() -> Result<()> {
    let all = load_fixture_key_set()?;
    let expected = te_call_expected_keys(&all, true)?;
    assert_eq!(expected.len(), 1254);
    assert_eq!(expected, te_expected_loaded_keys(&all)?);
    let allow = te_call_allow_unused_prefixes(true);
    assert_eq!(allow.as_slice(), TE_UNUSED_ALLOW_PREFIXES);

    let mut clean = StrictLoadTracker::new(expected.clone(), all.clone());
    assert_eq!(
        record_where(&mut clean, &all, |k| expected.contains(k))?,
        1254
    );
    clean.finish(&allow)?;

    let missing_vis = "model.visual.blocks.0.norm1.bias";
    assert!(expected.contains(missing_vis));
    let mut skip_one = StrictLoadTracker::new(expected, all.clone());
    record_where(&mut skip_one, &all, |k| {
        k != missing_vis && !is_base_unused(k)
    })?;
    expect_weights_refusal(
        skip_one.finish(&allow),
        &["missing 1 expected model weights", missing_vis],
    )?;

    let mut skip_all_vis = StrictLoadTracker::new(te_expected_loaded_keys(&all)?, all.clone());
    record_where(&mut skip_all_vis, &all, |k| {
        !k.starts_with(TE_VISUAL_KEY_PREFIX) && !is_base_unused(k)
    })?;
    expect_weights_refusal(
        skip_all_vis.finish(&allow),
        &["missing 351 expected model weights"],
    )
}

#[test]
fn te_call_key_planner_refuses_missing_exact4_for_both_modes() -> Result<()> {
    let mut incomplete = load_fixture_key_set()?;
    incomplete.remove("lm_head.weight");
    for mode in [false, true] {
        match te_call_expected_keys(&incomplete, mode) {
            Err(Error::WeightsInvalid { detail }) => assert!(detail.contains("lm_head.weight")),
            other => {
                return Err(Error::conflict(format!(
                "expected WeightsInvalid for missing lm_head.weight (mode={mode}), got {other:?}"
            )))
            }
        }
    }
    Ok(())
}

struct FlowCtx {
    all: BTreeSet<String>,
    tracker: StrictLoadTracker,
    skip_layer: Option<usize>,
}

fn run_flow_with_tracker(
    has_vision: bool,
    skip_layer: Option<usize>,
) -> Result<(usize, Result<()>, Vec<TeLoadEvent>)> {
    let all = load_fixture_key_set()?;
    let (tracker, expected_count, allow) = build_tracked_call(&all, has_vision)?;
    let mut ctx = FlowCtx {
        all,
        tracker,
        skip_layer,
    };
    let mut events = Vec::new();
    let cb = TePhaseCallbacks {
        load_vision: Box::new(|c: &mut FlowCtx| {
            Ok(c.all
                .iter()
                .filter(|k| k.starts_with(TE_VISUAL_KEY_PREFIX))
                .cloned()
                .collect::<Vec<_>>())
        }),
        run_vision: Box::new(|keys: Vec<String>, c: &mut FlowCtx| {
            for k in &keys {
                c.tracker.record_loaded(k)?;
            }
            Ok(())
        }),
        prepare_embeddings: Box::new(|c: &mut FlowCtx| {
            for k in [
                "model.embed_tokens.weight",
                "model.embed_tokens.weight_scale",
                "model.embed_tokens.comfy_quant",
            ] {
                c.tracker.record_loaded(k)?;
            }
            Ok(())
        }),
        load_layer: Box::new(|i: usize, c: &mut FlowCtx| {
            let prefix = format!("model.layers.{i}.");
            Ok(c.all.iter().filter(|k| k.starts_with(&prefix)).count())
        }),
        run_layer: Box::new(|i: usize, key_count: usize, c: &mut FlowCtx| {
            assert_eq!(key_count, 25);
            if c.skip_layer != Some(i) {
                let prefix = format!("model.layers.{i}.");
                record_where(&mut c.tracker, &c.all, |k| k.starts_with(&prefix))?;
            }
            Ok(())
        }),
    };
    run_te_phases(36, has_vision, &mut |e| events.push(e), &mut ctx, cb)?;
    let res = ctx.tracker.finish(&allow);
    Ok((expected_count, res, events))
}

#[test]
fn te_streaming_phases_and_tracker_integration_consistent_for_t2i_and_ti2i() -> Result<()> {
    let (exp_t2i, fin_t2i, ev_t2i) = run_flow_with_tracker(false, None)?;
    assert_eq!(exp_t2i, 903);
    fin_t2i?;
    assert_eq!(ev_t2i.len(), 72);

    let (exp_ti2i, fin_ti2i, ev_ti2i) = run_flow_with_tracker(true, None)?;
    assert_eq!(exp_ti2i, 1254);
    fin_ti2i?;
    assert_eq!(ev_ti2i.len(), 74);

    let (_, fin_skip, _) = run_flow_with_tracker(false, Some(13))?;
    expect_weights_refusal(
        fin_skip,
        &["missing 25 expected model weights", "model.layers.13."],
    )
}
