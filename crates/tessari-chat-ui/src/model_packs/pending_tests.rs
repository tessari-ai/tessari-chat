use super::pending::{
    active_pack_ids_from_keys, find_engine_pack_by_download_key, find_engine_pack_by_id,
    known_pack_ids, pack_download_key, PendingPacksRecord, PENDING_PACKS_SCHEMA_VERSION,
    PENDING_PACKS_SETTING_KEY,
};
use crate::model_packs::{basalt_packs, qwen4_fast_packs};

#[test]
fn test_pack_download_key_and_lookup_roundtrip_for_all_packs() {
    let qpacks = qwen4_fast_packs();
    let bpacks = basalt_packs();
    let mut keys = Vec::new();
    for pack in qpacks.iter() {
        let key = pack_download_key(pack);
        assert!(key.starts_with("pack/"), "pack key has pack/ prefix: {key}");
        let (found, is_basalt) = find_engine_pack_by_download_key(&key).expect("known q4fast key");
        assert_eq!(found.pack_id, pack.pack_id);
        assert!(!is_basalt);
        keys.push(key);
    }
    for pack in bpacks.iter() {
        let key = pack_download_key(pack);
        let (found, is_basalt) = find_engine_pack_by_download_key(&key).expect("known basalt key");
        assert_eq!(found.pack_id, pack.pack_id);
        assert!(is_basalt);
        keys.push(key);
    }
    keys.sort();
    keys.dedup();
    assert_eq!(
        keys.len(),
        qpacks.len() + bpacks.len(),
        "pack keys are unique"
    );
}

#[test]
fn test_find_engine_pack_by_id_resolves_catalog_and_rejects_unknown() {
    let qpack = qwen4_fast_packs().into_iter().next().expect("q4 pack");
    let bpack = basalt_packs().into_iter().next().expect("basalt pack");
    let (fq, is_bq) = find_engine_pack_by_id(&qpack.pack_id).expect("q4 id");
    assert_eq!(fq.dest_subdir, qpack.dest_subdir);
    assert!(!is_bq);
    let (fb, is_bb) = find_engine_pack_by_id(&bpack.pack_id).expect("basalt id");
    assert_eq!(fb.dest_subdir, bpack.dest_subdir);
    assert!(is_bb);
    assert!(find_engine_pack_by_id("../../escape").is_none());
    assert!(find_engine_pack_by_id("unknown-pack").is_none());
    assert!(find_engine_pack_by_id("").is_none());
}

#[test]
fn test_known_pack_ids_dedups_in_order_and_drops_unknown() {
    let qid = qwen4_fast_packs()[0].pack_id.clone();
    let bid = basalt_packs()[0].pack_id.clone();
    let input = vec![
        qid.clone(),
        "bogus-pack".to_string(),
        qid.clone(),
        bid.clone(),
    ];
    assert_eq!(known_pack_ids(input), vec![qid.clone(), bid.clone()]);
}

#[test]
fn test_active_pack_ids_from_keys_selects_only_pack_keys() {
    let qid = qwen4_fast_packs()[0].pack_id.clone();
    let qsub = qwen4_fast_packs()[0].dest_subdir.clone();
    let keys = vec![
        "some/repo/model.gguf".to_string(),
        format!("pack/{qsub}"),
        "strata/qwen4-35b".to_string(),
    ];
    assert_eq!(active_pack_ids_from_keys(&keys), vec![qid]);
}

#[test]
fn test_pending_packs_record_serde_roundtrip_and_literal_key() {
    assert_eq!(PENDING_PACKS_SETTING_KEY, "downloads.pending_packs.v1");
    assert_eq!(PENDING_PACKS_SCHEMA_VERSION, 1);
    let qid = qwen4_fast_packs()[0].pack_id.clone();
    let rec = PendingPacksRecord {
        version: PENDING_PACKS_SCHEMA_VERSION,
        revision: 42,
        pack_ids: vec![qid],
    };
    let raw = serde_json::to_string(&rec).expect("serialize");
    let decoded: PendingPacksRecord = serde_json::from_str(&raw).expect("deserialize");
    assert_eq!(decoded, rec);
}
