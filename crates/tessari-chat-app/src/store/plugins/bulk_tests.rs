//! C08 tests for bulk per-plugin `set_all_plugin_hooks_enabled` persistence and scoping.

use tessari_chat_storage::Storage;
use tessari_chat_ui::views::ChatStore;

use crate::plugin_w4_test_support::{
    make_full_plugin, make_store, open_disk_retry, write_file, TestDir,
};

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn bulk_hooks_set_all_persists_per_item_flags_and_scopes_to_one_plugin() {
    let t = TestDir::new("bulk-hooks");
    let db_dir = t.0.join("db");
    let (pid_a, rule_a1, rule_a2, cmd_a) = {
        let storage = Storage::open_tessarikv(&db_dir)
            .await
            .unwrap_or_else(|e| panic!("open storage: {e}"));
        let store = make_store(&t.0, &storage);
        let plug_a = t.0.join("pack-a-dir");
        make_full_plugin(&plug_a, None);
        write_file(
            &plug_a.join("hooks/tessari-hooks.json"),
            r#"{"version":1,"hooks":[
                {"id":"r1","event":"PreToolUse","when":{"type":"text_matches","field":"prompt","pattern":"x","mode":"contains"},"then":[{"type":"inject_context","text":"n1"}]},
                {"id":"r2","event":"Stop","when":{"type":"text_matches","field":"prompt","pattern":"y","mode":"contains"},"then":[{"type":"notify","text":"n2"}]}
            ]}"#,
        );
        let plug_b = t.0.join("pack-b-dir");
        make_full_plugin(&plug_b, None);
        write_file(
            &plug_b.join(".claude-plugin/plugin.json"),
            r#"{"name":"pack-b","version":"1.0.0","description":"pack b plugin"}"#,
        );
        let ov_a = store
            .register_external_plugin(plug_a.to_string_lossy().to_string())
            .await
            .unwrap_or_else(|e| panic!("link A: {e}"));
        let ov_b = store
            .register_external_plugin(plug_b.to_string_lossy().to_string())
            .await
            .unwrap_or_else(|e| panic!("link B: {e}"));
        let pa = ov_a
            .plugins
            .iter()
            .find(|p| p.name == "pack")
            .unwrap_or_else(|| panic!("A row"))
            .clone();
        let pb = ov_b
            .plugins
            .iter()
            .find(|p| p.name == "pack-b")
            .unwrap_or_else(|| panic!("B row"))
            .clone();
        assert_eq!(pa.hook_rule_items.len(), 2);
        assert_eq!(pa.command_hook_items.len(), 1);
        assert!(
            pb.hook_rule_items.iter().all(|h| h.enabled)
                && pb.command_hook_items.iter().all(|h| h.enabled)
        );

        // Disable ALL hooks of A -> all A declarative and command items OFF in overview and DB, B untouched.
        let ov_off = store
            .set_all_plugin_hooks_enabled(pa.id.clone(), false)
            .await
            .unwrap_or_else(|e| panic!("disable all hooks A: {e}"));
        let item_a = ov_off
            .plugins
            .iter()
            .find(|p| p.id == pa.id)
            .unwrap_or_else(|| panic!("A in ov"))
            .clone();
        assert!(item_a.hook_rule_items.iter().all(|h| !h.enabled));
        assert!(item_a.command_hook_items.iter().all(|h| !h.enabled));
        assert!(
            item_a.enabled,
            "plugin master enable flag untouched by hook bulk toggle"
        );
        let item_b = ov_off
            .plugins
            .iter()
            .find(|p| p.id == pb.id)
            .unwrap_or_else(|| panic!("B in ov"))
            .clone();
        assert!(
            item_b.hook_rule_items.iter().all(|h| h.enabled)
                && item_b.command_hook_items.iter().all(|h| h.enabled)
        );

        let rows = storage
            .plugins()
            .list()
            .await
            .unwrap_or_else(|e| panic!("list rows: {e}"));
        let ra = rows
            .iter()
            .find(|r| r.id == pa.id)
            .unwrap_or_else(|| panic!("A db row"))
            .clone();
        assert_eq!(
            ra.disabled_hook_ids,
            vec!["r1".to_string(), "r2".to_string()]
        );
        assert_eq!(
            ra.disabled_command_hook_keys,
            pa.command_hook_items
                .iter()
                .map(|h| h.key.clone())
                .collect::<Vec<_>>()
        );

        // Enable ONE declarative rule -> only r1 ON; r2 and command hook stay OFF and persisted.
        let ov_one = store
            .set_plugin_hook_item_enabled(pa.id.clone(), "r1".to_string(), true)
            .await
            .unwrap_or_else(|e| panic!("enable r1: {e}"));
        let item_one = ov_one
            .plugins
            .iter()
            .find(|p| p.id == pa.id)
            .unwrap_or_else(|| panic!("A one"))
            .clone();
        assert!(item_one
            .hook_rule_items
            .iter()
            .any(|h| h.key == "r1" && h.enabled));
        assert!(item_one
            .hook_rule_items
            .iter()
            .any(|h| h.key == "r2" && !h.enabled));
        assert!(item_one.command_hook_items.iter().all(|h| !h.enabled));
        let rows2 = storage
            .plugins()
            .list()
            .await
            .unwrap_or_else(|e| panic!("list rows2: {e}"));
        let ra2 = rows2
            .iter()
            .find(|r| r.id == pa.id)
            .unwrap_or_else(|| panic!("A db row2"))
            .clone();
        assert_eq!(ra2.disabled_hook_ids, vec!["r2".to_string()]);

        // Enable ALL hooks of A -> all enabled and DB disabled lists cleared.
        let ov_on = store
            .set_all_plugin_hooks_enabled(pa.id.clone(), true)
            .await
            .unwrap_or_else(|e| panic!("enable all hooks A: {e}"));
        let item_on = ov_on
            .plugins
            .iter()
            .find(|p| p.id == pa.id)
            .unwrap_or_else(|| panic!("A on"))
            .clone();
        assert!(item_on.hook_rule_items.iter().all(|h| h.enabled));
        assert!(item_on.command_hook_items.iter().all(|h| h.enabled));
        (
            pa.id.clone(),
            "r1".to_string(),
            "r2".to_string(),
            pa.command_hook_items[0].key.clone(),
        )
    };
    let _ = (rule_a1, rule_a2, cmd_a);
    let storage2 = open_disk_retry(&db_dir).await;
    let rows_after = storage2
        .plugins()
        .list()
        .await
        .unwrap_or_else(|e| panic!("reopen list: {e}"));
    let ra_after = rows_after
        .iter()
        .find(|r| r.id == pid_a)
        .unwrap_or_else(|| panic!("A reopened row"))
        .clone();
    assert!(
        ra_after.disabled_hook_ids.is_empty(),
        "reopened DB disabled_hook_ids empty: {:?}",
        ra_after.disabled_hook_ids
    );
    assert!(
        ra_after.disabled_command_hook_keys.is_empty(),
        "reopened DB disabled_command_hook_keys empty"
    );
}
