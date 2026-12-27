//! C15 tests for `.tessari-plugin/marketplace.json` discovery, `market_root` and install.

use std::path::{Path, PathBuf};

use tessari_chat_infrastructure::plugins::{parse_marketplace_str, MarketplaceSource};

use crate::hook_test_support::{open_storage, TempDir};
use crate::plugin_marketplace::{
    add_marketplace, install_marketplace_entry, load_stored, marketplace_items,
    resolve_market_relative, MARKETPLACES_KEY,
};

fn write_text(p: &Path, body: &str) {
    if let Some(parent) = p.parent() {
        std::fs::create_dir_all(parent).unwrap_or_else(|e| panic!("mkdir: {e}"));
    }
    std::fs::write(p, body).unwrap_or_else(|e| panic!("write {}: {e}", p.display()));
}

fn seed_temp_repo(root: &Path) {
    write_text(
        &root.join(".tessari-plugin/plugin.json"),
        r#"{"name":"bgv-ai-agent-framework","version":"2.0.0","description":"bgv local"}"#,
    );
    write_text(
        &root.join(".tessari-plugin/marketplace.json"),
        r#"{"name":"temp-bgv-mkt","owner":{"name":"boogvar"},"metadata":{"description":"temp bgv mkt"},"plugins":[{"name":"bgv-ai-agent-framework","source":".","description":"local plugin","version":"2.0.0"}]}"#,
    );
    write_text(
        &root.join(".claude-plugin/marketplace.json"),
        r#"{"name":"claude-decoy-mkt","owner":{"name":"x"},"plugins":[]}"#,
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tessari_marketplace_dir_and_tessari_file_adds_resolve_repo_root_and_install() {
    let dir = TempDir::new("tessari-mkt-layout");
    let repo = dir.0.join("repo-root");
    seed_temp_repo(&repo);
    let repo_real = repo
        .canonicalize()
        .unwrap_or_else(|e| panic!("canon repo: {e}"));
    let storage = open_storage(&dir.0.join("db")).await;
    let plugins_root = dir.0.join("plugins-home");

    // 1. Adding repo DIRECTORY resolves .tessari-plugin manifest and repo-root market_root.
    add_marketplace(
        &storage.plugins(),
        &storage.settings(),
        &plugins_root,
        repo.to_string_lossy().as_ref(),
    )
    .await
    .unwrap_or_else(|e| panic!("add marketplace dir: {e}"));
    let stored = load_stored(&storage.settings()).await;
    assert_eq!(stored.len(), 1);
    assert_eq!(
        PathBuf::from(&stored[0].market_root),
        repo_real,
        "market_root for directory add must be canonical repo root"
    );
    assert!(stored[0]
        .manifest_path
        .ends_with(".tessari-plugin/marketplace.json"));
    let items = marketplace_items(&storage.settings()).await;
    assert_eq!(items.len(), 1);
    assert_eq!(items[0].entries.len(), 1);
    assert_eq!(items[0].entries[0].name, "bgv-ai-agent-framework");
    assert!(
        items[0].entries[0].supported,
        "entry supported: {:?}",
        items[0].entries[0].unsupported_reason
    );
    let resolved = resolve_market_relative(Path::new(&stored[0].market_root), None, ".")
        .unwrap_or_else(|e| panic!("resolve '.' source: {e}"));
    assert_eq!(resolved, repo_real);

    // Install into temp plugins_root -> looks_like_plugin + parse_plugin_dir succeed on installed copy.
    install_marketplace_entry(
        &storage.plugins(),
        &storage.settings(),
        &plugins_root,
        &stored[0].name,
        "bgv-ai-agent-framework",
    )
    .await
    .unwrap_or_else(|e| panic!("install marketplace entry: {e}"));
    let rows = storage
        .plugins()
        .list()
        .await
        .unwrap_or_else(|e| panic!("plugin list: {e}"));
    let installed = rows
        .iter()
        .find(|r| r.name == "bgv-ai-agent-framework")
        .unwrap_or_else(|| panic!("installed plugin row missing: {rows:?}"));
    let pr_real = plugins_root
        .canonicalize()
        .unwrap_or_else(|e| panic!("canon plugins_root: {e}"));
    assert!(Path::new(&installed.plugin_dir).starts_with(&pr_real));
    assert_ne!(Path::new(&installed.plugin_dir), repo_real);
    let parsed =
        tessari_chat_infrastructure::plugins::parse_plugin_dir(Path::new(&installed.plugin_dir))
            .unwrap_or_else(|e| panic!("parse installed copy: {e}"));
    assert_eq!(parsed.name, "bgv-ai-agent-framework");

    // 2. Adding the manifest FILE inside .tessari-plugin/ must still set market_root to repo root.
    storage
        .settings()
        .set(MARKETPLACES_KEY, &serde_json::json!([]))
        .await
        .unwrap_or_else(|e| panic!("reset stored marketplaces: {e}"));
    let mfile = repo.join(".tessari-plugin/marketplace.json");
    add_marketplace(
        &storage.plugins(),
        &storage.settings(),
        &plugins_root,
        mfile.to_string_lossy().as_ref(),
    )
    .await
    .unwrap_or_else(|e| panic!("add marketplace by file path: {e}"));
    let stored_f = load_stored(&storage.settings()).await;
    assert_eq!(stored_f.len(), 1);
    assert_eq!(
        PathBuf::from(&stored_f[0].market_root),
        repo_real,
        "market_root for .tessari-plugin file add must be parent of .tessari-plugin, not the subfolder"
    );
    let items_f = marketplace_items(&storage.settings()).await;
    assert!(
        items_f[0].entries[0].supported,
        "file-add entry must resolve inside repo root: {:?}",
        items_f[0].entries[0].unsupported_reason
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tessari_marketplace_live_bgv_repo_and_manifest_file_paths_resolve() {
    let fw = Path::new("/opt/work/code/ai-agent-framework");
    let live_file = fw.join(".tessari-plugin/marketplace.json");
    assert!(
        live_file.is_file(),
        "live .tessari-plugin/marketplace.json exists"
    );
    let text =
        std::fs::read_to_string(&live_file).unwrap_or_else(|e| panic!("read live manifest: {e}"));
    assert!(text.is_ascii(), "manifest JSON is ASCII");
    let m = parse_marketplace_str(&text).unwrap_or_else(|e| panic!("parse live manifest: {e}"));
    assert_eq!(m.entries.len(), 1);
    assert_eq!(m.entries[0].name, "bgv-ai-agent-framework");
    assert!(matches!(&m.entries[0].source, MarketplaceSource::Relative(s) if s == "."));
    assert!(m.entries[0].supported);

    let fw_real = fw
        .canonicalize()
        .unwrap_or_else(|e| panic!("canon fw: {e}"));
    let dir = TempDir::new("tessari-mkt-live");
    let storage = open_storage(&dir.0.join("db")).await;
    let plugins_root = dir.0.join("plugins-home");

    add_marketplace(
        &storage.plugins(),
        &storage.settings(),
        &plugins_root,
        fw.to_string_lossy().as_ref(),
    )
    .await
    .unwrap_or_else(|e| panic!("live dir add: {e}"));
    let s1 = load_stored(&storage.settings()).await;
    assert_eq!(PathBuf::from(&s1[0].market_root), fw_real);
    let items1 = marketplace_items(&storage.settings()).await;
    assert_eq!(items1[0].entries[0].name, "bgv-ai-agent-framework");
    assert!(
        items1[0].entries[0].supported,
        "live dir entry supported: {:?}",
        items1[0].entries[0].unsupported_reason
    );
    assert_eq!(
        resolve_market_relative(Path::new(&s1[0].market_root), None, ".")
            .unwrap_or_else(|e| panic!("live resolve dir: {e}")),
        fw_real
    );

    storage
        .settings()
        .set(MARKETPLACES_KEY, &serde_json::json!([]))
        .await
        .unwrap_or_else(|e| panic!("reset live stored: {e}"));
    add_marketplace(
        &storage.plugins(),
        &storage.settings(),
        &plugins_root,
        live_file.to_string_lossy().as_ref(),
    )
    .await
    .unwrap_or_else(|e| panic!("live manifest file add: {e}"));
    let s2 = load_stored(&storage.settings()).await;
    assert_eq!(
        PathBuf::from(&s2[0].market_root),
        fw_real,
        "live file add market_root == repo root"
    );
    let items2 = marketplace_items(&storage.settings()).await;
    assert!(
        items2[0].entries[0].supported,
        "live file entry supported: {:?}",
        items2[0].entries[0].unsupported_reason
    );
}
