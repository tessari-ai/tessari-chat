//! IO helpers for the explicit host e2e smoke (memory logs, hashing, temp store, report write).

use std::path::{Path, PathBuf};
use std::sync::Arc;

use futures::stream::{self, BoxStream};
use tessari_chat_core::engines::{ChatRequest, Engine, EngineEvent};
use tessari_chat_storage::Storage;
use tessari_chat_types::EngineId;

use crate::store::{StorageServices, StorageStore};

pub(super) const EVIDENCE_DIR: &str =
    "/opt/work/code/tessari-ai/.bgv/projects/tessari-chat/reports/goal-021-evidence";

struct NoopEngine;

impl Engine for NoopEngine {
    fn stream_chat(
        &self,
        _request: ChatRequest,
    ) -> BoxStream<'_, tessari_chat_core::Result<EngineEvent>> {
        Box::pin(stream::iter(vec![Ok(EngineEvent::Done)]))
    }
    fn context_window(&self) -> Option<u64> {
        Some(4096)
    }
}

pub(super) fn host_memory_snapshot() -> String {
    let vm = std::process::Command::new("vm_stat")
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
        .unwrap_or_else(|e| format!("vm_stat unavailable: {e}"));
    let mut rows: Vec<(u64, String)> = Vec::new();
    if let Ok(out) = std::process::Command::new("ps")
        .args(["-Ao", "pid,rss,comm"])
        .output()
    {
        for line in String::from_utf8_lossy(&out.stdout).lines().skip(1) {
            let rss: u64 = line
                .split_whitespace()
                .nth(1)
                .and_then(|v| v.parse::<u64>().ok())
                .unwrap_or(0);
            rows.push((rss, line.to_string()));
        }
    }
    rows.sort_by_key(|a| std::cmp::Reverse(a.0));
    let top: Vec<String> = rows.into_iter().take(15).map(|(_, l)| l).collect();
    format!(
        "=== vm_stat ===\n{vm}\n=== ps top 15 RSS (KB) ===\n{}\n",
        top.join("\n")
    )
}

pub(super) fn reset_log() {
    let p = Path::new(EVIDENCE_DIR).join("w010_e2e_host_smoke.log");
    let _ = std::fs::write(p, b"=== W010-C host_worker_real_e2e_smoke ===\n");
}

pub(super) fn append_log(text: &str) {
    let p = Path::new(EVIDENCE_DIR).join("w010_e2e_host_smoke.log");
    if let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(p)
    {
        use std::io::Write;
        let _ = f.write_all(text.as_bytes());
        let _ = f.sync_all();
    }
}

pub(super) fn sha256_of_file(path: &Path) -> Option<String> {
    let out = std::process::Command::new("/usr/bin/shasum")
        .arg("-a")
        .arg("256")
        .arg(path)
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    String::from_utf8_lossy(&out.stdout)
        .split_whitespace()
        .next()
        .map(str::to_string)
}

pub(super) fn write_report(value: &serde_json::Value) -> PathBuf {
    let p = Path::new(EVIDENCE_DIR).join("w010_e2e_host_smoke.json");
    if let Ok(bytes) = serde_json::to_vec_pretty(value) {
        if let Ok(mut f) = std::fs::File::create(&p) {
            use std::io::Write;
            let _ = f.write_all(&bytes);
            let _ = f.write_all(b"\n");
            let _ = f.sync_all();
        }
    }
    p
}

pub(super) fn build_temp_store(base: &Path, storage: &Storage) -> StorageStore {
    let services = StorageServices {
        chats: storage.chats(),
        skills: storage.skills(),
        engines: storage.engines(),
        model_settings: storage.model_settings(),
        settings: storage.settings(),
        mcp_servers: storage.mcp_servers(),
        cloud_providers: storage.cloud_providers(),
    };
    StorageStore::new(
        services,
        base.join("engines"),
        vec![("installed", base.join("skills"))],
        Arc::new(NoopEngine),
        EngineId::new("fake"),
        "fake".to_string(),
        tessari_chat_infrastructure::models_discovery::ModelDiscovery::default(),
    )
}
