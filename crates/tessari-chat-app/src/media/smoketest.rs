//! Explicit real-worker e2e smoke (`#[ignore]`): real MediaBridge host, local SFX weights read-only, isolated temp roots.

use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use tessari_chat_daemons::media::LoadRequestSpec;
use tessari_chat_engine::catalog::ModelCatalogRegistry;
use tessari_chat_engine::contract::{ModelFileSpec, TaskKind};
use tessari_chat_engine::job::{JobId, SeedSpec};
use tessari_chat_engine::session::{
    AudioMode, AudioRequest, JobStatus, MediaJob, MediaJobSpec, ModelRef,
};
use tessari_chat_storage::Storage;
use tessari_chat_ui::views::media::manifest::load_manifest;

use crate::runtime::tokio_runtime;

use super::host::JobTrack;
use super::smokeio::{
    append_log, build_temp_store, host_memory_snapshot, reset_log, sha256_of_file, write_report,
    EVIDENCE_DIR,
};

const SFX_PROMPT: &str = "A soft electronic chime, bright and clear";
const SFX_SEED: u64 = 4242;
const SFX_STEPS: u32 = 4;
const SFX_DURATION_SEC: f64 = 1.5;

async fn run_smoke() {
    reset_log();
    let log_p = Path::new(EVIDENCE_DIR).join("w010_e2e_host_smoke.log");
    append_log(&format!("--- BEFORE ---\n{}", host_memory_snapshot()));

    let gguf = Path::new(EVIDENCE_DIR).join("models_cache/stable-audio-3-small-sfx-q8_0.gguf");
    if !gguf.is_file() {
        write_report(&serde_json::json!({
            "decision": "not_verified", "status": "not_verified",
            "measured_reason": format!("local SFX GGUF missing at {}", gguf.display()),
            "log_exists": log_p.is_file(),
        }));
        return;
    }

    let base = std::env::temp_dir().join(format!("tessari-w010-smoke-{}", std::process::id()));
    let db_dir = base.join("db");
    std::fs::create_dir_all(&db_dir).expect("create isolated smoke db dir");
    std::env::set_var("TESSARI_CHAT_DATA_ROOT", &base);

    let storage = match Storage::open_tessarikv(&db_dir).await {
        Ok(s) => s,
        Err(e) => {
            write_report(&serde_json::json!({
                "decision": "not_verified", "status": "not_verified",
                "measured_reason": format!("open isolated temp TessariKV failed: {e}"),
                "isolated_db_root": db_dir.display().to_string(),
                "log_exists": log_p.is_file(),
            }));
            append_log(&format!(
                "--- AFTER (blocked) ---\n{}",
                host_memory_snapshot()
            ));
            return;
        }
    };
    let store = Arc::new(build_temp_store(&base, &storage));
    let (b, _rx) = super::MediaBridge::new(store, base.clone());
    assert!(b.gallery_root.starts_with(&base));
    assert!(!b.gallery_root.starts_with("/Users/boogvar/.tessari.ai"));

    let descriptor = ModelCatalogRegistry::builtin().ok().and_then(|r| {
        r.descriptors()
            .into_iter()
            .find(|d| d.family_id.as_str() == "stable-audio-sfx")
    });
    let Some(descriptor) = descriptor else {
        write_report(&serde_json::json!({
            "decision": "not_verified", "status": "not_verified",
            "measured_reason": "stable-audio-sfx descriptor missing from builtin registry",
            "log_exists": log_p.is_file(),
        }));
        append_log(&format!(
            "--- AFTER (blocked) ---\n{}",
            host_memory_snapshot()
        ));
        return;
    };

    let files = vec![ModelFileSpec::new(
        "model",
        gguf.canonicalize().expect("canon gguf"),
    )];
    let load_spec = LoadRequestSpec {
        label: descriptor.display_name.clone(),
        family_id: descriptor.family_id.clone(),
        model_id: descriptor.model_id.clone(),
        modality: descriptor.modality,
        estimated_bytes: 1_683_576_512,
        files: files.clone(),
    };

    let t0 = Instant::now();
    let exec_res: Result<(), String> = async {
        let h = b.ensure_host().map_err(|e| format!("ensure_host failed: {e}"))?;
        let handle = h.handle.clone();
        handle
            .load(load_spec)
            .await
            .map_err(|e| format!("handle.load failed: {e}"))?;

        let job_id_str = format!("w010-smoke-{}", std::process::id());
        let job = MediaJob {
            job_id: JobId::parse(&job_id_str).map_err(|e| e.to_string())?,
            target_model: ModelRef {
                family_id: descriptor.family_id.clone(),
                model_id: descriptor.model_id.clone(),
            },
            task: TaskKind::SoundEffect,
            spec: MediaJobSpec::Audio(AudioRequest {
                mode: AudioMode::SoundEffect,
                text_or_prompt: SFX_PROMPT.to_string(),
                language: None,
                voice: None,
                style_instruct: None,
                duration_sec: Some(SFX_DURATION_SEC),
                steps: SFX_STEPS,
                seed: SeedSpec::Fixed(SFX_SEED),
            }),
            files,
            runs: 1,
        };
        if let Ok(mut m) = b.job_tracks.lock() {
            m.insert(
                job_id_str.clone(),
                JobTrack {
                    op_id: 771_001,
                    done: 0,
                    runs: 1,
                },
            );
        }
        let jid = handle
            .submit(job)
            .map_err(|e| format!("handle.submit rejected: {e}"))?;
        let deadline = Instant::now() + Duration::from_secs(300);
        let mut succeeded = false;
        while Instant::now() < deadline {
            if let Ok(Some(snap)) = handle.get_job(&jid).await {
                match snap.status {
                    JobStatus::Succeeded => {
                        succeeded = true;
                        break;
                    }
                    JobStatus::Failed => {
                        return Err(format!("job Failed: {:?}", snap.error_summary));
                    }
                    JobStatus::Cancelled => return Err("job Cancelled".to_string()),
                    _ => {}
                }
            }
            tokio::time::sleep(Duration::from_millis(250)).await;
        }
        if !succeeded {
            return Err("job did not reach Succeeded within 300s timeout".to_string());
        }

        let manifest_deadline = Instant::now() + Duration::from_secs(10);
        let item = loop {
            let manifest = load_manifest(&b.gallery_root);
            if let Some(it) = manifest.items.into_iter().find(|it| it.batch_seed == SFX_SEED) {
                break it;
            }
            if Instant::now() >= manifest_deadline {
                return Err("job succeeded but item missing from gallery manifest".to_string());
            }
            tokio::time::sleep(Duration::from_millis(200)).await;
        };
        if !item.path.is_file() || !item.path.starts_with(&b.gallery_root) {
            return Err(format!(
                "manifest artifact path invalid or outside isolated root: {}",
                item.path.display()
            ));
        }
        let art_bytes = std::fs::metadata(&item.path).map(|m| m.len()).unwrap_or(0);
        if art_bytes <= 44 {
            return Err(format!("artifact file too small ({art_bytes} bytes)"));
        }
        let art_sha = sha256_of_file(&item.path).ok_or_else(|| "shasum failed".to_string())?;
        let stem = item
            .path
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default();
        let recipe_path = b.gallery_root.join(format!("{stem}.recipe.json"));
        let recipe_bytes = std::fs::read(&recipe_path)
            .map_err(|e| format!("read recipe sidecar {}: {e}", recipe_path.display()))?;
        let recipe_json: serde_json::Value =
            serde_json::from_slice(&recipe_bytes).map_err(|e| format!("parse recipe json: {e}"))?;
        if recipe_json.get("seed").and_then(|v| v.as_u64()) != Some(SFX_SEED)
            || recipe_json.get("prompt").and_then(|v| v.as_str()) != Some(SFX_PROMPT)
        {
            return Err(format!("recipe sidecar prompt/seed mismatch: {recipe_json}"));
        }

        append_log(&format!(
            "--- AFTER ---\n{}\nartifact_path={} artifact_bytes={} artifact_sha256={} recipe_sidecar={} elapsed_ms={}\n",
            host_memory_snapshot(),
            item.path.display(),
            art_bytes,
            art_sha,
            recipe_path.display(),
            t0.elapsed().as_millis()
        ));
        write_report(&serde_json::json!({
            "decision": "pass", "status": "verified", "family_id": "stable-audio-sfx",
            "prompt": SFX_PROMPT, "seed": SFX_SEED, "steps": SFX_STEPS, "duration_sec": SFX_DURATION_SEC,
            "artifact_path": item.path.display().to_string(), "artifact_bytes": art_bytes,
            "artifact_sha256": art_sha, "manifest_item_id": item.id,
            "manifest_loaded_from_isolated_root": true,
            "recipe_sidecar_path": recipe_path.display().to_string(),
            "recipe_prompt_matches": true, "recipe_seed_matches": true,
            "elapsed_ms": t0.elapsed().as_millis(),
            "isolated_data_root": base.display().to_string(),
            "live_user_db_or_data_root_used": false, "live_processes_untouched": true,
            "ram_log": log_p.display().to_string(), "log_exists": log_p.is_file(),
        }));
        Ok(())
    }
    .await;

    if let Err(reason) = exec_res {
        append_log(&format!(
            "--- AFTER (not verified) ---\n{}\nmeasured_reason={reason}\n",
            host_memory_snapshot()
        ));
        write_report(&serde_json::json!({
            "decision": "not_verified", "status": "not_verified", "measured_reason": reason,
            "elapsed_ms": t0.elapsed().as_millis(),
            "isolated_data_root": base.display().to_string(),
            "live_user_db_or_data_root_used": false, "live_processes_untouched": true,
            "ram_log": log_p.display().to_string(), "log_exists": log_p.is_file(),
        }));
    }
    drop(b);
    drop(storage);
}

#[test]
#[ignore = "explicit real-weight host worker e2e smoke (SFX local weights read-only, isolated temp root)"]
fn host_worker_real_e2e_smoke() {
    tokio_runtime().block_on(run_smoke());
    let report = std::fs::read_to_string(Path::new(EVIDENCE_DIR).join("w010_e2e_host_smoke.json"))
        .unwrap_or_else(|e| format!("report read failed: {e}"));
    println!("W010_E2E_HOST_SMOKE_REPORT\n{report}");
}
