//! Lazy media host loader, non-destructive chat gate and catalog builder.

use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};

use tessari_chat_daemons::media::{
    policy_for_system_ram, BackendLoader, CallbackChatMemoryGate, ChatMemoryGate, LoadRequestSpec,
    MediaHostHandle,
};
use tessari_chat_engine::backend::{MediaBackend, MediaModelSession};
use tessari_chat_engine::catalog::{quant_option_from_spec, ModelCatalogRegistry};
use tessari_chat_engine::compute::PrecisionPolicy;
use tessari_chat_engine::device::{cpu_device, metal_device};
use tessari_chat_engine::families::builtin_plugins;
use tessari_chat_engine::fit::{FitInput, FitLevel, OffloadPolicy};
use tessari_chat_engine::memory::{media_fit_verdict, FitReasonCode, MediaFitVerdict};
use tessari_chat_engine::registry::LoadContext;

use tessari_chat_ui::views::media::model::CatalogRow;
use tokio::sync::watch;

use super::record::RecordingBackend;
use super::weights;
use super::BridgeEmitter;

pub(crate) struct HostRuntime {
    pub handle: MediaHostHandle,
    pub shutdown: watch::Sender<bool>,
    pub _worker: tokio::task::JoinHandle<()>,
}

impl Drop for HostRuntime {
    fn drop(&mut self) {
        let _ = self.shutdown.send(true);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct JobTrack {
    pub op_id: u64,
    pub done: u32,
    pub runs: u32,
}

pub(crate) type JobMap =
    std::sync::Arc<std::sync::Mutex<std::collections::BTreeMap<String, JobTrack>>>;

pub(crate) fn non_evicting_gate() -> Arc<dyn ChatMemoryGate> {
    // Non-destructive honest gate: never guesses chat byte sizes and never claims eviction `true`
    // without unloading. Arbiter refuses over-budget loads rather than killing active user chats.
    Arc::new(CallbackChatMemoryGate::new(
        || Box::pin(async { Ok(Vec::new()) }),
        |_id| Box::pin(async { Ok(false) }),
        || Box::pin(async { Ok(false) }),
    ))
}

pub(crate) fn make_loader(
    gallery_root: PathBuf,
    models_root: Arc<RwLock<PathBuf>>,
    emit: BridgeEmitter,
    jobs: JobMap,
) -> BackendLoader {
    Arc::new(move |spec: LoadRequestSpec| {
        let gallery_root = gallery_root.clone();
        let models_root = Arc::clone(&models_root);
        let emit = emit.clone();
        let jobs = Arc::clone(&jobs);
        Box::pin(async move {
            let task = tokio::task::spawn_blocking(move || {
                let plugin = builtin_plugins()
                    .into_iter()
                    .find(|p| p.descriptor().family_id == spec.family_id)
                    .ok_or_else(|| {
                        tessari_chat_daemons::Error::backend(format!(
                            "No built-in plugin for family '{}'",
                            spec.family_id.as_str()
                        ))
                    })?;
                let root = models_root.read().map(|g| g.clone()).unwrap_or_default();
                let files =
                    weights::resolve_files_for_load(plugin.descriptor(), &spec.files, &root)
                        .map_err(tessari_chat_daemons::Error::backend)?;
                let device = metal_device(0).unwrap_or_else(|_| cpu_device());
                let ctx = LoadContext {
                    device,
                    precision: PrecisionPolicy::bf16(),
                    budget: None,
                };
                let instance = plugin.load(&files, &ctx).map_err(|e| {
                    tessari_chat_daemons::Error::backend(format!(
                        "Failed to load {} weights: {e}",
                        spec.label
                    ))
                })?;
                let session =
                    MediaModelSession::new(spec.model_id.clone(), spec.modality, instance)
                        .map_err(|e| {
                            tessari_chat_daemons::Error::backend(format!(
                                "session init failed: {e}"
                            ))
                        })?;
                let quant_label = files
                    .first()
                    .and_then(|f| f.path.file_name())
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_else(|| spec.label.clone());
                Ok(Box::new(RecordingBackend::new(
                    Box::new(session),
                    gallery_root,
                    spec.label.clone(),
                    quant_label,
                    emit,
                    jobs,
                )) as Box<dyn MediaBackend + Send>)
            });
            task.await.map_err(|e| {
                tessari_chat_daemons::Error::backend(format!("media load task failed: {e}"))
            })?
        })
    })
}

fn verdict_or_unknown(bytes: u64, budget: u64) -> MediaFitVerdict {
    media_fit_verdict(&FitInput {
        transformer_bytes: bytes,
        vae_bytes: 0,
        text_encoder_bytes: 0,
        te_on_cpu: false,
        width: 1024,
        height: 1024,
        gpu_pool_bytes: Some(budget),
        gpu_hard_ceiling: false,
        unified_memory: true,
        system_ram_bytes: Some(budget.saturating_add(2_288_490_189)),
    })
    .unwrap_or(MediaFitVerdict {
        level: FitLevel::Maybe,
        reason_code: FitReasonCode::UnknownPool,
        required_bytes: bytes,
        budget_bytes: budget,
        policy: OffloadPolicy::GroupOffload,
        explanation: "Fit estimate unavailable for this row".to_string(),
    })
}

pub(crate) fn build_catalog(models_root: &Path) -> Vec<CatalogRow> {
    let reg = match ModelCatalogRegistry::builtin() {
        Ok(r) => r,
        Err(_) => return Vec::new(),
    };
    let policy = policy_for_system_ram();
    reg.descriptors()
        .into_iter()
        .map(|d| {
            let quants: Vec<_> = d.quants.iter().map(quant_option_from_spec).collect();
            let q_bytes = quants.first().map(|q| q.bytes).unwrap_or(0);
            let local_paths = weights::local_paths_for_family(models_root, &d.family_id);
            let installed_locally = !local_paths.is_empty();
            CatalogRow {
                fit: verdict_or_unknown(q_bytes, policy.coexist_budget_bytes),
                descriptor: d,
                quants,
                quant_idx: 0,
                installed_locally,
                local_paths,
                host_loadable: true,
            }
        })
        .collect()
}
