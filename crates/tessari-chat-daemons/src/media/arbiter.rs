//! Serialised cross-engine GPU/unified-memory arbiter with coexist budget fit checks.

use std::sync::{Arc, Mutex as StdMutex};

use tessari_chat_engine::fit::{FitInput, FitLevel};
use tessari_chat_engine::memory::{media_fit_verdict, MediaFitVerdict};
use tokio::sync::Mutex;

use crate::{Error, Result};

use super::gate::{ChatMemoryGate, GateFuture};
use super::memory_policy::{can_evict_session, eviction_plan, EvictPolicy, MemoryPolicy};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MediaSessionClass {
    HeavyDiffusion,
    SmallAudio,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResidentMedia {
    pub model_id: String,
    pub bytes: u64,
    pub class: MediaSessionClass,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ArbiterEvent {
    EvictedChat { id: String, actually_evicted: bool },
    EvictedVoice { actually_evicted: bool },
    UnloadedPriorMedia { model_id: String },
    UnloadedMediaForChat { chat_bytes: u64 },
}

#[derive(Clone, Debug)]
pub struct AcquireOutcome {
    pub allowed: bool,
    pub verdict: MediaFitVerdict,
    pub evicted_chat_ids: Vec<String>,
    pub evicted_voice: bool,
}

pub struct MediaArbiter {
    pub arb_lock: Mutex<()>,
    pub gate: Arc<dyn ChatMemoryGate>,
    pub policy: MemoryPolicy,
    pub resident: Mutex<Vec<ResidentMedia>>,
    pub events: Arc<StdMutex<Vec<ArbiterEvent>>>,
    pub media_unloader: Arc<dyn Fn() -> GateFuture<'static, Result<bool>> + Send + Sync>,
}

impl MediaArbiter {
    pub fn new(
        gate: Arc<dyn ChatMemoryGate>,
        policy: MemoryPolicy,
        media_unloader: Arc<dyn Fn() -> GateFuture<'static, Result<bool>> + Send + Sync>,
    ) -> Self {
        Self {
            arb_lock: Mutex::new(()),
            gate,
            policy,
            resident: Mutex::new(Vec::new()),
            events: Arc::new(StdMutex::new(Vec::new())),
            media_unloader,
        }
    }

    pub fn events(&self) -> Vec<ArbiterEvent> {
        self.events.lock().map(|g| g.clone()).unwrap_or_default()
    }

    fn push_event(&self, ev: ArbiterEvent) {
        let mut g = self.events.lock().unwrap_or_else(|p| p.into_inner());
        g.push(ev);
    }

    fn verdict_for(&self, required_bytes: u64) -> Result<MediaFitVerdict> {
        media_fit_verdict(&FitInput {
            transformer_bytes: required_bytes,
            vae_bytes: 0,
            text_encoder_bytes: 0,
            te_on_cpu: false,
            width: 0,
            height: 0,
            gpu_pool_bytes: Some(self.policy.coexist_budget_bytes),
            gpu_hard_ceiling: false,
            unified_memory: true,
            system_ram_bytes: None,
        })
        .map_err(|e| Error::backend(e.to_string()))
    }

    pub async fn acquire_gpu(
        &self,
        model_id: &str,
        class: MediaSessionClass,
        required_bytes: u64,
        policy: EvictPolicy,
    ) -> Result<AcquireOutcome> {
        let _guard = self.arb_lock.lock().await;
        let sessions = self.gate.resident_chat_sessions().await?;
        let voice_loaded = sessions.iter().any(|s| s.is_voice);
        let plan = eviction_plan(
            required_bytes,
            policy,
            &sessions,
            voice_loaded,
            self.policy.keep_voice,
            self.policy.coexist_budget_bytes,
        );
        let mut evicted_chat_ids = Vec::new();
        for id in &plan.chat_ids {
            let allowed = sessions
                .iter()
                .find(|s| &s.id == id)
                .is_some_and(can_evict_session);
            if !allowed {
                continue;
            }
            let removed = self.gate.evict_chat_session(id).await?;
            self.push_event(ArbiterEvent::EvictedChat {
                id: id.clone(),
                actually_evicted: removed,
            });
            if removed {
                evicted_chat_ids.push(id.clone());
            }
        }
        let mut evicted_voice = false;
        if plan.evict_voice {
            evicted_voice = self.gate.evict_voice().await?;
            self.push_event(ArbiterEvent::EvictedVoice {
                actually_evicted: evicted_voice,
            });
        }

        // One resident per class policy: if a different model of same class is resident, unload prior first.
        let prior_same_class: Option<String> = {
            let res = self.resident.lock().await;
            res.iter()
                .find(|r| r.class == class && r.model_id != model_id)
                .map(|r| r.model_id.clone())
        };
        if let Some(prior_id) = prior_same_class {
            let unloaded = (self.media_unloader)().await?;
            self.push_event(ArbiterEvent::UnloadedPriorMedia { model_id: prior_id });
            if unloaded {
                let mut res = self.resident.lock().await;
                res.retain(|r| r.class != class);
            }
        }

        let verdict = self.verdict_for(required_bytes)?;
        let allowed = verdict.level != FitLevel::No && plan.fits_after;
        if allowed {
            let mut res = self.resident.lock().await;
            res.retain(|r| !(r.class == class && r.model_id == model_id));
            res.push(ResidentMedia {
                model_id: model_id.to_string(),
                bytes: required_bytes,
                class,
            });
        }
        Ok(AcquireOutcome {
            allowed,
            verdict,
            evicted_chat_ids,
            evicted_voice,
        })
    }

    pub async fn release_gpu_for_chat(&self, chat_model_bytes: u64) -> Result<bool> {
        let _guard = self.arb_lock.lock().await;
        let media_bytes = self
            .resident
            .lock()
            .await
            .iter()
            .map(|r| r.bytes)
            .fold(0_u64, |acc, b| acc.saturating_add(b));
        if media_bytes == 0 {
            return Ok(false);
        }
        let total_with_reserve = chat_model_bytes
            .saturating_add(media_bytes)
            .saturating_add(self.policy.unified_reserve_bytes);
        if total_with_reserve > self.policy.coexist_budget_bytes {
            let unloaded = (self.media_unloader)().await?;
            if unloaded {
                self.resident.lock().await.clear();
                self.push_event(ArbiterEvent::UnloadedMediaForChat {
                    chat_bytes: chat_model_bytes,
                });
            }
            Ok(unloaded)
        } else {
            Ok(false)
        }
    }

    pub async fn note_media_loaded(&self, entry: ResidentMedia) -> Result<()> {
        let mut res = self.resident.lock().await;
        res.retain(|r| r.class != entry.class);
        res.push(entry);
        Ok(())
    }

    pub async fn note_media_unloaded(&self) -> Result<()> {
        self.resident.lock().await.clear();
        Ok(())
    }

    pub async fn resident_media_bytes(&self) -> u64 {
        self.resident.lock().await.iter().map(|r| r.bytes).sum()
    }
}
