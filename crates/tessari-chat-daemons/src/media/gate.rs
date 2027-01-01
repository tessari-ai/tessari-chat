//! Chat memory gate port, callback adapter and adapter over real `core::engines::Engine` handles.

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

use tessari_chat_core::engines::Engine;
use tokio::sync::RwLock;

use crate::Result;

use super::memory_policy::{can_evict_session, ChatSessionInfo};

pub type GateFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// Async port used by the GPU arbiter to inspect and evict chat or voice sessions.
pub trait ChatMemoryGate: Send + Sync {
    fn resident_chat_sessions(&self) -> GateFuture<'_, Result<Vec<ChatSessionInfo>>>;
    fn evict_chat_session(&self, id: &str) -> GateFuture<'_, Result<bool>>;
    fn evict_voice(&self) -> GateFuture<'_, Result<bool>>;
}

type ListFn = dyn Fn() -> GateFuture<'static, Result<Vec<ChatSessionInfo>>> + Send + Sync;
type EvictFn = dyn for<'a> Fn(&'a str) -> GateFuture<'static, Result<bool>> + Send + Sync;
type VoiceFn = dyn Fn() -> GateFuture<'static, Result<bool>> + Send + Sync;

/// Closure-backed adapter so composition root wires real chat unload functions without crate cycles.
pub struct CallbackChatMemoryGate {
    list: Arc<ListFn>,
    evict: Arc<EvictFn>,
    voice: Arc<VoiceFn>,
}

impl CallbackChatMemoryGate {
    pub fn new<L, E, V>(list: L, evict: E, voice: V) -> Self
    where
        L: Fn() -> GateFuture<'static, Result<Vec<ChatSessionInfo>>> + Send + Sync + 'static,
        E: for<'a> Fn(&'a str) -> GateFuture<'static, Result<bool>> + Send + Sync + 'static,
        V: Fn() -> GateFuture<'static, Result<bool>> + Send + Sync + 'static,
    {
        Self {
            list: Arc::new(list),
            evict: Arc::new(evict),
            voice: Arc::new(voice),
        }
    }
}

impl ChatMemoryGate for CallbackChatMemoryGate {
    fn resident_chat_sessions(&self) -> GateFuture<'_, Result<Vec<ChatSessionInfo>>> {
        (self.list)()
    }

    fn evict_chat_session(&self, id: &str) -> GateFuture<'_, Result<bool>> {
        (self.evict)(id)
    }

    fn evict_voice(&self) -> GateFuture<'_, Result<bool>> {
        (self.voice)()
    }
}

/// Entry pairing residency metadata with a real chat `Engine` handle.
pub struct ManagedChatEngineSlot {
    pub info: ChatSessionInfo,
    pub engine: Arc<dyn Engine>,
}

/// Concrete adapter over real chat `Engine` handles (`engine.shutdown().await` evicts).
pub struct EngineHandleMemoryGate {
    slots: RwLock<Vec<ManagedChatEngineSlot>>,
}

impl EngineHandleMemoryGate {
    pub fn new(slots: Vec<ManagedChatEngineSlot>) -> Self {
        Self {
            slots: RwLock::new(slots),
        }
    }

    pub async fn len(&self) -> usize {
        self.slots.read().await.len()
    }

    pub async fn is_empty(&self) -> bool {
        self.slots.read().await.is_empty()
    }
}

impl ChatMemoryGate for EngineHandleMemoryGate {
    fn resident_chat_sessions(&self) -> GateFuture<'_, Result<Vec<ChatSessionInfo>>> {
        Box::pin(async move {
            Ok(self
                .slots
                .read()
                .await
                .iter()
                .map(|s| s.info.clone())
                .collect())
        })
    }

    fn evict_chat_session(&self, id: &str) -> GateFuture<'_, Result<bool>> {
        let id_owned = id.to_string();
        Box::pin(async move {
            let slot_opt = {
                let mut guard = self.slots.write().await;
                let pos = guard
                    .iter()
                    .position(|s| s.info.id == id_owned && can_evict_session(&s.info));
                pos.map(|p| guard.remove(p))
            };
            match slot_opt {
                Some(slot) => {
                    slot.engine.shutdown().await;
                    Ok(true)
                }
                None => Ok(false),
            }
        })
    }

    fn evict_voice(&self) -> GateFuture<'_, Result<bool>> {
        Box::pin(async move {
            let slot_opt = {
                let mut guard = self.slots.write().await;
                let pos = guard
                    .iter()
                    .position(|s| s.info.is_voice && !s.info.embedding);
                pos.map(|p| guard.remove(p))
            };
            match slot_opt {
                Some(slot) => {
                    slot.engine.shutdown().await;
                    Ok(true)
                }
                None => Ok(false),
            }
        })
    }
}
