//! Media Studio runtime bridge in `app` (owns media host worker, chat compose, storage and OS adapters).

pub mod compose;
pub mod download;
pub mod effects;
pub mod exports;
pub mod host;
pub mod player;
pub mod recipe;
pub mod record;
#[cfg(test)]
mod sectiontests;
#[cfg(test)]
mod smokeio;
#[cfg(test)]
mod smoketest;
pub mod watch;
pub mod weights;

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex, OnceLock, RwLock, Weak};

use futures::channel::{mpsc, oneshot};
use futures::StreamExt;
use gpui::{App, Entity};
use tessari_chat_daemons::media::policy_for_system_ram;
use tessari_chat_ui::views::media::effects::MediaEffect;
use tessari_chat_ui::views::media::manifest::{load_manifest, GalleryItem};
use tessari_chat_ui::views::media::messages::MediaMsg;
use tessari_chat_ui::views::media::ports::{MediaEventSink, MediaRuntimePort};
use tessari_chat_ui::views::media::store::{load_settings, StudioPersistedSettings};
use tessari_chat_ui::views::RootView;

use crate::runtime::tokio_runtime;
use crate::store::StorageStore;
use player::AudioPlayback;

pub(crate) use host::JobMap;

#[derive(Clone)]
pub(crate) struct BridgeEmitter {
    tx: Arc<Mutex<mpsc::Sender<MediaMsg>>>,
}

impl BridgeEmitter {
    pub(crate) fn send(&self, msg: MediaMsg) {
        if let Ok(mut g) = self.tx.lock() {
            if let Err(e) = g.try_send(msg) {
                if e.is_full() {
                    tracing::warn!(
                        "media bridge UI channel full (bounded 256); non-blocking send dropped"
                    );
                }
            }
        }
    }
}

pub struct MediaBridge {
    pub(crate) store: Arc<StorageStore>,
    pub(crate) gallery_root: PathBuf,
    pub(crate) settings_path: PathBuf,
    pub(crate) models_root: Arc<RwLock<PathBuf>>,
    pub(crate) player: Arc<dyn AudioPlayback>,
    pub(crate) emit: BridgeEmitter,
    pub(crate) host: OnceLock<host::HostRuntime>,
    pub(crate) host_tx: tokio::sync::mpsc::Sender<watch::HostCmd>,
    pub(crate) compose_cancel: Arc<Mutex<BTreeMap<u64, Arc<AtomicBool>>>>,
    pub(crate) download_cancel: Arc<Mutex<Arc<AtomicBool>>>,
    pub(crate) job_tracks: JobMap,
    self_weak: OnceLock<Weak<MediaBridge>>,
    _consumer_task: OnceLock<tokio::task::JoinHandle<()>>,
}

impl MediaBridge {
    pub fn new(
        store: Arc<StorageStore>,
        data_root: PathBuf,
    ) -> (Arc<Self>, mpsc::Receiver<MediaMsg>) {
        Self::with_player(store, data_root, Arc::new(player::AfplayPlayer::default()))
    }

    pub(crate) fn with_player(
        store: Arc<StorageStore>,
        data_root: PathBuf,
        player: Arc<dyn AudioPlayback>,
    ) -> (Arc<Self>, mpsc::Receiver<MediaMsg>) {
        let (tx, rx) = mpsc::channel::<MediaMsg>(256);
        let emit = BridgeEmitter {
            tx: Arc::new(Mutex::new(tx)),
        };
        let mr = store.media_models_root();
        let (host_tx, host_rx) = tokio::sync::mpsc::channel::<watch::HostCmd>(64);
        let bridge = Arc::new(Self {
            store,
            gallery_root: data_root.join("media-gallery"),
            settings_path: data_root.join("media-studio-settings.json"),
            models_root: Arc::new(RwLock::new(mr)),
            player,
            emit,
            host: OnceLock::new(),
            host_tx,
            compose_cancel: Arc::new(Mutex::new(BTreeMap::new())),
            download_cancel: Arc::new(Mutex::new(Arc::new(AtomicBool::new(false)))),
            job_tracks: Arc::new(Mutex::new(BTreeMap::new())),
            self_weak: OnceLock::new(),
            _consumer_task: OnceLock::new(),
        });
        let _ = bridge.self_weak.set(Arc::downgrade(&bridge));
        let weak = Arc::downgrade(&bridge);
        let task = tokio_runtime().spawn(watch::run_host_consumer(host_rx, weak));
        let _ = bridge._consumer_task.set(task);
        (bridge, rx)
    }

    pub(crate) fn models_root_path(&self) -> PathBuf {
        self.models_root
            .read()
            .map(|g| g.clone())
            .unwrap_or_default()
    }

    pub(crate) fn ensure_host(&self) -> Result<&host::HostRuntime, String> {
        if let Some(h) = self.host.get() {
            return Ok(h);
        }
        // `spawn_media_host` calls `tokio::spawn` internally; `enter` binds it to the app runtime.
        let _enter = tokio_runtime().enter();
        Ok(self.host.get_or_init(|| {
            let loader = host::make_loader(
                self.gallery_root.clone(),
                Arc::clone(&self.models_root),
                self.emit.clone(),
                Arc::clone(&self.job_tracks),
            );
            let policy = policy_for_system_ram();
            let cap = policy.queue_capacity;
            let gate = host::non_evicting_gate();
            let (handle, shutdown, wh) =
                tessari_chat_daemons::media::spawn_media_host(loader, policy, cap, gate);
            host::HostRuntime {
                handle,
                shutdown,
                _worker: wh,
            }
        }))
    }

    fn arc_self(&self) -> Option<Arc<Self>> {
        self.self_weak.get().and_then(Weak::upgrade)
    }
}

impl MediaRuntimePort for MediaBridge {
    fn execute(&self, effect: MediaEffect, _sink: MediaEventSink) {
        if let Some(arc_self) = self.arc_self() {
            effects::execute(&arc_self, effect);
        } else {
            self.emit.send(MediaMsg::EffectNotice(
                "Media runtime self reference unavailable".to_string(),
            ));
        }
    }

    fn persist_settings(&self, settings: StudioPersistedSettings) {
        if let Some(arc_self) = self.arc_self() {
            effects::persist_settings_async(&arc_self, &settings);
        }
    }

    fn sync_gallery_flags(&self, items: &[GalleryItem]) {
        if let Some(arc_self) = self.arc_self() {
            exports::sync_flags(&arc_self, items);
        }
    }
}

pub fn attach_media_bridge(
    view: &Entity<RootView>,
    store: Arc<StorageStore>,
    app_base: PathBuf,
    cx: &mut App,
) {
    let (port, mut evt_rx) = MediaBridge::new(store, app_base);
    let (stx, srx) = oneshot::channel::<StudioPersistedSettings>();
    let spath = port.settings_path.clone();
    tokio_runtime().spawn(async move {
        let settings = tokio::task::spawn_blocking(move || load_settings(&spath).settings)
            .await
            .unwrap_or_default();
        let _ = stx.send(settings);
    });

    let port_for_cat = Arc::clone(&port);
    let mr = port.models_root_path();
    let gallery_root = port.gallery_root.clone();
    tokio_runtime().spawn(async move {
        if let Ok(rows) = tokio::task::spawn_blocking(move || host::build_catalog(&mr)).await {
            port_for_cat.emit.send(MediaMsg::CatalogLoaded { rows });
        }
        let items = tokio::task::spawn_blocking(move || load_manifest(&gallery_root).items)
            .await
            .unwrap_or_default();
        port_for_cat.emit.send(MediaMsg::GalleryLoaded(items));
    });

    let task = view.update(cx, |v, cx| {
        v.attach_media_runtime(port, cx);
        cx.spawn(async move |weak, cx| {
            if let Ok(st) = srx.await {
                let _ = weak.update(&mut *cx, |v, cx| v.restore_media_settings(st, cx));
            }
            while let Some(msg) = evt_rx.next().await {
                if weak
                    .update(&mut *cx, |v, cx| v.apply_media_async(msg, cx))
                    .is_err()
                {
                    break;
                }
            }
        })
    });
    task.detach();
}
