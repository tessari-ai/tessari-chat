//! `RootView` bridge between pure Media Studio `update` and external effect ports/platform APIs.

use std::sync::Arc;

use futures::channel::mpsc;
use futures::StreamExt;
use gpui::{Context, Window};

use super::effects::{MediaEffect, PathPickPurpose, SavePurpose};
use super::messages::MediaMsg;
use super::model::{CatalogRow, CloseReason, MediaStudioModel};
use super::ports::{MediaEventSink, MediaRuntimePort};
use super::store::StudioPersistedSettings;
use crate::app::{Message, NavSection};
use crate::views::RootView;

pub(crate) fn media_event_channel(cx: &mut Context<RootView>) -> (MediaEventSink, gpui::Task<()>) {
    let (tx, mut rx) = mpsc::channel::<MediaMsg>(256);
    let shared_tx = Arc::new(std::sync::Mutex::new(tx));
    let sink: MediaEventSink = Arc::new(move |m| {
        if let Ok(mut guard) = shared_tx.lock() {
            let _ = guard.try_send(m);
        }
    });
    let task = cx.spawn(async move |this, cx| {
        while let Some(msg) = rx.next().await {
            if this
                .update(&mut *cx, |v, cx| v.apply_media_async(msg, cx))
                .is_err()
            {
                break;
            }
        }
    });
    (sink, task)
}

fn update_model(model: &mut MediaStudioModel, msg: MediaMsg) -> Vec<MediaEffect> {
    super::update::update(model, msg)
}

impl RootView {
    pub fn attach_media_runtime(
        &mut self,
        port: Arc<dyn MediaRuntimePort>,
        cx: &mut Context<Self>,
    ) {
        self.media.runtime = Some(port);
        cx.notify();
    }

    pub fn set_media_catalog(&mut self, rows: Vec<CatalogRow>, cx: &mut Context<Self>) {
        self.apply_media_async(MediaMsg::CatalogLoaded { rows }, cx);
    }

    pub fn restore_media_settings(
        &mut self,
        settings: StudioPersistedSettings,
        cx: &mut Context<Self>,
    ) {
        settings.apply_to_model(&mut self.media.model);
        cx.notify();
    }

    fn run_media_update(&mut self, msg: MediaMsg) -> Vec<MediaEffect> {
        let sync_flags = matches!(
            msg,
            MediaMsg::PinToggled { .. } | MediaMsg::ArchiveToggled { .. }
        );
        let effects = update_model(&mut self.media.model, msg);
        if sync_flags {
            if let Some(port) = self.media.runtime.clone() {
                port.sync_gallery_flags(&self.media.model.gallery_items);
            }
        }
        effects
    }

    pub fn apply_media_async(&mut self, msg: MediaMsg, cx: &mut Context<Self>) {
        let effects = self.run_media_update(msg);
        self.handle_media_effects(effects, None, cx);
        cx.notify();
    }

    pub(crate) fn apply_media_quiet(&mut self, msg: MediaMsg, cx: &mut Context<Self>) {
        let effects = self.run_media_update(msg);
        if !effects.is_empty() {
            self.handle_media_effects(effects, None, cx);
        }
    }

    pub fn dispatch_media(&mut self, msg: MediaMsg, window: &mut Window, cx: &mut Context<Self>) {
        let was_open = self.media.model.new_media_open();
        let opens_route = matches!(
            msg,
            MediaMsg::NewMediaItemSelected(_) | MediaMsg::RouteOpened
        );
        let leaves_route = matches!(msg, MediaMsg::RouteLeft);
        let effects = self.run_media_update(msg);
        if opens_route && self.state.nav != NavSection::Media {
            self.dispatch(Message::Nav(NavSection::Media), cx);
        }
        if leaves_route && self.state.nav != NavSection::Chats {
            self.dispatch(Message::Nav(NavSection::Chats), cx);
        }
        let now_open = self.media.model.new_media_open();
        if now_open && !was_open {
            self.media.menu_focus.clone().focus(window, cx);
        } else if !now_open
            && was_open
            && (self.media.model.return_focus_to_trigger
                || self.media.model.last_close_reason == Some(CloseReason::Toggled))
        {
            self.media.trigger_focus.clone().focus(window, cx);
        }
        self.handle_media_effects(effects, Some(window), cx);
        cx.notify();
    }

    fn run_platform_effect(&mut self, effect: &MediaEffect, cx: &mut Context<Self>) -> bool {
        match effect {
            MediaEffect::RevealPath(p) => {
                cx.reveal_path(p.as_path());
                true
            }
            MediaEffect::OpenExternalPath(p) => {
                cx.open_with_system(p.as_path());
                true
            }
            MediaEffect::PromptPaths(purpose) => {
                let opts = gpui::PathPromptOptions {
                    files: !matches!(purpose, PathPickPurpose::AddLocalFolder),
                    directories: !matches!(
                        purpose,
                        PathPickPurpose::AddSourceImages
                            | PathPickPurpose::ChooseReferenceVoice
                            | PathPickPurpose::CustomLoraPick
                    ),
                    multiple: matches!(purpose, PathPickPurpose::AddSourceImages),
                    prompt: Some("Select media files or folder".into()),
                };
                let p = purpose.clone();
                let rx = cx.prompt_for_paths(opts);
                cx.spawn(async move |this, cx| {
                    let paths = match rx.await {
                        Ok(Ok(Some(v))) => v,
                        _ => Vec::new(),
                    };
                    if !paths.is_empty() {
                        let _ = this.update(&mut *cx, |v, cx| {
                            v.apply_media_async(MediaMsg::PathsPicked { purpose: p, paths }, cx);
                        });
                    }
                })
                .detach();
                true
            }
            MediaEffect::PromptSavePath(purpose) => {
                let dir = std::env::temp_dir();
                let name = match purpose {
                    SavePurpose::ExportZip => "media-export.zip".to_string(),
                    SavePurpose::SaveItemCopy { item_id } => format!("{item_id}-export.png"),
                };
                let purpose = purpose.clone();
                let rx = cx.prompt_for_new_path(&dir, Some(&name));
                cx.spawn(async move |this, cx| {
                    if let Ok(Ok(Some(path))) = rx.await {
                        let _ = this.update(&mut *cx, |v, cx| {
                            v.apply_media_async(MediaMsg::SavePathPicked { purpose, path }, cx);
                        });
                    }
                })
                .detach();
                true
            }
            _ => false,
        }
    }

    fn handle_media_effects(
        &mut self,
        effects: Vec<MediaEffect>,
        window: Option<&mut Window>,
        cx: &mut Context<Self>,
    ) {
        let settings_to_persist = if effects
            .iter()
            .any(|e| matches!(e, MediaEffect::PersistSettings))
        {
            Some(StudioPersistedSettings::from_model(&self.media.model))
        } else {
            None
        };
        for e in effects {
            let needs_platform = matches!(
                e,
                MediaEffect::RevealPath(_)
                    | MediaEffect::OpenExternalPath(_)
                    | MediaEffect::PromptPaths(_)
                    | MediaEffect::PromptSavePath(_)
            );
            if needs_platform && window.is_some() && self.run_platform_effect(&e, cx) {
                continue;
            }
            self.media.last_effects.push(e.clone());
            if self.media.last_effects.len() > 200 {
                let drop_n = self.media.last_effects.len() - 200;
                self.media.last_effects.drain(..drop_n);
            }
            if let Some(port) = self.media.runtime.clone() {
                if let (true, Some(st)) = (
                    matches!(e, MediaEffect::PersistSettings),
                    settings_to_persist.as_ref(),
                ) {
                    port.persist_settings(st.clone());
                }
                port.execute(e, self.media.sink.clone());
            }
        }
    }
}
