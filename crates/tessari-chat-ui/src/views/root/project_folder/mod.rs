//! Project default folder picker actions on `RootView`.

use std::path::PathBuf;

use gpui::{Context, Window};
use tessari_chat_types::ProjectId;

use super::RootView;
use crate::app::Message;

impl RootView {
    pub(crate) fn open_project_settings(&mut self, project_id: ProjectId, cx: &mut Context<Self>) {
        self.project_settings_open = Some(project_id);
        cx.notify();
    }

    pub(crate) fn close_project_settings(&mut self, cx: &mut Context<Self>) {
        self.project_settings_open = None;
        cx.notify();
    }

    pub(crate) fn apply_project_default_chat_mode(
        &mut self,
        project_id: ProjectId,
        mode: tessari_chat_core::chats::ChatMode,
        cx: &mut Context<Self>,
    ) {
        let store = self.store.clone();
        cx.spawn(async move |this, cx| {
            let res = store.set_project_default_chat_mode(project_id, mode).await;
            let _ = this.update(&mut *cx, |this, cx| {
                match res {
                    Ok(project) => this.dispatch(Message::ProjectUpserted(project), cx),
                    Err(error) => this.dispatch(Message::Error(error), cx),
                }
                cx.notify();
            });
        })
        .detach();
    }

    pub(crate) fn apply_project_folder_choice(
        &mut self,
        project_id: ProjectId,
        dir: Option<PathBuf>,
        cx: &mut Context<Self>,
    ) {
        let dir_str = dir.map(|p| p.to_string_lossy().into_owned());
        let store = self.store.clone();
        cx.spawn(async move |this, cx| {
            let res = store.set_project_default_dir(project_id, dir_str).await;
            let _ = this.update(&mut *cx, |this, cx| {
                match res {
                    Ok(project) => this.dispatch(Message::ProjectUpserted(project), cx),
                    Err(error) => this.dispatch(Message::Error(error), cx),
                }
                cx.notify();
            });
        })
        .detach();
    }

    pub(crate) fn pick_project_default_dir(
        &mut self,
        project_id: ProjectId,
        _window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let receiver = cx.prompt_for_paths(gpui::PathPromptOptions {
            files: false,
            directories: true,
            multiple: false,
            prompt: Some("Default folder for new chats in this project".into()),
        });
        cx.spawn(async move |this, cx| {
            if let Ok(Ok(Some(paths))) = receiver.await {
                if let Some(path) = paths.into_iter().next() {
                    let _ = this.update(&mut *cx, |this, cx| {
                        this.apply_project_folder_choice(project_id, Some(path), cx)
                    });
                }
            }
        })
        .detach();
    }
}
