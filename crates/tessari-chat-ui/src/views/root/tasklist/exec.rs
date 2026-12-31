//! RootView local non-LLM tasklist command executor (`C14`).

use gpui::Context;
use tessari_chat_types::ChatId;

use crate::app::Message;
use crate::tasklist_command::{apply_tasklist_command, parse_tasklist_command, TasklistApply};
use crate::views::RootView;

impl RootView {
    /// Executes `/task-list-add`, `/tasklist-add`, `/tasklist-show`, `/tasklist-update` locally via store
    /// bridge. Returns `true` when `raw` is a tasklist command (handled locally, never sent to LLM).
    pub(crate) fn try_handle_local_tasklist(
        &mut self,
        raw: &str,
        target_chat: Option<ChatId>,
        cx: &mut Context<Self>,
    ) -> bool {
        let Some(parsed) = parse_tasklist_command(raw) else {
            return false;
        };
        let cmd = match parsed {
            Ok(c) => c,
            Err(usage) => {
                self.dispatch(Message::SkillStatusNotice(Some(usage)), cx);
                return true;
            }
        };
        let Some(cid) = target_chat.or(self.state.current) else {
            self.dispatch(
                Message::SkillStatusNotice(Some("tasklist command needs an open chat".to_string())),
                cx,
            );
            return true;
        };
        let current = if self.state.current == Some(cid) {
            self.state.chat_tasks.clone()
        } else {
            self.state
                .tasks_by_chat
                .get(&cid)
                .cloned()
                .unwrap_or_default()
        };
        match apply_tasklist_command(&current, &cmd) {
            Err(notice) => {
                self.dispatch(Message::SkillStatusNotice(Some(notice)), cx);
            }
            Ok(TasklistApply::Show) => {
                self.dispatch(Message::OpenTasksPopover, cx);
            }
            Ok(TasklistApply::Sync) => {
                self.reload_chat_tasks_for_chat(cid, cx);
                self.dispatch(Message::OpenTasksPopover, cx);
            }
            Ok(TasklistApply::Mutated { tasks, message }) => {
                let store = self.store.clone();
                let save_list = tasks.clone();
                cx.spawn(async move |this, cx| {
                    let saved = store.save_chat_tasks_with_rev(cid, save_list, 0).await;
                    let _ = this.update(&mut *cx, |this, cx| match saved {
                        Ok(rev) => {
                            this.dispatch(
                                Message::ChatTasksLocalUpdated {
                                    chat_id: cid,
                                    tasks,
                                    revision: rev,
                                },
                                cx,
                            );
                            this.dispatch(Message::SkillStatusNotice(Some(message)), cx);
                        }
                        Err(err) => {
                            this.dispatch(
                                Message::SkillStatusNotice(Some(format!(
                                    "tasklist save failed: {err}"
                                ))),
                                cx,
                            );
                        }
                    });
                })
                .detach();
            }
        }
        true
    }
}
