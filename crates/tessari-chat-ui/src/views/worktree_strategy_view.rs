//! Composer `Local` vs `Worktree` strategy chip and dropdown card.

use gpui::{
    div, px, Context, FontWeight, InteractiveElement, IntoElement, ParentElement, Role,
    SharedString, StatefulInteractiveElement, Styled,
};
use gpui_component::{h_flex, v_flex};
use tessari_chat_core::chats::ExecutionStrategy;

use crate::app::{ComposerMenu, Message};
use crate::theme::Theme;
use crate::worktree_strategy::{
    chip_label, reduce_strategy, strategy_menu_items, StrategyEffect, StrategyMsg, NON_GIT_REASON,
};

use super::root::RootView;

pub(crate) fn render_strategy_chip(
    this: &RootView,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> gpui::AnyElement {
    let t = theme.colors;
    let label = chip_label(&this.worktree_strategy);
    let icon_stem = if this.worktree_strategy.strategy == ExecutionStrategy::Worktree {
        "package"
    } else {
        "folder"
    };
    h_flex()
        .id("composer-strategy-chip")
        .debug_selector(|| "composer-strategy-chip".to_string())
        .role(Role::Button)
        .aria_label("Execution strategy")
        .cursor_pointer()
        .flex_none()
        .h(px(24.0))
        .px_2()
        .rounded(px(theme.radius_interactive))
        .bg(t.surface_hover)
        .text_color(t.text_primary)
        .items_center()
        .gap(px(theme.space_1))
        .child(
            div()
                .debug_selector(|| "composer-strategy-icon".to_string())
                .flex_none()
                .child(crate::tool_icons::chip_icon_element(
                    icon_stem,
                    t.text_secondary,
                )),
        )
        .child(
            div()
                .flex_none()
                .text_xs()
                .font_weight(if this.worktree_strategy.pending {
                    FontWeight::MEDIUM
                } else {
                    FontWeight::BOLD
                })
                .text_color(t.text_primary)
                .child(label),
        )
        .child(
            div()
                .debug_selector(|| "composer-strategy-chevron".to_string())
                .flex_none()
                .child(crate::tool_icons::chip_icon_element(
                    "chevron-down",
                    t.text_secondary,
                )),
        )
        .on_click(cx.listener(|this, _ev, _w, cx| {
            this.strategy_toggle_menu(cx);
            cx.stop_propagation();
        }))
        .into_any_element()
}

pub(crate) fn render_strategy_menu(
    this: &RootView,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> gpui::AnyElement {
    let t = theme.colors;
    let current = this.worktree_strategy.strategy;
    let is_git = this.worktree_strategy.is_git.unwrap_or(false);
    let items = strategy_menu_items(current, is_git);
    let mut card = v_flex()
        .id("strategy-menu")
        .debug_selector(|| "strategy-menu".to_string())
        .absolute()
        .bottom(px(theme.space_3 * 2.0 + theme.space_1))
        .left_0()
        .w(px(248.0))
        .flex_none()
        .rounded(px(theme.radius_card))
        .border_1()
        .border_color(t.border)
        .bg(t.surface_raised)
        .p(px(theme.space_2))
        .gap(px(theme.space_1));

    for item in items {
        let is_local = item.strategy == ExecutionStrategy::Local;
        let dom_id = if is_local {
            "strategy-item-local-btn"
        } else {
            "strategy-item-worktree-btn"
        };
        let sel = if is_local {
            "strategy-item-local"
        } else {
            "strategy-item-worktree"
        };
        let weight = if item.bold {
            FontWeight::BOLD
        } else {
            FontWeight::NORMAL
        };
        let mut row = v_flex()
            .id(SharedString::from(dom_id))
            .debug_selector(move || sel.to_string())
            .role(Role::Button)
            .aria_label(item.title)
            .w_full()
            .rounded(px(theme.radius_interactive))
            .bg(gpui::transparent_black())
            .px_2()
            .py_1()
            .gap(px(theme.space_1))
            .child(
                h_flex()
                    .w_full()
                    .items_center()
                    .gap(px(theme.space_2))
                    .child(crate::tool_icons::chip_icon_element(
                        if is_local { "folder" } else { "package" },
                        t.text_secondary,
                    ))
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .text_xs()
                            .font_weight(weight)
                            .text_color(t.text_primary)
                            .child(item.title),
                    )
                    .child(
                        div()
                            .w(px(14.0))
                            .flex_none()
                            .text_xs()
                            .font_weight(FontWeight::BOLD)
                            .text_color(t.text_primary)
                            .child(item.check_glyph),
                    ),
            )
            .child(
                div()
                    .w_full()
                    .pl(px(theme.space_4))
                    .text_xs()
                    .text_color(t.text_secondary)
                    .child(item.subtitle),
            );

        if item.enabled {
            row = row.cursor_pointer();
        } else {
            row = row.cursor_default();
        }
        if this.worktree_strategy.pending && !is_local {
            row = row.child(
                div()
                    .w_full()
                    .text_xs()
                    .font_weight(FontWeight::BOLD)
                    .text_color(t.text_primary)
                    .child("Creating worktree..."),
            );
        }
        if item.reason.is_some() {
            let reason_text = item.reason.unwrap_or(NON_GIT_REASON);
            row = row.child(
                div()
                    .id(SharedString::from("strategy-non-git-reason-el"))
                    .debug_selector(|| "strategy-non-git-reason".to_string())
                    .w_full()
                    .text_xs()
                    .text_color(t.text_secondary)
                    .child(reason_text),
            );
        }
        row = row.on_mouse_down(
            gpui::MouseButton::Left,
            cx.listener(move |this, _ev, _w, cx| {
                if is_local {
                    this.strategy_choose_local(cx);
                } else {
                    this.strategy_choose_worktree(cx);
                }
                cx.stop_propagation();
            }),
        );
        card = card.child(row);
    }

    if let Some(err) = &this.worktree_strategy.error {
        card = card.child(
            div()
                .id("strategy-inline-error")
                .debug_selector(|| "strategy-inline-error".to_string())
                .w_full()
                .text_xs()
                .font_weight(FontWeight::BOLD)
                .text_color(t.text_primary)
                .child(err.clone()),
        );
    }

    crate::views::chat_chrome::popup_surface(card, theme)
}

impl RootView {
    pub(crate) fn sync_worktree_strategy_from_chat(&mut self) {
        let info = self.state.current_chat().map(|c| {
            (
                c.id(),
                c.execution_strategy(),
                c.worktree_dir().map(str::to_string),
            )
        });
        if let Some((cid, strategy, wt_dir)) = info {
            if !self.worktree_strategy.pending {
                self.worktree_strategy.strategy = strategy;
                self.worktree_strategy.worktree_dir = wt_dir;
            }
            if let Some(&g) = self.worktree_git.get(&cid) {
                self.worktree_strategy.is_git = Some(g);
            }
        } else {
            self.worktree_strategy.strategy = ExecutionStrategy::Local;
            self.worktree_strategy.worktree_dir = None;
            self.worktree_strategy.is_git = None;
        }
    }

    pub(crate) fn strategy_check_git_eligibility(&mut self, cx: &mut Context<Self>) {
        let Some(cid) = self.state.current else {
            return;
        };
        if let Some(&known) = self.worktree_git.get(&cid) {
            self.worktree_strategy.is_git = Some(known);
            return;
        }
        let store = self.store.clone();
        cx.spawn(async move |this, cx| {
            let ok = store.inspect_chat_git_worktree(cid).await.unwrap_or(false);
            let _ = this.update(&mut *cx, |this, _cx| {
                this.worktree_git.insert(cid, ok);
                if this.state.current == Some(cid) {
                    this.worktree_strategy.is_git = Some(ok);
                }
            });
        })
        .detach();
    }

    pub(crate) fn strategy_toggle_menu(&mut self, cx: &mut Context<Self>) {
        self.sync_worktree_strategy_from_chat();
        self.dispatch(Message::ToggleComposerMenu(ComposerMenu::Strategy), cx);
        if self.state.composer_menu == Some(ComposerMenu::Strategy) {
            let effects = crate::ssh_state::reduce_ssh_ui(
                &mut self.ssh_ui,
                crate::ssh_state::SshUiMsg::PickerSetOpen(false),
            );
            self.run_ssh_effects(effects, cx);
            self.strategy_check_git_eligibility(cx);
        }
        cx.notify();
    }

    pub(crate) fn strategy_choose_local(&mut self, cx: &mut Context<Self>) {
        self.sync_worktree_strategy_from_chat();
        let effects = reduce_strategy(&mut self.worktree_strategy, StrategyMsg::SelectLocal);
        if self.state.composer_menu == Some(ComposerMenu::Strategy) {
            self.dispatch(Message::ToggleComposerMenu(ComposerMenu::Strategy), cx);
        }
        for eff in effects {
            if eff == StrategyEffect::SetLocal {
                let Some(chat_id) = self.state.current else {
                    continue;
                };
                let wt_dir = self.worktree_strategy.worktree_dir.clone();
                let store = self.store.clone();
                cx.spawn(async move |this, cx| {
                    let res = store
                        .set_chat_worktree_binding(chat_id, ExecutionStrategy::Local, wt_dir)
                        .await;
                    let _ = this.update(&mut *cx, |this, cx| match res {
                        Ok(updated) => this.dispatch(Message::ChatUpserted(updated), cx),
                        Err(err) => {
                            this.worktree_strategy.error =
                                Some(format!("Could not switch to Local: {err}"));
                            cx.notify();
                        }
                    });
                })
                .detach();
            }
        }
        cx.notify();
    }

    pub(crate) fn strategy_choose_worktree(&mut self, cx: &mut Context<Self>) {
        self.sync_worktree_strategy_from_chat();
        let effects = reduce_strategy(&mut self.worktree_strategy, StrategyMsg::SelectWorktree);
        for eff in effects {
            if eff == StrategyEffect::EnsureWorktree {
                let Some(chat_id) = self.state.current else {
                    continue;
                };
                let store = self.store.clone();
                cx.spawn(async move |this, cx| {
                    let res = store.ensure_chat_worktree(chat_id).await;
                    let _ = this.update(&mut *cx, |this, cx| {
                        match res {
                            Ok(updated) => {
                                let dir = updated.worktree_dir().unwrap_or_default().to_string();
                                let _ = reduce_strategy(
                                    &mut this.worktree_strategy,
                                    StrategyMsg::WorktreeSucceeded { worktree_dir: dir },
                                );
                                this.dispatch(Message::ChatUpserted(updated), cx);
                                if this.state.composer_menu == Some(ComposerMenu::Strategy) {
                                    this.dispatch(
                                        Message::ToggleComposerMenu(ComposerMenu::Strategy),
                                        cx,
                                    );
                                }
                            }
                            Err(message) => {
                                let _ = reduce_strategy(
                                    &mut this.worktree_strategy,
                                    StrategyMsg::WorktreeFailed { message },
                                );
                                cx.notify();
                            }
                        }
                        this.sync_worktree_strategy_from_chat();
                    });
                })
                .detach();
            }
        }
        cx.notify();
    }
}
