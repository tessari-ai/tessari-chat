//! Nonblocking MCP page actions and local status notice bar on RootView.

use gpui::{
    div, px, Context, InteractiveElement, IntoElement, ParentElement, Role,
    StatefulInteractiveElement, Styled,
};
use gpui_component::h_flex;

use crate::app::{Message, NavSection, SettingsScreen};
use crate::mcp_state::{summarize_mcp_rows, McpPageMsg, McpTestTarget};
use crate::theme::Theme;

use super::RootView;

impl RootView {
    pub(crate) fn open_mcp_page(&mut self, cx: &mut Context<Self>) {
        self.dispatch(Message::Nav(NavSection::Settings), cx);
        self.dispatch(Message::SetSettingsScreen(SettingsScreen::Mcp), cx);
        self.refresh_mcp(cx);
    }

    pub(crate) fn refresh_mcp(&mut self, cx: &mut Context<Self>) {
        if self.state.mcp.loading {
            return;
        }
        self.dispatch(Message::McpPage(McpPageMsg::Loading), cx);
        let store = self.store.clone();
        cx.spawn(async move |this, cx| {
            let result = store.mcp_list().await;
            let _ = this.update(&mut *cx, |v, cx| {
                let msg = match result {
                    Ok(rows) => McpPageMsg::Loaded(rows),
                    Err(e) => McpPageMsg::LoadFailed(e),
                };
                v.dispatch(Message::McpPage(msg), cx);
            });
        })
        .detach();
    }

    pub(crate) fn run_mcp_status_notice(&mut self, cx: &mut Context<Self>) {
        let store = self.store.clone();
        cx.spawn(async move |this, cx| {
            let result = store.mcp_list().await;
            let _ = this.update(&mut *cx, |v, cx| match result {
                Ok(rows) => {
                    let summary = summarize_mcp_rows(&rows);
                    v.dispatch(Message::McpPage(McpPageMsg::Loaded(rows)), cx);
                    v.dispatch(Message::McpStatusNotice(Some(summary)), cx);
                }
                Err(e) => {
                    v.dispatch(
                        Message::McpStatusNotice(Some(format!("MCP status unavailable: {e}"))),
                        cx,
                    );
                }
            });
        })
        .detach();
    }

    pub(crate) fn submit_mcp_form(&mut self, cx: &mut Context<Self>) {
        if self.state.mcp.busy || !self.state.mcp.form_open {
            return;
        }
        let form = self.state.mcp.form.clone();
        if let Err(err) = form.validate() {
            self.dispatch(Message::McpPage(McpPageMsg::SaveFailed(err)), cx);
            return;
        }
        self.dispatch(Message::McpPage(McpPageMsg::SaveStarted), cx);
        let store = self.store.clone();
        cx.spawn(async move |this, cx| {
            let result = store.mcp_save(form).await;
            let _ = this.update(&mut *cx, |v, cx| {
                let msg = match result {
                    Ok(rows) => McpPageMsg::Saved(rows),
                    Err(e) => McpPageMsg::SaveFailed(e),
                };
                v.dispatch(Message::McpPage(msg), cx);
            });
        })
        .detach();
    }

    pub(crate) fn import_mcp_json_text(&mut self, cx: &mut Context<Self>) {
        if self.state.mcp.busy {
            return;
        }
        let text = self.state.mcp.import_text.clone();
        if text.trim().is_empty() {
            self.dispatch(
                Message::McpPage(McpPageMsg::ImportFailed(
                    "JSON import is empty: paste a JSON object with mcpServers".to_string(),
                )),
                cx,
            );
            return;
        }
        self.dispatch(Message::McpPage(McpPageMsg::ImportStarted), cx);
        let store = self.store.clone();
        cx.spawn(async move |this, cx| {
            let result = store.mcp_import_json(text).await;
            let _ = this.update(&mut *cx, |v, cx| {
                let msg = match result {
                    Ok(rows) => McpPageMsg::ImportSucceeded(rows),
                    Err(e) => McpPageMsg::ImportFailed(e),
                };
                v.dispatch(Message::McpPage(msg), cx);
            });
        })
        .detach();
    }

    pub(crate) fn request_mcp_delete(&mut self, id: String, cx: &mut Context<Self>) {
        self.dispatch(Message::McpPage(McpPageMsg::DeleteRequested(id)), cx);
    }

    pub(crate) fn cancel_mcp_delete(&mut self, cx: &mut Context<Self>) {
        self.dispatch(Message::McpPage(McpPageMsg::DeleteCancelled), cx);
    }

    pub(crate) fn confirm_mcp_delete(&mut self, cx: &mut Context<Self>) {
        if self.state.mcp.busy {
            return;
        }
        // Refusal invariant: no delete bridge call without an explicit pending confirmation.
        let Some(id) = self.state.mcp.confirm_delete_target() else {
            return;
        };
        self.dispatch(Message::McpPage(McpPageMsg::DeleteCancelled), cx);
        self.dispatch(Message::McpPage(McpPageMsg::SaveStarted), cx);
        let store = self.store.clone();
        cx.spawn(async move |this, cx| {
            let result = store.mcp_delete(id).await;
            let _ = this.update(&mut *cx, |v, cx| {
                let msg = match result {
                    Ok(rows) => McpPageMsg::Loaded(rows),
                    Err(e) => McpPageMsg::ActionError(e),
                };
                v.dispatch(Message::McpPage(msg), cx);
            });
        })
        .detach();
    }

    pub(crate) fn set_mcp_enabled(&mut self, id: String, enabled: bool, cx: &mut Context<Self>) {
        if self.state.mcp.busy {
            return;
        }
        self.dispatch(Message::McpPage(McpPageMsg::SaveStarted), cx);
        let store = self.store.clone();
        cx.spawn(async move |this, cx| {
            let result = store.mcp_set_enabled(id, enabled).await;
            let _ = this.update(&mut *cx, |v, cx| {
                let msg = match result {
                    Ok(rows) => McpPageMsg::EnabledToggled(rows),
                    Err(e) => McpPageMsg::ActionError(e),
                };
                v.dispatch(Message::McpPage(msg), cx);
            });
        })
        .detach();
    }

    pub(crate) fn test_mcp(&mut self, target: McpTestTarget, cx: &mut Context<Self>) {
        if self.state.mcp.busy {
            return;
        }
        self.dispatch(Message::McpPage(McpPageMsg::SaveStarted), cx);
        self.dispatch(
            Message::McpStatusNotice(Some("MCP test running...".to_string())),
            cx,
        );
        let store = self.store.clone();
        cx.spawn(async move |this, cx| {
            let result = store.mcp_test(target).await;
            let _ = this.update(&mut *cx, |v, cx| match result {
                Ok(report) => {
                    v.dispatch(Message::McpPage(McpPageMsg::ClearBusy), cx);
                    v.dispatch(Message::McpPage(McpPageMsg::Loaded(report.rows)), cx);
                    v.dispatch(Message::McpStatusNotice(Some(report.notice)), cx);
                }
                Err(e) => {
                    v.dispatch(Message::McpPage(McpPageMsg::ActionError(e.clone())), cx);
                    v.dispatch(
                        Message::McpStatusNotice(Some(format!("MCP test failed: {e}"))),
                        cx,
                    );
                }
            });
        })
        .detach();
    }

    pub(crate) fn sign_in_mcp_oauth(&mut self, id: String, cx: &mut Context<Self>) {
        if self.state.mcp.busy {
            return;
        }
        self.dispatch(Message::McpPage(McpPageMsg::SaveStarted), cx);
        self.dispatch(
            Message::McpStatusNotice(Some(
                "Opening browser for MCP OAuth sign-in; waiting for loopback callback..."
                    .to_string(),
            )),
            cx,
        );
        let store = self.store.clone();
        cx.spawn(async move |this, cx| {
            let result = store.mcp_sign_in_oauth(id).await;
            let _ = this.update(&mut *cx, |v, cx| match result {
                Ok(rows) => {
                    v.dispatch(Message::McpPage(McpPageMsg::ClearBusy), cx);
                    v.dispatch(Message::McpPage(McpPageMsg::Loaded(rows)), cx);
                    v.dispatch(
                        Message::McpStatusNotice(Some(
                            "MCP OAuth sign-in finished - server connected".to_string(),
                        )),
                        cx,
                    );
                }
                Err(e) => {
                    v.dispatch(Message::McpPage(McpPageMsg::ClearBusy), cx);
                    v.dispatch(
                        Message::McpStatusNotice(Some(format!("MCP OAuth sign-in failed: {e}"))),
                        cx,
                    );
                }
            });
        })
        .detach();
    }

    pub(crate) fn mcp_status_notice_bar(
        &self,
        theme: &Theme,
        cx: &mut Context<Self>,
    ) -> gpui::AnyElement {
        let Some(text) = self.state.mcp_status_notice.clone() else {
            return div().into_any_element();
        };
        let t = theme.colors;
        h_flex()
            .id("mcp-status-notice")
            .debug_selector(|| "mcp-status-notice".to_string())
            .w_full()
            .items_center()
            .gap(px(theme.space_3))
            .px_3()
            .py_2()
            .border_b_1()
            .border_color(t.border)
            .bg(t.surface_raised)
            .child(
                div()
                    .flex_1()
                    .min_w(px(0.0))
                    .text_xs()
                    .text_color(t.text_primary)
                    .child(text),
            )
            .child(
                div()
                    .id("mcp-status-dismiss")
                    .role(Role::Button)
                    .aria_label("Dismiss MCP status")
                    .cursor_pointer()
                    .rounded(px(theme.radius_interactive))
                    .px_2()
                    .py_1()
                    .text_xs()
                    .text_color(t.text_primary)
                    .child("Dismiss")
                    .on_click(cx.listener(|this, _event, _window, cx| {
                        this.dispatch(Message::McpStatusNotice(None), cx);
                    })),
            )
            .into_any_element()
    }

    pub(crate) fn add_market_entry(&mut self, entry_id: &str, cx: &mut Context<Self>) {
        if self.state.mcp.market.is_adding(entry_id) {
            return;
        }
        let Some(entry) = crate::mcp_market::MCP_CATALOG
            .iter()
            .find(|e| e.id == entry_id)
        else {
            return;
        };
        if self.state.mcp.servers.iter().any(|r| r.name == entry.name) {
            let name = entry.name;
            self.dispatch(
                Message::McpPage(McpPageMsg::Market(crate::mcp_market::McpMarketMsg::Notice(
                    Some(format!(
                        "'{name}' is already added. Click Enable to connect or manage it in Servers."
                    )),
                ))),
                cx,
            );
            return;
        }
        let values = self.state.mcp.market.values_for_entry(entry.id);
        let draft = match crate::mcp_market::catalog_entry_draft(entry, &values) {
            Ok(d) => d,
            Err(err) => {
                self.dispatch(
                    Message::McpPage(McpPageMsg::Market(
                        crate::mcp_market::McpMarketMsg::AddFailed(entry.id.to_string(), err),
                    )),
                    cx,
                );
                return;
            }
        };
        let eid = entry.id.to_string();
        self.dispatch(
            Message::McpPage(McpPageMsg::Market(
                crate::mcp_market::McpMarketMsg::AddStarted(eid.clone()),
            )),
            cx,
        );
        let store = self.store.clone();
        cx.spawn(async move |this, cx| {
            let result = store.mcp_save(draft).await;
            if result.is_err() {
                if let Ok(rows) = store.mcp_list().await {
                    let _ = this.update(&mut *cx, |v, cx| {
                        v.dispatch(Message::McpPage(McpPageMsg::Loaded(rows)), cx);
                    });
                }
            }
            let _ = this.update(&mut *cx, |v, cx| {
                let msg = match result {
                    Ok(rows) => crate::mcp_market::McpMarketMsg::AddSucceeded(eid.clone(), rows),
                    Err(e) => crate::mcp_market::McpMarketMsg::AddFailed(eid, e),
                };
                v.dispatch(Message::McpPage(McpPageMsg::Market(msg)), cx);
            });
        })
        .detach();
    }

    pub(crate) fn connect_mcp(&mut self, id: String, cx: &mut Context<Self>) {
        if self.state.mcp.busy {
            return;
        }
        self.dispatch(Message::McpPage(McpPageMsg::SaveStarted), cx);
        let store = self.store.clone();
        cx.spawn(
            async move |this, cx| match store.mcp_set_enabled(id.clone(), true).await {
                Ok(rows) => {
                    let _ = this.update(&mut *cx, |v, cx| {
                        v.dispatch(Message::McpPage(McpPageMsg::Loaded(rows)), cx);
                    });
                    let res = store.mcp_test(McpTestTarget::Id(id)).await;
                    let _ = this.update(&mut *cx, |v, cx| match res {
                        Ok(report) => {
                            v.dispatch(Message::McpPage(McpPageMsg::ClearBusy), cx);
                            v.dispatch(Message::McpPage(McpPageMsg::Loaded(report.rows)), cx);
                            v.dispatch(Message::McpStatusNotice(Some(report.notice)), cx);
                        }
                        Err(e) => {
                            v.dispatch(Message::McpPage(McpPageMsg::ClearBusy), cx);
                            v.dispatch(Message::McpPage(McpPageMsg::ActionError(e.clone())), cx);
                            v.dispatch(
                                Message::McpStatusNotice(Some(format!("MCP connect failed: {e}"))),
                                cx,
                            );
                        }
                    });
                }
                Err(e) => {
                    let _ = this.update(&mut *cx, |v, cx| {
                        v.dispatch(Message::McpPage(McpPageMsg::ClearBusy), cx);
                        v.dispatch(Message::McpPage(McpPageMsg::ActionError(e)), cx);
                    });
                }
            },
        )
        .detach();
    }
}
