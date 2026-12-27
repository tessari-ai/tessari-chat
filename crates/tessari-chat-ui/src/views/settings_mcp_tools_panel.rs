//! Inline per-server MCP `Tools` toggle panel view and nonblocking store actions.

use std::collections::BTreeMap;

use gpui::{
    div, px, Context, InteractiveElement, ParentElement, SharedString, StatefulInteractiveElement,
    Styled,
};
use gpui_component::button::{Button, ButtonVariants};
use gpui_component::{h_flex, v_flex, Disableable};

use crate::mcp_state::McpServerRowData;
use crate::mcp_tools_panel::McpToolPanelMsg;
use crate::theme::Theme;

use super::RootView;

impl RootView {
    fn apply_tool_panel_update(
        &mut self,
        result: Result<Vec<String>, String>,
        dis_result: Result<BTreeMap<String, std::collections::BTreeSet<String>>, String>,
        server_id: &str,
        cx: &mut Context<Self>,
    ) {
        match (result, dis_result) {
            (Ok(tools), Ok(map)) => {
                let disabled = map.get(server_id).cloned().unwrap_or_default();
                self.mcp_tool_panel.apply(McpToolPanelMsg::Loaded {
                    server_id: server_id.to_string(),
                    tools,
                    disabled,
                });
            }
            (Err(e), _) | (_, Err(e)) => self.mcp_tool_panel.apply(McpToolPanelMsg::Failed(e)),
        }
        cx.notify();
    }

    pub(crate) fn toggle_mcp_tools_panel(&mut self, server_id: String, cx: &mut Context<Self>) {
        if self.mcp_tool_panel.open_for.as_deref() == Some(server_id.as_str()) {
            self.mcp_tool_panel.apply(McpToolPanelMsg::Closed);
            cx.notify();
            return;
        }
        self.mcp_tool_panel
            .apply(McpToolPanelMsg::Opened(server_id.clone()));
        cx.notify();
        let store = self.store.clone();
        cx.spawn(async move |this, cx| {
            let tools_res = store.mcp_cached_tool_names(server_id.clone()).await;
            let dis_res = store.mcp_disabled_tools_map().await;
            let _ = this.update(&mut *cx, |v, cx| {
                v.apply_tool_panel_update(tools_res, dis_res, &server_id, cx);
            });
        })
        .detach();
    }

    pub(crate) fn set_mcp_tool_enabled_ui(
        &mut self,
        server_id: String,
        tool_name: String,
        enabled: bool,
        cx: &mut Context<Self>,
    ) {
        if self.mcp_tool_panel.loading {
            return;
        }
        self.mcp_tool_panel.apply(McpToolPanelMsg::Busy(true));
        cx.notify();
        let store = self.store.clone();
        cx.spawn(async move |this, cx| {
            let result = store
                .mcp_set_tool_enabled(server_id.clone(), tool_name, enabled)
                .await;
            let _ = this.update(&mut *cx, |v, cx| {
                match result {
                    Ok(map) => {
                        let disabled = map.get(&server_id).cloned().unwrap_or_default();
                        v.mcp_tool_panel.apply(McpToolPanelMsg::DisabledUpdated {
                            server_id,
                            disabled,
                        });
                    }
                    Err(e) => v.mcp_tool_panel.apply(McpToolPanelMsg::Failed(e)),
                }
                cx.notify();
            });
        })
        .detach();
    }

    pub(crate) fn set_all_mcp_tools_ui(
        &mut self,
        server_id: String,
        enabled: bool,
        cx: &mut Context<Self>,
    ) {
        if self.mcp_tool_panel.loading {
            return;
        }
        let tools = self.mcp_tool_panel.tools.clone();
        self.mcp_tool_panel.apply(McpToolPanelMsg::Busy(true));
        cx.notify();
        let store = self.store.clone();
        cx.spawn(async move |this, cx| {
            let mut last_map = BTreeMap::new();
            let mut failure = None;
            for t in tools {
                match store
                    .mcp_set_tool_enabled(server_id.clone(), t, enabled)
                    .await
                {
                    Ok(m) => last_map = m,
                    Err(e) => {
                        failure = Some(e);
                        break;
                    }
                }
            }
            let _ = this.update(&mut *cx, |v, cx| {
                if let Some(e) = failure {
                    v.mcp_tool_panel.apply(McpToolPanelMsg::Failed(e));
                } else {
                    let disabled = last_map.get(&server_id).cloned().unwrap_or_default();
                    v.mcp_tool_panel.apply(McpToolPanelMsg::DisabledUpdated {
                        server_id,
                        disabled,
                    });
                }
                cx.notify();
            });
        })
        .detach();
    }
}

fn tool_row_selector(idx: usize) -> String {
    format!("mcp-tool-toggle-{idx}")
}

pub(super) fn mcp_tools_section(
    this: &RootView,
    row: &McpServerRowData,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> gpui::Div {
    let id = row.id.clone();
    let is_open = this.mcp_tool_panel.open_for.as_deref() == Some(row.id.as_str());
    let mut section = v_flex()
        .w_full()
        .min_w(px(0.0))
        .gap(px(theme.space_2))
        .items_start()
        .child(
            div()
                .id(SharedString::from(format!("mcp-card-tools-{}", id)))
                .debug_selector(|| format!("mcp-card-tools-{}", id))
                .child(
                    Button::new(SharedString::from(format!("mcp-card-tools-btn-{}", row.id)))
                        .label(if is_open { "Hide tools" } else { "Tools" })
                        .on_click({
                            let sid = row.id.clone();
                            cx.listener(move |this, _e, _w, cx| {
                                this.toggle_mcp_tools_panel(sid.clone(), cx);
                            })
                        }),
                ),
        );

    if !is_open {
        return section;
    }

    let all_on_id = "mcp-tool-all-on".to_string();
    let all_off_id = "mcp-tool-all-off".to_string();
    let mut panel = v_flex()
        .id(SharedString::from(format!("mcp-tool-panel-{}", row.id)))
        .debug_selector(|| format!("mcp-tool-panel-{}", row.id.clone()))
        .w_full()
        .min_w(px(0.0))
        .gap(px(theme.space_2))
        .rounded(px(theme.radius_interactive))
        .border_1()
        .border_color(theme.colors.border)
        .bg(theme.colors.surface_base)
        .p_3()
        .child(
            h_flex()
                .w_full()
                .min_w(px(0.0))
                .items_center()
                .gap(px(theme.space_2))
                .child(
                    div()
                        .id(SharedString::from(format!("mcp-tool-count-{}", row.id)))
                        .debug_selector(|| format!("mcp-tool-count-{}", row.id.clone()))
                        .flex_1()
                        .min_w(px(0.0))
                        .text_xs()
                        .text_color(theme.colors.text_primary)
                        .child(this.mcp_tool_panel.summary_text()),
                )
                .child(
                    div()
                        .id(SharedString::from(all_on_id.clone()))
                        .debug_selector(|| all_on_id.clone())
                        .child(
                            Button::new(SharedString::from(format!(
                                "mcp-tool-all-on-btn-{}",
                                row.id
                            )))
                            .ghost()
                            .label("All on")
                            .disabled(this.mcp_tool_panel.loading)
                            .on_click({
                                let sid = row.id.clone();
                                cx.listener(move |this, _e, _w, cx| {
                                    this.set_all_mcp_tools_ui(sid.clone(), true, cx);
                                })
                            }),
                        ),
                )
                .child(
                    div()
                        .id(SharedString::from(all_off_id.clone()))
                        .debug_selector(|| all_off_id.clone())
                        .child(
                            Button::new(SharedString::from(format!(
                                "mcp-tool-all-off-btn-{}",
                                row.id
                            )))
                            .ghost()
                            .label("All off")
                            .disabled(this.mcp_tool_panel.loading)
                            .on_click({
                                let sid = row.id.clone();
                                cx.listener(move |this, _e, _w, cx| {
                                    this.set_all_mcp_tools_ui(sid.clone(), false, cx);
                                })
                            }),
                        ),
                ),
        );

    if this.mcp_tool_panel.tools.is_empty() && !this.mcp_tool_panel.loading {
        panel = panel.child(
            div()
                .w_full()
                .text_xs()
                .text_color(theme.colors.text_secondary)
                .child("No cached tools yet - run Test or Enable to load tools.".to_string()),
        );
    }

    let mut list = v_flex()
        .id("mcp-tool-list-scroll")
        .w_full()
        .min_w(px(0.0))
        .items_start()
        .gap(px(theme.space_1))
        .max_h(px(240.0))
        .track_scroll(&this.mcp_tools_list_scroll)
        .on_scroll(
            |_: &gpui::ScrollEvent, _: &mut gpui::Window, cx: &mut gpui::App| {
                cx.stop_propagation();
            },
        )
        .overflow_y_scroll();
    for (idx, tool) in this.mcp_tool_panel.tools.iter().enumerate() {
        let enabled = this.mcp_tool_panel.is_tool_enabled(tool);
        let sid = row.id.clone();
        let tool_name = tool.clone();
        let sel = tool_row_selector(idx);
        let loading = this.mcp_tool_panel.loading;
        let row_el = h_flex()
            .id(SharedString::from(format!("mcp-tool-toggle-btn-{idx}")))
            .debug_selector(move || sel)
            .role(gpui::Role::Switch)
            .aria_label(format!("Toggle tool {tool}"))
            .aria_toggled(if enabled {
                gpui::Toggled::True
            } else {
                gpui::Toggled::False
            })
            .w_full()
            .items_center()
            .gap(px(theme.space_2))
            .child(crate::views::switch_controls::ios_track(enabled, theme))
            .child(
                div()
                    .text_xs()
                    .text_color(theme.colors.text_primary)
                    .child(tool.clone()),
            );
        let row_el = if loading {
            row_el.cursor_default()
        } else {
            row_el
                .cursor_pointer()
                .on_click(cx.listener(move |this, _e, _w, cx| {
                    this.set_mcp_tool_enabled_ui(sid.clone(), tool_name.clone(), !enabled, cx);
                }))
        };
        list = list.child(row_el);
    }
    panel = panel.child(list);

    if let Some(err) = &this.mcp_tool_panel.error {
        panel = panel.child(
            div()
                .w_full()
                .min_w(px(0.0))
                .text_xs()
                .text_color(theme.colors.error)
                .child(format!("! {err}")),
        );
    }

    section = section.child(panel);
    section
}

#[cfg(test)]
mod tests {
    #[test]
    fn tool_row_selector_pins_indexed_selector_format() {
        assert_eq!(super::tool_row_selector(0), "mcp-tool-toggle-0");
        assert_eq!(super::tool_row_selector(3), "mcp-tool-toggle-3");
    }
}
