//! Chat folder bar `Local` vs `Remote` location chip and picker panel (`SH4`).

use gpui::{
    div, px, AnyElement, Context, FontWeight, InteractiveElement, IntoElement, ParentElement, Role,
    SharedString, StatefulInteractiveElement, Styled,
};
use gpui_component::input::Input;
use gpui_component::{h_flex, v_flex};

use crate::ssh_state::{location_chip_label, reduce_ssh_ui, SshUiEffect, SshUiMsg};
use crate::theme::Theme;

use super::RootView;

pub(crate) fn render_location_chip(
    this: &RootView,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> AnyElement {
    let t = theme.colors;
    let remote_target = this
        .state
        .current
        .and_then(|id| this.state.chats.iter().find(|c| c.id() == id))
        .and_then(|c| c.remote_target().cloned());
    let label = location_chip_label(remote_target.as_ref(), &this.ssh_ui.hosts);
    let icon_stem = if remote_target.is_some() {
        "globe"
    } else {
        "terminal"
    };
    h_flex()
        .id("ssh-location-chip")
        .debug_selector(|| "ssh-location-chip".to_string())
        .role(Role::Button)
        .aria_label("Working location")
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
                .debug_selector(|| "ssh-location-icon".to_string())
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
                .font_weight(FontWeight::BOLD)
                .text_color(t.text_primary)
                .child(label),
        )
        .child(
            div()
                .debug_selector(|| "ssh-location-chevron".to_string())
                .flex_none()
                .child(crate::tool_icons::chip_icon_element(
                    "chevron-down",
                    t.text_secondary,
                )),
        )
        .on_click(cx.listener(|this, _ev, _w, cx| {
            this.ssh_toggle_location_picker(cx);
            cx.stop_propagation();
        }))
        .into_any_element()
}

pub(crate) fn render_location_panel(
    this: &RootView,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> AnyElement {
    let t = theme.colors;
    let tabs = h_flex()
        .gap(px(theme.space_2))
        .child(
            super::page_tabs::page_tab_button(
                "ssh-loc-local-dom",
                "Local",
                !this.ssh_ui.picker_remote,
                theme,
            )
            .debug_selector(|| "ssh-loc-local".to_string())
            .on_click(cx.listener(|this, _ev, _w, cx| this.ssh_location_choose_local(cx))),
        )
        .child(
            super::page_tabs::page_tab_button(
                "ssh-loc-remote-dom",
                "Remote",
                this.ssh_ui.picker_remote,
                theme,
            )
            .debug_selector(|| "ssh-loc-remote".to_string())
            .on_click(cx.listener(|this, _ev, _w, cx| this.ssh_location_choose_remote(cx))),
        );

    let mut panel = v_flex()
        .id("ssh-location-panel")
        .debug_selector(|| "ssh-location-menu".to_string())
        .absolute()
        .bottom(px(theme.space_3 * 2.0 + theme.space_1))
        .right_0()
        .w(px(280.0))
        .rounded(px(theme.radius_card))
        .border_1()
        .border_color(t.border)
        .bg(t.surface_raised)
        .p_3()
        .gap(px(theme.space_2))
        .child(
            h_flex()
                .debug_selector(|| "ssh-location-header".to_string())
                .w_full()
                .items_center()
                .gap(px(theme.space_2))
                .child(crate::tool_icons::chip_icon_element(
                    "globe",
                    t.text_secondary,
                ))
                .child(
                    div()
                        .text_xs()
                        .font_weight(FontWeight::BOLD)
                        .text_color(t.text_primary)
                        .child("Working location"),
                ),
        )
        .child(tabs);

    if !this.ssh_ui.picker_remote {
        panel = panel.child(
            div()
                .w_full()
                .text_xs()
                .text_color(t.text_secondary)
                .child("Runs in the local project folder. Click Local to use local execution."),
        );
        return crate::views::chat_chrome::popup_surface(panel, theme);
    }

    panel = panel.child(
        div()
            .w_full()
            .text_xs()
            .font_weight(FontWeight::MEDIUM)
            .text_color(t.text_primary)
            .child("SSH host"),
    );
    if this.ssh_ui.hosts.is_empty() {
        panel = panel.child(
            div()
                .w_full()
                .text_xs()
                .text_color(t.text_secondary)
                .child("No SSH hosts yet. Add one in Settings -> SSH."),
        );
    } else {
        for host in &this.ssh_ui.hosts {
            let hid = host.id.clone();
            let sel = format!("ssh-loc-host-{hid}");
            let mark = if this.ssh_ui.picker_host_id.as_deref() == Some(hid.as_str()) {
                "\u{2713} "
            } else {
                ""
            };
            let label = format!("{mark}{}", host.name);
            panel = panel.child(
                div()
                    .id(SharedString::from(format!("ssh-loc-host-dom-{hid}")))
                    .debug_selector(move || sel.clone())
                    .role(Role::Button)
                    .cursor_pointer()
                    .w_full()
                    .h(px(24.0))
                    .items_center()
                    .px_2()
                    .rounded(px(theme.radius_interactive))
                    .bg(t.surface_hover)
                    .child(
                        div()
                            .text_xs()
                            .font_weight(FontWeight::MEDIUM)
                            .text_color(t.text_primary)
                            .child(label),
                    )
                    .on_click(cx.listener(move |this, _ev, _w, cx| {
                        this.ssh_location_select_host(hid.clone(), cx);
                    })),
            );
        }
    }

    panel = panel
        .child(
            div()
                .w_full()
                .text_xs()
                .font_weight(FontWeight::MEDIUM)
                .text_color(t.text_primary)
                .child("Remote directory (absolute path starting with /)"),
        )
        .child(
            div()
                .id("ssh-remote-dir-input-wrap")
                .debug_selector(|| "ssh-remote-dir-input".to_string())
                .w_full()
                .child(
                    Input::new(&this.ssh_inputs.remote_dir)
                        .appearance(false)
                        .text_color(t.text_primary),
                ),
        )
        .child(
            h_flex()
                .w_full()
                .gap(px(theme.space_2))
                .child(
                    div()
                        .id("ssh-remote-browse-btn")
                        .debug_selector(|| "ssh-remote-browse".to_string())
                        .role(Role::Button)
                        .aria_label("Browse remote directory")
                        .cursor_pointer()
                        .w(px(100.0))
                        .px_2()
                        .py_1()
                        .rounded(px(theme.radius_interactive))
                        .bg(t.surface_base)
                        .border_1()
                        .border_color(t.border)
                        .child(div().text_xs().text_color(t.text_primary).child("Browse"))
                        .on_click(cx.listener(|this, _ev, _w, cx| this.ssh_location_browse(cx))),
                )
                .child(
                    div()
                        .id("ssh-remote-apply-btn")
                        .debug_selector(|| "ssh-remote-apply".to_string())
                        .role(Role::Button)
                        .aria_label("Use remote folder")
                        .cursor_pointer()
                        .w(px(140.0))
                        .px_2()
                        .py_1()
                        .rounded(px(theme.radius_interactive))
                        .bg(t.surface_hover)
                        .child(
                            div()
                                .text_xs()
                                .font_weight(FontWeight::BOLD)
                                .text_color(t.text_primary)
                                .child("Use remote folder"),
                        )
                        .on_click(cx.listener(|this, _ev, _w, cx| this.ssh_location_apply(cx))),
                ),
        );

    if let Some(err) = &this.ssh_ui.picker_error {
        panel = panel.child(
            div()
                .id("ssh-picker-error")
                .debug_selector(|| "ssh-picker-error".to_string())
                .w_full()
                .text_xs()
                .font_weight(FontWeight::MEDIUM)
                .text_color(t.text_primary)
                .child(format!("Error: {err}")),
        );
    }

    for (i, entry) in this.ssh_ui.picker_entries.iter().take(12).enumerate() {
        let item = entry.clone();
        let sel = format!("ssh-entry-{i}");
        panel = panel.child(
            div()
                .id(SharedString::from(format!("ssh-entry-dom-{i}")))
                .debug_selector(move || sel.clone())
                .role(Role::Button)
                .cursor_pointer()
                .w_full()
                .h(px(22.0))
                .px_2()
                .rounded(px(theme.radius_interactive))
                .child(
                    div()
                        .text_xs()
                        .text_color(t.text_primary)
                        .child(item.clone()),
                )
                .on_click(cx.listener(move |this, _ev, window, cx| {
                    this.ssh_location_choose_entry(item.clone(), window, cx);
                })),
        );
    }

    crate::views::chat_chrome::popup_surface(panel, theme)
}

impl RootView {
    /// Toggles the `Local`/`Remote` location picker panel below `folder_bar`.
    pub(crate) fn ssh_toggle_location_picker(&mut self, cx: &mut Context<Self>) {
        let open = !self.ssh_ui.picker_open;
        if open {
            if let Some(cur) = self.state.composer_menu {
                self.dispatch(crate::app::Message::ToggleComposerMenu(cur), cx);
            }
        }
        let effects = reduce_ssh_ui(&mut self.ssh_ui, SshUiMsg::PickerSetOpen(open));
        self.run_ssh_effects(effects, cx);
        cx.notify();
    }

    /// Switches the chat back to local folder execution.
    pub(crate) fn ssh_location_choose_local(&mut self, cx: &mut Context<Self>) {
        let effects = reduce_ssh_ui(&mut self.ssh_ui, SshUiMsg::PickerChooseLocal);
        self.run_ssh_effects(effects, cx);
        cx.notify();
    }

    /// Selects `Remote` mode in the location panel and refreshes hosts.
    pub(crate) fn ssh_location_choose_remote(&mut self, cx: &mut Context<Self>) {
        let effects = reduce_ssh_ui(&mut self.ssh_ui, SshUiMsg::PickerChooseRemote);
        self.run_ssh_effects(effects, cx);
        cx.notify();
    }

    /// Selects one SSH host in the location panel.
    pub(crate) fn ssh_location_select_host(&mut self, host_id: String, cx: &mut Context<Self>) {
        let effects = reduce_ssh_ui(&mut self.ssh_ui, SshUiMsg::PickerSelectHost(host_id));
        self.run_ssh_effects(effects, cx);
        cx.notify();
    }

    /// Lists remote subdirectories via store bridge off the UI thread.
    pub(crate) fn ssh_location_browse(&mut self, cx: &mut Context<Self>) {
        let dir = self.ssh_inputs.remote_dir.read(cx).value().to_string();
        let eff1 = reduce_ssh_ui(&mut self.ssh_ui, SshUiMsg::PickerRemoteDirEdited(dir));
        let eff2 = reduce_ssh_ui(&mut self.ssh_ui, SshUiMsg::PickerBrowseRequested);
        let mut all = eff1;
        all.extend(eff2);
        self.run_ssh_effects(all, cx);
        cx.notify();
    }

    /// Applies validated `Remote { host_id, remote_dir }` choice to the chat.
    pub(crate) fn ssh_location_apply(&mut self, cx: &mut Context<Self>) {
        let dir = self.ssh_inputs.remote_dir.read(cx).value().to_string();
        let eff1 = reduce_ssh_ui(&mut self.ssh_ui, SshUiMsg::PickerRemoteDirEdited(dir));
        let eff2 = reduce_ssh_ui(&mut self.ssh_ui, SshUiMsg::PickerApplyRemote);
        let mut all: Vec<SshUiEffect> = eff1;
        all.extend(eff2);
        self.run_ssh_effects(all, cx);
        cx.notify();
    }

    /// Appends a browsed subdirectory to the remote directory input.
    pub(crate) fn ssh_location_choose_entry(
        &mut self,
        entry: String,
        window: &mut gpui::Window,
        cx: &mut Context<Self>,
    ) {
        let base = self.ssh_inputs.remote_dir.read(cx).value().to_string();
        let next = format!("{}/{}", base.trim_end_matches('/'), entry);
        self.ssh_inputs
            .remote_dir
            .update(cx, |s, cx| s.set_value(next.clone(), window, cx));
        self.ssh_ui.picker_remote_dir = next;
        cx.notify();
    }
}
