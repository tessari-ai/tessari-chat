//! Shared text action buttons, download action and player control bar for viewers.

use std::path::Path;

use gpui::{
    div, px, AnyElement, Context, InteractiveElement, IntoElement, ParentElement, Role,
    StatefulInteractiveElement, Styled,
};
use gpui_component::h_flex;

use crate::theme::Theme;
use crate::views::RootView;

use super::media::{apply_player_action, export_copy, PlayerAction, UiPlayerPort};

pub(crate) fn text_btn(
    id: &'static str,
    sel: &'static str,
    label: String,
    theme: &Theme,
    cx: &mut Context<RootView>,
    action: impl Fn(&mut RootView, &mut Context<RootView>) + 'static,
) -> AnyElement {
    let t = theme.colors;
    div()
        .id(id)
        .debug_selector(move || sel.to_string())
        .role(Role::Button)
        .aria_label(label.clone())
        .cursor_pointer()
        .h(px(26.0))
        .px_2()
        .flex_none()
        .flex()
        .items_center()
        .justify_center()
        .rounded(px(theme.radius_interactive))
        .border_1()
        .border_color(t.border)
        .bg(t.surface_hover)
        .text_size(px(12.0))
        .text_color(t.text_primary)
        .child(label)
        .on_click(cx.listener(move |this, _ev, _w, cx| {
            action(this, cx);
        }))
        .into_any_element()
}

pub(crate) fn download_button(
    path: &Path,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> AnyElement {
    let src_path = path.to_path_buf();
    text_btn(
        "ws-download-btn-el",
        "ws-download-btn",
        "Download".to_string(),
        theme,
        cx,
        move |this, cx| {
            let dest = this
                .workspace_panel
                .export_dir
                .clone()
                .unwrap_or_else(|| std::env::temp_dir().join("tessari-workspace-downloads"));
            match export_copy(&src_path, &dest) {
                Ok(p) => {
                    this.workspace_panel.last_export = Some(p);
                    this.workspace_panel.notice = None;
                }
                Err(e) => this.workspace_panel.notice = Some(e),
            }
            cx.notify();
        },
    )
}

pub(crate) fn player_controls_row(
    path: &Path,
    this: &RootView,
    theme: &Theme,
    cx: &mut Context<RootView>,
    download_btn: AnyElement,
) -> AnyElement {
    let playing = this.workspace_panel.player.playing;
    let p_play = path.to_path_buf();
    let p_back = path.to_path_buf();
    let p_fwd = path.to_path_buf();
    h_flex()
        .w_full()
        .flex_wrap()
        .gap_1()
        .child(text_btn(
            "ws-player-play-el",
            "ws-player-play",
            if playing { "Pause" } else { "Play" }.to_string(),
            theme,
            cx,
            move |this, cx| {
                let mut port = UiPlayerPort;
                let path_c = p_play.clone();
                apply_player_action(
                    &mut this.workspace_panel.player,
                    &path_c,
                    PlayerAction::Toggle,
                    &mut port,
                );
                cx.notify();
            },
        ))
        .child(text_btn(
            "ws-player-back-el",
            "ws-player-back",
            "-2.5s".to_string(),
            theme,
            cx,
            move |this, cx| {
                let mut port = UiPlayerPort;
                apply_player_action(
                    &mut this.workspace_panel.player,
                    &p_back,
                    PlayerAction::SeekBack,
                    &mut port,
                );
                cx.notify();
            },
        ))
        .child(text_btn(
            "ws-player-fwd-el",
            "ws-player-fwd",
            "+2.5s".to_string(),
            theme,
            cx,
            move |this, cx| {
                let mut port = UiPlayerPort;
                apply_player_action(
                    &mut this.workspace_panel.player,
                    &p_fwd,
                    PlayerAction::SeekFwd,
                    &mut port,
                );
                cx.notify();
            },
        ))
        .child(text_btn(
            "ws-player-stop-el",
            "ws-player-stop",
            "Stop".to_string(),
            theme,
            cx,
            |this, cx| {
                let mut port = UiPlayerPort;
                if let Some(p) = this.workspace_panel.player.path.clone() {
                    apply_player_action(
                        &mut this.workspace_panel.player,
                        &p,
                        PlayerAction::Stop,
                        &mut port,
                    );
                }
                cx.notify();
            },
        ))
        .child(download_btn)
        .into_any_element()
}
