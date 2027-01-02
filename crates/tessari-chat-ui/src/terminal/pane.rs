//! Interactive system terminal pane view for right workspace panel.

use gpui::{
    div, px, AnyElement, Context, FontWeight, InteractiveElement, IntoElement, ParentElement, Role,
    StatefulInteractiveElement, Styled,
};

use crate::theme::Theme;
use crate::views::RootView;

fn ansi_fg(code: Option<u8>, default: gpui::Hsla) -> gpui::Hsla {
    let hex = match code {
        Some(30) => 0x1F2328,
        Some(31) => 0xE06C75,
        Some(32) => 0x98C379,
        Some(33) => 0xE5C07B,
        Some(34) => 0x61AFEF,
        Some(35) => 0xC678DD,
        Some(36) => 0x56B6C2,
        Some(37) => 0xD7DAE0,
        Some(90) => 0x7F848E,
        Some(91) => 0xF07178,
        Some(92) => 0xA8D675,
        Some(93) => 0xF0C674,
        Some(94) => 0x7AB7F5,
        Some(95) => 0xD78CE8,
        Some(96) => 0x70D6E0,
        Some(97) => 0xFFFFFF,
        _ => return default,
    };
    gpui::rgb(hex).into()
}

fn term_btn<F>(
    id: &'static str,
    selector: &'static str,
    aria: &'static str,
    label: &'static str,
    theme: &Theme,
    cx: &mut Context<RootView>,
    on_click: F,
) -> gpui::Stateful<gpui::Div>
where
    F: Fn(&mut RootView, &mut gpui::Window, &mut Context<RootView>) + 'static,
{
    let t = theme.colors;
    let hover_bg = if theme.is_glass() {
        t.glass_hover_pill
    } else {
        t.surface_hover
    };
    div()
        .id(id)
        .debug_selector(move || selector.to_string())
        .role(Role::Button)
        .aria_label(aria)
        .h(px(26.0))
        .min_w(px(28.0))
        .px_2()
        .rounded(px(6.0))
        .flex()
        .items_center()
        .justify_center()
        .cursor_pointer()
        .text_xs()
        .text_color(t.text_primary)
        .bg(hover_bg)
        .child(label)
        .hover(move |s| s.bg(hover_bg))
        .on_click(cx.listener(move |this, _ev, window, cx| on_click(this, window, cx)))
}

pub(crate) fn render_terminal_pane(
    this: &RootView,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> AnyElement {
    let t = theme.colors;
    let toolbar = div()
        .w_full()
        .px_2()
        .py_1()
        .gap_1()
        .flex()
        .items_center()
        .child(term_btn(
            "terminal-clear-btn",
            "terminal-clear-btn",
            "Clear terminal screen",
            "Clear",
            theme,
            cx,
            |this, _w, cx| {
                this.clear_terminal_screen(cx);
            },
        ))
        .child(term_btn(
            "terminal-copy-btn",
            "terminal-copy-btn",
            "Copy terminal output",
            "Copy",
            theme,
            cx,
            |this, _w, cx| {
                this.copy_terminal_output(cx);
            },
        ))
        .child(term_btn(
            "terminal-restart-btn",
            "terminal-restart-btn",
            "Restart terminal shell",
            "Restart",
            theme,
            cx,
            |this, w, cx| {
                this.restart_terminal_session(w, cx);
            },
        ))
        .children(this.terminal_pane.exit_code().map(|code| {
            div()
                .id("terminal-exit-badge")
                .debug_selector(|| "terminal-exit-badge".to_string())
                .px_2()
                .py_1()
                .text_xs()
                .text_color(t.error)
                .child(format!("exited ({code})"))
        }));

    let err_notice = this
        .terminal_pane
        .error_text()
        .or_else(|| {
            if !this.terminal_pane.is_running() && this.terminal_pane.exit_code().is_none() {
                this.workspace_panel
                    .notice
                    .clone()
                    .filter(|n| n.contains("Terminal"))
            } else {
                None
            }
        })
        .map(|msg| div().px_2().py_1().text_xs().text_color(t.error).child(msg));

    let mut screen = div()
        .id("terminal-screen")
        .debug_selector(|| "terminal-screen".to_string())
        .flex_1()
        .min_h_0()
        .overflow_y_scroll()
        .p_2()
        .flex()
        .flex_col()
        .on_mouse_down(
            gpui::MouseButton::Left,
            cx.listener(|this, _ev, window, cx| {
                let fh = this.terminal_focus.clone();
                fh.focus(window, cx);
            }),
        );

    for spans in this.terminal_pane.styled_lines() {
        let mut row = div().flex().flex_row().min_h(px(18.0)).whitespace_nowrap();
        if spans.is_empty() {
            row = row.child(" ");
        } else {
            for sp in spans {
                let mut sd = div()
                    .whitespace_nowrap()
                    .text_xs()
                    .text_color(ansi_fg(sp.1, t.text_primary))
                    .child(if sp.0.is_empty() {
                        " ".to_string()
                    } else {
                        sp.0
                    });
                if sp.3 {
                    sd = sd.font_weight(FontWeight::BOLD);
                }
                row = row.child(sd);
            }
        }
        screen = screen.child(row);
    }

    div()
        .id("workspace-terminal-pane")
        .debug_selector(|| "workspace-terminal-pane".to_string())
        .track_focus(&this.terminal_focus)
        .on_key_down(cx.listener(|this, ev: &gpui::KeyDownEvent, _window, cx| {
            this.handle_terminal_key(ev, cx);
        }))
        .w_full()
        .flex_1()
        .min_h_0()
        .flex()
        .flex_col()
        .child(toolbar)
        .children(err_notice)
        .child(screen)
        .into_any_element()
}
