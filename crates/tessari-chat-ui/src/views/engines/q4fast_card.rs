//! Cards for qwen4_fast and Basalt engines on the Engines page.

use gpui::{
    div, px, Context, FontWeight, InteractiveElement, IntoElement, ParentElement, SharedString,
    Styled,
};
use gpui_component::{
    button::{Button, ButtonVariants},
    h_flex, v_flex, Disableable,
};

use crate::theme::Theme;
use crate::views::RootView;

pub(super) fn button_wrap(id: &str, child: impl IntoElement) -> gpui::Stateful<gpui::Div> {
    div()
        .id(SharedString::from(id.to_string()))
        .debug_selector(|| id.to_string())
        .child(child)
}

fn card_shell(
    theme: &Theme,
    info: impl IntoElement,
    buttons: impl IntoElement,
) -> gpui::AnyElement {
    let t = theme.colors;
    h_flex()
        .w_full()
        .items_center()
        .gap(px(theme.space_3))
        .rounded(px(theme.radius_card))
        .border_1()
        .border_color(t.border)
        .px_4()
        .py_3()
        .bg(t.surface_raised)
        .child(div().flex_1().min_w_0().child(info))
        .child(div().flex_shrink_0().child(buttons))
        .into_any_element()
}

pub(super) fn q4fast_engine_card(
    this: &RootView,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> gpui::AnyElement {
    let t = theme.colors;
    let busy = this.state.engine_busy;
    let installed = this.state.q4fast_installed;
    let status_text = if installed {
        if this.state.q4fast_version.is_empty() {
            "Installed".to_string()
        } else {
            format!("{} · Installed", this.state.q4fast_version)
        }
    } else {
        "Not installed".to_string()
    };
    let mut info = v_flex()
        .flex_1()
        .gap(px(2.0))
        .child(
            div()
                .text_sm()
                .font_weight(FontWeight::MEDIUM)
                .text_color(t.text_primary)
                .child(format!("qwen4_fast - {status_text}")),
        )
        .child(
            div()
                .text_xs()
                .text_color(t.text_secondary)
                .child("Metal iq3_xxs track: text-only, single chat, no cross-turn prefix cache. Install fetches runtime only (~140 KB); packs: Model Search -> qwen4_fast."),
        );
    if !this.state.q4fast_note.is_empty() {
        info = info.child(
            div()
                .id("q4fast-note")
                .debug_selector(|| "q4fast-update-note".to_string())
                .text_xs()
                .text_color(t.text_secondary)
                .child(this.state.q4fast_note.clone()),
        );
    }

    let mut buttons = h_flex().gap(px(theme.space_2));
    if !installed {
        buttons = buttons.child(button_wrap(
            "q4fast-install",
            Button::new("q4fast-install-btn")
                .label("Install")
                .primary()
                .disabled(busy)
                .on_click(cx.listener(|this, _e, _w, cx| this.install_q4fast(cx))),
        ));
    } else {
        buttons = buttons.child(button_wrap(
            "q4fast-check-update",
            Button::new("q4fast-check-update-btn")
                .label("Check for updates")
                .outline()
                .disabled(busy)
                .on_click(cx.listener(|this, _e, _w, cx| this.check_q4fast_updates(cx))),
        ));
        if let Some(ver) = &this.state.q4fast_update_available {
            buttons = buttons.child(button_wrap(
                "q4fast-install-update",
                Button::new("q4fast-install-update-btn")
                    .label(format!("Install update {ver}"))
                    .primary()
                    .disabled(busy)
                    .on_click(cx.listener(|this, _e, _w, cx| this.install_q4fast(cx))),
            ));
        }
    }
    card_shell(theme, info, buttons)
}

pub(super) fn basalt_engine_card(
    this: &RootView,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> gpui::AnyElement {
    let t = theme.colors;
    let supported = crate::model_packs::pack_download_allowed(true, std::env::consts::OS);
    let installed = supported && this.state.basalt_installed;
    let status_text = if !supported {
        "Windows/Linux only"
    } else if installed {
        "Installed"
    } else {
        "Not installed"
    };
    let mut info = v_flex()
        .flex_1()
        .gap(px(2.0))
        .child(
            div()
                .text_sm()
                .font_weight(FontWeight::MEDIUM)
                .text_color(t.text_primary)
                .child(format!("Basalt - {status_text}")),
        )
        .child(
            div()
                .text_xs()
                .text_color(t.text_secondary)
                .child("Blackwell inference for .basalt packs (MTP / DFlash2)."),
        );
    if !supported {
        info = info.child(
            div()
                .id("basalt-platform-note")
                .debug_selector(|| "basalt-platform-note".to_string())
                .text_xs()
                .text_color(t.text_secondary)
                .child("Basalt runs on NVIDIA Blackwell GPUs on Windows or Linux (not supported on macOS). Remote servers: connect via Remote below."),
        );
    } else {
        info = info.child(
            div()
                .text_xs()
                .text_color(t.text_secondary)
                .child("Needs uv on PATH for Python setup; model packs download separately in Model Search -> Basalt."),
        );
        if !this.state.basalt_note.is_empty() {
            info = info.child(
                div()
                    .id("basalt-note")
                    .debug_selector(|| "basalt-update-note".to_string())
                    .text_xs()
                    .text_color(t.text_secondary)
                    .child(this.state.basalt_note.clone()),
            );
        }
    }

    let mut buttons = h_flex().gap(px(theme.space_2));
    if supported {
        let busy = this.state.engine_busy;
        if !installed {
            buttons = buttons.child(button_wrap(
                "basalt-install",
                Button::new("basalt-install-btn")
                    .label("Install")
                    .primary()
                    .disabled(busy)
                    .on_click(cx.listener(|this, _e, _w, cx| this.install_basalt(cx))),
            ));
        } else {
            buttons = buttons.child(button_wrap(
                "basalt-check-update",
                Button::new("basalt-check-update-btn")
                    .label("Check for updates")
                    .outline()
                    .disabled(busy)
                    .on_click(cx.listener(|this, _e, _w, cx| this.check_basalt_updates(cx))),
            ));
            if let Some(ver) = &this.state.basalt_update_available {
                buttons = buttons.child(button_wrap(
                    "basalt-install-update",
                    Button::new("basalt-install-update-btn")
                        .label(format!("Install update {ver}"))
                        .primary()
                        .disabled(busy)
                        .on_click(cx.listener(|this, _e, _w, cx| this.install_basalt(cx))),
                ));
            }
        }
    }
    card_shell(theme, info, buttons)
}
