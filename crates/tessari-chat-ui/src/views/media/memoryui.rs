//! Memory policy, offload, free-memory and keep-loaded switch controls.

use gpui::px;
use gpui::{
    div, Context, InteractiveElement, IntoElement, ParentElement, Role, StatefulInteractiveElement,
    Styled,
};
use gpui_component::{h_flex, v_flex};

use super::menus::{action_button, section_label};
use super::messages::MediaMsg;
use super::model::{IdleUnloadChoice, MemoryFreeChoice, MemoryOffloadChoice};
use super::text;
use crate::theme::Theme;
use crate::views::RootView;

pub(crate) fn memory_controls(
    this: &RootView,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> gpui::AnyElement {
    let d = this.media.model.draft();
    let mut col = v_flex()
        .w_full()
        .gap(px(8.0))
        .child(section_label(text::MEMORY_TITLE, theme));

    col = col.child(section_label("Offload policy", theme));
    col = col.child(
        h_flex().flex_wrap().gap(px(4.0)).children(
            MemoryOffloadChoice::all()
                .into_iter()
                .enumerate()
                .map(|(i, c)| {
                    let sel: &'static str =
                        Box::leak(format!("media-offload-{i}").into_boxed_str());
                    action_button(
                        sel,
                        c.label(),
                        d.memory_offload == c,
                        false,
                        theme,
                        move |this, w, cx| {
                            this.dispatch_media(MediaMsg::MemoryOffloadSelected(c), w, cx);
                        },
                        cx,
                    )
                }),
        ),
    );

    col = col.child(section_label("Free memory policy", theme));
    let free_sel = |c: MemoryFreeChoice| match c {
        MemoryFreeChoice::OnlyIfNeeded => "media-free-if-needed",
        MemoryFreeChoice::Always => "media-free-always",
        MemoryFreeChoice::Never => "media-free-never",
    };
    col = col.child(h_flex().flex_wrap().gap(px(4.0)).children(
        MemoryFreeChoice::all().into_iter().map(|c| {
            action_button(
                free_sel(c),
                c.label(),
                d.free_memory == c,
                false,
                theme,
                move |this, w, cx| {
                    this.dispatch_media(MediaMsg::FreeMemorySelected(c), w, cx);
                },
                cx,
            )
        }),
    ));

    col = col.child(section_label("Idle unload timer", theme));
    col = col.child(
        h_flex().flex_wrap().gap(px(4.0)).children(
            IdleUnloadChoice::all()
                .into_iter()
                .enumerate()
                .map(|(i, c)| {
                    let sel: &'static str = Box::leak(format!("media-idle-{i}").into_boxed_str());
                    action_button(
                        sel,
                        c.label(),
                        d.idle_unload == c,
                        false,
                        theme,
                        move |this, w, cx| {
                            this.dispatch_media(MediaMsg::IdleUnloadSelected(c), w, cx);
                        },
                        cx,
                    )
                }),
        ),
    );

    let keep_label = format!(
        "Keep the model loaded: {}",
        if d.keep_loaded { "On" } else { "Off" }
    );
    col = col.child(
        div()
            .id("media-keep-loaded-switch")
            .debug_selector(|| "media-keep-loaded-switch".to_string())
            .role(Role::Switch)
            .aria_label(text::MEMORY_TITLE)
            .aria_value(keep_label.clone())
            .aria_selected(d.keep_loaded)
            .cursor_pointer()
            .w_full()
            .min_h(px(34.0))
            .px(px(10.0))
            .rounded(px(theme.radius_interactive))
            .border_1()
            .border_color(if d.keep_loaded {
                theme.colors.accent
            } else {
                theme.colors.border
            })
            .bg(theme.colors.surface_base)
            .text_color(theme.colors.text_primary)
            .text_sm()
            .flex()
            .items_center()
            .justify_between()
            .on_click(cx.listener(|this, _e, window, cx| {
                let next = !this.media.model.draft().keep_loaded;
                this.dispatch_media(MediaMsg::KeepLoadedToggled(next), window, cx);
            }))
            .child("Keep the model loaded")
            .child(keep_label),
    );
    col.into_any_element()
}
