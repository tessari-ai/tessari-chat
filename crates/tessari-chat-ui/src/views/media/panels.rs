//! Advanced controls (aspect, seed, turbo, accelerator, memory) and Media settings sub-view.

use gpui::{
    div, px, Context, FontWeight, InteractiveElement, IntoElement, ParentElement, Role,
    StatefulInteractiveElement, Styled,
};
use gpui_component::{h_flex, v_flex};

use super::controls;
use super::menus::{action_button, section_label};
use super::messages::MediaMsg;
use super::model::StudioMode;
use super::{store, text};
use crate::theme::Theme;
use crate::views::RootView;

pub(crate) fn advanced_panel(
    this: &RootView,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> gpui::AnyElement {
    let d = this.media.model.draft();
    let mut col = v_flex()
        .w_full()
        .p(px(12.0))
        .gap(px(8.0))
        .rounded(px(theme.radius_card))
        .border_1()
        .border_color(theme.colors.border)
        .bg(theme.colors.surface_raised)
        .child(section_label(text::ADVANCED_TITLE, theme));

    let mut aspect_row = h_flex().flex_wrap().gap(px(4.0));
    for (idx, (label, w, h)) in controls::aspect_presets().into_iter().enumerate() {
        if label == "Custom" {
            continue;
        }
        let sel: &'static str = Box::leak(format!("media-aspect-{idx}").into_boxed_str());
        aspect_row = aspect_row.child(action_button(
            sel,
            label,
            d.aspect_label == label,
            false,
            theme,
            move |this, window, cx| {
                this.dispatch_media(
                    MediaMsg::AspectSelected {
                        label: label.to_string(),
                        width: w,
                        height: h,
                    },
                    window,
                    cx,
                );
            },
            cx,
        ));
    }
    aspect_row = aspect_row.child(action_button(
        "media-aspect-swap",
        "Swap W/H",
        false,
        false,
        theme,
        |this, window, cx| {
            this.dispatch_media(MediaMsg::AspectSwapRequested, window, cx);
        },
        cx,
    ));
    col = col.child(aspect_row);

    col = col
        .child(
            h_flex()
                .w_full()
                .gap(px(4.0))
                .child(action_button(
                    "media-turbo-switch",
                    if d.turbo { "Turbo: ON" } else { "Turbo: OFF" },
                    d.turbo,
                    true,
                    theme,
                    |this, window, cx| {
                        let next = !this.media.model.draft().turbo;
                        this.dispatch_media(MediaMsg::TurboToggled(next), window, cx);
                    },
                    cx,
                ))
                .child(action_button(
                    "media-seed-lock",
                    match d.seed {
                        super::model::SeedMode::Fixed(_) => "Seed locked",
                        super::model::SeedMode::Random => "Seed random",
                    },
                    matches!(d.seed, super::model::SeedMode::Fixed(_)),
                    true,
                    theme,
                    |this, window, cx| {
                        this.dispatch_media(MediaMsg::SeedLockToggled, window, cx);
                    },
                    cx,
                )),
        )
        .child(
            h_flex()
                .gap(px(4.0))
                .child(action_button(
                    "media-acc-off",
                    "Accelerator Off",
                    matches!(d.accelerator, super::model::AcceleratorChoice::Off),
                    false,
                    theme,
                    |this, window, cx| {
                        this.dispatch_media(
                            MediaMsg::AcceleratorSelected(super::model::AcceleratorChoice::Off),
                            window,
                            cx,
                        );
                    },
                    cx,
                ))
                .child(action_button(
                    "media-acc-turbo",
                    "Turbo 8-step",
                    matches!(d.accelerator, super::model::AcceleratorChoice::Turbo8Step),
                    false,
                    theme,
                    |this, window, cx| {
                        this.dispatch_media(
                            MediaMsg::AcceleratorSelected(
                                super::model::AcceleratorChoice::Turbo8Step,
                            ),
                            window,
                            cx,
                        );
                    },
                    cx,
                )),
        );

    if matches!(this.media.model.mode, StudioMode::TextToSpeech)
        || this.media.model.modality == super::model::ModalityTab::Audios
    {
        col = col.child(section_label("Voice preset", theme)).child(
            div()
                .w_full()
                .rounded(px(theme.radius_interactive))
                .border_1()
                .border_color(theme.colors.border)
                .bg(theme.colors.surface_base)
                .p(px(6.0))
                .child(gpui_component::input::Input::new(&this.media.inputs.voice).h(px(30.0))),
        );
    }

    col = col.child(super::memoryui::memory_controls(this, theme, cx));
    col.into_any_element()
}

pub(crate) fn settings_subview(
    this: &RootView,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> gpui::AnyElement {
    let mut col = v_flex()
        .id("media-settings-subview")
        .debug_selector(|| "media-settings-subview".to_string())
        .w_full()
        .p(px(16.0))
        .gap(px(12.0))
        .rounded(px(theme.radius_card))
        .border_1()
        .border_color(theme.colors.border)
        .bg(theme.colors.surface_raised)
        .child(
            div()
                .text_base()
                .font_weight(FontWeight::BOLD)
                .text_color(theme.colors.text_primary)
                .child(text::SETTINGS_TITLE),
        )
        .child(
            div()
                .text_xs()
                .text_color(theme.colors.text_secondary)
                .child(format!(
                    "Settings schema version {} · atomic saves and per-modality drafts.",
                    store::SETTINGS_SCHEMA_VERSION
                )),
        )
        .child(
            h_flex()
                .gap(px(8.0))
                .child(action_button(
                    "media-settings-save",
                    "Save settings",
                    false,
                    false,
                    theme,
                    |this, window, cx| {
                        let cur = this.media.model.draft().memory_offload;
                        this.dispatch_media(MediaMsg::MemoryOffloadSelected(cur), window, cx);
                    },
                    cx,
                ))
                .child(action_button(
                    "media-settings-reset",
                    text::RESET,
                    false,
                    false,
                    theme,
                    |this, window, cx| {
                        this.dispatch_media(MediaMsg::SettingsResetRequested, window, cx);
                    },
                    cx,
                )),
        );
    if let Some(note) = &this.media.model.settings_notice {
        col = col.child(
            div()
                .id("media-settings-status-note")
                .role(Role::Status)
                .text_xs()
                .text_color(theme.colors.text_secondary)
                .child(note.clone()),
        );
    }
    col.child(super::memoryui::memory_controls(this, theme, cx))
        .into_any_element()
}
