//! Prompt & Photoshoot builder drawer: LLM compose preview-before-apply and manual templates.

use gpui::{
    div, px, Context, FontWeight, InteractiveElement, IntoElement, ParentElement, Role,
    StatefulInteractiveElement, Styled,
};
use gpui_component::input::Input;
use gpui_component::{h_flex, v_flex};
use tessari_chat_engine::prompt::package::GuideLang;

use super::menus::{action_button, field_block, input_box};
use super::messages::MediaMsg;
use super::model::BuilderTab;
use super::text;
use crate::theme::Theme;
use crate::views::RootView;

fn tab_btn(
    id: &str,
    sel: &str,
    label: &str,
    selected: bool,
    theme: &Theme,
    cx: &mut Context<RootView>,
    tab: BuilderTab,
) -> impl IntoElement {
    let s = sel.to_string();
    super::super::page_tabs::page_tab_button(id, label, selected, theme)
        .debug_selector(move || s.clone())
        .on_click(cx.listener(move |this, _e, window, cx| {
            this.dispatch_media(MediaMsg::BuilderTabSelected(tab), window, cx);
        }))
}

pub(crate) fn builder_drawer(
    this: &RootView,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> gpui::AnyElement {
    let m = &this.media.model;
    let t = theme.colors;
    let mut root = v_flex()
        .id("media-builder-drawer")
        .debug_selector(|| "media-builder-drawer".to_string())
        .w(px(340.0))
        .flex_none()
        .h_full()
        .overflow_y_scroll()
        .p(px(12.0))
        .gap(px(10.0))
        .rounded(px(theme.radius_card))
        .border_1()
        .border_color(t.border)
        .bg(t.surface_raised)
        .child(
            h_flex()
                .w_full()
                .items_center()
                .justify_between()
                .child(
                    div()
                        .text_base()
                        .font_weight(FontWeight::BOLD)
                        .text_color(t.text_primary)
                        .child(text::PROMPT_BUILDER),
                )
                .child(action_button(
                    "media-builder-close",
                    "Close",
                    false,
                    false,
                    theme,
                    |this, window, cx| {
                        this.dispatch_media(MediaMsg::BuilderToggled(false), window, cx);
                    },
                    cx,
                )),
        )
        .child(
            h_flex()
                .w_full()
                .gap(px(6.0))
                .child(tab_btn(
                    "builder-tab-llm-btn",
                    "media-builder-tab-llm",
                    BuilderTab::LlmCompose.label(),
                    m.builder_tab == BuilderTab::LlmCompose,
                    theme,
                    cx,
                    BuilderTab::LlmCompose,
                ))
                .child(tab_btn(
                    "builder-tab-manual-btn",
                    "media-builder-tab-manual",
                    BuilderTab::ManualTemplates.label(),
                    m.builder_tab == BuilderTab::ManualTemplates,
                    theme,
                    cx,
                    BuilderTab::ManualTemplates,
                )),
        );

    match m.builder_tab {
        BuilderTab::LlmCompose => {
            let idea_input = Input::new(&this.media.inputs.idea).h(px(34.0));
            root = root
                .child(field_block(
                    "Idea for compose",
                    input_box("media-idea-input", idea_input, theme),
                    theme,
                ))
                .child(
                    h_flex()
                        .gap(px(6.0))
                        .child(action_button(
                            "media-lang-en",
                            "EN guide",
                            m.builder_lang == GuideLang::En,
                            false,
                            theme,
                            |this, window, cx| {
                                this.dispatch_media(
                                    MediaMsg::BuilderLangSelected(GuideLang::En),
                                    window,
                                    cx,
                                );
                            },
                            cx,
                        ))
                        .child(action_button(
                            "media-lang-ru",
                            "RU guide",
                            m.builder_lang == GuideLang::Ru,
                            false,
                            theme,
                            |this, window, cx| {
                                this.dispatch_media(
                                    MediaMsg::BuilderLangSelected(GuideLang::Ru),
                                    window,
                                    cx,
                                );
                            },
                            cx,
                        )),
                )
                .child(action_button(
                    "media-compose-btn",
                    if m.composing {
                        "Composing…"
                    } else {
                        "Compose prompt"
                    },
                    m.composing,
                    false,
                    theme,
                    |this, window, cx| {
                        this.dispatch_media(MediaMsg::ComposeRequested, window, cx);
                    },
                    cx,
                ));
            if m.composing {
                root = root.child(action_button(
                    "media-compose-cancel",
                    "Cancel compose",
                    false,
                    false,
                    theme,
                    |this, window, cx| {
                        this.dispatch_media(MediaMsg::ComposeCancelled, window, cx);
                    },
                    cx,
                ));
            }
            if let Some(err) = &m.builder_error {
                root = root.child(
                    div()
                        .id("media-builder-error")
                        .debug_selector(|| "media-builder-error".to_string())
                        .role(Role::Status)
                        .aria_label(err.clone())
                        .text_xs()
                        .text_color(t.error)
                        .child(err.clone()),
                );
            }
            if let Some(pkg) = &m.builder_preview {
                let preview = v_flex()
                    .id("media-builder-preview")
                    .debug_selector(|| "media-builder-preview".to_string())
                    .role(Role::Group)
                    .aria_label("Parsed prompt package preview")
                    .w_full()
                    .p(px(10.0))
                    .gap(px(8.0))
                    .rounded(px(theme.radius_interactive))
                    .border_1()
                    .border_color(t.accent)
                    .bg(t.surface_base)
                    .child(
                        div()
                            .text_xs()
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(t.accent)
                            .child("Preview ready — your draft is unchanged until you apply"),
                    )
                    .child(
                        div()
                            .text_sm()
                            .text_color(t.text_primary)
                            .child(pkg.main_prompt.clone()),
                    )
                    .child(div().text_xs().text_color(t.text_secondary).child(format!(
                        "{} scenes · {}×{} · Turbo {}",
                        pkg.count,
                        pkg.width,
                        pkg.height,
                        if pkg.turbo { "ON" } else { "OFF" }
                    )))
                    .child(
                        h_flex()
                            .w_full()
                            .gap(px(6.0))
                            .child(action_button(
                                "media-preview-apply",
                                text::APPLY_TO_STUDIO,
                                true,
                                false,
                                theme,
                                |this, window, cx| {
                                    this.dispatch_media(MediaMsg::PreviewApplyPressed, window, cx);
                                },
                                cx,
                            ))
                            .child(action_button(
                                "media-preview-discard",
                                "Discard preview",
                                false,
                                false,
                                theme,
                                |this, window, cx| {
                                    this.dispatch_media(
                                        MediaMsg::PreviewDiscardPressed,
                                        window,
                                        cx,
                                    );
                                },
                                cx,
                            )),
                    );
                root = root.child(preview);
            }
        }
        BuilderTab::ManualTemplates => {
            root = root.child(super::manualui::manual_templates_body(this, theme, cx));
        }
    }

    root.into_any_element()
}
