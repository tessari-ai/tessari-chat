//! Media Studio GPUI page scaffold, modality tabs via `page_tab_button` (`R-009`) and results pane.

use std::sync::Arc;

use gpui::{
    div, px, Context, FontWeight, InteractiveElement, IntoElement, ParentElement,
    StatefulInteractiveElement, Styled, Window,
};
use gpui_component::{h_flex, v_flex};

use super::bridge;
use super::effects::MediaEffect;
use super::inputsui::{sync_media_inputs, MediaInputs};
use super::messages::MediaMsg;
use super::model::{MediaStudioModel, ModalityTab, StudioSubView};
use super::ports::{MediaEventSink, MediaRuntimePort};
use super::text;
use super::{builderui, panels, picker, promptui};
use crate::theme::Theme;
use crate::views::RootView;

pub(crate) struct MediaPanelState {
    pub(crate) model: MediaStudioModel,
    pub(crate) inputs: MediaInputs,
    pub(crate) trigger_focus: gpui::FocusHandle,
    pub(crate) menu_focus: gpui::FocusHandle,
    pub(crate) runtime: Option<Arc<dyn MediaRuntimePort>>,
    pub(crate) last_effects: Vec<MediaEffect>,
    pub(crate) sink: MediaEventSink,
    _rx_task: gpui::Task<()>,
}

impl MediaPanelState {
    pub(crate) fn new(window: &mut Window, cx: &mut Context<RootView>) -> Self {
        let (sink, task) = bridge::media_event_channel(cx);
        Self {
            model: MediaStudioModel::default(),
            inputs: MediaInputs::new(window, cx),
            trigger_focus: cx.focus_handle(),
            menu_focus: cx.focus_handle(),
            runtime: None,
            last_effects: Vec::new(),
            sink,
            _rx_task: task,
        }
    }
}

fn modality_tab(
    tab: ModalityTab,
    sel: &'static str,
    current: ModalityTab,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> impl IntoElement {
    let label = tab.label();
    super::super::page_tabs::page_tab_button(sel, label, tab == current, theme)
        .debug_selector(move || sel.to_string())
        .on_click(cx.listener(move |this, _e, window, cx| {
            this.dispatch_media(MediaMsg::ModalitySelected(tab), window, cx);
        }))
}

pub fn media_studio_panel(
    this: &mut RootView,
    theme: &Theme,
    window: &mut Window,
    cx: &mut Context<RootView>,
) -> gpui::AnyElement {
    this.media.model.route_active = true;
    sync_media_inputs(&mut this.media.inputs, &this.media.model, window, cx);
    let m = &this.media.model;
    let t = theme.colors;
    let sub = m.sub_view;

    let root = v_flex()
        .id("media-studio-panel")
        .debug_selector(|| "media-studio-panel".to_string())
        .w_full()
        .flex_1()
        .min_w_0()
        .min_h_0()
        .h_full()
        .p(px(theme.space_4))
        .gap(px(theme.space_3))
        .child(
            h_flex().w_full().items_center().justify_between().child(
                h_flex()
                    .items_center()
                    .gap(px(theme.space_3))
                    .child(
                        div()
                            .text_base()
                            .font_weight(FontWeight::BOLD)
                            .text_color(t.text_primary)
                            .child(text::STUDIO_TITLE),
                    )
                    .child(
                        super::super::page_tabs::page_tab_button(
                            "media-sub-studio-btn",
                            "Studio",
                            sub == StudioSubView::Studio,
                            theme,
                        )
                        .debug_selector(|| "media-subview-studio".to_string())
                        .on_click(cx.listener(|this, _e, window, cx| {
                            this.dispatch_media(
                                MediaMsg::SubViewSelected(StudioSubView::Studio),
                                window,
                                cx,
                            );
                        })),
                    )
                    .child(
                        super::super::page_tabs::page_tab_button(
                            "media-sub-settings-btn",
                            text::SETTINGS_TITLE,
                            sub == StudioSubView::Settings,
                            theme,
                        )
                        .debug_selector(|| "media-subview-settings".to_string())
                        .on_click(cx.listener(|this, _e, window, cx| {
                            this.dispatch_media(
                                MediaMsg::SubViewSelected(StudioSubView::Settings),
                                window,
                                cx,
                            );
                        })),
                    ),
            ),
        )
        .child(
            h_flex()
                .w_full()
                .gap(px(theme.space_2))
                .child(modality_tab(
                    ModalityTab::Images,
                    "media-modality-images",
                    m.modality,
                    theme,
                    cx,
                ))
                .child(modality_tab(
                    ModalityTab::Videos,
                    "media-modality-videos",
                    m.modality,
                    theme,
                    cx,
                ))
                .child(modality_tab(
                    ModalityTab::Audios,
                    "media-modality-audios",
                    m.modality,
                    theme,
                    cx,
                )),
        );

    if sub == StudioSubView::Settings {
        return root
            .child(panels::settings_subview(this, theme, cx))
            .into_any_element();
    }

    let mut cols = h_flex()
        .w_full()
        .flex_1()
        .min_h_0()
        .gap(px(theme.space_3))
        .child(
            v_flex()
                .id("media-left-scroll")
                .w(px(420.0))
                .flex_none()
                .h_full()
                .overflow_y_scroll()
                .gap(px(theme.space_3))
                .child(promptui::prompt_card(this, theme, cx))
                .child(picker::model_picker(this, theme, cx))
                .child(panels::advanced_panel(this, theme, cx)),
        );
    if m.builder_open {
        cols = cols.child(builderui::builder_drawer(this, theme, cx));
    }
    cols = cols.child(super::resultsui::results_pane(this, theme, cx));
    root.child(cols).into_any_element()
}
