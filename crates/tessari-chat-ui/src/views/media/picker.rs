//! Mode dropdown and model selector with fit badges, quant pills, LocalOnly download guard and license info.

use gpui::{
    div, px, Context, FontWeight, InteractiveElement, IntoElement, ParentElement, Role,
    StatefulInteractiveElement, Styled,
};
use gpui_component::{h_flex, v_flex};

use super::controls;
use super::menus::{action_button, field_block, section_label};
use super::messages::MediaMsg;
use super::model::{CloseReason, OpenMenu, StudioMode};
use super::sections;
use super::text;
use crate::theme::Theme;
use crate::views::glass::ui_icon;
use crate::views::RootView;

pub(crate) fn mode_slug(m: StudioMode) -> &'static str {
    match m {
        StudioMode::CreateImages => "create-images",
        StudioMode::Photoshoot => "photoshoot",
        StudioMode::SceneSeries => "scene-series",
        StudioMode::Collage2x2 => "collage",
        StudioMode::EditImage => "edit-image",
        StudioMode::BatchPhotoEdit => "batch-edit",
        StudioMode::CreateVideo => "create-video",
        StudioMode::EditVideo => "edit-video",
        StudioMode::TextToSpeech => "speech",
        StudioMode::Music => "music",
        StudioMode::SoundEffects => "sfx",
    }
}

pub(crate) fn mode_dropdown(
    this: &RootView,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> impl IntoElement {
    let m = &this.media.model;
    let open = m.open_menu == Some(OpenMenu::Mode);
    let modes =
        controls::modes_for_model(m.modality, m.selected_catalog_row().map(|r| &r.descriptor));
    let current_label = m.mode.label();

    let mut col = v_flex().w_full().gap(px(6.0)).child(
        div()
            .id("media-mode-trigger")
            .debug_selector(|| "media-mode-trigger".to_string())
            .role(Role::Button)
            .aria_label(format!("Mode: {current_label}"))
            .aria_expanded(open)
            .cursor_pointer()
            .w_full()
            .min_h(px(36.0))
            .px(px(12.0))
            .rounded(px(theme.radius_interactive))
            .border_1()
            .border_color(theme.colors.border)
            .bg(theme.colors.surface_base)
            .text_color(theme.colors.text_primary)
            .flex()
            .items_center()
            .justify_between()
            .on_click(cx.listener(move |this, _e, window, cx| {
                let msg = if this.media.model.open_menu == Some(OpenMenu::Mode) {
                    MediaMsg::MenuDismissed(CloseReason::Toggled)
                } else {
                    MediaMsg::MenuOpened(OpenMenu::Mode)
                };
                this.dispatch_media(msg, window, cx);
            }))
            .child(
                div()
                    .font_weight(FontWeight::SEMIBOLD)
                    .child(current_label.to_string()),
            )
            .child(ui_icon("chevron-down", 14.0, theme.colors.text_secondary)),
    );

    if open {
        let mut list = v_flex()
            .w_full()
            .gap(px(4.0))
            .p(px(6.0))
            .rounded(px(theme.radius_card))
            .border_1()
            .border_color(theme.colors.border)
            .bg(theme.colors.surface_raised);
        for mode in modes {
            let sel: &'static str =
                Box::leak(format!("media-mode-opt-{}", mode_slug(mode)).into_boxed_str());
            list = list.child(action_button(
                sel,
                mode.label(),
                m.mode == mode,
                false,
                theme,
                move |this, window, cx| {
                    this.dispatch_media(MediaMsg::ModeSelected(mode), window, cx);
                },
                cx,
            ));
        }
        col = col.child(list);
    }
    field_block("Mode", col, theme)
}

pub(crate) fn model_picker(
    this: &RootView,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> gpui::AnyElement {
    let m = &this.media.model;
    let t = theme.colors;
    let mut col = v_flex()
        .w_full()
        .gap(px(8.0))
        .child(section_label(text::AVAILABLE_SECTION, theme));

    let groups = sections::catalog_sections(&m.catalog, m.modality, m.mode);
    let total_placed: usize = groups
        .iter()
        .flat_map(|(_, role_groups)| role_groups.iter())
        .map(|(_, idxs)| idxs.len())
        .sum();

    if total_placed == 0 {
        col =
            col.child(div().text_xs().text_color(t.text_secondary).child(
                "No local models indexed for this modality yet. Download or import weights.",
            ));
    }

    for (section, role_groups) in groups {
        let mut group_col = v_flex()
            .w_full()
            .gap(px(6.0))
            .id(sections::section_group_selector(section))
            .debug_selector(move || sections::section_group_selector(section).to_string())
            .role(Role::Group)
            .aria_label(format!("{} section", section.label()))
            .child(
                div()
                    .text_sm()
                    .font_weight(FontWeight::SEMIBOLD)
                    .text_color(t.text_primary)
                    .child(section.label().to_string()),
            );
        for (role, idxs) in role_groups {
            group_col = group_col.child(
                div()
                    .id(gpui::SharedString::from(format!(
                        "media-role-heading-{}-{}",
                        section.dir_name(),
                        role.subdir()
                    )))
                    .role(Role::Heading)
                    .aria_label(role.label().to_string())
                    .text_xs()
                    .font_weight(FontWeight::SEMIBOLD)
                    .text_color(t.text_secondary)
                    .child(role.label().to_string()),
            );
            for idx in idxs {
                if let Some(row) = m.catalog.get(idx) {
                    group_col = group_col.child(super::rowcard::model_row_card(row, m, theme, cx));
                }
            }
        }
        col = col.child(group_col);
    }

    let import_leak = "media-import-local";
    let folder_leak = "media-add-folder";
    col = col.child(
        h_flex()
            .w_full()
            .gap(px(6.0))
            .child(action_button(
                import_leak,
                text::IMPORT_LOCAL_MODEL,
                false,
                false,
                theme,
                |this, window, cx| {
                    this.dispatch_media(MediaMsg::ImportLocalModelClicked, window, cx);
                },
                cx,
            ))
            .child(action_button(
                folder_leak,
                text::ADD_LOCAL_FOLDER,
                false,
                false,
                theme,
                |this, window, cx| {
                    this.dispatch_media(MediaMsg::AddLocalFolderClicked, window, cx);
                },
                cx,
            )),
    );
    col.into_any_element()
}
