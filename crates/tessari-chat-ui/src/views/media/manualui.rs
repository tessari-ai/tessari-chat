//! Manual templates tab body of the Media Studio builder drawer (styles, counts, 20 scene boxes, anchor).

use gpui::{div, px, Context, InteractiveElement, IntoElement, ParentElement, Styled};
use gpui_component::input::Input;
use gpui_component::{h_flex, v_flex};
use tessari_chat_engine::prompt::anchor::AnchorMode;

use super::composer;
use super::menus::{action_button, field_block, input_box, section_label};
use super::messages::MediaMsg;
use crate::theme::Theme;
use crate::views::RootView;

pub(crate) fn manual_templates_body(
    this: &RootView,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> gpui::AnyElement {
    let m = &this.media.model;
    let t = theme.colors;
    let mut root = v_flex().w_full().gap(px(10.0));
    let style_input = Input::new(&this.media.inputs.style).h(px(34.0));
    root = root.child(field_block(
        "Style and film look",
        input_box("media-style-input", style_input, theme),
        theme,
    ));
    root = root.child(section_label("Number of scenes (1-20)", theme));
    let mut count_row = h_flex().gap(px(4.0));
    for n in [1u32, 4, 8, 12, 20] {
        let sel: &'static str = Box::leak(format!("media-count-{n}").into_boxed_str());
        count_row = count_row.child(action_button(
            sel,
            &n.to_string(),
            m.draft().count == n,
            false,
            theme,
            move |this, window, cx| {
                this.dispatch_media(MediaMsg::CountEdited(n), window, cx);
            },
            cx,
        ));
    }
    root = root.child(count_row);
    root = root.child(
        h_flex()
            .w_full()
            .gap(px(6.0))
            .child(action_button(
                "media-auto-shots",
                "Fill auto shots",
                false,
                false,
                theme,
                |this, window, cx| {
                    this.dispatch_media(MediaMsg::FillAutoShotsPressed, window, cx);
                },
                cx,
            ))
            .child(action_button(
                "media-variety-toggle",
                if m.draft().composition_variety {
                    "Variety: On"
                } else {
                    "Variety: Off"
                },
                m.draft().composition_variety,
                true,
                theme,
                |this, window, cx| {
                    let next = !this.media.model.draft().composition_variety;
                    this.dispatch_media(MediaMsg::CompositionVarietyToggled(next), window, cx);
                },
                cx,
            )),
    );
    let count = m.draft().count.clamp(1, 20);
    for idx in 0..usize::try_from(count).unwrap_or(20) {
        if let Some(ent) = this.media.inputs.scenes.get(idx) {
            let sel: &'static str = Box::leak(format!("media-scene-box-{idx}").into_boxed_str());
            root = root.child(field_block(
                &format!("Scene box {}", idx + 1),
                input_box(sel, Input::new(ent).h(px(32.0)), theme),
                theme,
            ));
        }
    }
    let anchor = m.draft().anchor;
    root = root.child(section_label("Series anchor", theme));
    root = root.child(
        h_flex()
            .w_full()
            .gap(px(4.0))
            .child(action_button(
                "media-anchor-none",
                "None",
                anchor == AnchorMode::None,
                false,
                theme,
                |this, window, cx| {
                    this.dispatch_media(MediaMsg::AnchorSelected(AnchorMode::None), window, cx);
                },
                cx,
            ))
            .child(action_button(
                "media-anchor-full",
                "Full frame",
                anchor == AnchorMode::FullFrame,
                false,
                theme,
                |this, window, cx| {
                    this.dispatch_media(
                        MediaMsg::AnchorSelected(AnchorMode::FullFrame),
                        window,
                        cx,
                    );
                },
                cx,
            ))
            .child(action_button(
                "media-anchor-portrait",
                "Portrait",
                anchor == AnchorMode::PortraitHeadShoulders,
                false,
                theme,
                |this, window, cx| {
                    this.dispatch_media(
                        MediaMsg::AnchorSelected(AnchorMode::PortraitHeadShoulders),
                        window,
                        cx,
                    );
                },
                cx,
            )),
    );
    let preview_text = match composer::anchor_crop_box(m.draft().width, m.draft().height, anchor) {
        Some((l, tp, r, b)) => format!("Anchor crop box: ({l}, {tp}) to ({r}, {b})"),
        None => "Anchor preview: reference-free generation".to_string(),
    };
    root = root.child(
        div()
            .id("media-anchor-preview")
            .debug_selector(|| "media-anchor-preview".to_string())
            .text_xs()
            .text_color(t.text_secondary)
            .child(preview_text),
    );
    root.into_any_element()
}
