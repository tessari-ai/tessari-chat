//! Inline create/edit form and preset logos for Cloud providers management.

use gpui::{
    div, px, Context, FontWeight, InteractiveElement, IntoElement, ParentElement, Role,
    SharedString, StatefulInteractiveElement, Styled,
};
use gpui_component::input::{Input, InputContentType};
use gpui_component::{h_flex, v_flex};
use tessari_chat_types::ProtocolFamily;

use super::server_view::{caption, input_box, text_button};
use super::RootView;
use crate::launch_cloud_reducer::{api_key_label, cleartext_warning_for, region_options};
use crate::launch_cloud_state::CloudBusyKind;
use crate::provider_icons::{provider_icon_bytes, provider_logo_px};
use crate::theme::Theme;

pub(crate) fn provider_logo_element(preset_id: &str, color: gpui::Hsla) -> gpui::Svg {
    gpui::svg()
        .data(provider_icon_bytes(preset_id))
        .w(px(provider_logo_px()))
        .h(px(provider_logo_px()))
        .flex_none()
        .text_color(color)
}

/// Compact logo + label chip button using Server tokens (`Role::Button` and `aria_label`).
pub(super) fn logo_chip_button(
    id: &str,
    label: &str,
    preset_id: &str,
    selected: bool,
    theme: &Theme,
) -> gpui::Stateful<gpui::Div> {
    let t = theme.colors;
    div()
        .id(SharedString::from(id.to_string()))
        .role(Role::Button)
        .aria_label(label.to_string())
        .cursor_pointer()
        .flex()
        .items_center()
        .gap(px(theme.space_2))
        .rounded(px(theme.radius_interactive))
        .px_2()
        .py_1p5()
        .text_sm()
        .font_weight(if selected {
            FontWeight::BOLD
        } else {
            FontWeight::NORMAL
        })
        .bg(t.surface_base)
        .border_1()
        .border_color(if selected { t.accent } else { t.border })
        .text_color(t.text_primary)
        .child(
            div()
                .id(SharedString::from(format!("logo-slot-{id}")))
                .debug_selector({
                    let p = preset_id.to_string();
                    move || format!("cloud-logo-{p}")
                })
                .child(provider_logo_element(preset_id, t.text_primary)),
        )
        .child(label.to_string())
}

fn label_text(text: impl Into<String>, theme: &Theme) -> gpui::Div {
    div()
        .text_sm()
        .font_weight(FontWeight::MEDIUM)
        .text_color(theme.colors.text_primary)
        .child(text.into())
}

fn inline_error(id: &str, text: String, theme: &Theme) -> gpui::AnyElement {
    div()
        .id(id.to_string())
        .role(Role::Status)
        .aria_label(format!("Error: {text}"))
        .text_xs()
        .text_color(theme.colors.error)
        .child(format!("Error: {text}"))
        .into_any_element()
}

pub(super) fn cloud_manage_form(
    this: &RootView,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> gpui::AnyElement {
    let t = theme.colors;
    let s = &this.cloud_ui;
    let form = &s.form;
    let editing_has_key = form
        .editing_id
        .as_ref()
        .and_then(|id| s.rows.iter().find(|r| &r.id == id))
        .map(|r| r.has_api_key)
        .unwrap_or(false);
    let (key_label, key_aria) = api_key_label(&form.preset_id, &form.base_url, editing_has_key);

    let mut col = v_flex()
        .id("cloud-form-panel")
        .debug_selector(|| "cloud-form-panel".to_string())
        .w_full()
        .min_w(px(0.0))
        .gap(px(theme.space_3))
        .rounded(px(theme.radius_card))
        .bg(t.surface_raised)
        .border_1()
        .border_color(t.border)
        .px_4()
        .py_3()
        .child(
            div()
                .text_sm()
                .font_weight(FontWeight::SEMIBOLD)
                .text_color(t.text_primary)
                .child(form.display_name.clone()),
        )
        .child(caption(
            "Unsaved edits are not applied until you click Save.".to_string(),
            theme,
        ))
        .child(
            v_flex()
                .w_full()
                .gap(px(theme.space_1))
                .child(label_text("Display name", theme))
                .child(input_box(&this.cloud_inputs.display_name, theme)),
        );

    let mut key_wrap = v_flex()
        .w_full()
        .min_w(px(0.0))
        .gap(px(theme.space_1))
        .id("cloud-api-key-group")
        .role(Role::Group)
        .aria_label(key_aria);
    key_wrap = key_wrap.child(label_text(key_label, theme)).child(
        div()
            .id("cloud-api-key-sel")
            .debug_selector(|| "cloud-api-key-input".to_string())
            .w_full()
            .min_w(px(0.0))
            .rounded(px(theme.radius_interactive))
            .border_1()
            .border_color(t.border)
            .bg(t.surface_base)
            .px_2()
            .py_1()
            .child(
                Input::new(&this.cloud_inputs.api_key)
                    .appearance(false)
                    .text_color(t.text_primary)
                    .content_type(InputContentType::Password)
                    .mask_toggle(),
            ),
    );
    if editing_has_key {
        key_wrap = key_wrap
            .child(caption("Saved key: ****".to_string(), theme))
            .child(caption(
                "Leave blank or keep **** to keep the saved key; enter a new key to replace it."
                    .to_string(),
                theme,
            ));
    }
    if let Some(err) = &s.api_key_error {
        key_wrap = key_wrap.child(inline_error("cloud-api-key-error", err.clone(), theme));
    }
    col = col.child(key_wrap);

    let mut url_wrap = v_flex().w_full().min_w(px(0.0)).gap(px(theme.space_1));
    url_wrap = url_wrap.child(label_text("Base URL", theme)).child(
        div()
            .id("cloud-base-url-sel")
            .debug_selector(|| "cloud-base-url-input".to_string())
            .w_full()
            .min_w(px(0.0))
            .child(input_box(&this.cloud_inputs.base_url, theme)),
    );
    if let Some(err) = &s.base_url_error {
        url_wrap = url_wrap.child(inline_error("cloud-base-url-error", err.clone(), theme));
    }
    let region_hint = tessari_chat_types::cloud_preset(&form.preset_id)
        .map(|p| p.region_hint.to_string())
        .unwrap_or_else(|| {
            "Custom endpoint: API requests go only to your configured Base URL.".to_string()
        });
    url_wrap = url_wrap.child(caption(region_hint, theme));
    if let Some(warn) = cleartext_warning_for(&form.base_url) {
        url_wrap = url_wrap.child(
            div()
                .id("cloud-cleartext-warning")
                .debug_selector(|| "cloud-cleartext-warning".to_string())
                .w_full()
                .min_w(px(0.0))
                .text_xs()
                .text_color(t.text_primary)
                .child(warn),
        );
    }
    let regions = region_options(&form.preset_id);
    if !regions.is_empty() {
        let mut r_row = h_flex()
            .flex_wrap()
            .gap(px(theme.space_2))
            .items_center()
            .child(caption("Region:".to_string(), theme));
        for (label, url) in regions {
            let slug = label.to_ascii_lowercase();
            let url_s = url.to_string();
            let sel_slug = slug.clone();
            r_row = r_row.child(
                text_button(
                    &format!("cloud-region-{slug}"),
                    label,
                    form.base_url == *url,
                    theme,
                )
                .debug_selector(move || format!("cloud-region-{sel_slug}"))
                .on_click(cx.listener(move |this, _e, _w, cx| {
                    this.cloud_select_region(url_s.clone(), cx);
                })),
            );
        }
        url_wrap = url_wrap.child(r_row);
    }
    col = col.child(url_wrap);

    if tessari_chat_types::preset_supports_protocol_override(&form.preset_id)
        || form.preset_id == tessari_chat_types::CUSTOM_PRESET_ID
    {
        let open_sel = form.protocol_family == ProtocolFamily::OpenaiChatCompletions;
        let fam_label = if open_sel {
            "OpenAI-compatible"
        } else {
            "Anthropic-compatible"
        };
        let fam_row = h_flex()
            .flex_wrap()
            .gap(px(theme.space_2))
            .items_center()
            .child(caption(
                format!("Protocol family (selected: {fam_label}):"),
                theme,
            ))
            .child(
                text_button(
                    "cloud-family-openai-btn",
                    "OpenAI-compatible",
                    open_sel,
                    theme,
                )
                .debug_selector(|| "cloud-family-openai".to_string())
                .on_click(cx.listener(|this, _e, _w, cx| {
                    this.cloud_select_protocol(ProtocolFamily::OpenaiChatCompletions, cx);
                })),
            )
            .child(
                text_button(
                    "cloud-family-anthropic-btn",
                    "Anthropic-compatible",
                    !open_sel,
                    theme,
                )
                .debug_selector(|| "cloud-family-anthropic".to_string())
                .on_click(cx.listener(|this, _e, _w, cx| {
                    this.cloud_select_protocol(ProtocolFamily::AnthropicMessages, cx);
                })),
            );
        col = col.child(fam_row);
    }

    if let Some(p) = tessari_chat_types::cloud_preset(&form.preset_id) {
        if !p.curated_models.is_empty() {
            let mut seeds = v_flex().w_full().gap(px(theme.space_1)).child(caption(
                "Starter models (Fetch models pulls the live list):".to_string(),
                theme,
            ));
            for (i, m) in p.curated_models.iter().take(6).enumerate() {
                let row_id = format!("cloud-form-seed-id-{i}");
                let sel_idx = i;
                seeds = seeds.child(
                    div()
                        .id(SharedString::from(row_id))
                        .debug_selector(move || format!("cloud-form-model-seed-{sel_idx}"))
                        .flex()
                        .items_center()
                        .gap(px(theme.space_2))
                        .child(provider_logo_element(
                            form.preset_id.as_str(),
                            t.text_secondary,
                        ))
                        .child(
                            div()
                                .text_sm()
                                .text_color(t.text_primary)
                                .child(format!("{} ({})", m.id, m.label)),
                        ),
                );
            }
            col = col.child(seeds);
        }
    }

    col = col
        .child(v_flex().w_full().gap(px(theme.space_1)).child(label_text("Custom headers (Name: Value, optional)", theme)).child(input_box(&this.cloud_inputs.custom_headers, theme)))
        .child(caption("Header values are masked as **** after saving. URLs are shown in mono for inspection only.".to_string(), theme))
        .child({
            let save_busy = s.is_busy(CloudBusyKind::Save, "form");
            let test_busy = s.is_busy(CloudBusyKind::Test, "form");
            let save_btn = text_button("cloud-form-save", if save_busy { "Saving..." } else { "Save" }, true, theme)
                .debug_selector(|| "cloud-form-save".to_string());
            let save_btn = if save_busy { save_btn } else {
                save_btn.on_click(cx.listener(|this, _e, w, cx| this.cloud_start_save(w, cx)))
            };
            let test_btn = text_button("cloud-form-test", if test_busy { "Testing..." } else { "Test connection" }, false, theme)
                .debug_selector(|| "cloud-form-test".to_string());
            let test_btn = if test_busy { test_btn } else {
                test_btn.on_click(cx.listener(|this, _e, _w, cx| this.cloud_start_test("form".to_string(), cx)))
            };
            h_flex()
                .flex_wrap()
                .gap(px(theme.space_2))
                .items_center()
                .child(save_btn)
                .child(test_btn)
                .child(
                    text_button("cloud-form-cancel", "Cancel", false, theme)
                        .debug_selector(|| "cloud-form-cancel".to_string())
                        .on_click(cx.listener(|this, _e, w, cx| this.cloud_close_form(w, cx))),
                )
        });

    let status_txt = s.form_error.clone().or_else(|| {
        s.test_status
            .as_ref()
            .map(|t| format!("{} {}", t.status_text, t.detail))
    });
    if let Some(st) = status_txt {
        col = col.child(
            div()
                .id("cloud-form-status")
                .debug_selector(|| "cloud-form-status".to_string())
                .role(Role::Status)
                .aria_label(st.clone())
                .text_xs()
                .text_color(t.text_primary)
                .child(st),
        );
    }
    col.into_any_element()
}
