//! Settings -> Models screen for viewing, setting and resetting the models folder.

use gpui::{div, px, Context, FontWeight, InteractiveElement, ParentElement, Styled};
use gpui_component::input::Input;
use gpui_component::{h_flex, v_flex};
use tessari_chat_constants::models_dir::{
    default_models_data_root, models_root, validate_models_dir_input,
};

use crate::theme::Theme;

use super::chat_typography::settings_caption_px;
use super::glass::ButtonVariant;
use super::settings::{caption, section_card};
use super::settings_rows::{settings_action_button, settings_input_frame, SettingsActionSpec};
use super::RootView;

pub(crate) fn models_dir_status_line(setting: &str) -> String {
    if setting.trim().is_empty() {
        format!(
            "Default folder: {}",
            models_root(&default_models_data_root(), "").display()
        )
    } else {
        format!("Custom folder: {setting}")
    }
}

impl RootView {
    pub(crate) fn apply_models_dir_text(&mut self, raw: String, cx: &mut Context<Self>) {
        if self.models_dir_busy {
            return;
        }
        if let Err(e) = validate_models_dir_input(&raw) {
            self.models_dir_error = Some(e);
            cx.notify();
            return;
        }
        self.models_dir_busy = true;
        self.models_dir_error = None;
        cx.notify();
        let store = self.store.clone();
        cx.spawn(async move |this, cx| {
            let result = store.models_dir_apply(raw).await;
            let _ = this.update(&mut *cx, |v, cx| {
                v.models_dir_busy = false;
                match result {
                    Ok(saved) => {
                        let mut updated = v.state.app_settings.clone();
                        updated.models_dir = saved.clone();
                        v.state.app_settings = updated;
                        v.models_dir_pending_input = Some(saved);
                        v.models_dir_error = None;
                        v.refresh_models(cx);
                    }
                    Err(e) => {
                        v.models_dir_error = Some(e);
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    pub(crate) fn choose_models_dir_folder(&mut self, cx: &mut Context<Self>) {
        if self.models_dir_busy {
            return;
        }
        let receiver = cx.prompt_for_paths(gpui::PathPromptOptions {
            files: false,
            directories: true,
            multiple: false,
            prompt: Some("Choose models download folder".into()),
        });
        cx.spawn(async move |this, cx| {
            let picked = match receiver.await {
                Ok(Ok(Some(mut paths))) => paths.pop(),
                _ => None,
            };
            if let Some(path) = picked {
                let raw = path.to_string_lossy().into_owned();
                let _ = this.update(&mut *cx, |v, cx| {
                    v.models_dir_pending_input = Some(raw.clone());
                    v.apply_models_dir_text(raw, cx);
                });
            }
        })
        .detach();
    }
}

pub(super) fn models_dir_screen(
    this: &mut RootView,
    window: &mut gpui::Window,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> gpui::Div {
    if let Some(want) = this.models_dir_pending_input.clone() {
        if this.models_dir_input.read(cx).value().as_ref() != want.as_str() {
            this.models_dir_input
                .update(cx, |s, cx| s.set_value(want, window, cx));
        }
        this.models_dir_pending_input = None;
    }

    let status_line = models_dir_status_line(&this.state.app_settings.models_dir);
    let busy = this.models_dir_busy;

    let busy_str = busy;
    let mut card = section_card("Models download folder", theme).min_w(px(0.0)).child(
        caption(
            "Sets where new models are downloaded and which Tessari models folder the Library scans. Database, skills and engines stay in the app data folder. Existing model files are never moved automatically. Downloads already in progress finish in the folder they started in. Other sources (Strata run-configs, LM Studio, Ollama) are unaffected.",
            theme,
        ),
    );
    card = card
        .child(
            div()
                .id("models-dir-current")
                .debug_selector(|| "models-dir-current".to_string())
                .w_full()
                .min_w(px(0.0))
                .text_size(px(14.0))
                .font_weight(FontWeight::MEDIUM)
                .text_color(theme.colors.text_primary)
                .child(status_line),
        )
        .child(
            v_flex()
                .w_full()
                .min_w(px(0.0))
                .gap(px(theme.space_2))
                .child(
                    div()
                        .text_size(px(14.0))
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(theme.colors.text_primary)
                        .child("Models folder path (absolute; leave empty for default)"),
                )
                .child(settings_input_frame(
                    "models-dir-input",
                    "models-dir-input",
                    theme,
                    Input::new(&this.models_dir_input)
                        .appearance(false)
                        .w_full()
                        .text_color(theme.colors.text_primary),
                )),
        )
        .child(
            h_flex()
                .w_full()
                .min_w(px(0.0))
                .flex_wrap()
                .items_center()
                .gap(px(theme.space_2))
                .child(settings_action_button(
                    SettingsActionSpec {
                        id: "models-dir-choose".into(),
                        selector: "models-dir-choose".into(),
                        label: "Choose folder...".into(),
                        variant: ButtonVariant::Secondary,
                        enabled: !busy_str,
                    },
                    theme,
                    cx,
                    |this, cx| this.choose_models_dir_folder(cx),
                ))
                .child(settings_action_button(
                    SettingsActionSpec {
                        id: "models-dir-save".into(),
                        selector: "models-dir-save".into(),
                        label: "Save folder".into(),
                        variant: ButtonVariant::Primary,
                        enabled: !busy_str,
                    },
                    theme,
                    cx,
                    |this, cx| {
                        let raw = this.models_dir_input.read(cx).value().to_string();
                        this.apply_models_dir_text(raw, cx);
                    },
                ))
                .child(settings_action_button(
                    SettingsActionSpec {
                        id: "models-dir-reset".into(),
                        selector: "models-dir-reset".into(),
                        label: "Reset to default".into(),
                        variant: ButtonVariant::Secondary,
                        enabled: !busy_str,
                    },
                    theme,
                    cx,
                    |this, cx| {
                        this.models_dir_pending_input = Some(String::new());
                        this.apply_models_dir_text(String::new(), cx);
                    },
                )),
        );

    if let Some(err) = &this.models_dir_error {
        card = card.child(
            div()
                .id("models-dir-error")
                .debug_selector(|| "models-dir-error".to_string())
                .w_full()
                .min_w(px(0.0))
                .rounded(px(theme.radius_interactive))
                .border_1()
                .border_color(theme.colors.error)
                .bg(theme.colors.surface_overlay)
                .px_3()
                .py_2()
                .text_size(px(settings_caption_px()))
                .text_color(theme.colors.text_primary)
                .child(format!("! {err}")),
        );
    }
    card
}

#[cfg(test)]
mod tests {
    #[test]
    fn status_line_is_explicit_text_for_default_and_custom() {
        let def_line = super::models_dir_status_line("");
        assert!(
            def_line.starts_with("Default folder: "),
            "default line explicit, got {def_line}"
        );
        let custom_line = super::models_dir_status_line("/Volumes/ssd/models");
        assert_eq!(custom_line, "Custom folder: /Volumes/ssd/models");
    }
}
