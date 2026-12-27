//! GGUF/MLX file picker and download options for a selected HF repo.

use gpui::{
    div, px, Context, FontWeight, InteractiveElement, IntoElement, ParentElement, Role,
    SharedString, StatefulInteractiveElement, Styled,
};
use gpui_component::button::{Button, ButtonVariants};
use gpui_component::{h_flex, v_flex};

use super::RootView;

/// The expanded block of a selected repo: details + the GGUF download select.
pub(super) fn download_options(
    this: &RootView,
    repo: &str,
    theme: &crate::theme::Theme,
    cx: &mut Context<RootView>,
) -> gpui::AnyElement {
    let t = theme.colors;
    let repo_owned = repo.to_string();
    let repo_href = repo_owned.clone();
    let body = if this.state.catalog_loading_files {
        div()
            .text_xs()
            .text_color(t.text_secondary)
            .child("Loading file list...")
            .into_any_element()
    } else if this.state.catalog_files.is_empty() {
        div()
            .text_xs()
            .text_color(t.text_secondary)
            .child("No GGUF files in this repo.")
            .into_any_element()
    } else {
        let main_files =
            crate::model_companion_options::main_variant_files(&this.state.catalog_files);
        let choice =
            crate::model_companion_options::default_catalog_choice(&this.state.catalog_files);
        let mut controls = v_flex().gap(px(theme.space_3));
        if !main_files.is_empty() {
            let key = choice.as_ref().map(|file| format!("{repo_owned}/{file}"));
            let download = key
                .as_ref()
                .and_then(|key| this.state.downloads.iter().find(|d| &d.key == key));
            let select_row = h_flex()
                .items_center()
                .gap(px(theme.space_3))
                .child(
                    div()
                        .id("catalog-file-select")
                        .role(Role::Button)
                        .cursor_pointer()
                        .flex_1()
                        .rounded(px(theme.radius_interactive))
                        .border_1()
                        .border_color(t.border)
                        .px_2p5()
                        .py_1p5()
                        .text_sm()
                        .text_color(t.text_primary)
                        .child(
                            h_flex()
                                .items_center()
                                .gap(px(theme.space_2))
                                .child(file_format_badge(this, t))
                                .child(select_label(this))
                                .text_sm()
                                .text_color(t.text_primary),
                        )
                        .on_click(cx.listener(|this, _event, _window, cx| {
                            this.dispatch(crate::app::Message::ToggleCatalogFileMenu, cx);
                        })),
                )
                .child(match download {
                    Some(download) if download.done => div()
                        .text_xs()
                        .text_color(t.text_secondary)
                        .child("Downloaded")
                        .into_any_element(),
                    Some(download) => div()
                        .text_xs()
                        .text_color(t.text_secondary)
                        .child(format!(
                            "{}...",
                            crate::model_tabs::format_byte_size(download.downloaded)
                        ))
                        .into_any_element(),
                    None => {
                        let repo_for_button = repo_owned.clone();
                        let file_for_button = choice.clone().unwrap_or_default();
                        Button::new("catalog-download")
                            .primary()
                            .label("Download")
                            .on_click(cx.listener(move |this, _event, _window, cx| {
                                this.download_catalog_file(
                                    repo_for_button.clone(),
                                    file_for_button.clone(),
                                    cx,
                                );
                            }))
                            .into_any_element()
                    }
                });
            controls = controls.child(select_row).children(
                this.state
                    .catalog_file_menu_open
                    .then(|| file_select_menu(this, theme, cx)),
            );
        }
        let companions =
            crate::model_companion_options::repo_companion_files(&this.state.catalog_files);
        if !companions.is_empty() {
            controls = controls.child(companion_section(this, &repo_owned, &companions, theme, cx));
        }
        controls.into_any_element()
    };
    let params = params_from_name(repo);
    let chosen = this
        .state
        .catalog_download_choice
        .as_ref()
        .and_then(|name| {
            this.state
                .catalog_files
                .iter()
                .find(|file| &file.name == name)
        });
    let download_size = chosen
        .and_then(|file| (file.size_bytes > 0).then_some(file.size_bytes))
        .map(crate::model_tabs::format_byte_size)
        .unwrap_or_else(|| "size unknown".to_string());
    let engine = chosen
        .map(|file| super::root::engine_for_file(&file.name))
        .unwrap_or_else(|| "llama.cpp".to_string());
    let detail = |label: &str, value: String| {
        v_flex()
            .gap(px(2.0))
            .child(
                div()
                    .text_xs()
                    .text_color(t.text_secondary)
                    .child(label.to_string()),
            )
            .child(div().text_sm().text_color(t.text_primary).child(value))
    };
    v_flex()
        .ml(px(24.0))
        .gap(px(theme.space_3))
        .child(
            h_flex()
                .items_center()
                .justify_between()
                .child(
                    v_flex()
                        .gap(px(2.0))
                        .child(
                            div()
                                .text_sm()
                                .font_weight(FontWeight::SEMIBOLD)
                                .text_color(t.text_primary)
                                .child(repo.to_string()),
                        )
                        .child(
                            div()
                                .text_xs()
                                .text_color(t.text_secondary)
                                .child("Hugging Face"),
                        ),
                )
                .child(
                    div()
                        .id("open-repo")
                        .role(Role::Button)
                        .cursor_pointer()
                        .rounded(px(theme.radius_interactive))
                        .px_2p5()
                        .py_1()
                        .text_xs()
                        .bg(t.surface_hover)
                        .text_color(t.text_secondary)
                        .child("Open on Hugging Face ↗")
                        .on_click(cx.listener(move |_, _event, _window, cx| {
                            cx.open_url(&format!("https://huggingface.co/{repo_href}"));
                        })),
                ),
        )
        .child(
            h_flex()
                .gap(px(theme.space_6))
                .child(detail("Parameters", params))
                .child(detail("Format", format_of(&engine)))
                .child(detail("Engines", engine))
                .child(detail("Download size", download_size)),
        )
        .child(
            v_flex()
                .gap(px(theme.space_3))
                .rounded(px(theme.radius_card))
                .border_1()
                .border_color(t.border)
                .bg(t.surface_raised)
                .p_4()
                .child(
                    div()
                        .text_sm()
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(t.text_primary)
                        .child("Download Options"),
                )
                .child(body),
        )
        .into_any_element()
}

/// Format label for an engine: llama.cpp runs GGUF, MLX runs safetensors.
fn format_of(engine: &str) -> String {
    if engine == "MLX" {
        "Safetensors".to_string()
    } else {
        "GGUF".to_string()
    }
}

/// Best-effort parameter count from a repo/model name ("Qwen4-35B-A3B" -> "35B").
fn params_from_name(name: &str) -> String {
    let bytes = name.as_bytes();
    for i in 0..bytes.len().saturating_sub(1) {
        let suffix = bytes[i + 1];
        if !matches!(suffix, b'B' | b'b' | b'M' | b'm') || !bytes[i].is_ascii_digit() {
            continue;
        }
        let mut start = i;
        while start > 0 && (bytes[start - 1].is_ascii_digit() || bytes[start - 1] == b'.') {
            start -= 1;
        }
        if start > 0 && bytes[start - 1].is_ascii_alphanumeric() {
            continue;
        }
        let digits: String = bytes[start..=i].iter().map(|b| *b as char).collect();
        if !digits.is_empty() {
            return format!("{digits}{}", suffix.to_ascii_uppercase());
        }
    }
    "unknown".to_string()
}

/// Optional companion files from the repo (mmproj etc.) with their own Download buttons.
fn companion_section(
    this: &RootView,
    repo: &str,
    companions: &[&crate::app::CatalogFileInfo],
    theme: &crate::theme::Theme,
    cx: &mut Context<RootView>,
) -> gpui::Div {
    let t = theme.colors;
    let mut col =
        v_flex()
            .gap(px(theme.space_2))
            .rounded(px(theme.radius_card))
            .border_1()
            .border_color(t.border)
            .p_3()
            .debug_selector(|| "catalog-companions-section".to_string())
            .child(
                div()
                    .text_sm()
                    .font_weight(FontWeight::MEDIUM)
                    .text_color(t.text_primary)
                    .child("Additional files in this repo"),
            )
            .child(div().text_xs().text_color(t.text_secondary).child(
                "Optional companion files saved next to the model, so it uses them together.",
            ));
    for (idx, file) in companions.iter().enumerate() {
        let key = format!("{repo}/{}", file.name);
        let download = this.state.downloads.iter().find(|d| d.key == key);
        let action = match download {
            Some(d) if d.done => div()
                .text_xs()
                .text_color(t.text_secondary)
                .child("Downloaded")
                .into_any_element(),
            Some(d) => div()
                .text_xs()
                .text_color(t.text_secondary)
                .child(format!(
                    "{}...",
                    crate::model_tabs::format_byte_size(d.downloaded)
                ))
                .into_any_element(),
            None => {
                let repo_for_btn = repo.to_string();
                let file_for_btn = file.name.clone();
                Button::new(SharedString::from(format!("catalog-companion-btn-{idx}")))
                    .primary()
                    .label("Download")
                    .on_click(cx.listener(move |this, _event, _window, cx| {
                        this.download_catalog_file(repo_for_btn.clone(), file_for_btn.clone(), cx);
                    }))
                    .into_any_element()
            }
        };
        let size = crate::model_tabs::download_size_label(file.size_bytes);
        let label = format!("{} · {size}", file.name);
        col = col.child(
            h_flex()
                .items_center()
                .justify_between()
                .gap(px(theme.space_3))
                .debug_selector(move || format!("catalog-companion-row-{idx}"))
                .child(div().text_xs().text_color(t.text_primary).child(label))
                .child(
                    div()
                        .debug_selector(move || format!("catalog-companion-download-{idx}"))
                        .child(action),
                ),
        );
    }
    col
}

/// Label of the file select: chosen file with its size.
fn select_label(this: &RootView) -> String {
    match &this.state.catalog_download_choice {
        Some(name) => {
            let size = this
                .state
                .catalog_files
                .iter()
                .find(|file| &file.name == name)
                .and_then(|file| (file.size_bytes > 0).then_some(file.size_bytes))
                .map(crate::model_tabs::format_byte_size)
                .unwrap_or_else(|| "size unknown".to_string());
            format!("{name} · {size}")
        }
        None => "Choose a GGUF file...".to_string(),
    }
}

/// The opened file select: the option list expands INLINE under the select
/// (an absolutely positioned menu misdraws inside the scrolling results),
/// bounded to a small scrollable height.
fn file_select_menu(
    this: &RootView,
    theme: &crate::theme::Theme,
    cx: &mut Context<RootView>,
) -> gpui::AnyElement {
    let t = theme.colors;
    let selected = this.state.catalog_download_choice.clone();
    v_flex()
        .id("file-select-menu")
        .track_scroll(&this.file_select_scroll)
        .on_scroll(
            |_: &gpui::ScrollEvent, _: &mut gpui::Window, cx: &mut gpui::App| {
                cx.stop_propagation();
            },
        )
        .max_h(px(240.0))
        .overflow_y_scroll()
        .gap(px(2.0))
        .rounded(px(theme.radius_card))
        .border_1()
        .border_color(t.border)
        .bg(t.surface_raised)
        .p_1()
        .children(
            crate::model_companion_options::main_variant_files(&this.state.catalog_files)
                .into_iter()
                .map(|file| {
                    let is_selected = selected.as_deref() == Some(file.name.as_str());
                    let name = file.name.clone();
                    let size = crate::model_tabs::download_size_label(file.size_bytes);
                    let row_selector = format!("file-pick-{}", file.name);
                    div()
                        .id(SharedString::from(format!("file-pick-{}", file.name)))
                        .debug_selector(move || row_selector.clone())
                        .role(Role::Button)
                        .cursor_pointer()
                        .rounded(px(theme.radius_interactive))
                        .px_2p5()
                        .py_1p5()
                        .text_sm()
                        .bg(if is_selected {
                            t.surface_hover
                        } else {
                            gpui::transparent_black()
                        })
                        .text_color(t.text_primary)
                        .child(
                            h_flex()
                                .items_center()
                                .gap(px(theme.space_2))
                                .child(file_format_badge_for(&file.name, t))
                                .child(format!("{} · {size}", file.name)),
                        )
                        .on_click(cx.listener(move |this, _event, _window, cx| {
                            this.dispatch(
                                crate::app::Message::SetCatalogDownloadChoice(name.clone()),
                                cx,
                            );
                        }))
                }),
        )
        .into_any_element()
}

/// Format badge for the currently chosen file in the download select.
fn file_format_badge(this: &RootView, t: crate::theme::ThemeColors) -> gpui::AnyElement {
    match &this.state.catalog_download_choice {
        Some(name) => file_format_badge_for(name, t),
        None => div().into_any_element(),
    }
}

/// GGUF badge (accent) or MLX badge (muted) by file extension.
fn file_format_badge_for(name: &str, t: crate::theme::ThemeColors) -> gpui::AnyElement {
    let (label, bg, color) = if name.ends_with(".gguf") {
        ("GGUF", t.accent, t.text_on_accent)
    } else if name.ends_with(".safetensors") {
        ("MLX", t.surface_hover, t.text_secondary)
    } else {
        ("FILE", t.surface_hover, t.text_secondary)
    };
    div()
        .rounded(px(4.0))
        .px_1p5()
        .py_0p5()
        .text_xs()
        .font_weight(FontWeight::MEDIUM)
        .bg(bg)
        .text_color(color)
        .child(label)
        .into_any_element()
}
