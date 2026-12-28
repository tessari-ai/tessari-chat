//! Engines view: third-party runtimes with install state and the check /
//! install / update / remove actions.

use gpui::{
    div, px, Context, FontWeight, InteractiveElement, IntoElement, ParentElement,
    StatefulInteractiveElement, Styled,
};
use gpui_component::button::{Button, ButtonVariants};
use gpui_component::input::Input;
use gpui_component::{h_flex, v_flex, Disableable};

#[cfg(test)]
mod mlx_tests;
mod q4fast_card;
#[cfg(test)]
mod q4fast_tests;
mod strata_buttons;

use super::models::model_section_label;
use super::RootView;

/// Engine row identity for the known third-party engines.
const LLAMACPP_ID: &str = "llama.cpp";
/// Engine family tag of remote endpoints in the registry.
const REMOTE_KIND: &str = "remote";

pub(super) fn engines_panel(
    this: &RootView,
    theme: &crate::theme::Theme,
    cx: &mut Context<RootView>,
) -> impl IntoElement {
    let t = theme.colors;
    let remotes: Vec<&crate::app::EngineItem> = this
        .state
        .engines
        .iter()
        .filter(|engine| engine.kind == REMOTE_KIND)
        .collect();
    let busy = this.state.engine_busy;
    v_flex()
        .id("engines-scroll")
        .flex_1()
        .h_full()
        .overflow_y_scroll()
        .p_6()
        .gap(px(theme.space_4))
        .child(
            div()
                .text_base()
                .font_weight(FontWeight::SEMIBOLD)
                .text_color(t.text_primary)
                .child("Engines"),
        )
        .child(model_section_label(
            "Installed",
            this.state.engines.len() - remotes.len(),
            theme,
        ))
        .child(engine_card(this, theme, cx))
        .child(build_tag_list(this, theme, cx))
        .child(model_section_label("Providers", 4, theme))
        .children(provider_rows(this, theme, cx))
        .child(q4fast_card::q4fast_engine_card(this, theme, cx))
        .child(q4fast_card::basalt_engine_card(this, theme, cx))
        .child(model_section_label("Remote", remotes.len(), theme))
        .child(
            h_flex()
                .w_full()
                .items_center()
                .gap(px(theme.space_2))
                .child(
                    div()
                        .text_xs()
                        .text_color(t.text_secondary)
                        .child("Server URL presets (OpenAI-compatible):"),
                )
                .child(q4fast_card::button_wrap(
                    "remote-preset-vllm",
                    Button::new("remote-preset-vllm-btn")
                        .label("vLLM")
                        .outline()
                        .disabled(busy)
                        .on_click(cx.listener(|this, _e, window, cx| {
                            this.apply_remote_url_preset("http://127.0.0.1:8000/v1", window, cx);
                        })),
                ))
                .child(q4fast_card::button_wrap(
                    "remote-preset-sglang",
                    Button::new("remote-preset-sglang-btn")
                        .label("SGLang")
                        .outline()
                        .disabled(busy)
                        .on_click(cx.listener(|this, _e, window, cx| {
                            this.apply_remote_url_preset("http://127.0.0.1:30000/v1", window, cx);
                        })),
                )),
        )
        .child(
            h_flex()
                .w_full()
                .items_center()
                .gap(px(theme.space_2))
                .child(
                    Input::new(&this.remote_url_input)
                        .appearance(false)
                        .text_color(t.text_primary)
                        .flex_1(),
                )
                .child(
                    Input::new(&this.remote_model_input)
                        .appearance(false)
                        .text_color(t.text_primary)
                        .flex_1(),
                )
                .child(
                    Button::new("remote-add")
                        .primary()
                        .child(super::icon_lead("\u{ff0b}", "Add"))
                        .disabled(busy)
                        .on_click(cx.listener(|this, _event, _window, cx| {
                            super::RootView::save_remote_engine(this, cx);
                        })),
                ),
        )
        .children(remotes.into_iter().map(|engine| {
            let id = engine.id.clone();
            let remove_id = engine.id.clone();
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
                .child(
                    v_flex()
                        .flex_1()
                        .gap(px(2.0))
                        .child(
                            div()
                                .text_sm()
                                .font_weight(FontWeight::MEDIUM)
                                .text_color(t.text_primary)
                                .child(engine.id.replace('|', " · ")),
                        )
                        .child(
                            div()
                                .text_xs()
                                .text_color(t.text_secondary)
                                .child(format!("{} · {}", engine.version, engine.install_path)),
                        ),
                )
                .child(
                    Button::new(gpui::SharedString::from(format!("remote-connect-{id}")))
                        .primary()
                        .child(super::icon_lead("\u{25c9}", "Connect"))
                        .disabled(busy)
                        .on_click(cx.listener(move |this, _event, _window, cx| {
                            super::RootView::connect_remote_engine(this, id.clone(), cx);
                        })),
                )
                .child(
                    Button::new(gpui::SharedString::from(format!(
                        "remote-remove-{remove_id}"
                    )))
                    .outline()
                    .child(super::icon_lead("\u{23fb}", "Remove"))
                    .disabled(busy)
                    .on_click(cx.listener(
                        move |this, _event, _window, cx| {
                            super::RootView::remove_engine(this, remove_id.clone(), cx);
                        },
                    )),
                )
        }))
}

/// Manifest-driven providers (research/2026-12-23-atomic-chat-engines.md):
/// TurboQuant, Prism, Atomic Engine and the MLX runtime. Each row shows the
/// installed state or the newest manifest version, plus a default-GGUF
/// marker on the llama-server-compatible ones.
fn provider_rows(
    this: &RootView,
    theme: &crate::theme::Theme,
    cx: &mut Context<RootView>,
) -> Vec<impl IntoElement> {
    let t = theme.colors;
    let busy = this.state.engine_busy;
    let preferred = this.state.app_settings.gguf_engine.clone();
    let providers = [
        (
            "turboquant",
            "TurboQuant",
            "llama.cpp fork, TurboQuant KV cache (AtomicBot-ai)",
            true,
        ),
        (
            "prism",
            "Prism",
            "PrismML llama.cpp fork — Bonsai GGUF tensor types",
            true,
        ),
        (
            "atomic-engine",
            "Atomic Engine",
            "strata-poly (Qwen4 Metal fast); install works, launch pending",
            false,
        ),
    ];
    let mut rows: Vec<gpui::AnyElement> = Vec::new();
    for (id, name, detail, gguf_capable) in providers {
        let installed = this.state.engines.iter().find(|engine| engine.id == *id);
        let latest = this
            .state
            .provider_tags
            .iter()
            .find(|(tag_id, _)| tag_id == id)
            .map(|(_, tag)| tag.clone());
        let status = match (&installed, &latest) {
            (Some(engine), _) => format!("Installed · {}", engine.version),
            (None, Some(tag)) => format!("Latest · {tag}"),
            (None, None) => "Check for updates to see the version".to_string(),
        };
        let is_default = gguf_capable && preferred == *id;
        let install_id = id.to_string();
        let row = h_flex()
            .w_full()
            .items_center()
            .gap(px(theme.space_3))
            .rounded(px(theme.radius_card))
            .border_1()
            .border_color(t.border)
            .px_4()
            .py_3()
            .bg(t.surface_raised)
            .child(
                v_flex()
                    .flex_1()
                    .gap(px(2.0))
                    .child(
                        div()
                            .text_sm()
                            .font_weight(FontWeight::MEDIUM)
                            .text_color(t.text_primary)
                            .child(format!("{name} — {status}")),
                    )
                    .child(
                        div()
                            .text_xs()
                            .text_color(t.text_secondary)
                            .child(detail.to_string()),
                    ),
            );
        let row = if gguf_capable && installed.is_some() {
            let default_id = id.to_string();
            row.child(
                Button::new(gpui::SharedString::from(format!("gguf-default-{id}")))
                    .outline()
                    .child(super::icon_lead(
                        "\u{25c9}",
                        if is_default {
                            "Default GGUF engine"
                        } else {
                            "Make the default GGUF engine"
                        },
                    ))
                    .disabled(busy)
                    .on_click(cx.listener(move |this, _event, _window, cx| {
                        super::RootView::set_gguf_engine(this, default_id.clone(), cx);
                    })),
            )
        } else {
            row
        };
        let row = if installed.is_none() {
            row.child(
                Button::new(gpui::SharedString::from(format!("provider-install-{id}")))
                    .primary()
                    .child(super::icon_lead("\u{2b07}", "Install"))
                    .disabled(busy)
                    .on_click(cx.listener(move |this, _event, _window, cx| {
                        super::RootView::install_provider_engine(this, install_id.clone(), cx);
                    })),
            )
        } else {
            let remove_id = id.to_string();
            row.child(
                Button::new(gpui::SharedString::from(format!("provider-remove-{id}")))
                    .outline()
                    .child(super::icon_lead("\u{23fb}", "Remove"))
                    .disabled(busy)
                    .on_click(cx.listener(move |this, _event, _window, cx| {
                        super::RootView::remove_engine(this, remove_id.clone(), cx);
                    })),
            )
        };
        rows.push(row.into_any_element());
    }
    // MLX row: runtime install via pip, or the installed state.
    let mlx_installed = this.state.engines.iter().find(|engine| engine.id == "mlx");
    let mlx_status = mlx_installed.map_or_else(
        || "Runtime not detected - click Install to set up mlx-lm".to_string(),
        |engine| format!("Installed · {}", engine.version),
    );
    let mut mlx_row = h_flex()
        .debug_selector(|| "mlx-engine-row".to_string())
        .w_full()
        .items_center()
        .gap(px(theme.space_3))
        .rounded(px(theme.radius_card))
        .border_1()
        .border_color(t.border)
        .px_4()
        .py_3()
        .bg(t.surface_raised)
        .child(
            v_flex()
                .flex_1()
                .gap(px(2.0))
                .child(
                    div()
                        .text_sm()
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(t.text_primary)
                        .child(format!("MLX — {mlx_status}")),
                )
                .child(
                    div()
                        .text_xs()
                        .text_color(t.text_secondary)
                        .child("Apple Silicon runtime for MLX model folders (managed venv or Python >=3.11 with mlx-lm)"),
                ),
        );
    if mlx_installed.is_none() {
        mlx_row = mlx_row.child(
            Button::new("mlx-install")
                .debug_selector(|| "mlx-install".to_string())
                .primary()
                .child(super::icon_lead("\u{2b07}", "Install"))
                .disabled(busy)
                .on_click(cx.listener(|this, _event, _window, cx| {
                    super::RootView::install_mlx_engine(this, cx);
                })),
        );
    }
    rows.push(mlx_row.into_any_element());
    // Ollama row: system detection + start/connect. Presence is probed when
    // the page opens (Message::Nav(Engines) → refresh_ollama_status).
    let (ollama_installed, ollama_running, ollama_models) = this
        .state
        .ollama_status
        .clone()
        .unwrap_or((false, false, Vec::new()));
    let ollama_status_text = if !ollama_installed {
        "Not installed".to_string()
    } else if ollama_running {
        format!("Running · {} models", ollama_models.len())
    } else {
        "Installed · server stopped".to_string()
    };
    let mut ollama_row = h_flex()
        .w_full()
        .items_center()
        .gap(px(theme.space_3))
        .rounded(px(theme.radius_card))
        .border_1()
        .border_color(t.border)
        .px_4()
        .py_3()
        .bg(t.surface_raised)
        .child(
            v_flex()
                .flex_1()
                .gap(px(2.0))
                .child(
                    div()
                        .text_sm()
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(t.text_primary)
                        .child(format!("Ollama — {ollama_status_text}")),
                )
                .child(div().text_xs().text_color(t.text_secondary).child(
                    if ollama_models.is_empty() {
                        "Local server at 127.0.0.1:11434 (OpenAI-compatible)".to_string()
                    } else {
                        ollama_models.join(", ")
                    },
                )),
        );
    if ollama_installed && !ollama_running {
        ollama_row = ollama_row.child(
            Button::new("ollama-start")
                .primary()
                .child(super::icon_lead("\u{25b6}", "Start the server"))
                .disabled(busy)
                .on_click(cx.listener(|this, _event, _window, cx| {
                    super::RootView::start_ollama(this, cx);
                })),
        );
    }
    if ollama_running {
        ollama_row = ollama_row.child(
            Button::new("ollama-connect")
                .primary()
                .child(super::icon_lead("\u{25c9}", "Connect first model"))
                .disabled(busy)
                .on_click(cx.listener(|this, _event, _window, cx| {
                    super::RootView::connect_ollama(this, cx);
                })),
        );
    }
    rows.push(ollama_row.into_any_element());
    // Strata row: system CLI detection (binary path, version, installed
    // models). Probed when the page opens (Nav(Engines) → refresh_strata_status).
    let (strata_installed, strata_path, strata_version, strata_models) = this
        .state
        .strata_status
        .clone()
        .unwrap_or((false, String::new(), String::new(), 0));
    let strata_status_text = if !strata_installed {
        "Not installed".to_string()
    } else if strata_version.is_empty() {
        format!("Installed · {strata_models} models")
    } else {
        format!("{strata_version} · {strata_models} models")
    };
    let mut strata_info_col = v_flex()
        .flex_1()
        .gap(px(2.0))
        .child(
            div()
                .text_sm()
                .font_weight(FontWeight::MEDIUM)
                .text_color(t.text_primary)
                .child(format!("Strata — {strata_status_text}")),
        )
        .child(
            div()
                .text_xs()
                .text_color(t.text_secondary)
                .child(if strata_installed {
                    strata_path
                } else {
                    "Strata control CLI (strata launch, fast Metal inference)".to_string()
                }),
        );
    if !this.state.strata_update_note.is_empty() {
        strata_info_col = strata_info_col.child(
            div()
                .id("strata-update-note")
                .text_xs()
                .text_color(t.text_secondary)
                .debug_selector(|| "strata-update-note".to_string())
                .child(this.state.strata_update_note.clone()),
        );
    }
    rows.push(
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
            .child(strata_info_col)
            .child(strata_buttons::strata_engine_buttons(this, theme, cx))
            .into_any_element(),
    );
    rows
}

/// The visible build tags after a check: each row is a pinned version the
/// user can install exactly (no rolling "latest").
fn build_tag_list(
    this: &RootView,
    theme: &crate::theme::Theme,
    cx: &mut Context<RootView>,
) -> impl IntoElement {
    let t = theme.colors;
    let busy = this.state.engine_busy;
    let installed_tag = this
        .state
        .engines
        .iter()
        .find(|engine| engine.id == LLAMACPP_ID)
        .map(|engine| engine.version.clone());
    v_flex().w_full().gap(px(theme.space_2)).children(
        this.state
            .engine_releases
            .iter()
            .take(5)
            .map(|(tag, size_mb)| {
                let is_installed = installed_tag.as_deref() == Some(tag.as_str());
                let install_tag = tag.clone();
                h_flex()
                    .w_full()
                    .items_center()
                    .gap(px(theme.space_2))
                    .rounded(px(theme.radius_interactive))
                    .border_1()
                    .border_color(t.border)
                    .px_3()
                    .py_2()
                    .bg(t.surface_raised)
                    .child(
                        div()
                            .flex_1()
                            .text_sm()
                            .text_color(t.text_primary)
                            .child(format!("{tag} · {size_mb} MB")),
                    )
                    .child(
                        Button::new(gpui::SharedString::from(format!("build-install-{tag}")))
                            .primary()
                            .child(super::icon_lead(
                                "\u{2b07}",
                                if is_installed {
                                    "Reinstall"
                                } else {
                                    "Install this version"
                                },
                            ))
                            .disabled(busy)
                            .on_click(cx.listener(move |this, _event, _window, cx| {
                                super::RootView::install_engine(this, install_tag.clone(), cx);
                            })),
                    )
            }),
    )
}

/// The known engine row: status, install path and the actions.
fn engine_card(
    this: &RootView,
    theme: &crate::theme::Theme,
    cx: &mut Context<RootView>,
) -> impl IntoElement {
    let t = theme.colors;
    let installed = this
        .state
        .engines
        .iter()
        .find(|engine| engine.id == LLAMACPP_ID);
    let busy = this.state.engine_busy;
    let latest = this.state.engine_latest.clone();
    let update_available = match (&installed, &latest) {
        (Some(engine), Some(tag)) => engine.version != *tag,
        (None, Some(_)) => true,
        _ => false,
    };
    let status = match installed {
        Some(engine) => format!("Installed · {}", engine.version),
        None => "Not installed".to_string(),
    };
    let detail = installed.map_or_else(
        || "Prebuilt builds from ggml-org/llama.cpp".to_string(),
        |engine| engine.install_path.clone(),
    );
    let install_tag = latest.clone().unwrap_or_default();

    let mut actions = h_flex().gap(px(theme.space_2)).items_center().child(
        Button::new("engine-check")
            .outline()
            .child(super::icon_lead("\u{27f3}", "Check for updates"))
            .disabled(busy)
            .on_click(cx.listener(|this, _event, _window, cx| {
                super::RootView::check_engine_updates(this, cx);
            })),
    );
    if installed.is_none() {
        actions = actions.child(
            Button::new("engine-install")
                .primary()
                .child(super::icon_lead("\u{2b07}", "Install"))
                .disabled(busy)
                .on_click(cx.listener(move |this, _event, _window, cx| {
                    super::RootView::install_engine(this, install_tag.clone(), cx);
                })),
        );
    }
    if update_available {
        let tag = latest.clone().unwrap_or_default();
        let label = match installed {
            Some(_) => format!("Update to {tag}"),
            None => format!("Install {tag}"),
        };
        actions = actions.child(
            Button::new("engine-update")
                .primary()
                .child(super::icon_lead("\u{2b07}", label))
                .disabled(busy)
                .on_click(cx.listener(move |this, _event, _window, cx| {
                    super::RootView::install_engine(this, tag.clone(), cx);
                })),
        );
    }
    if let Some(engine) = installed {
        let id = engine.id.clone();
        let is_default = this.state.app_settings.gguf_engine == LLAMACPP_ID;
        actions = actions
            .child(
                Button::new("engine-gguf-default")
                    .outline()
                    .child(super::icon_lead(
                        "\u{25c9}",
                        if is_default {
                            "Default GGUF engine"
                        } else {
                            "Make the default GGUF engine"
                        },
                    ))
                    .disabled(busy)
                    .on_click(cx.listener(move |this, _event, _window, cx| {
                        super::RootView::set_gguf_engine(this, LLAMACPP_ID.to_string(), cx);
                    })),
            )
            .child(
                Button::new("engine-remove")
                    .outline()
                    .child(super::icon_lead("\u{23fb}", "Remove"))
                    .disabled(busy)
                    .on_click(cx.listener(move |this, _event, _window, cx| {
                        super::RootView::remove_engine(this, id.clone(), cx);
                    })),
            );
    }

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
        .child(
            v_flex()
                .flex_1()
                .gap(px(2.0))
                .child(
                    div()
                        .text_sm()
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(t.text_primary)
                        .child(status),
                )
                .child(div().text_xs().text_color(t.text_secondary).child(detail)),
        )
        .child(actions)
}
