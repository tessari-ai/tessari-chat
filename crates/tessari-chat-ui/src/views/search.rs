//! Model Search view: tabs (`All`, `Tessari.AI`, `Strata`, `qwen4_fast`, `Basalt`), HF repo search and
//! official Strata catalog with quant download options.

use gpui::{
    div, px, Context, FontWeight, InteractiveElement, IntoElement, ParentElement, Role,
    SharedString, StatefulInteractiveElement, Styled,
};
use gpui_component::input::Input;
use gpui_component::{h_flex, v_flex};

use crate::model_tabs::ModelTab;

use super::model_tab_views::{model_tab_chips, strata_catalog_rows, tessari_ai_empty_state};
use super::stats::format_count;
use super::RootView;

/// The catalog panel: tab chips, search box, scrollable results.
pub(super) fn search_panel(
    this: &RootView,
    theme: &crate::theme::Theme,
    cx: &mut Context<RootView>,
) -> impl IntoElement {
    let t = theme.colors;
    let tab = this.state.catalog_tab;
    let query = this.catalog_search_input.read(cx).value().to_string();
    let hint = match tab {
        ModelTab::All => "Popular models by default; press Enter to search Hugging Face. Click a model for download options.",
        ModelTab::TessariAi => "Models from huggingface.co/tessari-ai; press Enter to refresh. Downloads save into the configured Models folder under tessari.ai/ (Settings -> Models).",
        ModelTab::Strata => "Official Strata models grouped by family. Click a model family to choose its size/quantization variant and download it.",
                ModelTab::Qwen4Fast => "Official qwen4_fast specialized model pack (q4iq + n-gram + DFlash2 + tokenizer). Use the filter box to narrow cards; downloads save under qwen4-fast/ in your Models folder.",
        ModelTab::Basalt => "Official Basalt .basalt model packs for NVIDIA Blackwell GPUs on Windows or Linux. Downloads save under basalt/ in your Models folder.",
    };
    v_flex()
        .flex_1()
        .min_h_0()
        .p_6()
        .gap(px(theme.space_4))
        .child(
            div()
                .text_base()
                .font_weight(FontWeight::SEMIBOLD)
                .text_color(t.text_primary)
                .child("Model Search"),
        )
        .child(model_tab_chips(this, tab, false, theme, cx))
        .child(
            h_flex()
                .items_center()
                .gap(px(theme.space_2))
                .on_key_down(
                    cx.listener(|this, event: &gpui::KeyDownEvent, _window, cx| {
                        if event.keystroke.key.as_str() == "enter" {
                            this.run_catalog_search(cx);
                        }
                    }),
                )
                .child(
                    Input::new(&this.catalog_search_input)
                        .appearance(false)
                        .text_color(t.text_primary)
                        .w(px(420.0)),
                )
                .child(
                    div()
                        .id("catalog-search-go")
                        .role(Role::Button)
                        .aria_label("Search models")
                        .cursor_pointer()
                        .rounded(px(theme.radius_interactive))
                        .px_3()
                        .py_1p5()
                        .text_xs()
                        .bg(t.surface_hover)
                        .text_color(t.text_primary)
                        .child(
                            if matches!(
                                tab,
                                ModelTab::Strata | ModelTab::Qwen4Fast | ModelTab::Basalt
                            ) {
                                "Filter"
                            } else {
                                "Search"
                            },
                        )
                        .on_click(cx.listener(|this, _event, _window, cx| {
                            this.run_catalog_search(cx);
                        })),
                ),
        )
        .child(div().text_xs().text_color(t.text_secondary).child(
            if this.state.catalog_searching {
                "Searching...".to_string()
            } else {
                hint.to_string()
            },
        ))
        .child({
            let mut list = v_flex()
                .id("catalog-results")
                .track_scroll(&this.catalog_results_scroll)
                .flex_1()
                .min_h_0()
                .gap(px(theme.space_2))
                .overflow_y_scroll();
            if tab == ModelTab::Strata {
                list = list.children(strata_catalog_rows(this, &query, theme, cx));
            } else if tab == ModelTab::Qwen4Fast {
                list = list.children(super::pack_catalog::engine_pack_rows(
                    this,
                    &crate::model_packs::qwen4_fast_packs(),
                    false,
                    &query,
                    theme,
                    cx,
                ));
            } else if tab == ModelTab::Basalt {
                list = list.children(super::pack_catalog::engine_pack_rows(
                    this,
                    &crate::model_packs::basalt_packs(),
                    true,
                    &query,
                    theme,
                    cx,
                ));
            } else {
                if tab == ModelTab::TessariAi
                    && this.state.catalog_results.is_empty()
                    && !this.state.catalog_searching
                {
                    list = list.child(tessari_ai_empty_state(theme, cx));
                }
                list = list.children(this.state.catalog_results.iter().map(|model| {
                    let repo = model.repo_id.clone();
                    let selected = this.state.catalog_selected.as_deref() == Some(repo.as_str());
                    v_flex()
                        .gap(px(theme.space_2))
                        .child(
                            h_flex()
                                .id(SharedString::from(format!("catalog-{repo}")))
                                .role(Role::Button)
                                .cursor_pointer()
                                .w_full()
                                .items_center()
                                .gap(px(theme.space_3))
                                .rounded(px(theme.radius_card))
                                .bg(if selected {
                                    t.surface_hover
                                } else {
                                    t.surface_raised
                                })
                                .border_1()
                                .border_color(if selected { t.accent } else { t.border })
                                .px_4()
                                .py_3()
                                .child(
                                    div()
                                        .text_xs()
                                        .text_color(t.text_secondary)
                                        .child(if selected { "▾" } else { "▸" }),
                                )
                                .child(
                                    v_flex()
                                        .flex_1()
                                        .gap(px(2.0))
                                        .child(
                                            div()
                                                .text_sm()
                                                .font_weight(FontWeight::MEDIUM)
                                                .text_color(t.text_primary)
                                                .child(repo.clone()),
                                        )
                                        .child(div().text_xs().text_color(t.text_secondary).child(
                                            format!(
                                                "↓ {} · ♥ {} · {}",
                                                format_count(model.downloads),
                                                format_count(model.likes),
                                                short_date(model.last_modified.as_deref()),
                                            ),
                                        )),
                                )
                                .on_click(cx.listener(move |this, _event, _window, cx| {
                                    this.select_catalog_repo(repo.clone(), cx);
                                })),
                        )
                        .children(if selected {
                            Some(super::search_options::download_options(
                                this,
                                &model.repo_id,
                                theme,
                                cx,
                            ))
                        } else {
                            None
                        })
                }));
            }
            list
        })
}

/// "3 days ago" / "2026-11-01" style label from an ISO timestamp.
fn short_date(iso: Option<&str>) -> String {
    let Some(iso) = iso else {
        return "updated unknown".to_string();
    };
    // HF returns `2026-12-21T10:11:12.000Z`; take the date part.
    match iso.split('T').next() {
        Some(date) if !date.is_empty() => format!("updated {date}"),
        _ => "updated unknown".to_string(),
    }
}
