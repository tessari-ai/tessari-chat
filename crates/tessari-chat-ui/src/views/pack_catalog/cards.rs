//! Curated qwen4_fast and Basalt pack cards for the Model Search pack tabs.

use gpui::{
    div, px, Context, FontWeight, InteractiveElement, IntoElement, ParentElement, SharedString,
    Styled,
};
use gpui_component::{button::ButtonVariants, h_flex, v_flex, Disableable};

use crate::theme::Theme;
use crate::views::RootView;

/// Curated specialized pack cards for the `qwen4_fast` and `Basalt` Model Search tabs.
pub(crate) fn engine_pack_rows(
    this: &RootView,
    packs: &[crate::model_packs::EnginePackSpec],
    is_basalt: bool,
    query: &str,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> Vec<gpui::AnyElement> {
    use crate::model_packs::{filter_pack_specs, pack_download_allowed};
    use crate::model_tabs::format_byte_size;
    let t = theme.colors;
    let allowed = pack_download_allowed(is_basalt, std::env::consts::OS);
    let mut out: Vec<gpui::AnyElement> = Vec::new();
    out.push(
        div()
            .text_xs()
            .text_color(t.text_secondary)
            .child(if is_basalt {
                "Official Basalt .basalt packs (single file per variant) - save into basalt/<variant> in your Models folder (Settings -> Models)."
            } else {
                "Official qwen4_fast Metal pack (all 9 trunk/n-gram/drafter/profile/tokenizer files together) - saves into qwen4-fast/<pack>/ so serve.py runs it directly."
            })
            .into_any_element(),
    );
    if is_basalt && !allowed {
        out.push(
            div()
                .text_xs()
                .text_color(t.text_secondary)
                .child("Download disabled on macOS: Basalt runs on NVIDIA Blackwell GPUs on Windows or Linux only (not supported on macOS), so multi-GB packs would not run here.")
                .into_any_element(),
        );
    }
    for pack in filter_pack_specs(packs, query) {
        let downloading = this.is_pack_download_active(pack);
        let size_label = format!(
            "{} · {} file{}",
            format_byte_size(pack.total_bytes()),
            pack.files.len(),
            if pack.files.len() == 1 { "" } else { "s" }
        );
        let card = h_flex()
            .id(SharedString::from(format!("pack-card-{}", pack.pack_id)))
            .debug_selector({
                let sel = format!("pack-card-{}", pack.pack_id);
                move || sel.clone()
            })
            .w_full()
            .items_center()
            .gap(px(theme.space_3))
            .rounded(px(theme.radius_card))
            .border_1()
            .border_color(t.border)
            .bg(t.surface_raised)
            .px_4()
            .py_3()
            .child(
                v_flex()
                    .flex_1()
                    .min_w_0()
                    .gap(px(2.0))
                    .child(
                        div()
                            .text_sm()
                            .font_weight(FontWeight::MEDIUM)
                            .text_color(t.text_primary)
                            .child(format!("{} - {size_label}", pack.title)),
                    )
                    .child(
                        div()
                            .text_xs()
                            .text_color(t.text_secondary)
                            .child(format!("{} · {}", pack.repo_id, pack.about)),
                    ),
            )
            .child({
                let spec = pack.clone();
                let sel = format!("pack-download-{}", pack.pack_id);
                div().flex_shrink_0().child(
                    div()
                        .id(SharedString::from(sel.clone()))
                        .debug_selector(move || sel.clone())
                        .child(
                            gpui_component::button::Button::new(SharedString::from(format!(
                                "pack-dl-btn-{}",
                                spec.pack_id
                            )))
                            .primary()
                            .label(if is_basalt && !allowed {
                                "Unavailable on macOS"
                            } else if downloading {
                                "Downloading..."
                            } else {
                                "Download pack"
                            })
                            .disabled(downloading || (is_basalt && !allowed))
                            .on_click(cx.listener(
                                move |this, _e, _w, cx| {
                                    this.download_engine_pack(spec.clone(), is_basalt, cx);
                                },
                            )),
                        ),
                )
            });
        out.push(card.into_any_element());
    }
    out
}
