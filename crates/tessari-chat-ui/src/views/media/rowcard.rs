//! Single catalog model row card (fit badge text, quant pills, LocalOnly-safe actions, license).

use gpui::{
    div, px, Context, FontWeight, InteractiveElement, IntoElement, ParentElement, Role,
    SharedString, StatefulInteractiveElement, Styled,
};
use gpui_component::{h_flex, v_flex};

use super::controls;
use super::menus::action_button;
use super::messages::MediaMsg;
use super::model::{CatalogRow, FitBadgeKind, MediaStudioModel};
use super::text;
use crate::theme::Theme;
use crate::views::glass::ui_icon;
use crate::views::RootView;

fn fit_icon_name(badge: FitBadgeKind) -> &'static str {
    match badge {
        FitBadgeKind::Good => "sparkles",
        FitBadgeKind::Maybe => "clock",
        FitBadgeKind::No => "archive",
    }
}

pub(crate) fn model_row_card(
    row: &CatalogRow,
    m: &MediaStudioModel,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> gpui::AnyElement {
    let t = theme.colors;
    let _ = cx;

    let fid = row.descriptor.family_id.as_str().to_string();
    let is_selected = m.selected_family_id.as_deref() == Some(fid.as_str());
    let badge = row.fit_badge();
    let fit_label = badge.label();
    let badge_sel = format!("fit-badge-{fid}");
    let sel_sel = format!("model-select-{fid}");
    let dl_sel = format!("model-download-{fid}");
    let size_text = row
        .current_quant()
        .map(|q| controls::gb_label(q.bytes))
        .unwrap_or_else(|| "Size unknown".to_string());
    let mem_label = row.memory_state_label(m);

    let mut card = v_flex()
        .w_full()
        .p(px(10.0))
        .gap(px(6.0))
        .rounded(px(theme.radius_card))
        .border_1()
        .border_color(if is_selected { t.accent } else { t.border })
        .bg(t.surface_base)
        .child(
            h_flex()
                .w_full()
                .items_center()
                .justify_between()
                .child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .text_sm()
                        .font_weight(FontWeight::BOLD)
                        .text_color(t.text_primary)
                        .child(row.descriptor.display_name.clone()),
                )
                .child(
                    div()
                        .text_xs()
                        .text_color(t.text_secondary)
                        .child(size_text),
                ),
        )
        .child(
            h_flex()
                .w_full()
                .items_center()
                .justify_between()
                .child(
                    div()
                        .id(SharedString::from(badge_sel.clone()))
                        .debug_selector(move || badge_sel.clone())
                        .role(Role::Status)
                        .aria_label(fit_label)
                        .px(px(8.0))
                        .py(px(2.0))
                        .rounded(px(999.0))
                        .bg(t.surface_hover)
                        .text_color(t.text_primary)
                        .text_xs()
                        .font_weight(FontWeight::SEMIBOLD)
                        .flex()
                        .items_center()
                        .gap(px(4.0))
                        .child(ui_icon(fit_icon_name(badge), 12.0, t.accent))
                        .child(fit_label),
                )
                .child(
                    div()
                        .text_xs()
                        .text_color(t.text_secondary)
                        .child(mem_label),
                ),
        );

    if !row.quants.is_empty() {
        let mut qrow = h_flex().gap(px(4.0));
        for (qi, q) in row.quants.iter().enumerate() {
            let qid = format!("quant-{fid}-{qi}");
            let qid_leak: &'static str = Box::leak(qid.into_boxed_str());
            let fid_q = fid.clone();
            qrow = qrow.child(action_button(
                qid_leak,
                &q.label,
                qi == row.quant_idx,
                false,
                theme,
                move |this, window, cx| {
                    this.dispatch_media(
                        MediaMsg::QuantSelected {
                            family_id: fid_q.clone(),
                            quant_idx: qi,
                        },
                        window,
                        cx,
                    );
                },
                cx,
            ));
        }
        card = card.child(qrow);
    }

    let mut actions = h_flex().w_full().gap(px(6.0));
    if row.can_download() {
        let dl_leak: &'static str = Box::leak(dl_sel.into_boxed_str());
        let fid_dl = fid.clone();
        let q_idx_dl = row.quant_idx;
        actions = actions.child(action_button(
            dl_leak,
            text::DOWNLOAD,
            false,
            false,
            theme,
            move |this, window, cx| {
                this.dispatch_media(
                    MediaMsg::DownloadModelPressed {
                        family_id: fid_dl.clone(),
                        quant_idx: q_idx_dl,
                    },
                    window,
                    cx,
                );
            },
            cx,
        ));
    }
    let sel_leak: &'static str = Box::leak(sel_sel.into_boxed_str());
    let action_label = if row.installed_locally && is_selected {
        text::USE_LOCAL
    } else {
        text::SELECT
    };
    let fid_sel = fid.clone();
    let quant_id_sel = row.current_quant().map(|q| q.id.clone());
    actions = actions.child(action_button(
        sel_leak,
        action_label,
        is_selected,
        false,
        theme,
        move |this, window, cx| {
            this.dispatch_media(
                MediaMsg::ModelSelected {
                    family_id: fid_sel.clone(),
                    quant_id: quant_id_sel.clone(),
                },
                window,
                cx,
            );
        },
        cx,
    ));
    card = card.child(actions);

    if is_selected {
        card = card.child(div().text_xs().text_color(t.text_secondary).child(format!(
            "{} · {}",
            row.descriptor.attribution, row.descriptor.license
        )));
    }

    card.into_any_element()
}
