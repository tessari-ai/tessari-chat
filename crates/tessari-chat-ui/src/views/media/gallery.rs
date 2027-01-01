//! Gallery paging, series header, ETA/thumb helpers and gallery section.

use std::path::{Path, PathBuf};

use gpui::{
    div, px, Context, FontWeight, InteractiveElement, IntoElement, ParentElement, Role,
    StatefulInteractiveElement, Styled,
};
use gpui_component::{h_flex, v_flex};

use super::manifest::GalleryItem;
use super::menus::{gated_button, section_label, GateFlags};
use super::messages::MediaMsg;
use super::model::{GalleryFilter, MediaStudioModel};
use super::{gridcards, text};
use crate::theme::Theme;
use crate::views::RootView;

pub const GALLERY_PAGE_SIZE: usize = 60;

pub fn gallery_page_ids(ids: &[String], page: usize) -> Vec<String> {
    let start = page.saturating_mul(GALLERY_PAGE_SIZE);
    let end = start.saturating_add(GALLERY_PAGE_SIZE).min(ids.len());
    if start >= ids.len() || start >= end {
        return Vec::new();
    }
    ids[start..end].to_vec()
}

pub fn series_header_text(model: &MediaStudioModel) -> String {
    let ready_loaded = u32::try_from(model.gallery_items.iter().filter(|i| i.is_complete).count())
        .unwrap_or(u32::MAX);
    let loaded_total = u32::try_from(model.gallery_items.len())
        .unwrap_or(u32::MAX)
        .max(1);
    let (done_shot, total, ready) = if model.phase.is_active() {
        let total = model.total_items.max(1);
        (
            model.completed_items.saturating_add(1).min(total),
            total,
            model.completed_items,
        )
    } else {
        (ready_loaded.min(loaded_total), loaded_total, ready_loaded)
    };
    let seed = if model.active_batch_seed != 0 {
        model.active_batch_seed
    } else {
        model
            .gallery_items
            .first()
            .map(|i| i.batch_seed)
            .unwrap_or(0)
    };
    let model_label = model
        .selected_catalog_row()
        .map(|r| r.descriptor.display_name.clone())
        .filter(|s| !s.is_empty())
        .or_else(|| model.gallery_items.first().map(|i| i.model_label.clone()))
        .unwrap_or_default();
    format!("Shot {done_shot}/{total} · {ready} ready · seed {seed} · {model_label}")
}

pub fn eta_text(step: u32, total_steps: u32, elapsed_secs: u64) -> Option<String> {
    if total_steps == 0 || step == 0 || step >= total_steps || elapsed_secs == 0 {
        return None;
    }
    let avg_ms = elapsed_secs.saturating_mul(1000) / u64::from(step);
    let rem_ms = avg_ms.saturating_mul(u64::from(total_steps.saturating_sub(step)));
    let rem_secs = rem_ms.saturating_add(500) / 1000;
    Some(format!("ETA ~{rem_secs}s"))
}

pub(crate) fn is_regular_file(path: &Path) -> bool {
    std::fs::symlink_metadata(path)
        .map(|m| m.is_file())
        .unwrap_or(false)
}

pub fn thumb_path_for(item: &GalleryItem) -> Option<PathBuf> {
    item.thumb_path
        .iter()
        .chain(std::iter::once(&item.path))
        .find(|p| is_regular_file(p))
        .cloned()
}

pub(crate) fn gallery_block(
    this: &RootView,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> Option<gpui::AnyElement> {
    let m = &this.media.model;
    if m.gallery_items.is_empty() {
        return None;
    }
    let t = theme.colors;
    let all_ids = m.filtered_gallery_ids(false);
    let pages = all_ids.len().div_ceil(GALLERY_PAGE_SIZE).max(1);
    let page = m.gallery_page.min(pages.saturating_sub(1));
    let page_ids = gallery_page_ids(&all_ids, page);
    let has_completed = m.gallery_items.iter().any(|i| i.is_complete);

    let header = h_flex()
        .w_full()
        .flex_wrap()
        .items_center()
        .justify_between()
        .gap(px(8.0))
        .child(
            div()
                .id("media-gallery-header")
                .debug_selector(|| "media-gallery-header".to_string())
                .text_sm()
                .font_weight(FontWeight::SEMIBOLD)
                .text_color(t.text_primary)
                .child(series_header_text(m)),
        )
        .child(gated_button(
            "media-download-all-zip".to_string(),
            text::DOWNLOAD_ALL_ZIP,
            GateFlags {
                enabled: has_completed,
                selected: false,
                is_switch: false,
            },
            theme,
            |this, window, cx| {
                this.dispatch_media(MediaMsg::ExportZipPressed, window, cx);
            },
            cx,
        ));

    let filters = h_flex()
        .w_full()
        .gap(px(6.0))
        .child(gridcards::filter_btn(
            "media-filter-all",
            "All",
            GalleryFilter::All,
            m.gallery_filter,
            theme,
            cx,
        ))
        .child(gridcards::filter_btn(
            "media-filter-pinned",
            "Pinned",
            GalleryFilter::Pinned,
            m.gallery_filter,
            theme,
            cx,
        ))
        .child(gridcards::filter_btn(
            "media-filter-archived",
            "Archived",
            GalleryFilter::Archived,
            m.gallery_filter,
            theme,
            cx,
        ));

    let pager = h_flex()
        .w_full()
        .items_center()
        .gap(px(8.0))
        .child(gated_button(
            "media-gallery-prev".to_string(),
            "Previous page",
            GateFlags {
                enabled: page > 0,
                selected: false,
                is_switch: false,
            },
            theme,
            move |this, window, cx| {
                this.dispatch_media(
                    MediaMsg::GalleryPageSelected(page.saturating_sub(1)),
                    window,
                    cx,
                );
            },
            cx,
        ))
        .child(
            div()
                .id("media-gallery-page-label")
                .debug_selector(|| "media-gallery-page-label".to_string())
                .text_xs()
                .text_color(t.text_secondary)
                .child(format!("Page {} of {}", page.saturating_add(1), pages)),
        )
        .child(gated_button(
            "media-gallery-next".to_string(),
            "Next page",
            GateFlags {
                enabled: page.saturating_add(1) < pages,
                selected: false,
                is_switch: false,
            },
            theme,
            move |this, window, cx| {
                this.dispatch_media(
                    MediaMsg::GalleryPageSelected(page.saturating_add(1)),
                    window,
                    cx,
                );
            },
            cx,
        ));

    let mut by_id: std::collections::HashMap<&str, &GalleryItem> =
        std::collections::HashMap::with_capacity(m.gallery_items.len());
    for it in &m.gallery_items {
        by_id.entry(it.id.as_str()).or_insert(it);
    }
    let mut grid = h_flex().w_full().flex_wrap().gap(px(10.0));
    for id in &page_ids {
        if let Some(&item) = by_id.get(id.as_str()) {
            grid = grid.child(gridcards::gallery_card(item, theme, cx));
        }
    }

    let mut section = v_flex()
        .id("media-gallery-section")
        .debug_selector(|| "media-gallery-section".to_string())
        .w_full()
        .gap(px(10.0))
        .child(section_label("Gallery", theme))
        .child(header)
        .child(filters)
        .child(grid);
    if page_ids.is_empty() {
        section = section.child(
            div()
                .id("media-gallery-filter-empty")
                .role(Role::Status)
                .text_sm()
                .text_color(t.text_secondary)
                .child("No items match this filter. Choose All to show everything."),
        );
    }
    Some(section.child(pager).into_any_element())
}
