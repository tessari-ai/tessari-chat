//! Menu, navigation, modality/mode/model and dropdown keyboard transitions (pure).

use tessari_chat_engine::catalog::QuantSourceKind;

use super::effects::{MediaEffect, ModelDownloadSpec};
use super::messages::MediaMsg;
use super::model::{
    CloseReason, DropdownKey, MediaStudioModel, NewMediaItem, OpenMenu, StudioSubView,
};
use super::text;

pub(crate) fn close_open_menu(model: &mut MediaStudioModel, reason: CloseReason) {
    model.open_menu = None;
    model.last_close_reason = Some(reason);
    model.return_focus_to_trigger = matches!(
        reason,
        CloseReason::Escape | CloseReason::Toggled | CloseReason::ItemChosen
    );
}

fn select_new_media_item(model: &mut MediaStudioModel, item: NewMediaItem) -> Vec<MediaEffect> {
    let tab = item.target_tab();
    let mode = item.target_mode();
    model.modality = tab;
    model.mode = mode;
    model.last_modes[tab.idx()] = mode;
    model.route_active = true;
    model.sub_view = StudioSubView::Studio;
    close_open_menu(model, CloseReason::ItemChosen);
    Vec::new()
}

pub(crate) fn handle_menu_nav(
    model: &mut MediaStudioModel,
    msg: MediaMsg,
) -> Result<Vec<MediaEffect>, MediaMsg> {
    match msg {
        MediaMsg::NewMediaToggled => {
            if model.new_media_open() {
                close_open_menu(model, CloseReason::Toggled);
            } else {
                model.open_menu = Some(OpenMenu::NewMedia);
                model.menu_highlight = 0;
                model.return_focus_to_trigger = false;
            }
            Ok(Vec::new())
        }
        MediaMsg::MenuOpened(menu) => {
            model.open_menu = Some(menu);
            model.menu_highlight = 0;
            model.return_focus_to_trigger = false;
            Ok(Vec::new())
        }
        MediaMsg::MenuDismissed(reason) => {
            close_open_menu(model, reason);
            Ok(Vec::new())
        }
        MediaMsg::MenuKeyPressed(key) => {
            let Some(menu) = model.open_menu else {
                return Err(MediaMsg::MenuKeyPressed(key));
            };
            match key {
                DropdownKey::Escape => close_open_menu(model, CloseReason::Escape),
                DropdownKey::Up | DropdownKey::Down => {
                    let n = visible_menu_item_count(model, menu).max(1);
                    model.menu_highlight = if key == DropdownKey::Down {
                        (model.menu_highlight + 1) % n
                    } else {
                        (model.menu_highlight + n - 1) % n
                    };
                }
                DropdownKey::Enter => {
                    if menu == OpenMenu::NewMedia {
                        let items = NewMediaItem::all();
                        let item = items[model.menu_highlight.min(items.len() - 1)];
                        return Ok(select_new_media_item(model, item));
                    }
                    close_open_menu(model, CloseReason::ItemChosen);
                }
            }
            Ok(Vec::new())
        }
        MediaMsg::NewMediaItemSelected(item) => Ok(select_new_media_item(model, item)),
        MediaMsg::ModalitySelected(tab) => {
            model.last_modes[model.modality.idx()] = model.mode;
            model.modality = tab;
            model.mode = model.last_modes[tab.idx()];
            model.op_counter = model.op_counter.saturating_add(1);
            model.compose_op_id = model.op_counter;
            model.composing = false;
            model.builder_preview = None;
            if model.open_menu.is_some() {
                close_open_menu(model, CloseReason::ModalityChanged);
            }
            Ok(Vec::new())
        }
        MediaMsg::ModeSelected(mode) => {
            model.mode = mode;
            model.modality = mode.modality();
            model.last_modes[mode.modality().idx()] = mode;
            if model.open_menu == Some(OpenMenu::Mode) {
                close_open_menu(model, CloseReason::ItemChosen);
            }
            Ok(Vec::new())
        }
        MediaMsg::ModelSelected {
            family_id,
            quant_id,
        } => {
            model.selected_family_id = Some(family_id.clone());
            if let (Some(qid), Some(row)) = (
                quant_id,
                model
                    .catalog
                    .iter_mut()
                    .find(|r| r.descriptor.family_id.as_str() == family_id),
            ) {
                if let Some(pos) = row.quants.iter().position(|q| q.id == qid) {
                    row.quant_idx = pos;
                }
            }
            if model.open_menu == Some(OpenMenu::Model) {
                close_open_menu(model, CloseReason::ItemChosen);
            }
            Ok(Vec::new())
        }
        MediaMsg::QuantSelected {
            family_id,
            quant_idx,
        } => {
            if let Some(row) = model
                .catalog
                .iter_mut()
                .find(|r| r.descriptor.family_id.as_str() == family_id)
            {
                if quant_idx < row.quants.len() {
                    row.quant_idx = quant_idx;
                }
            }
            Ok(Vec::new())
        }
        MediaMsg::RouteOpened => {
            model.route_active = true;
            model.sub_view = StudioSubView::Studio;
            Ok(Vec::new())
        }
        MediaMsg::RouteLeft => {
            model.route_active = false;
            if model.open_menu.is_some() {
                close_open_menu(model, CloseReason::NavigatedAway);
            }
            model.open_menu = None;
            Ok(Vec::new())
        }
        MediaMsg::SubViewSelected(sv) => {
            model.sub_view = sv;
            Ok(Vec::new())
        }
        MediaMsg::DownloadModelPressed {
            family_id,
            quant_idx,
        } => {
            let spec = model
                .catalog
                .iter()
                .find(|r| r.descriptor.family_id.as_str() == family_id)
                .filter(|r| !r.installed_locally)
                .and_then(|r| r.quants.get(quant_idx).map(|q| (r, q)))
                .filter(|(_, q)| q.source_kind == QuantSourceKind::RemoteDownload)
                .and_then(|(r, q)| {
                    let url = q.download_url.as_deref()?;
                    let (repo, file) = url.rsplit_once('/')?;
                    Some(ModelDownloadSpec {
                        key: format!("{family_id}:{}", q.id),
                        family_id: family_id.clone(),
                        quant_id: q.id.clone(),
                        repo: repo.to_string(),
                        file: file.to_string(),
                        sha256: q.sha256.clone(),
                    })
                    .map(|s| (s, r.descriptor.display_name.clone()))
                });
            match spec {
                Some((s, label)) => {
                    model.download_key = Some(s.key.clone());
                    model.download_label = label;
                    model.inline_error = None;
                    Ok(vec![MediaEffect::StartModelDownload(s)])
                }
                None => {
                    model.inline_error = Some(text::LOCAL_ONLY_NO_DOWNLOAD.to_string());
                    Ok(Vec::new())
                }
            }
        }
        other => Err(other),
    }
}

pub fn visible_menu_item_count(model: &MediaStudioModel, menu: OpenMenu) -> usize {
    match menu {
        OpenMenu::NewMedia => NewMediaItem::all().len(),
        OpenMenu::Mode => super::controls::modes_for_model(
            model.modality,
            model.selected_catalog_row().map(|r| &r.descriptor),
        )
        .len(),
        OpenMenu::Model => model.catalog.len(),
        _ => 1,
    }
}
