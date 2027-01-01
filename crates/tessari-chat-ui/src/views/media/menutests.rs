//! Media Studio pure unit tests (menutests).

use tessari_chat_engine::contract::Modality;
use tessari_chat_engine::contract::TaskKind;
use tessari_chat_engine::fit::FitLevel;

use super::controls;
use super::messages::MediaMsg;
use super::model::*;
use super::navflow::visible_menu_item_count;
use super::testsupport as ts;
use super::update::update;

#[test]
fn new_media_menu_open_and_escape_restores_focus() {
    let mut m = MediaStudioModel::default();
    update(&mut m, MediaMsg::NewMediaToggled);
    assert!(m.new_media_open(), "New media dropdown must open on toggle");
    update(&mut m, MediaMsg::MenuKeyPressed(DropdownKey::Escape));
    assert!(!m.new_media_open(), "Escape must close New media dropdown");
    assert_eq!(m.last_close_reason, Some(CloseReason::Escape));
    assert!(
        m.return_focus_to_trigger,
        "Escape must restore focus to trigger"
    );
}

#[test]
fn new_media_keyboard_down_enter_selects_expected_item() {
    let mut m = MediaStudioModel::default();
    update(&mut m, MediaMsg::NewMediaToggled);
    update(&mut m, MediaMsg::MenuKeyPressed(DropdownKey::Down));
    update(&mut m, MediaMsg::MenuKeyPressed(DropdownKey::Enter));
    assert_eq!(m.modality, ModalityTab::Videos);
    assert_eq!(m.mode, StudioMode::CreateVideo);
    assert!(m.route_active, "selecting item opens Media Studio");
    assert!(!m.new_media_open(), "selecting item closes menu");
}

#[test]
fn new_media_dropdown_wraps_highlight_both_directions() {
    let mut m = MediaStudioModel::default();
    update(&mut m, MediaMsg::NewMediaToggled);
    assert_eq!(visible_menu_item_count(&m, OpenMenu::NewMedia), 5);
    update(&mut m, MediaMsg::MenuKeyPressed(DropdownKey::Up));
    assert_eq!(m.menu_highlight, 4, "Up from 0 wraps to last of 5 items");
    update(&mut m, MediaMsg::MenuKeyPressed(DropdownKey::Down));
    assert_eq!(m.menu_highlight, 0, "Down from last wraps back to 0");
}

#[test]
fn outside_click_close_does_not_force_focus_to_trigger() {
    let mut m = MediaStudioModel::default();
    update(&mut m, MediaMsg::NewMediaToggled);
    update(&mut m, MediaMsg::MenuDismissed(CloseReason::OutsideClick));
    assert!(!m.new_media_open());
    assert_eq!(m.last_close_reason, Some(CloseReason::OutsideClick));
    assert!(!m.return_focus_to_trigger);
}

#[test]
fn new_media_items_exact_five_labels_and_targets() {
    let items = NewMediaItem::all();
    let labels: Vec<&str> = items.iter().map(|i| i.label()).collect();
    assert_eq!(
        labels,
        vec!["Photo", "Video", "Music", "Voice", "Sound effects"]
    );
    assert_eq!(items[0].target_mode(), StudioMode::CreateImages);
    assert_eq!(items[2].target_mode(), StudioMode::Music);
    assert_eq!(items[3].target_mode(), StudioMode::TextToSpeech);
    assert_eq!(items[4].target_mode(), StudioMode::SoundEffects);
    assert!(items
        .iter()
        .all(|i| !i.icon_stem().is_empty() && !i.description().is_empty()));
}

#[test]
fn modality_switch_preserves_per_modality_drafts_and_modes() {
    let mut m = MediaStudioModel::default();
    update(&mut m, MediaMsg::PromptEdited("image prompt".into()));
    update(&mut m, MediaMsg::ModalitySelected(ModalityTab::Videos));
    update(&mut m, MediaMsg::PromptEdited("video prompt".into()));
    update(&mut m, MediaMsg::ModeSelected(StudioMode::EditVideo));
    update(&mut m, MediaMsg::ModalitySelected(ModalityTab::Images));
    assert_eq!(m.draft().prompt, "image prompt");
    assert_eq!(m.mode, StudioMode::CreateImages);
    update(&mut m, MediaMsg::ModalitySelected(ModalityTab::Videos));
    assert_eq!(m.draft().prompt, "video prompt");
    assert_eq!(m.mode, StudioMode::EditVideo);
}

#[test]
fn route_roundtrip_preserves_drafts() {
    let mut m = MediaStudioModel::default();
    update(&mut m, MediaMsg::RouteOpened);
    update(&mut m, MediaMsg::PromptEdited("keep me".into()));
    update(&mut m, MediaMsg::RouteLeft);
    assert!(!m.route_active);
    assert!(m.open_menu.is_none(), "leaving route closes open menus");
    update(&mut m, MediaMsg::RouteOpened);
    assert!(m.route_active && m.draft().prompt == "keep me");
}

#[test]
fn mode_change_filters_unsupported_model_tasks() {
    let t2i_only = ts::make_row(
        "t2i",
        Modality::Image,
        vec![TaskKind::TextToImage],
        false,
        FitLevel::Good,
        Vec::new(),
    );
    let modes = controls::modes_for_model(ModalityTab::Images, Some(&t2i_only.descriptor));
    assert!(modes.contains(&StudioMode::CreateImages));
    assert!(
        !modes.contains(&StudioMode::EditImage),
        "model without ImageEdit must not offer Edit image"
    );
    assert!(!modes.contains(&StudioMode::BatchPhotoEdit));
}
