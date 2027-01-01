//! Native path prompt intents and picked-path/save-path transitions (pure).

use super::effects::{MediaEffect, PathPickPurpose, SavePurpose};
use super::messages::MediaMsg;
use super::model::{AcceleratorChoice, MediaStudioModel};

pub(crate) fn handle_pick_flow(
    model: &mut MediaStudioModel,
    msg: MediaMsg,
) -> Result<Vec<MediaEffect>, MediaMsg> {
    match msg {
        MediaMsg::ImportLocalModelClicked => Ok(vec![MediaEffect::PromptPaths(
            PathPickPurpose::ImportLocalModel,
        )]),
        MediaMsg::AddLocalFolderClicked => Ok(vec![MediaEffect::PromptPaths(
            PathPickPurpose::AddLocalFolder,
        )]),
        MediaMsg::AddSourceImagesClicked => Ok(vec![MediaEffect::PromptPaths(
            PathPickPurpose::AddSourceImages,
        )]),
        MediaMsg::ChooseReferenceVoiceClicked => Ok(vec![MediaEffect::PromptPaths(
            PathPickPurpose::ChooseReferenceVoice,
        )]),
        MediaMsg::ChooseLoraPathClicked => Ok(vec![MediaEffect::PromptPaths(
            PathPickPurpose::CustomLoraPick,
        )]),
        MediaMsg::PathsPicked { purpose, paths } => match purpose {
            PathPickPurpose::AddSourceImages => {
                super::formflow::add_source_paths(model, paths);
                Ok(Vec::new())
            }
            PathPickPurpose::ChooseReferenceVoice => {
                model.draft_mut().reference_voice = paths.first().cloned();
                Ok(Vec::new())
            }
            PathPickPurpose::CustomLoraPick => {
                if let Some(p) = paths.first() {
                    model.draft_mut().accelerator = AcceleratorChoice::CustomLora(p.clone());
                }
                Ok(Vec::new())
            }
            PathPickPurpose::ImportLocalModel | PathPickPurpose::AddLocalFolder => {
                Ok(vec![MediaEffect::ScanLocalMediaFolders])
            }
        },
        MediaMsg::SavePathPicked { purpose, path } => {
            model.op_counter = model.op_counter.saturating_add(1);
            let operation_id = model.op_counter;
            match purpose {
                SavePurpose::ExportZip => {
                    let item_ids = model.filtered_gallery_ids(true);
                    Ok(vec![MediaEffect::BuildZip {
                        item_ids,
                        dest: path,
                        operation_id,
                    }])
                }
                SavePurpose::SaveItemCopy { item_id } => Ok(vec![MediaEffect::CopyExport {
                    item_id,
                    dest: path,
                    operation_id,
                }]),
            }
        }
        other => Err(other),
    }
}
