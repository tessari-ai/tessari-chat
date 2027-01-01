//! Pure `MediaStudioModel` + `MediaMsg` -> effects transition entry point (no I/O).

use super::effects::MediaEffect;
use super::messages::MediaMsg;
use super::model::MediaStudioModel;

/// Apply one pure state transition and return typed effects to execute outside pure core.
pub fn update(model: &mut MediaStudioModel, msg: MediaMsg) -> Vec<MediaEffect> {
    let msg = match super::navflow::handle_menu_nav(model, msg) {
        Ok(effects) => return effects,
        Err(m) => m,
    };
    let msg = match super::formflow::handle_form_or_draft(model, msg) {
        Ok(effects) => return effects,
        Err(m) => m,
    };
    let msg = match super::editflow::handle_composer_or_gallery(model, msg) {
        Ok(effects) => return effects,
        Err(m) => m,
    };
    let msg = match super::pickflow::handle_pick_flow(model, msg) {
        Ok(effects) => return effects,
        Err(m) => m,
    };
    super::jobflow::handle_job_or_host(model, msg).unwrap_or_default()
}
