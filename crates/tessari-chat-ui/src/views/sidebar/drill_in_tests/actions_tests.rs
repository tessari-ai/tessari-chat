use gpui::TestAppContext;
use tessari_chat_types::ChatId;

use super::helpers::{click_at_center, click_project_header, mount_with_projects, pump};
use crate::app::{DeleteSubject, RenameSubject};

#[test]
fn glass_project_drill_in_new_chat_button_invokes_real_store_create_in_project() {
    let mut cx = TestAppContext::single();
    let (view, vtc, fx) = mount_with_projects(&mut cx);
    click_project_header(vtc, fx.p1);
    let before_ids: Vec<ChatId> =
        view.read_with(vtc, |v, _| v.state.chats.iter().map(|c| c.id()).collect());
    assert!(
        vtc.debug_bounds("project-drill-new-chat").is_some(),
        "project-drill-new-chat selector present"
    );

    click_at_center(vtc, "project-drill-new-chat");
    pump(vtc, 8);

    let new_chat_id = view.read_with(vtc, |v, _| {
        v.state
            .chats
            .iter()
            .map(|c| (c.id(), c.project_id()))
            .find(|(id, _)| !before_ids.contains(id))
    });
    let (id, proj) = new_chat_id
        .expect("clicking project-drill-new-chat created a new chat via store create callback");
    assert_eq!(
        proj,
        Some(fx.p1),
        "created chat belongs to drilled-in project id passed to store create callback"
    );
    assert_eq!(
        view.read_with(vtc, |v, _| v.state.current),
        Some(id),
        "newly created project chat selected"
    );
}

#[test]
fn glass_project_drill_in_rename_and_settings_buttons_invoke_real_handlers() {
    let mut cx = TestAppContext::single();
    let (view, vtc, fx) = mount_with_projects(&mut cx);
    click_project_header(vtc, fx.p1);

    assert!(
        vtc.debug_bounds("project-drill-rename").is_some(),
        "project-drill-rename rendered"
    );
    click_at_center(vtc, "project-drill-rename");
    assert_eq!(
        view.read_with(vtc, |v, _| v.state.renaming),
        Some(RenameSubject::Project(fx.p1)),
        "project-drill-rename invokes real begin_rename"
    );
    assert_eq!(
        view.read_with(vtc, |v, _| v.state.sidebar_drill_in),
        Some(fx.p1),
        "rename stays in drill-in"
    );

    view.update(vtc, |v, cx| {
        v.state.renaming = None;
        cx.notify();
    });
    pump(vtc, 1);
    assert!(
        vtc.debug_bounds("project-drill-settings").is_some(),
        "project-drill-settings rendered"
    );
    click_at_center(vtc, "project-drill-settings");
    assert_eq!(
        view.read_with(vtc, |v, _| v.project_settings_open),
        Some(fx.p1),
        "project-drill-settings invokes real open_project_settings"
    );
}

#[test]
fn glass_project_drill_in_delete_button_invokes_real_confirm_delete() {
    let mut cx = TestAppContext::single();
    let (view, vtc, fx) = mount_with_projects(&mut cx);
    click_project_header(vtc, fx.p1);
    assert!(
        vtc.debug_bounds("project-drill-delete").is_some(),
        "project-drill-delete rendered"
    );

    click_at_center(vtc, "project-drill-delete");
    assert!(
        matches!(view.read_with(vtc, |v, _| v.state.confirm_delete.clone()), Some(DeleteSubject::Project(p)) if p == fx.p1),
        "project-drill-delete invokes real ConfirmDelete(Project) for exact project id"
    );
    assert_eq!(
        view.read_with(vtc, |v, _| v.state.sidebar_drill_in),
        Some(fx.p1)
    );
}
