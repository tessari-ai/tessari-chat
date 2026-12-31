use gpui::TestAppContext;

use super::helpers::{click_at_center, mount_with_projects, reset_overlays, sel};

#[test]
fn glass_project_drill_in_main_side_buttons_never_enter_drill_in() {
    let mut cx = TestAppContext::single();
    let (view, vtc, fx) = mount_with_projects(&mut cx);
    for prefix in [
        "project-add-",
        "project-rename-",
        "project-settings-",
        "project-del-",
    ] {
        reset_overlays(&view, vtc);
        let bsel = format!("{prefix}{}", fx.p1);
        assert!(
            vtc.debug_bounds(sel(&bsel)).is_some(),
            "main side button {bsel} rendered"
        );
        click_at_center(vtc, &bsel);
        assert_eq!(
            view.read_with(vtc, |v, _| v.state.sidebar_drill_in),
            None,
            "main side action {bsel} click must never enter project drill-in (C20 propagation guard)"
        );
        if prefix == "project-del-" {
            assert!(
                view.read_with(vtc, |v, _| v.state.confirm_delete.is_some()),
                "delete action still fired"
            );
        } else if prefix == "project-rename-" {
            assert!(
                view.read_with(vtc, |v, _| v.state.renaming.is_some()),
                "rename action still fired"
            );
        } else if prefix == "project-settings-" {
            assert!(
                view.read_with(vtc, |v, _| v.project_settings_open.is_some()),
                "settings action still fired"
            );
        }
    }
}
