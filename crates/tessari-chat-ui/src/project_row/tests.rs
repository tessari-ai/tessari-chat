//! Pure C20 routing model tests: side action fires exactly once, 0 header toggles; header toggles once, 0 side actions.

use super::routing::{side_button_stop_propagation, ProjectRowClickModel};

#[test]
fn project_row_pure_bubbling_model_side_buttons_vs_header_counts() {
    assert!(
        side_button_stop_propagation(),
        "side buttons must stop propagation to row header"
    );
    for initial_expanded in [false, true] {
        for btn in ["add", "rename", "settings", "del"] {
            let mut m = ProjectRowClickModel::new(initial_expanded);
            m.click_side_button(btn);
            assert_eq!(
                m.side_action_count, 1,
                "{btn} side callback fires exactly once"
            );
            assert_eq!(
                m.header_toggle_count, 0,
                "{btn} click triggers 0 header toggles"
            );
            assert_eq!(
                m.expanded, initial_expanded,
                "{btn} click leaves expanded unchanged"
            );

            let mut h = ProjectRowClickModel::new(initial_expanded);
            h.click_header();
            assert_eq!(
                h.header_toggle_count, 1,
                "header click toggles exactly once"
            );
            assert_eq!(h.side_action_count, 0, "header click fires 0 side actions");
            assert_eq!(
                h.expanded, !initial_expanded,
                "header click toggles expanded state"
            );
        }
    }
}
