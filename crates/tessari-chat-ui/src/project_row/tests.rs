//! Pure routing model tests: C20 side-button propagation guard preserved + C11 primary drill-in directive.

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
                m.header_drill_in_count, 0,
                "{btn} side click triggers 0 drill-in navigations (strengthened C20 guard)"
            );
            assert!(!m.drill_in, "{btn} side click never enters drill-in");
            assert_eq!(
                m.expanded, initial_expanded,
                "{btn} click leaves expanded unchanged"
            );

            // Reconciled per explicit GOAL-023 C11 user directive (2026-12-31): primary project click
            // navigates into project drill-in instead of legacy C20 inline expand toggle.
            let mut h = ProjectRowClickModel::new(initial_expanded);
            h.click_header();
            assert!(
                h.drill_in,
                "primary project click enters drill-in per C11 directive"
            );
            assert_eq!(
                h.header_drill_in_count, 1,
                "primary click enters drill-in exactly once"
            );
            assert_eq!(h.side_action_count, 0, "header click fires 0 side actions");
            assert_eq!(
                h.expanded, initial_expanded,
                "primary drill-in navigation does not toggle inline collapsed state"
            );
        }
    }
}
