//! Pure token tests for `menu_density` helpers and sidebar source guard.

use gpui::FontWeight;

use crate::menu_density::{
    bottom_row_height_px, card_gap_px, divider_my_px, expected_bottom_nav_height_px,
    expected_more_card_height_px, icon_label_gap_px, icon_slot_px, menu_container_gap_px,
    min_row_height_floor_px, more_row_height_px, nav_row_font_weight, outer_inset_px,
    right_slot_px, row_px_px, row_py_px,
};
use crate::theme::Theme;

#[test]
fn menu_density_exact_token_formulas_and_baseline_compaction() {
    let t = Theme::dark();
    assert_eq!(outer_inset_px(&t), t.space_1, "outer inset space_1 4px");
    assert_eq!(row_py_px(&t), t.space_1, "row py space_1 4px");
    assert_eq!(row_px_px(&t), t.space_2, "row px space_2 8px");
    assert_eq!(
        icon_label_gap_px(&t),
        t.space_2,
        "icon-label gap space_2 8px"
    );
    assert_eq!(card_gap_px(&t), t.space_1, "card row gap space_1 4px");
    assert_eq!(divider_my_px(&t), t.space_1, "divider my space_1 4px");
    assert_eq!(
        menu_container_gap_px(&t),
        t.space_1,
        "bottom bar gap space_1 4px"
    );
    assert_eq!(icon_slot_px(&t), 16.0, "icon slot 16px");
    assert_eq!(
        right_slot_px(&t),
        t.space_3,
        "right chevron slot space_3 12px"
    );
    assert_eq!(bottom_row_height_px(&t), 32.0, "bottom row 32px exact");
    assert_eq!(
        more_row_height_px(&t),
        32.0,
        "More item row 32px centered row exact"
    );
    assert_eq!(min_row_height_floor_px(&t), 28.0);
    assert!(
        bottom_row_height_px(&t) < 48.0,
        "bottom rows strictly more compact than 48px"
    );
    assert!(
        more_row_height_px(&t) < 42.0,
        "More rows strictly more compact than 42px"
    );
    assert!(expected_bottom_nav_height_px(&t) < 256.0 && expected_bottom_nav_height_px(&t) < 200.0);
    assert_eq!(
        expected_more_card_height_px(&t),
        150.0,
        "4-item card height 150px exact (without Chats)"
    );
    assert_eq!(
        expected_bottom_nav_height_px(&t),
        5.0 * bottom_row_height_px(&t) + 4.0 * menu_container_gap_px(&t)
    );
    assert_eq!(
        expected_more_card_height_px(&t),
        4.0 * more_row_height_px(&t) + 3.0 * card_gap_px(&t) + 2.0 * outer_inset_px(&t) + 2.0
    );
}

#[test]
fn menu_density_dark_and_light_parity_floors_and_no_overlap_budget() {
    let dark = Theme::dark();
    let light = Theme::light();
    for t in [dark, light] {
        assert_eq!(outer_inset_px(&t), outer_inset_px(&dark));
        assert_eq!(row_px_px(&t), row_px_px(&dark));
        assert_eq!(bottom_row_height_px(&t), bottom_row_height_px(&dark));
        assert_eq!(more_row_height_px(&t), more_row_height_px(&dark));
        assert!(
            (4.0..=8.0).contains(&outer_inset_px(&t)),
            "outer inset in 4-8px"
        );
        assert!((8.0..=12.0).contains(&row_px_px(&t)), "row px in 8-12px");
        assert!(icon_label_gap_px(&t) >= 4.0, "icon-label gap floor 4px");
        assert!(divider_my_px(&t) >= 4.0, "divider my >= 4px");
        assert!(bottom_row_height_px(&t) >= min_row_height_floor_px(&t));
        assert!(more_row_height_px(&t) >= min_row_height_floor_px(&t));
        assert!(more_row_height_px(&t) >= 28.0, "More row hit floor 28px");
        assert!(
            bottom_row_height_px(&t) >= 28.0,
            "bottom row hit floor 28px"
        );
        let chrome =
            2.0 * row_px_px(&t) + icon_slot_px(&t) + icon_label_gap_px(&t) + right_slot_px(&t);
        assert!(
            188.0 - chrome >= 100.0,
            "label budget >=100px got {} (chrome {chrome})",
            188.0 - chrome
        );
    }
    assert_eq!(dark.space_1, light.space_1);
    assert_eq!(dark.space_2, light.space_2);
    assert_eq!(dark.space_3, light.space_3);
}

#[test]
fn menu_density_non_color_font_weight_for_selected_and_unselected() {
    let selected = true;
    let unselected = false;
    assert_eq!(nav_row_font_weight(selected), FontWeight::BOLD);
    assert_eq!(nav_row_font_weight(unselected), FontWeight::NORMAL);
    assert_ne!(
        nav_row_font_weight(selected),
        nav_row_font_weight(unselected)
    );
}

#[test]
fn menu_density_source_guards_no_w_fit_and_clean_ascii_files() {
    let sidebar = include_str!("views/sidebar.rs");
    let start = sidebar
        .find("fn bottom_nav_bar(")
        .unwrap_or_else(|| panic!("bottom_nav_bar missing in sidebar.rs"));
    let section = &sidebar[start..];
    assert_eq!(
        section.matches(".w_fit(").count(),
        0,
        "0 .w_fit() in bottom bar or More code"
    );
    assert_eq!(
        section.matches(".w_auto(").count(),
        0,
        "0 .w_auto() width-fit in bottom bar or More code"
    );
    assert!(
        section.matches("nav_row_font_weight(").count() >= 3,
        "all 3 row builders use nav_row_font_weight helper"
    );
    assert!(
        section.contains("bottom_row_height_px("),
        "bottom rows use bottom_row_height_px"
    );
    assert!(
        section.contains("more_row_height_px("),
        "More rows use more_row_height_px"
    );
    assert!(
        section.contains("outer_inset_px(") && section.contains("card_gap_px("),
        "card uses outer_inset and card_gap helpers"
    );
    assert!(
        !section.contains(".px_3()") && !section.contains(".py_2()"),
        "bottom/More rows no longer use px_3/py_2 8px/12px"
    );

    assert!(
        section.contains(".role(Role::Button)"),
        "bottom buttons keep Role::Button"
    );
    assert!(
        section.contains(".role(Role::Menu)"),
        "More card keeps Role::Menu"
    );
    assert!(
        section.contains(".role(Role::MenuItem)"),
        "More items keep non-empty Role::MenuItem"
    );
    assert!(
        section.contains(".aria_label(label)"),
        "item aria_label(label) binding present"
    );
    assert!(
        section.matches(".aria_label(").count() >= 4,
        "4 source aria_label call sites (row builders + card)"
    );
    assert!(
        !section.contains(r#".aria_label("")"#),
        "no empty aria_label literal in bottom bar or More card"
    );
    assert!(
        section.contains(".on_mouse_down_out(") && section.contains("cx.stop_propagation();"),
        "existing dismissal/stop-propagation handlers preserved"
    );
    let md_src = include_str!("menu_density.rs");
    assert!(md_src.is_ascii(), "menu_density.rs pure ASCII");
    assert!(md_src.lines().count() <= 500, "menu_density.rs <=500 lines");
}
