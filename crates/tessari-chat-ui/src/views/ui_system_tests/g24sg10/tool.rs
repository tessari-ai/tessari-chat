//! Window test `sidebar_control_tool_show_hide_toggle_and_width_for_foreground_only` (`C18` `T-24`).

use super::{mount_root, plant_sentinel, saved_width, sentinel_intact, shell_width};
use crate::sidebarcontrol::UiPanelAction;
use crate::views::RootView;
use gpui::VisualTestContext;
use tessari_chat_types::ChatId;

fn run_action(
    view: &gpui::Entity<RootView>,
    vtc: &mut VisualTestContext,
    source: ChatId,
    action: UiPanelAction,
) -> Result<(), String> {
    let r = view.update(vtc, |v, cx| {
        v.apply_ui_panel_action_for_chat(source, action, cx)
    });
    for _ in 0..4 {
        vtc.run_until_parked();
    }
    super::draw_now(vtc);
    r
}

fn assert_bg_refused(res: Result<(), String>, label: &str) {
    match res {
        Ok(()) => {
            panic!("background sidebar action must return refusal Err for background chat: {label}")
        }
        Err(e) => assert!(
            e.contains("foreground chat"),
            "background refusal must name foreground chat for {label}, got: {e}"
        ),
    }
}

#[gpui::test]
fn sidebar_control_tool_show_hide_toggle_and_width_for_foreground_only(
    cx: &mut gpui::TestAppContext,
) {
    let (store, view, vtc) = mount_root(cx);
    let fg = view
        .read_with(vtc, |v, _| v.state.current)
        .expect("mounted view has foreground chat");

    let r_hide = run_action(&view, vtc, fg, UiPanelAction::Hide);
    assert!(
        r_hide.is_ok(),
        "foreground sidebar_control must return Ok on foreground chat"
    );
    assert!(
        view.read_with(vtc, |v, _| v.state.sidebar_collapsed),
        "foreground sidebar_control hide must collapse sidebar"
    );

    assert!(run_action(&view, vtc, fg, UiPanelAction::Show).is_ok());
    assert!(
        !view.read_with(vtc, |v, _| v.state.sidebar_collapsed),
        "foreground sidebar_control show must expand sidebar"
    );

    assert!(run_action(&view, vtc, fg, UiPanelAction::Toggle).is_ok());
    assert!(
        view.read_with(vtc, |v, _| v.state.sidebar_collapsed),
        "foreground sidebar_control toggle must flip collapsed state"
    );
    assert!(run_action(&view, vtc, fg, UiPanelAction::Toggle).is_ok());
    assert!(!view.read_with(vtc, |v, _| v.state.sidebar_collapsed));

    assert!(run_action(&view, vtc, fg, UiPanelAction::SetWidth(350)).is_ok());
    assert!(
        (view.read_with(vtc, |v, _| v.sidebar_width_px()) - 350.0).abs() < 0.01,
        "foreground set_width 350 must update sidebar width"
    );
    assert!(
        (shell_width(vtc) - 350.0).abs() < 0.01,
        "foreground set_width must resize rendered left-sidebar-shell to 350px"
    );
    assert!(
        (saved_width(&store) - 350.0).abs() < 0.01,
        "foreground set_width must persist 350 via save_app_settings"
    );

    assert!(run_action(&view, vtc, fg, UiPanelAction::SetWidth(999)).is_ok());
    assert!(
        (view.read_with(vtc, |v, _| v.sidebar_width_px()) - 480.0).abs() < 0.01,
        "sidebar set_width 999 must clamp to 480 in UI state"
    );
    assert!(run_action(&view, vtc, fg, UiPanelAction::SetWidth(10)).is_ok());
    assert!(
        (view.read_with(vtc, |v, _| v.sidebar_width_px()) - 220.0).abs() < 0.01,
        "sidebar set_width 10 must clamp to 220 in UI state"
    );
    assert!(run_action(&view, vtc, fg, UiPanelAction::SetWidth(276)).is_ok());

    // Background chat: every action kind refused with zero visible/state/settings change.
    let bg = ChatId::new();
    assert_ne!(
        bg, fg,
        "background chat id must differ from foreground chat id"
    );
    for (lbl, action) in [
        ("show", UiPanelAction::Show),
        ("hide", UiPanelAction::Hide),
        ("toggle", UiPanelAction::Toggle),
        ("set_width", UiPanelAction::SetWidth(460)),
    ] {
        plant_sentinel(&store);
        let before_c = view.read_with(vtc, |v, _| v.state.sidebar_collapsed);
        let before_w = view.read_with(vtc, |v, _| v.sidebar_width_px());
        let res = run_action(&view, vtc, bg, action);
        assert_bg_refused(res, lbl);
        assert_eq!(
            view.read_with(vtc, |v, _| v.state.sidebar_collapsed),
            before_c,
            "background chat must not change sidebar collapsed flag"
        );
        assert!(
            (view.read_with(vtc, |v, _| v.sidebar_width_px()) - before_w).abs() < f32::EPSILON,
            "background chat must not change sidebar width state"
        );
        assert!(
            (shell_width(vtc) - before_w).abs() < 0.01,
            "background chat must not change rendered sidebar bounds (zero visible change)"
        );
        assert!(
            sentinel_intact(&store),
            "background refusal must cause zero save_app_settings writes (sentinel intact)"
        );
    }
}
