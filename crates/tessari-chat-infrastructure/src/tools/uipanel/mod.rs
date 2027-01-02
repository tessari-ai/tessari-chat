//! User-requested UI panel model tools (`GOAL-024` amendment 2 `R-005`).

mod browser;
mod exec;
mod openfile;
mod port;
mod sidebar;

#[cfg(test)]
mod browsertest;
#[cfg(test)]
mod openfileguard;
#[cfg(test)]
mod openfiletest;
#[cfg(test)]
mod sessiontest;
#[cfg(test)]
mod specstest;
#[cfg(test)]
mod tests;

pub use browser::{
    browser_control_tool_spec, execute_browser_control, validate_browser_control_args,
    BrowserAction, BROWSER_UNTRUSTED_NOTE,
};
pub use exec::execute_ui_panel_tool;
pub use openfile::{
    execute_open_file, open_file_in_panel_tool_spec, resolve_open_file_in_roots,
    validate_open_file_in_panel_args, OpenFileArgs, ResolvedOpenFile,
};
pub use port::{
    dispatch_port, PanelFileKind, SharedUiPanelPort, UiPanelAction, UiPanelEffectPort,
    UI_PANEL_UNAVAILABLE_MSG,
};
pub use sidebar::{sidebar_control_tool_spec, validate_sidebar_control_args, SidebarControlAction};
