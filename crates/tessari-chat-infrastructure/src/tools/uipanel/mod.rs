//! User-requested UI panel model tools (`GOAL-024` amendment 2 `R-005`).
//!
//! Specs are built and tested directly here; registration into `tool_specs()`
//! happens atomically later in `T-27` (stays out of `tool_specs()` in `SG-10`).

mod sidebar;

#[cfg(test)]
mod tests;

pub use sidebar::{sidebar_control_tool_spec, validate_sidebar_control_args, SidebarControlAction};
