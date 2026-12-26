//! Claude-compatible plugin and marketplace format parsers, command expansion and capability fingerprints.

mod command_files;
pub mod hooks;
mod hooks_inventory;
mod layout;
mod manifest;
mod marketplace;
#[cfg(test)]
mod native_source_tests;
mod scan_parts;
#[cfg(test)]
mod test_support;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_market;

pub use command_files::{capability_fingerprint, expand_plugin_vars, render_command_body};
pub use layout::{parse_plugin_dir, ParsedPlugin, ScannedCommand, ScannedPluginSkill};
pub use manifest::{resolve_plugin_rel, validate_plugin_name};
pub use marketplace::{
    load_marketplace, parse_marketplace_str, MarketplaceEntry, MarketplaceManifest,
    MarketplaceSource,
};
