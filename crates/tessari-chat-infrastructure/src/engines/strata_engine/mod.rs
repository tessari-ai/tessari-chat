//! Standalone Strata engine (Terminal/Control bundle) install, update and managed resolution.

mod install;
mod install_io;
mod manifest;
mod resolve;

pub use install::{install_managed_strata_engine_with, ManagedStrataInstallOutcome};
pub use install_io::{RealStrataInstallIo, StrataCmdOut, StrataInstallIo};
pub use manifest::{
    managed_strata_cli, managed_strata_root, parse_install_manifest, platform_key,
    sha256_hex_bytes, StrataTerminalPackage, DEFAULT_STRATA_FEED,
};
pub use resolve::{default_managed_engines_root, resolve_strata_with};

#[cfg(test)]
mod tests;

#[cfg(test)]
mod install_tests;
