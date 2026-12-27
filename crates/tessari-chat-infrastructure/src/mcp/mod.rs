//! MCP client protocol and configuration helpers.

pub mod client;
pub mod config;
mod config_entry;
mod config_export;
mod config_oauth;
pub mod encoding;
pub mod error;
pub mod headers;
pub mod http;
mod http_legacy;
mod http_modern;
mod http_wire;
pub mod jsonrpc;
pub mod oauth;
mod oauth_callback;
mod oauth_client_flow;
mod oauth_discovery;
mod oauth_flow;
pub mod oauth_pkce;
pub mod oauth_types;
pub mod session;
pub mod sse;
pub mod stdio;
mod stdio_connect;
pub mod stdio_env;
mod stdio_io;

#[cfg(test)]
mod config_oauth_export_tests;
#[cfg(test)]
mod config_tests;
#[cfg(test)]
mod http_fixture;
#[cfg(test)]
mod http_legacy_test_common;
#[cfg(test)]
mod http_legacy_tests;
#[cfg(test)]
mod http_modern_more_tests;
#[cfg(test)]
mod http_security_tests;
#[cfg(test)]
mod http_test_common;
#[cfg(test)]
mod http_tests;
#[cfg(test)]
mod http_xtransport_tests;
#[cfg(test)]
mod oauth_callback_tests;
#[cfg(test)]
mod oauth_discovery_tests;
#[cfg(test)]
mod oauth_flow_test_common;
#[cfg(test)]
mod oauth_flow_tests;
#[cfg(test)]
mod oauth_mock_as;
#[cfg(test)]
mod oauth_pure_tests;
#[cfg(test)]
mod stdio_env_tests;
#[cfg(test)]
mod stdio_fixture_py;
#[cfg(test)]
mod stdio_lifecycle_tests;
#[cfg(test)]
mod stdio_pure_tests;
#[cfg(test)]
mod stdio_tests;
