//! Loopback-only static preview server for local HTML previews and browser panel.

mod codec;
mod http;
#[cfg(test)]
mod security_tests;
mod server;
#[cfg(test)]
mod tests;

pub use server::PreviewServer;
