//! User attachment preparation (blocking loader) shared by stream requests.

pub mod loader;
pub(crate) mod projection;

pub use loader::prepare_attachments_blocking;

#[cfg(test)]
mod tests;

#[cfg(test)]
mod projection_tests;
