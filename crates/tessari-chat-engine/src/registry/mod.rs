//! Model family plugin contracts and deterministic family registry.

pub mod family;
pub mod store;

pub use family::{FamilyPlugin, LoadContext, ModelInstance};
pub use store::FamilyRegistry;

#[cfg(test)]
mod tests;
