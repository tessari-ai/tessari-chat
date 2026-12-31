//! Pure-Rust `.pt` zip + pickle checkpoint loading and stride/offset gather.

mod checkpoint;
mod convert;
mod gather;
mod node;
mod opcodes;
pub mod pickle;
mod reducers;
mod scalar_ops;
mod slots;
mod tree;
mod types;

pub use checkpoint::PtCheckpoint;
pub use pickle::parse_pickle;
pub use types::{InstanceData, PickleValue, StorageRefSpec, TensorRebuildSpec};

#[cfg(test)]
mod real_tests;
#[cfg(test)]
mod tiny_tests;
#[cfg(test)]
mod vm_tests;
