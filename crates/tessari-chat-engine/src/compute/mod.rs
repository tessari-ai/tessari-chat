//! Compute precision policies and backend capability descriptors.

pub mod backend;
pub mod precision;

pub use backend::{caps_for_device, BackendCaps, BackendKind};
pub use precision::{Precision, PrecisionPolicy};
