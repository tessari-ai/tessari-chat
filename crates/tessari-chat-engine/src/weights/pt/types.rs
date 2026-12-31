//! Typed pickle values and tensor rebuild specifications for `.pt` archives.

use crate::error::{Error, Result};

use crate::weights::common::weights_err;

/// Maximum nested container depth accepted by the pickle VM.
pub const PICKLE_MAX_DEPTH: usize = 128;
/// Maximum pickle input byte length (64 MiB).
pub const PICKLE_MAX_INPUT_BYTES: usize = 64 * 1024 * 1024;
/// Maximum memo table entries index.
pub const PICKLE_MAX_MEMO: usize = 1_000_000;
/// Maximum live stack entries.
pub const PICKLE_MAX_STACK: usize = 1_000_000;
/// Maximum string / bytes object byte length (16 MiB).
pub const PICKLE_MAX_STRING_BYTES: usize = 16 * 1024 * 1024;
/// Maximum single tensor storage byte size (4 GiB).
pub const PT_MAX_STORAGE_BYTES: u64 = 4 * 1024 * 1024 * 1024;

/// Element kind derived from torch storage class name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PtElemKind {
    F32,
    BF16,
    F16,
    F64,
    I64,
    I32,
    I16,
    U8,
    I8,
}

impl PtElemKind {
    pub fn from_storage_class(class_name: &str) -> Result<Self> {
        match class_name {
            "FloatStorage" => Ok(Self::F32),
            "BFloat16Storage" => Ok(Self::BF16),
            "HalfStorage" => Ok(Self::F16),
            "DoubleStorage" => Ok(Self::F64),
            "LongStorage" => Ok(Self::I64),
            "IntStorage" => Ok(Self::I32),
            "ShortStorage" => Ok(Self::I16),
            "ByteStorage" => Ok(Self::U8),
            "CharStorage" => Ok(Self::I8),
            other => Err(weights_err(format!(
                "unsupported torch storage class '{other}'"
            ))),
        }
    }

    pub fn elem_size(self) -> usize {
        match self {
            Self::F64 | Self::I64 => 8,
            Self::F32 | Self::I32 => 4,
            Self::BF16 | Self::F16 | Self::I16 => 2,
            Self::U8 | Self::I8 => 1,
        }
    }
}

/// Validated persistent storage descriptor from BINPERSID.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StorageRefSpec {
    /// Storage class name from pickle global (`FloatStorage`, ...).
    pub storage_class: String,
    /// Zip storage entry key string.
    pub storage_key: String,
    /// Serialized device location (`cpu`, `cuda:0`, ...).
    pub location: String,
    /// Number of elements in the backing storage.
    pub numel: usize,
}

/// Tensor geometry descriptor rebuilt by torch._utils._rebuild_tensor_v2.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorRebuildSpec {
    /// Key of backing storage entry in checkpoint zip.
    pub storage_key: String,
    /// Storage class name determining element dtype.
    pub storage_class: String,
    /// Element count of backing storage used for bounds checks.
    pub storage_numel: usize,
    /// Element offset of first logical element within storage.
    pub offset: usize,
    /// Logical tensor dimensions.
    pub shape: Vec<usize>,
    /// Element strides per dimension (non-negative).
    pub strides: Vec<usize>,
}

/// Instance produced by NEWOBJ/REDUCE with optional BUILD state.
#[derive(Clone, Debug, PartialEq)]
pub struct InstanceData {
    /// Python module of the reconstructed class.
    pub module_name: String,
    /// Python class name of the reconstructed instance.
    pub class_name: String,
    /// Reduction constructor arguments.
    pub args: Vec<PickleValue>,
    /// State attached by pickle `BUILD` (`__dict__` or tuple).
    pub state: Option<Box<PickleValue>>,
}

/// Bounded owned pickle value tree.
#[derive(Clone, Debug, PartialEq)]
pub enum PickleValue {
    /// Python `None`.
    None,
    /// Python `bool`.
    Bool(bool),
    /// Python `int` fitting `i64`.
    Int(i64),
    /// Python `float` (`f64`).
    Float(f64),
    /// Python `bytes`.
    Bytes(Vec<u8>),
    /// Python `str`.
    Str(String),
    /// Python `list`.
    List(Vec<PickleValue>),
    /// Python `tuple`.
    Tuple(Vec<PickleValue>),
    /// Python `dict` or `OrderedDict` (`items` in insertion order).
    Dict {
        /// Ordered key-value entries.
        items: Vec<(PickleValue, PickleValue)>,
        /// Instance attributes merged from `BUILD` state dict.
        attrs: Vec<(String, PickleValue)>,
    },
    /// Python global reference (`module.name`).
    Global {
        /// Module name.
        module: String,
        /// Qualified name inside module.
        name: String,
    },
    /// Persistent storage reference (`BINPERSID` result).
    StorageRef(StorageRefSpec),
    /// Tensor rebuild spec (`_rebuild_tensor_v2` result).
    Tensor(TensorRebuildSpec),
    /// Reconstructed class instance with reduction args and state.
    Instance(InstanceData),
}

pub(crate) fn keys_equal(a: &PickleValue, b: &PickleValue) -> bool {
    match (a, b) {
        (PickleValue::Str(x), PickleValue::Str(y)) => x == y,
        (PickleValue::Int(x), PickleValue::Int(y)) => x == y,
        (PickleValue::Bool(x), PickleValue::Bool(y)) => x == y,
        (PickleValue::None, PickleValue::None) => true,
        _ => false,
    }
}

pub(crate) fn dict_insert(
    entries: &mut Vec<(PickleValue, PickleValue)>,
    key: PickleValue,
    val: PickleValue,
) {
    for (k, v) in entries.iter_mut() {
        if keys_equal(k, &key) {
            *v = val;
            return;
        }
    }
    entries.push((key, val));
}

/// Validate storage key is a bare record filename (no path traversal chars).
pub(crate) fn validate_storage_key(key: &str) -> Result<()> {
    if key.is_empty() || key.len() > 256 {
        return Err(weights_err("invalid storage key length (0 or >256 bytes)"));
    }
    let mut chars = key.chars();
    let first = chars
        .next()
        .ok_or_else(|| weights_err("empty storage key"))?;
    if !first.is_ascii_alphanumeric() {
        return Err(weights_err(format!(
            "invalid storage key '{key}': must start with ASCII alphanumeric (no path traversal)"
        )));
    }
    for c in chars {
        if !(c.is_ascii_alphanumeric() || c == '.' || c == '_' || c == '-') {
            return Err(weights_err(format!(
                "invalid storage key '{key}': forbidden character '{c}' (zip-slip guard)"
            )));
        }
    }
    Ok(())
}

pub(crate) fn attrs_insert(attrs: &mut Vec<(String, PickleValue)>, key: String, val: PickleValue) {
    for (k, v) in attrs.iter_mut() {
        if *k == key {
            *v = val;
            return;
        }
    }
    attrs.push((key, val));
}

pub(crate) fn tensor_not_found(path_desc: &str) -> Error {
    Error::WeightsNotFound {
        name: path_desc.to_string(),
    }
}
