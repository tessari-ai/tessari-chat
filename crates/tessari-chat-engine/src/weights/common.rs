//! Internal shared bounds/error helpers for weight readers.

use std::fs::File;
use std::io::{ErrorKind, Read, Seek, SeekFrom};
use std::path::Path;

use crate::error::{Error, Result};

/// Maximum single tensor payload size accepted by seek readers (8 GiB).
pub(crate) const MAX_SINGLE_TENSOR_BYTES: u64 = 8 * 1024 * 1024 * 1024;

pub(crate) fn weights_err(detail: impl Into<String>) -> Error {
    Error::WeightsInvalid {
        detail: detail.into(),
    }
}

pub(crate) fn map_read_err(e: std::io::Error, context: &str) -> Error {
    if e.kind() == ErrorKind::UnexpectedEof {
        weights_err(format!("EOF while reading {context}"))
    } else {
        Error::Io(e)
    }
}

/// Shared safe seek+read_exact helper validating target byte length cap.
pub(crate) fn read_range_at(path: &Path, absolute_offset: u64, byte_len: u64) -> Result<Vec<u8>> {
    if byte_len > MAX_SINGLE_TENSOR_BYTES {
        return Err(weights_err(format!(
            "requested tensor byte_len {byte_len} exceeds cap"
        )));
    }
    let mut f = File::open(path)?;
    f.seek(SeekFrom::Start(absolute_offset))?;
    let n = usize::try_from(byte_len).map_err(|_| weights_err("byte_len usize overflow"))?;
    let mut buf = vec![0u8; n];
    f.read_exact(&mut buf)
        .map_err(|e| map_read_err(e, "tensor range"))?;
    Ok(buf)
}
