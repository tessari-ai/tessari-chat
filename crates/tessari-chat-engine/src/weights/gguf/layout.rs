//! Logical tensor names and exact row-major shapes resolution for packed GGUF.

use std::collections::BTreeMap;

use crate::error::Result;
use crate::weights::common::weights_err;

use super::kv::KvEntry;
use super::types::{GgufValue, GGUF_MAX_TENSOR_DIMS};

/// Resolve logical tensor names from `audiocpp.tensor_names` or physical fallback.
pub(crate) fn logical_names(
    kvs: &BTreeMap<String, KvEntry>,
    raw_phys_names: &[String],
) -> Result<Vec<String>> {
    let n = raw_phys_names.len();
    match kvs.get("audiocpp.tensor_names") {
        None => Ok(raw_phys_names.to_vec()),
        Some(KvEntry::Val(GgufValue::Array(items))) => {
            if items.len() != n {
                return Err(weights_err("audiocpp.tensor_names length mismatch"));
            }
            let mut out = Vec::with_capacity(n);
            for it in items {
                match it {
                    GgufValue::Str(s) if !s.is_empty() => out.push(s.clone()),
                    _ => return Err(weights_err("invalid entry in audiocpp.tensor_names")),
                }
            }
            Ok(out)
        }
        Some(_) => Err(weights_err("audiocpp.tensor_names must be string array")),
    }
}

/// Resolve exact logical row-major shapes validated against physical element counts.
pub(crate) fn logical_shapes(
    kvs: &BTreeMap<String, KvEntry>,
    dims_ne: &[Vec<usize>],
    n_elems: &[u64],
) -> Result<Vec<Vec<usize>>> {
    let n = dims_ne.len();
    if n_elems.len() != n {
        return Err(weights_err("physical dims/element count length mismatch"));
    }
    match (
        kvs.get("audiocpp.tensor_ranks"),
        kvs.get("audiocpp.tensor_shapes"),
    ) {
        (None, None) => Ok(dims_ne
            .iter()
            .map(|d| d.iter().rev().copied().collect())
            .collect()),
        (Some(KvEntry::Val(GgufValue::Array(rk))), Some(KvEntry::Val(GgufValue::Array(sh)))) => {
            if rk.len() != n {
                return Err(weights_err("tensor_ranks length mismatch"));
            }
            let mut flat = Vec::with_capacity(sh.len());
            for s in sh {
                match s {
                    GgufValue::I64(v) if *v > 0 => flat.push(
                        usize::try_from(*v).map_err(|_| weights_err("shape dim usize overflow"))?,
                    ),
                    _ => return Err(weights_err("tensor_shapes must be positive i64 dims")),
                }
            }
            let mut out = Vec::with_capacity(n);
            let mut pos = 0usize;
            for (i, r) in rk.iter().enumerate() {
                let rank_i32 = match r {
                    GgufValue::I32(v) => *v,
                    _ => return Err(weights_err("tensor_ranks must be i32")),
                };
                let rank = usize::try_from(rank_i32).map_err(|_| weights_err("negative rank"))?;
                if rank == 0 || rank > GGUF_MAX_TENSOR_DIMS {
                    return Err(weights_err("tensor rank outside 1..=64"));
                }
                let end = pos
                    .checked_add(rank)
                    .ok_or_else(|| weights_err("shape cursor overflow"))?;
                let slice = flat
                    .get(pos..end)
                    .ok_or_else(|| weights_err("tensor_shapes shorter than tensor_ranks"))?;
                pos = end;
                let mut prod: u64 = 1;
                for d in slice {
                    prod = prod
                        .checked_mul(u64::try_from(*d).map_err(|_| weights_err("dim u64"))?)
                        .ok_or_else(|| weights_err("logical element count overflow"))?;
                }
                if prod != n_elems[i] {
                    return Err(weights_err("exact shape product != physical element count"));
                }
                out.push(slice.to_vec());
            }
            if pos != flat.len() {
                return Err(weights_err("tensor_shapes leftover unconsumed elements"));
            }
            Ok(out)
        }
        (Some(_), Some(_)) => Err(weights_err("invalid tensor_ranks/tensor_shapes types")),
        _ => Err(weights_err("tensor_ranks and tensor_shapes must be paired")),
    }
}
