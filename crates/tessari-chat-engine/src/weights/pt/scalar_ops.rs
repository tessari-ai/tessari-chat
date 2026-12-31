//! Primitive scalar, string, memo and global opcodes for the Rc pickle VM.

use std::collections::BTreeMap;

use crate::error::Result;

use super::node::{borrow_n, rc_val, RcV, VmNode};
use super::opcodes::*;
use super::types::PICKLE_MAX_MEMO;
use crate::weights::common::weights_err;

pub(crate) type MemoTable = BTreeMap<usize, RcV>;

fn utf8_str(bytes: &[u8]) -> Result<String> {
    String::from_utf8(bytes.to_vec()).map_err(|_| weights_err("invalid UTF-8 in pickle string"))
}

fn u32_usize(cur: &mut ByteCursor<'_>) -> Result<usize> {
    let s = cur.read_slice(4)?;
    let v = u32::from_le_bytes([s[0], s[1], s[2], s[3]]);
    usize::try_from(v).map_err(|_| weights_err("u32 length conversion overflow"))
}

fn write_memo(memo: &mut MemoTable, idx: usize, top: &RcV) -> Result<()> {
    if idx >= PICKLE_MAX_MEMO {
        return Err(weights_err(format!(
            "memo index {idx} exceeds max {PICKLE_MAX_MEMO}"
        )));
    }
    memo.insert(idx, top.clone());
    Ok(())
}

fn read_memo(memo: &MemoTable, idx: usize) -> Result<RcV> {
    if idx >= PICKLE_MAX_MEMO {
        return Err(weights_err(format!("memo BINGET index {idx} exceeds max")));
    }
    memo.get(&idx)
        .cloned()
        .ok_or_else(|| weights_err(format!("memo slot {idx} is empty or out of range")))
}

/// Execute scalar/memo/global/frame op; returns Ok(true) when handled.
pub(crate) fn try_exec_scalar(
    cur: &mut ByteCursor<'_>,
    op: u8,
    stack: &mut Vec<RcV>,
    memo: &mut MemoTable,
    next_memo_idx: &mut usize,
) -> Result<bool> {
    match op {
        PROTO => {
            let proto = cur.read_u8()?;
            if proto > 5 {
                return Err(weights_err(format!("unsupported pickle protocol {proto}")));
            }
        }
        FRAME => {
            let _frame_len = cur.read_u64_le()?;
        }
        NONE => stack.push(rc_val(VmNode::None)),
        NEWTRUE => stack.push(rc_val(VmNode::Bool(true))),
        NEWFALSE => stack.push(rc_val(VmNode::Bool(false))),
        BININT1 => {
            let v = cur.read_u8()?;
            stack.push(rc_val(VmNode::Int(i64::from(v))));
        }
        BININT2 => {
            let s = cur.read_slice(2)?;
            let v = u16::from_le_bytes([s[0], s[1]]);
            stack.push(rc_val(VmNode::Int(i64::from(v))));
        }
        BININT => {
            let s = cur.read_slice(4)?;
            let v = i32::from_le_bytes([s[0], s[1], s[2], s[3]]);
            stack.push(rc_val(VmNode::Int(i64::from(v))));
        }
        INT => {
            let line = utf8_str(cur.read_line()?)?;
            let v: i64 = line
                .trim()
                .parse::<i64>()
                .map_err(|_| weights_err("invalid INT text in pickle"))?;
            stack.push(rc_val(VmNode::Int(v)));
        }
        LONG1 => {
            let n = usize::from(cur.read_u8()?);
            let v = cur.read_long_le_signed(n)?;
            stack.push(rc_val(VmNode::Int(v)));
        }
        LONG4 => {
            let n = u32_usize(cur)?;
            let v = cur.read_long_le_signed(n)?;
            stack.push(rc_val(VmNode::Int(v)));
        }
        BINFLOAT => {
            let v = cur.read_f64_be()?;
            stack.push(rc_val(VmNode::Float(v)));
        }
        BINUNICODE => {
            let n = u32_usize(cur)?;
            let s = utf8_str(&cur.read_string_bytes(n)?)?;
            stack.push(rc_val(VmNode::Str(s)));
        }
        SHORT_BINUNICODE => {
            let n = usize::from(cur.read_u8()?);
            let s = utf8_str(&cur.read_string_bytes(n)?)?;
            stack.push(rc_val(VmNode::Str(s)));
        }
        BINUNICODE8 => {
            let n = usize::try_from(cur.read_u64_le()?)
                .map_err(|_| weights_err("BINUNICODE8 len overflow"))?;
            let s = utf8_str(&cur.read_string_bytes(n)?)?;
            stack.push(rc_val(VmNode::Str(s)));
        }
        BINBYTES => {
            let n = u32_usize(cur)?;
            let b = cur.read_string_bytes(n)?;
            stack.push(rc_val(VmNode::Bytes(b)));
        }
        SHORT_BINBYTES => {
            let n = usize::from(cur.read_u8()?);
            let b = cur.read_string_bytes(n)?;
            stack.push(rc_val(VmNode::Bytes(b)));
        }
        BINBYTES8 => {
            let n = usize::try_from(cur.read_u64_le()?)
                .map_err(|_| weights_err("BINBYTES8 len overflow"))?;
            let b = cur.read_string_bytes(n)?;
            stack.push(rc_val(VmNode::Bytes(b)));
        }
        BINPUT => {
            let idx = usize::from(cur.read_u8()?);
            let top = stack
                .last()
                .ok_or_else(|| weights_err("stack empty on BINPUT"))?;
            write_memo(memo, idx, top)?;
            *next_memo_idx = (*next_memo_idx).max(idx.saturating_add(1));
        }
        LONG_BINPUT => {
            let idx = u32_usize(cur)?;
            let top = stack
                .last()
                .ok_or_else(|| weights_err("stack empty on LONG_BINPUT"))?;
            write_memo(memo, idx, top)?;
            *next_memo_idx = (*next_memo_idx).max(idx.saturating_add(1));
        }
        BINGET => {
            let idx = usize::from(cur.read_u8()?);
            stack.push(read_memo(memo, idx)?);
        }
        LONG_BINGET => {
            let idx = u32_usize(cur)?;
            stack.push(read_memo(memo, idx)?);
        }
        MEMOIZE => {
            let top = stack
                .last()
                .ok_or_else(|| weights_err("stack empty on MEMOIZE"))?;
            let idx = *next_memo_idx;
            if idx >= PICKLE_MAX_MEMO {
                return Err(weights_err("memo MEMOIZE index cap exceeded"));
            }
            memo.insert(idx, top.clone());
            *next_memo_idx = idx.saturating_add(1);
        }
        GLOBAL => {
            let module = utf8_str(cur.read_line()?)?;
            let name = utf8_str(cur.read_line()?)?;
            stack.push(rc_val(VmNode::Global { module, name }));
        }
        STACK_GLOBAL => {
            let name_s = super::slots::pop_rc(stack)?;
            let mod_s = super::slots::pop_rc(stack)?;
            let name = {
                let b = borrow_n(&name_s)?;
                match &*b {
                    VmNode::Str(s) => s.clone(),
                    _ => return Err(weights_err("STACK_GLOBAL name must be string")),
                }
            };
            let module = {
                let b = borrow_n(&mod_s)?;
                match &*b {
                    VmNode::Str(s) => s.clone(),
                    _ => return Err(weights_err("STACK_GLOBAL module must be string")),
                }
            };
            stack.push(rc_val(VmNode::Global { module, name }));
        }
        _ => return Ok(false),
    }
    Ok(true)
}
