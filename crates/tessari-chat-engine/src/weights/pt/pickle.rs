//! Pure-Rust bounded pickle protocol 2–5 Rc-graph stack VM for `.pt` data.pkl.

use std::collections::BTreeSet;

use crate::error::Result;

use super::convert::materialize_root;
use super::node::{borrow_n, borrow_n_mut, rc_val, RcV, VmNode};
use super::opcodes::*;
use super::reducers::{apply_build_vm, binpersid_vm, dict_insert_into, newobj_vm, reduce_vm};
use super::scalar_ops::{try_exec_scalar, MemoTable};
use super::slots::{pop_mark_rc, pop_rc, push_rc};
use super::types::PICKLE_MAX_INPUT_BYTES;
use crate::weights::common::weights_err;

/// Parse `data.pkl` bytes into a bounded typed value tree.
pub fn parse_pickle(data: &[u8]) -> Result<super::types::PickleValue> {
    Ok(run_vm(data)?.0)
}

/// Parse and return the sorted set of opcode bytes actually executed.
pub fn executed_opcode_bytes(data: &[u8]) -> Result<BTreeSet<u8>> {
    Ok(run_vm(data)?.1)
}

/// Map executed opcode byte to canonical name when part of supported set.
pub fn opcode_name_for_byte(b: u8) -> Option<&'static str> {
    OPCODE_NAME_PAIRS
        .iter()
        .find(|(k, _)| *k == b)
        .map(|(_, name)| *name)
}

fn run_vm(data: &[u8]) -> Result<(super::types::PickleValue, BTreeSet<u8>)> {
    let mut seen_ops = BTreeSet::new();
    if data.len() > PICKLE_MAX_INPUT_BYTES {
        return Err(weights_err("data.pkl exceeds 64 MiB cap"));
    }
    let mut cur = ByteCursor::new(data);
    let mut stack: Vec<RcV> = Vec::new();
    let mut marks: Vec<usize> = Vec::new();
    let mut memo = MemoTable::new();
    let mut next_memo_idx = 0usize;
    let mut steps = 0usize;
    let max_steps = data.len().saturating_mul(2).saturating_add(1024);

    while cur.remaining() > 0 {
        steps = steps
            .checked_add(1)
            .ok_or_else(|| weights_err("steps overflow"))?;
        if steps > max_steps {
            return Err(weights_err("VM step budget exceeded"));
        }
        let op_pos = cur.pos;
        let op = cur.read_u8()?;
        seen_ops.insert(op);

        if try_exec_scalar(&mut cur, op, &mut stack, &mut memo, &mut next_memo_idx)? {
            continue;
        }

        match op {
            STOP => {
                if !marks.is_empty() {
                    return Err(weights_err("unbalanced mark present at STOP"));
                }
                if stack.len() != 1 {
                    return Err(weights_err(format!(
                        "stack must have exactly 1 item at STOP, found {}",
                        stack.len()
                    )));
                }
                let top = pop_rc(&mut stack)?;
                let val = materialize_root(&top)?;
                return Ok((val, seen_ops));
            }
            MARK => marks.push(stack.len()),
            POP => {
                pop_rc(&mut stack)?;
            }
            POP_MARK => {
                pop_mark_rc(&mut stack, &mut marks)?;
            }
            DUP => {
                let top = stack
                    .last()
                    .cloned()
                    .ok_or_else(|| weights_err("stack underflow on DUP"))?;
                push_rc(&mut stack, top)?;
            }
            EMPTY_TUPLE => push_rc(&mut stack, rc_val(VmNode::Tuple(Vec::new())))?,
            TUPLE => {
                let items = pop_mark_rc(&mut stack, &mut marks)?;
                push_rc(&mut stack, rc_val(VmNode::Tuple(items)))?;
            }
            TUPLE1 => {
                let a = pop_rc(&mut stack)?;
                push_rc(&mut stack, rc_val(VmNode::Tuple(vec![a])))?;
            }
            TUPLE2 => {
                let b = pop_rc(&mut stack)?;
                let a = pop_rc(&mut stack)?;
                push_rc(&mut stack, rc_val(VmNode::Tuple(vec![a, b])))?;
            }
            TUPLE3 => {
                let c = pop_rc(&mut stack)?;
                let b = pop_rc(&mut stack)?;
                let a = pop_rc(&mut stack)?;
                push_rc(&mut stack, rc_val(VmNode::Tuple(vec![a, b, c])))?;
            }
            EMPTY_LIST => push_rc(&mut stack, rc_val(VmNode::List(Vec::new())))?,
            LIST => {
                let items = pop_mark_rc(&mut stack, &mut marks)?;
                push_rc(&mut stack, rc_val(VmNode::List(items)))?;
            }
            APPEND => {
                let v = pop_rc(&mut stack)?;
                let target = stack
                    .last()
                    .ok_or_else(|| weights_err("stack underflow on APPEND"))?;
                let mut tb = borrow_n_mut(target)?;
                if let VmNode::List(items) = &mut *tb {
                    items.push(v);
                } else {
                    return Err(weights_err("APPEND target must be List"));
                }
            }
            APPENDS => {
                let items = pop_mark_rc(&mut stack, &mut marks)?;
                let target = stack
                    .last()
                    .ok_or_else(|| weights_err("stack underflow on APPENDS"))?;
                let mut tb = borrow_n_mut(target)?;
                if let VmNode::List(dst) = &mut *tb {
                    for it in items {
                        dst.push(it);
                    }
                } else {
                    return Err(weights_err("APPENDS target must be List"));
                }
            }
            EMPTY_DICT => push_rc(
                &mut stack,
                rc_val(VmNode::Dict {
                    items: Vec::new(),
                    attrs: Vec::new(),
                }),
            )?,
            DICT => {
                let kv = pop_mark_rc(&mut stack, &mut marks)?;
                if !kv.len().is_multiple_of(2) {
                    return Err(weights_err("DICT odd number of items after MARK"));
                }
                let mut entries = Vec::with_capacity(kv.len() / 2);
                let mut it = kv.into_iter();
                while let (Some(k), Some(v)) = (it.next(), it.next()) {
                    super::node::vm_dict_insert(&mut entries, k, v)?;
                }
                push_rc(
                    &mut stack,
                    rc_val(VmNode::Dict {
                        items: entries,
                        attrs: Vec::new(),
                    }),
                )?;
            }
            SETITEM => {
                let v = pop_rc(&mut stack)?;
                let k = pop_rc(&mut stack)?;
                let target = stack
                    .last()
                    .cloned()
                    .ok_or_else(|| weights_err("stack underflow on SETITEM target"))?;
                dict_insert_into(&target, k, v)?;
            }
            SETITEMS => {
                let kv = pop_mark_rc(&mut stack, &mut marks)?;
                if !kv.len().is_multiple_of(2) {
                    return Err(weights_err("SETITEMS odd number of items after MARK"));
                }
                let target = stack
                    .last()
                    .cloned()
                    .ok_or_else(|| weights_err("stack underflow on SETITEMS"))?;
                // Verify target is Dict without holding borrow across per-item inserts.
                {
                    let tb = borrow_n(&target)?;
                    if !matches!(&*tb, VmNode::Dict { .. }) {
                        return Err(weights_err("SETITEMS target must be Dict"));
                    }
                }
                let mut it = kv.into_iter();
                while let (Some(k), Some(v)) = (it.next(), it.next()) {
                    dict_insert_into(&target, k, v)?;
                }
            }
            BINPERSID => {
                let pid = pop_rc(&mut stack)?;
                let out = binpersid_vm(&pid)?;
                push_rc(&mut stack, rc_val(out))?;
            }
            REDUCE => {
                let args = pop_rc(&mut stack)?;
                let func = pop_rc(&mut stack)?;
                let arg_items = {
                    let ab = borrow_n(&args)?;
                    match &*ab {
                        VmNode::Tuple(xs) => xs.clone(),
                        _ => return Err(weights_err("REDUCE args must be tuple")),
                    }
                };
                let out = reduce_vm(&func, &arg_items)?;
                // For parameter wrapper sharing inner Rc children directly, keep output node.
                push_rc(&mut stack, rc_val(out))?;
            }
            NEWOBJ => {
                let args = pop_rc(&mut stack)?;
                let cls = pop_rc(&mut stack)?;
                let arg_items = {
                    let ab = borrow_n(&args)?;
                    match &*ab {
                        VmNode::Tuple(xs) => xs.clone(),
                        _ => return Err(weights_err("NEWOBJ args must be tuple")),
                    }
                };
                let out = newobj_vm(&cls, &arg_items)?;
                push_rc(&mut stack, rc_val(out))?;
            }
            BUILD => {
                let state = pop_rc(&mut stack)?;
                let target = stack
                    .last()
                    .cloned()
                    .ok_or_else(|| weights_err("stack underflow on BUILD"))?;
                apply_build_vm(&target, &state)?;
            }
            _ => return Err(super::opcodes::unsupported_op(op, op_pos)),
        }
    }
    Err(weights_err("pickle stream ended without STOP"))
}
