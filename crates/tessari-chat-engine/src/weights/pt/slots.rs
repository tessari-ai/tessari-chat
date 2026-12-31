//! Bounded stack and MARK helpers over Rc pickle VM handles.

use crate::error::Result;

use super::node::RcV;
use super::types::PICKLE_MAX_STACK;
use crate::weights::common::weights_err;

pub(crate) fn push_rc(stack: &mut Vec<RcV>, item: RcV) -> Result<()> {
    if stack.len() >= PICKLE_MAX_STACK {
        return Err(weights_err(format!(
            "stack capacity {PICKLE_MAX_STACK} exceeded"
        )));
    }
    stack.push(item);
    Ok(())
}

pub(crate) fn pop_rc(stack: &mut Vec<RcV>) -> Result<RcV> {
    stack
        .pop()
        .ok_or_else(|| weights_err("stack underflow on pop"))
}

pub(crate) fn pop_mark_rc(stack: &mut Vec<RcV>, marks: &mut Vec<usize>) -> Result<Vec<RcV>> {
    let m = marks
        .pop()
        .ok_or_else(|| weights_err("mark underflow on pop_mark"))?;
    if m > stack.len() {
        return Err(weights_err("mark position beyond stack length"));
    }
    Ok(stack.split_off(m))
}
