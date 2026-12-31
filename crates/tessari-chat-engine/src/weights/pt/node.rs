//! Internal reference-graph pickle VM node (Python shared-reference semantics).

use std::cell::{Ref, RefCell, RefMut};
use std::rc::Rc;

use crate::error::Result;

use super::types::{StorageRefSpec, TensorRebuildSpec};
use crate::weights::common::weights_err;

pub(crate) type RcV = Rc<RefCell<VmNode>>;

#[derive(Debug)]
pub(crate) struct VmInstance {
    pub module_name: String,
    pub class_name: String,
    pub args: Vec<RcV>,
    pub attrs: Vec<(String, RcV)>,
}

#[derive(Debug)]
pub(crate) enum VmNode {
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Bytes(Vec<u8>),
    Str(String),
    Global {
        module: String,
        name: String,
    },
    StorageRef(StorageRefSpec),
    Tensor(TensorRebuildSpec),
    List(Vec<RcV>),
    Tuple(Vec<RcV>),
    Dict {
        items: Vec<(RcV, RcV)>,
        attrs: Vec<(String, RcV)>,
    },
    Instance(VmInstance),
}

pub(crate) fn rc_val(node: VmNode) -> RcV {
    Rc::new(RefCell::new(node))
}

pub(crate) fn borrow_n<'a>(rc: &'a RcV) -> Result<Ref<'a, VmNode>> {
    rc.try_borrow()
        .map_err(|_| weights_err("pickle reentrant borrow conflict on read"))
}

pub(crate) fn borrow_n_mut<'a>(rc: &'a RcV) -> Result<RefMut<'a, VmNode>> {
    rc.try_borrow_mut()
        .map_err(|_| weights_err("pickle reentrant borrow conflict on write"))
}

fn key_eq(a: &VmNode, b: &VmNode) -> bool {
    match (a, b) {
        (VmNode::Str(x), VmNode::Str(y)) => x == y,
        (VmNode::Int(x), VmNode::Int(y)) => x == y,
        (VmNode::Bool(x), VmNode::Bool(y)) => x == y,
        (VmNode::None, VmNode::None) => true,
        _ => false,
    }
}

pub(crate) fn vm_dict_insert(items: &mut Vec<(RcV, RcV)>, key: RcV, val: RcV) -> Result<()> {
    for (k, v) in items.iter_mut() {
        let kb = borrow_n(k)?;
        let eq = {
            let nk = borrow_n(&key)?;
            key_eq(&kb, &nk)
        };
        drop(kb);
        if eq {
            *v = val;
            return Ok(());
        }
    }
    items.push((key, val));
    Ok(())
}

pub(crate) fn vm_attrs_insert(attrs: &mut Vec<(String, RcV)>, key: String, val: RcV) {
    for (k, v) in attrs.iter_mut() {
        if *k == key {
            *v = val;
            return;
        }
    }
    attrs.push((key, val));
}

pub(crate) fn extract_tuple_children(rc: &RcV) -> Result<Vec<RcV>> {
    let b = borrow_n(rc)?;
    match &*b {
        VmNode::Tuple(xs) | VmNode::List(xs) => Ok(xs.clone()),
        _ => Err(weights_err("expected tuple or list value")),
    }
}

pub(crate) fn read_int_at(rc: &RcV, what: &str) -> Result<usize> {
    let b = borrow_n(rc)?;
    match &*b {
        VmNode::Int(n) if *n >= 0 => {
            usize::try_from(*n).map_err(|_| weights_err(format!("{what} usize overflow")))
        }
        _ => Err(weights_err(format!(
            "expected non-negative integer for {what}"
        ))),
    }
}
