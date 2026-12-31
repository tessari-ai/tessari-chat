//! Safe materialization from internal Rc VM graph to public owned PickleValue.

use std::rc::Rc;

use crate::error::Result;

use super::node::{borrow_n, RcV, VmNode};
use super::types::{attrs_insert, dict_insert, InstanceData, PickleValue, PICKLE_MAX_DEPTH};
use crate::weights::common::weights_err;
use std::cell::RefCell;

const MAX_MATERIALIZED_NODES: usize = 4_000_000;

pub(crate) fn materialize_root(rc: &RcV) -> Result<PickleValue> {
    let mut budget = MAX_MATERIALIZED_NODES;
    conv(rc, 1, &mut budget)
}

fn conv(rc: &Rc<RefCell<VmNode>>, depth: usize, budget: &mut usize) -> Result<PickleValue> {
    if depth > PICKLE_MAX_DEPTH {
        return Err(weights_err(format!(
            "pickle materialization depth {depth} exceeds max {PICKLE_MAX_DEPTH} (cycle or deep chain)"
        )));
    }
    if *budget == 0 {
        return Err(weights_err("pickle materialized node budget exceeded"));
    }
    *budget = budget
        .checked_sub(1)
        .ok_or_else(|| weights_err("budget underflow"))?;
    let next_depth = depth
        .checked_add(1)
        .ok_or_else(|| weights_err("conversion depth overflow"))?;

    enum Plan {
        Leaf(PickleValue),
        Seq(Vec<RcV>, bool),
        Dict(Vec<(RcV, RcV)>, Vec<(String, RcV)>),
        Inst(String, String, Vec<RcV>, Vec<(String, RcV)>),
    }

    let plan = {
        let b = borrow_n(rc)?;
        match &*b {
            VmNode::None => Plan::Leaf(PickleValue::None),
            VmNode::Bool(v) => Plan::Leaf(PickleValue::Bool(*v)),
            VmNode::Int(v) => Plan::Leaf(PickleValue::Int(*v)),
            VmNode::Float(v) => Plan::Leaf(PickleValue::Float(*v)),
            VmNode::Bytes(v) => Plan::Leaf(PickleValue::Bytes(v.clone())),
            VmNode::Str(s) => Plan::Leaf(PickleValue::Str(s.clone())),
            VmNode::Global { module, name } => Plan::Leaf(PickleValue::Global {
                module: module.clone(),
                name: name.clone(),
            }),
            VmNode::StorageRef(s) => Plan::Leaf(PickleValue::StorageRef(s.clone())),
            VmNode::Tensor(t) => Plan::Leaf(PickleValue::Tensor(t.clone())),
            VmNode::List(xs) => Plan::Seq(xs.clone(), false),
            VmNode::Tuple(xs) => Plan::Seq(xs.clone(), true),
            VmNode::Dict { items, attrs } => Plan::Dict(items.clone(), attrs.clone()),
            VmNode::Instance(d) => Plan::Inst(
                d.module_name.clone(),
                d.class_name.clone(),
                d.args.clone(),
                d.attrs.clone(),
            ),
        }
    };

    match plan {
        Plan::Leaf(v) => Ok(v),
        Plan::Seq(xs, is_tuple) => {
            let mut out = Vec::with_capacity(xs.len());
            for r in &xs {
                out.push(conv(r, next_depth, budget)?);
            }
            if is_tuple {
                Ok(PickleValue::Tuple(out))
            } else {
                Ok(PickleValue::List(out))
            }
        }
        Plan::Dict(items, attrs) => {
            let mut out_items = Vec::with_capacity(items.len());
            for (k, v) in &items {
                let pk = conv(k, next_depth, budget)?;
                let pv = conv(v, next_depth, budget)?;
                dict_insert(&mut out_items, pk, pv);
            }
            let mut out_attrs = Vec::with_capacity(attrs.len());
            for (k, v) in &attrs {
                let pv = conv(v, next_depth, budget)?;
                attrs_insert(&mut out_attrs, k.clone(), pv);
            }
            Ok(PickleValue::Dict {
                items: out_items,
                attrs: out_attrs,
            })
        }
        Plan::Inst(module_name, class_name, args, attrs) => {
            let mut out_args = Vec::with_capacity(args.len());
            for r in &args {
                out_args.push(conv(r, next_depth, budget)?);
            }
            // Attribute values live in InstanceData.state so lookup_child finds both:
            // wrap attrs into a single state Dict node for public tree uniformity.
            let state = if attrs.is_empty() {
                None
            } else {
                let mut st_items = Vec::with_capacity(attrs.len());
                for (k, v) in &attrs {
                    let pv = conv(v, next_depth, budget)?;
                    dict_insert(&mut st_items, PickleValue::Str(k.clone()), pv);
                }
                Some(Box::new(PickleValue::Dict {
                    items: st_items,
                    attrs: Vec::new(),
                }))
            };
            Ok(PickleValue::Instance(InstanceData {
                module_name,
                class_name,
                args: out_args,
                state,
            }))
        }
    }
}
