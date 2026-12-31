//! Pure reducers for pickle persistent IDs, REDUCE, NEWOBJ and BUILD on VmNode.

use crate::error::Result;

use super::node::{
    borrow_n, borrow_n_mut, extract_tuple_children, read_int_at, vm_attrs_insert, vm_dict_insert,
    RcV, VmInstance, VmNode,
};
use super::types::PtElemKind;
use crate::weights::common::weights_err;

fn usize_vec_from_rc(rc: &RcV, what: &str) -> Result<Vec<usize>> {
    let children = extract_tuple_children(rc)?;
    let mut out = Vec::with_capacity(children.len());
    for c in &children {
        out.push(read_int_at(c, what)?);
    }
    Ok(out)
}

fn str_of(rc: &RcV, what: &str) -> Result<String> {
    let b = borrow_n(rc)?;
    match &*b {
        VmNode::Str(s) => Ok(s.clone()),
        _ => Err(weights_err(format!("expected string for {what}"))),
    }
}

pub(crate) fn binpersid_vm(pid: &RcV) -> Result<VmNode> {
    let items = extract_tuple_children(pid)?;
    if items.len() != 5 {
        return Err(weights_err(format!(
            "BINPERSID storage tuple must have 5 elements, got {}",
            items.len()
        )));
    }
    if str_of(&items[0], "typename")? != "storage" {
        return Err(weights_err("BINPERSID typename must be 'storage'"));
    }
    let (module, storage_class) = {
        let b = borrow_n(&items[1])?;
        match &*b {
            VmNode::Global { module, name } if module == "torch" => (module.clone(), name.clone()),
            _ => {
                return Err(weights_err(
                    "BINPERSID storage_type must be torch Storage global",
                ))
            }
        }
    };
    let _ = module;
    PtElemKind::from_storage_class(&storage_class)?;
    let storage_key = str_of(&items[2], "storage key")?;
    let location = {
        let b = borrow_n(&items[3])?;
        match &*b {
            VmNode::Str(l) => l.clone(),
            VmNode::None => "cpu".to_string(),
            _ => return Err(weights_err("BINPERSID location must be string or None")),
        }
    };
    let numel = read_int_at(&items[4], "storage numel")?;
    Ok(VmNode::StorageRef(super::types::StorageRefSpec {
        storage_class,
        storage_key,
        location,
        numel,
    }))
}

pub(crate) fn reduce_vm(func: &RcV, arg_items: &[RcV]) -> Result<VmNode> {
    let (module, name) = {
        let b = borrow_n(func)?;
        match &*b {
            VmNode::Global { module, name } => (module.clone(), name.clone()),
            _ => return Err(weights_err("REDUCE callable must be Global")),
        }
    };

    if module == "torch._utils" && matches!(name.as_str(), "_rebuild_tensor_v2" | "_rebuild_tensor")
    {
        if arg_items.len() < 4 {
            return Err(weights_err("_rebuild_tensor_v2 requires at least 4 args"));
        }
        let storage = {
            let b = borrow_n(&arg_items[0])?;
            match &*b {
                VmNode::StorageRef(s) => s.clone(),
                _ => {
                    return Err(weights_err(
                        "rebuild tensor arg0 must be persistent StorageRef",
                    ))
                }
            }
        };
        let offset = read_int_at(&arg_items[1], "storage_offset")?;
        let shape = usize_vec_from_rc(&arg_items[2], "shape")?;
        let strides = usize_vec_from_rc(&arg_items[3], "stride")?;
        if shape.len() != strides.len() {
            return Err(weights_err(format!(
                "shape rank {} != stride rank {}",
                shape.len(),
                strides.len()
            )));
        }
        if shape.len() > 64 {
            return Err(weights_err("tensor rank exceeds max 64"));
        }
        return Ok(VmNode::Tensor(super::types::TensorRebuildSpec {
            storage_key: storage.storage_key,
            storage_class: storage.storage_class,
            storage_numel: storage.numel,
            offset,
            shape,
            strides,
        }));
    }

    if module == "torch._utils" && name == "_rebuild_parameter" {
        let first = arg_items
            .first()
            .ok_or_else(|| weights_err("_rebuild_parameter missing data arg"))?;
        let inner = {
            let b = borrow_n(first)?;
            // Return Rc-shared tensor node directly? Return cloned lightweight node or wrapper:
            // For parameter wrapper, borrow inner node and clone its enum structure via helper below.
            clone_shallow_node(&b)?
        };
        return Ok(inner);
    }

    if module == "collections"
        && matches!(name.as_str(), "OrderedDict" | "Counter" | "defaultdict")
        && arg_items.is_empty()
    {
        return Ok(VmNode::Dict {
            items: Vec::new(),
            attrs: Vec::new(),
        });
    }

    Ok(VmNode::Instance(VmInstance {
        module_name: module,
        class_name: name,
        args: arg_items.to_vec(),
        attrs: Vec::new(),
    }))
}

/// Shallow structure clone preserving child Rc handles (never deep-clones graph).
pub(crate) fn clone_shallow_node(b: &VmNode) -> Result<VmNode> {
    Ok(match b {
        VmNode::None => VmNode::None,
        VmNode::Bool(v) => VmNode::Bool(*v),
        VmNode::Int(v) => VmNode::Int(*v),
        VmNode::Float(v) => VmNode::Float(*v),
        VmNode::Bytes(v) => VmNode::Bytes(v.clone()),
        VmNode::Str(s) => VmNode::Str(s.clone()),
        VmNode::Global { module, name } => VmNode::Global {
            module: module.clone(),
            name: name.clone(),
        },
        VmNode::StorageRef(s) => VmNode::StorageRef(s.clone()),
        VmNode::Tensor(t) => VmNode::Tensor(t.clone()),
        VmNode::List(xs) => VmNode::List(xs.clone()),
        VmNode::Tuple(xs) => VmNode::Tuple(xs.clone()),
        VmNode::Dict { items, attrs } => VmNode::Dict {
            items: items.clone(),
            attrs: attrs.clone(),
        },
        VmNode::Instance(d) => VmNode::Instance(VmInstance {
            module_name: d.module_name.clone(),
            class_name: d.class_name.clone(),
            args: d.args.clone(),
            attrs: d.attrs.clone(),
        }),
    })
}

pub(crate) fn newobj_vm(cls: &RcV, arg_items: &[RcV]) -> Result<VmNode> {
    let (module_name, class_name) = {
        let b = borrow_n(cls)?;
        match &*b {
            VmNode::Global { module, name } => (module.clone(), name.clone()),
            _ => return Err(weights_err("NEWOBJ class must be Global")),
        }
    };
    Ok(VmNode::Instance(VmInstance {
        module_name,
        class_name,
        args: arg_items.to_vec(),
        attrs: Vec::new(),
    }))
}

/// Python BUILD on OrderedDict state: empty is no-op; non-empty sets __dict__ attrs.
pub(crate) fn apply_build_vm(target: &RcV, state: &RcV) -> Result<()> {
    let st_pairs: Vec<(String, RcV)> = {
        let sb = borrow_n(state)?;
        match &*sb {
            VmNode::Dict { items, .. } => {
                let mut v = Vec::with_capacity(items.len());
                for (k, val) in items {
                    if let Ok(s) = str_of(k, "BUILD state key") {
                        v.push((s, val.clone()));
                    } else {
                        return Err(weights_err("BUILD state key must be string"));
                    }
                }
                v
            }
            VmNode::None => return Ok(()),
            _ => return Err(weights_err("BUILD state must be dict or None")),
        }
    };
    if st_pairs.is_empty() {
        return Ok(());
    }
    let mut ib = borrow_n_mut(target)?;
    match &mut *ib {
        VmNode::Instance(d) => {
            for (k, val) in st_pairs {
                vm_attrs_insert(&mut d.attrs, k, val);
            }
            Ok(())
        }
        VmNode::Dict { attrs, .. } => {
            for (k, val) in st_pairs {
                vm_attrs_insert(attrs, k, val);
            }
            Ok(())
        }
        _ => Err(weights_err("BUILD target must be Instance or Dict")),
    }
}

pub(crate) fn dict_insert_into(target: &RcV, key: RcV, val: RcV) -> Result<()> {
    let mut ib = borrow_n_mut(target)?;
    match &mut *ib {
        VmNode::Dict { items, .. } => vm_dict_insert(items, key, val),
        _ => Err(weights_err("SETITEM target must be Dict")),
    }
}
