//! Tree lookup and tensor path enumeration over public `PickleValue` values.

use super::types::PickleValue;

pub(super) fn tensor_paths_of(root: &PickleValue) -> Vec<String> {
    let mut out = Vec::new();
    collect_tensor_paths(root, "", &mut out);
    out.sort();
    out
}

/// Resolves path segments against dicts with either nested or flat dotted keys, lists and instances.
///
/// Tries longest joined-segment child keys first so paths returned by `tensor_paths()` always
/// round-trip back through lookup, then backtracks to shorter segment boundaries.
pub(super) fn lookup_path<'a>(root: &'a PickleValue, segments: &[&str]) -> Option<&'a PickleValue> {
    if segments.is_empty() {
        return Some(root);
    }
    for j in (1..=segments.len()).rev() {
        let key = segments[..j].join(".");
        if let Some(child) = lookup_child(root, &key) {
            if let Some(found) = lookup_path(child, &segments[j..]) {
                return Some(found);
            }
        }
    }
    None
}

pub(super) fn lookup_child<'a>(cur: &'a PickleValue, seg: &str) -> Option<&'a PickleValue> {
    match cur {
        PickleValue::Dict { items, attrs } => {
            for (k, v) in items {
                if let PickleValue::Str(s) = k {
                    if s == seg {
                        return Some(v);
                    }
                }
            }
            for (k, v) in attrs {
                if k == seg {
                    return Some(v);
                }
            }
            None
        }
        PickleValue::Instance(d) => {
            if let Some(st) = &d.state {
                if let Some(found) = lookup_child(st.as_ref(), seg) {
                    return Some(found);
                }
            }
            if let Ok(idx) = seg.parse::<usize>() {
                return d.args.get(idx);
            }
            None
        }
        PickleValue::List(xs) | PickleValue::Tuple(xs) => {
            seg.parse::<usize>().ok().and_then(|i| xs.get(i))
        }
        _ => None,
    }
}

fn collect_tensor_paths(v: &PickleValue, prefix: &str, out: &mut Vec<String>) {
    match v {
        PickleValue::Tensor(_) => {
            if !prefix.is_empty() {
                out.push(prefix.to_string());
            }
        }
        PickleValue::Dict { items, .. } => {
            for (k, child) in items {
                if let PickleValue::Str(s) = k {
                    let p = if prefix.is_empty() {
                        s.clone()
                    } else {
                        format!("{prefix}.{s}")
                    };
                    collect_tensor_paths(child, &p, out);
                }
            }
        }
        PickleValue::Instance(d) => {
            if let Some(st) = &d.state {
                collect_tensor_paths(st.as_ref(), prefix, out);
            }
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn leaf(s: &str) -> PickleValue {
        PickleValue::Str(s.to_string())
    }

    fn dict(entries: Vec<(&str, PickleValue)>) -> PickleValue {
        PickleValue::Dict {
            items: entries
                .into_iter()
                .map(|(k, v)| (PickleValue::Str(k.to_string()), v))
                .collect(),
            attrs: Vec::new(),
        }
    }

    fn str_val(v: Option<&PickleValue>) -> Option<&str> {
        match v {
            Some(PickleValue::Str(s)) => Some(s.as_str()),
            _ => None,
        }
    }

    #[test]
    fn lookup_path_handles_flat_dotted_keys_nested_dicts_and_lists() {
        let root = dict(vec![
            ("lstm.bias_hh_l0", leaf("flat_leaf")),
            (
                "nested",
                dict(vec![
                    ("inner.beta", leaf("mixed_leaf")),
                    ("plain", leaf("plain_leaf")),
                ]),
            ),
            ("list", PickleValue::List(vec![leaf("zero"), leaf("one")])),
        ]);

        assert_eq!(
            str_val(lookup_path(&root, &["lstm", "bias_hh_l0"])),
            Some("flat_leaf")
        );
        assert_eq!(
            str_val(lookup_path(&root, &["lstm.bias_hh_l0"])),
            Some("flat_leaf")
        );
        assert_eq!(
            str_val(lookup_path(&root, &["nested", "inner", "beta"])),
            Some("mixed_leaf")
        );
        assert_eq!(
            str_val(lookup_path(&root, &["nested", "plain"])),
            Some("plain_leaf")
        );
        assert_eq!(str_val(lookup_path(&root, &["list", "1"])), Some("one"));
        assert!(lookup_path(&root, &["lstm", "missing_key"]).is_none());
    }
}
