//! Raw pickle VM opcode coverage and bounded-bomb refusal tests (RED B).

use std::io::Write;
use zip::write::SimpleFileOptions;

use crate::error::Error;

use super::pickle::{executed_opcode_bytes, opcode_name_for_byte, parse_pickle};
use super::types::{PickleValue, PICKLE_MAX_MEMO};
use crate::weights::test_support::unique_temp_dir;

fn mk_pkl(ops: &[u8]) -> Vec<u8> {
    let mut v = vec![0x80, 0x02]; // PROTO 2
    v.extend_from_slice(ops);
    v.push(0x2E); // STOP
    v
}

fn parse_ok(ops: &[u8]) -> PickleValue {
    let data = mk_pkl(ops);
    match parse_pickle(&data) {
        Ok(v) => v,
        Err(e) => panic!("expected pickle parse Ok, got Err: {e}"),
    }
}

fn expect_err_contains(ops: &[u8], needle: &str) {
    let data = mk_pkl(ops);
    match parse_pickle(&data) {
        Err(e) => {
            let msg = e.to_string();
            assert!(msg.contains(needle), "expected '{needle}' in error '{msg}'");
        }
        Ok(v) => panic!("expected pickle error containing '{needle}', got {v:?}"),
    }
}

#[test]
fn pt_vm_protocol4_5_primitives_and_strings_bytes_floats() {
    let mut ops = Vec::new();
    ops.extend_from_slice(b"\x8c\x01k");
    ops.push(0x42); // BINBYTES
    ops.extend_from_slice(&3u32.to_le_bytes());
    ops.extend_from_slice(b"abc");
    ops.push(b'G'); // BINFLOAT 2.5
    ops.extend_from_slice(&2.5f64.to_be_bytes());
    ops.push(0x87); // TUPLE3
    assert_eq!(
        parse_ok(&ops),
        PickleValue::Tuple(vec![
            PickleValue::Str("k".into()),
            PickleValue::Bytes(b"abc".to_vec()),
            PickleValue::Float(2.5),
        ])
    );

    let mut clean = vec![0x80, 0x04, 0x95]; // PROTO 4, FRAME
    let payload = b"\x8c\x03foo\x8c\x03bar\x86."; // 'foo', 'bar', TUPLE2, STOP
    clean.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    clean.extend_from_slice(payload);
    assert_eq!(
        parse_pickle(&clean).expect("p4 parse"),
        PickleValue::Tuple(vec![
            PickleValue::Str("foo".into()),
            PickleValue::Str("bar".into())
        ])
    );

    let sg = b"\x8c\x0bcollections\x8c\x0bOrderedDict\x93."; // SHORT_BINUNICODE *2, STACK_GLOBAL, STOP
    assert_eq!(
        parse_pickle(sg).expect("stack_global"),
        PickleValue::Global {
            module: "collections".into(),
            name: "OrderedDict".into()
        }
    );

    assert_eq!(parse_ok(b"\x8a\x02\xd4\xfe"), PickleValue::Int(-300));
    assert_eq!(
        parse_ok(b"\x8b\x04\x00\x00\x00\x00\x00\x01\x00"),
        PickleValue::Int(65_536)
    );
}

#[test]
fn pt_vm_dict_list_memo_newobj_and_build() {
    // Dict allocated first; list created, memoized, mutated via APPEND, then removed
    // from stack and shared into dict twice via BINGET -> Python reference semantics!
    let mut ops = vec![0x7D, 0x5D, 0x94, 0x4B, 42u8, 0x61, 0x30, 0x28];
    ops.extend_from_slice(b"\x8c\x01a");
    ops.push(0x68);
    ops.push(0u8); // BINGET 0
    ops.extend_from_slice(b"\x8c\x01b");
    ops.push(0x68);
    ops.push(0u8); // BINGET 0
    ops.push(0x75); // SETITEMS
    assert_eq!(
        parse_ok(&ops),
        PickleValue::Dict {
            items: vec![
                (
                    PickleValue::Str("a".into()),
                    PickleValue::List(vec![PickleValue::Int(42)])
                ),
                (
                    PickleValue::Str("b".into()),
                    PickleValue::List(vec![PickleValue::Int(42)])
                ),
            ],
            attrs: Vec::new(),
        }
    );

    let mut hi = Vec::new();
    hi.extend_from_slice(b"\x8c\x02hi");
    hi.push(0x72);
    hi.extend_from_slice(&300u32.to_le_bytes());
    hi.extend_from_slice(b"\x6a");
    hi.extend_from_slice(&300u32.to_le_bytes());
    hi.push(0x86);
    assert_eq!(
        parse_ok(&hi),
        PickleValue::Tuple(vec![
            PickleValue::Str("hi".into()),
            PickleValue::Str("hi".into())
        ])
    );

    let mut inst = Vec::new();
    inst.extend_from_slice(b"ctypes\nSimpleNamespace\n"); // GLOBAL types SimpleNamespace
    inst.push(0x29); // EMPTY_TUPLE
    inst.push(0x81); // NEWOBJ
    inst.push(0x7D); // EMPTY_DICT
    inst.push(0x28); // MARK
    inst.extend_from_slice(b"\x8c\x01x");
    inst.push(0x4B);
    inst.push(7u8); // 'x', 7
    inst.push(0x75); // SETITEMS
    inst.push(0x62); // BUILD
    match parse_ok(&inst) {
        PickleValue::Instance(d) => {
            assert_eq!(d.class_name, "SimpleNamespace");
            assert!(d.state.is_some());
        }
        other => panic!("expected Instance from NEWOBJ/BUILD, got {other:?}"),
    }

    assert_eq!(
        parse_ok(b"\x4b\x01\x85"),
        PickleValue::Tuple(vec![PickleValue::Int(1)])
    ); // BININT1 1, TUPLE1
}

#[test]
fn pt_vm_refusals_and_bounds_named_causes() {
    expect_err_contains(&[0xFF], "opcode");
    let mut long_s = Vec::new();
    long_s.push(0x58); // BINUNICODE
    long_s.extend_from_slice(&999_999u32.to_le_bytes());
    long_s.extend_from_slice(b"tiny");
    expect_err_contains(&long_s, "bytes");

    expect_err_contains(b"\x68\x63", "memo");
    expect_err_contains(&[0x86], "stack");
    expect_err_contains(&[0x28, 0x29], "mark");
    expect_err_contains(&[0x4B, 0x01, 0x4B, 0x02], "stack");

    let mut huge_idx = Vec::new();
    huge_idx.extend_from_slice(b"\x8c\x01a");
    huge_idx.push(0x72);
    huge_idx
        .extend_from_slice(&(u32::try_from(PICKLE_MAX_MEMO + 5).unwrap_or(u32::MAX)).to_le_bytes());
    expect_err_contains(&huge_idx, "memo");

    // 200-deep nested tuple chain via N MARKs + Int(1) + N TUPLEs -> depth refusal
    let mut nest = Vec::new();
    nest.extend_from_slice(b"\x80\x02");
    nest.extend(std::iter::repeat_n(0x28, 200));
    nest.extend_from_slice(b"\x4b\x01");
    nest.extend(std::iter::repeat_n(0x74, 200));
    nest.push(0x2E);
    match parse_pickle(&nest) {
        Err(e) => {
            let msg = e.to_string();
            assert!(msg.contains("depth"), "expected depth refusal, got '{msg}'");
        }
        Ok(_) => panic!("deep 200-nested tuple was not refused"),
    }
}

#[test]
fn pt_executed_opcode_set_matches_table_for_supported_fixture() {
    let ops = b"\x8c\x01x\x4b\x2a\x86";
    let bytes = executed_opcode_bytes(&mk_pkl(ops));
    assert!(bytes.is_ok(), "executed_opcode_bytes failed: {bytes:?}");
    let set = bytes.expect("checked");
    assert!(set.contains(&0x80));
    assert!(set.contains(&0x8C));
    assert!(set.contains(&0x2E));
    for b in set {
        assert!(
            opcode_name_for_byte(b).is_some(),
            "byte 0x{b:02x} missing from table"
        );
    }
}

#[test]
fn pt_storage_key_zip_traversal_refused_before_entry_open() {
    let mut p = Vec::new();
    p.extend_from_slice(b"\x80\x02\x7d\x28\x8c\x01w"); // PROTO 2, EMPTY_DICT, MARK, 'w'
    p.extend_from_slice(b"ctorch._utils\n_rebuild_tensor_v2\n"); // GLOBAL
    p.push(0x28); // args MARK
    p.push(0x28); // pid MARK
    p.extend_from_slice(b"\x8c\x07storage");
    p.extend_from_slice(b"ctorch\nFloatStorage\n");
    p.extend_from_slice(b"\x8c\x09../secret"); // malicious storage key '../secret'
    p.extend_from_slice(b"\x8c\x03cpu");
    p.extend_from_slice(b"\x4b\x04"); // numel 4
    p.extend_from_slice(b"\x74\x51"); // TUPLE, BINPERSID
    p.extend_from_slice(b"\x4b\x00"); // offset 0
    p.extend_from_slice(b"\x4b\x01\x85"); // shape (1,)
    p.extend_from_slice(b"\x4b\x01\x85"); // stride (1,)
    p.push(0x89); // NEWFALSE
    p.push(0x7D); // EMPTY_DICT hooks
    p.push(0x74); // TUPLE (6 args)
    p.push(0x52); // REDUCE -> tensor
    p.push(0x75); // SETITEMS
    p.push(0x2E); // STOP

    let dir = unique_temp_dir("pt_traversal");
    let path = dir.join("evil.pt");
    let f = std::fs::File::create(&path).expect("create evil zip");
    let mut zw = zip::ZipWriter::new(f);
    let opts = SimpleFileOptions::default();
    zw.start_file("archive/data.pkl", opts).expect("start pkl");
    zw.write_all(&p).expect("write pkl");
    zw.start_file("archive/data/secret", opts)
        .expect("start bait");
    zw.write_all(&[1u8, 0, 0, 0]).expect("write bait");
    zw.finish().expect("finish zip");

    let ck = super::checkpoint::PtCheckpoint::open(&path);
    assert!(ck.is_ok(), "open should parse pickle metadata: {ck:?}");
    let ck = ck.expect("open ok");
    match ck.raw_tensor_bytes("w") {
        Err(Error::WeightsInvalid { detail }) => {
            assert!(
                detail.contains("storage key"),
                "expected storage key refusal, got '{detail}'"
            );
        }
        other => panic!("expected storage key traversal refusal, got {other:?}"),
    }
}
