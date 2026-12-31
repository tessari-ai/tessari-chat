//! Shared byte-level GGUF v3 fixtures for packed reader unit tests.

pub(crate) type Kv = (String, u32, Vec<u8>);
pub(crate) type TestRes<T> = std::result::Result<T, Box<dyn std::error::Error>>;

pub(crate) struct RawT<'a> {
    pub(crate) name: &'a str,
    pub(crate) dims: &'a [u64],
    pub(crate) code: u32,
    pub(crate) rel_offset: u64,
}

fn w32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn w64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn wstr(out: &mut Vec<u8>, s: &str) -> TestRes<()> {
    w64(out, u64::try_from(s.len())?);
    out.extend_from_slice(s.as_bytes());
    Ok(())
}

pub(crate) fn kv_u32(key: &str, v: u32) -> Kv {
    (key.to_string(), 4, v.to_le_bytes().to_vec())
}

pub(crate) fn kv_strs(key: &str, items: &[&str]) -> TestRes<Kv> {
    let mut body = Vec::new();
    w32(&mut body, 8);
    w64(&mut body, u64::try_from(items.len())?);
    for s in items {
        wstr(&mut body, s)?;
    }
    Ok((key.to_string(), 9, body))
}

pub(crate) fn kv_u64s(key: &str, vals: &[u64]) -> TestRes<Kv> {
    let mut body = Vec::new();
    w32(&mut body, 10);
    w64(&mut body, u64::try_from(vals.len())?);
    for v in vals {
        w64(&mut body, *v);
    }
    Ok((key.to_string(), 9, body))
}

pub(crate) fn kv_i32s(key: &str, vals: &[i32]) -> TestRes<Kv> {
    let mut body = Vec::new();
    w32(&mut body, 5);
    w64(&mut body, u64::try_from(vals.len())?);
    for v in vals {
        body.extend_from_slice(&v.to_le_bytes());
    }
    Ok((key.to_string(), 9, body))
}

pub(crate) fn kv_i64s(key: &str, vals: &[i64]) -> TestRes<Kv> {
    let mut body = Vec::new();
    w32(&mut body, 11);
    w64(&mut body, u64::try_from(vals.len())?);
    for v in vals {
        w64(&mut body, u64::from_le_bytes(v.to_le_bytes()));
    }
    Ok((key.to_string(), 9, body))
}

pub(crate) fn kv_bytes(key: &str, vals: &[u8]) -> TestRes<Kv> {
    kv_raw(key, 0, vals)
}

pub(crate) fn kv_raw(key: &str, elem_tag: u32, vals: &[u8]) -> TestRes<Kv> {
    let mut body = Vec::new();
    w32(&mut body, elem_tag);
    w64(&mut body, u64::try_from(vals.len())?);
    body.extend_from_slice(vals);
    Ok((key.to_string(), 9, body))
}

pub(crate) fn kv_raw_arr(key: &str, elem_tag: u32, declared: u64, payload: &[u8]) -> Kv {
    let mut body = Vec::new();
    w32(&mut body, elem_tag);
    w64(&mut body, declared);
    body.extend_from_slice(payload);
    (key.to_string(), 9, body)
}

pub(crate) fn build_file(
    tensors: &[RawT<'_>],
    kvs: &[Kv],
    align: u64,
    payload: &[u8],
) -> TestRes<Vec<u8>> {
    let mut h = Vec::new();
    h.extend_from_slice(b"GGUF");
    w32(&mut h, 3);
    w64(&mut h, u64::try_from(tensors.len())?);
    w64(&mut h, u64::try_from(kvs.len())?);
    for (k, tag, body) in kvs {
        wstr(&mut h, k)?;
        w32(&mut h, *tag);
        h.extend_from_slice(body);
    }
    for t in tensors {
        wstr(&mut h, t.name)?;
        w32(&mut h, u32::try_from(t.dims.len())?);
        for d in t.dims {
            w64(&mut h, *d);
        }
        w32(&mut h, t.code);
        w64(&mut h, t.rel_offset);
    }
    let mask = align.checked_sub(1).ok_or("zero align")?;
    let data_off = u64::try_from(h.len())?;
    let aligned = data_off.checked_add(mask).ok_or("overflow")? & !mask;
    h.resize(usize::try_from(aligned)?, 0);
    h.extend_from_slice(payload);
    Ok(h)
}

pub(crate) fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

pub(crate) fn two_tensor_bytes(extra_kvs: Vec<Kv>) -> TestRes<Vec<u8>> {
    let vals_a: Vec<f32> = (1..=12).map(|i| i as f32).collect();
    let vals_b = [101.0f32, 102.0, 103.0, 104.0];
    let mut payload = vec![0u8; 128];
    payload[0..48].copy_from_slice(&f32_bytes(&vals_a));
    payload[64..80].copy_from_slice(&f32_bytes(&vals_b));
    let mut kvs = vec![
        kv_u32("general.alignment", 32),
        kv_strs(
            "audiocpp.tensor_names",
            &["model_weights/beta", "model_weights/alpha"],
        )?,
        kv_i32s("audiocpp.tensor_ranks", &[3, 2])?,
        kv_i64s("audiocpp.tensor_shapes", &[1, 4, 3, 2, 2])?,
    ];
    kvs.extend(extra_kvs);
    build_file(
        &[
            RawT {
                name: "zz_phys_alpha",
                dims: &[3, 4],
                code: 0,
                rel_offset: 0,
            },
            RawT {
                name: "aa_phys_zeta",
                dims: &[2, 2],
                code: 0,
                rel_offset: 64,
            },
        ],
        &kvs,
        32,
        &payload,
    )
}

pub(crate) fn blob_sidecar_kvs(names: &[&str], contents: &[&[u8]]) -> TestRes<Vec<Kv>> {
    let mut offsets = vec![0u64];
    let mut blob = Vec::new();
    for c in contents {
        blob.extend_from_slice(c);
        offsets.push(u64::try_from(blob.len())?);
    }
    Ok(vec![
        kv_strs("audiocpp.embedded_files.names", names)?,
        kv_u64s("audiocpp.embedded_files.offsets", &offsets)?,
        kv_bytes("audiocpp.embedded_files.data", &blob)?,
    ])
}
