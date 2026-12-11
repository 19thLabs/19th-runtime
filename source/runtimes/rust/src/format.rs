//! The .tfpb container (runtimes/quant/FORMAT.md): magic, JSON header, 64-byte aligned little-endian arrays.

use crate::{err, Result};
use serde_json::Value as Json;
use std::collections::BTreeMap;

pub const MAGIC: &[u8; 4] = b"TFPB";
pub const VERSION: u32 = 1;
pub const FORMAT: &str = "tfpb-v1";
/// Structural metadata bounds; applications choose their own model memory budget.
pub const MAX_HEADER_BYTES: usize = 64 * 1024 * 1024;
/// Prediction output bound, independent of model admission.
pub const MAX_OUTPUT_ELEMENTS: usize = 16 * 1024 * 1024;
pub const MAX_DIM: usize = 65536;
pub const MAX_FEATURES: usize = 16384;
/// Maximum array inventory entries per `.tfpb` file (aligned with multi-network ensembles + embedded text encoders).
pub const MAX_ARRAYS: usize = 4096;
/// tfp-model-v3.1 sums the first dimension of `knot_list` and of each network's `spline`, `table` and `fold` over the
/// inputs, so a wide table can pass MAX_DIM there; those row counts are capped at 16 Mi (hosted verifier's array element cap).
pub const MAX_FOLDED_ROWS: usize = 16 * 1024 * 1024;

/// Whether `name` (optionally `net<i>.`-prefixed) is an array whose first dimension tfp-model-v3.1 sums over inputs.
pub fn folded_rows(name: &str) -> bool {
    let base = name.strip_prefix("net").and_then(|r| r.split_once('.'))
        .filter(|(n, _)| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit())).map_or(name, |(_, b)| b);
    matches!(base, "knot_list" | "spline" | "table" | "fold")
}

pub fn checked_usize(v: u64, what: &str) -> Result<usize> {
    usize::try_from(v).map_err(|_| err(format!("{what} does not fit this platform")))
}
fn elements(shape: &[usize]) -> Result<usize> {
    shape.iter().try_fold(1usize, |n, &d| n.checked_mul(d)
        .ok_or_else(|| err("array shape overflows this platform")))
}

/// Reserve a file-proven numeric array fallibly before copying its elements.
pub(crate) fn try_collect<T>(len: usize, values: impl Iterator<Item = T>) -> Result<Vec<T>> {
    let mut out = Vec::new();
    out.try_reserve_exact(len).map_err(|e| err(format!("model array allocation failed: {e}")))?;
    out.extend(values);
    Ok(out)
}

#[derive(Clone, Debug)]
pub enum ArrayData {
    F32(Vec<f32>),
    I32(Vec<i32>),
    /// Symmetric int8 with one float32 scale per row of the last axis: a matrix [out, in] has one per output row; a
    /// v5 Kronecker factor stack [r, m, m] has one per factor row ([r, m]).
    I8 { q: Vec<i8>, scale: Vec<f32> },
    /// Nibble-packed symmetric 4-bit group quantization (SDK 0.16 embedded text encoders): high nibble = even col,
    /// low nibble = odd col; value = (nibble - 8) * scale[row * (cols / group_size) + g].
    U4 { packed: Vec<u8>, scale: Vec<f32>, group_size: usize },
    /// Raw byte blob (e.g., embedded tokenizer table inside `.tfpb`, verified by CRC32).
    U8(Vec<u8>),
}

#[derive(Clone, Debug)]
pub struct Array {
    pub shape: Vec<usize>,
    pub data: ArrayData,
}

impl Array {
    pub fn len(&self) -> usize {
        elements(&self.shape).unwrap_or(usize::MAX)
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// float32 values; an int8 array is dequantised as float32(q) * float32(scale[row]).
    pub fn to_f32(&self) -> Result<Vec<f32>> {
        match &self.data {
            ArrayData::F32(v) => try_collect(v.len(), v.iter().copied()),
            ArrayData::I32(v) => try_collect(v.len(), v.iter().map(|&x| x as f32)),
            ArrayData::I8 { q, scale } => {
                // one scale per row of the last axis: [out, in] -> [out]; v5 Kronecker factors [r, m, m] -> [r, m]
                let cols = self.shape.last().copied().unwrap_or(1).max(1);
                if q.len() != elements(&self.shape)? || q.len() % cols != 0 || scale.len() != q.len() / cols {
                    return Err(err("int8 data/scale shape mismatch"));
                }
                let rows = scale.len();
                let mut out = Vec::new();
                out.try_reserve_exact(q.len()).map_err(|e| err(format!("weight allocation failed: {e}")))?;
                for r in 0..rows {
                    for c in 0..cols {
                        out.push(q[r * cols + c] as f32 * scale[r]);
                    }
                }
                Ok(out)
            }
            ArrayData::U4 { packed, scale, group_size } => {
                if self.shape.len() != 2 || self.shape[1] % 2 != 0 || *group_size == 0 || self.shape[1] % group_size != 0 {
                    return Err(err("u4 data/scale shape mismatch"));
                }
                let (rows, cols) = (self.shape[0], self.shape[1]);
                let half = cols / 2;
                let ng = cols / group_size;
                let mut out = Vec::new();
                out.try_reserve_exact(rows * cols).map_err(|e| err(format!("weight allocation failed: {e}")))?;
                for r in 0..rows {
                    let prow = &packed[r * half..(r + 1) * half];
                    let srow = &scale[r * ng..(r + 1) * ng];
                    for g in 0..ng {
                        let sc = srow[g];
                        let b0 = (g * group_size) / 2;
                        for j in 0..(group_size / 2) {
                            let byte = prow[b0 + j];
                            out.push(((byte >> 4) as i32 - 8) as f32 * sc);
                            out.push(((byte & 0x0F) as i32 - 8) as f32 * sc);
                        }
                    }
                }
                Ok(out)
            }
            ArrayData::U8(_) => Err(err("cannot convert raw u8 blob array to f32")),
        }
    }
    /// As to_f32, borrowing a float32 array instead of copying it.
    pub fn f32_view(&self) -> Result<std::borrow::Cow<'_, [f32]>> {
        match &self.data {
            ArrayData::F32(v) => Ok(std::borrow::Cow::Borrowed(v)),
            _ => self.to_f32().map(std::borrow::Cow::Owned),
        }
    }
    pub fn to_i64(&self) -> Result<Vec<i64>> {
        match &self.data {
            ArrayData::I32(v) => try_collect(v.len(), v.iter().map(|&x| x as i64)),
            ArrayData::F32(_) => Err(err("expected i32 integer array, got float32")),
            ArrayData::I8 { .. } | ArrayData::U4 { .. } | ArrayData::U8(_) => {
                Err(err("expected an integer array, got quantized/blob array"))
            }
        }
    }
}

#[derive(Debug)]
pub struct TfpbFile {
    pub header: Json,
    pub manifest: Json,
    pub arrays: BTreeMap<String, Array>,
    pub bytes: usize,
}

/// CRC-32 (IEEE 802.3, zlib's crc32) tables for slicing by 8, built at compile time. CRC32[0] is the classic
/// bytewise table; CRC32[k][i] is the CRC of byte i followed by k zero bytes.
const CRC32: [[u32; 256]; 8] = {
    let mut t = [[0u32; 256]; 8];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            c = if c & 1 != 0 { 0xEDB8_8320 ^ (c >> 1) } else { c >> 1 };
            k += 1;
        }
        t[0][i] = c;
        i += 1;
    }
    let mut i = 0;
    while i < 256 {
        let mut k = 1;
        while k < 8 {
            t[k][i] = (t[k - 1][i] >> 8) ^ t[0][(t[k - 1][i] & 0xFF) as usize];
            k += 1;
        }
        i += 1;
    }
    t
};

/// zlib's crc32 of `data`, eight bytes per step (slicing by 8). The same value as the bytewise loop it replaced
/// (runtime 0.4.5), at several times the speed: the check runs over every byte of a file at load.
pub fn crc32(data: &[u8]) -> u32 {
    let t = &CRC32;
    let mut crc = 0xFFFF_FFFFu32;
    let mut chunks = data.chunks_exact(8);
    for c in &mut chunks {
        let lo = crc ^ u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
        crc = t[7][(lo & 0xFF) as usize]
            ^ t[6][((lo >> 8) & 0xFF) as usize]
            ^ t[5][((lo >> 16) & 0xFF) as usize]
            ^ t[4][(lo >> 24) as usize]
            ^ t[3][c[4] as usize]
            ^ t[2][c[5] as usize]
            ^ t[1][c[6] as usize]
            ^ t[0][c[7] as usize];
    }
    for &b in chunks.remainder() {
        crc = t[0][((crc ^ b as u32) & 0xFF) as usize] ^ (crc >> 8);
    }
    crc ^ 0xFFFF_FFFF
}

fn u32_at(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}

fn usize_field(e: &Json, k: &str) -> Result<usize> {
    checked_usize(e.get(k).and_then(|v| v.as_u64()).ok_or_else(|| err(format!("entry lacks unsigned {k}")))?, k)
}

fn shape_of(e: &Json, max_rows: usize) -> Result<Vec<usize>> {
    let dims = e.get("shape").and_then(|s| s.as_array()).ok_or_else(|| err("array entry lacks shape"))?;
    if dims.len() > 4 { return Err(err("array rank exceeds 4")); }
    dims.iter().enumerate().map(|(i, v)| {
        let d = checked_usize(v.as_u64().ok_or_else(|| err("bad shape dimension"))?, "dimension")?;
        if d > if i == 0 { max_rows } else { MAX_DIM } { return Err(err("array dimension exceeds limit")); }
        Ok(d)
    }).collect()
}

/// The scale shape of an int8 array: the array's shape without its last axis. Matrices [out, in] (layer weights), and
/// since tfp-model-v5 the Kronecker factor stacks `hidden<i>.kron_a` / `kron_b` [r, m, m] (one scale per factor row).
fn int8_scale_shape(name: &str, shape: &[usize]) -> Result<Vec<usize>> {
    let kron = name.ends_with(".kron_a") || name.ends_with(".kron_b");
    if shape.contains(&0) || !(shape.len() == 2 || (kron && shape.len() == 3)) {
        return Err(err("int8 arrays must be nonempty matrices with one f32 scale per row"));
    }
    Ok(shape[..shape.len() - 1].to_vec())
}

fn slice<'a>(data: &'a [u8], e: &Json, itemsize: usize, n: usize) -> Result<&'a [u8]> {
    let off = usize_field(e, "offset")?;
    let nb = usize_field(e, "nbytes")?;
    if Some(nb) != n.checked_mul(itemsize) {
        return Err(err("array size does not match its shape"));
    }
    data.get(off..off.checked_add(nb).ok_or_else(|| err("array offset overflow"))?).ok_or_else(|| err("array lies outside the data section"))
}

pub fn parse(bytes: &[u8], verify_crc: bool) -> Result<TfpbFile> {
    if bytes.iter().find(|b| !b.is_ascii_whitespace()) == Some(&b'{') {
        return parse_json(bytes);       // 0.7.0: a tfp-json-v1 export (export_json.py), same admission as .tfpb
    }
    if bytes.len() < 16 || &bytes[..4] != MAGIC {
        return Err(err("not a .tfpb file"));
    }
    let ver = u32_at(bytes, 4);
    if ver != VERSION {
        return Err(err(format!(".tfpb version {ver}; this runtime reads {VERSION}")));
    }
    let hlen = u32_at(bytes, 8) as usize;
    let doff = u32_at(bytes, 12) as usize;
    if hlen > MAX_HEADER_BYTES { return Err(err("header exceeds 64 MiB limit")); }
    if 16 + hlen > bytes.len() || doff > bytes.len() || doff < 16 + hlen {
        return Err(err("truncated .tfpb header"));
    }
    let header: Json = serde_json::from_slice(&bytes[16..16 + hlen]).map_err(|e| err(format!("bad header JSON: {e}")))?;
    if header.get("format").and_then(|v| v.as_str()) != Some(FORMAT) {
        return Err(err(format!("header format is not {FORMAT}")));
    }
    let data = &bytes[doff..];
    let want = usize_field(&header, "data_bytes")?;
    if data.len() != want {
        return Err(err(format!("data section is {} bytes, header says {}", data.len(), want)));
    }
    // without verify_crc (the caller checked a stronger hash of every byte) the CRC32 must still be present
    let c = header.get("data_crc32").and_then(|v| v.as_u64()).unwrap_or(u64::MAX);
    if c > u32::MAX as u64 || (verify_crc && crc32(data) as u64 != c) {
        return Err(err("data CRC32 mismatch (file damaged)"));
    }
    let mut arrays = BTreeMap::new();
    let entries = header.get("arrays").and_then(|a| a.as_object()).ok_or_else(|| err("header lacks arrays"))?;
    if entries.len() > MAX_ARRAYS { return Err(err("too many model arrays")); }
    // Validate all file-proven byte ranges and representable expanded sizes before copying.
    let folded = header.get("manifest").and_then(|m| m.get("format")).and_then(|v| v.as_str()) == Some(crate::FORMAT_FOLDED);
    let row_cap = |name: &str, dt: &str| {
        if dt == "u8" || (folded && folded_rows(name)) { MAX_FOLDED_ROWS } else { MAX_DIM }
    };
    let mut expanded = 0usize;
    let mut ranges = Vec::new();
    for (name, e) in entries {
        let dt = e.get("dtype").and_then(|v| v.as_str()).unwrap_or("");
        let shape = shape_of(e, row_cap(name, dt))?;
        let n = elements(&shape)?;
        match dt {
            "f32" | "i32" => {
                slice(data, e, 4, n)?;
                expanded = expanded.checked_add(n.checked_mul(4).ok_or_else(|| err("allocation overflow"))?)
                    .ok_or_else(|| err("expanded array allocation overflow"))?;
                let off = usize_field(e, "offset")?; let nb = usize_field(e, "nbytes")?;
                if nb > 0 { ranges.push((off, off + nb)); }
            }
            "u8" => {
                if shape.len() != 1 { return Err(err("u8 blob arrays must be 1D")); }
                slice(data, e, 1, n)?;
                expanded = expanded.checked_add(n).ok_or_else(|| err("expanded array allocation overflow"))?;
                let off = usize_field(e, "offset")?; let nb = usize_field(e, "nbytes")?;
                if nb > 0 { ranges.push((off, off + nb)); }
            }
            "i8" => {
                slice(data, e, 1, n)?;
                expanded = expanded.checked_add(n.checked_mul(4).ok_or_else(|| err("allocation overflow"))?)
                    .ok_or_else(|| err("expanded array allocation overflow"))?;
                let off = usize_field(e, "offset")?; let nb = usize_field(e, "nbytes")?;
                if nb > 0 { ranges.push((off, off + nb)); }
                let se = e.get("scale").ok_or_else(|| err("int8 array without scale"))?;
                let rows = int8_scale_shape(name, &shape)?.iter().product::<usize>();
                if shape_of(se, MAX_DIM)? != int8_scale_shape(name, &shape)? || se["dtype"] != "f32" {
                    return Err(err("int8 arrays must be nonempty matrices with one f32 scale per row"));
                }
                slice(data, se, 4, rows)?;
                expanded = expanded.checked_add(rows.checked_mul(4).ok_or_else(|| err("scale allocation overflow"))?)
                    .ok_or_else(|| err("expanded array allocation overflow"))?;
                let off = usize_field(se, "offset")?; let nb = usize_field(se, "nbytes")?;
                ranges.push((off, off + nb));
            }
            "u4" => {
                let gs = usize_field(e, "group_size")?;
                if shape.len() != 2 || shape[0] == 0 || shape[1] == 0 || shape[1] % 2 != 0 || gs == 0 || gs % 2 != 0 || shape[1] % gs != 0 {
                    return Err(err("u4 arrays must be nonempty 2D matrices with even cols divisible by even group_size"));
                }
                let packed_n = shape[0].checked_mul(shape[1] / 2).ok_or_else(|| err("u4 size overflow"))?;
                slice(data, e, 1, packed_n)?;
                expanded = expanded.checked_add(packed_n).ok_or_else(|| err("expanded array allocation overflow"))?;
                let off = usize_field(e, "offset")?; let nb = usize_field(e, "nbytes")?;
                if nb > 0 { ranges.push((off, off + nb)); }
                let se = e.get("scale").ok_or_else(|| err("u4 array without scale"))?;
                let want_ss = vec![shape[0], shape[1] / gs];
                let sn = want_ss[0].checked_mul(want_ss[1]).ok_or_else(|| err("u4 scale overflow"))?;
                if shape_of(se, MAX_DIM)? != want_ss || se["dtype"] != "f32" {
                    return Err(err("u4 scale must be f32 with shape [rows, cols / group_size]"));
                }
                slice(data, se, 4, sn)?;
                expanded = expanded.checked_add(sn.checked_mul(4).ok_or_else(|| err("scale allocation overflow"))?)
                    .ok_or_else(|| err("expanded array allocation overflow"))?;
                let off = usize_field(se, "offset")?; let nb = usize_field(se, "nbytes")?;
                ranges.push((off, off + nb));
            }
            _ => return Err(err("unsupported array dtype")),
        }
    }
    ranges.sort_unstable();
    if ranges.windows(2).any(|w| w[1].0 < w[0].1) { return Err(err("overlapping model array ranges")); }
    for (name, e) in entries {
        let dt = e.get("dtype").and_then(|v| v.as_str()).unwrap_or("");
        let shape = shape_of(e, row_cap(name, dt))?;
        let n = elements(&shape)?;
        let data = match dt {
            "f32" => ArrayData::F32(
                try_collect(n, slice(data, e, 4, n)?.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])))?,
            ),
            "i32" => ArrayData::I32(
                try_collect(n, slice(data, e, 4, n)?.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])))?,
            ),
            "u8" => ArrayData::U8(try_collect(n, slice(data, e, 1, n)?.iter().copied())?),
            "i8" => {
                let q: Vec<i8> = try_collect(n, slice(data, e, 1, n)?.iter().map(|&b| b as i8))?;
                let se = e.get("scale").ok_or_else(|| err(format!("{name}: int8 array without scale")))?;
                let sshape = int8_scale_shape(name, &shape)?;
                let rows = sshape.iter().product::<usize>();
                if shape_of(se, MAX_DIM)? != sshape || se.get("dtype").and_then(|v| v.as_str()) != Some("f32") {
                    return Err(err(format!("{name}: scale must be f32 with one value per row")));
                }
                let scale: Vec<f32> =
                    try_collect(rows, slice(data, se, 4, rows)?.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])))?;
                if scale.iter().any(|v| !v.is_finite() || *v < 0.0) {
                    return Err(err(format!("{name}: scales must be finite and nonnegative")));
                }
                ArrayData::I8 { q, scale }
            }
            "u4" => {
                let gs = usize_field(e, "group_size")?;
                let packed_n = shape[0] * (shape[1] / 2);
                let packed: Vec<u8> = try_collect(packed_n, slice(data, e, 1, packed_n)?.iter().copied())?;
                let se = e.get("scale").ok_or_else(|| err(format!("{name}: u4 array without scale")))?;
                let sn = shape[0] * (shape[1] / gs);
                let scale: Vec<f32> =
                    try_collect(sn, slice(data, se, 4, sn)?.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])))?;
                if scale.iter().any(|v| !v.is_finite() || *v < 0.0) {
                    return Err(err(format!("{name}: u4 scales must be finite and nonnegative")));
                }
                ArrayData::U4 { packed, scale, group_size: gs }
            }
            other => return Err(err(format!("{name}: unsupported dtype {other:?}"))),
        };
        arrays.insert(name.clone(), Array { shape, data });
    }
    let manifest = header.get("manifest").cloned().ok_or_else(|| err("header lacks manifest"))?;
    Ok(TfpbFile { header, manifest, arrays, bytes: bytes.len() })
}

fn decode_base64(text: &str, bytes: usize) -> Result<Vec<u8>> {
    let chars = bytes.checked_add(2).and_then(|n| (n / 3).checked_mul(4)).ok_or_else(|| err("base64 length overflow"))?;
    if text.len() != chars { return Err(err("base64 array length disagrees with shape")); }
    let digit = |c: u8| -> Result<u8> {
        match c { b'A'..=b'Z' => Ok(c-b'A'), b'a'..=b'z' => Ok(c-b'a'+26), b'0'..=b'9' => Ok(c-b'0'+52),
                  b'+' => Ok(62), b'/' => Ok(63), _ => Err(err("invalid standard base64 array")) }
    };
    let mut out = Vec::new();
    out.try_reserve_exact(bytes).map_err(|e| err(format!("JSON array allocation failed: {e}")))?;
    for (i, q) in text.as_bytes().chunks_exact(4).enumerate() {
        let a=digit(q[0])?; let b=digit(q[1])?;
        let last = (i+1)*4 == chars;
        out.push((a << 2) | (b >> 4));
        if q[2] == b'=' {
            if !last || q[3] != b'=' || b & 15 != 0 { return Err(err("noncanonical base64 padding")); }
        } else {
            let c=digit(q[2])?; out.push((b << 4) | (c >> 2));
            if q[3] == b'=' {
                if !last || c & 3 != 0 { return Err(err("noncanonical base64 padding")); }
            } else { out.push((c << 6) | digit(q[3])?); }
        }
    }
    if out.len() != bytes { return Err(err("decoded array length disagrees with shape")); }
    Ok(out)
}

/// JSON exports use the same typed arrays/admission path as TFPB. UTF-8 and escaped
/// surrogate validity are checked by serde_json; base64 remains strictly padded.
pub fn parse_json(bytes: &[u8]) -> Result<TfpbFile> {
    let mut header: Json = serde_json::from_slice(bytes).map_err(|e| err(format!("bad model JSON: {e}")))?;
    if header["format"] != "tfp-json-v1" { return Err(err("unsupported JSON model format")); }
    let entries = header.get("arrays").and_then(Json::as_object).ok_or_else(|| err("JSON model lacks arrays"))?;
    if entries.len() > MAX_ARRAYS { return Err(err("too many model arrays")); }
    let mut arrays = BTreeMap::new();
    for (name, entry) in entries {
        let folded = header["manifest"]["format"].as_str() == Some(crate::FORMAT_FOLDED);
        let shape = shape_of(entry, if folded && folded_rows(name) { MAX_FOLDED_ROWS } else { MAX_DIM })?; let n = elements(&shape)?;
        let dtype = entry["dtype"].as_str().unwrap_or("");
        let item = match dtype { "float32" | "int32" => 4, _ => return Err(err("unsupported JSON array dtype")) };
        if entry.get("scale").is_some() { return Err(err("JSON arrays do not use nested scales")); }
        let raw = decode_base64(entry["b64"].as_str().ok_or_else(|| err("array lacks base64"))?,
                                n.checked_mul(item).ok_or_else(|| err("JSON array byte size overflow"))?)?;
        let data = match dtype {
            "float32" => ArrayData::F32(try_collect(n, raw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())))?),
            "int32" => ArrayData::I32(try_collect(n, raw.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())))?),
            _ => return Err(err("JSON model arrays are float32 or int32")),
        };
        arrays.insert(name.clone(), Array { shape, data });
    }
    // Keep the descriptor metadata, not a second base64 copy of every decoded
    // weight matrix in the loaded model's header.
    for entry in header["arrays"].as_object_mut().unwrap().values_mut() {
        if let Some(object) = entry.as_object_mut() { object.remove("b64"); }
    }
    let manifest = header.get("manifest").cloned().ok_or_else(|| err("JSON model lacks manifest"))?;
    Ok(TfpbFile { header, manifest, arrays, bytes: bytes.len() })
}

#[cfg(test)]
mod crc_tests {
    /// The 0.4.5 bytewise loop, kept as the reference.
    fn bytewise(data: &[u8]) -> u32 {
        let mut table = [0u32; 256];
        for (i, t) in table.iter_mut().enumerate() {
            let mut c = i as u32;
            for _ in 0..8 {
                c = if c & 1 != 0 { 0xEDB8_8320 ^ (c >> 1) } else { c >> 1 };
            }
            *t = c;
        }
        let mut crc = 0xFFFF_FFFFu32;
        for &b in data {
            crc = table[((crc ^ b as u32) & 0xFF) as usize] ^ (crc >> 8);
        }
        crc ^ 0xFFFF_FFFF
    }
    #[test]
    fn slicing_by_8_matches_the_bytewise_crc() {
        assert_eq!(super::crc32(b"123456789"), 0xCBF4_3926);
        assert_eq!(super::crc32(b""), 0);
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        let data: Vec<u8> = (0..70_000).map(|_| { x ^= x << 13; x ^= x >> 7; x ^= x << 17; x as u8 }).collect();
        for start in 0..9 {
            for len in (0..200).chain([1023, 4096, 65_537, 69_000]) {
                let s = &data[start..start + len];
                assert_eq!(super::crc32(s), bytewise(s), "start {start}, len {len}");
            }
        }
    }
}

#[cfg(test)]
mod folded_rows_tests {
    /// Real builds hold up to eight networks, so the raised row cap must reach every `net<i>.` copy and nothing else.
    #[test]
    fn folded_rows_names_every_network_copy_only() {
        for name in ["knot_list", "spline", "table", "fold", "net1.spline", "net7.table", "net15.fold"] {
            assert!(super::folded_rows(name), "{name}");
        }
        for name in ["knots", "counts", "categories", "hidden0.weight", "net1.hidden0.weight", "net.fold", "netx.fold", "network.fold"] {
            assert!(!super::folded_rows(name), "{name}");
        }
    }
}
