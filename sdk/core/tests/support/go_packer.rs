//! Test reference for `tfp_predict_request`: a port of the hosting service's row binder and TPC2 packer
//! (hosted verifier `control_plane/internal/residentpool/decoder.go` and `sdk_columns.go`), which define the packet
//! `tfp_predict_columns` receives today for a request. Its width and row thresholds are left out: every request
//! the packer can carry is packed. The binder's columns are taken to be the SDK header.
#![allow(dead_code)]
use std::collections::HashSet;

const MAX_REQUEST_BYTES: usize = 4 << 20;
const MAX_ROWS: usize = 4096;
const MAX_CELLS: usize = 1 << 20;
/// The resident pool's record bound (residentwire.MaxRecords).
pub const MAX_RECORDS: usize = 1000;

#[derive(Debug, PartialEq)]
pub enum Packed {
    /// The envelope or a record is refused before the SDK is asked.
    Refused,
    /// The request reaches the SDK as JSON rows (`tfp_predict`).
    Rows,
    /// The request reaches the SDK as this TPC2 packet (`tfp_predict_columns`).
    Packet(Vec<u8>),
}

#[derive(Clone, Copy, PartialEq)]
enum Class {
    Absent,
    Null,
    Bool,
    Int,
    Float,
    Str,
    Json,
}

/// The rows of a body as the gateway and pool split them: `{"records":[..]}`, or the public
/// `{"model":..,"input":[..]|{..}}` whose `model`, when given and not empty, must be `model_id`. None: refused.
pub fn records<'a>(body: &'a [u8], model_id: &str) -> Option<Vec<&'a [u8]>> {
    if body.len() > MAX_REQUEST_BYTES || serde_json::from_slice::<serde::de::IgnoredAny>(body).is_err() {
        return None;
    }
    let mut i = 0;
    ws(body, &mut i);
    if body.get(i) != Some(&b'{') {
        return None;
    }
    let (mut wire, mut model, mut input, mut other) = (None, None, None, false);
    for (key, value) in members(body, &mut i) {
        match unescape(key)?.as_str() {
            "records" => wire = Some(value),
            "model" => model = Some(value),
            "input" => input = Some(value),
            _ => other = true,
        }
    }
    let (start, end) = match (wire, input) {
        (Some(v), _) if !other && model.is_none() && input.is_none() => v,
        (None, Some(v)) if !other => {
            if let Some((a, z)) = model {
                let name: String = serde_json::from_slice(&body[a..z]).ok()?;
                if !name.is_empty() && name != model_id {
                    return None;
                }
            }
            let wrapper = if body[v.0] == b'{' { 14 } else { 12 };
            if v.1 - v.0 + wrapper > MAX_REQUEST_BYTES {
                return None;
            }
            v
        }
        _ => return None,
    };
    let mut rows = Vec::new();
    match body[start] {
        b'{' => rows.push(&body[start..end]),
        b'[' => {
            let mut i = start + 1;
            loop {
                ws(body, &mut i);
                if body[i] == b']' {
                    break;
                }
                if body[i] != b'{' {
                    return None;
                }
                let from = i;
                value(body, &mut i);
                rows.push(&body[from..i]);
                ws(body, &mut i);
                if body[i] == b',' {
                    i += 1;
                }
            }
        }
        _ => return None,
    }
    (!rows.is_empty() && rows.len() <= MAX_RECORDS).then_some(rows)
}

/// The binder's decision for each record and, when every record passes, what the packer sends.
pub fn pack(header: &[String], records: &[&[u8]]) -> Packed {
    let rows = records.len();
    let width = header.len();
    let mut class = vec![Class::Absent; rows * width];
    let mut val = vec![0u64; rows * width];
    let size: usize = 1 + rows + records.iter().map(|r| r.len()).sum::<usize>();
    // newPacker returns nil for these; the binder still checks every record.
    let mut fail = rows == 0 || rows > MAX_ROWS || rows * width > MAX_CELLS || size > MAX_REQUEST_BYTES;
    for (r, record) in records.iter().enumerate() {
        let mut i = 0;
        let mut seen = HashSet::new();
        let mut count = 0;
        for (key, (start, end)) in members(record, &mut i) {
            count += 1;
            if count > 4096 {
                return Packed::Refused;
            }
            let raw = &record[start..end];
            let Some(name) = unescape(key) else {
                // Not text the binder can name; the SDK's row reader refuses it too.
                fail = true;
                continue;
            };
            if !seen.insert(name.clone()) {
                return Packed::Refused;
            }
            let escaped = key.contains(&b'\\');
            fail |= escaped;
            match header.iter().position(|h| *h == name) {
                Some(c) => {
                    if matches!(raw[0], b'[' | b'{') {
                        return Packed::Refused;
                    }
                    match cell(raw, start) {
                        Some((k, v)) => (class[c * rows + r], val[c * rows + r]) = (k, v),
                        None => fail = true,
                    }
                }
                None => fail |= !other(raw),
            }
        }
    }
    if fail {
        return Packed::Rows;
    }
    build(header, records, &class, &val).map_or(Packed::Rows, Packed::Packet)
}

fn ws(b: &[u8], i: &mut usize) {
    while matches!(b.get(*i), Some(b' ' | b'\n' | b'\r' | b'\t')) {
        *i += 1;
    }
}
/// Skips one value of valid JSON at the cursor.
fn value(b: &[u8], i: &mut usize) {
    match b[*i] {
        b'"' => {
            *i += 1;
            while b[*i] != b'"' {
                *i += if b[*i] == b'\\' { 2 } else { 1 };
            }
            *i += 1;
        }
        b'{' | b'[' => {
            let mut depth = 0;
            loop {
                match b[*i] {
                    b'"' => {
                        value(b, i);
                        continue;
                    }
                    b'{' | b'[' => depth += 1,
                    b'}' | b']' => depth -= 1,
                    _ => {}
                }
                *i += 1;
                if depth == 0 {
                    break;
                }
            }
        }
        _ => {
            while !matches!(b.get(*i), None | Some(b',' | b'}' | b']' | b' ' | b'\n' | b'\r' | b'\t')) {
                *i += 1;
            }
        }
    }
}
/// The members of the valid JSON object at the cursor: each raw key (without quotes) and its value's span.
fn members<'a>(b: &'a [u8], i: &mut usize) -> Vec<(&'a [u8], (usize, usize))> {
    let mut out = Vec::new();
    *i += 1;
    loop {
        ws(b, i);
        if b[*i] == b'}' {
            *i += 1;
            return out;
        }
        if b[*i] == b',' {
            *i += 1;
            continue;
        }
        let key = *i;
        value(b, i);
        let key = &b[key + 1..*i - 1];
        ws(b, i);
        *i += 1;
        ws(b, i);
        let start = *i;
        value(b, i);
        out.push((key, (start, *i)));
    }
}
fn unescape(key: &[u8]) -> Option<String> {
    let mut quoted = vec![b'"'];
    quoted.extend_from_slice(key);
    quoted.push(b'"');
    serde_json::from_slice(&quoted).ok()
}

fn span(start: usize, n: usize) -> u64 {
    (start as u64) << 32 | n as u64
}
/// packer.cell: the class and value of a header column's raw token; None is packer.fail.
fn cell(raw: &[u8], start: usize) -> Option<(Class, u64)> {
    Some(match raw[0] {
        b'n' => (Class::Null, 0),
        b't' => (Class::Bool, 1),
        b'f' => (Class::Bool, 0),
        b'"' => {
            std::str::from_utf8(raw).ok()?;
            if raw.contains(&b'\\') {
                (Class::Json, span(start, raw.len()))
            } else {
                (Class::Str, span(start + 1, raw.len() - 2))
            }
        }
        _ => match number(raw)? {
            (Class::Json, _) => (Class::Json, span(start, raw.len())),
            other => other,
        },
    })
}
/// packer.other: whether a value outside the header leaves the packet usable.
fn other(raw: &[u8]) -> bool {
    match raw[0] {
        b'[' | b'{' => false,
        b'"' => !raw.contains(&b'\\') && std::str::from_utf8(raw).is_ok(),
        b'n' | b't' | b'f' => true,
        _ => number(raw).is_some(),
    }
}
/// packNumber: Int for an integer of at most 18 digits (not -0), Json for longer integers, else Float.
fn number(raw: &[u8]) -> Option<(Class, u64)> {
    let neg = raw[0] == b'-';
    let digits = &raw[neg as usize..];
    if digits.iter().all(u8::is_ascii_digit) {
        if digits.len() > 18 {
            return Some((Class::Json, 0));
        }
        let v: i64 = std::str::from_utf8(digits).unwrap().parse().unwrap();
        return Some(match (neg, v) {
            (true, 0) => (Class::Float, (-0.0f64).to_bits()),
            (true, _) => (Class::Int, (-v) as u64),
            _ => (Class::Int, v as u64),
        });
    }
    // strconv.ParseFloat and str::parse are both correctly rounded.
    let f: f64 = std::str::from_utf8(digits).unwrap().parse().unwrap();
    if !f.is_finite() || f > 1e308 {
        return None;
    }
    Some((Class::Float, if neg { -f } else { f }.to_bits()))
}
/// strconv.AppendFloat(f, 'e', -1, 64), up to the choice between two shortest digit strings (both read back as f).
fn go_float(out: &mut Vec<u8>, f: f64) {
    let text = format!("{f:e}");
    let (mantissa, exp) = text.split_once('e').unwrap();
    let exp: i32 = exp.parse().unwrap();
    out.extend_from_slice(format!("{mantissa}e{}{:02}", if exp < 0 { '-' } else { '+' }, exp.abs()).as_bytes());
}

/// packer.build. None: the packet is over the SDK's byte bound.
fn build(header: &[String], records: &[&[u8]], class: &[Class], val: &[u64]) -> Option<Vec<u8>> {
    let rows = records.len();
    let head_len: usize = 8 + header.iter().map(|h| 32 + h.len()).sum::<usize>();
    let mut out = b"TPC2".to_vec();
    out.extend((head_len as u32).to_le_bytes());
    out.extend((rows as u32).to_le_bytes());
    out.extend((header.len() as u32).to_le_bytes());
    for name in header {
        out.extend((name.len() as u32).to_le_bytes());
        out.extend([0u8; 28]);
        out.extend(name.as_bytes());
    }
    let payload = out.len();
    let mut desc = 16;
    let put = |out: &mut Vec<u8>, at: usize, v: usize| out[at..at + 4].copy_from_slice(&(v as u32).to_le_bytes());
    for (c, name) in header.iter().enumerate() {
        let class = &class[c * rows..(c + 1) * rows];
        let val = &val[c * rows..(c + 1) * rows];
        let has = |k: Class| class.contains(&k);
        let data: Vec<Class> = [Class::Bool, Class::Int, Class::Float, Class::Str, Class::Json].into_iter().filter(|&k| has(k)).collect();
        let kind = match data.as_slice() {
            [] | [Class::Bool] => 9u8,
            [Class::Int] => 5,
            [Class::Float] => 1,
            [Class::Str] => 10,
            _ => 11,
        };
        out[desc + 4] = kind;
        let start = out.len() - payload;
        let text = |r: usize| {
            let (s, n) = ((val[r] >> 32) as usize, (val[r] & 0xffff_ffff) as usize);
            &records[r][s..s + n]
        };
        match kind {
            9 => out.extend(val.iter().map(|&v| (v != 0) as u8)),
            5 | 1 => val.iter().for_each(|v| out.extend(v.to_le_bytes())),
            10 => (0..rows).filter(|&r| class[r] == Class::Str).for_each(|r| out.extend(text(r))),
            _ => {
                out.push(b'[');
                for r in 0..rows {
                    if r > 0 {
                        out.push(b',');
                    }
                    match class[r] {
                        Class::Absent | Class::Null => out.extend(b"null"),
                        Class::Bool => out.extend(if val[r] != 0 { &b"true"[..] } else { b"false" }),
                        Class::Int => out.extend((val[r] as i64).to_string().as_bytes()),
                        Class::Float => go_float(&mut out, f64::from_bits(val[r])),
                        Class::Str => {
                            out.push(b'"');
                            out.extend(text(r));
                            out.push(b'"');
                        }
                        Class::Json => out.extend(text(r)),
                    }
                }
                out.push(b']');
            }
        }
        put(&mut out, desc + 8, start);
        let len = out.len() - payload - start;
        put(&mut out, desc + 12, len);
        if kind == 10 {
            let at = out.len() - payload;
            let mut offset = 0u32;
            out.extend(offset.to_le_bytes());
            for r in 0..rows {
                if class[r] == Class::Str {
                    offset += (val[r] & 0xffff_ffff) as u32;
                }
                out.extend(offset.to_le_bytes());
            }
            put(&mut out, desc + 16, at);
            let len = out.len() - payload - at;
            put(&mut out, desc + 20, len);
        }
        let mut flags = 0;
        if kind != 11 && has(Class::Null) {
            flags |= 1;
            let at = out.len() - payload;
            put(&mut out, desc + 24, at);
            out.extend(class.iter().map(|&k| (k != Class::Null) as u8));
        }
        if has(Class::Absent) {
            flags |= 2;
            let at = out.len() - payload;
            put(&mut out, desc + 28, at);
            out.extend(class.iter().map(|&k| (k != Class::Absent) as u8));
        }
        out[desc + 5] = flags;
        desc += 32 + name.len();
        if out.len() > MAX_REQUEST_BYTES {
            return None;
        }
    }
    Some(out)
}
