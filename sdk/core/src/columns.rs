//! Bounded column packet. All cell payloads borrow the caller's packet for the call.
use crate::{MAX_CELLS, MAX_REQUEST_BYTES, MAX_ROWS};
use serde_json::Value as J;
use std::borrow::Cow;
use tfp_rt::{err, text::Cell, Result, RowSource};

pub fn cell(v: &J) -> Cell<'_> {
    match v {
        J::String(s) => Cell::Str(s),
        J::Bool(b) => Cell::Bool(*b),
        J::Number(n) => n
            .as_i64()
            .map(Cell::Int)
            .unwrap_or_else(|| Cell::Num(n.as_f64().unwrap())),
        _ => Cell::Missing,
    }
}
/// A request read by column name, whether or not the model reads the column (lib.rs `Session::vector_absence`).
pub trait Named {
    type Col;
    /// The column, when any row of the request has it.
    fn column(&self, name: &str) -> Option<Self::Col>;
    /// One row's cell: None when absent, Some(false) for null, NaN or blank text (Python str.strip), Some(true) for any
    /// other value.
    fn sent(&self, col: &Self::Col, r: usize) -> Option<bool>;
    /// One row's embedding cell reads as a missing vector (tfp-vec-v1): absent, null or exactly "" (a blank " " is a
    /// malformed vector, refused when parsed).
    fn missing_vector(&self, col: &Self::Col, r: usize) -> bool;
}
pub struct JsonRows<'a> {
    pub header: &'a [String],
    pub rows: Vec<Vec<&'a J>>,
}
impl RowSource for JsonRows<'_> {
    fn header(&self) -> &[String] {
        self.header
    }
    fn n_rows(&self) -> usize {
        self.rows.len()
    }
    fn cell(&self, r: usize, c: usize) -> Cell<'_> {
        cell(self.rows[r][c])
    }
    fn vector_cell(&self, r: usize, c: usize) -> tfp_rt::VectorCell<'_> {
        tfp_rt::VectorCell::Json(self.rows[r][c])
    }
}
enum Values<'a> {
    F64(&'a [u8]),
    F32(&'a [u8], bool),
    I32(&'a [u8]),
    U32(&'a [u8]),
    U64(&'a [u8]),
    Number(&'a [u8]),
    I64(&'a [u8]),
    Bool(&'a [u8]),
    Utf8(&'a str, &'a [u8]),
    Json(Vec<J>),
}
struct Column<'a> {
    values: Values<'a>,
    valid: Option<&'a [u8]>,
    present: Option<&'a [u8]>,
}
pub struct Columns<'a> {
    header: &'a [String],
    rows: usize,
    columns: Vec<Column<'a>>,
    map: Vec<Option<usize>>,
    /// SDK 0.13.1: every packet column's name, in packet order, kept only for a model with embedding columns (its
    /// absent-cell checks read the raw text and split columns by name, lib.rs `vector_absence`); empty otherwise.
    names: Vec<String>,
}
fn u32_at(b: &[u8], n: usize) -> usize {
    u32::from_le_bytes(b[n..n + 4].try_into().unwrap()) as usize
}
type Range = (usize, usize);
struct Descriptor<'a> {
    name: Cow<'a, str>,
    kind: &'static str,
    data: Range,
    valid: Option<Range>,
    present: Option<Range>,
    offsets: Option<Range>,
}
const KINDS: [&str; 11] = [
    "f64", "number", "f32", "js_f32", "i64", "u64", "i32", "u32", "bool", "utf8", "json",
];
fn kind(name: &str) -> Result<&'static str> {
    KINDS
        .iter()
        .copied()
        .find(|&k| k == name)
        .ok_or_else(|| err("invalid column kind"))
}
fn json_range(j: &J) -> Result<Range> {
    let a = j
        .as_array()
        .filter(|a| a.len() == 2)
        .ok_or_else(|| err("invalid column range"))?;
    let size = |v: &J| {
        v.as_u64()
            .and_then(|v| usize::try_from(v).ok())
            .ok_or_else(|| err("invalid column offset/length"))
    };
    Ok((size(&a[0])?, size(&a[1])?))
}
fn range<'a>((start, len): Range, data: &'a [u8]) -> Result<&'a [u8]> {
    data.get(
        start
            ..start
                .checked_add(len)
                .ok_or_else(|| err("column range overflow"))?,
    )
    .ok_or_else(|| err("column range outside packet"))
}
fn mask(d: Option<Range>, data: &[u8], rows: usize) -> Result<Option<&[u8]>> {
    d.map(|d| {
        let b = range(d, data)?;
        if b.len() != rows || b.iter().any(|&x| x > 1) {
            Err(err("invalid column mask"))
        } else {
            Ok(b)
        }
    })
    .transpose()
}
fn descriptors(header: &[u8], binary: bool) -> Result<(usize, Vec<Descriptor<'_>>)> {
    if binary {
        if header.len() < 8 {
            return Err(err("invalid binary column header"));
        }
        let rows = u32_at(header, 0);
        let count = u32_at(header, 4);
        if rows > MAX_ROWS
            || count > MAX_CELLS
            || rows.checked_mul(count).map_or(true, |n| n > MAX_CELLS)
            || count.checked_mul(32).map_or(true, |n| n > header.len() - 8)
        {
            return Err(err("column row/cell limit"));
        }
        let mut desc = Vec::with_capacity(count);
        let mut off = 8usize;
        for _ in 0..count {
            let fixed = header
                .get(
                    off..off
                        .checked_add(32)
                        .ok_or_else(|| err("column header overflow"))?,
                )
                .ok_or_else(|| err("truncated column descriptor"))?;
            let name_len = u32_at(fixed, 0);
            let flags = fixed[5];
            let k = KINDS
                .get(fixed[4].wrapping_sub(1) as usize)
                .copied()
                .ok_or_else(|| err("invalid binary column kind"))?;
            if flags & !3 != 0 || fixed[6] != 0 || fixed[7] != 0 {
                return Err(err("invalid column flags"));
            }
            let name_start = off + 32;
            off = name_start
                .checked_add(name_len)
                .filter(|&n| n <= header.len())
                .ok_or_else(|| err("invalid column name length"))?;
            let name = std::str::from_utf8(&header[name_start..off])
                .map_err(|_| err("invalid column name UTF-8"))?;
            let offsets = (u32_at(fixed, 16), u32_at(fixed, 20));
            let valid = u32_at(fixed, 24);
            let present = u32_at(fixed, 28);
            if (k != "utf8" && offsets != (0, 0))
                || (flags & 1 == 0 && valid != 0)
                || (flags & 2 == 0 && present != 0)
            {
                return Err(err("unexpected column range"));
            }
            desc.push(Descriptor {
                name: Cow::Borrowed(name),
                kind: k,
                data: (u32_at(fixed, 8), u32_at(fixed, 12)),
                offsets: (k == "utf8").then_some(offsets),
                valid: (flags & 1 != 0).then_some((valid, rows)),
                present: (flags & 2 != 0).then_some((present, rows)),
            });
        }
        if off != header.len() {
            return Err(err("trailing column header bytes"));
        }
        Ok((rows, desc))
    } else {
        let meta: J =
            serde_json::from_slice(header).map_err(|e| err(format!("column header: {e}")))?;
        let rows = meta["rows"]
            .as_u64()
            .filter(|&n| n <= MAX_ROWS as u64)
            .ok_or_else(|| err("invalid column row count"))? as usize;
        let items = meta["columns"]
            .as_array()
            .filter(|a| {
                a.len() <= MAX_CELLS && rows.checked_mul(a.len()).map_or(false, |n| n <= MAX_CELLS)
            })
            .ok_or_else(|| err("column cell limit"))?;
        let mut desc = Vec::with_capacity(items.len());
        for d in items {
            let optional = |key| d.get(key).map(json_range).transpose();
            desc.push(Descriptor {
                name: Cow::Owned(
                    d["name"]
                        .as_str()
                        .ok_or_else(|| err("column name must be string"))?
                        .to_owned(),
                ),
                kind: kind(
                    d["kind"]
                        .as_str()
                        .ok_or_else(|| err("invalid column kind"))?,
                )?,
                data: json_range(&d["data"])?,
                valid: optional("valid")?,
                present: optional("present")?,
                offsets: optional("offsets")?,
            });
        }
        Ok((rows, desc))
    }
}
/// What a reader that fills cells itself (request.rs) hands over instead of a packet: per column, the kind and
/// the ranges of its buffers in one data block laid out as a TPC2 payload is.
pub enum Typed {
    I64,
    F64,
    Bool,
    /// Text in `data`; `rows + 1` little-endian u32 offsets in the given range.
    Utf8(Range),
    /// A column of mixed scalars: the values a packet's `json` kind parses to.
    Json(Vec<J>),
}
pub struct TypedColumn {
    pub kind: Typed,
    pub data: Range,
    /// One byte per row, 0 for JSON null. Never set for `Typed::Json`.
    pub valid: Option<Range>,
}
impl<'a> Columns<'a> {
    /// One typed column per header column, in header order, every cell present: what `parse_with_vectors` builds
    /// from a TPC2 packet that names the whole header. The buffers come from this crate, so only their sizes and
    /// text are checked here; numbers must be finite and masks 0/1.
    pub fn from_typed(header: &'a [String], rows: usize, data: &'a [u8], typed: Vec<TypedColumn>) -> Result<Self> {
        if typed.len() != header.len() {
            return Err(err("typed column count"));
        }
        let mut columns = Vec::with_capacity(typed.len());
        for t in typed {
            let b = range(t.data, data)?;
            let valid = t.valid.map(|v| range(v, data)).transpose()?;
            if valid.map_or(false, |v| v.len() != rows) {
                return Err(err("typed column mask"));
            }
            let values = match t.kind {
                Typed::I64 if b.len() == rows * 8 => Values::I64(b),
                Typed::F64 if b.len() == rows * 8 => Values::F64(b),
                Typed::Bool if b.len() == rows => Values::Bool(b),
                Typed::Utf8(offsets) => {
                    let text = std::str::from_utf8(b).map_err(|_| err("invalid column UTF-8"))?;
                    let offsets = range(offsets, data)?;
                    if offsets.len() != (rows + 1) * 4 {
                        return Err(err("invalid string offsets"));
                    }
                    Values::Utf8(text, offsets)
                }
                Typed::Json(v) if v.len() == rows && valid.is_none() => Values::Json(v),
                _ => return Err(err("typed column length")),
            };
            columns.push(Column {
                values,
                valid,
                present: None,
            });
        }
        Ok(Self {
            header,
            rows,
            columns,
            map: (0..header.len()).map(Some).collect(),
            names: Vec::new(),
        })
    }
}
impl<'a> Columns<'a> {
    pub fn parse_with_vectors(packet: &'a [u8], header: &'a [String], unique: bool, vectors: &[&str]) -> Result<Self> {
        if packet.len() < 8
            || packet.len() > MAX_REQUEST_BYTES
            || !matches!(&packet[..4], b"TPC1" | b"TPC2")
        {
            return Err(err("invalid column packet/size"));
        }
        let end = 8usize
            .checked_add(u32_at(packet, 4))
            .filter(|&n| n <= packet.len())
            .ok_or_else(|| err("invalid column header length"))?;
        let (rows, desc) = descriptors(&packet[8..end], &packet[..4] == b"TPC2")?;
        let data = &packet[end..];
        // Reject aliases before decoding JSON columns: repeated ranges could amplify
        // a small packet into unbounded owned strings. Empty ranges may coincide.
        let mut ranges = Vec::new();
        for d in &desc {
            for value in [Some(d.data), d.valid, d.present, d.offsets]
                .into_iter()
                .flatten()
            {
                let b = range(value, data)?;
                if !b.is_empty() {
                    ranges.push((value.0, value.0 + b.len()));
                }
            }
        }
        ranges.sort_unstable();
        if ranges.windows(2).any(|w| w[0].1 > w[1].0) {
            return Err(err("overlapping column ranges"));
        }

        let mut columns = Vec::with_capacity(desc.len());
        // Only a header checked once at model load may bypass duplicate-name checks.
        let aligned = unique
            && desc.len() == header.len()
            && desc.iter().zip(header).all(|(d, h)| d.name.as_ref() == h);
        let mut names = (!aligned).then(|| std::collections::HashMap::with_capacity(desc.len()));
        let kept = if vectors.is_empty() { Vec::new() } else { desc.iter().map(|d| d.name.as_ref().to_owned()).collect() };
        for d in &desc {
            let name = d.name.as_ref();
            if let Some(names) = names.as_mut() {
                if names.insert(name, columns.len()).is_some() {
                    return Err(err("duplicate column name"));
                }
            }
            let valid = mask(d.valid, data, rows)?;
            let present = mask(d.present, data, rows)?;
            let b = range(d.data, data)?;
            let values = match Some(d.kind) {
                Some("f64" | "number") if b.len() == rows * 8 => {
                    for r in 0..rows {
                        if valid.map_or(true, |v| v[r] != 0)
                            && present.map_or(true, |v| v[r] != 0)
                            && !f64::from_le_bytes(b[r * 8..r * 8 + 8].try_into().unwrap())
                                .is_finite()
                        {
                            return Err(err("nonfinite column value"));
                        }
                    }
                    if d.kind == "number" {
                        Values::Number(b)
                    } else {
                        Values::F64(b)
                    }
                }
                Some("f32" | "js_f32") if b.len() == rows * 4 => {
                    for r in 0..rows {
                        if valid.map_or(true, |m| m[r] != 0)
                            && present.map_or(true, |m| m[r] != 0)
                            && !f32::from_le_bytes(b[r * 4..r * 4 + 4].try_into().unwrap())
                                .is_finite()
                        {
                            return Err(err("nonfinite column value"));
                        }
                    }
                    Values::F32(b, d.kind == "js_f32")
                }
                Some("i32") if b.len() == rows * 4 => Values::I32(b),
                Some("u32") if b.len() == rows * 4 => Values::U32(b),
                Some("u64") if b.len() == rows * 8 => Values::U64(b),
                Some("i64") if b.len() == rows * 8 => Values::I64(b),
                Some("bool") if b.len() == rows && b.iter().all(|&v| v <= 1) => Values::Bool(b),
                Some("utf8") => {
                    let text = std::str::from_utf8(b).map_err(|_| err("invalid column UTF-8"))?;
                    let offsets = range(
                        d.offsets.ok_or_else(|| err("missing string offsets"))?,
                        data,
                    )?;
                    if offsets.len() != (rows + 1) * 4
                        || u32_at(offsets, 0) != 0
                        || u32_at(offsets, rows * 4) != b.len()
                    {
                        return Err(err("invalid string offsets"));
                    }
                    for r in 0..rows {
                        let a = u32_at(offsets, r * 4);
                        let z = u32_at(offsets, (r + 1) * 4);
                        if a > z || !text.is_char_boundary(a) || !text.is_char_boundary(z) {
                            return Err(err("invalid string boundaries"));
                        }
                    }
                    Values::Utf8(text, offsets)
                }
                Some("json") => {
                    let v: Vec<J> = serde_json::from_slice(b)
                        .map_err(|e| err(format!("column values: {e}")))?;
                    if v.len() != rows || v.iter().any(|x| x.is_object() || (x.is_array() && !vectors.contains(&name))) {
                        return Err(err("invalid scalar column"));
                    }
                    Values::Json(v)
                }
                _ => return Err(err("invalid column kind/length")),
            };
            columns.push(Column {
                values,
                valid,
                present,
            });
        }
        let map = if let Some(names) = names {
            header
                .iter()
                .map(|h| names.get(h.as_str()).copied())
                .collect()
        } else {
            (0..header.len()).map(Some).collect()
        };
        Ok(Self {
            header,
            rows,
            columns,
            map,
            names: kept,
        })
    }
    pub fn absent_columns(&self) -> std::collections::BTreeSet<String> {
        if self.rows == 0 {
            return Default::default();
        }
        self.header
            .iter()
            .zip(&self.map)
            .filter_map(|(name, mapped)| {
                let absent = mapped.map_or(true, |i| {
                    self.columns[i]
                        .present
                        .map_or(false, |mask| mask.contains(&0))
                });
                absent.then(|| name.clone())
            })
            .collect()
    }
    pub fn present(&self, r: usize, c: usize) -> bool {
        self.map[c].map_or(false, |i| {
            self.columns[i].present.map_or(true, |mask| mask[r] != 0)
        })
    }
}
impl Named for Columns<'_> {
    type Col = usize;
    fn column(&self, name: &str) -> Option<usize> {
        self.names.iter().position(|n| n == name)
    }
    fn sent(&self, &i: &usize, r: usize) -> Option<bool> {
        let col = &self.columns[i];
        if col.present.map_or(false, |v| v[r] == 0) {
            return None;
        }
        Some(
            col.valid.map_or(true, |v| v[r] != 0)
                && match &col.values {
                    Values::Utf8(s, o) => !tfp_rt::text::py_strip(&s[u32_at(o, r * 4)..u32_at(o, (r + 1) * 4)]).is_empty(),
                    Values::Json(v) => match &v[r] {
                        J::Null => false,
                        J::String(s) => !tfp_rt::text::py_strip(s).is_empty(),
                        _ => true,
                    },
                    // numbers are finite (checked at parse) and booleans are values
                    _ => true,
                },
        )
    }
    fn missing_vector(&self, &i: &usize, r: usize) -> bool {
        let col = &self.columns[i];
        col.present.map_or(false, |v| v[r] == 0)
            || col.valid.map_or(false, |v| v[r] == 0)
            || match &col.values {
                Values::Utf8(_, o) => u32_at(o, r * 4) == u32_at(o, (r + 1) * 4),
                Values::Json(v) => matches!(&v[r], J::Null) || matches!(&v[r], J::String(s) if s.is_empty()),
                _ => false,
            }
    }
}
impl RowSource for Columns<'_> {
    fn header(&self) -> &[String] {
        self.header
    }
    fn n_rows(&self) -> usize {
        self.rows
    }
    fn vector_cell(&self, r: usize, c: usize) -> tfp_rt::VectorCell<'_> {
        let Some(i) = self.map[c] else { return tfp_rt::VectorCell::Absent; };
        let col = &self.columns[i];
        if col.present.map_or(false, |v| v[r] == 0) { return tfp_rt::VectorCell::Absent; }
        if col.valid.map_or(false, |v| v[r] == 0) { return tfp_rt::VectorCell::Scalar(Cell::Missing); }
        match &col.values {
            Values::Json(values) => tfp_rt::VectorCell::Json(&values[r]),
            _ => tfp_rt::VectorCell::Scalar(self.cell(r, c)),
        }
    }
    fn cell(&self, r: usize, c: usize) -> Cell<'_> {
        let Some(i) = self.map[c] else {
            return Cell::Missing;
        };
        let col = &self.columns[i];
        if col.valid.map_or(false, |v| v[r] == 0) || col.present.map_or(false, |v| v[r] == 0) {
            return Cell::Missing;
        }
        match &col.values {
            Values::F64(b) => {
                Cell::Num(f64::from_le_bytes(b[r * 8..r * 8 + 8].try_into().unwrap()))
            }
            Values::F32(b, js) => {
                let x = f32::from_le_bytes(b[r * 4..r * 4 + 4].try_into().unwrap()) as f64;
                if *js && x.fract() == 0.0 && x.abs() <= 9007199254740991.0 {
                    Cell::Int(x as i64)
                } else {
                    Cell::Num(x)
                }
            }
            Values::I32(b) => {
                Cell::Int(i32::from_le_bytes(b[r * 4..r * 4 + 4].try_into().unwrap()) as i64)
            }
            Values::U32(b) => {
                Cell::Int(u32::from_le_bytes(b[r * 4..r * 4 + 4].try_into().unwrap()) as i64)
            }
            Values::U64(b) => {
                let x = u64::from_le_bytes(b[r * 8..r * 8 + 8].try_into().unwrap());
                if x <= i64::MAX as u64 {
                    Cell::Int(x as i64)
                } else {
                    Cell::Num(x as f64)
                }
            }
            Values::Number(b) => {
                let x = f64::from_le_bytes(b[r * 8..r * 8 + 8].try_into().unwrap());
                if x.fract() == 0.0 && x.abs() <= 9007199254740991.0 {
                    Cell::Int(x as i64)
                } else {
                    Cell::Num(x)
                }
            }
            Values::I64(b) => {
                Cell::Int(i64::from_le_bytes(b[r * 8..r * 8 + 8].try_into().unwrap()))
            }
            Values::Bool(b) => Cell::Bool(b[r] != 0),
            Values::Utf8(s, o) => Cell::Str(&s[u32_at(o, r * 4)..u32_at(o, (r + 1) * 4)]),
            Values::Json(v) => cell(&v[r]),
        }
    }
}
