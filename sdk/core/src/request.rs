//! A hosted prediction request read once, from its text into typed columns (`tfp_predict_request`).
//!
//! A hosting service receives `{"records":[{row},...]}` (or the public `{"model":"..","input":[{row},...]|{row}}`),
//! and before this reader it parsed that text to find the rows, parsed each row to validate and pack it into a TPC2
//! column packet, and the SDK then decoded the packet. This reader does the three in one pass and hands
//! `columns::Columns::from_typed` the buffers a packet would have carried.
//!
//! It only ever answers the plain case, and says "not handled" (`Skip`) for everything else, so that the caller
//! runs its existing path and every refusal stays that path's. Handled: flat rows whose keys are exactly the model
//! header (any order, each once), with `null`, booleans, escape-free strings, integers of at most 18 digits and other
//! numbers within f64 range. The cells are the ones the packet path produces for the same rows:
//!   - an integer token of at most 18 digits is `Int`; `-0` and every token with a fraction or exponent is `Num`,
//!     correctly rounded (the value `str::parse::<f64>` returns, which is also serde_json's with `float_roundtrip`);
//!   - an escape-free string is `Str`, `true`/`false` are `Bool`, `null` is present but missing;
//!   - a column mixing those classes is `Typed::Json` with the values a packet's `json` kind would parse to.
//! Not handled, among others: escapes in keys or strings, nesting, integers of more than 18 digits, numbers above
//! 1e308 in magnitude, unknown, missing or repeated keys, any top-level member besides `records`/`model`/`input`.
//!
//! No `unsafe`, no SIMD and no target-specific code: every read is a checked slice access, so the same source
//! builds for every SDK target.
use crate::columns::{Typed, TypedColumn};
use crate::json_rows::Index;
use crate::MAX_REQUEST_BYTES;
use serde_json::Value as J;

/// Why a request is left to the caller's existing path. Only the fact reaches the C ABI; the reason is for tests.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Skip {
    /// Not the JSON this reader accepts: malformed, truncated, trailing data, a control character in a string.
    Syntax,
    /// Well-formed so far, but not a request shape handled here (members, empty or non-object rows).
    Shape,
    /// The public body's `model` is not the plain string the caller named.
    Model,
    /// A key outside the model header, or an escaped key.
    Key,
    Duplicate,
    /// A row without one of the header columns.
    Missing,
    Nested,
    /// A string with a backslash escape.
    Escape,
    Utf8,
    /// An integer of more than 18 digits, or a number outside the range the packet path sends as f64.
    Number,
    /// Over the byte, row or cell bounds.
    Bounds,
}

// Cell classes. Zero is "not set in this row yet".
const UNSET: u8 = 0;
const NULL: u8 = 1;
const BOOL: u8 = 2;
const INT: u8 = 3;
const FLOAT: u8 = 4;
/// val: start << 32 | length of the string's contents in the request.
const STR: u8 = 5;

/// The request's cells, row-major, as read.
pub struct Cells {
    pub rows: usize,
    class: Vec<u8>,
    val: Vec<u64>,
    /// Per column: 1 << class for every class it holds.
    seen: Vec<u8>,
}

/// The typed buffers of a request: `data` is laid out like a TPC2 payload, `columns` index into it.
pub struct Buffers {
    pub rows: usize,
    pub data: Vec<u8>,
    pub columns: Vec<TypedColumn>,
}

/// Whether a header can be matched against request text byte for byte: a name holding a quote, a backslash or a
/// control character can only be written with an escape, which this reader never accepts.
pub fn plain_header(header: &[String]) -> bool {
    !header.is_empty()
        && header
            .iter()
            .all(|h| !h.bytes().any(|c| c == b'"' || c == b'\\' || c < 0x20))
}

struct Reader<'a> {
    b: &'a [u8],
    i: usize,
}
impl<'a> Reader<'a> {
    /// The byte at the cursor; 0 past the end (0 is never valid outside a string, and refused inside one).
    #[inline(always)]
    fn peek(&self) -> u8 {
        self.b.get(self.i).copied().unwrap_or(0)
    }
    #[inline(always)]
    fn ws(&mut self) {
        while matches!(self.b.get(self.i), Some(b' ' | b'\n' | b'\r' | b'\t')) {
            self.i += 1;
        }
    }
    #[inline(always)]
    fn starts(&self, w: &[u8]) -> bool {
        self.b.get(self.i..).map_or(false, |rest| rest.starts_with(w))
    }
    #[inline(always)]
    fn literal(&mut self, w: &[u8]) -> Result<(), Skip> {
        if self.starts(w) {
            self.i += w.len();
            Ok(())
        } else {
            Err(Skip::Syntax)
        }
    }
    #[inline(always)]
    fn colon(&mut self) -> Result<(), Skip> {
        self.ws();
        if self.peek() != b':' {
            return Err(Skip::Syntax);
        }
        self.i += 1;
        self.ws();
        Ok(())
    }
    /// A string at the cursor (on its opening quote) without escapes: its contents.
    #[inline(always)]
    fn plain_string(&mut self, escape: Skip) -> Result<&'a str, Skip> {
        let b: &'a [u8] = self.b;
        let rest = b.get(self.i + 1..).ok_or(Skip::Syntax)?;
        let n = rest
            .iter()
            .position(|&c| c == b'"' || c == b'\\' || c < 0x20)
            .ok_or(Skip::Syntax)?;
        if rest[n] != b'"' {
            return Err(if rest[n] == b'\\' { escape } else { Skip::Syntax });
        }
        let text = std::str::from_utf8(&rest[..n]).map_err(|_| Skip::Utf8)?;
        self.i += n + 2;
        Ok(text)
    }
    /// A number at the cursor (on '-' or a digit): its class and bits. The caller checks what follows the token.
    #[inline(always)]
    fn number(&mut self) -> Result<(u8, u64), Skip> {
        let b = self.b;
        let neg = b[self.i] == b'-';
        let start = self.i + neg as usize;
        let mut i = start;
        // Significant digits (leading zeros skipped) and their count; exact while there are at most 19.
        let (mut m, mut digits) = (0u64, 0u32);
        match b.get(i) {
            Some(b'0') => i += 1,
            Some(b'1'..=b'9') => {
                while let Some(&c) = b.get(i).filter(|c| c.is_ascii_digit()) {
                    if digits < 19 {
                        m = m * 10 + (c - b'0') as u64;
                    }
                    digits += 1;
                    i += 1;
                }
            }
            _ => return Err(Skip::Syntax),
        }
        let integer_digits = i - start;
        let mut exp = 0i64;
        let mut float = false;
        if b.get(i) == Some(&b'.') {
            float = true;
            i += 1;
            let fraction = i;
            while let Some(&c) = b.get(i).filter(|c| c.is_ascii_digit()) {
                if m != 0 || c != b'0' {
                    if digits < 19 {
                        m = m * 10 + (c - b'0') as u64;
                    }
                    digits += 1;
                }
                exp -= 1;
                i += 1;
            }
            if i == fraction {
                return Err(Skip::Syntax);
            }
        }
        if matches!(b.get(i), Some(b'e' | b'E')) {
            float = true;
            i += 1;
            let negative = b.get(i) == Some(&b'-');
            if matches!(b.get(i), Some(b'+' | b'-')) {
                i += 1;
            }
            let first = i;
            let mut e = 0i64;
            while let Some(&c) = b.get(i).filter(|c| c.is_ascii_digit()) {
                if e < 100_000 {
                    e = e * 10 + (c - b'0') as i64;
                }
                i += 1;
            }
            if i == first {
                return Err(Skip::Syntax);
            }
            exp += if negative { -e } else { e };
        }
        self.i = i;
        if !float {
            // 18 digits always fit i64. Longer integers reach the SDK as raw JSON tokens on the packet path.
            if integer_digits > 18 {
                return Err(Skip::Number);
            }
            if neg && m == 0 {
                return Ok((FLOAT, (-0.0f64).to_bits()));
            }
            let v = if neg { -(m as i64) } else { m as i64 };
            return Ok((INT, v as u64));
        }
        let sign = (neg as u64) << 63;
        // Digits that are exact in `m` (at most 19) and in f64 (up to 2^53) and a power of ten up to 22 are both
        // exact, so one multiplication or division is the correctly rounded value (Clinger). Everything else is
        // str::parse's.
        if digits <= 19 && m <= 1 << 53 && (m == 0 || (-22..=22).contains(&exp)) {
            let f = if m == 0 {
                0.0
            } else if exp >= 0 {
                m as f64 * POW10[exp as usize]
            } else {
                m as f64 / POW10[(-exp) as usize]
            };
            return Ok((FLOAT, f.to_bits() | sign));
        }
        let f = std::str::from_utf8(&b[start..i])
            .ok()
            .and_then(|t| t.parse::<f64>().ok())
            .ok_or(Skip::Number)?;
        // Above 1e308 the packet path sends the rows as JSON instead; infinities are refused there.
        if !f.is_finite() || f > 1e308 {
            return Err(Skip::Number);
        }
        Ok((FLOAT, f.to_bits() | sign))
    }
}

/// What the hosting gateway wraps a public body's `input` in: a row list, and a single row.
const WIRE_ROWS: &str = "{\"records\":}";
const WIRE_ROW: &str = "{\"records\":[]}";

const POW10: [f64; 23] = [
    1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18, 1e19,
    1e20, 1e21, 1e22,
];

struct Scan<'s> {
    header: &'s [String],
    index: &'s Index,
    /// The column each key position named in the last row read; the next row is expected to repeat it.
    order: &'s mut Vec<u32>,
    row_limit: usize,
    cells: Cells,
}
impl Scan<'_> {
    /// `[ {row}, ... ]` at the cursor (on '['): the number of rows.
    fn rows(&mut self, r: &mut Reader) -> Result<usize, Skip> {
        r.i += 1;
        r.ws();
        if r.peek() == b']' {
            return Err(Skip::Shape);
        }
        let mut n = 0;
        loop {
            if r.peek() != b'{' {
                return Err(Skip::Shape);
            }
            self.row(r, n)?;
            n += 1;
            r.ws();
            match r.peek() {
                b',' => {
                    r.i += 1;
                    r.ws();
                }
                b']' => {
                    r.i += 1;
                    return Ok(n);
                }
                _ => return Err(Skip::Syntax),
            }
        }
    }
    /// One flat row at the cursor (on '{'), stored as row `n`.
    fn row(&mut self, r: &mut Reader, n: usize) -> Result<(), Skip> {
        if n >= self.row_limit {
            return Err(Skip::Bounds);
        }
        let width = self.header.len();
        let base = n * width;
        if n == 1 {
            // Rows are about the size of the first one: room for the rest in one allocation.
            let more = ((r.b.len() - r.i) / r.i.max(1) + 1).min(self.row_limit) * width;
            self.cells.class.reserve(more);
            self.cells.val.reserve(more);
        }
        self.cells.class.resize(base + width, UNSET);
        self.cells.val.resize(base + width, 0);
        let class = &mut self.cells.class[base..];
        let val = &mut self.cells.val[base..];
        r.i += 1;
        r.ws();
        for k in 0..width {
            // The key: the one this position had in the last row, else looked up.
            let guess = self.order[k] as usize;
            let name = self.header[guess].as_bytes();
            let end = r.i + 1 + name.len();
            let column = if r.peek() == b'"' && r.b.get(end) == Some(&b'"') && &r.b[r.i + 1..end] == name {
                r.i = end + 1;
                guess
            } else {
                match r.peek() {
                    b'"' => {}
                    b'}' => return Err(Skip::Missing),
                    _ => return Err(Skip::Syntax),
                }
                let key = r.plain_string(Skip::Key)?;
                let column = *self.index.get(key).ok_or(Skip::Key)?;
                self.order[k] = column as u32;
                column
            };
            r.colon()?;
            let (cell, bits) = match r.peek() {
                b'"' => {
                    let start = r.i + 1;
                    let text = r.plain_string(Skip::Escape)?;
                    (STR, (start as u64) << 32 | text.len() as u64)
                }
                b'-' | b'0'..=b'9' => r.number()?,
                b'n' => r.literal(b"null").map(|()| (NULL, 0))?,
                b't' => r.literal(b"true").map(|()| (BOOL, 1))?,
                b'f' => r.literal(b"false").map(|()| (BOOL, 0))?,
                b'[' | b'{' => return Err(Skip::Nested),
                _ => return Err(Skip::Syntax),
            };
            if class[column] != UNSET {
                return Err(Skip::Duplicate);
            }
            class[column] = cell;
            val[column] = bits;
            self.cells.seen[column] |= 1 << cell;
            r.ws();
            match r.peek() {
                b',' if k + 1 < width => {
                    r.i += 1;
                    r.ws();
                }
                // More keys than columns: one of them is unknown or repeated.
                b',' => return Err(Skip::Key),
                b'}' if k + 1 == width => {
                    r.i += 1;
                    return Ok(());
                }
                b'}' => return Err(Skip::Missing),
                _ => return Err(Skip::Syntax),
            }
        }
        // Only a header without columns gets here, and `plain_header` refuses it.
        Err(Skip::Shape)
    }
}

/// Reads a request body into cells, or says why the caller's existing path must take it.
/// `model_id`: what a public body's `model` member must equal. `row_limit`: the most rows accepted.
pub fn read(
    body: &[u8],
    header: &[String],
    index: &Index,
    order: &mut Vec<u32>,
    model_id: Option<&[u8]>,
    row_limit: usize,
) -> Result<Cells, Skip> {
    if body.len() > MAX_REQUEST_BYTES {
        return Err(Skip::Bounds);
    }
    let width = header.len();
    if order.len() != width {
        order.clear();
        order.extend(0..width as u32);
    }
    let mut scan = Scan {
        header,
        index,
        order,
        row_limit,
        cells: Cells {
            rows: 0,
            class: Vec::new(),
            val: Vec::new(),
            seen: vec![0; width],
        },
    };
    let mut r = Reader { b: body, i: 0 };
    r.ws();
    if r.peek() != b'{' {
        return Err(Skip::Shape);
    }
    r.i += 1;
    r.ws();
    let mut rows = None;
    if r.starts(b"\"records\"") {
        // The resident pool's wire body: `records` is its only member.
        r.i += 9;
        r.colon()?;
        if r.peek() != b'[' {
            return Err(Skip::Shape);
        }
        rows = Some(scan.rows(&mut r)?);
        r.ws();
        if r.peek() == b',' {
            return Err(Skip::Shape);
        }
    } else {
        // The public body: `model` and `input`, each at most once, in either order.
        let mut model = false;
        loop {
            if r.peek() != b'"' {
                return Err(Skip::Shape);
            }
            let key = r.plain_string(Skip::Shape)?;
            r.colon()?;
            match key {
                "model" if !model && r.peek() == b'"' => {
                    model = true;
                    if Some(r.plain_string(Skip::Model)?.as_bytes()) != model_id {
                        return Err(Skip::Model);
                    }
                }
                "model" => return Err(Skip::Model),
                "input" if rows.is_none() => {
                    let start = r.i;
                    // The hosting gateway rewrites the input as the wire body and bounds that text.
                    let wrapper = match r.peek() {
                        b'[' => {
                            rows = Some(scan.rows(&mut r)?);
                            WIRE_ROWS.len()
                        }
                        b'{' => {
                            scan.row(&mut r, 0)?;
                            rows = Some(1);
                            WIRE_ROW.len()
                        }
                        _ => return Err(Skip::Shape),
                    };
                    if r.i - start + wrapper > MAX_REQUEST_BYTES {
                        return Err(Skip::Bounds);
                    }
                }
                _ => return Err(Skip::Shape),
            }
            r.ws();
            match r.peek() {
                b',' => {
                    r.i += 1;
                    r.ws();
                }
                b'}' => break,
                _ => return Err(Skip::Syntax),
            }
        }
    }
    if r.peek() != b'}' {
        return Err(Skip::Syntax);
    }
    r.i += 1;
    r.ws();
    if r.i != body.len() {
        return Err(Skip::Syntax);
    }
    scan.cells.rows = rows.ok_or(Skip::Shape)?;
    Ok(scan.cells)
}

impl Cells {
    /// The cells as typed columns: per column the kind a packet would carry for these classes.
    pub fn buffers(&self, body: &[u8]) -> Buffers {
        let rows = self.rows;
        let width = self.seen.len();
        let mut data = Vec::with_capacity(8 * rows * width);
        let mut columns = Vec::with_capacity(width);
        for (c, &seen) in self.seen.iter().enumerate() {
            let cells = || (0..rows).map(move |r| r * width + c);
            let start = data.len();
            let mut end = None;
            let kind = match seen & !(1 << NULL) {
                // A column of nulls only is a bool column whose every cell is masked, as in a packet.
                0 => {
                    data.resize(start + rows, 0);
                    Typed::Bool
                }
                x if x == 1 << BOOL => {
                    data.extend(cells().map(|i| (self.val[i] != 0) as u8));
                    Typed::Bool
                }
                x if x == 1 << INT || x == 1 << FLOAT => {
                    data.resize(start + 8 * rows, 0);
                    for (to, from) in data[start..].chunks_exact_mut(8).zip(self.val[c..].iter().step_by(width)) {
                        to.copy_from_slice(&from.to_le_bytes());
                    }
                    if x == 1 << INT {
                        Typed::I64
                    } else {
                        Typed::F64
                    }
                }
                x if x == 1 << STR => {
                    for i in cells().filter(|&i| self.class[i] == STR) {
                        data.extend_from_slice(text(body, self.val[i]));
                    }
                    let text_end = data.len();
                    end = Some(text_end);
                    let mut offset = 0u32;
                    data.extend_from_slice(&offset.to_le_bytes());
                    for i in cells() {
                        if self.class[i] == STR {
                            offset += self.val[i] as u32;
                        }
                        data.extend_from_slice(&offset.to_le_bytes());
                    }
                    Typed::Utf8((text_end, data.len() - text_end))
                }
                _ => Typed::Json(
                    cells()
                        .map(|i| match self.class[i] {
                            BOOL => J::Bool(self.val[i] != 0),
                            INT => J::from(self.val[i] as i64),
                            // Finite by construction; a float token stays a float (never an integer Value).
                            FLOAT => serde_json::Number::from_f64(f64::from_bits(self.val[i])).map_or(J::Null, J::Number),
                            STR => J::String(String::from_utf8_lossy(text(body, self.val[i])).into_owned()),
                            _ => J::Null,
                        })
                        .collect(),
                ),
            };
            let data_range = (start, end.unwrap_or(data.len()) - start);
            // A mixed column carries its nulls as values, like a packet's `json` kind.
            let valid = (!matches!(kind, Typed::Json(_)) && seen & (1 << NULL) != 0).then(|| {
                let start = data.len();
                data.extend(cells().map(|i| (self.class[i] != NULL) as u8));
                (start, rows)
            });
            columns.push(TypedColumn {
                kind,
                data: data_range,
                valid,
            });
        }
        Buffers { rows, data, columns }
    }
}

/// A string cell's contents in the request.
fn text(body: &[u8], span: u64) -> &[u8] {
    let start = (span >> 32) as usize;
    &body[start..start + (span & 0xffff_ffff) as usize]
}

#[cfg(test)]
#[path = "../tests/support/go_packer.rs"]
mod go_packer;

#[cfg(test)]
mod tests {
    use super::go_packer::{self, Packed};
    use super::*;
    use crate::columns::Columns;
    use tfp_rt::{text::Cell, RowSource};

    fn names(header: &[&str]) -> Vec<String> {
        header.iter().map(|s| s.to_string()).collect()
    }
    fn describe(c: Cell) -> String {
        match c {
            Cell::Missing => "missing".into(),
            Cell::Bool(b) => format!("bool {b}"),
            Cell::Int(i) => format!("int {i}"),
            Cell::Num(f) => format!("num {:016x}", f.to_bits()),
            Cell::Str(s) => format!("str {s:?}"),
        }
    }
    /// Rows, then every cell with its presence, then the absent columns: all that prediction reads from an input.
    fn cells(records: &Columns, header: &[String]) -> Vec<String> {
        let mut out = vec![format!("rows {}", records.n_rows())];
        for r in 0..records.n_rows() {
            for c in 0..header.len() {
                out.push(format!("{} {}", records.present(r, c), describe(records.cell(r, c))));
            }
        }
        out.push(format!("absent {:?}", records.absent_columns()));
        out
    }
    fn fast(body: &[u8], header: &[String], model_id: Option<&[u8]>, max_rows: usize) -> Result<Vec<String>, Skip> {
        assert!(plain_header(header));
        let index = crate::json_rows::index(header);
        let mut order = Vec::new();
        let limit = if max_rows == 0 { crate::MAX_ROWS } else { max_rows };
        let read = read(body, header, &index, &mut order, model_id, limit.min(crate::MAX_CELLS / header.len()))?;
        let buffers = read.buffers(body);
        let records = Columns::from_typed(header, buffers.rows, &buffers.data, buffers.columns).unwrap();
        Ok(cells(&records, header))
    }
    /// The cells `tfp_predict_columns` reads from the packet the hosting service builds today, when it builds one.
    fn packet_cells(body: &[u8], header: &[String], model_id: &str) -> Option<Vec<String>> {
        let records = go_packer::records(body, model_id)?;
        let Packed::Packet(packet) = go_packer::pack(header, &records) else {
            return None;
        };
        // A packet the SDK refuses (an escape it cannot decode in a raw token) is never what a handled request reads as.
        Some(match Columns::parse_with_vectors(&packet, header, true, &[]) {
            Ok(records) => cells(&records, header),
            Err(e) => vec![format!("refused: {}", e.0)],
        })
    }
    /// A handled request reads exactly as its packet does; `handled` says whether it must be handled at all.
    fn same(body: &str, header: &[String], handled: Option<bool>) -> bool {
        let got = fast(body.as_bytes(), header, Some(b"m1"), go_packer::MAX_RECORDS);
        let want = packet_cells(body.as_bytes(), header, "m1");
        if let Ok(got) = &got {
            assert_eq!(Some(got), want.as_ref(), "request {body:?}");
        }
        if let Some(handled) = handled {
            assert_eq!(got.is_ok(), handled, "request {body:?}: {:?}", got.as_ref().err());
        }
        got.is_ok()
    }
    fn skip(body: &str, header: &[&str]) -> Skip {
        let header = names(header);
        assert!(!same(body, &header, Some(false)));
        fast(body.as_bytes(), &header, Some(b"m1"), go_packer::MAX_RECORDS).unwrap_err()
    }

    #[test]
    fn handled_requests_read_as_their_packets() {
        let h = names(&["a", "b", "c d", "é", "a_rather_long_column_name_over_sixteen_bytes"]);
        let row = |a: &str, b: &str, c: &str, d: &str, e: &str| {
            format!(r#"{{"a":{a},"b":{b},"c d":{c},"é":{d},"a_rather_long_column_name_over_sixteen_bytes":{e}}}"#)
        };
        let rows = [
            row("1", "\"x\"", "null", "true", "0.5"),
            row("-7", "\"\"", "2.5e3", "false", "-0"),
            row("0", "\"é ü\"", "null", "null", "123456789012345678"),
            row("-0", "null", "1E-7", "true", "-123456789012345678"),
            // The first column now mixes integers, a float, text and a boolean: a `json` kind column in a packet.
            row("1.0", "\"y\"", "null", "false", "1e22"),
            row("\"text\"", "\"z\"", "null", "false", "17.25"),
            row("true", "\"z\"", "null", "false", "0.000001"),
        ];
        for n in 1..=rows.len() {
            let list = rows[..n].join(",");
            same(&format!("{{\"records\":[{list}]}}"), &h, Some(true));
            same(&format!("{{\"model\":\"m1\",\"input\":[{list}]}}"), &h, Some(true));
            same(&format!("{{\"input\":[{list}],\"model\":\"m1\"}}"), &h, Some(true));
            same(&format!("{{\"input\":[{list}]}}"), &h, Some(true));
            same(&format!(" {{ \"records\" :\t[ {} ]\r\n}} \n", rows[..n].join(" ,\n ")), &h, Some(true));
        }
        same(&format!("{{\"input\":{}}}", rows[0]), &h, Some(true));
        same(&format!("{{\"model\":\"m1\",\"input\":{}}}", rows[1]), &h, Some(true));
        // Keys in another order, and an order that changes from row to row.
        let turned = r#"{"é":1,"a_rather_long_column_name_over_sixteen_bytes":2,"b":"q","a":4,"c d":5}"#;
        same(&format!("{{\"records\":[{turned},{},{turned},{turned}]}}", rows[0]), &h, Some(true));
        same(r#"{"records":[{ "a" : 1 , "b" : "x" , "c d" : null , "é" : true , "a_rather_long_column_name_over_sixteen_bytes" : 2 }]}"#, &h, Some(true));
    }

    #[test]
    fn everything_else_is_left_to_the_existing_path() {
        let h = ["a", "b"];
        for (body, why) in [
            // JSON that is malformed, truncated or followed by more.
            (r#"{"records":[{"a":1,"b":2}]"#, Skip::Syntax),
            (r#"{"records":[{"a":1,"b":2}]} x"#, Skip::Syntax),
            (r#"{"records":[{"a":1,"b":2}]}{}"#, Skip::Syntax),
            (r#"{"records":[{"a":1,"b":2},]}"#, Skip::Shape),
            (r#"{"records":[{"a":1,"b":2,}]}"#, Skip::Key),
            (r#"{"records":[{"a":1 "b":2}]}"#, Skip::Syntax),
            (r#"{"records":[{"a" 1,"b":2}]}"#, Skip::Syntax),
            (r#"{"records":[{"a":01,"b":2}]}"#, Skip::Syntax),
            (r#"{"records":[{"a":1.,"b":2}]}"#, Skip::Syntax),
            (r#"{"records":[{"a":.5,"b":2}]}"#, Skip::Syntax),
            (r#"{"records":[{"a":+1,"b":2}]}"#, Skip::Syntax),
            (r#"{"records":[{"a":1e,"b":2}]}"#, Skip::Syntax),
            (r#"{"records":[{"a":-,"b":2}]}"#, Skip::Syntax),
            (r#"{"records":[{"a":NaN,"b":2}]}"#, Skip::Syntax),
            (r#"{"records":[{"a":nul,"b":2}]}"#, Skip::Syntax),
            (r#"{"records":[{"a":truex,"b":2}]}"#, Skip::Syntax),
            (r#"{"records":[{"a":"x,"b":2}]}"#, Skip::Syntax),
            ("{\"records\":[{\"a\":\"x\ny\",\"b\":2}]}", Skip::Syntax),
            ("", Skip::Shape),
            ("  ", Skip::Shape),
            // Other shapes.
            ("null", Skip::Shape),
            (r#"[{"a":1,"b":2}]"#, Skip::Shape),
            (r#"{}"#, Skip::Shape),
            (r#"{"records":[]}"#, Skip::Shape),
            (r#"{"records":{"a":1,"b":2}}"#, Skip::Shape),
            (r#"{"records":[1]}"#, Skip::Shape),
            (r#"{"records":[null]}"#, Skip::Shape),
            (r#"{"records":[[{"a":1,"b":2}]]}"#, Skip::Shape),
            (r#"{"records":[{"a":1,"b":2}],"records":[{"a":1,"b":2}]}"#, Skip::Shape),
            (r#"{"records":[{"a":1,"b":2}],"metadata":{}}"#, Skip::Shape),
            (r#"{"input":[{"a":1,"b":2}],"metadata":{"k":"v"}}"#, Skip::Shape),
            (r#"{"metadata":{},"input":[{"a":1,"b":2}]}"#, Skip::Shape),
            (r#"{"input":[{"a":1,"b":2}],"input":[{"a":1,"b":2}]}"#, Skip::Shape),
            (r#"{"input":[{"a":1,"b":2}],"records":[{"a":1,"b":2}]}"#, Skip::Shape),
            (r#"{"input":[{"a":1,"b":2}],"extra":1}"#, Skip::Shape),
            (r#"{"inp\u0075t":[{"a":1,"b":2}]}"#, Skip::Shape),
            (r#"{"input":null}"#, Skip::Shape),
            (r#"{"input":"rows"}"#, Skip::Shape),
            (r#"{"model":"m1"}"#, Skip::Shape),
            // Source-relations input is nested.
            (r#"{"input":{"sources":{"t":[{"a":1,"b":2}]}}}"#, Skip::Key),
            // The model named is not the caller's, or not a plain string.
            (r#"{"model":"m2","input":[{"a":1,"b":2}]}"#, Skip::Model),
            (r#"{"model":"","input":[{"a":1,"b":2}]}"#, Skip::Model),
            (r#"{"model":"m\u0031","input":[{"a":1,"b":2}]}"#, Skip::Model),
            (r#"{"model":7,"input":[{"a":1,"b":2}]}"#, Skip::Model),
            (r#"{"model":"m1","model":"m1","input":[{"a":1,"b":2}]}"#, Skip::Model),
            // Keys: unknown, missing, repeated, escaped.
            (r#"{"records":[{"a":1,"b":2,"c":3}]}"#, Skip::Key),
            (r#"{"records":[{"a":1,"c":3}]}"#, Skip::Key),
            (r#"{"records":[{"a":1}]}"#, Skip::Missing),
            (r#"{"records":[{}]}"#, Skip::Missing),
            (r#"{"records":[{"a":1,"b":2},{"b":2}]}"#, Skip::Missing),
            (r#"{"records":[{"a":1,"a":2}]}"#, Skip::Duplicate),
            (r#"{"records":[{"a":1,"b":2,"a":3}]}"#, Skip::Key),
            (r#"{"records":[{"a":1,"b":2},{"b":1,"b":2}]}"#, Skip::Duplicate),
            (r#"{"records":[{"\u0061":1,"b":2}]}"#, Skip::Key),
            (r#"{"records":[{"a":1,"b\\":2}]}"#, Skip::Key),
            // Cells: nested, escaped, long integers, numbers out of range.
            (r#"{"records":[{"a":[1],"b":2}]}"#, Skip::Nested),
            (r#"{"records":[{"a":1,"b":{"x":2}}]}"#, Skip::Nested),
            (r#"{"records":[{"a":"x\ny","b":2}]}"#, Skip::Escape),
            (r#"{"records":[{"a":"\u00e9","b":2}]}"#, Skip::Escape),
            (r#"{"records":[{"a":"q\"","b":2}]}"#, Skip::Escape),
            (r#"{"records":[{"a":1234567890123456789,"b":2}]}"#, Skip::Number),
            (r#"{"records":[{"a":-1234567890123456789,"b":2}]}"#, Skip::Number),
            (r#"{"records":[{"a":18446744073709551616,"b":2}]}"#, Skip::Number),
            (r#"{"records":[{"a":0000000000000000000,"b":2}]}"#, Skip::Syntax),
            (r#"{"records":[{"a":1e309,"b":2}]}"#, Skip::Number),
            (r#"{"records":[{"a":-1e999,"b":2}]}"#, Skip::Number),
            (r#"{"records":[{"a":1.1e308,"b":2}]}"#, Skip::Number),
            (r#"{"records":[{"a":1.7976931348623157e308,"b":2}]}"#, Skip::Number),
        ] {
            assert_eq!(skip(body, &h), why, "request {body:?}");
        }
        // Invalid UTF-8 in a string and in a key.
        let h = names(&h);
        for body in [&b"{\"records\":[{\"a\":\"\xff\",\"b\":2}]}"[..], b"{\"records\":[{\"a\":1,\"\xc3\":2}]}"] {
            assert_eq!(fast(body, &h, None, 0), Err(Skip::Utf8));
        }
        // A model is only matched when the caller names one.
        assert_eq!(fast(br#"{"model":"m1","input":[{"a":1,"b":2}]}"#, &h, None, 0), Err(Skip::Model));
        assert!(fast(br#"{"input":[{"a":1,"b":2}]}"#, &h, None, 0).is_ok());
        // A header name that needs an escape is never matched byte for byte.
        assert!(!plain_header(&names(&["a\"b"])));
        assert!(!plain_header(&names(&["a\\b"])));
        assert!(!plain_header(&names(&["a\nb"])));
        assert!(!plain_header(&[]));
    }

    #[test]
    fn bounds_are_the_existing_paths_to_refuse() {
        let h = names(&["a", "b"]);
        let body = |n: usize| format!("{{\"records\":[{}]}}", vec!["{\"a\":1,\"b\":2}"; n].join(","));
        assert!(fast(body(1000).as_bytes(), &h, None, 1000).is_ok());
        assert_eq!(fast(body(1001).as_bytes(), &h, None, 1000), Err(Skip::Bounds));
        assert!(fast(body(4096).as_bytes(), &h, None, 0).is_ok());
        assert_eq!(fast(body(4097).as_bytes(), &h, None, 0), Err(Skip::Bounds));
        assert_eq!(fast(br#"{"input":{"a":1,"b":2}}"#, &h, None, 1).map(|c| c[0].clone()), Ok("rows 1".into()));
        // The byte bound, and the gateway's bound on the rewritten public body.
        let pad = |open: &str, close: &str, total: usize| {
            let row = "{\"a\":1,\"b\":2";
            format!("{open}{row}{}}}{close}", " ".repeat(total - open.len() - row.len() - 1 - close.len()))
        };
        for (open, close, most) in [
            ("{\"records\":[", "]}", MAX_REQUEST_BYTES),
            ("{\"input\":[", "]}", MAX_REQUEST_BYTES - 2),
            ("{\"input\":", "}", MAX_REQUEST_BYTES - 4),
        ] {
            let fits = pad(open, close, most);
            assert!(same(&fits, &h, Some(true)), "{open}");
            let over = pad(open, close, most + 1);
            assert_eq!(fast(over.as_bytes(), &h, None, 0), Err(Skip::Bounds), "{open}");
            assert!(!same(&over, &h, Some(false)));
        }
    }

    /// Every prefix and every single-byte change of a handled request is read without a panic and, when it is
    /// still handled, as its packet: the reader has no unchecked reads, and this walks every end-of-input branch.
    #[test]
    fn cut_and_damaged_requests_never_read_differently() {
        let h = names(&["a", "b", "name"]);
        let body = r#"{"model":"m1","input":[{"a":12.5,"b":-3,"name":"x y"},{"a":null,"b":true,"name":""},{"name":"z","b":1e3,"a":-0.0}]}"#;
        assert!(same(body, &h, Some(true)));
        for end in 0..body.len() {
            assert!(!same(&body[..end], &h, None), "prefix {end}");
        }
        for at in 0..body.len() {
            for with in [b' ', b'"', b'\\', b',', b':', b'{', b'}', b'[', b']', b'0', b'9', b'-', b'.', b'e', b'n', b'a', 0, 0x1f] {
                let mut changed = body.as_bytes().to_vec();
                changed[at] = with;
                same(std::str::from_utf8(&changed).unwrap(), &h, None);
            }
        }
    }

    /// The reader's f64 for a float token against `str::parse::<f64>`, bit for bit.
    fn float_bits(token: &str) -> Result<u64, Skip> {
        let body = format!("{{\"records\":[{{\"a\":{token}}}]}}");
        let mut r = Reader { b: body.as_bytes(), i: 17 };
        let (class, bits) = r.number()?;
        assert_eq!(r.i, 17 + token.len(), "{token}");
        assert_eq!(class, FLOAT, "{token}");
        Ok(bits)
    }
    #[test]
    fn floats_are_the_correctly_rounded_value() {
        for token in [
            "0.0", "-0.0", "0e0", "0E-5", "0.0e400", "1.0", "1e0", "1E5", "1e+5", "1e-5", "0.1", "0.2", "0.3", "-0.3",
            "1.5e3", "123456789012345.0", "1234567890123456.0", "12345678901234567.0", "0.000000000000001",
            "9007199254740993.0", "9007199254740992.5", "1e22", "1e23", "1e-22", "1e-23", "123456789012345e22",
            "123456789012345e23", "123456789012345e-22", "8.5e-323", "5e-324", "4.9e-324", "2.5e-324", "2e-324", "1e-400",
            "2.2250738585072011e-308", "2.2250738585072014e-308", "1e308", "9.999999999999999e307",
            "0.30000000000000004", "1.7976931348623157e30", "123456789012345678901234567890.5", "0.1e1",
            "100000000000000000000.0", "1.00000000000000000000000000001", "3.141592653589793238462643383279",
            "17.0e000000000000000000001", "1e00000000000000000000000000000000000000022", "-1.5E+00",
        ] {
            let want = token.trim_start_matches('-').parse::<f64>().unwrap().to_bits() | (token.starts_with('-') as u64) << 63;
            assert_eq!(float_bits(token), Ok(want), "{token}");
            assert_eq!(want, token.parse::<f64>().unwrap().to_bits(), "{token}");
        }
        for token in ["1e309", "1.1e308", "-1e400", "1.7976931348623157e308", "1e999999999999"] {
            assert_eq!(float_bits(token), Err(Skip::Number), "{token}");
        }
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        let mut rnd = |n: u64| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x % n
        };
        for _ in 0..200_000 {
            let mut token = String::new();
            if rnd(4) == 0 {
                token.push('-');
            }
            let int = rnd(20);
            if int == 0 {
                token.push('0');
            } else {
                token.push((b'1' + rnd(9) as u8) as char);
                (1..int).for_each(|_| token.push((b'0' + rnd(10) as u8) as char));
            }
            let fraction = rnd(20);
            if fraction > 0 || rnd(2) == 0 {
                token.push('.');
                (0..fraction.max(1)).for_each(|_| token.push((b'0' + rnd(10) as u8) as char));
            }
            if rnd(3) == 0 {
                token.push(if rnd(2) == 0 { 'e' } else { 'E' });
                token.push_str(["", "+", "-"][rnd(3) as usize]);
                let most = [30, 330][rnd(2) as usize];
                token.push_str(&rnd(most).to_string());
            }
            if !token.contains(['.', 'e', 'E']) {
                continue;
            }
            let parsed: f64 = token.parse().unwrap();
            match float_bits(&token) {
                Ok(bits) => assert_eq!(bits, parsed.to_bits(), "{token}"),
                Err(why) => assert!(why == Skip::Number && parsed.abs() > 1e308, "{token}"),
            }
        }
    }

    #[test]
    fn integers_are_exact_or_left_alone() {
        let h = names(&["a"]);
        for (token, cell) in [
            ("0", "int 0"),
            ("-0", "num 8000000000000000"),
            ("7", "int 7"),
            ("-7", "int -7"),
            ("999999999999999999", "int 999999999999999999"),
            ("-999999999999999999", "int -999999999999999999"),
            ("100000000000000000", "int 100000000000000000"),
        ] {
            let body = format!("{{\"records\":[{{\"a\":{token}}}]}}");
            assert_eq!(fast(body.as_bytes(), &h, None, 0).unwrap()[1], format!("true {cell}"), "{token}");
            assert!(same(&body, &h, Some(true)));
        }
        for token in ["1000000000000000000", "9223372036854775807", "-9223372036854775808", "18446744073709551615"] {
            let body = format!("{{\"records\":[{{\"a\":{token}}}]}}");
            assert_eq!(fast(body.as_bytes(), &h, None, 0), Err(Skip::Number), "{token}");
        }
    }

    #[test]
    fn random_requests_read_as_their_packets_or_not_at_all() {
        let mut x = 0x2545_F491_4F6C_DD1Du64;
        let mut rnd = |n: u64| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x % n
        };
        let header = names(&["a", "b", "c d", "é", "a_rather_long_column_name_over_sixteen_bytes", "f"]);
        let other_keys = ["zz", "a ", "A", "", "\\u0061", "b\\n"];
        let plain = [
            "1", "-2", "0", "-0", "0.5", "-0.25", "1e5", "1E-3", "12345.678", "123456789012345678", "0.1",
            "3.0000000000000004", "1e22", "1e23", "5e-324", "true", "false", "null", "\"x\"", "\"\"", "\" 7 \"",
            "\"é\"", "\"a longer piece of text, with punctuation: {[]}\"", "null", "null",
        ];
        let hard = [
            "1234567890123456789", "18446744073709551615", "-9223372036854775809", "1e309", "1.5e308", "\"\\n\"",
            "\"\\u00e9t\\u00e9\"", "\"q\\\"\"", "[]", "[1,{}]", "{}", "{\"q\":[null]}", "01", "1.", "+1", "tru", "\"\u{1}\"",
        ];
        let (mut handled, mut clean) = (0, 0);
        for _ in 0..30_000 {
            let odd = rnd(3) == 0;
            let mut is_clean = true;
            let rows = 1 + rnd(6);
            let mut list = Vec::new();
            for _ in 0..rows {
                let mut keys: Vec<String> = header.clone();
                if rnd(4) == 0 {
                    let (i, j) = (rnd(6) as usize, rnd(6) as usize);
                    keys.swap(i, j);
                }
                if odd {
                    match rnd(8) {
                        0 => drop(keys.remove(rnd(6) as usize)),
                        1 => keys.push(other_keys[rnd(6) as usize].into()),
                        2 => keys.push(header[rnd(6) as usize].clone()),
                        3 => keys.insert(rnd(6) as usize, other_keys[rnd(6) as usize].into()),
                        _ => {}
                    }
                }
                let sep = [",", " , ", ",\n"][rnd(3) as usize];
                let cells: Vec<String> = keys
                    .iter()
                    .map(|k| {
                        let value = if odd && rnd(6) == 0 { hard[rnd(hard.len() as u64) as usize] } else { plain[rnd(plain.len() as u64) as usize] };
                        format!("\"{k}\"{}{value}", [":", " : ", ": "][rnd(3) as usize])
                    })
                    .collect();
                is_clean &= keys.len() == 6 && keys.iter().all(|k| header.contains(k)) && {
                    let mut k = keys.clone();
                    k.sort();
                    k.dedup();
                    k.len() == 6
                };
                is_clean &= cells.iter().all(|c| !hard.iter().any(|h| c.ends_with(h) && !plain.iter().any(|p| c.ends_with(p) && p.len() >= h.len())));
                list.push(format!("{{{}}}", cells.join(sep)));
            }
            let list = list.join([",", ", "][rnd(2) as usize]);
            let mut body = match rnd(8) {
                0 => format!("{{\"model\":\"m1\",\"input\":[{list}]}}"),
                1 => format!("{{\"input\":[{list}]}}"),
                2 if rows == 1 => format!("{{\"input\":{list}}}"),
                3 if odd => {
                    is_clean = false;
                    format!("{{\"input\":[{list}],\"metadata\":{{\"k\":1}}}}")
                }
                4 if odd => {
                    is_clean = false;
                    format!("{{\"model\":\"m2\",\"input\":[{list}]}}")
                }
                _ => format!("{{\"records\":[{list}]}}"),
            };
            if odd && rnd(10) == 0 {
                is_clean = false;
                let end = rnd(body.len() as u64) as usize;
                if !body.is_char_boundary(end) {
                    continue;
                }
                body.truncate(end);
            }
            if odd && rnd(10) == 0 {
                is_clean = false;
                body.push_str(["x", "{}", ",", "]"][rnd(4) as usize]);
            }
            // A clean request must be handled; any other only has to agree with its packet when it is.
            handled += same(&body, &header, is_clean.then_some(true)) as usize;
            clean += is_clean as usize;
        }
        assert!(clean > 15_000 && handled >= clean, "{clean} clean, {handled} handled");
    }

    /// Request bodies that are not in the repository, read against their packets without a model.
    /// `TFP_REQUEST_BODIES`: files or directories of `*.json` bodies; `TFP_REQUEST_HEADER`: a JSON file holding the
    /// column names (an array, or an object with `inputs`); `TFP_REQUEST_MODEL_ID`: the id public bodies name.
    /// Prints, per handled body, the median time to read it into columns (run with --release for timings).
    #[test]
    #[ignore = "needs TFP_REQUEST_BODIES and TFP_REQUEST_HEADER"]
    fn local_bodies_read_as_their_packets() {
        let header: serde_json::Value =
            serde_json::from_slice(&std::fs::read(std::env::var("TFP_REQUEST_HEADER").unwrap()).unwrap()).unwrap();
        let header: Vec<String> = serde_json::from_value(header.get("inputs").unwrap_or(&header).clone()).unwrap();
        let id = std::env::var("TFP_REQUEST_MODEL_ID").unwrap_or_default();
        let mut files = Vec::new();
        for path in std::env::var("TFP_REQUEST_BODIES").unwrap().split(':').map(std::path::PathBuf::from) {
            if path.is_dir() {
                files.extend(std::fs::read_dir(&path).unwrap().map(|e| e.unwrap().path()));
            } else {
                files.push(path);
            }
        }
        files.sort();
        let (mut handled, mut left, mut left_with_packet) = (0, 0, 0);
        for path in files {
            let name = path.file_name().unwrap().to_string_lossy().to_string();
            if !name.ends_with(".json") || name == "manifest.json" {
                continue;
            }
            let body = std::fs::read(&path).unwrap();
            let model = (!id.is_empty()).then_some(id.as_bytes());
            let got = fast(&body, &header, model, go_packer::MAX_RECORDS);
            let want = packet_cells(&body, &header, &id);
            match got {
                Ok(got) => {
                    assert!(Some(&got) == want.as_ref(), "{name}: cells differ from the packet's");
                    handled += 1;
                    let index = crate::json_rows::index(&header);
                    let mut order = Vec::new();
                    let mut times: Vec<f64> = (0..41)
                        .map(|_| {
                            let start = std::time::Instant::now();
                            let cells = read(&body, &header, &index, &mut order, model, go_packer::MAX_RECORDS).unwrap();
                            let buffers = cells.buffers(&body);
                            let rows = buffers.rows;
                            std::hint::black_box(Columns::from_typed(&header, rows, &buffers.data, buffers.columns).unwrap());
                            start.elapsed().as_secs_f64() * 1e3
                        })
                        .collect();
                    times.sort_by(f64::total_cmp);
                    println!("{name}: {} bytes, {} rows x {} columns, median {:.3} ms, {:.0} MB/s", body.len(), got[0], header.len(), times[20], body.len() as f64 / 1e6 / (times[20] / 1e3));
                }
                Err(why) => {
                    left += 1;
                    left_with_packet += want.is_some() as usize;
                    if want.is_some() {
                        println!("{name}: left to the existing path ({why:?}) although it has a packet today");
                    }
                }
            }
        }
        println!("{handled} read as their packets, {left} left to the existing path ({left_with_packet} of them have a packet today)");
        assert!(handled + left > 0);
    }
}
