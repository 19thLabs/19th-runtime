//! JSON row requests read straight into model-column slots.
//!
//! SDK 0.5 parsed each request into a `serde_json::Value` tree (one sorted map with owned keys and values per row)
//! and then looked every model column up in every row's map. On wide tables that cost more than the model itself.
//! This reader walks the same parser once and stores each cell in its column's slot, borrowing text from the request
//! when it has no escapes. The cells, the error texts and their order are the old path's, which `tests` keeps as the
//! reference:
//!   - JSON syntax errors (including the parser's nesting limit), then: not an array; more than 4,096 rows; the cell
//!     and output limits; then, row by row, a row that is not an object, then a row with a nested cell;
//!   - a key repeated in one object keeps its last value (a sorted map's insert), for model and other keys alike;
//!   - a model column missing from any row is reported in `absent_columns`; JSON null is present but missing.
use serde::de::{DeserializeSeed, Deserializer, MapAccess, SeqAccess, Visitor};
use serde_json::Value as J;
use std::borrow::Cow;
use std::fmt;
use tfp_rt::{err, prep::FnvMap, text::Cell, Result, RowSource};

/// One cell as the JSON parser produced it.
#[derive(Clone, Debug)]
pub enum Slot<'a> {
    /// The row has no such key.
    Absent,
    Null,
    Bool(bool),
    Int(i64),
    Num(f64),
    Str(Cow<'a, str>),
    /// An array or object (rejected: cells must be scalar).
    Nested,
}

pub struct Rows<'a> {
    pub header: &'a [String],
    pub n: usize,
    pub slots: Vec<Slot<'a>>,
}
impl RowSource for Rows<'_> {
    fn header(&self) -> &[String] {
        self.header
    }
    fn n_rows(&self) -> usize {
        self.n
    }
    fn cell(&self, r: usize, c: usize) -> Cell<'_> {
        match &self.slots[r * self.header.len() + c] {
            Slot::Bool(b) => Cell::Bool(*b),
            Slot::Int(i) => Cell::Int(*i),
            Slot::Num(f) => Cell::Num(*f),
            Slot::Str(s) => Cell::Str(s),
            Slot::Absent | Slot::Null | Slot::Nested => Cell::Missing,
        }
    }
}
impl Rows<'_> {
    /// Model columns missing from at least one row.
    pub fn absent(&self) -> Vec<bool> {
        let w = self.header.len();
        let mut absent = vec![false; w];
        for row in self.slots.chunks(w.max(1)) {
            for (a, s) in absent.iter_mut().zip(row) {
                *a |= matches!(s, Slot::Absent);
            }
        }
        absent
    }
}

/// Column name -> position, for a header without repeated names (`Session::header_unique`).
pub type Index = FnvMap<String, usize>;
pub fn index(header: &[String]) -> Index {
    header
        .iter()
        .enumerate()
        .map(|(i, h)| (h.clone(), i))
        .collect()
}

/// A cell value: scalars as slots, arrays and objects consumed as `Value` (the same nesting checks as before).
struct CellSeed;
impl<'de> DeserializeSeed<'de> for CellSeed {
    type Value = Slot<'de>;
    fn deserialize<D: Deserializer<'de>>(self, d: D) -> std::result::Result<Slot<'de>, D::Error> {
        d.deserialize_any(self)
    }
}
impl<'de> Visitor<'de> for CellSeed {
    type Value = Slot<'de>;
    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("a JSON value")
    }
    fn visit_bool<E>(self, v: bool) -> std::result::Result<Slot<'de>, E> {
        Ok(Slot::Bool(v))
    }
    // Number -> Cell exactly as columns::cell(Value): as_i64, else as_f64.
    fn visit_i64<E>(self, v: i64) -> std::result::Result<Slot<'de>, E> {
        Ok(Slot::Int(v))
    }
    fn visit_u64<E>(self, v: u64) -> std::result::Result<Slot<'de>, E> {
        Ok(i64::try_from(v).map_or(Slot::Num(v as f64), Slot::Int))
    }
    fn visit_f64<E>(self, v: f64) -> std::result::Result<Slot<'de>, E> {
        // Value: Number::from_f64 (None when not finite -> Null).
        Ok(if v.is_finite() {
            Slot::Num(v)
        } else {
            Slot::Null
        })
    }
    fn visit_borrowed_str<E>(self, v: &'de str) -> std::result::Result<Slot<'de>, E> {
        Ok(Slot::Str(Cow::Borrowed(v)))
    }
    fn visit_str<E>(self, v: &str) -> std::result::Result<Slot<'de>, E> {
        Ok(Slot::Str(Cow::Owned(v.to_owned())))
    }
    fn visit_string<E>(self, v: String) -> std::result::Result<Slot<'de>, E> {
        Ok(Slot::Str(Cow::Owned(v)))
    }
    fn visit_unit<E>(self) -> std::result::Result<Slot<'de>, E> {
        Ok(Slot::Null)
    }
    fn visit_none<E>(self) -> std::result::Result<Slot<'de>, E> {
        Ok(Slot::Null)
    }
    fn visit_seq<A: SeqAccess<'de>>(self, mut a: A) -> std::result::Result<Slot<'de>, A::Error> {
        while a.next_element::<J>()?.is_some() {}
        Ok(Slot::Nested)
    }
    fn visit_map<A: MapAccess<'de>>(self, mut a: A) -> std::result::Result<Slot<'de>, A::Error> {
        while a.next_entry::<String, J>()?.is_some() {}
        Ok(Slot::Nested)
    }
}

/// An object key, borrowed when it has no escapes.
struct KeySeed;
impl<'de> DeserializeSeed<'de> for KeySeed {
    type Value = Cow<'de, str>;
    fn deserialize<D: Deserializer<'de>>(
        self,
        d: D,
    ) -> std::result::Result<Cow<'de, str>, D::Error> {
        d.deserialize_str(self)
    }
}
impl<'de> Visitor<'de> for KeySeed {
    type Value = Cow<'de, str>;
    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("a string key")
    }
    fn visit_borrowed_str<E>(self, v: &'de str) -> std::result::Result<Cow<'de, str>, E> {
        Ok(Cow::Borrowed(v))
    }
    fn visit_str<E>(self, v: &str) -> std::result::Result<Cow<'de, str>, E> {
        Ok(Cow::Owned(v.to_owned()))
    }
    fn visit_string<E>(self, v: String) -> std::result::Result<Cow<'de, str>, E> {
        Ok(Cow::Owned(v))
    }
}

/// What one array element turned out to be.
enum RowKind {
    Object { nested: bool },
    NotObject,
}

/// One array element. Objects are stored into `slots` while `store` holds; otherwise only checked.
struct RowSeed<'s, 'a> {
    index: &'s Index,
    width: usize,
    slots: &'s mut Vec<Slot<'a>>,
    store: bool,
}
impl<'de, 's> DeserializeSeed<'de> for RowSeed<'s, 'de> {
    type Value = RowKind;
    fn deserialize<D: Deserializer<'de>>(self, d: D) -> std::result::Result<RowKind, D::Error> {
        d.deserialize_any(self)
    }
}
impl<'de, 's> Visitor<'de> for RowSeed<'s, 'de> {
    type Value = RowKind;
    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("a JSON value")
    }
    fn visit_bool<E>(self, _: bool) -> std::result::Result<RowKind, E> {
        Ok(RowKind::NotObject)
    }
    fn visit_i64<E>(self, _: i64) -> std::result::Result<RowKind, E> {
        Ok(RowKind::NotObject)
    }
    fn visit_u64<E>(self, _: u64) -> std::result::Result<RowKind, E> {
        Ok(RowKind::NotObject)
    }
    fn visit_f64<E>(self, _: f64) -> std::result::Result<RowKind, E> {
        Ok(RowKind::NotObject)
    }
    fn visit_str<E>(self, _: &str) -> std::result::Result<RowKind, E> {
        Ok(RowKind::NotObject)
    }
    fn visit_unit<E>(self) -> std::result::Result<RowKind, E> {
        Ok(RowKind::NotObject)
    }
    fn visit_none<E>(self) -> std::result::Result<RowKind, E> {
        Ok(RowKind::NotObject)
    }
    fn visit_seq<A: SeqAccess<'de>>(self, mut a: A) -> std::result::Result<RowKind, A::Error> {
        while a.next_element::<J>()?.is_some() {}
        Ok(RowKind::NotObject)
    }
    fn visit_map<A: MapAccess<'de>>(self, mut a: A) -> std::result::Result<RowKind, A::Error> {
        let start = self.slots.len();
        if self.store {
            self.slots.resize(start + self.width, Slot::Absent);
        }
        // Keys outside the model: the last value of each decides whether the row has a nested cell.
        let mut other: Vec<(Cow<'de, str>, bool)> = Vec::new();
        while let Some(key) = a.next_key_seed(KeySeed)? {
            let value = a.next_value_seed(CellSeed)?;
            match self.index.get(key.as_ref()) {
                Some(&i) => {
                    if self.store {
                        self.slots[start + i] = value;
                    }
                }
                None => other.push((key, matches!(value, Slot::Nested))),
            }
        }
        let mut nested = (self.store
            && self.slots[start..]
                .iter()
                .any(|s| matches!(s, Slot::Nested)))
            || other
                .iter()
                .enumerate()
                .any(|(i, (k, n))| *n && !other[i + 1..].iter().any(|(k2, _)| k2 == k));
        if !self.store {
            // Not stored (the request is already over a limit): model keys' nesting is not needed either.
            nested = false;
        }
        Ok(RowKind::Object { nested })
    }
}

/// The whole request.
struct Request<'s, 'a> {
    index: &'s Index,
    width: usize,
    n_out: usize,
    slots: &'s mut Vec<Slot<'a>>,
}
/// Outcome of a well-formed JSON request.
enum Shape {
    NotArray,
    Array {
        rows: usize,
        first_bad: Option<(usize, bool)>,
    },
}
fn over_limits(rows: usize, width: usize, n_out: usize) -> bool {
    rows > crate::MAX_ROWS
        || [width, n_out]
            .iter()
            .any(|&w| rows.checked_mul(w).map_or(true, |v| v > crate::MAX_CELLS))
}
impl<'de, 's> DeserializeSeed<'de> for Request<'s, 'de> {
    type Value = Shape;
    fn deserialize<D: Deserializer<'de>>(self, d: D) -> std::result::Result<Shape, D::Error> {
        d.deserialize_any(self)
    }
}
impl<'de, 's> Visitor<'de> for Request<'s, 'de> {
    type Value = Shape;
    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("a JSON value")
    }
    fn visit_bool<E>(self, _: bool) -> std::result::Result<Shape, E> {
        Ok(Shape::NotArray)
    }
    fn visit_i64<E>(self, _: i64) -> std::result::Result<Shape, E> {
        Ok(Shape::NotArray)
    }
    fn visit_u64<E>(self, _: u64) -> std::result::Result<Shape, E> {
        Ok(Shape::NotArray)
    }
    fn visit_f64<E>(self, _: f64) -> std::result::Result<Shape, E> {
        Ok(Shape::NotArray)
    }
    fn visit_str<E>(self, _: &str) -> std::result::Result<Shape, E> {
        Ok(Shape::NotArray)
    }
    fn visit_unit<E>(self) -> std::result::Result<Shape, E> {
        Ok(Shape::NotArray)
    }
    fn visit_none<E>(self) -> std::result::Result<Shape, E> {
        Ok(Shape::NotArray)
    }
    fn visit_map<A: MapAccess<'de>>(self, mut a: A) -> std::result::Result<Shape, A::Error> {
        while a.next_entry::<String, J>()?.is_some() {}
        Ok(Shape::NotArray)
    }
    fn visit_seq<A: SeqAccess<'de>>(self, mut a: A) -> std::result::Result<Shape, A::Error> {
        let (mut rows, mut first_bad) = (0usize, None);
        loop {
            // Past a limit the request fails whatever follows, so later rows are only parsed.
            let store = !over_limits(rows + 1, self.width, self.n_out);
            let seed = RowSeed {
                index: self.index,
                width: self.width,
                slots: &mut *self.slots,
                store,
            };
            match a.next_element_seed(seed)? {
                None => break,
                Some(kind) => {
                    if first_bad.is_none() {
                        match kind {
                            RowKind::NotObject => first_bad = Some((rows, false)),
                            RowKind::Object { nested: true } => first_bad = Some((rows, true)),
                            RowKind::Object { nested: false } => {}
                        }
                    }
                    rows += 1;
                }
            }
        }
        Ok(Shape::Array { rows, first_bad })
    }
}

/// A JSON row request -> slots for the model columns, with the old path's checks and messages.
pub fn parse<'a>(
    request: &'a [u8],
    header: &'a [String],
    index: &Index,
    n_out: usize,
) -> Result<Rows<'a>> {
    let width = header.len();
    let mut slots = Vec::new();
    let mut de = serde_json::Deserializer::from_slice(request);
    let shape = Request {
        index,
        width,
        n_out,
        slots: &mut slots,
    }
    .deserialize(&mut de)
    .and_then(|s| de.end().map(|()| s))
    .map_err(|e| err(format!("rows JSON: {e}")))?;
    let Shape::Array { rows, first_bad } = shape else {
        return Err(err("rows must be an array of objects"));
    };
    if rows > crate::MAX_ROWS {
        return Err(err("batch exceeds 4096 rows"));
    }
    if over_limits(rows, width, n_out) {
        return Err(err("batch exceeds cell/output allocation limit"));
    }
    match first_bad {
        Some((_, false)) => return Err(err("each row must be an object")),
        Some((_, true)) => return Err(err("cells must be scalar")),
        None => {}
    }
    debug_assert_eq!(slots.len(), rows * width);
    Ok(Rows {
        header,
        n: rows,
        slots,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::columns::cell as value_cell;
    use std::collections::BTreeSet;

    /// SDK 0.5's path: parse a Value tree, check it, look each column up in each row's map.
    fn reference(
        request: &[u8],
        header: &[String],
        n_out: usize,
    ) -> Result<(Vec<String>, BTreeSet<String>)> {
        let rows: J =
            serde_json::from_slice(request).map_err(|e| err(format!("rows JSON: {e}")))?;
        let rows = rows
            .as_array()
            .ok_or_else(|| err("rows must be an array of objects"))?;
        if rows.len() > crate::MAX_ROWS {
            return Err(err("batch exceeds 4096 rows"));
        }
        for width in [header.len(), n_out] {
            if rows
                .len()
                .checked_mul(width)
                .filter(|&v| v <= crate::MAX_CELLS)
                .is_none()
            {
                return Err(err("batch exceeds cell/output allocation limit"));
            }
        }
        for row in rows {
            let row = row
                .as_object()
                .ok_or_else(|| err("each row must be an object"))?;
            if row.values().any(|v| v.is_array() || v.is_object()) {
                return Err(err("cells must be scalar"));
            }
        }
        let mut absent = BTreeSet::new();
        let mut cells = vec![];
        for r in rows {
            for c in header {
                match r.get(c) {
                    Some(v) => cells.push(describe(value_cell(v))),
                    None => {
                        absent.insert(c.clone());
                        cells.push(describe(Cell::Missing));
                    }
                }
            }
        }
        Ok((cells, absent))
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
    fn new_path(
        request: &[u8],
        header: &[String],
        n_out: usize,
    ) -> Result<(Vec<String>, BTreeSet<String>)> {
        let idx = index(header);
        let rows = parse(request, header, &idx, n_out)?;
        let mut cells = vec![];
        for r in 0..rows.n_rows() {
            for c in 0..header.len() {
                cells.push(describe(rows.cell(r, c)));
            }
        }
        let absent = header
            .iter()
            .zip(rows.absent())
            .filter(|(_, a)| *a)
            .map(|(h, _)| h.clone())
            .collect();
        Ok((cells, absent))
    }
    fn same(request: &str, header: &[&str], n_out: usize) {
        let header: Vec<String> = header.iter().map(|s| s.to_string()).collect();
        let want = reference(request.as_bytes(), &header, n_out).map_err(|e| e.0);
        let got = new_path(request.as_bytes(), &header, n_out).map_err(|e| e.0);
        assert_eq!(got, want, "request {request:?}");
    }

    #[test]
    fn hand_cases_match_the_value_path() {
        let h = ["a", "b", "c d", "é"];
        for r in [
            r#"[]"#,
            r#"[{}]"#,
            r#"[{"a":1,"b":"x","c d":null,"é":true}]"#,
            r#"[{"a":-0,"b":-0.0,"c d":1e300,"é":18446744073709551615}]"#,
            r#"[{"a":9223372036854775807,"b":-9223372036854775808,"c d":9223372036854775808,"é":1.5}]"#,
            r#"[{"a":"esc\"aped\u00e9","b":"  pad  ","c d":"","\u00e9":"key escaped"}]"#,
            r#"[{"a":1,"a":2},{"b":[1],"b":3},{"z":{"q":1},"z":4}]"#,
            r#"[{"a":1,"b":[1]}]"#,
            r#"[{"a":[1],"a":2}]"#,
            r#"[{"zz":[1],"zz":2}]"#,
            r#"[{"zz":2,"zz":[1]}]"#,
            r#"[{"zz":[1],"yy":2}]"#,
            r#"[{"a":1}, 3, {"b":[]}]"#,
            r#"[{"b":[]}, 3]"#,
            r#"[[1,2]]"#,
            r#"[null]"#,
            r#"{"a":1}"#,
            r#""rows""#,
            r#"12"#,
            r#"null"#,
            r#"[{"a":1}"#,
            r#"[{"a":1}] x"#,
            r#"[{"a":01}]"#,
            r#"[{"a":1e999}]"#,
            r#"[{"a":NaN}]"#,
            r#"[{"a":"\ud800"}]"#,
            r#"[{"a":1},]"#,
            "",
            " [ { \"a\" : 1 } ] \n",
        ] {
            same(r, &h, 3);
        }
        let deep = format!("[{{\"a\":{}1{}}}]", "[".repeat(200), "]".repeat(200));
        same(&deep, &h, 3);
        let deep_other = format!("[{{\"zz\":{}1{}}}]", "{\"k\":".repeat(130), "}".repeat(130));
        same(&deep_other, &h, 3);
        same(&format!("{}1{}", "[".repeat(129), "]".repeat(129)), &h, 3);
    }

    #[test]
    fn limits_match_the_value_path() {
        let h = ["a", "b"];
        for n in [4095, 4096, 4097, 5000] {
            same(&format!("[{}]", vec!["{\"a\":1}"; n].join(",")), &h, 3);
            same(&format!("[{}]", vec!["{\"a\":1}"; n].join(",")), &h, 300);
            // A bad row after the limit: the limit error still comes first.
            same(
                &format!("[{},5,{{\"a\":[1]}}]", vec!["{\"a\":1}"; n].join(",")),
                &h,
                3,
            );
            // A syntax error after the limit: the syntax error comes first.
            same(
                &format!("[{},{{\"a\":]", vec!["{\"a\":1}"; n].join(",")),
                &h,
                3,
            );
        }
        same(&format!("[{}]", vec!["{\"a\":1}"; 200].join(",")), &h, 5243);
        same(&format!("[{}]", vec!["{\"a\":1}"; 200].join(",")), &h, 5242);
    }

    #[test]
    fn random_requests_match_the_value_path() {
        let mut x = 0x2545_F491_4F6C_DD1Du64;
        let mut rnd = |n: u64| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x % n
        };
        let keys = ["a", "b", "c", "zz", "d\\u0065", "e"];
        let header = ["a", "b", "c", "de", "f"];
        let scalars = [
            "1",
            "-2",
            "0.5",
            "-0",
            "1e5",
            "18446744073709551615",
            "-9223372036854775809",
            "true",
            "false",
            "null",
            "\"x\"",
            "\"\"",
            "\" 7 \"",
            "\"\\n\"",
            "\"\\u00e9t\\u00e9\"",
            "[]",
            "[1,{}]",
            "{}",
            "{\"q\":[null]}",
        ];
        for _ in 0..4000 {
            let rows = rnd(6);
            let mut s = String::from("[");
            for r in 0..rows {
                if r > 0 {
                    s.push(',');
                }
                match rnd(12) {
                    0 => s.push_str(scalars[rnd(scalars.len() as u64) as usize]),
                    _ => {
                        s.push('{');
                        for k in 0..rnd(7) {
                            if k > 0 {
                                s.push(',');
                            }
                            s.push_str(&format!(
                                "\"{}\":{}",
                                keys[rnd(keys.len() as u64) as usize],
                                scalars[rnd(scalars.len() as u64) as usize]
                            ));
                        }
                        s.push('}');
                    }
                }
            }
            s.push(']');
            if rnd(20) == 0 {
                s.truncate(rnd(s.len() as u64 + 1) as usize);
            }
            same(&s, &header, 2);
        }
    }
}
