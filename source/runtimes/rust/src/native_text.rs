//! Tool 0.12.0 candidate: the native text section (manifest `native_text`, spec `tfp-native-text-v1`;
//! ../../FORMAT.md "The native text section"; reference: tfp/native_text.py). The file reads its own raw text: per
//! text column a stored reader (tfp-text-v1 or -v2 bucket counts, idf, an int8 [16, stored buckets] projection and a float32
//! score) turns the column's cell into number columns (`<col>__nt_p00..p15`, `__nt_score`, `__nt_len`,
//! `__nt_missing`) that the rest of the file reads like any request column. The runtime adds them as virtual columns
//! after the request's own (`NativeRows`), so the networks, the derived features and every section see them.
//!
//! The maths, the same in every runtime (bit for bit): for each stored bucket b of the text, ascending,
//! `v = float64(count) * float64(idf[b])`; `s = sum v^2` in that order; projection j =
//! `float32((sum v * float64(proj[j, row(b)])) / sqrt(s))` (0 when s == 0); score c =
//! `(sum v * float64(score[c, row(b)])) / sqrt(s) + float64(bias[c])` (bias when s == 0), and for 3+ classes minus
//! `(sum_c z_c) / C` in class order; then float32. row(b) = the number of stored buckets (idf > 0) below b.

use crate::format::{Array, ArrayData};
use crate::prep::RowSource;
use crate::text::Cell;
use crate::text_v1;
use crate::vector_field::VectorCell;
use crate::{err, Result};
use serde_json::Value as Json;
use std::collections::{BTreeMap, BTreeSet};

pub const SPEC: &str = "tfp-native-text-v1";
/// The text readers a section may name (`text_v1::Reader`): tfp-text-v1, or the CJK-aware tfp-text-v2.
pub const READERS: [&str; 2] = ["tfp-text-v1", "tfp-text-v2"];
/// The manifest key of the section.
pub const KEY: &str = "native_text";
pub const K: usize = 16;
pub const MAX_READERS: usize = 8;
pub const MAX_BUCKETS: u64 = 1 << 20;
pub const MAX_SCORE: usize = 16;

/// An array of the section (`ntr<i>.idf | proj | score | bias`).
pub fn is_native_array(name: &str) -> bool {
    name.split_once('.').map_or(false, |(p, s)| {
        p.strip_prefix("ntr").map_or(false, |d| !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit()))
            && matches!(s, "idf" | "proj" | "score" | "bias")
    })
}

fn req(ok: bool, msg: impl AsRef<str>) -> Result<()> {
    if ok { Ok(()) } else { Err(err(format!("native_text: {}", msg.as_ref()))) }
}

/// The output column names of a reader on `column` (projection width k, score width c).
pub fn output_names(column: &str, k: usize, c: usize) -> Vec<String> {
    let mut v: Vec<String> = (0..k).map(|j| format!("{column}__nt_p{j:02}")).collect();
    if c == 1 {
        v.push(format!("{column}__nt_score"));
    } else {
        v.extend((0..c).map(|j| format!("{column}__nt_score{j}")));
    }
    v.push(format!("{column}__nt_len"));
    v.push(format!("{column}__nt_missing"));
    v
}

pub struct Reader {
    pub column: String,
    /// The section's text reader (one per section, the same for every reader of the file).
    pub text: text_v1::Reader,
    pub buckets: u32,
    pub projection: usize,
    pub score: usize,
    pub centred: bool,
    pub outputs: Vec<String>,
    idf: Vec<f32>,
    /// bucket -> stored row (-1: not stored).
    rows: Vec<i32>,
    stored: usize,
    /// [projection, stored] and [score, stored], row-major.
    proj: Vec<f32>,
    score_w: Vec<f32>,
    bias: Vec<f32>,
}

pub struct Native {
    pub readers: Vec<Reader>,
}

fn f32_array(a: &Array, shape: &[usize], what: &str) -> Result<Vec<f32>> {
    req(a.shape == shape, format!("{what}: shape {:?}, expected {shape:?}", a.shape))?;
    let v = match &a.data {
        ArrayData::F32(_) | ArrayData::I8 { .. } => a.to_f32()?,
        ArrayData::I32(_) | ArrayData::U4 { .. } | ArrayData::U8(_) => {
            return Err(err(format!("native_text: {what} must be float32 (or int8 in an 8-bit file)")));
        }
    };
    req(v.iter().all(|x| x.is_finite()), format!("{what}: not finite"))?;
    Ok(v)
}

impl Native {
    /// m: the file's manifest; arrays: its `ntr<i>.*` arrays. None for a file without the section (arrays refused).
    pub fn from_model(m: &Json, arrays: &BTreeMap<String, Array>) -> Result<Option<Native>> {
        let Some(s) = m.get(KEY) else {
            req(arrays.is_empty(), "arrays without the manifest's native_text section")?;
            return Ok(None);
        };
        let o = s.as_object().ok_or_else(|| err("native_text: the section must be an object"))?;
        let text = s["reader"].as_str().and_then(text_v1::Reader::from_name);
        req(o.len() == 3 && s["spec"] == SPEC && text.is_some() && s["readers"].is_array(), "invalid section header")?;
        let text = text.unwrap();
        let rds = s["readers"].as_array().unwrap();
        req((1..=MAX_READERS).contains(&rds.len()), "one to eight readers")?;
        let cols: BTreeSet<&str> = m.get("columns").and_then(|c| c.as_array()).map(|a| a.iter()
            .filter_map(|c| c.get("name").and_then(|n| n.as_str())).collect()).unwrap_or_default();
        let mut declared = BTreeSet::new();
        let mut outs = BTreeSet::new();
        let mut readers = Vec::new();
        for (i, rd) in rds.iter().enumerate() {
            let r = rd.as_object().ok_or_else(|| err("native_text: a reader must be an object"))?;
            let keys = ["column", "array_prefix", "buckets", "projection", "score", "score_kind", "outputs"];
            req(r.len() == keys.len() && keys.iter().all(|k| r.contains_key(*k)), "invalid reader descriptor")?;
            let pre = format!("ntr{i}");
            req(rd["array_prefix"] == pre.as_str(), "reader array prefixes run ntr0, ntr1, ...")?;
            let column = rd["column"].as_str().filter(|c| !c.is_empty() && c.chars().count() <= 4096)
                .ok_or_else(|| err("native_text: invalid text column name"))?.to_string();
            let buckets = rd["buckets"].as_u64().filter(|b| (1..=MAX_BUCKETS).contains(b))
                .ok_or_else(|| err("native_text: invalid bucket count"))? as u32;
            let k = rd["projection"].as_u64().filter(|k| *k == 0 || *k == K as u64)
                .ok_or_else(|| err("native_text: projection width 0 or 16"))? as usize;
            let c = rd["score"].as_u64().filter(|c| *c as usize <= MAX_SCORE && *c != 2)
                .ok_or_else(|| err("native_text: invalid score width"))? as usize;
            let kind = rd["score_kind"].as_str().unwrap_or("");
            let want = match c { 0 => "none", 1 => if kind == "logit" { "logit" } else { "value" }, _ => "centred_logits" };
            req(kind == want, "invalid score kind")?;
            let outputs = rd["outputs"].as_array().ok_or_else(|| err("native_text: invalid output names"))?
                .iter().map(|v| v.as_str().map(String::from)).collect::<Option<Vec<_>>>()
                .ok_or_else(|| err("native_text: invalid output names"))?;
            req(outputs == output_names(&column, k, c), "invalid output names")?;
            for nm in &outputs {
                req(outs.insert(nm.clone()), "two readers write one column")?;
                req(cols.contains(nm.as_str()), "every reader output is an input column of the model")?;
            }
            let get = |s: &str| -> Result<&Array> {
                arrays.get(&format!("{pre}.{s}")).ok_or_else(|| err(format!("native_text: missing array {pre}.{s}")))
            };
            let idf = match &get("idf")?.data {
                ArrayData::F32(v) if get("idf")?.shape == [buckets as usize] => v.clone(),
                _ => return Err(err("native_text: idf must be float32 [buckets]")),
            };
            req(idf.iter().all(|x| x.is_finite() && *x >= 0.0), "idf: finite, >= 0")?;
            declared.insert(format!("{pre}.idf"));
            let mut rows = vec![-1i32; idf.len()];
            let mut stored = 0usize;
            for (b, x) in idf.iter().enumerate() {
                if *x > 0.0 {
                    rows[b] = stored as i32;
                    stored += 1;
                }
            }
            let proj = if k > 0 {
                declared.insert(format!("{pre}.proj"));
                f32_array(get("proj")?, &[k, stored], "proj")?
            } else { vec![] };
            let (score_w, bias) = if c > 0 {
                declared.insert(format!("{pre}.score"));
                declared.insert(format!("{pre}.bias"));
                let b = get("bias")?;
                req(matches!(b.data, ArrayData::F32(_)), "bias must be float32")?;
                (f32_array(get("score")?, &[c, stored], "score")?, f32_array(b, &[c], "bias")?)
            } else { (vec![], vec![]) };
            readers.push(Reader { column, text, buckets, projection: k, score: c, centred: c >= 3, outputs, idf, rows,
                                  stored, proj, score_w, bias });
        }
        req(arrays.keys().cloned().collect::<BTreeSet<_>>() == declared, "undeclared or missing native text arrays")?;
        Ok(Some(Native { readers }))
    }

    /// Every reader's output names, in reader order (the virtual columns, in this order).
    pub fn output_names(&self) -> Vec<String> {
        self.readers.iter().flat_map(|r| r.outputs.iter().cloned()).collect()
    }

    /// The raw text columns the readers read.
    pub fn columns(&self) -> Vec<String> {
        let mut v: Vec<String> = Vec::new();
        for r in &self.readers {
            if !v.contains(&r.column) { v.push(r.column.clone()); }
        }
        v
    }

    /// The request's header with the virtual columns appended (a request column that has an output's name is renamed
    /// out of the way: the reader's value wins, as in predict.py).
    pub fn header(&self, header: &[String]) -> Vec<String> {
        let outs = self.output_names();
        let mut h: Vec<String> = header.iter().map(|c| if outs.contains(c) { format!("\u{0}{c}") } else { c.clone() }).collect();
        h.extend(outs);
        h
    }
}

/// The text a reader reads from one cell: a string as is ("" is missing), missing / NaN -> None, a number or a yes/no
/// its canonical text (predict.canon).
fn cell_text<'a>(c: Cell<'a>) -> Option<std::borrow::Cow<'a, str>> {
    match c {
        Cell::Str(s) => Some(std::borrow::Cow::Borrowed(s)),
        other => crate::text::canon(other),
    }
}

impl Reader {
    /// One cell -> the reader's outputs (`outputs` order), as float64 of the float32 values.
    pub fn compute(&self, cell: Cell<'_>, out: &mut [f64]) {
        let t = cell_text(cell);
        let (counts, len, missing) = text_v1::read_buckets_with(t.as_deref(), self.buckets, self.text);
        let mut v: Vec<(f64, usize)> = Vec::with_capacity(counts.len());
        let mut s = 0.0f64;
        for (b, n) in counts {
            let r = self.rows.get(b as usize).copied().unwrap_or(-1);
            if r >= 0 {
                let x = n as f64 * self.idf[b as usize] as f64;
                s += x * x;
                v.push((x, r as usize));
            }
        }
        let r = s.sqrt();
        let (k, c, st) = (self.projection, self.score, self.stored);
        for j in 0..k {
            out[j] = if s > 0.0 {
                let w = &self.proj[j * st..(j + 1) * st];
                let mut acc = 0.0f64;
                for &(x, q) in &v { acc += x * w[q] as f64; }
                (acc / r) as f32 as f64
            } else { 0.0 };
        }
        let mut z = [0.0f64; MAX_SCORE];
        for j in 0..c {
            let w = &self.score_w[j * st..(j + 1) * st];
            let mut acc = 0.0f64;
            for &(x, q) in &v { acc += x * w[q] as f64; }
            z[j] = (if s > 0.0 { acc / r } else { 0.0 }) + self.bias[j] as f64;
        }
        if self.centred {
            let mut tot = 0.0f64;
            for x in &z[..c] { tot += *x; }
            let mean = tot / c as f64;
            for x in &mut z[..c] { *x -= mean; }
        }
        for j in 0..c { out[k + j] = z[j] as f32 as f64; }
        out[k + c] = len as f64;
        out[k + c + 1] = if missing { 1.0 } else { 0.0 };
    }
}

/// The request's rows plus the readers' virtual columns for rows `start .. start + n` (computed once at creation).
pub struct NativeRows<'a> {
    inner: &'a dyn RowSource,
    header: Vec<String>,
    width: usize,
    start: usize,
    n: usize,
    m: usize,
    vals: Vec<f64>,
}

impl<'a> NativeRows<'a> {
    pub fn new(native: &Native, inner: &'a dyn RowSource, start: usize, n: usize) -> Result<NativeRows<'a>> {
        let ih = inner.header();
        let header = native.header(ih);
        let m = header.len() - ih.len();
        let size = n.checked_mul(m).filter(|v| *v <= crate::format::MAX_OUTPUT_ELEMENTS)
            .ok_or_else(|| err("native_text: output bound exceeded"))?;
        if start.checked_add(n).map_or(true, |e| e > inner.n_rows()) { return Err(err("native_text: row range")); }
        let src: Vec<Option<usize>> = native.readers.iter().map(|r| ih.iter().position(|h| *h == r.column)).collect();
        let mut vals = vec![0f64; size];
        for i in 0..n {
            let row = &mut vals[i * m..(i + 1) * m];
            let mut at = 0;
            for (r, s) in native.readers.iter().zip(&src) {
                let cell = s.map(|c| inner.cell(start + i, c)).unwrap_or(Cell::Missing);
                let w = r.outputs.len();
                r.compute(cell, &mut row[at..at + w]);
                at += w;
            }
        }
        Ok(NativeRows { inner, header, width: ih.len(), start, n, m, vals })
    }
}

impl RowSource for NativeRows<'_> {
    fn n_rows(&self) -> usize { self.inner.n_rows() }
    fn header(&self) -> &[String] { &self.header }
    fn cell(&self, row: usize, col: usize) -> Cell<'_> {
        if col < self.width {
            return self.inner.cell(row, col);
        }
        if row < self.start || row >= self.start + self.n { return Cell::Missing; }
        Cell::Num(self.vals[(row - self.start) * self.m + (col - self.width)])
    }
    fn vector_cell(&self, row: usize, col: usize) -> VectorCell<'_> {
        if col < self.width { self.inner.vector_cell(row, col) } else { VectorCell::Scalar(self.cell(row, col)) }
    }
}
