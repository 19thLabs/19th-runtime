//! The optional pattern sections of a binary tfp-model-v5 file (manifest `rate_patterns`, key kind `pattern` of
//! `tfp-rate-trees/1`; ../../FORMAT.md "Pattern sections"; reference: predict.py `RatePatterns`, `PatternSection`,
//! `rp_probabilities`). Each section holds count tables keyed by a 64-bit hash of the codes of a set of columns, and
//! either symmetric trees over the tables' rates or the mean of the tables' smoothed rates. A row: per section column a
//! code -> per table a key -> (rows, positives) -> the section's output, which then moves the file's logit of
//! classes[1] (`Model::answer_sections`). Sections apply after the rate trees, in list order. Their arrays
//! (`rate.pattern<i>.*`) belong to no network and are never quantized.

use crate::format::{Array, ArrayData};
use crate::prep::{FastLevels, RowSource};
use crate::rate_trees::BLOB_WIDTH;
use crate::text::{num, Cell};
use crate::{err, Result, Task};
use serde_json::Value as Json;
use std::collections::{BTreeMap, HashMap};

/// The manifest key of the sections.
pub const KEY: &str = "rate_patterns";
/// The prefix of the sections' arrays (`rate.pattern<i>.<name>`).
pub const PREFIX: &str = "rate.pattern";
pub const SPEC: &str = "tfp-rate-trees/1";
pub const KIND: &str = "pattern";
pub const HASH: &str = "mix64-v1";
pub const MAX_SECTIONS: usize = 8;
const MAX_COLUMNS: usize = 4096;
const MAX_TABLES: usize = 4096;
const MAX_DEPTH: i64 = 10;
const SEED: u64 = 0x345678;
const GOLDEN: u64 = 0x9E37_79B9_7F4A_7C15;
const MUL1: u64 = 0xBF58_476D_1CE4_E5B9;
const MUL2: u64 = 0x94D0_49BB_1331_11EB;
/// The mean form's rate is clipped to [CLIP, 1 - CLIP] before its logit.
const CLIP: f64 = 1e-6;
/// Rows read together: each row keeps its own order of operations (so its answer is the same bit for bit), and the
/// rows' independent hash chains, lookups and sums overlap in the processor.
pub const LANES: usize = 8;
/// A table whose columns have at most this many code combinations is looked up directly by its codes (its values
/// found at load with the same hash and search), ...
const DENSE_MAX: usize = 4096;
/// ... while the section's direct tables hold at most this many values in all.
const DENSE_TOTAL: usize = 1 << 20;

/// An array of a pattern section (`rate.pattern` prefix).
pub fn is_pattern_array(name: &str) -> bool {
    name.starts_with(PREFIX)
}

/// splitmix64's finaliser (wrapping).
#[inline]
pub fn mix(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(MUL1);
    x = (x ^ (x >> 27)).wrapping_mul(MUL2);
    x ^ (x >> 31)
}

/// Section column j's hashed value of a code: mix(code + (j + 1) * GOLDEN).
#[inline]
pub fn column_mix(code: u64, j: usize) -> u64 {
    mix(code.wrapping_add((j as u64 + 1).wrapping_mul(GOLDEN)))
}

fn req(ok: bool, msg: impl AsRef<str>) -> Result<()> {
    if ok { Ok(()) } else { Err(err(format!("rate patterns: {}", msg.as_ref()))) }
}

/// A whole JSON number from lo to hi (a JSON 1.0, a boolean or a text is refused).
fn int(v: Option<&Json>, lo: i64, hi: i64) -> Option<i64> {
    v.filter(|v| v.is_i64() || v.is_u64()).and_then(|v| v.as_i64()).filter(|x| lo <= *x && *x <= hi)
}

/// A finite JSON number.
fn number(v: Option<&Json>) -> Option<f64> {
    v.filter(|v| v.is_number()).and_then(|v| v.as_f64()).filter(|x| x.is_finite())
}

enum ColumnKind {
    /// The file's matching rule against these levels: 0 missing, 1..=V a level, V + 1 unseen.
    Categorical(FastLevels),
    /// 0 when missing, else 1 + the number of edges at or below the value (float64).
    Numeric(Vec<f64>),
    /// The exact-number form: 0 when missing, else q = rint(x * 100) (ties to even): 1 + its index among the stored
    /// values, or their count + 1 when it is not one of them.
    Exact(Vec<f64>),
}

struct Column {
    name: String,
    kind: ColumnKind,
}

/// A table as read from the file.
struct RawTable {
    columns: Vec<usize>,
    /// The stored keys of the three lists merged: sorted, strictly increasing (the top 32 bits where key_bits is 32).
    keys: Vec<u64>,
    rows: Vec<u32>,
    pos: Vec<u32>,
}

/// How a row finds a table's value: the mean form's smoothed rate (pos + alpha prior) / (rows + alpha), or the trees
/// form's rate float32(pos / rows) (kept as float64), or `Section::miss` for a key the table lacks.
enum Look {
    /// value = vals[sum_k code(columns[k]) * strides[k]]: every code combination's value, found at load.
    Dense { strides: Vec<u64>, vals: Vec<f64> },
    /// The stored keys with their values, sorted by key; the keys whose top `bits` bits (of key_bits) are b sit at
    /// dir[b]..dir[b + 1].
    Hashed { entries: Vec<(u64, f64)>, dir: Vec<u32>, shift: u32 },
}

struct Table {
    columns: Vec<usize>,
    keys: usize,
    look: Look,
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Combine {
    /// L + s * o (trees).
    Leftovers { s: f64 },
    /// w * L + (1 - w) * o (trees).
    Blend { w: f64 },
    /// w * L + (1 - w) * o, o = the logit of the mean smoothed rate (no trees).
    Mean { alpha: f64, w: f64 },
}

struct Trees {
    count: usize,
    depth: usize,
    /// count x depth table indexes; -1 is stored as `tables.len()` (a rate slot that is always 0 with border +inf).
    splits: Vec<u32>,
    /// count x depth borders (+inf where the split is -1).
    borders: Vec<f32>,
    /// count x 2^depth.
    leaves: Vec<f32>,
    scale: f64,
    bias: f64,
}

/// One validated pattern section.
pub struct Section {
    columns: Vec<Column>,
    /// 32: the tables hold the top 32 bits of the keys; 64: the keys.
    pub key_bits: u32,
    tables: Vec<Table>,
    /// The value of a key a table lacks: (0 + alpha prior) / (0 + alpha) (mean), float32(prior) (trees).
    miss: f64,
    /// Some table is hashed (the rows' column mixes are needed).
    hashed: bool,
    pub prior: f64,
    pub min_count: u32,
    pub combine: Combine,
    trees: Option<Trees>,
}

/// The validated `rate_patterns` sections of a file, in order.
pub struct RatePatterns {
    pub sections: Vec<Section>,
}

/// Where each section column is read from in one header: its raw column (the last of equal names), or absent.
pub struct PatternPlan {
    cols: Vec<Vec<Option<usize>>>,
}

/// Per-thread buffers for `RatePatterns::outputs_block`: per section column and lane, the code and the mix; per lane
/// and table, the trees' rates.
pub struct PatternScratch {
    codes: Vec<u64>,
    m: Vec<u64>,
    rates: Vec<f32>,
}

impl Section {
    fn from_json(s: &Json, arrays: &BTreeMap<String, &Array>, what: &str) -> Result<Section> {
        let rq = |ok: bool, msg: &str| req(ok, format!("{what}: {msg}"));
        let st = |k: &str| s.get(k).and_then(|v| v.as_str());
        rq(s.is_object() && st("spec") == Some(SPEC) && st("key_kind") == Some(KIND) && st("hash") == Some(HASH),
           &format!("needs spec {SPEC:?}, key_kind {KIND:?} and hash {HASH:?}"))?;
        rq(st("task") == Some("binary"), "only binary files carry pattern sections")?;
        // ---- columns
        let cols = s.get("columns").and_then(|c| c.as_array()).filter(|c| (1..=MAX_COLUMNS).contains(&c.len()));
        let cols = cols.ok_or_else(|| err(format!("rate patterns: {what}: columns: 1 to {MAX_COLUMNS} entries")))?;
        let mut columns = Vec::with_capacity(cols.len());
        for (i, c) in cols.iter().enumerate() {
            let name = c.get("name").and_then(|v| v.as_str()).filter(|_| c.is_object());
            let kind = c.get("kind").and_then(|v| v.as_str());
            rq(name.is_some() && matches!(kind, Some("categorical" | "numeric")),
               &format!("column {i}: a name and kind categorical or numeric"))?;
            let name = name.unwrap().to_string();
            if kind == Some("categorical") {
                let vocab = c.get("vocab").and_then(|v| v.as_array())
                    .and_then(|a| a.iter().map(|x| x.as_str()).collect::<Option<Vec<&str>>>())
                    .filter(|v| (v.len() as u64) < (1u64 << 31) - 2 && c.get("edges").is_none());
                let vocab = vocab.ok_or_else(|| err(format!("rate patterns: {what}: column {i}: vocab must be a list of strings")))?;
                columns.push(Column { name, kind: ColumnKind::Categorical(FastLevels::new(&vocab)) });
            } else if c.get("q100").is_some() {
                let q = c.get("q100").and_then(|v| v.as_array())
                    .filter(|a| (a.len() as u64) < (1u64 << 31) - 2 && c.get("vocab").is_none() && c.get("edges").is_none())
                    .and_then(|a| a.iter().map(|x| int(Some(x), -(1i64 << 53), 1i64 << 53).map(|v| v as f64))
                        .collect::<Option<Vec<f64>>>());
                let q = q.ok_or_else(|| err(format!("rate patterns: {what}: column {i}: q100 must be a list of whole numbers (|q| <= 2^53)")))?;
                rq(q.windows(2).all(|w| w[1] > w[0]), &format!("column {i}: q100 must be strictly increasing"))?;
                columns.push(Column { name, kind: ColumnKind::Exact(q) });
            } else {
                let edges = c.get("edges").and_then(|v| v.as_array())
                    .filter(|a| (a.len() as u64) < (1u64 << 31) - 2 && c.get("vocab").is_none())
                    .and_then(|a| a.iter().map(|x| number(Some(x))).collect::<Option<Vec<f64>>>());
                let edges = edges.ok_or_else(|| err(format!("rate patterns: {what}: column {i}: edges must be a list of finite numbers")))?;
                rq(edges.windows(2).all(|w| w[1] > w[0]), &format!("column {i}: edges must be strictly increasing"))?;
                columns.push(Column { name, kind: ColumnKind::Numeric(edges) });
            }
        }
        let prior = number(s.get("prior")).filter(|p| *p > 0.0 && *p < 1.0);
        let prior = prior.ok_or_else(|| err(format!("rate patterns: {what}: prior must be a number between 0 and 1")))?;
        let min_count = int(s.get("min_count"), 1, (1i64 << 31) - 1)
            .ok_or_else(|| err(format!("rate patterns: {what}: min_count must be a whole number of at least 1")))? as u32;
        // ---- blobs
        let blob = |name: &str| -> Result<&[i32]> {
            match arrays.get(name) {
                Some(a) if a.shape.len() == 2 && a.shape[1] == BLOB_WIDTH => match &a.data {
                    ArrayData::I32(v) => Ok(v.as_slice()),
                    _ => Err(err(format!("rate patterns: {what}: {name} must be int32 [rows, {BLOB_WIDTH}]"))),
                },
                _ => Err(err(format!("rate patterns: {what}: {name} must be int32 [rows, {BLOB_WIDTH}]"))),
            }
        };
        let key_bits = int(s.get("key_bits"), 32, 64).filter(|b| *b == 32 || *b == 64)
            .ok_or_else(|| err(format!("rate patterns: {what}: key_bits must be 32 (fingerprints: the top 32 bits) or 64")))? as u32;
        let cbytes = int(s.get("count_bytes"), 2, 4).filter(|b| *b == 2 || *b == 4)
            .ok_or_else(|| err(format!("rate patterns: {what}: count_bytes must be 2 or 4")))? as usize;
        let kw = blob("keys")?;
        let cw = blob("counts")?;
        let words = (key_bits / 32) as usize;
        let n_lanes = cw.len() * 4 / cbytes;
        // lane g of the counts blob: unsigned little-endian, cbytes bytes, inside the int32 words
        let lane = |g: usize| -> u32 {
            if cbytes == 4 { cw[g] as u32 } else { (cw[g / 2] as u32 >> (16 * (g % 2))) & 0xffff }
        };
        let tabs = s.get("tables").and_then(|t| t.as_array()).filter(|t| (1..=MAX_TABLES).contains(&t.len()));
        let tabs = tabs.ok_or_else(|| err(format!("rate patterns: {what}: tables: 1 to {MAX_TABLES} entries")))?;
        let mut tables = Vec::with_capacity(tabs.len());
        for (t, tb) in tabs.iter().enumerate() {
            rq(tb.is_object(), &format!("table {t}: an object"))?;
            let tc = tb.get("columns").and_then(|c| c.as_array()).filter(|c| (1..=MAX_COLUMNS).contains(&c.len()))
                .and_then(|c| c.iter().map(|j| int(Some(j), 0, columns.len() as i64 - 1).map(|j| j as usize))
                    .collect::<Option<Vec<usize>>>());
            let distinct = tc.as_ref().map_or(false, |c| {
                let mut s = c.clone();
                s.sort_unstable();
                s.windows(2).all(|w| w[0] != w[1])
            });
            rq(distinct, &format!("table {t}: columns must be distinct section column indexes"))?;
            let get = |k: &str| int(tb.get(k), 0, i64::MAX / 8).map(|v| v as usize);
            let (a, b, m, at, ca) = match (get("one_pos"), get("one_neg"), get("multi"), get("key_at"), get("count_at")) {
                (Some(a), Some(b), Some(m), Some(at), Some(ca)) => (a, b, m, at, ca),
                _ => return Err(err(format!("rate patterns: {what}: table {t}: one_pos, one_neg, multi, key_at and \
                                             count_at must be whole numbers >= 0"))),
            };
            let nk = a + b + m;
            rq(at + words * nk <= kw.len() && 2 * (ca + m) <= n_lanes, &format!("table {t}: keys outside the arrays"))?;
            let key = |k: usize| -> u64 {
                let w = at + words * k;
                if words == 1 { kw[w] as u32 as u64 } else { (kw[w] as u32 as u64) | ((kw[w + 1] as u32 as u64) << 32) }
            };
            let mut entries: Vec<(u64, u32, u32)> = Vec::with_capacity(nk);
            for (lo, hi) in [(0, a), (a, a + b), (a + b, nk)] {
                for k in lo..hi {
                    if k > lo {
                        rq(key(k) > key(k - 1), &format!("table {t}: each key list must be strictly increasing"))?;
                    }
                }
            }
            for k in 0..a { entries.push((key(k), 1, 1)); }
            for k in a..a + b { entries.push((key(k), 1, 0)); }
            for g in 0..m { entries.push((key(a + b + g), lane(2 * (ca + g)), lane(2 * (ca + g) + 1))); }
            rq(entries.iter().all(|&(_, r, p)| r >= min_count && p <= r),
               &format!("table {t}: counts must be rows >= min_count and 0 <= positives <= rows"))?;
            entries.sort_by_key(|e| e.0);
            rq(entries.windows(2).all(|w| w[1].0 > w[0].0), &format!("table {t}: a key in two lists"))?;
            tables.push(RawTable {
                columns: tc.unwrap(),
                keys: entries.iter().map(|e| e.0).collect(),
                rows: entries.iter().map(|e| e.1).collect(),
                pos: entries.iter().map(|e| e.2).collect(),
            });
        }
        // ---- combine
        let cb = s.get("combine").and_then(|c| c.as_object());
        let ckind = cb.and_then(|c| c.get("kind")).and_then(|v| v.as_str());
        rq(matches!(ckind, Some("trees" | "mean")), "combine.kind must be trees or mean")?;
        let cb = cb.unwrap();
        let keys_of = |c: &serde_json::Map<String, Json>| -> Vec<String> {
            let mut k: Vec<String> = c.keys().cloned().collect();
            k.sort();
            k
        };
        let names: Vec<&String> = arrays.keys().collect();
        let combine;
        let mut trees = None;
        if ckind == Some("mean") {
            let alpha = number(cb.get("alpha")).filter(|a| *a > 0.0);
            let w = number(cb.get("w")).filter(|w| (0.0..=1.0).contains(w));
            rq(keys_of(cb) == ["alpha", "kind", "w"] && alpha.is_some() && w.is_some(),
               "combine mean needs alpha > 0 and w from 0 to 1")?;
            combine = Combine::Mean { alpha: alpha.unwrap(), w: w.unwrap() };
            rq(names == ["counts", "keys"], "the mean form needs exactly the arrays keys and counts")?;
            rq(s.get("trees").is_none(), "the mean form has no trees")?;
        } else {
            let form = cb.get("form").and_then(|v| v.as_str());
            combine = match form {
                Some("leftovers") => {
                    let sv = number(cb.get("s"));
                    rq(keys_of(cb) == ["form", "kind", "s"] && sv.is_some(), "combine leftovers needs a finite s")?;
                    Combine::Leftovers { s: sv.unwrap() }
                }
                Some("blend") => {
                    let w = number(cb.get("w")).filter(|w| (0.0..=1.0).contains(w));
                    rq(keys_of(cb) == ["form", "kind", "w"] && w.is_some(), "combine blend needs w from 0 to 1")?;
                    Combine::Blend { w: w.unwrap() }
                }
                _ => return Err(err(format!("rate patterns: {what}: combine trees needs form leftovers or blend"))),
            };
            rq(names == ["borders", "counts", "keys", "leaves", "splits"],
               "the trees form needs exactly the arrays keys, counts, splits, borders and leaves")?;
            let tr = s.get("trees").filter(|t| t.is_object())
                .ok_or_else(|| err(format!("rate patterns: {what}: trees: an object")))?;
            let count = int(tr.get("count"), 1, 65536);
            let depth = int(tr.get("depth"), 0, MAX_DEPTH);
            rq(count.is_some() && depth.is_some(), &format!("trees: count 1 to 65536, depth 0 to {MAX_DEPTH}"))?;
            let (count, depth) = (count.unwrap() as usize, depth.unwrap() as usize);
            let (scale, bias) = (number(tr.get("scale")), number(tr.get("bias")));
            rq(scale.is_some() && bias.is_some(), "trees: finite scale and bias")?;
            let dd = depth.max(1);
            let nt = tables.len() as i64;
            let sa = arrays["splits"];
            let sv = match &sa.data { ArrayData::I32(v) => Some(v), _ => None };
            rq(sa.shape == [count, dd] && sv.map_or(false, |v| v.iter().all(|&x| x >= -1 && (x as i64) < nt))
               && (depth > 0 || sv.map_or(false, |v| v.iter().all(|&x| x == -1))),
               "splits must be int32 [trees, max(depth, 1)] of table indexes or -1 (depth 0: all -1)")?;
            let ba = arrays["borders"];
            let bv = match &ba.data { ArrayData::F32(v) => Some(v), _ => None };
            rq(ba.shape == [count, dd] && bv.map_or(false, |v| v.iter().all(|x| x.is_finite())),
               "borders must be finite float32 [trees, max(depth, 1)]")?;
            let la = arrays["leaves"];
            let lv = match &la.data { ArrayData::F32(v) => Some(v), _ => None };
            rq(la.shape == [count, 1usize << depth] && lv.map_or(false, |v| v.iter().all(|x| x.is_finite())),
               "leaves must be finite float32 [trees, 2^depth]")?;
            let (sv, bv) = (sv.unwrap(), bv.unwrap());
            let mut splits = Vec::with_capacity(count * depth);
            let mut borders = Vec::with_capacity(count * depth);
            for t in 0..count {
                for l in 0..depth {
                    let x = sv[t * dd + l];
                    if x < 0 {
                        splits.push(tables.len() as u32);
                        borders.push(f32::INFINITY);
                    } else {
                        splits.push(x as u32);
                        borders.push(bv[t * dd + l]);
                    }
                }
            }
            trees = Some(Trees { count, depth, splits, borders, leaves: lv.unwrap().clone(), scale: scale.unwrap(),
                                 bias: bias.unwrap() });
        }
        let (miss, value): (f64, Box<dyn Fn(u32, u32) -> f64>) = match combine {
            Combine::Mean { alpha, .. } => {
                let ap = alpha * prior;
                ((0.0 + ap) / (0.0 + alpha), Box::new(move |n, p| (p as f64 + ap) / (n as f64 + alpha)))
            }
            _ => (prior as f32 as f64, Box::new(|n, p| (p as f64 / n as f64) as f32 as f64)),
        };
        let mut sec = Section { columns, key_bits, tables: Vec::new(), miss, hashed: false, prior, min_count, combine,
                                trees };
        let radix: Vec<u64> = sec.columns.iter().map(|c| match &c.kind {
            ColumnKind::Categorical(l) => l.levels.unseen as u64 + 1,
            ColumnKind::Numeric(e) | ColumnKind::Exact(e) => e.len() as u64 + 2,
        }).collect();
        let mut dense_left = DENSE_TOTAL;
        sec.tables = tables.into_iter().map(|t| sec.prepare(t, &radix, &mut dense_left, &*value)).collect();
        sec.hashed = sec.tables.iter().any(|t| matches!(t.look, Look::Hashed { .. }));
        Ok(sec)
    }

    /// A table as read -> its lookup: direct by codes when its code combinations are few, else by key through a
    /// directory on the keys' top bits. Both give, for every row, the value the binary search of its key gives.
    fn prepare(&self, t: RawTable, radix: &[u64], dense_left: &mut usize, value: &dyn Fn(u32, u32) -> f64) -> Table {
        let find = |stored: u64| match t.keys.binary_search(&stored) {
            Ok(i) => value(t.rows[i], t.pos[i]),
            Err(_) => self.miss,
        };
        let combos = t.columns.iter().try_fold(1u64, |a, &j| a.checked_mul(radix[j]).filter(|&p| p <= DENSE_MAX as u64));
        if let Some(n) = combos.map(|n| n as usize).filter(|&n| n <= *dense_left) {
            *dense_left -= n;
            let k = t.columns.len();
            let mut strides = vec![1u64; k];
            for i in (0..k.saturating_sub(1)).rev() {
                strides[i] = strides[i + 1] * radix[t.columns[i + 1]];
            }
            let vals = (0..n as u64).map(|x| {
                let mut h = SEED;
                for (i, &j) in t.columns.iter().enumerate() {
                    h = mix(h ^ column_mix(x / strides[i] % radix[j], j));
                }
                find(if self.key_bits == 32 { h >> 32 } else { h })
            }).collect();
            return Table { columns: t.columns, keys: t.keys.len(), look: Look::Dense { strides, vals } };
        }
        let len = t.keys.len();
        let bits = if len == 0 { 0 } else { (usize::BITS - 1 - len.leading_zeros()).min(self.key_bits) };
        let shift = self.key_bits - bits;
        let mut dir = vec![0u32; (1usize << bits) + 1];
        for &k in &t.keys {
            dir[bucket(k, shift) + 1] += 1;
        }
        for b in 1..dir.len() {
            dir[b] += dir[b - 1];
        }
        let entries = (0..len).map(|i| (t.keys[i], value(t.rows[i], t.pos[i]))).collect();
        Table { columns: t.columns, keys: len, look: Look::Hashed { entries, dir, shift } }
    }

    pub fn n_tables(&self) -> usize {
        self.tables.len()
    }

    /// One row's code of section column j.
    #[inline]
    fn code(&self, cols: &[Option<usize>], rows: &dyn RowSource, r: usize, j: usize) -> u64 {
        let cell = cols[j].map_or(Cell::Missing, |i| rows.cell(r, i));
        match &self.columns[j].kind {
            ColumnKind::Categorical(levels) => levels.code(cell) as u64,
            ColumnKind::Numeric(edges) => {
                let x = num(cell);
                if !x.is_finite() { 0 } else { 1 + edges.partition_point(|&e| e <= x) as u64 }
            }
            ColumnKind::Exact(q) => {
                let x = num(cell);
                if !x.is_finite() {
                    0
                } else {
                    let v = (x * 100.0).round_ties_even();
                    let i = q.partition_point(|&e| e < v);
                    if i < q.len() && q[i] == v { i as u64 + 1 } else { q.len() as u64 + 1 }
                }
            }
        }
    }

    /// Rows r0..r0 + w (w <= LANES) -> codes[j * LANES + lane] and, when a table is hashed, the column mixes
    /// m[j * LANES + lane]; lanes from w on hold code 0.
    fn lanes(&self, cols: &[Option<usize>], rows: &dyn RowSource, r0: usize, w: usize, s: &mut PatternScratch) {
        for j in 0..self.columns.len() {
            for l in 0..LANES {
                let c = if l < w { self.code(cols, rows, r0 + l, j) } else { 0 };
                s.codes[j * LANES + l] = c;
                if self.hashed {
                    s.m[j * LANES + l] = column_mix(c, j);
                }
            }
        }
    }

    /// A table's full 64-bit key from one row's column mixes (m[j]: column j's mix).
    #[inline]
    fn key(t: &Table, m: &[u64]) -> u64 {
        let mut h = SEED;
        for &j in &t.columns {
            h = mix(h ^ m[j]);
        }
        h
    }

    /// Each lane's value of table t.
    #[inline]
    fn values(&self, t: &Table, s: &PatternScratch, v: &mut [f64; LANES]) {
        match &t.look {
            Look::Dense { strides, vals } => {
                let mut x = [0u64; LANES];
                for (&j, &st) in t.columns.iter().zip(strides) {
                    let c = &s.codes[j * LANES..(j + 1) * LANES];
                    for l in 0..LANES {
                        x[l] += c[l] * st;
                    }
                }
                for l in 0..LANES {
                    v[l] = vals[x[l] as usize];
                }
            }
            Look::Hashed { entries, dir, shift } => {
                let mut h = [SEED; LANES];
                for &j in &t.columns {
                    let m = &s.m[j * LANES..(j + 1) * LANES];
                    for l in 0..LANES {
                        h[l] = mix(h[l] ^ m[l]);
                    }
                }
                for l in 0..LANES {
                    let k = if self.key_bits == 32 { h[l] >> 32 } else { h[l] };
                    let b = bucket(k, *shift);
                    v[l] = self.miss;
                    for &(e, x) in &entries[dir[b] as usize..dir[b + 1] as usize] {
                        if e >= k {
                            if e == k { v[l] = x; }
                            break;
                        }
                    }
                }
            }
        }
    }

    /// The section's outputs for the rows in `s`'s lanes (`lanes` first): out[lane].
    fn outputs(&self, s: &mut PatternScratch, out: &mut [f64; LANES]) {
        let mut v = [0f64; LANES];
        match (self.combine, &self.trees) {
            (Combine::Mean { .. }, _) => {
                let mut acc = [0f64; LANES];
                for t in &self.tables {                                  // table order, from 0
                    self.values(t, s, &mut v);
                    for l in 0..LANES {
                        acc[l] = acc[l] + v[l];
                    }
                }
                for l in 0..LANES {
                    let q = (acc[l] / self.tables.len() as f64).clamp(CLIP, 1.0 - CLIP);
                    out[l] = (q / (1.0 - q)).ln();
                }
            }
            (_, Some(tr)) => {
                let w = self.tables.len() + 1;
                for (i, t) in self.tables.iter().enumerate() {
                    self.values(t, s, &mut v);
                    for l in 0..LANES {
                        s.rates[l * w + i] = v[l] as f32;
                    }
                }
                for l in 0..LANES {
                    s.rates[l * w + w - 1] = 0.0;
                }
                let d = tr.depth;
                let mut acc = [0f64; LANES];
                for t in 0..tr.count {                                   // tree order, from 0
                    let (sp, bo) = (&tr.splits[t * d..(t + 1) * d], &tr.borders[t * d..(t + 1) * d]);
                    let leaves = &tr.leaves[t << d..(t + 1) << d];
                    for l in 0..LANES {
                        let rates = &s.rates[l * w..(l + 1) * w];
                        let mut idx = 0usize;
                        for k in 0..d {
                            idx |= ((rates[sp[k] as usize] > bo[k]) as usize) << k;
                        }
                        acc[l] += leaves[idx] as f64;
                    }
                }
                for l in 0..LANES {
                    out[l] = tr.scale * acc[l] + tr.bias;
                }
            }
            _ => unreachable!("a trees section has trees"),
        }
    }

    /// The logit of classes[1] before this section and the section's output -> the logit after.
    #[inline]
    pub fn combine(&self, l: f64, o: f64) -> f64 {
        match self.combine {
            Combine::Leftovers { s } => l + s * o,
            Combine::Blend { w } | Combine::Mean { w, .. } => w * l + (1.0 - w) * o,
        }
    }
}

impl RatePatterns {
    /// Parse and check the sections. `m`: the file's manifest (it has the key `rate_patterns`); `task`: the file's
    /// task; `arrays`: the file's `rate.pattern<i>.*` arrays. Every malformed section is refused.
    pub fn from_model(m: &Json, task: Task, arrays: &BTreeMap<String, Array>) -> Result<RatePatterns> {
        req(m.get("format").and_then(|v| v.as_str()) == Some(crate::FORMAT_V5), "the sections need format tfp-model-v5")?;
        let two = m.get("classes").and_then(|c| c.as_array()).map_or(false, |c| c.len() == 2);
        req(task == Task::Binary && m.get("task").and_then(|v| v.as_str()) == Some("binary") && two,
            "the sections need a binary file")?;
        let secs = m.get(KEY).and_then(|v| v.as_array()).filter(|v| (1..=MAX_SECTIONS).contains(&v.len()))
            .ok_or_else(|| err(format!("rate patterns: rate_patterns: a list of 1 to {MAX_SECTIONS} sections")))?;
        let mut by: Vec<BTreeMap<String, &Array>> = (0..secs.len()).map(|_| BTreeMap::new()).collect();
        for (k, a) in arrays {
            let rest = &k[PREFIX.len()..];
            let parsed = rest.split_once('.').and_then(|(i, n)| {
                let ok_i = !i.is_empty() && i.bytes().all(|b| b.is_ascii_digit()) && (i == "0" || !i.starts_with('0'));
                let ok_n = !n.is_empty() && n.bytes().all(|b| b.is_ascii_lowercase());
                if ok_i && ok_n { i.parse::<usize>().ok().map(|i| (i, n)) } else { None }
            });
            match parsed {
                Some((i, n)) if i < secs.len() => { by[i].insert(n.to_string(), a); }
                _ => return Err(err(format!("rate patterns: array {k:?} belongs to no section"))),
            }
        }
        let sections = secs.iter().zip(&by).enumerate()
            .map(|(i, (s, a))| Section::from_json(s, a, &format!("section {i}")))
            .collect::<Result<Vec<Section>>>()?;
        Ok(RatePatterns { sections })
    }

    /// Sections, tables and keys, for a short description.
    pub fn describe(&self) -> String {
        let parts: Vec<String> = self.sections.iter().map(|s| {
            let c = match s.combine {
                Combine::Leftovers { s } => format!("trees, leftovers s {s}"),
                Combine::Blend { w } => format!("trees, blend w {w}"),
                Combine::Mean { alpha, w } => format!("mean, alpha {alpha}, w {w}"),
            };
            let tr = s.trees.as_ref().map_or(String::new(), |t| format!(", {} trees of depth {}", t.count, t.depth));
            format!("{} columns, {} tables ({} keys of {} bits){tr}, {c}", s.columns.len(), s.tables.len(),
                    s.tables.iter().map(|t| t.keys).sum::<usize>(), s.key_bits)
        }).collect();
        format!("{} section(s): {}", self.sections.len(), parts.join("; "))
    }

    /// Bytes the sections hold in memory (keys, counts, trees).
    pub fn bytes(&self) -> usize {
        self.sections.iter().map(|s| {
            s.tables.iter().map(|t| match &t.look {
                Look::Dense { strides, vals } => strides.len() * 8 + vals.len() * 8,
                Look::Hashed { entries, dir, .. } => entries.len() * 16 + dir.len() * 4,
            }).sum::<usize>()
                + s.trees.as_ref().map_or(0, |t| t.leaves.len() * 4 + t.splits.len() * 8)
        }).sum()
    }

    /// Section columns are read from the raw row by name (the last of equal header names wins); a column the rows
    /// lack is missing.
    pub fn plan(&self, header: &[String]) -> PatternPlan {
        let mut raw: HashMap<&str, usize> = HashMap::new();
        for (i, h) in header.iter().enumerate() {
            raw.insert(h.as_str(), i);
        }
        PatternPlan {
            cols: self.sections.iter()
                .map(|s| s.columns.iter().map(|c| raw.get(c.name.as_str()).copied()).collect()).collect(),
        }
    }

    pub fn scratch(&self) -> PatternScratch {
        let mc = self.sections.iter().map(|s| s.columns.len()).max().unwrap_or(0);
        let mt = self.sections.iter().map(|s| s.tables.len()).max().unwrap_or(0);
        PatternScratch { codes: vec![0; mc * LANES], m: vec![0; mc * LANES], rates: vec![0.0; (mt + 1) * LANES] }
    }

    /// The sections' outputs for rows start..start + n: out is n x sections (float64), row-major.
    pub fn outputs_block(&self, plan: &PatternPlan, rows: &dyn RowSource, start: usize, n: usize, s: &mut PatternScratch,
                         out: &mut [f64]) -> Result<()> {
        let k = self.sections.len();
        if plan.cols.len() != k || start.checked_add(n).map_or(true, |e| e > rows.n_rows())
            || n.checked_mul(k) != Some(out.len())
            || plan.cols.iter().flatten().flatten().any(|&i| i >= rows.header().len()) {
            return Err(err("rate patterns: block shape mismatch"));
        }
        let mut o = [0f64; LANES];
        for i in (0..n).step_by(LANES) {
            let w = LANES.min(n - i);
            for (q, sec) in self.sections.iter().enumerate() {
                sec.lanes(&plan.cols[q], rows, start + i, w, s);
                sec.outputs(s, &mut o);
                for l in 0..w {
                    out[(i + l) * k + q] = o[l];
                }
            }
        }
        Ok(())
    }

    /// Every table's full 64-bit keys of section `q` for each row (tests and diagnostics).
    pub fn keys_of(&self, q: usize, rows: &dyn RowSource) -> Vec<Vec<u64>> {
        let plan = self.plan(rows.header());
        let sec = &self.sections[q];
        (0..rows.n_rows()).map(|r| {
            let m: Vec<u64> = (0..sec.columns.len()).map(|j| column_mix(sec.code(&plan.cols[q], rows, r, j), j)).collect();
            sec.tables.iter().map(|t| Section::key(t, &m)).collect()
        }).collect()
    }

    /// Section `q` applied to a given logit of classes[1] per row (tests and diagnostics).
    pub fn apply_logit(&self, q: usize, rows: &dyn RowSource, file_logit: &[f64]) -> Vec<f64> {
        let plan = self.plan(rows.header());
        let sec = &self.sections[q];
        let mut s = self.scratch();
        let mut o = [0f64; LANES];
        (0..rows.n_rows()).map(|r| {
            sec.lanes(&plan.cols[q], rows, r, 1, &mut s);
            sec.outputs(&mut s, &mut o);
            sec.combine(file_logit[r], o[0])
        }).collect()
    }

    /// The sections in order applied to the logit before them, given their outputs for that row.
    #[inline]
    pub fn logit(&self, mut l: f64, outs: &[f64]) -> f64 {
        for (s, &o) in self.sections.iter().zip(outs) {
            l = s.combine(l, o);
        }
        l
    }
}

/// A stored key's directory bucket: its top bits (key_bits - shift of them).
#[inline]
fn bucket(k: u64, shift: u32) -> usize {
    if shift >= 64 { 0 } else { (k >> shift) as usize }
}

/// Final logit of classes[1] -> float32 probabilities softmax([0, L]), as exp(l - max - ln(sum exp(l - max))).
#[inline]
pub fn probabilities(l: f64, p: &mut [f32]) {
    let mx = l.max(0.0);
    let (a, b) = ((0.0 - mx).exp(), (l - mx).exp());
    let ls = (a + b).ln();
    p[0] = (0.0 - mx - ls).exp() as f32;
    p[1] = (l - mx - ls).exp() as f32;
}
