//! The optional leaf-wise trees section of a tfp-model-v5 file (manifest `leaf_trees`, spec `tfp-leaf-trees/1`;
//! ../../FORMAT.md "The leaf-wise trees section"; reference: predict.py `LeafTrees`). Uneven (LightGBM-style) trees
//! over the file's own columns: numbers as float64 and per-level values of a categorical column (a lookup). Each node
//! is LightGBM's numerical split: x <= threshold goes left, with a missing rule (none: NaN reads as 0.0; zero: |x| <=
//! 1e-35f or NaN goes the default way; NaN: NaN goes the default way). Leaves are float32, summed per output in tree
//! order. The outputs and the blend are the rate trees' (`rate_trees::blend_classes`, `blend_mean`), so a file carries
//! at most one of the two tree sections. The arrays (`leaf.*`) belong to no network and are never quantized.

use crate::format::{Array, ArrayData};
use crate::prep::{FastLevels, RowSource};
use crate::rate_patterns::LANES;
use crate::rate_trees::BLOB_WIDTH;
use crate::text::{num, Cell};
use crate::{err, Result, Task};
use serde_json::Value as Json;
use std::collections::{BTreeMap, HashMap};
use std::sync::OnceLock;

pub const SPEC: &str = "tfp-leaf-trees/1";
/// The manifest key of the section.
pub const KEY: &str = "leaf_trees";
/// The prefix of the section's arrays.
pub const PREFIX: &str = "leaf.";
pub const ARRAYS: [&str; 4] = ["leaf.doubles", "leaf.leaves", "leaf.nodes", "leaf.trees"];
const MAX_INPUTS: usize = 1024;
const MAX_THRESHOLDS: usize = 256;
const MAX_LEAVES: i64 = 1024;
const MAX_TREES: i64 = 1 << 20;
const MAX_DOUBLES: i64 = 1 << 26;
const MISSING_ZERO: u32 = 1;
const MISSING_NAN: u32 = 2;
/// LightGBM's kZeroThreshold (1e-35f as a double).
const ZERO: f64 = 1e-35f32 as f64;
const FLAG_NAN: u8 = 1;
const FLAG_ZERO: u8 = 2;
/// The leaf-mask tables (trees of 2 to 64 leaves; predict.py LT_TABLE_BYTES) stay below this, or are not built.
const TABLE_BYTES: usize = 64 << 20;

/// An array of the section (`leaf.` prefix).
pub fn is_leaf_array(name: &str) -> bool {
    name.starts_with(PREFIX)
}

fn req(ok: bool, msg: impl AsRef<str>) -> Result<()> {
    if ok { Ok(()) } else { Err(err(format!("leaf trees: {}", msg.as_ref()))) }
}

fn int(v: Option<&Json>, lo: i64, hi: i64) -> Option<i64> {
    v.filter(|v| v.is_i64() || v.is_u64()).and_then(|v| v.as_i64()).filter(|x| lo <= *x && *x <= hi)
}

/// A [rows, 1024] blob holding `count` values: rows = max(1, ceil(count / 1024)), the rest zero.
fn blob<'a, T: Copy + PartialEq + Default>(a: Option<&'a Array>, data: impl Fn(&'a Array) -> Option<&'a [T]>,
                                            count: usize, what: &str) -> Result<&'a [T]> {
    let rows = count.div_ceil(BLOB_WIDTH).max(1);
    let a = a.ok_or_else(|| err(format!("leaf trees: {what} is missing")))?;
    let v = data(a).filter(|_| a.shape == [rows, BLOB_WIDTH])
        .ok_or_else(|| err(format!("leaf trees: {what} must be [{rows}, {BLOB_WIDTH}] of its dtype")))?;
    req(v[count..].iter().all(|x| *x == T::default()), format!("{what}: the words past the last value must be 0"))?;
    Ok(&v[..count])
}

fn i32_data(a: &Array) -> Option<&[i32]> {
    match &a.data { ArrayData::I32(v) => Some(v.as_slice()), _ => None }
}

fn f32_data(a: &Array) -> Option<&[f32]> {
    match &a.data { ArrayData::F32(v) => Some(v.as_slice()), _ => None }
}

enum InputKind {
    /// The column's parsed number, float64 (NaN when missing).
    Number,
    /// values[code]: code 0 missing, 1..=V a level (the file's matching rule), V + 1 unseen.
    Lookup { levels: FastLevels, values: Vec<f64> },
}

struct Input {
    name: String,
    kind: InputKind,
    /// Sorted, strictly increasing, finite.
    thresholds: Vec<f64>,
}

/// A validated `tfp-leaf-trees/1` section.
pub struct LeafTrees {
    pub task: Task,
    /// D: the outputs per row (1 for binary and regression, the class count for multiclass).
    pub outputs: usize,
    /// w: the file's share of the blend; the trees get 1 - w (or 1.0 when `residual` is true).
    pub weight: f64,
    /// tfp-runtime-0.14 (`blend.rule == "residual"`): pure additive residual (`z/T + tree`, `mean + tree`, `w = 1.0`).
    pub residual: bool,
    inputs: Vec<Input>,
    /// Preorder node words, trees concatenated (bits: input 0-9, threshold 10-17, missing 18-19, default left 20,
    /// right is a leaf 21, internal nodes of the left subtree 22-31).
    nodes: Vec<u32>,
    leaves: Vec<f32>,
    /// Per tree: (output, first node, first leaf, leaves).
    trees: Vec<(u32, u32, u32, u32)>,
    bias: Vec<f64>,
    /// Built at the first request (None: over TABLE_BYTES, or no tree of 2 to 64 leaves).
    tables: OnceLock<Option<Tables>>,
}

/// QuickScorer leaf masks (predict.py `LeafTrees._leaf_tables`): for the trees of 2 to 64 leaves (their columns `col`),
/// per input a table [thresholds + 2][trees] of u64 masks: row r (rank r) is the AND, over the input's nodes that send
/// rank r right, of the mask clearing the node's left subtree's leaves; the last row is a NaN value's. A row's leaf in
/// a tree is the lowest bit left after ANDing its inputs' rows. A zero value on an input with zero-rule nodes walks.
struct Tables {
    /// Per tree: its column, or u32::MAX (walked).
    col: Vec<u32>,
    n: usize,
    /// Per input: (offset in data, NaN row) when a table exists.
    at: Vec<Option<(usize, usize)>>,
    data: Vec<u64>,
    zero_nodes: Vec<bool>,
}

/// Where each input's column is read from in one header (the last of equal names), or absent (missing).
pub struct LeafPlan {
    cols: Vec<Option<usize>>,
}

/// Per-thread buffers for `LeafTrees::outputs_block`: per lane and input, the rank and flags; per lane, the sums.
pub struct LeafScratch {
    rank: Vec<u32>,
    flags: Vec<u8>,
    acc: Vec<f64>,
    /// Per tree and lane: the leaf reached (within the tree).
    leaf: Vec<u32>,
    mask: Vec<u64>,
}

impl LeafTrees {
    /// Parse and check the section. `m`: the manifest (it has `leaf_trees`); `arrays`: the file's `leaf.*` arrays.
    pub fn from_model(m: &Json, task: Task, arrays: &BTreeMap<String, Array>) -> Result<LeafTrees> {
        let s = m.get(KEY).filter(|s| s.is_object()).ok_or_else(|| err("leaf trees: the section must be an object"))?;
        req(s.get("spec").and_then(|v| v.as_str()) == Some(SPEC), format!("the section needs spec {SPEC:?}"))?;
        req(m.get("format").and_then(|v| v.as_str()) == Some(crate::FORMAT_V5), "the section needs format tfp-model-v5")?;
        req(m.get(crate::rate_trees::KEY).is_none(), "a file carries at most one of rate_trees and leaf_trees")?;
        req(m.get(crate::linear_base::KEY).is_none(), "a file carries the linear base or leaf trees, not both")?;
        let tname = m.get("task").and_then(|v| v.as_str());
        let ok_task = matches!((task, tname), (Task::Binary, Some("binary")) | (Task::Multiclass, Some("multiclass"))
                               | (Task::Regression, Some("regression")));
        req(ok_task && s.get("task").and_then(|v| v.as_str()) == tname,
            "the section's task must be the file's: binary, multiclass or regression")?;
        let want = if task == Task::Multiclass { m.get("classes").and_then(|c| c.as_array()).map_or(0, |c| c.len()) } else { 1 };
        let d = int(s.get("outputs"), 1, 65536).map(|d| d as usize);
        req(d == Some(want), "outputs must be 1 (binary, regression) or the class count (multiclass)")?;
        let d = want;
        let rule = if task == Task::Regression { "mean_shift" } else { "logprob" };
        let blend = s.get("blend").and_then(|b| b.as_object());
        let (weight, residual) = match blend.filter(|b| b.len() == 2) {
            Some(b) if b.get("rule").and_then(|v| v.as_str()) == Some(rule) => {
                let w = b.get("weight").filter(|v| v.is_number()).and_then(|v| v.as_f64())
                    .filter(|w| (0.0..=1.0).contains(w))
                    .ok_or_else(|| err(format!("leaf trees: blend must be {{rule: {rule:?}, weight from 0 to 1}}")))?;
                (w, false)
            }
            Some(b) if b.get("rule").and_then(|v| v.as_str()) == Some("residual") => {
                let w = b.get("weight").filter(|v| v.is_number()).and_then(|v| v.as_f64())
                    .filter(|&w| w == 1.0)
                    .ok_or_else(|| err("leaf trees: residual blend must be {rule: \"residual\", weight: 1.0}"))?;
                (w, true)
            }
            _ => return Err(err(format!("leaf trees: blend must be {{rule: {rule:?}, weight from 0 to 1}} or {{rule: \"residual\", weight: 1.0}}"))),
        };
        let bias = s.get("bias").and_then(|b| b.as_array()).filter(|b| b.len() == d)
            .and_then(|b| b.iter().map(|x| x.as_f64().filter(|v| x.is_number() && v.is_finite())).collect::<Option<Vec<f64>>>())
            .ok_or_else(|| err("leaf trees: bias: D finite numbers"))?;
        let names: Vec<&str> = arrays.keys().map(|k| k.as_str()).collect();
        req(names == ARRAYS, format!("the section needs exactly the arrays {}", ARRAYS.join(", ")))?;

        // ---- trees: (output, leaves)
        let nt = int(s.get("trees"), 1, MAX_TREES).ok_or_else(|| err(format!("leaf trees: trees must be a whole number from 1 to {MAX_TREES}")))? as usize;
        let ta = &arrays["leaf.trees"];
        let tv = i32_data(ta).filter(|_| ta.shape == [nt, 2]).ok_or_else(|| err("leaf trees: leaf.trees must be int32 [trees, 2]"))?;
        let mut trees = Vec::with_capacity(nt);
        let (mut n_nodes, mut n_leaves) = (0usize, 0usize);
        for t in 0..nt {
            let (k, l) = (tv[2 * t] as i64, tv[2 * t + 1] as i64);
            req((0..d as i64).contains(&k), "a tree's output must be from 0 to outputs - 1")?;
            req((1..=MAX_LEAVES).contains(&l), format!("a tree has 1 to {MAX_LEAVES} leaves"))?;
            trees.push((k as u32, n_nodes as u32, n_leaves as u32, l as u32));
            n_nodes += l as usize - 1;
            n_leaves += l as usize;
        }
        let nodes: Vec<u32> = blob(arrays.get("leaf.nodes"), i32_data, n_nodes, "leaf.nodes")?.iter().map(|&w| w as u32).collect();
        let leaves = blob(arrays.get("leaf.leaves"), f32_data, n_leaves, "leaf.leaves")?.to_vec();
        req(leaves.iter().all(|x| x.is_finite()), "leaves must be finite")?;

        // ---- inputs
        let n_doubles = int(s.get("doubles"), 0, MAX_DOUBLES).ok_or_else(|| err("leaf trees: doubles must be a whole number from 0"))? as usize;
        let dw = blob(arrays.get("leaf.doubles"), i32_data, 2 * n_doubles, "leaf.doubles")?;
        let dbl: Vec<f64> = (0..n_doubles).map(|i| f64::from_bits((dw[2 * i] as u32 as u64) | ((dw[2 * i + 1] as u32 as u64) << 32))).collect();
        let mcols = m.get("columns").and_then(|c| c.as_array()).map(|c| c.as_slice()).unwrap_or(&[]);
        let ins = s.get("inputs").and_then(|v| v.as_array()).filter(|v| (1..=MAX_INPUTS).contains(&v.len()))
            .ok_or_else(|| err(format!("leaf trees: inputs: 1 to {MAX_INPUTS} entries")))?;
        let mut inputs = Vec::with_capacity(ins.len());
        for (i, e) in ins.iter().enumerate() {
            let o = e.as_object().ok_or_else(|| err(format!("leaf trees: input {i}: an object")))?;
            let kind = o.get("kind").and_then(|v| v.as_str());
            req(matches!(kind, Some("number" | "lookup")), format!("input {i}: kind number or lookup"))?;
            let lookup = kind == Some("lookup");
            let allowed: &[&str] = if lookup { &["at", "column", "kind", "thresholds", "values_at", "vocab"] } else { &["at", "column", "kind", "thresholds"] };
            req(o.keys().all(|k| allowed.contains(&k.as_str())) && ["at", "column", "thresholds"].iter().all(|k| o.contains_key(*k))
                && (!lookup || o.contains_key("values_at")), format!("input {i}: unknown or missing keys"))?;
            let j = int(o.get("column"), 0, mcols.len() as i64 - 1).ok_or_else(|| err(format!("leaf trees: input {i}: column out of range")))? as usize;
            let mk = mcols[j].get("kind").and_then(|v| v.as_str());
            req(mk == Some(if lookup { "categorical" } else { "numeric" }),
                format!("input {i}: a {} input reads a {} column", kind.unwrap(), if lookup { "categorical" } else { "numeric" }))?;
            let name = mcols[j].get("name").and_then(|v| v.as_str()).ok_or_else(|| err(format!("leaf trees: input {i}: the column has no name")))?.to_string();
            let nthr = int(o.get("thresholds"), 0, MAX_THRESHOLDS as i64);
            let at = int(o.get("at"), 0, MAX_DOUBLES);
            let (nthr, at) = match (nthr, at) {
                (Some(n), Some(a)) if (a + n) as usize <= n_doubles => (n as usize, a as usize),
                _ => return Err(err(format!("leaf trees: input {i}: thresholds outside leaf.doubles"))),
            };
            let thresholds = dbl[at..at + nthr].to_vec();
            req(thresholds.iter().all(|x| x.is_finite()) && thresholds.windows(2).all(|w| w[1] > w[0]),
                format!("input {i}: thresholds must be finite and strictly increasing"))?;
            let kind = if lookup {
                let vocab = o.get("vocab").or_else(|| mcols[j].get("vocab")).and_then(|v| v.as_array())
                    .and_then(|a| a.iter().map(|x| x.as_str()).collect::<Option<Vec<&str>>>())
                    .filter(|v| (v.len() as u64) < (1u64 << 31) - 2)
                    .ok_or_else(|| err(format!("leaf trees: input {i}: vocab must be a list of strings")))?;
                let nv = vocab.len() + 2;
                let va = int(o.get("values_at"), 0, MAX_DOUBLES).map(|v| v as usize).filter(|v| v + nv <= n_doubles)
                    .ok_or_else(|| err(format!("leaf trees: input {i}: values outside leaf.doubles")))?;
                let values = dbl[va..va + nv].to_vec();
                req(values.iter().all(|x| !x.is_infinite()), format!("input {i}: values must be finite or NaN"))?;
                InputKind::Lookup { levels: FastLevels::new(&vocab), values }
            } else {
                InputKind::Number
            };
            inputs.push(Input { name, kind, thresholds });
        }

        // ---- nodes: fields in range; each tree's nodes one preorder tree
        for &w in &nodes {
            let inp = (w & 1023) as usize;
            req(inp < inputs.len(), "a node's input is out of range")?;
            req((((w >> 10) & 255) as usize) < inputs[inp].thresholds.len(), "a node's threshold index is past its input's thresholds")?;
            req((w >> 18) & 3 <= MISSING_NAN, "a node's missing rule must be 0 (none), 1 (zero) or 2 (NaN)")?;
        }
        let mut stack: Vec<(usize, usize)> = Vec::new();
        for (t, &(_, off, _, l)) in trees.iter().enumerate() {
            let (off, n) = (off as usize, l as usize - 1);
            if n == 0 { continue; }
            stack.clear();
            stack.push((0, n));
            while let Some((i, end)) = stack.pop() {
                let w = nodes[off + i];
                let (c, r) = ((w >> 22) as usize, (w >> 21) & 1 == 1);
                req(i + 1 + c <= end, format!("tree {t}: a left subtree runs past its tree"))?;
                if c > 0 { stack.push((i + 1, i + 1 + c)); }
                if r {
                    req(i + 1 + c == end, format!("tree {t}: nodes left over after a right leaf"))?;
                } else {
                    req(i + 1 + c < end, format!("tree {t}: a right child that is no node"))?;
                    stack.push((i + 1 + c, end));
                }
            }
        }
        Ok(LeafTrees { task, outputs: d, weight, residual, inputs, nodes, leaves, trees, bias, tables: OnceLock::new() })
    }

    pub fn describe(&self) -> String {
        format!("{} trees, {} leaves, {} inputs, {} outputs, w {}", self.trees.len(), self.leaves.len(),
                self.inputs.len(), self.outputs, self.weight)
    }

    /// Bytes the section holds in memory.
    pub fn bytes(&self) -> usize {
        self.nodes.len() * 4 + self.leaves.len() * 4 + self.trees.len() * 16
            + self.inputs.iter().map(|x| x.thresholds.len() * 8 + match &x.kind {
                InputKind::Lookup { values, .. } => values.len() * 8,
                InputKind::Number => 0,
            }).sum::<usize>()
    }

    /// Inputs read their raw column by name (the last of equal header names wins); a column the rows lack is missing.
    pub fn plan(&self, header: &[String]) -> LeafPlan {
        let mut raw: HashMap<&str, usize> = HashMap::new();
        for (i, h) in header.iter().enumerate() {
            raw.insert(h.as_str(), i);
        }
        LeafPlan { cols: self.inputs.iter().map(|x| raw.get(x.name.as_str()).copied()).collect() }
    }

    pub fn scratch(&self) -> LeafScratch {
        let ni = self.inputs.len();
        LeafScratch { rank: vec![0; ni * LANES], flags: vec![0; ni * LANES], acc: vec![0.0; self.outputs * LANES],
                      leaf: vec![0; self.trees.len() * LANES], mask: Vec::new() }
    }

    fn build_tables(&self) -> Option<Tables> {
        let mut col = vec![u32::MAX; self.trees.len()];
        let mut n = 0usize;
        for (t, &(_, _, _, l)) in self.trees.iter().enumerate() {
            if (2..=64).contains(&l) { col[t] = n as u32; n += 1; }
        }
        let rows: usize = self.inputs.iter().map(|x| x.thresholds.len() + 2).sum();
        if n == 0 || rows.checked_mul(n * 8).map_or(true, |b| b > TABLE_BYTES) { return None; }
        // each node of a table tree: (input, threshold index, rule, default left, column, mask)
        let mut on: Vec<Vec<(u32, u32, bool, usize, u64)>> = vec![Vec::new(); self.inputs.len()];
        let mut stack: Vec<(usize, usize, usize)> = Vec::new();
        for (t, &(_, off, _, l)) in self.trees.iter().enumerate() {
            if col[t] == u32::MAX { continue; }
            stack.clear();
            stack.push((0, l as usize - 1, 0));
            while let Some((i, end, b)) = stack.pop() {
                let w = self.nodes[off as usize + i];
                let c = (w >> 22) as usize;
                let mask = !((((1u64 << (c + 1)) - 1)) << b);
                on[(w & 1023) as usize].push(((w >> 10) & 255, (w >> 18) & 3, (w >> 20) & 1 == 1, col[t] as usize, mask));
                if c > 0 { stack.push((i + 1, i + 1 + c, b)); }
                if (w >> 21) & 1 == 0 { stack.push((i + 1 + c, end, b + c + 1)); }
            }
        }
        let mut data = Vec::with_capacity(rows * n);
        let mut at = Vec::with_capacity(self.inputs.len());
        let mut zero_nodes = vec![false; self.inputs.len()];
        for (i, x) in self.inputs.iter().enumerate() {
            if on[i].is_empty() { at.push(None); continue; }
            let nt = x.thresholds.len();
            let o = data.len();
            data.resize(o + (nt + 2) * n, !0u64);
            for &(k, _, _, c, m) in &on[i] {
                data[o + (k as usize + 1) * n + c] &= m;                 // rank > k: the node goes right
            }
            for r in 1..=nt {
                for c in 0..n {
                    let prev = data[o + (r - 1) * n + c];
                    data[o + r * n + c] &= prev;
                }
            }
            let r0 = x.thresholds.partition_point(|&t| t < 0.0) as u32;
            for &(k, mt, dl, c, m) in &on[i] {
                let right = if mt == 0 { r0 > k } else { !dl };
                if right { data[o + (nt + 1) * n + c] &= m; }
                zero_nodes[i] |= mt == MISSING_ZERO;
            }
            at.push(Some((o, nt + 1)));
        }
        Some(Tables { col, n, at, data, zero_nodes })
    }

    /// One row's inputs -> lane l: per input the rank (#thresholds below the value; NaN reads as 0.0) and flags.
    fn lane(&self, plan: &LeafPlan, rows: &dyn RowSource, r: usize, s: &mut LeafScratch, l: usize) {
        let ni = self.inputs.len();
        for (i, x) in self.inputs.iter().enumerate() {
            let cell = plan.cols[i].map_or(Cell::Missing, |c| rows.cell(r, c));
            let v = match &x.kind {
                InputKind::Number => num(cell),
                InputKind::Lookup { levels, values } => values[levels.code(cell) as usize],
            };
            let nan = v.is_nan();
            let v0 = if nan { 0.0 } else { v };
            s.rank[l * ni + i] = x.thresholds.partition_point(|&t| t < v0) as u32;
            s.flags[l * ni + i] = (nan as u8) * FLAG_NAN | ((nan || v0.abs() <= ZERO) as u8) * FLAG_ZERO;
        }
    }

    /// The trees' outputs for rows start..start + n: out is n x D (float64), row-major. Rows go 8 at a time, each
    /// walking every tree; each row's leaves are summed per output in tree order from 0, then plus bias.
    pub fn outputs_block(&self, plan: &LeafPlan, rows: &dyn RowSource, start: usize, n: usize, s: &mut LeafScratch,
                         out: &mut [f64]) -> Result<()> {
        let d = self.outputs;
        if plan.cols.len() != self.inputs.len() || start.checked_add(n).map_or(true, |e| e > rows.n_rows())
            || n.checked_mul(d) != Some(out.len()) || plan.cols.iter().flatten().any(|&i| i >= rows.header().len()) {
            return Err(err("leaf trees: block shape mismatch"));
        }
        let ni = self.inputs.len();
        let tab = self.tables.get_or_init(|| self.build_tables()).as_ref();
        for i0 in (0..n).step_by(LANES) {
            let w = LANES.min(n - i0);
            for l in 0..w {
                self.lane(plan, rows, start + i0 + l, s, l);
            }
            // 1. table trees: each plain lane's leaf from its inputs' mask rows; walked: the other trees, and every tree
            //    of a lane with a zero value on an input that has zero-rule nodes
            let mut odd = [true; LANES];
            if let Some(tb) = tab {
                s.mask.resize(tb.n, 0);
                for l in 0..w {
                    odd[l] = (0..ni).any(|i| tb.zero_nodes[i] && s.flags[l * ni + i] & (FLAG_ZERO | FLAG_NAN) == FLAG_ZERO);
                    if odd[l] { continue; }
                    s.mask.iter_mut().for_each(|m| *m = !0u64);
                    for (i, a) in tb.at.iter().enumerate() {
                        let Some((o, nan_row)) = *a else { continue };
                        let r = if s.flags[l * ni + i] & FLAG_NAN != 0 { nan_row } else { s.rank[l * ni + i] as usize };
                        let row = &tb.data[o + r * tb.n..o + (r + 1) * tb.n];
                        for (m, &v) in s.mask.iter_mut().zip(row) { *m &= v; }
                    }
                    let nt = self.trees.len();
                    for (t, &c) in tb.col.iter().enumerate() {
                        if c != u32::MAX { s.leaf[l * nt + t] = s.mask[c as usize].trailing_zeros(); }
                    }
                }
            }
            // 2. walks: every lane in lockstep, without branches on the data (the next node and first leaf are selected
            //    arithmetically), so the walks overlap; a finished lane stays put
            let nt = self.trees.len();
            for (t, &(_, off, _, nl)) in self.trees.iter().enumerate() {
                let off = off as usize;
                let tabled = tab.map_or(false, |tb| tb.col[t] != u32::MAX);
                let mut done = [true; LANES];
                let mut open = 0;
                for l in 0..w {
                    if nl > 1 && !(tabled && !odd[l]) { done[l] = false; open += 1; } else if nl == 1 { s.leaf[l * nt + t] = 0; }
                }
                let mut pos = [0usize; LANES];
                let mut base = [0usize; LANES];
                while open > 0 {
                    for l in 0..LANES {
                        let act = !done[l] as usize;
                        let nw = self.nodes[off + pos[l]];
                        let inp = (nw & 1023) as usize;
                        let mt = (nw >> 18) & 3;
                        let f = s.flags[l * ni + inp] as u32;
                        let dflt = ((mt == MISSING_ZERO) as u32 & (f >> 1)) | ((mt == MISSING_NAN) as u32 & f & FLAG_NAN as u32);
                        let cmp = (s.rank[l * ni + inp] <= (nw >> 10) & 255) as u32;
                        let gl = ((dflt & (nw >> 20)) | ((dflt ^ 1) & cmp)) & 1;
                        let cl = (nw >> 22) as usize;
                        let right = (gl ^ 1) as usize;
                        let fin = ((gl == 1) & (cl == 0)) | ((gl == 0) & ((nw >> 21) & 1 == 1));
                        pos[l] += act * (1 - fin as usize) * (1 + right * cl);
                        base[l] += act * right * (cl + 1);
                        open -= act * fin as usize;
                        if act == 1 && fin { s.leaf[l * nt + t] = base[l] as u32; }
                        done[l] |= fin;
                    }
                }
            }
            // 3. sums: per row and output, the leaves in tree order from 0, then the bias
            s.acc.iter_mut().for_each(|a| *a = 0.0);
            for l in 0..w {
                let acc = &mut s.acc[l * d..(l + 1) * d];
                let lv = &s.leaf[l * nt..(l + 1) * nt];
                for (t, &(k, _, loff, _)) in self.trees.iter().enumerate() {
                    acc[k as usize] += self.leaves[loff as usize + lv[t] as usize] as f64;
                }
            }
            for l in 0..w {
                for k in 0..d {
                    out[(i0 + l) * d + k] = s.acc[l * d + k] + self.bias[k];
                }
            }
        }
        Ok(())
    }
}
