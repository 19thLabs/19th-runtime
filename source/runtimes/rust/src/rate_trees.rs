//! The optional rate-trees section of a tfp-model-v5 file (manifest `rate_trees`, spec `tfp-rate-trees/1`;
//! ../../FORMAT.md "The rate-trees section"; reference: predict.py `RateTrees`, `rt_blend_classes`). It holds count
//! tables keyed by the file's own input codes and symmetric (oblivious) trees over the rates those counts give. A row:
//! section inputs -> per projection a mixed-radix key -> its bucket counts -> rates -> binary features -> trees ->
//! outputs, which are then blended with the file's answer (`blend_classes`, `blend_mean`). The section's arrays
//! (`rate.*`) belong to no network and are never quantized.

use crate::format::{Array, ArrayData};
use crate::prep::{FastLevels, RowSource};
use crate::rate_patterns::LANES;
use crate::text::{num, Cell};
use crate::{err, Result, Task};
use serde_json::Value as Json;
use std::collections::{BTreeMap, HashMap};

pub const SPEC: &str = "tfp-rate-trees/1";
/// The manifest key of the section.
pub const KEY: &str = "rate_trees";
/// The prefix of the section's arrays.
pub const PREFIX: &str = "rate.";
pub const ARRAYS: [&str; 6] = ["rate.keys", "rate.counts", "rate.features", "rate.borders", "rate.splits", "rate.leaves"];
/// `rate.keys` / `rate.counts` are int32 [rows, 1024], so every container dimension stays at most 65,536.
pub const BLOB_WIDTH: usize = 1024;
const MAX_ELEMENTS: usize = 4;
const MAX_BUCKETS: i64 = 256;
const MAX_DEPTH: i64 = 10;
const FEATURE_RATE: i32 = 0;
const FEATURE_NUMBER: i32 = 1;
const FEATURE_ONEHOT: i32 = 2;

/// An array of the section (`rate.` prefix).
pub fn is_rate_array(name: &str) -> bool {
    name.starts_with(PREFIX)
}

fn req(ok: bool, msg: impl AsRef<str>) -> Result<()> {
    if ok { Ok(()) } else { Err(err(format!("rate trees: {}", msg.as_ref()))) }
}

/// A whole JSON number from lo to hi (a JSON 1.0, a boolean or a text is refused).
fn int(v: Option<&Json>, lo: i64, hi: i64, what: &str) -> Result<i64> {
    let x = v.filter(|v| v.is_i64() || v.is_u64()).and_then(|v| v.as_i64());
    match x {
        Some(x) if lo <= x && x <= hi => Ok(x),
        _ => Err(err(format!("rate trees: {what} must be a whole number from {lo} to {hi}"))),
    }
}

/// A finite JSON number.
fn number(v: Option<&Json>, what: &str) -> Result<f64> {
    v.filter(|v| v.is_number()).and_then(|v| v.as_f64()).filter(|x| x.is_finite())
        .ok_or_else(|| err(format!("rate trees: {what} must be a finite number")))
}

/// A finite JSON number that stays finite as float32, returned as float32 (round to nearest even).
fn number_f32(v: Option<&Json>, what: &str) -> Result<f32> {
    let x = number(v, what)?;
    req((x as f32).is_finite(), format!("{what} must fit float32"))?;
    Ok(x as f32)
}

fn i32s<'a>(a: &'a Array, what: &str) -> Result<&'a [i32]> {
    match &a.data { ArrayData::I32(v) => Ok(v), _ => Err(err(format!("rate trees: {what} must be int32"))) }
}

fn f32s<'a>(a: &'a Array, what: &str) -> Result<&'a [f32]> {
    match &a.data { ArrayData::F32(v) => Ok(v), _ => Err(err(format!("rate trees: {what} must be float32"))) }
}

enum ColumnKind {
    /// The file's matching rule against these levels: 0 missing, 1..=V a level, V + 1 unseen.
    Categorical(FastLevels),
    Numeric,
}

struct Column {
    name: String,
    kind: ColumnKind,
}

#[derive(Clone, Copy)]
enum Element {
    /// The code of categorical section column `col`; radix V + 2.
    Cat { col: usize, radix: u64 },
    /// 1 when float32(x) > border for numeric section column `col` (missing: 0); radix 2.
    Bit { col: usize, border: f32 },
    /// 1 when the code of categorical section column `col` equals `code`; radix 2.
    OneHot { col: usize, code: u64 },
}

struct Projection {
    elements: Vec<Element>,
    /// Sorted, strictly increasing keys.
    keys: Vec<u64>,
    /// keys.len() x B counts, row-major.
    counts: Vec<u32>,
    /// How a key finds its index in `keys` (the binary search's answer, faster).
    index: KeyIndex,
}

/// A projection's key -> index of that key in `keys`.
enum KeyIndex {
    /// A small key space: slot[key] is the index, or NONE.
    Direct(Vec<u32>),
    /// The keys whose top bits (of the key space's) are b sit at dir[b]..dir[b + 1].
    Dir { dir: Vec<u32>, shift: u32 },
}

const NONE: u32 = u32::MAX;
/// A projection whose key space has at most this many keys is indexed directly, ...
const DIRECT_MAX: u128 = 1 << 16;
/// ... while the section's direct indexes hold at most this many slots in all.
const DIRECT_TOTAL: usize = 1 << 21;

impl KeyIndex {
    fn new(keys: &[u64], space: u128, direct_left: &mut usize) -> KeyIndex {
        if space <= DIRECT_MAX && space as usize <= *direct_left {
            *direct_left -= space as usize;
            let mut slot = vec![NONE; space as usize];
            for (i, &k) in keys.iter().enumerate() {
                slot[k as usize] = i as u32;
            }
            return KeyIndex::Direct(slot);
        }
        let space_bits = 128 - (space - 1).leading_zeros();          // keys < 2^space_bits (space >= 2 here)
        let n = keys.len();
        let bits = if n == 0 { 0 } else { (usize::BITS - 1 - n.leading_zeros()).min(space_bits) };
        let shift = space_bits - bits;
        let mut dir = vec![0u32; (1usize << bits) + 1];
        for &k in keys {
            dir[(k >> shift) as usize + 1] += 1;
        }
        for b in 1..dir.len() {
            dir[b] += dir[b - 1];
        }
        KeyIndex::Dir { dir, shift }
    }

    /// The index of `key` in `keys`, as keys.binary_search(&key).ok().
    #[inline]
    fn find(&self, keys: &[u64], key: u64) -> Option<usize> {
        match self {
            KeyIndex::Direct(slot) => slot.get(key as usize).copied().filter(|&i| i != NONE).map(|i| i as usize),
            KeyIndex::Dir { dir, shift } => {
                let b = if *shift >= 64 { 0 } else { (key >> shift) as usize };
                if b + 1 >= dir.len() {
                    return None;
                }
                let (lo, hi) = (dir[b] as usize, dir[b + 1] as usize);
                keys[lo..hi].iter().position(|&k| k >= key).filter(|&i| keys[lo + i] == key).map(|i| lo + i)
            }
        }
    }
}

struct Rate {
    projection: usize,
    numerator: Vec<f64>,
    prior_num: f64,
    prior_den: f64,
    /// None: the denominator is the row's count total; else the stored number.
    denominator: Option<f64>,
    shift: f64,
    scale: f64,
}

#[derive(Clone, Copy)]
enum Feature {
    /// rate value (float32) > border.
    Rate { rate: usize, border: f32 },
    /// float32(x) > border (NaN gives 0).
    Number { col: usize, border: f32 },
    /// code == code.
    OneHot { col: usize, code: u64 },
}

/// A validated `tfp-rate-trees/1` section.
pub struct RateTrees {
    pub task: Task,
    /// D: the trees' outputs per row (1 for binary and regression, the class count for multiclass).
    pub outputs: usize,
    /// w: the file's share of the blend; the trees get 1 - w.
    pub weight: f64,
    pub buckets: usize,
    columns: Vec<Column>,
    projections: Vec<Projection>,
    rates: Vec<Rate>,
    features: Vec<Feature>,
    /// T x depth feature indexes; -1 is stored as `features.len()` (a bit that is always 0).
    splits: Vec<u32>,
    pub trees: usize,
    pub depth: usize,
    /// T x 2^depth x D.
    leaves: Vec<f32>,
    scale: f64,
    bias: Vec<f64>,
}

/// Where each section column is read from in one header: its raw column (the last of equal names), or absent (missing).
pub struct RatePlan {
    cols: Vec<Option<usize>>,
}

/// Per-thread buffers for `RateTrees::outputs_block`; `bits` and `acc` hold LANES rows (lane-major).
pub struct RateScratch {
    codes: Vec<u64>,
    nums: Vec<f32>,
    /// Per projection: the row of its counts, or None (key absent, or an unseen code).
    hit: Vec<Option<usize>>,
    values: Vec<f32>,
    bits: Vec<u8>,
    acc: Vec<f64>,
}

impl RateTrees {
    /// Parse and check the section. `m`: the file's manifest (it has the key `rate_trees`); `task`: the file's task;
    /// `arrays`: the file's `rate.*` arrays. Every malformed section is refused.
    pub fn from_model(m: &Json, task: Task, arrays: &BTreeMap<String, Array>) -> Result<RateTrees> {
        let s = m.get(KEY).filter(|s| s.is_object());
        req(s.and_then(|s| s.get("spec")).and_then(|v| v.as_str()) == Some(SPEC), format!("the section needs spec {SPEC:?}"))?;
        let s = s.unwrap();
        req(m.get("format").and_then(|v| v.as_str()) == Some(crate::FORMAT_V5), "the section needs format tfp-model-v5")?;
        let task_name = match task {
            Task::Binary => "binary",
            Task::Multiclass => "multiclass",
            Task::Regression => "regression",
            _ => "",
        };
        req(!task_name.is_empty() && s.get("task").and_then(|v| v.as_str()) == Some(task_name),
            "the section's task must be the file's: binary, multiclass or regression")?;
        let d_out = int(s.get("outputs"), 1, 65536, "outputs")? as usize;
        let want = if task == Task::Multiclass {
            m.get("classes").and_then(|c| c.as_array()).map_or(0, |c| c.len())
        } else {
            1
        };
        req(d_out == want, "outputs must be 1 (binary, regression) or the class count (multiclass)")?;
        let rule = if task == Task::Regression { "mean_shift" } else { "logprob" };
        let blend = s.get("blend").filter(|b| b.is_object());
        req(blend.and_then(|b| b.get("rule")).and_then(|v| v.as_str()) == Some(rule), format!("blend.rule must be {rule:?}"))?;
        let weight = number(blend.and_then(|b| b.get("weight")), "blend.weight")?;
        req((0.0..=1.0).contains(&weight), "blend.weight must be from 0 to 1")?;
        req(arrays.len() == ARRAYS.len() && ARRAYS.iter().all(|k| arrays.contains_key(*k)),
            format!("the section needs exactly the arrays {}", ARRAYS.join(", ")))?;

        // ---- columns
        let mcols = m.get("columns").and_then(|c| c.as_array()).map(|a| a.as_slice()).unwrap_or(&[]);
        let cols = s.get("columns").and_then(|c| c.as_array()).filter(|c| (1..=4096).contains(&c.len()));
        let cols = cols.ok_or_else(|| err("rate trees: columns: 1 to 4096 entries"))?;
        let mut columns = Vec::with_capacity(cols.len());
        let mut radix: Vec<Option<u64>> = Vec::with_capacity(cols.len());
        for (i, c) in cols.iter().enumerate() {
            req(c.is_object(), format!("column {i}: an object"))?;
            let j = int(c.get("column"), 0, mcols.len() as i64 - 1, &format!("column {i}: column"))? as usize;
            let kind = mcols[j].get("kind").and_then(|v| v.as_str());
            req(matches!(kind, Some("categorical" | "numeric")), format!("column {i}: a categorical or numeric column"))?;
            let name = mcols[j].get("name").and_then(|v| v.as_str())
                .ok_or_else(|| err(format!("rate trees: column {i}: the file's column has no name")))?.to_string();
            if kind == Some("categorical") {
                let vocab = if c.get("vocab").is_some() { c.get("vocab") } else { mcols[j].get("vocab") };
                let vocab = vocab.and_then(|v| v.as_array())
                    .and_then(|a| a.iter().map(|x| x.as_str()).collect::<Option<Vec<&str>>>())
                    .filter(|v| (v.len() as u64) < (1u64 << 31) - 2)
                    .ok_or_else(|| err(format!("rate trees: column {i}: vocab must be a list of strings")))?;
                radix.push(Some(vocab.len() as u64 + 2));
                columns.push(Column { name, kind: ColumnKind::Categorical(FastLevels::new(&vocab)) });
            } else {
                req(c.get("vocab").is_none(), format!("column {i}: a numeric column has no vocab"))?;
                radix.push(None);
                columns.push(Column { name, kind: ColumnKind::Numeric });
            }
        }
        let column = |v: Option<&Json>, what: &str, categorical: bool| -> Result<usize> {
            let j = int(v, 0, columns.len() as i64 - 1, what)? as usize;
            req(radix[j].is_some() == categorical,
                format!("{what} must be a {} section column", if categorical { "categorical" } else { "numeric" }))?;
            Ok(j)
        };

        // ---- blobs
        let b = int(s.get("buckets"), 1, MAX_BUCKETS, "buckets")? as usize;
        let blob = |name: &str| -> Result<&[i32]> {
            let a = &arrays[name];
            req(matches!(a.data, ArrayData::I32(_)) && a.shape.len() == 2 && a.shape[1] == BLOB_WIDTH,
                format!("{name} must be int32 [rows, {BLOB_WIDTH}]"))?;
            i32s(a, name)
        };
        let kw = blob("rate.keys")?;
        let cb = blob("rate.counts")?;
        let cb_bytes = cb.len() * 4;
        // byte o of the counts blob (little-endian int32 words); a 1-, 2- or 4-byte lane at o never crosses a word
        let lane = |o: usize, nb: usize| -> u32 {
            let w = cb[o / 4] as u32 >> (8 * (o % 4));
            match nb { 1 => w & 0xff, 2 => w & 0xffff, _ => w }
        };

        // ---- projections
        let projs = s.get("projections").and_then(|p| p.as_array()).filter(|p| p.len() <= 4096)
            .ok_or_else(|| err("rate trees: projections: up to 4096 entries"))?;
        let mut projections = Vec::with_capacity(projs.len());
        let mut direct_left = DIRECT_TOTAL;
        for (p, pr) in projs.iter().enumerate() {
            let what = format!("projection {p}");
            req(pr.is_object(), format!("{what}: an object"))?;
            let els = pr.get("elements").and_then(|e| e.as_array()).filter(|e| (1..=MAX_ELEMENTS).contains(&e.len()))
                .ok_or_else(|| err(format!("rate trees: {what}: 1 to {MAX_ELEMENTS} elements")))?;
            let mut elements = Vec::with_capacity(els.len());
            let mut product: u128 = 1;
            for e in els {
                let kind = e.get("kind").and_then(|k| k.as_str()).filter(|_| e.is_object());
                match kind {
                    Some("cat") => {
                        let j = column(e.get("column"), &format!("{what}: cat column"), true)?;
                        let r = radix[j].unwrap();
                        elements.push(Element::Cat { col: j, radix: r });
                        product *= r as u128;
                    }
                    Some("bit") => {
                        let j = column(e.get("column"), &format!("{what}: bit column"), false)?;
                        let border = number_f32(e.get("border"), &format!("{what}: border"))?;
                        elements.push(Element::Bit { col: j, border });
                        product *= 2;
                    }
                    Some("onehot") => {
                        let j = column(e.get("column"), &format!("{what}: onehot column"), true)?;
                        let r = radix[j].unwrap();
                        let code = int(e.get("code"), 0, r as i64 - 1, &format!("{what}: onehot code"))? as u64;
                        elements.push(Element::OneHot { col: j, code });
                        product *= 2;
                    }
                    _ => return Err(err(format!("rate trees: {what}: element kind cat, bit or onehot"))),
                }
            }
            req(product <= 1u128 << 64, format!("{what}: the key space must fit 64 bits"))?;
            let words = if product <= 1u128 << 32 { 1 } else { 2 };
            let n = int(pr.get("size"), 0, (1i64 << 31) - 1, &format!("{what}: size"))? as usize;
            let at = int(pr.get("key_at"), 0, kw.len() as i64, &format!("{what}: key_at"))? as usize;
            req(at % words == 0 && at + n * words <= kw.len(), format!("{what}: keys outside rate.keys"))?;
            // delta-coded: value 0 is key[0], value i is key[i] - key[i - 1] (at least 1); prefix sums, no overflow
            let mut keys: Vec<u64> = Vec::with_capacity(n);
            let mut prev = 0u64;
            for i in 0..n {
                let v = if words == 1 {
                    kw[at + i] as u32 as u64
                } else {
                    (kw[at + 2 * i] as u32 as u64) | ((kw[at + 2 * i + 1] as u32 as u64) << 32)
                };
                let k = if i == 0 { Some(v) } else { prev.checked_add(v).filter(|_| v >= 1) };
                let k = k.ok_or_else(|| err(format!("rate trees: {what}: keys must be strictly increasing and inside the key space")))?;
                keys.push(k);
                prev = k;
            }
            req(n == 0 || (keys[n - 1] as u128) < product,
                format!("{what}: keys must be strictly increasing and inside the key space"))?;
            let nb = int(pr.get("count_bytes"), 1, 4, &format!("{what}: count_bytes")).ok().filter(|v| matches!(v, 1 | 2 | 4));
            let nb = nb.ok_or_else(|| err(format!("rate trees: {what}: count_bytes must be 1, 2 or 4")))? as usize;
            let ca = int(pr.get("count_at"), 0, cb_bytes as i64, &format!("{what}: count_at"))? as usize;
            req(ca % 4 == 0 && ca + n * b * nb <= cb_bytes, format!("{what}: counts outside rate.counts"))?;
            let counts: Vec<u32> = (0..n * b).map(|i| lane(ca + i * nb, nb)).collect();
            let index = KeyIndex::new(&keys, product, &mut direct_left);
            projections.push(Projection { elements, keys, counts, index });
        }

        // ---- rates
        let rs = s.get("rates").and_then(|r| r.as_array()).filter(|r| r.len() <= 65536)
            .ok_or_else(|| err("rate trees: rates: up to 65536 entries"))?;
        let mut rates = Vec::with_capacity(rs.len());
        for (r, ra) in rs.iter().enumerate() {
            let what = format!("rate {r}");
            req(ra.is_object(), format!("{what}: an object"))?;
            let projection = int(ra.get("projection"), 0, projections.len() as i64 - 1, &format!("{what}: projection"))? as usize;
            let nu = ra.get("numerator").and_then(|v| v.as_array()).filter(|v| v.len() == b)
                .ok_or_else(|| err(format!("rate trees: {what}: numerator needs one weight per bucket")))?;
            let numerator = nu.iter().map(|x| number(Some(x), &format!("{what}: numerator"))).collect::<Result<Vec<f64>>>()?;
            let prior = ra.get("prior").and_then(|v| v.as_array()).filter(|v| v.len() == 2)
                .ok_or_else(|| err(format!("rate trees: {what}: prior is [numerator, denominator]")))?;
            let prior_num = number(Some(&prior[0]), &format!("{what}: prior"))?;
            let prior_den = number(Some(&prior[1]), &format!("{what}: prior"))?;
            let den = ra.get("denominator");
            let denominator = if den.and_then(|d| d.as_str()) == Some("rows") {
                req(prior_den > 0.0, format!("{what}: a rows denominator needs a positive prior denominator"))?;
                None
            } else {
                let d = number(den, &format!("{what}: denominator"))?;
                req(d + prior_den > 0.0, format!("{what}: denominator + prior denominator must be positive"))?;
                Some(d)
            };
            let shift = number(ra.get("shift"), &format!("{what}: shift"))?;
            let scale = number(ra.get("scale"), &format!("{what}: scale"))?;
            rates.push(Rate { projection, numerator, prior_num, prior_den, denominator, shift, scale });
        }

        // ---- binary features
        let fa = &arrays["rate.features"];
        req(matches!(fa.data, ArrayData::I32(_)) && fa.shape.len() == 2 && fa.shape[1] == 3 && (1..=65536).contains(&fa.shape[0]),
            "rate.features must be int32 [F, 3], F from 1 to 65536")?;
        let feats = i32s(fa, "rate.features")?;
        let n_feat = fa.shape[0];
        let ba = &arrays["rate.borders"];
        req(matches!(ba.data, ArrayData::F32(_)) && ba.shape == [n_feat], "rate.borders must be finite float32 [F]")?;
        let borders = f32s(ba, "rate.borders")?;
        req(borders.iter().all(|v| v.is_finite()), "rate.borders must be finite float32 [F]")?;
        let mut features = Vec::with_capacity(n_feat);
        for f in 0..n_feat {
            let what = format!("feature {f}");
            let (kind, rf, code) = (feats[3 * f], feats[3 * f + 1], feats[3 * f + 2]);
            let rf_j = Json::from(rf);
            let feature = match kind {
                FEATURE_RATE => Feature::Rate {
                    rate: int(Some(&rf_j), 0, rates.len() as i64 - 1, &format!("{what}: rate"))? as usize,
                    border: borders[f],
                },
                FEATURE_NUMBER => Feature::Number { col: column(Some(&rf_j), &format!("{what}: column"), false)?, border: borders[f] },
                FEATURE_ONEHOT => {
                    let j = column(Some(&rf_j), &format!("{what}: column"), true)?;
                    let c = int(Some(&Json::from(code)), 0, radix[j].unwrap() as i64 - 1, &format!("{what}: code"))?;
                    Feature::OneHot { col: j, code: c as u64 }
                }
                _ => return Err(err(format!("rate trees: {what}: kind 0 (rate), 1 (number) or 2 (onehot)"))),
            };
            req(kind == FEATURE_ONEHOT || code == 0, format!("{what}: code is 0 unless onehot"))?;
            features.push(feature);
        }

        // ---- trees
        let tr = s.get("trees").filter(|t| t.is_object()).ok_or_else(|| err("rate trees: trees: an object"))?;
        let t_count = int(tr.get("count"), 1, 65536, "trees.count")? as usize;
        let depth = int(tr.get("depth"), 0, MAX_DEPTH, "trees.depth")? as usize;
        let sa = &arrays["rate.splits"];
        let sv = match &sa.data { ArrayData::I32(v) => Some(v), _ => None };
        req(sa.shape == [t_count, depth.max(1)] && sv.map_or(false, |v| v.iter().all(|&x| x >= -1 && (x as i64) < n_feat as i64)),
            "rate.splits must be int32 [trees, depth] of feature indexes or -1 (depth 0: one column of -1)")?;
        let sv = sv.unwrap();
        req(depth > 0 || sv.iter().all(|&x| x == -1), "rate.splits of a depth-0 file are all -1")?;
        let la = &arrays["rate.leaves"];
        let lv = match &la.data { ArrayData::F32(v) => Some(v), _ => None };
        req(la.shape == [t_count, 1usize << depth, d_out] && lv.map_or(false, |v| v.iter().all(|x| x.is_finite())),
            "rate.leaves must be finite float32 [trees, 2^depth, outputs]")?;
        let leaves = lv.unwrap().clone();
        // depth 0: no levels are read (the one column of -1 is only the container's shape)
        let splits: Vec<u32> = (0..t_count).flat_map(|t| (0..depth).map(move |l| (t, l)))
            .map(|(t, l)| { let x = sv[t * depth.max(1) + l]; if x < 0 { n_feat as u32 } else { x as u32 } }).collect();
        let scale = number(s.get("scale"), "scale")?;
        let bias = s.get("bias").and_then(|v| v.as_array()).filter(|v| v.len() == d_out)
            .ok_or_else(|| err("rate trees: bias needs one number per output"))?;
        let bias = bias.iter().map(|x| number(Some(x), "bias")).collect::<Result<Vec<f64>>>()?;
        Ok(RateTrees {
            task, outputs: d_out, weight, buckets: b, columns, projections, rates, features, splits, trees: t_count, depth,
            leaves, scale, bias,
        })
    }

    /// Section inputs, projections, rates, features and trees, for a short description.
    pub fn describe(&self) -> String {
        format!("{} columns, {} projections ({} keys), {} rates, {} features, {} trees of depth {}, {} outputs, weight {}",
                self.columns.len(), self.projections.len(), self.projections.iter().map(|p| p.keys.len()).sum::<usize>(),
                self.rates.len(), self.features.len(), self.trees, self.depth, self.outputs, self.weight)
    }

    /// Bytes the section holds in memory (keys, counts, leaves, splits).
    pub fn bytes(&self) -> usize {
        self.projections.iter().map(|p| p.keys.len() * 8 + p.counts.len() * 4 + match &p.index {
            KeyIndex::Direct(slot) => slot.len() * 4,
            KeyIndex::Dir { dir, .. } => dir.len() * 4,
        }).sum::<usize>()
            + self.leaves.len() * 4 + self.splits.len() * 4
    }

    /// Section columns are read from the raw row by name (the last of equal header names wins); a column the rows
    /// lack is missing. Derived features are not computed for the section: it reads the raw columns, as the
    /// reference does.
    pub fn plan(&self, header: &[String]) -> RatePlan {
        let mut raw: HashMap<&str, usize> = HashMap::new();
        for (i, h) in header.iter().enumerate() {
            raw.insert(h.as_str(), i);
        }
        RatePlan { cols: self.columns.iter().map(|c| raw.get(c.name.as_str()).copied()).collect() }
    }

    pub fn scratch(&self) -> RateScratch {
        RateScratch {
            codes: vec![0; self.columns.len()],
            nums: vec![0.0; self.columns.len()],
            hit: vec![None; self.projections.len()],
            values: vec![0.0; self.rates.len()],
            bits: vec![0; (self.features.len() + 1) * LANES],
            acc: vec![0.0; self.outputs * LANES],
        }
    }

    /// The trees' outputs for rows start..start + n: out is n x D (float64), row-major.
    pub fn outputs_block(&self, plan: &RatePlan, rows: &dyn RowSource, start: usize, n: usize, s: &mut RateScratch,
                         out: &mut [f64]) -> Result<()> {
        let d = self.outputs;
        if plan.cols.len() != self.columns.len() || start.checked_add(n).map_or(true, |e| e > rows.n_rows())
            || n.checked_mul(d) != Some(out.len()) || plan.cols.iter().flatten().any(|&i| i >= rows.header().len()) {
            return Err(err("rate trees: block shape mismatch"));
        }
        for i in (0..n).step_by(LANES) {
            let w = LANES.min(n - i);
            for l in 0..w {
                self.bits_of(plan, rows, start + i + l, s, l);
            }
            self.trees_of(s, w, &mut out[i * d..(i + w) * d]);
        }
        Ok(())
    }

    /// Steps 1 to 4 for row r -> lane l of `bits`.
    fn bits_of(&self, plan: &RatePlan, rows: &dyn RowSource, r: usize, s: &mut RateScratch, l: usize) {
        // 1. inputs: categorical codes (0 missing, V + 1 unseen); numbers as float32 (NaN missing), before any fill
        for (j, c) in self.columns.iter().enumerate() {
            let cell = plan.cols[j].map_or(Cell::Missing, |i| rows.cell(r, i));
            match &c.kind {
                ColumnKind::Categorical(levels) => s.codes[j] = levels.code(cell) as u64,
                ColumnKind::Numeric => s.nums[j] = num(cell) as f32,
            }
        }
        // 2. counts: the mixed-radix key (first element most significant), found by binary search
        for (p, pr) in self.projections.iter().enumerate() {
            let mut key = 0u64;
            let mut bad = false;
            for e in &pr.elements {
                match *e {
                    Element::Cat { col, radix } => {
                        let c = s.codes[col];
                        bad |= c == radix - 1;
                        key = key.wrapping_mul(radix).wrapping_add(c);
                    }
                    Element::Bit { col, border } => key = key.wrapping_mul(2) + u64::from(s.nums[col] > border),
                    Element::OneHot { col, code } => key = key.wrapping_mul(2) + u64::from(s.codes[col] == code),
                }
            }
            s.hit[p] = if bad { None } else { pr.index.find(&pr.keys, key) };
        }
        // 3. rates: float32(((sum_b numerator[b] count[b] + prior_num) / (DEN + prior_den) + shift) * scale), the
        // sums in float64 in bucket order from 0
        let b = self.buckets;
        for (k, ra) in self.rates.iter().enumerate() {
            let (mut nu, mut de) = (0f64, 0f64);
            if let Some(h) = s.hit[ra.projection] {
                let c = &self.projections[ra.projection].counts[h * b..(h + 1) * b];
                for (w, &x) in ra.numerator.iter().zip(c) {
                    let x = x as f64;
                    nu = nu + w * x;
                    de = de + x;
                }
            }
            let de = ra.denominator.unwrap_or(de);
            s.values[k] = (((nu + ra.prior_num) / (de + ra.prior_den) + ra.shift) * ra.scale) as f32;
        }
        // 4. one bit per feature; the last slot is the always-0 bit of a split of -1
        let nf = self.features.len();
        let bits = &mut s.bits[l * (nf + 1)..(l + 1) * (nf + 1)];
        for (f, ft) in self.features.iter().enumerate() {
            bits[f] = match *ft {
                Feature::Rate { rate, border } => s.values[rate] > border,
                Feature::Number { col, border } => s.nums[col] > border,
                Feature::OneHot { col, code } => s.codes[col] == code,
            } as u8;
        }
        bits[nf] = 0;
    }

    /// 5. trees, for the first w lanes of `bits` -> out (w x D): leaf index sum_l bit(split[l]) << l; each row's
    /// leaves summed in float64 in tree order from 0 (the lanes side by side).
    fn trees_of(&self, s: &mut RateScratch, w: usize, out: &mut [f64]) {
        let (dep, d, nb) = (self.depth, self.outputs, self.features.len() + 1);
        s.acc.iter_mut().for_each(|a| *a = 0.0);
        for t in 0..self.trees {
            let sp = &self.splits[t * dep..(t + 1) * dep];
            let leaves = &self.leaves[(t << dep) * d..((t + 1) << dep) * d];
            for l in 0..LANES {
                let bits = &s.bits[l * nb..(l + 1) * nb];
                let mut idx = 0usize;
                for (k, &f) in sp.iter().enumerate() {
                    idx |= (bits[f as usize] as usize) << k;
                }
                let acc = &mut s.acc[l * d..(l + 1) * d];
                for (a, &v) in acc.iter_mut().zip(&leaves[idx * d..(idx + 1) * d]) {
                    *a += v as f64;
                }
            }
        }
        for l in 0..w {
            for k in 0..d {
                out[l * d + k] = self.scale * s.acc[l * d + k] + self.bias[k];
            }
        }
    }
}

/// log_softmax in float64: z - max - log(sum exp(z - max)), the sum in order.
fn log_softmax(z: &mut [f64]) {
    let mx = z.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut s = 0f64;
    for &v in z.iter() {
        s += (v - mx).exp();
    }
    let ls = s.ln();
    for v in z.iter_mut() {
        *v = *v - mx - ls;
    }
}

/// Class tasks: probabilities = float32(softmax(w lf + (1 - w) lt)), with lf = log_softmax(z / T) (z / T the file's
/// float32 division; T = 1 without a temperature) and lt = log_softmax([0, tree0]) (binary) or log_softmax(tree)
/// (multiclass).
pub fn blend_classes(z: &[f32], temperature: Option<f32>, tree: &[f64], w: f64, p: &mut [f32]) {
    let k = z.len();
    let mut lf: Vec<f64> = z.iter().map(|&v| match temperature { Some(t) => v / t, None => v } as f64).collect();
    log_softmax(&mut lf);
    let mut lt: Vec<f64> = if tree.len() == 1 && k == 2 { vec![0.0, tree[0]] } else { tree.to_vec() };
    log_softmax(&mut lt);
    let mut mix: Vec<f64> = lf.iter().zip(&lt).map(|(&a, &b)| w * a + (1.0 - w) * b).collect();
    log_softmax(&mut mix);
    for (o, &v) in p.iter_mut().zip(&mix) {
        *o = v.exp() as f32;
    }
}

/// Class tasks with `blend.rule == "residual"` (tfp-runtime-0.14): add tree logits directly to `z / T`.
pub fn blend_classes_residual(z: &[f32], temperature: Option<f32>, tree: &[f64], p: &mut [f32]) {
    let k = z.len();
    let mut mix: Vec<f64> = z
        .iter()
        .map(|&v| match temperature { Some(t) => v / t, None => v } as f64)
        .collect();
    if tree.len() == 1 && k == 2 {
        mix[1] += tree[0];
    } else {
        for (a, &b) in mix.iter_mut().zip(tree) {
            *a += b;
        }
    }
    log_softmax(&mut mix);
    for (o, &v) in p.iter_mut().zip(&mix) {
        *o = v.exp() as f32;
    }
}

/// Regression: the mean moves to w mean + (1 - w) tree0 (mean in target units).
#[inline]
pub fn blend_mean(mean: f64, tree0: f64, w: f64) -> f64 {
    w * mean + (1.0 - w) * tree0
}
