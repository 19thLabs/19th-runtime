//! Integer-only model files (`tfpb-int-v1`, scheme `int-only-v1`; written by `the .tfpb exporter
//! --int-only`, whose NumPy reference is `runtimes/quant/int_only.py`; layout in `runtimes/quant/FORMAT.md`).
//!
//! Everything from the encoded row to the per-class scores runs on integers: fixed-point knots and a Q15
//! interpolation fraction, int16 (or int8) embeddings, int8 weights times int16 activations summed in int32, one
//! multiply-and-shift per unit (i64), GELU as a 33-knot table, and the networks' integer scores summed. The scores
//! are bit-identical to the NumPy reference on every input; the file's integer bounds are re-checked at load, so no
//! sum can overflow. Turning raw text rows into the encoded row (`prep`) and turning scores into answers stay on the
//! host, in float, exactly as for a float file (`IntModel::predict` reuses `Model`'s answers on the equivalent
//! outputs; `exp2_weights` is the integer softmax a device would use instead).
//!
//! ```no_run
//! use tfp_rt::{intonly::IntModel, Threads};
//! let m = IntModel::load("model.int.tfpb").unwrap();
//! let rows = tfp_rt::csv::records(&std::fs::read_to_string("rows.csv").unwrap());
//! let scores = m.scores(&rows, Threads::All);        // n x outputs, int32
//! let out = m.predict(&rows, Threads::All).unwrap();  // the usual answers
//! ```

use crate::format::crc32;
use crate::prep::{Plan, PrepScratch, RowSource};
use crate::{err, Model, Mode, Output, Result, Threads, BLOCK};
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use serde_json::{json, Value as Json};
use std::collections::BTreeMap;

pub const INT_FORMAT: &str = "tfpb-int-v1";
pub const SCHEME: &str = "int-only-v1";
/// 0.4.4: layer 1 folded into the encoder (`the .tfpb exporter --int-only --fold-layer1 auto|on|all`): each folded
/// input's rows of layer-1 sums (int16 / int8, one scale per unit) are fetched and blended; the factored inputs keep
/// int8 columns. t = (((acc_g + bias) * mult + rnd) >> shift) + ((acc_f * fmult + frnd) >> fshift).
pub const SCHEME_FOLD: &str = "int-only-v1-fold";
const FB: u32 = 15;
const FA: u32 = 12;
const FO: u32 = 16;
const GK: i64 = 32;
const GL: i64 = 4;
const EB: u32 = 6;
const ACC: i64 = (1 << 31) - 1;
const EXACT: i64 = 1 << 53;

enum Raw {
    I64(Vec<i64>),
    I8(Vec<i8>),
    I16(Vec<i16>),
    I32(Vec<i32>),
    F32(Vec<f32>),
}

struct Arr {
    shape: Vec<usize>,
    data: Raw,
}

impl Arr {
    fn ints(&self) -> Result<Vec<i64>> {
        Ok(match &self.data {
            Raw::I64(v) => v.clone(),
            Raw::I8(v) => v.iter().map(|&x| x as i64).collect(),
            Raw::I16(v) => v.iter().map(|&x| x as i64).collect(),
            Raw::I32(v) => v.iter().map(|&x| x as i64).collect(),
            Raw::F32(_) => return Err(err("expected an integer array")),
        })
    }
    fn len(&self) -> usize {
        self.shape.iter().product()
    }
}

fn u32_at(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}

/// True when the bytes are a .tfpb container whose header says `tfpb-int-v1`.
pub fn is_int_file(bytes: &[u8]) -> bool {
    if bytes.len() < 16 || &bytes[..4] != crate::format::MAGIC {
        return false;
    }
    let hlen = u32_at(bytes, 8) as usize;
    let Some(end) = 16usize.checked_add(hlen).filter(|&n| hlen <= crate::format::MAX_HEADER_BYTES && n <= bytes.len()) else { return false; };
    serde_json::from_slice::<Json>(&bytes[16..end]).ok()
        .and_then(|h| h.get("format").and_then(|f| f.as_str()).map(|f| f == INT_FORMAT)).unwrap_or(false)
}

fn parse(bytes: &[u8]) -> Result<(Json, BTreeMap<String, Arr>)> {
    use crate::format::{MAX_DIM, MAX_HEADER_BYTES, VERSION, try_collect};
    if bytes.len() < 16 || &bytes[..4] != crate::format::MAGIC { return Err(err("not a .tfpb file")); }
    if u32_at(bytes, 4) != VERSION { return Err(err(format!(".tfpb version {}; this runtime reads {VERSION}", u32_at(bytes, 4)))); }
    let (hlen, doff) = (u32_at(bytes, 8) as usize, u32_at(bytes, 12) as usize);
    if hlen > MAX_HEADER_BYTES || 16 + hlen > bytes.len() || doff > bytes.len() || doff < 16 + hlen {
        return Err(err("truncated .tfpb header"));
    }
    let header: Json = serde_json::from_slice(&bytes[16..16 + hlen]).map_err(|e| err(format!("bad header JSON: {e}")))?;
    if header.get("format").and_then(|v| v.as_str()) != Some(INT_FORMAT)
        || !matches!(header.get("int_only").and_then(|v| v.get("scheme")).and_then(|v| v.as_str()), Some(SCHEME) | Some(SCHEME_FOLD)) {
        return Err(err(format!("not an {INT_FORMAT} / {SCHEME} file")));
    }
    let data = &bytes[doff..];
    if header.get("data_bytes").and_then(|v| v.as_u64()) != Some(data.len() as u64) {
        return Err(err("data section length disagrees with the header"));
    }
    if header.get("data_crc32").and_then(|v| v.as_u64()) != Some(crc32(data) as u64) {
        return Err(err("data CRC32 mismatch (file damaged)"));
    }
    let entries = header.get("arrays").and_then(|a| a.as_object()).ok_or_else(|| err("header lacks arrays"))?;
    if entries.len() > 1024 { return Err(err("too many model arrays")); }
    let mut out = BTreeMap::new();
    let mut ranges = Vec::new();
    let mut planned = Vec::new();
    let mut allocated = 0usize;
    for (name, e) in entries {
        let shape: Vec<usize> = e.get("shape").and_then(|s| s.as_array()).ok_or_else(|| err("array lacks shape"))?
            .iter().map(|d| d.as_u64().and_then(|d| usize::try_from(d).ok()).filter(|&d| d <= MAX_DIM).ok_or_else(|| err("bad shape")))
            .collect::<Result<_>>()?;
        if shape.len() > 4 { return Err(err("array rank exceeds 4")); }
        let n = shape.iter().try_fold(1usize, |a, &d| a.checked_mul(d))
            .ok_or_else(|| err("array shape overflows this platform"))?;
        let dt = e.get("dtype").and_then(|v| v.as_str()).unwrap_or("");
        let item = match dt { "i8" => 1, "i16" => 2, "i32" | "f32" => 4, "i64" => 8, _ => return Err(err(format!("{name}: unsupported dtype {dt:?}"))) };
        let off = e.get("offset").and_then(|v| v.as_u64()).and_then(|v| usize::try_from(v).ok()).ok_or_else(|| err("array offset exceeds platform range"))?;
        let nb = e.get("nbytes").and_then(|v| v.as_u64()).and_then(|v| usize::try_from(v).ok()).ok_or_else(|| err("array byte size exceeds platform range"))?;
        if Some(nb) != n.checked_mul(item) { return Err(err(format!("{name}: size does not match its shape"))); }
        let b = data.get(off..off.checked_add(nb).ok_or_else(|| err("offset overflow"))?)
            .ok_or_else(|| err(format!("{name}: outside the data section")))?;
        if nb > 0 { ranges.push((off, off + nb)); }
        allocated = allocated.checked_add(nb).ok_or_else(|| err("integer array allocation overflow"))?;
        planned.push((name, shape, dt, b));
    }
    ranges.sort_unstable();
    if ranges.windows(2).any(|w| w[1].0 < w[0].1) { return Err(err("overlapping model array ranges")); }
    // Allocate numeric arrays only after every range and checked size passes.
    for (name, shape, dt, b) in planned {
        let raw = match dt {
            "i8" => Raw::I8(try_collect(b.len(), b.iter().map(|&x| x as i8))?),
            "i16" => Raw::I16(try_collect(b.len()/2, b.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])))?),
            "i32" => Raw::I32(try_collect(b.len()/4, b.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])))?),
            "i64" => Raw::I64(try_collect(b.len()/8, b.chunks_exact(8).map(|c| i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]])))?),
            _ => Raw::F32(try_collect(b.len()/4, b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])))?),
        };
        out.insert(name.clone(), Arr { shape, data: raw });
    }
    Ok((header, out))
}

struct ILayer {
    /// Layer 1 of a file whose layer-1 bound needs 64-bit sums (`layer1_acc_bits` 64): i32 partial sums of 256
    /// terms (each below 2^31) added in i64.
    wide: bool,
    in_pad: usize,
    out: usize,
    /// int8 weights widened to i16 at load, out x in_pad (zero padding).
    w: Vec<i16>,
    /// The same weights in panels of 16 outputs: pk[((j / 16) * in_pad + k) * 16 + j % 16] (zero padded).
    pk: Vec<i16>,
    bias: Vec<i32>,
    mult: Vec<i32>,
    shift: Vec<i64>,
    rnd: Vec<i64>,
    omult: Vec<i32>,
    oshift: Vec<i64>,
    ornd: Vec<i64>,
}

struct INet {
    /// [active knots, d], int8 or int16 values (a folded file: the factored inputs' only).
    spline: Vec<i16>,
    /// [table rows, td].
    table: Vec<i16>,
    layers: Vec<ILayer>,
    head: ILayer,
    /// Folded file: per folded input a zero row then its n - 1 rows of layer-1 sums, [rows, layer-1 width].
    fold: Vec<i16>,
    /// Folded file: the factored inputs' rescale (fmult, fshift, rounding term) per layer-1 unit.
    fmult: Vec<i32>,
    fshift: Vec<i64>,
    frnd: Vec<i64>,
}

/// Which inputs a folded file keeps factored (embedding + int8 columns) and where the folded inputs' rows start.
#[derive(Default)]
struct FoldMap {
    on: bool,
    /// factored continuous inputs (j) and their first row in the compact spline
    fc: Vec<(usize, usize)>,
    /// factored coded inputs (c) and their first row in the compact table
    kc: Vec<(usize, usize)>,
    /// folded continuous inputs (j) and their first (zero) row in `fold`
    ff: Vec<(usize, usize)>,
    /// folded coded inputs (c) and their first (zero) row in `fold`
    kf: Vec<(usize, usize)>,
    /// rows of the expanded fold array
    rows: usize,
}

/// The integer networks of one file and its fixed-point encoder.
pub struct IntNets {
    pub cont: Vec<usize>,
    pub coded: Vec<usize>,
    counts: Vec<usize>,
    start: Vec<usize>,
    knots: Vec<i64>,
    klo: Vec<i64>,
    khi: Vec<i64>,
    pow2: Vec<f64>,
    d: usize,
    td: usize,
    cats: Vec<Vec<f32>>,
    offsets: Vec<usize>,
    gelu: Vec<i64>,
    exp2: Vec<i64>,
    hmax: i64,
    nets: Vec<INet>,
    fm: FoldMap,
    pub n_out: usize,
    pub width0: usize,
    ld: usize,
    maxout: usize,
    /// Host-side: score -> the float output predict.py's answers expect (z = score * score_scale[c]).
    pub score_scale: Vec<f64>,
    pub class_scores: bool,
    weight_bytes: usize,
    mem_bytes: usize,
}

/// Per-thread buffers for a block of rows.
pub struct IntScratch {
    left: Vec<usize>,
    right: Vec<usize>,
    frac: Vec<i64>,
    codes: Vec<usize>,
    h: Vec<i16>,
    g: Vec<i16>,
    acc: Vec<i32>,
    acc64: Vec<i64>,
    t: Vec<i32>,
    ag: Vec<i32>,
    y: Vec<i64>,
    rows: usize,
}

impl IntScratch {
    /// Bytes of working memory this scratch holds (activations, sums, the row's integer inputs).
    pub fn bytes(&self) -> usize {
        self.left.len() * 2 * std::mem::size_of::<usize>() + self.frac.len() * 8 + self.codes.len() * std::mem::size_of::<usize>()
            + (self.h.len() + self.g.len()) * 2 + self.acc.len() * 4 + self.acc64.len() * 8 + (self.t.len() + self.ag.len()) * 4
            + self.y.len() * 8
    }
}

fn get<'a>(a: &'a BTreeMap<String, Arr>, k: &str) -> Result<&'a Arr> {
    a.get(k).ok_or_else(|| err(format!("int-only file lacks array {k}")))
}

impl IntNets {
    fn build(header: &Json, a: &BTreeMap<String, Arr>) -> Result<IntNets> {
        let man = header.get("manifest").ok_or_else(|| err("header lacks manifest"))?;
        let io = header.get("int_only").ok_or_else(|| err("header lacks int_only"))?;
        let geti = |k: &str| io.get(k).and_then(|v| v.as_i64()).ok_or_else(|| err(format!("int_only lacks {k}")));
        if geti("frac_bits")? != FB as i64 || geti("act_bits")? != FA as i64 || geti("out_bits")? != FO as i64
            || geti("exp2_bits")? != EB as i64 {
            return Err(err("unsupported int-only fixed-point layout"));
        }
        let n_nets = geti("networks")? as usize;
        let hmax = geti("hidden_act_max")?;
        let l1_acc = io.get("layer1_acc_bits").and_then(|v| v.as_i64()).unwrap_or(32);
        if !(l1_acc == 32 || l1_acc == 64) { return Err(err("bad layer1_acc_bits")); }
        if n_nets == 0 || n_nets > crate::MAX_NETWORKS || !(hmax == 127 || hmax == 32767) { return Err(err("bad int_only networks / hidden_act_max")); }
        let st = man.get("student").ok_or_else(|| err("manifest lacks the network block"))?;
        let list = |k: &str| -> Result<Vec<usize>> {
            st.get(k).and_then(|v| v.as_array()).ok_or_else(|| err(format!("bad network block {k}")))?
                .iter().map(|x| x.as_u64().map(|v| v as usize).ok_or_else(|| err(format!("bad network block {k}")))).collect()
        };
        let (cont, coded) = (list("continuous")?, list("coded")?);
        let depth = st.get("depth").and_then(|v| v.as_u64()).ok_or_else(|| err("bad network depth"))? as usize;
        if depth > 64 { return Err(err("depth exceeds 64")); }
        let f = cont.len();
        let counts: Vec<usize> = get(a, "counts")?.ints()?.iter().map(|&c| c as usize).collect();
        if counts.len() != f || counts.iter().any(|&c| c == 0 || c > 4096) { return Err(err("counts disagree with the continuous inputs")); }
        let mut start = vec![0usize; f + 1];
        for j in 0..f { start[j + 1] = start[j] + counts[j]; }
        let knots = get(a, "int.knots")?.ints()?;
        let exps = get(a, "int.exp")?.ints()?;
        if knots.len() != start[f] || exps.len() != f { return Err(err("int.knots / int.exp disagree with counts")); }
        let (mut klo, mut khi, mut pow2) = (vec![0i64; f], vec![0i64; f], vec![0f64; f]);
        for j in 0..f {
            let k = &knots[start[j]..start[j + 1]];
            if k.windows(2).any(|w| w[0] > w[1]) { return Err(err("fixed-point knots must be nondecreasing")); }
            klo[j] = k[0];
            khi[j] = k[k.len() - 1];
            let e = exps[j];
            if !(-1000..=1000).contains(&e) { return Err(err("int.exp out of range")); }
            pow2[j] = 2f64.powi(e as i32);
        }
        let (mut cats, mut offsets, mut vrows) = (Vec::new(), Vec::new(), 0usize);
        if !coded.is_empty() {
            let all = match &get(a, "categories")?.data { Raw::F32(v) => v.clone(), _ => return Err(err("categories must be f32")) };
            let sizes = get(a, "category_sizes")?.ints()?;
            let offs = get(a, "offsets")?.ints()?;
            if sizes.len() != coded.len() || offs.len() != coded.len() { return Err(err("category blocks disagree with the coded inputs")); }
            let mut s = 0usize;
            for (c, &n) in sizes.iter().enumerate() {
                let n = usize::try_from(n).map_err(|_| err("negative category size"))?;
                let blk = all.get(s..s + n).ok_or_else(|| err("category blocks exceed categories"))?;
                if blk.windows(2).any(|w| w[0] >= w[1]) { return Err(err("categories must be strictly increasing")); }
                if offs[c] as usize != vrows { return Err(err("invalid category offsets")); }
                cats.push(blk.to_vec());
                offsets.push(offs[c] as usize);
                vrows += n + 1;
                s += n;
            }
        }
        let folded = io.get("scheme").and_then(|v| v.as_str()) == Some(SCHEME_FOLD);
        let mut fm = FoldMap::default();
        let (mut srows, mut trows) = (start[f], vrows);
        if folded {
            if depth == 0 || l1_acc != 32 { return Err(err("a folded int-only file needs a hidden layer and 32-bit layer-1 sums")); }
            let fac: Vec<usize> = io.get("layer1").and_then(|v| v.get("factored")).and_then(|v| v.as_array())
                .ok_or_else(|| err("int_only lacks layer1.factored"))?
                .iter().map(|x| x.as_u64().map(|v| v as usize).ok_or_else(|| err("bad layer1.factored"))).collect::<Result<_>>()?;
            let nin = f + coded.len();
            let mut isfac = vec![false; nin];
            for (k, &e) in fac.iter().enumerate() {
                if e >= nin || (k > 0 && fac[k - 1] >= e) { return Err(err("bad layer1.factored")); }
                isfac[e] = true;
            }
            let (mut sr, mut tr, mut fr) = (0usize, 0usize, 0usize);
            for j in 0..f {
                if isfac[j] { fm.fc.push((j, sr)); sr += counts[j]; } else { fm.ff.push((j, fr)); fr += counts[j]; }
            }
            for c in 0..coded.len() {
                let n = cats[c].len() + 1;
                if isfac[f + c] { fm.kc.push((c, tr)); tr += n; } else { fm.kf.push((c, fr)); fr += n; }
            }
            if fm.ff.is_empty() && fm.kf.is_empty() { return Err(err("a folded int-only file folds no input")); }
            fm.on = true;
            fm.rows = fr;
            srows = sr;
            trows = tr;
        }
        let gelu = get(a, "int.gelu")?.ints()?;
        let exp2 = get(a, "int.exp2")?.ints()?;
        if gelu.len() != (GK + 1) as usize || exp2.len() != (1 << EB) + 1 { return Err(err("int.gelu / int.exp2 sizes")); }
        let gmax_tab = gelu.iter().map(|v| v.abs()).max().unwrap_or(0);
        let score_scale: Vec<f64> = io.get("score_scale").and_then(|v| v.as_array()).ok_or_else(|| err("int_only lacks score_scale"))?
            .iter().map(|x| x.as_f64().filter(|v| v.is_finite() && *v > 0.0).ok_or_else(|| err("bad score_scale"))).collect::<Result<_>>()?;
        let class_scores = io.get("outputs").and_then(|v| v.as_str()) == Some("base2_logits");
        let (mut d, mut td) = (0usize, 0usize);
        let mut nets = Vec::with_capacity(n_nets);
        let mut score_bound = vec![0i64; score_scale.len()];
        let (mut weight_bytes, mut mem_bytes) = (0usize, 0usize);
        for i in 0..n_nets {
            let pre = if i == 0 { String::new() } else { format!("net{i}.") };
            let (mut spline, mut table, mut emax) = (Vec::new(), Vec::new(), 0i64);
            if f > 0 {
                let s = get(a, &format!("{pre}spline"))?;
                if s.shape.len() != 2 || s.shape[0] != srows || !matches!(s.data, Raw::I8(_) | Raw::I16(_)) { return Err(err("spline shape / dtype")); }
                d = s.shape[1];
                spline = s.ints()?.into_iter().map(|v| v as i16).collect();
                weight_bytes += s.len() * if matches!(s.data, Raw::I8(_)) { 1 } else { 2 };
            }
            if !coded.is_empty() {
                let t = get(a, &format!("{pre}table"))?;
                if t.shape.len() != 2 || t.shape[0] != trows || !matches!(t.data, Raw::I8(_) | Raw::I16(_)) { return Err(err("table shape / dtype")); }
                td = t.shape[1];
                table = t.ints()?.into_iter().map(|v| v as i16).collect();
                weight_bytes += t.len() * if matches!(t.data, Raw::I8(_)) { 1 } else { 2 };
            }
            for v in spline.iter().chain(table.iter()) { emax = emax.max((*v as i64).abs()); }
            mem_bytes += (spline.len() + table.len()) * 2;
            if emax > 32767 { return Err(err("embedding values exceed int16")); }
            let width0 = if folded { fm.fc.len() * d + fm.kc.len() * td } else { f * d + coded.len() * td };
            if width0 == 0 && !folded { return Err(err("empty encoder")); }
            let (mut prev, mut in_max) = (width0, emax);
            let (mut foldv, mut fmult, mut fshift, mut frnd) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            let mut layers = Vec::with_capacity(depth);
            let mut head = None;
            for j in 0..=depth {
                let hid = j < depth;
                let name = if hid { format!("{pre}hidden{j}") } else { format!("{pre}head") };
                let w = get(a, &format!("{name}.weight"))?;
                let r = get(a, &format!("{name}.rescale"))?;
                if w.shape.len() != 2 || w.shape[1] != prev || !matches!(w.data, Raw::I8(_)) { return Err(err(format!("{name}.weight shape / dtype"))); }
                let out = w.shape[0];
                let ncol = if hid { 5 } else { 3 };
                if r.shape != [out, ncol] { return Err(err(format!("{name}.rescale shape"))); }
                let wq = w.ints()?;
                let rr = r.ints()?;
                if wq.iter().any(|&v| v == -128) { return Err(err("int8 weights must be symmetric")); }
                let in_pad = prev.div_ceil(16) * 16;
                let wide = j == 0 && l1_acc == 64;
                // row-major for a wide layer (its i32 partial sums of 256 terms), else panels of 16 outputs
                let mut wp = if wide { vec![0i16; out * in_pad] } else { Vec::new() };
                let mut pk = if wide { Vec::new() } else { vec![0i16; out.div_ceil(16) * 16 * in_pad] };
                let (mut bias, mut mult, mut shift, mut rnd) = (vec![0i32; out], vec![0i32; out], vec![0i64; out], vec![0i64; out]);
                let (mut omult, mut oshift, mut ornd) = (vec![0i32; out], vec![0i64; out], vec![0i64; out]);
                let mut next_max = 0i64;
                // folded layer 1: the rows (expanded with a zero row per input), each unit's sum bound, its rescale
                let (mut gsum, mut fres) = (Vec::new(), Vec::new());
                if j == 0 && folded {
                    let fa = get(a, &format!("{pre}fold"))?;
                    let nstored = fm.rows - fm.ff.len() - fm.kf.len();
                    if fa.shape != [nstored, out] || !matches!(fa.data, Raw::I8(_) | Raw::I16(_)) { return Err(err(format!("{pre}fold shape / dtype"))); }
                    let fv = fa.ints()?;
                    let fr = get(a, &format!("{name}.frescale"))?;
                    if fr.shape != [out, 2] { return Err(err(format!("{name}.frescale shape"))); }
                    fres = fr.ints()?;
                    foldv = vec![0i16; fm.rows * out];
                    gsum = vec![0i64; out];
                    let (mut at, mut row0) = (0usize, 0usize);
                    let ns: Vec<usize> = fm.ff.iter().map(|&(j, _)| counts[j]).chain(fm.kf.iter().map(|&(c, _)| cats[c].len() + 1)).collect();
                    for n in ns {
                        let mut mx = vec![0i64; out];
                        for k in 1..n {
                            for u in 0..out {
                                let v = fv[(at + k - 1) * out + u];
                                foldv[(row0 + k) * out + u] = v as i16;
                                mx[u] = mx[u].max(v.abs());
                            }
                        }
                        for u in 0..out { gsum[u] += mx[u]; }
                        at += n - 1;
                        row0 += n;
                    }
                    weight_bytes += fa.len() * if matches!(fa.data, Raw::I8(_)) { 1 } else { 2 } + fres.len() * 4;
                    mem_bytes += foldv.len() * 2 + out * (4 + 8 * 2);
                    fmult = vec![0i32; out];
                    fshift = vec![0i64; out];
                    frnd = vec![0i64; out];
                }
                for u in 0..out {
                    let row = &wq[u * prev..(u + 1) * prev];
                    for k in 0..prev {
                        if wide { wp[u * in_pad + k] = row[k] as i16 } else { pk[((u / 16) * in_pad + k) * 16 + u % 16] = row[k] as i16 }
                    }
                    let (b, m, sh) = (rr[u * ncol], rr[u * ncol + 1], rr[u * ncol + 2]);
                    if !(1..=62).contains(&sh) || m.abs() >= 1 << 22 { return Err(err(format!("{name}: bad rescale"))); }
                    // the no-overflow proof, re-checked: |acc + bias| < 2^31, products < 2^53
                    let tmax = if j == 0 && folded {
                        // folded: |acc_g + bias| and |acc_f| < 2^31 each, both products < 2^53
                        let accf = in_max * row.iter().map(|v| v.abs()).sum::<i64>();
                        let accg = gsum[u] + b.abs();
                        if accf > ACC || accg > ACC { return Err(err(format!("{name}: a sum can overflow its accumulator"))); }
                        let (fmu, fsh) = (fres[u * 2], fres[u * 2 + 1]);
                        if !(1..=62).contains(&fsh) || fmu.abs() >= 1 << 22 { return Err(err(format!("{name}: bad factored rescale"))); }
                        let (pg, pf) = (accg * m.abs() + (1 << (sh - 1)), accf * fmu.abs() + (1 << (fsh - 1)));
                        if pg >= EXACT || pf >= EXACT { return Err(err(format!("{name}: a rescale product exceeds 2^53"))); }
                        fmult[u] = fmu as i32;
                        fshift[u] = fsh;
                        frnd[u] = 1 << (fsh - 1);
                        (pg >> sh) + (pf >> fsh)
                    } else {
                        let accb = in_max * row.iter().map(|v| v.abs()).sum::<i64>() + b.abs();
                        let lim = if j == 0 && l1_acc == 64 { EXACT - 1 } else { ACC };
                        if accb > lim { return Err(err(format!("{name}: a sum can overflow its accumulator"))); }
                        let prod = accb * m.abs() + (1 << (sh - 1));
                        if prod >= EXACT { return Err(err(format!("{name}: a rescale product exceeds 2^53"))); }
                        prod >> sh
                    };
                    if tmax >= 1 << 30 { return Err(err(format!("{name}: a pre-activation exceeds 2^30"))); }
                    bias[u] = i32::try_from(b).map_err(|_| err("bias exceeds int32"))?;
                    mult[u] = m as i32;
                    shift[u] = sh;
                    rnd[u] = 1 << (sh - 1);
                    if hid {
                        let (om, osh) = (rr[u * ncol + 3], rr[u * ncol + 4]);
                        if !(1..=62).contains(&osh) || om.abs() >= 1 << 22 { return Err(err(format!("{name}: bad output rescale"))); }
                        let gmax = (tmax + (gelu[GK as usize] - (GL << FA)).abs()).max(gmax_tab);
                        if gmax * om.abs() + (1 << (osh - 1)) >= EXACT || gmax >= 1 << 31 { return Err(err(format!("{name}: an output product exceeds 2^53"))); }
                        omult[u] = om as i32;
                        oshift[u] = osh;
                        ornd[u] = 1 << (osh - 1);
                        next_max = hmax;
                    } else {
                        if score_bound.len() != out { return Err(err("score_scale length != outputs")); }
                        score_bound[u] += tmax;
                    }
                }
                weight_bytes += out * prev + rr.len() * 4;
                mem_bytes += (wp.len() + pk.len()) * 2 + out * (4 * 3 + 8 * 4);
                let l = ILayer { wide, in_pad, out, w: wp, pk, bias, mult, shift, rnd, omult, oshift, ornd };
                prev = out;
                in_max = next_max;
                if hid { layers.push(l) } else { head = Some(l) }
            }
            nets.push(INet { spline, table, layers, head: head.unwrap(), fold: foldv, fmult, fshift, frnd });
        }
        if score_bound.iter().any(|&v| v > ACC) { return Err(err("the summed scores can overflow int32")); }
        let n_out = nets[0].head.out;
        let width0 = if folded { fm.fc.len() * d + fm.kc.len() * td } else { f * d + coded.len() * td };
        let widest = nets.iter().flat_map(|n| n.layers.iter().chain(std::iter::once(&n.head))).map(|l| l.in_pad).max().unwrap_or(16);
        let maxout = nets.iter().flat_map(|n| n.layers.iter().chain(std::iter::once(&n.head))).map(|l| l.out).max().unwrap_or(1);
        Ok(IntNets {
            cont, coded, counts, start, knots, klo, khi, pow2, d, td, cats, offsets, gelu, exp2, hmax, nets, fm, n_out,
            width0, ld: widest.max(width0.div_ceil(16) * 16), maxout, score_scale, class_scores, weight_bytes, mem_bytes,
        })
    }

    pub fn networks(&self) -> usize {
        self.nets.len()
    }

    /// Bytes of the integer arrays (weights, embeddings, rescale parameters) as stored in the file.
    pub fn weight_bytes(&self) -> usize {
        self.weight_bytes
    }

    /// Bytes they take in memory here (weights widened to int16 for the SIMD kernel; a device keeps the int8).
    pub fn memory_bytes(&self) -> usize {
        self.mem_bytes
    }

    pub fn scratch(&self, rows: usize) -> IntScratch {
        let (f, c) = (self.cont.len(), self.coded.len());
        IntScratch {
            left: vec![0; rows * f],
            right: vec![0; rows * f],
            frac: vec![0; rows * f],
            codes: vec![0; rows * c],
            h: vec![0; rows * self.ld],
            g: vec![0; rows * self.ld],
            acc: vec![0; rows * self.maxout],
            acc64: if self.nets.iter().any(|n| n.layers.first().unwrap_or(&n.head).wide) { vec![0; rows * self.maxout] } else { Vec::new() },
            t: vec![0; self.maxout],
            ag: if self.fm.on { vec![0; self.maxout] } else { Vec::new() },
            y: vec![0; rows * self.n_out],
            rows,
        }
    }

    /// One encoded row's integer inputs: segment and Q15 fraction per continuous input, code per coded input.
    #[inline]
    fn inputs_row(&self, x: &[f32], left: &mut [usize], right: &mut [usize], frac: &mut [i64], codes: &mut [usize]) {
        for (j, &xi) in self.cont.iter().enumerate() {
            let v = x[xi] as f64;
            let q = if v.is_nan() { self.klo[j] } else {
                (v * self.pow2[j]).round_ties_even().clamp(self.klo[j] as f64, self.khi[j] as f64) as i64
            };
            let (s, c) = (self.start[j], self.counts[j]);
            let k = &self.knots[s..s + c];
            let cnt = k.iter().filter(|&&t| q >= t).count();
            let l = cnt.saturating_sub(1).min(c.saturating_sub(2));
            let r = (l + 1).min(c - 1);
            let den = k[r] - k[l];
            left[j] = l;
            right[j] = r;
            // normalised so the shifted numerator stays below 2^62: s = max(0, bitlength(den) - 47)
            let sh = (64 - den.leading_zeros() as i64 - 47).max(0);
            frac[j] = if c == 1 || den == 0 { 0 } else { (((q - k[l]) >> sh) << FB) / (den >> sh) };
        }
        for (c, &xi) in self.coded.iter().enumerate() {
            let v = x[xi];
            let cs = &self.cats[c];
            let p = cs.partition_point(|&t| t < v);
            codes[c] = if p < cs.len() && cs[p] == v { p + 1 } else { 0 };
        }
    }

    /// Folded layer 1, one row: ag[u] = sum over folded continuous inputs of the Q15 blend of two fold rows (each
    /// rounded) + sum over folded coded inputs of the code's row. Every term and the sum fit i32 (bounds checked at load).
    #[inline]
    fn folded_sum(&self, net: &INet, left: &[usize], right: &[usize], frac: &[i64], codes: &[usize], w: usize, ag: &mut [i32]) {
        let ag = &mut ag[..w];
        ag.fill(0);
        let a = 1i32 << FB;
        let half = 1i32 << (FB - 1);
        for &(j, r0) in &self.fm.ff {
            let fr = frac[j] as i32;
            let v0 = &net.fold[(r0 + left[j]) * w..(r0 + left[j] + 1) * w];
            let v1 = &net.fold[(r0 + right[j]) * w..(r0 + right[j] + 1) * w];
            for u in 0..w {
                ag[u] += ((a - fr) * v0[u] as i32 + fr * v1[u] as i32 + half) >> FB;
            }
        }
        for &(c, r0) in &self.fm.kf {
            let v = &net.fold[(r0 + codes[c]) * w..(r0 + codes[c] + 1) * w];
            for u in 0..w { ag[u] += v[u] as i32; }
        }
    }

    #[inline]
    fn gelu_q(&self, t: i32) -> i32 {
        let w = 1i32 << (FA - 2);
        let v = t + ((GL as i32) << FA);
        if v < 0 {
            return self.gelu[0] as i32;
        }
        let k = (v >> (FA - 2)) as usize;
        if k >= GK as usize {
            return t + (self.gelu[GK as usize] as i32 - ((GL as i32) << FA));
        }
        let r = v & (w - 1);
        (self.gelu[k] as i32 * (w - r) + self.gelu[k + 1] as i32 * r + (w >> 1)) >> (FA - 2)
    }

    /// Encoded rows x (n x width, float32, row-major) -> integer scores (n x n_out) for n <= the scratch's rows.
    pub fn scores_block(&self, x: &[f32], width: usize, n: usize, s: &mut IntScratch, out: &mut [i32]) {
        debug_assert!(n <= s.rows);
        let (f, nc, ld, no) = (self.cont.len(), self.coded.len(), self.ld, self.n_out);
        for r in 0..n {
            self.inputs_row(&x[r * width..(r + 1) * width], &mut s.left[r * f..(r + 1) * f], &mut s.right[r * f..(r + 1) * f],
                            &mut s.frac[r * f..(r + 1) * f], &mut s.codes[r * nc..(r + 1) * nc]);
        }
        s.y[..n * no].fill(0);
        let (d, td) = (self.d, self.td);
        for net in &self.nets {
            // layer 1's input: interpolated embeddings and table rows
            for r in 0..n {
                let h = &mut s.h[r * ld..(r + 1) * ld];
                let mut pos = 0;
                if self.fm.on {
                    // folded file: the factored inputs only (compact rows)
                    for &(j, s0) in &self.fm.fc {
                        let fr = s.frac[r * f + j];
                        let a = 1i64 << FB;
                        let e0 = (s0 + s.left[r * f + j]) * d;
                        let e1 = (s0 + s.right[r * f + j]) * d;
                        for e in 0..d {
                            h[pos + e] = (((a - fr) * net.spline[e0 + e] as i64 + fr * net.spline[e1 + e] as i64 + (1 << (FB - 1))) >> FB) as i16;
                        }
                        pos += d;
                    }
                    for &(c, t0) in &self.fm.kc {
                        let tb = (s.codes[r * nc + c] + t0) * td;
                        for e in 0..td { h[pos + e] = net.table[tb + e]; }
                        pos += td;
                    }
                    h[pos..].fill(0);
                    continue;
                }
                for j in 0..f {
                    let fr = s.frac[r * f + j];
                    let a = 1i64 << FB;
                    let e0 = (self.start[j] + s.left[r * f + j]) * d;
                    let e1 = (self.start[j] + s.right[r * f + j]) * d;
                    for e in 0..d {
                        h[pos + e] = (((a - fr) * net.spline[e0 + e] as i64 + fr * net.spline[e1 + e] as i64 + (1 << (FB - 1))) >> FB) as i16;
                    }
                    pos += d;
                }
                for c in 0..nc {
                    let tb = (s.codes[r * nc + c] + self.offsets[c]) * td;
                    for e in 0..td { h[pos + e] = net.table[tb + e] as i16; }
                    pos += td;
                }
                h[pos..].fill(0);
            }
            for (li, l) in net.layers.iter().enumerate() {
                if l.in_pad == 0 {
                    for r in 0..n { s.acc[r * self.maxout..r * self.maxout + l.out].fill(0); }
                } else {
                    gemm(&s.h, ld, n, l, &mut s.acc, &mut s.acc64, self.maxout);
                }
                for r in 0..n {
                    let t = &mut s.t[..l.out];
                    if li == 0 && self.fm.on {
                        self.folded_sum(net, &s.left[r * f..(r + 1) * f], &s.right[r * f..(r + 1) * f], &s.frac[r * f..(r + 1) * f],
                                        &s.codes[r * nc..(r + 1) * nc], l.out, &mut s.ag);
                        let acc = &s.acc[r * self.maxout..r * self.maxout + l.out];
                        for u in 0..l.out {
                            t[u] = ((((s.ag[u] as i64 + l.bias[u] as i64) * l.mult[u] as i64 + l.rnd[u]) >> l.shift[u])
                                + ((acc[u] as i64 * net.fmult[u] as i64 + net.frnd[u]) >> net.fshift[u])) as i32;
                        }
                    } else {
                        rescale(l, &s.acc[r * self.maxout..], &s.acc64, r * self.maxout, t);
                    }
                    for v in t.iter_mut() { *v = self.gelu_q(*v); }
                    let hrow = &mut s.g[r * ld..(r + 1) * ld];
                    let hm = self.hmax;
                    for u in 0..l.out {
                        let q = (t[u] as i64 * l.omult[u] as i64 + l.ornd[u]) >> l.oshift[u];
                        hrow[u] = q.clamp(-hm, hm) as i16;
                    }
                    hrow[l.out..].fill(0);
                }
                std::mem::swap(&mut s.h, &mut s.g);
            }
            let l = &net.head;
            gemm(&s.h, ld, n, l, &mut s.acc, &mut s.acc64, self.maxout);
            for r in 0..n {
                let t = &mut s.t[..l.out];
                rescale(l, &s.acc[r * self.maxout..], &s.acc64, r * self.maxout, t);
                for (y, &v) in s.y[r * no..(r + 1) * no].iter_mut().zip(t.iter()) { *y += v as i64; }
            }
        }
        for (o, &v) in out[..n * no].iter_mut().zip(&s.y[..n * no]) {
            *o = v as i32;
        }
    }
}

/// t[u] = ((acc[u] + bias[u]) * mult[u] + 2^(shift[u]-1)) >> shift[u] for one row (acc64 for a wide layer).
#[inline]
fn rescale(l: &ILayer, acc: &[i32], acc64: &[i64], base: usize, t: &mut [i32]) {
    if l.wide {
        for u in 0..l.out {
            t[u] = (((acc64[base + u] + l.bias[u] as i64) * l.mult[u] as i64 + l.rnd[u]) >> l.shift[u]) as i32;
        }
        return;
    }
    let acc = &acc[..l.out];
    for u in 0..l.out {
        t[u] = ((((acc[u] + l.bias[u]) as i64) * l.mult[u] as i64 + l.rnd[u]) >> l.shift[u]) as i32;
    }
}

/// acc[r * lda + j] = sum_k w[j, k] * x[r, k] (exact) for r < n, j < out (acc64 for a wide layer).
fn gemm(x: &[i16], ldx: usize, n: usize, l: &ILayer, acc: &mut [i32], acc64: &mut [i64], lda: usize) {
    let p = l.in_pad;
    if l.wide {
        for r in 0..n {
            let x0 = &x[r * ldx..r * ldx + p];
            for j in 0..l.out {
                let w = &l.w[j * p..(j + 1) * p];
                acc64[r * lda + j] = w.chunks(256).zip(x0.chunks(256)).map(|(a, b)| dot1(a, b) as i64).sum();
            }
        }
        return;
    }
    let nb = l.out.div_ceil(16);
    let mut r = 0;
    while r < n {
        let rows = (n - r).min(4);
        for b in 0..nb {
            let wpan = &l.pk[b * p * 16..(b + 1) * p * 16];
            let mut a = [[0i32; 16]; 4];
            panel(wpan, p, x, ldx, r, rows, &mut a);
            let cols = (l.out - b * 16).min(16);
            for i in 0..rows {
                acc[(r + i) * lda + b * 16..(r + i) * lda + b * 16 + cols].copy_from_slice(&a[i][..cols]);
            }
        }
        r += rows;
    }
}

/// a[i][l] = sum_k wpan[k * 16 + l] * x[(r + i) * ldx + k] for i < rows (<= 4), one panel of 16 outputs.
#[inline]
fn panel(wpan: &[i16], p: usize, x: &[i16], ldx: usize, r: usize, rows: usize, a: &mut [[i32; 16]; 4]) {
    #[cfg(target_arch = "aarch64")]
    if rows == 4 {
        // SAFETY: NEON is baseline on aarch64; the slices hold p (a multiple of 16) values per row and 16 * p weights
        unsafe { neon::panel4(wpan.as_ptr(), p, [x.as_ptr().add(r * ldx), x.as_ptr().add((r + 1) * ldx),
                                                 x.as_ptr().add((r + 2) * ldx), x.as_ptr().add((r + 3) * ldx)], a) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        for i in 0..rows {
            // SAFETY: as above, one row
            unsafe { neon::panel1(wpan.as_ptr(), p, x.as_ptr().add((r + i) * ldx), &mut a[i]) };
        }
        return;
    }
    #[allow(unreachable_code)]
    for i in 0..rows {
        let xr = &x[(r + i) * ldx..(r + i) * ldx + p];
        let ai = &mut a[i];
        for k in 0..p {
            let xv = xr[k] as i32;
            let wk = &wpan[k * 16..k * 16 + 16];
            for l in 0..16 { ai[l] += wk[l] as i32 * xv; }
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use std::arch::aarch64::*;

    macro_rules! step {
        ($w:expr, $k:expr, $xs:expr, $acc:expr, $rows:expr, $($lane:literal)*) => {$(
            let w0 = vld1q_s16($w.add(($k + $lane) * 16));
            let w1 = vld1q_s16($w.add(($k + $lane) * 16 + 8));
            for i in 0..$rows {
                $acc[i][0] = vmlal_laneq_s16::<$lane>($acc[i][0], vget_low_s16(w0), $xs[i]);
                $acc[i][1] = vmlal_high_laneq_s16::<$lane>($acc[i][1], w0, $xs[i]);
                $acc[i][2] = vmlal_laneq_s16::<$lane>($acc[i][2], vget_low_s16(w1), $xs[i]);
                $acc[i][3] = vmlal_high_laneq_s16::<$lane>($acc[i][3], w1, $xs[i]);
            }
        )*};
    }

    /// # Safety
    /// w: 16 * p i16; each x row: p i16; p a multiple of 8.
    #[inline]
    pub unsafe fn panel4(w: *const i16, p: usize, x: [*const i16; 4], out: &mut [[i32; 16]; 4]) {
        let mut acc = [[vdupq_n_s32(0); 4]; 4];
        let mut k = 0;
        while k < p {
            let xs = [vld1q_s16(x[0].add(k)), vld1q_s16(x[1].add(k)), vld1q_s16(x[2].add(k)), vld1q_s16(x[3].add(k))];
            step!(w, k, xs, acc, 4, 0 1 2 3 4 5 6 7);
            k += 8;
        }
        for i in 0..4 {
            for q in 0..4 { vst1q_s32(out[i].as_mut_ptr().add(q * 4), acc[i][q]); }
        }
    }

    /// # Safety
    /// As panel4, one row.
    #[inline]
    pub unsafe fn panel1(w: *const i16, p: usize, x: *const i16, out: &mut [i32; 16]) {
        let mut acc = [[vdupq_n_s32(0); 4]; 1];
        let mut k = 0;
        while k < p {
            let xs = [vld1q_s16(x.add(k))];
            step!(w, k, xs, acc, 1, 0 1 2 3 4 5 6 7);
            k += 8;
        }
        for q in 0..4 { vst1q_s32(out.as_mut_ptr().add(q * 4), acc[0][q]); }
    }
}

#[inline(always)]
fn dot1(w: &[i16], x: &[i16]) -> i32 {
    let mut a = [0i32; 16];
    for c in 0..w.len() / 16 {
        for l in 0..16 {
            a[l] += w[c * 16 + l] as i32 * x[c * 16 + l] as i32;
        }
    }
    a.iter().sum()
}

/// Classes, the device's integer softmax: scores (n x k, Q16 base-2 logits) -> unnormalised weights (Q30 at each
/// row's maximum); p = w / sum(w). Bit-identical to int_only.exp2_weights.
pub fn exp2_weights(scores: &[i32], k: usize, table: &[i64]) -> Vec<u32> {
    let sh = FO - EB;
    let mut out = vec![0u32; scores.len()];
    for (row, o) in scores.chunks(k).zip(out.chunks_mut(k)) {
        let m = row.iter().copied().max().unwrap_or(0) as i64;
        for (c, &y) in row.iter().enumerate() {
            let d = m - y as i64;
            let ip = d >> FO;
            let fp = d & ((1 << FO) - 1);
            let (idx, rr) = ((fp >> sh) as usize, fp & ((1 << sh) - 1));
            let v = (table[idx] * ((1 << sh) - rr) + table[idx + 1] * rr + (1 << (sh - 1))) >> sh;
            o[c] = if ip >= 31 { 0 } else { (v >> ip) as u32 };
        }
    }
    out
}

/// FNV-1a 64 of the scores as int32 little-endian (a cheap cross-runtime hash; runtimes/quant/int_only.fnv1a64).
pub fn fnv1a64(scores: &[i32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for v in scores {
        for b in v.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

/// An integer-only model: the integer networks plus the host side (column preparation and answers).
pub struct IntModel {
    pub header: Json,
    pub manifest: Json,
    pub nets: IntNets,
    /// The host side: a `Model` over the file's own manifest with a one-unit float network that is never run. It
    /// prepares raw rows (`prep`) and turns the equivalent outputs into answers, so both are exactly a float file's.
    host: Model,
    pub file_bytes: usize,
}

/// Per-thread buffers for `IntModel::scores_block`.
pub struct Scratch {
    prep: PrepScratch,
    x: Vec<f32>,
    pub int: IntScratch,
}

impl Scratch {
    /// tfp-datetime/1 invalid date cells per model column read since the last call (prep::PrepScratch).
    pub fn take_invalid_dates(&mut self) -> Vec<usize> {
        self.prep.take_invalid_dates()
    }
}

/// A minimal float .tfpb over `manifest` (networks.count 1, one unit per layer, zero weights) for the host side.
fn host_shell(manifest: &Json, a: &BTreeMap<String, Arr>, n_out: usize) -> Result<Vec<u8>> {
    let mut m = manifest.clone();
    if m.get("networks").map_or(false, |v| !v.is_null()) {
        let seeds = m["networks"].get("seeds").and_then(|s| s.as_array()).and_then(|s| s.first().cloned()).unwrap_or(json!(0));
        m["networks"] = json!({"count": 1, "seeds": [seeds]});
    }
    let st = &m["student"];
    let f = st["continuous"].as_array().map(|v| v.len()).unwrap_or(0);
    let nc = st["coded"].as_array().map(|v| v.len()).unwrap_or(0);
    let depth = st["depth"].as_u64().unwrap_or(0) as usize;
    let mut arrays: Vec<(String, &str, Vec<usize>, Vec<u8>)> = Vec::new();
    let f32s = |v: Vec<f32>| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let i32s = |v: Vec<i32>| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    arrays.push(("knots".into(), "f32", vec![f, 1], f32s(vec![0.0; f])));
    arrays.push(("counts".into(), "i32", vec![f], i32s(vec![1; f])));
    arrays.push(("spline".into(), "f32", vec![f, 1, 1], f32s(vec![0.0; f])));
    let mut width = f;
    if nc > 0 {
        let cats = match &get(a, "categories")?.data { Raw::F32(v) => v.clone(), _ => return Err(err("categories must be f32")) };
        let sizes: Vec<i32> = get(a, "category_sizes")?.ints()?.iter().map(|&v| v as i32).collect();
        let offs: Vec<i32> = get(a, "offsets")?.ints()?.iter().map(|&v| v as i32).collect();
        let v = sizes.iter().map(|&s| s as usize + 1).sum::<usize>();
        arrays.push(("categories".into(), "f32", vec![cats.len()], f32s(cats)));
        arrays.push(("category_sizes".into(), "i32", vec![sizes.len()], i32s(sizes)));
        arrays.push(("offsets".into(), "i32", vec![offs.len()], i32s(offs)));
        arrays.push(("table".into(), "f32", vec![v, 1], f32s(vec![0.0; v])));
        width += nc;
    }
    for i in 0..depth {
        arrays.push((format!("hidden{i}.weight"), "f32", vec![1, width], f32s(vec![0.0; width])));
        arrays.push((format!("hidden{i}.bias"), "f32", vec![1], f32s(vec![0.0])));
        width = 1;
    }
    arrays.push(("head.weight".into(), "f32", vec![n_out, width], f32s(vec![0.0; n_out * width])));
    arrays.push(("head.bias".into(), "f32", vec![n_out], f32s(vec![0.0; n_out])));
    let (mut data, mut entries) = (Vec::new(), serde_json::Map::new());
    for (name, dt, shape, bytes) in arrays {
        entries.insert(name, json!({"dtype": dt, "shape": shape, "offset": data.len(), "nbytes": bytes.len()}));
        data.extend_from_slice(&bytes);
        data.resize(data.len().div_ceil(64) * 64, 0);
    }
    let header = json!({"format": crate::format::FORMAT, "manifest": m, "quantization": null, "arrays": entries,
                        "data_bytes": data.len(), "data_crc32": crc32(&data)});
    let hj = serde_json::to_vec(&header).map_err(|e| err(format!("{e}")))?;
    let doff = (16 + hj.len()).div_ceil(64) * 64;
    let mut out = Vec::with_capacity(doff + data.len());
    out.extend_from_slice(crate::format::MAGIC);
    out.extend_from_slice(&crate::format::VERSION.to_le_bytes());
    out.extend_from_slice(&(hj.len() as u32).to_le_bytes());
    out.extend_from_slice(&(doff as u32).to_le_bytes());
    out.extend_from_slice(&hj);
    out.resize(doff, 0);
    out.extend_from_slice(&data);
    Ok(out)
}

impl IntModel {
    pub fn load(path: impl AsRef<std::path::Path>) -> Result<IntModel> {
        let bytes = std::fs::read(path.as_ref()).map_err(|e| err(format!("{}: {e}", path.as_ref().display())))?;
        IntModel::from_bytes(&bytes)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<IntModel> {
        let (header, arrays) = parse(bytes)?;
        let nets = IntNets::build(&header, &arrays)?;
        let manifest = header["manifest"].clone();
        let host = Model::from_bytes(&host_shell(&manifest, &arrays, nets.n_out)?, Mode::F32)
            .map_err(|e| err(format!("int-only manifest: {}", e.0)))?;
        if host.prep.width != nets.cont.len() + nets.coded.len() || nets.score_scale.len() != nets.n_out {
            return Err(err("int-only file: inputs or outputs disagree with the manifest"));
        }
        if nets.class_scores != (host.task.is_class() || host.task == crate::Task::Multilabel) {
            return Err(err("int-only file: score kind disagrees with the task"));
        }
        Ok(IntModel { header, manifest, nets, host, file_bytes: bytes.len() })
    }

    pub fn task(&self) -> crate::Task {
        self.host.task
    }
    pub fn n_out(&self) -> usize {
        self.nets.n_out
    }
    pub fn networks(&self) -> usize {
        self.nets.networks()
    }
    /// Read date columns under tfp-datetime/1 (prep::Prep::set_datetime_v1), as Model::set_datetime_v1.
    pub fn set_datetime_v1(&mut self) {
        self.host.set_datetime_v1();
    }
    pub fn weight_bytes(&self) -> usize {
        self.nets.weight_bytes()
    }
    pub fn memory_bytes(&self) -> usize {
        self.nets.memory_bytes()
    }
    pub fn classes(&self) -> Option<&Vec<String>> {
        self.host.classes.as_ref()
    }
    /// The X_enc width (prepared columns).
    pub fn width(&self) -> usize {
        self.host.prep.width
    }
    pub fn plan(&self, header: &[String]) -> Plan {
        self.host.plan(header)
    }
    pub fn scratch(&self) -> Scratch {
        Scratch { prep: self.host.prep.scratch(), x: vec![0f32; BLOCK * self.host.prep.width], int: self.nets.scratch(BLOCK) }
    }
    /// A scratch for one row at a time (the device-sized working set).
    pub fn scratch_one(&self) -> Scratch {
        Scratch { prep: self.host.prep.scratch(), x: vec![0f32; self.host.prep.width], int: self.nets.scratch(1) }
    }

    /// Raw rows start..start+n -> integer scores (n x n_out). No allocation.
    pub fn scores_block(&self, plan: &Plan, rows: &dyn RowSource, start: usize, n: usize, s: &mut Scratch, out: &mut [i32]) {
        let w = self.host.prep.width;
        let (no, cap) = (self.nets.n_out, s.int.rows);
        let mut done = 0;
        while done < n {
            let b = (n - done).min(cap);
            for i in 0..b {
                self.host.prep.row(plan, rows, start + done + i, &mut s.prep, &mut s.x[i * w..(i + 1) * w]);
            }
            self.nets.scores_block(&s.x, w, b, &mut s.int, &mut out[done * no..(done + b) * no]);
            done += b;
        }
    }

    /// Raw rows -> integer scores (n x n_out).
    pub fn scores(&self, rows: &dyn RowSource, threads: Threads) -> Vec<i32> {
        let (n, no) = (rows.n_rows(), self.nets.n_out);
        let plan = self.plan(rows.header());
        let mut out = vec![0i32; n * no];
        match threads {
            #[cfg(feature = "parallel")]
            Threads::All => {
                let tr = crate::task_rows(n);
                out.par_chunks_mut(tr * no.max(1)).enumerate().for_each_init(
                    || self.scratch(),
                    |s, (ci, chunk)| self.scores_block(&plan, rows, ci * tr, chunk.len() / no.max(1), s, chunk),
                )
            }
            _ => {
                let mut s = self.scratch();
                self.scores_block(&plan, rows, 0, n, &mut s, &mut out);
            }
        }
        out
    }

    /// Encoded rows (n x width, float32, after the manifest's column rules) -> integer scores.
    pub fn scores_enc(&self, x: &[f32], n: usize) -> Vec<i32> {
        let (w, no) = (self.host.prep.width, self.nets.n_out);
        let mut s = self.nets.scratch(BLOCK);
        let mut out = vec![0i32; n * no];
        let mut r = 0;
        while r < n {
            let b = (n - r).min(BLOCK);
            self.nets.scores_block(&x[r * w..(r + b) * w], w, b, &mut s, &mut out[r * no..(r + b) * no]);
            r += b;
        }
        out
    }

    /// Host side: scores -> the float outputs a float file's answers take (classes: softmax(z / T) is the base-2
    /// softmax of the scores; numbers: the networks' average output).
    pub fn logits_equiv(&self, scores: &[i32]) -> Vec<f32> {
        let no = self.nets.n_out;
        scores.iter().enumerate().map(|(i, &v)| (v as f64 * self.nets.score_scale[i % no]) as f32).collect()
    }

    /// Classes: the device's integer softmax weights (`exp2_weights` with the file's table).
    pub fn device_weights(&self, scores: &[i32]) -> Vec<u32> {
        exp2_weights(scores, self.nets.n_out, &self.nets.exp2)
    }

    /// Classes: probabilities from the device's integer softmax (`exp2_weights`), one division per class.
    pub fn probabilities_device(&self, scores: &[i32]) -> Vec<f64> {
        let no = self.nets.n_out;
        let w = exp2_weights(scores, no, &self.nets.exp2);
        let mut p = vec![0f64; w.len()];
        for (wr, pr) in w.chunks(no).zip(p.chunks_mut(no)) {
            let s: f64 = wr.iter().map(|&v| v as f64).sum();
            for (a, &b) in pr.iter_mut().zip(wr) { *a = b as f64 / s; }
        }
        p
    }

    /// Raw rows -> answers (as `Model::predict`), from the integer scores.
    pub fn predict(&self, rows: &dyn RowSource, threads: Threads) -> Result<Output> {
        if rows.n_rows() > 1_000_000 || rows.n_rows().checked_mul(self.n_out()).filter(|&n| n <= crate::format::MAX_OUTPUT_ELEMENTS).is_none() { return Err(err("prediction batch exceeds limits; use bounded blocks")); }
        let z = self.logits_equiv(&self.scores(rows, threads));
        let groups = if self.host.task == crate::Task::Ranking { Some(self.host.groups(rows)) } else { None };
        // an integer-only file carries no linear base today (the host refuses the manifest entry without its array);
        // the base is passed all the same, so such a file could never be answered with the difference
        let base = self.host.base_outputs(rows, threads)?;
        self.host.answer_base(z, None, groups, None, None, base)
    }

    /// Scores -> answers (`point`: numbers only).
    pub fn answer(&self, scores: &[i32], point: Option<crate::Point>, groups: Option<Vec<Option<String>>>) -> Result<Output> {
        if scores.len() % self.n_out() != 0 { return Err(err("integer score row shape mismatch")); }
        self.host.answer_groups(self.logits_equiv(scores), point, groups)
    }

    /// The column names the model reads.
    pub fn columns(&self) -> Vec<String> {
        self.host.columns()
    }
}

#[cfg(test)]
mod safety_tests {
    use super::*;
    #[test]
    fn rejects_header_overflow_and_overlap_before_copying() {
        let mut truncated = vec![0u8;16];
        truncated[..4].copy_from_slice(crate::format::MAGIC);
        truncated[8..12].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(!is_int_file(&truncated));
        assert!(parse(&truncated).is_err());
        let f:Json=serde_json::from_str(include_str!("../../quant/fixtures/int_only.json")).unwrap();
        let hex=f["cases"][0]["int_hex"].as_str().unwrap();
        let bytes:Vec<u8>=hex.as_bytes().chunks(2).map(|c|u8::from_str_radix(std::str::from_utf8(c).unwrap(),16).unwrap()).collect();
        let mut h:Json=serde_json::from_slice(&bytes[16..16+u32_at(&bytes,8) as usize]).unwrap();
        let entry=h["arrays"].as_object().unwrap().values().find(|v|v["nbytes"].as_u64().unwrap()>0).unwrap().clone();
        h["arrays"]["duplicate"]=entry;
        let hj=serde_json::to_vec(&h).unwrap();let offset=(16+hj.len()+63)&!63;
        let mut changed=vec![];changed.extend_from_slice(&bytes[..8]);changed.extend_from_slice(&(hj.len() as u32).to_le_bytes());changed.extend_from_slice(&(offset as u32).to_le_bytes());changed.extend_from_slice(&hj);changed.resize(offset,0);changed.extend_from_slice(&bytes[u32_at(&bytes,12) as usize..]);
        assert!(parse(&changed).err().unwrap().0.contains("overlapping"));
        let m=IntModel::from_bytes(&bytes).unwrap();
        assert!(m.answer(&[1],None,None).is_err());
    }
}
