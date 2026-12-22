//! The neural network of predict.py (Model._logits): per-column spline embeddings for continuous inputs, table
//! rows for coded inputs, `depth` GELU layers and a linear head. Three ways to run the matrices (Mode).
//! tfp-model-v3.1 (0.4.4, tfp/fold.py): the first layer is folded into the encoder for some inputs; their two fold
//! rows (or category row) are blended and added to the first layer's sum, after the factored inputs' product.
//! tfp-model-v5 (0.8.0): each network has its own layout (`Layout`): Kronecker-factored hidden layers (`Layer::Kron`,
//! y = sum_q A_q X B_q^T on each row's m x m grid, two small products per row instead of an (m*m)^2 matrix) and the
//! periodic number encoding (PBLD: F * (O + 1) features after the spline embeddings, before the coded inputs).

#[cfg(target_arch = "x86_64")]
use crate::erf::gelu_fast_slice;
use crate::erf::gelu_slice;
use crate::format::{Array, ArrayData};
use crate::kernels::{
    gemm_f32, gemm_f32_gelu, gemm_i8, gemm_i8_s8_opt, gemm_i8_s8_vnni_opt, gemm_i8_u7_opt, gemm_i8w, gemm_i8w_gelu,
    has_avx512_vnni, pack_f32, pack_i8, pack_i8_k4, quantize_act, quantize_act_s8, quantize_act_s8_bias128,
    quantize_act_u7, quantize_rows, I8Kernel, PANEL,
};
use crate::{err, Result};
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// Full precision: float32 weights (an int8 file is dequantised at load).
    F32,
    /// int8 weights from the file, unpacked to float32 at load; then as F32.
    Int8Unpacked,
    /// int8 weights x int8 activations (quantised per row at run time), int32 sums.
    Int8Computed,
    /// The file's int8 matrices kept int8 in memory (a quarter of F32's weight bytes), widened to float32(q) * scale
    /// inside the multiply: the same arithmetic as F32 on the dequantised weights, so the same answers bit for bit.
    /// Matrices the file stores in f32 stay f32 and nothing is quantised at load, so an f32 file runs exactly as F32.
    Int8Resident,
}

impl Mode {
    pub fn parse(s: &str) -> Option<Mode> {
        Some(match s {
            "f32" => Mode::F32,
            "int8-unpacked" | "int8_unpacked" | "unpacked" => Mode::Int8Unpacked,
            "int8" | "int8-computed" | "int8_computed" | "computed" => Mode::Int8Computed,
            "int8-resident" | "int8_resident" | "resident" => Mode::Int8Resident,
            _ => return None,
        })
    }
    pub fn name(self) -> &'static str {
        match self {
            Mode::F32 => "f32",
            Mode::Int8Unpacked => "int8-unpacked",
            Mode::Int8Computed => "int8-computed",
            Mode::Int8Resident => "int8-resident",
        }
    }
    /// An f32 file's matrices are quantised at load (as the int8 exporter would) in this mode.
    fn quantizes_f32(self) -> bool {
        matches!(self, Mode::Int8Unpacked | Mode::Int8Computed)
    }
}

enum Layer {
    F32 { inp: usize, out: usize, packed: Vec<f32>, bias: Vec<f32> },
    I8 {
        inp: usize,
        in_pad: usize,
        out: usize,
        q: Vec<i8>,
        scale: Vec<f32>,
        bias: Vec<f32>,
        pk4: Vec<i8>,
        sw_pad: Vec<f32>,
        csum_s: Vec<f32>,
        cs128: Vec<i32>,
        bias_pad: Vec<f32>,
        has_neg128: bool,
    },
    /// Mode::Int8Resident: int8 panels as F32's (kernels::pack_i8), scale and bias padded to whole panels.
    I8W { inp: usize, out: usize, packed: Vec<i8>, scale: Vec<f32>, bias: Vec<f32> },
    /// tfp-model-v5: an (m*m) x (m*m) layer stored as W = sum_q kron(A_q, B_q) (r factor pairs, float32; an int8 file's
    /// factors are unpacked at load and run in float32 in every mode). `bt` holds every B_q transposed.
    Kron { m: usize, r: usize, a: Vec<f32>, bt: Vec<f32>, bias: Vec<f32> },
}

impl Layer {
    fn out(&self) -> usize {
        match self {
            Layer::F32 { out, .. } | Layer::I8 { out, .. } | Layer::I8W { out, .. } => *out,
            Layer::Kron { m, .. } => m * m,
        }
    }
    fn inp(&self) -> usize {
        match self {
            Layer::F32 { inp, .. } | Layer::I8 { inp, .. } | Layer::I8W { inp, .. } => *inp,
            Layer::Kron { m, .. } => m * m,
        }
    }
    fn weight_bytes(&self) -> usize {
        match self {
            Layer::F32 { packed, .. } => packed.len() * 4,
            Layer::I8 { q, scale, .. } => q.len() + scale.len() * 4,
            Layer::I8W { packed, scale, .. } => packed.len() + scale.len() * 4,
            Layer::Kron { a, bt, .. } => (a.len() + bt.len()) * 4,
        }
    }

    /// Single-row forward affine pass in float64 (used by analytical reverse-mode gradient computation).
    fn forward_row_f64(&self, x: &[f64], y: &mut [f64], add_bias: bool) {
        match self {
            Layer::F32 { inp, out, packed, bias } => {
                for o in 0..*out {
                    y[o] = if add_bias { bias[o] as f64 } else { 0.0 };
                }
                if *inp == 0 {
                    return;
                }
                let nb = out.div_ceil(PANEL);
                for b in 0..nb {
                    let rows = (*out - b * PANEL).min(PANEL);
                    let panel = &packed[b * *inp * PANEL..(b + 1) * *inp * PANEL];
                    let dst = &mut y[b * PANEL..b * PANEL + rows];
                    for k in 0..*inp {
                        let xk = x[k];
                        let p = &panel[k * PANEL..k * PANEL + rows];
                        for l in 0..rows {
                            dst[l] += (p[l] as f64) * xk;
                        }
                    }
                }
            }
            Layer::I8W { inp, out, packed, scale, bias } => {
                for o in 0..*out {
                    y[o] = 0.0;
                }
                if *inp > 0 {
                    let nb = out.div_ceil(PANEL);
                    for b in 0..nb {
                        let rows = (*out - b * PANEL).min(PANEL);
                        let panel = &packed[b * *inp * PANEL..(b + 1) * *inp * PANEL];
                        let dst = &mut y[b * PANEL..b * PANEL + rows];
                        for k in 0..*inp {
                            let xk = x[k];
                            let p = &panel[k * PANEL..k * PANEL + rows];
                            for l in 0..rows {
                                dst[l] += (p[l] as f64) * xk;
                            }
                        }
                    }
                }
                for o in 0..*out {
                    y[o] = y[o] * (scale[o] as f64) + if add_bias { bias[o] as f64 } else { 0.0 };
                }
            }
            Layer::I8 { inp, in_pad, out, q, scale, bias, .. } => {
                for o in 0..*out {
                    let row = &q[o * *in_pad..o * *in_pad + *inp];
                    let mut acc = 0.0f64;
                    for k in 0..*inp {
                        acc += (row[k] as f64) * x[k];
                    }
                    y[o] = acc * (scale[o] as f64) + if add_bias { bias[o] as f64 } else { 0.0 };
                }
            }
            Layer::Kron { m, r, a, bt, bias } => {
                let m = *m;
                let mm = m * m;
                let mut t = vec![0.0f64; mm];
                for u in 0..mm {
                    y[u] = if add_bias { bias[u] as f64 } else { 0.0 };
                }
                for q in 0..*r {
                    let aq = &a[q * mm..(q + 1) * mm];
                    let bq = &bt[q * mm..(q + 1) * mm];
                    t.fill(0.0);
                    for i in 0..m {
                        for k in 0..m {
                            let xv = x[i * m + k];
                            for j in 0..m {
                                t[i * m + j] += xv * (bq[k * m + j] as f64);
                            }
                        }
                    }
                    for i in 0..m {
                        for k in 0..m {
                            let av = aq[i * m + k] as f64;
                            for j in 0..m {
                                y[i * m + j] += av * t[k * m + j];
                            }
                        }
                    }
                }
            }
        }
    }

    /// Single-row reverse-mode affine transpose `dx = W^T dy` in float64.
    fn backward_row_f64(&self, dy: &[f64], dx: &mut [f64]) {
        match self {
            Layer::F32 { inp, out, packed, .. } => {
                dx[..*inp].fill(0.0);
                if *inp == 0 {
                    return;
                }
                let nb = out.div_ceil(PANEL);
                for b in 0..nb {
                    let rows = (*out - b * PANEL).min(PANEL);
                    let panel = &packed[b * *inp * PANEL..(b + 1) * *inp * PANEL];
                    let dy_b = &dy[b * PANEL..b * PANEL + rows];
                    for k in 0..*inp {
                        let p = &panel[k * PANEL..k * PANEL + rows];
                        let mut acc = 0.0f64;
                        for l in 0..rows {
                            acc += (p[l] as f64) * dy_b[l];
                        }
                        dx[k] += acc;
                    }
                }
            }
            Layer::I8W { inp, out, packed, scale, .. } => {
                dx[..*inp].fill(0.0);
                if *inp == 0 {
                    return;
                }
                let nb = out.div_ceil(PANEL);
                let mut dy_s = [0.0f64; PANEL];
                for b in 0..nb {
                    let rows = (*out - b * PANEL).min(PANEL);
                    for l in 0..rows {
                        dy_s[l] = dy[b * PANEL + l] * (scale[b * PANEL + l] as f64);
                    }
                    let panel = &packed[b * *inp * PANEL..(b + 1) * *inp * PANEL];
                    for k in 0..*inp {
                        let p = &panel[k * PANEL..k * PANEL + rows];
                        let mut acc = 0.0f64;
                        for l in 0..rows {
                            acc += (p[l] as f64) * dy_s[l];
                        }
                        dx[k] += acc;
                    }
                }
            }
            Layer::I8 { inp, in_pad, out, q, scale, .. } => {
                dx[..*inp].fill(0.0);
                for o in 0..*out {
                    let dy_s = dy[o] * (scale[o] as f64);
                    let row = &q[o * *in_pad..o * *in_pad + *inp];
                    for k in 0..*inp {
                        dx[k] += (row[k] as f64) * dy_s;
                    }
                }
            }
            Layer::Kron { m, r, a, bt, .. } => {
                // Forward: Y = sum_q A_q X B_q^T  =>  dX = sum_q A_q^T dY B_q, where B_q[j, l] = bt[l, j].
                let m = *m;
                let mm = m * m;
                dx[..mm].fill(0.0);
                let mut t = vec![0.0f64; mm];
                for q in 0..*r {
                    let aq = &a[q * mm..(q + 1) * mm];
                    let bq = &bt[q * mm..(q + 1) * mm];
                    t.fill(0.0);
                    // t[i, l] = sum_j dy[i, j] * bt[l, j]
                    for i in 0..m {
                        for l in 0..m {
                            let mut acc = 0.0f64;
                            for j in 0..m {
                                acc += dy[i * m + j] * (bq[l * m + j] as f64);
                            }
                            t[i * m + l] = acc;
                        }
                    }
                    // dx[k, l] += sum_i A_q[i, k] * t[i, l]
                    for k in 0..m {
                        for i in 0..m {
                            let av = aq[i * m + k] as f64;
                            for l in 0..m {
                                dx[k * m + l] += av * t[i * m + l];
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Maximum number of BatchEnsemble rank-1 heads (`networks.nets[i].ensemble_k`, tfp-runtime-0.15).
pub const MAX_ENSEMBLE_K: usize = 32;

/// tfp-model-v5: one network's layout (manifest `networks.nets[i]`), checked by the caller (`tfp_rt::network_layouts`).
#[derive(Clone, Debug)]
pub struct Layout {
    /// One entry per hidden layer: true = Kronecker-factored ("kron"), false = dense. The first is always dense.
    pub kron: Vec<bool>,
    /// The file's periodic-encoding settings when this network uses the encoding (`"pbld": true`).
    pub pbld: Option<PbldSpec>,
    /// tfp-runtime-0.15 TabM-style BatchEnsemble head count (1 = standard single network; 2..=32 = rank-1 adapters).
    pub ensemble_k: usize,
}

impl Default for Layout {
    fn default() -> Self {
        Self { kron: Vec::new(), pbld: None, ensemble_k: 1 }
    }
}

/// Per-layer rank-1 BatchEnsemble adapter: `y_k = (W (x_k * r_k)) * s_k + (bias + be_b_k)`.
struct BeLayer {
    r: Vec<f32>,
    s: Vec<f32>,
    b: Vec<f32>,
}

struct BatchEnsemble {
    k: usize,
    layers: Vec<BeLayer>,
    head: BeLayer,
}

impl BatchEnsemble {
    fn weight_bytes(&self) -> usize {
        let one = |l: &BeLayer| (l.r.len() + l.s.len() + l.b.len()) * 4;
        self.layers.iter().map(one).sum::<usize>() + one(&self.head)
    }
}

/// The manifest `pbld` block: H frequencies, O outputs per input, the clip bound, and which input squash the spec
/// names (tfp-pbld-v1: the smooth clip; tfp-pbld-v2, tool 0.9.0: log tails; pbld_squash).
#[derive(Clone, Copy, Debug)]
pub struct PbldSpec {
    pub frequencies: usize,
    pub outputs: usize,
    pub clip: f64,
    pub log_tails: bool,
}

/// tfp-pbld-v2: |u| is capped here before the log tail (predict.PBLD_CAP).
pub const PBLD_CAP: f64 = 100.0;

/// The periodic encoding's input squash on a scaled value u in float64 (predict.pbld_squash). tfp-pbld-v1:
/// u / sqrt(1 + (u / clip)^2). tfp-pbld-v2 (log tails): u capped to +-PBLD_CAP, kept within +-clip, and
/// sign(u) * (clip + ln_1p(|u| - clip)) beyond it.
#[inline]
pub fn pbld_squash(u: f64, clip: f64, log_tails: bool) -> f64 {
    if log_tails {
        let u = u.clamp(-PBLD_CAP, PBLD_CAP);
        let a = u.abs();
        if a <= clip { u } else { u.signum() * (clip + (a - clip).max(0.0).ln_1p()) }
    } else {
        let t = u / clip;
        u / (1.0 + t * t).sqrt()
    }
}

/// Exact analytical derivative d(pbld_squash(u))/du in float64.
#[inline]
pub fn pbld_squash_deriv(u: f64, clip: f64, log_tails: bool) -> f64 {
    if log_tails {
        let a = u.abs();
        if a > PBLD_CAP {
            0.0
        } else if a <= clip {
            1.0
        } else {
            1.0 / (1.0 + (a - clip))
        }
    } else {
        let t = u / clip;
        let denom = 1.0 + t * t;
        1.0 / (denom * denom.sqrt())
    }
}

/// One network's periodic encoding: the shared robust scaling (centre, scale: [F]) and its own maps.
struct Pbld {
    h: usize,
    o: usize,
    clip: f64,
    log_tails: bool,
    centre: Vec<f32>,
    scale: Vec<f32>,
    w1: Vec<f32>,
    b1: Vec<f32>,
    w2: Vec<f32>,
    /// Pre-transposed `[f, o, h]` layout for register-pinned AVX2+FMA block PBLD encoding.
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    w2_t: Vec<f32>,
    b2: Vec<f32>,
}

pub struct Net {
    // encoder
    f: usize,
    k: usize,
    ke: usize,
    d: usize,
    knots: Vec<f32>,
    cmpk: Vec<f32>,
    lo: Vec<f32>,
    hi: Vec<f32>,
    maxleft: Vec<usize>,
    single: Vec<bool>,
    spline: Vec<f32>,
    pub cont: Vec<usize>,
    pub coded: Vec<usize>,
    cats: Vec<Vec<f32>>,
    offsets: Vec<usize>,
    table: Vec<f32>,
    td: usize,
    pub width0: usize,
    layers: Vec<Layer>,
    /// Per embedding field: its projection (None: projection_width 0, the vector itself), its length D and its flag.
    vectors: Vec<(Option<Layer>, usize, bool)>,
    ordinary_width: usize,
    head: Layer,
    pub n_out: usize,
    /// Row stride of the activation buffers (widest layer, padded to 16).
    pub ld: usize,
    pub mode: Mode,
    pub kernel: I8Kernel,
    /// true: fdlibm erf in every GELU (bit-compatible with predict.py); false (default): erf_fast, ~5x faster.
    pub exact_gelu: bool,
    /// Matrices run from int8 weights (from the file, or quantised at load for an f32 file in an int8 mode).
    pub quantized: Vec<String>,
    /// tfp-model-v3.1: the first layer folded into the encoder (the fields below; `spline` / `table` then hold only
    /// the factored inputs' rows, without padding, and `width0` is their width).
    pub folded: bool,
    kn: Vec<f32>,
    kstart: Vec<usize>,
    kcount: Vec<usize>,
    fac_c: Vec<usize>,
    fold_c: Vec<usize>,
    fac_d: Vec<usize>,
    fold_d: Vec<usize>,
    /// Per encoder input (continuous j, then coded c at f + c): its first row in spline / table (factored) or fold.
    start: Vec<usize>,
    /// The fold rows, with row 0 of every folded input stored explicitly (zeros); row width = the first layer's.
    fold: Vec<f32>,
    w1: usize,
    /// tfp-model-v5: the periodic encoding (None: the network has none) and its width F * (O + 1).
    pbld: Option<Pbld>,
    pbw: usize,
    /// tfp-runtime-0.15: unclamped linear extrapolation past outer spline knots (`student.spline_tail == "linear"`).
    spline_linear_tail: bool,
    /// tfp-runtime-0.15: optional TabM-style rank-1 BatchEnsemble adapters (`ensemble_k >= 2`).
    be: Option<BatchEnsemble>,
    /// tfp-runtime-0.15: optional per-member stem channel scale (`[hidden0.out()]`) for `shared_stem` ensembles.
    stem_scale: Option<Vec<f32>>,
}

/// Private deep trunk (`hidden1..hidden{D-1}` + `head`) of member `1..K-1` in a `tfp-runtime-0.15` `shared_stem` ensemble.
pub struct StemTail {
    pub stem_width: usize,
    pub n_out: usize,
    pub ld: usize,
    pub stem_scale: Option<Vec<f32>>,
    layers: Vec<Layer>,
    head: Layer,
    pub mode: Mode,
    pub kernel: I8Kernel,
    pub exact_gelu: bool,
    pub quantized: Vec<String>,
}

/// Per-thread buffers for a block of rows.
pub struct NetScratch {
    h: Vec<f32>,
    g: Vec<f32>,
    qx: Vec<i8>,
    ux: Vec<u8>,
    sx: Vec<f32>,
    x0: Vec<f32>,
    rows: usize,
    /// v3.1: one row's sum of fold rows (float64, fed by float32 blocks of 32 inputs).
    acc: Vec<f64>,
    acc32: Vec<f32>,
    /// v3.1: each row's knot interval (continuous inputs) and table row (coded inputs), and blend weights.
    pos: Vec<u32>,
    frac: Vec<f32>,
    vector_projection: Vec<f32>,
    vector_qx: Vec<i8>,
    /// tfp-runtime-0.15 BatchEnsemble: saved encoded input block `[rows, ld]` reused across K members.
    be_enc: Vec<f32>,
    /// tfp-runtime-0.15 BatchEnsemble: scratch buffer `[rows * n_out]` for one member's logits when tracking ensemble spread.
    be_member: Vec<f32>,
    /// tfp-runtime-0.15 Shared Input Stem: saved `GELU(hidden0(encode(X)))` block `[rows, net0.ld]` reused across K members.
    stem: Vec<f32>,
}

fn get<'a>(a: &'a BTreeMap<String, Array>, k: &str) -> Result<&'a Array> {
    a.get(k).ok_or_else(|| err(format!("model file lacks array {k}")))
}

fn usize_list(v: &serde_json::Value, what: &str) -> Result<Vec<usize>> {
    v.as_array()
        .ok_or_else(|| err(format!("manifest network block {what} is not a list")))?
        .iter()
        .map(|x| crate::format::checked_usize(x.as_u64().ok_or_else(|| err(format!("bad index in network block {what}")))?, what))
        .collect()
}

/// tfp-model-v3.1: per encoder input its row count, whether it is folded, and its first row (spline / table / fold,
/// row 0 of a folded input counted), plus the factored spline rows, table rows and stored fold rows (n - 1 each).
fn folded_layout(counts: &[i64], sizes: &[i64], factored: &[usize]) -> (Vec<usize>, Vec<bool>, Vec<usize>, [usize; 3]) {
    let n: Vec<usize> = counts.iter().map(|&c| c as usize).chain(sizes.iter().map(|&s| s as usize + 1)).collect();
    let mut folded = vec![true; n.len()];
    for &j in factored { if j < n.len() { folded[j] = false; } }
    let (mut start, mut rows, mut full) = (vec![0usize; n.len()], [0usize; 3], 0usize);
    for j in 0..n.len() {
        if folded[j] {
            start[j] = full;
            full += n[j];
            rows[2] += n[j] - 1;
        } else if j < counts.len() {
            start[j] = rows[0];
            rows[0] += n[j];
        } else {
            start[j] = rows[1];
            rows[1] += n[j];
        }
    }
    (n, folded, start, rows)
}

fn parse_spline_linear_tail(student: &serde_json::Value) -> Result<bool> {
    match student.get("spline_tail") {
        None | Some(serde_json::Value::Null) => Ok(false),
        Some(serde_json::Value::String(s)) if s == "clamp" => Ok(false),
        Some(serde_json::Value::String(s)) if s == "linear" => Ok(true),
        Some(_) => Err(err("network spline_tail must be \"clamp\" or \"linear\"")),
    }
}

/// Validate the complete network before indexing any shape, slicing blocks or packing weights.
fn validate_with(arrays: &BTreeMap<String, Array>, student: &serde_json::Value, factored: Option<&[usize]>,
                 vectors: &[crate::vector_field::VectorField], layout: Option<&Layout>) -> Result<()> {
    parse_spline_linear_tail(student)?;
    let ens_k = layout.map_or(1, |l| l.ensemble_k);
    if !(1..=MAX_ENSEMBLE_K).contains(&ens_k) {
        return Err(err(format!("ensemble_k must be 1..={MAX_ENSEMBLE_K}")));
    }
    if ens_k > 1 && (factored.is_some() || !vectors.is_empty()) {
        return Err(err("batch ensemble networks do not support folded layer1 or vector fields"));
    }
    let rank = |name: &str, n: usize| -> Result<&Array> {
        let a = get(arrays, name)?;
        if a.shape.len() != n { return Err(err(format!("{name}: expected rank {n}, got {}", a.shape.len()))); }
        let len = a.shape.iter().try_fold(1usize, |n, &d| n.checked_mul(d)).ok_or_else(|| err("shape overflow"))?;
        let actual = match &a.data {
            ArrayData::F32(v) => v.len(),
            ArrayData::I32(v) => v.len(),
            ArrayData::I8 { q, .. } => q.len(),
            ArrayData::U4 { .. } | ArrayData::U8(_) => {
                return Err(err(format!("{name}: u4/u8 arrays are not tabular network weights")));
            }
        };
        if len != actual { return Err(err(format!("{name}: shape/data length mismatch"))); }
        Ok(a)
    };
    for (name, a) in arrays {
        match &a.data {
            ArrayData::F32(v) => {
                if name != "knots" && v.iter().any(|x| !x.is_finite()) { return Err(err(format!("{name}: nonfinite parameter"))); }
            }
            ArrayData::I8 { q, scale } => {
                // a matrix [out, in] (one scale per output row) or a v5 Kronecker factor stack [r, m, m] (per factor row)
                let kron = a.shape.len() == 3 && (name.ends_with(".kron_a") || name.ends_with(".kron_b"));
                let cols = a.shape.last().copied().unwrap_or(0);
                if !(a.shape.len() == 2 || kron) || a.shape.contains(&0) || q.len() != a.len() || scale.len() != a.len() / cols
                    || scale.iter().any(|x| !x.is_finite() || *x < 0.0) { return Err(err(format!("{name}: invalid int8 matrix"))); }
                // per row: no -128, and the largest |q| * scale finite (so every float32(q) * scale is)
                if q.chunks_exact(cols).zip(scale).any(|(row, &sc)| {
                    let (min, max) = row.iter().fold((0i8, 0i8), |(lo, hi), &v| (lo.min(v), hi.max(v)));
                    min == -128 || !((min as f32).abs().max(max as f32) * sc).is_finite()
                }) {
                    return Err(err(format!("{name}: invalid symmetric int8/dequantized parameter")));
                }
                if !kron && !name.ends_with(".weight") { return Err(err("int8 is only supported for layer weights")); }
            }
            ArrayData::I32(_) => {}
            ArrayData::U4 { .. } | ArrayData::U8(_) => {
                return Err(err(format!("{name}: u4/u8 arrays are not tabular network weights")));
            }
        }
        if matches!(name.as_str(), "counts" | "category_sizes" | "offsets") {
            if !matches!(a.data, ArrayData::I32(_)) { return Err(err(format!("{name}: requires i32"))); }
        } else if matches!(a.data, ArrayData::I32(_)) { return Err(err(format!("{name}: requires floating weights"))); }
    }
    let mut width = match factored {
        Some(fac) => validate_folded(arrays, student, fac, &rank)?,
        None => validate_encoder(arrays, student, &rank, !vectors.is_empty())?,
    };
    let depth = crate::format::checked_usize(student["depth"].as_u64().ok_or_else(|| err("bad network depth"))?, "depth")?;
    if depth > 64 { return Err(err("depth exceeds 64")); }
    // tfp-model-v5: the periodic encoding's arrays (the shared scaling is checked whenever the file has it)
    let f = usize_list(&student["continuous"], "continuous")?.len();
    if arrays.contains_key("pbld.centre") || arrays.contains_key("pbld.scale") {
        let (c, sc) = (rank("pbld.centre", 1)?, rank("pbld.scale", 1)?);
        if c.shape != [f] || sc.shape != [f] || !matches!(c.data, ArrayData::F32(_)) || !matches!(sc.data, ArrayData::F32(_)) {
            return Err(err("pbld arrays disagree with the inputs"));
        }
    }
    if let Some(p) = layout.and_then(|l| l.pbld) {
        if factored.is_some() { return Err(err("a folded v5 file has no periodic encoding and no embedding columns")); }
        if f == 0 { return Err(err("the periodic encoding needs a continuous input")); }
        let (h, o) = (p.frequencies, p.outputs);
        for (name, shape) in [("pbld.w1", vec![f, h]), ("pbld.b1", vec![f, h]), ("pbld.w2", vec![f, h, o]), ("pbld.b2", vec![f, o])] {
            let a = rank(name, shape.len())?;
            if a.shape != shape || !matches!(a.data, ArrayData::F32(_)) { return Err(err("pbld arrays disagree with the inputs")); }
        }
        width = f.checked_mul(o + 1).and_then(|v| v.checked_add(width)).filter(|&w| w <= crate::format::MAX_DIM)
            .ok_or_else(|| err("encoder width exceeds limit"))?;
    }
    let kron: Vec<bool> = match layout {
        Some(l) => l.kron.clone(),
        None => vec![false; depth],
    };
    if kron.len() != depth || kron.first() == Some(&true) {
        return Err(err("invalid network layout: one kind per hidden layer, the first layer dense"));
    }
    if !vectors.is_empty() && (factored.is_some() || depth == 0) { return Err(err("vectors require a nonfolded hidden layer")); }
    let mut prev = width;
    let mut packed_bytes = 0usize;
    for field in vectors {
        if field.projection_width == 0 {
            // 0.10.0: no projection; the standardised vector itself (D numbers) enters the first layer
            if arrays.contains_key(&format!("{}.weight", field.array_prefix)) || arrays.contains_key(&format!("{}.bias", field.array_prefix)) {
                return Err(err("a field without a projection stores no projection arrays"));
            }
        } else {
            let w = rank(&format!("{}.weight", field.array_prefix), 2)?;
            let b = rank(&format!("{}.bias", field.array_prefix), 1)?;
            if w.shape != [field.projection_width, field.dimension] || b.shape != [field.projection_width]
                || !matches!(w.data, ArrayData::F32(_) | ArrayData::I8 { .. }) || !matches!(b.data, ArrayData::F32(_)) {
                return Err(err("invalid vector projection dimensions/dtype"));
            }
            packed_bytes = packed_bytes.checked_add(field.dimension.checked_mul(field.projection_width * 4).ok_or_else(|| err("projection allocation overflow"))?).ok_or_else(|| err("projection allocation overflow"))?;
        }
        prev = prev.checked_add(field.input_width() + usize::from(field.missing_indicator)).filter(|v| *v <= crate::format::MAX_DIM).ok_or_else(|| err("vector first layer width exceeds limit"))?;
    }
    for (i, name) in (0..depth).map(|i| format!("hidden{i}")).chain(std::iter::once("head".into())).enumerate() {
        let out_dim = if i < depth && kron[i] {
            let a = rank(&format!("{name}.kron_a"), 3)?;
            let b = rank(&format!("{name}.kron_b"), 3)?;
            let bias = rank(&format!("{name}.bias"), 1)?;
            let (r, m) = (a.shape[0], a.shape[1]);
            if !(1..=16).contains(&r) || !(1..=256).contains(&m) || a.shape != [r, m, m] || b.shape != a.shape
                || bias.shape != [m * m] || m * m != prev {
                return Err(err(format!("{name}: invalid Kronecker layer dimensions")));
            }
            m * m
        } else {
            let w = rank(&format!("{name}.weight"), 2)?;
            let b = rank(&format!("{name}.bias"), 1)?;
            if w.shape[0] == 0 || w.shape[1] != prev || b.shape[0] != w.shape[0] { return Err(err(format!("{name}: layer widths/bias disagree"))); }
            let allocation = w.shape[0].div_ceil(PANEL).checked_mul(PANEL).and_then(|v| v.checked_mul(prev.div_ceil(16)*16)).and_then(|v| v.checked_mul(4))
                .ok_or_else(|| err("packed weight overflow"))?;
            packed_bytes = packed_bytes.checked_add(allocation).ok_or_else(|| err("packed weight allocation overflow"))?;
            w.shape[0]
        };
        if ens_k > 1 {
            let br = rank(&format!("{name}.be_r"), 2)?;
            let bs = rank(&format!("{name}.be_s"), 2)?;
            let bb = rank(&format!("{name}.be_b"), 2)?;
            if br.shape != [ens_k, prev] || bs.shape != [ens_k, out_dim] || bb.shape != [ens_k, out_dim]
                || !matches!(br.data, ArrayData::F32(_)) || !matches!(bs.data, ArrayData::F32(_)) || !matches!(bb.data, ArrayData::F32(_)) {
                return Err(err(format!("{name}: invalid BatchEnsemble adapter shapes or dtype")));
            }
        }
        prev = out_dim;
    }
    Ok(())
}

fn validate_encoder<'a>(arrays: &'a BTreeMap<String, Array>, student: &serde_json::Value,
                        rank: &dyn Fn(&str, usize) -> Result<&'a Array>, allow_empty: bool) -> Result<usize> {
    let knots = rank("knots", 2)?;
    let counts = rank("counts", 1)?.to_i64()?;
    let spline = rank("spline", 3)?;
    let (f, k) = (knots.shape[0], knots.shape[1]);
    if f > crate::format::MAX_FEATURES || k == 0 || spline.shape[0] != f || spline.shape[1] != k || spline.shape[2] == 0 || counts.len() != f {
        return Err(err("knots/counts/spline dimensions disagree or are empty"));
    }
    let kv = knots.to_f32()?;
    for (j, &c) in counts.iter().enumerate() {
        if c < 1 || c as usize > k { return Err(err("knot count outside 1..k")); }
        let active = &kv[j*k..j*k+c as usize];
        if active.iter().any(|v| !v.is_finite()) || active.windows(2).any(|w| w[0] >= w[1]) {
            return Err(err("active knots must be finite and strictly increasing"));
        }
        if kv[j*k+c as usize..(j+1)*k].iter().any(|&v| invalid_knot_padding(v)) {
            return Err(err("unused knot padding must be finite or +infinity"));
        }
    }
    let cont = usize_list(&student["continuous"], "continuous")?;
    let coded = usize_list(&student["coded"], "coded")?;
    if cont.len() != f || cont.len() + coded.len() > crate::format::MAX_FEATURES { return Err(err("encoder input count mismatch/limit")); }
    let mut idx = cont.clone(); idx.extend(&coded); idx.sort_unstable();
    if idx.windows(2).any(|w| w[0] == w[1]) { return Err(err("duplicate encoder input index")); }
    let mut td = 0;
    if arrays.contains_key("categories") {
        let cat = rank("categories", 1)?.to_f32()?;
        let sizes = rank("category_sizes", 1)?.to_i64()?;
        let offsets = rank("offsets", 1)?.to_i64()?;
        let table = rank("table", 2)?;
        td = table.shape[1];
        if td == 0 || sizes.len() != coded.len() || offsets.len() != sizes.len() { return Err(err("category block count/table width mismatch")); }
        let (mut start, mut row) = (0usize, 0usize);
        for (&size, &off) in sizes.iter().zip(&offsets) {
            let size = usize::try_from(size).map_err(|_| err("negative category size"))?;
            let end = start.checked_add(size).ok_or_else(|| err("category size overflow"))?;
            if size == 0 || end > cat.len() || off < 0 || off as usize != row { return Err(err("invalid category sizes/offsets")); }
            if cat[start..end].windows(2).any(|w| w[0] >= w[1]) { return Err(err("categories must be strictly increasing")); }
            row = row.checked_add(size + 1).ok_or_else(|| err("category row overflow"))?;
            start = end;
        }
        if start != cat.len() || row != table.shape[0] { return Err(err("category blocks/table rows disagree")); }
    } else if !coded.is_empty() || ["category_sizes", "offsets", "table"].iter().any(|k| arrays.contains_key(*k)) {
        return Err(err("incomplete category encoder"));
    }
    f.checked_mul(spline.shape[2]).and_then(|v| coded.len().checked_mul(td).and_then(|c| v.checked_add(c)))
        .filter(|&w| (w > 0 || allow_empty) && w <= crate::format::MAX_DIM).ok_or_else(|| err("encoder width exceeds limit or is empty"))
}

/// Finite values and positive infinity are valid unused encoder padding.
/// Classify their IEEE bits directly: the combined floating comparison was
/// observed to reject finite 1.0 in the pinned Xtensa build/emulator pair,
/// even though its two individual rejection predicates both returned false.
fn invalid_knot_padding(value: f32) -> bool {
    let bits = value.to_bits();
    (bits & 0x7fff_ffff) > 0x7f80_0000 || bits == 0xff80_0000
}

#[cfg(test)]
mod padding_tests {
    use super::invalid_knot_padding;

    #[test]
    fn ieee_padding_acceptance_is_unchanged() {
        // Include signed zeros, subnormal/normal boundaries, infinities, and
        // signaling/quiet NaNs with both signs, plus seeded arbitrary bits.
        for bits in [0, 0x8000_0000, 1, 0x8000_0001, 0x007f_ffff, 0x0080_0000,
                     0x3f80_0000, 0x7f7f_ffff, 0xff7f_ffff, 0x7f80_0000,
                     0xff80_0000, 0x7f80_0001, 0x7fc0_0000, 0xff80_0001, 0xffc0_0000] {
            let value = f32::from_bits(bits);
            assert_eq!(invalid_knot_padding(value), value.is_nan() || value == f32::NEG_INFINITY);
        }
        let mut bits = 0x84d1_59a3_u32;
        for _ in 0..100_000 {
            bits ^= bits << 13; bits ^= bits >> 17; bits ^= bits << 5;
            let value = f32::from_bits(bits);
            assert_eq!(invalid_knot_padding(value), value.is_nan() || value == f32::NEG_INFINITY);
        }
    }
}

/// The encoder and first layer of a tfp-model-v3.1 network: knots without padding, the factored inputs' spline and
/// table rows, the fold rows, hidden0's factored columns. Returns the factored width (may be 0).
fn validate_folded<'a>(arrays: &'a BTreeMap<String, Array>, student: &serde_json::Value, fac: &[usize],
                       rank: &dyn Fn(&str, usize) -> Result<&'a Array>) -> Result<usize> {
    if arrays.contains_key("knots") { return Err(err("tfp-model-v3.1 stores knot_list, not knots")); }
    let counts = rank("counts", 1)?.to_i64()?;
    let kl = rank("knot_list", 1)?.to_f32()?;
    let spline = rank("spline", 2)?;
    let f = counts.len();
    let cont = usize_list(&student["continuous"], "continuous")?;
    let coded = usize_list(&student["coded"], "coded")?;
    if cont.len() != f || f + coded.len() > crate::format::MAX_FEATURES { return Err(err("encoder input count mismatch/limit")); }
    let mut idx = cont.clone(); idx.extend(&coded); idx.sort_unstable();
    if idx.windows(2).any(|w| w[0] == w[1]) { return Err(err("duplicate encoder input index")); }
    let mut s = 0usize;
    for &c in &counts {
        let e = usize::try_from(c).ok().filter(|&c| c >= 1).and_then(|c| s.checked_add(c)).filter(|&e| e <= kl.len())
            .ok_or_else(|| err("knot counts and knot_list disagree"))?;
        let active = &kl[s..e];
        if active.iter().any(|v| !v.is_finite()) || active.windows(2).any(|w| w[0] >= w[1]) {
            return Err(err("active knots must be finite and strictly increasing"));
        }
        s = e;
    }
    if s != kl.len() { return Err(err("knot counts and knot_list disagree")); }
    if fac.windows(2).any(|w| w[0] >= w[1]) || fac.iter().any(|&j| j >= f + coded.len()) {
        return Err(err("invalid layer1.factored"));
    }
    let d = spline.shape[1];
    if d == 0 { return Err(err("spline rows are empty")); }
    let (mut sizes, mut td) = (Vec::new(), 0usize);
    if arrays.contains_key("categories") {
        let cat = rank("categories", 1)?.to_f32()?;
        sizes = rank("category_sizes", 1)?.to_i64()?;
        let offsets = rank("offsets", 1)?.to_i64()?;
        let table = rank("table", 2)?;
        td = table.shape[1];
        if td == 0 || sizes.len() != coded.len() || offsets.len() != sizes.len() { return Err(err("category block count/table width mismatch")); }
        let (mut start, mut row) = (0usize, 0usize);
        for (&size, &off) in sizes.iter().zip(&offsets) {
            let size = usize::try_from(size).map_err(|_| err("negative category size"))?;
            let end = start.checked_add(size).ok_or_else(|| err("category size overflow"))?;
            if size == 0 || end > cat.len() || off < 0 || off as usize != row { return Err(err("invalid category sizes/offsets")); }
            if cat[start..end].windows(2).any(|w| w[0] >= w[1]) { return Err(err("categories must be strictly increasing")); }
            row = row.checked_add(size + 1).ok_or_else(|| err("category row overflow"))?;
            start = end;
        }
        if start != cat.len() { return Err(err("category blocks/table rows disagree")); }
    } else if !coded.is_empty() || ["category_sizes", "offsets", "table"].iter().any(|k| arrays.contains_key(*k)) {
        return Err(err("incomplete category encoder"));
    }
    let (_, _, _, rows) = folded_layout(&counts, &sizes, fac);
    if spline.shape[0] != rows[0] { return Err(err("spline rows disagree with the factored inputs")); }
    if td > 0 && get(arrays, "table")?.shape[0] != rows[1] { return Err(err("table rows disagree with the factored inputs")); }
    let depth = student["depth"].as_u64().ok_or_else(|| err("bad network depth"))?;
    if depth < 1 { return Err(err("a folded first layer needs depth >= 1")); }
    let w1 = rank("hidden0.bias", 1)?.shape[0];
    let fold = rank("fold", 2)?;
    if fold.shape != [rows[2], w1] { return Err(err("fold rows disagree with the folded inputs")); }
    let nfc = fac.iter().filter(|&&j| j < f).count();
    nfc.checked_mul(d).and_then(|v| (fac.len() - nfc).checked_mul(td).and_then(|c| v.checked_add(c)))
        .filter(|&w| w <= crate::format::MAX_DIM).ok_or_else(|| err("encoder width exceeds limit"))
}

/// A matrix as the mode needs it. An int8 file is used as stored (a matrix it keeps in f32 stays f32); an f32 file
/// asked for an int8 mode is quantised at load exactly as the int8 exporter would (so it equals the int8 file).
fn make_layer(w: &Array, b: &Array, mode: Mode, name: &str, file_int8: bool, quantized: &mut Vec<String>) -> Result<Layer> {
    if w.shape.len() != 2 {
        return Err(err(format!("{name}: weight must be 2-D")));
    }
    let (out, inp) = (w.shape[0], w.shape[1]);
    let bias = b.to_f32()?;
    if bias.len() != out {
        return Err(err(format!("{name}: bias length {} != {out}", bias.len())));
    }
    if inp == 0 {
        // a folded file with no factored input: the first layer's product is empty (bias + fold rows only)
        return Ok(f32_layer(&[], out, 0, bias));
    }
    let quantized_here;
    let (q, s): (&[i8], &[f32]) = match &w.data {
        ArrayData::I8 { q, scale } => {
            if q.len() != out * inp || scale.len() != out {
                return Err(err(format!("{name}: int8 data/scale shape mismatch")));
            }
            (q, scale)
        }
        _ if mode.quantizes_f32() && !file_int8 => {
            quantized_here = quantize_rows(&w.f32_view()?, out, inp);
            (&quantized_here.0, &quantized_here.1)
        }
        _ => return Ok(f32_layer(&w.f32_view()?, out, inp, bias)),
    };
    quantized.push(name.to_string());
    match mode {
        Mode::Int8Computed => Ok(i8_layer(q, s.to_vec(), out, inp, bias)),
        Mode::Int8Resident => Ok(i8w_layer(q, s, out, inp, bias)),
        _ => {
            // dequantised as Array::to_f32: float32(q) * scale[row]
            let mut deq = Vec::with_capacity(out * inp);
            for (row, &sc) in q.chunks_exact(inp).zip(s) {
                deq.extend(row.iter().map(|&v| v as f32 * sc));
            }
            Ok(f32_layer(&deq, out, inp, bias))
        }
    }
}

/// Hidden layer i of a network: dense (`hidden<i>.weight`) or, in a v5 layout, Kronecker-factored.
fn make_hidden(arrays: &BTreeMap<String, Array>, i: usize, kron: bool, mode: Mode, file_int8: bool,
               quantized: &mut Vec<String>, zero_bias: bool) -> Result<Layer> {
    let raw_bias = get(arrays, &format!("hidden{i}.bias"))?;
    let zero_arr;
    let bias = if zero_bias {
        zero_arr = Array { shape: raw_bias.shape.clone(), data: ArrayData::F32(vec![0.0; raw_bias.len()]) };
        &zero_arr
    } else {
        raw_bias
    };
    if !kron {
        let name = format!("hidden{i}.weight");
        return make_layer(get(arrays, &name)?, bias, mode, &name, file_int8, quantized);
    }
    let (na, nb) = (format!("hidden{i}.kron_a"), format!("hidden{i}.kron_b"));
    let (a, b) = (get(arrays, &na)?, get(arrays, &nb)?);
    if a.shape.len() != 3 || a.shape != b.shape || a.shape[1] != a.shape[2] || a.shape[0] == 0 || a.shape[1] == 0 {
        return Err(err(format!("hidden{i}: invalid Kronecker layer dimensions")));
    }
    let (r, m) = (a.shape[0], a.shape[1]);
    let bias = b_f32(bias, m * m, &format!("hidden{i}"))?;
    // the factors as the mode needs them: an int8 file's unpacked; an f32 file in an int8 mode quantised at load as
    // the .tfpb exporter would (one scale per factor row), then unpacked; the layer itself always runs in float32
    let mut factor = |x: &Array, name: &str| -> Result<Vec<f32>> {
        match &x.data {
            ArrayData::I8 { .. } => {
                quantized.push(name.to_string());
                x.to_f32()
            }
            _ if mode.quantizes_f32() && !file_int8 => {
                let (q, scale) = quantize_rows(&x.to_f32()?, r * m, m);
                quantized.push(name.to_string());
                Array { shape: x.shape.clone(), data: ArrayData::I8 { q, scale } }.to_f32()
            }
            _ => x.to_f32(),
        }
    };
    let av = factor(a, &na)?;
    let bv = factor(b, &nb)?;
    let mm = m * m;
    let mut bt = vec![0f32; r * mm];
    for q in 0..r {
        for j in 0..m {
            for k in 0..m {
                bt[q * mm + k * m + j] = bv[q * mm + j * m + k];
            }
        }
    }
    Ok(Layer::Kron { m, r, a: av, bt, bias })
}

fn b_f32(b: &Array, n: usize, name: &str) -> Result<Vec<f32>> {
    let v = b.to_f32()?;
    if v.len() != n { return Err(err(format!("{name}: bias length {} != {n}", v.len()))); }
    Ok(v)
}

/// tfp-model-v5: one network's periodic encoding (None when its layout has none).
fn make_pbld(arrays: &BTreeMap<String, Array>, layout: Option<&Layout>, f: usize) -> Result<(Option<Pbld>, usize)> {
    let Some(p) = layout.and_then(|l| l.pbld) else { return Ok((None, 0)) };
    let v = |k: &str| -> Result<Vec<f32>> { get(arrays, k)?.to_f32() };
    let (h, o) = (p.frequencies, p.outputs);
    let w2 = v("pbld.w2")?;
    let centre = v("pbld.centre")?;
    let scale = v("pbld.scale")?;
    let w1 = v("pbld.w1")?;
    let b1 = v("pbld.b1")?;
    let b2 = v("pbld.b2")?;
    if centre.len() != f || scale.len() != f || w1.len() != f * h || b1.len() != f * h
        || w2.len() != f * h * o || b2.len() != f * o || o > 16 {
        return Err(err("pbld arrays disagree with the inputs"));
    }
    let mut w2_t = vec![0f32; f * o * h];
    for j in 0..f {
        for k in 0..h {
            for q in 0..o {
                w2_t[(j * o + q) * h + k] = w2[(j * h + k) * o + q];
            }
        }
    }
    let pb = Pbld { h, o, clip: p.clip, log_tails: p.log_tails, centre, scale, w1, b1, w2, w2_t, b2 };
    Ok((Some(pb), f * (p.outputs + 1)))
}

fn make_be_layer(arrays: &BTreeMap<String, Array>, name: &str, k: usize, inp: usize, out: usize) -> Result<BeLayer> {
    let r = get(arrays, &format!("{name}.be_r"))?.to_f32()?;
    let s = get(arrays, &format!("{name}.be_s"))?.to_f32()?;
    let bb = get(arrays, &format!("{name}.be_b"))?.to_f32()?;
    let base_bias = get(arrays, &format!("{name}.bias"))?.to_f32()?;
    if r.len() != k * inp || s.len() != k * out || bb.len() != k * out || base_bias.len() != out {
        return Err(err(format!("{name}: BatchEnsemble adapter length mismatch")));
    }
    let mut b = vec![0f32; k * out];
    for m in 0..k {
        for o in 0..out {
            b[m * out + o] = base_bias[o] + bb[m * out + o];
        }
    }
    Ok(BeLayer { r, s, b })
}

fn f32_layer(w: &[f32], out: usize, inp: usize, bias: Vec<f32>) -> Layer {
    let mut b = bias;
    b.resize(out.div_ceil(PANEL) * PANEL, 0.0);
    Layer::F32 { inp, out, packed: pack_f32(w, out, inp), bias: b }
}

fn i8w_layer(q: &[i8], scale: &[f32], out: usize, inp: usize, bias: Vec<f32>) -> Layer {
    let mut b = bias;
    b.resize(out.div_ceil(PANEL) * PANEL, 0.0);
    let (packed, scale) = pack_i8(q, scale, out, inp);
    Layer::I8W { inp, out, packed, scale, bias: b }
}

fn i8_layer(q: &[i8], scale: Vec<f32>, out: usize, inp: usize, bias: Vec<f32>) -> Layer {
    let (pk4, sw_pad, csum_s, cs128, in_pad) = pack_i8_k4(q, &scale, out, inp);
    let has_neg128 = q.iter().any(|&v| v == i8::MIN);
    let mut bias_pad = bias.clone();
    bias_pad.resize(out.div_ceil(PANEL) * PANEL, 0.0);
    let mut qp = vec![0i8; out * in_pad];
    for j in 0..out {
        qp[j * in_pad..j * in_pad + inp].copy_from_slice(&q[j * inp..(j + 1) * inp]);
    }
    Layer::I8 { inp, in_pad, out, q: qp, scale, bias, pk4, sw_pad, csum_s, cs128, bias_pad, has_neg128 }
}

impl Net {
    pub fn build(arrays: &BTreeMap<String, Array>, student: &serde_json::Value, mode: Mode) -> Result<Net> {
        Net::build_with(arrays, student, None, mode)
    }

    /// `layer1`: a tfp-model-v3.1 file's `layer1.factored` (the inputs kept factored); None for v1 / v2 / v3.
    pub fn build_with(arrays: &BTreeMap<String, Array>, student: &serde_json::Value, layer1: Option<&serde_json::Value>,
                      mode: Mode) -> Result<Net> {
        Self::build_fields_with(arrays, student, layer1, mode, &[])
    }

    pub fn build_fields_with(arrays: &BTreeMap<String, Array>, student: &serde_json::Value, layer1: Option<&serde_json::Value>,
                             mode: Mode, vectors: &[crate::vector_field::VectorField]) -> Result<Net> {
        Self::build_layout(arrays, student, layer1, mode, vectors, None)
    }

    /// `layout`: a tfp-model-v5 network's layout (None: every older format, all layers dense, no encoding).
    pub fn build_layout(arrays: &BTreeMap<String, Array>, student: &serde_json::Value, layer1: Option<&serde_json::Value>,
                        mode: Mode, vectors: &[crate::vector_field::VectorField], layout: Option<&Layout>) -> Result<Net> {
        let Some(l1) = layer1 else {
            validate_with(arrays, student, None, vectors, layout)?;
            return Net::build_plain(arrays, student, mode, vectors, layout);
        };
        if !vectors.is_empty() { return Err(err("vector fields cannot be folded")); }
        let fac = usize_list(l1, "layer1.factored").map_err(|_| err("invalid layer1.factored"))?;
        validate_with(arrays, student, Some(&fac), &[], layout)?;
        Net::build_folded(arrays, student, &fac, mode, layout)
    }

    fn build_folded(arrays: &BTreeMap<String, Array>, student: &serde_json::Value, fac: &[usize], mode: Mode,
                    layout: Option<&Layout>) -> Result<Net> {
        let depth = student.get("depth").and_then(|v| v.as_u64()).ok_or_else(|| err("manifest lacks the network depth"))? as usize;
        let cont = usize_list(&student["continuous"], "continuous")?;
        let coded = usize_list(&student["coded"], "coded")?;
        let counts = get(arrays, "counts")?.to_i64()?;
        let kn = get(arrays, "knot_list")?.to_f32()?;
        let f = counts.len();
        let (mut kstart, mut kcount) = (Vec::with_capacity(f), Vec::with_capacity(f));
        let (mut lo, mut hi, mut maxleft, mut single) = (vec![0f32; f], vec![0f32; f], vec![0usize; f], vec![false; f]);
        let mut s = 0usize;
        for j in 0..f {
            let c = counts[j] as usize;
            kstart.push(s);
            kcount.push(c);
            lo[j] = kn[s];
            hi[j] = kn[s + c - 1];
            maxleft[j] = c.saturating_sub(2);
            single[j] = c == 1;
            s += c;
        }
        let spline_a = get(arrays, "spline")?;
        let d = spline_a.shape[1];
        let spline = spline_a.to_f32()?;
        let (mut cats, mut sizes, mut table, mut td) = (Vec::new(), Vec::new(), Vec::new(), 0);
        if let Some(c) = arrays.get("categories") {
            let all = c.to_f32()?;
            sizes = get(arrays, "category_sizes")?.to_i64()?;
            let mut s = 0usize;
            for &n in &sizes {
                cats.push(all[s..s + n as usize].to_vec());
                s += n as usize;
            }
            let t = get(arrays, "table")?;
            td = t.shape[1];
            table = t.to_f32()?;
        }
        if cats.len() != coded.len() {
            return Err(err("coded inputs and category blocks disagree"));
        }
        let (n, folded, start, _) = folded_layout(&counts, &sizes, fac);
        let fold_a = get(arrays, "fold")?;
        let w1 = fold_a.shape[1];
        let stored = fold_a.to_f32()?;
        // the fold rows with row 0 of every folded input put back (zeros), so a row index is start + left
        let full: usize = (0..n.len()).filter(|&j| folded[j]).map(|j| n[j]).sum();
        let mut fold = vec![0f32; full * w1];
        let mut src = 0usize;
        for j in (0..n.len()).filter(|&j| folded[j]) {
            let m = (n[j] - 1) * w1;
            fold[(start[j] + 1) * w1..(start[j] + 1) * w1 + m].copy_from_slice(&stored[src..src + m]);
            src += m;
        }
        let fac_c: Vec<usize> = (0..f).filter(|&j| !folded[j]).collect();
        // a folded one-knot input adds its row 0, which is zero: nothing to do for it
        let fold_c: Vec<usize> = (0..f).filter(|&j| folded[j] && n[j] > 1).collect();
        let fac_d: Vec<usize> = (0..coded.len()).filter(|&c| !folded[f + c]).collect();
        let fold_d: Vec<usize> = (0..coded.len()).filter(|&c| folded[f + c]).collect();
        let width0 = fac_c.len() * d + fac_d.len() * td;
        let file_int8 = arrays.values().any(|a| matches!(a.data, ArrayData::I8 { .. }));
        let mut quantized = Vec::new();
        let mut layers = Vec::new();
        for i in 0..depth {
            let kron = layout.map_or(false, |l| l.kron.get(i) == Some(&true));
            layers.push(make_hidden(arrays, i, kron, mode, file_int8, &mut quantized, false)?);
        }
        let head = make_layer(get(arrays, "head.weight")?, get(arrays, "head.bias")?, mode, "head.weight", file_int8, &mut quantized)?;
        let mut prev = width0;
        for l in layers.iter().chain(std::iter::once(&head)) {
            if l.inp() != prev {
                return Err(err(format!("layer input width {} does not match {prev}", l.inp())));
            }
            prev = l.out();
        }
        if layers[0].out() != w1 {
            return Err(err("fold rows and the first layer disagree"));
        }
        let widest = layers.iter().chain(std::iter::once(&head)).map(|l| l.out()).chain(std::iter::once(width0)).max().unwrap();
        let ld = widest.div_ceil(PANEL) * PANEL;
        let spline_linear_tail = parse_spline_linear_tail(student)?;
        Ok(Net {
            f, k: 0, ke: 0, d, knots: Vec::new(), cmpk: Vec::new(), lo, hi, maxleft, single, spline, cont, coded, cats,
            offsets: Vec::new(), table, td, width0, ordinary_width: width0, vectors: Vec::new(), n_out: head.out(), layers, head, ld, mode, kernel: I8Kernel::detect(),
            exact_gelu: false, quantized, folded: true, kn, kstart, kcount, fac_c, fold_c, fac_d, fold_d, start, fold, w1,
            pbld: None, pbw: 0, spline_linear_tail, be: None, stem_scale: None,
        })
    }

    fn build_plain(arrays: &BTreeMap<String, Array>, student: &serde_json::Value, mode: Mode,
                   vector_fields: &[crate::vector_field::VectorField], layout: Option<&Layout>) -> Result<Net> {
        let depth = student.get("depth").and_then(|v| v.as_u64()).ok_or_else(|| err("manifest lacks the network depth"))?;
        let cont = usize_list(student.get("continuous").unwrap_or(&serde_json::Value::Null), "continuous")?;
        let coded = usize_list(student.get("coded").unwrap_or(&serde_json::Value::Null), "coded")?;
        let knots_a = get(arrays, "knots")?;
        let (f, k) = (knots_a.shape[0], knots_a.shape.get(1).copied().unwrap_or(0));
        let knots = knots_a.to_f32()?;
        let counts = get(arrays, "counts")?.to_i64()?;
        let spline_a = get(arrays, "spline")?;
        let (ke, d) = (spline_a.shape[1], spline_a.shape[2]);
        let spline = spline_a.to_f32()?;
        if cont.len() != f || counts.len() != f {
            return Err(err("continuous inputs, knots and counts disagree"));
        }
        let mut cmpk = knots.clone();
        let (mut lo, mut hi, mut maxleft, mut single) = (vec![0f32; f], vec![0f32; f], vec![0usize; f], vec![false; f]);
        for j in 0..f {
            let c = counts[j].max(1) as usize;
            for t in c..k {
                cmpk[j * k + t] = f32::INFINITY;
            }
            lo[j] = knots[j * k];
            hi[j] = knots[j * k + c - 1];
            maxleft[j] = c.saturating_sub(2);
            single[j] = counts[j] == 1;
        }
        let (mut cats, mut offsets, mut table, mut td) = (Vec::new(), Vec::new(), Vec::new(), 0);
        if let Some(c) = arrays.get("categories") {
            let all = c.to_f32()?;
            let sizes = get(arrays, "category_sizes")?.to_i64()?;
            let mut s = 0usize;
            for &n in &sizes {
                cats.push(all[s..s + n as usize].to_vec());
                s += n as usize;
            }
            offsets = get(arrays, "offsets")?.to_i64()?.into_iter().map(|o| o as usize).collect();
            let t = get(arrays, "table")?;
            td = t.shape[1];
            table = t.to_f32()?;
        }
        if cats.len() != coded.len() {
            return Err(err("coded inputs and category blocks disagree"));
        }
        let (pbld, pbw) = make_pbld(arrays, layout, f)?;
        let ordinary_width = f * d + pbw + coded.len() * td;
        let width0 = ordinary_width + vector_fields.iter().map(|f| f.input_width() + usize::from(f.missing_indicator)).sum::<usize>();
        let file_int8 = arrays.values().any(|a| matches!(a.data, ArrayData::I8 { .. }));
        let mut quantized = Vec::new();
        let mut vectors = Vec::new();
        for field in vector_fields {
            let projection = if field.projection_width == 0 { None } else {
                let name = format!("{}.weight", field.array_prefix);
                Some(make_layer(get(arrays, &name)?, get(arrays, &format!("{}.bias", field.array_prefix))?, mode, &name, file_int8, &mut quantized)?)
            };
            vectors.push((projection, field.dimension, field.missing_indicator));
        }
        let ens_k = layout.map_or(1, |l| l.ensemble_k);
        let is_be = ens_k > 1;
        let mut layers = Vec::new();
        for i in 0..depth as usize {
            let kron = layout.map_or(false, |l| l.kron.get(i) == Some(&true));
            layers.push(make_hidden(arrays, i, kron, mode, file_int8, &mut quantized, is_be)?);
        }
        let head_bias_raw = get(arrays, "head.bias")?;
        let head_zero;
        let head_bias = if is_be {
            head_zero = Array { shape: head_bias_raw.shape.clone(), data: ArrayData::F32(vec![0.0; head_bias_raw.len()]) };
            &head_zero
        } else {
            head_bias_raw
        };
        let head = make_layer(get(arrays, "head.weight")?, head_bias, mode, "head.weight", file_int8, &mut quantized)?;
        let mut prev = width0;
        for l in layers.iter().chain(std::iter::once(&head)) {
            if l.inp() != prev {
                return Err(err(format!("layer input width {} does not match {prev}", l.inp())));
            }
            prev = l.out();
        }
        let be = if is_be {
            let mut be_layers = Vec::with_capacity(layers.len());
            for (i, l) in layers.iter().enumerate() {
                be_layers.push(make_be_layer(arrays, &format!("hidden{i}"), ens_k, l.inp(), l.out())?);
            }
            let be_head = make_be_layer(arrays, "head", ens_k, head.inp(), head.out())?;
            Some(BatchEnsemble { k: ens_k, layers: be_layers, head: be_head })
        } else {
            None
        };
        let stem_scale = if let Some(sc) = arrays.get("stem_scale") {
            let sw = layers.first().ok_or_else(|| err("stem_scale requires hidden0"))?.out();
            if !matches!(sc.data, ArrayData::F32(_)) || sc.shape != [sw] {
                return Err(err(format!("stem_scale must be f32 [{sw}]")));
            }
            Some(sc.to_f32()?)
        } else {
            None
        };
        let spline_linear_tail = parse_spline_linear_tail(student)?;
        let widest = layers.iter().chain(std::iter::once(&head)).map(|l| l.out()).chain(std::iter::once(width0)).max().unwrap();
        let ld = widest.div_ceil(PANEL) * PANEL;
        Ok(Net {
            f, k, ke, d, knots, cmpk, lo, hi, maxleft, single, spline, cont, coded, cats, offsets, table, td, width0,
            n_out: head.out(), layers, vectors, ordinary_width, head, ld, mode, kernel: I8Kernel::detect(), exact_gelu: false, quantized,
            folded: false, kn: Vec::new(), kstart: Vec::new(), kcount: Vec::new(), fac_c: Vec::new(), fold_c: Vec::new(),
            fac_d: Vec::new(), fold_d: Vec::new(), start: Vec::new(), fold: Vec::new(), w1: 0, pbld, pbw, spline_linear_tail, be, stem_scale,
        })
    }

    pub fn weight_bytes(&self) -> usize {
        self.layers.iter().map(|l| l.weight_bytes()).sum::<usize>()
            + self.vectors.iter().filter_map(|(l, _, _)| l.as_ref()).map(|l| l.weight_bytes()).sum::<usize>()
            + self.head.weight_bytes()
            + self.be.as_ref().map_or(0, |b| b.weight_bytes())
            + self.stem_scale.as_ref().map_or(0, |s| s.len() * 4)
    }

    /// Output width of `hidden0` (the shared stem width for `shared_stem` ensembles).
    pub fn stem_width(&self) -> Option<usize> {
        self.layers.first().map(|l| l.out())
    }

    /// Number of BatchEnsemble members in this network (`1` for a standard network, `2..=32` for BatchEnsemble).
    pub fn ensemble_k(&self) -> usize {
        self.be.as_ref().map_or(1, |b| b.k)
    }

    pub fn scratch(&self, rows: usize) -> NetScratch {
        self.scratch_shared_stem(rows, &[], &[])
    }

    /// One workspace for networks evaluated sequentially, sized for every participating network.
    pub fn scratch_shared(&self, rows: usize, others: &[Net]) -> NetScratch {
        self.scratch_shared_stem(rows, others, &[])
    }

    /// One workspace for networks and/or shared-stem tail members evaluated sequentially.
    pub fn scratch_shared_stem(&self, rows: usize, others: &[Net], tails: &[StemTail]) -> NetScratch {
        let all = || std::iter::once(self).chain(others.iter());
        let ld = all().map(|n| n.ld).chain(tails.iter().map(|t| t.ld)).max().unwrap();
        let w1 = all().map(|n| n.w1).max().unwrap();
        let pos = all().filter(|n| n.folded).map(|n| n.f + n.coded.len()).max().unwrap_or(0);
        let frac = all().filter(|n| n.folded).map(|n| n.f).max().unwrap_or(0);
        let has_be = all().any(|n| n.be.is_some());
        let max_vp = all()
            .flat_map(|n| n.vectors.iter())
            .filter_map(|(l, _, _)| l.as_ref())
            .map(|l| l.out().div_ceil(PANEL) * PANEL)
            .max()
            .unwrap_or(0);
        let max_vqx = all()
            .flat_map(|n| n.vectors.iter())
            .filter_map(|(l, _, _)| l.as_ref())
            .map(|l| l.inp().div_ceil(16) * 16)
            .max()
            .unwrap_or(0);
        NetScratch {
            h: vec![0f32; rows * ld],
            g: vec![0f32; rows * ld],
            qx: vec![0i8; rows * ld],
            ux: vec![0u8; rows * ld],
            sx: vec![0f32; rows],
            x0: vec![0f32; rows],
            rows,
            vector_projection: vec![0.0; rows * max_vp],
            vector_qx: vec![0; rows * max_vqx],
            acc: vec![0f64; w1],
            acc32: vec![0f32; w1],
            pos: vec![0u32; rows * pos],
            frac: vec![0f32; rows * frac],
            be_enc: if has_be { vec![0f32; rows * ld] } else { Vec::new() },
            be_member: if has_be { vec![0f32; rows * self.n_out] } else { Vec::new() },
            stem: if !tails.is_empty() { vec![0f32; rows * self.ld] } else { Vec::new() },
        }
    }

    /// Spline + table encoding of one X_enc row into h[0..width0] (predict.py's float32 steps).
    #[inline]
    fn encode_row(&self, x: &[f32], h: &mut [f32]) {
        let (ke, d) = (self.ke, self.d);
        let mut pos = 0;
        for (j, &xi) in self.cont.iter().enumerate() {
            let v = x[xi];
            let (left, frac) = self.locate_plain(j, v);
            let one = 1f32 - frac;
            let e0 = (j * ke + left) * d;
            let e1 = (j * ke + (left + 1).min(ke - 1)) * d;
            for e in 0..d {
                h[pos + e] = one * self.spline[e0 + e] + frac * self.spline[e1 + e];
            }
            pos += d;
        }
        if self.pbw > 0 {
            self.encode_pbld(x, &mut h[pos..pos + self.pbw]);
            pos += self.pbw;
        }
        for (c, &xi) in self.coded.iter().enumerate() {
            let v = x[xi];
            let cs = &self.cats[c];
            let p = cs.partition_point(|&t| t < v);
            let code = if p < cs.len() && cs[p] == v { p + 1 } else { 0 };
            let tb = (code + self.offsets[c]) * self.td;
            h[pos..pos + self.td].copy_from_slice(&self.table[tb..tb + self.td]);
            pos += self.td;
        }
    }

    /// tfp-model-v5 periodic encoding of one X_enc row into h[0..F * (O + 1)] (predict.pbld_values / pbld_features):
    /// u = (x - centre) * scale and v = pbld_squash(u) in float64 (the smooth clip u / sqrt(1 + (u / clip)^2), or
    /// tfp-pbld-v2's log tails), rounded to float32; then per frequency
    /// a = cos(float32(2 pi) * v * w1 + b1) (float32 steps, the cosine of the float32 argument rounded to float32) and
    /// e_o = sum_k a_k w2[k, o] + b2[o] in float32; the input's features are [e_0 .. e_{O-1}, v].
    /// 0.8.1: eight inputs at a time: their arguments, the cosines in one vectorised pass (crate::fastcos; libm's cos
    /// one element at a time dominated wide files), then the 16 -> O maps of the eight inputs interleaved (each sum
    /// still in frequency order, so the arithmetic is unchanged).
    pub fn has_pbld(&self) -> bool {
        self.pbld.is_some()
    }

    /// True if `self` and `o` have identical PBLD input scaling (centre, scale, clip, log_tails), so one
    /// `pbld_values()` pass serves both networks.
    pub fn same_pbld_input(&self, o: &Net) -> bool {
        let bits = |a: &[f32], b: &[f32]| a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
        match (&self.pbld, &o.pbld) {
            (Some(a), Some(b)) => {
                a.log_tails == b.log_tails && a.clip.to_bits() == b.clip.to_bits()
                    && bits(&a.centre, &b.centre) && bits(&a.scale, &b.scale) && self.cont == o.cont
            }
            _ => true,
        }
    }

    /// Precompute the shared squashed PBLD inputs `v[r * f + j]` once per block for all PBLD networks.
    pub fn pbld_values(&self, x: &[f32], width: usize, n: usize, out_v: &mut [f32]) {
        let Some(p) = self.pbld.as_ref() else { return };
        let f = self.cont.len();
        for r in 0..n {
            let xr = &x[r * width..(r + 1) * width];
            let vr = &mut out_v[r * f..(r + 1) * f];
            for j in 0..f {
                let u = (xr[self.cont[j]] as f64 - p.centre[j] as f64) * p.scale[j] as f64;
                vr[j] = pbld_squash(u, p.clip, p.log_tails) as f32;
            }
        }
    }

    #[inline]
    fn encode_pbld_from_v(&self, vs_row: &[f32], h: &mut [f32]) {
        const G: usize = 8;
        let p = self.pbld.as_ref().expect("encode_pbld without the encoding");
        let (hh, o) = (p.h, p.o);
        debug_assert!(hh <= 64 && o <= 16);
        let two_pi = std::f64::consts::TAU as f32;
        let (mut arg, mut a) = ([0f32; G * 64], [0f32; G * 64]);
        let mut vs = [0f32; G];
        let f = self.cont.len();
        for j0 in (0..f).step_by(G) {
            let g = (f - j0).min(G);
            for gi in 0..g {
                let j = j0 + gi;
                let v = vs_row[j];
                vs[gi] = v;
                let tv = two_pi * v;
                let (w1, b1) = (&p.w1[j * hh..(j + 1) * hh], &p.b1[j * hh..(j + 1) * hh]);
                for ((d, &w), &b) in arg[gi * hh..(gi + 1) * hh].iter_mut().zip(w1).zip(b1) {
                    *d = tv * w + b;
                }
            }
            crate::fastcos::cos_f32(&arg[..g * hh], &mut a[..g * hh]);
            let w2 = &p.w2[j0 * hh * o..(j0 + g) * hh * o];
            let b2 = &p.b2[j0 * o..(j0 + g) * o];
            let out = &mut h[j0 * (o + 1)..(j0 + g) * (o + 1)];
            if o == 3 {
                pbld_map::<3>(&a, w2, b2, &vs, g, hh, out);
            } else {
                let mut e = [[0f32; 16]; G];
                for k in 0..hh {
                    for gi in 0..g {
                        let ak = a[gi * hh + k];
                        let wr = &w2[(gi * hh + k) * o..(gi * hh + k + 1) * o];
                        for q in 0..o {
                            e[gi][q] += ak * wr[q];
                        }
                    }
                }
                for gi in 0..g {
                    for q in 0..o {
                        out[gi * (o + 1) + q] = e[gi][q] + b2[gi * o + q];
                    }
                    out[gi * (o + 1) + o] = vs[gi];
                }
            }
        }
    }

    #[inline]
    fn encode_pbld(&self, x: &[f32], h: &mut [f32]) {
        const G: usize = 8;
        let p = self.pbld.as_ref().expect("encode_pbld without the encoding");
        let (hh, o) = (p.h, p.o);
        debug_assert!(hh <= 64 && o <= 16);
        let two_pi = std::f64::consts::TAU as f32;
        let (mut arg, mut a) = ([0f32; G * 64], [0f32; G * 64]);
        let mut vs = [0f32; G];
        let f = self.cont.len();
        for j0 in (0..f).step_by(G) {
            let g = (f - j0).min(G);
            for gi in 0..g {
                let j = j0 + gi;
                let u = (x[self.cont[j]] as f64 - p.centre[j] as f64) * p.scale[j] as f64;
                let v = pbld_squash(u, p.clip, p.log_tails) as f32;
                vs[gi] = v;
                let tv = two_pi * v;
                let (w1, b1) = (&p.w1[j * hh..(j + 1) * hh], &p.b1[j * hh..(j + 1) * hh]);
                for ((d, &w), &b) in arg[gi * hh..(gi + 1) * hh].iter_mut().zip(w1).zip(b1) {
                    *d = tv * w + b;
                }
            }
            crate::fastcos::cos_f32(&arg[..g * hh], &mut a[..g * hh]);
            let w2 = &p.w2[j0 * hh * o..(j0 + g) * hh * o];
            let b2 = &p.b2[j0 * o..(j0 + g) * o];
            let out = &mut h[j0 * (o + 1)..(j0 + g) * (o + 1)];
            if o == 3 {
                pbld_map::<3>(&a, w2, b2, &vs, g, hh, out);
            } else {
                let mut e = [[0f32; 16]; G];
                for k in 0..hh {
                    for gi in 0..g {
                        let ak = a[gi * hh + k];
                        let wr = &w2[(gi * hh + k) * o..(gi * hh + k + 1) * o];
                        for q in 0..o {
                            e[gi][q] += ak * wr[q];
                        }
                    }
                }
                for gi in 0..g {
                    for q in 0..o {
                        out[gi * (o + 1) + q] = e[gi][q] + b2[gi * o + q];
                    }
                    out[gi * (o + 1) + o] = vs[gi];
                }
            }
        }
    }

    /// v3.1: continuous input j's (left row, blend weight), on the knots without padding.
    /// When `spline_linear_tail` is true (tfp-runtime-0.15), values outside `[lo[j], hi[j]]` extrapolate linearly
    /// along the first / last knot interval instead of clamping.
    #[inline]
    fn locate(&self, j: usize, v: f32) -> (usize, f32) {
        let xc = if v.is_nan() {
            f32::NAN
        } else if self.spline_linear_tail {
            v
        } else if v < self.lo[j] {
            self.lo[j]
        } else if v > self.hi[j] {
            self.hi[j]
        } else {
            v
        };
        let (s, c) = (self.kstart[j], self.kcount[j]);
        let kn = &self.kn[s..s + c];
        let cnt = kn.iter().filter(|&&k| xc >= k).count() as isize;
        let left = (cnt - 1).min(self.maxleft[j] as isize).max(0) as usize;
        let frac = if self.single[j] {
            0f32
        } else {
            let (kl, kr) = (kn[left], kn[left + 1]);
            let den = kr - kl;
            (xc - kl) / if den == 0.0 { 1.0 } else { den }
        };
        (left, frac)
    }

    /// 0.4.5: continuous input j's (left knot, blend weight) on the padded knots of a v1 / v2 / v3 / v5 file.
    /// When `spline_linear_tail` is true (tfp-runtime-0.15), values outside `[lo[j], hi[j]]` extrapolate linearly
    /// along the first / last knot interval instead of clamping.
    #[inline]
    fn locate_plain(&self, j: usize, v: f32) -> (usize, f32) {
        let k = self.k;
        let xc = if v.is_nan() {
            f32::NAN
        } else if self.spline_linear_tail {
            v
        } else if v < self.lo[j] {
            self.lo[j]
        } else if v > self.hi[j] {
            self.hi[j]
        } else {
            v
        };
        let kb = j * k;
        let cnt = self.cmpk[kb..kb + k].iter().filter(|&&c| xc >= c).count() as isize;
        let left = (cnt - 1).min(self.maxleft[j] as isize).max(0) as usize;
        let kl = self.knots[kb + left];
        let kr = self.knots[kb + (left + 1).min(k - 1)];
        let frac = if self.single[j] {
            0f32
        } else {
            let den = kr - kl;
            (xc - kl) / if den == 0.0 { 1.0 } else { den }
        };
        (left, frac)
    }

    /// 0.4.5: whether network `o` finds the same positions as this one (same inputs, knots, counts and category
    /// values, compared bit for bit), so one positions() call serves both. The networks of a v3 / v3.1 file share
    /// their encoder arrays, so this holds there by construction; it is checked anyway.
    pub fn same_positions(&self, o: &Net) -> bool {
        let bits = |a: &[f32], b: &[f32]| a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
        self.folded == o.folded && self.spline_linear_tail == o.spline_linear_tail && self.f == o.f && self.k == o.k && self.cont == o.cont && self.coded == o.coded
            && bits(&self.lo, &o.lo) && bits(&self.hi, &o.hi) && self.maxleft == o.maxleft && self.single == o.single
            && self.cats.len() == o.cats.len() && self.cats.iter().zip(&o.cats).all(|(a, b)| bits(a, b))
            && if self.folded {
                bits(&self.kn, &o.kn) && self.kstart == o.kstart && self.kcount == o.kcount
            } else {
                bits(&self.knots, &o.knots) && bits(&self.cmpk, &o.cmpk)
            }
    }

    #[inline]
    fn code_of(&self, c: usize, v: f32) -> usize {
        let cs = &self.cats[c];
        let p = cs.partition_point(|&t| t < v);
        if p < cs.len() && cs[p] == v { p + 1 } else { 0 }
    }

    /// Rows 0..n of X_enc -> each row's interval index and blend weight per continuous input (pos[r * (f + c)
    /// + j], frac[r * f + j]) and table row per coded input (pos[r * (f + c) + f + c]). The networks of a file share
    /// the encoder, so Model computes this once per block for all of them (v3.1; 0.4.5: v3 too, forward_pos).
    pub fn positions(&self, x: &[f32], width: usize, n: usize, pos: &mut [u32], frac: &mut [f32]) {
        let (f, nc) = (self.f, self.coded.len());
        for r in 0..n {
            let xr = &x[r * width..(r + 1) * width];
            let (pr, fr) = (&mut pos[r * (f + nc)..(r + 1) * (f + nc)], &mut frac[r * f..(r + 1) * f]);
            for j in 0..f {
                let (left, t) = if self.folded { self.locate(j, xr[self.cont[j]]) } else { self.locate_plain(j, xr[self.cont[j]]) };
                pr[j] = left as u32;
                fr[j] = t;
            }
            for c in 0..nc {
                pr[f + c] = self.code_of(c, xr[self.coded[c]]) as u32;
            }
        }
    }

    /// v3.1: the factored inputs' embeddings of one row into h[0..width0].
    #[inline]
    fn encode_folded(&self, pr: &[u32], fr: &[f32], h: &mut [f32]) {
        let d = self.d;
        let mut p = 0;
        for &j in &self.fac_c {
            let (left, frac) = (pr[j] as usize, fr[j]);
            let one = 1f32 - frac;
            let right = if self.single[j] { left } else { left + 1 };
            let (e0, e1) = ((self.start[j] + left) * d, (self.start[j] + right) * d);
            for e in 0..d {
                h[p + e] = one * self.spline[e0 + e] + frac * self.spline[e1 + e];
            }
            p += d;
        }
        for &c in &self.fac_d {
            let tb = (self.start[self.f + c] + pr[self.f + c] as usize) * self.td;
            h[p..p + self.td].copy_from_slice(&self.table[tb..tb + self.td]);
            p += self.td;
        }
    }

    /// v3.1: add the folded inputs' rows of one row to the first layer's sums y (before GELU): each input's two rows
    /// blended (one row when the weight is 0, which is exact), summed in float32 over blocks of 32 inputs and the
    /// blocks in float64, then added in float32.
    #[inline]
    fn add_folded(&self, pr: &[u32], fr: &[f32], y: &mut [f32], acc: &mut [f64], acc32: &mut [f32]) {
        let w = self.w1;
        let (y, acc, acc32) = (&mut y[..w], &mut acc[..w], &mut acc32[..w]);
        acc.fill(0.0);
        acc32.fill(0.0);
        let mut k = 0;
        let flush = |acc: &mut [f64], acc32: &mut [f32]| {
            for u in 0..w {
                acc[u] += acc32[u] as f64;
                acc32[u] = 0.0;
            }
        };
        for &j in &self.fold_c {
            let (left, frac) = (pr[j] as usize, fr[j]);
            let a0 = (self.start[j] + left) * w;
            if frac == 0.0 {
                let a = &self.fold[a0..a0 + w];
                for u in 0..w {
                    acc32[u] += a[u];
                }
            } else {
                // frac != 0 only for an input with two knots or more, so row left + 1 is the input's own
                let (a, b) = (&self.fold[a0..a0 + w], &self.fold[a0 + w..a0 + 2 * w]);
                let one = 1f32 - frac;
                for u in 0..w {
                    acc32[u] += one * a[u] + frac * b[u];
                }
            }
            k += 1;
            if k == 32 {
                flush(acc, acc32);
                k = 0;
            }
        }
        for &c in &self.fold_d {
            let r = self.start[self.f + c] + pr[self.f + c] as usize;
            let a = &self.fold[r * w..(r + 1) * w];
            for u in 0..w {
                acc32[u] += a[u];
            }
            k += 1;
            if k == 32 {
                flush(acc, acc32);
                k = 0;
            }
        }
        flush(acc, acc32);
        for u in 0..w {
            y[u] += acc[u] as f32;
        }
    }

    /// v3.1: rows 0..n from their positions (Net::positions) -> head outputs (n x n_out).
    pub fn forward_folded(&self, pos: &[u32], frac: &[f32], n: usize, s: &mut NetScratch, out: &mut [f32]) {
        debug_assert!(self.folded && n <= s.rows);
        let (ld, f, nc) = (self.ld, self.f, self.coded.len());
        let (mut h, mut g) = (std::mem::take(&mut s.h), std::mem::take(&mut s.g));
        for r in 0..n {
            self.encode_folded(&pos[r * (f + nc)..(r + 1) * (f + nc)], &frac[r * f..(r + 1) * f],
                               &mut h[r * ld..r * ld + self.width0]);
        }
        for (i, l) in self.layers.iter().enumerate() {
            if i == 0 {
                self.apply_layer::<false, true>(l, &h, n, &mut g, &mut s.qx, &mut s.ux, &mut s.sx, &mut s.x0);
                let o = l.out();
                for r in 0..n {
                    self.add_folded(&pos[r * (f + nc)..(r + 1) * (f + nc)], &frac[r * f..(r + 1) * f],
                                    &mut g[r * ld..r * ld + o], &mut s.acc, &mut s.acc32);
                }
                for r in 0..n {
                    gelu_rows(self.kernel, &mut g[r * ld..r * ld + o], self.exact_gelu);
                }
            } else {
                self.apply_layer::<true, true>(l, &h, n, &mut g, &mut s.qx, &mut s.ux, &mut s.sx, &mut s.x0);
            }
            std::mem::swap(&mut h, &mut g);
        }
        self.apply_layer::<false, true>(&self.head, &h, n, &mut g, &mut s.qx, &mut s.ux, &mut s.sx, &mut s.x0);
        for r in 0..n {
            out[r * self.n_out..(r + 1) * self.n_out].copy_from_slice(&g[r * ld..r * ld + self.n_out]);
        }
        s.h = h;
        s.g = g;
    }

    fn apply_layer<const GELU: bool, const SYMM: bool>(
        &self, l: &Layer, s_in: &[f32], n: usize, y: &mut [f32], qx: &mut [i8], ux: &mut [u8], sx: &mut [f32], x0: &mut [f32],
    ) {
        apply_layer_with::<GELU, SYMM>(self.kernel, self.exact_gelu, self.ld, l, s_in, n, y, qx, ux, sx, x0);
    }

    /// `tfp-runtime-0.15` Shared Input Stem: compute `s.stem = GELU(hidden0(encode(X) [+ vec_proj(V)]))` once per block.
    pub(crate) fn forward_stem(
        &self, x: &[f32], width: usize, blocks: &[Vec<f32>], n: usize, s: &mut NetScratch,
    ) -> Result<()> {
        let ld = self.ld;
        if self.folded || self.layers.len() < 2 || n > s.rows
            || n.checked_mul(width).map_or(true, |v| x.len() < v)
            || n.checked_mul(ld).map_or(true, |v| s.h.len() < v || s.stem.len() < v || s.qx.len() < v || s.ux.len() < v)
            || s.sx.len() < n || s.x0.len() < n
        {
            return Err(err("shared_stem forward shape mismatch"));
        }
        if self.ordinary_width > 0 {
            for r in 0..n {
                self.encode_row(&x[r * width..(r + 1) * width], &mut s.h[r * ld..r * ld + self.ordinary_width]);
            }
        }
        if !self.vectors.is_empty() {
            if blocks.len() != self.vectors.len() {
                return Err(err("vector forward shape mismatch"));
            }
            let mut offset = self.ordinary_width;
            for ((layer, w, indicator), block) in self.vectors.iter().zip(blocks) {
                let w = *w;
                let p = match layer {
                    Some(layer) => {
                        let p = layer.out();
                        let p_pad = p.div_ceil(PANEL) * PANEL;
                        self.apply_vector_proj(layer, block, w + 1, n, &mut s.vector_projection, p_pad, &mut s.vector_qx, &mut s.sx)?;
                        for r in 0..n {
                            s.h[r * ld + offset..r * ld + offset + p].copy_from_slice(&s.vector_projection[r * p_pad..r * p_pad + p]);
                        }
                        p
                    }
                    None => {
                        for r in 0..n {
                            s.h[r * ld + offset..r * ld + offset + w].copy_from_slice(&block[r * (w + 1)..r * (w + 1) + w]);
                        }
                        w
                    }
                };
                if *indicator {
                    for r in 0..n { s.h[r * ld + offset + p] = block[r * (w + 1) + w]; }
                }
                offset += p + usize::from(*indicator);
            }
        }
        self.apply_layer::<true, true>(&self.layers[0], &s.h, n, &mut s.stem, &mut s.qx, &mut s.ux, &mut s.sx, &mut s.x0);
        if !self.vectors.is_empty() {
            let sw = self.layers[0].out();
            if (0..n).any(|r| s.stem[r * ld..r * ld + sw].iter().any(|v| !v.is_finite())) {
                return Err(err("nonfinite vector-model activation"));
            }
        }
        Ok(())
    }

    /// `tfp-runtime-0.15` Shared Input Stem: run member 0's private trunk (`hidden1..head`) from `s.stem`.
    pub(crate) fn forward_from_stem(&self, n: usize, s: &mut NetScratch, out: &mut [f32]) -> Result<()> {
        let ld = self.ld;
        let sw = self.layers[0].out();
        let check_finite = !self.vectors.is_empty();
        copy_stem_scaled(&s.stem, ld, &mut s.h, ld, sw, n, self.stem_scale.as_deref());
        for layer in &self.layers[1..] {
            self.apply_layer::<true, true>(layer, &s.h, n, &mut s.g, &mut s.qx, &mut s.ux, &mut s.sx, &mut s.x0);
            if check_finite {
                let o = layer.out();
                if (0..n).any(|r| s.g[r * ld..r * ld + o].iter().any(|v| !v.is_finite())) {
                    return Err(err("nonfinite vector-model activation"));
                }
            }
            std::mem::swap(&mut s.h, &mut s.g);
        }
        self.apply_layer::<false, true>(&self.head, &s.h, n, &mut s.g, &mut s.qx, &mut s.ux, &mut s.sx, &mut s.x0);
        if check_finite && (0..n).any(|r| s.g[r * ld..r * ld + self.n_out].iter().any(|v| !v.is_finite())) {
            return Err(err("nonfinite vector-model affine output"));
        }
        for r in 0..n {
            out[r * self.n_out..(r + 1) * self.n_out].copy_from_slice(&s.g[r * ld..r * ld + self.n_out]);
        }
        Ok(())
    }

    /// SIMD affine layer for vector-field projections (arbitrary `ldx` / `ldy`, with finiteness validation).
    fn apply_vector_proj(&self, l: &Layer, x: &[f32], ldx: usize, n: usize, y: &mut [f32], ldy: usize,
                         qx: &mut [i8], sx: &mut [f32]) -> Result<()> {
        match l {
            Layer::F32 { inp, packed, bias, .. } => {
                gemm_f32(self.kernel, x, ldx, n, *inp, packed, bias, y, ldy);
            }
            Layer::I8W { inp, packed, scale, bias, .. } => {
                gemm_i8w(self.kernel, x, ldx, n, *inp, packed, scale, bias, y, ldy);
            }
            Layer::I8 { inp, in_pad, out, q, scale, bias, .. } => {
                for r in 0..n {
                    let row = &mut qx[r * in_pad..(r + 1) * in_pad];
                    sx[r] = quantize_act(&x[r * ldx..r * ldx + inp], row);
                    row[*inp..].fill(0);
                }
                gemm_i8(self.kernel, qx, sx, n, *in_pad, q, scale, bias, *out, y, ldy);
            }
            Layer::Kron { m, r, a, bt, bias } => {
                debug_assert_eq!(ldx, ldy);
                kron_layer(self.kernel, *m, *r, a, bt, bias, x, ldx, n, y);
            }
        }
        if (0..n).any(|r| y[r * ldy..r * ldy + l.out()].iter().any(|v| !v.is_finite())) {
            return Err(err("nonfinite vector-model affine output"));
        }
        Ok(())
    }

    /// Checked ordinary X plus aligned normalized vector blocks. Each block has
    /// stride W+1, with a 0/1 missing flag even when the model does not append it.
    pub fn forward_vectors(&self, x: &[f32], width: usize, blocks: &[Vec<f32>], n: usize,
                           s: &mut NetScratch, out: &mut [f32]) -> Result<()> {
        self.forward_vectors_pos_pbld(x, width, blocks, None, None, true, n, s, out)
    }

    /// Fast vector-model forward pass, optionally reusing precomputed shared spline/table positions
    /// and shared PBLD `v` values across ensemble networks.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_vectors_pos_pbld(
        &self, x: &[f32], width: usize, blocks: &[Vec<f32>],
        pos_frac: Option<(&[u32], &[f32])>, pbld_v: Option<&[f32]>, check_carriers: bool,
        n: usize, s: &mut NetScratch, out: &mut [f32],
    ) -> Result<()> {
        let need_vp = self.vectors.iter().filter_map(|(l, _, _)| l.as_ref()).map(|l| l.out().div_ceil(PANEL) * PANEL).max().unwrap_or(0);
        if self.folded || self.vectors.is_empty() || n > s.rows || blocks.len() != self.vectors.len()
            || n.checked_mul(width).map_or(true, |v| x.len() < v) || n.checked_mul(self.n_out) != Some(out.len())
            || self.cont.iter().chain(&self.coded).any(|&i| i >= width)
            || n.checked_mul(self.ld).map_or(true, |v| s.h.len() < v || s.g.len() < v || s.qx.len() < v || s.ux.len() < v)
            || s.sx.len() < n || s.x0.len() < n
            || n.checked_mul(need_vp).map_or(true, |v| s.vector_projection.len() < v)
            || self.vectors.iter().filter_map(|(l, _, _)| l.as_ref()).any(|l| n.checked_mul(l.inp().div_ceil(16)*16).map_or(true, |v| s.vector_qx.len() < v)) {
            return Err(err("vector forward shape mismatch"));
        }
        if check_carriers {
            for ((_, w, _), block) in self.vectors.iter().zip(blocks) {
                let w = *w;
                if n.checked_mul(w + 1).map_or(true, |v| block.len() < v) { return Err(err("vector carrier length mismatch")); }
                for row in block.chunks_exact(w + 1).take(n) {
                    let flag = row[w];
                    if row.iter().any(|v| !v.is_finite()) || !(flag == 0.0 || flag == 1.0)
                        || (flag == 1.0 && row[..w].iter().any(|v| v.to_bits() != 0)) { return Err(err("invalid normalized vector carrier")); }
                }
            }
        }
        let ld = self.ld;
        if self.ordinary_width > 0 {
            if let Some((pos, frac)) = pos_frac {
                self.encode_block_pos(x, width, pos, frac, pbld_v, n, &mut s.h);
            } else {
                for r in 0..n {
                    self.encode_row(&x[r * width..(r + 1) * width], &mut s.h[r * ld..r * ld + self.ordinary_width]);
                }
            }
        }
        let mut offset = self.ordinary_width;
        for ((layer, w, indicator), block) in self.vectors.iter().zip(blocks) {
            let w = *w;
            let p = match layer {
                Some(layer) => {
                    let p = layer.out();
                    let p_pad = p.div_ceil(PANEL) * PANEL;
                    self.apply_vector_proj(layer, block, w + 1, n, &mut s.vector_projection, p_pad, &mut s.vector_qx, &mut s.sx)?;
                    for r in 0..n {
                        s.h[r * ld + offset..r * ld + offset + p].copy_from_slice(&s.vector_projection[r * p_pad..r * p_pad + p]);
                    }
                    p
                }
                None => {
                    // 0.10.0 projection_width 0: the standardised vector itself (predict._vector_embeddings block[:, :D])
                    for r in 0..n {
                        s.h[r * ld + offset..r * ld + offset + w].copy_from_slice(&block[r * (w + 1)..r * (w + 1) + w]);
                    }
                    w
                }
            };
            if *indicator {
                for r in 0..n { s.h[r * ld + offset + p] = block[r * (w + 1) + w]; }
            }
            offset += p + usize::from(*indicator);
        }
        for layer in &self.layers {
            self.apply_layer::<true, true>(layer, &s.h, n, &mut s.g, &mut s.qx, &mut s.ux, &mut s.sx, &mut s.x0);
            let o = layer.out();
            if (0..n).any(|r| s.g[r * ld..r * ld + o].iter().any(|v| !v.is_finite())) {
                return Err(err("nonfinite vector-model activation"));
            }
            std::mem::swap(&mut s.h, &mut s.g);
        }
        self.apply_layer::<false, true>(&self.head, &s.h, n, &mut s.g, &mut s.qx, &mut s.ux, &mut s.sx, &mut s.x0);
        if (0..n).any(|r| s.g[r * ld..r * ld + self.n_out].iter().any(|v| !v.is_finite())) {
            return Err(err("nonfinite vector-model affine output"));
        }
        for r in 0..n { out[r * self.n_out..(r + 1) * self.n_out].copy_from_slice(&s.g[r * ld..r * ld + self.n_out]); }
        Ok(())
    }

    /// 0.4.5: encode_row from a row's positions (Net::positions on a v1 / v2 / v3 network): the same float32 steps.
    #[inline]
    fn encode_pos_with_v(&self, x: &[f32], pr: &[u32], fr: &[f32], pbld_v: Option<&[f32]>, h: &mut [f32]) {
        let (ke, d, f) = (self.ke, self.d, self.f);
        let mut pos = 0;
        if d == 4 {
            for j in 0..f {
                let (left, frac) = (pr[j] as usize, fr[j]);
                let one = 1f32 - frac;
                let e0 = (j * ke + left) * 4;
                let e1 = (j * ke + (left + 1).min(ke - 1)) * 4;
                let s0 = &self.spline[e0..e0 + 4];
                let s1 = &self.spline[e1..e1 + 4];
                let dst = &mut h[pos..pos + 4];
                dst[0] = one * s0[0] + frac * s1[0];
                dst[1] = one * s0[1] + frac * s1[1];
                dst[2] = one * s0[2] + frac * s1[2];
                dst[3] = one * s0[3] + frac * s1[3];
                pos += 4;
            }
        } else {
            for j in 0..f {
                let (left, frac) = (pr[j] as usize, fr[j]);
                let one = 1f32 - frac;
                let e0 = (j * ke + left) * d;
                let e1 = (j * ke + (left + 1).min(ke - 1)) * d;
                for e in 0..d {
                    h[pos + e] = one * self.spline[e0 + e] + frac * self.spline[e1 + e];
                }
                pos += d;
            }
        }
        if self.pbw > 0 {
            if let Some(vr) = pbld_v {
                self.encode_pbld_from_v(vr, &mut h[pos..pos + self.pbw]);
            } else {
                self.encode_pbld(x, &mut h[pos..pos + self.pbw]);
            }
            pos += self.pbw;
        }
        for c in 0..self.coded.len() {
            let tb = (pr[f + c] as usize + self.offsets[c]) * self.td;
            h[pos..pos + self.td].copy_from_slice(&self.table[tb..tb + self.td]);
            pos += self.td;
        }
    }

    /// Block-level encoder: splines + register-pinned AVX2+FMA PBLD + coded tables for all `n` rows.
    fn encode_block_pos(&self, x: &[f32], width: usize, pos: &[u32], frac: &[f32], pbld_v: Option<&[f32]>, n: usize, h: &mut [f32]) {
        let (ld, ke, d, f, nc) = (self.ld, self.ke, self.d, self.f, self.coded.len());
        let pb_off = f * d;
        let tab_off = pb_off + self.pbw;
        #[cfg(target_arch = "x86_64")]
        let fast_pbld = self.pbld.as_ref().map_or(false, |p| p.h == 16 && p.o == 3)
            && pbld_v.is_some()
            && self.kernel.avx2()
            && is_x86_feature_detected!("fma");
        #[cfg(not(target_arch = "x86_64"))]
        let fast_pbld = false;

        if fast_pbld {
            // Spline + table rows
            for r in 0..n {
                let pr = &pos[r * (f + nc)..(r + 1) * (f + nc)];
                let fr = &frac[r * f..(r + 1) * f];
                let hr = &mut h[r * ld..r * ld + self.width0];
                if d == 4 {
                    for j in 0..f {
                        let (left, frac_v) = (pr[j] as usize, fr[j]);
                        let one = 1f32 - frac_v;
                        let e0 = (j * ke + left) * 4;
                        let e1 = (j * ke + (left + 1).min(ke - 1)) * 4;
                        let s0 = &self.spline[e0..e0 + 4];
                        let s1 = &self.spline[e1..e1 + 4];
                        let dst = &mut hr[j * 4..j * 4 + 4];
                        dst[0] = one * s0[0] + frac_v * s1[0];
                        dst[1] = one * s0[1] + frac_v * s1[1];
                        dst[2] = one * s0[2] + frac_v * s1[2];
                        dst[3] = one * s0[3] + frac_v * s1[3];
                    }
                } else {
                    for j in 0..f {
                        let (left, frac_v) = (pr[j] as usize, fr[j]);
                        let one = 1f32 - frac_v;
                        let e0 = (j * ke + left) * d;
                        let e1 = (j * ke + (left + 1).min(ke - 1)) * d;
                        for e in 0..d {
                            hr[j * d + e] = one * self.spline[e0 + e] + frac_v * self.spline[e1 + e];
                        }
                    }
                }
                for c in 0..nc {
                    let tb = (pr[f + c] as usize + self.offsets[c]) * self.td;
                    hr[tab_off + c * self.td..tab_off + (c + 1) * self.td]
                        .copy_from_slice(&self.table[tb..tb + self.td]);
                }
            }
            #[cfg(target_arch = "x86_64")]
            unsafe {
                encode_pbld_block_h16_o3_avx2_fma(
                    self.pbld.as_ref().unwrap(),
                    pbld_v.unwrap(),
                    f,
                    n,
                    h,
                    ld,
                    pb_off,
                );
            }
            return;
        }
        for r in 0..n {
            let vr = pbld_v.map(|pv| &pv[r * f..(r + 1) * f]);
            self.encode_pos_with_v(
                &x[r * width..(r + 1) * width],
                &pos[r * (f + nc)..(r + 1) * (f + nc)],
                &frac[r * f..(r + 1) * f],
                vr,
                &mut h[r * ld..r * ld + self.width0],
            );
        }
    }

    /// Profile stage timings (ms) for one network over n rows (1 thread):
    /// returns [encode_ms, layer0_ms, hidden1plus_ms, gelu_ms, head_ms].
    pub fn forward_pos_profiled(
        &self, x: &[f32], width: usize, pos: &[u32], frac: &[f32], pbld_v: Option<&[f32]>, n: usize,
        s: &mut NetScratch, out: &mut [f32],
    ) -> [f64; 5] {
        use std::time::Instant;
        let ld = self.ld;
        let mut h = std::mem::take(&mut s.h);
        let mut g = std::mem::take(&mut s.g);
        let t0 = Instant::now();
        self.encode_block_pos(x, width, pos, frac, pbld_v, n, &mut h);
        let enc_ms = t0.elapsed().as_secs_f64() * 1e3;
        let mut l0_ms = 0.0;
        let mut hid_ms = 0.0;
        let gelu_ms = 0.0;
        for (li, l) in self.layers.iter().enumerate() {
            let tl = Instant::now();
            if li == 0 {
                self.apply_layer::<true, true>(l, &h, n, &mut g, &mut s.qx, &mut s.ux, &mut s.sx, &mut s.x0);
            } else {
                self.apply_layer::<true, true>(l, &h, n, &mut g, &mut s.qx, &mut s.ux, &mut s.sx, &mut s.x0);
            }
            let dt = tl.elapsed().as_secs_f64() * 1e3;
            if li == 0 { l0_ms += dt; } else { hid_ms += dt; }
            std::mem::swap(&mut h, &mut g);
        }
        let th = Instant::now();
        self.apply_layer::<false, true>(&self.head, &h, n, &mut g, &mut s.qx, &mut s.ux, &mut s.sx, &mut s.x0);
        for r in 0..n {
            out[r * self.n_out..(r + 1) * self.n_out].copy_from_slice(&g[r * ld..r * ld + self.n_out]);
        }
        let head_ms = th.elapsed().as_secs_f64() * 1e3;
        s.h = h;
        s.g = g;
        [enc_ms, l0_ms, hid_ms, gelu_ms, head_ms]
    }

    /// Forward pass using precomputed positions AND optional precomputed shared PBLD `v` values.
    pub fn forward_pos_pbld(
        &self, x: &[f32], width: usize, pos: &[u32], frac: &[f32], pbld_v: Option<&[f32]>, n: usize,
        s: &mut NetScratch, out: &mut [f32],
    ) {
        self.forward_pos_pbld_cb(x, width, pos, frac, pbld_v, n, s, out, None);
    }

    /// Forward pass using precomputed positions/PBLD `v`, invoking `on_member` once per ensemble member's logits `[n * n_out]`.
    pub(crate) fn forward_pos_pbld_members(
        &self, x: &[f32], width: usize, pos: &[u32], frac: &[f32], pbld_v: Option<&[f32]>, n: usize,
        s: &mut NetScratch, out: &mut [f32], mut on_member: impl FnMut(&[f32]),
    ) {
        self.forward_pos_pbld_cb(x, width, pos, frac, pbld_v, n, s, out, Some(&mut on_member));
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_pos_pbld_cb(
        &self, x: &[f32], width: usize, pos: &[u32], frac: &[f32], pbld_v: Option<&[f32]>, n: usize,
        s: &mut NetScratch, out: &mut [f32], on_member: Option<&mut dyn FnMut(&[f32])>,
    ) {
        debug_assert!(n <= s.rows);
        assert!(self.vectors.is_empty(), "vector models require forward_vectors and aligned carriers");
        if self.folded {
            self.forward_folded(pos, frac, n, s, out);
            if let Some(cb) = on_member {
                cb(&out[..n * self.n_out]);
            }
            return;
        }
        let mut h = std::mem::take(&mut s.h);
        self.encode_block_pos(x, width, pos, frac, pbld_v, n, &mut h);
        let g = std::mem::take(&mut s.g);
        self.layers_plain_cb(h, g, n, s, out, on_member);
    }

    /// 0.4.5: rows 0..n from their positions (Net::positions, computed once for every network of a file) -> head
    /// outputs (n x n_out); forward's answers bit for bit (v3.1: forward_folded). `x` (n rows of `width`, X_enc): the
    /// values themselves, which a v5 network's periodic encoding reads.
    pub fn forward_pos(&self, x: &[f32], width: usize, pos: &[u32], frac: &[f32], n: usize, s: &mut NetScratch, out: &mut [f32]) {
        self.forward_pos_pbld(x, width, pos, frac, None, n, s, out);
    }

    /// X_enc rows (n x width, row-major) -> head outputs (n x n_out) for n <= scratch rows.
    pub fn forward(&self, x: &[f32], width: usize, n: usize, s: &mut NetScratch, out: &mut [f32]) {
        self.forward_cb(x, width, n, s, out, None);
    }

    /// X_enc rows -> head outputs, invoking `on_member` once per ensemble member's logits `[n * n_out]`.
    pub(crate) fn forward_members(
        &self, x: &[f32], width: usize, n: usize, s: &mut NetScratch, out: &mut [f32],
        mut on_member: impl FnMut(&[f32]),
    ) {
        self.forward_cb(x, width, n, s, out, Some(&mut on_member));
    }

    fn forward_cb(
        &self, x: &[f32], width: usize, n: usize, s: &mut NetScratch, out: &mut [f32],
        on_member: Option<&mut dyn FnMut(&[f32])>,
    ) {
        debug_assert!(n <= s.rows);
        assert!(self.vectors.is_empty(), "vector models require forward_vectors and aligned carriers");
        if self.folded {
            let (mut pos, mut frac) = (std::mem::take(&mut s.pos), std::mem::take(&mut s.frac));
            self.positions(x, width, n, &mut pos, &mut frac);
            self.forward_folded(&pos, &frac, n, s, out);
            s.pos = pos;
            s.frac = frac;
            if let Some(cb) = on_member {
                cb(&out[..n * self.n_out]);
            }
            return;
        }
        let ld = self.ld;
        let (mut h, g) = (std::mem::take(&mut s.h), std::mem::take(&mut s.g));
        for r in 0..n {
            self.encode_row(&x[r * width..(r + 1) * width], &mut h[r * ld..r * ld + self.width0]);
        }
        self.layers_plain_cb(h, g, n, s, out, on_member);
    }

    /// The GELU layers and the head on encoded rows h (v1 / v2 / v3 / v5), into out; hands the buffers back to s.
    fn layers_plain_cb(
        &self, mut h: Vec<f32>, mut g: Vec<f32>, n: usize, s: &mut NetScratch, out: &mut [f32],
        on_member: Option<&mut dyn FnMut(&[f32])>,
    ) {
        if let Some(be) = &self.be {
            return self.layers_be_cb(be, h, g, n, s, out, on_member);
        }
        let ld = self.ld;
        for (li, l) in self.layers.iter().enumerate() {
            if li == 0 {
                self.apply_layer::<true, true>(l, &h, n, &mut g, &mut s.qx, &mut s.ux, &mut s.sx, &mut s.x0);
            } else {
                self.apply_layer::<true, true>(l, &h, n, &mut g, &mut s.qx, &mut s.ux, &mut s.sx, &mut s.x0);
            }
            std::mem::swap(&mut h, &mut g);
        }
        self.apply_layer::<false, true>(&self.head, &h, n, &mut g, &mut s.qx, &mut s.ux, &mut s.sx, &mut s.x0);
        for r in 0..n {
            out[r * self.n_out..(r + 1) * self.n_out].copy_from_slice(&g[r * ld..r * ld + self.n_out]);
        }
        if let Some(cb) = on_member {
            cb(&out[..n * self.n_out]);
        }
        s.h = h;
        s.g = g;
    }

    /// tfp-runtime-0.15 TabM-style BatchEnsemble forward pass: runs K rank-1 modulated members over the shared weights
    /// (`y_k = (W (x_k * r_k)) * s_k + (bias + be_b_k)`) and averages their K head logit vectors in float32.
    fn layers_be_cb(
        &self,
        be: &BatchEnsemble,
        mut h: Vec<f32>,
        mut g: Vec<f32>,
        n: usize,
        s: &mut NetScratch,
        out: &mut [f32],
        mut on_member: Option<&mut dyn FnMut(&[f32])>,
    ) {
        let ld = self.ld;
        let w0 = self.width0;
        let no = self.n_out;
        let need = n * ld;
        if s.be_enc.len() < need {
            s.be_enc.resize(need, 0.0);
        }
        if on_member.is_some() && s.be_member.len() < n * no {
            s.be_member.resize(n * no, 0.0);
        }
        for r in 0..n {
            s.be_enc[r * ld..r * ld + w0].copy_from_slice(&h[r * ld..r * ld + w0]);
        }
        out[..n * no].fill(0.0);
        for m in 0..be.k {
            for r in 0..n {
                h[r * ld..r * ld + w0].copy_from_slice(&s.be_enc[r * ld..r * ld + w0]);
            }
            for (li, l) in self.layers.iter().enumerate() {
                let bl = &be.layers[li];
                let (inp, out_d) = (l.inp(), l.out());
                let rr = &bl.r[m * inp..(m + 1) * inp];
                for r in 0..n {
                    let row = &mut h[r * ld..r * ld + inp];
                    for j in 0..inp {
                        row[j] *= rr[j];
                    }
                }
                self.apply_layer::<false, true>(l, &h, n, &mut g, &mut s.qx, &mut s.ux, &mut s.sx, &mut s.x0);
                let sr = &bl.s[m * out_d..(m + 1) * out_d];
                let br = &bl.b[m * out_d..(m + 1) * out_d];
                for r in 0..n {
                    let row = &mut g[r * ld..r * ld + out_d];
                    for o in 0..out_d {
                        row[o] = row[o] * sr[o] + br[o];
                    }
                    gelu_rows(self.kernel, row, self.exact_gelu);
                }
                std::mem::swap(&mut h, &mut g);
            }
            let bh = &be.head;
            let hinp = self.head.inp();
            let rr = &bh.r[m * hinp..(m + 1) * hinp];
            for r in 0..n {
                let row = &mut h[r * ld..r * ld + hinp];
                for j in 0..hinp {
                    row[j] *= rr[j];
                }
            }
            self.apply_layer::<false, true>(&self.head, &h, n, &mut g, &mut s.qx, &mut s.ux, &mut s.sx, &mut s.x0);
            let sr = &bh.s[m * no..(m + 1) * no];
            let br = &bh.b[m * no..(m + 1) * no];
            if let Some(cb) = on_member.as_deref_mut() {
                for r in 0..n {
                    let src = &g[r * ld..r * ld + no];
                    let dst = &mut out[r * no..(r + 1) * no];
                    let mb = &mut s.be_member[r * no..(r + 1) * no];
                    for o in 0..no {
                        let v = src[o] * sr[o] + br[o];
                        mb[o] = v;
                        dst[o] += v;
                    }
                }
                cb(&s.be_member[..n * no]);
            } else {
                for r in 0..n {
                    let src = &g[r * ld..r * ld + no];
                    let dst = &mut out[r * no..(r + 1) * no];
                    for o in 0..no {
                        dst[o] += src[o] * sr[o] + br[o];
                    }
                }
            }
        }
        let inv_k = be.k as f32;
        for v in &mut out[..n * no] {
            *v /= inv_k;
        }
        s.h = h;
        s.g = g;
    }

    /// Encode one non-folded row into float64 `h0[0..width0]` (splines + optional PBLD + coded tables + vector blocks).
    fn encode_row_f64(&self, x: &[f32], vectors: &[Vec<f32>], h0: &mut [f64]) {
        let (ke, d) = (self.ke, self.d);
        let mut pos = 0usize;
        for (j, &xi) in self.cont.iter().enumerate() {
            let v = x[xi];
            let (left, frac_f32) = self.locate_plain(j, v);
            let frac = frac_f32 as f64;
            let one = 1.0 - frac;
            let e0 = (j * ke + left) * d;
            let e1 = (j * ke + (left + 1).min(ke - 1)) * d;
            for e in 0..d {
                h0[pos + e] = one * (self.spline[e0 + e] as f64) + frac * (self.spline[e1 + e] as f64);
            }
            pos += d;
        }
        if let Some(p) = &self.pbld {
            let (hh, o) = (p.h, p.o);
            let tau = std::f64::consts::TAU;
            for (j, &xi) in self.cont.iter().enumerate() {
                let u = (x[xi] as f64 - p.centre[j] as f64) * (p.scale[j] as f64);
                let v = pbld_squash(u, p.clip, p.log_tails);
                let tv = tau * v;
                let w1 = &p.w1[j * hh..(j + 1) * hh];
                let b1 = &p.b1[j * hh..(j + 1) * hh];
                let mut e_out = [0.0f64; 16];
                for k in 0..hh {
                    let arg = tv * (w1[k] as f64) + (b1[k] as f64);
                    let ak = arg.cos();
                    let w2r = &p.w2[(j * hh + k) * o..(j * hh + k + 1) * o];
                    for q in 0..o {
                        e_out[q] += ak * (w2r[q] as f64);
                    }
                }
                let b2r = &p.b2[j * o..(j + 1) * o];
                for q in 0..o {
                    h0[pos + q] = e_out[q] + (b2r[q] as f64);
                }
                h0[pos + o] = v;
                pos += o + 1;
            }
        }
        for (c, &xi) in self.coded.iter().enumerate() {
            let code = self.code_of(c, x[xi]);
            let tb = (code + self.offsets[c]) * self.td;
            for e in 0..self.td {
                h0[pos + e] = self.table[tb + e] as f64;
            }
            pos += self.td;
        }
        if !self.vectors.is_empty() {
            let mut offset = self.ordinary_width;
            for ((layer, w, indicator), block) in self.vectors.iter().zip(vectors) {
                let w = *w;
                let p = match layer {
                    Some(layer) => {
                        let p = layer.out();
                        let xv: Vec<f64> = block[..w].iter().map(|&v| v as f64).collect();
                        let mut yv = vec![0.0f64; p];
                        layer.forward_row_f64(&xv, &mut yv, true);
                        h0[offset..offset + p].copy_from_slice(&yv);
                        p
                    }
                    None => {
                        for k in 0..w {
                            h0[offset + k] = block[k] as f64;
                        }
                        w
                    }
                };
                if *indicator {
                    h0[offset + p] = block[w] as f64;
                }
                offset += p + usize::from(*indicator);
            }
        }
    }

    /// Backpropagate upstream encoder gradient `dh0[0..width0]` into continuous input gradients `dx[0..prep_width]`.
    fn backward_encode_row_f64(&self, x: &[f32], dh0: &[f64], dx: &mut [f64]) {
        let (ke, d, k_stride) = (self.ke, self.d, self.k);
        let mut pos = 0usize;
        for (j, &xi) in self.cont.iter().enumerate() {
            let v = x[xi];
            if !self.single[j] && v.is_finite() {
                let clamped_out = !self.spline_linear_tail && (v < self.lo[j] || v > self.hi[j]);
                if !clamped_out {
                    let (left, _) = self.locate_plain(j, v);
                    let kb = j * k_stride;
                    let kl = self.knots[kb + left] as f64;
                    let kr = self.knots[kb + (left + 1).min(k_stride - 1)] as f64;
                    let den = kr - kl;
                    if den != 0.0 {
                        let e0 = (j * ke + left) * d;
                        let e1 = (j * ke + (left + 1).min(ke - 1)) * d;
                        let mut acc = 0.0f64;
                        for e in 0..d {
                            acc += dh0[pos + e] * ((self.spline[e1 + e] as f64) - (self.spline[e0 + e] as f64));
                        }
                        dx[xi] += acc / den;
                    }
                }
            }
            pos += d;
        }
        if let Some(p) = &self.pbld {
            let (hh, o) = (p.h, p.o);
            let tau = std::f64::consts::TAU;
            for (j, &xi) in self.cont.iter().enumerate() {
                let x_val = x[xi] as f64;
                if x_val.is_finite() {
                    let sc = p.scale[j] as f64;
                    let u = (x_val - p.centre[j] as f64) * sc;
                    let v = pbld_squash(u, p.clip, p.log_tails);
                    let dv_du = pbld_squash_deriv(u, p.clip, p.log_tails);
                    if dv_du != 0.0 && sc != 0.0 {
                        let tv = tau * v;
                        let w1 = &p.w1[j * hh..(j + 1) * hh];
                        let b1 = &p.b1[j * hh..(j + 1) * hh];
                        let mut gv = dh0[pos + o];
                        for k in 0..hh {
                            let w1k = w1[k] as f64;
                            let arg = tv * w1k + (b1[k] as f64);
                            let w2r = &p.w2[(j * hh + k) * o..(j * hh + k + 1) * o];
                            let mut da = 0.0f64;
                            for q in 0..o {
                                da += dh0[pos + q] * (w2r[q] as f64);
                            }
                            gv += da * (-arg.sin()) * tau * w1k;
                        }
                        dx[xi] += gv * dv_du * sc;
                    }
                }
                pos += o + 1;
            }
        }
    }

    /// Backpropagate upstream encoder gradient `dh0[0..width0]` into normalized vector input gradients `d_vecs[j][0..w]`.
    fn backward_vectors_f64(&self, dh0: &[f64], d_vecs: &mut [Vec<f64>]) {
        if self.vectors.is_empty() || d_vecs.is_empty() {
            return;
        }
        let mut offset = self.ordinary_width;
        for (j, (layer, w, indicator)) in self.vectors.iter().enumerate() {
            let w = *w;
            let p = match layer {
                Some(layer) => {
                    let p = layer.out();
                    if j < d_vecs.len() && d_vecs[j].len() >= w {
                        let mut dv = vec![0.0f64; w];
                        layer.backward_row_f64(&dh0[offset..offset + p], &mut dv);
                        for k in 0..w {
                            d_vecs[j][k] += dv[k];
                        }
                    }
                    p
                }
                None => {
                    if j < d_vecs.len() && d_vecs[j].len() >= w {
                        for k in 0..w {
                            d_vecs[j][k] += dh0[offset + k];
                        }
                    }
                    w
                }
            };
            offset += p + usize::from(*indicator);
        }
    }

    /// Exact analytical reverse-mode backpropagation for one row `x` through this network:
    /// accumulates `d_logits^T * d(logits)/dx` into `dx[0..prep_width]`.
    pub fn backward_row(&self, x: &[f32], vectors: &[Vec<f32>], d_logits: &[f64], dx: &mut [f64]) {
        self.backward_row_with_vectors(x, vectors, d_logits, dx, &mut []);
    }

    /// Exact analytical reverse-mode backpropagation for one row `x` and normalized vector blocks `vectors`:
    /// accumulates `d_logits^T * d(logits)/dx` into `dx[0..prep_width]` and `d_logits^T * d(logits)/dz_j` into `d_vecs[j]`.
    pub fn backward_row_with_vectors(
        &self,
        x: &[f32],
        vectors: &[Vec<f32>],
        d_logits: &[f64],
        dx: &mut [f64],
        d_vecs: &mut [Vec<f64>],
    ) {
        if self.folded {
            self.backward_folded_row(x, d_logits, dx);
            return;
        }
        let mut h0 = vec![0.0f64; self.width0];
        self.encode_row_f64(x, vectors, &mut h0);
        let mut dh0 = vec![0.0f64; self.width0];
        if let Some(be) = &self.be {
            let inv_k = 1.0 / (be.k as f64);
            let d_logits_m: Vec<f64> = d_logits.iter().map(|&v| v * inv_k).collect();
            for m in 0..be.k {
                let mut acts: Vec<Vec<f64>> = Vec::with_capacity(self.layers.len() + 1);
                let mut pre_acts: Vec<Vec<f64>> = Vec::with_capacity(self.layers.len());
                acts.push(h0.clone());
                for (li, l) in self.layers.iter().enumerate() {
                    let bl = &be.layers[li];
                    let (inp, out_d) = (l.inp(), l.out());
                    let rr = &bl.r[m * inp..(m + 1) * inp];
                    let sr = &bl.s[m * out_d..(m + 1) * out_d];
                    let br = &bl.b[m * out_d..(m + 1) * out_d];
                    let prev = acts.last().unwrap();
                    let x_mod: Vec<f64> = (0..inp).map(|j| prev[j] * (rr[j] as f64)).collect();
                    let mut u = vec![0.0f64; out_d];
                    l.forward_row_f64(&x_mod, &mut u, false);
                    let mut z = vec![0.0f64; out_d];
                    let mut y = vec![0.0f64; out_d];
                    for o in 0..out_d {
                        z[o] = u[o] * (sr[o] as f64) + (br[o] as f64);
                        y[o] = gelu_f64(z[o]);
                    }
                    pre_acts.push(z);
                    acts.push(y);
                }
                // Backward head
                let bh = &be.head;
                let hinp = self.head.inp();
                let no = self.n_out;
                let rr_h = &bh.r[m * hinp..(m + 1) * hinp];
                let sr_h = &bh.s[m * no..(m + 1) * no];
                let du_h: Vec<f64> = (0..no).map(|o| d_logits_m[o] * (sr_h[o] as f64)).collect();
                let mut grad = vec![0.0f64; hinp];
                self.head.backward_row_f64(&du_h, &mut grad);
                for j in 0..hinp {
                    grad[j] *= rr_h[j] as f64;
                }
                // Backward hidden layers in reverse
                for li in (0..self.layers.len()).rev() {
                    let l = &self.layers[li];
                    let bl = &be.layers[li];
                    let (inp, out_d) = (l.inp(), l.out());
                    let rr = &bl.r[m * inp..(m + 1) * inp];
                    let sr = &bl.s[m * out_d..(m + 1) * out_d];
                    let z = &pre_acts[li];
                    let mut du = vec![0.0f64; out_d];
                    for o in 0..out_d {
                        du[o] = grad[o] * crate::erf::gelu_deriv(z[o]) * (sr[o] as f64);
                    }
                    let mut next_grad = vec![0.0f64; inp];
                    l.backward_row_f64(&du, &mut next_grad);
                    for j in 0..inp {
                        next_grad[j] *= rr[j] as f64;
                    }
                    grad = next_grad;
                }
                for j in 0..self.width0 {
                    dh0[j] += grad[j];
                }
            }
        } else {
            let mut pre_acts: Vec<Vec<f64>> = Vec::with_capacity(self.layers.len());
            let mut cur = h0;
            for l in &self.layers {
                let mut z = vec![0.0f64; l.out()];
                l.forward_row_f64(&cur, &mut z, true);
                let y: Vec<f64> = z.iter().map(|&v| gelu_f64(v)).collect();
                pre_acts.push(z);
                cur = y;
            }
            let mut grad = vec![0.0f64; self.head.inp()];
            self.head.backward_row_f64(d_logits, &mut grad);
            for (li, l) in self.layers.iter().enumerate().rev() {
                let z = &pre_acts[li];
                for o in 0..l.out() {
                    grad[o] *= crate::erf::gelu_deriv(z[o]);
                }
                let mut next_grad = vec![0.0f64; l.inp()];
                l.backward_row_f64(&grad, &mut next_grad);
                grad = next_grad;
            }
            dh0.copy_from_slice(&grad);
        }
        self.backward_encode_row_f64(x, &dh0, dx);
        self.backward_vectors_f64(&dh0, d_vecs);
    }

    /// Analytical reverse-mode backpropagation for a folded `tfp-model-v3.1` / folded `v5` network.
    fn backward_folded_row(&self, x: &[f32], d_logits: &[f64], dx: &mut [f64]) {
        let (f, d, w1) = (self.f, self.d, self.w1);
        let mut lefts = vec![0usize; f];
        let mut fracs = vec![0.0f64; f];
        for (j, &xi) in self.cont.iter().enumerate() {
            let (l, fr) = self.locate(j, x[xi]);
            lefts[j] = l;
            fracs[j] = fr as f64;
        }
        let mut h0 = vec![0.0f64; self.width0];
        let mut p = 0usize;
        for &j in &self.fac_c {
            let left = lefts[j];
            let frac = fracs[j];
            let one = 1.0 - frac;
            let right = if self.single[j] { left } else { left + 1 };
            let (e0, e1) = ((self.start[j] + left) * d, (self.start[j] + right) * d);
            for e in 0..d {
                h0[p + e] = one * (self.spline[e0 + e] as f64) + frac * (self.spline[e1 + e] as f64);
            }
            p += d;
        }
        for &c in &self.fac_d {
            let code = self.code_of(c, x[self.coded[c]]);
            let tb = (self.start[f + c] + code) * self.td;
            for e in 0..self.td {
                h0[p + e] = self.table[tb + e] as f64;
            }
            p += self.td;
        }
        let mut pre_acts: Vec<Vec<f64>> = Vec::with_capacity(self.layers.len());
        let mut cur = h0;
        for (li, l) in self.layers.iter().enumerate() {
            let mut z = vec![0.0f64; l.out()];
            l.forward_row_f64(&cur, &mut z, true);
            if li == 0 {
                for &j in &self.fold_c {
                    let left = lefts[j];
                    let frac = fracs[j];
                    let a0 = (self.start[j] + left) * w1;
                    if frac == 0.0 {
                        for u in 0..w1 {
                            z[u] += self.fold[a0 + u] as f64;
                        }
                    } else {
                        let one = 1.0 - frac;
                        for u in 0..w1 {
                            z[u] += one * (self.fold[a0 + u] as f64) + frac * (self.fold[a0 + w1 + u] as f64);
                        }
                    }
                }
                for &c in &self.fold_d {
                    let code = self.code_of(c, x[self.coded[c]]);
                    let r = self.start[f + c] + code;
                    for u in 0..w1 {
                        z[u] += self.fold[r * w1 + u] as f64;
                    }
                }
            }
            let y: Vec<f64> = z.iter().map(|&v| gelu_f64(v)).collect();
            pre_acts.push(z);
            cur = y;
        }
        let mut grad = vec![0.0f64; self.head.inp()];
        self.head.backward_row_f64(d_logits, &mut grad);
        let mut d_pre0 = Vec::new();
        for (li, l) in self.layers.iter().enumerate().rev() {
            let z = &pre_acts[li];
            for o in 0..l.out() {
                grad[o] *= crate::erf::gelu_deriv(z[o]);
            }
            if li == 0 {
                d_pre0 = grad.clone();
            }
            let mut next_grad = vec![0.0f64; l.inp()];
            l.backward_row_f64(&grad, &mut next_grad);
            grad = next_grad;
        }
        // Factored continuous inputs via dh0 = grad
        let mut pos = 0usize;
        for &j in &self.fac_c {
            let xi = self.cont[j];
            let v = x[xi];
            if !self.single[j] && v.is_finite() {
                let clamped_out = !self.spline_linear_tail && (v < self.lo[j] || v > self.hi[j]);
                if !clamped_out {
                    let left = lefts[j];
                    let s = self.kstart[j];
                    let den = (self.kn[s + left + 1] as f64) - (self.kn[s + left] as f64);
                    if den != 0.0 {
                        let (e0, e1) = ((self.start[j] + left) * d, (self.start[j] + left + 1) * d);
                        let mut acc = 0.0f64;
                        for e in 0..d {
                            acc += grad[pos + e] * ((self.spline[e1 + e] as f64) - (self.spline[e0 + e] as f64));
                        }
                        dx[xi] += acc / den;
                    }
                }
            }
            pos += d;
        }
        // Folded continuous inputs via d_pre0
        for &j in &self.fold_c {
            let xi = self.cont[j];
            let v = x[xi];
            if !self.single[j] && v.is_finite() {
                let clamped_out = !self.spline_linear_tail && (v < self.lo[j] || v > self.hi[j]);
                if !clamped_out {
                    let left = lefts[j];
                    let s = self.kstart[j];
                    let den = (self.kn[s + left + 1] as f64) - (self.kn[s + left] as f64);
                    if den != 0.0 {
                        let a0 = (self.start[j] + left) * w1;
                        let mut acc = 0.0f64;
                        for u in 0..w1 {
                            acc += d_pre0[u] * ((self.fold[a0 + w1 + u] as f64) - (self.fold[a0 + u] as f64));
                        }
                        dx[xi] += acc / den;
                    }
                }
            }
        }
    }

    /// Exact analytical reverse-mode backpropagation for a `shared_stem` ensemble (`self` + `tails`).
    #[allow(dead_code)]
    pub(crate) fn backward_shared_stem_row(
        &self,
        x: &[f32],
        vectors: &[Vec<f32>],
        tails: &[StemTail],
        d_logits: &[f64],
        dx: &mut [f64],
    ) {
        self.backward_shared_stem_row_with_vectors(x, vectors, tails, d_logits, dx, &mut []);
    }

    /// Exact analytical reverse-mode backpropagation for a `shared_stem` ensemble (`self` + `tails`),
    /// also accumulating normalized vector gradients into `d_vecs`.
    pub(crate) fn backward_shared_stem_row_with_vectors(
        &self,
        x: &[f32],
        vectors: &[Vec<f32>],
        tails: &[StemTail],
        d_logits: &[f64],
        dx: &mut [f64],
        d_vecs: &mut [Vec<f64>],
    ) {
        let mut h0 = vec![0.0f64; self.width0];
        self.encode_row_f64(x, vectors, &mut h0);
        let sw = self.layers[0].out();
        let mut pre_stem = vec![0.0f64; sw];
        self.layers[0].forward_row_f64(&h0, &mut pre_stem, true);
        let stem: Vec<f64> = pre_stem.iter().map(|&v| gelu_f64(v)).collect();

        let inv_m = 1.0 / ((1 + tails.len()) as f64);
        let d_logits_m: Vec<f64> = d_logits.iter().map(|&v| v * inv_m).collect();
        let mut d_stem = vec![0.0f64; sw];

        // Member 0 tail: stem_scale -> layers[1..] -> head
        backward_tail_f64(
            &stem,
            self.stem_scale.as_deref(),
            &self.layers[1..],
            &self.head,
            &d_logits_m,
            &mut d_stem,
        );
        // Members 1..K-1 tails
        for tail in tails {
            tail.backward_from_stem_f64(&stem, &d_logits_m, &mut d_stem);
        }

        // Backprop through shared stem GELU + hidden0 + encoder
        for u in 0..sw {
            d_stem[u] *= crate::erf::gelu_deriv(pre_stem[u]);
        }
        let mut dh0 = vec![0.0f64; self.width0];
        self.layers[0].backward_row_f64(&d_stem, &mut dh0);
        self.backward_encode_row_f64(x, &dh0, dx);
        self.backward_vectors_f64(&dh0, d_vecs);
    }
}

#[inline]
fn gelu_f64(z: f64) -> f64 {
    0.5 * z * (1.0 + crate::erf::erf(z * std::f64::consts::FRAC_1_SQRT_2))
}

fn backward_tail_f64(
    stem: &[f64],
    stem_scale: Option<&[f32]>,
    layers: &[Layer],
    head: &Layer,
    d_logits: &[f64],
    d_stem_acc: &mut [f64],
) {
    let sw = stem.len();
    let mut cur: Vec<f64> = match stem_scale {
        Some(sc) => (0..sw).map(|j| stem[j] * (sc[j] as f64)).collect(),
        None => stem.to_vec(),
    };
    let mut pre_acts: Vec<Vec<f64>> = Vec::with_capacity(layers.len());
    for l in layers {
        let mut z = vec![0.0f64; l.out()];
        l.forward_row_f64(&cur, &mut z, true);
        let y: Vec<f64> = z.iter().map(|&v| gelu_f64(v)).collect();
        pre_acts.push(z);
        cur = y;
    }
    let mut grad = vec![0.0f64; head.inp()];
    head.backward_row_f64(d_logits, &mut grad);
    for (li, l) in layers.iter().enumerate().rev() {
        let z = &pre_acts[li];
        for o in 0..l.out() {
            grad[o] *= crate::erf::gelu_deriv(z[o]);
        }
        let mut next_grad = vec![0.0f64; l.inp()];
        l.backward_row_f64(&grad, &mut next_grad);
        grad = next_grad;
    }
    match stem_scale {
        Some(sc) => {
            for j in 0..sw {
                d_stem_acc[j] += grad[j] * (sc[j] as f64);
            }
        }
        None => {
            for j in 0..sw {
                d_stem_acc[j] += grad[j];
            }
        }
    }
}

#[inline]
fn copy_stem_scaled(
    stem: &[f32], stem_ld: usize, dst: &mut [f32], dst_ld: usize, sw: usize, n: usize, scale: Option<&[f32]>,
) {
    match scale {
        Some(sc) => {
            for r in 0..n {
                let srow = &stem[r * stem_ld..r * stem_ld + sw];
                let drow = &mut dst[r * dst_ld..r * dst_ld + sw];
                for j in 0..sw {
                    drow[j] = srow[j] * sc[j];
                }
            }
        }
        None => {
            for r in 0..n {
                dst[r * dst_ld..r * dst_ld + sw].copy_from_slice(&stem[r * stem_ld..r * stem_ld + sw]);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_layer_with<const GELU: bool, const SYMM: bool>(
    kernel: I8Kernel, exact_gelu: bool, ld: usize, l: &Layer, s_in: &[f32], n: usize, y: &mut [f32],
    qx: &mut [i8], ux: &mut [u8], sx: &mut [f32], x0: &mut [f32],
) {
    let fused_gelu = GELU && !exact_gelu;
    match l {
        Layer::F32 { inp, packed, bias, .. } => {
            if fused_gelu {
                gemm_f32_gelu(kernel, s_in, ld, n, *inp, packed, bias, y, ld);
            } else {
                gemm_f32(kernel, s_in, ld, n, *inp, packed, bias, y, ld);
                if GELU {
                    let o = l.out();
                    for r in 0..n { gelu_rows(kernel, &mut y[r * ld..r * ld + o], true); }
                }
            }
        }
        Layer::I8W { inp, packed, scale, bias, .. } => {
            if fused_gelu {
                gemm_i8w_gelu(kernel, s_in, ld, n, *inp, packed, scale, bias, y, ld);
            } else {
                gemm_i8w(kernel, s_in, ld, n, *inp, packed, scale, bias, y, ld);
                if GELU {
                    let o = l.out();
                    for r in 0..n { gelu_rows(kernel, &mut y[r * ld..r * ld + o], true); }
                }
            }
        }
        Layer::I8 { inp, in_pad, out, q, scale, bias, pk4, sw_pad, csum_s, cs128, bias_pad, has_neg128 } => {
            if has_avx512_vnni(kernel) {
                for r in 0..n {
                    sx[r] = quantize_act_s8_bias128(
                        &s_in[r * ld..r * ld + *inp],
                        &mut ux[r * *in_pad..(r + 1) * *in_pad],
                        *in_pad,
                    );
                }
                if fused_gelu {
                    gemm_i8_s8_vnni_opt::<true>(kernel, ux, sx, n, *in_pad, pk4, sw_pad, cs128, bias_pad, y, ld);
                } else {
                    gemm_i8_s8_vnni_opt::<false>(kernel, ux, sx, n, *in_pad, pk4, sw_pad, cs128, bias_pad, y, ld);
                    if GELU {
                        for r in 0..n { gelu_rows(kernel, &mut y[r * ld..r * ld + *out], true); }
                    }
                }
                return;
            }
            #[cfg(target_arch = "x86_64")]
            let fast_i8 = kernel.avx2() && is_x86_feature_detected!("fma");
            #[cfg(not(target_arch = "x86_64"))]
            let fast_i8 = false;
            if fast_i8 {
                if SYMM && !*has_neg128 {
                    for r in 0..n {
                        sx[r] = quantize_act_s8(
                            &s_in[r * ld..r * ld + *inp],
                            &mut qx[r * *in_pad..(r + 1) * *in_pad],
                            &mut ux[r * *in_pad..(r + 1) * *in_pad],
                            *in_pad,
                        );
                    }
                    if fused_gelu {
                        gemm_i8_s8_opt::<true>(kernel, qx, ux, sx, n, *in_pad, pk4, sw_pad, bias_pad, y, ld);
                    } else {
                        gemm_i8_s8_opt::<false>(kernel, qx, ux, sx, n, *in_pad, pk4, sw_pad, bias_pad, y, ld);
                        if GELU {
                            for r in 0..n { gelu_rows(kernel, &mut y[r * ld..r * ld + *out], true); }
                        }
                    }
                    return;
                }
                for r in 0..n {
                    let (s, m) = quantize_act_u7(
                        &s_in[r * ld..r * ld + *inp],
                        &mut ux[r * *in_pad..(r + 1) * *in_pad],
                        *in_pad,
                    );
                    sx[r] = s;
                    x0[r] = m;
                }
                if fused_gelu {
                    gemm_i8_u7_opt::<true>(kernel, ux, sx, x0, n, *in_pad, pk4, sw_pad, csum_s, bias_pad, y, ld);
                } else {
                    gemm_i8_u7_opt::<false>(kernel, ux, sx, x0, n, *in_pad, pk4, sw_pad, csum_s, bias_pad, y, ld);
                    if GELU {
                        for r in 0..n { gelu_rows(kernel, &mut y[r * ld..r * ld + *out], true); }
                    }
                }
                return;
            }
            for r in 0..n {
                let row = &mut qx[r * in_pad..(r + 1) * in_pad];
                sx[r] = quantize_act(&s_in[r * ld..r * ld + inp], row);
                row[*inp..].fill(0);
            }
            gemm_i8(kernel, qx, sx, n, *in_pad, q, scale, bias, *out, y, ld);
            if GELU {
                for r in 0..n { gelu_rows(kernel, &mut y[r * ld..r * ld + *out], exact_gelu); }
            }
        }
        Layer::Kron { m, r, a, bt, bias } => {
            kron_layer(kernel, *m, *r, a, bt, bias, s_in, ld, n, y);
            if GELU {
                let o = m * m;
                for row in 0..n { gelu_rows(kernel, &mut y[row * ld..row * ld + o], exact_gelu); }
            }
        }
    }
}

impl StemTail {
    /// Validate and build one private trunk (`hidden1..hidden{D-1}` + `head` + optional `stem_scale`)
    /// for member `1..K-1` of a `shared_stem` ensemble.
    pub fn build(
        arrays: &BTreeMap<String, Array>, depth: usize, stem_width: usize, n_out: usize, mode: Mode, layout: &Layout,
    ) -> Result<StemTail> {
        if depth < 2 {
            return Err(err("shared_stem requires network depth >= 2"));
        }
        if layout.ensemble_k != 1 {
            return Err(err("shared_stem does not support BatchEnsemble"));
        }
        for (name, a) in arrays {
            let len = a.shape.iter().try_fold(1usize, |n, &d| n.checked_mul(d)).ok_or_else(|| err("shape overflow"))?;
            let actual = match &a.data {
            ArrayData::F32(v) => v.len(),
            ArrayData::I32(v) => v.len(),
            ArrayData::I8 { q, .. } => q.len(),
            ArrayData::U4 { .. } | ArrayData::U8(_) => {
                return Err(err(format!("{name}: u4/u8 arrays are not tabular network weights")));
            }
        };
            if len != actual { return Err(err(format!("{name}: shape/data length mismatch"))); }
            match &a.data {
                ArrayData::F32(v) => {
                    if v.iter().any(|x| !x.is_finite()) { return Err(err(format!("{name}: nonfinite parameter"))); }
                }
                ArrayData::I8 { q, scale } => {
                    let kron = a.shape.len() == 3 && (name.ends_with(".kron_a") || name.ends_with(".kron_b"));
                    let cols = a.shape.last().copied().unwrap_or(0);
                    if !(a.shape.len() == 2 || kron) || a.shape.contains(&0) || q.len() != a.len() || scale.len() != a.len() / cols
                        || scale.iter().any(|x| !x.is_finite() || *x < 0.0) { return Err(err(format!("{name}: invalid int8 matrix"))); }
                    if q.chunks_exact(cols).zip(scale).any(|(row, &sc)| {
                        let (min, max) = row.iter().fold((0i8, 0i8), |(lo, hi), &v| (lo.min(v), hi.max(v)));
                        min == -128 || !((min as f32).abs().max(max as f32) * sc).is_finite()
                    }) {
                        return Err(err(format!("{name}: invalid symmetric int8/dequantized parameter")));
                    }
                    if !kron && !name.ends_with(".weight") { return Err(err("int8 is only supported for layer weights")); }
                }
                ArrayData::I32(_) => return Err(err(format!("{name}: requires floating weights"))),
                ArrayData::U4 { .. } | ArrayData::U8(_) => {
                    return Err(err(format!("{name}: u4/u8 arrays are not tabular network weights")));
                }
            }
        }
        let stem_scale = if let Some(sc) = arrays.get("stem_scale") {
            if !matches!(sc.data, ArrayData::F32(_)) || sc.shape != [stem_width] {
                return Err(err(format!("stem_scale must be f32 [{stem_width}]")));
            }
            Some(sc.to_f32()?)
        } else {
            None
        };
        let file_int8 = arrays.values().any(|a| matches!(a.data, ArrayData::I8 { .. }));
        let mut quantized = Vec::new();
        let mut layers = Vec::with_capacity(depth - 1);
        let mut prev = stem_width;
        for i in 1..depth {
            let kron = layout.kron.get(i) == Some(&true);
            if kron {
                let ka = get(arrays, &format!("hidden{i}.kron_a"))?;
                let kb = get(arrays, &format!("hidden{i}.kron_b"))?;
                let b = get(arrays, &format!("hidden{i}.bias"))?;
                if ka.shape.len() != 3 || kb.shape.len() != 3 || b.shape.len() != 1
                    || ka.shape != kb.shape || ka.shape[0] == 0 || ka.shape[1] == 0 || ka.shape[1] != ka.shape[2]
                    || ka.shape[1].checked_mul(ka.shape[1]) != Some(b.shape[0])
                {
                    return Err(err(format!("hidden{i}: invalid kronecker shapes")));
                }
            } else {
                let w = get(arrays, &format!("hidden{i}.weight"))?;
                let b = get(arrays, &format!("hidden{i}.bias"))?;
                if w.shape.len() != 2 || b.shape.len() != 1 || w.shape[0] == 0 || w.shape[0] != b.shape[0] {
                    return Err(err(format!("hidden{i}: invalid dense shapes")));
                }
            }
            let l = make_hidden(arrays, i, kron, mode, file_int8, &mut quantized, false)?;
            if l.inp() != prev {
                return Err(err(format!("hidden{i}: input width {} does not match {prev}", l.inp())));
            }
            prev = l.out();
            layers.push(l);
        }
        let hw = get(arrays, "head.weight")?;
        let hb = get(arrays, "head.bias")?;
        if hw.shape.len() != 2 || hb.shape.len() != 1 || hw.shape[0] != n_out || hb.shape[0] != n_out || hw.shape[1] != prev {
            return Err(err("head: invalid shapes for shared_stem member"));
        }
        let head = make_layer(hw, hb, mode, "head.weight", file_int8, &mut quantized)?;
        let widest = layers.iter().chain(std::iter::once(&head)).map(|l| l.out()).chain(std::iter::once(stem_width)).max().unwrap();
        let ld = widest.div_ceil(PANEL) * PANEL;
        Ok(StemTail {
            stem_width, n_out, ld, stem_scale, layers, head, mode, kernel: I8Kernel::detect(), exact_gelu: false, quantized,
        })
    }

    pub fn weight_bytes(&self) -> usize {
        self.layers.iter().map(|l| l.weight_bytes()).sum::<usize>()
            + self.head.weight_bytes()
            + self.stem_scale.as_ref().map_or(0, |s| s.len() * 4)
    }

    /// Run this member's private trunk (`hidden1..head`) from `s.stem` (stride `stem_ld`) -> `out`.
    pub(crate) fn forward_from_stem(
        &self, stem_ld: usize, check_finite: bool, n: usize, s: &mut NetScratch, out: &mut [f32],
    ) -> Result<()> {
        let ld = self.ld;
        copy_stem_scaled(&s.stem, stem_ld, &mut s.h, ld, self.stem_width, n, self.stem_scale.as_deref());
        for layer in &self.layers {
            apply_layer_with::<true, true>(self.kernel, self.exact_gelu, ld, layer, &s.h, n, &mut s.g, &mut s.qx, &mut s.ux, &mut s.sx, &mut s.x0);
            if check_finite {
                let o = layer.out();
                if (0..n).any(|r| s.g[r * ld..r * ld + o].iter().any(|v| !v.is_finite())) {
                    return Err(err("nonfinite vector-model activation"));
                }
            }
            std::mem::swap(&mut s.h, &mut s.g);
        }
        apply_layer_with::<false, true>(self.kernel, self.exact_gelu, ld, &self.head, &s.h, n, &mut s.g, &mut s.qx, &mut s.ux, &mut s.sx, &mut s.x0);
        if check_finite && (0..n).any(|r| s.g[r * ld..r * ld + self.n_out].iter().any(|v| !v.is_finite())) {
            return Err(err("nonfinite vector-model affine output"));
        }
        for r in 0..n {
            out[r * self.n_out..(r + 1) * self.n_out].copy_from_slice(&s.g[r * ld..r * ld + self.n_out]);
        }
        Ok(())
    }

    /// Reverse-mode backprop from this tail's logits back into the shared stem gradient accumulator.
    pub(crate) fn backward_from_stem_f64(&self, stem: &[f64], d_logits: &[f64], d_stem_acc: &mut [f64]) {
        backward_tail_f64(
            stem,
            self.stem_scale.as_deref(),
            &self.layers,
            &self.head,
            d_logits,
            d_stem_acc,
        );
    }
}

/// Register-pinned AVX2+FMA block PBLD encoder for `H = 16, O = 3` (all v0.8+ models):
/// outer loop over features `j in 0..f` keeps `w1, b1, w2_t` in YMM registers across all `n` rows,
/// computes inline 16-lane Cephes `cos`, dots with `w2_t` in registers, and stores `[e0, e1, e2, v]` directly.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn encode_pbld_block_h16_o3_avx2_fma(
    p: &Pbld, pbld_v: &[f32], f: usize, n: usize, h: &mut [f32], ld: usize, pb_off: usize,
) {
    use std::arch::x86_64::*;
    const LIMIT: f32 = crate::fastcos::LIMIT;
    let two_pi = std::f64::consts::TAU as f32;
    let frac_2_pi = _mm256_set1_ps(std::f32::consts::FRAC_2_PI);
    let shift = _mm256_set1_ps(12582912.0);
    let dp1 = _mm256_set1_ps(1.5703125);
    let dp2 = _mm256_set1_ps(4.837512969970703125e-4);
    let dp3 = _mm256_set1_ps(7.54978995489188216e-8);
    let c4 = _mm256_set1_ps(2.443315711809948e-5);
    let c3 = _mm256_set1_ps(-1.388731625493765e-3);
    let c2 = _mm256_set1_ps(4.166664568298827e-2);
    let c1 = _mm256_set1_ps(-0.5);
    let c0 = _mm256_set1_ps(1.0);
    let s3 = _mm256_set1_ps(-1.9515295891e-4);
    let s2 = _mm256_set1_ps(8.3321608736e-3);
    let s1 = _mm256_set1_ps(-1.6666654611e-1);
    let lim = _mm256_set1_ps(LIMIT);
    let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));
    let one_i = _mm256_set1_epi32(1);
    let two_i = _mm256_set1_epi32(2);
    let zero_ps = _mm_setzero_ps();

    let w1p = p.w1.as_ptr();
    let b1p = p.b1.as_ptr();
    let w2tp = p.w2_t.as_ptr();
    let b2p = p.b2.as_ptr();
    let vp = pbld_v.as_ptr();
    let hp = h.as_mut_ptr();

    for j in 0..f {
        let w1_0 = _mm256_loadu_ps(w1p.add(j * 16));
        let w1_1 = _mm256_loadu_ps(w1p.add(j * 16 + 8));
        let b1_0 = _mm256_loadu_ps(b1p.add(j * 16));
        let b1_1 = _mm256_loadu_ps(b1p.add(j * 16 + 8));

        let w2_00 = _mm256_loadu_ps(w2tp.add((j * 3 + 0) * 16));
        let w2_01 = _mm256_loadu_ps(w2tp.add((j * 3 + 0) * 16 + 8));
        let w2_10 = _mm256_loadu_ps(w2tp.add((j * 3 + 1) * 16));
        let w2_11 = _mm256_loadu_ps(w2tp.add((j * 3 + 1) * 16 + 8));
        let w2_20 = _mm256_loadu_ps(w2tp.add((j * 3 + 2) * 16));
        let w2_21 = _mm256_loadu_ps(w2tp.add((j * 3 + 2) * 16 + 8));

        let b2_v = _mm_setr_ps(*b2p.add(j * 3), *b2p.add(j * 3 + 1), *b2p.add(j * 3 + 2), 0.0);
        let col_off = pb_off + j * 4;

        for r in 0..n {
            let v = *vp.add(r * f + j);
            let tv = _mm256_set1_ps(two_pi * v);
            let t0 = _mm256_fmadd_ps(tv, w1_0, b1_0);
            let t1 = _mm256_fmadd_ps(tv, w1_1, b1_1);

            let ok0 = _mm256_cmp_ps::<_CMP_LE_OQ>(_mm256_and_ps(t0, abs_mask), lim);
            let ok1 = _mm256_cmp_ps::<_CMP_LE_OQ>(_mm256_and_ps(t1, abs_mask), lim);
            let all_ok = (_mm256_movemask_ps(ok0) & _mm256_movemask_ps(ok1)) == 0xff;

            let (a0, a1) = if all_ok {
                let y0 = _mm256_fmadd_ps(t0, frac_2_pi, shift);
                let y1 = _mm256_fmadd_ps(t1, frac_2_pi, shift);
                let j0 = _mm256_sub_ps(y0, shift);
                let j1 = _mm256_sub_ps(y1, shift);
                let q0 = _mm256_castps_si256(y0);
                let q1 = _mm256_castps_si256(y1);

                let r0 = _mm256_fnmadd_ps(j0, dp3, _mm256_fnmadd_ps(j0, dp2, _mm256_fnmadd_ps(j0, dp1, t0)));
                let r1 = _mm256_fnmadd_ps(j1, dp3, _mm256_fnmadd_ps(j1, dp2, _mm256_fnmadd_ps(j1, dp1, t1)));
                let z0 = _mm256_mul_ps(r0, r0);
                let z1 = _mm256_mul_ps(r1, r1);

                let cc0 = _mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_fmadd_ps(c4, z0, c3), z0, c2), z0, c1), z0, c0);
                let cc1 = _mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_fmadd_ps(c4, z1, c3), z1, c2), z1, c1), z1, c0);
                let ss0 = _mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_fmadd_ps(s3, z0, s2), z0, s1), _mm256_mul_ps(z0, r0), r0);
                let ss1 = _mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_fmadd_ps(s3, z1, s2), z1, s1), _mm256_mul_ps(z1, r1), r1);

                let odd0 = _mm256_cmpeq_epi32(_mm256_and_si256(q0, one_i), one_i);
                let odd1 = _mm256_cmpeq_epi32(_mm256_and_si256(q1, one_i), one_i);
                let v0 = _mm256_blendv_ps(cc0, ss0, _mm256_castsi256_ps(odd0));
                let v1 = _mm256_blendv_ps(cc1, ss1, _mm256_castsi256_ps(odd1));
                let sg0 = _mm256_slli_epi32(_mm256_and_si256(_mm256_add_epi32(q0, one_i), two_i), 30);
                let sg1 = _mm256_slli_epi32(_mm256_and_si256(_mm256_add_epi32(q1, one_i), two_i), 30);
                (
                    _mm256_xor_ps(v0, _mm256_castsi256_ps(sg0)),
                    _mm256_xor_ps(v1, _mm256_castsi256_ps(sg1)),
                )
            } else {
                let mut tbuf = [0f32; 16];
                let mut abuf = [0f32; 16];
                _mm256_storeu_ps(tbuf.as_mut_ptr(), t0);
                _mm256_storeu_ps(tbuf.as_mut_ptr().add(8), t1);
                for k in 0..16 {
                    abuf[k] = (tbuf[k] as f64).cos() as f32;
                }
                (_mm256_loadu_ps(abuf.as_ptr()), _mm256_loadu_ps(abuf.as_ptr().add(8)))
            };

            let d0 = _mm256_fmadd_ps(a0, w2_00, _mm256_mul_ps(a1, w2_01));
            let d1 = _mm256_fmadd_ps(a0, w2_10, _mm256_mul_ps(a1, w2_11));
            let d2 = _mm256_fmadd_ps(a0, w2_20, _mm256_mul_ps(a1, w2_21));

            let s0_4 = _mm_add_ps(_mm256_castps256_ps128(d0), _mm256_extractf128_ps(d0, 1));
            let s1_4 = _mm_add_ps(_mm256_castps256_ps128(d1), _mm256_extractf128_ps(d1, 1));
            let s2_4 = _mm_add_ps(_mm256_castps256_ps128(d2), _mm256_extractf128_ps(d2, 1));

            let h01 = _mm_hadd_ps(s0_4, s1_4);
            let h2z = _mm_hadd_ps(s2_4, zero_ps);
            let sums = _mm_hadd_ps(h01, h2z); // [sum(d0), sum(d1), sum(d2), 0]
            let out4 = _mm_add_ps(sums, _mm_insert_ps::<0x30>(b2_v, _mm_set_ss(v)));
            _mm_storeu_ps(hp.add(r * ld + col_off), out4);
        }
    }
}


/// 0.8.1: encode_pbld's 16 -> O maps of g <= 8 inputs for a fixed O (the 0.8.0 builds' O = 3): e[gi][q] =
/// sum_k a[gi * hh + k] w2[gi, k, q] in frequency order, + b2, then v.
#[inline(always)]
fn pbld_map<const O: usize>(a: &[f32], w2: &[f32], b2: &[f32], vs: &[f32], g: usize, hh: usize, out: &mut [f32]) {
    let mut e = [[0f32; O]; 8];
    for k in 0..hh {
        for gi in 0..g {
            let ak = a[gi * hh + k];
            let wr: &[f32; O] = w2[(gi * hh + k) * O..(gi * hh + k + 1) * O].try_into().unwrap();
            for q in 0..O {
                e[gi][q] += ak * wr[q];
            }
        }
    }
    for gi in 0..g {
        for q in 0..O {
            out[gi * (O + 1) + q] = e[gi][q] + b2[gi * O + q];
        }
        out[gi * (O + 1) + O] = vs[gi];
    }
}

/// GELU over a row with the network's kernel: I8Kernel::Avx2 / Avx512 run the fast loop compiled for AVX2 / AVX-512F
/// (the same float64 polynomial per value, so the same answers); the exact GELU is unchanged.
#[inline]
fn gelu_rows(kernel: I8Kernel, v: &mut [f32], exact: bool) {
    #[cfg(all(target_arch = "x86_64", tfp_avx512))]
    if !exact && kernel == I8Kernel::Avx512 {
        return unsafe { crate::erf::gelu_fast_avx512_f32(v) };
    }
    #[cfg(target_arch = "x86_64")]
    if !exact && kernel == I8Kernel::Avx2 {
        if is_x86_feature_detected!("fma") {
            return unsafe { crate::erf::gelu_fast_avx2_fma(v) };
        }
        return unsafe { gelu_fast_avx2(v) };
    }
    let _ = kernel;
    gelu_slice(v, exact)
}

/// # Safety
/// The CPU must have AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn gelu_fast_avx2(v: &mut [f32]) {
    gelu_fast_slice(v)
}

/// The fast GELU loop compiled for AVX-512F (eight float64 lanes): the same float64 polynomial per value, so the same
/// answers.
/// # Safety
/// The CPU must have AVX-512F.
#[cfg(all(target_arch = "x86_64", tfp_avx512))]
#[allow(dead_code)]
#[target_feature(enable = "avx512f")]
unsafe fn gelu_fast_avx512(v: &mut [f32]) {
    gelu_fast_slice(v)
}

/// The Kronecker layer with the network's kernel: I8Kernel::Avx2 runs kron_apply's loops compiled for AVX2 (same
/// multiplies and adds in the same order, no FMA, so the same answers).
#[allow(clippy::too_many_arguments)]
fn kron_layer(kernel: I8Kernel, m: usize, r: usize, a: &[f32], bt: &[f32], bias: &[f32], x: &[f32], ld: usize, n: usize,
              y: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if kernel.avx2() {
        // SAFETY: I8Kernel::Avx2 / Avx512 are only chosen when the CPU has AVX2 (I8Kernel::detect).
        return unsafe { kron_avx2(m, r, a, bt, bias, x, ld, n, y) };
    }
    let _ = kernel;
    kron_apply(m, r, a, bt, bias, x, ld, n, y)
}

/// # Safety
/// The CPU must have AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn kron_avx2(m: usize, r: usize, a: &[f32], bt: &[f32], bias: &[f32], x: &[f32], ld: usize, n: usize, y: &mut [f32]) {
    kron_apply(m, r, a, bt, bias, x, ld, n, y)
}

/// tfp-model-v5 Kronecker layer on n rows (stride ld): y[row] = bias + sum_q A_q X B_q^T, X = x[row] as m x m
/// (row-major), each product two small m x m matrix products (m = 16, the 0.8.0 builds' shape, and m = 8 / 4 take
/// fixed-size loops the compiler unrolls and vectorises).
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn kron_apply(m: usize, r: usize, a: &[f32], bt: &[f32], bias: &[f32], x: &[f32], ld: usize, n: usize, y: &mut [f32]) {
    match m {
        16 => kron_fixed::<16>(r, a, bt, bias, x, ld, n, y),
        8 => kron_fixed::<8>(r, a, bt, bias, x, ld, n, y),
        4 => kron_fixed::<4>(r, a, bt, bias, x, ld, n, y),
        _ => kron_any(m, r, a, bt, bias, x, ld, n, y),
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn kron_fixed<const M: usize>(r: usize, a: &[f32], bt: &[f32], bias: &[f32], x: &[f32], ld: usize, n: usize, y: &mut [f32]) {
    let mm = M * M;
    for row in 0..n {
        let xr = &x[row * ld..row * ld + mm];
        let mut acc = [[0f32; M]; M];
        for q in 0..r {
            let (aq, bq) = (&a[q * mm..(q + 1) * mm], &bt[q * mm..(q + 1) * mm]);
            // t = X B_q^T: t[i][j] = sum_k X[i][k] Bt[k][j]
            let mut t = [[0f32; M]; M];
            for i in 0..M {
                let ti = &mut t[i];
                for k in 0..M {
                    let xv = xr[i * M + k];
                    let bk = &bq[k * M..k * M + M];
                    for j in 0..M {
                        ti[j] += xv * bk[j];
                    }
                }
            }
            // acc += A_q t
            for i in 0..M {
                let ai = &mut acc[i];
                for k in 0..M {
                    let av = aq[i * M + k];
                    let tk = &t[k];
                    for j in 0..M {
                        ai[j] += av * tk[j];
                    }
                }
            }
        }
        let yr = &mut y[row * ld..row * ld + mm];
        for i in 0..M {
            for j in 0..M {
                yr[i * M + j] = acc[i][j] + bias[i * M + j];
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn kron_any(m: usize, r: usize, a: &[f32], bt: &[f32], bias: &[f32], x: &[f32], ld: usize, n: usize, y: &mut [f32]) {
    let mm = m * m;
    let (mut t, mut acc) = (vec![0f32; mm], vec![0f32; mm]);
    for row in 0..n {
        let xr = &x[row * ld..row * ld + mm];
        acc.fill(0.0);
        for q in 0..r {
            let (aq, bq) = (&a[q * mm..(q + 1) * mm], &bt[q * mm..(q + 1) * mm]);
            t.fill(0.0);
            for i in 0..m { for k in 0..m { let xv = xr[i * m + k]; for j in 0..m { t[i * m + j] += xv * bq[k * m + j]; } } }
            for i in 0..m { for k in 0..m { let av = aq[i * m + k]; for j in 0..m { acc[i * m + j] += av * t[k * m + j]; } } }
        }
        let yr = &mut y[row * ld..row * ld + mm];
        for u in 0..mm {
            yr[u] = acc[u] + bias[u];
        }
    }
}

#[cfg(test)]
mod kron_tests {
    use super::*;

    /// Every Kronecker kernel (the fixed m = 16 / 8 / 4 loops and the general one) against the
    /// dense matrix W = sum_q kron(A_q, B_q) applied as an ordinary float64 matrix-vector product.
    #[test]
    fn kron_kernels_equal_the_dense_matrix() {
        for (m, r) in [(16usize, 1usize), (16, 2), (8, 3), (4, 1), (5, 2), (1, 1)] {
            let (mm, n, ld) = (m * m, 3usize, m * m + 7);
            let val = |k: usize, s: f32| ((k as f32 * 0.731 + s).sin() * 0.5) as f32;
            let a: Vec<f32> = (0..r * mm).map(|k| val(k, 1.0)).collect();
            let b: Vec<f32> = (0..r * mm).map(|k| val(k, 2.0)).collect();
            let bias: Vec<f32> = (0..mm).map(|k| val(k, 3.0)).collect();
            let x: Vec<f32> = (0..n * ld).map(|k| val(k, 4.0)).collect();
            let mut bt = vec![0f32; r * mm];
            for q in 0..r { for j in 0..m { for k in 0..m { bt[q * mm + k * m + j] = b[q * mm + j * m + k]; } } }
            let mut want = vec![0f64; n * mm];
            for row in 0..n {
                for i in 0..mm {
                    let (i1, i2) = (i / m, i % m);
                    let mut s = 0f64;
                    for j in 0..mm {
                        let (j1, j2) = (j / m, j % m);
                        let w: f64 = (0..r).map(|q| a[q * mm + i1 * m + j1] as f64 * b[q * mm + i2 * m + j2] as f64).sum();
                        s += w * x[row * ld + j] as f64;
                    }
                    want[row * mm + i] = s + bias[i] as f64;
                }
            }
            let mut y = vec![f32::NAN; n * ld];
            kron_apply(m, r, &a, &bt, &bias, &x, ld, n, &mut y);
            for row in 0..n {
                for i in 0..mm {
                    let w = want[row * mm + i];
                    assert!((y[row * ld + i] as f64 - w).abs() < 2e-5, "m {m} r {r}: {} vs {w}", y[row * ld + i]);
                }
            }
        }
    }

    #[test]
    fn kron_backward_matches_f64_finite_difference() {
        for (m, r) in [(8usize, 2usize), (4, 3), (5, 2)] {
            let mm = m * m;
            let val = |k: usize, s: f32| ((k as f32 * 0.731 + s).sin() * 0.5) as f32;
            let a: Vec<f32> = (0..r * mm).map(|k| val(k, 1.0)).collect();
            let b: Vec<f32> = (0..r * mm).map(|k| val(k, 2.0)).collect();
            let bias: Vec<f32> = (0..mm).map(|k| val(k, 3.0)).collect();
            let mut bt = vec![0f32; r * mm];
            for q in 0..r { for j in 0..m { for k in 0..m { bt[q * mm + k * m + j] = b[q * mm + j * m + k]; } } }
            let layer = Layer::Kron { m, r, a, bt, bias };
            let x: Vec<f64> = (0..mm).map(|k| (k as f64 * 0.37).cos()).collect();
            let dy: Vec<f64> = (0..mm).map(|k| (k as f64 * 0.53 + 1.0).sin()).collect();
            let mut dx = vec![0.0f64; mm];
            layer.backward_row_f64(&dy, &mut dx);
            let h = 1e-6;
            let mut yp = vec![0.0f64; mm];
            let mut ym = vec![0.0f64; mm];
            for j in 0..mm {
                let mut xp = x.clone(); xp[j] += h;
                let mut xm = x.clone(); xm[j] -= h;
                layer.forward_row_f64(&xp, &mut yp, true);
                layer.forward_row_f64(&xm, &mut ym, true);
                let lp: f64 = yp.iter().zip(&dy).map(|(a, b)| a * b).sum();
                let lm: f64 = ym.iter().zip(&dy).map(|(a, b)| a * b).sum();
                let fd = (lp - lm) / (2.0 * h);
                assert!((dx[j] - fd).abs() < 1e-8, "m={m} r={r} j={j}: dx={} fd={fd}", dx[j]);
            }
        }
    }
}
