//! Optional `PLR-DCNv2` side-committee section (`plr_dcn`, spec `tfp-plr-dcn/1`; `tfp-runtime-0.14`).
//!
//! Matches `V13_STACK_BC`'s `PLRDCNv2Net` (`PLREmbedding` + `cat_embs` + `in_proj` + parallel
//! `LowRankCrossLayer` branch + `SwiGLUBlock` deep branch + `LayerNorm`-`Linear`-`SiLU`-`Linear`
//! head), with self-contained piecewise-linear quantile preprocessing (`dcn.qt_x`, `dcn.qt_y`,
//! `dcn.med`, optional dual `signed_log1p` `dcn.sl_mu` / `dcn.sl_sd`) and per-output-row
//! symmetric INT8 weight support.

use crate::format::{Array, ArrayData};
use crate::net::Mode;
use crate::{err, Result};
use serde_json::Value as Json;
use std::collections::{BTreeMap, BTreeSet};

pub const KEY: &str = "plr_dcn";
pub const SPEC: &str = "tfp-plr-dcn/1";
pub const MAX_RUNS: usize = 16;
pub const MAX_D: usize = 1024;
pub const MAX_LAYERS: usize = 16;
pub const MAX_RANK: usize = 512;
pub const MAX_DEEP_HIDDEN: usize = 4096;
pub const MAX_FREQ: usize = 64;
pub const MAX_EMB: usize = 64;
pub const MAX_QUANTILES: usize = 4096;

/// Whether `name` is an array owned by the `plr_dcn` section (`dcn.*` or `dcn<r>.*`).
pub fn is_plr_dcn_array(name: &str) -> bool {
    let Some((prefix, rest)) = name.split_once('.') else {
        return false;
    };
    if rest.is_empty() {
        return false;
    }
    if prefix == "dcn" {
        return matches!(rest, "med" | "qt_x" | "qt_y" | "sl_mu" | "sl_sd");
    }
    prefix
        .strip_prefix("dcn")
        .map_or(false, |d| !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit()))
}

fn req(ok: bool, msg: impl AsRef<str>) -> Result<()> {
    if ok {
        Ok(())
    } else {
        Err(err(format!("plr_dcn: {}", msg.as_ref())))
    }
}

fn u_in(v: Option<&Json>, lo: usize, hi: usize, what: &str) -> Result<usize> {
    let x = v
        .and_then(|x| x.as_u64())
        .and_then(|x| usize::try_from(x).ok())
        .filter(|&x| (lo..=hi).contains(&x))
        .ok_or_else(|| err(format!("plr_dcn: {what} must be an integer in {lo}..={hi}")))?;
    Ok(x)
}

fn idx_list(v: Option<&Json>, max_idx: usize, what: &str) -> Result<Vec<usize>> {
    let arr = v
        .and_then(|x| x.as_array())
        .ok_or_else(|| err(format!("plr_dcn: {what} must be a list")))?;
    let mut out = Vec::with_capacity(arr.len());
    for x in arr {
        let i = x
            .as_u64()
            .and_then(|u| usize::try_from(u).ok())
            .filter(|&i| i < max_idx)
            .ok_or_else(|| err(format!("plr_dcn: {what} index out of range")))?;
        out.push(i);
    }
    Ok(out)
}

fn f32_vec(arrays: &BTreeMap<String, Array>, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
    let a = arrays
        .get(name)
        .ok_or_else(|| err(format!("plr_dcn: missing array {name}")))?;
    req(a.shape == shape, format!("{name}: shape {:?}, expected {shape:?}", a.shape))?;
    let ArrayData::F32(v) = &a.data else {
        return Err(err(format!("plr_dcn: {name} must be float32")));
    };
    req(v.iter().all(|x| x.is_finite()), format!("{name}: non-finite values"))?;
    Ok(v.clone())
}

/// 2D weight matrix (`[rows, cols]`), stored compactly as INT8 + per-row scales when quantized
/// under `Mode::Int8Computed`, or as `f32` otherwise.
#[derive(Clone)]
enum Mat {
    F32 {
        rows: usize,
        cols: usize,
        w: Vec<f32>,
    },
    I8 {
        rows: usize,
        cols: usize,
        w: Vec<i8>,
        scale: Vec<f32>,
    },
}

impl Mat {
    fn from_array(
        arrays: &BTreeMap<String, Array>,
        name: &str,
        rows: usize,
        cols: usize,
        mode: Mode,
    ) -> Result<Self> {
        let a = arrays
            .get(name)
            .ok_or_else(|| err(format!("plr_dcn: missing array {name}")))?;
        req(
            a.shape == [rows, cols],
            format!("{name}: shape {:?}, expected [{rows}, {cols}]", a.shape),
        )?;
        match (&a.data, mode) {
            (ArrayData::F32(v), _) => {
                req(v.iter().all(|x| x.is_finite()), format!("{name}: non-finite values"))?;
                Ok(Mat::F32 { rows, cols, w: v.clone() })
            }
            (ArrayData::I8 { q, scale }, Mode::Int8Computed) => {
                req(scale.len() == rows && scale.iter().all(|s| s.is_finite() && *s >= 0.0), format!("{name}: invalid int8 scales"))?;
                Ok(Mat::I8 { rows, cols, w: q.clone(), scale: scale.clone() })
            }
            (ArrayData::I8 { .. }, _) => {
                let v = a.to_f32()?;
                req(v.iter().all(|x| x.is_finite()), format!("{name}: non-finite values"))?;
                Ok(Mat::F32 { rows, cols, w: v })
            }
            (ArrayData::I32(_) | ArrayData::U4 { .. } | ArrayData::U8(_), _) => {
                Err(err(format!("plr_dcn: {name} must be float32 or int8")))
            }
        }
    }

    fn weight_bytes(&self) -> usize {
        match self {
            Mat::F32 { w, .. } => w.len() * 4,
            Mat::I8 { w, scale, .. } => w.len() + scale.len() * 4,
        }
    }

    #[inline]
    fn row_dot(&self, row: usize, x: &[f32]) -> f32 {
        match self {
            Mat::F32 { cols, w, .. } => {
                let r = &w[row * cols..(row + 1) * cols];
                let mut acc = 0.0f32;
                for (&wi, &xi) in r.iter().zip(x) {
                    acc += wi * xi;
                }
                acc
            }
            Mat::I8 { cols, w, scale, .. } => {
                let r = &w[row * cols..(row + 1) * cols];
                let mut acc = 0.0f32;
                for (&wi, &xi) in r.iter().zip(x) {
                    acc += (wi as f32) * xi;
                }
                acc * scale[row]
            }
        }
    }

    #[inline]
    fn matvec(&self, x: &[f32], bias: Option<&[f32]>, out: &mut [f32]) {
        let rows = match self {
            Mat::F32 { rows, .. } | Mat::I8 { rows, .. } => *rows,
        };
        debug_assert_eq!(out.len(), rows);
        match bias {
            Some(b) => {
                for i in 0..rows {
                    out[i] = self.row_dot(i, x) + b[i];
                }
            }
            None => {
                for i in 0..rows {
                    out[i] = self.row_dot(i, x);
                }
            }
        }
    }
}

struct LayerNorm {
    w: Vec<f32>,
    b: Vec<f32>,
}

impl LayerNorm {
    fn from_arrays(arrays: &BTreeMap<String, Array>, prefix: &str, d: usize) -> Result<Self> {
        let w = f32_vec(arrays, &format!("{prefix}.weight"), &[d])?;
        let b = f32_vec(arrays, &format!("{prefix}.bias"), &[d])?;
        Ok(Self { w, b })
    }

    fn weight_bytes(&self) -> usize {
        (self.w.len() + self.b.len()) * 4
    }

    #[inline]
    fn apply(&self, x: &[f32], out: &mut [f32]) {
        let n = x.len();
        debug_assert_eq!(n, self.w.len());
        debug_assert_eq!(n, out.len());
        let mut sum = 0.0f64;
        for &v in x {
            sum += v as f64;
        }
        let mean = sum / (n as f64);
        let mut vsum = 0.0f64;
        for &v in x {
            let d = (v as f64) - mean;
            vsum += d * d;
        }
        let inv = 1.0 / ((vsum / (n as f64)) + 1e-5).sqrt();
        for i in 0..n {
            out[i] = (((x[i] as f64) - mean) * inv) as f32 * self.w[i] + self.b[i];
        }
    }
}

struct PlrLayer {
    n_num: usize,
    n_freq: usize,
    d_emb: usize,
    /// `[n_num, n_freq]` pre-multiplied by `2 * pi`.
    freq_2pi: Vec<f32>,
    /// `[n_num * d_emb, 1 + 2 * n_freq]`
    w: Mat,
    /// `[n_num * d_emb]`
    b: Vec<f32>,
}

struct CatEmb {
    rows: usize,
    dim: usize,
    w: Vec<f32>,
}

struct CrossLayer {
    norm: LayerNorm,
    u: Mat,
    v: Mat,
    v_bias: Vec<f32>,
}

struct DeepBlock {
    norm: LayerNorm,
    w_gv: Mat,
    b_gv: Vec<f32>,
    w_out: Mat,
    b_out: Vec<f32>,
}

struct DcnNet {
    plr: Option<PlrLayer>,
    cat_embs: Vec<CatEmb>,
    in_w: Mat,
    in_b: Vec<f32>,
    in_norm: LayerNorm,
    cross: Vec<CrossLayer>,
    deep: Vec<DeepBlock>,
    head_norm: LayerNorm,
    head_w1: Mat,
    head_b1: Vec<f32>,
    head_w2: Mat,
    head_b2: Vec<f32>,
}

impl DcnNet {
    fn weight_bytes(&self) -> usize {
        let mut n = self.in_w.weight_bytes()
            + self.in_b.len() * 4
            + self.in_norm.weight_bytes()
            + self.head_norm.weight_bytes()
            + self.head_w1.weight_bytes()
            + self.head_b1.len() * 4
            + self.head_w2.weight_bytes()
            + self.head_b2.len() * 4;
        if let Some(p) = &self.plr {
            n += (p.freq_2pi.len() + p.b.len()) * 4 + p.w.weight_bytes();
        }
        for c in &self.cat_embs {
            n += c.w.len() * 4;
        }
        for cl in &self.cross {
            n += cl.norm.weight_bytes() + cl.u.weight_bytes() + cl.v.weight_bytes() + cl.v_bias.len() * 4;
        }
        for dl in &self.deep {
            n += dl.norm.weight_bytes()
                + dl.w_gv.weight_bytes()
                + dl.b_gv.len() * 4
                + dl.w_out.weight_bytes()
                + dl.b_out.len() * 4;
        }
        n
    }
}

/// Reusable scratch buffers for `PlrDcn::eval_row` / `blend_block` (zero heap allocation on hot path).
pub struct PlrDcnScratch {
    xn: Vec<f32>,
    plr_feat: Vec<f32>,
    h_in: Vec<f32>,
    x0: Vec<f32>,
    xc: Vec<f32>,
    xd: Vec<f32>,
    norm_buf: Vec<f32>,
    u_buf: Vec<f32>,
    v_buf: Vec<f32>,
    gv_buf: Vec<f32>,
    gated_buf: Vec<f32>,
    cat_buf: Vec<f32>,
    cat_norm: Vec<f32>,
    head_h: Vec<f32>,
    z_run: Vec<f32>,
    z_acc: Vec<f32>,
}

/// Validated `tfp-plr-dcn/1` side-committee section.
pub struct PlrDcn {
    pub d: usize,
    pub out_dim: usize,
    pub dual_signed_log: bool,
    pub w_main: f64,
    pub w_dcn: f64,
    cont_indices: Vec<usize>,
    bin_indices: Vec<usize>,
    cat_indices: Vec<usize>,
    med: Vec<f32>,
    /// `[n_cont * n_q]` row-major sorted quantile knots.
    qt_x: Vec<f32>,
    qt_y: Vec<f32>,
    sl_mu: Vec<f32>,
    sl_sd: Vec<f32>,
    in_d: usize,
    n_num: usize,
    n_freq: usize,
    cross_rank: usize,
    deep_hidden: usize,
    nets: Vec<DcnNet>,
}

#[inline]
fn silu(x: f32) -> f32 {
    if x < -88.0 {
        0.0
    } else {
        x / (1.0 + (-x).exp())
    }
}

#[inline]
fn interp_clamped(v: f32, xs: &[f32], ys: &[f32]) -> f32 {
    let q = xs.len();
    if v <= xs[0] {
        return ys[0].clamp(-5.0, 5.0);
    }
    if v >= xs[q - 1] {
        return ys[q - 1].clamp(-5.0, 5.0);
    }
    let hi = xs.partition_point(|&t| t <= v);
    let lo = hi - 1;
    let dx = xs[hi] - xs[lo];
    let y = if dx <= 0.0 {
        ys[lo]
    } else {
        ys[lo] + ((v - xs[lo]) / dx) * (ys[hi] - ys[lo])
    };
    y.clamp(-5.0, 5.0)
}

/// Exact array names expected for a validated `manifest["plr_dcn"]` block (used by both `PlrDcn` and `serving.rs`).
pub fn expected_array_names(m: &Json) -> Result<BTreeSet<String>> {
    let s = m
        .get(KEY)
        .and_then(|v| v.as_object())
        .ok_or_else(|| err("plr_dcn: section must be an object"))?;
    req(s.get("spec").and_then(|v| v.as_str()) == Some(SPEC), format!("spec must be {SPEC:?}"))?;
    let runs = u_in(s.get("runs"), 1, MAX_RUNS, "runs")?;
    let n_cross = u_in(s.get("n_cross"), 0, MAX_LAYERS, "n_cross")?;
    let n_deep = u_in(s.get("n_deep"), 0, MAX_LAYERS, "n_deep")?;
    let dual_sl = s
        .get("dual_signed_log")
        .and_then(|v| v.as_bool())
        .ok_or_else(|| err("plr_dcn: dual_signed_log must be boolean"))?;
    let n_cont = s
        .get("cont_indices")
        .and_then(|v| v.as_array())
        .ok_or_else(|| err("plr_dcn: cont_indices must be a list"))?
        .len();
    let n_cats = s
        .get("cat_indices")
        .and_then(|v| v.as_array())
        .ok_or_else(|| err("plr_dcn: cat_indices must be a list"))?
        .len();

    let mut names = BTreeSet::new();
    if n_cont > 0 {
        names.insert("dcn.med".to_string());
        names.insert("dcn.qt_x".to_string());
        names.insert("dcn.qt_y".to_string());
        if dual_sl {
            names.insert("dcn.sl_mu".to_string());
            names.insert("dcn.sl_sd".to_string());
        }
    }
    for r in 0..runs {
        if n_cont > 0 {
            names.insert(format!("dcn{r}.plr.freq"));
            names.insert(format!("dcn{r}.plr.W"));
            names.insert(format!("dcn{r}.plr.b"));
        }
        for j in 0..n_cats {
            names.insert(format!("dcn{r}.cat{j}.weight"));
        }
        for suffix in [
            "in_proj.weight",
            "in_proj.bias",
            "in_norm.weight",
            "in_norm.bias",
            "head.norm.weight",
            "head.norm.bias",
            "head.w1.weight",
            "head.w1.bias",
            "head.w2.weight",
            "head.w2.bias",
        ] {
            names.insert(format!("dcn{r}.{suffix}"));
        }
        for i in 0..n_cross {
            for suffix in ["norm.weight", "norm.bias", "u.weight", "v.weight", "v.bias"] {
                names.insert(format!("dcn{r}.cross{i}.{suffix}"));
            }
        }
        for i in 0..n_deep {
            for suffix in [
                "norm.weight",
                "norm.bias",
                "w_gv.weight",
                "w_gv.bias",
                "w_out.weight",
                "w_out.bias",
            ] {
                names.insert(format!("dcn{r}.deep{i}.{suffix}"));
            }
        }
    }
    Ok(names)
}

impl PlrDcn {
    pub fn from_model(
        m: &Json,
        prep_width: usize,
        model_n_out: usize,
        arrays: &BTreeMap<String, Array>,
        mode: Mode,
    ) -> Result<Option<Self>> {
        let Some(sv) = m.get(KEY) else {
            req(arrays.is_empty(), "dcn.* arrays without manifest.plr_dcn section")?;
            return Ok(None);
        };
        req(
            m.get("format").and_then(|v| v.as_str()) == Some(crate::FORMAT_V5),
            "plr_dcn needs format tfp-model-v5",
        )?;
        let s = sv
            .as_object()
            .ok_or_else(|| err("plr_dcn: section must be an object"))?;
        let allowed = [
            "spec",
            "runs",
            "d",
            "n_cross",
            "cross_rank",
            "n_deep",
            "deep_hidden",
            "n_freq",
            "d_emb",
            "out_dim",
            "dual_signed_log",
            "cont_indices",
            "bin_indices",
            "cat_indices",
            "cat_cards",
            "cat_dims",
            "blend",
        ];
        req(
            s.keys().all(|k| allowed.contains(&k.as_str())) && s.len() == allowed.len(),
            "unexpected or missing keys in plr_dcn section",
        )?;
        req(s["spec"].as_str() == Some(SPEC), format!("spec must be {SPEC:?}"))?;

        let runs = u_in(s.get("runs"), 1, MAX_RUNS, "runs")?;
        let d = u_in(s.get("d"), 1, MAX_D, "d")?;
        let n_cross = u_in(s.get("n_cross"), 0, MAX_LAYERS, "n_cross")?;
        let cross_rank = if n_cross > 0 {
            u_in(s.get("cross_rank"), 1, MAX_RANK, "cross_rank")?
        } else {
            u_in(s.get("cross_rank"), 0, MAX_RANK, "cross_rank")?
        };
        let n_deep = u_in(s.get("n_deep"), 0, MAX_LAYERS, "n_deep")?;
        let deep_hidden = if n_deep > 0 {
            u_in(s.get("deep_hidden"), 1, MAX_DEEP_HIDDEN, "deep_hidden")?
        } else {
            u_in(s.get("deep_hidden"), 0, MAX_DEEP_HIDDEN, "deep_hidden")?
        };
        let out_dim = u_in(s.get("out_dim"), 1, model_n_out, "out_dim")?;
        let dual_signed_log = s["dual_signed_log"]
            .as_bool()
            .ok_or_else(|| err("plr_dcn: dual_signed_log must be boolean"))?;

        let cont_indices = idx_list(s.get("cont_indices"), prep_width, "cont_indices")?;
        let bin_indices = idx_list(s.get("bin_indices"), prep_width, "bin_indices")?;
        let cat_indices = idx_list(s.get("cat_indices"), prep_width, "cat_indices")?;
        let cat_cards = s["cat_cards"]
            .as_array()
            .filter(|a| a.len() == cat_indices.len())
            .ok_or_else(|| err("plr_dcn: cat_cards must match cat_indices length"))?
            .iter()
            .map(|x| u_in(Some(x), 1, 65535, "cat_cards"))
            .collect::<Result<Vec<_>>>()?;
        let cat_dims = s["cat_dims"]
            .as_array()
            .filter(|a| a.len() == cat_indices.len())
            .ok_or_else(|| err("plr_dcn: cat_dims must match cat_indices length"))?
            .iter()
            .map(|x| u_in(Some(x), 1, 128, "cat_dims"))
            .collect::<Result<Vec<_>>>()?;

        let n_cont = cont_indices.len();
        let n_num = if dual_signed_log { n_cont * 2 } else { n_cont };
        let (n_freq, d_emb) = if n_num > 0 {
            (
                u_in(s.get("n_freq"), 1, MAX_FREQ, "n_freq")?,
                u_in(s.get("d_emb"), 1, MAX_EMB, "d_emb")?,
            )
        } else {
            (
                u_in(s.get("n_freq"), 0, MAX_FREQ, "n_freq")?,
                u_in(s.get("d_emb"), 0, MAX_EMB, "d_emb")?,
            )
        };
        let in_d = n_num * d_emb + bin_indices.len() + cat_dims.iter().sum::<usize>();
        req(in_d > 0 && in_d <= crate::format::MAX_DIM, "in_d must be in 1..=65536")?;

        let blend = s["blend"]
            .as_object()
            .filter(|b| b.len() == 2)
            .ok_or_else(|| err("plr_dcn: blend must be {w_main, w_dcn}"))?;
        let w_main = blend
            .get("w_main")
            .filter(|v| v.is_number())
            .and_then(|v| v.as_f64())
            .filter(|v| v.is_finite())
            .ok_or_else(|| err("plr_dcn: invalid blend.w_main"))?;
        let w_dcn = blend
            .get("w_dcn")
            .filter(|v| v.is_number())
            .and_then(|v| v.as_f64())
            .filter(|v| v.is_finite())
            .ok_or_else(|| err("plr_dcn: invalid blend.w_dcn"))?;

        let want = expected_array_names(m)?;
        let got: BTreeSet<String> = arrays.keys().cloned().collect();
        req(got == want, "plr_dcn array inventory disagrees with manifest")?;

        let (med, qt_x, qt_y, sl_mu, sl_sd) = if n_cont > 0 {
            let med = f32_vec(arrays, "dcn.med", &[n_cont])?;
            let qy_arr = arrays
                .get("dcn.qt_y")
                .ok_or_else(|| err("plr_dcn: missing dcn.qt_y"))?;
            req(
                qy_arr.shape.len() == 1 && (2..=MAX_QUANTILES).contains(&qy_arr.shape[0]),
                "dcn.qt_y must be 1D with 2..=4096 quantiles",
            )?;
            let n_q = qy_arr.shape[0];
            let qt_y = f32_vec(arrays, "dcn.qt_y", &[n_q])?;
            let qt_x = f32_vec(arrays, "dcn.qt_x", &[n_cont, n_q])?;
            for c in 0..n_cont {
                let row = &qt_x[c * n_q..(c + 1) * n_q];
                req(
                    row.windows(2).all(|w| w[0] <= w[1]),
                    "dcn.qt_x rows must be non-decreasing",
                )?;
            }
            let (sl_mu, sl_sd) = if dual_signed_log {
                let mu = f32_vec(arrays, "dcn.sl_mu", &[n_cont])?;
                let sd = f32_vec(arrays, "dcn.sl_sd", &[n_cont])?;
                req(sd.iter().all(|&x| x > 0.0), "dcn.sl_sd must be strictly positive")?;
                (mu, sd)
            } else {
                (Vec::new(), Vec::new())
            };
            (med, qt_x, qt_y, sl_mu, sl_sd)
        } else {
            (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new())
        };

        let mut nets = Vec::with_capacity(runs);
        for r in 0..runs {
            let plr = if n_num > 0 {
                let mut freq = f32_vec(arrays, &format!("dcn{r}.plr.freq"), &[n_num, n_freq])?;
                let two_pi = 2.0f32 * std::f32::consts::PI;
                for v in &mut freq {
                    *v *= two_pi;
                }
                let w = Mat::from_array(
                    arrays,
                    &format!("dcn{r}.plr.W"),
                    n_num * d_emb,
                    1 + 2 * n_freq,
                    mode,
                )?;
                let b = f32_vec(arrays, &format!("dcn{r}.plr.b"), &[n_num * d_emb])?;
                Some(PlrLayer { n_num, n_freq, d_emb, freq_2pi: freq, w, b })
            } else {
                None
            };
            let mut cat_embs = Vec::with_capacity(cat_indices.len());
            for (j, (&card, &dim)) in cat_cards.iter().zip(&cat_dims).enumerate() {
                let rows = card + 1;
                let w = f32_vec(arrays, &format!("dcn{r}.cat{j}.weight"), &[rows, dim])?;
                cat_embs.push(CatEmb { rows, dim, w });
            }
            let in_w = Mat::from_array(arrays, &format!("dcn{r}.in_proj.weight"), d, in_d, mode)?;
            let in_b = f32_vec(arrays, &format!("dcn{r}.in_proj.bias"), &[d])?;
            let in_norm = LayerNorm::from_arrays(arrays, &format!("dcn{r}.in_norm"), d)?;
            let mut cross = Vec::with_capacity(n_cross);
            for i in 0..n_cross {
                let norm = LayerNorm::from_arrays(arrays, &format!("dcn{r}.cross{i}.norm"), d)?;
                let u = Mat::from_array(arrays, &format!("dcn{r}.cross{i}.u.weight"), cross_rank, d, mode)?;
                let v = Mat::from_array(arrays, &format!("dcn{r}.cross{i}.v.weight"), d, cross_rank, mode)?;
                let v_bias = f32_vec(arrays, &format!("dcn{r}.cross{i}.v.bias"), &[d])?;
                cross.push(CrossLayer { norm, u, v, v_bias });
            }
            let mut deep = Vec::with_capacity(n_deep);
            for i in 0..n_deep {
                let norm = LayerNorm::from_arrays(arrays, &format!("dcn{r}.deep{i}.norm"), d)?;
                let w_gv = Mat::from_array(
                    arrays,
                    &format!("dcn{r}.deep{i}.w_gv.weight"),
                    2 * deep_hidden,
                    d,
                    mode,
                )?;
                let b_gv = f32_vec(arrays, &format!("dcn{r}.deep{i}.w_gv.bias"), &[2 * deep_hidden])?;
                let w_out = Mat::from_array(
                    arrays,
                    &format!("dcn{r}.deep{i}.w_out.weight"),
                    d,
                    deep_hidden,
                    mode,
                )?;
                let b_out = f32_vec(arrays, &format!("dcn{r}.deep{i}.w_out.bias"), &[d])?;
                deep.push(DeepBlock { norm, w_gv, b_gv, w_out, b_out });
            }
            let head_norm = LayerNorm::from_arrays(arrays, &format!("dcn{r}.head.norm"), 2 * d)?;
            let head_w1 = Mat::from_array(arrays, &format!("dcn{r}.head.w1.weight"), d, 2 * d, mode)?;
            let head_b1 = f32_vec(arrays, &format!("dcn{r}.head.w1.bias"), &[d])?;
            let head_w2 = Mat::from_array(arrays, &format!("dcn{r}.head.w2.weight"), out_dim, d, mode)?;
            let head_b2 = f32_vec(arrays, &format!("dcn{r}.head.w2.bias"), &[out_dim])?;
            nets.push(DcnNet {
                plr,
                cat_embs,
                in_w,
                in_b,
                in_norm,
                cross,
                deep,
                head_norm,
                head_w1,
                head_b1,
                head_w2,
                head_b2,
            });
        }

        Ok(Some(Self {
            d,
            out_dim,
            dual_signed_log,
            w_main,
            w_dcn,
            cont_indices,
            bin_indices,
            cat_indices,
            med,
            qt_x,
            qt_y,
            sl_mu,
            sl_sd,
            in_d,
            n_num,
            n_freq,
            cross_rank,
            deep_hidden,
            nets,
        }))
    }

    pub fn weight_bytes(&self) -> usize {
        let prep = (self.med.len() + self.qt_x.len() + self.qt_y.len() + self.sl_mu.len() + self.sl_sd.len()) * 4;
        prep + self.nets.iter().map(DcnNet::weight_bytes).sum::<usize>()
    }

    pub fn scratch(&self) -> PlrDcnScratch {
        PlrDcnScratch {
            xn: vec![0.0; self.n_num],
            plr_feat: vec![0.0; if self.n_num > 0 { 1 + 2 * self.n_freq } else { 0 }],
            h_in: vec![0.0; self.in_d],
            x0: vec![0.0; self.d],
            xc: vec![0.0; self.d],
            xd: vec![0.0; self.d],
            norm_buf: vec![0.0; self.d],
            u_buf: vec![0.0; self.cross_rank],
            v_buf: vec![0.0; self.d],
            gv_buf: vec![0.0; 2 * self.deep_hidden],
            gated_buf: vec![0.0; self.deep_hidden],
            cat_buf: vec![0.0; 2 * self.d],
            cat_norm: vec![0.0; 2 * self.d],
            head_h: vec![0.0; self.d],
            z_run: vec![0.0; self.out_dim],
            z_acc: vec![0.0; self.out_dim],
        }
    }

    /// Evaluate the `PLR-DCNv2` ensemble on one prepared row `x` and blend into `logits[0..out_dim]`.
    pub fn blend_row(
        &self,
        x: &[f32],
        temperature: Option<f32>,
        s: &mut PlrDcnScratch,
        logits: &mut [f32],
    ) {
        let n_cont = self.cont_indices.len();
        if n_cont > 0 {
            let n_q = self.qt_y.len();
            for (c, &ci) in self.cont_indices.iter().enumerate() {
                let raw = x[ci];
                let v = if raw.is_finite() { raw } else { self.med[c] };
                let row_x = &self.qt_x[c * n_q..(c + 1) * n_q];
                s.xn[c] = interp_clamped(v, row_x, &self.qt_y);
                if self.dual_signed_log {
                    let sl = if v == 0.0 { 0.0 } else { v.signum() * v.abs().ln_1p() };
                    s.xn[n_cont + c] = ((sl - self.sl_mu[c]) / self.sl_sd[c]).clamp(-6.0, 6.0);
                }
            }
        }

        s.z_acc.fill(0.0);
        for net in &self.nets {
            let mut pos = 0usize;
            if let Some(plr) = &net.plr {
                for f in 0..plr.n_num {
                    let xf = s.xn[f];
                    s.plr_feat[0] = xf;
                    let f_off = f * plr.n_freq;
                    for k in 0..plr.n_freq {
                        let ang = xf * plr.freq_2pi[f_off + k];
                        s.plr_feat[1 + k] = ang.sin();
                        s.plr_feat[1 + plr.n_freq + k] = ang.cos();
                    }
                    let row_base = f * plr.d_emb;
                    for m in 0..plr.d_emb {
                        let r = row_base + m;
                        s.h_in[pos] = silu(plr.w.row_dot(r, &s.plr_feat) + plr.b[r]);
                        pos += 1;
                    }
                }
            }
            for &bi in &self.bin_indices {
                let v = x[bi];
                s.h_in[pos] = (if v.is_finite() { v } else { 0.0 }) - 0.5;
                pos += 1;
            }
            for (j, &ci) in self.cat_indices.iter().enumerate() {
                let emb = &net.cat_embs[j];
                let raw = x[ci];
                let code = if raw.is_finite() && raw >= 0.0 {
                    raw.round() as usize
                } else {
                    0
                };
                let idx = if code < emb.rows { code } else { 0 };
                let src = &emb.w[idx * emb.dim..(idx + 1) * emb.dim];
                s.h_in[pos..pos + emb.dim].copy_from_slice(src);
                pos += emb.dim;
            }
            debug_assert_eq!(pos, self.in_d);

            // in_proj: Linear -> LayerNorm
            net.in_w.matvec(&s.h_in, Some(&net.in_b), &mut s.norm_buf);
            net.in_norm.apply(&s.norm_buf, &mut s.x0);

            // Parallel Cross branch
            s.xc.copy_from_slice(&s.x0);
            for cl in &net.cross {
                cl.norm.apply(&s.xc, &mut s.norm_buf);
                cl.u.matvec(&s.norm_buf, None, &mut s.u_buf);
                for v in &mut s.u_buf {
                    *v = silu(*v);
                }
                cl.v.matvec(&s.u_buf, Some(&cl.v_bias), &mut s.v_buf);
                for j in 0..self.d {
                    s.xc[j] += s.x0[j] * s.v_buf[j];
                }
            }

            // Parallel Deep SwiGLU branch
            for j in 0..self.d {
                s.xd[j] = silu(s.x0[j]);
            }
            for dl in &net.deep {
                dl.norm.apply(&s.xd, &mut s.norm_buf);
                dl.w_gv.matvec(&s.norm_buf, Some(&dl.b_gv), &mut s.gv_buf);
                let h = self.deep_hidden;
                for m in 0..h {
                    s.gated_buf[m] = silu(s.gv_buf[m]) * s.gv_buf[h + m];
                }
                dl.w_out.matvec(&s.gated_buf, Some(&dl.b_out), &mut s.v_buf);
                for j in 0..self.d {
                    s.xd[j] += s.v_buf[j];
                }
            }

            // Head: LayerNorm(concat[xc, xd]) -> Linear1 -> SiLU -> Linear2
            s.cat_buf[..self.d].copy_from_slice(&s.xc);
            s.cat_buf[self.d..].copy_from_slice(&s.xd);
            net.head_norm.apply(&s.cat_buf, &mut s.cat_norm);
            net.head_w1.matvec(&s.cat_norm, Some(&net.head_b1), &mut s.head_h);
            for v in &mut s.head_h {
                *v = silu(*v);
            }
            net.head_w2.matvec(&s.head_h, Some(&net.head_b2), &mut s.z_run);
            for c in 0..self.out_dim {
                s.z_acc[c] += s.z_run[c];
            }
        }

        let inv_runs = 1.0f64 / (self.nets.len() as f64);
        let t = temperature.map_or(1.0f64, |v| v as f64);
        for c in 0..self.out_dim {
            let z_main = (logits[c] as f64) / t;
            let z_dcn = (s.z_acc[c] as f64) * inv_runs;
            logits[c] = ((self.w_main * z_main + self.w_dcn * z_dcn) * t) as f32;
        }
    }

    pub fn blend_block(
        &self,
        x_block: &[f32],
        w: usize,
        b: usize,
        n_out: usize,
        temperature: Option<f32>,
        s: &mut PlrDcnScratch,
        logits: &mut [f32],
    ) {
        for i in 0..b {
            self.blend_row(
                &x_block[i * w..(i + 1) * w],
                temperature,
                s,
                &mut logits[i * n_out..(i + 1) * n_out],
            );
        }
    }
}
