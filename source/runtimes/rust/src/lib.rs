//! tfp-rt: the table fast path runtime. Loads a .tfpb model (runtimes/quant/FORMAT.md) and answers raw rows exactly
//! as tfp/predict.py does (column kinds, categorical levels, number texts, dates, derived features, median fill and
//! missing indicators, spline + table encoding, exact-erf GELU MLP, temperature, class probabilities or mean /
//! median / nine quantiles), in one of four modes (see `Mode`). Manifest formats tfp-model-v1, tfp-model-v1-fe,
//! tfp-model-v2 (0.3.0: the task types ordinal, count, multilabel and ranking, and range80; see `Task`, `Output`) and
//! tfp-model-v3 (0.4.0: several networks in one file, their outputs averaged in float32 before the answers) and
//! tfp-model-v3.1 (0.4.4: v3 with each network's first layer folded into the input encoder; tfp/fold.py), tfp-model-v4
//! (0.7.0: embedding columns) and tfp-model-v5 (0.8.0: per-network layouts with Kronecker-factored hidden layers and the
//! periodic number encoding; a v5 file without the encoding or embedding columns may be folded, `layer1`).
//! A v5 file may also carry the optional rate-trees section (`rate_trees`, module `rate_trees`), blended into its
//! answers by `Model::predict` / `Model::answer_rate`, and a binary v5 file the optional pattern sections
//! (`rate_patterns`, module `rate_patterns`), applied after them by `Model::predict` / `Model::answer_sections`.
//! A regression v5 file may instead carry the optional linear base (`linear_base`, module `linear_base`): its
//! networks answer the target minus a linear function of raw number columns, added back by `Model::predict` /
//! `Model::answer_base` (every other `answer*` refuses such a file: without the base it would return the difference).
//!
//! ```no_run
//! use tfp_rt::{Model, Mode, Threads};
//! let m = Model::load("model.tfpb", Mode::F32).unwrap();
//! let rows = tfp_rt::csv::records(&std::fs::read_to_string("rows.csv").unwrap());
//! let out = m.predict(&rows, Threads::All).unwrap();
//! ```

pub mod bpe;
pub mod csv;
pub mod dates;
pub mod erf;
pub mod fastcos;
pub mod fe;
pub mod format;
/// 0.4.4: integer-only files (`tfpb-int-v1`, `the .tfpb exporter --int-only`): `intonly::IntModel`.
pub mod intonly;
pub mod kernels;
/// The optional linear-base section (`linear_base`, `tfp-linear-base/1`) of a regression file: a float64 linear
/// function of raw number columns, added to the mean and to every quantile.
pub mod linear_base;
pub mod native_text;
pub mod net;
pub mod plr_dcn;
pub mod prep;
/// The optional rate-trees section (`rate_trees`, `tfp-rate-trees/1`): count tables and symmetric trees blended with the
/// file's answer.
pub mod rate_trees;
/// The optional leaf-wise trees section (`leaf_trees`, `tfp-leaf-trees/1`): uneven LightGBM-style trees over the file's
/// own columns, blended as the rate trees are (a file carries at most one of the two).
pub mod leaf_trees;
/// The optional pattern sections (`rate_patterns`, key kind `pattern` of `tfp-rate-trees/1`): hashed count tables over
/// column sets, with trees or a mean of smoothed rates, moving a binary file's logit after the rate trees.
pub mod rate_patterns;
pub mod text;
pub mod text_enc;
pub mod text_v1;
pub mod vector_v1;
pub mod vector_field;
pub use vector_field::{VectorCell, VectorRecords};

pub use net::Mode;
pub use prep::{Plan, Records, RowSource};
pub use text::{Cell, Value};

#[cfg(feature = "parallel")]
use rayon::prelude::*;
use serde_json::Value as Json;
use std::fmt;

#[derive(Debug, Clone)]
pub struct Error(pub String);
impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for Error {}
pub type Result<T> = std::result::Result<T, Error>;
pub fn err(s: impl Into<String>) -> Error {
    Error(s.into())
}

/// Maximum number of numeric target heads for `Task::MultiRegression` (`tfp-runtime-0.17`).
pub const MAX_MULTI_REGRESSION_TARGETS: usize = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Task {
    Binary,
    Multiclass,
    Regression,
    /// Ordered classes: a multiclass head plus the expected grade and the nearest grade (tfp-model-v2).
    Ordinal,
    /// Whole numbers >= 0: the regression head, clamped at 0, whole-number ranges and p_zero (tfp-model-v2).
    Count,
    /// Several yes/no answers: one sigmoid output per label, one optional temperature each (tfp-model-v2).
    Multilabel,
    /// A score per row, ranked within the row's group (the regression layout's first output) (tfp-model-v2).
    Ranking,
    /// Coupled multi-target numeric regression (`2 <= K <= 16` heads, per-head normalization/transforms) (tfp-runtime-0.17).
    MultiRegression,
}

impl Task {
    /// Canonical lowercase snake_case task identifier matching manifest & serving contracts.
    pub fn as_str(self) -> &'static str {
        match self {
            Task::Binary => "binary",
            Task::Multiclass => "multiclass",
            Task::Regression => "regression",
            Task::Ordinal => "ordinal",
            Task::Count => "count",
            Task::Multilabel => "multilabel",
            Task::Ranking => "ranking",
            Task::MultiRegression => "multi_regression",
        }
    }
    /// Softmax over classes (binary, multiclass, ordinal).
    pub fn is_class(self) -> bool {
        matches!(self, Task::Binary | Task::Multiclass | Task::Ordinal)
    }
    /// The regression layout: mean + nine quantiles (regression, count, ranking).
    pub fn is_number(self) -> bool {
        matches!(self, Task::Regression | Task::Count | Task::Ranking)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Point {
    Mean,
    Median,
}

/// Scalar output target for analytical input gradients (`Model::grad_row`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GradTarget {
    /// Task default: `prediction` (regression/count), `score` (ranking), positive-class probability (binary),
    /// predicted-class probability (multiclass), `expected_grade` (ordinal), highest-probability label (multilabel).
    Default,
    /// Regression / count mean output.
    Mean,
    /// Regression / count median output (requires trained quantiles).
    Median,
    /// Regression / count quantile `0..9` (`q9[idx]`, requires trained quantiles).
    Quantile(usize),
    /// Classification / ordinal / multilabel probability for class/label index `idx`.
    ClassProb(usize),
    /// Raw temperature-scaled logit `z[idx] / T` for class/label index `idx`.
    ClassLogit(usize),
    /// Binary positive-class log-odds `(z[pos] - z[1-pos]) / T`.
    BinaryLogit,
    /// Multi-regression per-head output `0..K` (`spec.decode(idx, z[idx])`).
    Head(usize),
    /// Ordinal expected grade `sum_c p_c * v_c`.
    ExpectedGrade,
}

#[derive(Clone, Copy, Debug)]
pub enum Threads {
    /// This thread only.
    One,
    /// Rayon's current pool (all cores unless the caller installed a smaller pool).
    All,
}

/// Rows per network block (activations stay in L2; 128 allows 1,000 rows / 8 threads = 125 rows to run in one block,
/// halving L3 weight reads per call) and per parallel task.
pub const BLOCK: usize = 128;
pub const TASK_ROWS: usize = 256;

static NEXT_MODEL_ID: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(1);

std::thread_local! {
    static TLS_SCRATCH: std::cell::RefCell<Option<(usize, Scratch)>> = const { std::cell::RefCell::new(None) };
}

/// Rows per parallel task for an n-row call: TASK_ROWS, or fewer so that every thread of the pool gets work (at least
/// 16 rows). Tool 0.4.6 port: a 1,000-row call was cut into 256-row tasks and kept only 4 of 8 threads busy. Each row's
/// answer does not depend on how the rows are cut.
pub fn task_rows(n: usize) -> usize {
    #[cfg(feature = "parallel")]
    let t = rayon::current_num_threads().max(1);
    #[cfg(not(feature = "parallel"))]
    let t = 1usize;
    n.div_ceil(t).clamp(16, TASK_ROWS)
}

/// tfp-runtime-0.15: per-class logit affine calibration + optional probability floor (`manifest["class_cal"]`).
#[derive(Clone, Debug)]
pub struct ClassCal {
    pub scale: Vec<f64>,
    pub bias: Vec<f64>,
    pub prob_floor: f64,
}

/// Regression / count target transform (`manifest["target_transform"]`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TargetTransform {
    None,
    Log1p,
    /// tfp-runtime-0.15: inverse of `sign(x) * ln(1 + |x| / scale)`.
    SignedLog1p { scale: f64 },
    /// tfp-runtime-0.15: inverse of Yeo-Johnson power transform with parameter `lambda`.
    YeoJohnson { lambda: f64 },
}

impl TargetTransform {
    #[inline]
    pub fn inverse(self, y: f64) -> f64 {
        match self {
            TargetTransform::None => y,
            TargetTransform::Log1p => y.exp_m1(),
            TargetTransform::SignedLog1p { scale } => {
                if y == 0.0 {
                    0.0
                } else if y > 0.0 {
                    scale * y.exp_m1()
                } else {
                    -scale * (-y).exp_m1()
                }
            }
            TargetTransform::YeoJohnson { lambda } => {
                if y >= 0.0 {
                    if lambda.abs() < 1e-12 {
                        y.exp_m1()
                    } else {
                        let base = y * lambda + 1.0;
                        if base <= 0.0 { f64::NAN } else { base.powf(1.0 / lambda) - 1.0 }
                    }
                } else if (lambda - 2.0).abs() < 1e-12 {
                    -((-y).exp_m1())
                } else {
                    let base = 1.0 - (2.0 - lambda) * y;
                    if base <= 0.0 { f64::NAN } else { 1.0 - base.powf(1.0 / (2.0 - lambda)) }
                }
            }
        }
    }

    /// Exact analytical derivative `d(inverse(y))/dy` in float64.
    #[inline]
    pub fn inverse_deriv(self, y: f64) -> f64 {
        match self {
            TargetTransform::None => 1.0,
            TargetTransform::Log1p => y.exp(),
            TargetTransform::SignedLog1p { scale } => scale * y.abs().exp(),
            TargetTransform::YeoJohnson { lambda } => {
                if y >= 0.0 {
                    if lambda.abs() < 1e-12 {
                        y.exp()
                    } else {
                        let base = y * lambda + 1.0;
                        if base <= 0.0 { 0.0 } else { base.powf(1.0 / lambda - 1.0) }
                    }
                } else if (lambda - 2.0).abs() < 1e-12 {
                    (-y).exp()
                } else {
                    let base = 1.0 - (2.0 - lambda) * y;
                    if base <= 0.0 { 0.0 } else { base.powf(1.0 / (2.0 - lambda) - 1.0) }
                }
            }
        }
    }
}

/// tfp-runtime-0.17: per-head output metadata for `Task::MultiRegression` (`2 <= K <= 16`).
#[derive(Clone, Debug)]
pub struct MultiRegressionSpec {
    pub targets: Vec<String>,
    pub target_mean: Vec<f64>,
    pub target_scale: Vec<f64>,
    pub target_transform: Vec<TargetTransform>,
}

impl MultiRegressionSpec {
    #[inline]
    pub fn decode(&self, head: usize, z: f32) -> f64 {
        let y = z as f64 * self.target_scale[head] + self.target_mean[head];
        self.target_transform[head].inverse(y)
    }
}

pub struct Model {
    model_id: usize,
    pub manifest: Json,
    pub header: Json,
    pub task: Task,
    pub classes: Option<Vec<String>>,
    pub temperature: Option<f32>,
    /// tfp-runtime-0.15: optional per-class logit affine calibration + probability floor.
    pub class_cal: Option<ClassCal>,
    /// tfp-runtime-0.15: optional binary decision threshold in `(0.0, 1.0)` (overrides `>= 0.5` label rule; probabilities unchanged).
    pub decision_threshold: Option<f64>,
    decision_pos_idx: usize,
    pub prep: prep::Prep,
    /// Network 0 (the only one of a v1 / v2 file).
    pub net: net::Net,
    /// Networks 1.. of a tfp-model-v3 file (arrays `net<i>.<name>`; the encoder arrays are shared). The outputs of all
    /// networks are summed in order in float32 and divided by their count (float32), as predict.py does.
    pub more_nets: Vec<net::Net>,
    /// tfp-runtime-0.15 `networks.shared_stem: true`: private trunks (`hidden1..head` + optional `stem_scale`) for
    /// members `1..K-1`, sharing `self.net`'s encoder, vector projections, and `hidden0`.
    pub stem_tails: Vec<net::StemTail>,
    /// 0.4.5: each row's knot intervals and table rows are found once per block for every network (always for v3.1;
    /// for v3 when the networks share their encoder, as they do). TFP_RT_SHARED_POSITIONS=0 at load (debug builds, or
    /// the `tuning-env` feature): per network, as 0.4.4 did for v3 (the answers are the same bit for bit either way).
    pub shared_pos: bool,
    /// Index of the first network with PBLD (0 = self.net, 1+i = more_nets[i]) when all PBLD networks share scaling.
    shared_pbld: Option<usize>,
    point: Point,
    target_mean: f64,
    target_scale: f64,
    target_transform: TargetTransform,
    pub quantiles_trained: bool,
    pub q9_levels: Vec<f64>,
    pub file_bytes: usize,
    /// Multilabel: the label names (output order) and one temperature per label, if stored.
    pub labels: Option<Vec<String>>,
    pub label_temperatures: Option<Vec<f32>>,
    /// Ordinal: the grade value of each class (increasing).
    pub ordinal_values: Option<Vec<f64>>,
    /// Regression / count: the stored range80 scale (1 when the model has none).
    pub range_scale: f64,
    /// Count: the mean is the average of the nine quantiles.
    pub count_mean_from_quantiles: bool,
    /// Ranking: the group column and the (optional) candidate column.
    pub group_column: Option<String>,
    pub candidate_column: Option<String>,
    /// The optional rate-trees section (None for a file without it, which answers exactly as before).
    pub rate: Option<rate_trees::RateTrees>,
    /// The optional leaf-wise trees section (None for a file without it); tfp-runtime-0.15 allows coexistence with `rate`.
    pub leaf: Option<leaf_trees::LeafTrees>,
    /// The optional pattern sections (None for a file without them, which answers exactly as before).
    pub patterns: Option<rate_patterns::RatePatterns>,
    /// The optional linear base (None for a file without it, which answers exactly as before).
    pub base: Option<linear_base::LinearBase>,
    /// The optional in-file native text section (`native_text`, `tfp-native-text-v1`).
    pub native: Option<native_text::Native>,
    /// The optional `PLR-DCNv2` side-committee section (`plr_dcn`, `tfp-plr-dcn/1`).
    pub plr_dcn: Option<plr_dcn::PlrDcn>,
    /// tfp-runtime-0.17: per-head output metadata for `Task::MultiRegression`.
    pub multi_regression: Option<MultiRegressionSpec>,
}

/// Answers for n rows. `logits` are the raw network outputs (n x n_out, row-major).
#[derive(Clone, Debug, Default)]
pub struct Output {
    pub n: usize,
    pub n_out: usize,
    pub logits: Vec<f32>,
    /// Classes: probabilities (n x classes, float32 as predict.py) and the index of the most likely class.
    pub probabilities: Vec<f32>,
    pub label: Vec<usize>,
    /// Numbers: mean, median, the nine quantiles (n x 9) and the chosen point (mean unless point = median).
    /// MultiRegression: `prediction` is row-major `n x K` (`n_out = K`).
    pub mean: Vec<f64>,
    pub median: Vec<f64>,
    pub q9: Vec<f64>,
    pub prediction: Vec<f64>,
    /// False means median/q9 are unavailable and their vectors are empty.
    pub quantiles_available: bool,
    /// Regression / count with quantiles: the 80% range (n x 2: low, high) around the median with the stored scale;
    /// count: floored / ceiled to whole numbers and clamped at 0.
    pub range80: Vec<f64>,
    /// Count: P(y = 0) read off the quantiles (0.05 to 0.95).
    pub p_zero: Vec<f64>,
    /// Ordinal: the expected grade (sum of p x values) and the index of the class nearest to it (ties: lower).
    pub expected_grade: Vec<f64>,
    pub grade: Vec<usize>,
    /// Multilabel: probabilities are n x labels (sigmoid); positive = probability >= 0.5.
    pub positive: Vec<bool>,
    /// Ranking: score (= prediction), the row's group key and its rank within the group (1 = best).
    pub score: Vec<f64>,
    pub group: Vec<Option<String>>,
    pub rank: Vec<usize>,
    /// Total neural ensemble members (`sum(ensemble_k)` across networks, or `1 + stem_tails.len()`).
    pub ensemble_member_count: usize,
    /// True when `epistemic_std` was populated for an ensemble (`ensemble_member_count >= 2`), including 0-row batches.
    pub epistemic_available: bool,
    /// Epistemic standard deviation across ensemble members (population std, ddof=0) when
    /// `ensemble_member_count >= 2`; empty when `ensemble_member_count <= 1`.
    /// Width per row: 1 for regression/count/ranking/binary; `n_out` for multiclass/ordinal/multilabel/multi_regression.
    /// Units: probability space (`[0.0, 0.5]`) for classification (`binary`/`multiclass`/`ordinal`/`multilabel`);
    /// decoded target units for `regression`/`count`/`ranking`/`multi_regression`.
    pub epistemic_std: Vec<f64>,
}

/// Per-thread buffers for `Model::logits_block`.
pub struct Scratch {
    prep: prep::PrepScratch,
    net: net::NetScratch,
    acc: Vec<f32>,
    x: Vec<f32>,
    vectors: Vec<Vec<f32>>,
    /// tfp-model-v3.1: the block's knot intervals / table rows and blend weights, shared by the networks.
    fpos: Vec<u32>,
    ffrac: Vec<f32>,
    /// tfp-model-v5: squashed PBLD inputs shared across all PBLD networks in the block.
    pbld_v: Vec<f32>,
    /// tfp-plr-dcn/1: reusable scratch buffers for PLR-DCNv2 evaluation.
    plr_dcn: Option<plr_dcn::PlrDcnScratch>,
    /// Zero-cost online Welford mean & M2 buffers for epistemic ensemble uncertainty (`M >= 2` only).
    w_mean: Vec<f64>,
    w_m2: Vec<f64>,
    w_tmp: Vec<f64>,
}

impl Scratch {
    /// tfp-datetime/1 invalid date cells per model column read since the last call (prep::PrepScratch).
    pub fn take_invalid_dates(&mut self) -> Vec<usize> {
        self.prep.take_invalid_dates()
    }
}

/// The encoder arrays a tfp-model-v3 file holds once for all its networks (`knot_list`: v3.1, knots without padding;
/// `pbld.centre` / `pbld.scale`: v5, the periodic encoding's robust scaling).
pub const SHARED_ARRAYS: [&str; 8] = ["knots", "counts", "categories", "category_sizes", "offsets", "knot_list",
                                      "pbld.centre", "pbld.scale"];
/// 0.4.4: v3 with the first layer folded into the encoder (an export option: folded-layer1 .tfpb export).
pub const FORMAT_FOLDED: &str = "tfp-model-v3.1";
/// 0.8.0: per-network layouts (Kronecker layers, the periodic number encoding); embedding columns optional.
pub const FORMAT_V5: &str = "tfp-model-v5";
pub const PBLD_SPEC: &str = "tfp-pbld-v1";
/// Tool 0.9.0: the same encoding with log-tail inputs (net::pbld_squash); older readers refuse it.
pub const PBLD_SPEC_LOG: &str = "tfp-pbld-v2";

/// A tfp-model-v5 file with a folded first layer (manifest `layer1`), or a tfp-model-v3.1 file (predict.is_folded).
pub fn is_folded(m: &Json) -> bool {
    let fmt = m.get("format").and_then(|v| v.as_str()).unwrap_or("");
    fmt == FORMAT_FOLDED || (fmt == FORMAT_V5 && m.get("layer1").is_some())
}

/// tfp-model-v5: each network's layout from `networks.nets` (predict.network_layouts); None for every older format
/// (all layers dense, no encoding). Refuses a malformed layout, a `pbld` block nobody uses, and a network using the
/// encoding without a valid block.
pub fn network_layouts(m: &Json, n: usize) -> Result<Option<Vec<net::Layout>>> {
    let fmt = m.get("format").and_then(|v| v.as_str()).unwrap_or("");
    let pb = m.get("pbld").filter(|v| !v.is_null());
    if fmt != FORMAT_V5 {
        if m.get("networks").and_then(|v| v.get("nets")).is_some() {
            return Err(err("per-network layouts need format tfp-model-v5"));
        }
        if pb.is_some() {
            return Err(err("the periodic number encoding needs format tfp-model-v5"));
        }
        return Ok(None);
    }
    let depth = m.get("student").and_then(|s| s.get("depth")).and_then(|d| d.as_u64()).ok_or_else(|| err("bad network depth"))? as usize;
    let nets = m.get("networks").and_then(|v| v.get("nets")).and_then(|v| v.as_array())
        .filter(|a| a.len() == n).ok_or_else(|| err("tfp-model-v5 needs networks.nets, one layout per network"))?;
    let mut out = Vec::with_capacity(n);
    let mut uses = false;
    for d in nets {
        let layers = d.get("layers").and_then(|v| v.as_array());
        let pbld = d.get("pbld").and_then(|v| v.as_bool());
        let (Some(layers), Some(pbld)) = (layers, pbld) else { return Err(err("invalid network layout")) };
        let ensemble_k = match d.get("ensemble_k") {
            None | Some(Json::Null) => 1usize,
            Some(v) => v
                .as_u64()
                .filter(|&k| (1..=net::MAX_ENSEMBLE_K as u64).contains(&k))
                .ok_or_else(|| err(format!("invalid ensemble_k: must be 1..={}", net::MAX_ENSEMBLE_K)))?
                as usize,
        };
        let mut kron = Vec::with_capacity(layers.len());
        for k in layers {
            match k.as_str() {
                Some("dense") => kron.push(false),
                Some("kron") => kron.push(true),
                _ => return Err(err("invalid network layout: one kind per hidden layer, the first layer dense")),
            }
        }
        if kron.len() != depth || kron.first() == Some(&true) {
            return Err(err("invalid network layout: one kind per hidden layer, the first layer dense"));
        }
        uses |= pbld;
        out.push((kron, pbld, ensemble_k));
    }
    let spec = if uses {
        let p = pb.ok_or_else(|| err("invalid pbld block (spec, frequencies, outputs, clip)"))?;
        let int = |k: &str, hi: u64| p.get(k).and_then(|v| v.as_u64()).filter(|v| (1..=hi).contains(v));
        let clip = p.get("clip").filter(|v| v.is_number()).and_then(|v| v.as_f64()).filter(|c| c.is_finite() && *c > 0.0);
        match (p.get("spec").and_then(|v| v.as_str()), int("frequencies", 64), int("outputs", 16), clip) {
            (Some(s @ (PBLD_SPEC | PBLD_SPEC_LOG)), Some(h), Some(o), Some(c)) =>
                Some(net::PbldSpec { frequencies: h as usize, outputs: o as usize, clip: c, log_tails: s == PBLD_SPEC_LOG }),
            _ => return Err(err("invalid pbld block (spec, frequencies, outputs, clip)")),
        }
    } else if pb.is_some() {
        return Err(err("a pbld block with no network using it"));
    } else {
        None
    };
    Ok(Some(out.into_iter().map(|(kron, pbld, ensemble_k)| net::Layout { kron, pbld: if pbld { spec } else { None }, ensemble_k }).collect()))
}

/// tfp-model-v4 / v5: the exact array inventory of one network (its arrays after split_networks, the embedding
/// columns' shared mu / sd left out), as predict._validate_network requires it.
fn expected_arrays(m: &Json, layout: Option<&net::Layout>, vectors: &[vector_field::VectorField], folded: bool)
    -> Result<std::collections::BTreeSet<String>> {
    let st = m.get("student").ok_or_else(|| err("manifest lacks the network block"))?;
    let depth = st["depth"].as_u64().filter(|d| *d <= 64).ok_or_else(|| err("invalid network depth"))? as usize;
    let coded = st["coded"].as_array().ok_or_else(|| err("invalid coded indices"))?;
    let mut e: std::collections::BTreeSet<String> = ["counts", "spline", "head.weight", "head.bias"].into_iter().map(String::from).collect();
    e.insert(if folded { "knot_list" } else { "knots" }.into());
    if folded {
        for k in ["fold", "hidden0.weight", "hidden0.bias"] { e.insert(k.into()); }
    }
    if !coded.is_empty() {
        for k in ["categories", "category_sizes", "offsets", "table"] { e.insert(k.into()); }
    }
    for i in usize::from(folded)..depth {
        if layout.map_or(false, |l| l.kron.get(i) == Some(&true)) {
            for k in ["kron_a", "kron_b", "bias"] { e.insert(format!("hidden{i}.{k}")); }
        } else {
            for k in ["weight", "bias"] { e.insert(format!("hidden{i}.{k}")); }
        }
        if layout.map_or(false, |l| l.ensemble_k > 1) {
            for k in ["be_r", "be_s", "be_b"] { e.insert(format!("hidden{i}.{k}")); }
        }
    }
    if layout.map_or(false, |l| l.ensemble_k > 1) {
        for k in ["be_r", "be_s", "be_b"] { e.insert(format!("head.{k}")); }
    }
    for f in vectors.iter().filter(|f| f.projection_width != 0) {      // 0.10.0: width 0 stores no projection
        e.insert(format!("{}.weight", f.array_prefix));
        e.insert(format!("{}.bias", f.array_prefix));
    }
    if layout.is_some() && !folded {
        if layout.map_or(false, |l| l.pbld.is_some()) {
            for k in ["centre", "scale", "w1", "b1", "w2", "b2"] { e.insert(format!("pbld.{k}")); }
        } else if m.get("pbld").map_or(false, |v| !v.is_null()) {
            for k in ["centre", "scale"] { e.insert(format!("pbld.{k}")); }    // the shared scaling, kept for the others
        }
    }
    Ok(e)
}

/// tfp-runtime-0.15 `networks.shared_stem`: expected array inventory for member `i >= 1` (private trunk only,
/// excluding optional `stem_scale`).
fn expected_tail_arrays(m: &Json, layout: &net::Layout) -> Result<std::collections::BTreeSet<String>> {
    let st = m.get("student").ok_or_else(|| err("manifest lacks the network block"))?;
    let depth = st["depth"].as_u64().filter(|d| (2..=64).contains(d)).ok_or_else(|| err("shared_stem requires network depth >= 2"))? as usize;
    let mut e: std::collections::BTreeSet<String> = ["head.weight", "head.bias"].into_iter().map(String::from).collect();
    for i in 1..depth {
        if layout.kron.get(i) == Some(&true) {
            for k in ["kron_a", "kron_b", "bias"] { e.insert(format!("hidden{i}.{k}")); }
        } else {
            for k in ["weight", "bias"] { e.insert(format!("hidden{i}.{k}")); }
        }
    }
    Ok(e)
}

fn parse_shared_stem(m: &Json) -> Result<bool> {
    match m.get("networks").and_then(|n| n.get("shared_stem")) {
        None | Some(Json::Null) | Some(Json::Bool(false)) => Ok(false),
        Some(Json::Bool(true)) => Ok(true),
        Some(_) => Err(err("networks.shared_stem must be boolean")),
    }
}
pub const MAX_NETWORKS: usize = 16;

/// Whether a v3 file's networks may share one position search. TFP_RT_SHARED_POSITIONS=0 turns it off for timing
/// comparisons, read only in debug builds or with the `tuning-env` feature; the answers are the same either way.
fn shared_positions_allowed() -> bool {
    #[cfg(any(debug_assertions, feature = "tuning-env"))]
    {
        std::env::var("TFP_RT_SHARED_POSITIONS").map(|v| v.trim() != "0").unwrap_or(true)
    }
    #[cfg(not(any(debug_assertions, feature = "tuning-env")))]
    {
        true
    }
}

/// The number of networks a manifest declares: tfp-model-v3 `networks.count` (1..=16); 1 for v1 / v2.
pub fn network_count(m: &Json) -> Result<usize> {
    let fmt = m.get("format").and_then(|v| v.as_str()).unwrap_or("");
    if fmt != "tfp-model-v3" && fmt != FORMAT_FOLDED && fmt != vector_field::FORMAT && fmt != FORMAT_V5 {
        if m.get("networks").map_or(false, |v| !v.is_null()) {
            return Err(err("manifest key networks needs format tfp-model-v3"));
        }
        return Ok(1);
    }
    let c = m.get("networks").and_then(|n| n.get("count")).and_then(|c| c.as_u64())
        .filter(|c| (1..=MAX_NETWORKS as u64).contains(c))
        .ok_or_else(|| err(format!("tfp-model-v3 needs networks.count, a whole number from 1 to {MAX_NETWORKS}")))?;
    Ok(c as usize)
}

/// A file's arrays -> one map per network: network 0's arrays as stored, network i's `net<i>.<name>` arrays renamed to
/// `<name>` plus the shared encoder arrays. Refuses arrays of undeclared networks and a network that repeats the encoder.
pub fn split_networks(arrays: &std::collections::BTreeMap<String, format::Array>, n: usize)
    -> Result<Vec<std::collections::BTreeMap<String, format::Array>>> {
    split_networks_with(arrays, n, true)
}

/// split_networks; `same_shapes` false for tfp-model-v5, whose networks each declare their own layout (their arrays are
/// then checked against the layout instead).
pub fn split_networks_with(arrays: &std::collections::BTreeMap<String, format::Array>, n: usize, same_shapes: bool)
    -> Result<Vec<std::collections::BTreeMap<String, format::Array>>> {
    split_networks_owned(arrays.clone(), n, same_shapes)
}

/// split_networks_with, moving the arrays (only the shared encoder arrays are copied, once per network 1..).
pub fn split_networks_owned(arrays: std::collections::BTreeMap<String, format::Array>, n: usize, same_shapes: bool)
    -> Result<Vec<std::collections::BTreeMap<String, format::Array>>> {
    split_networks_owned_opts(arrays, n, same_shapes, true)
}

fn split_networks_owned_opts(arrays: std::collections::BTreeMap<String, format::Array>, n: usize, same_shapes: bool, copy_shared: bool)
    -> Result<Vec<std::collections::BTreeMap<String, format::Array>>> {
    let net_of = |k: &str| -> Option<(usize, String)> {
        let rest = k.strip_prefix("net")?;
        let dot = rest.find('.')?;
        let (num, name) = (&rest[..dot], &rest[dot + 1..]);
        if num.is_empty() || !num.bytes().all(|b| b.is_ascii_digit()) || name.is_empty() { return None; }
        Some((num.parse().ok()?, name.to_string()))
    };
    let mut out: Vec<std::collections::BTreeMap<String, format::Array>> = vec![Default::default(); n];
    for (k, a) in arrays {
        match net_of(&k) {
            Some((i, name)) => {
                if i == 0 || i >= n { return Err(err(format!("array {k} belongs to an undeclared network"))); }
                if SHARED_ARRAYS.contains(&name.as_str()) || vector_field::is_shared_array(&name) { return Err(err(format!("{k}: the file holds the encoder once"))); }
                out[i].insert(name, a);
            }
            None => { out[0].insert(k, a); }
        }
    }
    if copy_shared {
        for i in 1..n {
            for k in SHARED_ARRAYS {
                if let Some(a) = out[0].get(k).cloned() { out[i].insert(k.to_string(), a); }
            }
        }
    }
    // every network has network 0's arrays and shapes (predict.split_networks' rule)
    for i in (1..n).filter(|_| same_shapes) {
        let same = out[i].len() == out[0].len()
            && out[i].iter().all(|(k, a)| out[0].get(k).map_or(false, |b| b.shape == a.shape));
        if !same { return Err(err(format!("network {i}: arrays or shapes differ from network 0's"))); }
    }
    Ok(out)
}

impl Model {
    pub fn load(path: impl AsRef<std::path::Path>, mode: Mode) -> Result<Model> {
        let bytes = std::fs::read(path.as_ref()).map_err(|e| err(format!("{}: {e}", path.as_ref().display())))?;
        Model::from_bytes(&bytes, mode)
    }

    pub fn from_bytes(bytes: &[u8], mode: Mode) -> Result<Model> {
        Model::from_bytes_crc(bytes, mode, true)
    }

    /// As from_bytes for bytes whose complete SHA-256 the caller has already checked (the SDK's receipt): the data
    /// section's CRC32, a weaker check of the same bytes, is not computed again.
    pub fn from_verified_bytes(bytes: &[u8], mode: Mode) -> Result<Model> {
        Model::from_bytes_crc(bytes, mode, false)
    }

    fn from_bytes_crc(bytes: &[u8], mode: Mode, verify_crc: bool) -> Result<Model> {
        let f = format::parse(bytes, verify_crc)?;
        let m = f.manifest;
        let fmt = m.get("format").and_then(|v| v.as_str()).unwrap_or("");
        if fmt != "tfp-model-v1" && fmt != "tfp-model-v1-fe" && fmt != "tfp-model-v2" && fmt != "tfp-model-v3" && fmt != FORMAT_FOLDED
            && fmt != vector_field::FORMAT && fmt != FORMAT_V5 {
            return Err(err(format!("not a tfp-model-v1 / v2 / v3 / v3.1 / v4 / v5 manifest: {fmt:?}")));
        }
        let task = match m.get("task").and_then(|v| v.as_str()) {
            Some("binary") => Task::Binary,
            Some("multiclass") => Task::Multiclass,
            Some("regression") => Task::Regression,
            Some("ordinal") => Task::Ordinal,
            Some("count") => Task::Count,
            Some("multilabel") => Task::Multilabel,
            Some("ranking") => Task::Ranking,
            Some("multi_regression") => Task::MultiRegression,
            t => return Err(err(format!("unknown task {t:?}"))),
        };
        if task == Task::MultiRegression && fmt != FORMAT_V5 {
            return Err(err("multi_regression needs format tfp-model-v5"));
        }
        if fmt != "tfp-model-v2" && fmt != "tfp-model-v3" && fmt != FORMAT_FOLDED && fmt != vector_field::FORMAT && fmt != FORMAT_V5 && !matches!(task, Task::Binary | Task::Multiclass | Task::Regression) {
            return Err(err("task needs format tfp-model-v2"));
        }
        let classes = m.get("classes").and_then(|c| c.as_array()).map(|a| {
            a.iter().map(|v| v.as_str().map(String::from).unwrap_or_else(|| v.to_string())).collect::<Vec<_>>()
        });
        let temperature = match m.get("temperature") {
            None | Some(Json::Null) => None,
            Some(t) => {
                let v = if t.is_number() { t.as_f64().unwrap_or(f64::NAN) } else { f64::NAN };
                if !(v.is_finite() && v > 0.0 && (v as f32).is_finite() && v as f32 > 0.0) {
                    return Err(err(format!("temperature must be a positive number, got {t}")));
                }
                if !task.is_class() {
                    return Err(err("a temperature is defined for class models only"));
                }
                Some(v as f32)
            }
        };
        let decision_threshold = match m.get("decision_threshold") {
            None | Some(Json::Null) => None,
            Some(dt) => {
                if task != Task::Binary {
                    return Err(err("decision_threshold is defined for binary models only"));
                }
                let v = if dt.is_number() { dt.as_f64().unwrap_or(f64::NAN) } else { f64::NAN };
                if !(v.is_finite() && v > 0.0 && v < 1.0) {
                    return Err(err(format!("decision_threshold must be a finite number in (0, 1), got {dt}")));
                }
                Some(v)
            }
        };
        let decision_pos_idx = m.get("serving")
            .and_then(|s| s.get("positive_class_index"))
            .and_then(|v| v.as_u64())
            .filter(|&i| i < 2)
            .map(|i| i as usize)
            .unwrap_or(1);
        let st = m.get("student").ok_or_else(|| err("manifest lacks the network block"))?;
        // the rate-trees, leaf-trees, pattern and linear-base sections' arrays belong to no network; each is allowed
        // only with its manifest entry
        type Arrays = std::collections::BTreeMap<String, format::Array>;
        let (native_arrays, arrays): (Arrays, Arrays) =
            f.arrays.into_iter().partition(|(name, _)| native_text::is_native_array(name));
        let (dcn_arrays, arrays): (Arrays, Arrays) =
            arrays.into_iter().partition(|(name, _)| plr_dcn::is_plr_dcn_array(name));
        let (pattern_arrays, arrays): (Arrays, Arrays) =
            arrays.into_iter().partition(|(name, _)| rate_patterns::is_pattern_array(name));
        let (base_arrays, arrays): (Arrays, Arrays) =
            arrays.into_iter().partition(|(name, _)| linear_base::is_base_array(name));
        let (rate_arrays, arrays): (Arrays, Arrays) =
            arrays.into_iter().partition(|(name, _)| rate_trees::is_rate_array(name));
        let (leaf_arrays, arrays): (Arrays, Arrays) =
            arrays.into_iter().partition(|(name, _)| leaf_trees::is_leaf_array(name));
        let (text_enc_arrays, arrays): (Arrays, Arrays) =
            arrays.into_iter().partition(|(name, _)| text_enc::is_text_enc_array(name));
        let text_encoders = text_enc::from_model(&m, &text_enc_arrays, mode)?;
        let native = native_text::Native::from_model(&m, &native_arrays)?;
        let base = if m.get(linear_base::KEY).is_some() {
            Some(linear_base::LinearBase::from_model(&m, task, &base_arrays)?)
        } else if !base_arrays.is_empty() {
            return Err(err("linear base: arrays without the manifest's linear_base section"));
        } else {
            None
        };
        let leaf = if m.get(leaf_trees::KEY).is_some() {
            Some(leaf_trees::LeafTrees::from_model(&m, task, &leaf_arrays)?)
        } else if !leaf_arrays.is_empty() {
            return Err(err("leaf trees: arrays without the manifest's leaf_trees section"));
        } else {
            None
        };
        let patterns = if m.get(rate_patterns::KEY).is_some() {
            Some(rate_patterns::RatePatterns::from_model(&m, task, &pattern_arrays)?)
        } else if !pattern_arrays.is_empty() {
            return Err(err("rate patterns: arrays without the manifest's rate_patterns section"));
        } else {
            None
        };
        let rate = if m.get(rate_trees::KEY).is_some() {
            Some(rate_trees::RateTrees::from_model(&m, task, &rate_arrays)?)
        } else if !rate_arrays.is_empty() {
            return Err(err("rate trees: arrays without the manifest's rate_trees section"));
        } else {
            None
        };
        let prep = prep::Prep::from_model_with_encoders(&m, &arrays, &text_encoders)?;
        let ordinary = arrays.into_iter().filter(|(name, _)| !vector_field::is_shared_array(name)).collect();
        let n_nets = network_count(&m)?;
        let layouts = network_layouts(&m, n_nets)?;
        let shared_stem = parse_shared_stem(&m)?;
        let folded = is_folded(&m);
        if shared_stem {
            let depth = st.get("depth").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
            if fmt != FORMAT_V5 || n_nets < 2 || depth < 2 || folded
                || layouts.as_ref().map_or(true, |l| l.iter().any(|x| x.ensemble_k != 1))
                || layouts.as_ref().map_or(false, |l| l[0].pbld.is_none() && l[1..].iter().any(|x| x.pbld.is_some()))
            {
                return Err(err("shared_stem requires tfp-model-v5, networks.count >= 2, network depth >= 2, non-folded, and ensemble_k == 1"));
            }
        }
        let per_net = split_networks_owned_opts(ordinary, n_nets, layouts.is_none(), !shared_stem)?;
        // v3.1 (and a folded v5 file): the inputs each network keeps factored (the rest are folded into its first layer)
        let layer1 = if folded {
            Some(m.get("layer1").and_then(|l| l.get("factored")).ok_or_else(|| err("tfp-model-v3.1 needs layer1.factored"))?)
        } else {
            None
        };
        if folded && (layouts.as_ref().map_or(false, |l| l.iter().any(|x| x.pbld.is_some() || x.ensemble_k > 1))
                      || m.get("pbld").map_or(false, |v| !v.is_null()) || prep.has_vectors()) {
            return Err(err("a folded v5 file has no periodic encoding, batch ensemble, or embedding columns"));
        }
        if fmt == vector_field::FORMAT || fmt == FORMAT_V5 {
            use std::collections::BTreeSet;
            for (i, arrays) in per_net.iter().enumerate() {
                let lay = layouts.as_ref().map(|l| &l[i]);
                let mut got: BTreeSet<String> = arrays.keys().cloned().collect();
                if shared_stem {
                    got.remove("stem_scale");
                }
                let want = if shared_stem && i > 0 {
                    expected_tail_arrays(&m, lay.unwrap())?
                } else {
                    expected_arrays(&m, lay, prep.vector_fields(), folded)?
                };
                if got != want {
                    return Err(err(format!("invalid {} model array inventory{}", if fmt == FORMAT_V5 { "v5" } else { "v4" },
                                           if i > 0 { format!(" (network {i})") } else { String::new() })));
                }
            }
        }
        let lay = |i: usize| layouts.as_ref().map(|l| &l[i]);
        // each network's parsed arrays are dropped once it is built (only the packed weights stay)
        let mut per_net = per_net.into_iter();
        let net = net::Net::build_layout(&per_net.next().unwrap(), st, layer1, mode, prep.vector_fields(), lay(0))?;
        let text_ins: Vec<usize> = prep.vector_fields().iter().filter_map(|f| f.text.as_ref()).flat_map(|t| t.0.iter().copied()).collect();
        {
            let mut all: Vec<usize> = net.cont.iter().chain(net.coded.iter()).chain(text_ins.iter()).copied().collect();
            all.sort_unstable();
            if all.len() != prep.width || all.iter().enumerate().any(|(i, &x)| i != x) {
                return Err(err("network input index beyond the prepared columns"));
            }
        }
        let plr_dcn = plr_dcn::PlrDcn::from_model(&m, prep.width, net.n_out, &dcn_arrays, mode)?;
        let mut more_nets = Vec::new();
        let mut stem_tails = Vec::new();
        if shared_stem {
            let depth = st["depth"].as_u64().unwrap() as usize;
            let stem_w = net.stem_width().ok_or_else(|| err("shared_stem requires hidden0"))?;
            for (i, a) in per_net.enumerate().map(|(i, a)| (i + 1, a)) {
                let mut t = net::StemTail::build(&a, depth, stem_w, net.n_out, mode, lay(i).unwrap())
                    .map_err(|e| err(format!("network {i}: {}", e.0)))?;
                t.quantized = t.quantized.iter().map(|q| format!("net{i}.{q}")).collect();
                stem_tails.push(t);
            }
        } else {
            for (i, a) in per_net.enumerate().map(|(i, a)| (i + 1, a)) {
                let mut x = net::Net::build_layout(&a, st, layer1, mode, prep.vector_fields(), lay(i)).map_err(|e| err(format!("network {i}: {}", e.0)))?;
                if x.n_out != net.n_out || x.cont != net.cont || x.coded != net.coded {
                    return Err(err(format!("network {i}: outputs or inputs differ from network 0")));
                }
                x.quantized = x.quantized.iter().map(|q| format!("net{i}.{q}")).collect();
                more_nets.push(x);
            }
        }
        let strings = |v: &Json, what: &str| -> Result<Vec<String>> {
            v.as_array().ok_or_else(|| err(format!("{what} must be a list")))?.iter()
                .map(|x| x.as_str().map(String::from).ok_or_else(|| err(format!("{what} must hold text")))).collect()
        };
        let (mut labels, mut label_temperatures, mut ordinal_values) = (None, None, None);
        let mut multi_regression: Option<MultiRegressionSpec> = None;
        if m.get("multi_regression").map_or(false, |v| !v.is_null()) && task != Task::MultiRegression {
            return Err(err("multi_regression block belongs to multi_regression models only"));
        }
        if task.is_class() {
            let k = classes.as_ref().map(|c| c.len()).unwrap_or(0);
            if k != net.n_out || k < 2 || (task == Task::Binary && k != 2) {
                return Err(err(format!("{k} classes but {} network outputs", net.n_out)));
            }
        } else if task == Task::Multilabel {
            let l = strings(m.get("labels").unwrap_or(&Json::Null), "labels")?;
            let distinct: std::collections::BTreeSet<&String> = l.iter().collect();
            if l.len() != net.n_out || l.is_empty() || distinct.len() != l.len() || l.iter().any(|x| x.is_empty()) {
                return Err(err(format!("{} labels but {} network outputs", l.len(), net.n_out)));
            }
            match m.get("temperatures") {
                None | Some(Json::Null) => {}
                Some(t) => {
                    let v: Vec<f64> = t.as_array().ok_or_else(|| err("invalid label temperatures"))?.iter()
                        .map(|x| if x.is_number() { x.as_f64().unwrap_or(f64::NAN) } else { f64::NAN }).collect();
                    if v.len() != l.len() || v.iter().any(|&x| !(x.is_finite() && x > 0.0 && (x as f32).is_finite() && x as f32 > 0.0)) {
                        return Err(err("invalid label temperatures"));
                    }
                    label_temperatures = Some(v.iter().map(|&x| x as f32).collect());
                }
            }
            labels = Some(l);
        } else if task == Task::MultiRegression {
            let mr = m.get("multi_regression").and_then(|v| v.as_object())
                .ok_or_else(|| err("multi_regression model lacks multi_regression block"))?;
            let targets = strings(mr.get("targets").unwrap_or(&Json::Null), "multi_regression.targets")?;
            let distinct: std::collections::BTreeSet<&String> = targets.iter().collect();
            if targets.len() < 2 || targets.len() > MAX_MULTI_REGRESSION_TARGETS
                || targets.len() != net.n_out || distinct.len() != targets.len()
                || targets.iter().any(|x| x.is_empty() || x.trim() != x)
            {
                return Err(err(format!(
                    "multi_regression requires 2..={MAX_MULTI_REGRESSION_TARGETS} distinct targets matching {} network outputs",
                    net.n_out
                )));
            }
            let k = targets.len();
            let parse_f64s = |key: &str, pos: bool| -> Result<Vec<f64>> {
                let arr = mr.get(key).and_then(|v| v.as_array())
                    .filter(|a| a.len() == k)
                    .ok_or_else(|| err(format!("multi_regression.{key} must be a list of {k} finite numbers")))?;
                let mut out = Vec::with_capacity(k);
                for x in arr {
                    let v = x.as_f64().filter(|f| f.is_finite() && (!pos || *f > 0.0))
                        .ok_or_else(|| err(format!("invalid multi_regression.{key} entry")))?;
                    out.push(v);
                }
                Ok(out)
            };
            let t_mean = parse_f64s("target_mean", false)?;
            let t_scale = parse_f64s("target_scale", true)?;
            let t_scales_opt = match mr.get("target_transform_scale") {
                None | Some(Json::Null) => None,
                Some(v) => {
                    let arr = v.as_array().filter(|a| a.len() == k)
                        .ok_or_else(|| err("invalid multi_regression.target_transform_scale"))?;
                    let mut out = Vec::with_capacity(k);
                    for x in arr {
                        match x {
                            Json::Null => out.push(None),
                            _ => out.push(Some(
                                x.as_f64().filter(|&f| f.is_finite() && f > 0.0)
                                    .ok_or_else(|| err("invalid multi_regression.target_transform_scale entry"))?,
                            )),
                        }
                    }
                    Some(out)
                }
            };
            let t_lambdas_opt = match mr.get("target_transform_lambda") {
                None | Some(Json::Null) => None,
                Some(v) => {
                    let arr = v.as_array().filter(|a| a.len() == k)
                        .ok_or_else(|| err("invalid multi_regression.target_transform_lambda"))?;
                    let mut out = Vec::with_capacity(k);
                    for x in arr {
                        match x {
                            Json::Null => out.push(None),
                            _ => out.push(Some(
                                x.as_f64().filter(|f| f.is_finite())
                                    .ok_or_else(|| err("invalid multi_regression.target_transform_lambda entry"))?,
                            )),
                        }
                    }
                    Some(out)
                }
            };
            let t_transforms = match mr.get("target_transform") {
                None | Some(Json::Null) => vec![TargetTransform::None; k],
                Some(v) => {
                    let arr = v.as_array().filter(|a| a.len() == k)
                        .ok_or_else(|| err("invalid multi_regression.target_transform"))?;
                    let mut out = Vec::with_capacity(k);
                    for (j, x) in arr.iter().enumerate() {
                        let tt = match x.as_str() {
                            Some("none") => TargetTransform::None,
                            Some("log1p") => TargetTransform::Log1p,
                            Some("signed_log1p") => {
                                let sc = t_scales_opt.as_ref().and_then(|s| s[j]).unwrap_or(1.0);
                                TargetTransform::SignedLog1p { scale: sc }
                            }
                            Some("yeo_johnson") => {
                                let lam = t_lambdas_opt.as_ref().and_then(|l| l[j])
                                    .ok_or_else(|| err("multi_regression yeo_johnson head needs finite target_transform_lambda"))?;
                                TargetTransform::YeoJohnson { lambda: lam }
                            }
                            _ => return Err(err("unknown multi_regression target_transform")),
                        };
                        out.push(tt);
                    }
                    out
                }
            };
            multi_regression = Some(MultiRegressionSpec {
                targets,
                target_mean: t_mean,
                target_scale: t_scale,
                target_transform: t_transforms,
            });
        } else if net.n_out != 10 {
            return Err(err("a number model needs 10 outputs (mean + 9 quantiles)"));
        }
        if task == Task::Ordinal {
            let v: Vec<f64> = m.get("ordinal").and_then(|o| o.get("values")).and_then(|v| v.as_array())
                .ok_or_else(|| err("ordinal model lacks ordinal.values"))?.iter()
                .map(|x| x.as_f64().filter(|f| f.is_finite()).ok_or_else(|| err("invalid ordinal values"))).collect::<Result<_>>()?;
            if v.len() != net.n_out || v.windows(2).any(|w| w[0] >= w[1]) {
                return Err(err("invalid ordinal values"));
            }
            ordinal_values = Some(v);
        }
        let (mut group_column, mut candidate_column) = (None, None);
        if task == Task::Ranking {
            let rk = m.get("ranking").ok_or_else(|| err("ranking model lacks the ranking block"))?;
            let g = rk.get("group").and_then(|v| v.as_str()).filter(|s| !s.trim().is_empty())
                .ok_or_else(|| err("invalid ranking block"))?;
            group_column = Some(g.to_string());
            candidate_column = match rk.get("candidate_id") {
                None | Some(Json::Null) => None,
                Some(Json::String(c)) => Some(c.clone()),
                _ => return Err(err("invalid ranking block")),
            };
        }
        let count_mean_from_quantiles = match m.get("count").and_then(|c| c.get("mean_from")) {
            None => false,
            Some(Json::String(s)) if s == "mean" => false,
            Some(Json::String(s)) if s == "quantiles" => true,
            _ => return Err(err("invalid count mean_from")),
        } && task == Task::Count;
        let range_scale = match m.get("range80") {
            None | Some(Json::Null) => 1.0,
            Some(r) => {
                let s = r.get("scale").filter(|v| v.is_number()).and_then(|v| v.as_f64()).unwrap_or(f64::NAN);
                if !matches!(task, Task::Regression | Task::Count) || !(s.is_finite() && s > 0.0 && s < 1e6) {
                    return Err(err("invalid range80"));
                }
                s
            }
        };
        let point = match m.get("point").and_then(|v| v.as_str()) {
            Some("median") => Point::Median,
            None | Some("mean") => Point::Mean,
            Some(other) => return Err(err(format!("unknown point {other:?}"))),
        };
        let quantiles_trained = match m.get("quantiles_trained") {
            None => true, Some(Json::Bool(v)) => *v, _ => return Err(err("quantiles_trained must be boolean")),
        };
        if matches!(task, Task::Regression | Task::Count) && point == Point::Median && !quantiles_trained {
            return Err(err("median unavailable: quantiles were not trained"));
        }
        if !quantiles_trained && (m.get("range80").map_or(false, |v| !v.is_null()) || count_mean_from_quantiles) {
            return Err(err("range80 / quantile mean need trained quantiles"));
        }
        let class_cal = match m.get("class_cal") {
            None | Some(Json::Null) => None,
            Some(cc) => {
                if !task.is_class() {
                    return Err(err("class_cal is defined for class models only"));
                }
                let obj = cc.as_object().ok_or_else(|| err("class_cal must be an object"))?;
                if obj.is_empty() || obj.keys().any(|k| !matches!(k.as_str(), "scale" | "bias" | "prob_floor")) {
                    return Err(err("class_cal keys must be a non-empty subset of scale, bias, prob_floor"));
                }
                let k = net.n_out;
                let parse_vec = |key: &str, def: f64, pos: bool| -> Result<Vec<f64>> {
                    match obj.get(key) {
                        None | Some(Json::Null) => Ok(vec![def; k]),
                        Some(v) => {
                            let arr = v.as_array().filter(|a| a.len() == k)
                                .ok_or_else(|| err(format!("class_cal.{key} must be a list of {k} finite numbers")))?;
                            let mut out = Vec::with_capacity(k);
                            for x in arr {
                                let f = x.as_f64().filter(|f| f.is_finite() && (!pos || *f > 0.0))
                                    .ok_or_else(|| err(format!("invalid class_cal.{key} entry")))?;
                                out.push(f);
                            }
                            Ok(out)
                        }
                    }
                };
                let scale = parse_vec("scale", 1.0, true)?;
                let bias = parse_vec("bias", 0.0, false)?;
                let prob_floor = match obj.get("prob_floor") {
                    None | Some(Json::Null) => 0.0,
                    Some(v) => v.as_f64()
                        .filter(|&f| f.is_finite() && f >= 0.0 && f < 1.0 / (k as f64))
                        .ok_or_else(|| err("class_cal.prob_floor must be finite and in [0, 1/classes)"))?,
                };
                Some(ClassCal { scale, bias, prob_floor })
            }
        };
        let target_mean = st.get("target_mean").and_then(|v| v.as_f64()).ok_or_else(|| err("missing target_mean"))?;
        let target_scale = st.get("target_scale").and_then(|v| v.as_f64()).ok_or_else(|| err("missing target_scale"))?;
        if !target_mean.is_finite() || !target_scale.is_finite() || target_scale <= 0.0 { return Err(err("invalid target location/scale")); }
        let target_transform = match m.get("target_transform").and_then(|v| v.as_str()) {
            None | Some("none") => TargetTransform::None,
            Some("log1p") => TargetTransform::Log1p,
            Some("signed_log1p") => {
                let scale = match m.get("target_transform_scale") {
                    None | Some(Json::Null) => 1.0,
                    Some(v) => v.as_f64().filter(|&s| s.is_finite() && s > 0.0)
                        .ok_or_else(|| err("target_transform_scale must be a positive finite number"))?,
                };
                TargetTransform::SignedLog1p { scale }
            }
            Some("yeo_johnson") => {
                let lambda = m.get("target_transform_lambda")
                    .and_then(|v| v.as_f64())
                    .filter(|l| l.is_finite())
                    .ok_or_else(|| err("target_transform yeo_johnson needs finite target_transform_lambda"))?;
                TargetTransform::YeoJohnson { lambda }
            }
            Some(_) => return Err(err("unknown target_transform")),
        };
        let q9_levels: Vec<f64> = match st.get("q9_levels") {
            None => (1..10).map(|i| i as f64 / 10.0).collect(),
            Some(v) => v.as_array().ok_or_else(|| err("q9_levels must be a list"))?.iter().map(|v| v.as_f64().ok_or_else(|| err("invalid quantile level"))).collect::<Result<_>>()?,
        };
        if q9_levels.len() != 9 || q9_levels.iter().any(|v| !v.is_finite() || *v <= 0.0 || *v >= 1.0)
            || q9_levels.windows(2).any(|w| w[0] >= w[1]) || q9_levels[4] != 0.5 { return Err(err("invalid nine quantile levels/median")); }
        let shared_pos = net.folded
            || (!more_nets.is_empty() && more_nets.iter().all(|x| net.same_positions(x))
                && shared_positions_allowed());
        let shared_pbld = if shared_pos {
            let first = std::iter::once(&net).chain(more_nets.iter()).position(|n| n.has_pbld());
            first.filter(|&idx| {
                let r = if idx == 0 { &net } else { &more_nets[idx - 1] };
                std::iter::once(&net).chain(more_nets.iter()).all(|x| r.same_pbld_input(x))
            })
        } else {
            None
        };
        let model_id = NEXT_MODEL_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Ok(Model {
            model_id,
            task,
            classes,
            temperature,
            class_cal,
            decision_threshold,
            decision_pos_idx,
            prep,
            net,
            more_nets,
            stem_tails,
            shared_pos,
            shared_pbld,
            point,
            target_mean: target_mean,
            target_scale: target_scale,
            target_transform,
            quantiles_trained,
            q9_levels,
            file_bytes: f.bytes,
            header: f.header,
            manifest: m,
            labels,
            label_temperatures,
            ordinal_values,
            range_scale,
            count_mean_from_quantiles,
            group_column,
            candidate_column,
            rate,
            leaf,
            patterns,
            base,
            native,
            plr_dcn,
            multi_regression,
        })
    }

    pub fn mode(&self) -> Mode {
        self.net.mode
    }
    /// The number of networks (1 for v1 / v2 files).
    pub fn networks(&self) -> usize {
        1 + self.more_nets.len() + self.stem_tails.len()
    }
    /// Total number of neural ensemble members across networks (`sum(ensemble_k)` or `1 + stem_tails.len()`).
    pub fn ensemble_member_count(&self) -> usize {
        if !self.stem_tails.is_empty() {
            1 + self.stem_tails.len()
        } else {
            self.net.ensemble_k() + self.more_nets.iter().map(|n| n.ensemble_k()).sum::<usize>()
        }
    }
    /// Per-row element width of `Output::epistemic_std` (`1` for regression/count/ranking/binary, `n_out` otherwise).
    pub fn epistemic_width(&self) -> usize {
        match self.task {
            Task::Regression | Task::Count | Task::Ranking | Task::Binary => 1,
            Task::Multiclass | Task::Ordinal | Task::Multilabel | Task::MultiRegression => self.net.n_out,
        }
    }
    /// Target column names for `Task::MultiRegression` (`None` for other tasks).
    pub fn targets(&self) -> Option<&[String]> {
        self.multi_regression.as_ref().map(|mr| mr.targets.as_slice())
    }
    /// The exact (fdlibm) erf in every network's GELU (bit-compatible with predict.py) or the fast one (default).
    pub fn set_exact_gelu(&mut self, exact: bool) {
        self.net.exact_gelu = exact;
        for n in &mut self.more_nets { n.exact_gelu = exact; }
        for t in &mut self.stem_tails { t.exact_gelu = exact; }
    }
    /// Read date columns under tfp-datetime/1 (prep::Prep::set_datetime_v1); tfp-serving/2 readers call this.
    pub fn set_datetime_v1(&mut self) {
        self.prep.set_datetime_v1();
    }
    /// The int8 kernel of every network (Int8Computed).
    pub fn set_kernel(&mut self, k: kernels::I8Kernel) {
        // the SIMD kernels run `unsafe` code that needs the CPU feature: never accept one this CPU lacks
        assert!(kernels::I8Kernel::all_available().contains(&k), "kernel {} is not available on this CPU", k.name());
        self.net.kernel = k;
        for n in &mut self.more_nets { n.kernel = k; }
        for t in &mut self.stem_tails { t.kernel = k; }
    }
    /// Weight bytes in memory, all networks (plus PLR-DCNv2 side-committee if present).
    pub fn weight_bytes(&self) -> usize {
        self.net.weight_bytes()
            + self.more_nets.iter().map(|n| n.weight_bytes()).sum::<usize>()
            + self.stem_tails.iter().map(|t| t.weight_bytes()).sum::<usize>()
            + self.plr_dcn.as_ref().map_or(0, |d| d.weight_bytes())
    }
    /// The matrices run from int8 weights, all networks (network i's prefixed net<i>.).
    pub fn quantized(&self) -> Vec<String> {
        let mut v = self.net.quantized.clone();
        for n in &self.more_nets { v.extend(n.quantized.iter().cloned()); }
        for t in &self.stem_tails { v.extend(t.quantized.iter().cloned()); }
        v
    }
    pub fn n_out(&self) -> usize {
        self.net.n_out
    }
    /// The column names the model reads (raw columns; derived-feature inputs included).
    pub fn columns(&self) -> Vec<String> {
        let mut v: Vec<String> = self
            .manifest
            .get("columns")
            .and_then(|c| c.as_array())
            .map(|a| a.iter().filter_map(|c| c.get("name").and_then(|n| n.as_str()).map(String::from)).collect())
            .unwrap_or_default();
        if let Some(fe) = self.manifest.get("derived_features").and_then(|d| d.get("features")).and_then(|f| f.as_array()) {
            for f in fe {
                if let Some(ins) = f.get("inputs").and_then(|i| i.as_array()) {
                    for c in ins.iter().filter_map(|c| c.as_str()) {
                        if !v.iter().any(|x| x == c) {
                            v.push(c.to_string());
                        }
                    }
                }
            }
        }
        if let Some(features) = self.manifest.get("derived_features").and_then(|d| d.get("features")).and_then(|f| f.as_array()) {
            v.retain(|name| !features.iter().any(|f| f.get("name").and_then(|n| n.as_str()) == Some(name.as_str())));
        }
        if let Some(nt) = &self.native {
            let outs = nt.output_names();
            v.retain(|name| !outs.contains(name));
            for c in nt.columns() {
                if !v.contains(&c) { v.push(c); }
            }
        }
        let mut v = self.prep.raw_columns(v);
        // a pattern section reads its columns from the raw row by name: one the networks do not read is still a raw
        // column of the file (a file without pattern sections lists exactly the columns it did before)
        for name in self.manifest.get(rate_patterns::KEY).and_then(|s| s.as_array()).into_iter().flatten()
            .filter_map(|s| s.get("columns").and_then(|c| c.as_array())).flatten()
            .filter_map(|c| c.get("name").and_then(|n| n.as_str())) {
            if !v.iter().any(|x| x == name) {
                v.push(name.to_string());
            }
        }
        v
    }

    /// Tool 0.7.0: drift of the rows' embedding columns against the file's fingerprints ({} without embeddings).
    pub fn vector_drift(&self, plan: &Plan, rows: &dyn RowSource) -> Result<Json> {
        self.prep.vector_drift(plan, rows)
    }

    pub fn plan(&self, header: &[String]) -> Plan {
        match &self.native {
            Some(nt) => self.prep.plan(&nt.header(header)),
            None => self.prep.plan(header),
        }
    }

    pub fn scratch(&self) -> Scratch {
        let ep_len = if self.ensemble_member_count() >= 2 { BLOCK * self.epistemic_width() } else { 0 };
        Scratch {
            prep: self.prep.scratch(),
            net: self.net.scratch_shared_stem(BLOCK, &self.more_nets, &self.stem_tails),
            acc: vec![0f32; if self.more_nets.is_empty() && self.stem_tails.is_empty() { 0 } else { BLOCK * self.net.n_out }],
            x: vec![0f32; BLOCK * self.prep.width],
            vectors: self.prep.vector_fields().iter().map(|f| vec![0.0; BLOCK * (f.dimension + 1)]).collect(),
            fpos: vec![0u32; if self.shared_pos { BLOCK * (self.net.cont.len() + self.net.coded.len()) } else { 0 }],
            ffrac: vec![0f32; if self.shared_pos { BLOCK * self.net.cont.len() } else { 0 }],
            pbld_v: vec![0f32; if self.shared_pbld.is_some() { BLOCK * self.net.cont.len() } else { 0 }],
            plr_dcn: self.plr_dcn.as_ref().map(|d| d.scratch()),
            w_mean: vec![0f64; ep_len],
            w_m2: vec![0f64; ep_len],
            w_tmp: vec![0f64; if ep_len > 0 { self.epistemic_width() } else { 0 }],
        }
    }

    fn with_tls_scratch<R>(&self, f: impl FnOnce(&mut Scratch) -> R) -> R {
        TLS_SCRATCH.with(|cell| {
            let mut slot = cell.borrow_mut();
            let need_new = match slot.as_ref() {
                Some((id, _)) => *id != self.model_id,
                None => true,
            };
            if need_new {
                *slot = Some((self.model_id, self.scratch()));
            }
            let (_, s) = slot.as_mut().unwrap();
            f(s)
        })
    }

    /// Convenience API for valid raw inputs. Panics on an invalid embedding cell; use try_logits_block for checked
    /// serving inputs.
    pub fn logits_block(&self, plan: &Plan, rows: &dyn RowSource, start: usize, n: usize, s: &mut Scratch, out: &mut [f32]) {
        self.try_logits_block(plan, rows, start, n, s, out).expect("invalid input; use try_logits_block");
    }

    #[inline]
    fn member_epistemic_into(&self, z: &[f32], point: Point, dst: &mut [f64]) {
        match self.task {
            Task::Regression | Task::Count => {
                let (sc, mu) = (self.target_scale, self.target_mean);
                let count = self.task == Task::Count;
                let mut val = if !self.quantiles_trained || point == Point::Mean {
                    if count && self.quantiles_trained && self.count_mean_from_quantiles {
                        let mut sum = 0.0f64;
                        for i in 0..9 {
                            sum += self.target_transform.inverse(z[1 + i] as f64 * sc + mu);
                        }
                        sum / 9.0
                    } else {
                        self.target_transform.inverse(z[0] as f64 * sc + mu)
                    }
                } else {
                    let mut q = [0f32; 9];
                    q.copy_from_slice(&z[1..10]);
                    q.sort_by(|a, b| a.total_cmp(b));
                    self.target_transform.inverse(q[4] as f64 * sc + mu)
                };
                if count && val.is_finite() {
                    val = val.max(0.0);
                }
                dst[0] = val;
            }
            Task::Ranking => {
                dst[0] = z[0] as f64 * self.target_scale + self.target_mean;
            }
            Task::Binary => {
                let pos = self.decision_pos_idx.min(z.len().saturating_sub(1));
                let neg = 1 - pos;
                let zt = |v: f32| match self.temperature {
                    Some(t) => (v / t) as f64,
                    None => v as f64,
                };
                dst[0] = sigmoid(zt(z[pos]) - zt(z[neg]));
            }
            Task::Multiclass | Task::Ordinal => {
                let k = z.len();
                let mut mx = f64::NEG_INFINITY;
                for (i, &zv) in z.iter().enumerate() {
                    let v = match self.temperature {
                        Some(t) => (zv / t) as f64,
                        None => zv as f64,
                    };
                    dst[i] = v;
                    if v > mx {
                        mx = v;
                    }
                }
                let mut s = 0.0f64;
                for v in &mut dst[..k] {
                    let e = (*v - mx).exp();
                    *v = e;
                    s += e;
                }
                if s > 0.0 {
                    for v in &mut dst[..k] {
                        *v /= s;
                    }
                }
            }
            Task::Multilabel => {
                for (i, &zv) in z.iter().enumerate() {
                    let x = match &self.label_temperatures {
                        Some(t) => (zv / t[i]) as f64,
                        None => zv as f64,
                    };
                    dst[i] = sigmoid(x);
                }
            }
            Task::MultiRegression => {
                if let Some(spec) = &self.multi_regression {
                    for (i, &zv) in z.iter().enumerate() {
                        dst[i] = spec.decode(i, zv);
                    }
                }
            }
        }
    }

    pub fn try_logits_block(&self, plan: &Plan, rows: &dyn RowSource, start: usize, n: usize, s: &mut Scratch, out: &mut [f32]) -> Result<()> {
        self.try_logits_and_epistemic_block(plan, rows, start, n, None, s, out, None)
    }

    /// Evaluate logits for `rows[start..start+n]` and, when `epistemic_out` is `Some` and
    /// `self.ensemble_member_count() >= 2`, simultaneously compute online Welford population std
    /// across all ensemble members (`<1%` overhead, bit-exact `out` logits).
    #[allow(clippy::too_many_arguments)]
    pub fn try_logits_and_epistemic_block(
        &self,
        plan: &Plan,
        rows: &dyn RowSource,
        start: usize,
        n: usize,
        point: Option<Point>,
        s: &mut Scratch,
        out: &mut [f32],
        mut epistemic_out: Option<&mut [f64]>,
    ) -> Result<()> {
        let nr;
        let rows: &dyn RowSource = match &self.native {
            Some(nt) if start.checked_add(n).map_or(false, |e| e <= rows.n_rows()) => {
                nr = native_text::NativeRows::new(nt, rows, start, n)?;
                &nr
            }
            _ => rows,
        };
        let w = self.prep.width;
        let no = self.net.n_out;
        let ew = self.epistemic_width();
        let n_members = self.ensemble_member_count();
        if start.checked_add(n).map_or(true, |end| end > rows.n_rows()) || n.checked_mul(no) != Some(out.len()) {
            return Err(err("prediction block shape mismatch"));
        }
        if let Some(ep) = epistemic_out.as_deref_mut() {
            if n.checked_mul(ew) != Some(ep.len()) {
                return Err(err("epistemic output block shape mismatch"));
            }
            if n_members < 2 {
                ep.fill(0.0);
                epistemic_out = None;
            }
        }
        let track_ep = epistemic_out.is_some();
        let eff_point = point.unwrap_or(self.point);
        let mut done = 0;
        while done < n {
            let b = (n - done).min(BLOCK);
            for i in 0..b {
                self.prep.try_row(plan, rows, start + done + i, &mut s.prep, &mut s.x[i * w..(i + 1) * w])?;
                for (row, block) in s.prep.vector_blocks().iter().zip(&mut s.vectors) {
                    block[i * row.len()..(i + 1) * row.len()].copy_from_slice(row);
                }
            }
            let o = &mut out[done * no..(done + b) * no];
            let mut w_count = 0usize;
            if track_ep {
                let need = b * ew;
                if s.w_mean.len() < need {
                    s.w_mean.resize(need, 0.0);
                    s.w_m2.resize(need, 0.0);
                }
                if s.w_tmp.len() < ew {
                    s.w_tmp.resize(ew, 0.0);
                }
                s.w_mean[..need].fill(0.0);
                s.w_m2[..need].fill(0.0);
            }
            let w_mean = &mut s.w_mean;
            let w_m2 = &mut s.w_m2;
            let w_tmp = &mut s.w_tmp;
            let mut push_member = |member_logits: &[f32]| {
                w_count += 1;
                let inv_c = 1.0 / (w_count as f64);
                for r in 0..b {
                    let z = &member_logits[r * no..(r + 1) * no];
                    self.member_epistemic_into(z, eff_point, &mut w_tmp[..ew]);
                    let base = r * ew;
                    for j in 0..ew {
                        let v = w_tmp[j];
                        let d1 = v - w_mean[base + j];
                        let new_m = w_mean[base + j] + d1 * inv_c;
                        w_mean[base + j] = new_m;
                        let d2 = v - new_m;
                        w_m2[base + j] += d1 * d2;
                    }
                }
            };
            if !self.stem_tails.is_empty() {
                // tfp-runtime-0.15 Shared Input Stem: compute shared encoder + vector projections + hidden0 ONCE
                // per block via net0, then evaluate net0's and each tail's private hidden1..head and average logits.
                self.net.forward_stem(&s.x, w, &s.vectors, b, &mut s.net)?;
                self.net.forward_from_stem(b, &mut s.net, o)?;
                if track_ep {
                    push_member(o);
                }
                let check_finite = self.prep.has_vectors();
                for tail in &self.stem_tails {
                    let acc = &mut s.acc[..b * no];
                    tail.forward_from_stem(self.net.ld, check_finite, b, &mut s.net, acc)?;
                    if track_ep {
                        push_member(acc);
                    }
                    for (a, v) in o.iter_mut().zip(acc.iter()) {
                        *a += *v;
                    }
                }
                let k = (1 + self.stem_tails.len()) as f32;
                for a in o.iter_mut() {
                    *a /= k;
                }
            } else {
                let pbld_v_opt: Option<&[f32]> = if let Some(pidx) = self.shared_pbld {
                    let pnet = if pidx == 0 { &self.net } else { &self.more_nets[pidx - 1] };
                    pnet.pbld_values(&s.x, w, b, &mut s.pbld_v);
                    Some(&s.pbld_v)
                } else {
                    None
                };
                let use_vec_pos = self.prep.has_vectors()
                    && self.shared_pos
                    && (!self.net.cont.is_empty() || !self.net.coded.is_empty());
                if self.prep.has_vectors() {
                    if use_vec_pos {
                        self.net.positions(&s.x, w, b, &mut s.fpos, &mut s.ffrac);
                    }
                    let pos_frac = use_vec_pos.then_some((s.fpos.as_slice(), s.ffrac.as_slice()));
                    self.net.forward_vectors_pos_pbld(&s.x, w, &s.vectors, pos_frac, pbld_v_opt, false, b, &mut s.net, o)?;
                    if track_ep {
                        push_member(o);
                    }
                } else if self.shared_pos {
                    // the networks share the encoder, so each row's knot intervals and table rows are found once for all
                    // of them (tfp-model-v3.1; 0.4.5: v3 too)
                    self.net.positions(&s.x, w, b, &mut s.fpos, &mut s.ffrac);
                    if track_ep {
                        self.net.forward_pos_pbld_members(&s.x, w, &s.fpos, &s.ffrac, pbld_v_opt, b, &mut s.net, o, &mut push_member);
                    } else {
                        self.net.forward_pos_pbld(&s.x, w, &s.fpos, &s.ffrac, pbld_v_opt, b, &mut s.net, o);
                    }
                } else if track_ep {
                    self.net.forward_members(&s.x, w, b, &mut s.net, o, &mut push_member);
                } else {
                    self.net.forward(&s.x, w, b, &mut s.net, o);
                }
                if !self.more_nets.is_empty() {
                    // tfp-model-v3: the networks' outputs summed in order in float32, then divided by their count
                    // Networks execute in order; their transient activations can use one workspace.
                    let vec_pos_frac = use_vec_pos.then_some((s.fpos.as_slice(), s.ffrac.as_slice()));
                    for extra in &self.more_nets {
                        let acc = &mut s.acc[..b * no];
                        if self.prep.has_vectors() {
                            extra.forward_vectors_pos_pbld(&s.x, w, &s.vectors, vec_pos_frac, pbld_v_opt, false, b, &mut s.net, acc)?;
                            if track_ep {
                                push_member(acc);
                            }
                        } else if self.shared_pos {
                            if track_ep {
                                extra.forward_pos_pbld_members(&s.x, w, &s.fpos, &s.ffrac, pbld_v_opt, b, &mut s.net, acc, &mut push_member);
                            } else {
                                extra.forward_pos_pbld(&s.x, w, &s.fpos, &s.ffrac, pbld_v_opt, b, &mut s.net, acc);
                            }
                        } else if track_ep {
                            extra.forward_members(&s.x, w, b, &mut s.net, acc, &mut push_member);
                        } else {
                            extra.forward(&s.x, w, b, &mut s.net, acc);
                        }
                        for (a, v) in o.iter_mut().zip(acc.iter()) {
                            *a += *v;
                        }
                    }
                    let k = (1 + self.more_nets.len()) as f32;
                    for a in o.iter_mut() {
                        *a /= k;
                    }
                }
            }
            if let Some(ep) = epistemic_out.as_deref_mut() {
                let dst = &mut ep[done * ew..(done + b) * ew];
                let inv_m = if w_count > 0 { 1.0 / (w_count as f64) } else { 0.0 };
                for i in 0..b * ew {
                    dst[i] = (w_m2[i] * inv_m).max(0.0).sqrt();
                }
            }
            if let (Some(dcn), Some(ds)) = (&self.plr_dcn, s.plr_dcn.as_mut()) {
                dcn.blend_block(&s.x, w, b, no, self.temperature, ds, o);
            }
            if self.prep.has_vectors() && o.iter().any(|v| !v.is_finite()) { return Err(err("nonfinite vector ensemble output")); }
            done += b;
        }
        Ok(())
    }

    /// Raw rows -> network outputs (n x n_out).
    pub fn logits(&self, rows: &dyn RowSource, threads: Threads) -> Vec<f32> {
        self.try_logits(rows, threads).expect("invalid input; use try_logits or predict")
    }

    /// Checked raw-row prediction: an invalid embedding cell (wrong length, not a number, malformed) returns an error,
    /// including in parallel mode.
    pub fn try_logits(&self, rows: &dyn RowSource, threads: Threads) -> Result<Vec<f32>> {
        let (logits, _) = self.try_logits_and_epistemic(rows, None, false, threads)?;
        Ok(logits)
    }

    /// Checked raw-row prediction returning `(logits, epistemic_std)` (empty `epistemic_std` when `!want_epistemic` or `M < 2`).
    pub fn try_logits_and_epistemic(
        &self,
        rows: &dyn RowSource,
        point: Option<Point>,
        want_epistemic: bool,
        threads: Threads,
    ) -> Result<(Vec<f32>, Vec<f64>)> {
        let n = rows.n_rows();
        let no = self.net.n_out;
        let plan = self.plan(rows.header());
        let size = n.checked_mul(no).filter(|n| *n <= format::MAX_OUTPUT_ELEMENTS).ok_or_else(|| err("prediction output bound exceeded"))?;
        let mut out = vec![0f32; size];
        let track_ep = want_epistemic && self.ensemble_member_count() >= 2;
        let ew = self.epistemic_width();
        let mut ep = if track_ep {
            let esize = n.checked_mul(ew).filter(|n| *n <= format::MAX_OUTPUT_ELEMENTS).ok_or_else(|| err("epistemic output bound exceeded"))?;
            vec![0f64; esize]
        } else {
            Vec::new()
        };
        match threads {
            #[cfg(not(feature = "parallel"))]
            Threads::All => {
                let ep_opt = track_ep.then_some(ep.as_mut_slice());
                self.with_tls_scratch(|s| self.try_logits_and_epistemic_block(&plan, rows, 0, n, point, s, &mut out, ep_opt))?;
            }
            Threads::One => {
                let ep_opt = track_ep.then_some(ep.as_mut_slice());
                self.with_tls_scratch(|s| self.try_logits_and_epistemic_block(&plan, rows, 0, n, point, s, &mut out, ep_opt))?;
            }
            #[cfg(feature = "parallel")]
            Threads::All => {
                let tr = task_rows(n);
                if track_ep {
                    out.par_chunks_mut(tr * no.max(1))
                        .zip(ep.par_chunks_mut(tr * ew.max(1)))
                        .with_max_len(1)
                        .enumerate()
                        .try_for_each(|(ci, (chunk, ep_chunk))| {
                            let m = chunk.len() / no.max(1);
                            self.with_tls_scratch(|s| {
                                self.try_logits_and_epistemic_block(&plan, rows, ci * tr, m, point, s, chunk, Some(ep_chunk))
                            })
                        })?;
                } else {
                    // `with_max_len(1)` prevents Rayon from coalescing multiple row chunks onto one worker on
                    // high-core-count CPUs (e.g. 16-32 threads on 1,000-row batches), keeping 1t/8t/32t bit-identical.
                    out.par_chunks_mut(tr * no.max(1)).with_max_len(1).enumerate().try_for_each(|(ci, chunk)| {
                        let m = chunk.len() / no.max(1);
                        self.with_tls_scratch(|s| self.try_logits_block(&plan, rows, ci * tr, m, s, chunk))
                    })?;
                }
            }
        }
        Ok((out, ep))
    }

    /// Ranking: each row's group key, the canonical text of its value in the group column (None when missing or
    /// when the rows have no such column: those rows form one group). Empty for other tasks.
    pub fn groups(&self, rows: &dyn RowSource) -> Vec<Option<String>> {
        let Some(g) = &self.group_column else { return vec![] };
        let idx = rows.header().iter().position(|h| h == g);
        (0..rows.n_rows()).map(|r| idx.and_then(|i| text::canon(rows.cell(r, i)).map(|c| c.into_owned()))).collect()
    }

    /// Network outputs -> answers (predict.py answer_logits); a ranking model puts all rows in one group.
    pub fn answer(&self, logits: Vec<f32>, point: Option<Point>) -> Result<Output> {
        self.answer_groups(logits, point, None)
    }

    /// Network outputs -> answers; `groups`: ranking only, one group key per row (`Model::groups`). A file with the
    /// rate-trees section needs its tree outputs: use `answer_rate`.
    pub fn answer_groups(&self, logits: Vec<f32>, point: Option<Point>, groups: Option<Vec<Option<String>>>) -> Result<Output> {
        self.answer_rate(logits, point, groups, None)
    }

    /// The rate-trees section's outputs (or leaf-wise trees' outputs when a file carries ONLY `leaf_trees`, for
    /// backwards compatibility with callers using `answer_base`). When a file carries BOTH `rate_trees` and
    /// `leaf_trees` (tfp-runtime-0.15), `rate_outputs` returns `rate_trees` and `leaf_outputs` returns `leaf_trees`.
    pub fn rate_outputs(&self, rows: &dyn RowSource, threads: Threads) -> Result<Option<Vec<f64>>> {
        if self.rate.is_none() && self.leaf.is_none() { return Ok(None); }
        let nr;
        let rows: &dyn RowSource = match &self.native {
            Some(nt) => { nr = native_text::NativeRows::new(nt, rows, 0, rows.n_rows())?; &nr }
            None => rows,
        };
        if let Some(rt) = &self.rate { return tree_outputs(rt, rows, threads).map(Some); }
        if let Some(lt) = &self.leaf { return tree_outputs(lt, rows, threads).map(Some); }
        Ok(None)
    }

    /// tfp-runtime-0.15: the leaf-wise trees section's outputs when a file carries BOTH `rate_trees` and `leaf_trees`
    /// (None for files with at most one tree section, where `rate_outputs` carries it).
    pub fn leaf_outputs(&self, rows: &dyn RowSource, threads: Threads) -> Result<Option<Vec<f64>>> {
        let (Some(_), Some(lt)) = (&self.rate, &self.leaf) else { return Ok(None); };
        let nr;
        let rows: &dyn RowSource = match &self.native {
            Some(nt) => { nr = native_text::NativeRows::new(nt, rows, 0, rows.n_rows())?; &nr }
            None => rows,
        };
        tree_outputs(lt, rows, threads).map(Some)
    }

    /// Network outputs (and, for a file with the rate-trees section, the trees' outputs from `rate_outputs` for the
    /// same rows) -> answers. Class tasks blend log-probabilities; regression moves the mean, and the quantiles with
    /// it, before range80. `logits` stay the network outputs. Tree outputs are refused for a file without the section.
    pub fn answer_rate(&self, logits: Vec<f32>, point: Option<Point>, groups: Option<Vec<Option<String>>>,
                       rate: Option<Vec<f64>>) -> Result<Output> {
        self.answer_sections(logits, point, groups, rate, None)
    }

    /// The pattern sections' outputs of a file with them (n x sections, float64, row-major); None for any other file.
    pub fn pattern_outputs(&self, rows: &dyn RowSource, threads: Threads) -> Result<Option<Vec<f64>>> {
        let Some(ps) = &self.patterns else { return Ok(None) };
        let nr;
        let rows: &dyn RowSource = match &self.native {
            Some(nt) => { nr = native_text::NativeRows::new(nt, rows, 0, rows.n_rows())?; &nr }
            None => rows,
        };
        let n = rows.n_rows();
        let d = ps.sections.len();
        let size = n.checked_mul(d).filter(|v| *v <= format::MAX_OUTPUT_ELEMENTS).ok_or_else(|| err("prediction output bound exceeded"))?;
        let plan = ps.plan(rows.header());
        let mut out = vec![0f64; size];
        match threads {
            #[cfg(feature = "parallel")]
            Threads::All => {
                let tr = task_rows(n);
                out.par_chunks_mut(tr * d).enumerate().try_for_each_init(
                    || ps.scratch(),
                    |s, (ci, chunk)| ps.outputs_block(&plan, rows, ci * tr, chunk.len() / d, s, chunk),
                )?;
            }
            _ => {
                let mut s = ps.scratch();
                ps.outputs_block(&plan, rows, 0, n, &mut s, &mut out)?;
            }
        }
        Ok(Some(out))
    }

    /// `answer_rate` plus, for a file with pattern sections, their outputs from `pattern_outputs` for the same rows
    /// (required by such a file, refused by any other). Binary: L = z1 / T - z0 / T (the float32 division), moved by
    /// the rate trees (w L + (1 - w) tree) and then by each section in order; probabilities float32(softmax([0, L])).
    pub fn answer_sections(&self, logits: Vec<f32>, point: Option<Point>, groups: Option<Vec<Option<String>>>,
                           rate: Option<Vec<f64>>, pattern: Option<Vec<f64>>) -> Result<Output> {
        self.answer_base(logits, point, groups, rate, pattern, None)
    }

    /// The linear base of a file with the section (one float64 per row); None for any other file. A non-finite base
    /// is an error.
    pub fn base_outputs(&self, rows: &dyn RowSource, threads: Threads) -> Result<Option<Vec<f64>>> {
        let Some(lb) = &self.base else { return Ok(None) };
        let nr;
        let rows: &dyn RowSource = match &self.native {
            Some(nt) => { nr = native_text::NativeRows::new(nt, rows, 0, rows.n_rows())?; &nr }
            None => rows,
        };
        let n = rows.n_rows();
        if n > format::MAX_OUTPUT_ELEMENTS { return Err(err("prediction output bound exceeded")); }
        let plan = lb.plan(rows.header());
        let mut out = vec![0f64; n];
        match threads {
            #[cfg(feature = "parallel")]
            Threads::All => {
                let tr = task_rows(n);
                out.par_chunks_mut(tr).enumerate().try_for_each(|(ci, chunk)| lb.outputs_block(&plan, rows, ci * tr, chunk))?;
            }
            _ => lb.outputs_block(&plan, rows, 0, &mut out)?,
        }
        Ok(Some(out))
    }

    /// `answer_sections` plus, for a file with the linear base, its base from `base_outputs` for the same rows
    /// (required by such a file, refused by any other): after the target's mean and scale, mean + b and every one of
    /// the nine quantiles + b in float64, so the median, the prediction and range80 move by b. `logits` stay the
    /// network outputs.
    pub fn answer_base(&self, logits: Vec<f32>, point: Option<Point>, groups: Option<Vec<Option<String>>>,
                       rate: Option<Vec<f64>>, pattern: Option<Vec<f64>>, base: Option<Vec<f64>>) -> Result<Output> {
        self.answer_full(logits, point, groups, rate, None, pattern, base)
    }

    /// Full tfp-runtime-0.15 answer composer supporting coexistent `rate_trees` + `leaf_trees` (`rate` + `leaf`),
    /// `rate_patterns`, `linear_base`, `class_cal`, and `signed_log1p`/`yeo_johnson` target transforms.
    pub fn answer_full(
        &self,
        logits: Vec<f32>,
        point: Option<Point>,
        groups: Option<Vec<Option<String>>>,
        rate: Option<Vec<f64>>,
        leaf: Option<Vec<f64>>,
        pattern: Option<Vec<f64>>,
        base: Option<Vec<f64>>,
    ) -> Result<Output> {
        self.answer_full_with_epistemic(logits, point, groups, rate, leaf, pattern, base, None)
    }

    /// `answer_full` plus optional precomputed ensemble `epistemic_std` (`n * epistemic_width()` when `M >= 2`).
    #[allow(clippy::too_many_arguments)]
    pub fn answer_full_with_epistemic(
        &self,
        logits: Vec<f32>,
        point: Option<Point>,
        groups: Option<Vec<Option<String>>>,
        rate: Option<Vec<f64>>,
        leaf: Option<Vec<f64>>,
        pattern: Option<Vec<f64>>,
        base: Option<Vec<f64>>,
        epistemic_std: Option<Vec<f64>>,
    ) -> Result<Output> {
        if logits.len() % self.net.n_out != 0 { return Err(err("logit row shape mismatch")); }
        if logits.iter().any(|v| !v.is_finite()) { return Err(err("nonfinite network output")); }
        let n_rows = if self.net.n_out == 0 { 0 } else { logits.len() / self.net.n_out };
        let lb = match (&self.base, &base) {
            (None, None) => None,
            (Some(_), Some(b)) => {
                if self.task != Task::Regression || b.len() != n_rows || b.iter().any(|v| !v.is_finite()) {
                    return Err(err("invalid/nonfinite linear base"));
                }
                Some(b.as_slice())
            }
            _ => return Err(err("a linear-base file needs its base (Model::base_outputs); other files take none")),
        };
        let ps = match (&self.patterns, &pattern) {
            (None, None) => None,
            (Some(ps), Some(t)) => {
                if t.len() != n_rows * ps.sections.len() || t.iter().any(|v| !v.is_finite()) {
                    return Err(err("invalid/nonfinite pattern-section outputs"));
                }
                Some((ps, t.as_slice()))
            }
            _ => return Err(err("a file with pattern sections needs their outputs (Model::pattern_outputs); other files take none")),
        };
        // Primary tree slot: `rate_trees` if present, else `leaf_trees` (backwards-compatible with single-section callers).
        // Secondary tree slot: `leaf_trees` ONLY when BOTH `rate_trees` and `leaf_trees` coexist (tfp-runtime-0.15).
        let (primary_blend, secondary_blend) = match (&self.rate, &self.leaf) {
            (Some(r), Some(l)) => (
                Some(TreeBlend { weight: r.weight, outputs: r.outputs, residual: false }),
                Some(TreeBlend { weight: l.weight, outputs: l.outputs, residual: l.residual }),
            ),
            (Some(r), None) => (Some(TreeBlend { weight: r.weight, outputs: r.outputs, residual: false }), None),
            (None, Some(l)) => (Some(TreeBlend { weight: l.weight, outputs: l.outputs, residual: l.residual }), None),
            (None, None) => (None, None),
        };
        let rt = match (primary_blend, &rate) {
            (None, None) => None,
            (Some(rt), Some(t)) => {
                if t.len() != n_rows * rt.outputs || t.iter().any(|v| !v.is_finite()) {
                    return Err(err("invalid/nonfinite rate-tree outputs"));
                }
                Some((rt, t.as_slice()))
            }
            _ => return Err(err("a rate-trees file needs its tree outputs (Model::rate_outputs); other files take none")),
        };
        let lt2 = match (secondary_blend, &leaf) {
            (None, None) => None,
            (Some(lt), Some(t)) => {
                if t.len() != n_rows * lt.outputs || t.iter().any(|v| !v.is_finite()) {
                    return Err(err("invalid/nonfinite leaf-tree outputs"));
                }
                Some((lt, t.as_slice()))
            }
            _ => return Err(err("a dual rate+leaf file needs leaf outputs (Model::leaf_outputs); other files take none")),
        };
        let numbers = matches!(self.task, Task::Regression | Task::Count);
        if numbers && point.unwrap_or(self.point) == Point::Median && !self.quantiles_trained {
            return Err(err("median unavailable: quantiles were not trained"));
        }
        let no = self.net.n_out;
        let n = n_rows;
        let mut o = Output {
            n,
            n_out: no,
            ensemble_member_count: self.ensemble_member_count(),
            quantiles_available: numbers && self.quantiles_trained,
            ..Default::default()
        };
        if self.task.is_class() {
            o.probabilities = vec![0f32; n * no];
            o.label = vec![0; n];
            let mut work = vec![0f64; no];
            for r in 0..n {
                let z = &logits[r * no..(r + 1) * no];
                let p = &mut o.probabilities[r * no..(r + 1) * no];
                if lt2.is_none() && self.class_cal.is_none() {
                    // Exact 0.3..0.14 fast path (bit-identical to prior releases!)
                    match (ps, rt) {
                        (Some((ps, po)), _) => {
                            let zt = |v: f32| match self.temperature { Some(t) => v / t, None => v } as f64;
                            let mut l = zt(z[1]) - zt(z[0]);
                            if let Some((rt, t)) = rt {
                                l = if rt.residual {
                                    l + t[r * rt.outputs]
                                } else {
                                    rt.weight * l + (1.0 - rt.weight) * t[r * rt.outputs]
                                };
                            }
                            let k = ps.sections.len();
                            rate_patterns::probabilities(ps.logit(l, &po[r * k..(r + 1) * k]), p);
                        }
                        (None, Some((rt, t))) => {
                            let slice = &t[r * rt.outputs..(r + 1) * rt.outputs];
                            if rt.residual {
                                rate_trees::blend_classes_residual(z, self.temperature, slice, p);
                            } else {
                                rate_trees::blend_classes(z, self.temperature, slice, rt.weight, p);
                            }
                        }
                        (None, None) => softmax_into(z, self.temperature, p),
                    }
                } else {
                    // tfp-runtime-0.15 path: deterministic composition order:
                    // 1) base logits `z / T` -> 2) primary tree (`rate_trees` or `leaf_trees`)
                    // -> 3) secondary `leaf_trees` (when coexisting) -> 4) `rate_patterns` (binary)
                    // -> 5) `class_cal` (`scale * l + bias` -> softmax -> `prob_floor` renorm) -> f32 probs.
                    for i in 0..no {
                        work[i] = match self.temperature { Some(t) => z[i] / t, None => z[i] } as f64;
                    }
                    let apply_tree_logits = |acc: &mut [f64], tb: TreeBlend, slice: &[f64]| {
                        if tb.residual {
                            if slice.len() == 1 && acc.len() == 2 {
                                acc[1] += slice[0];
                            } else {
                                for (a, &b) in acc.iter_mut().zip(slice) {
                                    *a += b;
                                }
                            }
                        } else {
                            log_softmax_f64(acc);
                            let mut lt_v: Vec<f64> = if slice.len() == 1 && acc.len() == 2 {
                                vec![0.0, slice[0]]
                            } else {
                                slice.to_vec()
                            };
                            log_softmax_f64(&mut lt_v);
                            for (a, &b) in acc.iter_mut().zip(&lt_v) {
                                *a = tb.weight * *a + (1.0 - tb.weight) * b;
                            }
                        }
                    };
                    if let Some((tb, t)) = rt {
                        apply_tree_logits(&mut work, tb, &t[r * tb.outputs..(r + 1) * tb.outputs]);
                    }
                    if let Some((tb, t)) = lt2 {
                        apply_tree_logits(&mut work, tb, &t[r * tb.outputs..(r + 1) * tb.outputs]);
                    }
                    if let Some((ps, po)) = ps {
                        let k = ps.sections.len();
                        let l_bin = ps.logit(work[1] - work[0], &po[r * k..(r + 1) * k]);
                        work[0] = 0.0;
                        work[1] = l_bin;
                    }
                    if let Some(cc) = &self.class_cal {
                        for i in 0..no {
                            work[i] = work[i] * cc.scale[i] + cc.bias[i];
                        }
                    }
                    log_softmax_f64(&mut work);
                    for v in &mut work {
                        *v = v.exp();
                    }
                    if let Some(cc) = &self.class_cal {
                        if cc.prob_floor > 0.0 {
                            let mut s = 0.0f64;
                            for v in &mut work {
                                if *v < cc.prob_floor {
                                    *v = cc.prob_floor;
                                }
                                s += *v;
                            }
                            for v in &mut work {
                                *v /= s;
                            }
                        }
                    }
                    for (dst, &src) in p.iter_mut().zip(&work) {
                        *dst = src as f32;
                    }
                }
                let best = if let Some(thr) = self.decision_threshold {
                    let pos = self.decision_pos_idx;
                    if (p[pos] as f64) >= thr { pos } else { 1 - pos }
                } else {
                    let mut b = 0;
                    for i in 1..no {
                        if p[i] > p[b] {
                            b = i;
                        }
                    }
                    b
                };
                o.label[r] = best;
                if let Some(v) = &self.ordinal_values {
                    let (e, g) = expected_grade(p, v);
                    o.expected_grade.push(e);
                    o.grade.push(g);
                }
            }
        } else if self.task == Task::Multilabel {
            o.probabilities = vec![0f32; n * no];
            o.positive = vec![false; n * no];
            for r in 0..n {
                for i in 0..no {
                    let z = logits[r * no + i];
                    let x = match &self.label_temperatures { Some(t) => z / t[i], None => z };
                    let p = sigmoid(x as f64) as f32;
                    o.probabilities[r * no + i] = p;
                    o.positive[r * no + i] = p >= 0.5;
                }
            }
        } else if self.task == Task::Ranking {
            let (sc, mu) = (self.target_scale, self.target_mean);
            o.score = (0..n).map(|r| logits[r * no] as f64 * sc + mu).collect();
            o.prediction = o.score.clone();
            o.group = match groups {
                Some(g) if g.len() == n => g,
                Some(_) => return Err(err("one group key per row is needed")),
                None => vec![None; n],
            };
            o.rank = rank_within(&o.score, &o.group);
        } else if self.task == Task::MultiRegression {
            let spec = self
                .multi_regression
                .as_ref()
                .ok_or_else(|| err("multi_regression model lacks per-head spec"))?;
            o.prediction = Vec::with_capacity(n * no);
            for r in 0..n {
                let z = &logits[r * no..(r + 1) * no];
                for h in 0..no {
                    o.prediction.push(spec.decode(h, z[h]));
                }
            }
        } else {
            let (sc, mu) = (self.target_scale, self.target_mean);
            let point = point.unwrap_or(self.point);
            let count = self.task == Task::Count;
            o.mean = Vec::with_capacity(n);
            o.median = Vec::with_capacity(n);
            o.q9 = Vec::with_capacity(n * 9);
            o.prediction = Vec::with_capacity(n);
            for r in 0..n {
                let z = &logits[r * no..(r + 1) * no];
                let mut mean = z[0] as f64 * sc + mu;
                if !self.quantiles_trained {
                    mean = self.target_transform.inverse(mean);
                    if let Some((tb, t)) = rt {
                        mean = if tb.residual { mean + t[r] } else { rate_trees::blend_mean(mean, t[r], tb.weight) };
                    }
                    if let Some((tb, t)) = lt2 {
                        mean = if tb.residual { mean + t[r] } else { rate_trees::blend_mean(mean, t[r], tb.weight) };
                    }
                    if let Some(b) = lb { mean = mean + b[r]; }   // linear base: the base plus the networks' difference
                    if count && mean.is_finite() { mean = mean.max(0.0); }
                    o.mean.push(mean); o.prediction.push(mean);
                    continue;
                }
                let mut q = [0f32; 9];
                q.copy_from_slice(&z[1..10]);
                q.sort_by(|a, b| a.total_cmp(b));
                let mut qd = [0f64; 9];
                for i in 0..9 {
                    qd[i] = q[i] as f64 * sc + mu;
                }
                if self.target_transform != TargetTransform::None {
                    mean = self.target_transform.inverse(mean);
                    for v in &mut qd {
                        *v = self.target_transform.inverse(*v);
                    }
                }
                if let Some((tb, t)) = rt {
                    // the mean moves to w mean + (1 - w) tree (or mean + tree for residual); the quantiles move with it
                    let moved = if tb.residual { mean + t[r] } else { rate_trees::blend_mean(mean, t[r], tb.weight) };
                    let shift = moved - mean;
                    mean = moved;
                    for v in &mut qd {
                        *v += shift;
                    }
                }
                if let Some((tb, t)) = lt2 {
                    let moved = if tb.residual { mean + t[r] } else { rate_trees::blend_mean(mean, t[r], tb.weight) };
                    let shift = moved - mean;
                    mean = moved;
                    for v in &mut qd {
                        *v += shift;
                    }
                }
                if let Some(b) = lb {
                    // linear base: the mean and the quantiles (so median and range80) move by the row's base
                    mean = mean + b[r];
                    for v in &mut qd {
                        *v = *v + b[r];
                    }
                }
                let s = self.range_scale;
                let mut med = qd[4];
                let (mut lo, mut hi) = (med - s * (med - qd[0]), med + s * (qd[8] - med));
                if count {
                    if self.count_mean_from_quantiles {
                        mean = qd.iter().sum::<f64>() / 9.0;
                    }
                    o.p_zero.push(p_zero(&qd, &self.q9_levels));
                    lo = lo.floor().max(0.0);
                    hi = hi.ceil().max(0.0);
                    mean = mean.max(0.0);
                    for v in &mut qd {
                        *v = v.max(0.0);
                    }
                    med = qd[4];
                }
                o.mean.push(mean);
                o.median.push(med);
                o.q9.extend_from_slice(&qd);
                o.range80.push(lo);
                o.range80.push(hi);
                o.prediction.push(if point == Point::Median { med } else { mean });
            }
        }
        if o.mean.iter().chain(&o.median).chain(&o.q9).chain(&o.prediction).chain(&o.range80).chain(&o.score)
            .any(|v| !v.is_finite())
            || o.probabilities.iter().any(|v| !v.is_finite()) { return Err(err("nonfinite transformed answer")); }
        let n_members = self.ensemble_member_count();
        o.ensemble_member_count = n_members;
        if n_members >= 2 {
            if let Some(mut ep) = epistemic_std {
                let ew = self.epistemic_width();
                if ep.len() != n * ew || ep.iter().any(|v| !v.is_finite() || *v < 0.0) {
                    return Err(err("invalid/nonfinite epistemic_std"));
                }
                // Scale neural epistemic spread by non-residual tree blend weight(s) (weight in [0, 1]):
                // exact for linear Regression/Count blends and proportional neural-share scaling for
                // probability-space classification blends (0.0 at weight=0, unchanged at weight=1, in [0, 0.5]).
                let mut blend_scale = 1.0f64;
                if matches!(
                    self.task,
                    Task::Regression | Task::Count | Task::Binary | Task::Multiclass | Task::Ordinal
                ) {
                    if let Some((tb, _)) = rt {
                        if !tb.residual {
                            blend_scale *= tb.weight.abs();
                        }
                    }
                    if let Some((tb, _)) = lt2 {
                        if !tb.residual {
                            blend_scale *= tb.weight.abs();
                        }
                    }
                }
                if (blend_scale - 1.0).abs() > 0.0 {
                    for v in &mut ep {
                        *v *= blend_scale;
                    }
                }
                o.epistemic_available = true;
                o.epistemic_std = ep;
            }
        }
        o.logits = logits;
        Ok(o)
    }

    pub fn predict(&self, rows: &dyn RowSource, threads: Threads) -> Result<Output> {
        if rows.n_rows() > 1_000_000 || rows.n_rows().checked_mul(self.n_out()).filter(|&v| v <= format::MAX_OUTPUT_ELEMENTS).is_none() {
            return Err(err("prediction batch exceeds limits; use bounded blocks"));
        }
        let groups = if self.task == Task::Ranking { Some(self.groups(rows)) } else { None };
        let rate = self.rate_outputs(rows, threads)?;
        let leaf = self.leaf_outputs(rows, threads)?;
        let pattern = self.pattern_outputs(rows, threads)?;
        let base = self.base_outputs(rows, threads)?;
        let track_ep = self.ensemble_member_count() >= 2;
        let (logits, ep) = self.try_logits_and_epistemic(rows, None, track_ep, threads)?;
        self.answer_full_with_epistemic(logits, None, groups, rate, leaf, pattern, base, track_ep.then_some(ep))
    }

    /// True if this model includes a non-differentiable `leaf_trees` or `rate_trees` section with active tree weight.
    pub fn includes_leaf_trees(&self) -> bool {
        let leaf_active = self.leaf.as_ref().map_or(false, |l| l.residual || l.weight < 1.0);
        let rate_active = self.rate.as_ref().map_or(false, |r| r.weight < 1.0);
        leaf_active || rate_active
    }

    /// Raw numeric column indices and names in `header` (including raw numeric inputs to smooth derived features
    /// and `linear_base` numeric columns).
    pub fn numeric_raw_columns(&self, header: &[String]) -> Vec<(usize, String)> {
        let plan = self.plan(header);
        let mut cols = self.prep.numeric_raw_columns(&plan, header);
        if let Some(lb) = &self.base {
            for name in &lb.names {
                if let Some(idx) = header.iter().rposition(|h| h == name) {
                    if !cols.iter().any(|(i, _)| *i == idx) {
                        cols.push((idx, name.clone()));
                    }
                }
            }
            cols.sort_by_key(|(i, _)| *i);
        }
        cols
    }

    /// Exact analytical reverse-mode input gradient (`d y_hat / d x_raw`) for a single row `r` of `rows`.
    /// Returns `(scalar_output, target_class_or_head_idx, d_raw)` where `d_raw.len() == rows.header().len()`.
    /// If the model includes non-differentiable tree sections (`leaf_trees` / `rate_trees`), returns the exact
    /// gradient of the smooth neural + linear-base stack (callers inspect `includes_leaf_trees()`).
    pub fn grad_row(
        &self,
        rows: &dyn RowSource,
        r: usize,
        target: GradTarget,
        point: Option<Point>,
    ) -> Result<(f64, usize, Vec<f64>)> {
        if r >= rows.n_rows() {
            return Err(err("grad row index out of range"));
        }
        let header = rows.header();
        let nr;
        let (rows_eff, r_eff): (&dyn RowSource, usize) = match &self.native {
            Some(nt) => {
                nr = native_text::NativeRows::new(nt, rows, r, 1)?;
                (&nr, 0)
            }
            None => (rows, r),
        };
        let plan = self.prep.plan(rows_eff.header());
        let w = self.prep.width;
        let no = self.net.n_out;
        let mut s = self.scratch();
        let mut x_row = vec![0f32; w];
        self.prep.try_row(&plan, rows_eff, r_eff, &mut s.prep, &mut x_row)?;
        let vectors_row: Vec<Vec<f32>> = s.prep.vector_blocks().to_vec();

        // Compute single-row logits via the standard forward path for bit-exact forward prediction.
        let mut logits = vec![0f32; no];
        let full_plan = self.plan(header);
        self.try_logits_block(&full_plan, rows, r, 1, &mut s, &mut logits)?;
        // Restore s.prep for row r so `prep.backward_row` sees row r's exact raw & derived intermediates.
        self.prep.try_row(&plan, rows_eff, r_eff, &mut s.prep, &mut x_row)?;

        // Single-row optional sections
        let single_rows = SingleRowSlice { inner: rows, row: r };
        let rate = self.rate_outputs(&single_rows, Threads::One)?;
        let leaf = self.leaf_outputs(&single_rows, Threads::One)?;
        let pattern = self.pattern_outputs(&single_rows, Threads::One)?;
        let base = self.base_outputs(&single_rows, Threads::One)?;
        let groups = if self.task == Task::Ranking { Some(vec![None]) } else { None };
        let out = self.answer_full(logits.clone(), point, groups, rate.clone(), leaf.clone(), pattern.clone(), base)?;

        let mut tree_factor = 1.0f64;
        if let Some(rt) = &self.rate {
            tree_factor *= rt.weight;
        }
        if let Some(lt) = &self.leaf {
            if !lt.residual {
                tree_factor *= lt.weight;
            }
        }

        let mut d_logits = vec![0.0f64; no];
        let (pred_val, resolved_idx, add_linear_base) = match self.task {
            Task::Regression | Task::Count => {
                let (sc, mu) = (self.target_scale, self.target_mean);
                let count = self.task == Task::Count;
                let eff_point = match target {
                    GradTarget::Default => point.unwrap_or(self.point),
                    GradTarget::Mean => Point::Mean,
                    GradTarget::Median => Point::Median,
                    GradTarget::Quantile(qi) => {
                        if !self.quantiles_trained || qi >= 9 {
                            return Err(err("quantile gradient unavailable or index out of range"));
                        }
                        Point::Median
                    }
                    _ => return Err(err("unsupported target_head for regression/count model")),
                };
                if let GradTarget::Quantile(qi) = target {
                    let mut idx_q: [(f32, usize); 9] = std::array::from_fn(|i| (logits[1 + i], 1 + i));
                    idx_q.sort_by(|a, b| a.0.total_cmp(&b.0));
                    let orig_idx = idx_q[qi].1;
                    let val = out.q9[qi];
                    if !(count && val <= 0.0) {
                        d_logits[orig_idx] += self.target_transform.inverse_deriv(logits[orig_idx] as f64 * sc + mu) * sc;
                        if (tree_factor - 1.0).abs() > 0.0 {
                            d_logits[0] += (tree_factor - 1.0) * self.target_transform.inverse_deriv(logits[0] as f64 * sc + mu) * sc;
                        }
                    }
                    (val, qi, !count)
                } else if eff_point == Point::Median {
                    if !self.quantiles_trained {
                        return Err(err("median unavailable: quantiles were not trained"));
                    }
                    let mut idx_q: [(f32, usize); 9] = std::array::from_fn(|i| (logits[1 + i], 1 + i));
                    idx_q.sort_by(|a, b| a.0.total_cmp(&b.0));
                    let orig_idx = idx_q[4].1;
                    let val = out.median[0];
                    if !(count && val <= 0.0) {
                        d_logits[orig_idx] += self.target_transform.inverse_deriv(logits[orig_idx] as f64 * sc + mu) * sc;
                        if (tree_factor - 1.0).abs() > 0.0 {
                            d_logits[0] += (tree_factor - 1.0) * self.target_transform.inverse_deriv(logits[0] as f64 * sc + mu) * sc;
                        }
                    }
                    (val, 4, !count)
                } else {
                    let val = out.mean[0];
                    if !(count && val <= 0.0) {
                        if count && self.quantiles_trained && self.count_mean_from_quantiles {
                            for i in 1..10 {
                                d_logits[i] += self.target_transform.inverse_deriv(logits[i] as f64 * sc + mu) * sc / 9.0;
                            }
                            if (tree_factor - 1.0).abs() > 0.0 {
                                d_logits[0] += (tree_factor - 1.0) * self.target_transform.inverse_deriv(logits[0] as f64 * sc + mu) * sc;
                            }
                        } else {
                            d_logits[0] = tree_factor * self.target_transform.inverse_deriv(logits[0] as f64 * sc + mu) * sc;
                        }
                    }
                    (val, 0, !count)
                }
            }
            Task::Ranking => {
                match target {
                    GradTarget::Default | GradTarget::Mean => {}
                    _ => return Err(err("unsupported target_head for ranking model")),
                }
                d_logits[0] = self.target_scale;
                (out.score[0], 0, false)
            }
            Task::Binary | Task::Multiclass | Task::Ordinal => {
                let inv_t = self.temperature.map_or(1.0f64, |t| 1.0 / (t as f64));
                match target {
                    GradTarget::BinaryLogit => {
                        if self.task != Task::Binary {
                            return Err(err("logit target_head is only supported for binary models"));
                        }
                        let pos = self.decision_pos_idx.min(no - 1);
                        let neg = 1 - pos;
                        let val = (logits[pos] as f64 - logits[neg] as f64) * inv_t;
                        d_logits[pos] = tree_factor * inv_t;
                        d_logits[neg] = -tree_factor * inv_t;
                        (val, pos, false)
                    }
                    GradTarget::ClassLogit(idx) => {
                        if idx >= no {
                            return Err(err("target_class index out of range"));
                        }
                        let val = (logits[idx] as f64) * inv_t;
                        d_logits[idx] = tree_factor * inv_t;
                        (val, idx, false)
                    }
                    GradTarget::ExpectedGrade | GradTarget::Default if self.task == Task::Ordinal => {
                        let vals = self.ordinal_values.as_ref().ok_or_else(|| err("ordinal values missing"))?;
                        let d_p = vals.clone();
                        self.chain_class_prob_grad(&logits, &rate, &leaf, &pattern, &d_p, &mut d_logits);
                        (out.expected_grade[0], usize::MAX, false)
                    }
                    GradTarget::Default | GradTarget::ClassProb(_) => {
                        let idx = match target {
                            GradTarget::ClassProb(c) => {
                                if c >= no {
                                    return Err(err("target_class index out of range"));
                                }
                                c
                            }
                            GradTarget::Default => {
                                if self.task == Task::Binary {
                                    self.decision_pos_idx.min(no - 1)
                                } else {
                                    out.label[0]
                                }
                            }
                            _ => unreachable!(),
                        };
                        let mut d_p = vec![0.0f64; no];
                        d_p[idx] = 1.0;
                        self.chain_class_prob_grad(&logits, &rate, &leaf, &pattern, &d_p, &mut d_logits);
                        (out.probabilities[idx] as f64, idx, false)
                    }
                    _ => return Err(err("unsupported target_head for classification model")),
                }
            }
            Task::Multilabel => {
                let (idx, is_logit) = match target {
                    GradTarget::Default => {
                        let mut best = 0usize;
                        for j in 1..no {
                            if out.probabilities[j] > out.probabilities[best] {
                                best = j;
                            }
                        }
                        (best, false)
                    }
                    GradTarget::ClassProb(c) if c < no => (c, false),
                    GradTarget::ClassLogit(c) if c < no => (c, true),
                    _ => return Err(err("invalid target_head/target_class for multilabel model")),
                };
                let inv_t = self.label_temperatures.as_ref().map_or(1.0f64, |t| 1.0 / (t[idx] as f64));
                if is_logit {
                    d_logits[idx] = inv_t;
                    ((logits[idx] as f64) * inv_t, idx, false)
                } else {
                    let p = out.probabilities[idx] as f64;
                    d_logits[idx] = p * (1.0 - p) * inv_t;
                    (p, idx, false)
                }
            }
            Task::MultiRegression => {
                let spec = self
                    .multi_regression
                    .as_ref()
                    .ok_or_else(|| err("multi_regression model lacks per-head spec"))?;
                let idx = match target {
                    GradTarget::Default => 0,
                    GradTarget::Head(h) if h < no => h,
                    _ => return Err(err("invalid target_head for multi_regression model")),
                };
                let y = logits[idx] as f64 * spec.target_scale[idx] + spec.target_mean[idx];
                let val = out.prediction[idx];
                d_logits[idx] = spec.target_transform[idx].inverse_deriv(y) * spec.target_scale[idx];
                (val, idx, false)
            }
        };

        // Reverse-mode backprop through neural stack (+ optional PLR-DCNv2 side-committee)
        let mut dx_enc = vec![0.0f64; w];
        let mut d_vecs: Vec<Vec<f64>> = self
            .prep
            .vector_fields()
            .iter()
            .map(|f| vec![0.0f64; f.dimension])
            .collect();
        let mut d_logits_main = d_logits.clone();
        if let Some(dcn) = &self.plr_dcn {
            dcn.backward_row(&x_row, self.temperature, &d_logits, &mut dx_enc);
            for c in 0..dcn.out_dim {
                d_logits_main[c] *= dcn.w_main;
            }
        }
        if !self.stem_tails.is_empty() {
            self.net.backward_shared_stem_row_with_vectors(
                &x_row,
                &vectors_row,
                &self.stem_tails,
                &d_logits_main,
                &mut dx_enc,
                &mut d_vecs,
            );
        } else if !self.more_nets.is_empty() {
            let inv_n = 1.0 / ((1 + self.more_nets.len()) as f64);
            let d_net: Vec<f64> = d_logits_main.iter().map(|&v| v * inv_n).collect();
            self.net.backward_row_with_vectors(&x_row, &vectors_row, &d_net, &mut dx_enc, &mut d_vecs);
            for extra in &self.more_nets {
                extra.backward_row_with_vectors(&x_row, &vectors_row, &d_net, &mut dx_enc, &mut d_vecs);
            }
        } else {
            self.net.backward_row_with_vectors(&x_row, &vectors_row, &d_logits_main, &mut dx_enc, &mut d_vecs);
        }

        // Backprop through Prep (+ smooth derived features + split-column vector fields) to raw header columns
        let mut d_raw = vec![0.0f64; rows_eff.header().len()];
        self.prep.backward_row_with_vectors(&plan, rows_eff, r_eff, &s.prep, &dx_enc, &d_vecs, &mut d_raw);
        // Truncate to caller's raw header length (NativeRows appends internal __nt_* columns after caller's header)
        d_raw.truncate(header.len());

        // Add linear_base gradient (exact weights for present finite raw numeric columns)
        if add_linear_base {
            if let Some(lb) = &self.base {
                for (j, name) in lb.names.iter().enumerate() {
                    if let Some(col_idx) = header.iter().rposition(|h| h == name) {
                        let v = text::num(rows.cell(r, col_idx));
                        if v.is_finite() {
                            d_raw[col_idx] += lb.weights[j];
                        }
                    }
                }
            }
        }

        Ok((pred_val, resolved_idx, d_raw))
    }

    /// Chain upstream probability gradient `d_p[0..no]` back through optional `class_cal` (`prob_floor`, `scale`),
    /// softmax, optional tree blend (`rate_trees`, `leaf_trees`, `rate_patterns`), and temperature into `d_logits`.
    fn chain_class_prob_grad(
        &self,
        logits: &[f32],
        rate: &Option<Vec<f64>>,
        leaf: &Option<Vec<f64>>,
        pattern: &Option<Vec<f64>>,
        d_p_final: &[f64],
        d_logits: &mut [f64],
    ) {
        let no = self.net.n_out;
        let inv_t = self.temperature.map_or(1.0f64, |t| 1.0 / (t as f64));
        // Reconstruct exact pre-softmax `work` in f64 matching `answer_full`
        let mut work: Vec<f64> = logits.iter().map(|&z| (z as f64) * inv_t).collect();
        let (primary_blend, secondary_blend) = match (&self.rate, &self.leaf) {
            (Some(r), Some(l)) => (
                Some(TreeBlend { weight: r.weight, outputs: r.outputs, residual: false }),
                Some(TreeBlend { weight: l.weight, outputs: l.outputs, residual: l.residual }),
            ),
            (Some(r), None) => (Some(TreeBlend { weight: r.weight, outputs: r.outputs, residual: false }), None),
            (None, Some(l)) => (Some(TreeBlend { weight: l.weight, outputs: l.outputs, residual: l.residual }), None),
            (None, None) => (None, None),
        };
        let mut tree_factor = 1.0f64;
        let apply_tb = |acc: &mut [f64], tb: TreeBlend, slice: &[f64], factor: &mut f64| {
            if tb.residual {
                if slice.len() == 1 && acc.len() == 2 {
                    acc[1] += slice[0];
                } else {
                    for (a, &b) in acc.iter_mut().zip(slice) {
                        *a += b;
                    }
                }
            } else {
                *factor *= tb.weight;
                log_softmax_f64(acc);
                let mut lt_v: Vec<f64> = if slice.len() == 1 && acc.len() == 2 {
                    vec![0.0, slice[0]]
                } else {
                    slice.to_vec()
                };
                log_softmax_f64(&mut lt_v);
                for (a, &b) in acc.iter_mut().zip(&lt_v) {
                    *a = tb.weight * *a + (1.0 - tb.weight) * b;
                }
            }
        };
        if let (Some(tb), Some(t)) = (primary_blend, rate.as_deref()) {
            apply_tb(&mut work, tb, &t[..tb.outputs], &mut tree_factor);
        }
        if let (Some(tb), Some(t)) = (secondary_blend, leaf.as_deref()) {
            apply_tb(&mut work, tb, &t[..tb.outputs], &mut tree_factor);
        }
        if let (Some(ps), Some(po)) = (&self.patterns, pattern.as_deref()) {
            let k = ps.sections.len();
            let l_bin = ps.logit(work[1] - work[0], &po[..k]);
            work[0] = 0.0;
            work[1] = l_bin;
        }
        if let Some(cc) = &self.class_cal {
            for i in 0..no {
                work[i] = work[i] * cc.scale[i] + cc.bias[i];
            }
        }
        log_softmax_f64(&mut work);
        let p_pre: Vec<f64> = work.iter().map(|v| v.exp()).collect();

        // Backprop through optional prob_floor renorm
        let mut d_p = d_p_final.to_vec();
        if let Some(cc) = &self.class_cal {
            if cc.prob_floor > 0.0 {
                let mut c_vec = vec![0.0f64; no];
                let mut s = 0.0f64;
                for i in 0..no {
                    c_vec[i] = p_pre[i].max(cc.prob_floor);
                    s += c_vec[i];
                }
                let dot_c: f64 = (0..no).map(|i| d_p_final[i] * c_vec[i]).sum();
                for i in 0..no {
                    let d_ci = (d_p_final[i] * s - dot_c) / (s * s);
                    d_p[i] = if p_pre[i] > cc.prob_floor { d_ci } else { 0.0 };
                }
            }
        }

        // Backprop through softmax
        let dot: f64 = (0..no).map(|i| d_p[i] * p_pre[i]).sum();
        let mut d_w: Vec<f64> = (0..no).map(|i| p_pre[i] * (d_p[i] - dot)).collect();

        // Backprop through class_cal.scale
        if let Some(cc) = &self.class_cal {
            for i in 0..no {
                d_w[i] *= cc.scale[i];
            }
        }

        // If rate_patterns collapsed binary work into [0, l_bin] where l_bin = l + pattern_delta:
        if self.patterns.is_some() && no == 2 {
            let dl = d_w[1];
            d_w[0] = -dl;
            d_w[1] = dl;
        }

        // Chain through tree_factor and temperature
        let scale = tree_factor * inv_t;
        for i in 0..no {
            d_logits[i] = d_w[i] * scale;
        }
    }
}

/// Zero-copy 1-row `RowSource` adapter for single-row section evaluation inside `Model::grad_row`.
struct SingleRowSlice<'a> {
    inner: &'a dyn RowSource,
    row: usize,
}
impl RowSource for SingleRowSlice<'_> {
    fn n_rows(&self) -> usize { 1 }
    fn header(&self) -> &[String] { self.inner.header() }
    fn cell(&self, _row: usize, col: usize) -> Cell<'_> { self.inner.cell(self.row, col) }
    fn vector_cell(&self, _row: usize, col: usize) -> vector_field::VectorCell<'_> {
        self.inner.vector_cell(self.row, col)
    }
}

/// The two tree sections' reading interface (`Model::rate_outputs`).
pub trait TreeSection: Sync {
    type Plan: Sync;
    type Scratch: Send;
    fn n_outputs(&self) -> usize;
    fn plan_for(&self, header: &[String]) -> Self::Plan;
    fn scratch_for(&self) -> Self::Scratch;
    fn block(&self, plan: &Self::Plan, rows: &dyn RowSource, start: usize, n: usize, s: &mut Self::Scratch,
         out: &mut [f64]) -> Result<()>;
}

macro_rules! tree_section {
    ($t:ty, $p:ty, $s:ty) => {
    impl TreeSection for $t {
        type Plan = $p;
        type Scratch = $s;
        fn n_outputs(&self) -> usize { self.outputs }
        fn plan_for(&self, header: &[String]) -> $p { self.plan(header) }
        fn scratch_for(&self) -> $s { self.scratch() }
        fn block(&self, plan: &$p, rows: &dyn RowSource, start: usize, n: usize, s: &mut $s, out: &mut [f64]) -> Result<()> {
            self.outputs_block(plan, rows, start, n, s, out)
        }
    }
    };
}
tree_section!(rate_trees::RateTrees, rate_trees::RatePlan, rate_trees::RateScratch);
tree_section!(leaf_trees::LeafTrees, leaf_trees::LeafPlan, leaf_trees::LeafScratch);

fn tree_outputs<T: TreeSection>(rt: &T, rows: &dyn RowSource, threads: Threads) -> Result<Vec<f64>> {
    let n = rows.n_rows();
    let d = rt.n_outputs();
    let size = n.checked_mul(d).filter(|v| *v <= format::MAX_OUTPUT_ELEMENTS).ok_or_else(|| err("prediction output bound exceeded"))?;
    let plan = rt.plan_for(rows.header());
    let mut out = vec![0f64; size];
    match threads {
        #[cfg(feature = "parallel")]
        Threads::All => {
            let tr = task_rows(n);
            out.par_chunks_mut(tr * d).enumerate().try_for_each_init(
                || rt.scratch_for(),
                |s, (ci, chunk)| rt.block(&plan, rows, ci * tr, chunk.len() / d, s, chunk),
            )?;
        }
        _ => {
            let mut s = rt.scratch_for();
            rt.block(&plan, rows, 0, n, &mut s, &mut out)?;
        }
    }
    Ok(out)
}

/// A tree section's blend: the file's weight, the trees' outputs per row, and whether `rule == "residual"`.
#[derive(Clone, Copy)]
pub struct TreeBlend {
    pub weight: f64,
    pub outputs: usize,
    pub residual: bool,
}

/// Logistic function in float64, without overflow (predict.sigmoid).
#[inline]
pub fn sigmoid(x: f64) -> f64 {
    let e = (-x.abs()).exp();
    if x >= 0.0 { 1.0 / (1.0 + e) } else { e / (1.0 + e) }
}

/// Ordinal: (sum of p x values in f64, index of the value nearest to it; ties go to the lower class).
pub fn expected_grade(p: &[f32], values: &[f64]) -> (f64, usize) {
    let e: f64 = p.iter().zip(values).map(|(&a, &b)| a as f64 * b).sum();
    let mut best = 0;
    for j in 1..values.len() {
        if (e - values[j]).abs() < (e - values[best]).abs() {
            best = j;
        }
    }
    (e, best)
}

/// Ranking: 1 = the highest score within its group; equal scores keep input order (predict.rank_within).
pub fn rank_within(score: &[f64], groups: &[Option<String>]) -> Vec<usize> {
    let mut buckets: std::collections::HashMap<&Option<String>, Vec<usize>> = std::collections::HashMap::new();
    for (i, g) in groups.iter().enumerate() {
        buckets.entry(g).or_default().push(i);
    }
    let mut rank = vec![0usize; score.len()];
    for idx in buckets.values_mut() {
        idx.sort_by(|&a, &b| score[b].total_cmp(&score[a]).then(a.cmp(&b)));
        for (r, &i) in idx.iter().enumerate() {
            rank[i] = r + 1;
        }
    }
    rank
}

/// Count: P(y = 0) from the sorted quantiles on the count scale (predict.p_zero): the level at which the quantile
/// curve crosses 0.5, linear between levels, clipped to [0.05, 0.95].
pub fn p_zero(q: &[f64; 9], lv: &[f64]) -> f64 {
    let (lo, hi) = (0.05, 0.95);
    let v = if q[8] <= q[0] {
        if q[0] <= 0.5 { hi } else { lo }
    } else if 0.5 < q[0] {
        lo
    } else if 0.5 > q[8] {
        hi
    } else if 0.5 == q[8] {
        lv[8]
    } else {
        let mut j = 0;
        for k in 0..8 {
            if q[k] <= 0.5 {
                j = k;
            }
        }
        lv[j] + (0.5 - q[j]) * (lv[j + 1] - lv[j]) / (q[j + 1] - q[j])
    };
    v.max(lo).min(hi)
}

/// In-place log-softmax in float64 (numerically stable).
#[inline]
fn log_softmax_f64(z: &mut [f64]) {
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

/// softmax(z / T) in float32 steps as NumPy: z/T, minus the max, exp, divided by the sum.
#[inline]
pub fn softmax_into(z: &[f32], t: Option<f32>, p: &mut [f32]) {
    let k = z.len();
    let mut mx = f32::NEG_INFINITY;
    for i in 0..k {
        let v = match t {
            Some(t) => z[i] / t,
            None => z[i],
        };
        p[i] = v;
        if v > mx {
            mx = v;
        }
    }
    let mut s = 0f32;
    for v in p.iter_mut() {
        *v = ((*v - mx) as f64).exp() as f32;
        s += *v;
    }
    for v in p.iter_mut() {
        *v /= s;
    }
}
