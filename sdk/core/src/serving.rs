//! Validated embedded serving contracts. Legacy model arithmetic is unchanged.
use serde::{
    de::{MapAccess, SeqAccess, Visitor},
    Deserialize, Deserializer,
};
use serde_json::{value::RawValue, Value as J};
use std::{collections::BTreeSet, fmt};
use tfp_rt::{
    dates, err,
    format::{folded_rows, MAX_DIM, MAX_FOLDED_ROWS},
    text::{self, Cell},
    Error, Result, RowSource, VectorCell,
};

/// tfp-serving/1: binary, multiclass and regression models without date inputs.
pub const API: &str = "tfp-runtime-0.6";
/// tfp-serving/2: the ordinal, count, multilabel and ranking tasks, and any model with a date input.
pub const API_V2: &str = "tfp-runtime-0.7";
pub const SCHEMA_V2: &str = "tfp-serving/2";
/// tfp-serving/3 (tool 0.7.0 / SDK 0.8.0): files with embedding columns (tfp-model-v4 vector_fields), with
/// serving/2's task and output semantics plus vector input policies.
pub const API_V3: &str = "tfp-runtime-0.8";
pub const SCHEMA_V3: &str = "tfp-serving/3";
/// tfp-serving/4 (tool 0.8.0 / SDK 0.9.0): every tfp-model-v5 file (per-network layouts, Kronecker-factored hidden
/// layers, the periodic number encoding; embedding columns optional), with serving/2's tasks and outputs and
/// serving/3's embedding policies.
pub const API_V4: &str = "tfp-runtime-0.9";
pub const SCHEMA_V4: &str = "tfp-serving/4";
/// tfp-serving/4 under tfp-runtime-0.10 (tool 0.10.0 / SDK 0.10.0): the same schema and format; every serving/4 file
/// plus embedding projections wider than 32 (multi-label models with many labels), which are valid only under 0.10.
pub const API_V10: &str = "tfp-runtime-0.10";
/// tfp-serving/4 under tfp-runtime-0.11 (tool 0.11.7): every 0.10 file plus the optional file sections `rate_trees`
/// (tfp-rate-trees/1), `leaf_trees` (tfp-leaf-trees/1) and `rate_patterns` (key kind `pattern`), which are valid only
/// under 0.11, so an older reader never half-reads such a file.
pub const API_V11: &str = "tfp-runtime-0.11";
/// tfp-serving/4 under tfp-runtime-0.12 (tool 0.11.9): every 0.11 file plus the optional linear base of a regression
/// file, the manifest key `linear_base` (tfp-linear-base/1) and its array `rate.base.columns`, which are valid only
/// under 0.12: a reader that answered such a file without the section would return the target minus the base.
pub const API_V12: &str = "tfp-runtime-0.12";
/// tfp-serving/4 under tfp-runtime-0.13: every 0.12 file plus optional closed-manifest `derived_features`
/// (`tfp-fe-v1` and `tfp-fe-v2`, including Bet 3 `signed_log1p`, `eq_tol`, `row_stat`), computed from raw request
/// columns before table preparation.
pub const API_V13: &str = "tfp-runtime-0.13";
/// tfp-serving/4 under tfp-runtime-0.14: every 0.13 file plus optional in-file native raw text (`native_text`,
/// `tfp-native-text-v1` with `tfp-text-v1` / `tfp-text-v2` CJK), `PLR-DCNv2` side-committee (`plr_dcn`,
/// `tfp-plr-dcn/1`), and `leaf_trees` `blend.rule = "residual"`.
pub const API_V14: &str = "tfp-runtime-0.14";
/// tfp-serving/4 under tfp-runtime-0.15: every 0.14 file plus wide leaf-wise trees (`leaf_trees`,
/// `tfp-leaf-trees/2`: 2 x u32 per node lifting MAX_INPUTS from 1,024 to 65,536 and MAX_THRESHOLDS from 256 to
/// 65,536). Valid strictly under 0.15+ so older readers refuse `tfp-leaf-trees/2` files cleanly.
pub const API_V15: &str = "tfp-runtime-0.15";
/// tfp-serving/4 under tfp-runtime-0.16: every 0.15 file plus optional embedded zero-dependency pure-Rust
/// neural text encoders (`text_encoders` + `text_enc.*` W4/W8/TBPE1 arrays + `embedded_text` input policies),
/// so models with free-text inputs are 100% self-contained and offline-downloadable.
pub const API_V16: &str = "tfp-runtime-0.16";
/// tfp-serving/4 under tfp-runtime-0.17: every 0.16 file plus coupled multi-target regression
/// (`task: "multi_regression"`, `output_kind: "numeric_vector"`, `2 <= K <= 16` numeric output heads named by
/// `target_columns`, with per-head output normalization/transforms in `manifest.multi_regression`).
pub const API_V17: &str = "tfp-runtime-0.17";
/// The optional file sections' manifest keys (tfp-runtime-0.11 through 0.16).
const SECTION_KEYS: [&str; 3] = ["rate_trees", "leaf_trees", "rate_patterns"];
/// The linear base's manifest key and its one array (tfp-runtime-0.12 through 0.16).
const LINEAR_BASE_KEY: &str = "linear_base";
/// The derived-features manifest key (tfp-runtime-0.13 through 0.16 under serving/4).
const DERIVED_FEATURES_KEY: &str = "derived_features";
/// Why a serving/4 file with derived_features is refused under any older API.
const DERIVED_FEATURES_NEEDS: &str = "derived_features needs tfp-runtime-0.13";
/// The native text section's manifest key (tfp-runtime-0.14+).
const NATIVE_TEXT_KEY: &str = "native_text";
/// Why a file with native_text (or its `ntr<i>.*` arrays) is refused under any older API.
const NATIVE_TEXT_NEEDS: &str = "the native-text section needs tfp-runtime-0.14";
/// Why a native text reader with a projection block is refused: only score-only readers are served.
const NATIVE_BLOCK_REFUSED: &str = "the native-text block is not served";
/// The PLR-DCNv2 side-committee manifest key (tfp-runtime-0.14+).
const PLR_DCN_KEY: &str = "plr_dcn";
/// Why a file with plr_dcn (or its `dcn.*`/`dcn<i>.*` arrays) is refused under any older API.
const PLR_DCN_NEEDS: &str = "the plr_dcn section needs tfp-runtime-0.14";
/// Why a leaf_trees section with `blend.rule == "residual"` is refused under older APIs.
const LEAF_RESIDUAL_NEEDS: &str = "leaf_trees residual blend needs tfp-runtime-0.14";
/// Why a leaf_trees section with `spec == "tfp-leaf-trees/2"` is refused under older APIs.
const LEAF_V2_NEEDS: &str = "tfp-leaf-trees/2 needs tfp-runtime-0.15";
/// Optional per-class logit affine calibration + probability floor manifest key (tfp-runtime-0.15+).
const CLASS_CAL_KEY: &str = "class_cal";
/// The embedded text-encoders manifest key (tfp-runtime-0.16+ under serving/4).
const TEXT_ENCODERS_KEY: &str = "text_encoders";
/// Why a serving/4 file with text_encoders is refused under any older API.
const TEXT_ENCODERS_NEEDS: &str = "text_encoders needs tfp-runtime-0.16";
/// The multi-target regression manifest key (tfp-runtime-0.17 only under serving/4).
const MULTI_REGRESSION_KEY: &str = "multi_regression";
/// Why a serving/4 file with multi_regression is refused under any older API.
const MULTI_REGRESSION_NEEDS: &str = "multi_regression needs tfp-runtime-0.17";

/// Returns an error message if `m` uses any `tfp-runtime-0.15`-only primitive:
/// - `tfp-leaf-trees/2` (65,536 inputs & thresholds)
/// - `R1`: `tfp-fe-v3` (`lookup_te`, `split_prefix_lookup`, `yeo_johnson`)
/// - `R2`: coexistent `rate_trees` + `leaf_trees`
/// - `R3`: `class_cal` (per-class logit affine calibration + prob_floor)
/// - `R4`: `networks.nets[i].ensemble_k > 1` (TabM-style BatchEnsemble rank-1 adapters)
/// - `R5`: `student.spline_tail == "linear"` or `target_transform` in `("signed_log1p", "yeo_johnson")`
/// - `R6`: `tfp-linear-base/2` (`MAX_COLUMNS = 4,096`)
fn rt015_only_reason(m: &J) -> Option<&'static str> {
    if m.get("leaf_trees")
        .and_then(|lt| lt.get("spec"))
        .and_then(J::as_str)
        == Some(tfp_rt::leaf_trees::SPEC_V2)
    {
        return Some(LEAF_V2_NEEDS);
    }
    if m.get("rate_trees").is_some() && m.get("leaf_trees").is_some() {
        return Some("coexistent rate_trees and leaf_trees need tfp-runtime-0.15");
    }
    if m.get(CLASS_CAL_KEY).map_or(false, |v| !v.is_null()) {
        return Some("class_cal needs tfp-runtime-0.15");
    }
    if m.get(LINEAR_BASE_KEY)
        .and_then(|lb| lb.get("spec"))
        .and_then(J::as_str)
        == Some(tfp_rt::linear_base::SPEC_V2)
    {
        return Some("tfp-linear-base/2 needs tfp-runtime-0.15");
    }
    if m.get(DERIVED_FEATURES_KEY)
        .and_then(|df| df.get("version"))
        .and_then(J::as_str)
        == Some(tfp_rt::fe::FE_VERSION_V3)
    {
        return Some("tfp-fe-v3 needs tfp-runtime-0.15");
    }
    if m.get("student")
        .and_then(|s| s.get("spline_tail"))
        .and_then(J::as_str)
        == Some("linear")
        || matches!(
            m.get("target_transform").and_then(J::as_str),
            Some("signed_log1p" | "yeo_johnson")
        )
        || m.get("target_transform_scale").map_or(false, |v| !v.is_null())
        || m.get("target_transform_lambda").map_or(false, |v| !v.is_null())
    {
        return Some("spline_tail/extended target_transform needs tfp-runtime-0.15");
    }
    if m.get("networks")
        .and_then(|n| n.get("nets"))
        .and_then(J::as_array)
        .map_or(false, |nets| {
            nets.iter().any(|net| net.get("ensemble_k").and_then(J::as_u64).unwrap_or(1) > 1)
        })
    {
        return Some("batch ensemble networks need tfp-runtime-0.15");
    }
    if m.get("networks")
        .and_then(|n| n.get("shared_stem"))
        .and_then(J::as_bool)
        == Some(true)
    {
        return Some("shared_stem needs tfp-runtime-0.15");
    }
    if m.get("decision_threshold").map_or(false, |v| !v.is_null()) {
        return Some("decision_threshold needs tfp-runtime-0.15");
    }
    None
}
const FORMAT_V5: &str = "tfp-model-v5";
/// Every runtime API this SDK reads (bundle receipts and info.supported_runtime_apis).
pub const RUNTIME_APIS: [&str; 13] = [
    "tfp-runtime-0.4",
    API,
    API_V2,
    API_V3,
    API_V4,
    API_V10,
    API_V11,
    API_V12,
    API_V13,
    API_V14,
    API_V15,
    API_V16,
    API_V17,
];
const SAFE_INTEGER: u64 = 9_007_199_254_740_991;
/// tfp-datetime/1 date parts: these, optionally followed by hour.
const DATE_PARTS: [&str; 5] = ["epoch_days", "year", "month", "day", "dayofweek"];

/// A date cell with a non-zero numeric UTC offset: the whole request is refused.
pub fn offset_error(column: &str) -> Error {
    err(format!(
        "DATETIME_TIMEZONE_UNSUPPORTED: {column}: numeric-offset datetime strings are not preserved; supply UTC datetime values"
    ))
}
/// A ranking row whose group (or candidate) is absent, null, blank or not a scalar.
pub fn ranking_error(column: &str) -> Error {
    err(format!(
        "RANKING_METADATA_MISSING: {column}: ranking rows need a nonblank scalar group value"
    ))
}

pub struct Contract {
    pub json: J,
    pub labels: Vec<J>,
    pub positive: Option<usize>,
    /// The contract's runtime API: 0.6 (serving/1), 0.7 (serving/2), 0.8 (serving/3) or 0.9 / 0.10 (serving/4).
    pub runtime_api: &'static str,
    /// tfp-serving/2 date inputs, read under tfp-datetime/1: (raw input position, fitted column position, name, fitted formats).
    pub datetime: Vec<(usize, usize, String, Vec<String>)>,
    /// tfp-serving/2 ranking: the group column, then the candidate column when the model has one.
    pub ranking: Vec<String>,
    /// SDK 0.13.1 hosted text inputs (the exporter `_hosted_text_inputs`): (embedding field `<c>__emb`, raw
    /// text column `<c>`) per input the contract lists as text with a `text_encoding`.
    pub hosted_text: Vec<(String, String)>,
    columns: Vec<Policy>,
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Numeric,
    Categorical,
    Datetime,
    Vector,
    /// SDK 0.13.1: a hosted text input `<c>` (kind text with `text_encoding`): the session reads its embedding field
    /// `<c>__emb` at this position, as a Vector input; the text `<c>` is read by name (lib.rs `vector_absence`).
    HostedText,
    /// SDK 0.14.0: an in-file native text reader's raw column (`tfp-runtime-0.14`): any string, number or boolean; never invalid.
    Text,
}
struct Policy {
    name: String,
    kind: Kind,
    accepted: u8,
    absent_error: bool,
    null_error: bool,
    invalid_error: bool,
}

fn object<'a>(v: &'a J, allowed: &[&str]) -> Result<&'a serde_json::Map<String, J>> {
    let o = v
        .as_object()
        .ok_or_else(|| err("contract field must be an object"))?;
    if o.keys().any(|k| !allowed.contains(&k.as_str())) {
        return Err(err("unsupported contract field"));
    }
    Ok(o)
}
fn array(v: &J) -> Result<&Vec<J>> {
    v.as_array()
        .ok_or_else(|| err("contract field must be an array"))
}
fn integer(v: &J) -> Result<usize> {
    v.as_u64()
        .and_then(|n| usize::try_from(n).ok())
        .ok_or_else(|| err("invalid contract integer"))
}
/// A vector projection is 32 wide; under tfp-runtime-0.10 (tool 0.10.0) it may be wider (multi-label), up to its
/// field's length and 4096, or 0: no projection, the standardised vector itself enters the first layer (no arrays).
fn projection_ok(width: usize, dimension: usize, wide: bool) -> bool {
    width == 32 || (wide && (width == 0 || (32 < width && width <= dimension.min(4096))))
}
fn error_policy(v: &J) -> Result<bool> {
    match v.as_str() {
        Some("error") => Ok(true),
        Some("as_missing") => Ok(false),
        _ => Err(err("unsupported missing/invalid policy")),
    }
}

// Projecting an allowlist of keys is insufficient when an ignored scalar can
// itself contain an object. Validate the types of every retained fitted field.
fn fitted(m: &J) -> Result<()> {
    for (key, allowed) in [
        ("point", &["mean", "median"][..]),
        ("target_transform", &["none", "log1p", "signed_log1p", "yeo_johnson"][..]),
        ("precision", &["8-bit"][..]),
    ] {
        if let Some(v) = m.get(key) {
            if !v.as_str().map_or(false, |s| allowed.contains(&s)) {
                return Err(err(format!("invalid fitted {key}")));
            }
        }
    }
    if let Some(v) = m.get("target_transform_scale").filter(|v| !v.is_null()) {
        if !v.as_f64().map_or(false, |x| x.is_finite() && x > 0.0) {
            return Err(err("invalid fitted target_transform_scale"));
        }
    }
    if let Some(v) = m.get("target_transform_lambda").filter(|v| !v.is_null()) {
        if !v.as_f64().map_or(false, |x| x.is_finite()) {
            return Err(err("invalid fitted target_transform_lambda"));
        }
    }
    if let Some(v) = m["student"].get("spline_tail").filter(|v| !v.is_null()) {
        if !matches!(v.as_str(), Some("clamp" | "linear")) {
            return Err(err("invalid fitted network spline_tail"));
        }
    }
    if m.get("quantiles_trained")
        .map_or(false, |v| !v.is_boolean())
    {
        return Err(err("invalid fitted quantiles_trained"));
    }
    if let Some(classes) = m.get("classes").filter(|v| !v.is_null()) {
        for c in array(classes)? {
            if !c.as_str().map_or(false, |s| !s.is_empty()) {
                return Err(err("invalid fitted canonical class"));
            }
        }
    }
    let st = &m["student"];
    for (o, keys) in [
        (st, &["continuous", "coded"][..]),
        (&m["impute"], &["numeric", "indicators"][..]),
    ] {
        for key in keys {
            for v in array(&o[*key])? {
                integer(v)?;
            }
        }
    }
    for key in ["target_mean", "target_scale"] {
        if !st[key].as_f64().map_or(false, |v| v.is_finite()) {
            return Err(err(format!("invalid fitted {key}")));
        }
    }
    for values in [Some(&m["impute"]["median"]), st.get("q9_levels")]
        .into_iter()
        .flatten()
    {
        for v in array(values)? {
            if !v.as_f64().map_or(false, |v| v.is_finite()) {
                return Err(err("invalid fitted numeric list"));
            }
        }
    }
    for c in array(&m["columns"])? {
        if c["kind"] == "categorical" {
            let mut distinct = BTreeSet::new();
            for v in array(&c["vocab"])? {
                let text = v.as_str().ok_or_else(|| err("invalid fitted vocabulary"))?;
                if !distinct.insert(text) {
                    return Err(err("duplicate fitted vocabulary entry"));
                }
            }
        }
    }
    Ok(())
}

// Ordinary Value parsing keeps the last duplicate key. Embedded contracts must
// have one unambiguous meaning across producer and reader implementations.
struct Unique(J);
impl<'de> Deserialize<'de> for Unique {
    fn deserialize<D: Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = Unique;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("finite JSON")
            }
            fn visit_bool<E>(self, v: bool) -> std::result::Result<Unique, E> {
                Ok(Unique(J::Bool(v)))
            }
            fn visit_i64<E>(self, v: i64) -> std::result::Result<Unique, E> {
                Ok(Unique(v.into()))
            }
            fn visit_u64<E>(self, v: u64) -> std::result::Result<Unique, E> {
                Ok(Unique(v.into()))
            }
            fn visit_f64<E: serde::de::Error>(self, v: f64) -> std::result::Result<Unique, E> {
                serde_json::Number::from_f64(v)
                    .map(|n| Unique(J::Number(n)))
                    .ok_or_else(|| E::custom("nonfinite metadata"))
            }
            fn visit_str<E>(self, v: &str) -> std::result::Result<Unique, E> {
                Ok(Unique(J::String(v.into())))
            }
            fn visit_string<E>(self, v: String) -> std::result::Result<Unique, E> {
                Ok(Unique(J::String(v)))
            }
            fn visit_unit<E>(self) -> std::result::Result<Unique, E> {
                Ok(Unique(J::Null))
            }
            fn visit_seq<A: SeqAccess<'de>>(
                self,
                mut a: A,
            ) -> std::result::Result<Unique, A::Error> {
                let mut out = Vec::new();
                while let Some(Unique(v)) = a.next_element()? {
                    out.push(v);
                }
                Ok(Unique(J::Array(out)))
            }
            fn visit_map<A: MapAccess<'de>>(
                self,
                mut a: A,
            ) -> std::result::Result<Unique, A::Error> {
                let mut out = serde_json::Map::new();
                while let Some((k, Unique(v))) = a.next_entry::<String, Unique>()? {
                    if out.insert(k, v).is_some() {
                        return Err(serde::de::Error::custom("duplicate model metadata key"));
                    }
                }
                Ok(Unique(J::Object(out)))
            }
        }
        d.deserialize_any(V)
    }
}

#[derive(Deserialize)]
struct RawHeader {
    manifest: RawManifest,
}
#[derive(Deserialize)]
struct RawManifest {
    serving: RawServing,
}
#[derive(Deserialize)]
struct RawServing {
    #[serde(default)]
    classes: Vec<RawClass>,
}
#[derive(Deserialize)]
struct RawClass {
    label: RawLabel,
}
#[derive(Deserialize)]
struct RawLabel {
    value: Box<RawValue>,
}
fn check_label_tokens(header: &[u8]) -> Result<()> {
    let raw: RawHeader =
        serde_json::from_slice(header).map_err(|e| err(format!("typed labels: {e}")))?;
    for class in raw.manifest.serving.classes {
        let token = class.label.value.get();
        let digits = token.strip_prefix('-').unwrap_or(token);
        if !digits.is_empty()
            && digits.bytes().all(|c| c.is_ascii_digit())
            && digits.parse::<u64>().map_or(true, |n| n > SAFE_INTEGER)
        {
            return Err(err(
                "integer label is outside the exact JavaScript integer range",
            ));
        }
    }
    Ok(())
}
fn label(v: &J) -> Result<J> {
    object(v, &["type", "value"])?;
    let x = &v["value"];
    let valid = match v["type"].as_str() {
        Some("string" | "decimal" | "date" | "time" | "timestamp") => x.is_string(),
        Some("boolean") => x.is_boolean(),
        Some("integer") => x
            .as_i64()
            .map_or(false, |n| n.unsigned_abs() <= SAFE_INTEGER),
        Some("number") => {
            x.as_f64().map_or(false, |n| n.is_finite())
                && x.as_i64()
                    .map_or(true, |n| n.unsigned_abs() <= SAFE_INTEGER)
                && x.as_u64().map_or(true, |n| n <= SAFE_INTEGER)
        }
        _ => false,
    };
    if !valid {
        return Err(err("unsupported or inexact typed class label"));
    }
    Ok(x.clone())
}

/// The typed classes of a binary or multiclass contract and its event class (tfp-serving/1 and /2 alike).
fn class_outputs(s: &J, m: &J, task: &str) -> Result<(Vec<J>, Option<usize>)> {
    let labels = typed_classes(s, m, task)?;
    let positive = match s["output_kind"].as_str() {
        Some("event_probability") if task == "binary" => {
            let index = integer(&s["positive_class_index"])?;
            if index >= labels.len() {
                return Err(err("positive class index is out of range"));
            }
            Some(index)
        }
        Some("class_label") if s.get("positive_class_index").is_none() => None,
        _ => return Err(err("unsupported or contradictory output kind")),
    };
    Ok((labels, positive))
}
/// serving.classes against the fitted canonical classes: count, order and typed labels.
fn typed_classes(s: &J, m: &J, task: &str) -> Result<Vec<J>> {
    let classes = array(&s["classes"])?;
    let canonical = array(&m["classes"])?;
    if classes.len() != canonical.len()
        || integer(&m["student"]["n_classes"])? != classes.len()
        || (task == "binary" && classes.len() != 2)
        || (task == "multiclass" && classes.len() < 3)
        || (task == "ordinal" && classes.len() < 2)
    {
        return Err(err("contract class count differs from fitted outputs"));
    }
    let mut labels = Vec::with_capacity(classes.len());
    for (index, c) in classes.iter().enumerate() {
        object(c, &["index", "canonical", "label"])?;
        if integer(&c["index"])? != index || c["canonical"] != canonical[index] {
            return Err(err(
                "contract class indices/order differ from fitted outputs",
            ));
        }
        labels.push(label(&c["label"])?);
    }
    Ok(labels)
}

impl Contract {
    fn from_manifest(m: &J) -> Result<Self> {
        let schema = &m["serving"]["schema"];
        if *schema != SCHEMA_V3 && *schema != SCHEMA_V4 && m.get("vector_fields").is_some() {
            return Err(err("vector fields require serving/3"));
        }
        if *schema == SCHEMA_V2 || *schema == SCHEMA_V3 || *schema == SCHEMA_V4 {
            return Self::from_manifest_v2(m);
        }
        let s = &m["serving"];
        object(
            s,
            &[
                "schema",
                "runtime_api",
                "input_columns",
                "task",
                "output_kind",
                "classes",
                "positive_class_index",
                "preprocessing",
            ],
        )?;
        if s["schema"] != "tfp-serving/1" || s["runtime_api"] != API || s["task"] != m["task"] {
            return Err(err("unsupported or contradictory serving contract"));
        }
        let task = s["task"]
            .as_str()
            .ok_or_else(|| err("invalid contract task"))?;
        if !matches!(task, "binary" | "multiclass" | "regression")
            || m.get("derived_features").is_some()
        {
            return Err(err("task or derived-input contract is not qualified"));
        }
        let names = array(&s["input_columns"])?;
        let fitted = array(&m["columns"])?;
        let prep = &s["preprocessing"];
        object(prep, &["schema", "columns", "extra_columns"])?;
        if prep["schema"] != "tfp-preprocess/1" || prep["extra_columns"] != "ignore" {
            return Err(err("unsupported preprocessing contract"));
        }
        let policies = array(&prep["columns"])?;
        if names.is_empty() || names.len() != fitted.len() || names.len() != policies.len() {
            return Err(err("contract input inventory differs from fitted features"));
        }
        let mut distinct = BTreeSet::new();
        let mut columns = Vec::with_capacity(names.len());
        for ((name, c), p) in names.iter().zip(fitted).zip(policies) {
            let name = name
                .as_str()
                .filter(|n| !n.is_empty())
                .ok_or_else(|| err("invalid contract input name"))?;
            if !distinct.insert(name) || c["name"] != name || p["name"] != name {
                return Err(err(
                    "contract input order/names differ from fitted features",
                ));
            }
            let categorical = match c["kind"].as_str() {
                Some("numeric") => false,
                Some("categorical") => true,
                _ => return Err(err("datetime/input kind is not qualified")),
            };
            let kind = if categorical {
                Kind::Categorical
            } else {
                Kind::Numeric
            };
            object(
                p,
                if categorical {
                    &[
                        "name",
                        "accepted_types",
                        "absent",
                        "null",
                        "invalid",
                        "unseen",
                    ]
                } else {
                    &["name", "accepted_types", "absent", "null", "invalid"]
                },
            )?;
            if categorical && p["unseen"] != "as_unseen" {
                return Err(err("unseen categorical policy is not qualified"));
            }
            let mut accepted = 0u8;
            for t in array(&p["accepted_types"])? {
                let bit = match t.as_str() {
                    Some("string") => 1,
                    Some("number") => 2,
                    Some("boolean") => 4,
                    _ => return Err(err("unsupported accepted input type")),
                };
                if accepted & bit != 0 {
                    return Err(err("duplicate accepted input type"));
                }
                accepted |= bit;
            }
            if accepted == 0 {
                return Err(err("accepted input types are empty"));
            }
            columns.push(Policy {
                name: name.into(),
                kind,
                accepted,
                absent_error: error_policy(&p["absent"])?,
                null_error: error_policy(&p["null"])?,
                invalid_error: error_policy(&p["invalid"])?,
            });
        }
        let mut labels = Vec::new();
        let mut positive = None;
        match task {
            "regression" => {
                if s["output_kind"] != "numeric_value"
                    || s.get("classes").is_some()
                    || s.get("positive_class_index").is_some()
                {
                    return Err(err("regression contract contradicts its output"));
                }
            }
            _ => (labels, positive) = class_outputs(s, m, task)?,
        }
        Ok(Self {
            json: s.clone(),
            labels,
            positive,
            runtime_api: API,
            datetime: Vec::new(),
            ranking: Vec::new(),
            hosted_text: Vec::new(),
            columns,
        })
    }
    /// tfp-serving/2, /3 and /4: the union of the reference exporter checks (public_export._fitted_fields,
    /// datetime_v1.check_fitted_column) and strict serving verifier, so every
    /// reader refuses the same files. Each input policy is exactly the one the exporter writes for its kind.
    fn from_manifest_v2(m: &J) -> Result<Self> {
        let s = &m["serving"];
        let v3 = s["schema"] == SCHEMA_V3;
        let v4 = s["schema"] == SCHEMA_V4;
        // serving/3: always embedding columns; serving/4: when the v5 file has them.
        let vectors = v3 || (v4 && m.get("vector_fields").is_some());
        let task = s["task"]
            .as_str()
            .ok_or_else(|| err("invalid contract task"))?;
        let extra: &[&str] = match task {
            "binary" | "multiclass" | "regression" => &["classes", "positive_class_index"],
            "ordinal" => &["classes", "values"],
            "multilabel" | "multi_regression" => &["target_columns"],
            "ranking" => &["group_column", "candidate_column"],
            _ => &[],
        };
        let mut allowed = vec![
            "schema",
            "runtime_api",
            "input_columns",
            "task",
            "output_kind",
            "preprocessing",
        ];
        allowed.extend_from_slice(extra);
        object(s, &allowed)?;
        // serving/4 is read under 0.9 (tool 0.8.0), 0.10 (tool 0.10.0: also wide projections, raw_field_inputs),
        // 0.11 (tool 0.11.7: also the optional file sections), 0.12 (tool 0.11.9: also the linear base),
        // 0.13 (also derived_features: tfp-fe-v1 / tfp-fe-v2), 0.14 (native_text, plr_dcn, leaf_trees residual),
        // 0.15 (tfp-leaf-trees/2, R1-R6, shared_stem, decision_threshold), 0.16 (embedded text encoders),
        // or 0.17 (multi_regression / numeric_vector, K <= 16 numeric heads).
        let (schema, apis): (&str, &[&'static str]) = if v4 {
            (SCHEMA_V4, &[API_V4, API_V10, API_V11, API_V12, API_V13, API_V14, API_V15, API_V16, API_V17])
        } else if v3 {
            (SCHEMA_V3, &[API_V3])
        } else {
            (SCHEMA_V2, &[API_V2])
        };
        if v4 != (m["format"] == FORMAT_V5) {
            return Err(err("tfp-serving/4 is the contract of tfp-model-v5 files, and only of them"));
        }
        let api = apis.iter().copied().find(|a| s["runtime_api"] == *a);
        let Some(api) = api.filter(|_| s["schema"] == schema && s["task"] == m["task"]) else {
            return Err(err("unsupported or contradictory serving contract"));
        };
        if (task == "multi_regression" || m.get(MULTI_REGRESSION_KEY).is_some()) && api != API_V17 {
            return Err(err(MULTI_REGRESSION_NEEDS));
        }
        if m.get(TEXT_ENCODERS_KEY).is_some() && !matches!(api, API_V16 | API_V17) {
            return Err(err(TEXT_ENCODERS_NEEDS));
        }
        if let Some(reason) = rt015_only_reason(m) {
            if !matches!(api, API_V15 | API_V16 | API_V17) {
                return Err(err(reason));
            }
        }
        if m.get(NATIVE_TEXT_KEY).is_some() && !matches!(api, API_V14 | API_V15 | API_V16 | API_V17) {
            return Err(err(NATIVE_TEXT_NEEDS));
        }
        if m.get(PLR_DCN_KEY).is_some() && !matches!(api, API_V14 | API_V15 | API_V16 | API_V17) {
            return Err(err(PLR_DCN_NEEDS));
        }
        if m.get("leaf_trees")
            .and_then(|lt| lt.get("blend"))
            .and_then(|b| b.get("rule"))
            .and_then(J::as_str)
            == Some("residual")
            && !matches!(api, API_V14 | API_V15 | API_V16 | API_V17)
        {
            return Err(err(LEAF_RESIDUAL_NEEDS));
        }
        if m.get(LINEAR_BASE_KEY).is_some() && !matches!(api, API_V12 | API_V13 | API_V14 | API_V15 | API_V16 | API_V17) {
            return Err(err(LINEAR_BASE_NEEDS));
        }
        if SECTION_KEYS.iter().any(|k| m.get(*k).is_some())
            && !matches!(api, API_V11 | API_V12 | API_V13 | API_V14 | API_V15 | API_V16 | API_V17)
        {
            return Err(err("the rate-trees, leaf-trees and pattern sections need tfp-runtime-0.11"));
        }
        if m.get(DERIVED_FEATURES_KEY).is_some() && !matches!(api, API_V13 | API_V14 | API_V15 | API_V16 | API_V17) {
            return Err(err(DERIVED_FEATURES_NEEDS));
        }
        let new_task = matches!(task, "ordinal" | "count" | "multilabel" | "ranking" | "multi_regression");
        if !(new_task || matches!(task, "binary" | "multiclass" | "regression")) {
            return Err(err("task or derived-input contract is not qualified"));
        }
        let fitted = array(&m["columns"])?;
        let derived_spec = match m.get(DERIVED_FEATURES_KEY) {
            Some(v) => Some(derived_features_spec(v)?),
            None => None,
        };
        // a contract's inputs are the raw fitted columns: a pattern section may read only those (the rate trees refer
        // to them by index)
        if let Some(secs) = m.get("rate_patterns") {
            let derived: BTreeSet<&str> = derived_spec
                .as_ref()
                .map(|fe| fe.features.iter().map(|f| f.name.as_str()).collect())
                .unwrap_or_default();
            let raw_fitted: BTreeSet<&str> = fitted
                .iter()
                .filter_map(|c| c["name"].as_str())
                .filter(|n| !derived.contains(n))
                .collect();
            for sec in array(secs)? {
                if !array(&sec["columns"])?.iter().all(|c| c["name"].as_str().map_or(false, |n| raw_fitted.contains(n))) {
                    return Err(err("a pattern section column is not a fitted input"));
                }
            }
        }
        native_readers(m)?;
        let (raw, raw_derived_text_like, n_non_vector) = if vectors {
            raw_field_inputs(m)?
        } else if let Some(fe) = &derived_spec {
            let (r, tl) = raw_derived_inputs(fitted, fe)?;
            let n = r.len();
            (r, tl, n)
        } else {
            let n = fitted.len();
            (fitted.clone(), BTreeSet::new(), n)
        };
        // SDK 0.14.0 native text (tfp-runtime-0.14): the request sends the readers' text columns, never their outputs.
        // For "both" files (in_file reader + hosted embedding `<c>__emb` on one column), `<c>` appears once in the
        // contract at the hosted place while the session header also holds `<c>` at the reader's place (`session`).
        let merged = merged_text_inputs(m, &raw);
        let session = native_inputs(m, raw.clone(), n_non_vector, &BTreeSet::new())?;
        let raw = native_inputs(m, raw, n_non_vector, &merged)?;
        if !vectors && m.get("feature_layout").is_some() {
            return Err(err("feature_layout belongs to embedding columns"));
        }
        if vectors {
            object(&m["feature_layout"], &["width"])?;
            let width = fitted.iter().try_fold(0usize, |n, c| {
                let count = if c["kind"] == "datetime" {
                    array(&c["parts"])?.len()
                } else {
                    1
                };
                n.checked_add(count)
                    .ok_or_else(|| err("feature width overflow"))
            })?;
            if integer(&m["feature_layout"]["width"])? != width {
                return Err(err("portable feature layout width mismatch"));
            }
        }
        // The one reader pair a model needs (public_export.required_runtime_api): a binary, multiclass or
        // regression model without date inputs is tfp-serving/1, so 0.6 readers keep reading it.
        if !v3 && !v4 && !new_task && !fitted.iter().any(|c| c["kind"] == "datetime") {
            return Err(err("unsupported or contradictory serving contract"));
        }
        let names = array(&s["input_columns"])?;
        let prep = &s["preprocessing"];
        object(prep, &["schema", "columns", "extra_columns"])?;
        if prep["schema"] != "tfp-preprocess/1" || prep["extra_columns"] != "ignore" {
            return Err(err("unsupported preprocessing contract"));
        }
        let policies = array(&prep["columns"])?;
        if names.is_empty() || names.len() != raw.len() || names.len() != policies.len() {
            return Err(err("contract input inventory differs from fitted features"));
        }
        let mut distinct = BTreeSet::new();
        let mut columns = Vec::with_capacity(names.len());
        let mut datetime = Vec::new();
        let mut hosted_text = Vec::new();
        for (i, ((name, c), p)) in names.iter().zip(&raw).zip(policies).enumerate() {
            let name = name
                .as_str()
                .filter(|n| !n.is_empty())
                .ok_or_else(|| err("invalid contract input name"))?;
            // SDK 0.16+ embedded text: self-contained pure-Rust in-file encoder (`embedded_text` policy, downloadable).
            if vectors && c["kind"] == "vector" && p.get("embedded_text").is_some() {
                if !matches!(api, API_V16 | API_V17) {
                    return Err(err(TEXT_ENCODERS_NEEDS));
                }
                let field = c["name"].as_str().unwrap_or_default();
                if !distinct.insert(name) || p["name"] != name || !embedded_text_policy(m, name, field, p) {
                    return Err(err("invalid embedded text input"));
                }
                columns.push(Policy {
                    name: field.into(),
                    kind: Kind::HostedText,
                    accepted: 9,
                    absent_error: true,
                    null_error: false,
                    invalid_error: true,
                });
                continue;
            }
            // SDK 0.13.1 hosted text (public_export `_hosted_text_inputs`): the contract lists the raw text column
            // `<c>` (kind text, its policy carrying `text_encoding`) where the file has its embedding field
            // `<c>__emb`; checked against the field (hosted_text_policy) and read as that field.
            if vectors && c["kind"] == "vector" && p.get("text_encoding").is_some() {
                let field = c["name"].as_str().unwrap_or_default();
                if !distinct.insert(name) || p["name"] != name || !hosted_text_policy(m, name, field, p) {
                    return Err(err("invalid hosted text input"));
                }
                columns.push(Policy {
                    name: field.into(),
                    kind: Kind::HostedText,
                    accepted: 9,
                    absent_error: true,
                    null_error: false,
                    invalid_error: true,
                });
                hosted_text.push((field.to_owned(), name.to_owned()));
                continue;
            }
            if !distinct.insert(name) || c["name"] != name || p["name"] != name {
                return Err(err(
                    "contract input order/names differ from fitted features",
                ));
            }
            let kind = match c["kind"].as_str() {
                Some("numeric") => Kind::Numeric,
                Some("categorical") => Kind::Categorical,
                Some("datetime") => {
                    let fitted_idx = fitted
                        .iter()
                        .position(|fc| fc["name"] == name)
                        .ok_or_else(|| err("datetime input missing from fitted columns"))?;
                    datetime.push((i, fitted_idx, name.to_owned(), datetime_column(c)?));
                    Kind::Datetime
                }
                Some("vector") if vectors => Kind::Vector,
                Some("text") => Kind::Text,
                _ => return Err(err("input kind is not qualified")),
            };
            let policy_ok = *p == policy_v2(name, kind)
                || (kind == Kind::Categorical
                    && raw_derived_text_like.contains(name)
                    && *p == policy_v2(name, Kind::Numeric));
            if !policy_ok {
                return Err(err("input policy is not qualified"));
            }
            columns.push(Policy {
                name: name.into(),
                kind,
                accepted: match kind {
                    Kind::Datetime => 1,
                    Kind::Vector => 9,
                    _ => 7,
                },
                absent_error: true,
                null_error: false,
                invalid_error: kind == Kind::Vector,
            });
        }
        // For "both" files (merged native + hosted text), reorder policies to match the session header's order:
        // `<c>` at the reader's position uses Kind::Text, and `<c>__emb` at the hosted position uses Kind::HostedText.
        if !merged.is_empty() {
            let mut by_name: std::collections::BTreeMap<String, Policy> =
                columns.into_iter().map(|p| (p.name.clone(), p)).collect();
            columns = session
                .iter()
                .map(|c| {
                    let name = c["name"].as_str().unwrap_or_default();
                    by_name.remove(name).ok_or(()).or_else(|_| {
                        if merged.contains(name) {
                            Ok(Policy {
                                name: name.into(),
                                kind: Kind::Text,
                                accepted: 7,
                                absent_error: true,
                                null_error: false,
                                invalid_error: false,
                            })
                        } else {
                            Err(err("contract input order/names differ from fitted features"))
                        }
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            if !by_name.is_empty() {
                return Err(err("contract input order/names differ from fitted features"));
            }
        }
        feature_layout(m, fitted)?;
        for (key, owner) in [
            ("ordinal", "ordinal"),
            ("count", "count"),
            ("labels", "multilabel"),
            ("temperatures", "multilabel"),
            ("ranking", "ranking"),
            (MULTI_REGRESSION_KEY, "multi_regression"),
        ] {
            if m.get(key).is_some() && task != owner {
                return Err(err(format!("fitted {key} belongs to another task")));
            }
        }
        let n_classes = integer(&m["student"]["n_classes"])?;
        let output = |kind: &str| -> Result<()> {
            if s["output_kind"] != kind {
                return Err(err("unsupported or contradictory output kind"));
            }
            Ok(())
        };
        let numeric = || -> Result<()> {
            if n_classes != 0
                || s.get("classes").is_some()
                || s.get("positive_class_index").is_some()
            {
                return Err(err("numeric task contract has class outputs"));
            }
            Ok(())
        };
        let mut labels = Vec::new();
        let mut positive = None;
        let mut ranking = Vec::new();
        match task {
            "binary" | "multiclass" => (labels, positive) = class_outputs(s, m, task)?,
            "regression" => {
                output("numeric_value")?;
                numeric()?;
            }
            "ordinal" => {
                labels = typed_classes(s, m, task)?;
                output("ordered_class")?;
                let values = finite_list(&s["values"])?;
                object(&m["ordinal"], &["values"])?;
                let fitted = finite_list(&m["ordinal"]["values"])?;
                if values.len() != labels.len()
                    || values.windows(2).any(|w| w[0] >= w[1])
                    || fitted != values
                {
                    return Err(err("ordinal grade values contradict the classes"));
                }
            }
            "count" => {
                output("count_value")?;
                numeric()?;
                let c = object(&m["count"], &["target", "mean_from"])?;
                let pair = (
                    c.get("target").and_then(J::as_str),
                    c.get("mean_from").and_then(J::as_str),
                    m["target_transform"].as_str(),
                );
                if !matches!(
                    pair,
                    (Some("raw"), Some("mean"), Some("none"))
                        | (Some("log1p"), Some("mean"), Some("log1p"))
                        | (Some("log1p_qmean"), Some("quantiles"), Some("log1p"))
                ) {
                    return Err(err("count target, mean and transform disagree"));
                }
            }
            "multilabel" => {
                output("label_set")?;
                let fitted = array(&m["labels"])?;
                if fitted.is_empty()
                    || fitted.len() > 2048
                    || fitted.len() != n_classes
                    || s["target_columns"] != m["labels"]
                {
                    return Err(err("multilabel channels contradict the contract"));
                }
                let mut seen = BTreeSet::new();
                for l in fitted {
                    let l = l.as_str().ok_or_else(|| err("invalid fitted label"))?;
                    if !column_name(l) || !seen.insert(l) || distinct.contains(l) {
                        return Err(err("invalid fitted label"));
                    }
                }
                if let Some(t) = m.get("temperatures") {
                    let t = finite_list(t)?;
                    if t.len() != fitted.len() || t.iter().any(|&v| v <= 0.0 || v > 1e6) {
                        return Err(err("invalid fitted label temperatures"));
                    }
                }
            }
            "multi_regression" => {
                output("numeric_vector")?;
                numeric()?;
                let mr = object(
                    &m[MULTI_REGRESSION_KEY],
                    &[
                        "targets",
                        "target_mean",
                        "target_scale",
                        "target_transform",
                        "target_transform_scale",
                        "target_transform_lambda",
                    ],
                )?;
                let targets = array(&m[MULTI_REGRESSION_KEY]["targets"])?;
                if targets.len() < 2
                    || targets.len() > tfp_rt::MAX_MULTI_REGRESSION_TARGETS
                    || s["target_columns"] != m[MULTI_REGRESSION_KEY]["targets"]
                {
                    return Err(err("multi_regression targets contradict the contract"));
                }
                let k = targets.len();
                let mut seen = BTreeSet::new();
                for t in targets {
                    let t = t.as_str().ok_or_else(|| err("invalid fitted target column"))?;
                    if !column_name(t) || !seen.insert(t) || distinct.contains(t) {
                        return Err(err("invalid fitted target column"));
                    }
                }
                let means = finite_list(&m[MULTI_REGRESSION_KEY]["target_mean"])?;
                let scales = finite_list(&m[MULTI_REGRESSION_KEY]["target_scale"])?;
                if means.len() != k || scales.len() != k || scales.iter().any(|&v| v <= 0.0) {
                    return Err(err("invalid multi_regression target_mean/target_scale"));
                }
                if let Some(sc_v) = mr.get("target_transform_scale").filter(|v| !v.is_null()) {
                    let arr = array(sc_v)?;
                    if arr.len() != k {
                        return Err(err("invalid multi_regression target_transform_scale"));
                    }
                    for item in arr {
                        if !item.is_null() && !item.as_f64().map_or(false, |x| x.is_finite() && x > 0.0) {
                            return Err(err("invalid multi_regression target_transform_scale"));
                        }
                    }
                }
                if let Some(lam_v) = mr.get("target_transform_lambda").filter(|v| !v.is_null()) {
                    let arr = array(lam_v)?;
                    if arr.len() != k {
                        return Err(err("invalid multi_regression target_transform_lambda"));
                    }
                    for item in arr {
                        if !item.is_null() && !item.as_f64().map_or(false, |x| x.is_finite()) {
                            return Err(err("invalid multi_regression target_transform_lambda"));
                        }
                    }
                }
                if let Some(tt_v) = mr.get("target_transform").filter(|v| !v.is_null()) {
                    let arr = array(tt_v)?;
                    if arr.len() != k {
                        return Err(err("invalid multi_regression target_transform"));
                    }
                    for (j, item) in arr.iter().enumerate() {
                        match item.as_str() {
                            Some("none" | "log1p" | "signed_log1p") => {}
                            Some("yeo_johnson") => {
                                let lam_ok = mr
                                    .get("target_transform_lambda")
                                    .and_then(J::as_array)
                                    .and_then(|a| a.get(j))
                                    .and_then(J::as_f64)
                                    .map_or(false, |x| x.is_finite());
                                if !lam_ok {
                                    return Err(err("multi_regression yeo_johnson head needs finite target_transform_lambda"));
                                }
                            }
                            _ => return Err(err("invalid multi_regression target_transform")),
                        }
                    }
                }
            }
            "ranking" => {
                output("ranking_score")?;
                numeric()?;
                let r = object(&m["ranking"], &["group", "candidate_id"])?;
                let group = r
                    .get("group")
                    .and_then(J::as_str)
                    .filter(|g| column_name(g))
                    .ok_or_else(|| err("invalid fitted ranking group"))?;
                let candidate = match r.get("candidate_id") {
                    None | Some(J::Null) => None,
                    Some(c) => Some(
                        c.as_str()
                            .filter(|c| column_name(c))
                            .ok_or_else(|| err("invalid fitted ranking candidate"))?,
                    ),
                };
                if s["group_column"] != group
                    || s.get("candidate_column").and_then(J::as_str) != candidate
                    || (s.get("candidate_column").is_some() && candidate.is_none())
                    || distinct.contains(group)
                    || candidate.map_or(false, |c| c == group || distinct.contains(c))
                {
                    return Err(err("ranking metadata contradicts the contract"));
                }
                ranking.push(group.to_owned());
                ranking.extend(candidate.map(str::to_owned));
            }
            _ => return Err(err("task or derived-input contract is not qualified")),
        }
        Ok(Self {
            json: s.clone(),
            labels,
            positive,
            runtime_api: api,
            datetime,
            ranking,
            hosted_text,
            columns,
        })
    }
    pub fn validate(
        &self,
        source: &dyn RowSource,
        present: impl Fn(usize, usize) -> bool,
    ) -> Result<()> {
        // tfp-serving/2 ranking metadata sits after the inputs in the session header.
        let metadata: Vec<(Option<usize>, &str)> = self
            .ranking
            .iter()
            .map(|name| {
                (
                    source.header().iter().position(|h| h == name),
                    name.as_str(),
                )
            })
            .collect();
        for r in 0..source.n_rows() {
            for (c, policy) in self.columns.iter().enumerate() {
                let value = source.cell(r, c);
                // SDK 0.13.1 (tool 0.11.12): an embedding column left out of the request, or of a row, reads as missing,
                // exactly as null, although its policy keeps the literal `"absent": "error"` (the qualified policy bytes
                // are unchanged, so 0.8.0-0.13.0 readers still refuse it). Every other input's absence still refuses.
                // A hosted text input's position holds its embedding field, read as an embedding input.
                let vector = matches!(policy.kind, Kind::Vector | Kind::HostedText);
                let reason = if !present(r, c) {
                    (policy.absent_error && !vector).then_some("absent required input")
                } else if vector {
                    match source.vector_cell(r, c) {
                        VectorCell::Absent | VectorCell::Scalar(Cell::Missing) | VectorCell::Json(J::Null) => {
                            policy.null_error.then_some("null input")
                        }
                        VectorCell::Scalar(Cell::Str(_))
                        | VectorCell::Array(_)
                        | VectorCell::Json(J::String(_) | J::Array(_)) => None,
                        _ => Some("invalid input"),
                    }
                } else if matches!(value, Cell::Missing) {
                    policy.null_error.then_some("null input")
                } else {
                    (policy.invalid_error && policy.invalid(value)).then_some("invalid input")
                };
                if let Some(reason) = reason {
                    return Err(err(format!("{reason}: {}", policy.name)));
                }
                // tfp-datetime/1: a non-zero numeric offset refuses the request (the text is not parsed here).
                if policy.kind == Kind::Datetime && dates::offset_v1(value) {
                    return Err(offset_error(&policy.name));
                }
            }
            for &(c, name) in &metadata {
                if !c.map_or(false, |c| {
                    present(r, c) && text::canon(source.cell(r, c)).is_some()
                }) {
                    return Err(ranking_error(name));
                }
            }
        }
        Ok(())
    }
}
impl Policy {
    fn invalid(&self, value: Cell<'_>) -> bool {
        let kind = match value {
            Cell::Missing => return false,
            Cell::Str(_) => 1,
            Cell::Num(_) | Cell::Int(_) => 2,
            Cell::Bool(_) => 4,
        };
        self.accepted & kind == 0
            || match self.kind {
                Kind::Categorical => matches!(value, Cell::Num(x) if !x.is_finite()),
                Kind::Numeric => !text::num(value).is_finite(),
                // Unreadable date text reads as missing in the runtime (tfp-datetime/1), and is counted there.
                Kind::Datetime => false,
                Kind::Vector | Kind::HostedText | Kind::Text => false,
            }
    }
}
impl Contract {
    /// Whether column `c` in session header order is a text (in-file or hosted) or raw vector column whose raw
    /// value must be redacted in explanations (zero PII / zero raw embedding leakage).
    pub fn is_text_or_vector_col(&self, c: usize) -> bool {
        self.columns.get(c).map_or(false, |p| {
            matches!(p.kind, Kind::Text | Kind::HostedText | Kind::Vector)
        })
    }
}
pub struct Input<'a> {
    pub source: &'a dyn RowSource,
    pub contract: &'a Contract,
}
impl RowSource for Input<'_> {
    fn vector_cell(&self, r: usize, c: usize) -> VectorCell<'_> {
        self.source.vector_cell(r, c)
    }
    fn header(&self) -> &[String] {
        self.source.header()
    }
    fn n_rows(&self) -> usize {
        self.source.n_rows()
    }
    fn cell(&self, r: usize, c: usize) -> Cell<'_> {
        let v = self.source.cell(r, c);
        // Ranking group/candidate columns follow the inputs in the header and pass through unchanged.
        if self.contract.columns.get(c).map_or(false, |p| p.invalid(v)) {
            Cell::Missing
        } else {
            v
        }
    }
}

/// The one input policy tfp-serving/2 accepts for each input kind (the exporter, serving verifier).
fn policy_v2(name: &str, kind: Kind) -> J {
    let mut p = serde_json::json!({"name":name,"accepted_types":["string","number","boolean"],
        "absent":"error","null":"as_missing","invalid":"as_missing"});
    match kind {
        Kind::Numeric | Kind::HostedText | Kind::Text => {}
        Kind::Categorical => p["unseen"] = "as_unseen".into(),
        Kind::Datetime => {
            p["accepted_types"] = serde_json::json!(["string"]);
            p["datetime_parser"] = "tfp-datetime/1".into();
            p["numeric_offset"] = "error".into();
        }
        Kind::Vector => {
            p["accepted_types"] = serde_json::json!(["array", "string"]);
            p["invalid"] = "error".into();
            p["vector_spec"] = "tfp-vec-v1".into();
        }
    }
    p
}
/// SDK 0.13.1: the policy of a hosted text input `name` read through the raw embedding field `field`
/// (public_export `_column_policies`): the text policy plus `text_encoding` {"field": `<name>__emb`, "dimension": the
/// field's, "encoder": the field's own declaration, equal}. The field must carry an encoder.
fn hosted_text_policy(m: &J, name: &str, field: &str, p: &J) -> bool {
    let Some(f) = m["vector_fields"].as_array().and_then(|v| v.iter().find(|f| f["kind"] == "vector" && f["name"] == field)) else {
        return false;
    };
    if field.strip_suffix("__emb") != Some(name) || !f["encoder"].is_object() {
        return false;
    }
    let mut expected = policy_v2(name, Kind::HostedText);
    expected["text_encoding"] = serde_json::json!({"field": field, "dimension": f["dimension"], "encoder": f["encoder"]});
    *p == expected
}
/// SDK 0.16: the policy of a self-contained embedded text input `name` read through the raw embedding field `field`:
/// the text policy plus `embedded_text` {"field": field, "dimension": dim, "encoder": enc_id}. Downloadable offline.
fn embedded_text_policy(m: &J, name: &str, field: &str, p: &J) -> bool {
    let Some(f) = m["vector_fields"].as_array().and_then(|v| v.iter().find(|f| f["kind"] == "vector" && f["name"] == field)) else {
        return false;
    };
    let Some(enc_id) = f.get("embedded_encoder").and_then(J::as_str) else {
        return false;
    };
    let expected_col = f.get("text_column").and_then(J::as_str).or_else(|| field.strip_suffix("__emb"));
    if expected_col != Some(name) || m.get(TEXT_ENCODERS_KEY).and_then(|t| t.get(enc_id)).is_none() {
        return false;
    }
    let mut expected = policy_v2(name, Kind::HostedText);
    expected["embedded_text"] = serde_json::json!({"field": field, "dimension": f["dimension"], "encoder": enc_id});
    *p == expected
}
/// A fitted tfp-datetime/1 column (keys checked at load): at most one of the 17 formats, and the base date parts,
/// optionally with hour. Returns the formats.
fn datetime_column(c: &J) -> Result<Vec<String>> {
    let formats = array(&c["formats"])?
        .iter()
        .map(|f| {
            f.as_str()
                .filter(|f| dates::DATE_FORMATS.contains(f))
                .map(str::to_owned)
                .ok_or_else(|| err("unsupported fitted date format"))
        })
        .collect::<Result<Vec<_>>>()?;
    let parts = array(&c["parts"])?;
    let base = parts.len() >= DATE_PARTS.len()
        && parts[..DATE_PARTS.len()]
            .iter()
            .zip(DATE_PARTS)
            .all(|(p, q)| *p == q);
    if formats.len() > 1 || !base || !(parts.len() == 5 || (parts.len() == 6 && parts[5] == "hour"))
    {
        return Err(err("unsupported fitted date column"));
    }
    Ok(formats)
}
/// Each date column expands into its parts in place (width F): impute indices lie below F, the encoder inputs are
/// exactly 0 .. F + indicators, and every date part is an imputed numeric input, never a coded one.
fn feature_layout(m: &J, fitted: &[J]) -> Result<()> {
    let mut width = 0;
    let mut parts = BTreeSet::new();
    for c in fitted {
        let span = if c["kind"] == "datetime" {
            array(&c["parts"])?.len()
        } else {
            1
        };
        if c["kind"] == "datetime" {
            parts.extend(width..width + span);
        }
        width += span;
    }
    let indices = |v: &J| -> Result<Vec<usize>> { array(v)?.iter().map(integer).collect() };
    let (numeric, indicators) = (
        indices(&m["impute"]["numeric"])?,
        indices(&m["impute"]["indicators"])?,
    );
    let distinct = |v: &[usize]| v.iter().collect::<BTreeSet<_>>().len() == v.len();
    if numeric.iter().chain(&indicators).any(|&j| j >= width)
        || !distinct(&numeric)
        || !distinct(&indicators)
    {
        return Err(err("invalid fitted impute index"));
    }
    let coded = indices(&m["student"]["coded"])?;
    let mut inputs = indices(&m["student"]["continuous"])?;
    inputs.extend(&coded);
    inputs.sort_unstable();
    if !inputs.iter().copied().eq(0..width + indicators.len()) {
        return Err(err("invalid fitted encoder input partition"));
    }
    if parts
        .iter()
        .any(|j| !numeric.contains(j) || coded.contains(j))
    {
        return Err(err("date parts must be imputed numeric encoder inputs"));
    }
    Ok(())
}
fn finite_list(v: &J) -> Result<Vec<f64>> {
    array(v)?
        .iter()
        .map(|x| {
            x.as_f64()
                .filter(|x| x.is_finite())
                .ok_or_else(|| err("invalid fitted numeric list"))
        })
        .collect()
}
/// A label or ranking column name: nonblank, without surrounding spaces (Python and Go trimming), at most 255 bytes.
fn column_name(s: &str) -> bool {
    !s.is_empty() && s.len() <= 255 && s.trim() == s && text::py_strip(s) == s
}

/// Checked derived_features manifest block (tfp-runtime-0.13): exact keys on the block and each feature, then
/// validated by tfp_rt::fe::parse_spec (accepting tfp-fe-v1 and tfp-fe-v2).
fn derived_features_spec(v: &J) -> Result<tfp_rt::fe::FeSpec> {
    let o = object(v, &["version", "features"])?;
    if !o.contains_key("version") || !o.contains_key("features") {
        return Err(err("derived_features requires version and features"));
    }
    for f in array(&v["features"])? {
        object(f, &["name", "op", "inputs", "params"])?;
    }
    tfp_rt::fe::parse_spec(v)
}

/// Raw scalar inputs when derived_features is present, in the exact order Model::columns() builds: non-derived
/// fitted columns in their manifest order, followed by any raw-only derived-feature input column (inferred as
/// `"categorical"` when read by text/lookup/date ops so string cells are not wiped to missing, else `"numeric"`).
/// Also returns the set of raw-only derived column names inferred as categorical so both categorical and legacy
/// numeric serving policies remain accepted.
fn raw_derived_inputs(fitted: &[J], fe: &tfp_rt::fe::FeSpec) -> Result<(Vec<J>, BTreeSet<String>)> {
    let derived: BTreeSet<&str> = fe.features.iter().map(|f| f.name.as_str()).collect();
    let mut text_like: BTreeSet<&str> = BTreeSet::new();
    for f in &fe.features {
        if matches!(
            f.op,
            tfp_rt::fe::Op::LookupTe { .. }
                | tfp_rt::fe::Op::SplitPrefixLookup { .. }
                | tfp_rt::fe::Op::EqText(_)
                | tfp_rt::fe::Op::StrLen
                | tfp_rt::fe::Op::StrContains(_)
                | tfp_rt::fe::Op::DatePart { .. }
                | tfp_rt::fe::Op::DateDiffDays { .. }
        ) {
            for inp in &f.inputs {
                text_like.insert(inp.as_str());
            }
        }
    }
    let mut fitted_names = BTreeSet::new();
    let mut raw = Vec::new();
    let mut seen = BTreeSet::new();
    let mut raw_derived_text_like = BTreeSet::new();
    for c in fitted {
        let name = c["name"]
            .as_str()
            .filter(|n| !n.is_empty())
            .ok_or_else(|| err("invalid fitted input name"))?;
        if !fitted_names.insert(name) {
            return Err(err("duplicate or colliding fitted input name"));
        }
        if !derived.contains(name) {
            raw.push(c.clone());
            seen.insert(name);
        }
    }
    for f in &fe.features {
        for inp in &f.inputs {
            if !derived.contains(inp.as_str()) && seen.insert(inp.as_str()) {
                let kind = if text_like.contains(inp.as_str()) {
                    raw_derived_text_like.insert(inp.clone());
                    "categorical"
                } else {
                    "numeric"
                };
                raw.push(serde_json::json!({"name": inp, "kind": kind}));
            }
        }
    }
    Ok((raw, raw_derived_text_like))
}

/// Same raw inventory as Model::columns: ordinary inputs (with derived-feature expansion when present), then raw
/// embedding columns (or individual numeric columns for transparent `allow_partial_missing: true` split-column
/// vector fields). Pairs stay internal. Returns `(raw, raw_derived_text_like, n_non_vector)`.
fn raw_field_inputs(m: &J) -> Result<(Vec<J>, BTreeSet<String>, usize)> {
    let format = if m["serving"]["schema"] == SCHEMA_V4 { FORMAT_V5 } else { "tfp-model-v4" };
    if m["format"] != format {
        return Err(err("tfp-serving/3 requires a tfp-model-v4 file"));
    }
    // Wider than 32, or 0 (no projection), only under tfp-serving/4 / tfp-runtime-0.10+, so a 0.8 / 0.9 reader never
    // half-reads such a file.
    let wide = m["serving"]["schema"] == SCHEMA_V4
        && [API_V10, API_V11, API_V12, API_V13, API_V14, API_V15, API_V16, API_V17]
            .iter()
            .any(|a| m["serving"]["runtime_api"] == *a);
    let embedded_ok = m["serving"]["schema"] == SCHEMA_V4
        && matches!(m["serving"]["runtime_api"].as_str(), Some(API_V16 | API_V17));
    let split_partial_ok = m["serving"]["schema"] == SCHEMA_V4
        && m["serving"]["runtime_api"].as_str() == Some(API_V17);
    let vectors = array(&m["vector_fields"])?;
    if vectors.is_empty() || vectors.len() > 16 {
        return Err(err("invalid vector field count"));
    }
    if integer(&m["student"]["depth"])? == 0 {
        return Err(err("vector fields require a hidden layer"));
    }
    let mut names: BTreeSet<String> = BTreeSet::new();
    let fitted = array(&m["columns"])?;
    let (mut raw, raw_derived_text_like) = if let Some(fe_val) = m.get(DERIVED_FEATURES_KEY) {
        let fe = derived_features_spec(fe_val)?;
        let (base, text_like) = raw_derived_inputs(fitted, &fe)?;
        for c in fitted {
            if let Some(n) = c["name"].as_str() {
                names.insert(n.to_owned());
            }
        }
        for f in &fe.features {
            names.insert(f.name.clone());
        }
        for c in &base {
            if let Some(n) = c["name"].as_str() {
                names.insert(n.to_owned());
            }
        }
        (base, text_like)
    } else {
        for column in fitted {
            let name = column["name"]
                .as_str()
                .filter(|name| !name.is_empty())
                .ok_or_else(|| err("invalid fitted input name"))?;
            if !names.insert(name.to_owned()) {
                return Err(err("duplicate or colliding fitted input name"));
            }
        }
        (fitted.to_vec(), BTreeSet::new())
    };
    let n_non_vector = raw.len();
    let mut raw_vectors: Vec<(&str, usize, Option<&J>)> = Vec::new();
    let mut pairs = BTreeSet::new();
    let mut pair_seen = false;
    for (index, field) in vectors.iter().enumerate() {
        let kind = field["kind"]
            .as_str()
            .ok_or_else(|| err("invalid vector kind"))?;
        let required = [
            "name",
            "kind",
            "dimension",
            "array_prefix",
            "spec",
            "projection_width",
            "missing_indicator",
        ];
        let mut allowed = required.to_vec();
        match kind {
            "vector" => {
                allowed.extend(["encoder", "columns", "fingerprint"]);
                if embedded_ok {
                    allowed.extend(["embedded_encoder", "text_column", "max_tokens", "text_prefix"]);
                } else if field.get("embedded_encoder").is_some()
                    || field.get("text_column").is_some()
                    || field.get("max_tokens").is_some()
                    || field.get("text_prefix").is_some()
                {
                    return Err(err(TEXT_ENCODERS_NEEDS));
                }
                if split_partial_ok {
                    allowed.push("allow_partial_missing");
                } else if field.get("allow_partial_missing").is_some() {
                    return Err(err("allow_partial_missing needs tfp-runtime-0.17"));
                }
            }
            "pair" => allowed.push("sources"),
            _ => return Err(err("invalid vector kind")),
        };
        let descriptor = object(field, &allowed)?;
        if required.iter().any(|key| !descriptor.contains_key(*key)) {
            return Err(err("missing vector field metadata"));
        }
        let name = field["name"]
            .as_str()
            .filter(|name| !name.is_empty() && name.chars().count() <= 4096)
            .ok_or_else(|| err("invalid vector field name"))?;
        let dimension = integer(&field["dimension"])?;
        if !names.insert(name.to_owned()) {
            return Err(err("vector field name collision"));
        }
        let width = integer(&field["projection_width"])?;
        if !wide && (width == 0 || width > 32) {
            return Err(err(
                "an embedding projection wider than 32, or none (projection_width 0), needs tfp-serving/4 / tfp-runtime-0.10",
            ));
        }
        if field["spec"] != "tfp-vec-v1"
            || field["array_prefix"] != format!("vec{index}")
            || !projection_ok(width, dimension, wide)
            || !field["missing_indicator"].is_boolean()
            || !(1..=8193).contains(&dimension)
        {
            return Err(err("invalid vector schema/prefix/projection/dimension"));
        }
        if kind == "vector" {
            if pair_seen || dimension > 4096 {
                return Err(err("raw vectors must precede pairs and have D<=4096"));
            }
            let encoder = field.get("encoder");
            if let Some(encoder) = encoder {
                // Descriptive only. Tool 0.11.12 / SDK 0.13.1: the file describes its hosted text encoder in full,
                // adding pooling, max_tokens and reduce to name / revision / instruction; each key optional.
                let encoder = object(
                    encoder,
                    &["name", "revision", "instruction", "pooling", "max_tokens", "reduce"],
                )?;
                if encoder.iter().any(|(key, value)| match key.as_str() {
                    "pooling" => !matches!(value.as_str(), Some("last_token" | "mean" | "cls" | "cls_mean")),
                    "reduce" => !matches!(value.as_str(), Some("mrl" | "pca" | "none")),
                    "max_tokens" => !value
                        .as_u64()
                        .is_some_and(|tokens| (1..=1 << 20).contains(&tokens)),
                    _ => !value.is_string(),
                }) {
                    return Err(err("invalid encoder descriptor"));
                }
            }
            if let Some(eid) = field.get("embedded_encoder") {
                let eid = eid
                    .as_str()
                    .filter(|s| !s.is_empty() && !s.contains('.'))
                    .ok_or_else(|| err("invalid embedded_encoder id"))?;
                if m.get(TEXT_ENCODERS_KEY).and_then(|t| t.get(eid)).is_none() {
                    return Err(err("undeclared embedded_encoder id"));
                }
                if let Some(tc) = field.get("text_column") {
                    if tc.as_str().map_or(true, |s| s.is_empty() || s.chars().count() > 4096) {
                        return Err(err("invalid embedded text_column"));
                    }
                }
                if let Some(mt) = field.get("max_tokens") {
                    if !mt.as_u64().is_some_and(|n| (1..=1 << 20).contains(&n)) {
                        return Err(err("invalid embedded max_tokens"));
                    }
                }
                if let Some(tp) = field.get("text_prefix") {
                    if tp.as_str().map_or(true, |s| s.is_empty() || s.chars().count() > 1024) {
                        return Err(err("invalid embedded text_prefix"));
                    }
                }
            } else if field.get("text_column").is_some()
                || field.get("max_tokens").is_some()
                || field.get("text_prefix").is_some()
            {
                return Err(err("text_column/max_tokens/text_prefix require embedded_encoder"));
            }
            let allow_partial_missing = match field.get("allow_partial_missing") {
                None => false,
                Some(v) => v.as_bool().ok_or_else(|| err("invalid allow_partial_missing"))?,
            };
            raw_vectors.push((name, dimension, encoder));
            if allow_partial_missing {
                if field.get("embedded_encoder").is_some()
                    || field.get("text_column").is_some()
                    || tfp_rt::vector_field::hosted_text_column(name, encoder).is_some()
                {
                    return Err(err("allow_partial_missing is not allowed on text vector fields"));
                }
                let cols = field
                    .get("columns")
                    .and_then(J::as_array)
                    .filter(|a| a.len() == dimension)
                    .ok_or_else(|| err("allow_partial_missing requires non-empty split columns matching dimension"))?;
                for c in cols {
                    let cname = c
                        .as_str()
                        .filter(|s| !s.is_empty() && s.chars().count() <= 4096)
                        .ok_or_else(|| err("invalid split column name"))?;
                    if !names.insert(cname.to_owned()) {
                        return Err(err("split column name collision"));
                    }
                    raw.push(serde_json::json!({"name": cname, "kind": "numeric"}));
                }
            } else {
                raw.push(serde_json::json!({"name":name,"kind":"vector"}));
            }
        } else {
            pair_seen = true;
            let sources = array(&field["sources"])?;
            if sources.len() != 2 {
                return Err(err("pair needs two sources"));
            }
            let find = |value: &J| -> Result<usize> {
                let name = value.as_str().ok_or_else(|| err("invalid pair source"))?;
                raw_vectors
                    .iter()
                    .position(|(source, _, _)| *source == name)
                    .ok_or_else(|| err("undeclared raw pair source"))
            };
            let (a, b) = (find(&sources[0])?, find(&sources[1])?);
            if a == b
                || raw_vectors[a].1 != raw_vectors[b].1
                || dimension != 2 * raw_vectors[a].1 + 1
                || !pairs.insert((a.min(b), a.max(b)))
            {
                return Err(err("invalid or duplicate vector pair"));
            }
            if raw_vectors[a].2.is_some()
                && raw_vectors[b].2.is_some()
                && raw_vectors[a].2 != raw_vectors[b].2
            {
                return Err(err("pair encoder descriptors disagree"));
            }
        }
    }
    Ok((raw, raw_derived_text_like, n_non_vector))
}

/// Whether a manifest's first layer is folded into the encoder: tfp-model-v3.1, or a tfp-model-v5 file with `layer1`.
fn is_folded(m: &J) -> bool {
    m["format"] == "tfp-model-v3.1" || (m["format"] == FORMAT_V5 && m.get("layer1").is_some())
}

/// One network's tfp-model-v5 layout (`networks.nets[i]`): per hidden layer true = Kronecker-factored, whether
/// the network uses the periodic number encoding, and optional BatchEnsemble head count (`ensemble_k`, 1..=32).
struct NetLayout {
    kron: Vec<bool>,
    pbld: bool,
    ensemble_k: usize,
}

/// tfp-model-v5 `networks.nets` and `pbld`, checked as the tool's reader checks them (predict.network_layouts).
fn v5_layouts(m: &J, count: usize, depth: usize, folded: bool) -> Result<Vec<NetLayout>> {
    let nets = array(&m["networks"]["nets"])?;
    if nets.len() != count {
        return Err(err("tfp-model-v5 needs networks.nets, one layout per network"));
    }
    let mut out = Vec::with_capacity(count);
    for net in nets {
        let o = object(net, &["layers", "pbld", "ensemble_k"])?;
        let layers = array(&net["layers"])?;
        let pbld = o.get("pbld").and_then(J::as_bool).ok_or_else(|| err("invalid network layout"))?;
        let ensemble_k = match o.get("ensemble_k") {
            None | Some(J::Null) => 1usize,
            Some(v) => v
                .as_u64()
                .filter(|&k| (1..=tfp_rt::net::MAX_ENSEMBLE_K as u64).contains(&k))
                .ok_or_else(|| err("invalid network ensemble_k"))? as usize,
        };
        let kron = layers
            .iter()
            .map(|k| match k.as_str() {
                Some("dense") => Ok(false),
                Some("kron") => Ok(true),
                _ => Err(err("invalid network layer kind")),
            })
            .collect::<Result<Vec<bool>>>()?;
        if kron.len() != depth || kron.first() == Some(&true) {
            return Err(err("invalid network layout: one kind per hidden layer, the first layer dense"));
        }
        out.push(NetLayout { kron, pbld, ensemble_k });
    }
    let uses = out.iter().any(|n| n.pbld);
    let uses_be = out.iter().any(|n| n.ensemble_k > 1);
    match m.get("pbld") {
        None if !uses => {}
        Some(pb) if uses => {
            object(pb, &["spec", "frequencies", "outputs", "clip"])?;
            let within = |key: &str, hi: u64| pb[key].as_u64().map_or(false, |v| (1..=hi).contains(&v));
            if (pb["spec"] != "tfp-pbld-v1" && pb["spec"] != "tfp-pbld-v2")
                || !within("frequencies", 64)
                || !within("outputs", 16)
                || !pb["clip"].as_f64().map_or(false, |c| c.is_finite() && c > 0.0)
            {
                return Err(err("invalid pbld block (spec, frequencies, outputs, clip)"));
            }
            if array(&m["student"]["continuous"])?.is_empty() {
                return Err(err("the periodic encoding needs a continuous input"));
            }
        }
        _ => return Err(err("the pbld block and the networks using the encoding disagree")),
    }
    if folded && (uses || uses_be || m.get("vector_fields").is_some()) {
        return Err(err("a folded v5 file has no periodic encoding, batch ensemble, or embedding columns"));
    }
    Ok(out)
}

#[cfg(test)]
fn inventory(m: &J) -> Result<BTreeSet<String>> {
    inventory_with_optional(m).map(|(req, _)| req)
}

fn inventory_with_optional(m: &J) -> Result<(BTreeSet<String>, BTreeSet<String>)> {
    let schema = &m["serving"]["schema"];
    let (v3, v5) = match m["format"].as_str() {
        Some("tfp-model-v2") if *schema != SCHEMA_V4 => (false, false),
        Some("tfp-model-v3" | "tfp-model-v3.1") if *schema != SCHEMA_V4 => (true, false),
        Some("tfp-model-v4") if *schema == SCHEMA_V3 => (true, false),
        Some(FORMAT_V5) if *schema == SCHEMA_V4 => (true, true),
        _ => return Err(err("embedded contract model format is not qualified")),
    };
    let folded = is_folded(m);
    if folded != m.get("layer1").is_some() {
        return Err(err("layer1 needs format tfp-model-v3.1"));
    }
    let depth = integer(&m["student"]["depth"])?;
    if depth > 64 || (folded && depth < 1) {
        return Err(err("invalid fitted depth"));
    }
    let coded = !array(&m["student"]["coded"])?.is_empty();
    let count = if v3 {
        integer(&m["networks"]["count"])?
    } else {
        if m.get("networks").is_some() {
            return Err(err("networks need v3 format"));
        }
        1
    };
    // tfp-model-v5: up to 16 networks (tfp-rt MAX_NETWORKS); every older format keeps SDK 0.8's 8.
    if !(1..=if v5 { 16 } else { 8 }).contains(&count) {
        return Err(err("invalid fitted network count"));
    }
    let layouts = if v5 {
        Some(v5_layouts(m, count, depth, folded)?)
    } else {
        if m["networks"].get("nets").is_some() || m.get("pbld").is_some() {
            return Err(err("per-network layouts need format tfp-model-v5"));
        }
        None
    };
    let shared_stem = match m.get("networks").and_then(|n| n.get("shared_stem")) {
        None | Some(J::Null) | Some(J::Bool(false)) => false,
        Some(J::Bool(true)) => {
            if !v5
                || count < 2
                || depth < 2
                || folded
                || layouts.as_ref().map_or(true, |l| l.iter().any(|x| x.ensemble_k != 1))
                || layouts.as_ref().map_or(false, |l| !l[0].pbld && l[1..].iter().any(|x| x.pbld))
            {
                return Err(err(
                    "shared_stem requires tfp-model-v5, networks.count >= 2, network depth >= 2, non-folded, and ensemble_k == 1",
                ));
            }
            true
        }
        Some(_) => return Err(err("networks.shared_stem must be boolean")),
    };
    let knots = if folded { "knot_list" } else { "knots" };
    let mut names: BTreeSet<String> = [knots, "counts"].into_iter().map(String::from).collect();
    let mut optional: BTreeSet<String> = BTreeSet::new();
    if m.get("pbld").is_some() {
        names.extend(["pbld.centre", "pbld.scale"].into_iter().map(String::from));
    }
    if *schema == SCHEMA_V3 || (v5 && m.get("vector_fields").is_some()) {
        raw_field_inputs(m)?;
        for field in m
            .get("vector_fields")
            .map(array)
            .transpose()?
            .into_iter()
            .flatten()
        {
            let prefix = field["array_prefix"]
                .as_str()
                .ok_or_else(|| err("invalid vector array prefix"))?;
            for role in ["mu", "sd"] {
                names.insert(format!("{prefix}.{role}"));
            }
        }
    }
    if coded {
        names.extend(
            ["categories", "category_sizes", "offsets"]
                .into_iter()
                .map(String::from),
        );
    }
    for i in 0..count {
        let prefix = if i == 0 {
            String::new()
        } else {
            format!("net{i}.")
        };
        if shared_stem {
            optional.insert(format!("{prefix}stem_scale"));
        }
        let tail_only = shared_stem && i > 0;
        if tail_only {
            for n in ["head.weight", "head.bias"] {
                names.insert(format!("{prefix}{n}"));
            }
        } else {
            for n in ["spline", "head.weight", "head.bias"] {
                names.insert(format!("{prefix}{n}"));
            }
            if coded {
                names.insert(format!("{prefix}table"));
            }
            for field in m
                .get("vector_fields")
                .map(array)
                .transpose()?
                .into_iter()
                .flatten()
            {
                let vector_prefix = field["array_prefix"]
                    .as_str()
                    .ok_or_else(|| err("invalid vector array prefix"))?;
                if field["projection_width"] == 0 {
                    continue; // tool 0.10.0: no projection, no vec<j>.weight / .bias
                }
                for role in ["weight", "bias"] {
                    names.insert(format!("{prefix}{vector_prefix}.{role}"));
                }
            }
            if folded {
                names.insert(format!("{prefix}fold"));
            }
        }
        let layout = layouts.as_ref().map(|l| &l[i]);
        if !tail_only && layout.map_or(false, |l| l.pbld) {
            for role in ["w1", "b1", "w2", "b2"] {
                names.insert(format!("{prefix}pbld.{role}"));
            }
        }
        let is_be = layout.map_or(false, |l| l.ensemble_k > 1);
        let first_layer = usize::from(tail_only);
        for layer in first_layer..depth {
            let roles: &[&str] = if layout.map_or(false, |l| l.kron[layer]) {
                &["kron_a", "kron_b", "bias"]
            } else {
                &["weight", "bias"]
            };
            for role in roles {
                names.insert(format!("{prefix}hidden{layer}.{role}"));
            }
            if is_be {
                for role in ["be_r", "be_s", "be_b"] {
                    names.insert(format!("{prefix}hidden{layer}.{role}"));
                }
            }
        }
        if is_be {
            for role in ["be_r", "be_s", "be_b"] {
                names.insert(format!("{prefix}head.{role}"));
            }
        }
    }
    if v5 {
        names.extend(section_arrays(m)?);
        names.extend(text_encoder_arrays(m)?);
    }
    Ok((names, optional))
}

/// SDK 0.16: closed inventory of embedded `text_enc.<id>.*` arrays for every encoder in `manifest.text_encoders`.
fn text_encoder_arrays(m: &J) -> Result<BTreeSet<String>> {
    let mut names = BTreeSet::new();
    let Some(encs) = m.get(TEXT_ENCODERS_KEY) else {
        return Ok(names);
    };
    let enc_map = encs
        .as_object()
        .ok_or_else(|| err("invalid text_encoders map"))?;
    if enc_map.is_empty() || enc_map.len() > 8 {
        return Err(err("invalid text_encoders count"));
    }
    for (id, cfg) in enc_map {
        if id.is_empty() || id.contains('.') {
            return Err(err("invalid text encoder id"));
        }
        let n_layers = integer(&cfg["num_hidden_layers"])?;
        if n_layers == 0 || n_layers > 48 {
            return Err(err("invalid text encoder layer count"));
        }
        let has_svd = cfg.get("has_svd_vocab").and_then(J::as_bool).unwrap_or(false);
        let pool = cfg.get("dense_pool").and_then(J::as_str).unwrap_or("cls");
        let cb_dim = cfg.get("colbert_dim").and_then(J::as_u64).unwrap_or(0);
        let p = format!("text_enc.{id}.");
        names.insert(format!("{p}tokenizer"));
        if has_svd {
            names.insert(format!("{p}backbone.embeddings.tok_embeddings.emb.weight"));
            names.insert(format!("{p}backbone.embeddings.tok_embeddings.proj.weight"));
        } else {
            names.insert(format!("{p}backbone.embeddings.tok_embeddings.weight"));
        }
        names.insert(format!("{p}backbone.embeddings.norm.weight"));
        for l in 0..n_layers {
            if l > 0 {
                names.insert(format!("{p}backbone.layers.{l}.attn_norm.weight"));
            }
            names.insert(format!("{p}backbone.layers.{l}.attn.Wqkv.weight"));
            names.insert(format!("{p}backbone.layers.{l}.attn.Wo.weight"));
            names.insert(format!("{p}backbone.layers.{l}.mlp_norm.weight"));
            names.insert(format!("{p}backbone.layers.{l}.mlp.Wi.weight"));
            names.insert(format!("{p}backbone.layers.{l}.mlp.Wo.weight"));
        }
        names.insert(format!("{p}backbone.final_norm.weight"));
        if pool == "mean_cls" {
            names.insert(format!("{p}dense_norm.w"));
            names.insert(format!("{p}dense_head.weight"));
        }
        if cb_dim > 0 {
            names.insert(format!("{p}colbert_head.weight"));
            names.insert(format!("{p}token_gate.weight"));
            names.insert(format!("{p}token_gate.bias"));
        }
    }
    Ok(names)
}

/// The optional file sections' arrays (tfp-runtime-0.11; the linear base's: 0.12): the rate trees' `rate.keys` ...
/// `rate.leaves`, the leaf-wise trees' `leaf.nodes` / `.leaves` / `.trees` / `.doubles`, per pattern section i
/// `rate.pattern<i>.keys` / `.counts` plus `.splits` / `.borders` / `.leaves` for the trees form, and the linear
/// base's `rate.base.columns`. Their shapes and content are checked by tfp-rt (rate_trees / leaf_trees /
/// rate_patterns / linear_base) when the model loads.
fn section_arrays(m: &J) -> Result<BTreeSet<String>> {
    let mut names = BTreeSet::new();
    if m.get("rate_trees").is_some() {
        names.extend(SECTION_TREE_ARRAYS.iter().map(|r| format!("rate.{r}")));
    }
    if m.get("leaf_trees").is_some() {
        names.extend(SECTION_LEAF_ARRAYS.iter().map(|r| format!("leaf.{r}")));
    }
    if let Some(secs) = m.get("rate_patterns") {
        let secs = array(secs)?;
        if secs.is_empty() || secs.len() > 8 {
            return Err(err("invalid pattern section count"));
        }
        for (i, sec) in secs.iter().enumerate() {
            let roles: &[&str] = match sec["combine"]["kind"].as_str() {
                Some("mean") => &["keys", "counts"],
                Some("trees") => &["keys", "counts", "splits", "borders", "leaves"],
                _ => return Err(err("invalid pattern section combine kind")),
            };
            names.extend(roles.iter().map(|r| format!("rate.pattern{i}.{r}")));
        }
    }
    if m.get(LINEAR_BASE_KEY).is_some() {
        names.insert(SECTION_BASE_ARRAY.to_string());
    }
    for (i, reader) in native_readers(m)?.iter().enumerate() {
        names.insert(format!("ntr{i}.idf"));
        if reader["score"].as_u64().map_or(true, |c| c > 0) {
            names.insert(format!("ntr{i}.score"));
            names.insert(format!("ntr{i}.bias"));
        }
    }
    if m.get(PLR_DCN_KEY).is_some() {
        names.extend(tfp_rt::plr_dcn::expected_array_names(m)?);
    }
    Ok(names)
}

fn is_native_array(name: &str) -> bool {
    tfp_rt::native_text::is_native_array(name)
}

fn is_plr_dcn_array(name: &str) -> bool {
    tfp_rt::plr_dcn::is_plr_dcn_array(name)
}

fn is_plr_dcn_quantizable(name: &str) -> bool {
    let Some((_, rest)) = name.split_once('.') else {
        return false;
    };
    rest == "plr.W"
        || rest == "in_proj.weight"
        || rest == "head.w1.weight"
        || rest == "head.w2.weight"
        || (rest.starts_with("cross") && (rest.ends_with(".u.weight") || rest.ends_with(".v.weight")))
        || (rest.starts_with("deep") && (rest.ends_with(".w_gv.weight") || rest.ends_with(".w_out.weight")))
}

/// The native text readers of a file (empty without the section). Only score-only readers are served:
/// a reader with a projection block (`projection > 0`) is refused.
fn native_readers(m: &J) -> Result<Vec<J>> {
    let Some(section) = m.get(NATIVE_TEXT_KEY) else {
        return Ok(Vec::new());
    };
    let readers = array(&section["readers"])?;
    if readers.is_empty() || readers.len() > 8 {
        return Err(err("invalid native text reader count"));
    }
    if readers.iter().any(|r| r["projection"] != 0) {
        return Err(err(NATIVE_BLOCK_REFUSED));
    }
    Ok(readers.to_vec())
}

/// Native readers' text columns `<c>` merged with a hosted (`text_encoding`) or embedded (`embedded_text`) text input.
fn merged_text_inputs(m: &J, raw: &[J]) -> BTreeSet<String> {
    let Ok(readers) = native_readers(m) else {
        return BTreeSet::new();
    };
    let policies = m["serving"]["preprocessing"]["columns"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    let vfields = m["vector_fields"].as_array();
    readers
        .iter()
        .filter_map(|r| r["column"].as_str())
        .filter(|c| {
            let default_field = format!("{c}__emb");
            let hosted_match = raw
                .iter()
                .any(|v| v["kind"] == "vector" && v["name"] == default_field.as_str())
                && policies.iter().any(|p| {
                    p["name"] == *c && p["text_encoding"]["field"] == default_field.as_str()
                });
            let embedded_match = policies.iter().any(|p| {
                if p["name"] != *c {
                    return false;
                }
                let Some(field) = p.get("embedded_text").and_then(|e| e["field"].as_str()) else {
                    return false;
                };
                let in_raw = raw.iter().any(|v| v["kind"] == "vector" && v["name"] == field);
                let matches_vf = vfields.map_or(false, |vfs| {
                    vfs.iter().any(|vf| {
                        vf["kind"] == "vector"
                            && vf["name"] == field
                            && vf.get("embedded_encoder").and_then(J::as_str).is_some()
                            && vf
                                .get("text_column")
                                .and_then(J::as_str)
                                .or_else(|| field.strip_suffix("__emb"))
                                == Some(*c)
                    })
                });
                in_raw && matches_vf
            });
            hosted_match || embedded_match
        })
        .map(str::to_owned)
        .collect()
}

fn native_inputs(m: &J, raw: Vec<J>, n_non_vector: usize, merged: &BTreeSet<String>) -> Result<Vec<J>> {
    let readers = native_readers(m)?;
    if readers.is_empty() {
        if m["vector_fields"]
            .as_array()
            .map_or(false, |f| f.iter().any(|f| f["kind"] == "text"))
        {
            return Err(err(NATIVE_BLOCK_REFUSED));
        }
        return Ok(raw);
    }
    let mut outputs = BTreeSet::new();
    for r in &readers {
        for o in array(&r["outputs"])? {
            outputs.insert(
                o.as_str()
                    .ok_or_else(|| err("invalid native text output"))?
                    .to_owned(),
            );
        }
    }
    let mut out: Vec<J> = raw[..n_non_vector]
        .iter()
        .filter(|c| !c["name"].as_str().map_or(false, |n| outputs.contains(n)))
        .cloned()
        .collect();
    for r in &readers {
        let name = r["column"]
            .as_str()
            .filter(|n| !n.is_empty())
            .ok_or_else(|| err("invalid native text column"))?;
        if outputs.contains(name) {
            return Err(err("a native text column is another reader's output"));
        }
        if raw[..n_non_vector].iter().any(|c| c["name"] == name) {
            return Err(err("a native text column is also a fitted column"));
        }
        if !out.iter().any(|c| c["name"] == name) && !merged.contains(name) {
            out.push(serde_json::json!({"name": name, "kind": "text"}));
        }
    }
    out.extend(raw[n_non_vector..].iter().cloned());
    Ok(out)
}

/// The linear-base section's one array (int32, the raw number columns' indexes).
const SECTION_BASE_ARRAY: &str = "rate.base.columns";
/// Why a file with the linear base (its manifest key or its array) is refused under any other API.
const LINEAR_BASE_NEEDS: &str = "the linear-base section needs tfp-runtime-0.12";
/// The leaf-wise trees section's arrays (all prefixed `leaf.`): leaves float32, the rest int32.
const SECTION_LEAF_ARRAYS: [&str; 4] = ["nodes", "leaves", "trees", "doubles"];

/// The rate-trees section's arrays (all prefixed `rate.`).
const SECTION_TREE_ARRAYS: [&str; 6] = ["keys", "counts", "features", "borders", "splits", "leaves"];

/// A section array's dtype: f32 for borders and leaves, i32 for the rest (`rate.base.columns` among them); never
/// quantized. None: not a section array.
fn section_dtype(name: &str) -> Option<&'static str> {
    if is_native_array(name) {
        return Some("f32");
    }
    if is_plr_dcn_array(name) {
        return if is_plr_dcn_quantizable(name) {
            None
        } else {
            Some("f32")
        };
    }
    if let Some(role) = name.strip_prefix("leaf.") {
        return Some(if role == "leaves" { "f32" } else { "i32" });
    }
    let role = name.strip_prefix("rate.").map(|r| match r.split_once('.') {
        Some((section, role)) if section.strip_prefix("pattern").map_or(false, |i| !i.is_empty() && i.bytes().all(|b| b.is_ascii_digit())) => role,
        _ => r,
    })?;
    Some(if matches!(role, "borders" | "leaves") { "f32" } else { "i32" })
}
fn span(d: &J, data: &[u8], max_rows: usize) -> Result<(usize, usize)> {
    object(d, &["dtype", "shape", "offset", "nbytes", "scale"])?;
    let shape = array(&d["shape"])?;
    if shape.is_empty() || shape.len() > 4 {
        return Err(err("invalid array rank"));
    }
    let mut elements = 1usize;
    for (i, v) in shape.iter().enumerate() {
        let n = integer(v)?;
        if n > if i == 0 { max_rows } else { MAX_DIM } {
            return Err(err("array dimension exceeds limit"));
        }
        elements = elements
            .checked_mul(n)
            .ok_or_else(|| err("array size overflows this platform"))?;
    }
    let item = match d["dtype"].as_str() {
        Some("i8") => 1,
        Some("f32" | "i32") => 4,
        _ => return Err(err("invalid array dtype")),
    };
    let start = integer(&d["offset"])?;
    let len = integer(&d["nbytes"])?;
    let end = start
        .checked_add(len)
        .filter(|&n| n <= data.len())
        .ok_or_else(|| err("array lies outside data"))?;
    if elements.checked_mul(item) != Some(len) {
        return Err(err("array size differs from shape"));
    }
    Ok((start, end))
}
// Descriptors and scalar parameters are checked before the native reader allocates
// projection matrices. Shared mu/sd never acquire a network prefix or quantization.
fn vector_array<'a>(m: &'a J, name: &'a str) -> Option<(usize, usize, &'a str)> {
    let name = name
        .strip_prefix("net")
        .and_then(|rest| rest.split_once('.'))
        .filter(|(network, _)| !network.is_empty() && network.bytes().all(|b| b.is_ascii_digit()))
        .map_or(name, |(_, name)| name);
    m["vector_fields"].as_array()?.iter().find_map(|field| {
        let prefix = field["array_prefix"].as_str()?;
        let role = name.strip_prefix(prefix)?.strip_prefix('.')?;
        // An absent or non-integer width checks against 0 and fails; the contract refuses it too.
        let width = field["projection_width"].as_u64().and_then(|w| usize::try_from(w).ok()).unwrap_or(0);
        Some((field["dimension"].as_u64()? as usize, width, role))
    })
}
fn checked_vector_array(d: &J, data: &[u8], dimension: usize, width: usize, role: &str) -> Result<()> {
    let shape = match role {
        "mu" | "sd" => serde_json::json!([dimension]),
        "weight" => serde_json::json!([width, dimension]),
        "bias" => serde_json::json!([width]),
        _ => return Err(err("unsupported vector array role")),
    };
    if d["shape"] != shape
        || (role != "weight" && (d["dtype"] != "f32" || d.get("scale").is_some()))
        || (role == "weight" && !matches!(d["dtype"].as_str(), Some("f32" | "i8")))
    {
        return Err(err("invalid vector array shape/dtype"));
    }
    let (start, end) = span(d, data, MAX_DIM)?;
    if d["dtype"] == "f32" {
        if data[start..end].chunks_exact(4).any(|bytes| {
            let value = f32::from_le_bytes(bytes.try_into().unwrap());
            !value.is_finite() || (role == "sd" && value < 0.0)
        }) {
            return Err(err("invalid vector parameter"));
        }
    } else {
        let scale = &d["scale"];
        object(scale, &["dtype", "shape", "offset", "nbytes"])?;
        if scale["dtype"] != "f32" || scale["shape"] != serde_json::json!([width]) {
            return Err(err("invalid vector projection scale"));
        }
        let (a, b) = span(scale, data, MAX_DIM)?;
        let scales: Vec<_> = data[a..b]
            .chunks_exact(4)
            .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
            .collect();
        if scales
            .iter()
            .any(|value| !value.is_finite() || *value < 0.0)
            || data[start..end].iter().enumerate().any(|(index, byte)| {
                let value = *byte as i8;
                value == -128 || !(value as f32 * scales[index / dimension]).is_finite()
            })
        {
            return Err(err("invalid vector quantized parameter"));
        }
    }
    Ok(())
}
fn layout(h: &J, data: &[u8]) -> Result<()> {
    let arrays = h["arrays"]
        .as_object()
        .filter(|a| a.len() <= tfp_rt::format::MAX_ARRAYS)
        .ok_or_else(|| err("invalid array inventory"))?;
    let (required, optional) = inventory_with_optional(&h["manifest"])?;
    let got: BTreeSet<String> = arrays.keys().cloned().collect();
    if !required.is_subset(&got) || !got.iter().all(|k| required.contains(k) || optional.contains(k)) {
        return Err(err("unexpected or missing fitted inference array"));
    }
    for name in &optional {
        if let Some(d) = arrays.get(name) {
            let sw = arrays
                .get("hidden0.weight")
                .and_then(|w| w["shape"].as_array())
                .and_then(|s| s.first())
                .cloned()
                .unwrap_or(J::Null);
            if d["dtype"] != "f32" || d["shape"] != serde_json::json!([sw]) {
                return Err(err("invalid stem_scale shape/dtype"));
            }
        }
    }
    let folded = is_folded(&h["manifest"]);
    let mut ranges = Vec::new();
    let mut quantized = BTreeSet::new();
    for (name, d) in arrays {
        if name.starts_with("text_enc.") {
            // SDK 0.16 embedded text encoder weights/tokenizer (shapes/CRC/quant values also verified by tfp-rt::text_enc).
            object(d, &["dtype", "shape", "offset", "nbytes", "scale", "group_size"])?;
            let start = integer(&d["offset"])?;
            let len = integer(&d["nbytes"])?;
            let end = start
                .checked_add(len)
                .filter(|&n| n <= data.len())
                .ok_or_else(|| err("text_enc array lies outside data"))?;
            ranges.push((start, end));
            match d["dtype"].as_str() {
                Some("u8" | "f32") => {
                    if d.get("scale").is_some() || d.get("group_size").is_some() {
                        return Err(err("unused text_enc scale descriptor"));
                    }
                }
                Some("i8") => {
                    if d.get("group_size").is_some() {
                        return Err(err("unused text_enc group_size descriptor"));
                    }
                    let scale = &d["scale"];
                    object(scale, &["dtype", "shape", "offset", "nbytes"])?;
                    if scale["dtype"] != "f32" {
                        return Err(err("invalid text_enc scale dtype"));
                    }
                    let ss = integer(&scale["offset"])?;
                    let sl = integer(&scale["nbytes"])?;
                    let se = ss
                        .checked_add(sl)
                        .filter(|&n| n <= data.len())
                        .ok_or_else(|| err("text_enc scale lies outside data"))?;
                    ranges.push((ss, se));
                }
                Some("u4") => {
                    integer(&d["group_size"])?;
                    let scale = &d["scale"];
                    object(scale, &["dtype", "shape", "offset", "nbytes"])?;
                    if scale["dtype"] != "f32" {
                        return Err(err("invalid text_enc scale dtype"));
                    }
                    let ss = integer(&scale["offset"])?;
                    let sl = integer(&scale["nbytes"])?;
                    let se = ss
                        .checked_add(sl)
                        .filter(|&n| n <= data.len())
                        .ok_or_else(|| err("text_enc scale lies outside data"))?;
                    ranges.push((ss, se));
                }
                _ => return Err(err("invalid text_enc array dtype")),
            }
            continue;
        }
        if let Some((dimension, width, role)) = vector_array(&h["manifest"], name) {
            checked_vector_array(d, data, dimension, width, role)?;
        }
        let integral = matches!(name.as_str(), "counts" | "category_sizes" | "offsets");
        if let Some(dtype) = section_dtype(name) {
            if d["dtype"] != dtype {
                return Err(err("array dtype differs from its fitted role"));
            }
        } else if (integral && d["dtype"] != "i32")
            || (!integral && !matches!(d["dtype"].as_str(), Some("f32" | "i8")))
        {
            return Err(err("array dtype differs from its fitted role"));
        }
        if d["dtype"] == "i8" {
            let shape = array(&d["shape"])?;
            let scale = &d["scale"];
            object(scale, &["dtype", "shape", "offset", "nbytes"])?;
            // A weight matrix [out, in]: one scale per output row. tfp-model-v5 Kronecker factors [r, m, m]: one
            // scale per factor row, shape [r, m].
            let kron = name.ends_with(".kron_a") || name.ends_with(".kron_b");
            let plr_w = is_plr_dcn_array(name) && is_plr_dcn_quantizable(name);
            let rows = if kron { 2 } else { 1 };
            if !(name.ends_with(".weight") || kron || plr_w)
                || shape.len() != rows + 1
                || scale["dtype"] != "f32"
                || scale["shape"] != J::Array(shape[..rows].to_vec())
            {
                return Err(err("invalid quantized weight scale"));
            }
            quantized.insert(name.clone());
            ranges.push(span(scale, data, MAX_DIM)?);
        } else if d.get("scale").is_some() {
            return Err(err("unused scale descriptor"));
        }
        let max_rows = if folded && folded_rows(name) {
            MAX_FOLDED_ROWS
        } else {
            MAX_DIM
        };
        ranges.push(span(d, data, max_rows)?);
    }
    if let Some(q) = h.get("quantization") {
        object(q, &["scheme", "arrays", "kept"])?;
        let names = |v: &J| -> Result<BTreeSet<String>> {
            let a = array(v)?;
            let set: BTreeSet<_> = a
                .iter()
                .map(|v| {
                    v.as_str()
                        .map(String::from)
                        .ok_or_else(|| err("invalid quantization name"))
                })
                .collect::<Result<_>>()?;
            if set.len() != a.len() {
                return Err(err("duplicate quantization name"));
            }
            Ok(set)
        };
        let kept = arrays
            .keys()
            .filter(|k| !k.starts_with("text_enc.") && !quantized.contains(*k))
            .cloned()
            .collect::<BTreeSet<_>>();
        if q["scheme"] != "int8-symmetric-per-output-row"
            || names(&q["arrays"])? != quantized
            || names(&q["kept"])? != kept
        {
            return Err(err("quantization inventory contradicts fitted arrays"));
        }
    } else if !quantized.is_empty() {
        return Err(err("quantized arrays lack their contract"));
    }
    ranges.retain(|(start, end)| start != end);
    ranges.sort_unstable();
    let mut end = 0;
    for (start, stop) in ranges {
        if start < end {
            return Err(err("overlapping array/scale ranges"));
        }
        if data[end..start].iter().any(|&b| b != 0) {
            return Err(err("nonzero unclaimed model data"));
        }
        end = stop;
    }
    if data[end..].iter().any(|&b| b != 0) {
        return Err(err("nonzero unclaimed model data"));
    }
    Ok(())
}

/// Inspect before native array allocation. Syntax/bounds failures are left to
/// the legacy reader; ambiguous duplicate metadata keys are always rejected.
/// `verified`: the caller checked the complete file's SHA-256, so the data
/// CRC32 (a weaker check of the same bytes) is only required to be present.
pub fn load(bytes: &[u8], verified: bool) -> Result<Option<Contract>> {
    if bytes.len() < 16 || &bytes[..4] != b"TFPB" {
        return Ok(None);
    }
    let u32_at = |n| u32::from_le_bytes(bytes[n..n + 4].try_into().unwrap()) as usize;
    let len = u32_at(8);
    let Some(end) = 16usize
        .checked_add(len)
        .filter(|&n| n <= bytes.len() && len <= tfp_rt::format::MAX_HEADER_BYTES)
    else {
        return Ok(None);
    };
    let json = &bytes[16..end];
    let h = match serde_json::from_slice::<Unique>(json) {
        Ok(Unique(h)) => h,
        Err(e) if e.to_string().contains("duplicate model metadata key") => {
            return Err(err(e.to_string()))
        }
        Err(_) => return Ok(None),
    };
    if h["manifest"].get("serving").is_none() {
        return Ok(None);
    }
    let offset = u32_at(12);
    if len > tfp_rt::format::MAX_HEADER_BYTES
        || u32_at(4) != 1
        || offset < end
        || offset >= bytes.len()
        || offset % 64 != 0
    {
        return Err(err("invalid embedded model container bounds"));
    }
    if h["format"] != "tfpb-v1" || bytes[end..offset].iter().any(|&b| b != 0) {
        return Err(err("unsupported container or nonzero header padding"));
    }
    let data = &bytes[offset..];
    object(
        &h,
        &[
            "format",
            "manifest",
            "quantization",
            "arrays",
            "data_bytes",
            "data_crc32",
        ],
    )?;
    let m = &h["manifest"];
    // tfp-serving/2 adds each new task's fitted block and the date column's formats and parts; tfp-serving/1 files
    // are read exactly as before.
    let v4 = m["serving"]["schema"] == SCHEMA_V4;
    let v3 = m["serving"]["schema"] == SCHEMA_V3;
    let v2 = m["serving"]["schema"] == SCHEMA_V2 || v3 || v4;
    // Multi-target regression under serving/4 is valid strictly under tfp-runtime-0.17 (checked first).
    if (m["task"] == "multi_regression" || m.get(MULTI_REGRESSION_KEY).is_some())
        && m["serving"]["runtime_api"] != API_V17
    {
        return Err(err(MULTI_REGRESSION_NEEDS));
    }
    // Embedded text encoders under serving/4 are valid under tfp-runtime-0.16 and 0.17 (checked before older rules).
    if (m.get(TEXT_ENCODERS_KEY).is_some()
        || h["arrays"]
            .as_object()
            .map_or(false, |a| a.keys().any(|k| k.starts_with("text_enc."))))
        && !matches!(m["serving"]["runtime_api"].as_str(), Some(API_V16 | API_V17))
    {
        return Err(err(TEXT_ENCODERS_NEEDS));
    }
    // tfp-runtime-0.15+ features (checked before 0.14/0.13/0.12 rules so older APIs get the highest requirement).
    if let Some(reason) = rt015_only_reason(m) {
        if !matches!(m["serving"]["runtime_api"].as_str(), Some(API_V15 | API_V16 | API_V17)) {
            return Err(err(reason));
        }
    }
    // The linear base is valid under tfp-runtime-0.12 through 0.17. Decided from the file's label alone, before any
    // key, array or section is read: its manifest key or its array under an older label refuses the file with the reason.
    if (m.get(LINEAR_BASE_KEY).is_some() || h["arrays"].get(SECTION_BASE_ARRAY).is_some())
        && !matches!(m["serving"]["runtime_api"].as_str(), Some(API_V12 | API_V13 | API_V14 | API_V15 | API_V16 | API_V17))
    {
        return Err(err(LINEAR_BASE_NEEDS));
    }
    // Derived features under serving/4 are valid under tfp-runtime-0.13 through 0.17.
    if m.get(DERIVED_FEATURES_KEY).is_some()
        && !matches!(m["serving"]["runtime_api"].as_str(), Some(API_V13 | API_V14 | API_V15 | API_V16 | API_V17))
    {
        return Err(err(DERIVED_FEATURES_NEEDS));
    }
    // Native text (`native_text` / `ntr<i>.*`) is valid under tfp-runtime-0.14 through 0.17.
    if (m.get(NATIVE_TEXT_KEY).is_some()
        || h["arrays"]
            .as_object()
            .map_or(false, |a| a.keys().any(|k| is_native_array(k))))
        && !matches!(m["serving"]["runtime_api"].as_str(), Some(API_V14 | API_V15 | API_V16 | API_V17))
    {
        return Err(err(NATIVE_TEXT_NEEDS));
    }
    // PLR-DCNv2 (`plr_dcn` / `dcn.*` / `dcn<i>.*`) is valid under tfp-runtime-0.14 through 0.17.
    if (m.get(PLR_DCN_KEY).is_some()
        || h["arrays"]
            .as_object()
            .map_or(false, |a| a.keys().any(|k| is_plr_dcn_array(k))))
        && !matches!(m["serving"]["runtime_api"].as_str(), Some(API_V14 | API_V15 | API_V16 | API_V17))
    {
        return Err(err(PLR_DCN_NEEDS));
    }
    // leaf_trees residual blend is valid under tfp-runtime-0.14 through 0.17.
    if m.get("leaf_trees")
        .and_then(|lt| lt.get("blend"))
        .and_then(|b| b.get("rule"))
        .and_then(J::as_str)
        == Some("residual")
        && !matches!(m["serving"]["runtime_api"].as_str(), Some(API_V14 | API_V15 | API_V16 | API_V17))
    {
        return Err(err(LEAF_RESIDUAL_NEEDS));
    }
    let mut keys = vec![
        "format",
        "task",
        "classes",
        "target_transform",
        "point",
        "quantiles_trained",
        "columns",
        "impute",
        "student",
        "networks",
        "temperature",
        "precision",
        "range80",
        "layer1",
        "serving",
    ];
    if v2 {
        keys.extend(["ordinal", "count", "labels", "temperatures", "ranking"]);
    }
    if v3 || v4 {
        keys.extend(["vector_fields", "feature_layout"]);
    }
    if v4 {
        keys.push("pbld");
        // present only under tfp-runtime-0.11+ (Contract::from_manifest; linear_base under 0.12+, derived_features
        // under 0.13+, native_text & plr_dcn under 0.14+, R1-R6 under 0.15+, text_encoders under 0.16, checked above);
        // validated by tfp-rt at load.
        keys.extend(SECTION_KEYS);
        keys.push(LINEAR_BASE_KEY);
        keys.push(DERIVED_FEATURES_KEY);
        keys.push(NATIVE_TEXT_KEY);
        keys.push(PLR_DCN_KEY);
        keys.push(CLASS_CAL_KEY);
        keys.push(TEXT_ENCODERS_KEY);
        keys.push(MULTI_REGRESSION_KEY);
        keys.push("decision_threshold");
        keys.push("target_transform_scale");
        keys.push("target_transform_lambda");
        keys.push("label_dtype");
    }
    object(m, &keys)?;
    if let Some(dt) = m.get("decision_threshold").filter(|v| !v.is_null()) {
        if m["task"] != "binary" {
            return Err(err("decision_threshold is defined for binary models only"));
        }
        if !dt
            .as_f64()
            .map_or(false, |t| t.is_finite() && t > 0.0 && t < 1.0)
        {
            return Err(err(
                "decision_threshold must be a finite number strictly between 0 and 1",
            ));
        }
    }
    if let Some(dt) = m.get("label_dtype").filter(|v| !v.is_null()) {
        if !dt.as_str().map_or(false, |s| !s.is_empty()) {
            return Err(err("label_dtype must be a non-empty string"));
        }
    }
    object(
        &m["student"],
        if v4 {
            &[
                "n_classes",
                "depth",
                "continuous",
                "coded",
                "target_mean",
                "target_scale",
                "q9_levels",
                "spline_tail",
            ][..]
        } else {
            &[
                "n_classes",
                "depth",
                "continuous",
                "coded",
                "target_mean",
                "target_scale",
                "q9_levels",
            ][..]
        },
    )?;
    integer(&m["student"]["n_classes"]).and_then(|n| {
        if n <= 65536 {
            Ok(n)
        } else {
            Err(err("invalid fitted class count"))
        }
    })?;
    object(&m["impute"], &["numeric", "median", "indicators"])?;
    for c in array(&m["columns"])? {
        object(
            c,
            if c["kind"] == "categorical" {
                &["name", "kind", "vocab"]
            } else if v2 && c["kind"] == "datetime" {
                &["name", "kind", "formats", "parts"]
            } else {
                &["name", "kind"]
            },
        )?;
    }
    if let Some(n) = m.get("networks") {
        object(
            n,
            if v4 {
                &["count", "nets", "shared_stem"]
            } else {
                &["count"]
            },
        )?;
    }
    if let Some(l) = m.get("layer1") {
        object(l, &["factored"])?;
        let inputs =
            array(&m["student"]["continuous"])?.len() + array(&m["student"]["coded"])?.len();
        let mut last = None;
        for v in array(&l["factored"])? {
            let j = integer(v)?;
            if j >= inputs || last.map_or(false, |p| j <= p) {
                return Err(err("invalid layer1.factored"));
            }
            last = Some(j);
        }
    }
    if let Some(r) = m.get("range80") {
        object(r, &["scale"])?;
    }
    fitted(m)?;
    if h["data_bytes"].as_u64() != Some(data.len() as u64)
        || h["data_crc32"].as_u64().map_or(true, |c| c > u32::MAX as u64 || (!verified && c != tfp_rt::format::crc32(data) as u64))
    {
        return Err(err("embedded model data integrity failed"));
    }
    check_label_tokens(json)?;
    native_readers(m)?;
    layout(&h, data)?;
    Ok(Some(Contract::from_manifest(&h["manifest"])?))
}

#[cfg(test)]
mod vector_contract_tests {
    use super::*;
    use serde_json::json;

    // Generated parameters only; these fixtures exercise admission and preserve
    // the distinction between raw inputs and derived pair/projection features.
    fn field(name: &str, index: usize, dimension: usize) -> J {
        json!({"name":name,"kind":"vector","dimension":dimension,"array_prefix":format!("vec{index}"),
            "spec":"tfp-vec-v1","projection_width":32,"missing_indicator":true})
    }
    fn manifest(mixed: bool) -> J {
        let mut fields = vec![field("query", 0, 2), field("title", 1, 2)];
        let mut pair = field("match", 2, 5);
        pair["kind"] = json!("pair");
        pair["sources"] = json!(["query", "title"]);
        fields.push(pair);
        let columns = if mixed {
            json!([{"name":"amount","kind":"numeric"},{"name":"weight","kind":"numeric"},{"name":"score","kind":"numeric"}])
        } else {
            json!([])
        };
        let mut m = json!({"format":"tfp-model-v4","task":"regression","columns":columns,
            "feature_layout":{"width":if mixed {3} else {0}},"networks":{"count":2},"vector_fields":fields,
            "impute":{"numeric":if mixed {vec![0,1,2]} else {vec![]},"median":if mixed {vec![0,0,0]} else {vec![]},"indicators":[]},
            "student":{"depth":1,"continuous":if mixed {vec![0,1,2]} else {vec![]},"coded":[],"n_classes":0,
                "target_mean":0,"target_scale":1,"q9_levels":[0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9]}});
        let mut names = Vec::new();
        let mut policies = Vec::new();
        if mixed {
            for (name, kind) in [("amount", Kind::Numeric), ("weight", Kind::Numeric), ("score", Kind::Numeric)] {
                names.push(json!(name));
                policies.push(policy_v2(name, kind));
            }
        }
        for name in ["query", "title"] {
            names.push(json!(name));
            policies.push(policy_v2(name, Kind::Vector));
        }
        m["serving"] = json!({"schema":SCHEMA_V3,"runtime_api":API_V3,"task":"regression","output_kind":"numeric_value",
            "input_columns":names,"preprocessing":{"schema":"tfp-preprocess/1","extra_columns":"ignore","columns":policies}});
        m
    }
    // Tool 0.10.0 multi-label widths: query 40 of 40, the 81-long pair 81, title stays 32.
    fn wide(m: &mut J) {
        for (index, dimension, width) in [(0, 40, 40), (1, 40, 32), (2, 81, 81)] {
            m["vector_fields"][index]["dimension"] = json!(dimension);
            m["vector_fields"][index]["projection_width"] = json!(width);
        }
    }
    // The same model as a tool 0.10.0 file: tfp-model-v5 (one dense layer per network) under tfp-serving/4 /
    // tfp-runtime-0.10, the only pair that admits projections wider than 32.
    fn v5_010(m: &mut J) {
        let count = m["networks"]["count"].as_u64().unwrap() as usize;
        m["format"] = json!(FORMAT_V5);
        m["networks"]["nets"] = json!(vec![json!({"layers":["dense"],"pbld":false}); count]);
        m["serving"]["schema"] = json!(SCHEMA_V4);
        m["serving"]["runtime_api"] = json!(API_V10);
    }
    fn header(m: &J, quantized: bool) -> (J, Vec<u8>) {
        let mut data = Vec::new();
        let mut arrays = serde_json::Map::new();
        let mut quantized_names = Vec::new();
        for name in inventory(m).unwrap() {
            let (dtype, shape) = if let Some((dimension, width, role)) = vector_array(m, &name) {
                match role {
                    "mu" | "sd" => ("f32", vec![dimension]),
                    "weight" => (if quantized { "i8" } else { "f32" }, vec![width, dimension]),
                    "bias" => ("f32", vec![width]),
                    _ => unreachable!(),
                }
            } else {
                match name.as_str() {
                    "counts" => ("i32", vec![0]),
                    "knots" => ("f32", vec![0, 2]),
                    _ if name.ends_with("spline") => ("f32", vec![0, 2, 1]),
                    _ if name.ends_with("hidden0.weight") => ("f32", vec![2, 99]),
                    _ if name.ends_with("hidden0.bias") => ("f32", vec![2]),
                    _ if name.ends_with("head.weight") => ("f32", vec![1, 2]),
                    _ if name.ends_with("head.bias") => ("f32", vec![1]),
                    _ => unreachable!("{name}"),
                }
            };
            let length: usize = shape.iter().product();
            let nbytes = length * if dtype == "i8" { 1 } else { 4 };
            let mut descriptor =
                json!({"dtype":dtype,"shape":shape,"offset":data.len(),"nbytes":nbytes});
            if dtype == "i8" {
                data.extend(vec![1; length]);
                descriptor["scale"] =
                    json!({"dtype":"f32","shape":[shape[0]],"offset":data.len(),"nbytes":4 * shape[0]});
                data.extend((0..shape[0]).flat_map(|_| 0.125f32.to_le_bytes()));
                quantized_names.push(name.clone());
            } else {
                let value = if name.ends_with(".sd") { 1f32 } else { 0f32 };
                data.extend((0..length).flat_map(|_| value.to_le_bytes()));
            }
            arrays.insert(name, descriptor);
        }
        let kept: Vec<_> = arrays
            .keys()
            .filter(|name| !quantized_names.contains(name))
            .cloned()
            .collect();
        let mut h = json!({"format":"tfpb-v1","manifest":m,"arrays":arrays,
            "data_bytes":data.len(),"data_crc32":tfp_rt::format::crc32(&data)});
        if quantized {
            h["quantization"] = json!({"scheme":"int8-symmetric-per-output-row","arrays":quantized_names,"kept":kept});
        }
        (h, data)
    }
    fn binary(h: &J, data: &[u8]) -> Vec<u8> {
        let header = serde_json::to_vec(h).unwrap();
        let offset = (16 + header.len()).div_ceil(64) * 64;
        let mut bytes = b"TFPB".to_vec();
        bytes.extend(1u32.to_le_bytes());
        bytes.extend((header.len() as u32).to_le_bytes());
        bytes.extend((offset as u32).to_le_bytes());
        bytes.extend(header);
        bytes.resize(offset, 0);
        bytes.extend(data);
        bytes
    }

    #[test]
    fn serving3_vectors_use_raw_order_and_omit_pairs() {
        for mixed in [false, true] {
            let m = manifest(mixed);
            let contract = Contract::from_manifest(&m).unwrap();
            assert_eq!(contract.runtime_api, API_V3);
            assert_eq!(
                contract
                    .columns
                    .iter()
                    .map(|column| column.name.as_str())
                    .collect::<Vec<_>>(),
                if mixed {
                    vec!["amount", "weight", "score", "query", "title"]
                } else {
                    vec!["query", "title"]
                }
            );
        }
        let mut maximum = manifest(false);
        maximum["vector_fields"][0]["dimension"] = json!(4096);
        maximum["vector_fields"][1]["dimension"] = json!(4096);
        maximum["vector_fields"][2]["dimension"] = json!(8193);
        maximum["vector_fields"][0]["encoder"] =
            json!({"name":"customer encoder","revision":"frozen","instruction":"query"});
        maximum["vector_fields"][1]["encoder"] = maximum["vector_fields"][0]["encoder"].clone();
        Contract::from_manifest(&maximum).unwrap();
        // 0.13.1 (tool 0.11.12): the hosted text encoder's full descriptor loads; the 3-key form above still does
        let full = json!({"name":"Qwen/Qwen3-Embedding-4B","revision":"5cf2132a","instruction":"Represent this q.",
                          "pooling":"last_token","max_tokens":2048,"reduce":"mrl"});
        maximum["vector_fields"][0]["encoder"] = full.clone();
        maximum["vector_fields"][1]["encoder"] = full;
        Contract::from_manifest(&maximum).unwrap();
        maximum["vector_fields"][2]["projection_width"] = json!(4096);
        // wider than 32: refused under serving/3 (0.8) and serving/4 under 0.9, read under serving/4 / 0.10
        assert!(Contract::from_manifest(&maximum).is_err());
        v5_010(&mut maximum);
        assert_eq!(Contract::from_manifest(&maximum).unwrap().runtime_api, API_V10);
        maximum["serving"]["runtime_api"] = json!(API_V4);
        assert!(Contract::from_manifest(&maximum).is_err());
        let mut narrow = manifest(true);
        v5_010(&mut narrow);
        assert_eq!(Contract::from_manifest(&narrow).unwrap().runtime_api, API_V10);
        narrow["serving"]["runtime_api"] = json!(API_V4);
        assert_eq!(Contract::from_manifest(&narrow).unwrap().runtime_api, API_V4);
        // tool 0.11.7: serving/4 is read under 0.11 too (the file sections need it); tool 0.11.9: under 0.12 (the
        // linear base needs it); 0.13: derived_features; a later API is not
        narrow["serving"]["runtime_api"] = json!(API_V11);
        assert_eq!(Contract::from_manifest(&narrow).unwrap().runtime_api, API_V11);
        narrow["serving"]["runtime_api"] = json!(API_V12);
        assert_eq!(Contract::from_manifest(&narrow).unwrap().runtime_api, API_V12);
        narrow["serving"]["runtime_api"] = json!(API_V13);
        assert_eq!(Contract::from_manifest(&narrow).unwrap().runtime_api, API_V13);
        narrow["serving"]["runtime_api"] = json!(API_V14);
        assert_eq!(Contract::from_manifest(&narrow).unwrap().runtime_api, API_V14);
        narrow["serving"]["runtime_api"] = json!(API_V15);
        assert_eq!(Contract::from_manifest(&narrow).unwrap().runtime_api, API_V15);
        narrow["serving"]["runtime_api"] = json!(API_V16);
        assert_eq!(Contract::from_manifest(&narrow).unwrap().runtime_api, API_V16);
        narrow["serving"]["runtime_api"] = json!(API_V17);
        assert_eq!(Contract::from_manifest(&narrow).unwrap().runtime_api, API_V17);
        for api in [API_V2, API_V3, "tfp-runtime-0.18"] {
            narrow["serving"]["runtime_api"] = json!(api);
            assert!(Contract::from_manifest(&narrow).is_err(), "serving/4 under {api}");
        }
        // projection_width 0 (no projection): read under serving/4 / 0.10 only, and its file stores no vec<j> arrays
        let mut none = manifest(true);
        none["vector_fields"][0]["projection_width"] = json!(0);
        none["vector_fields"][2]["projection_width"] = json!(0);
        assert!(Contract::from_manifest(&none).is_err());
        v5_010(&mut none);
        assert_eq!(Contract::from_manifest(&none).unwrap().runtime_api, API_V10);
        for quantized in [false, true] {
            let (h, data) = header(&none, quantized);
            assert!(h["arrays"].get("vec0.weight").is_none() && h["arrays"].get("net1.vec2.bias").is_none());
            assert!(h["arrays"].get("net1.vec1.weight").is_some() && h["arrays"].get("vec0.mu").is_some());
            layout(&h, &data).unwrap();
            let mut changed = h.clone();
            changed["arrays"]["vec0.bias"] = h["arrays"]["vec1.bias"].clone();
            assert!(layout(&changed, &data).is_err(), "width 0 with a stored projection");
        }
        none["serving"]["runtime_api"] = json!(API_V4);
        assert!(Contract::from_manifest(&none).is_err());
        let mut wider = manifest(false);
        wide(&mut wider);
        assert!(Contract::from_manifest(&wider).is_err());
        v5_010(&mut wider);
        Contract::from_manifest(&wider).unwrap();
        for quantized in [false, true] {
            let (h, data) = header(&wider, quantized);
            layout(&h, &data).unwrap();
            assert_eq!(h["arrays"]["net1.vec2.weight"]["shape"], json!([81, 81]));
            let mut changed = h.clone();
            changed["arrays"]["vec0.bias"]["shape"] = json!([32]);
            assert!(layout(&changed, &data).is_err());
            if quantized {
                let mut changed = h.clone();
                changed["arrays"]["vec0.weight"]["scale"]["shape"] = json!([32]);
                assert!(layout(&changed, &data).is_err());
            }
        }
        // feature_layout is the expanded ordinary width, excluding imputation indicators.
        let mut m = manifest(true);
        m["impute"]["indicators"] = json!([0]);
        m["student"]["continuous"] = json!([0, 1, 2, 3]);
        Contract::from_manifest(&m).unwrap();
        m["feature_layout"]["width"] = json!(4);
        assert!(Contract::from_manifest(&m).is_err());
        for quantized in [false, true] {
            let (h, data) = header(&manifest(false), quantized);
            assert_eq!(
                load(&binary(&h, &data), false).unwrap().unwrap().json["input_columns"],
                json!(["query", "title"])
            );
            assert!(inventory(&h["manifest"])
                .unwrap()
                .contains("net1.vec2.weight"));
            assert!(!inventory(&h["manifest"]).unwrap().contains("net1.vec2.mu"));
        }
    }

    #[test]
    fn vector_contract_refuses_metadata_and_policy_contradictions() {
        let mutations: Vec<(&str, Box<dyn Fn(&mut J)>)> = vec![
            (
                "legacy1",
                Box::new(|m| m["serving"]["schema"] = json!("tfp-serving/1")),
            ),
            (
                "legacy2",
                Box::new(|m| m["serving"]["schema"] = json!(SCHEMA_V2)),
            ),
            (
                "folded",
                Box::new(|m| m["format"] = json!("tfp-model-v4.1")),
            ),
            ("depth0", Box::new(|m| m["student"]["depth"] = json!(0))),
            (
                "pair input",
                Box::new(|m| m["serving"]["input_columns"][1] = json!("match")),
            ),
            (
                "input order",
                Box::new(|m| m["serving"]["input_columns"] = json!(["title", "query"])),
            ),
            (
                "type order",
                Box::new(|m| {
                    m["serving"]["preprocessing"]["columns"][0]["accepted_types"] =
                        json!(["string", "array"])
                }),
            ),
            (
                "numeric policy",
                Box::new(|m| {
                    m["serving"]["preprocessing"]["columns"][0]["accepted_types"] =
                        json!(["array", "string", "number"])
                }),
            ),
            (
                "null policy",
                Box::new(|m| m["serving"]["preprocessing"]["columns"][0]["null"] = json!("error")),
            ),
            (
                "absent policy",
                Box::new(|m| {
                    m["serving"]["preprocessing"]["columns"][0]["absent"] = json!("as_missing")
                }),
            ),
            (
                "invalid policy",
                Box::new(|m| {
                    m["serving"]["preprocessing"]["columns"][0]["invalid"] = json!("as_missing")
                }),
            ),
            (
                "policy spec",
                Box::new(|m| {
                    m["serving"]["preprocessing"]["columns"][0]["vector_spec"] = json!("future")
                }),
            ),
            (
                "extra policy",
                Box::new(|m| m["serving"]["preprocessing"]["columns"][0]["dimension"] = json!(2)),
            ),
            (
                "field key",
                Box::new(|m| m["vector_fields"][0]["future"] = json!(true)),
            ),
            (
                "missing key",
                Box::new(|m| {
                    m["vector_fields"][0]
                        .as_object_mut()
                        .unwrap()
                        .remove("missing_indicator");
                }),
            ),
            (
                "typed flag",
                Box::new(|m| m["vector_fields"][0]["missing_indicator"] = json!(1)),
            ),
            (
                "field spec",
                Box::new(|m| m["vector_fields"][0]["spec"] = json!("future")),
            ),
            (
                "prefix",
                Box::new(|m| m["vector_fields"][0]["array_prefix"] = json!("vec1")),
            ),
            (
                "projection",
                Box::new(|m| m["vector_fields"][0]["projection_width"] = json!(33)),
            ),
            (
                "projection zero",
                Box::new(|m| m["vector_fields"][0]["projection_width"] = json!(0)),
            ),
            (
                "projection narrow",
                Box::new(|m| m["vector_fields"][0]["projection_width"] = json!(31)),
            ),
            (
                "projection past dimension",
                Box::new(|m| {
                    wide(m);
                    m["vector_fields"][0]["projection_width"] = json!(41)
                }),
            ),
            (
                "projection past cap",
                Box::new(|m| {
                    m["vector_fields"][0]["dimension"] = json!(4096);
                    m["vector_fields"][1]["dimension"] = json!(4096);
                    m["vector_fields"][2]["dimension"] = json!(8193);
                    m["vector_fields"][2]["projection_width"] = json!(4097)
                }),
            ),
            (
                "boolean dimension",
                Box::new(|m| m["vector_fields"][0]["dimension"] = json!(true)),
            ),
            (
                "floating dimension",
                Box::new(|m| m["vector_fields"][0]["dimension"] = json!(2.0)),
            ),
            (
                "large raw",
                Box::new(|m| m["vector_fields"][0]["dimension"] = json!(4097)),
            ),
            (
                "zero raw",
                Box::new(|m| m["vector_fields"][0]["dimension"] = json!(0)),
            ),
            (
                "pair width",
                Box::new(|m| m["vector_fields"][2]["dimension"] = json!(4)),
            ),
            (
                "same source",
                Box::new(|m| m["vector_fields"][2]["sources"] = json!(["query", "query"])),
            ),
            (
                "pair chain",
                Box::new(|m| m["vector_fields"][2]["sources"] = json!(["query", "match"])),
            ),
            (
                "source dimensions",
                Box::new(|m| m["vector_fields"][1]["dimension"] = json!(3)),
            ),
            (
                "reversed duplicate",
                Box::new(|m| {
                    let mut f = field("reverse", 3, 5);
                    f["kind"] = json!("pair");
                    f["sources"] = json!(["title", "query"]);
                    m["vector_fields"].as_array_mut().unwrap().push(f);
                }),
            ),
            (
                "raw after pair",
                Box::new(|m| {
                    m["vector_fields"]
                        .as_array_mut()
                        .unwrap()
                        .push(field("late", 3, 2))
                }),
            ),
            (
                "encoder type",
                Box::new(|m| m["vector_fields"][0]["encoder"] = json!({"name":{}})),
            ),
            (
                "encoder key",
                Box::new(|m| m["vector_fields"][0]["encoder"] = json!({"weights":"local"})),
            ),
            (
                "encoder mismatch",
                Box::new(|m| {
                    m["vector_fields"][0]["encoder"] = json!({"name":"a"});
                    m["vector_fields"][1]["encoder"] = json!({"name":"b"});
                }),
            ),
            (
                "encoder pooling",
                Box::new(|m| m["vector_fields"][0]["encoder"] = json!({"pooling":"max"})),
            ),
            (
                "encoder reduce",
                Box::new(|m| m["vector_fields"][0]["encoder"] = json!({"reduce":"umap"})),
            ),
            (
                "encoder max_tokens float",
                Box::new(|m| m["vector_fields"][0]["encoder"] = json!({"max_tokens":512.0})),
            ),
            (
                "encoder max_tokens zero",
                Box::new(|m| m["vector_fields"][0]["encoder"] = json!({"max_tokens":0})),
            ),
            (
                "encoder max_tokens text",
                Box::new(|m| m["vector_fields"][0]["encoder"] = json!({"max_tokens":"512"})),
            ),
            (
                "encoder max_tokens mismatch",
                Box::new(|m| {
                    m["vector_fields"][0]["encoder"] = json!({"name":"a","max_tokens":512});
                    m["vector_fields"][1]["encoder"] = json!({"name":"a","max_tokens":2048});
                }),
            ),
            (
                "too many",
                Box::new(|m| {
                    for index in 3..17 {
                        let mut f = field(&format!("pair{index}"), index, 5);
                        f["kind"] = json!("pair");
                        f["sources"] = json!(["query", "title"]);
                        m["vector_fields"].as_array_mut().unwrap().push(f);
                    }
                }),
            ),
        ];
        for (name, change) in mutations {
            let mut m = manifest(false);
            change(&mut m);
            assert!(Contract::from_manifest(&m).is_err(), "accepted {name}");
        }
        for collision in ["amount", "weight", "score"] {
            let mut m = manifest(true);
            m["vector_fields"][0]["name"] = json!(collision);
            assert!(
                Contract::from_manifest(&m).is_err(),
                "accepted collision {collision}"
            );
        }
    }

    #[test]
    fn vector_container_refuses_stats_projection_and_shared_inventory_corruption() {
        for quantized in [false, true] {
            let (h, data) = header(&manifest(false), quantized);
            layout(&h, &data).unwrap();
            for role in ["mu", "sd", "weight", "bias"] {
                let mut changed = h.clone();
                changed["arrays"][format!("vec0.{role}")]["shape"] = json!([1]);
                assert!(layout(&changed, &data).is_err(), "accepted {role} shape");
            }
            for (name, value) in [
                ("vec0.mu", f32::NAN),
                ("vec0.sd", -1.0),
                ("vec0.bias", f32::INFINITY),
            ] {
                let mut changed = data.clone();
                let offset = integer(&h["arrays"][name]["offset"]).unwrap();
                changed[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
                assert!(layout(&h, &changed).is_err(), "accepted {name} parameter");
            }
            let mut changed = h.clone();
            changed["arrays"]["net1.vec0.mu"] = changed["arrays"]["vec0.mu"].clone();
            assert!(layout(&changed, &data).is_err());
            let mut changed = h.clone();
            changed["arrays"]
                .as_object_mut()
                .unwrap()
                .remove("net1.vec0.weight");
            assert!(layout(&changed, &data).is_err());
            let mut changed = h.clone();
            changed["arrays"]["vec0.sd"]["dtype"] = json!("i8");
            assert!(layout(&changed, &data).is_err());
            if !quantized {
                let mut changed = data.clone();
                let offset = integer(&h["arrays"]["vec0.weight"]["offset"]).unwrap();
                changed[offset..offset + 4].copy_from_slice(&f32::INFINITY.to_le_bytes());
                assert!(layout(&h, &changed).is_err());
            }
            if quantized {
                let mut changed = data.clone();
                let offset = integer(&h["arrays"]["vec0.weight"]["scale"]["offset"]).unwrap();
                changed[offset..offset + 4].copy_from_slice(&(-1f32).to_le_bytes());
                assert!(layout(&h, &changed).is_err());
                let mut changed = data.clone();
                let offset = integer(&h["arrays"]["vec0.weight"]["offset"]).unwrap();
                changed[offset] = 128;
                assert!(layout(&h, &changed).is_err());
                let mut changed = h.clone();
                changed["arrays"]["vec0.weight"]["scale"]["shape"] = json!([31]);
                assert!(layout(&changed, &data).is_err());
            }
        }
    }

    #[test]
    fn serving_input_preserves_vector_carriers_and_rejects_wrong_scalar_kinds() {
        let contract = Contract::from_manifest(&manifest(false)).unwrap();
        for value in [json!([1, 2]), json!("[1,2]"), json!(null), json!("")] {
            let source = tfp_rt::VectorRecords {
                header: vec!["query".into(), "title".into()],
                rows: vec![vec![value.clone(), json!([3, 4])]],
            };
            contract.validate(&source, |_, _| true).unwrap();
            let input = Input {
                source: &source,
                contract: &contract,
            };
            assert!(matches!(input.vector_cell(0,0), VectorCell::Json(v) if *v == value));
        }
        for value in [json!(true), json!(3), json!({"values":[1,2]})] {
            let source = tfp_rt::VectorRecords {
                header: vec!["query".into(), "title".into()],
                rows: vec![vec![value, json!([3, 4])]],
            };
            assert!(contract.validate(&source, |_, _| true).is_err());
        }
        let source = tfp_rt::VectorRecords {
            header: vec!["query".into(), "title".into()],
            rows: vec![vec![]],
        };
        // SDK 0.13.1 (tool 0.11.12): an absent embedding cell (a short row, or one the caller marks absent) reads as
        // missing, as null; 0.8.0-0.13.0 refused it
        contract.validate(&source, |_, _| true).unwrap();
        contract.validate(&source, |_, _| false).unwrap();
    }
}
