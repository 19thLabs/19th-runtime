//! Tool 0.7.0 embedding columns (`tfp-model-v4` `vector_fields`, input contract tfp-vec-v1). Shared statistics and
//! raw parsing belong to Prep; learned projections belong to each network. No encoder runs here.
use crate::format::{Array, ArrayData};
use crate::text::Cell;
use crate::vector_v1::{self, ParsedVector};
use crate::{err, Result};
use serde_json::Value as Json;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

pub const PROJECTION_WIDTH: usize = 32;
/// 0.10.0: multi-label models may project a field wider than 32, up to its own length and this cap.
pub const MAX_PROJECTION_WIDTH: usize = 4096;
impl VectorField {
    /// The numbers the field puts into the first layer before its missing flag: the projection, or the vector itself.
    pub fn input_width(&self) -> usize { if self.projection_width == 0 { self.dimension } else { self.projection_width } }
}
pub const FORMAT: &str = "tfp-model-v4";

/// Separate carrier keeps the legacy scalar Cell/Value API source-compatible.
#[derive(Clone, Copy, Debug)]
pub enum VectorCell<'a> {
    /// An omitted raw field is distinct from an explicit null.
    Absent,
    Scalar(Cell<'a>),
    Array(&'a [f64]),
    Json(&'a Json),
}

/// JSON rows, including actual array cells. Header order is explicit; a short row
/// has absent cells, distinct from explicit null. Objects and arrays are refused when used as ordinary inputs.
#[derive(Clone, Debug, Default)]
pub struct VectorRecords {
    pub header: Vec<String>,
    pub rows: Vec<Vec<Json>>,
}
impl crate::prep::RowSource for VectorRecords {
    fn n_rows(&self) -> usize { self.rows.len() }
    fn header(&self) -> &[String] { &self.header }
    fn cell(&self, row: usize, col: usize) -> Cell<'_> {
        match self.rows[row].get(col) {
            Some(Json::String(s)) => Cell::Str(s),
            Some(Json::Bool(v)) => Cell::Bool(*v),
            Some(Json::Number(v)) => v.as_i64().map(Cell::Int).unwrap_or_else(|| Cell::Num(v.as_f64().unwrap_or(f64::NAN))),
            _ => Cell::Missing,
        }
    }
    fn vector_cell(&self, row: usize, col: usize) -> VectorCell<'_> {
        self.rows[row].get(col).map(VectorCell::Json).unwrap_or(VectorCell::Absent)
    }
}

fn prefix(name: &str) -> bool {
    name.strip_prefix("vec").map_or(false, |d| !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit()))
}
pub fn is_shared_array(name: &str) -> bool {
    name.split_once('.').map_or(false, |(p, s)| prefix(p) && matches!(s, "mu" | "sd"))
}
pub fn is_vector_array(name: &str) -> bool {
    let name = if let Some((p, rest)) = name.split_once('.') {
        if p.strip_prefix("net").map_or(false, |d| !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit())) { rest } else { name }
    } else { name };
    name.split_once('.').map_or(false, |(p, _)| prefix(p))
}

/// A raw field's fingerprint percentiles (1, 50, 99) of row norm and z-energy over the fitting rows.
#[derive(Clone, Debug)]
pub struct Fingerprint {
    pub norm: [f64; 3],
    pub energy: [f64; 3],
}

pub struct VectorField {
    pub fingerprint: Option<Fingerprint>,
    pub name: String,
    /// Split numeric columns the field was built from (optional): read when the field's own column is absent.
    pub columns: Option<Vec<String>>,
    /// Explicit opt-in for per-column missing value imputation on split-column numeric vector fields (default false
    /// to preserve strict `tfp-vec-v1` `VECTOR_LENGTH` semantics on legacy split embeddings).
    pub allow_partial_missing: bool,
    pub dimension: usize,
    pub array_prefix: String,
    pub missing_indicator: bool,
    /// W of vec<j>.weight [W, D]: 32, or (0.10.0) 32 < W <= min(D, 4096).
    /// 32; tool 0.10.0: wider (up to the field's length and 4096), or 0: no projection, the standardised vector itself
    /// enters the first layer and the file stores no `vec<j>.weight` / `.bias`.
    pub projection_width: usize,
    pub sources: Option<(usize, usize)>,
    /// Native text block field (kind "text"): the reader's projection inputs and missing flag's feature index.
    pub text: Option<(Vec<usize>, usize)>,
    /// Tool 0.11.12 / SDK 0.13.1: a hosted-text field's raw text column (`<col>` of `<col>__emb`, hosted_text_column);
    /// None for every other field. A row that sends that text without the vector is refused (Prep::try_row, TEXT_VECTOR_MISSING)
    /// unless an embedded `text_encoder` (SDK 0.16) is attached, in which case raw text is encoded in-process.
    pub hosted_text: Option<String>,
    /// SDK 0.16: optional embedded pure-Rust text encoder bound to this field (`manifest.vector_fields[j].embedded_encoder`).
    pub text_encoder: Option<Arc<crate::text_enc::TextEncoder>>,
    /// SDK 0.16: max BPE tokens for `text_encoder` (0 = use encoder config default).
    pub text_max_tokens: usize,
    /// SDK 0.16: optional per-column prefix (e.g. `"[title] "`) so one shared encoder serves multiple text columns.
    pub text_prefix: Option<String>,
    mu: Vec<f32>,
    sd: Vec<f32>,
}
impl VectorField {
    /// Stored per-coordinate training means `mu[0..dimension]`.
    pub fn mu(&self) -> &[f32] { &self.mu }
    /// Stored per-coordinate training standard deviations `sd[0..dimension]`.
    pub fn sd(&self) -> &[f32] { &self.sd }
    /// True when this field represents named split numeric columns (no pair, native text, hosted text, or embedded encoder).
    pub fn is_split_columns(&self) -> bool {
        self.columns.as_ref().map_or(false, |c| !c.is_empty())
            && self.sources.is_none()
            && self.text.is_none()
            && self.text_encoder.is_none()
            && self.hosted_text.is_none()
    }
    /// True when this split-column numeric vector field is transparent (exposes its individual named columns and
    /// allows per-column missing imputation via `allow_partial_missing: true`).
    pub fn is_transparent_split(&self) -> bool {
        self.allow_partial_missing && self.is_split_columns()
    }
    /// (row norm, z-energy = mean(((v - mu) / max(sd, 1e-6))^2)) of an observed raw vector, in float64.
    pub fn row_stats(&self, raw: &ParsedVector) -> Option<(f64, f64)> {
        if raw.missing { return None; }
        let (mut n2, mut e) = (0.0f64, 0.0f64);
        for ((v, m), s) in raw.values.iter().zip(&self.mu).zip(&self.sd) {
            let v = *v as f64;
            n2 += v * v;
            let z = (v - *m as f64) / (s.max(vector_v1::SD_FLOOR) as f64);
            e += z * z;
        }
        Some((n2.sqrt(), e / self.dimension as f64))
    }
    /// A native text field's carrier from one prepared row x (the features after the median fill): the inputs
    /// normalised as `normalize`, positive zeros and the flag 1 where the missing input is >= 0.5.
    pub fn text_carrier(&self, x: &[f32]) -> Result<Vec<f32>> {
        let (ins, miss) = self.text.as_ref().ok_or_else(|| err("not a native text field"))?;
        let missing = x[*miss] as f64 >= 0.5;
        let values: Vec<f32> = if missing { vec![0.0; ins.len()] } else { ins.iter().map(|&i| x[i]).collect() };
        self.normalize(&ParsedVector { values, missing })
    }
    pub fn normalize(&self, raw: &ParsedVector) -> Result<Vec<f32>> {
        let mut dst = Vec::with_capacity(self.dimension + 1);
        self.normalize_into(raw, &mut dst)?;
        Ok(dst)
    }
    /// Normalize `raw` into an existing carrier buffer `dst` (length `dimension + 1`) without reallocating.
    pub fn normalize_into(&self, raw: &ParsedVector, dst: &mut Vec<f32>) -> Result<()> {
        let d = self.dimension;
        if raw.values.len() != d {
            return Err(err(format!("{}: {}", self.name, vector_v1::VectorError::Length)));
        }
        dst.resize(d + 1, 0.0);
        if raw.missing {
            if raw.values.iter().any(|v| v.to_bits() != 0) {
                return Err(err(format!("{}: {}", self.name, vector_v1::VectorError::NotNumeric)));
            }
            dst[..d].fill(0.0);
            dst[d] = 1.0;
            return Ok(());
        }
        for i in 0..d {
            let v = raw.values[i];
            if !v.is_finite() {
                return Err(err(format!("{}: {}", self.name, vector_v1::VectorError::NotNumeric)));
            }
            let diff = (v as f64 - self.mu[i] as f64) as f32;
            if !diff.is_finite() {
                return Err(err(format!("{}: {}", self.name, vector_v1::VectorError::NotNumeric)));
            }
            let z = (diff as f64 / self.sd[i].max(vector_v1::SD_FLOOR) as f64) as f32;
            if !z.is_finite() {
                return Err(err(format!("{}: {}", self.name, vector_v1::VectorError::NotNumeric)));
            }
            dst[i] = z;
        }
        dst[d] = 0.0;
        Ok(())
    }
}

/// A vector from its split numeric columns (one cell each): all missing -> missing; some missing -> VECTOR_LENGTH;
/// a non-number -> VECTOR_NOT_NUMERIC.
pub fn parse_split(cells: &[Cell<'_>], dimension: usize) -> Result<ParsedVector> {
    if cells.len() != dimension { return Err(err("VECTOR_LENGTH")); }
    let mut xs = Vec::with_capacity(dimension);
    let mut missing = 0usize;
    for c in cells {
        match c {
            Cell::Missing => { missing += 1; xs.push(0.0); }
            Cell::Num(v) => { if v.is_nan() { missing += 1; xs.push(0.0); } else { xs.push(*v); } }
            Cell::Int(v) => xs.push(*v as f64),
            Cell::Str(s) => {
                let t = s.trim();
                if t.is_empty() { missing += 1; xs.push(0.0); }
                else {
                    let v = t.parse::<f64>().map_err(|_| err("VECTOR_NOT_NUMERIC"))?;
                    if v.is_nan() { missing += 1; xs.push(0.0); } else { xs.push(v); }
                }
            }
            _ => return Err(err("VECTOR_NOT_NUMERIC")),
        }
    }
    if missing == dimension { return vector_v1::missing_vector(dimension).map_err(|e| err(e.code())); }
    if missing > 0 { return Err(err("VECTOR_LENGTH")); }
    vector_v1::parse_numeric_array(&xs, dimension).map_err(|e| err(e.code()))
}

/// A vector from its split numeric columns with per-column missing imputation (`allow_partial_missing: true`):
/// - all D columns missing -> missing vector (`missing = true`, `dst[..d] = 0.0`, `dst[d] = 1.0`)
/// - some columns missing/NaN -> impute those entries to `mu[j]` (so normalized `z[j] = 0.0`, `dst[d] = 0.0`)
/// - tracks imputed indices in `imputed_out` (`true` for missing/imputed entries, `false` for observed finite entries)
/// - non-numeric / infinite cell -> `VECTOR_NOT_NUMERIC`
pub fn parse_split_partial(cells: &[Cell<'_>], mu: &[f32], imputed_out: &mut Vec<bool>) -> Result<ParsedVector> {
    let dimension = mu.len();
    if cells.len() != dimension { return Err(err("VECTOR_LENGTH")); }
    imputed_out.clear();
    imputed_out.resize(dimension, false);
    let mut xs = Vec::with_capacity(dimension);
    let mut missing = 0usize;
    for (k, c) in cells.iter().enumerate() {
        match c {
            Cell::Missing => { missing += 1; imputed_out[k] = true; xs.push(mu[k] as f64); }
            Cell::Num(v) => {
                if v.is_nan() { missing += 1; imputed_out[k] = true; xs.push(mu[k] as f64); }
                else if !v.is_finite() { return Err(err("VECTOR_NOT_NUMERIC")); }
                else { xs.push(*v); }
            }
            Cell::Int(v) => xs.push(*v as f64),
            Cell::Bool(b) => xs.push(if *b { 1.0 } else { 0.0 }),
            Cell::Str(s) => {
                let t = crate::text::py_strip(s);
                if t.is_empty() { missing += 1; imputed_out[k] = true; xs.push(mu[k] as f64); }
                else {
                    let v = t.parse::<f64>().map_err(|_| err("VECTOR_NOT_NUMERIC"))?;
                    if v.is_nan() { missing += 1; imputed_out[k] = true; xs.push(mu[k] as f64); }
                    else if !v.is_finite() { return Err(err("VECTOR_NOT_NUMERIC")); }
                    else { xs.push(v); }
                }
            }
        }
    }
    if missing == dimension { return vector_v1::missing_vector(dimension).map_err(|e| err(e.code())); }
    vector_v1::parse_numeric_array(&xs, dimension).map_err(|e| err(e.code()))
}

pub fn parse(cell: VectorCell<'_>, dimension: usize) -> Result<ParsedVector> {
    fn json(v: &Json, d: usize) -> Result<ParsedVector> {
        match v {
            Json::Null => vector_v1::missing_vector(d).map_err(|e| err(e.code())),
            Json::String(s) => string(s, d),
            Json::Array(values) => {
                if values.len() != d { return Err(err("VECTOR_LENGTH")); }
                let xs = values.iter().map(|v| v.as_f64().ok_or_else(|| err("VECTOR_NOT_NUMERIC"))).collect::<Result<Vec<_>>>()?;
                vector_v1::parse_numeric_array(&xs, d).map_err(|e| err(e.code()))
            }
            _ => Err(err("VECTOR_NOT_NUMERIC")),
        }
    }
    fn string(s: &str, d: usize) -> Result<ParsedVector> {
        if s.is_empty() { return vector_v1::missing_vector(d).map_err(|e| err(e.code())); }
        if s.trim_start().starts_with('[') {
            let v: Json = serde_json::from_str(s).map_err(|_| err("VECTOR_ENCODING"))?;
            // Avoid recursion through JSON strings; only arrays are a JSON-array carrier.
            if !v.is_array() { return Err(err("VECTOR_NOT_NUMERIC")); }
            return json(&v, d);
        }
        vector_v1::parse_base64(s, d).map_err(|e| err(e.code()))
    }
    match cell {
        // tool 0.11.12 / SDK 0.13.1: a column left out (or a short JSON row) is a missing vector, as null; 0.7.0-0.11.11
        // (SDK 0.8.0-0.13.0) refused it. A hosted-text field sent its raw text but not this vector is refused before
        // parsing (Prep::try_row, TEXT_VECTOR_MISSING), as predict.py and both JS predictors do.
        VectorCell::Absent => vector_v1::missing_vector(dimension).map_err(|e| err(e.code())),
        VectorCell::Scalar(Cell::Missing) => vector_v1::missing_vector(dimension).map_err(|e| err(e.code())),
        VectorCell::Scalar(Cell::Str(s)) => string(s, dimension),
        VectorCell::Scalar(_) => Err(err("VECTOR_NOT_NUMERIC")),
        VectorCell::Array(values) => vector_v1::parse_numeric_array(values, dimension).map_err(|e| err(e.code())),
        VectorCell::Json(v) => json(v, dimension),
    }
}

/// Tool tfp/text_embed.py SUFFIX: a hosted-text field is `<text column>__emb`.
pub const TEXT_SUFFIX: &str = "__emb";
/// The refusal of a hosted-text field sent its raw text but not its vector (tool 0.11.12 / SDK 0.13.1).
pub const TEXT_VECTOR_MISSING: &str = "TEXT_VECTOR_MISSING";

/// The raw text column `<col>` of a hosted-text field, else None: a raw vector field named `<col>__emb` whose `encoder`
/// carries the 0.11.12 keys `reduce` and `max_tokens` (the six-key descriptor tool tfp/text_embed.py writes). A
/// customer's own vectors (no encoder, or the three-key name / revision / instruction form) are never hosted-text
/// fields. As tool vector_field.hosted_text_column, both JS predictors and the SDK core.
pub fn hosted_text_column(name: &str, encoder: Option<&Json>) -> Option<String> {
    let e = encoder?.as_object()?;
    if !e.contains_key("reduce") || !e.contains_key("max_tokens") { return None; }
    name.strip_suffix(TEXT_SUFFIX).filter(|t| !t.is_empty()).map(String::from)
}

/// The TEXT_VECTOR_MISSING refusal, in the words every reader uses (tool vector_field.text_vector_message).
pub fn text_vector_message(text: &str, name: &str, dimension: usize) -> String {
    format!("{TEXT_VECTOR_MISSING}: This model reads {text} through its text vectors ({name}, {dimension} numbers). Send the \
             text through the hosted prediction API, or get the vectors from the encode endpoint and pass them as {name}.")
}

/// A raw text cell holds a value: not absent, null, NaN or blank text (Python str.strip, text::py_strip). Numbers,
/// booleans and nested JSON count as values, as tool vector_field._blank reads them.
pub fn text_sent(cell: VectorCell<'_>) -> bool {
    match cell {
        VectorCell::Absent | VectorCell::Scalar(Cell::Missing) | VectorCell::Json(Json::Null) => false,
        VectorCell::Scalar(Cell::Num(v)) => !v.is_nan(),
        VectorCell::Scalar(Cell::Str(s)) => !crate::text::py_strip(s).is_empty(),
        VectorCell::Json(Json::String(s)) => !crate::text::py_strip(s).is_empty(),
        _ => true,
    }
}

/// A raw vector cell `parse` reads as missing (absent, null or exactly ""), without parsing it.
pub fn cell_missing(cell: VectorCell<'_>) -> bool {
    match cell {
        VectorCell::Absent | VectorCell::Scalar(Cell::Missing) | VectorCell::Json(Json::Null) => true,
        VectorCell::Scalar(Cell::Str(s)) => s.is_empty(),
        VectorCell::Json(Json::String(s)) => s.is_empty(),
        _ => false,
    }
}

/// One entry of a raw field's descriptive `encoder` metadata: name, revision and instruction are strings; tool
/// 0.11.12 / SDK 0.13.1 adds pooling ("last_token" | "mean"; SDK 0.15.0 adds "cls" | "cls_mean"),
/// max_tokens (a whole number 1 ..= 1,048,576: the tokens the column was encoded with) and reduce ("mrl" | "pca" | "none").
/// Every key is optional, so files with only the first three still load; older readers refuse the new keys.
pub fn encoder_entry_ok(key: &str, value: &Json) -> bool {
    match key {
        "name" | "revision" | "instruction" => value.is_string(),
        "pooling" => matches!(value.as_str(), Some("last_token" | "mean" | "cls" | "cls_mean")),
        "reduce" => matches!(value.as_str(), Some("mrl" | "pca" | "none")),
        "max_tokens" => value.as_u64().is_some_and(|n| (1..=1 << 20).contains(&n)),
        _ => false,
    }
}

pub fn from_model(m: &Json, arrays: &BTreeMap<String, Array>) -> Result<Vec<VectorField>> {
    from_model_with_encoders(m, arrays, &BTreeMap::new())
}

pub fn from_model_with_encoders(
    m: &Json,
    arrays: &BTreeMap<String, Array>,
    text_encoders: &BTreeMap<String, Arc<crate::text_enc::TextEncoder>>,
) -> Result<Vec<VectorField>> {
    let fmt = m["format"].as_str().unwrap_or("");
    if fmt != FORMAT && fmt != crate::FORMAT_V5 {
        if m.get("vector_fields").is_some() || arrays.keys().any(|k| is_vector_array(k)) { return Err(err("vector fields require tfp-model-v4")); }
        return Ok(vec![]);
    }
    if fmt == crate::FORMAT_V5 && m.get("vector_fields").is_none() {     // 0.8.0: embedding columns are optional in v5
        if arrays.keys().any(|k| is_vector_array(k)) || m.get("feature_layout").is_some() {
            return Err(err("vector arrays without vector_fields"));
        }
        return Ok(vec![]);
    }
    let fields = m.get("vector_fields").and_then(Json::as_array).ok_or_else(|| err("tfp-model-v4 needs vector_fields"))?;
    if fields.is_empty() || fields.len() > 16 { return Err(err("tfp-model-v4 needs one to sixteen vector_fields")); }
    if m["student"]["depth"].as_u64().map_or(true, |v| v < 1) {
        return Err(err("vector fields require a hidden layer"));
    }
    let width = m["columns"].as_array().ok_or_else(|| err("missing columns"))?.iter()
        .map(|c| if c["kind"] == "datetime" { c["parts"].as_array().map_or(0, |p| p.len()) } else { 1 }).sum::<usize>();
    if m["feature_layout"]["width"].as_u64() != Some(width as u64) { return Err(err("feature_layout.width disagrees with columns")); }
    let mut occupied = BTreeSet::new();
    for c in m["columns"].as_array().ok_or_else(|| err("missing columns"))? {
        if let Some(s) = c["name"].as_str() { occupied.insert(s.to_string()); }
    }
    if crate::prep::truthy(&m["derived_features"]) {
        let fe = crate::fe::parse_spec(&m["derived_features"])?;
        for f in fe.features { occupied.insert(f.name); }
    }
    let n = crate::network_count(m)?;
    let mut out: Vec<VectorField> = Vec::new();
    let mut encoders: Vec<Option<&Json>> = Vec::new();
    let mut names = BTreeMap::new(); let mut pairs = BTreeSet::new(); let mut pair_seen = false; let mut text_seen = false;
    let mut declared = BTreeSet::new();
    for (j, f) in fields.iter().enumerate() {
        let object = f.as_object().ok_or_else(|| err("vector field must be an object"))?;
        let kind = f["kind"].as_str().ok_or_else(|| err("invalid vector kind"))?;
        let required = ["name", "kind", "dimension", "array_prefix", "spec", "projection_width", "missing_indicator"];
        if required.iter().any(|k| !object.contains_key(*k)) || object.keys().any(|k| !required.contains(&k.as_str()) && !match kind {
            "vector" => matches!(k.as_str(), "encoder" | "columns" | "allow_partial_missing" | "fingerprint" | "embedded_encoder" | "text_column" | "max_tokens" | "text_prefix"),
            "pair" => k == "sources",
            "text" => matches!(k.as_str(), "inputs" | "missing_input"),
            _ => false,
        }) {
            return Err(err("invalid vector field keys"));
        }
        let name = f["name"].as_str().filter(|s| !s.is_empty() && s.chars().count() <= 4096).ok_or_else(|| err("invalid vector name"))?.to_string();
        if occupied.contains(&name) || names.contains_key(&name) { return Err(err("vector field name collision")); }
        let dimension = f["dimension"].as_u64().filter(|d| *d >= 1 && *d <= vector_v1::MAX_FIELD_WIDTH as u64).ok_or_else(|| err("invalid vector dimension"))? as usize;
        let projection_width = f["projection_width"].as_u64().map(|w| w as usize)
            .filter(|w| *w == 0 || *w == PROJECTION_WIDTH || (*w > PROJECTION_WIDTH && *w <= dimension.min(MAX_PROJECTION_WIDTH)));
        let Some(projection_width) = projection_width.filter(|_| f["spec"] == vector_v1::SPEC && f["array_prefix"] == format!("vec{j}")) else {
            return Err(err("invalid vector schema/prefix/projection"));
        };
        let missing_indicator = f["missing_indicator"].as_bool().ok_or_else(|| err("invalid vector missing indicator"))?;
        let encoder = f.get("encoder");
        let mut fingerprint = None;
        let mut text = None;
        if kind != "text" && text_seen { return Err(err("native text fields come after raw vectors and pairs")); }
        let sources = match kind {
            "text" => {
                text_seen = true;
                let ins = f["inputs"].as_array().ok_or_else(|| err("invalid native text field"))?.iter()
                    .map(|v| v.as_u64().map(|v| v as usize)).collect::<Option<Vec<usize>>>()
                    .ok_or_else(|| err("invalid native text field"))?;
                let miss = f["missing_input"].as_u64().ok_or_else(|| err("invalid native text field"))? as usize;
                if ins.len() != dimension || projection_width != 0 || !missing_indicator || ins.contains(&miss)
                    || ins.iter().collect::<BTreeSet<_>>().len() != ins.len() {
                    return Err(err("invalid native text field"));
                }
                text = Some((ins, miss));
                None
            }
            "vector" => {
                if pair_seen || dimension > vector_v1::MAX_DIMENSION { return Err(err("raw vectors must precede pairs and have D<=4096")); }
                if let Some(e) = encoder {
                    let e = e.as_object().ok_or_else(|| err("invalid encoder descriptor"))?;
                    if e.iter().any(|(k, v)| !encoder_entry_ok(k, v)) { return Err(err("invalid encoder descriptor")); }
                }
                if let Some(fp) = f.get("fingerprint") {
                    if !fp.is_object() || fp["dimension"].as_u64() != Some(dimension as u64) { return Err(err("invalid vector fingerprint")); }
                    let three = |k: &str| -> Result<[f64; 3]> {
                        let a = fp[k].as_array().filter(|a| a.len() == 3).ok_or_else(|| err("invalid vector fingerprint"))?;
                        let v: Vec<f64> = a.iter().map(|x| x.as_f64().filter(|x| x.is_finite()).ok_or_else(|| err("invalid vector fingerprint"))).collect::<Result<_>>()?;
                        Ok([v[0], v[1], v[2]])
                    };
                    fingerprint = Some(Fingerprint { norm: three("norm_p01_p50_p99")?, energy: three("z_energy_p01_p50_p99")? });
                }
                None
            }
            "pair" => {
                pair_seen = true;
                let s = f["sources"].as_array().filter(|s| s.len() == 2).ok_or_else(|| err("pair needs two sources"))?;
                let indices = s.iter().map(|s| s.as_str().and_then(|s| names.get(s).copied()).ok_or_else(|| err("undeclared pair source"))).collect::<Result<Vec<usize>>>()?;
                let (a, b) = (indices[0], indices[1]);
                if a == b || out[a].sources.is_some() || out[b].sources.is_some() || out[a].dimension != out[b].dimension || dimension != 2 * out[a].dimension + 1 || !pairs.insert((a.min(b), a.max(b))) {
                    return Err(err("invalid pair dimensions/sources or duplicate pair"));
                }
                if encoders[a].is_some() && encoders[b].is_some() && encoders[a] != encoders[b] { return Err(err("pair encoder descriptors disagree")); }
                Some((a, b))
            }
            _ => return Err(err("invalid vector field kind")),
        };
        let p = format!("vec{j}");
        let stats = |suffix: &str| -> Result<Vec<f32>> {
            let key = format!("{p}.{suffix}");
            let array = arrays.get(&key).ok_or_else(|| err(format!("missing vector statistic {key}")))?;
            let ArrayData::F32(v) = &array.data else { return Err(err("vector statistics require f32")); };
            if array.shape != [dimension] || v.len() != dimension || v.iter().any(|v| !v.is_finite() || (suffix == "sd" && *v < 0.0)) { return Err(err("invalid vector statistics")); }
            Ok(v.clone())
        };
        let (mu, sd) = (stats("mu")?, stats("sd")?);
        declared.insert(format!("{p}.mu")); declared.insert(format!("{p}.sd"));
        for i in 0..n {
            let pre = if i == 0 { String::new() } else { format!("net{i}.") };
            for s in ["weight", "bias"] { declared.insert(format!("{pre}{p}.{s}")); }
        }
        let columns = match f.get("columns") {
            None => None,
            Some(c) => {
                let c = c.as_array().ok_or_else(|| err("invalid split columns"))?.iter()
                    .map(|v| v.as_str().filter(|s| !s.is_empty()).map(String::from).ok_or_else(|| err("invalid split columns")))
                    .collect::<Result<Vec<String>>>()?;
                if c.len() != dimension || c.iter().collect::<BTreeSet<_>>().len() != c.len() { return Err(err("split columns disagree with dimension")); }
                Some(c)
            }
        };
        let allow_partial_missing = match f.get("allow_partial_missing") {
            None => false,
            Some(v) => v.as_bool().ok_or_else(|| err("invalid allow_partial_missing"))?,
        };
        let (text_encoder, text_max_tokens, text_prefix) = if kind == "vector" {
            match f.get("embedded_encoder") {
                None => {
                    if f.get("text_column").is_some()
                        || f.get("max_tokens").is_some()
                        || f.get("text_prefix").is_some()
                    {
                        return Err(err("text_column/max_tokens/text_prefix require embedded_encoder"));
                    }
                    (None, 0, None)
                }
                Some(v) => {
                    let eid = v.as_str().filter(|s| !s.is_empty()).ok_or_else(|| err("invalid embedded_encoder id"))?;
                    let enc = text_encoders.get(eid).ok_or_else(|| err(format!("undeclared embedded_encoder {eid:?}")))?.clone();
                    if enc.output_dim() != dimension {
                        return Err(err(format!("embedded_encoder {eid:?} output_dim ({}) disagrees with field dimension ({dimension})", enc.output_dim())));
                    }
                    if let Some(tc) = f.get("text_column") {
                        if tc.as_str().map_or(true, |s| s.is_empty() || s.chars().count() > 4096) {
                            return Err(err("invalid embedded text_column"));
                        }
                    }
                    let max_tok = match f.get("max_tokens") {
                        None => enc.cfg.max_tokens,
                        Some(mt) => mt
                            .as_u64()
                            .filter(|&x| (1..=1 << 20).contains(&x))
                            .ok_or_else(|| err("invalid embedded max_tokens"))? as usize,
                    };
                    let pfx = match f.get("text_prefix") {
                        None => None,
                        Some(tp) => {
                            let s = tp
                                .as_str()
                                .filter(|s| !s.is_empty() && s.chars().count() <= 1024)
                                .ok_or_else(|| err("invalid embedded text_prefix"))?;
                            Some(s.to_string())
                        }
                    };
                    (Some(enc), max_tok, pfx)
                }
            }
        } else {
            (None, 0, None)
        };
        let hosted_text = if kind == "vector" {
            f.get("text_column")
                .and_then(Json::as_str)
                .filter(|s| !s.is_empty())
                .map(String::from)
                .or_else(|| hosted_text_column(&name, encoder))
                .or_else(|| if text_encoder.is_some() { name.strip_suffix("__emb").filter(|s| !s.is_empty()).map(String::from) } else { None })
        } else {
            None
        };
        if allow_partial_missing {
            let Some(cols) = columns.as_ref().filter(|c| !c.is_empty()) else {
                return Err(err("allow_partial_missing requires non-empty split columns"));
            };
            if text_encoder.is_some() || hosted_text.is_some() {
                return Err(err("allow_partial_missing is not allowed on text vector fields"));
            }
            for c in cols {
                if c == &name || occupied.contains(c) || names.contains_key(c) {
                    return Err(err("split column name collision"));
                }
                occupied.insert(c.clone());
            }
        }
        names.insert(name.clone(), j); encoders.push(encoder);
        out.push(VectorField { fingerprint, name, columns, allow_partial_missing, dimension, array_prefix: p, missing_indicator, projection_width, sources, text, hosted_text, text_encoder, text_max_tokens, text_prefix, mu, sd });
    }
    if arrays.keys().any(|k| is_vector_array(k) && !declared.contains(k)) { return Err(err("undeclared vector array")); }
    Ok(out)
}

/// Drift share threshold and the minimum observed rows, as predict.py / vector_field.py.
pub const DRIFT_SHARE: f64 = 0.25;
pub const DRIFT_MIN_ROWS: usize = 8;

/// One raw field's drift record from its rows' (norm, z-energy) (None = missing), as vector_field.drift: the share of
/// observed rows outside the fitted 1-99% bands widened 1.5x, the median z-energy, and drift (null below 8 rows).
pub fn drift_record(fp: &Fingerprint, stats: &[Option<(f64, f64)>]) -> Json {
    let obs: Vec<(f64, f64)> = stats.iter().flatten().copied().collect();
    let mut rec = serde_json::json!({"rows": stats.len(), "observed": obs.len(), "drift": null, "outside_share": null,
                                     "z_energy_median": null, "fitted_z_energy_p01_p50_p99": fp.energy});
    if obs.is_empty() { return rec; }
    let (nlo, nhi, elo, ehi) = (fp.norm[0] / 1.5, fp.norm[2] * 1.5, fp.energy[0] / 1.5, fp.energy[2] * 1.5);
    let outside = obs.iter().filter(|(n, e)| *n < nlo || *n > nhi || *e < elo || *e > ehi).count() as f64 / obs.len() as f64;
    let mut es: Vec<f64> = obs.iter().map(|(_, e)| *e).collect();
    es.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let k = es.len();
    let median = if k % 2 == 1 { es[k / 2] } else { (es[k / 2 - 1] + es[k / 2]) / 2.0 };
    rec["outside_share"] = serde_json::json!(outside);
    rec["z_energy_median"] = serde_json::json!(median);
    if obs.len() >= DRIFT_MIN_ROWS {
        rec["drift"] = serde_json::json!(outside > DRIFT_SHARE || !(elo <= median && median <= ehi));
    }
    rec
}
