//! Raw rows -> the model's inputs X_enc (predict.py Model.features): derived features first (if any), then each
//! column by its kind (numeric / categorical code / date parts), then median fill + missing indicators, as float32.

use crate::dates::{classify_v1, date_part, parse_datetime, DateStatus, Part};
use crate::fe::{eval, parse_spec, FeSpec};
use crate::text::{canon, fold_case, num, py_strip, Cell};
use crate::{err, Result};
use serde_json::Value as Json;
use std::borrow::Cow;
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

/// FNV-1a: small and fast for the short level texts of a vocabulary.
#[derive(Default)]
pub struct Fnv(u64);
impl Hasher for Fnv {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        let mut h = if self.0 == 0 { 0xcbf2_9ce4_8422_2325 } else { self.0 };
        for &b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(0x100_0000_01b3);
        }
        self.0 = h;
    }
}
pub type FnvMap<K, V> = HashMap<K, V, BuildHasherDefault<Fnv>>;

/// Rows the runtime can read: a header and cells by (row, column index).
pub trait RowSource: Sync {
    fn n_rows(&self) -> usize;
    fn header(&self) -> &[String];
    fn cell(&self, row: usize, col: usize) -> Cell<'_>;
    /// Override for actual array/JSON vector cells; scalar readers keep their API.
    fn vector_cell(&self, row: usize, col: usize) -> crate::vector_field::VectorCell<'_> {
        crate::vector_field::VectorCell::Scalar(self.cell(row, col))
    }
}

/// In-memory rows (row-major). A row shorter than the header has missing values at the end.
#[derive(Clone, Debug, Default)]
pub struct Records {
    pub header: Vec<String>,
    pub rows: Vec<Vec<crate::text::Value>>,
}

impl RowSource for Records {
    fn n_rows(&self) -> usize {
        self.rows.len()
    }
    fn header(&self) -> &[String] {
        &self.header
    }
    #[inline]
    fn cell(&self, row: usize, col: usize) -> Cell<'_> {
        self.rows[row].get(col).map(|v| v.cell()).unwrap_or(Cell::Missing)
    }
    fn vector_cell(&self, row: usize, col: usize) -> crate::vector_field::VectorCell<'_> {
        self.rows[row].get(col).map(|v| crate::vector_field::VectorCell::Scalar(v.cell())).unwrap_or(crate::vector_field::VectorCell::Absent)
    }
}

/// A categorical column's fitted levels, matched as the customer wrote them: a cell's canonical text (canon()) is
/// the level with the same text; failing that, the one level equal to it ignoring ASCII letter case and surrounding
/// spaces (JSON true and the text "TRUE" both find a level "true" or "True"). When two levels are equal that way
/// ("Yes" and "yes"), only an exact match finds either. Anything else is unseen. A text that matched exactly before
/// still matches the same level, so old model files answer every former match as before.
pub struct Levels {
    exact: FnvMap<String, f64>,
    /// Folded level text -> code; 0.0 when two levels fold to the same text.
    folded: FnvMap<String, f64>,
    /// The code of an unseen level: len(vocab) + 1.
    pub unseen: f64,
}

impl Levels {
    pub fn new<S: Into<String>>(vocab: impl IntoIterator<Item = S>) -> Levels {
        let mut exact = FnvMap::default();
        let mut n = 0usize;
        for s in vocab {
            n += 1;
            exact.insert(s.into(), n as f64); // as dict(): the last duplicate wins
        }
        let mut folded = FnvMap::default();
        for (s, &code) in exact.iter() {
            folded
                .entry(fold_case(py_strip(s)).into_owned())
                .and_modify(|c| *c = 0.0)
                .or_insert(code);
        }
        Levels { exact, folded, unseen: (n + 1) as f64 }
    }

    /// One cell -> its code: 0 when missing, 1..=len(vocab) for a level, `unseen` otherwise.
    #[inline]
    pub fn code(&self, c: Cell) -> f64 {
        match canon(c) {
            None => 0.0,
            Some(t) => self.find(&t),
        }
    }

    /// One canonical text -> its code (`unseen` when it matches no level).
    #[inline]
    pub fn find(&self, t: &str) -> f64 {
        if let Some(&c) = self.exact.get(t) {
            return c;
        }
        match self.folded.get(&*fold_case(t)) {
            Some(&c) if c > 0.0 => c,
            _ => self.unseen,
        }
    }
}

/// `Levels` plus a direct table for whole-number cells, for the file sections' readers (rate trees, pattern
/// sections): the same code as `Levels::code` for every cell, without writing the number out as text. A whole number
/// i (an int cell, or a float cell holding a whole number below 2^53) has the canonical text i.to_string(); it can
/// only match a level whose text, or folded text, is exactly that, so the table holds those levels' codes and every
/// other whole number is unseen.
pub struct FastLevels {
    pub levels: Levels,
    ints: FnvMap<i64, f64>,
    /// The codes of the whole numbers 0..small.len() (most integer-coded columns), read directly.
    small: Vec<f64>,
    /// The code of each one-character text (ASCII; flags such as "0" / "1" / "Y"), after stripping.
    chars: [f64; 128],
}

/// Whole numbers below this read their code from `FastLevels::small`.
const SMALL_INTS: i64 = 1024;

impl FastLevels {
    pub fn new(vocab: &[&str]) -> FastLevels {
        let levels = Levels::new(vocab.iter().copied());
        let mut ints = FnvMap::default();
        for s in vocab {
            for t in [Cow::Borrowed(*s), fold_case(py_strip(s))] {
                if let Ok(i) = t.parse::<i64>() {
                    if i.to_string() == *t {
                        ints.insert(i, levels.find(&t));
                    }
                }
            }
        }
        let n = ints.keys().filter(|&&i| (0..SMALL_INTS).contains(&i)).max().map_or(0, |&m| m + 1);
        let small = (0..n).map(|i| ints.get(&i).copied().unwrap_or(levels.unseen)).collect();
        let mut chars = [0f64; 128];
        for (b, c) in chars.iter_mut().enumerate() {
            *c = levels.code(Cell::Str(&(b as u8 as char).to_string()));
        }
        FastLevels { levels, ints, small, chars }
    }

    #[inline]
    pub fn code(&self, c: Cell) -> f64 {
        let whole = |i: i64| match self.small.get(i as usize) {
            Some(&c) if i >= 0 => c,
            _ => self.ints.get(&i).copied().unwrap_or(self.levels.unseen),
        };
        match c {
            Cell::Int(i) => whole(i),
            Cell::Num(f) if f.fract() == 0.0 && f.abs() < 9_007_199_254_740_992.0 => whole(f as i64),
            Cell::Str(s) => match py_strip(s).as_bytes() {
                &[b] if b < 128 => self.chars[b as usize],
                _ => self.levels.code(c),
            },
            _ => self.levels.code(c),
        }
    }
}

enum Kind {
    Numeric,
    Categorical(Levels),
    /// `v1`: read under tfp-datetime/1 (set_datetime_v1) instead of the tool's parse_datetime.
    Datetime { parts: Vec<Part>, formats: Vec<String>, v1: bool },
}

struct Col {
    name: String,
    kind: Kind,
}

#[derive(Clone, Copy, Debug)]
pub enum Src {
    Raw(usize),
    Derived(usize),
    Absent,
}

/// Where each model column and each derived-feature input comes from, for one header.
pub struct Plan {
    cols: Vec<Src>,
    fe: Vec<Vec<Src>>,
    /// Per vector field: its own column, or (when absent) its split columns.
    vectors: Vec<Option<usize>>,
    splits: Vec<Option<Vec<Option<usize>>>>,
    /// Per vector field: its hosted raw text column's position (tool 0.11.12, VectorField::hosted_text), when sent.
    texts: Vec<Option<usize>>,
}

pub struct Prep {
    cols: Vec<Col>,
    fe: Option<FeSpec>,
    /// Number of raw feature values (numeric + categorical + date parts).
    pub nf: usize,
    /// X_enc width = nf + indicators.
    pub width: usize,
    fill: Vec<f64>,
    indicators: Vec<usize>,
    vectors: Vec<crate::vector_field::VectorField>,
}

/// Python truthiness of a manifest value (`if m.get("derived_features")`).
pub(crate) fn truthy(v: &Json) -> bool {
    match v {
        Json::Null => false,
        Json::Bool(b) => *b,
        Json::Number(n) => n.as_f64() != Some(0.0),
        Json::String(s) => !s.is_empty(),
        Json::Array(a) => !a.is_empty(),
        Json::Object(o) => !o.is_empty(),
    }
}

pub struct PrepScratch {
    raw: Vec<f64>,
    derived: Vec<f64>,
    /// Per model column: tfp-datetime/1 cells read as missing because they were invalid (unreadable text, now/today,
    /// a year outside 0001-9999), counted while reading so a reader can report them without a second parse.
    invalid_dates: Vec<usize>,
    vectors: Vec<Vec<f32>>,
    /// Per vector field: per-coordinate imputed/missing mask for the last prepared row (true => derivative is 0).
    vector_imputed: Vec<Vec<bool>>,
    /// Per vector field: whether the whole vector was missing for the last prepared row.
    vector_missing: Vec<bool>,
    /// Per vector field: unnormalized raw values for the last prepared row (used for exact pair-vector backprop).
    vector_raw: Vec<Vec<f32>>,
}

impl PrepScratch {
    /// The invalid date cells per model column since the last call (zero for other columns), then reset.
    pub fn take_invalid_dates(&mut self) -> Vec<usize> {
        let n = self.invalid_dates.len();
        std::mem::replace(&mut self.invalid_dates, vec![0; n])
    }
    /// Aligned normalized blocks, with the exact missing flag in each last coordinate.
    pub fn vector_blocks(&self) -> &[Vec<f32>] { &self.vectors }
    /// Per-coordinate imputed/missing mask for each vector field on the last prepared row.
    pub fn vector_imputed(&self) -> &[Vec<bool>] { &self.vector_imputed }
    /// Whole-vector missing flags for each vector field on the last prepared row.
    pub fn vector_missing(&self) -> &[bool] { &self.vector_missing }
}

impl Prep {
    pub fn from_manifest(m: &Json) -> Result<Prep> {
        if m["format"].as_str() == Some(crate::vector_field::FORMAT) {
            return Err(err("tfp-model-v4 preparation requires from_model and its vector arrays"));
        }
        Self::from_manifest_core(m)
    }

    pub fn from_model(m: &Json, arrays: &std::collections::BTreeMap<String, crate::format::Array>) -> Result<Prep> {
        let mut prep = Self::from_manifest_core(m)?;
        prep.vectors = crate::vector_field::from_model(m, arrays)?;
        Ok(prep)
    }

    pub fn from_model_with_encoders(
        m: &Json,
        arrays: &std::collections::BTreeMap<String, crate::format::Array>,
        text_encoders: &std::collections::BTreeMap<String, std::sync::Arc<crate::text_enc::TextEncoder>>,
    ) -> Result<Prep> {
        let mut prep = Self::from_manifest_core(m)?;
        prep.vectors = crate::vector_field::from_model_with_encoders(m, arrays, text_encoders)?;
        Ok(prep)
    }

    fn from_manifest_core(m: &Json) -> Result<Prep> {
        let cols_j = m.get("columns").and_then(|c| c.as_array()).ok_or_else(|| err("manifest lacks columns"))?;
        if cols_j.len() > crate::format::MAX_FEATURES { return Err(err("too many columns")); }
        let mut cols = Vec::new();
        let mut nf = 0;
        for c in cols_j {
            let name = c.get("name").and_then(|v| v.as_str()).ok_or_else(|| err("column without a name"))?.to_string();
            let kind = match c.get("kind").and_then(|v| v.as_str()) {
                Some("numeric") => {
                    nf += 1;
                    Kind::Numeric
                }
                Some("categorical") => {
                    nf += 1;
                    let vocab = c.get("vocab").and_then(|v| v.as_array()).ok_or_else(|| err(format!("{name}: no vocab")))?;
                    let vocab = vocab
                        .iter()
                        .map(|s| s.as_str().ok_or_else(|| err(format!("{name}: vocab entries must be texts"))))
                        .collect::<Result<Vec<&str>>>()?;
                    Kind::Categorical(Levels::new(vocab))
                }
                Some("datetime") => {
                    let parts: Vec<Part> = c
                        .get("parts")
                        .and_then(|v| v.as_array())
                        .ok_or_else(|| err(format!("{name}: no parts")))?
                        .iter()
                        .map(|p| p.as_str().and_then(Part::parse).ok_or_else(|| err(format!("{name}: unknown date part {p}"))))
                        .collect::<Result<_>>()?;
                    if parts.contains(&Part::DayOfYear) {
                        return Err(err(format!("{name}: unknown date part 'dayofyear' for a column")));
                    }
                    nf += parts.len();
                    let formats = c
                        .get("formats")
                        .and_then(|v| v.as_array())
                        .map(|a| a.iter().filter_map(|s| s.as_str().map(String::from)).collect())
                        .unwrap_or_default();
                    Kind::Datetime { parts, formats, v1: false }
                }
                other => return Err(err(format!("unknown column kind {other:?}"))),
            };
            if nf > crate::format::MAX_FEATURES { return Err(err("too many prepared features")); }
            cols.push(Col { name, kind });
        }
        let imp = m.get("impute").ok_or_else(|| err("manifest lacks impute"))?;
        let idx = |k: &str| -> Result<Vec<usize>> {
            imp.get(k)
                .and_then(|v| v.as_array())
                .ok_or_else(|| err(format!("impute.{k} missing")))?
                .iter()
                .map(|x| crate::format::checked_usize(x.as_u64().ok_or_else(|| err(format!("bad impute.{k}")))?, k))
                .collect()
        };
        let indicators = idx("indicators")?;
        let numeric = idx("numeric")?;
        let median: Vec<f64> = imp
            .get("median")
            .and_then(|v| v.as_array())
            .ok_or_else(|| err("impute.median missing"))?
            .iter()
            .map(|x| x.as_f64().unwrap_or(f64::NAN))
            .collect();
        if numeric.len() != median.len() || numeric.iter().any(|&j| j >= nf) || median.iter().any(|v| !v.is_finite() || !(*v as f32).is_finite()) {
            return Err(err("invalid impute numeric indexes/medians"));
        }
        for indices in [&numeric, &indicators] {
            let mut sorted = indices.clone(); sorted.sort_unstable();
            if sorted.windows(2).any(|w| w[0] == w[1]) { return Err(err("duplicate impute index")); }
        }
        let mut fill = vec![f64::NAN; nf];
        for (j, m) in numeric.iter().zip(median) {
            if *j < nf {
                fill[*j] = m;
            }
        }
        if indicators.iter().any(|&j| j >= nf) {
            return Err(err("impute indicator index out of range"));
        }
        let fe = match m.get("derived_features") {
            Some(v) if truthy(v) => Some(parse_spec(v)?),
            _ => None,
        };
        let fmt = m.get("format").and_then(|v| v.as_str());
        let is_fe_format = fmt == Some("tfp-model-v1-fe");
        // v2 / v3: derived features optional (0.4.1: v3 was missing here, so Rust refused a v3 file with derived
        // features, which a 0.4.0 default build writes when given `features=`)
        if fmt != Some("tfp-model-v2") && fmt != Some("tfp-model-v3") && fmt != Some("tfp-model-v3.1")
            && fmt != Some("tfp-model-v4") && fmt != Some("tfp-model-v5") && is_fe_format != fe.is_some() {
            return Err(err("format and derived_features disagree in the manifest"));
        }
        let width = nf + indicators.len();
        if width > crate::format::MAX_FEATURES { return Err(err("prepared width exceeds limit")); }
        Ok(Prep { cols, fe, nf, width, fill, indicators, vectors: vec![] })
    }

    /// Read every date column under tfp-datetime/1 (tfp-serving/2 models): null, blank and nat/nan/none/null text,
    /// unreadable text, now/today, years outside 0001-9999, numbers and booleans all read as missing. The caller refuses
    /// non-zero numeric offsets before reading (dates::offset_v1). The default stays the tool's parse_datetime.
    pub fn set_datetime_v1(&mut self) {
        for c in &mut self.cols {
            if let Kind::Datetime { v1, .. } = &mut c.kind {
                *v1 = true;
            }
        }
    }

    pub fn plan(&self, header: &[String]) -> Plan {
        let mut raw: HashMap<&str, usize> = HashMap::new();
        for (i, h) in header.iter().enumerate() {
            raw.insert(h.as_str(), i); // the last duplicate wins, as csv.DictReader
        }
        let mut fe_plan = Vec::new();
        let mut derived: HashMap<&str, usize> = HashMap::new();
        if let Some(fe) = &self.fe {
            for (k, f) in fe.features.iter().enumerate() {
                fe_plan.push(
                    f.inputs
                        .iter()
                        .map(|c| match (derived.get(c.as_str()), raw.get(c.as_str())) {
                            (Some(&d), _) => Src::Derived(d),
                            (None, Some(&r)) => Src::Raw(r),
                            _ => Src::Absent,
                        })
                        .collect(),
                );
                derived.insert(f.name.as_str(), k);
            }
        }
        let cols = self
            .cols
            .iter()
            .map(|c| match (derived.get(c.name.as_str()), raw.get(c.name.as_str())) {
                (Some(&d), _) => Src::Derived(d),
                (None, Some(&r)) => Src::Raw(r),
                _ => Src::Absent,
            })
            .collect();
        let vectors: Vec<Option<usize>> = self.vectors.iter().map(|field| if field.sources.is_none() && field.text.is_none() { raw.get(field.name.as_str()).copied() } else { None }).collect();
        let splits = self.vectors.iter().zip(&vectors).map(|(field, own)| match (&field.columns, own) {
            (Some(cols), None) if field.allow_partial_missing && cols.iter().any(|c| raw.contains_key(c.as_str())) => {
                Some(cols.iter().map(|c| raw.get(c.as_str()).copied()).collect())
            }
            (Some(cols), None) if cols.iter().all(|c| raw.contains_key(c.as_str())) => {
                Some(cols.iter().map(|c| raw.get(c.as_str()).copied()).collect())
            }
            _ => None,
        }).collect();
        let texts = self.vectors.iter().map(|field| field.hosted_text.as_ref().and_then(|t| raw.get(t.as_str()).copied())).collect();
        Plan { cols, fe: fe_plan, vectors, splits, texts }
    }

    pub fn scratch(&self) -> PrepScratch {
        PrepScratch {
            raw: vec![0.0; self.nf],
            derived: vec![0.0; self.fe.as_ref().map(|f| f.features.len()).unwrap_or(0)],
            invalid_dates: vec![0; self.cols.len()],
            vectors: self.vectors.iter().map(|f| vec![0.0; f.dimension+1]).collect(),
            vector_imputed: self.vectors.iter().map(|f| vec![false; f.dimension]).collect(),
            vector_missing: vec![false; self.vectors.len()],
            vector_raw: self.vectors.iter().map(|f| vec![0.0; f.dimension]).collect(),
        }
    }

    #[inline]
    fn cell<'a>(src: Src, rows: &'a dyn RowSource, r: usize, derived: &[f64]) -> Cell<'a> {
        match src {
            Src::Raw(i) => rows.cell(r, i),
            Src::Derived(k) => Cell::Num(derived[k]),
            Src::Absent => Cell::Missing,
        }
    }

    /// Convenience API for valid inputs. Panics on an invalid embedding cell; serving callers should use try_row to
    /// return an ordinary error instead.
    pub fn row(&self, plan: &Plan, rows: &dyn RowSource, r: usize, s: &mut PrepScratch, out: &mut [f32]) {
        self.try_row(plan, rows, r, s, out).expect("invalid raw row; use Prep::try_row for checked inputs");
    }

    /// One checked raw row -> X_enc (and, for a tfp-model-v4 file, the normalized embedding blocks in the scratch).
    /// Pairs are always recomputed from their raw sides; a supplied pair cell is never read.
    pub fn try_row(&self, plan: &Plan, rows: &dyn RowSource, r: usize, s: &mut PrepScratch, out: &mut [f32]) -> Result<()> {
        if r >= rows.n_rows() || out.len() != self.width || plan.cols.len() != self.cols.len()
            || plan.vectors.len() != self.vectors.len() || plan.splits.len() != self.vectors.len() || plan.texts.len() != self.vectors.len()
            || s.vectors.len() != self.vectors.len() || s.vectors.iter().zip(&self.vectors).any(|(v, f)| v.len() != f.dimension+1)
            || s.vector_imputed.len() != self.vectors.len() || s.vector_missing.len() != self.vectors.len() || s.vector_raw.len() != self.vectors.len()
            || s.raw.len() != self.nf
            || s.derived.len() != self.fe.as_ref().map(|f| f.features.len()).unwrap_or(0)
            || plan.fe.len() != s.derived.len() {
            return Err(err("row preparation shape mismatch"));
        }
        if plan.cols.iter().chain(plan.fe.iter().flatten()).any(|src| match *src {
            Src::Raw(i) => i >= rows.header().len(), Src::Derived(i) => i >= s.derived.len(), Src::Absent => false,
        }) || plan.vectors.iter().chain(&plan.texts).flatten().chain(plan.splits.iter().flatten().flatten().flatten()).any(|&i| i >= rows.header().len()) {
            return Err(err("row preparation plan index out of range"));
        }
        if self.has_vectors() {
            // Refuse array/object carriers on ordinary or derived-feature inputs.
            for source in plan.cols.iter().chain(plan.fe.iter().flatten()).filter_map(|src| match src { Src::Raw(i) => Some(*i), _ => None }) {
                match rows.vector_cell(r, source) {
                    crate::vector_field::VectorCell::Array(_) => return Err(err("array cell on a non-vector input")),
                    crate::vector_field::VectorCell::Json(v) if v.is_array() || v.is_object() => return Err(err("array/object cell on a non-vector input")),
                    _ => {},
                }
            }
            // tool 0.11.12 / SDK 0.13.1: a hosted-text field whose vector is missing (absent, null or "") on a row
            // that sends its raw text refuses (TEXT_VECTOR_MISSING), before any cell of the row is parsed; a row with
            // neither reads the field as missing. SDK 0.16: when an embedded `text_encoder` is attached, raw text is
            // encoded in-process instead of refusing.
            for (((field, source), split), text) in self.vectors.iter().zip(&plan.vectors).zip(&plan.splits).zip(&plan.texts) {
                if field.text_encoder.is_some() { continue; }
                let (Some(t), Some(col)) = (text, field.hosted_text.as_ref()) else { continue };
                if !crate::vector_field::text_sent(rows.vector_cell(r, *t)) { continue; }
                let missing = match (source, split) {
                    (Some(i), _) => crate::vector_field::cell_missing(rows.vector_cell(r, *i)),
                    (None, Some(cols)) => {
                        let cells: Vec<Cell> = cols.iter().map(|c| c.map(|i| rows.cell(r, i)).unwrap_or(Cell::Missing)).collect();
                        crate::vector_field::parse_split(&cells, field.dimension).map_or(false, |v| v.missing)
                    }
                    (None, None) => true,
                };
                if missing { return Err(err(crate::vector_field::text_vector_message(col, &field.name, field.dimension))); }
            }
            // Parse every raw vector before constructing any pair, including missing pairs.
            let mut raw_vectors = Vec::with_capacity(self.vectors.len());
            for (j, (((field, source), split), text)) in self.vectors.iter().zip(&plan.vectors).zip(&plan.splits).zip(&plan.texts).enumerate() {
                s.vector_imputed[j].fill(false);
                let mut raw = if field.text.is_some() {
                    crate::vector_v1::ParsedVector { values: vec![], missing: true } // populated from prepared features below
                } else if let Some((a, b)) = field.sources {
                    crate::vector_v1::pair_vector(&raw_vectors[a], &raw_vectors[b]).map_err(|e| err(format!("{}: {e}", field.name)))?
                } else if let (None, Some(cols)) = (source, split) {
                    let cells: Vec<Cell> = cols.iter().map(|c| c.map(|i| rows.cell(r, i)).unwrap_or(Cell::Missing)).collect();
                    if field.allow_partial_missing {
                        crate::vector_field::parse_split_partial(&cells, field.mu(), &mut s.vector_imputed[j])
                            .map_err(|e| err(format!("{}: {}", field.name, e.0)))?
                    } else {
                        crate::vector_field::parse_split(&cells, field.dimension)
                            .map_err(|e| err(format!("{}: {}", field.name, e.0)))?
                    }
                } else {
                    let cell = source.map(|i| rows.vector_cell(r, i)).unwrap_or(crate::vector_field::VectorCell::Absent);
                    crate::vector_field::parse(cell, field.dimension).map_err(|e| err(format!("{}: {}", field.name, e.0)))?
                };
                if raw.missing && field.text.is_none() {
                    if let (Some(enc), Some(t_col)) = (&field.text_encoder, *text) {
                        if crate::vector_field::text_sent(rows.vector_cell(r, t_col)) {
                            if let Some(raw_text) = canon(rows.cell(r, t_col)) {
                                let encoded_input: Cow<'_, str> = match &field.text_prefix {
                                    Some(pfx) => Cow::Owned(format!("{pfx}{raw_text}")),
                                    None => raw_text,
                                };
                                let values = enc.encode_text(&encoded_input, field.text_max_tokens)
                                    .map_err(|e| err(format!("{}: {}", field.name, e.0)))?;
                                raw = crate::vector_v1::ParsedVector { values, missing: false };
                            }
                        }
                    }
                }
                s.vector_missing[j] = raw.missing;
                if raw.missing {
                    s.vector_imputed[j].fill(true);
                    s.vector_raw[j].fill(0.0);
                } else if raw.values.len() == s.vector_raw[j].len() {
                    s.vector_raw[j].copy_from_slice(&raw.values);
                }
                raw_vectors.push(raw);
            }
            for ((field, raw), block) in self.vectors.iter().zip(&raw_vectors).zip(&mut s.vectors) {
                if field.text.is_none() { field.normalize_into(raw, block)?; }
            }
        }
        if let Some(fe) = &self.fe {
            let mut small = [Cell::Missing; 2];
            let mut wide: Vec<Cell<'_>> = Vec::new();
            for (k, f) in fe.features.iter().enumerate() {
                let srcs = &plan.fe[k];
                let xs: &[Cell<'_>] = if srcs.len() <= 2 {
                    for (i, src) in srcs.iter().enumerate() {
                        small[i] = Self::cell(*src, rows, r, &s.derived);
                    }
                    &small[..srcs.len()]
                } else {
                    wide.clear();
                    wide.extend(srcs.iter().map(|src| Self::cell(*src, rows, r, &s.derived)));
                    &wide
                };
                s.derived[k] = eval(&f.op, xs);
            }
        }
        let mut j = 0;
        for (ci, c) in self.cols.iter().enumerate() {
            let cell = Self::cell(plan.cols[ci], rows, r, &s.derived);
            match &c.kind {
                Kind::Numeric => {
                    s.raw[j] = num(cell);
                    j += 1;
                }
                Kind::Categorical(levels) => {
                    s.raw[j] = levels.code(cell);
                    j += 1;
                }
                Kind::Datetime { parts, formats, v1 } => {
                    let sec = if *v1 {
                        match classify_v1(cell, formats) {
                            DateStatus::Valid(sec) => sec,
                            DateStatus::Invalid => {
                                s.invalid_dates[ci] += 1;
                                f64::NAN
                            }
                            DateStatus::Missing | DateStatus::Offset => f64::NAN,
                        }
                    } else {
                        parse_datetime(cell, formats)
                    };
                    for p in parts {
                        s.raw[j] = date_part(sec, *p);
                        j += 1;
                    }
                }
            }
        }
        for j in 0..self.nf {
            let v = s.raw[j];
            let f = self.fill[j];
            out[j] = (if v.is_nan() && !f.is_nan() { f } else { v }) as f32;
        }
        for (k, &j) in self.indicators.iter().enumerate() {
            out[self.nf + k] = if s.raw[j].is_nan() { 1.0 } else { 0.0 };
        }
        // Native text block fields' carriers from the prepared row.
        for (field, block) in self.vectors.iter().zip(&mut s.vectors) {
            if field.text.is_some() { *block = field.text_carrier(out)?; }
        }
        Ok(())
    }

    pub fn vector_fields(&self) -> &[crate::vector_field::VectorField] { &self.vectors }

    /// {raw embedding column: drift record} for these rows against each field's fingerprint (vector_field::drift_record).
    /// Cells are parsed as in try_row; an invalid cell is an error.
    pub fn vector_drift(&self, plan: &Plan, rows: &dyn RowSource) -> Result<Json> {
        let mut out = serde_json::Map::new();
        let mut tmp_imp = Vec::new();
        for ((field, source), split) in self.vectors.iter().zip(&plan.vectors).zip(&plan.splits) {
            let Some(fp) = &field.fingerprint else { continue };
            if field.sources.is_some() || field.text.is_some() { continue; }
            let mut stats = Vec::with_capacity(rows.n_rows());
            for r in 0..rows.n_rows() {
                let raw = if let (None, Some(cols)) = (source, split) {
                    let cells: Vec<Cell> = cols.iter().map(|c| c.map(|i| rows.cell(r, i)).unwrap_or(Cell::Missing)).collect();
                    if field.allow_partial_missing {
                        crate::vector_field::parse_split_partial(&cells, field.mu(), &mut tmp_imp)
                    } else {
                        crate::vector_field::parse_split(&cells, field.dimension)
                    }
                } else {
                    let cell = source.map(|i| rows.vector_cell(r, i)).unwrap_or(crate::vector_field::VectorCell::Absent);
                    crate::vector_field::parse(cell, field.dimension)
                }.map_err(|e| err(format!("{}: {}", field.name, e.0)))?;
                stats.push(field.row_stats(&raw));
            }
            out.insert(field.name.clone(), crate::vector_field::drift_record(fp, &stats));
        }
        Ok(Json::Object(out))
    }
    pub fn has_vectors(&self) -> bool { !self.vectors.is_empty() }
    pub fn raw_columns(&self, mut columns: Vec<String>) -> Vec<String> {
        for field in &self.vectors {
            if field.sources.is_none() && field.text.is_none() {
                if field.is_transparent_split() {
                    if let Some(cols) = &field.columns {
                        for c in cols {
                            if !columns.contains(c) { columns.push(c.clone()); }
                        }
                    }
                } else if !columns.contains(&field.name) {
                    columns.push(field.name.clone());
                }
            }
        }
        columns
    }

    /// Raw numeric column names from `header` (columns directly read as `Kind::Numeric`, plus
    /// raw columns consumed by smooth numeric derived features, plus named split-column numeric
    /// vector fields), in `header` order.
    pub fn numeric_raw_columns(&self, plan: &Plan, header: &[String]) -> Vec<(usize, String)> {
        let mut is_num = vec![false; header.len()];
        let mut is_non_num = vec![false; header.len()];
        let mut derived_num = vec![false; self.fe.as_ref().map(|f| f.features.len()).unwrap_or(0)];
        for (ci, c) in self.cols.iter().enumerate() {
            match (&c.kind, plan.cols[ci]) {
                (Kind::Numeric, Src::Raw(r)) if r < header.len() => is_num[r] = true,
                (Kind::Numeric, Src::Derived(d)) if d < derived_num.len() => derived_num[d] = true,
                (Kind::Categorical(_) | Kind::Datetime { .. }, Src::Raw(r)) if r < header.len() => is_non_num[r] = true,
                _ => {}
            }
        }
        if let Some(fe) = &self.fe {
            for k in (0..fe.features.len()).rev() {
                if derived_num[k] && crate::fe::is_numeric_grad_op(&fe.features[k].op) {
                    for &src in &plan.fe[k] {
                        match src {
                            Src::Raw(r) if r < header.len() => is_num[r] = true,
                            Src::Derived(d) if d < derived_num.len() => derived_num[d] = true,
                            _ => {}
                        }
                    }
                }
            }
        }
        for (j, field) in self.vectors.iter().enumerate() {
            if field.is_split_columns() {
                if let (None, Some(split_cols)) = (plan.vectors[j], &plan.splits[j]) {
                    for col_opt in split_cols {
                        if let Some(r) = *col_opt {
                            if r < header.len() {
                                is_num[r] = true;
                            }
                        }
                    }
                }
            }
        }
        header
            .iter()
            .enumerate()
            .filter(|&(i, _)| is_num[i] && !is_non_num[i])
            .map(|(i, name)| (i, name.clone()))
            .collect()
    }

    /// Reverse-mode backpropagation from prepared feature gradients `dx_enc[0..self.width]` back to
    /// raw header column gradients `d_raw[0..rows.header().len()]` for row `r`.
    /// Assumes `try_row` has just run for row `r` with the same `s: &PrepScratch` so `s.raw` and
    /// `s.derived` hold row `r`'s exact intermediate values.
    pub fn backward_row(
        &self,
        plan: &Plan,
        rows: &dyn RowSource,
        r: usize,
        s: &PrepScratch,
        dx_enc: &[f64],
        d_raw: &mut [f64],
    ) {
        self.backward_row_with_vectors(plan, rows, r, s, dx_enc, &[], d_raw);
    }

    /// Reverse-mode backpropagation from both prepared scalar feature gradients `dx_enc[0..self.width]`
    /// and normalized vector gradients `d_vecs[j][0..dimension]` back to raw header column gradients `d_raw`.
    /// Imputed/missing split-column entries contribute exact `0.0` derivative.
    pub fn backward_row_with_vectors(
        &self,
        plan: &Plan,
        rows: &dyn RowSource,
        r: usize,
        s: &PrepScratch,
        dx_enc: &[f64],
        d_vecs: &[Vec<f64>],
        d_raw: &mut [f64],
    ) {
        let mut d_derived = vec![0.0f64; self.fe.as_ref().map(|f| f.features.len()).unwrap_or(0)];
        let mut j = 0usize;
        for (ci, c) in self.cols.iter().enumerate() {
            match &c.kind {
                Kind::Numeric => {
                    let g = dx_enc[j];
                    if g != 0.0 && s.raw[j].is_finite() {
                        match plan.cols[ci] {
                            Src::Raw(col_idx) if col_idx < d_raw.len() => d_raw[col_idx] += g,
                            Src::Derived(d_idx) if d_idx < d_derived.len() => d_derived[d_idx] += g,
                            _ => {}
                        }
                    }
                    j += 1;
                }
                Kind::Categorical(_) => {
                    j += 1;
                }
                Kind::Datetime { parts, .. } => {
                    j += parts.len();
                }
            }
        }
        if let Some(fe) = &self.fe {
            let mut xs: Vec<Cell<'_>> = Vec::new();
            let mut d_xs: Vec<f64> = Vec::new();
            for k in (0..fe.features.len()).rev() {
                let d_out = d_derived[k];
                if d_out == 0.0 {
                    continue;
                }
                let srcs = &plan.fe[k];
                xs.clear();
                xs.extend(srcs.iter().map(|&src| Self::cell(src, rows, r, &s.derived)));
                d_xs.clear();
                d_xs.resize(srcs.len(), 0.0);
                crate::fe::backward_op(&fe.features[k].op, &xs, d_out, &mut d_xs);
                for (&src, &g) in srcs.iter().zip(&d_xs) {
                    if g == 0.0 {
                        continue;
                    }
                    match src {
                        Src::Raw(col_idx) if col_idx < d_raw.len() => d_raw[col_idx] += g,
                        Src::Derived(d_idx) if d_idx < d_derived.len() => d_derived[d_idx] += g,
                        _ => {}
                    }
                }
            }
        }
        if !d_vecs.is_empty() && !self.vectors.is_empty() {
            // Convert normalized-space gradients dL/dz_j into raw-vector-space gradients dL/dv_j,
            // chaining any derived `pair` vector field back into its two raw source vectors first.
            let mut d_raw_vec: Vec<Vec<f64>> = self.vectors.iter().enumerate().map(|(vi, field)| {
                let mut dv = vec![0.0f64; field.dimension];
                if vi < d_vecs.len() && !s.vector_missing[vi] {
                    let sd = field.sd();
                    for k in 0..field.dimension.min(d_vecs[vi].len()) {
                        let g = d_vecs[vi][k];
                        if g != 0.0 {
                            dv[k] = g / (sd[k].max(crate::vector_v1::SD_FLOOR) as f64);
                        }
                    }
                }
                dv
            }).collect();

            for (vi, field) in self.vectors.iter().enumerate() {
                if let Some((a, b)) = field.sources {
                    if s.vector_missing[vi] || s.vector_missing[a] || s.vector_missing[b] {
                        continue;
                    }
                    let d = self.vectors[a].dimension;
                    let va = &s.vector_raw[a];
                    let vb = &s.vector_raw[b];
                    let dp = &d_raw_vec[vi];
                    let (mut dot, mut na2, mut nb2) = (0.0f64, 0.0f64, 0.0f64);
                    for k in 0..d {
                        let (ak, bk) = (va[k] as f64, vb[k] as f64);
                        dot += ak * bk;
                        na2 += ak * ak;
                        nb2 += bk * bk;
                    }
                    let na = na2.sqrt();
                    let nb = nb2.sqrt();
                    let denom = na * nb + 1e-12;
                    let cos_v = dot / denom;
                    let dp_cos = dp[2 * d];
                    let mut da = vec![0.0f64; d];
                    let mut db = vec![0.0f64; d];
                    for k in 0..d {
                        let (ak, bk) = (va[k] as f64, vb[k] as f64);
                        let g_prod = dp[k];
                        da[k] += g_prod * bk;
                        db[k] += g_prod * ak;
                        let g_abs = dp[d + k];
                        if g_abs != 0.0 {
                            let sgn = if ak > bk { 1.0 } else if ak < bk { -1.0 } else { 0.0 };
                            da[k] += g_abs * sgn;
                            db[k] -= g_abs * sgn;
                        }
                        if dp_cos != 0.0 {
                            let dcos_da = (bk - if na > 0.0 { cos_v * nb * (ak / na) } else { 0.0 }) / denom;
                            let dcos_db = (ak - if nb > 0.0 { cos_v * na * (bk / nb) } else { 0.0 }) / denom;
                            da[k] += dp_cos * dcos_da;
                            db[k] += dp_cos * dcos_db;
                        }
                    }
                    for k in 0..d {
                        d_raw_vec[a][k] += da[k];
                        d_raw_vec[b][k] += db[k];
                    }
                }
            }

            for (vi, field) in self.vectors.iter().enumerate() {
                if !field.is_split_columns() || s.vector_missing[vi] {
                    continue;
                }
                if let (None, Some(split_cols)) = (plan.vectors[vi], &plan.splits[vi]) {
                    let imp = &s.vector_imputed[vi];
                    let dv = &d_raw_vec[vi];
                    for (k, col_opt) in split_cols.iter().enumerate() {
                        if k < imp.len() && imp[k] {
                            continue; // imputed entry has exact 0.0 derivative
                        }
                        if let Some(col_idx) = *col_opt {
                            if col_idx < d_raw.len() && k < dv.len() {
                                d_raw[col_idx] += dv[k];
                            }
                        }
                    }
                }
            }
        }
    }
}
