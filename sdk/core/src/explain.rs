//! Per-row local explanations (marginal occlusion & antithetic Permutation SHAP)
//! directly on the loaded quantized/float model with ZERO extra bytes baked into `.tfpb`.
//!
//! Two modes:
//! - `"fast"`: 1-feature-at-a-time marginal occlusion against either a caller/sidecar
//!   background or the model's own manifest baseline (`impute.median` mapped by exact
//!   `impute.numeric` feature offset + first categorical vocab entry; `null`/missing for
//!   datetime, text, and vector columns).
//! - `"accurate"`: Streaming antithetic Permutation SHAP over a caller-supplied or
//!   companion-sidecar background (falling back to the manifest baseline if omitted).
//!   Guarantees exact efficiency (`base_value + sum == prediction`) with bounded memory.
//!
//! Text & Vector Hardening (`tfp-runtime-0.14` / SDK 0.14.0):
//! - `in_file` raw text columns (`kind: "text"`) are perturbed as ONE logical feature
//!   (entire raw string -> baseline / `null` missing), never via internal `__nt_*` outputs.
//! - `hosted` text columns (`<col>__emb` with `text_encoding` or 6-key `encoder`) and
//!   general `vector` columns are perturbed as ONE logical feature (entire vector ->
//!   baseline / `null` missing), NEVER corrupting individual embedding coordinates.
//! - `"both"` columns (an `in_file` raw text reader on `<col>` paired with a `hosted`
//!   embedding `<col>__emb`) are grouped into ONE logical feature `<col>` so both are
//!   perturbed atomically together.
//! - Attribution keys map `<col>__emb` hosted text fields cleanly back to their logical
//!   text column name `<col>` (general non-text vectors keep their own column name).
//! - **Zero PII leakage:** `top_drivers[].value` is ALWAYS `null` for `in_file` text,
//!   `hosted` text, `"both"` text, and `vector` columns (neither raw customer text nor
//!   raw embedding float arrays are ever echoed in explanations).

use crate::columns;
use crate::serving;
use crate::{JsonNamed, Session};
use serde::Deserialize;
use serde_json::{json, Map, Value as J};
use std::collections::{BTreeSet, HashMap};
use tfp_rt::{err, Output, Point, Result, RowSource, Task, BLOCK};

pub const MAX_EXPLAIN_ROWS: usize = 256;
pub const MAX_BACKGROUND_ROWS: usize = 64;
pub const MAX_PERMUTATIONS: usize = 64;
pub const DEFAULT_PERMUTATIONS: usize = 16;
pub const DEFAULT_SEED: u64 = 42;
/// Hard cap on total perturbed feature-cells evaluated in a single explain call (prevents DoS/OOM).
pub const MAX_EXPLAIN_EVAL_CELLS: usize = 64 * 1024 * 1024;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ExplainRequest {
    rows: Vec<Map<String, J>>,
    #[serde(default)]
    mode: Option<String>,
    #[serde(default)]
    background: Option<Vec<Map<String, J>>>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    permutations: Option<usize>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    target_class: Option<J>,
    #[serde(default)]
    target_head: Option<J>,
}

/// One logical explainable feature, mapping to 1 header column (or 2 columns for a `"both"`
/// text column that carries both an `in_file` raw text input `<col>` and a `hosted` vector
/// `<col>__emb` so both are perturbed atomically together).
#[derive(Clone, Debug)]
struct FeatureGroup {
    name: String,
    cols: Vec<usize>,
    redact_value: bool,
}

/// Deterministic SplitMix64 PRNG (re-seeded per input row so attributions are batch-order independent).
struct SplitMix64(u64);
impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
    fn shuffle(&mut self, slice: &mut [usize]) {
        for i in (1..slice.len()).rev() {
            let j = (self.next_u64() as usize) % (i + 1);
            slice.swap(i, j);
        }
    }
}

/// Build a zero-byte 1-row default baseline directly from the `.tfpb` manifest.
/// Mirrors `tfp-rt/src/prep.rs`: maps `impute.numeric[i] -> impute.median[i]`
/// across the expanded `0..nf` feature vector (accounting for multi-part `datetime`
/// columns) so numeric medians never shift when a `datetime` precedes a `numeric`.
/// Text (`in_file` and `hosted`) and `vector` columns always default to `null` (missing).
#[cfg(test)]
pub(crate) fn manifest_baseline(manifest: &J, header: &[String]) -> Map<String, J> {
    manifest_baseline_with_splits(manifest, header, &[])
}

pub(crate) fn manifest_baseline_with_splits(
    manifest: &J,
    header: &[String],
    split_baselines: &[(String, f64)],
) -> Map<String, J> {
    let mut by_col: HashMap<String, J> = HashMap::new();
    for (name, mu) in split_baselines {
        if mu.is_finite() {
            by_col.insert(name.clone(), json!(*mu));
        }
    }
    let impute = manifest.get("impute");
    let medians = impute.and_then(|v| v.get("median")).and_then(J::as_array);
    let numeric_offsets = impute.and_then(|v| v.get("numeric")).and_then(J::as_array);

    let mut median_by_nf: HashMap<usize, f64> = HashMap::new();
    if let (Some(nums), Some(meds)) = (numeric_offsets, medians) {
        for (n_val, m_val) in nums.iter().zip(meds.iter()) {
            if let (Some(nf_i), Some(mv)) = (
                n_val.as_u64().and_then(|u| usize::try_from(u).ok()),
                m_val.as_f64().filter(|x| x.is_finite()),
            ) {
                median_by_nf.insert(nf_i, mv);
            }
        }
    }

    let cols = manifest.get("columns").and_then(J::as_array);
    let mut nf = 0usize;
    let mut fallback_num_idx = 0usize;
    if let Some(cols) = cols {
        for c in cols {
            let Some(name) = c.get("name").and_then(J::as_str) else {
                continue;
            };
            let kind = c.get("kind").and_then(J::as_str).unwrap_or("");
            let val = match kind {
                "numeric" => {
                    let v = if !median_by_nf.is_empty() {
                        median_by_nf.get(&nf).map(|&x| json!(x)).unwrap_or(J::Null)
                    } else {
                        medians
                            .and_then(|m| m.get(fallback_num_idx))
                            .and_then(J::as_f64)
                            .filter(|x| x.is_finite())
                            .map(|x| json!(x))
                            .unwrap_or(J::Null)
                    };
                    nf += 1;
                    fallback_num_idx += 1;
                    v
                }
                "categorical" => {
                    nf += 1;
                    c.get("vocab")
                        .and_then(J::as_array)
                        .and_then(|v| v.first())
                        .cloned()
                        .unwrap_or(J::Null)
                }
                "datetime" => {
                    let n_parts = c
                        .get("parts")
                        .and_then(J::as_array)
                        .map(|a| a.len())
                        .unwrap_or(0);
                    nf += n_parts;
                    J::Null
                }
                _ => J::Null,
            };
            by_col.insert(name.to_owned(), val);
        }
    }
    let mut row = Map::with_capacity(header.len());
    for name in header {
        let val = by_col.remove(name).unwrap_or(J::Null);
        row.insert(name.clone(), val);
    }
    row
}

/// Build the list of logical explainable features for `session`:
/// - Excludes ranking metadata columns (`group`, `candidate_id`).
/// - Maps hosted-text embedding columns `<col>__emb` to their logical text name `<col>`.
/// - Merges `"both"` columns (`in_file` raw `<col>` + `hosted` `<col>__emb`) into ONE
///   atomic `FeatureGroup` so both are perturbed together and attributed once under `<col>`.
/// - Marks every `in_file` text, `hosted` text, `"both"` text, and `vector` column with
///   `redact_value = true` so raw text / embedding arrays are never leaked in explanations.
fn feature_groups(session: &Session) -> Vec<FeatureGroup> {
    let mut meta: BTreeSet<String> = BTreeSet::new();
    if let Some(c) = &session.contract {
        for name in &c.ranking {
            meta.insert(name.clone());
        }
    }
    if session.model.task() == Task::Ranking {
        let m = session.model.manifest();
        for key in ["group", "candidate_id"] {
            if let Some(name) = m["ranking"][key].as_str() {
                meta.insert(name.to_owned());
            }
        }
    }

    // Collect in-file native text column names from the manifest (works with or without contract).
    let mut native_text_cols: BTreeSet<String> = BTreeSet::new();
    if let Some(readers) = session
        .model
        .manifest()
        .get("native_text")
        .and_then(|nt| nt.get("readers"))
        .and_then(J::as_array)
    {
        for r in readers {
            if let Some(col) = r.get("column").and_then(J::as_str) {
                native_text_cols.insert(col.to_owned());
            }
        }
    }

    // Collect SDK 0.16+ embedded-text raw column names from both `vector_fields` and `serving.preprocessing.columns`
    // so raw text cells are ALWAYS redacted in explanations (zero PII leak), with or without a serving contract.
    let mut embedded_text_cols: BTreeSet<String> = BTreeSet::new();
    if let Some(vfields) = session
        .model
        .manifest()
        .get("vector_fields")
        .and_then(J::as_array)
    {
        for f in vfields {
            if f["kind"] == "vector" && f.get("embedded_encoder").and_then(J::as_str).is_some() {
                let col = f.get("text_column").and_then(J::as_str).or_else(|| {
                    f.get("name")
                        .and_then(J::as_str)
                        .and_then(|n| n.strip_suffix("__emb"))
                });
                if let Some(c) = col.filter(|s| !s.is_empty()) {
                    embedded_text_cols.insert(c.to_owned());
                }
            }
        }
    }
    if let Some(pcols) = session
        .model
        .manifest()
        .get("serving")
        .and_then(|s| s.get("preprocessing"))
        .and_then(|p| p.get("columns"))
        .and_then(J::as_array)
    {
        for p in pcols {
            if p.get("embedded_text").is_some() {
                if let Some(col) = p.get("name").and_then(J::as_str).filter(|s| !s.is_empty()) {
                    embedded_text_cols.insert(col.to_owned());
                }
            }
        }
    }

    // Map raw vector column name -> optional logical hosted/embedded-text column name.
    let mut vector_logical_name: HashMap<&str, Option<&str>> = HashMap::new();
    for vi in session.vector_inputs.iter() {
        vector_logical_name.insert(vi.name.as_str(), vi.text.as_deref());
    }

    let mut groups: Vec<FeatureGroup> = Vec::new();
    let mut group_pos_by_name: HashMap<String, usize> = HashMap::new();

    for (col_idx, header_name) in session.header.iter().enumerate() {
        if meta.contains(header_name) {
            continue;
        }
        let is_vec = session.vectors.iter().any(|(c, _)| *c == col_idx)
            || vector_logical_name.contains_key(header_name.as_str());
        let hosted_logical = vector_logical_name
            .get(header_name.as_str())
            .and_then(|opt| *opt);
        let is_native_text = native_text_cols.contains(header_name);
        let is_embedded_text = embedded_text_cols.contains(header_name);
        let contract_redacted = session
            .contract
            .as_ref()
            .map_or(false, |c| c.is_text_or_vector_col(col_idx));

        let logical_name = hosted_logical
            .map(str::to_owned)
            .unwrap_or_else(|| header_name.clone());
        let redact = is_vec || is_native_text || is_embedded_text || hosted_logical.is_some() || contract_redacted;

        if let Some(&existing) = group_pos_by_name.get(&logical_name) {
            // Merge `"both"` (`in_file` raw text `<col>` + `hosted` `<col>__emb`) into ONE atomic feature.
            groups[existing].cols.push(col_idx);
            groups[existing].redact_value |= redact;
        } else {
            let pos = groups.len();
            group_pos_by_name.insert(logical_name.clone(), pos);
            groups.push(FeatureGroup {
                name: logical_name,
                cols: vec![col_idx],
                redact_value: redact,
            });
        }
    }
    groups
}

fn ranking_group_index(session: &Session) -> Option<usize> {
    if session.model.task() != Task::Ranking {
        return None;
    }
    let m = session.model.manifest();
    session
        .header
        .iter()
        .position(|h| Some(h.as_str()) == m["ranking"]["group"].as_str())
}

fn resolve_target_index(
    session: &Session,
    task: Task,
    out: &Output,
    row_idx: usize,
    requested: Option<&J>,
) -> Result<(usize, J)> {
    let m = session.model.manifest();
    match task {
        Task::Binary => {
            let pos = session
                .contract
                .as_ref()
                .and_then(|c| c.positive)
                .unwrap_or_else(|| if out.n_out >= 2 { 1 } else { 0 });
            let idx = match requested {
                None | Some(J::Null) => pos,
                Some(v) => match_class_index(session, m, v, out.n_out)?,
            };
            let label = class_label(session, m, idx);
            Ok((idx, label))
        }
        Task::Multiclass => {
            let idx = match requested {
                None | Some(J::Null) => out.label[row_idx],
                Some(v) => match_class_index(session, m, v, out.n_out)?,
            };
            let label = class_label(session, m, idx);
            Ok((idx, label))
        }
        Task::Ordinal => match requested {
            None | Some(J::Null) => Ok((usize::MAX, json!("expected_grade"))),
            Some(v) => {
                let idx = match_class_index(session, m, v, out.n_out)?;
                Ok((idx, class_label(session, m, idx)))
            }
        },
        Task::Multilabel => {
            let labels = m.get("labels").and_then(J::as_array);
            let idx = match requested {
                None | Some(J::Null) => {
                    let base = row_idx * out.n_out;
                    let mut best = 0usize;
                    let mut best_p = f32::NEG_INFINITY;
                    for j in 0..out.n_out {
                        let p = out.probabilities[base + j];
                        if p > best_p {
                            best_p = p;
                            best = j;
                        }
                    }
                    best
                }
                Some(v) => {
                    // Match label name first before positional index.
                    if let Some(s) = v.as_str() {
                        labels
                            .and_then(|arr| arr.iter().position(|x| x.as_str() == Some(s)))
                            .ok_or_else(|| err("unknown multilabel target_class"))?
                    } else if let Some(u) = v.as_u64().and_then(|x| usize::try_from(x).ok()) {
                        if u >= out.n_out {
                            return Err(err("target_class index out of range"));
                        }
                        u
                    } else {
                        return Err(err("invalid target_class"));
                    }
                }
            };
            let name = labels
                .and_then(|arr| arr.get(idx))
                .cloned()
                .unwrap_or_else(|| json!(idx));
            Ok((idx, name))
        }
        Task::MultiRegression => {
            if requested.is_some() && !matches!(requested, Some(J::Null)) {
                return Err(err("use target_head (not target_class) for multi_regression models"));
            }
            let name = m["multi_regression"]["targets"]
                .as_array()
                .and_then(|a| a.first())
                .cloned()
                .unwrap_or_else(|| json!(0));
            Ok((0, name))
        }
        Task::Regression | Task::Count | Task::Ranking => {
            if requested.is_some() && !matches!(requested, Some(J::Null)) {
                return Err(err("target_class is not supported for scalar tasks"));
            }
            let name = if task == Task::Ranking {
                "score"
            } else {
                "prediction"
            };
            Ok((0, json!(name)))
        }
    }
}

/// Match class value against declared contract/manifest labels FIRST, and only
/// fall back to positional class index if no label matches (prevents integer
/// labels like `[1, 2, 3]` from being misread as 0-based indices).
fn match_class_index(session: &Session, m: &J, v: &J, n_out: usize) -> Result<usize> {
    if let Some(c) = &session.contract {
        if let Some(pos) = c.labels.iter().position(|l| l == v) {
            return Ok(pos);
        }
    }
    if let Some(arr) = m.get("classes").and_then(J::as_array) {
        if let Some(pos) = arr.iter().position(|l| l == v) {
            return Ok(pos);
        }
    }
    if let Some(u) = v.as_u64().and_then(|x| usize::try_from(x).ok()) {
        if u < n_out {
            return Ok(u);
        }
    }
    Err(err("target_class does not match any model class"))
}

fn class_label(session: &Session, m: &J, idx: usize) -> J {
    if let Some(c) = &session.contract {
        if let Some(l) = c.labels.get(idx) {
            return l.clone();
        }
    }
    m.get("classes")
        .and_then(J::as_array)
        .and_then(|arr| arr.get(idx))
        .cloned()
        .unwrap_or_else(|| json!(idx))
}

fn scalar_of(task: Task, out: &Output, r: usize, target_idx: usize) -> f64 {
    match task {
        Task::Binary | Task::Multiclass | Task::Multilabel => {
            out.probabilities[r * out.n_out + target_idx] as f64
        }
        Task::Ordinal => {
            if target_idx == usize::MAX {
                out.expected_grade[r]
            } else {
                out.probabilities[r * out.n_out + target_idx] as f64
            }
        }
        Task::Ranking => out.score[r],
        Task::MultiRegression => out.prediction[r * out.n_out + target_idx],
        Task::Regression | Task::Count => out.prediction[r],
    }
}

fn multi_regression_targets(m: &J, n_out: usize) -> Vec<String> {
    m["multi_regression"]["targets"]
        .as_array()
        .map(|arr| {
            arr.iter()
                .enumerate()
                .map(|(i, v)| v.as_str().map(str::to_owned).unwrap_or_else(|| format!("y{i}")))
                .collect()
        })
        .unwrap_or_else(|| (0..n_out).map(|i| format!("y{i}")).collect())
}

fn resolve_target_head(m: &J, n_out: usize, requested: &J) -> Result<(usize, String)> {
    let targets = multi_regression_targets(m, n_out);
    if let Some(s) = requested.as_str() {
        let idx = targets
            .iter()
            .position(|t| t == s)
            .ok_or_else(|| err(format!("unknown multi_regression target_head: {s}")))?;
        return Ok((idx, targets[idx].clone()));
    }
    if let Some(u) = requested.as_u64().and_then(|x| usize::try_from(x).ok()) {
        if u < targets.len() {
            return Ok((u, targets[u].clone()));
        }
        return Err(err("target_head index out of range"));
    }
    Err(err("invalid target_head"))
}

/// Balance fast marginal occlusion residuals so `base_value + sum(contrib) == prediction`
/// while preserving null players (`raw == 0 -> 0`) and exact raw occlusion on additive models.
fn rebalance_fast_efficiency(contrib: &mut [f64], pred: f64, base_value: f64) {
    let d = contrib.len();
    if d == 0 {
        return;
    }
    let sum_raw: f64 = contrib.iter().sum();
    let residual = (pred - base_value) - sum_raw;
    if residual.abs() <= 1e-15 {
        return;
    }
    let sum_abs: f64 = contrib.iter().map(|v| v.abs()).sum();
    if sum_abs > 1e-12 {
        for c in contrib.iter_mut() {
            *c += residual * (c.abs() / sum_abs);
        }
    } else {
        let share = residual / (d as f64);
        for c in contrib.iter_mut() {
            *c += share;
        }
    }
}

impl Session {
    /// Validate caller-provided rows against the serving contract (when present) and
    /// `vector_absence` (`TEXT_VECTOR_MISSING` / split-column check), ensuring `explain_json`
    /// enforces the exact same input checks as `predict_json` (including allowing absent
    /// embedding cells as missing under SDK 0.13.1+).
    fn validate_explain_rows(
        &self,
        raw_maps: &[Map<String, J>],
        rows: &[Vec<J>],
        present_flags: &[Vec<bool>],
    ) -> Result<()> {
        if !self.vector_inputs.is_empty() {
            let objs: Vec<J> = raw_maps.iter().map(|m| J::Object(m.clone())).collect();
            self.vector_absence(objs.len(), &JsonNamed(&objs))?;
        }
        let Some(contract) = self.contract.as_deref() else {
            return Ok(());
        };
        let header = &self.header;
        let row_refs: Vec<Vec<&J>> = rows.iter().map(|r| r.iter().collect()).collect();
        let records = columns::JsonRows {
            header,
            rows: row_refs,
        };
        contract.validate(&records, |r, c| present_flags[r][c])
    }

    /// Evaluate a bounded batch of JSON rows directly into `tfp_rt::Output` without
    /// cloning the model manifest or serializing JSON answers.
    fn eval_raw_rows(
        &mut self,
        rows: &[Vec<J>],
        point: Option<Point>,
        group_col: Option<usize>,
    ) -> Result<Output> {
        let header = self.header.clone();
        let nrows = rows.len();
        let no = self.model.n_out();
        let task = self.model.task();

        let row_refs: Vec<Vec<&J>> = rows.iter().map(|r| r.iter().collect()).collect();
        let records = columns::JsonRows {
            header: &header,
            rows: row_refs,
        };

        let contract_arc = self.contract.clone();
        let source_ref: &dyn RowSource;
        let serving_input;
        if let Some(contract) = contract_arc.as_deref() {
            serving_input = serving::Input {
                source: &records,
                contract,
            };
            source_ref = &serving_input;
        } else {
            source_ref = &records;
        }

        let groups = if task == Task::Ranking {
            Some(
                (0..nrows)
                    .map(|r| {
                        group_col.and_then(|i| {
                            tfp_rt::text::canon(source_ref.cell(r, i)).map(|s| s.into_owned())
                        })
                    })
                    .collect(),
            )
        } else {
            None
        };

        self.scratch.take_invalid_dates();
        self.logits.resize(nrows * no, 0.0);
        self.scores.resize(nrows * no, 0);
        for start in (0..nrows).step_by(BLOCK) {
            let n = (nrows - start).min(BLOCK);
            self.model.evaluate(
                &self.plan,
                source_ref,
                start,
                n,
                &mut self.scratch,
                &mut self.logits[start * no..(start + n) * no],
                &mut self.scores[start * no..(start + n) * no],
            )?;
        }
        let sections = self.model.sections(Some(source_ref))?;
        let out = self.model.answer(
            std::mem::take(&mut self.logits),
            &self.scores,
            point,
            groups,
            sections,
        )?;
        Ok(out)
    }

    fn score_multi_matrix(&mut self, rows: &[Vec<J>]) -> Result<Vec<f64>> {
        if rows.is_empty() {
            return Ok(Vec::new());
        }
        let width = self.input_cell_width()?;
        let no = self.model.n_out();
        let max_chunk = (crate::MAX_CELLS / width.max(1))
            .min(crate::MAX_CELLS / no.max(1))
            .min(crate::MAX_ROWS)
            .max(1);
        let mut scores = Vec::with_capacity(rows.len() * no);
        for chunk in rows.chunks(max_chunk) {
            let out = self.eval_raw_rows(chunk, None, None)?;
            scores.extend_from_slice(&out.prediction);
            self.logits = out.logits;
        }
        Ok(scores)
    }

    fn score_matrix(
        &mut self,
        rows: &[Vec<J>],
        task: Task,
        target_idx: usize,
        group_col: Option<usize>,
    ) -> Result<Vec<f64>> {
        if rows.is_empty() {
            return Ok(Vec::new());
        }
        let width = self.input_cell_width()?;
        let max_chunk = (crate::MAX_CELLS / width.max(1))
            .min(crate::MAX_CELLS / self.model.n_out().max(1))
            .min(crate::MAX_ROWS)
            .max(1);
        let mut scores = Vec::with_capacity(rows.len());
        for chunk in rows.chunks(max_chunk) {
            let out = self.eval_raw_rows(chunk, None, group_col)?;
            for r in 0..out.n {
                scores.push(scalar_of(task, &out, r, target_idx));
            }
            self.logits = out.logits;
        }
        Ok(scores)
    }

    /// Per-row local feature attributions (`mode = "fast" | "accurate"`).
    /// Zero extra bytes are required in the `.tfpb` file.
    pub fn explain_json(&mut self, request: &[u8]) -> Result<Vec<u8>> {
        if request.len() > crate::MAX_REQUEST_BYTES {
            return Err(err("explain request exceeds 4 MiB"));
        }
        let req: ExplainRequest = serde_json::from_slice(request)
            .map_err(|e| err(format!("explain request JSON: {e}")))?;
        if req.rows.is_empty() {
            return Err(err("explain requires at least 1 row"));
        }
        if req.rows.len() > MAX_EXPLAIN_ROWS {
            return Err(err(format!(
                "explain batch exceeds {MAX_EXPLAIN_ROWS} rows"
            )));
        }
        if let Some(k) = req.top_k {
            if k == 0 {
                return Err(err("top_k must be at least 1"));
            }
        }
        if let Some(p) = req.permutations {
            if p == 0 || p > MAX_PERMUTATIONS {
                return Err(err(format!(
                    "permutations must be between 1 and {MAX_PERMUTATIONS}"
                )));
            }
        }

        let header = self.header.clone();
        let groups = feature_groups(self);
        let d = groups.len();
        let task = self.model.task();
        let group_col = ranking_group_index(self);

        let has_target_head = req.target_head.as_ref().map_or(false, |v| !v.is_null());
        let has_target_class = req.target_class.as_ref().map_or(false, |v| !v.is_null());
        if has_target_head && has_target_class {
            return Err(err("specify either target_head or target_class, not both"));
        }
        if has_target_head && task != Task::MultiRegression {
            return Err(err("target_head is supported only for multi_regression models"));
        }
        if has_target_class && task == Task::MultiRegression {
            return Err(err("use target_head (not target_class) for multi_regression models"));
        }
        let explicit_mr_head: Option<(usize, String)> = if task == Task::MultiRegression {
            match req.target_head.as_ref().filter(|v| !v.is_null()) {
                Some(v) => Some(resolve_target_head(self.model.manifest(), self.model.n_out(), v)?),
                None => None,
            }
        } else {
            None
        };

        let (bg_maps, bg_source) = match req.background {
            Some(bg) if !bg.is_empty() => {
                if bg.len() > MAX_BACKGROUND_ROWS {
                    return Err(err(format!(
                        "background exceeds {MAX_BACKGROUND_ROWS} rows"
                    )));
                }
                (bg, "supplied")
            }
            _ => (
                vec![manifest_baseline_with_splits(
                    self.model.manifest(),
                    &header,
                    &self.model.vector_split_baselines(),
                )],
                "manifest_baseline",
            ),
        };

        let mode = match req.mode.as_deref() {
            Some("fast") => "fast",
            Some("accurate") => "accurate",
            None => {
                if bg_source == "supplied" {
                    "accurate"
                } else {
                    "fast"
                }
            }
            Some(_) => return Err(err("explain mode must be \"fast\" or \"accurate\"")),
        };

        let perms = req.permutations.unwrap_or(DEFAULT_PERMUTATIONS);
        let seed = req.seed.unwrap_or(DEFAULT_SEED);

        // Enforce a hard total-cell compute budget to prevent OOM/DoS on very wide tables.
        let cell_width = self.input_cell_width()?.max(1);
        let rows_per_input = if mode == "fast" {
            bg_maps.len().min(16).saturating_mul(1 + d)
        } else {
            perms.saturating_mul(2).saturating_mul(1 + d)
        };
        let total_eval_cells = req
            .rows
            .len()
            .saturating_mul(rows_per_input)
            .saturating_mul(cell_width);
        if total_eval_cells > MAX_EXPLAIN_EVAL_CELLS {
            return Err(err(
                "explain request exceeds cell evaluation budget; reduce rows, permutations, or use mode=\"fast\"",
            ));
        }

        let to_vec_and_present = |m: &Map<String, J>| -> Result<(Vec<J>, Vec<bool>)> {
            for (name, val) in m {
                let is_vec = self.vectors.iter().any(|(c, _)| header[*c] == *name);
                if val.is_object() || (val.is_array() && !is_vec) {
                    return Err(err("explain cells must be scalar except declared raw vectors"));
                }
            }
            let mut vals = Vec::with_capacity(header.len());
            let mut pres = Vec::with_capacity(header.len());
            for name in header.iter() {
                match m.get(name) {
                    Some(v) => {
                        vals.push(v.clone());
                        pres.push(true);
                    }
                    None => {
                        vals.push(J::Null);
                        pres.push(false);
                    }
                }
            }
            Ok((vals, pres))
        };

        let mut x_rows = Vec::with_capacity(req.rows.len());
        let mut x_present = Vec::with_capacity(req.rows.len());
        for m in &req.rows {
            let (v, p) = to_vec_and_present(m)?;
            x_rows.push(v);
            x_present.push(p);
        }
        self.validate_explain_rows(&req.rows, &x_rows, &x_present)?;

        let mut bg_rows = Vec::with_capacity(bg_maps.len());
        let mut bg_present = Vec::with_capacity(bg_maps.len());
        for m in &bg_maps {
            let (v, p) = to_vec_and_present(m)?;
            bg_rows.push(v);
            bg_present.push(p);
        }
        if bg_source == "supplied" {
            self.validate_explain_rows(&bg_maps, &bg_rows, &bg_present)?;
        }

        let orig_out = self.eval_raw_rows(&x_rows, None, group_col)?;

        let reported_bg_rows = if mode == "fast" {
            bg_rows.len().min(16)
        } else {
            bg_rows.len().min(perms * 2)
        };

        // Coupled multi-target regression path:
        // - If `target_head` is omitted, evaluate ALL K heads simultaneously in ONE pass and emit
        //   head-0 top-level fields + `heads` map + coupled `tradeoff_drivers`.
        // - If `target_head` is explicit, explain that exact head with exact efficiency in both modes.
        if task == Task::MultiRegression {
            let k_heads = self.model.n_out();
            let target_names = multi_regression_targets(self.model.manifest(), k_heads);
            let target_scales: Vec<f64> = self
                .model
                .manifest()["multi_regression"]["target_scale"]
                .as_array()
                .map(|a| {
                    a.iter()
                        .map(|v| v.as_f64().filter(|x| x.is_finite() && *x > 0.0).unwrap_or(1.0))
                        .collect()
                })
                .unwrap_or_else(|| vec![1.0; k_heads]);
            let orig_preds_all = orig_out.prediction.clone();
            self.logits = orig_out.logits;

            let mut explanations = Vec::with_capacity(x_rows.len());
            let top_k_count = req.top_k.unwrap_or(d).min(d);

            for (r_idx, x) in x_rows.iter().enumerate() {
                let mut rng = SplitMix64(seed);
                let row_preds = &orig_preds_all[r_idx * k_heads..(r_idx + 1) * k_heads];
                let head_indices: Vec<usize> = match &explicit_mr_head {
                    Some((idx, _)) => vec![*idx],
                    None => (0..k_heads).collect(),
                };
                let mut contrib = vec![vec![0.0f64; d]; k_heads];
                let mut base_vals = vec![0.0f64; k_heads];

                if d == 0 {
                    for &h in &head_indices {
                        base_vals[h] = row_preds[h];
                    }
                } else if mode == "fast" {
                    let bg_use = bg_rows.len().min(16);
                    let mut chunk_buf = Vec::with_capacity(1 + d);
                    for b in &bg_rows[..bg_use] {
                        chunk_buf.clear();
                        let mut base_row = x.clone();
                        for g in &groups {
                            for &c in &g.cols {
                                base_row[c] = b[c].clone();
                            }
                        }
                        chunk_buf.push(base_row);
                        for g in &groups {
                            let mut masked = x.clone();
                            for &c in &g.cols {
                                masked[c] = b[c].clone();
                            }
                            chunk_buf.push(masked);
                        }
                        let scores = self.score_multi_matrix(&chunk_buf)?;
                        for &h in &head_indices {
                            base_vals[h] += scores[h];
                            let pred_h = row_preds[h];
                            for f_i in 0..d {
                                contrib[h][f_i] += pred_h - scores[(1 + f_i) * k_heads + h];
                            }
                        }
                    }
                    let inv = 1.0 / (bg_use as f64);
                    for &h in &head_indices {
                        base_vals[h] *= inv;
                        for c in &mut contrib[h] {
                            *c *= inv;
                        }
                        rebalance_fast_efficiency(&mut contrib[h], row_preds[h], base_vals[h]);
                    }
                } else {
                    let n_bg = bg_rows.len();
                    let mut bg_order: Vec<usize> = (0..n_bg).collect();
                    rng.shuffle(&mut bg_order);
                    let total_paths = perms * 2;
                    let mut order: Vec<usize> = (0..d).collect();
                    let mut pair_buf = Vec::with_capacity(2 * (d + 1));

                    for p_i in 0..perms {
                        rng.shuffle(&mut order);
                        let fwd = order.clone();
                        let mut rev = order.clone();
                        rev.reverse();

                        pair_buf.clear();
                        let bg_fwd = &bg_rows[bg_order[(2 * p_i) % n_bg]];
                        let bg_rev = &bg_rows[bg_order[(2 * p_i + 1) % n_bg]];
                        for (seq, b) in [(&fwd, bg_fwd), (&rev, bg_rev)] {
                            let mut cur = x.clone();
                            for g in &groups {
                                for &c in &g.cols {
                                    cur[c] = b[c].clone();
                                }
                            }
                            pair_buf.push(cur.clone());
                            for &f_i in seq.iter() {
                                for &c in &groups[f_i].cols {
                                    cur[c] = x[c].clone();
                                }
                                pair_buf.push(cur.clone());
                            }
                        }
                        let scores = self.score_multi_matrix(&pair_buf)?;
                        let stride = d + 1;
                        for (path_k, seq) in [&fwd, &rev].into_iter().enumerate() {
                            let off = path_k * stride;
                            for &h in &head_indices {
                                base_vals[h] += scores[off * k_heads + h];
                                for (step, &f_i) in seq.iter().enumerate() {
                                    contrib[h][f_i] += scores[(off + step + 1) * k_heads + h]
                                        - scores[(off + step) * k_heads + h];
                                }
                            }
                        }
                    }
                    let inv = 1.0 / (total_paths as f64);
                    for &h in &head_indices {
                        base_vals[h] *= inv;
                        for c in &mut contrib[h] {
                            *c *= inv;
                        }
                    }
                }

                let build_drivers = |c_vec: &[f64]| -> Vec<J> {
                    let mut drivers: Vec<(usize, f64)> = c_vec.iter().copied().enumerate().collect();
                    drivers.sort_by(|a, b| {
                        b.1.abs()
                            .partial_cmp(&a.1.abs())
                            .unwrap_or(std::cmp::Ordering::Equal)
                            .then_with(|| a.0.cmp(&b.0))
                    });
                    drivers
                        .into_iter()
                        .take(top_k_count)
                        .map(|(f_i, phi)| {
                            let g = &groups[f_i];
                            let val = if g.redact_value { J::Null } else { x[g.cols[0]].clone() };
                            json!({"feature": g.name, "value": val, "contribution": phi})
                        })
                        .collect()
                };

                if let Some((h, ref h_name)) = explicit_mr_head {
                    let sum_h: f64 = contrib[h].iter().sum();
                    explanations.push(json!({
                        "prediction": row_preds[h],
                        "base_value": base_vals[h],
                        "explained_target": h_name,
                        "sum_contributions": sum_h,
                        "top_drivers": build_drivers(&contrib[h]),
                    }));
                } else {
                    let mut heads_map = Map::with_capacity(k_heads);
                    for h in 0..k_heads {
                        let sum_h: f64 = contrib[h].iter().sum();
                        heads_map.insert(
                            target_names[h].clone(),
                            json!({
                                "prediction": row_preds[h],
                                "base_value": base_vals[h],
                                "sum_contributions": sum_h,
                                "top_drivers": build_drivers(&contrib[h]),
                            }),
                        );
                    }
                    let mut f_rank: Vec<(usize, f64)> = (0..d)
                        .map(|f_i| {
                            let score = (0..k_heads)
                                .map(|h| contrib[h][f_i].abs() / target_scales[h].max(1e-12))
                                .fold(0.0f64, f64::max);
                            (f_i, score)
                        })
                        .collect();
                    f_rank.sort_by(|a, b| {
                        b.1.partial_cmp(&a.1)
                            .unwrap_or(std::cmp::Ordering::Equal)
                            .then_with(|| a.0.cmp(&b.0))
                    });
                    let tradeoff_drivers: Vec<J> = f_rank
                        .into_iter()
                        .take(top_k_count)
                        .map(|(f_i, _)| {
                            let g = &groups[f_i];
                            let val = if g.redact_value { J::Null } else { x[g.cols[0]].clone() };
                            let mut by_head = Map::with_capacity(k_heads);
                            for h in 0..k_heads {
                                by_head.insert(target_names[h].clone(), json!(contrib[h][f_i]));
                            }
                            json!({
                                "feature": g.name,
                                "value": val,
                                "contributions": J::Object(by_head),
                            })
                        })
                        .collect();
                    let sum_0: f64 = contrib[0].iter().sum();
                    explanations.push(json!({
                        "prediction": row_preds[0],
                        "base_value": base_vals[0],
                        "explained_target": target_names[0],
                        "sum_contributions": sum_0,
                        "top_drivers": build_drivers(&contrib[0]),
                        "heads": J::Object(heads_map),
                        "tradeoff_drivers": tradeoff_drivers,
                    }));
                }
            }

            let method = if mode == "fast" {
                "marginal_occlusion"
            } else {
                "permutation_shap"
            };
            let out_doc = json!({
                "method": method,
                "mode": mode,
                "background_source": bg_source,
                "background_rows": reported_bg_rows,
                "permutations": if mode == "accurate" { perms } else { 0 },
                "explanations": explanations,
            });
            return serde_json::to_vec(&out_doc).map_err(|e| err(e.to_string()));
        }

        let mut target_specs = Vec::with_capacity(x_rows.len());
        let mut orig_preds = Vec::with_capacity(x_rows.len());
        for r in 0..x_rows.len() {
            let (t_idx, t_label) =
                resolve_target_index(self, task, &orig_out, r, req.target_class.as_ref())?;
            orig_preds.push(scalar_of(task, &orig_out, r, t_idx));
            target_specs.push((t_idx, t_label));
        }
        self.logits = orig_out.logits;

        let mut explanations = Vec::with_capacity(x_rows.len());

        for (r_idx, x) in x_rows.iter().enumerate() {
            // Re-seed per row so attributions are strictly independent of batch order.
            let mut rng = SplitMix64(seed);
            let (target_idx, target_label) = &target_specs[r_idx];
            let pred = orig_preds[r_idx];
            let mut contrib = vec![0.0f64; d];
            let base_value: f64;

            if d == 0 {
                base_value = pred;
            } else if mode == "fast" {
                // Stream 1 background row at a time (`1 + d` rows per chunk).
                let bg_use = bg_rows.len().min(16);
                let mut base_sum = 0.0f64;
                let mut chunk_buf = Vec::with_capacity(1 + d);
                for b in &bg_rows[..bg_use] {
                    chunk_buf.clear();
                    let mut base_row = x.clone();
                    for g in &groups {
                        for &c in &g.cols {
                            base_row[c] = b[c].clone();
                        }
                    }
                    chunk_buf.push(base_row);
                    for g in &groups {
                        let mut masked = x.clone();
                        for &c in &g.cols {
                            masked[c] = b[c].clone();
                        }
                        chunk_buf.push(masked);
                    }
                    let scores = self.score_matrix(&chunk_buf, task, *target_idx, group_col)?;
                    base_sum += scores[0];
                    for f_i in 0..d {
                        contrib[f_i] += pred - scores[1 + f_i];
                    }
                }
                base_value = base_sum / (bg_use as f64);
                for c in &mut contrib {
                    *c /= bg_use as f64;
                }
            } else {
                // Streaming Antithetic Permutation SHAP.
                // Evaluates 1 antithetic pair (fwd + rev) at a time so peak memory stays
                // O(2 * (d + 1)) instead of O(2 * perms * (d + 1)).
                let n_bg = bg_rows.len();
                let mut bg_order: Vec<usize> = (0..n_bg).collect();
                rng.shuffle(&mut bg_order);
                let total_paths = perms * 2;
                let mut order: Vec<usize> = (0..d).collect();
                let mut pair_buf = Vec::with_capacity(2 * (d + 1));
                let mut base_sum = 0.0f64;

                for p_i in 0..perms {
                    rng.shuffle(&mut order);
                    let fwd = order.clone();
                    let mut rev = order.clone();
                    rev.reverse();

                    pair_buf.clear();
                    let bg_fwd = &bg_rows[bg_order[(2 * p_i) % n_bg]];
                    let bg_rev = &bg_rows[bg_order[(2 * p_i + 1) % n_bg]];
                    for (seq, b) in [(&fwd, bg_fwd), (&rev, bg_rev)] {
                        let mut cur = x.clone();
                        for g in &groups {
                            for &c in &g.cols {
                                cur[c] = b[c].clone();
                            }
                        }
                        pair_buf.push(cur.clone());
                        for &f_i in seq.iter() {
                            for &c in &groups[f_i].cols {
                                cur[c] = x[c].clone();
                            }
                            pair_buf.push(cur.clone());
                        }
                    }

                    let scores = self.score_matrix(&pair_buf, task, *target_idx, group_col)?;
                    let stride = d + 1;
                    for (path_k, seq) in [&fwd, &rev].into_iter().enumerate() {
                        let off = path_k * stride;
                        base_sum += scores[off];
                        for (step, &f_i) in seq.iter().enumerate() {
                            contrib[f_i] += scores[off + step + 1] - scores[off + step];
                        }
                    }
                }
                base_value = base_sum / (total_paths as f64);
                for c in &mut contrib {
                    *c /= total_paths as f64;
                }
            }

            let sum_contributions: f64 = contrib.iter().sum();
            let mut drivers: Vec<(usize, f64)> = contrib.iter().copied().enumerate().collect();
            drivers.sort_by(|a, b| {
                b.1.abs()
                    .partial_cmp(&a.1.abs())
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| a.0.cmp(&b.0))
            });
            let k = req.top_k.unwrap_or(d).min(d);
            let top_drivers: Vec<J> = drivers
                .into_iter()
                .take(k)
                .map(|(f_i, phi)| {
                    let g = &groups[f_i];
                    // Zero PII leakage: never echo raw text strings or raw embedding vectors.
                    let val = if g.redact_value {
                        J::Null
                    } else {
                        x[g.cols[0]].clone()
                    };
                    json!({
                        "feature": g.name,
                        "value": val,
                        "contribution": phi,
                    })
                })
                .collect();

            explanations.push(json!({
                "prediction": pred,
                "base_value": base_value,
                "explained_target": target_label,
                "sum_contributions": sum_contributions,
                "top_drivers": top_drivers,
            }));
        }

        let method = if mode == "fast" {
            "marginal_occlusion"
        } else {
            "permutation_shap"
        };
        let out_doc = json!({
            "method": method,
            "mode": mode,
            "background_source": bg_source,
            "background_rows": reported_bg_rows,
            "permutations": if mode == "accurate" { perms } else { 0 },
            "explanations": explanations,
        });
        serde_json::to_vec(&out_doc).map_err(|e| err(e.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn manifest_baseline_aligns_medians_across_datetime_parts() {
        // Datetime column with 5 parts precedes numeric `income`:
        // nf 0..5 = created_at parts, nf 5 = country (categorical), nf 6 = income (numeric).
        let m = json!({
            "columns": [
                {"name": "created_at", "kind": "datetime", "parts": ["year", "month", "day", "dow", "epoch_days"]},
                {"name": "country", "kind": "categorical", "vocab": ["US", "UK"]},
                {"name": "income", "kind": "numeric"}
            ],
            "impute": {
                "numeric": [0, 1, 2, 3, 4, 6],
                "median": [2024.0, 6.0, 15.0, 3.0, 19888.0, 72000.0]
            }
        });
        let header = vec![
            "created_at".to_string(),
            "country".to_string(),
            "income".to_string(),
        ];
        let base = manifest_baseline(&m, &header);
        assert_eq!(base["created_at"], J::Null);
        assert_eq!(base["country"], json!("US"));
        assert_eq!(base["income"], json!(72000.0));
    }

    #[test]
    fn manifest_baseline_omits_internal_native_text_outputs_and_defaults_text_to_null() {
        let m = json!({
            "columns": [
                {"name": "x", "kind": "numeric"},
                {"name": "desc__nt_score", "kind": "numeric"},
                {"name": "desc__nt_len", "kind": "numeric"},
                {"name": "desc__nt_missing", "kind": "numeric"}
            ],
            "impute": {
                "numeric": [0, 1, 2, 3],
                "median": [5.0, 0.1, 20.0, 0.0]
            }
        });
        let header = vec!["x".to_string(), "desc".to_string()];
        let base = manifest_baseline(&m, &header);
        assert_eq!(base.len(), 2);
        assert_eq!(base["x"], json!(5.0));
        assert_eq!(base["desc"], J::Null);
        assert!(!base.contains_key("desc__nt_score"));
    }

    #[test]
    fn splitmix_shuffle_is_deterministic() {
        let mut a = SplitMix64(42);
        let mut b = SplitMix64(42);
        let mut xs = vec![0, 1, 2, 3, 4, 5, 6, 7];
        let mut ys = vec![0, 1, 2, 3, 4, 5, 6, 7];
        a.shuffle(&mut xs);
        b.shuffle(&mut ys);
        assert_eq!(xs, ys);
        assert_ne!(xs, vec![0, 1, 2, 3, 4, 5, 6, 7]);
    }
}
