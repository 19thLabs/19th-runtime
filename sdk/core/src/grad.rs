//! Analytical reverse-mode input gradients (`tfp_grad` C ABI / `Session::grad_json`)
//! directly on the loaded `.tfpb` neural stack (+ optional `PLR-DCNv2` and `linear_base`),
//! with ZERO extra bytes baked into `.tfpb`.

use crate::backend::Native;
use crate::columns;
use crate::serving;
use crate::{JsonNamed, Session};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value as J};
use std::collections::{BTreeMap, BTreeSet};
use tfp_rt::{err, GradTarget, Point, Result, RowSource, Task};

pub const MAX_GRAD_ROWS: usize = crate::MAX_ROWS;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct GradRequest {
    #[serde(default)]
    rows: Option<Vec<Map<String, J>>>,
    #[serde(default)]
    columns: Option<BTreeMap<String, Vec<J>>>,
    #[serde(default)]
    target_head: Option<J>,
    #[serde(default)]
    target_class: Option<J>,
    #[serde(default)]
    point: Option<String>,
    #[serde(default)]
    format: Option<String>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum GradFormat {
    Rows,
    Matrix,
}

#[derive(Serialize)]
struct GradMatrixResponse<'a> {
    runtime_api: &'a str,
    task: &'a str,
    numeric_features: &'a [String],
    includes_leaf_trees: bool,
    includes_rate_trees: bool,
    includes_rate_patterns: bool,
    includes_linear_base: bool,
    predictions: Vec<f64>,
    targets: Vec<J>,
    matrix: Vec<Vec<f64>>,
}

struct JsonColsNamed<'a>(&'a BTreeMap<String, Vec<J>>);

impl<'a> columns::Named for JsonColsNamed<'a> {
    type Col = &'a [J];

    fn column(&self, name: &str) -> Option<&'a [J]> {
        self.0.get(name).map(Vec::as_slice)
    }

    fn sent(&self, col: &&'a [J], r: usize) -> Option<bool> {
        Some(match &col[r] {
            J::Null => false,
            J::String(s) => !tfp_rt::text::py_strip(s).is_empty(),
            _ => true,
        })
    }

    fn missing_vector(&self, col: &&'a [J], r: usize) -> bool {
        match &col[r] {
            J::Null => true,
            J::String(s) => s.is_empty(),
            _ => false,
        }
    }
}

struct JsonColumns<'a> {
    header: &'a [String],
    rows: usize,
    cols: Vec<Option<&'a [J]>>,
}

impl RowSource for JsonColumns<'_> {
    fn header(&self) -> &[String] {
        self.header
    }

    fn n_rows(&self) -> usize {
        self.rows
    }

    fn cell(&self, r: usize, c: usize) -> tfp_rt::text::Cell<'_> {
        match self.cols[c] {
            Some(col) => columns::cell(&col[r]),
            None => tfp_rt::text::Cell::Missing,
        }
    }

    fn vector_cell(&self, r: usize, c: usize) -> tfp_rt::VectorCell<'_> {
        match self.cols[c] {
            Some(col) => tfp_rt::VectorCell::Json(&col[r]),
            None => tfp_rt::VectorCell::Absent,
        }
    }
}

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

fn resolve_grad_target(
    session: &Session,
    task: Task,
    n_out: usize,
    target_head: Option<&J>,
    target_class: Option<&J>,
) -> Result<(GradTarget, Option<J>)> {
    let th = target_head.filter(|v| !v.is_null());
    let tc = target_class.filter(|v| !v.is_null());
    if th.is_some() && tc.is_some() {
        return Err(err("pass either target_head or target_class, not both"));
    }
    let req = th.or(tc);
    let m = session.model.manifest();
    match task {
        Task::Regression | Task::Count => match req {
            None => Ok((GradTarget::Default, Some(json!("prediction")))),
            Some(J::String(s)) => match s.as_str() {
                "prediction" => Ok((GradTarget::Default, Some(json!("prediction")))),
                "mean" => Ok((GradTarget::Mean, Some(json!("mean")))),
                "median" => Ok((GradTarget::Median, Some(json!("median")))),
                s if s.starts_with('q') && s.len() == 2 => {
                    let qi = s[1..]
                        .parse::<usize>()
                        .map_err(|_| err("invalid quantile target_head"))?;
                    if qi >= 9 {
                        return Err(err("quantile target_head must be q0..q8"));
                    }
                    Ok((GradTarget::Quantile(qi), Some(json!(s))))
                }
                _ => Err(err("unsupported target_head for regression/count model")),
            },
            Some(_) => Err(err("invalid target_head for regression/count model")),
        },
        Task::Ranking => match req {
            None => Ok((GradTarget::Default, Some(json!("score")))),
            Some(J::String(s)) if matches!(s.as_str(), "score" | "prediction") => {
                Ok((GradTarget::Default, Some(json!("score"))))
            }
            Some(_) => Err(err("unsupported target_head for ranking model")),
        },
        Task::Binary => {
            let pos = session
                .contract
                .as_ref()
                .and_then(|c| c.positive)
                .unwrap_or_else(|| if n_out >= 2 { 1 } else { 0 });
            match req {
                None => Ok((GradTarget::ClassProb(pos), Some(class_label(session, m, pos)))),
                Some(J::String(s)) if s == "event_probability" => {
                    Ok((GradTarget::ClassProb(pos), Some(class_label(session, m, pos))))
                }
                Some(J::String(s)) if s == "logit" => Ok((GradTarget::BinaryLogit, Some(json!("logit")))),
                Some(v) => {
                    let idx = match_class_index(session, m, v, n_out)?;
                    Ok((GradTarget::ClassProb(idx), Some(class_label(session, m, idx))))
                }
            }
        }
        Task::Multiclass => match req {
            None => Ok((GradTarget::Default, None)),
            Some(v) => {
                let idx = match_class_index(session, m, v, n_out)?;
                Ok((GradTarget::ClassProb(idx), Some(class_label(session, m, idx))))
            }
        },
        Task::Ordinal => match req {
            None => Ok((GradTarget::ExpectedGrade, Some(json!("expected_grade")))),
            Some(J::String(s)) if s == "expected_grade" => {
                Ok((GradTarget::ExpectedGrade, Some(json!("expected_grade"))))
            }
            Some(v) => {
                let idx = match_class_index(session, m, v, n_out)?;
                Ok((GradTarget::ClassProb(idx), Some(class_label(session, m, idx))))
            }
        },
        Task::Multilabel => {
            let labels = m.get("labels").and_then(J::as_array);
            match req {
                None => Ok((GradTarget::Default, None)),
                Some(v) => {
                    let idx = if let Some(s) = v.as_str() {
                        labels
                            .and_then(|arr| arr.iter().position(|x| x.as_str() == Some(s)))
                            .ok_or_else(|| err("unknown multilabel target_head/target_class"))?
                    } else if let Some(u) = v.as_u64().and_then(|x| usize::try_from(x).ok()) {
                        if u >= n_out {
                            return Err(err("target_class index out of range"));
                        }
                        u
                    } else {
                        return Err(err("invalid multilabel target_head/target_class"));
                    };
                    let lbl = labels
                        .and_then(|arr| arr.get(idx))
                        .cloned()
                        .unwrap_or_else(|| json!(idx));
                    Ok((GradTarget::ClassProb(idx), Some(lbl)))
                }
            }
        }
        Task::MultiRegression => {
            if tc.is_some() {
                return Err(err("use target_head (not target_class) for multi_regression models"));
            }
            let targets: Vec<String> = m["multi_regression"]["targets"]
                .as_array()
                .map(|arr| {
                    arr.iter()
                        .enumerate()
                        .map(|(i, v)| v.as_str().map(str::to_owned).unwrap_or_else(|| format!("y{i}")))
                        .collect()
                })
                .unwrap_or_else(|| (0..n_out).map(|i| format!("y{i}")).collect());
            let idx = match th {
                None => 0,
                Some(J::String(s)) => targets
                    .iter()
                    .position(|t| t == s)
                    .ok_or_else(|| err(format!("unknown multi_regression target_head: {s}")))?,
                Some(v) => {
                    let u = v
                        .as_u64()
                        .and_then(|x| usize::try_from(x).ok())
                        .ok_or_else(|| err("invalid target_head for multi_regression model"))?;
                    if u >= targets.len() {
                        return Err(err("target_head index out of range"));
                    }
                    u
                }
            };
            let lbl = targets
                .get(idx)
                .map(|s| json!(s))
                .unwrap_or_else(|| json!(idx));
            Ok((GradTarget::Head(idx), Some(lbl)))
        }
    }
}

impl Session {
    fn validate_grad_rows(&self, rows: &[Map<String, J>]) -> Result<()> {
        let header = &self.header;
        for row in rows {
            for (name, value) in row {
                let is_vec = self.vectors.iter().any(|(c, _)| header[*c] == *name);
                if value.is_object() || (value.is_array() && !is_vec) {
                    return Err(err(if self.vectors.is_empty() {
                        "cells must be scalar"
                    } else {
                        "cells must be scalar except declared raw vectors"
                    }));
                }
            }
        }
        if !self.vectors.is_empty() {
            let jrows: Vec<J> = rows.iter().map(|m| J::Object(m.clone())).collect();
            self.vector_absence(rows.len(), &JsonNamed(&jrows))?;
        }
        if let Some(contract) = &self.contract {
            let cells: Vec<Vec<&J>> = rows
                .iter()
                .map(|r| header.iter().map(|c| r.get(c).unwrap_or(&J::Null)).collect())
                .collect();
            let records = columns::JsonRows {
                header,
                rows: cells,
            };
            contract.validate(&records, |r, c| rows[r].contains_key(&header[c]))?;
        }
        Ok(())
    }

    fn validate_grad_columns(&self, cols: &BTreeMap<String, Vec<J>>, n_rows: usize) -> Result<()> {
        let header = &self.header;
        for (name, values) in cols {
            let is_vec = self.vectors.iter().any(|(c, _)| header[*c] == *name);
            for value in values {
                if value.is_object() || (value.is_array() && !is_vec) {
                    return Err(err(if self.vectors.is_empty() {
                        "cells must be scalar"
                    } else {
                        "cells must be scalar except declared raw vectors"
                    }));
                }
            }
        }
        if !self.vectors.is_empty() {
            self.vector_absence(n_rows, &JsonColsNamed(cols))?;
        }
        if let Some(contract) = &self.contract {
            let col_slices: Vec<Option<&[J]>> =
                header.iter().map(|c| cols.get(c).map(Vec::as_slice)).collect();
            let records = JsonColumns {
                header,
                rows: n_rows,
                cols: col_slices,
            };
            contract.validate(&records, |_r, c| records.cols[c].is_some())?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_grad_response(
        &self,
        model: &tfp_rt::Model,
        records_eff: &dyn RowSource,
        n_rows: usize,
        task: Task,
        grad_target: GradTarget,
        fixed_target_label: Option<J>,
        point: Option<Point>,
        numeric_cols: &[(usize, String)],
        numeric_names: &[String],
        fmt: GradFormat,
    ) -> Result<Vec<u8>> {
        let m = &model.manifest;
        let resolve_lbl = |resolved_idx: usize| -> J {
            match &fixed_target_label {
                Some(v) => v.clone(),
                None => match task {
                    Task::Multiclass => class_label(self, m, resolved_idx),
                    Task::Multilabel => m
                        .get("labels")
                        .and_then(J::as_array)
                        .and_then(|arr| arr.get(resolved_idx))
                        .cloned()
                        .unwrap_or_else(|| json!(resolved_idx)),
                    _ => json!(resolved_idx),
                },
            }
        };

        match fmt {
            GradFormat::Rows => {
                let mut gradients = Vec::with_capacity(n_rows);
                for r in 0..n_rows {
                    let (pred, resolved_idx, d_raw) =
                        model.grad_row(records_eff, r, grad_target, point)?;
                    let mut gmap = Map::with_capacity(numeric_cols.len());
                    for (col_idx, name) in numeric_cols {
                        let g = d_raw[*col_idx];
                        if !g.is_finite() {
                            return Err(err("nonfinite analytical gradient"));
                        }
                        gmap.insert(name.clone(), json!(g));
                    }
                    gradients.push(json!({
                        "prediction": pred,
                        "target": resolve_lbl(resolved_idx),
                        "grad": gmap,
                    }));
                }
                let resp = json!({
                    "runtime_api": self.runtime_api(),
                    "task": task.as_str(),
                    "numeric_features": numeric_names,
                    "includes_leaf_trees": model.includes_leaf_trees(),
                    "includes_rate_trees": model.rate.is_some(),
                    "includes_rate_patterns": model.patterns.is_some(),
                    "includes_linear_base": model.base.is_some(),
                    "gradients": gradients,
                });
                serde_json::to_vec(&resp).map_err(|e| err(e.to_string()))
            }
            GradFormat::Matrix => {
                let mut predictions = Vec::with_capacity(n_rows);
                let mut targets = Vec::with_capacity(n_rows);
                let mut matrix = Vec::with_capacity(n_rows);
                for r in 0..n_rows {
                    let (pred, resolved_idx, d_raw) =
                        model.grad_row(records_eff, r, grad_target, point)?;
                    let mut row_g = Vec::with_capacity(numeric_cols.len());
                    for (col_idx, _) in numeric_cols {
                        let g = d_raw[*col_idx];
                        if !g.is_finite() {
                            return Err(err("nonfinite analytical gradient"));
                        }
                        row_g.push(g);
                    }
                    predictions.push(pred);
                    targets.push(resolve_lbl(resolved_idx));
                    matrix.push(row_g);
                }
                let resp = GradMatrixResponse {
                    runtime_api: self.runtime_api(),
                    task: task.as_str(),
                    numeric_features: numeric_names,
                    includes_leaf_trees: model.includes_leaf_trees(),
                    includes_rate_trees: model.rate.is_some(),
                    includes_rate_patterns: model.patterns.is_some(),
                    includes_linear_base: model.base.is_some(),
                    predictions,
                    targets,
                    matrix,
                };
                serde_json::to_vec(&resp).map_err(|e| err(e.to_string()))
            }
        }
    }

    /// Compute exact analytical input gradients (`d y_hat / d x`) for numeric input columns.
    pub fn grad_json(&mut self, request: &[u8]) -> Result<Vec<u8>> {
        if request.len() > crate::MAX_REQUEST_BYTES {
            return Err(err("grad request exceeds 4 MiB"));
        }
        let Native::Float(model) = self.model.as_ref() else {
            return Err(err("tfp_grad is not supported for integer-only models"));
        };
        let req: GradRequest =
            serde_json::from_slice(request).map_err(|e| err(format!("grad JSON: {e}")))?;
        let fmt = match req.format.as_deref() {
            None | Some("rows") => GradFormat::Rows,
            Some("matrix") => GradFormat::Matrix,
            Some(_) => return Err(err("grad format must be rows or matrix")),
        };
        let n_rows = match (&req.rows, &req.columns) {
            (Some(_), Some(_)) => {
                return Err(err("pass either rows or columns, not both"));
            }
            (None, None) => {
                return Err(err("grad request requires rows or columns"));
            }
            (Some(rows), None) => rows.len(),
            (None, Some(cols)) => {
                let mut len: Option<usize> = None;
                for v in cols.values() {
                    match len {
                        None => len = Some(v.len()),
                        Some(expected) if v.len() != expected => {
                            return Err(err("grad columns must have equal lengths"));
                        }
                        _ => {}
                    }
                }
                len.unwrap_or(0)
            }
        };
        if n_rows == 0 {
            return Err(err("grad request requires at least one row"));
        }
        if n_rows > MAX_GRAD_ROWS {
            return Err(err(format!("grad batch exceeds {MAX_GRAD_ROWS} rows")));
        }
        let width = self.input_cell_width()?;
        if n_rows
            .checked_mul(width)
            .map_or(true, |n| n > crate::MAX_CELLS)
        {
            return Err(err("grad batch exceeds cell limit"));
        }
        if let Some(cols) = &req.columns {
            if n_rows
                .checked_mul(cols.len())
                .map_or(true, |n| n > crate::MAX_CELLS)
            {
                return Err(err("grad batch exceeds cell limit"));
            }
        }
        let point = match req.point.as_deref() {
            None => None,
            Some("mean") => Some(Point::Mean),
            Some("median") => Some(Point::Median),
            Some(_) => return Err(err("point must be mean or median")),
        };
        let task = model.task;
        let n_out = model.n_out();
        let (grad_target, fixed_target_label) = resolve_grad_target(
            self,
            task,
            n_out,
            req.target_head.as_ref(),
            req.target_class.as_ref(),
        )?;

        let header = self.header.clone();
        // Identify raw numeric input columns, excluding ranking metadata columns.
        let mut meta: BTreeSet<String> = BTreeSet::new();
        if let Some(c) = &self.contract {
            for name in &c.ranking {
                meta.insert(name.clone());
            }
        } else if task == Task::Ranking {
            for key in ["group", "candidate_id"] {
                if let Some(c) = model.manifest["ranking"][key].as_str() {
                    meta.insert(c.to_owned());
                }
            }
        }
        let numeric_cols: Vec<(usize, String)> = model
            .numeric_raw_columns(&header)
            .into_iter()
            .filter(|(_, name)| !meta.contains(name))
            .collect();
        let numeric_names: Vec<String> = numeric_cols.iter().map(|(_, n)| n.clone()).collect();

        if let Some(rows) = &req.rows {
            self.validate_grad_rows(rows)?;
            let cells: Vec<Vec<&J>> = rows
                .iter()
                .map(|r| header.iter().map(|c| r.get(c).unwrap_or(&J::Null)).collect())
                .collect();
            let raw_records = columns::JsonRows {
                header: &header,
                rows: cells,
            };
            let wrapped;
            let records_eff: &dyn RowSource = if let Some(contract) = &self.contract {
                wrapped = serving::Input {
                    source: &raw_records,
                    contract,
                };
                &wrapped
            } else {
                &raw_records
            };
            self.emit_grad_response(
                model,
                records_eff,
                n_rows,
                task,
                grad_target,
                fixed_target_label,
                point,
                &numeric_cols,
                &numeric_names,
                fmt,
            )
        } else if let Some(cols) = &req.columns {
            self.validate_grad_columns(cols, n_rows)?;
            let col_slices: Vec<Option<&[J]>> =
                header.iter().map(|c| cols.get(c).map(Vec::as_slice)).collect();
            let raw_records = JsonColumns {
                header: &header,
                rows: n_rows,
                cols: col_slices,
            };
            let wrapped;
            let records_eff: &dyn RowSource = if let Some(contract) = &self.contract {
                wrapped = serving::Input {
                    source: &raw_records,
                    contract,
                };
                &wrapped
            } else {
                &raw_records
            };
            self.emit_grad_response(
                model,
                records_eff,
                n_rows,
                task,
                grad_target,
                fixed_target_label,
                point,
                &numeric_cols,
                &numeric_names,
                fmt,
            )
        } else {
            unreachable!()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::GradRequest;

    #[test]
    fn grad_request_accepts_rows_columns_and_format() {
        let r1: GradRequest = serde_json::from_str(r#"{"rows":[{"x":1.0}]}"#).unwrap();
        assert!(r1.rows.is_some() && r1.columns.is_none() && r1.format.is_none());

        let r2: GradRequest =
            serde_json::from_str(r#"{"columns":{"x":[1.0,2.0]},"format":"matrix"}"#).unwrap();
        assert!(r2.rows.is_none() && r2.columns.is_some());
        assert_eq!(r2.format.as_deref(), Some("matrix"));

        // Unknown fields must still be rejected.
        assert!(serde_json::from_str::<GradRequest>(r#"{"rows":[],"extra":1}"#).is_err());
    }
}
