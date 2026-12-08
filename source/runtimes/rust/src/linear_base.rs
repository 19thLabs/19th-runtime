//! The optional linear-base section of a regression tfp-model-v5 file (manifest `linear_base`, spec
//! `tfp-linear-base/1`; ../../FORMAT.md "The linear-base section"; reference: predict.py `LinearBase`). The file's
//! networks answer the target minus a linear function of a few raw number columns; the section holds that function
//! and every answer in target units (mean, the nine quantiles, so median and range80) moves by it. A row's base:
//! `b = bias; for j: b = b + weights[j] * x[j]` in float64 and in column order, x[j] the column's parsed number
//! (`text::num`, before the median fill, clipping or any encoding), a missing / unparseable / infinite cell taking
//! `fill[j]`. The numbers are in the manifest (float64, exact); the one array `rate.base.columns` names the columns
//! and is never quantized. **A reader must never answer such a file without the section: it would return the
//! difference** (`Model::answer*` refuse it without the base from `Model::base_outputs`).

use crate::format::{Array, ArrayData};
use crate::prep::RowSource;
use crate::text::{num, Cell};
use crate::{err, Result, Task};
use serde_json::Value as Json;
use std::collections::{BTreeMap, BTreeSet, HashMap};

pub const SPEC: &str = "tfp-linear-base/1";
pub const SPEC_V2: &str = "tfp-linear-base/2";
/// The manifest key of the section.
pub const KEY: &str = "linear_base";
/// The prefix of the section's arrays (inside the rate trees' `rate.` prefix, so older readers refuse the file).
pub const PREFIX: &str = "rate.base.";
pub const ARRAYS: [&str; 1] = ["rate.base.columns"];
pub const MAX_COLUMNS: usize = 64;
pub const MAX_COLUMNS_V2: usize = 4096;

/// An array of the section (`rate.base.` prefix).
pub fn is_base_array(name: &str) -> bool {
    name.starts_with(PREFIX)
}

fn req(ok: bool, msg: impl AsRef<str>) -> Result<()> {
    if ok { Ok(()) } else { Err(err(format!("linear base: {}", msg.as_ref()))) }
}

/// A finite JSON number (a boolean, a text or null is refused).
fn number(v: Option<&Json>) -> Option<f64> {
    v.filter(|v| v.is_number()).and_then(|v| v.as_f64()).filter(|x| x.is_finite())
}

/// A validated `tfp-linear-base/1` or `tfp-linear-base/2` section.
pub struct LinearBase {
    /// Whether the section uses `tfp-linear-base/2` (tfp-runtime-0.15, up to 4,096 columns).
    pub is_v2: bool,
    /// The columns' names (the request's raw columns), in the order of `rate.base.columns`.
    pub names: Vec<String>,
    /// The columns' indexes into the manifest's `columns`.
    pub index: Vec<usize>,
    pub weights: Vec<f64>,
    pub fill: Vec<f64>,
    pub bias: f64,
}

/// Where each section column sits in the rows' header (None: the rows lack it, every cell is missing).
pub struct BasePlan {
    cols: Vec<Option<usize>>,
}

impl LinearBase {
    /// m: the file's manifest; arrays: its `rate.base.*` arrays.
    pub fn from_model(m: &Json, task: Task, arrays: &BTreeMap<String, Array>) -> Result<LinearBase> {
        let s = m.get(KEY).filter(|s| s.is_object());
        let spec_str = s.and_then(|s| s.get("spec")).and_then(|v| v.as_str());
        let is_v2 = match spec_str {
            Some(SPEC) => false,
            Some(SPEC_V2) => true,
            _ => return Err(err(format!("linear base: the section needs spec {SPEC:?} or {SPEC_V2:?}"))),
        };
        let max_cols = if is_v2 { MAX_COLUMNS_V2 } else { MAX_COLUMNS };
        let s = s.unwrap();
        req(m.get("format").and_then(|v| v.as_str()) == Some(crate::FORMAT_V5), "the section needs format tfp-model-v5")?;
        req(task == Task::Regression && s.get("task").and_then(|v| v.as_str()) == Some("regression"),
            "the section needs a regression file and task \"regression\"")?;
        req(match m.get("target_transform") { None => true, Some(t) => t.as_str() == Some("none") },
            "the section needs target_transform none")?;
        req(m.get(crate::rate_trees::KEY).is_none(), "a file carries the linear base or rate trees, not both")?;
        req(arrays.len() == ARRAYS.len() && ARRAYS.iter().all(|k| arrays.contains_key(*k)),
            format!("the section needs exactly the arrays {}", ARRAYS.join(", ")))?;
        let a = &arrays[ARRAYS[0]];
        let cols = match &a.data {
            ArrayData::I32(v) if a.shape.len() == 1 && (1..=max_cols).contains(&v.len()) => v,
            _ => return Err(err(format!("linear base: rate.base.columns must be int32 [k], k from 1 to {max_cols}"))),
        };
        let specs = m.get("columns").and_then(|c| c.as_array()).map(|c| c.as_slice()).unwrap_or(&[]);
        let distinct: BTreeSet<i32> = cols.iter().copied().collect();
        req(distinct.len() == cols.len() && cols.iter().all(|&i| i >= 0 && (i as usize) < specs.len()),
            "rate.base.columns must hold distinct indexes of the manifest's columns")?;
        let index: Vec<usize> = cols.iter().map(|&i| i as usize).collect();
        req(index.iter().all(|&i| specs[i].get("kind").and_then(|k| k.as_str()) == Some("numeric")),
            "every linear-base column must be a numeric column")?;
        let names = index.iter().map(|&i| specs[i].get("name").and_then(|n| n.as_str()).map(String::from)
            .ok_or_else(|| err("linear base: a column without a name"))).collect::<Result<Vec<_>>>()?;
        let nums = |key: &str| -> Result<Vec<f64>> {
            s.get(key).and_then(|v| v.as_array()).filter(|v| v.len() == index.len())
                .and_then(|v| v.iter().map(|x| number(Some(x))).collect::<Option<Vec<f64>>>())
                .ok_or_else(|| err(format!("linear base: {key} must be a list of {} finite numbers", index.len())))
        };
        let (weights, fill) = (nums("weights")?, nums("fill")?);
        let bias = number(s.get("bias")).ok_or_else(|| err("linear base: bias must be a finite number"))?;
        Ok(LinearBase { is_v2, names, index, weights, fill, bias })
    }

    pub fn describe(&self) -> String {
        format!("{} columns {:?}, bias {}", self.names.len(), self.names, self.bias)
    }

    /// Section columns are read from the raw row by name (the last of equal header names wins); a column the rows
    /// lack is missing. Derived features are not computed for the section: it reads the raw columns, as the
    /// reference does.
    pub fn plan(&self, header: &[String]) -> BasePlan {
        let mut raw: HashMap<&str, usize> = HashMap::new();
        for (i, h) in header.iter().enumerate() {
            raw.insert(h.as_str(), i);
        }
        BasePlan { cols: self.names.iter().map(|c| raw.get(c.as_str()).copied()).collect() }
    }

    /// The base of row r: bias + sum_j weights[j] * x[j], added in column order in float64 (a multiply and an add
    /// per column, never fused); a missing cell reads as fill[j]. A non-finite base is an error for the request.
    #[inline]
    pub fn row(&self, plan: &BasePlan, rows: &dyn RowSource, r: usize) -> Result<f64> {
        let mut b = self.bias;
        for j in 0..self.weights.len() {
            let x = num(plan.cols[j].map_or(Cell::Missing, |i| rows.cell(r, i)));
            let x = if x.is_nan() { self.fill[j] } else { x };
            let t = self.weights[j] * x;
            b = b + t;
        }
        if b.is_finite() { Ok(b) } else { Err(err("linear base: nonfinite output")) }
    }

    /// The bases of rows start..start + n (float64).
    pub fn outputs_block(&self, plan: &BasePlan, rows: &dyn RowSource, start: usize, out: &mut [f64]) -> Result<()> {
        if plan.cols.len() != self.names.len() || start.checked_add(out.len()).map_or(true, |e| e > rows.n_rows())
            || plan.cols.iter().flatten().any(|&i| i >= rows.header().len()) {
            return Err(err("linear base: block shape mismatch"));
        }
        for (i, o) in out.iter_mut().enumerate() {
            *o = self.row(plan, rows, start + i)?;
        }
        Ok(())
    }
}
