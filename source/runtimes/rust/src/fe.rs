//! Derived features, spec versions tfp-fe-v1 and tfp-fe-v2 (tfp/predict.py fe_spec / derive_one): each feature is
//! computed from the row's own raw values (or earlier derived features).

use crate::dates::{date_part, parse_datetime, Part, DATE_FORMATS};
use crate::text::{canon, num, py_strip, Cell};
use crate::{err, Result};
use serde_json::Value as Json;

pub const FE_VERSION: &str = "tfp-fe-v1";
pub const FE_VERSION_V2: &str = "tfp-fe-v2";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowStatKind {
    NanCnt,
    ZeroCnt,
    MeanZ,
    StdZ,
    MaxZ,
    MinZ,
    L2Z,
}

impl RowStatKind {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "nancnt" => Some(Self::NanCnt),
            "zerocnt" => Some(Self::ZeroCnt),
            "meanz" => Some(Self::MeanZ),
            "stdz" => Some(Self::StdZ),
            "maxz" => Some(Self::MaxZ),
            "minz" => Some(Self::MinZ),
            "l2z" => Some(Self::L2Z),
            _ => None,
        }
    }

    pub fn needs_scale(self) -> bool {
        matches!(self, Self::MeanZ | Self::StdZ | Self::MaxZ | Self::MinZ | Self::L2Z)
    }
}

#[derive(Clone, Debug)]
pub enum Op {
    Add,
    Sub,
    Mul,
    Div,
    Log1p,
    Abs,
    Clip { lo: f64, hi: f64 },
    EqNum(f64),
    EqText(Option<String>),
    Gt(f64),
    Lt(f64),
    IsMissing,
    DatePart { part: Part, formats: Vec<String> },
    DateDiffDays { formats: Vec<String> },
    StrLen,
    StrContains(String),
    SignedLog1p { scale: f64 },
    EqTol { value: f64, tol: f64 },
    RowStat { stat: RowStatKind, med: Vec<f64>, iqr: Vec<f64> },
}

#[derive(Clone, Debug)]
pub struct Feature {
    pub name: String,
    pub op: Op,
    pub inputs: Vec<String>,
}

#[derive(Clone, Debug)]
pub struct FeSpec {
    pub version: String,
    pub features: Vec<Feature>,
}

fn finite_number(v: &Json) -> Option<f64> {
    if v.is_number() {
        v.as_f64().filter(|x| x.is_finite())
    } else {
        None
    }
}

fn parse_num_vec(v: &Json, expected_len: usize, positive: bool, where_: &str, key: &str) -> Result<Vec<f64>> {
    let arr = v
        .as_array()
        .filter(|a| a.len() == expected_len)
        .ok_or_else(|| err(format!("{where_}: row_stat {key} must be a list of {expected_len} finite numbers")))?;
    let mut out = Vec::with_capacity(arr.len());
    for elem in arr {
        let Some(x) = finite_number(elem) else {
            return Err(err(format!("{where_}: row_stat {key} must hold finite numbers")));
        };
        if positive && !(x > 0.0) {
            return Err(err(format!("{where_}: row_stat {key} must hold positive finite numbers")));
        }
        out.push(x);
    }
    Ok(out)
}

/// fe_spec(): check a spec ({"version", "features"} or a bare list) and return it parsed.
pub fn parse_spec(spec: &Json) -> Result<FeSpec> {
    let (ver, feats) = match spec {
        Json::Object(o) => (o.get("version").cloned().unwrap_or(Json::String(FE_VERSION.into())), o.get("features")),
        other => (Json::String(FE_VERSION.into()), Some(other)),
    };
    let ver_str = match ver.as_str() {
        Some(FE_VERSION) => FE_VERSION,
        Some(FE_VERSION_V2) => FE_VERSION_V2,
        _ => {
            return Err(err(format!(
                "derived-feature spec version {ver}; this code reads {FE_VERSION:?} or {FE_VERSION_V2:?}"
            )));
        }
    };
    let feats = feats
        .and_then(|f| f.as_array())
        .filter(|a| !a.is_empty())
        .ok_or_else(|| err("a derived-feature spec needs a non-empty list of features"))?;
    let mut out: Vec<Feature> = Vec::new();
    for (i, f) in feats.iter().enumerate() {
        let f = f.as_object().ok_or_else(|| err(format!("derived feature {i}: not an object")))?;
        let name = f.get("name").and_then(|v| v.as_str()).unwrap_or("");
        let where_ = format!("derived feature {i} ({name:?})");
        if name.is_empty() || py_strip(name).is_empty() || name != py_strip(name) {
            return Err(err(format!("{where_}: name must be a non-empty string without outer spaces")));
        }
        if out.iter().any(|g| g.name == name) {
            return Err(err(format!("{where_}: duplicate name")));
        }
        let op = f.get("op").and_then(|v| v.as_str()).unwrap_or("");
        let inputs: Vec<Json> = match f.get("inputs") {
            None | Some(Json::Null) => vec![],
            Some(Json::String(s)) => vec![Json::String(s.clone())],
            Some(Json::Array(a)) => a.clone(),
            Some(_) => return Err(err(format!("{where_}: inputs must be a list of column names"))),
        };
        let params = match f.get("params") {
            None | Some(Json::Null) => serde_json::Map::new(),
            Some(Json::Object(o)) => o.clone(),
            Some(_) => return Err(err(format!("{where_}: params must be an object"))),
        };
        let (n_in, allowed, v2_only): (Option<usize>, &[(&str, bool)], bool) = match op {
            "add" | "sub" | "mul" | "div" => (Some(2), &[], false),
            "log1p" | "abs" | "is_missing" | "str_len" => (Some(1), &[], false),
            "clip" => (Some(1), &[("lo", false), ("hi", false)], false),
            "eq" | "gt" | "lt" | "str_contains" => (Some(1), &[("value", true)], false),
            "date_part" => (Some(1), &[("part", true), ("formats", false)], false),
            "date_diff_days" => (Some(2), &[("formats", false)], false),
            "signed_log1p" => (Some(1), &[("scale", true)], true),
            "eq_tol" => (Some(1), &[("value", true), ("tol", true)], true),
            "row_stat" => (None, &[("stat", true), ("med", false), ("iqr", false)], true),
            _ => return Err(err(format!("{where_}: unknown op {op:?}"))),
        };
        if v2_only && ver_str == FE_VERSION {
            return Err(err(format!("{where_}: op {op:?} requires spec version {FE_VERSION_V2:?}")));
        }
        let inputs: Vec<String> = inputs.iter().filter_map(|v| v.as_str().filter(|s| !s.is_empty()).map(String::from)).collect();
        let raw_n = match f.get("inputs") {
            Some(Json::Array(a)) => a.len(),
            Some(Json::String(_)) => 1,
            _ => 0,
        };
        match n_in {
            Some(expected) => {
                if inputs.len() != expected || raw_n != expected {
                    return Err(err(format!("{where_}: op {op} takes {expected} input column name(s)")));
                }
            }
            None => {
                if inputs.is_empty() || raw_n != inputs.len() {
                    return Err(err(format!("{where_}: op {op} takes 1 or more input column names")));
                }
            }
        }
        if inputs.iter().any(|c| c == name) {
            return Err(err(format!("{where_}: a feature cannot use itself")));
        }
        let extra: Vec<&String> = params.keys().filter(|k| !allowed.iter().any(|(a, _)| a == k)).collect();
        let missing: Vec<&str> = allowed.iter().filter(|(k, req)| *req && !params.contains_key(*k)).map(|(k, _)| *k).collect();
        if !extra.is_empty() || !missing.is_empty() {
            return Err(err(format!("{where_}: op {op} params; unknown {extra:?}, missing {missing:?}")));
        }
        let formats = match params.get("formats") {
            None => DATE_FORMATS.iter().map(|s| s.to_string()).collect(),
            Some(Json::Array(a)) if a.iter().all(|s| s.is_string()) => {
                a.iter().map(|s| s.as_str().unwrap().to_string()).collect()
            }
            Some(_) => return Err(err(format!("{where_}: formats must be a list of strptime formats"))),
        };
        let value = params.get("value");
        let op = match op {
            "add" => Op::Add,
            "sub" => Op::Sub,
            "mul" => Op::Mul,
            "div" => Op::Div,
            "log1p" => Op::Log1p,
            "abs" => Op::Abs,
            "is_missing" => Op::IsMissing,
            "str_len" => Op::StrLen,
            "clip" => {
                let get = |k: &str| -> Result<Option<f64>> {
                    match params.get(k) {
                        None | Some(Json::Null) => Ok(None),
                        Some(v) => finite_number(v).map(Some).ok_or_else(|| err(format!("{where_}: clip needs numbers"))),
                    }
                };
                let (lo, hi) = (get("lo")?, get("hi")?);
                if (lo.is_none() && hi.is_none()) || matches!((lo, hi), (Some(a), Some(b)) if a > b) {
                    return Err(err(format!("{where_}: clip needs numbers lo <= hi (one may be left out)")));
                }
                Op::Clip { lo: lo.unwrap_or(f64::NEG_INFINITY), hi: hi.unwrap_or(f64::INFINITY) }
            }
            "gt" | "lt" => {
                let v = value.and_then(finite_number).ok_or_else(|| err(format!("{where_}: {op} needs a finite number")))?;
                if op == "gt" {
                    Op::Gt(v)
                } else {
                    Op::Lt(v)
                }
            }
            "eq" => match value {
                Some(Json::String(s)) => Op::EqText(canon(Cell::Str(s)).map(|c| c.into_owned())),
                Some(v) => Op::EqNum(finite_number(v).ok_or_else(|| err(format!("{where_}: eq needs a number or a text")))?),
                None => unreachable!(),
            },
            "str_contains" => match value {
                Some(Json::String(s)) if !s.is_empty() => Op::StrContains(s.clone()),
                _ => return Err(err(format!("{where_}: str_contains needs a non-empty text as value"))),
            },
            "date_part" => {
                let p = params.get("part").and_then(|v| v.as_str()).and_then(Part::parse);
                match p {
                    Some(part) if part != Part::EpochDays => Op::DatePart { part, formats },
                    _ => return Err(err(format!("{where_}: date part must be one of year month day dayofweek dayofyear hour"))),
                }
            }
            "date_diff_days" => Op::DateDiffDays { formats },
            "signed_log1p" => {
                let scale = params
                    .get("scale")
                    .and_then(finite_number)
                    .filter(|&s| s > 0.0)
                    .ok_or_else(|| err(format!("{where_}: signed_log1p needs a finite positive scale")))?;
                Op::SignedLog1p { scale }
            }
            "eq_tol" => {
                let v = value
                    .and_then(finite_number)
                    .ok_or_else(|| err(format!("{where_}: eq_tol needs a finite number as value")))?;
                let tol = params
                    .get("tol")
                    .and_then(finite_number)
                    .filter(|&t| t >= 0.0)
                    .ok_or_else(|| err(format!("{where_}: eq_tol needs a finite non-negative tol")))?;
                Op::EqTol { value: v, tol }
            }
            "row_stat" => {
                let stat = params
                    .get("stat")
                    .and_then(|v| v.as_str())
                    .and_then(RowStatKind::parse)
                    .ok_or_else(|| {
                        err(format!(
                            "{where_}: row_stat stat must be one of nancnt zerocnt meanz stdz maxz minz l2z"
                        ))
                    })?;
                if stat.needs_scale() && (!params.contains_key("med") || !params.contains_key("iqr")) {
                    return Err(err(format!("{where_}: row_stat {stat:?} requires med and iqr")));
                }
                let med = match params.get("med") {
                    Some(v) => parse_num_vec(v, inputs.len(), false, &where_, "med")?,
                    None => Vec::new(),
                };
                let iqr = match params.get("iqr") {
                    Some(v) => parse_num_vec(v, inputs.len(), true, &where_, "iqr")?,
                    None => Vec::new(),
                };
                Op::RowStat { stat, med, iqr }
            }
            _ => unreachable!(),
        };
        out.push(Feature { name: name.to_string(), op, inputs });
    }
    Ok(FeSpec { version: ver_str.to_string(), features: out })
}

fn bool01(b: bool) -> f64 {
    if b {
        1.0
    } else {
        0.0
    }
}

/// derive_one() for one row: the feature's inputs as cells -> the value (NaN = missing).
pub fn eval(op: &Op, xs: &[Cell]) -> f64 {
    let nan = f64::NAN;
    let r = match op {
        Op::Add => num(xs[0]) + num(xs[1]),
        Op::Sub => num(xs[0]) - num(xs[1]),
        Op::Mul => num(xs[0]) * num(xs[1]),
        Op::Div => {
            let (a, b) = (num(xs[0]), num(xs[1]));
            if b.is_nan() || b == 0.0 {
                nan
            } else {
                a / b
            }
        }
        Op::Log1p => {
            let a = num(xs[0]);
            if a.is_nan() {
                nan
            } else {
                a.max(0.0).ln_1p()
            }
        }
        Op::Abs => num(xs[0]).abs(),
        Op::Clip { lo, hi } => {
            let a = num(xs[0]);
            if a.is_nan() {
                nan
            } else {
                a.max(*lo).min(*hi)
            }
        }
        Op::Gt(v) | Op::Lt(v) | Op::EqNum(v) => {
            let a = num(xs[0]);
            if a.is_nan() {
                nan
            } else {
                bool01(match op {
                    Op::Gt(_) => a > *v,
                    Op::Lt(_) => a < *v,
                    _ => a == *v,
                })
            }
        }
        Op::EqText(v) => match canon(xs[0]) {
            None => nan,
            Some(s) => bool01(v.as_deref() == Some(&*s)),
        },
        Op::IsMissing => bool01(canon(xs[0]).is_none()),
        Op::StrLen => canon(xs[0]).map(|s| s.chars().count() as f64).unwrap_or(nan),
        Op::StrContains(v) => canon(xs[0]).map(|s| bool01(s.contains(v.as_str()))).unwrap_or(nan),
        Op::DatePart { part, formats } => {
            let sec = parse_datetime(xs[0], formats);
            date_part(sec, *part)
        }
        Op::DateDiffDays { formats } => (parse_datetime(xs[0], formats) - parse_datetime(xs[1], formats)) / 86400.0,
        Op::SignedLog1p { scale } => {
            let a = num(xs[0]);
            if !a.is_finite() {
                nan
            } else if a == 0.0 {
                0.0
            } else if a > 0.0 {
                (a / *scale).ln_1p()
            } else {
                -((-a) / *scale).ln_1p()
            }
        }
        Op::EqTol { value, tol } => {
            let a = num(xs[0]);
            bool01(a.is_finite() && (a - *value).abs() <= *tol)
        }
        Op::RowStat { stat, med, iqr } => match stat {
            RowStatKind::NanCnt => xs.iter().filter(|&&c| !num(c).is_finite()).count() as f64,
            RowStatKind::ZeroCnt => xs
                .iter()
                .filter(|&&c| {
                    let x = num(c);
                    x.is_finite() && x == 0.0
                })
                .count() as f64,
            RowStatKind::MeanZ => {
                if xs.len() != med.len() || xs.len() != iqr.len() {
                    nan
                } else {
                    let mut sum = 0.0f64;
                    let mut cnt = 0usize;
                    for ((&c, &m), &s) in xs.iter().zip(med).zip(iqr) {
                        let x = num(c);
                        if x.is_finite() {
                            sum += ((x - m) / s).clamp(-10.0, 10.0);
                            cnt += 1;
                        }
                    }
                    sum / (cnt.max(1) as f64)
                }
            }
            RowStatKind::StdZ => {
                if xs.len() != med.len() || xs.len() != iqr.len() {
                    nan
                } else {
                    let mut sum = 0.0f64;
                    let mut cnt = 0usize;
                    for ((&c, &m), &s) in xs.iter().zip(med).zip(iqr) {
                        let x = num(c);
                        if x.is_finite() {
                            sum += ((x - m) / s).clamp(-10.0, 10.0);
                            cnt += 1;
                        }
                    }
                    let denom = cnt.max(1) as f64;
                    let mu = sum / denom;
                    let mut sq = 0.0f64;
                    for ((&c, &m), &s) in xs.iter().zip(med).zip(iqr) {
                        let x = num(c);
                        if x.is_finite() {
                            let z = ((x - m) / s).clamp(-10.0, 10.0);
                            let d = z - mu;
                            sq += d * d;
                        }
                    }
                    (sq / denom).sqrt()
                }
            }
            RowStatKind::MaxZ => {
                if xs.len() != med.len() || xs.len() != iqr.len() {
                    nan
                } else {
                    let mut best = -10.0f64;
                    for ((&c, &m), &s) in xs.iter().zip(med).zip(iqr) {
                        let x = num(c);
                        if x.is_finite() {
                            let z = ((x - m) / s).clamp(-10.0, 10.0);
                            if z > best {
                                best = z;
                            }
                        }
                    }
                    best
                }
            }
            RowStatKind::MinZ => {
                if xs.len() != med.len() || xs.len() != iqr.len() {
                    nan
                } else {
                    let mut best = 10.0f64;
                    for ((&c, &m), &s) in xs.iter().zip(med).zip(iqr) {
                        let x = num(c);
                        if x.is_finite() {
                            let z = ((x - m) / s).clamp(-10.0, 10.0);
                            if z < best {
                                best = z;
                            }
                        }
                    }
                    best
                }
            }
            RowStatKind::L2Z => {
                if xs.len() != med.len() || xs.len() != iqr.len() {
                    nan
                } else {
                    let mut sq = 0.0f64;
                    for ((&c, &m), &s) in xs.iter().zip(med).zip(iqr) {
                        let x = num(c);
                        if x.is_finite() {
                            let z = ((x - m) / s).clamp(-10.0, 10.0);
                            sq += z * z;
                        }
                    }
                    sq.sqrt()
                }
            }
        },
    };
    if r.is_finite() {
        r
    } else {
        nan
    }
}
