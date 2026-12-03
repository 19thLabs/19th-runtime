//! Unit parity with tfp/predict.py (values computed by runtimes/quant/make_fixtures.py into fixtures/units.json):
//! canonical level texts, number texts, date parsing, date parts, erf, every derived-feature op, spec validation.

use serde_json::Value as J;
use std::path::PathBuf;
use tfp_rt::dates::{date_part, parse_datetime, Part};
use tfp_rt::fe::{eval, parse_spec};
use tfp_rt::prep::{Prep, Records, RowSource};
use tfp_rt::text::{canon, fold_case, num, Cell, Value};

fn units() -> J {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).parent().unwrap().join("quant/fixtures/units.json");
    serde_json::from_str(&std::fs::read_to_string(&p).expect("run python3.13 runtimes/quant/make_fixtures.py")).unwrap()
}

fn f(v: &J) -> f64 {
    v.as_f64().unwrap_or(f64::NAN)
}

fn same(a: f64, b: f64, tol: f64) -> bool {
    (a.is_nan() && b.is_nan()) || (a - b).abs() <= tol
}

#[test]
fn canon_and_numbers() {
    let u = units();
    for c in u["canon_text"].as_array().unwrap() {
        let got = canon(Cell::Str(c[0].as_str().unwrap())).map(|s| s.into_owned());
        assert_eq!(got.as_deref(), c[1].as_str(), "canon({:?})", c[0]);
    }
    for c in u["canon_num"].as_array().unwrap() {
        let x = match &c[0] {
            J::String(s) if s == "inf" => f64::INFINITY,
            J::String(s) if s == "-inf" => f64::NEG_INFINITY,
            v => v.as_f64().unwrap(),
        };
        let got = canon(Cell::Num(x)).map(|s| s.into_owned());
        assert_eq!(got.as_deref(), c[1].as_str(), "canon({x:?})");
    }
    for c in u["num"].as_array().unwrap() {
        let got = num(Cell::Str(c[0].as_str().unwrap()));
        assert!(same(got, f(&c[1]), 0.0), "num({:?}) = {got}, python {}", c[0], c[1]);
    }
    assert_eq!(canon(Cell::Bool(true)).as_deref(), Some("True"));
    assert_eq!(canon(Cell::Int(3)).as_deref(), Some("3"));
    assert!(canon(Cell::Missing).is_none());
}

/// One fixture cell (JSON) as a raw value: true/false as booleans, integers as Int, other numbers as Num.
fn spelling(v: &J) -> Value {
    match v {
        J::Null => Value::Missing,
        J::Bool(b) => Value::Bool(*b),
        J::String(s) => Value::Str(s.clone()),
        J::Number(n) => n.as_i64().map(Value::Int).unwrap_or_else(|| Value::Num(n.as_f64().unwrap())),
        _ => panic!("bad fixture cell {v}"),
    }
}

/// The input coding of one column for each cell, through Prep (as a prediction call codes it).
fn coded(column: J, cells: &[Value]) -> Vec<f64> {
    let m = serde_json::json!({"format":"tfp-model-v3","columns":[column],
        "impute":{"indicators":[],"numeric":[],"median":[]}});
    let prep = Prep::from_manifest(&m).unwrap();
    let rows = Records { header: vec!["b".into()], rows: cells.iter().map(|c| vec![c.clone()]).collect() };
    let plan = prep.plan(&rows.header);
    let mut scratch = prep.scratch();
    let mut out = vec![0f32; prep.width];
    (0..rows.n_rows())
        .map(|r| {
            prep.row(&plan, &rows, r, &mut scratch, &mut out);
            out[0] as f64
        })
        .collect()
}

#[test]
fn input_spellings() {
    // quant/fixtures/input_spellings.json: the "as written" rule , shared with the SDK, both JavaScript
    // predictors, predict.py and hosted verifier serving.
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).parent().unwrap().join("quant/fixtures/input_spellings.json");
    let fx: J = serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap();
    for case in fx["categorical"].as_array().unwrap() {
        let cells: Vec<Value> = case["cells"].as_array().unwrap().iter().map(|c| spelling(&c[0])).collect();
        let want: Vec<f64> = case["cells"].as_array().unwrap().iter().map(|c| c[1].as_f64().unwrap()).collect();
        let got = coded(serde_json::json!({"name":"b","kind":"categorical","vocab":case["vocab"]}), &cells);
        for (i, c) in cells.iter().enumerate() {
            assert_eq!(got[i], want[i], "{}: cell {c:?}", case["case"]);
        }
    }
    let cells: Vec<Value> = fx["numeric"].as_array().unwrap().iter().map(|c| spelling(&c[0])).collect();
    let got = coded(serde_json::json!({"name":"b","kind":"numeric"}), &cells);
    for (i, c) in fx["numeric"].as_array().unwrap().iter().enumerate() {
        for x in [got[i], num(cells[i].cell())] {
            match c[1].as_f64() {
                Some(w) => assert_eq!(x, w, "numeric cell {}", c[0]),
                None => assert!(x.is_nan(), "numeric cell {} reads as missing, got {x}", c[0]),
            }
        }
    }
    // Folding is ASCII only and borrows when there is nothing to fold.
    assert_eq!(fold_case("TrUe"), "true");
    assert_eq!(fold_case("\u{c9}T\u{c9}"), "\u{c9}t\u{c9}");
    assert!(matches!(fold_case("yes"), std::borrow::Cow::Borrowed(_)));
}

#[test]
fn dates() {
    let u = units();
    let mut n = 0;
    for c in u["dates"].as_array().unwrap() {
        let s = c[0].as_str().unwrap();
        let formats: Vec<String> = c[1].as_array().unwrap().iter().map(|x| x.as_str().unwrap().to_string()).collect();
        let got = parse_datetime(Cell::Str(s), &formats);
        assert!(same(got, f(&c[2]), 1e-6), "parse_datetime({s:?}, {formats:?}) = {got}, python {}", c[2]);
        n += 1;
    }
    let dp = &u["date_parts"];
    let parts: Vec<Part> = dp["parts"].as_array().unwrap().iter().map(|p| Part::parse(p.as_str().unwrap()).unwrap()).collect();
    for (i, s) in dp["secs"].as_array().unwrap().iter().enumerate() {
        for (j, p) in parts.iter().enumerate() {
            let want = f(&dp["values"][i][j]);
            let got = date_part(f(s), *p);
            assert!(same(got, want, 1e-9), "date_part({s}, {p:?}) = {got}, python {want}");
        }
    }
    println!("{n} date strings agree");
}

/// 0.2.1: "NaT", "NaN", "None", "null" (any case, around blanks) and blank text are missing dates, with the stored
/// formats and with ISO 8601 only.
#[test]
fn missing_date_text() {
    let u = units();
    let list = u["missing_dates"].as_array().expect("units.json has no missing_dates: rerun make_fixtures.py");
    assert!(!list.is_empty());
    let none: Vec<String> = vec![];
    let fmts: Vec<String> = tfp_rt::dates::DATE_FORMATS.iter().map(|s| s.to_string()).collect();
    for s in list {
        let s = s.as_str().unwrap();
        for f in [&fmts, &none] {
            let got = parse_datetime(Cell::Str(s), f);
            assert!(got.is_nan(), "parse_datetime({s:?}) = {got}: must be missing");
        }
    }
    for s in ["NaT", "nat", "NULL", " None ", "nan"] {
        assert!(parse_datetime(Cell::Str(s), &none).is_nan(), "{s:?}");
    }
    assert!(!parse_datetime(Cell::Str("2020-01-05"), &none).is_nan());
}

#[test]
fn erf_matches_math_erf() {
    let u = units();
    let mut worst = 0f64;
    for c in u["erf"].as_array().unwrap() {
        worst = worst.max((tfp_rt::erf::erf(f(&c[0])) - f(&c[1])).abs());
    }
    assert!(worst < 1e-15, "erf max abs diff {worst}");
    assert_eq!((1.0f64 / 2f64.sqrt()) as f32, tfp_rt::erf::INV_SQRT2_F32);
}

#[test]
fn derived_features() {
    let u = units();
    let fe = &u["fe"];
    let spec = parse_spec(&fe["spec"]).unwrap();
    let rows_j = fe["rows"].as_array().unwrap();
    let mut header: Vec<String> = vec![];
    for r in rows_j {
        for k in r.as_object().unwrap().keys() {
            if !header.contains(k) {
                header.push(k.clone());
            }
        }
    }
    let rec = Records {
        header: header.clone(),
        rows: rows_j
            .iter()
            .map(|r| header.iter().map(|h| r.get(h).and_then(|v| v.as_str()).map(|s| Value::Str(s.into())).unwrap_or(Value::Missing)).collect())
            .collect(),
    };
    for r in 0..rec.n_rows() {
        let mut vals: Vec<(String, f64)> = vec![];
        for feat in &spec.features {
            let xs: Vec<Cell> = feat
                .inputs
                .iter()
                .map(|c| {
                    if let Some((_, v)) = vals.iter().rev().find(|(n, _)| n == c) {
                        Cell::Num(*v)
                    } else if let Some(i) = header.iter().position(|h| h == c) {
                        rec.cell(r, i)
                    } else {
                        Cell::Missing
                    }
                })
                .collect();
            let got = eval(&feat.op, &xs);
            let want = f(&fe["values"][&feat.name][r]);
            assert!(same(got, want, 1e-12), "row {r} feature {}: {got} vs python {want}", feat.name);
            vals.push((feat.name.clone(), got));
        }
    }
    for c in u["fe_bad"].as_array().unwrap() {
        // units.json was generated when only tfp-fe-v1 existed and used tfp-fe-v2 as its unknown-version probe;
        // tfp-fe-v2 is now a supported version (all v1 ops remain valid under tfp-fe-v2).
        let is_legacy_v2_probe = c[0].get("version").and_then(|v| v.as_str()) == Some("tfp-fe-v2");
        let want = if is_legacy_v2_probe { true } else { c[1].as_bool().unwrap() };
        assert_eq!(parse_spec(&c[0]).is_ok(), want, "spec validity {}", c[0]);
    }
    assert!(parse_spec(&serde_json::json!({
        "version": "tfp-fe-v3",
        "features": [{"name": "x", "op": "abs", "inputs": ["a"]}]
    })).is_err());
}
