//! Unit and end-to-end tests for closed-manifest Bet 3 derived features (`tfp-fe-v2`: `signed_log1p`, `eq_tol`,
//! `row_stat`) and 100% backwards compatibility with `tfp-fe-v1`.

use serde_json::{json, Value as J};
use std::collections::BTreeMap;
use tfp_rt::fe::{eval, parse_spec, Op, RowStatKind, FE_VERSION, FE_VERSION_V2};
use tfp_rt::format::{crc32, Array, ArrayData};
use tfp_rt::prep::{Prep, Records};
use tfp_rt::text::{Cell, Value};
use tfp_rt::{Mode, Model, Threads};

fn same_f64(a: f64, b: f64, tol: f64) -> bool {
    (a.is_nan() && b.is_nan()) || (a - b).abs() <= tol
}

fn build_tfpb(manifest: &J, arrays: &BTreeMap<String, Array>) -> Vec<u8> {
    let mut entries = serde_json::Map::new();
    let mut blob = Vec::new();
    for (name, a) in arrays {
        let (dt, bytes): (&str, Vec<u8>) = match &a.data {
            ArrayData::F32(v) => ("f32", v.iter().flat_map(|x| x.to_le_bytes()).collect()),
            ArrayData::I32(v) => ("i32", v.iter().flat_map(|x| x.to_le_bytes()).collect()),
            ArrayData::I8 { .. } | ArrayData::U4 { .. } | ArrayData::U8(_) => panic!("unquantized test helper"),
        };
        entries.insert(
            name.clone(),
            json!({"dtype": dt, "shape": a.shape, "offset": blob.len(), "nbytes": bytes.len()}),
        );
        blob.extend(bytes);
        blob.resize(blob.len().div_ceil(64) * 64, 0);
    }
    let header = json!({
        "format": "tfpb-v1",
        "manifest": manifest,
        "quantization": null,
        "arrays": entries,
        "data_bytes": blob.len(),
        "data_crc32": crc32(&blob),
    });
    let hj = serde_json::to_vec(&header).unwrap();
    let off = (16 + hj.len()).div_ceil(64) * 64;
    let mut out = b"TFPB".to_vec();
    out.extend(1u32.to_le_bytes());
    out.extend((hj.len() as u32).to_le_bytes());
    out.extend((off as u32).to_le_bytes());
    out.extend(hj);
    out.resize(off, 0);
    out.extend(blob);
    out
}

#[test]
fn signed_log1p_matches_bet3_exact() {
    let scale = 2.5f64;
    let op = Op::SignedLog1p { scale };

    // Positive, negative, +0.0, -0.0, heavy tail, string, int, bool
    let cases: &[(Cell, Option<f64>)] = &[
        (Cell::Num(0.0), Some(0.0)),
        (Cell::Num(-0.0), Some(0.0)),
        (Cell::Num(2.5), Some((1.0f64).ln_1p())),
        (Cell::Num(-2.5), Some(-(1.0f64).ln_1p())),
        (Cell::Num(1e12), Some((1e12 / scale).ln_1p())),
        (Cell::Num(-1e12), Some(-(1e12 / scale).ln_1p())),
        (Cell::Int(10), Some((10.0 / scale).ln_1p())),
        (Cell::Int(-10), Some(-(10.0 / scale).ln_1p())),
        (Cell::Str(" -5.0 "), Some(-(5.0 / scale).ln_1p())),
        (Cell::Bool(true), Some((1.0 / scale).ln_1p())),
        (Cell::Bool(false), Some(0.0)),
        (Cell::Missing, None),
        (Cell::Num(f64::NAN), None),
        (Cell::Num(f64::INFINITY), None),
        (Cell::Num(f64::NEG_INFINITY), None),
        (Cell::Str("not_a_number"), None),
        (Cell::Str(""), None),
    ];
    for &(cell, want) in cases {
        let got = eval(&op, &[cell]);
        match want {
            Some(w) => {
                assert_eq!(got.to_bits(), w.to_bits(), "cell={cell:?}: got={got} want={w}");
                assert!(!got.is_sign_negative() || w < 0.0, "zero must be +0.0 for cell={cell:?}");
            }
            None => assert!(got.is_nan(), "cell={cell:?}: expected NaN, got {got}"),
        }
    }
    // Overflow of |x| / scale -> NaN
    let tiny_scale = Op::SignedLog1p { scale: 1e-12 };
    assert!(eval(&tiny_scale, &[Cell::Num(1e308)]).is_nan());
}

#[test]
fn eq_tol_matches_bet3_exact_and_missing_is_zero() {
    let v = 100.25f64;
    let tol = 1e-12 * v.abs().max(1.0);
    let op = Op::EqTol { value: v, tol };

    assert_eq!(eval(&op, &[Cell::Num(v)]), 1.0);
    assert_eq!(eval(&op, &[Cell::Num(v + tol * 0.5)]), 1.0);
    assert_eq!(eval(&op, &[Cell::Num(v - tol * 0.5)]), 1.0);
    assert_eq!(eval(&op, &[Cell::Num(v + tol * 2.0)]), 0.0);
    assert_eq!(eval(&op, &[Cell::Num(v - tol * 2.0)]), 0.0);
    assert_eq!(eval(&op, &[Cell::Str("100.25")]), 1.0);
    assert_eq!(eval(&op, &[Cell::Str("100.26")]), 0.0);
    // Missing / non-finite / invalid text -> 0.0 (NOT NaN!)
    for c in [
        Cell::Missing,
        Cell::Num(f64::NAN),
        Cell::Num(f64::INFINITY),
        Cell::Num(f64::NEG_INFINITY),
        Cell::Str(""),
        Cell::Str("abc"),
    ] {
        let got = eval(&op, &[c]);
        assert_eq!(got.to_bits(), 0.0f64.to_bits(), "eq_tol({c:?}) must be 0.0");
    }
    // Exact zero tolerance is valid
    let exact = Op::EqTol { value: 0.0, tol: 0.0 };
    assert_eq!(eval(&exact, &[Cell::Num(-0.0)]), 1.0);
    assert_eq!(eval(&exact, &[Cell::Int(0)]), 1.0);
    assert_eq!(eval(&exact, &[Cell::Num(1e-300)]), 0.0);
    assert_eq!(eval(&exact, &[Cell::Missing]), 0.0);
}

#[test]
fn row_stat_matches_bet3_all_seven_stats_and_edge_cases() {
    let med = vec![0.0, 2.0, -1.0, 10.0, 0.0];
    let iqr = vec![1.0, 2.0, 0.5, 5.0, 1.0];

    let mk = |stat| Op::RowStat { stat, med: med.clone(), iqr: iqr.clone() };

    // Row 0: normal mixed row with zero, -0.0, NaN, and clipped extreme (z_3 = (1000-10)/5 -> clipped to 10.0)
    // x = [0.0, 4.0, NaN, 1000.0, -0.0]
    // fin = [T, T, F, T, T] -> cnt = 4, nancnt = 1, zerocnt = 2
    // z = [0.0, 1.0, (0), 10.0, 0.0]
    // mu = (0 + 1 + 10 + 0) / 4 = 2.75
    // var = ((0-2.75)^2 + (1-2.75)^2 + (10-2.75)^2 + (0-2.75)^2) / 4
    //     = (7.5625 + 3.0625 + 52.5625 + 7.5625) / 4 = 70.75 / 4 = 17.6875
    // l2z = sqrt(0 + 1 + 100 + 0) = sqrt(101)
    let row0 = [
        Cell::Num(0.0),
        Cell::Int(4),
        Cell::Missing,
        Cell::Num(1000.0),
        Cell::Num(-0.0),
    ];
    assert_eq!(eval(&mk(RowStatKind::NanCnt), &row0), 1.0);
    assert_eq!(eval(&mk(RowStatKind::ZeroCnt), &row0), 2.0);
    assert!(same_f64(eval(&mk(RowStatKind::MeanZ), &row0), 2.75, 1e-14));
    assert!(same_f64(eval(&mk(RowStatKind::StdZ), &row0), 17.6875f64.sqrt(), 1e-14));
    assert!(same_f64(eval(&mk(RowStatKind::MaxZ), &row0), 10.0, 1e-14));
    assert!(same_f64(eval(&mk(RowStatKind::MinZ), &row0), 0.0, 1e-14));
    assert!(same_f64(eval(&mk(RowStatKind::L2Z), &row0), 101.0f64.sqrt(), 1e-14));

    // Row 1: ALL missing/non-finite -> nancnt=5, zerocnt=0, meanz=0, stdz=0, maxz=-10, minz=10, l2z=0
    let row1 = [
        Cell::Missing,
        Cell::Num(f64::NAN),
        Cell::Str(""),
        Cell::Num(f64::INFINITY),
        Cell::Str("bad"),
    ];
    assert_eq!(eval(&mk(RowStatKind::NanCnt), &row1), 5.0);
    assert_eq!(eval(&mk(RowStatKind::ZeroCnt), &row1), 0.0);
    assert_eq!(eval(&mk(RowStatKind::MeanZ), &row1), 0.0);
    assert_eq!(eval(&mk(RowStatKind::StdZ), &row1), 0.0);
    assert_eq!(eval(&mk(RowStatKind::MaxZ), &row1), -10.0);
    assert_eq!(eval(&mk(RowStatKind::MinZ), &row1), 10.0);
    assert_eq!(eval(&mk(RowStatKind::L2Z), &row1), 0.0);

    // Row 2: single finite value (-100.0 at col 2 -> z = (-100 - (-1))/0.5 = -198 -> clipped to -10.0)
    let row2 = [Cell::Missing, Cell::Missing, Cell::Num(-100.0), Cell::Missing, Cell::Missing];
    assert_eq!(eval(&mk(RowStatKind::NanCnt), &row2), 4.0);
    assert_eq!(eval(&mk(RowStatKind::ZeroCnt), &row2), 0.0);
    assert_eq!(eval(&mk(RowStatKind::MeanZ), &row2), -10.0);
    assert_eq!(eval(&mk(RowStatKind::StdZ), &row2), 0.0);
    assert_eq!(eval(&mk(RowStatKind::MaxZ), &row2), -10.0);
    assert_eq!(eval(&mk(RowStatKind::MinZ), &row2), -10.0);
    assert_eq!(eval(&mk(RowStatKind::L2Z), &row2), 10.0);
}

#[test]
fn spec_validation_enforces_v1_compat_and_v2_rules() {
    // Valid v1 spec stays v1
    let v1 = parse_spec(&json!({
        "version": FE_VERSION,
        "features": [{"name": "a_abs", "op": "abs", "inputs": ["a"], "params": {}}]
    }))
    .unwrap();
    assert_eq!(v1.version, FE_VERSION);

    // Valid v2 spec with v1 + all 3 v2 ops (including optional med/iqr omitted for nancnt/zerocnt AND supplied)
    let v2 = parse_spec(&json!({
        "version": FE_VERSION_V2,
        "features": [
            {"name": "a_abs", "op": "abs", "inputs": ["a"], "params": {}},
            {"name": "__b3ht_a", "op": "signed_log1p", "inputs": ["a"], "params": {"scale": 1.5}},
            {"name": "__b3spk_b", "op": "eq_tol", "inputs": ["b"], "params": {"value": 3.0, "tol": 1e-12}},
            {"name": "__b3rs_nancnt", "op": "row_stat", "inputs": ["a", "b"], "params": {"stat": "nancnt"}},
            {"name": "__b3rs_zerocnt", "op": "row_stat", "inputs": ["a", "b"], "params": {"stat": "zerocnt", "med": [0.0, 0.0], "iqr": [1.0, 1.0]}},
            {"name": "__b3rs_meanz", "op": "row_stat", "inputs": ["a", "b"], "params": {"stat": "meanz", "med": [0.0, 1.0], "iqr": [1.0, 2.0]}},
        ]
    }))
    .unwrap();
    assert_eq!(v2.version, FE_VERSION_V2);
    assert_eq!(v2.features.len(), 6);

    // Every bad spec must be refused
    let bad_specs = [
        // v2 ops forbidden under tfp-fe-v1
        json!({"version": "tfp-fe-v1", "features": [{"name": "h", "op": "signed_log1p", "inputs": ["a"], "params": {"scale": 1.0}}]}),
        json!({"version": "tfp-fe-v1", "features": [{"name": "s", "op": "eq_tol", "inputs": ["a"], "params": {"value": 1.0, "tol": 1e-12}}]}),
        json!({"version": "tfp-fe-v1", "features": [{"name": "r", "op": "row_stat", "inputs": ["a"], "params": {"stat": "nancnt"}}]}),
        // Bare list defaults to tfp-fe-v1, so v2 ops refused without explicit tfp-fe-v2
        json!([{"name": "h", "op": "signed_log1p", "inputs": ["a"], "params": {"scale": 1.0}}]),
        // Unknown version
        json!({"version": "tfp-fe-v4", "features": [{"name": "x", "op": "abs", "inputs": ["a"]}]}),
        // signed_log1p bad scale / inputs
        json!({"version": "tfp-fe-v2", "features": [{"name": "h", "op": "signed_log1p", "inputs": ["a"], "params": {"scale": 0.0}}]}),
        json!({"version": "tfp-fe-v2", "features": [{"name": "h", "op": "signed_log1p", "inputs": ["a"], "params": {"scale": -2.0}}]}),
        json!({"version": "tfp-fe-v2", "features": [{"name": "h", "op": "signed_log1p", "inputs": ["a"], "params": {"scale": true}}]}),
        json!({"version": "tfp-fe-v2", "features": [{"name": "h", "op": "signed_log1p", "inputs": ["a"], "params": {}}]}),
        json!({"version": "tfp-fe-v2", "features": [{"name": "h", "op": "signed_log1p", "inputs": ["a", "b"], "params": {"scale": 1.0}}]}),
        // eq_tol bad value / tol
        json!({"version": "tfp-fe-v2", "features": [{"name": "s", "op": "eq_tol", "inputs": ["a"], "params": {"value": 1.0, "tol": -1e-12}}]}),
        json!({"version": "tfp-fe-v2", "features": [{"name": "s", "op": "eq_tol", "inputs": ["a"], "params": {"value": "1.0", "tol": 1e-12}}]}),
        json!({"version": "tfp-fe-v2", "features": [{"name": "s", "op": "eq_tol", "inputs": ["a"], "params": {"value": 1.0}}]}),
        json!({"version": "tfp-fe-v2", "features": [{"name": "s", "op": "eq_tol", "inputs": ["a"], "params": {"value": true, "tol": 0.0}}]}),
        // row_stat bad inputs / stat / med / iqr
        json!({"version": "tfp-fe-v2", "features": [{"name": "r", "op": "row_stat", "inputs": [], "params": {"stat": "nancnt"}}]}),
        json!({"version": "tfp-fe-v2", "features": [{"name": "r", "op": "row_stat", "inputs": ["a", "r"], "params": {"stat": "nancnt"}}]}),
        json!({"version": "tfp-fe-v2", "features": [{"name": "r", "op": "row_stat", "inputs": ["a"], "params": {"stat": "medianz", "med": [0.0], "iqr": [1.0]}}]}),
        json!({"version": "tfp-fe-v2", "features": [{"name": "r", "op": "row_stat", "inputs": ["a", "b"], "params": {"stat": "meanz", "med": [0.0, 0.0]}}]}),
        json!({"version": "tfp-fe-v2", "features": [{"name": "r", "op": "row_stat", "inputs": ["a", "b"], "params": {"stat": "meanz", "med": [0.0], "iqr": [1.0, 1.0]}}]}),
        json!({"version": "tfp-fe-v2", "features": [{"name": "r", "op": "row_stat", "inputs": ["a", "b"], "params": {"stat": "meanz", "med": [0.0, 0.0], "iqr": [1.0, 0.0]}}]}),
        json!({"version": "tfp-fe-v2", "features": [{"name": "r", "op": "row_stat", "inputs": ["a", "b"], "params": {"stat": "meanz", "med": [0.0, 0.0], "iqr": [1.0, -1.0]}}]}),
        json!({"version": "tfp-fe-v2", "features": [{"name": "r", "op": "row_stat", "inputs": ["a"], "params": {"stat": "nancnt", "med": [0.0, 1.0]}}]}),
        json!({"version": "tfp-fe-v2", "features": [{"name": "r", "op": "row_stat", "inputs": ["a"], "params": {"stat": "nancnt", "med": null}}]}),
        json!({"version": "tfp-fe-v2", "features": [{"name": "r", "op": "row_stat", "inputs": ["a"], "params": {"stat": "l2z", "med": [false], "iqr": [1.0]}}]}),
    ];
    for (i, bad) in bad_specs.iter().enumerate() {
        assert!(parse_spec(bad).is_err(), "bad spec #{i} was accepted: {bad}");
    }
}

#[test]
fn prep_and_model_end_to_end_with_wide_row_stat_and_bet3_ops() {
    // 520 raw columns c0..c519: exercises wide >2 input path in Prep::try_row + Model::columns() + Model::predict().
    let ncols = 520usize;
    let col_names: Vec<String> = (0..ncols).map(|i| format!("c{i}")).collect();
    let med: Vec<f64> = (0..ncols).map(|i| (i % 5) as f64).collect();
    let iqr: Vec<f64> = (0..ncols).map(|i| 1.0 + (i % 3) as f64).collect();

    let fe = json!({
        "version": "tfp-fe-v2",
        "features": [
            {"name": "__b3ht_c0", "op": "signed_log1p", "inputs": ["c0"], "params": {"scale": 2.0}},
            {"name": "__b3spk_c1", "op": "eq_tol", "inputs": ["c1"], "params": {"value": 7.0, "tol": 7e-12}},
            {"name": "__b3rs_nancnt", "op": "row_stat", "inputs": col_names, "params": {"stat": "nancnt"}},
            {"name": "__b3rs_zerocnt", "op": "row_stat", "inputs": col_names, "params": {"stat": "zerocnt", "med": med, "iqr": iqr}},
            {"name": "__b3rs_meanz", "op": "row_stat", "inputs": col_names, "params": {"stat": "meanz", "med": med, "iqr": iqr}},
            {"name": "__b3rs_stdz", "op": "row_stat", "inputs": col_names, "params": {"stat": "stdz", "med": med, "iqr": iqr}},
            {"name": "__b3rs_maxz", "op": "row_stat", "inputs": col_names, "params": {"stat": "maxz", "med": med, "iqr": iqr}},
            {"name": "__b3rs_minz", "op": "row_stat", "inputs": col_names, "params": {"stat": "minz", "med": med, "iqr": iqr}},
            {"name": "__b3rs_l2z", "op": "row_stat", "inputs": col_names, "params": {"stat": "l2z", "med": med, "iqr": iqr}},
        ]
    });

    // Model keeps only c0 plus the 9 derived features; c1..c519 are raw-only inputs to derived_features!
    let fitted_cols = json!([
        {"name": "c0", "kind": "numeric"},
        {"name": "__b3ht_c0", "kind": "numeric"},
        {"name": "__b3spk_c1", "kind": "numeric"},
        {"name": "__b3rs_nancnt", "kind": "numeric"},
        {"name": "__b3rs_zerocnt", "kind": "numeric"},
        {"name": "__b3rs_meanz", "kind": "numeric"},
        {"name": "__b3rs_stdz", "kind": "numeric"},
        {"name": "__b3rs_maxz", "kind": "numeric"},
        {"name": "__b3rs_minz", "kind": "numeric"},
        {"name": "__b3rs_l2z", "kind": "numeric"},
    ]);
    let nf = 10usize;
    let manifest = json!({
        "format": "tfp-model-v5",
        "task": "regression",
        "target_transform": "none",
        "point": "mean",
        "quantiles_trained": false,
        "columns": fitted_cols,
        "derived_features": fe,
        "impute": {
            "numeric": (0..nf).collect::<Vec<_>>(),
            "median": vec![0.0; nf],
            "indicators": [],
        },
        "student": {
            "n_classes": 0,
            "depth": 0,
            "continuous": (0..nf).collect::<Vec<_>>(),
            "coded": [],
            "target_mean": 0.0,
            "target_scale": 1.0,
            "q9_levels": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
        },
        "networks": {"count": 1, "nets": [{"layers": [], "pbld": false}]},
    });

    // Identity spline on [-1e6, 1e6] so head output 0 = weighted sum of the 10 features!
    let mut arrays = BTreeMap::new();
    let mut knots = Vec::with_capacity(nf * 2);
    let mut spline = Vec::with_capacity(nf * 2);
    for _ in 0..nf {
        knots.extend([-1024.0f32, 1024.0f32]);
        spline.extend([-1024.0f32, 1024.0f32]);
    }
    arrays.insert("knots".into(), Array { shape: vec![nf, 2], data: ArrayData::F32(knots) });
    arrays.insert("counts".into(), Array { shape: vec![nf], data: ArrayData::I32(vec![2; nf]) });
    arrays.insert("spline".into(), Array { shape: vec![nf, 2, 1], data: ArrayData::F32(spline) });
    // Head has 10 outputs (mean + 9 quantiles); output j = feature j (so logits[r, j] == prepared feature j!)
    let mut hw = vec![0.0f32; 10 * nf];
    for j in 0..nf {
        hw[j * nf + j] = 1.0;
    }
    arrays.insert("head.weight".into(), Array { shape: vec![10, nf], data: ArrayData::F32(hw) });
    arrays.insert("head.bias".into(), Array { shape: vec![10], data: ArrayData::F32(vec![0.0; 10]) });

    let bytes = build_tfpb(&manifest, &arrays);
    let model = Model::from_bytes(&bytes, Mode::F32).unwrap();
    // Model::columns() must expose all 520 raw columns c0..c519 and ZERO derived feature names
    assert_eq!(model.columns(), col_names);

    // Build 2 rows: row 0 has values with zeros and NaNs, row 1 is all missing
    let mut row0 = Vec::with_capacity(ncols);
    for i in 0..ncols {
        if i == 0 {
            row0.push(Value::Num(-20.0));
        } else if i == 1 {
            row0.push(Value::Num(7.0));
        } else if i % 10 == 0 {
            row0.push(Value::Missing);
        } else if i % 4 == 0 {
            row0.push(Value::Int(0));
        } else {
            row0.push(Value::Int((i % 7) as i64));
        }
    }
    let row1 = vec![Value::Missing; ncols];
    let records = Records { header: col_names.clone(), rows: vec![row0.clone(), row1] };

    // Verify Prep::try_row directly
    let prep = Prep::from_manifest(&manifest).unwrap();
    let plan = prep.plan(&records.header);
    let mut scratch = prep.scratch();
    let mut out0 = vec![0.0f32; prep.width];
    let mut out1 = vec![0.0f32; prep.width];
    prep.try_row(&plan, &records, 0, &mut scratch, &mut out0).unwrap();
    prep.try_row(&plan, &records, 1, &mut scratch, &mut out1).unwrap();

    // Check row 0 derived values
    assert_eq!(out0[0], -20.0f32);
    assert_eq!(out0[1], (-((20.0f64 / 2.0).ln_1p())) as f32); // __b3ht_c0
    assert_eq!(out0[2], 1.0f32); // __b3spk_c1 (c1 == 7.0)
    // row 0: i=10,20,..,510 -> 51 missing values
    assert_eq!(out0[3], 51.0f32); // __b3rs_nancnt
    // row 1: all 520 missing
    assert_eq!(out1[0], 0.0f32); // c0 imputed with median 0.0
    assert_eq!(out1[1], 0.0f32); // __b3ht_c0 is NaN -> imputed with median 0.0
    assert_eq!(out1[2], 0.0f32); // __b3spk_c1 missing -> 0.0
    assert_eq!(out1[3], 520.0f32); // nancnt
    assert_eq!(out1[4], 0.0f32); // zerocnt
    assert_eq!(out1[5], 0.0f32); // meanz
    assert_eq!(out1[6], 0.0f32); // stdz
    assert_eq!(out1[7], -10.0f32); // maxz
    assert_eq!(out1[8], 10.0f32); // minz
    assert_eq!(out1[9], 0.0f32); // l2z

    // Also run Model::predict end-to-end and verify logits match Prep outputs
    let pred = model.predict(&records, Threads::One).unwrap();
    assert_eq!(pred.n, 2);
    for j in 0..nf {
        assert!((pred.logits[j] - out0[j]).abs() < 1e-4, "row 0 col {j}: {} vs {}", pred.logits[j], out0[j]);
        assert!((pred.logits[10 + j] - out1[j]).abs() < 1e-4, "row 1 col {j}: {} vs {}", pred.logits[10 + j], out1[j]);
    }
}
