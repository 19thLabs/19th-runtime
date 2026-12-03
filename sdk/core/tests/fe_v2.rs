//! SDK tests for `tfp-serving/4` / `tfp-runtime-0.13` with `derived_features` (`tfp-fe-v1` and `tfp-fe-v2`:
//! `signed_log1p`, `eq_tol`, `row_stat`). Verifies raw input pass-through across `predict_json`, `predict_columns`,
//! `predict_request`, `predict_arrays`, `fork`, datetime diagnostic indexing when derived features precede a date
//! column, strict runtime-API gating (`tfp-runtime-0.13`), and backwards compatibility with `0.12` / `0.9` files.
mod support {
    pub mod tfpb_synthetic;
}

use serde_json::{json, Value as J};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::Path;
use tfp_rt::format::{Array, ArrayData};
use tfp_rt::{Mode, Model, Records, Threads, Value};
use tfp_sdk::Session;

const API_12: &str = "tfp-runtime-0.12";
const API_13: &str = "tfp-runtime-0.13";
const NEEDS_13: &str = "derived_features needs tfp-runtime-0.13";

fn receipt(bytes: &[u8], api: &str) -> Vec<u8> {
    serde_json::to_vec(&json!({
        "format": "tfp-bundle-v1",
        "runtime_api": api,
        "model": {
            "format": "tfpb-v1",
            "bytes": bytes.len(),
            "sha256": format!("{:x}", Sha256::digest(bytes)),
        }
    }))
    .unwrap()
}

fn packet(rows: &J, names: &J) -> Vec<u8> {
    let (mut data, mut descriptors) = (Vec::new(), Vec::new());
    let rows = rows.as_array().unwrap();
    for name in names.as_array().unwrap() {
        let name = name.as_str().unwrap();
        let values: Vec<J> = rows.iter().map(|r| r.get(name).cloned().unwrap_or(J::Null)).collect();
        let start = data.len();
        data.extend(serde_json::to_vec(&values).unwrap());
        descriptors.push(json!({"name": name, "kind": "json", "data": [start, data.len() - start]}));
    }
    let h = serde_json::to_vec(&json!({"rows": rows.len(), "columns": descriptors})).unwrap();
    let mut out = b"TPC1".to_vec();
    out.extend((h.len() as u32).to_le_bytes());
    out.extend(h);
    out.extend(data);
    out
}

fn policy_num(name: &str) -> J {
    json!({
        "name": name,
        "accepted_types": ["string", "number", "boolean"],
        "absent": "error",
        "null": "as_missing",
        "invalid": "as_missing",
    })
}

fn policy_dt(name: &str) -> J {
    json!({
        "name": name,
        "accepted_types": ["string"],
        "absent": "error",
        "null": "as_missing",
        "invalid": "as_missing",
        "datetime_parser": "tfp-datetime/1",
        "numeric_offset": "error",
    })
}

fn identity_regression_arrays(nf: usize) -> BTreeMap<String, Array> {
    let mut arrays = BTreeMap::new();
    let mut knots = Vec::with_capacity(nf * 2);
    let mut spline = Vec::with_capacity(nf * 2);
    for _ in 0..nf {
        knots.extend([-1e6f32, 1e6f32]);
        spline.extend([-1e6f32, 1e6f32]);
    }
    arrays.insert("knots".into(), Array { shape: vec![nf, 2], data: ArrayData::F32(knots) });
    arrays.insert("counts".into(), Array { shape: vec![nf], data: ArrayData::I32(vec![2; nf]) });
    arrays.insert("spline".into(), Array { shape: vec![nf, 2, 1], data: ArrayData::F32(spline) });
    let mut hw = vec![0.0f32; 10 * nf];
    // Output 0 (mean) = weighted sum with distinct weights so every derived feature contributes!
    for j in 0..nf {
        hw[j] = (j + 1) as f32 * 0.25;
    }
    arrays.insert("head.weight".into(), Array { shape: vec![10, nf], data: ArrayData::F32(hw) });
    arrays.insert("head.bias".into(), Array { shape: vec![10], data: ArrayData::F32(vec![0.0; 10]) });
    arrays
}

/// Builds a serving/4 tfp-runtime-0.13 regression model with `tfp-fe-v2` (signed_log1p, eq_tol, row_stat)
/// where `c_only` is a raw-only input (absent from `columns`, only read by `derived_features`) and a derived
/// feature precedes a `datetime` column in `columns`!
fn build_bet3_serving_model(api: &str) -> (J, Vec<u8>) {
    let fe = json!({
        "version": "tfp-fe-v2",
        "features": [
            {"name": "__b3ht_a", "op": "signed_log1p", "inputs": ["a"], "params": {"scale": 2.0}},
            {"name": "__b3spk_c_only", "op": "eq_tol", "inputs": ["c_only"], "params": {"value": 42.0, "tol": 4.2e-11}},
            {"name": "__b3rs_nancnt", "op": "row_stat", "inputs": ["a", "b", "c_only"], "params": {"stat": "nancnt"}},
            {"name": "__b3rs_zerocnt", "op": "row_stat", "inputs": ["a", "b", "c_only"], "params": {"stat": "zerocnt", "med": [0.0, 1.0, 2.0], "iqr": [1.0, 2.0, 4.0]}},
            {"name": "__b3rs_meanz", "op": "row_stat", "inputs": ["a", "b", "c_only"], "params": {"stat": "meanz", "med": [0.0, 1.0, 2.0], "iqr": [1.0, 2.0, 4.0]}},
            {"name": "__b3rs_stdz", "op": "row_stat", "inputs": ["a", "b", "c_only"], "params": {"stat": "stdz", "med": [0.0, 1.0, 2.0], "iqr": [1.0, 2.0, 4.0]}},
            {"name": "__b3rs_maxz", "op": "row_stat", "inputs": ["a", "b", "c_only"], "params": {"stat": "maxz", "med": [0.0, 1.0, 2.0], "iqr": [1.0, 2.0, 4.0]}},
            {"name": "__b3rs_minz", "op": "row_stat", "inputs": ["a", "b", "c_only"], "params": {"stat": "minz", "med": [0.0, 1.0, 2.0], "iqr": [1.0, 2.0, 4.0]}},
            {"name": "__b3rs_l2z", "op": "row_stat", "inputs": ["a", "b", "c_only"], "params": {"stat": "l2z", "med": [0.0, 1.0, 2.0], "iqr": [1.0, 2.0, 4.0]}},
        ]
    });
    // Put derived feature __b3ht_a BEFORE datetime column `dt` to exercise raw_idx != fitted_idx!
    // Fitted width: 1 (__b3ht_a) + 5 (dt parts) + 1 (a) + 1 (b) + 8 (remaining derived) = 16
    let columns = json!([
        {"name": "__b3ht_a", "kind": "numeric"},
        {"name": "dt", "kind": "datetime", "formats": ["%Y-%m-%d"], "parts": ["epoch_days", "year", "month", "day", "dayofweek"]},
        {"name": "a", "kind": "numeric"},
        {"name": "b", "kind": "numeric"},
        {"name": "__b3spk_c_only", "kind": "numeric"},
        {"name": "__b3rs_nancnt", "kind": "numeric"},
        {"name": "__b3rs_zerocnt", "kind": "numeric"},
        {"name": "__b3rs_meanz", "kind": "numeric"},
        {"name": "__b3rs_stdz", "kind": "numeric"},
        {"name": "__b3rs_maxz", "kind": "numeric"},
        {"name": "__b3rs_minz", "kind": "numeric"},
        {"name": "__b3rs_l2z", "kind": "numeric"},
    ]);
    let nf = 16usize;
    // Raw input order matches Model::columns(): non-derived in columns order (dt, a, b), then raw-only derived input (c_only)
    let raw_names = json!(["dt", "a", "b", "c_only"]);
    let policies = json!([policy_dt("dt"), policy_num("a"), policy_num("b"), policy_num("c_only")]);

    let manifest = json!({
        "format": "tfp-model-v5",
        "task": "regression",
        "target_transform": "none",
        "point": "mean",
        "quantiles_trained": false,
        "columns": columns,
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
        "serving": {
            "schema": "tfp-serving/4",
            "runtime_api": api,
            "task": "regression",
            "output_kind": "numeric_value",
            "input_columns": raw_names,
            "preprocessing": {
                "schema": "tfp-preprocess/1",
                "extra_columns": "ignore",
                "columns": policies,
            },
        },
    });
    let arrays = identity_regression_arrays(nf);
    let bytes = support::tfpb_synthetic::binary(&manifest, &arrays, false);
    (manifest, bytes)
}

#[test]
fn serving4_runtime_013_derived_features_end_to_end_all_transports() {
    let (_manifest, bytes) = build_bet3_serving_model(API_13);
    let mut s = Session::load(&bytes, &receipt(&bytes, API_13)).unwrap();
    let info = s.info();
    assert_eq!(info["runtime_api"], API_13);
    assert_eq!(info["self_contained"], true);
    assert_eq!(info["columns"], json!(["dt", "a", "b", "c_only"]));
    assert!(info["supported_runtime_apis"].as_array().unwrap().contains(&json!(API_13)));

    let rows = json!([
        {"dt": "2024-06-15", "a": 100.0, "b": 0.0, "c_only": 42.0},
        {"dt": "not-a-date", "a": -1000.0, "b": null, "c_only": 42.00000000001},
        {"dt": null, "a": null, "b": null, "c_only": null},
    ]);
    let req = serde_json::to_vec(&rows).unwrap();
    let out_json: J = serde_json::from_slice(&s.predict_json(&req, None).unwrap()).unwrap();
    assert_eq!(out_json["runtime_api"], API_13);
    assert_eq!(out_json["diagnostics"]["absent_columns"], json!([]));
    // Row 1 had an invalid date string "not-a-date" on column `dt` (raw index 0, fitted index 1)!
    assert_eq!(out_json["diagnostics"]["invalid_datetime_counts"], json!({"dt": 1}));

    // Column packet transport must answer bit-identically
    let pkt = packet(&rows, &info["columns"]);
    let out_cols: J = serde_json::from_slice(&s.predict_columns(&pkt, None).unwrap()).unwrap();
    assert_eq!(out_json, out_cols);

    // predict_request fast path must answer bit-identically
    let wire = serde_json::to_vec(&json!({"records": rows})).unwrap();
    let (req_bytes, nrows) = s.predict_request(&wire, None, 0, None).unwrap().expect("handled by predict_request");
    assert_eq!(nrows, 3);
    let out_req: J = serde_json::from_slice(&req_bytes).unwrap();
    assert_eq!(out_json, out_req);

    // Fork must answer bit-identically
    let mut forked = s.fork();
    let out_fork: J = serde_json::from_slice(&forked.predict_json(&req, None).unwrap()).unwrap();
    assert_eq!(out_json, out_fork);

    // predict_arrays succeeds
    let arr_bytes = s.predict_arrays(&pkt, None).unwrap();
    assert!(&arr_bytes[..4] == b"TPA1");

    // Verify exact parity against tfp_rt::Model directly
    let mut native = Model::from_bytes(&bytes, Mode::F32).unwrap();
    native.set_datetime_v1();
    let rec = Records {
        header: vec!["dt".into(), "a".into(), "b".into(), "c_only".into()],
        rows: vec![
            vec![Value::Str("2024-06-15".into()), Value::Num(100.0), Value::Num(0.0), Value::Num(42.0)],
            vec![Value::Str("not-a-date".into()), Value::Num(-1000.0), Value::Missing, Value::Num(42.00000000001)],
            vec![Value::Missing, Value::Missing, Value::Missing, Value::Missing],
        ],
    };
    let native_out = native.predict(&rec, Threads::One).unwrap();
    for r in 0..3 {
        let got = out_json["predictions"][r]["mean"].as_f64().unwrap();
        assert_eq!(got.to_bits(), native_out.mean[r].to_bits(), "row {r} mean");
    }

    // Absent required raw-only column `c_only` must be refused by the serving contract
    let missing_raw = serde_json::to_vec(&json!([{"dt": "2024-06-15", "a": 1.0, "b": 2.0}])).unwrap();
    assert!(s.predict_json(&missing_raw, None).is_err());
}

#[test]
fn derived_features_requires_runtime_013_and_refuses_bad_contracts() {
    for old_api in ["tfp-runtime-0.9", "tfp-runtime-0.10", "tfp-runtime-0.11", API_12] {
        let (_, bytes) = build_bet3_serving_model(old_api);
        let err = Session::load(&bytes, &receipt(&bytes, old_api)).err().expect("must refuse");
        assert_eq!(err.0, NEEDS_13, "api={old_api}");
        // 0.13 receipt cannot override an older contract label
        assert!(Session::load(&bytes, &receipt(&bytes, API_13)).is_err());
    }

    let (base_manifest, _) = build_bet3_serving_model(API_13);
    let arrays = identity_regression_arrays(16);

    // 1. Mismatched receipt (0.12 receipt for 0.13 file)
    let bytes_ok = support::tfpb_synthetic::binary(&base_manifest, &arrays, false);
    assert!(Session::load(&bytes_ok, &receipt(&bytes_ok, API_12)).is_err());

    // 2. Derived feature name listed in serving.input_columns -> refused
    let mut bad1 = base_manifest.clone();
    bad1["serving"]["input_columns"] = json!(["__b3ht_a", "dt", "a", "b"]);
    bad1["serving"]["preprocessing"]["columns"] = json!([policy_num("__b3ht_a"), policy_dt("dt"), policy_num("a"), policy_num("b")]);
    let b1 = support::tfpb_synthetic::binary(&bad1, &arrays, false);
    assert!(Session::load(&b1, &receipt(&b1, API_13)).is_err());

    // 3. Raw-only derived input omitted from serving.input_columns -> refused
    let mut bad2 = base_manifest.clone();
    bad2["serving"]["input_columns"] = json!(["dt", "a", "b"]);
    bad2["serving"]["preprocessing"]["columns"] = json!([policy_dt("dt"), policy_num("a"), policy_num("b")]);
    let b2 = support::tfpb_synthetic::binary(&bad2, &arrays, false);
    assert!(Session::load(&b2, &receipt(&b2, API_13)).is_err());

    // 4. Extra key in derived_features block -> refused
    let mut bad3 = base_manifest.clone();
    bad3["derived_features"]["extra"] = json!(true);
    let b3 = support::tfpb_synthetic::binary(&bad3, &arrays, false);
    assert!(Session::load(&b3, &receipt(&b3, API_13)).is_err());

    // 5. v2 op declared under tfp-fe-v1 -> refused
    let mut bad4 = base_manifest.clone();
    bad4["derived_features"]["version"] = json!("tfp-fe-v1");
    let b4 = support::tfpb_synthetic::binary(&bad4, &arrays, false);
    assert!(Session::load(&b4, &receipt(&b4, API_13)).is_err());

    // 6. Legacy tool file (no serving block, 0.4 receipt) with tfp-fe-v2 loads and predicts cleanly!
    let mut tool_manifest = base_manifest.clone();
    tool_manifest.as_object_mut().unwrap().remove("serving");
    let b_tool = support::tfpb_synthetic::binary(&tool_manifest, &arrays, false);
    let mut s_tool = Session::load(&b_tool, &receipt(&b_tool, "tfp-runtime-0.4")).unwrap();
    let rows = serde_json::to_vec(&json!([{"dt": "2024-06-15", "a": 100.0, "b": 0.0, "c_only": 42.0}])).unwrap();
    let out_tool: J = serde_json::from_slice(&s_tool.predict_json(&rows, None).unwrap()).unwrap();
    let mut s_srv = Session::load(&bytes_ok, &receipt(&bytes_ok, API_13)).unwrap();
    let out_srv: J = serde_json::from_slice(&s_srv.predict_json(&rows, None).unwrap()).unwrap();
    assert_eq!(out_tool["predictions"][0]["mean"], out_srv["predictions"][0]["mean"]);
}

#[test]
fn runtime_013_reads_existing_012_files_identically() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../conformance/tfp-sections-012");
    let index: J = serde_json::from_slice(&std::fs::read(root.join("index.json")).unwrap()).unwrap();
    for case in index["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let bytes = std::fs::read(root.join(name).join("model.tfpb")).unwrap();
        let rows = std::fs::read(root.join(name).join("rows.json")).unwrap();
        let mut s12 = Session::load(&bytes, &receipt(&bytes, API_12)).unwrap();
        let len = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
        let off = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        let mut h: J = serde_json::from_slice(&bytes[16..16 + len]).unwrap();
        let data = &bytes[off..];
        h["manifest"]["serving"]["runtime_api"] = json!(API_13);
        h["data_crc32"] = json!(tfp_rt::format::crc32(data));
        let text = serde_json::to_vec(&h).unwrap();
        let new_off = (16 + text.len()).div_ceil(64) * 64;
        let mut b13 = b"TFPB".to_vec();
        b13.extend(1u32.to_le_bytes());
        b13.extend((text.len() as u32).to_le_bytes());
        b13.extend((new_off as u32).to_le_bytes());
        b13.extend(text);
        b13.resize(new_off, 0);
        b13.extend(data);
        let mut s13 = Session::load(&b13, &receipt(&b13, API_13)).unwrap();
        let mut a12: J = serde_json::from_slice(&s12.predict_json(&rows, None).unwrap()).unwrap();
        let mut a13: J = serde_json::from_slice(&s13.predict_json(&rows, None).unwrap()).unwrap();
        assert_eq!((a12["runtime_api"].take(), a13["runtime_api"].take()), (json!(API_12), json!(API_13)));
        a12["serving_contract"].take();
        a13["serving_contract"].take();
        assert_eq!(a12, a13, "{name}");
    }
}

/// Packs a 2-tree `tfp-leaf-trees/1` section over column index `col_a` (`a`, numeric) and `col_b` (`b`, numeric):
/// - Tree 0 (output 0, 2 leaves): if `a <= 10.0` (missing_rule=NaN, default_left=true) -> leaf 1.5, else -> leaf -0.5.
/// - Tree 1 (output 0, 2 leaves): if `b <= 5.0` (missing_rule=Zero, default_left=false) -> leaf 2.0, else -> leaf 4.0.
/// Bias = [0.25], blend = {"rule": "mean_shift", "weight": 0.4}.
fn make_leaf_trees_section(col_a: usize, col_b: usize) -> (J, BTreeMap<String, Array>) {
    let pack_node = |inp: u32, thr: u32, mt: u32, dl: u32, rl: u32, cl: u32| -> i32 {
        (inp | (thr << 10) | (mt << 18) | (dl << 20) | (rl << 21) | (cl << 22)) as i32
    };
    let n0 = pack_node(0, 0, 2, 1, 1, 0); // input 0 (a), thr 0 (10.0), missing=NaN(2), default_left=1, right_is_leaf=1, cl=0
    let n1 = pack_node(1, 0, 1, 0, 1, 0); // input 1 (b), thr 0 (5.0), missing=Zero(1), default_left=0, right_is_leaf=1, cl=0

    let mut nodes = vec![0i32; 1024];
    nodes[0] = n0;
    nodes[1] = n1;
    let mut leaves = vec![0.0f32; 1024];
    leaves[0] = 1.5;
    leaves[1] = -0.5;
    leaves[2] = 2.0;
    leaves[3] = 4.0;
    let mut doubles = vec![0i32; 1024];
    for (i, v) in [10.0f64, 5.0f64].into_iter().enumerate() {
        let bits = v.to_bits();
        doubles[2 * i] = (bits & 0xFFFF_FFFF) as u32 as i32;
        doubles[2 * i + 1] = (bits >> 32) as u32 as i32;
    }

    let mut arrays = BTreeMap::new();
    arrays.insert("leaf.trees".into(), Array { shape: vec![2, 2], data: ArrayData::I32(vec![0, 2, 0, 2]) });
    arrays.insert("leaf.nodes".into(), Array { shape: vec![1, 1024], data: ArrayData::I32(nodes) });
    arrays.insert("leaf.leaves".into(), Array { shape: vec![1, 1024], data: ArrayData::F32(leaves) });
    arrays.insert("leaf.doubles".into(), Array { shape: vec![1, 1024], data: ArrayData::I32(doubles) });

    let section = json!({
        "spec": "tfp-leaf-trees/1",
        "task": "regression",
        "outputs": 1,
        "blend": {"rule": "mean_shift", "weight": 0.4},
        "bias": [0.25],
        "trees": 2,
        "doubles": 2,
        "inputs": [
            {"kind": "number", "column": col_a, "thresholds": 1, "at": 0},
            {"kind": "number", "column": col_b, "thresholds": 1, "at": 1},
        ]
    });
    (section, arrays)
}

#[test]
fn serving4_runtime_013_fe_v2_and_leaf_trees_compose_cleanly() {
    // Base Bet-3 tfp-fe-v2 manifest: columns = [__b3ht_a (0), dt (1), a (2), b (3), ...],
    // so raw `a` and `b` sit AFTER derived feature `__b3ht_a` and datetime `dt`.
    let (mut manifest, bytes_fe_only) = build_bet3_serving_model(API_13);
    let (lt_sec, lt_arrays) = make_leaf_trees_section(2, 3);
    manifest["leaf_trees"] = lt_sec;

    let mut arrays = identity_regression_arrays(16);
    arrays.extend(lt_arrays);
    let bytes = support::tfpb_synthetic::binary(&manifest, &arrays, false);

    let mut s = Session::load(&bytes, &receipt(&bytes, API_13)).unwrap();
    let mut s_fe = Session::load(&bytes_fe_only, &receipt(&bytes_fe_only, API_13)).unwrap();

    // Row 0: a=100 (>10 -> -0.5), b=0.0 (Zero rule, default_left=false -> 4.0) => tree = -0.5 + 4.0 + 0.25 = 3.75
    // Row 1: a=null (NaN rule, default_left=true -> 1.5), b=2.0 (<=5 -> 2.0)  => tree = 1.5 + 2.0 + 0.25 = 3.75
    // Row 2: a=5.0 (<=10 -> 1.5), b=8.0 (>5 -> 4.0)                           => tree = 1.5 + 4.0 + 0.25 = 5.75
    let rows = json!([
        {"dt": "2024-06-15", "a": 100.0, "b": 0.0, "c_only": 42.0},
        {"dt": "2024-06-16", "a": null, "b": 2.0, "c_only": 10.0},
        {"dt": "2024-06-17", "a": 5.0, "b": 8.0, "c_only": 42.0},
    ]);
    let rows_bytes = serde_json::to_vec(&rows).unwrap();
    let out_json: J = serde_json::from_slice(&s.predict_json(&rows_bytes, None).unwrap()).unwrap();
    let out_fe: J = serde_json::from_slice(&s_fe.predict_json(&rows_bytes, None).unwrap()).unwrap();

    let pkt = packet(&rows, &json!(["dt", "a", "b", "c_only"]));
    let out_cols: J = serde_json::from_slice(&s.predict_columns(&pkt, None).unwrap()).unwrap();
    let wire = serde_json::to_vec(&json!({"records": rows})).unwrap();
    let (req_out, nrows) = s.predict_request(&wire, None, 0, None).unwrap().expect("handled by predict_request");
    assert_eq!(nrows, 3);
    let out_req: J = serde_json::from_slice(&req_out).unwrap();
    let arr_bytes = s.predict_arrays(&pkt, None).unwrap();
    assert_eq!(&arr_bytes[..4], b"TPA1");
    let mut forked = s.fork();
    let out_fork: J = serde_json::from_slice(&forked.predict_json(&rows_bytes, None).unwrap()).unwrap();
    assert_eq!(out_json, out_cols);
    assert_eq!(out_json, out_req);
    assert_eq!(out_json, out_fork);

    // Verify exact blend: mean = 0.4 * nn_mean + 0.6 * tree_out, and bit-exact match with tfp_rt::Model!
    let expected_tree = [3.75f64, 3.75f64, 5.75f64];
    let mut native = Model::from_bytes(&bytes, Mode::F32).unwrap();
    native.set_datetime_v1();
    let recs = Records {
        header: vec!["dt".into(), "a".into(), "b".into(), "c_only".into()],
        rows: vec![
            vec![Value::Str("2024-06-15".into()), Value::Num(100.0), Value::Num(0.0), Value::Num(42.0)],
            vec![Value::Str("2024-06-16".into()), Value::Missing, Value::Num(2.0), Value::Num(10.0)],
            vec![Value::Str("2024-06-17".into()), Value::Num(5.0), Value::Num(8.0), Value::Num(42.0)],
        ],
    };
    let native_out = native.predict(&recs, Threads::One).unwrap();
    for r in 0..3 {
        let nn = out_fe["predictions"][r]["mean"].as_f64().unwrap();
        let got = out_json["predictions"][r]["mean"].as_f64().unwrap();
        let want = 0.4 * nn + 0.6 * expected_tree[r];
        assert_eq!(got.to_bits(), native_out.mean[r].to_bits(), "row {r} sdk vs native");
        assert!((got - want).abs() <= 1e-12, "row {r}: got {got} want {want} (nn={nn})");
    }

    // Combined derived_features + leaf_trees must be refused under 0.11 and 0.12 (needs 0.13)
    for old_api in ["tfp-runtime-0.11", API_12] {
        let mut m_old = manifest.clone();
        m_old["serving"]["runtime_api"] = json!(old_api);
        let b_old = support::tfpb_synthetic::binary(&m_old, &arrays, false);
        let err = Session::load(&b_old, &receipt(&b_old, old_api)).err().expect("must refuse");
        assert_eq!(err.0, NEEDS_13, "api={old_api}");
    }

    // leaf_trees + linear_base together must be refused
    let mut m_both = manifest.clone();
    m_both["linear_base"] = json!({"spec": "tfp-linear-base/1", "task": "regression", "weights": [1.0], "fill": [0.0], "bias": 0.0});
    let mut a_both = arrays.clone();
    a_both.insert("rate.base.columns".into(), Array { shape: vec![1], data: ArrayData::I32(vec![2]) });
    let b_both = support::tfpb_synthetic::binary(&m_both, &a_both, false);
    let err = Session::load(&b_both, &receipt(&b_both, API_13)).err().expect("must refuse leaf_trees + linear_base");
    assert!(err.0.contains("not both"), "unexpected error: {}", err.0);
}

#[test]
fn runtime_013_reads_all_sections_011_including_leaf_trees_identically() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../conformance/tfp-sections-011");
    let index: J = serde_json::from_slice(&std::fs::read(root.join("index.json")).unwrap()).unwrap();
    let cases = index["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 6);
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let bytes = std::fs::read(root.join(name).join("model.tfpb")).unwrap();
        let rows = std::fs::read(root.join(name).join("rows.json")).unwrap();
        let mut s11 = Session::load(&bytes, &receipt(&bytes, "tfp-runtime-0.11")).unwrap();
        let len = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
        let off = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        let mut h: J = serde_json::from_slice(&bytes[16..16 + len]).unwrap();
        let data = &bytes[off..];
        h["manifest"]["serving"]["runtime_api"] = json!(API_13);
        h["data_crc32"] = json!(tfp_rt::format::crc32(data));
        let text = serde_json::to_vec(&h).unwrap();
        let new_off = (16 + text.len()).div_ceil(64) * 64;
        let mut b13 = b"TFPB".to_vec();
        b13.extend(1u32.to_le_bytes());
        b13.extend((text.len() as u32).to_le_bytes());
        b13.extend((new_off as u32).to_le_bytes());
        b13.extend(text);
        b13.resize(new_off, 0);
        b13.extend(data);
        let mut s13 = Session::load(&b13, &receipt(&b13, API_13)).unwrap();
        let mut a11: J = serde_json::from_slice(&s11.predict_json(&rows, None).unwrap()).unwrap();
        let mut a13: J = serde_json::from_slice(&s13.predict_json(&rows, None).unwrap()).unwrap();
        assert_eq!((a11["runtime_api"].take(), a13["runtime_api"].take()), (json!("tfp-runtime-0.11"), json!(API_13)));
        a11["serving_contract"].take();
        a13["serving_contract"].take();
        assert_eq!(a11, a13, "{name}");
    }
}
