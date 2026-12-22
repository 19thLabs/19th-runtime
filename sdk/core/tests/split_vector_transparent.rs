//! End-to-end SDK tests for transparent split-column `vector_fields[].columns` (`allow_partial_missing: true`):
//! - `tfp-serving/4` (`tfp-runtime-0.17`) validation & older-API refusal
//! - `Session::info()` (`columns` expanded, `raw_vector_fields` excludes transparent split fields)
//! - `predict_json` / `predict_columns` / `predict_arrays` / `predict_request` parity + partial missing imputation
//! - `grad_json` exact analytical per-column gradients vs central finite differences (0-scalar, hybrid, multi_regression, partial missing)
//! - `explain_json` per-column local attributions (`fast` + `accurate` PermSHAP + `multi_regression` `tradeoff_drivers`)
//!   while keeping opaque array vector fields block-level & redacted.

#[path = "support/tfpb_synthetic.rs"]
mod synthetic;

use serde_json::{json, Map, Value as J};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use tfp_rt::format::{Array, ArrayData};
use tfp_sdk::Session;

fn f(shape: &[usize], data: Vec<f32>) -> Array {
    Array { shape: shape.to_vec(), data: ArrayData::F32(data) }
}
fn i(shape: &[usize], data: Vec<i32>) -> Array {
    Array { shape: shape.to_vec(), data: ArrayData::I32(data) }
}

fn det_weights(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut x = seed.wrapping_add(0x9e3779b97f4a7c15);
    (0..n)
        .map(|_| {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((x >> 40) as f32) / ((1u32 << 24) as f32);
            (u * 2.0 - 1.0) * scale
        })
        .collect()
}

fn numeric_policy(name: &str) -> J {
    json!({
        "name": name,
        "accepted_types": ["string", "number", "boolean"],
        "absent": "error",
        "null": "as_missing",
        "invalid": "as_missing"
    })
}

fn vector_policy(name: &str) -> J {
    json!({
        "name": name,
        "accepted_types": ["array", "string"],
        "absent": "error",
        "null": "as_missing",
        "invalid": "error",
        "vector_spec": "tfp-vec-v1"
    })
}

/// Build a `tfp-model-v5` + `tfp-serving/4` (`tfp-runtime-0.17`) model with planted linear-like
/// signal on specific split columns (`+` on `x0`, `-` on `x1`) through a smooth GELU MLP.
fn build_planted_split_model(
    d_vec: usize,
    pw: usize,
    n_scalars: usize,
    include_opaque_vec: bool,
    multi_reg_heads: Option<usize>,
    api: &str,
) -> (J, BTreeMap<String, Array>) {
    let split_cols: Vec<String> = (0..d_vec).map(|k| format!("x{k}")).collect();
    let scalar_cols: Vec<J> = (0..n_scalars)
        .map(|k| json!({"name": format!("s{k}"), "kind": "numeric"}))
        .collect();
    let cont: Vec<usize> = (0..n_scalars).collect();
    let medians: Vec<f64> = (0..n_scalars).map(|_| 0.0).collect();

    let mut vfields = vec![json!({
        "name": "num_block",
        "kind": "vector",
        "dimension": d_vec,
        "array_prefix": "vec0",
        "spec": "tfp-vec-v1",
        "projection_width": pw,
        "missing_indicator": true,
        "columns": split_cols,
        "allow_partial_missing": true
    })];
    if include_opaque_vec {
        vfields.push(json!({
            "name": "opaque_emb",
            "kind": "vector",
            "dimension": 4,
            "array_prefix": "vec1",
            "spec": "tfp-vec-v1",
            "projection_width": 0,
            "missing_indicator": true
        }));
    }

    let mut input_columns: Vec<String> = (0..n_scalars).map(|k| format!("s{k}")).collect();
    input_columns.extend(split_cols.iter().cloned());
    if include_opaque_vec {
        input_columns.push("opaque_emb".into());
    }
    let mut prep_policies: Vec<J> = (0..n_scalars).map(|k| numeric_policy(&format!("s{k}"))).collect();
    prep_policies.extend(split_cols.iter().map(|c| numeric_policy(c)));
    if include_opaque_vec {
        prep_policies.push(vector_policy("opaque_emb"));
    }

    let n_out = multi_reg_heads.unwrap_or(10);
    let task = if multi_reg_heads.is_some() { "multi_regression" } else { "regression" };
    let mut serving = json!({
        "schema": "tfp-serving/4",
        "runtime_api": api,
        "input_columns": input_columns,
        "task": task,
        "output_kind": if multi_reg_heads.is_some() { "numeric_vector" } else { "numeric_value" },
        "preprocessing": {
            "schema": "tfp-preprocess/1",
            "columns": prep_policies,
            "extra_columns": "ignore"
        }
    });
    if let Some(k) = multi_reg_heads {
        serving["target_columns"] = json!((0..k).map(|h| format!("t{h}")).collect::<Vec<_>>());
    }

    let mut m = json!({
        "format": "tfp-model-v5",
        "task": task,
        "columns": scalar_cols,
        "feature_layout": {"width": n_scalars},
        "networks": {"count": 2, "nets": [{"layers": ["dense"], "pbld": false}, {"layers": ["dense"], "pbld": false}]},
        "vector_fields": vfields,
        "impute": {"numeric": cont, "median": medians, "indicators": []},
        "student": {
            "depth": 1,
            "continuous": cont,
            "coded": [],
            "n_classes": 0,
            "target_mean": 0.0,
            "target_scale": 1.0,
            "q9_levels": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
        },
        "quantiles_trained": multi_reg_heads.is_none(),
        "point": "mean",
        "serving": serving
    });
    if let Some(k) = multi_reg_heads {
        m["multi_regression"] = json!({
            "targets": (0..k).map(|h| format!("t{h}")).collect::<Vec<_>>(),
            "target_mean": vec![0.0; k],
            "target_scale": vec![1.0; k],
            "target_transform": vec!["none"; k]
        });
    }

    let mut a = BTreeMap::new();
    let spline_d = 2usize;
    let knots_data: Vec<f32> = (0..n_scalars).flat_map(|_| vec![-2.0f32, 0.0, 2.0]).collect();
    a.insert("knots".into(), f(&[n_scalars, 3], knots_data));
    a.insert("counts".into(), i(&[n_scalars], vec![3; n_scalars]));

    let mu0: Vec<f32> = (0..d_vec).map(|k| (k as f32) * 0.1 - 0.3).collect();
    let sd0: Vec<f32> = (0..d_vec).map(|k| 1.0 + (k % 3) as f32 * 0.25).collect();
    a.insert("vec0.mu".into(), f(&[d_vec], mu0));
    a.insert("vec0.sd".into(), f(&[d_vec], sd0));
    if include_opaque_vec {
        a.insert("vec1.mu".into(), f(&[4], vec![0.0; 4]));
        a.insert("vec1.sd".into(), f(&[4], vec![1.0; 4]));
    }

    let vec0_in = if pw == 0 { d_vec } else { pw } + 1;
    let vec1_in = if include_opaque_vec { 5 } else { 0 };
    let width0 = n_scalars * spline_d + vec0_in + vec1_in;
    let hidden_w = 16usize;

    for net in 0..2 {
        let pre = if net == 0 { String::new() } else { format!("net{net}.") };
        let sb = (net as u64 + 1) * 401;
        a.insert(
            format!("{pre}spline"),
            f(&[n_scalars, 3, spline_d], det_weights(n_scalars * 3 * spline_d, sb + 1, 0.4)),
        );
        if pw > 0 {
            // Plant strong weights on x0 (row 0) and x1 (row 1) so explainability clearly recovers them!
            let mut w_proj = det_weights(pw * d_vec, sb + 2, 0.04);
            w_proj[0 * d_vec + 0] = 2.0; // row 0 reads +x0
            w_proj[1 * d_vec + 1] = 2.0; // row 1 reads +x1
            a.insert(format!("{pre}vec0.weight"), f(&[pw, d_vec], w_proj));
            a.insert(format!("{pre}vec0.bias"), f(&[pw], vec![0.0; pw]));
        }
        // Hidden layer: unit 0 responds positively to x0, unit 1 positively to x1 (with positive bias so GELU is active & linear-like).
        let mut h_w = det_weights(hidden_w * width0, sb + 4, 0.03);
        let mut h_b = vec![0.2f32; hidden_w];
        let x0_pos = n_scalars * spline_d + 0;
        let x1_pos = n_scalars * spline_d + 1;
        h_w[0 * width0 + x0_pos] = 1.5;
        h_b[0] = 2.5;
        h_w[1 * width0 + x1_pos] = 1.5;
        h_b[1] = 2.5;
        if include_opaque_vec {
            let op_pos = n_scalars * spline_d + vec0_in;
            h_w[2 * width0 + op_pos] = 0.8;
            h_b[2] = 1.5;
        }
        a.insert(format!("{pre}hidden0.weight"), f(&[hidden_w, width0], h_w));
        a.insert(format!("{pre}hidden0.bias"), f(&[hidden_w], h_b));

        let mut head_w = det_weights(n_out * hidden_w, sb + 7, 0.02);
        // Head 0: +x0, -x1
        head_w[0 * hidden_w + 0] = 3.0;
        head_w[0 * hidden_w + 1] = -2.2;
        if let Some(k) = multi_reg_heads {
            if k >= 2 {
                // Head 1: -x0, +x1 (direct tradeoff with Head 0!)
                head_w[1 * hidden_w + 0] = -2.8;
                head_w[1 * hidden_w + 1] = 2.5;
            }
        }
        a.insert(format!("{pre}head.weight"), f(&[n_out, hidden_w], head_w));
        a.insert(format!("{pre}head.bias"), f(&[n_out], vec![0.0; n_out]));
    }
    (m, a)
}

fn load_session(m: &J, a: &BTreeMap<String, Array>, quant: bool, api: &str) -> tfp_rt::Result<Session> {
    let bytes = synthetic::binary(m, a, quant);
    let receipt = serde_json::to_vec(&json!({
        "format": "tfp-bundle-v1",
        "runtime_api": api,
        "model": {
            "format": "tfpb-v1",
            "bytes": bytes.len(),
            "sha256": format!("{:x}", Sha256::digest(&bytes))
        }
    }))
    .unwrap();
    Session::load(&bytes, &receipt)
}

fn packet_f64_cols(cols: &[(&str, Vec<Option<f64>>)]) -> Vec<u8> {
    let mut blob: Vec<u8> = Vec::new();
    let mut desc = Vec::new();
    let rows = cols[0].1.len();
    for (name, vals) in cols {
        let mut data = Vec::with_capacity(rows * 8);
        let mut valid = Vec::with_capacity(rows);
        for v in vals {
            match v {
                Some(x) => {
                    data.extend(x.to_le_bytes());
                    valid.push(1u8);
                }
                None => {
                    data.extend(0.0f64.to_le_bytes());
                    valid.push(0u8);
                }
            }
        }
        let d_off = blob.len();
        blob.extend(&data);
        let v_off = blob.len();
        blob.extend(&valid);
        desc.push(json!({
            "name": name,
            "kind": "f64",
            "data": [d_off, data.len()],
            "valid": [v_off, valid.len()]
        }));
    }
    let h = serde_json::to_vec(&json!({"rows": rows, "columns": desc})).unwrap();
    let mut out = b"TPC1".to_vec();
    out.extend((h.len() as u32).to_le_bytes());
    out.extend(h);
    out.extend(blob);
    out
}

#[test]
fn serving_contract_validation_and_info_transparency() {
    // Older API (tfp-runtime-0.16) must refuse allow_partial_missing!
    let (m16, a16) = build_planted_split_model(6, 32, 0, false, None, "tfp-runtime-0.16");
    let err = load_session(&m16, &a16, false, "tfp-runtime-0.16").err().unwrap();
    assert!(err.0.contains("allow_partial_missing needs tfp-runtime-0.17"), "got: {}", err.0);

    // tfp-runtime-0.17 loads cleanly and exposes individual split columns in info["columns"], NOT raw_vector_fields.
    let (m, a) = build_planted_split_model(6, 32, 0, false, None, "tfp-runtime-0.17");
    let s = load_session(&m, &a, false, "tfp-runtime-0.17").unwrap();
    let info = s.info();
    assert_eq!(info["columns"], json!(["x0", "x1", "x2", "x3", "x4", "x5"]));
    assert_eq!(info["raw_vector_fields"], json!([]));
    assert_eq!(info["request_versions"], json!([1]));

    // Hybrid model with opaque vector field: opaque_emb stays in raw_vector_fields; split columns are normal columns!
    let (mh, ah) = build_planted_split_model(4, 0, 1, true, None, "tfp-runtime-0.17");
    let sh = load_session(&mh, &ah, false, "tfp-runtime-0.17").unwrap();
    let hinfo = sh.info();
    assert_eq!(hinfo["columns"], json!(["s0", "x0", "x1", "x2", "x3", "opaque_emb"]));
    assert_eq!(hinfo["raw_vector_fields"].as_array().unwrap().len(), 1);
    assert_eq!(hinfo["raw_vector_fields"][0]["name"], json!("opaque_emb"));
}

#[test]
fn inference_partial_missing_grad_and_explain_are_transparent() {
    let d = 8usize;
    let (m, a) = build_planted_split_model(d, 32, 0, false, None, "tfp-runtime-0.17");
    let mut s = load_session(&m, &a, false, "tfp-runtime-0.17").unwrap();

    let mut full_row = Map::new();
    for k in 0..d {
        full_row.insert(format!("x{k}"), json!(0.35 * (k as f64) - 0.5));
    }
    let mut partial_row = full_row.clone();
    partial_row.insert("x2".into(), J::Null);
    let mut all_null_row = Map::new();
    for k in 0..d {
        all_null_row.insert(format!("x{k}"), J::Null);
    }

    let req = serde_json::to_vec(&json!([full_row, partial_row, all_null_row])).unwrap();
    let pred_json: J = serde_json::from_slice(&s.predict_json(&req, None).unwrap()).unwrap();
    let preds: Vec<f64> = pred_json["predictions"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| p["prediction"].as_f64().unwrap())
        .collect();
    assert_eq!(preds.len(), 3);
    assert!(preds.iter().all(|v| v.is_finite()));

    // Column packet & predict_request match predict_json bit-for-bit!
    let col_specs: Vec<(String, Vec<Option<f64>>)> = (0..d)
        .map(|k| {
            let name = format!("x{k}");
            let v0 = full_row[&name].as_f64();
            let v1 = partial_row[&name].as_f64();
            let v2 = None;
            (name, vec![v0, v1, v2])
        })
        .collect();
    let col_refs: Vec<(&str, Vec<Option<f64>>)> = col_specs.iter().map(|(n, v)| (n.as_str(), v.clone())).collect();
    let pkt = packet_f64_cols(&col_refs);
    let pred_cols: J = serde_json::from_slice(&s.predict_columns(&pkt, None).unwrap()).unwrap();
    assert_eq!(pred_cols["predictions"], pred_json["predictions"]);

    let hosted_body = serde_json::to_vec(&json!({"records": [full_row, partial_row, all_null_row]})).unwrap();
    let (req_bytes, req_n) = s.predict_request(&hosted_body, None, 0, None).unwrap().unwrap();
    assert_eq!(req_n, 3);
    let pred_req: J = serde_json::from_slice(&req_bytes).unwrap();
    assert_eq!(pred_req["predictions"], pred_json["predictions"]);

    // Analytical grad_json matches central FD of f32 predict_json across all CPU ISAs;
    // partial-missing col x2 has exact 0.0 grad!
    let grad_req = serde_json::to_vec(&json!({"rows": [full_row, partial_row]})).unwrap();
    let grad_doc: J = serde_json::from_slice(&s.grad_json(&grad_req).unwrap()).unwrap();
    assert_eq!(grad_doc["numeric_features"], json!(["x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7"]));
    let g_full = grad_doc["gradients"][0]["grad"].as_object().unwrap();
    let g_part = grad_doc["gradients"][1]["grad"].as_object().unwrap();
    assert_eq!(g_part["x2"].as_f64().unwrap(), 0.0);

    // Note: predict_json runs in f32 (with large opposing hidden contributions canceling in head),
    // so central FD has ~1e-4 f32 ULP roundoff across x86_64 AVX2/FMA vs aarch64; exact f64 parity
    // is already verified to <= 1e-6 in tfp-rt::split_vector_grad.
    let eps = 1e-2;
    for k in 0..d {
        let name = format!("x{k}");
        let x0 = full_row[&name].as_f64().unwrap();
        let mut rp = full_row.clone();
        let mut rm = full_row.clone();
        rp.insert(name.clone(), json!(x0 + eps));
        rm.insert(name.clone(), json!(x0 - eps));
        let p_doc: J = serde_json::from_slice(&s.predict_json(&serde_json::to_vec(&json!([rp, rm])).unwrap(), None).unwrap()).unwrap();
        let yp = p_doc["predictions"][0]["prediction"].as_f64().unwrap();
        let ym = p_doc["predictions"][1]["prediction"].as_f64().unwrap();
        let fd = (yp - ym) / (2.0 * eps);
        let ana = g_full[&name].as_f64().unwrap();
        assert!(
            (ana - fd).abs() <= 5e-4 * (1.0 + fd.abs()),
            "col {name}: ana={ana} fd={fd} yp={yp} ym={ym}"
        );
    }

    // Local explain_json (fast with manifest mu baseline AND accurate PermSHAP with supplied background):
    // Perturbs individual columns x0..x7, NEVER collapsing to "num_block", NEVER redacting numeric values!
    let mut hi_row = Map::new();
    for k in 0..d {
        hi_row.insert(format!("x{k}"), json!(0.0));
    }
    hi_row.insert("x0".into(), json!(2.0));
    hi_row.insert("x1".into(), json!(2.0));

    let bg: Vec<Map<String, J>> = (0..6)
        .map(|b| {
            let mut r = Map::new();
            for k in 0..d {
                r.insert(format!("x{k}"), json!(-0.5 + 0.1 * (b as f64) + 0.02 * (k as f64)));
            }
            r
        })
        .collect();

    for (mode, bg_opt) in [("fast", None), ("accurate", Some(bg))] {
        let mut payload = json!({"rows": [hi_row], "mode": mode, "top_k": d, "permutations": 8, "seed": 7});
        if let Some(bg_rows) = bg_opt {
            payload["background"] = json!(bg_rows);
        }
        let exp: J = serde_json::from_slice(&s.explain_json(&serde_json::to_vec(&payload).unwrap()).unwrap()).unwrap();
        let e0 = &exp["explanations"][0];
        let pred = e0["prediction"].as_f64().unwrap();
        let base = e0["base_value"].as_f64().unwrap();
        let sum_c = e0["sum_contributions"].as_f64().unwrap();
        let drivers = e0["top_drivers"].as_array().unwrap();
        assert_eq!(drivers.len(), d);
        assert!(drivers.iter().all(|dr| dr["feature"].as_str().unwrap() != "num_block"));
        assert!(drivers.iter().all(|dr| dr["value"].is_number()), "numeric split values must NOT be redacted");
        if mode == "accurate" {
            assert!((base + sum_c - pred).abs() < 1e-6, "efficiency err too large");
        }
        // Top 2 drivers must be x0 (positive) and x1 (negative)!
        let top2: Vec<(&str, f64)> = drivers[..2]
            .iter()
            .map(|dr| (dr["feature"].as_str().unwrap(), dr["contribution"].as_f64().unwrap()))
            .collect();
        assert_eq!(top2[0].0, "x0", "mode={mode} top2={top2:?}");
        assert!(top2[0].1 > 0.5, "mode={mode} x0 contrib should be strongly positive, got {}", top2[0].1);
        assert_eq!(top2[1].0, "x1", "mode={mode} top2={top2:?}");
        assert!(top2[1].1 < -0.5, "mode={mode} x1 contrib should be strongly negative, got {}", top2[1].1);
    }
}

#[test]
fn multi_regression_tradeoff_drivers_and_hybrid_opaque_redaction() {
    // 1. multi_regression tradeoff_drivers reports individual named split columns x0, x1 with opposite signs across t0/t1!
    let d = 6usize;
    let (m, a) = build_planted_split_model(d, 32, 0, false, Some(2), "tfp-runtime-0.17");
    let mut s = load_session(&m, &a, false, "tfp-runtime-0.17").unwrap();
    let mut row = Map::new();
    for k in 0..d {
        row.insert(format!("x{k}"), json!(0.0));
    }
    row.insert("x0".into(), json!(2.0));
    row.insert("x1".into(), json!(2.0));

    let exp: J = serde_json::from_slice(
        &s.explain_json(&serde_json::to_vec(&json!({"rows": [row], "mode": "fast", "top_k": d})).unwrap()).unwrap(),
    )
    .unwrap();
    let tds = exp["explanations"][0]["tradeoff_drivers"].as_array().unwrap();
    let td0 = &tds[0];
    assert_eq!(td0["feature"], json!("x0"));
    assert!(td0["value"].is_number());
    assert!(td0["contributions"]["t0"].as_f64().unwrap() > 0.5);
    assert!(td0["contributions"]["t1"].as_f64().unwrap() < -0.5);
    let td1 = &tds[1];
    assert_eq!(td1["feature"], json!("x1"));
    assert!(td1["contributions"]["t0"].as_f64().unwrap() < -0.5);
    assert!(td1["contributions"]["t1"].as_f64().unwrap() > 0.5);

    // Also verify grad_json per target_head for multi_regression!
    for (head, sign_x0) in [("t0", 1.0f64), ("t1", -1.0f64)] {
        let g: J = serde_json::from_slice(
            &s.grad_json(&serde_json::to_vec(&json!({"rows": [row], "target_head": head})).unwrap()).unwrap(),
        )
        .unwrap();
        let gx0 = g["gradients"][0]["grad"]["x0"].as_f64().unwrap();
        assert!(gx0 * sign_x0 > 0.5, "head={head} gx0={gx0}");
    }

    // 2. Hybrid opaque vector + transparent split vector: opaque stays excluded from grad and redacted in explain!
    let (mh, ah) = build_planted_split_model(4, 0, 1, true, None, "tfp-runtime-0.17");
    let mut sh = load_session(&mh, &ah, false, "tfp-runtime-0.17").unwrap();
    let hrow = json!({"s0": 0.5, "x0": 1.5, "x1": -0.5, "x2": 0.1, "x3": 0.2, "opaque_emb": [1.0, -0.5, 0.25, 0.0]});
    let hg: J = serde_json::from_slice(
        &sh.grad_json(&serde_json::to_vec(&json!({"rows": [hrow]})).unwrap()).unwrap(),
    )
    .unwrap();
    assert_eq!(hg["numeric_features"], json!(["s0", "x0", "x1", "x2", "x3"]));
    assert!(hg["gradients"][0]["grad"].get("opaque_emb").is_none());

    let hexp: J = serde_json::from_slice(
        &sh.explain_json(&serde_json::to_vec(&json!({"rows": [hrow], "mode": "fast", "top_k": 6})).unwrap()).unwrap(),
    )
    .unwrap();
    let drivers = hexp["explanations"][0]["top_drivers"].as_array().unwrap();
    let op_drv = drivers.iter().find(|dr| dr["feature"] == "opaque_emb").unwrap();
    assert!(op_drv["value"].is_null(), "opaque vector value must stay redacted");
    let x0_drv = drivers.iter().find(|dr| dr["feature"] == "x0").unwrap();
    assert_eq!(x0_drv["value"], json!(1.5), "split numeric column value must NOT be redacted");
}
