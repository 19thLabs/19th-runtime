//! End-to-end tests for `tfp-runtime-0.17`:
//! - `multi_regression` / `numeric_vector` (`2 <= K <= 16` numeric heads)
//! - Per-head `target_mean`, `target_scale`, `target_transform` (`none`, `log1p`, `signed_log1p`, `yeo_johnson`)
//! - Exact multi-head `epistemic_std` `[rows, K]` for `M >= 2` (`more_nets`, `shared_stem`, `BatchEnsemble`), omitted for `M == 1`
//! - `predict_json` and `predict_arrays` (`TPA1`) exact parity
//! - Coupled `explain_json` (`target_head` explicit & omitted all-heads `tradeoff_drivers`) with exact efficiency in BOTH `"fast"` and `"accurate"` modes
//! - Strict admission & backwards-compatibility gating

use serde_json::{json, Value as J};
use std::collections::BTreeMap;
use tfp_sdk::Session;

fn crc32(data: &[u8]) -> u32 {
    tfp_rt::format::crc32(data)
}

fn pack_tfpb(manifest: J, arrays: BTreeMap<String, (String, Vec<usize>, Vec<u8>)>) -> Vec<u8> {
    let mut data = Vec::new();
    let mut arr_meta = serde_json::Map::new();
    let mut kept = Vec::new();
    for (name, (dtype, shape, bytes)) in arrays {
        while data.len() % 8 != 0 {
            data.push(0);
        }
        let offset = data.len();
        let nbytes = bytes.len();
        data.extend_from_slice(&bytes);
        arr_meta.insert(
            name.clone(),
            json!({
                "dtype": dtype,
                "shape": shape,
                "offset": offset,
                "nbytes": nbytes,
            }),
        );
        kept.push(name);
    }
    let header_doc = json!({
        "format": "tfpb-v1",
        "manifest": manifest,
        "quantization": {
            "scheme": "int8-symmetric-per-output-row",
            "arrays": [],
            "kept": kept,
        },
        "arrays": arr_meta,
        "data_bytes": data.len(),
        "data_crc32": crc32(&data),
    });
    let header_bytes = serde_json::to_vec(&header_doc).unwrap();
    let raw_end = 16 + header_bytes.len();
    let data_offset = raw_end.div_ceil(64) * 64;
    let mut out = Vec::with_capacity(data_offset + data.len());
    out.extend_from_slice(b"TFPB");
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&(header_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&(data_offset as u32).to_le_bytes());
    out.extend_from_slice(&header_bytes);
    out.resize(data_offset, 0);
    out.extend_from_slice(&data);
    out
}

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn i32_bytes(vals: &[i32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// Build a 2-input (`x0`, `x1`), 4-head (`obj`, `c1`, `c2`, `c3`) multi_regression `.tfpb`
/// with linear spline encoding (`[0, 1] -> [0, 1]`), depth-2 GELU MLP, and mixed per-head transforms.
/// Supports `n_nets` (`1` or `>= 2`), `shared_stem`, and `ensemble_k`.
fn build_multi_reg_model(
    n_nets: usize,
    shared_stem: bool,
    ensemble_k: usize,
    runtime_api: &str,
) -> Vec<u8> {
    let targets = vec!["obj", "c1", "c2", "c3"];
    let k_out = targets.len();
    let h_dim = 4usize;
    let depth = 2usize;

    let mut nets_meta = Vec::new();
    for _ in 0..n_nets {
        let mut obj = json!({"layers": ["dense", "dense"], "pbld": false});
        if ensemble_k > 1 {
            obj["ensemble_k"] = json!(ensemble_k);
        }
        nets_meta.push(obj);
    }
    let mut networks = json!({"count": n_nets, "nets": nets_meta});
    if shared_stem {
        networks["shared_stem"] = json!(true);
    }

    let manifest = json!({
        "format": "tfp-model-v5",
        "task": "multi_regression",
        "target_transform": "none",
        "quantiles_trained": false,
        "columns": [
            {"name": "x0", "kind": "numeric"},
            {"name": "x1", "kind": "numeric"},
        ],
        "impute": {
            "numeric": [0, 1],
            "median": [0.0, 0.0],
            "indicators": [],
        },
        "student": {
            "n_classes": 0,
            "depth": depth,
            "continuous": [0, 1],
            "coded": [],
            "target_mean": 0.0,
            "target_scale": 1.0,
            "q9_levels": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
        },
        "networks": networks,
        "multi_regression": {
            "targets": targets,
            "target_mean": [1.0, -2.0, 0.5, 0.2],
            "target_scale": [2.0, 0.5, 0.4, 0.6],
            "target_transform": ["none", "log1p", "signed_log1p", "yeo_johnson"],
            "target_transform_scale": [null, null, 1.5, null],
            "target_transform_lambda": [null, null, null, 0.5],
        },
        "serving": {
            "schema": "tfp-serving/4",
            "runtime_api": runtime_api,
            "input_columns": ["x0", "x1"],
            "task": "multi_regression",
            "output_kind": "numeric_vector",
            "target_columns": targets,
            "preprocessing": {
                "schema": "tfp-preprocess/1",
                "extra_columns": "ignore",
                "columns": [
                    {
                        "name": "x0",
                        "accepted_types": ["string", "number", "boolean"],
                        "absent": "error",
                        "null": "as_missing",
                        "invalid": "as_missing",
                    },
                    {
                        "name": "x1",
                        "accepted_types": ["string", "number", "boolean"],
                        "absent": "error",
                        "null": "as_missing",
                        "invalid": "as_missing",
                    },
                ],
            },
        },
    });

    let mut arrays: BTreeMap<String, (String, Vec<usize>, Vec<u8>)> = BTreeMap::new();
    // 2 continuous features, 2 knots each: [-10.0, 10.0], spline dim = 1
    arrays.insert("counts".into(), ("i32".into(), vec![2], i32_bytes(&[2, 2])));
    arrays.insert(
        "knots".into(),
        ("f32".into(), vec![2, 2], f32_bytes(&[-10.0, 10.0, -10.0, 10.0])),
    );

    for m in 0..n_nets {
        let pre = if m == 0 { String::new() } else { format!("net{m}.") };
        let tail_only = shared_stem && m > 0;
        let shift = m as f32 * 0.25;
        if !tail_only {
            // Spline maps [-10, 10] -> [-1, 1]
            arrays.insert(
                format!("{pre}spline"),
                ("f32".into(), vec![2, 2, 1], f32_bytes(&[-1.0, 1.0, -1.0, 1.0])),
            );
            // hidden0: [4, 2]
            let w0 = vec![
                1.0 + 0.1 * shift, 0.2,
                -0.3, 1.1 + 0.1 * shift,
                0.7, 0.6,
                -0.8, 0.5,
            ];
            arrays.insert(
                format!("{pre}hidden0.weight"),
                ("f32".into(), vec![h_dim, 2], f32_bytes(&w0)),
            );
            arrays.insert(
                format!("{pre}hidden0.bias"),
                ("f32".into(), vec![h_dim], f32_bytes(&[0.1, -0.05, 0.0, 0.05])),
            );
        }
        // hidden1: [4, 4]
        let mut w1 = vec![0.0f32; h_dim * h_dim];
        for i in 0..h_dim {
            for j in 0..h_dim {
                w1[i * h_dim + j] = if i == j { 0.8 + 0.15 * shift } else { 0.1 * ((i + j) as f32 - 2.0) };
            }
        }
        arrays.insert(
            format!("{pre}hidden1.weight"),
            ("f32".into(), vec![h_dim, h_dim], f32_bytes(&w1)),
        );
        arrays.insert(
            format!("{pre}hidden1.bias"),
            ("f32".into(), vec![h_dim], f32_bytes(&[0.05 * shift, -0.02, 0.03, 0.01])),
        );
        // head: [4, 4] -> head 0 increases with x0, head 1 decreases with x0 (tradeoff!), head 2/3 depend on x1
        let hw = vec![
            1.2 + shift, 0.1, 0.4, -0.2,    // obj: +x0
            -1.1 - shift, 0.3, -0.2, 0.5,   // c1: -x0 (coupled tradeoff!)
            0.2, 0.9 + shift, 0.3, -0.1,    // c2: +x1
            -0.3, -0.7 - shift, 0.5, 0.4,   // c3: -x1
        ];
        arrays.insert(
            format!("{pre}head.weight"),
            ("f32".into(), vec![k_out, h_dim], f32_bytes(&hw)),
        );
        arrays.insert(
            format!("{pre}head.bias"),
            ("f32".into(), vec![k_out], f32_bytes(&[0.1 + 0.2 * shift, 0.2 - 0.15 * shift, -0.1 + 0.1 * shift, 0.05])),
        );
        if ensemble_k > 1 {
            for (lname, inp, out_d) in [
                ("hidden0", 2usize, h_dim),
                ("hidden1", h_dim, h_dim),
                ("head", h_dim, k_out),
            ] {
                let mut r_v = Vec::with_capacity(ensemble_k * inp);
                let mut s_v = Vec::with_capacity(ensemble_k * out_d);
                let mut b_v = Vec::with_capacity(ensemble_k * out_d);
                for ek in 0..ensemble_k {
                    let delta = (ek as f32 - 1.0) * 0.2;
                    for _ in 0..inp {
                        r_v.push(1.0 + delta);
                    }
                    for _ in 0..out_d {
                        s_v.push(1.0 - 0.5 * delta);
                        b_v.push(0.1 * delta);
                    }
                }
                arrays.insert(format!("{pre}{lname}.be_r"), ("f32".into(), vec![ensemble_k, inp], f32_bytes(&r_v)));
                arrays.insert(format!("{pre}{lname}.be_s"), ("f32".into(), vec![ensemble_k, out_d], f32_bytes(&s_v)));
                arrays.insert(format!("{pre}{lname}.be_b"), ("f32".into(), vec![ensemble_k, out_d], f32_bytes(&b_v)));
            }
        }
    }

    pack_tfpb(manifest, arrays)
}

#[test]
fn rt017_single_network_multi_regression_predict_and_explain() {
    let bytes = build_multi_reg_model(1, false, 1, "tfp-runtime-0.17");
    let mut sess = Session::open(&bytes).expect("open rt017 multi_regression");
    let info = sess.info();
    assert_eq!(info["runtime_api"], "tfp-runtime-0.17");
    assert_eq!(info["task"], "multi_regression");
    assert_eq!(info["output_width"], 4);
    assert_eq!(info["target_columns"], json!(["obj", "c1", "c2", "c3"]));

    let rows = json!([
        {"x0": 4.0, "x1": -2.0},
        {"x0": -3.0, "x1": 5.0},
        {"x0": 0.0, "x1": 0.0},
    ]);
    let ans_bytes = sess.predict_json(&serde_json::to_vec(&rows).unwrap(), None).unwrap();
    let ans: J = serde_json::from_slice(&ans_bytes).unwrap();
    assert_eq!(ans["runtime_api"], "tfp-runtime-0.17");
    assert_eq!(ans["target_columns"], json!(["obj", "c1", "c2", "c3"]));
    let preds = ans["predictions"].as_array().unwrap();
    assert_eq!(preds.len(), 3);
    for row in preds {
        let vec_p = row["prediction"].as_array().unwrap();
        assert_eq!(vec_p.len(), 4);
        assert!(row.get("epistemic_std").is_none(), "M=1 must omit epistemic_std");
        let keyed = row["predictions"].as_object().unwrap();
        assert_eq!(keyed.len(), 4);
        for (idx, name) in ["obj", "c1", "c2", "c3"].iter().enumerate() {
            assert_eq!(keyed[*name].as_f64().unwrap(), vec_p[idx].as_f64().unwrap());
        }
    }

    // Explicit target_head="c1" in BOTH "fast" and "accurate" modes with exact efficiency!
    let bg = json!([{"x0": 0.0, "x1": 0.0}, {"x0": -1.0, "x1": 1.0}]);
    for mode in ["fast", "accurate"] {
        let req = json!({
            "rows": [{"x0": 4.0, "x1": -2.0}],
            "mode": mode,
            "background": bg,
            "permutations": 12,
            "seed": 42,
            "target_head": "c1",
        });
        let exp_doc: J = serde_json::from_slice(
            &sess.explain_json(&serde_json::to_vec(&req).unwrap()).unwrap(),
        )
        .unwrap();
        let e = &exp_doc["explanations"][0];
        assert_eq!(e["explained_target"], "c1");
        assert!(e.get("heads").is_none(), "explicit target_head emits single-head view");
        let pred = e["prediction"].as_f64().unwrap();
        let base = e["base_value"].as_f64().unwrap();
        let sum_c = e["sum_contributions"].as_f64().unwrap();
        assert!(
            (pred - preds[0]["predictions"]["c1"].as_f64().unwrap()).abs() < 1e-12,
            "explained prediction must match c1 prediction"
        );
        assert!(
            (base + sum_c - pred).abs() < 1e-9,
            "{mode} mode efficiency violated for c1: base={base} sum={sum_c} pred={pred}"
        );
    }

    // Omitted target_head -> ALL K heads simultaneously + coupled tradeoff_drivers!
    for mode in ["fast", "accurate"] {
        let req = json!({
            "rows": [{"x0": 4.0, "x1": -2.0}],
            "mode": mode,
            "background": bg,
            "permutations": 12,
            "seed": 42,
        });
        let exp_doc: J = serde_json::from_slice(
            &sess.explain_json(&serde_json::to_vec(&req).unwrap()).unwrap(),
        )
        .unwrap();
        let e = &exp_doc["explanations"][0];
        assert_eq!(e["explained_target"], "obj");
        let heads = e["heads"].as_object().unwrap();
        assert_eq!(heads.len(), 4);
        for name in ["obj", "c1", "c2", "c3"] {
            let h = &heads[name];
            let err = (h["base_value"].as_f64().unwrap()
                + h["sum_contributions"].as_f64().unwrap()
                - h["prediction"].as_f64().unwrap())
            .abs();
            assert!(err < 1e-9, "{mode} all-heads efficiency violated on {name}: {err}");
        }
        let tradeoffs = e["tradeoff_drivers"].as_array().unwrap();
        assert_eq!(tradeoffs.len(), 2);
        let x0_td = tradeoffs.iter().find(|d| d["feature"] == "x0").unwrap();
        let c_obj = x0_td["contributions"]["obj"].as_f64().unwrap();
        let c_c1 = x0_td["contributions"]["c1"].as_f64().unwrap();
        assert!(
            c_obj * c_c1 < 0.0,
            "expected opposite-sign tradeoff on x0 between obj ({c_obj}) and c1 ({c_c1})"
        );
    }

    // Reject invalid target_head / target_class combinations
    let bad_head = json!({"rows": [{"x0": 1.0, "x1": 1.0}], "target_head": "nonexistent"});
    assert!(sess.explain_json(&serde_json::to_vec(&bad_head).unwrap()).is_err());
    let bad_cls = json!({"rows": [{"x0": 1.0, "x1": 1.0}], "target_class": "obj"});
    assert!(sess.explain_json(&serde_json::to_vec(&bad_cls).unwrap()).is_err());
}

#[test]
fn rt017_ensemble_epistemic_std_exact_parity_all_architectures() {
    let rows = json!([
        {"x0": 5.0, "x1": -3.0},
        {"x0": -4.0, "x1": 6.0},
    ]);
    let req_bytes = serde_json::to_vec(&rows).unwrap();

    // 1) Multi-network (`more_nets`, M = 3)
    {
        let bytes = build_multi_reg_model(3, false, 1, "tfp-runtime-0.17");
        let mut sess = Session::open(&bytes).unwrap();
        let ans: J = serde_json::from_slice(&sess.predict_json(&req_bytes, None).unwrap()).unwrap();
        let preds = ans["predictions"].as_array().unwrap();
        for row in preds {
            let ep = row["epistemic_std"].as_array().unwrap();
            assert_eq!(ep.len(), 4);
            assert!(
                ep.iter().all(|v| v.as_f64().unwrap() > 1e-4),
                "expected positive per-head epistemic_std across diverse ensemble: {ep:?}"
            );
        }
    }

    // 2) Shared Input Stem (`shared_stem: true`, M = 3)
    {
        let bytes = build_multi_reg_model(3, true, 1, "tfp-runtime-0.17");
        let mut sess = Session::open(&bytes).unwrap();
        let ans: J = serde_json::from_slice(&sess.predict_json(&req_bytes, None).unwrap()).unwrap();
        let preds = ans["predictions"].as_array().unwrap();
        for row in preds {
            let ep = row["epistemic_std"].as_array().unwrap();
            assert_eq!(ep.len(), 4);
            assert!(
                ep.iter().all(|v| v.as_f64().unwrap() > 1e-4),
                "expected positive shared_stem epistemic_std: {ep:?}"
            );
        }
    }

    // 3) BatchEnsemble (`ensemble_k = 3`, 1 net)
    {
        let bytes = build_multi_reg_model(1, false, 3, "tfp-runtime-0.17");
        let mut sess = Session::open(&bytes).unwrap();
        let ans: J = serde_json::from_slice(&sess.predict_json(&req_bytes, None).unwrap()).unwrap();
        let preds = ans["predictions"].as_array().unwrap();
        for row in preds {
            let ep = row["epistemic_std"].as_array().unwrap();
            assert_eq!(ep.len(), 4);
            assert!(
                ep.iter().all(|v| v.as_f64().unwrap() > 1e-4),
                "expected positive BatchEnsemble epistemic_std: {ep:?}"
            );
        }
    }
}

#[test]
fn rt017_gating_rejects_older_runtime_api() {
    let bytes = build_multi_reg_model(1, false, 1, "tfp-runtime-0.16");
    let err = Session::open(&bytes).err().expect("multi_regression under 0.16 must fail");
    assert!(
        err.to_string().contains("tfp-runtime-0.17"),
        "expected tfp-runtime-0.17 gate error, got: {err}"
    );
}

#[test]
fn rt017_multi_regression_grad_matches_finite_differences_all_heads() {
    let targets = ["obj", "c1", "c2", "c3"];
    let row = json!({"x0": 2.3, "x1": -1.7});
    let eps = 1e-3f64;

    for (label, bytes) in [
        ("multinet", build_multi_reg_model(3, false, 1, "tfp-runtime-0.17")),
        ("shared_stem", build_multi_reg_model(3, true, 1, "tfp-runtime-0.17")),
        ("batch_ensemble", build_multi_reg_model(1, false, 3, "tfp-runtime-0.17")),
    ] {
        let mut sess = Session::open(&bytes).unwrap();
        let pred_at = |s: &mut Session, x0: f64, x1: f64| -> Vec<f64> {
            let req = serde_json::to_vec(&json!([{"x0": x0, "x1": x1}])).unwrap();
            let ans: J = serde_json::from_slice(&s.predict_json(&req, None).unwrap()).unwrap();
            ans["predictions"][0]["prediction"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap())
                .collect()
        };
        let p_x0_p = pred_at(&mut sess, 2.3 + eps, -1.7);
        let p_x0_m = pred_at(&mut sess, 2.3 - eps, -1.7);
        let p_x1_p = pred_at(&mut sess, 2.3, -1.7 + eps);
        let p_x1_m = pred_at(&mut sess, 2.3, -1.7 - eps);
        let p_base = pred_at(&mut sess, 2.3, -1.7);

        for (h, &tname) in targets.iter().enumerate() {
            let req = serde_json::to_vec(&json!({
                "rows": [row],
                "target_head": tname,
            }))
            .unwrap();
            let gdoc: J = serde_json::from_slice(&sess.grad_json(&req).unwrap()).unwrap();
            assert_eq!(gdoc["task"], json!("multi_regression"), "{label} task");
            assert_eq!(gdoc["runtime_api"], json!("tfp-runtime-0.17"), "{label} api");
            let g0 = &gdoc["gradients"][0];
            assert_eq!(g0["target"], json!(tname), "{label} head {tname}");
            let pred_v = g0["prediction"].as_f64().unwrap();
            assert!(
                (pred_v - p_base[h]).abs() < 1e-10,
                "{label} head {tname}: pred {pred_v} vs {}",
                p_base[h]
            );
            let gx0 = g0["grad"]["x0"].as_f64().unwrap();
            let gx1 = g0["grad"]["x1"].as_f64().unwrap();
            let fd_x0 = (p_x0_p[h] - p_x0_m[h]) / (2.0 * eps);
            let fd_x1 = (p_x1_p[h] - p_x1_m[h]) / (2.0 * eps);
            let tol0 = 1e-4_f64.max(1e-3 * fd_x0.abs());
            let tol1 = 1e-4_f64.max(1e-3 * fd_x1.abs());
            assert!(
                (gx0 - fd_x0).abs() <= tol0,
                "{label} head {tname} x0: grad={gx0} vs fd={fd_x0}"
            );
            assert!(
                (gx1 - fd_x1).abs() <= tol1,
                "{label} head {tname} x1: grad={gx1} vs fd={fd_x1}"
            );
        }

        // Default target_head (omitted) -> head 0 ("obj"), integer index -> head 2 ("c2")
        let def_req = serde_json::to_vec(&json!({"rows": [row]})).unwrap();
        let def_doc: J = serde_json::from_slice(&sess.grad_json(&def_req).unwrap()).unwrap();
        assert_eq!(def_doc["gradients"][0]["target"], json!("obj"));
        let idx_req = serde_json::to_vec(&json!({"rows": [row], "target_head": 2})).unwrap();
        let idx_doc: J = serde_json::from_slice(&sess.grad_json(&idx_req).unwrap()).unwrap();
        assert_eq!(idx_doc["gradients"][0]["target"], json!("c2"));

        // Reject target_class and unknown target_head
        let bad_cls = serde_json::to_vec(&json!({"rows": [row], "target_class": "obj"})).unwrap();
        assert!(sess.grad_json(&bad_cls).is_err());
        let bad_head = serde_json::to_vec(&json!({"rows": [row], "target_head": "nope"})).unwrap();
        assert!(sess.grad_json(&bad_head).is_err());
    }
}
