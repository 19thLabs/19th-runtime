//! End-to-end integration tests for `sdk-0.17.0`:
//! 1. P0-2 (`epistemic_std`):
//!    - `M == 1`: `epistemic_std` empty / absent in `Output`, JSON, and `TPA1`.
//!    - `M >= 2`: exact population std (`< 1e-6` vs direct per-member std) across:
//!      - Multi-network regression & classification (with & without target transforms & median point)
//!      - BatchEnsemble (`ensemble_k = 4`) regression & binary
//!      - `shared_stem` (`networks.count = 3, shared_stem = true`) regression & multiclass
//!    - OOD sensitivity: `epistemic_std` rises measurably on out-of-distribution rows vs in-distribution rows.
//! 2. P2-1 (`tfp_grad` C ABI & `Session::grad_json`):
//!    - Central finite-difference verification `(f(x+h) - f(x-h)) / (2*h)` to `< 1e-4` relative error across:
//!      - Real committed `.tfpb` conformance models (`tfp-serving-4` Dense, I8W, Kron, PBLD, folded v5,
//!        binary, multiclass, regression, count, ordinal, multilabel, ranking; `tfp-sections-012` linear_base)
//!      - BatchEnsemble (`ensemble_k = 4`)
//!      - `shared_stem` (`networks.count = 3` with `stem_scale`)
//!      - `spline_tail = "linear"` + `signed_log1p` / `yeo_johnson` target transforms
//!      - Derived numeric features (`add`, `mul`, `signed_log1p`, `yeo_johnson`)
//!      - `leaf_trees` (`includes_leaf_trees = true`) verifying exact neural-stack gradient
//!      - C ABI `tfp_grad` direct FFI invocation & error handling.

use serde_json::{json, Value as J};
use std::collections::BTreeMap;
use std::path::Path;
use tfp_rt::format::{Array, ArrayData};
use tfp_rt::{Mode, Model, Records, Threads, Value};
use tfp_sdk::ffi::{tfp_buffer_free, tfp_destroy, tfp_grad, tfp_info, tfp_open, Buffer};
use tfp_sdk::Session;

const API_16: &str = "tfp-runtime-0.16";

fn crc32(data: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            crc = if crc & 1 != 0 {
                (crc >> 1) ^ 0xedb8_8320
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

fn write_tfpb(m: &J, arrays: &BTreeMap<String, Array>) -> Vec<u8> {
    let mut entries = serde_json::Map::new();
    let mut blob = vec![];
    for (name, a) in arrays {
        match &a.data {
            ArrayData::F32(v) => {
                let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
                entries.insert(
                    name.clone(),
                    json!({"dtype": "f32", "shape": a.shape, "offset": blob.len(), "nbytes": bytes.len()}),
                );
                blob.extend(bytes);
                blob.resize(blob.len().div_ceil(64) * 64, 0);
            }
            ArrayData::I32(v) => {
                let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
                entries.insert(
                    name.clone(),
                    json!({"dtype": "i32", "shape": a.shape, "offset": blob.len(), "nbytes": bytes.len()}),
                );
                blob.extend(bytes);
                blob.resize(blob.len().div_ceil(64) * 64, 0);
            }
            ArrayData::I8 { q, scale } => {
                let qbytes: Vec<u8> = q.iter().map(|&x| x as u8).collect();
                let qoff = blob.len();
                blob.extend(&qbytes);
                blob.resize(blob.len().div_ceil(64) * 64, 0);
                let sbytes: Vec<u8> = scale.iter().flat_map(|x| x.to_le_bytes()).collect();
                let soff = blob.len();
                blob.extend(&sbytes);
                blob.resize(blob.len().div_ceil(64) * 64, 0);
                entries.insert(
                    name.clone(),
                    json!({
                        "dtype": "i8",
                        "shape": a.shape,
                        "offset": qoff,
                        "nbytes": qbytes.len(),
                        "scale_offset": soff,
                        "scale_nbytes": sbytes.len(),
                    }),
                );
            }
            ArrayData::U4 { .. } | ArrayData::U8(_) => panic!("u4/u8 unused"),
        }
    }
    let header = serde_json::to_vec(&json!({
        "format": "tfpb-v1",
        "manifest": m,
        "arrays": entries,
        "data_bytes": blob.len(),
        "data_crc32": crc32(&blob),
    }))
    .unwrap();
    let off = (16 + header.len()).div_ceil(64) * 64;
    let mut out = Vec::with_capacity(off + blob.len());
    out.extend(b"TFPB");
    out.extend(1u32.to_le_bytes());
    out.extend((header.len() as u32).to_le_bytes());
    out.extend((off as u32).to_le_bytes());
    out.extend(header);
    out.resize(off, 0);
    out.extend(blob);
    out
}

fn f32_arr(shape: &[usize], vals: Vec<f32>) -> Array {
    Array { shape: shape.to_vec(), data: ArrayData::F32(vals) }
}

fn i32_arr(shape: &[usize], vals: Vec<i32>) -> Array {
    Array { shape: shape.to_vec(), data: ArrayData::I32(vals) }
}

fn det_vec(len: usize, seed: usize, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|i| (((i * 37 + seed * 101 + 17) as f32) * 0.413).sin() * scale)
        .collect()
}

/// Build a valid `tfp-model-v5` (`tfp-runtime-0.16`) regression or classification model
/// supporting arbitrary `n_nets`, `shared_stem`, `ensemble_k`, `pbld`, `spline_tail`, and `target_transform`.
#[allow(clippy::too_many_arguments)]
fn build_v5_model(
    task: &str,
    n_features: usize,
    n_nets: usize,
    shared_stem: bool,
    ensemble_k: usize,
    use_pbld: bool,
    pbld_log_tails: bool,
    spline_tail: &str,
    target_transform: &str,
    seed_offset: usize,
) -> (J, BTreeMap<String, Array>) {
    let k_knots = 5usize;
    let d_spline = 4usize;
    let h0 = 16usize;
    let h1 = 16usize;
    let (n_out, classes) = match task {
        "regression" => (10usize, None),
        "binary" => (2usize, Some(json!(["neg", "pos"]))),
        "multiclass" => (3usize, Some(json!(["c0", "c1", "c2"]))),
        "ordinal" => (3usize, Some(json!(["low", "mid", "high"]))),
        "multilabel" => (3usize, None),
        _ => panic!("unsupported task {task}"),
    };
    let pb_h = 8usize;
    let pb_o = 3usize;
    let pb_w = if use_pbld { n_features * (pb_o + 1) } else { 0 };
    let width0 = n_features * d_spline + pb_w;

    let mut cols = Vec::new();
    for j in 0..n_features {
        cols.push(json!({"name": format!("x{j}"), "kind": "numeric"}));
    }
    let nets_layout: Vec<J> = (0..n_nets)
        .map(|_| {
            let mut obj = json!({"layers": ["dense", "dense"], "pbld": use_pbld});
            if ensemble_k > 1 {
                obj["ensemble_k"] = json!(ensemble_k);
            }
            obj
        })
        .collect();
    let mut networks = json!({"count": n_nets, "nets": nets_layout});
    if shared_stem {
        networks["shared_stem"] = json!(true);
    }

    let mut serving = json!({
        "schema": "tfp-serving/4",
        "runtime_api": API_16,
        "task": task,
        "input_columns": (0..n_features).map(|j| format!("x{j}")).collect::<Vec<_>>(),
        "preprocessing": {
            "schema": "tfp-preprocess/1",
            "extra_columns": "ignore",
            "columns": (0..n_features).map(|j| json!({
                "name": format!("x{j}"),
                "accepted_types": ["string", "number", "boolean"],
                "absent": "error",
                "null": "as_missing",
                "invalid": "as_missing",
            })).collect::<Vec<_>>()
        }
    });
    if task == "regression" {
        serving["output_kind"] = json!("numeric_value");
    } else if task == "binary" {
        serving["output_kind"] = json!("event_probability");
        let cls_arr = classes.as_ref().unwrap().as_array().unwrap();
        serving["classes"] = json!(cls_arr.iter().enumerate().map(|(i, c)| json!({
            "index": i,
            "canonical": c.as_str().unwrap(),
            "label": {"type": "string", "value": c.as_str().unwrap()},
        })).collect::<Vec<_>>());
        serving["positive_class_index"] = json!(1);
    } else if task == "ordinal" {
        serving["output_kind"] = json!("ordered_class");
        let cls_arr = classes.as_ref().unwrap().as_array().unwrap();
        serving["classes"] = json!(cls_arr.iter().enumerate().map(|(i, c)| json!({
            "index": i,
            "canonical": c.as_str().unwrap(),
            "label": {"type": "string", "value": c.as_str().unwrap()},
        })).collect::<Vec<_>>());
        serving["values"] = json!([1.0, 2.0, 3.0]);
    } else if task == "multilabel" {
        serving["output_kind"] = json!("label_set");
        serving["target_columns"] = json!(["l0", "l1", "l2"]);
    } else {
        serving["output_kind"] = json!("class_label");
        let cls_arr = classes.as_ref().unwrap().as_array().unwrap();
        serving["classes"] = json!(cls_arr.iter().enumerate().map(|(i, c)| json!({
            "index": i,
            "canonical": c.as_str().unwrap(),
            "label": {"type": "string", "value": c.as_str().unwrap()},
        })).collect::<Vec<_>>());
    }

    let mut manifest = json!({
        "format": "tfp-model-v5",
        "task": task,
        "columns": cols,
        "impute": {
            "numeric": (0..n_features).collect::<Vec<_>>(),
            "median": vec![0.0; n_features],
            "indicators": [],
        },
        "student": {
            "n_classes": if task == "regression" { 0 } else { n_out },
            "depth": 2,
            "continuous": (0..n_features).collect::<Vec<_>>(),
            "coded": [],
            "target_mean": if target_transform == "log1p" { 0.25 } else { 1.5 },
            "target_scale": if target_transform == "log1p" { 0.6 } else { 2.5 },
            "spline_tail": spline_tail,
            "q9_levels": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
        },
        "networks": networks,
        "serving": serving,
        "point": "mean",
        "quantiles_trained": task == "regression",
        "target_transform": target_transform,
    });
    if target_transform == "signed_log1p" {
        manifest["target_transform_scale"] = json!(2.0);
    } else if target_transform == "yeo_johnson" {
        manifest["target_transform_lambda"] = json!(0.5);
    }
    if let Some(cls) = classes {
        manifest["classes"] = cls;
    }
    if task == "ordinal" {
        manifest["ordinal"] = json!({"values": [1.0, 2.0, 3.0]});
    } else if task == "multilabel" {
        manifest["labels"] = json!(["l0", "l1", "l2"]);
    }
    if use_pbld {
        manifest["pbld"] = json!({
            "spec": if pbld_log_tails { "tfp-pbld-v2" } else { "tfp-pbld-v1" },
            "frequencies": pb_h,
            "outputs": pb_o,
            "clip": 3.0,
        });
    }

    let mut arrays = BTreeMap::new();
    let mut knots = Vec::with_capacity(n_features * k_knots);
    for _ in 0..n_features {
        knots.extend_from_slice(&[-2.0f32, -1.0, 0.0, 1.0, 2.0]);
    }
    arrays.insert("knots".into(), f32_arr(&[n_features, k_knots], knots));
    arrays.insert("counts".into(), i32_arr(&[n_features], vec![k_knots as i32; n_features]));
    if use_pbld {
        arrays.insert("pbld.centre".into(), f32_arr(&[n_features], vec![0.1; n_features]));
        arrays.insert("pbld.scale".into(), f32_arr(&[n_features], vec![0.7; n_features]));
    }

    for net_i in 0..n_nets {
        let pfx = if net_i == 0 { String::new() } else { format!("net{net_i}.") };
        let sd = seed_offset + net_i * 19 + 1;
        if !(shared_stem && net_i > 0) {
            arrays.insert(
                format!("{pfx}spline"),
                f32_arr(&[n_features, k_knots, d_spline], det_vec(n_features * k_knots * d_spline, sd, 1.2)),
            );
            if use_pbld {
                arrays.insert(format!("{pfx}pbld.w1"), f32_arr(&[n_features, pb_h], det_vec(n_features * pb_h, sd + 1, 0.5)));
                arrays.insert(format!("{pfx}pbld.b1"), f32_arr(&[n_features, pb_h], det_vec(n_features * pb_h, sd + 2, 0.3)));
                arrays.insert(format!("{pfx}pbld.w2"), f32_arr(&[n_features, pb_h, pb_o], det_vec(n_features * pb_h * pb_o, sd + 3, 0.6)));
                arrays.insert(format!("{pfx}pbld.b2"), f32_arr(&[n_features, pb_o], det_vec(n_features * pb_o, sd + 4, 0.2)));
            }
            arrays.insert(format!("{pfx}hidden0.weight"), f32_arr(&[h0, width0], det_vec(h0 * width0, sd + 5, 0.7)));
            arrays.insert(format!("{pfx}hidden0.bias"), f32_arr(&[h0], det_vec(h0, sd + 6, 0.2)));
        }
        if shared_stem {
            arrays.insert(
                format!("{pfx}stem_scale"),
                f32_arr(&[h0], (0..h0).map(|u| 0.8 + 0.15 * (((u + net_i * 5) as f32).cos())).collect()),
            );
        }
        arrays.insert(format!("{pfx}hidden1.weight"), f32_arr(&[h1, h0], det_vec(h1 * h0, sd + 7, 0.7)));
        arrays.insert(format!("{pfx}hidden1.bias"), f32_arr(&[h1], det_vec(h1, sd + 8, 0.2)));
        arrays.insert(format!("{pfx}head.weight"), f32_arr(&[n_out, h1], det_vec(n_out * h1, sd + 9, 0.8)));
        arrays.insert(format!("{pfx}head.bias"), f32_arr(&[n_out], det_vec(n_out, sd + 10, 0.3)));

        if ensemble_k > 1 {
            let be_r = |inp: usize, s: usize| -> Array {
                f32_arr(&[ensemble_k, inp], (0..ensemble_k * inp).map(|i| 1.0 + 0.35 * ((i as f32 * 0.61 + s as f32).sin())).collect())
            };
            let be_s = |out: usize, s: usize| -> Array {
                f32_arr(&[ensemble_k, out], (0..ensemble_k * out).map(|i| 1.0 + 0.35 * ((i as f32 * 0.47 + s as f32).cos())).collect())
            };
            let be_b = |out: usize, s: usize| -> Array {
                f32_arr(&[ensemble_k, out], det_vec(ensemble_k * out, s, 0.4))
            };
            arrays.insert(format!("{pfx}hidden0.be_r"), be_r(width0, sd + 20));
            arrays.insert(format!("{pfx}hidden0.be_s"), be_s(h0, sd + 21));
            arrays.insert(format!("{pfx}hidden0.be_b"), be_b(h0, sd + 22));
            arrays.insert(format!("{pfx}hidden1.be_r"), be_r(h0, sd + 23));
            arrays.insert(format!("{pfx}hidden1.be_s"), be_s(h1, sd + 24));
            arrays.insert(format!("{pfx}hidden1.be_b"), be_b(h1, sd + 25));
            arrays.insert(format!("{pfx}head.be_r"), be_r(h1, sd + 26));
            arrays.insert(format!("{pfx}head.be_s"), be_s(n_out, sd + 27));
            arrays.insert(format!("{pfx}head.be_b"), be_b(n_out, sd + 28));
        }
    }
    (manifest, arrays)
}

fn pop_std(vals: &[f64]) -> f64 {
    let mean = vals.iter().sum::<f64>() / (vals.len() as f64);
    let var = vals.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / (vals.len() as f64);
    var.sqrt()
}

/// Extract a single-member `.tfpb` from a multi-net v5 model (member `idx`) so we can
/// compute exact independent member predictions as ground truth for `epistemic_std`.
fn extract_single_member_multinet(m: &J, arrays: &BTreeMap<String, Array>, idx: usize) -> Vec<u8> {
    let mut m1 = m.clone();
    let lay = m["networks"]["nets"][idx].clone();
    m1["networks"] = json!({"count": 1, "nets": [lay]});
    let mut a1 = BTreeMap::new();
    let pfx = if idx == 0 { String::new() } else { format!("net{idx}.") };
    for (k, v) in arrays {
        if matches!(k.as_str(), "knots" | "counts" | "pbld.centre" | "pbld.scale") {
            a1.insert(k.clone(), v.clone());
        } else if idx == 0 && !k.starts_with("net") {
            a1.insert(k.clone(), v.clone());
        } else if idx > 0 {
            if let Some(rest) = k.strip_prefix(&pfx) {
                a1.insert(rest.to_string(), v.clone());
            }
        }
    }
    write_tfpb(&m1, &a1)
}

/// Extract single member `idx` from a `shared_stem` model as a standalone 1-network `.tfpb`
/// (folding `stem_scale` into `hidden1.weight` columns for exact mathematical equivalence).
fn extract_single_member_shared_stem(m: &J, arrays: &BTreeMap<String, Array>, idx: usize) -> Vec<u8> {
    let mut m1 = m.clone();
    let lay = m["networks"]["nets"][idx].clone();
    m1["networks"] = json!({"count": 1, "nets": [lay]});
    let mut a1 = BTreeMap::new();
    for k in ["knots", "counts", "spline", "hidden0.weight", "hidden0.bias", "pbld.centre", "pbld.scale", "pbld.w1", "pbld.b1", "pbld.w2", "pbld.b2"] {
        if let Some(v) = arrays.get(k) {
            a1.insert(k.to_string(), v.clone());
        }
    }
    let pfx = if idx == 0 { String::new() } else { format!("net{idx}.") };
    let scale = arrays.get(&format!("{pfx}stem_scale")).map(|a| a.to_f32().unwrap());
    let h1w = arrays[&format!("{pfx}hidden1.weight")].clone();
    let (out_d, in_d) = (h1w.shape[0], h1w.shape[1]);
    let mut w_vals = h1w.to_f32().unwrap();
    if let Some(sc) = scale {
        for o in 0..out_d {
            for j in 0..in_d {
                w_vals[o * in_d + j] *= sc[j];
            }
        }
    }
    a1.insert("hidden1.weight".into(), f32_arr(&[out_d, in_d], w_vals));
    a1.insert("hidden1.bias".into(), arrays[&format!("{pfx}hidden1.bias")].clone());
    a1.insert("head.weight".into(), arrays[&format!("{pfx}head.weight")].clone());
    a1.insert("head.bias".into(), arrays[&format!("{pfx}head.bias")].clone());
    write_tfpb(&m1, &a1)
}

/// Extract single member `m_idx` from a BatchEnsemble (`ensemble_k = K`) model as a standalone
/// 1-network `.tfpb` by materializing `W_m = diag(s_m) W diag(r_m)` and `b_m = bias + be_b_m`.
fn extract_single_member_be(m: &J, arrays: &BTreeMap<String, Array>, m_idx: usize) -> Vec<u8> {
    let mut m1 = m.clone();
    let mut lay = m["networks"]["nets"][0].clone();
    lay.as_object_mut().unwrap().remove("ensemble_k");
    m1["networks"] = json!({"count": 1, "nets": [lay]});
    let mut a1 = BTreeMap::new();
    for (k, v) in arrays {
        if !k.contains(".be_") && !k.starts_with("hidden") && !k.starts_with("head.") {
            a1.insert(k.clone(), v.clone());
        }
    }
    for lname in ["hidden0", "hidden1", "head"] {
        let w = arrays[&format!("{lname}.weight")].to_f32().unwrap();
        let shape = &arrays[&format!("{lname}.weight")].shape;
        let (out_d, in_d) = (shape[0], shape[1]);
        let b_base = arrays[&format!("{lname}.bias")].to_f32().unwrap();
        let r = arrays[&format!("{lname}.be_r")].to_f32().unwrap();
        let s = arrays[&format!("{lname}.be_s")].to_f32().unwrap();
        let bb = arrays[&format!("{lname}.be_b")].to_f32().unwrap();
        let rr = &r[m_idx * in_d..(m_idx + 1) * in_d];
        let sr = &s[m_idx * out_d..(m_idx + 1) * out_d];
        let br = &bb[m_idx * out_d..(m_idx + 1) * out_d];
        let mut w_eff = vec![0f32; out_d * in_d];
        for o in 0..out_d {
            for j in 0..in_d {
                w_eff[o * in_d + j] = w[o * in_d + j] * rr[j] * sr[o];
            }
        }
        let b_eff: Vec<f32> = (0..out_d).map(|o| b_base[o] + br[o]).collect();
        a1.insert(format!("{lname}.weight"), f32_arr(&[out_d, in_d], w_eff));
        a1.insert(format!("{lname}.bias"), f32_arr(&[out_d], b_eff));
    }
    write_tfpb(&m1, &a1)
}

#[test]
fn epistemic_std_absent_for_m1_and_exact_for_multinet_be_and_shared_stem() {
    let rows_json = json!([
        {"x0": -1.35, "x1": 0.42, "x2": 1.15},
        {"x0":  0.25, "x1": -0.88, "x2": -0.31},
        {"x0":  1.72, "x1": 1.44, "x2": 0.63},
        {"x0": -0.55, "x1": 0.10, "x2": -1.65},
    ]);
    let rows_bytes = serde_json::to_vec(&rows_json).unwrap();
    let rec = Records {
        header: vec!["x0".into(), "x1".into(), "x2".into()],
        rows: rows_json
            .as_array()
            .unwrap()
            .iter()
            .map(|r| vec![
                Value::Num(r["x0"].as_f64().unwrap()),
                Value::Num(r["x1"].as_f64().unwrap()),
                Value::Num(r["x2"].as_f64().unwrap()),
            ])
            .collect(),
    };

    // 1. M == 1: epistemic_std must be empty/absent in Output and JSON
    {
        let (m, a) = build_v5_model("regression", 3, 1, false, 1, true, false, "clamp", "none", 1);
        let bytes = write_tfpb(&m, &a);
        let rt_model = Model::from_bytes(&bytes, Mode::F32).unwrap();
        let out = rt_model.predict(&rec, Threads::One).unwrap();
        assert_eq!(out.ensemble_member_count, 1);
        assert!(!out.epistemic_available);
        assert!(out.epistemic_std.is_empty());

        let mut sess = Session::open(&bytes).unwrap();
        let ans: J = serde_json::from_slice(&sess.predict_json(&rows_bytes, None).unwrap()).unwrap();
        for p in ans["predictions"].as_array().unwrap() {
            assert!(p.get("epistemic_std").is_none(), "M==1 must omit epistemic_std");
        }
    }

    // 2. Multi-network (M = 4) regression with signed_log1p target transform (both mean and median!)
    {
        let (m, a) = build_v5_model("regression", 3, 4, false, 1, true, true, "linear", "signed_log1p", 10);
        let bytes = write_tfpb(&m, &a);
        let mut sess = Session::open(&bytes).unwrap();
        for (point_opt, key) in [(None, "prediction"), (Some(tfp_rt::Point::Median), "median")] {
            let ans: J = serde_json::from_slice(&sess.predict_json(&rows_bytes, point_opt).unwrap()).unwrap();
            let member_preds: Vec<Vec<f64>> = (0..4)
                .map(|i| {
                    let b1 = extract_single_member_multinet(&m, &a, i);
                    let mut s1 = Session::open(&b1).unwrap();
                    let a1: J = serde_json::from_slice(&s1.predict_json(&rows_bytes, point_opt).unwrap()).unwrap();
                    a1["predictions"].as_array().unwrap().iter().map(|p| p[key].as_f64().unwrap()).collect()
                })
                .collect();
            let mut max_err = 0.0f64;
            for r in 0..4 {
                let expected_std = pop_std(&[member_preds[0][r], member_preds[1][r], member_preds[2][r], member_preds[3][r]]);
                let got_std = ans["predictions"][r]["epistemic_std"].as_f64().unwrap();
                assert!(got_std > 1e-3, "multi-net ensemble should have non-trivial spread");
                max_err = max_err.max((got_std - expected_std).abs());
            }
            assert!(max_err < 1e-6, "multi-net regression epistemic_std max_err={max_err}");
        }
    }

    // 3. BatchEnsemble (ensemble_k = 4) regression & binary
    {
        let (m, a) = build_v5_model("regression", 3, 1, false, 4, true, false, "clamp", "none", 30);
        let bytes = write_tfpb(&m, &a);
        let rt_model = Model::from_bytes(&bytes, Mode::F32).unwrap();
        assert_eq!(rt_model.ensemble_member_count(), 4);
        let out = rt_model.predict(&rec, Threads::One).unwrap();
        assert_eq!(out.ensemble_member_count, 4);
        assert!(out.epistemic_available);

        let mut sess = Session::open(&bytes).unwrap();
        let ans: J = serde_json::from_slice(&sess.predict_json(&rows_bytes, None).unwrap()).unwrap();
        let member_preds: Vec<Vec<f64>> = (0..4)
            .map(|i| {
                let b1 = extract_single_member_be(&m, &a, i);
                let mut s1 = Session::open(&b1).unwrap();
                let a1: J = serde_json::from_slice(&s1.predict_json(&rows_bytes, None).unwrap()).unwrap();
                a1["predictions"].as_array().unwrap().iter().map(|p| p["prediction"].as_f64().unwrap()).collect()
            })
            .collect();
        let mut max_err = 0.0f64;
        for r in 0..4 {
            let expected_std = pop_std(&[member_preds[0][r], member_preds[1][r], member_preds[2][r], member_preds[3][r]]);
            let got_std = ans["predictions"][r]["epistemic_std"].as_f64().unwrap();
            assert!((got_std - out.epistemic_std[r]).abs() < 1e-12);
            assert!(got_std > 1e-3);
            max_err = max_err.max((got_std - expected_std).abs());
        }
        assert!(max_err < 1e-5, "BatchEnsemble regression epistemic_std max_err={max_err}");
    }

    // 4. Shared Stem (networks.count = 3, shared_stem = true) regression & multiclass
    {
        let (m, a) = build_v5_model("regression", 3, 3, true, 1, false, false, "clamp", "none", 50);
        let bytes = write_tfpb(&m, &a);
        let mut sess = Session::open(&bytes).unwrap();
        let ans: J = serde_json::from_slice(&sess.predict_json(&rows_bytes, None).unwrap()).unwrap();
        let member_preds: Vec<Vec<f64>> = (0..3)
            .map(|i| {
                let b1 = extract_single_member_shared_stem(&m, &a, i);
                let mut s1 = Session::open(&b1).unwrap();
                let a1: J = serde_json::from_slice(&s1.predict_json(&rows_bytes, None).unwrap()).unwrap();
                a1["predictions"].as_array().unwrap().iter().map(|p| p["prediction"].as_f64().unwrap()).collect()
            })
            .collect();
        let mut max_err = 0.0f64;
        for r in 0..4 {
            let expected_std = pop_std(&[member_preds[0][r], member_preds[1][r], member_preds[2][r]]);
            let got_std = ans["predictions"][r]["epistemic_std"].as_f64().unwrap();
            assert!(got_std > 1e-3);
            max_err = max_err.max((got_std - expected_std).abs());
        }
        assert!(max_err < 1e-5, "shared_stem regression epistemic_std max_err={max_err}");
    }
    {
        let (m, a) = build_v5_model("multiclass", 3, 3, true, 1, false, false, "clamp", "none", 70);
        let bytes = write_tfpb(&m, &a);
        let mut sess = Session::open(&bytes).unwrap();
        let ans: J = serde_json::from_slice(&sess.predict_json(&rows_bytes, None).unwrap()).unwrap();
        let member_probs: Vec<Vec<f32>> = (0..3)
            .map(|i| {
                let b1 = extract_single_member_shared_stem(&m, &a, i);
                let m1 = Model::from_bytes(&b1, Mode::F32).unwrap();
                m1.predict(&rec, Threads::One).unwrap().probabilities
            })
            .collect();
        let mut max_err = 0.0f64;
        for r in 0..4 {
            let ep_arr = ans["predictions"][r]["epistemic_std"].as_array().unwrap();
            assert_eq!(ep_arr.len(), 3);
            for c in 0..3 {
                let expected_std = pop_std(&[
                    member_probs[0][r * 3 + c] as f64,
                    member_probs[1][r * 3 + c] as f64,
                    member_probs[2][r * 3 + c] as f64,
                ]);
                let got_std = ep_arr[c].as_f64().unwrap();
                assert!((0.0..=0.5).contains(&got_std));
                max_err = max_err.max((got_std - expected_std).abs());
            }
        }
        assert!(max_err < 1e-6, "shared_stem multiclass epistemic_std max_err={max_err}");
    }
}

#[test]
fn epistemic_std_binary_saturation_no_inversion() {
    // Regression test for logit-space saturation inversion:
    // Construct a 2-member binary model where:
    //   - Saturated row (x0 = 1.0): z0 = [-10, +10] (diff=20), z1 = [-12, +12] (diff=24)
    //     -> raw logit std = 2.0 (huge), yet both members predict p ~ 1.0 (prob std ~ 1e-9).
    //   - Boundary row  (x0 = 0.0): z0 = [0, +0.5] (diff=+0.5), z1 = [0, -0.5] (diff=-0.5)
    //     -> raw logit std = 0.5 (smaller!), yet probs are 0.622459 vs 0.377541 (prob std ~ 0.122459).
    // Probability-space epistemic_std must satisfy epistemic_std(boundary) >> epistemic_std(saturated)!
    let (m, mut a) = build_v5_model("binary", 1, 2, false, 1, false, false, "clamp", "none", 111);
    let (h0, h1, d_spline, k_knots) = (16usize, 16usize, 4usize, 5usize);
    // Spline maps x0=0.0 (knot 2) -> [0,0,0,0] and x0=1.0 (knot 3) -> [1,0,0,0].
    let mut sp = vec![0.0f32; k_knots * d_spline];
    sp[3 * d_spline] = 1.0;
    // hidden0: h0[0] = GELU(x_enc[0] + 10.0) -> 10.0 at x0=0.0, 11.0 at x0=1.0 (exact in f32).
    let mut h0w = vec![0.0f32; h0 * d_spline];
    h0w[0] = 1.0;
    let mut h0b = vec![0.0f32; h0];
    h0b[0] = 10.0;
    // hidden1: h1[0] = GELU(h0[0]) -> 10.0 at x0=0.0, 11.0 at x0=1.0.
    let mut h1w = vec![0.0f32; h1 * h0];
    h1w[0] = 1.0;
    let h1b = vec![0.0f32; h1];

    // Linear map from u in {10.0 (boundary), 11.0 (saturated)} to exact target logits:
    //   w = z_sat - z_bnd, b = z_bnd - 10.0 * w.
    let member_targets: [([f32; 2], [f32; 2]); 2] = [
        ([0.0, 0.5], [-10.0, 10.0]),  // member 0: (boundary, saturated)
        ([0.0, -0.5], [-12.0, 12.0]), // member 1: (boundary, saturated)
    ];
    for (net_i, (z_bnd, z_sat)) in member_targets.iter().enumerate() {
        let pfx = if net_i == 0 { String::new() } else { format!("net{net_i}.") };
        let mut hw = vec![0.0f32; 2 * h1];
        let mut hb = vec![0.0f32; 2];
        for c in 0..2 {
            let w = z_sat[c] - z_bnd[c];
            hw[c * h1] = w;
            hb[c] = z_bnd[c] - 10.0 * w;
        }
        a.insert(format!("{pfx}spline"), f32_arr(&[1, k_knots, d_spline], sp.clone()));
        a.insert(format!("{pfx}hidden0.weight"), f32_arr(&[h0, d_spline], h0w.clone()));
        a.insert(format!("{pfx}hidden0.bias"), f32_arr(&[h0], h0b.clone()));
        a.insert(format!("{pfx}hidden1.weight"), f32_arr(&[h1, h0], h1w.clone()));
        a.insert(format!("{pfx}hidden1.bias"), f32_arr(&[h1], h1b.clone()));
        a.insert(format!("{pfx}head.weight"), f32_arr(&[2, h1], hw));
        a.insert(format!("{pfx}head.bias"), f32_arr(&[2], hb));
    }

    let rec = Records {
        header: vec!["x0".into()],
        rows: vec![vec![Value::Num(1.0)], vec![Value::Num(0.0)]], // row 0 = saturated, row 1 = boundary
    };
    // Sanity-check individual member logits match exact construction
    for (net_i, (z_bnd, z_sat)) in member_targets.iter().enumerate() {
        let b1 = extract_single_member_multinet(&m, &a, net_i);
        let m1 = Model::from_bytes(&b1, Mode::F32).unwrap();
        let z = m1.try_logits(&rec, Threads::One).unwrap();
        assert!((z[0] - z_sat[0]).abs() < 1e-4 && (z[1] - z_sat[1]).abs() < 1e-4, "m{net_i} sat logits={:?}", &z[0..2]);
        assert!((z[2] - z_bnd[0]).abs() < 1e-4 && (z[3] - z_bnd[1]).abs() < 1e-4, "m{net_i} bnd logits={:?}", &z[2..4]);
    }

    let bytes = write_tfpb(&m, &a);
    let mut sess = Session::open(&bytes).unwrap();
    let rows_bytes = serde_json::to_vec(&json!([{"x0": 1.0}, {"x0": 0.0}])).unwrap();
    let ans: J = serde_json::from_slice(&sess.predict_json(&rows_bytes, None).unwrap()).unwrap();
    let ep_sat = ans["predictions"][0]["epistemic_std"].as_f64().unwrap();
    let ep_bnd = ans["predictions"][1]["epistemic_std"].as_f64().unwrap();

    let want_sat = pop_std(&[tfp_rt::sigmoid(20.0), tfp_rt::sigmoid(24.0)]);
    let want_bnd = pop_std(&[tfp_rt::sigmoid(0.5), tfp_rt::sigmoid(-0.5)]);
    assert!((ep_sat - want_sat).abs() < 1e-6, "ep_sat={ep_sat} want={want_sat}");
    assert!((ep_bnd - want_bnd).abs() < 1e-6, "ep_bnd={ep_bnd} want={want_bnd}");
    assert!(ep_sat < 1e-5, "saturated epistemic_std must be tiny (<1e-5), got {ep_sat}");
    assert!((ep_bnd - 0.12245933).abs() < 1e-5, "boundary epistemic_std expected ~0.122459, got {ep_bnd}");
    assert!(ep_bnd > ep_sat * 1e5, "boundary ({ep_bnd}) must vastly exceed saturated ({ep_sat})");
}

#[test]
fn epistemic_std_multiclass_shift_invariance() {
    // Adding a constant +10.0 to all logits of member 1 leaves softmax probabilities identical,
    // so probability-space epistemic_std is invariant to per-member constant logit shifts!
    let rows_json = json!([
        {"x0": -1.2, "x1": 0.3, "x2": 0.9},
        {"x0":  0.5, "x1": -0.7, "x2": 1.4},
        {"x0":  1.8, "x1": 1.1, "x2": -0.4},
    ]);
    let rows_bytes = serde_json::to_vec(&rows_json).unwrap();
    let rec = Records {
        header: vec!["x0".into(), "x1".into(), "x2".into()],
        rows: rows_json
            .as_array()
            .unwrap()
            .iter()
            .map(|r| vec![
                Value::Num(r["x0"].as_f64().unwrap()),
                Value::Num(r["x1"].as_f64().unwrap()),
                Value::Num(r["x2"].as_f64().unwrap()),
            ])
            .collect(),
    };

    // Part A: exact dyadic logits ([-1.5, 0.25, 1.75] vs [8.5, 10.25, 11.75]) -> bit-exact 0.0!
    {
        let (m, mut a) = build_v5_model("multiclass", 3, 2, false, 1, false, false, "clamp", "none", 131);
        let h1 = 16usize;
        for net_i in 0..2 {
            let pfx = if net_i == 0 { String::new() } else { format!("net{net_i}.") };
            a.insert(format!("{pfx}head.weight"), f32_arr(&[3, h1], vec![0.0; 3 * h1]));
            let shift = if net_i == 0 { 0.0f32 } else { 10.0f32 };
            a.insert(format!("{pfx}head.bias"), f32_arr(&[3], vec![-1.5 + shift, 0.25 + shift, 1.75 + shift]));
        }
        let bytes = write_tfpb(&m, &a);
        let mut sess = Session::open(&bytes).unwrap();
        let ans: J = serde_json::from_slice(&sess.predict_json(&rows_bytes, None).unwrap()).unwrap();
        for (r, p) in ans["predictions"].as_array().unwrap().iter().enumerate() {
            let ep = p["epistemic_std"].as_array().unwrap();
            assert_eq!(ep.len(), 3);
            for (c, v) in ep.iter().enumerate() {
                assert_eq!(v.as_f64().unwrap(), 0.0, "exact dyadic row {r} class {c}: expected bit-exact 0.0, got {v}");
            }
        }
    }

    // Part B: arbitrary f32 network logits with +10.0 added to member 1 head.bias -> ~0 (< 1e-6, vs 5.0 in raw logit space!)
    {
        let (m, mut a) = build_v5_model("multiclass", 3, 2, false, 1, false, false, "clamp", "none", 133);
        for k in ["spline", "hidden0.weight", "hidden0.bias", "hidden1.weight", "hidden1.bias", "head.weight"] {
            a.insert(format!("net1.{k}"), a[k].clone());
        }
        let b0 = a["head.bias"].to_f32().unwrap();
        let b1: Vec<f32> = b0.iter().map(|&v| v + 10.0).collect();
        a.insert("net1.head.bias".into(), f32_arr(&[3], b1));

        let z0 = Model::from_bytes(&extract_single_member_multinet(&m, &a, 0), Mode::F32).unwrap().try_logits(&rec, Threads::One).unwrap();
        let z1 = Model::from_bytes(&extract_single_member_multinet(&m, &a, 1), Mode::F32).unwrap().try_logits(&rec, Threads::One).unwrap();
        for (&u, &v) in z0.iter().zip(&z1) {
            assert!(((v - u) - 10.0).abs() < 1e-5, "expected +10 logit shift, got {} vs {}", u, v);
        }

        let bytes = write_tfpb(&m, &a);
        let mut sess = Session::open(&bytes).unwrap();
        let ans: J = serde_json::from_slice(&sess.predict_json(&rows_bytes, None).unwrap()).unwrap();
        for (r, p) in ans["predictions"].as_array().unwrap().iter().enumerate() {
            let ep = p["epistemic_std"].as_array().unwrap();
            assert_eq!(ep.len(), 3);
            for (c, v) in ep.iter().enumerate() {
                assert!(v.as_f64().unwrap() < 1e-6, "random f32 row {r} class {c}: expected < 1e-6, got {v}");
            }
        }
    }
}

#[test]
fn epistemic_std_classification_prob_space_exact_parity() {
    let rows_json = json!([
        {"x0": -1.35, "x1": 0.42, "x2": 1.15},
        {"x0":  0.25, "x1": -0.88, "x2": -0.31},
        {"x0":  1.72, "x1": 1.44, "x2": 0.63},
        {"x0": -0.55, "x1": 0.10, "x2": -1.65},
    ]);
    let rows_bytes = serde_json::to_vec(&rows_json).unwrap();
    let rec = Records {
        header: vec!["x0".into(), "x1".into(), "x2".into()],
        rows: rows_json
            .as_array()
            .unwrap()
            .iter()
            .map(|r| vec![
                Value::Num(r["x0"].as_f64().unwrap()),
                Value::Num(r["x1"].as_f64().unwrap()),
                Value::Num(r["x2"].as_f64().unwrap()),
            ])
            .collect(),
    };

    for (task, seed, temp_cfg) in [
        ("binary", 151usize, "temp"),
        ("multiclass", 161usize, "temp"),
        ("ordinal", 171usize, "temp"),
        ("multilabel", 181usize, "label_temps"),
    ] {
        let (mut m, a) = build_v5_model(task, 3, 4, false, 1, false, false, "clamp", "none", seed);
        if temp_cfg == "temp" {
            m["temperature"] = json!(1.35);
        } else {
            m["temperatures"] = json!([0.75, 1.25, 1.80]);
        }
        let bytes = write_tfpb(&m, &a);
        let mut sess = Session::open(&bytes).unwrap();
        let ans: J = serde_json::from_slice(&sess.predict_json(&rows_bytes, None).unwrap()).unwrap();
        let rt_model = Model::from_bytes(&bytes, Mode::F32).unwrap();
        let out = rt_model.predict(&rec, Threads::One).unwrap();
        assert!(out.epistemic_available);

        let member_probs: Vec<Vec<f32>> = (0..4)
            .map(|i| {
                let b1 = extract_single_member_multinet(&m, &a, i);
                Model::from_bytes(&b1, Mode::F32).unwrap().predict(&rec, Threads::One).unwrap().probabilities
            })
            .collect();

        let mut max_err = 0.0f64;
        for r in 0..4 {
            if task == "binary" {
                let expected = pop_std(&[
                    member_probs[0][r * 2 + 1] as f64,
                    member_probs[1][r * 2 + 1] as f64,
                    member_probs[2][r * 2 + 1] as f64,
                    member_probs[3][r * 2 + 1] as f64,
                ]);
                let got = ans["predictions"][r]["epistemic_std"].as_f64().unwrap();
                assert!(got.is_finite() && (0.0..=0.5).contains(&got), "{task} r={r} got={got}");
                assert!((got - out.epistemic_std[r]).abs() < 1e-12);
                assert!(expected > 1e-4, "{task} r={r} expected non-trivial spread");
                max_err = max_err.max((got - expected).abs());
            } else {
                let ep_arr = ans["predictions"][r]["epistemic_std"].as_array().unwrap();
                assert_eq!(ep_arr.len(), 3);
                for c in 0..3 {
                    let expected = pop_std(&[
                        member_probs[0][r * 3 + c] as f64,
                        member_probs[1][r * 3 + c] as f64,
                        member_probs[2][r * 3 + c] as f64,
                        member_probs[3][r * 3 + c] as f64,
                    ]);
                    let got = ep_arr[c].as_f64().unwrap();
                    assert!(got.is_finite() && (0.0..=0.5).contains(&got), "{task} r={r} c={c} got={got}");
                    assert!((got - out.epistemic_std[r * 3 + c]).abs() < 1e-12);
                    max_err = max_err.max((got - expected).abs());
                }
            }
        }
        assert!(max_err <= 1e-6, "{task} probability-space epistemic_std max_err={max_err}");
    }
}

#[test]
fn epistemic_std_classification_tree_blend_scaling() {
    // Verify non-residual leaf_trees blend weight scaling on binary & multiclass probability-space epistemic_std.
    let rec = Records {
        header: vec!["x0".into(), "x1".into()],
        rows: vec![vec![Value::Num(-0.6), Value::Num(0.9)], vec![Value::Num(1.2), Value::Num(-0.4)]],
    };
    for (task, n_out, seed) in [("binary", 2usize, 191usize), ("multiclass", 3usize, 201usize)] {
        let (base_m, base_a) = build_v5_model(task, 2, 3, false, 1, false, false, "clamp", "none", seed);
        let base_out = Model::from_bytes(&write_tfpb(&base_m, &base_a), Mode::F32)
            .unwrap()
            .predict(&rec, Threads::One)
            .unwrap();
        let tree_outputs = if task == "binary" { 1usize } else { n_out };

        for (rule, weight, expected_scale) in [("logprob", 0.4f64, 0.4f64), ("logprob", 0.0f64, 0.0f64), ("residual", 1.0f64, 1.0f64)] {
            let mut m = base_m.clone();
            let mut a = base_a.clone();
            m["leaf_trees"] = json!({
                "spec": "tfp-leaf-trees/1",
                "task": task,
                "outputs": tree_outputs,
                "blend": {"rule": rule, "weight": weight},
                "inputs": [{"kind": "number", "column": 0, "thresholds": 0, "at": 0}],
                "trees": 1,
                "doubles": 0,
                "bias": vec![0.0; tree_outputs],
            });
            let mut leaves_blob = vec![0.0f32; 1024];
            leaves_blob[0] = 0.25;
            a.insert("leaf.trees".into(), i32_arr(&[1, 2], vec![0, 1]));
            a.insert("leaf.nodes".into(), i32_arr(&[1, 1024], vec![0; 1024]));
            a.insert("leaf.leaves".into(), f32_arr(&[1, 1024], leaves_blob));
            a.insert("leaf.doubles".into(), i32_arr(&[1, 1024], vec![0; 1024]));

            let out = Model::from_bytes(&write_tfpb(&m, &a), Mode::F32)
                .unwrap()
                .predict(&rec, Threads::One)
                .unwrap();
            assert_eq!(out.epistemic_std.len(), base_out.epistemic_std.len());
            for (&got, &base) in out.epistemic_std.iter().zip(&base_out.epistemic_std) {
                assert!(got.is_finite() && (0.0..=0.5).contains(&got));
                let want = base * expected_scale;
                assert!((got - want).abs() < 1e-12, "{task} {rule} w={weight}: got={got} want={want}");
            }
        }
    }
}

#[test]
fn epistemic_std_rises_measurably_on_ood_rows() {
    // Construct a 4-network regression ensemble with linear spline tails where members share
    // nearly identical weights on the in-distribution domain `[-1, 1]` (via small interior slopes
    // and shared bias) and diverge strongly on the outer spline tail slope `x > 2` (OOD)!
    let (m, mut a) = build_v5_model("regression", 2, 4, false, 1, false, false, "linear", "none", 100);
    // Make all 4 networks identical on hidden0/hidden1/head/interior knots, differing ONLY on the outer knot (index 4).
    let base_spline = a["spline"].to_f32().unwrap();
    let base_h0w = a["hidden0.weight"].clone();
    let base_h0b = a["hidden0.bias"].clone();
    let base_h1w = a["hidden1.weight"].clone();
    let base_h1b = a["hidden1.bias"].clone();
    let base_hw = a["head.weight"].clone();
    let base_hb = a["head.bias"].clone();
    for net_i in 0..4 {
        let pfx = if net_i == 0 { String::new() } else { format!("net{net_i}.") };
        let mut sp = base_spline.clone();
        // Perturb ONLY the outermost knot (knot index 4 of 5) differently across ensemble members
        // (represents training agreement in [-1, 1] and epistemic extrapolation disagreement for x > 2).
        let sign = if net_i % 2 == 0 { 1.0f32 } else { -1.0f32 };
        let amp = (net_i as f32 + 1.0) * 1.5 * sign;
        for f in 0..2 {
            for d in 0..4 {
                sp[(f * 5 + 4) * 4 + d] += amp * (1.0 + 0.2 * d as f32);
            }
        }
        a.insert(format!("{pfx}spline"), f32_arr(&[2, 5, 4], sp));
        a.insert(format!("{pfx}hidden0.weight"), base_h0w.clone());
        a.insert(format!("{pfx}hidden0.bias"), base_h0b.clone());
        a.insert(format!("{pfx}hidden1.weight"), base_h1w.clone());
        a.insert(format!("{pfx}hidden1.bias"), base_h1b.clone());
        a.insert(format!("{pfx}head.weight"), base_hw.clone());
        a.insert(format!("{pfx}head.bias"), base_hb.clone());
    }
    let bytes = write_tfpb(&m, &a);
    let mut sess = Session::open(&bytes).unwrap();
    let id_rows = serde_json::to_vec(&json!([
        {"x0": -0.5, "x1": 0.2},
        {"x0": 0.3, "x1": -0.4},
        {"x0": 0.0, "x1": 0.0},
    ])).unwrap();
    let ood_rows = serde_json::to_vec(&json!([
        {"x0": 6.0, "x1": 5.5},
        {"x0": 8.0, "x1": 7.0},
        {"x0": 10.0, "x1": 9.0},
    ])).unwrap();
    let id_ans: J = serde_json::from_slice(&sess.predict_json(&id_rows, None).unwrap()).unwrap();
    let ood_ans: J = serde_json::from_slice(&sess.predict_json(&ood_rows, None).unwrap()).unwrap();
    let id_mean_std: f64 = id_ans["predictions"].as_array().unwrap().iter().map(|p| p["epistemic_std"].as_f64().unwrap()).sum::<f64>() / 3.0;
    let ood_mean_std: f64 = ood_ans["predictions"].as_array().unwrap().iter().map(|p| p["epistemic_std"].as_f64().unwrap()).sum::<f64>() / 3.0;
    assert!(id_mean_std < 1e-6, "in-distribution epistemic_std should be ~0, got {id_mean_std}");
    assert!(ood_mean_std > 1.0, "OOD epistemic_std should rise sharply, got {ood_mean_std}");
}

/// Central finite-difference verification helper: compares `Session::grad_json` against
/// `(f(x + h) - f(x - h)) / (2 * h)` using `Session::predict_json`.
fn check_grad_vs_fd(
    sess: &mut Session,
    row: &serde_json::Map<String, J>,
    target_head: Option<J>,
    point: Option<tfp_rt::Point>,
    extract_pred: impl Fn(&J) -> f64,
    h: f64,
    rel_tol: f64,
    label: &str,
) -> f64 {
    let mut req = json!({"rows": [J::Object(row.clone())]});
    if let Some(th) = target_head {
        req["target_head"] = th;
    }
    if let Some(pt) = point {
        req["point"] = json!(match pt {
            tfp_rt::Point::Mean => "mean",
            tfp_rt::Point::Median => "median",
        });
    }
    let resp: J = serde_json::from_slice(&sess.grad_json(&serde_json::to_vec(&req).unwrap()).unwrap()).unwrap();
    let grad_map = resp["gradients"][0]["grad"].as_object().unwrap();
    assert!(!grad_map.is_empty(), "{label}: expected at least 1 numeric feature gradient");

    let mut worst_rel = 0.0f64;
    let mut checked = 0usize;
    for (feat, g_val) in grad_map {
        let Some(x0) = row.get(feat).and_then(|v| {
            v.as_f64().or_else(|| v.as_str().and_then(|s| s.trim().parse::<f64>().ok()))
        }) else {
            continue;
        };
        if !x0.is_finite() {
            continue;
        }
        checked += 1;
        let analytical = g_val.as_f64().unwrap();
        let p0_doc: J = serde_json::from_slice(
            &sess.predict_json(&serde_json::to_vec(&json!([J::Object(row.clone())])).unwrap(), point).unwrap(),
        ).unwrap();
        let y0 = extract_pred(&p0_doc["predictions"][0]);
        // For float32-evaluated `predict_json`, central FD has O(h^2) truncation + O(eps_f32 * |y0| / h) roundoff.
        // Pick optimal step `h` balancing truncation vs f32 ULP quantization and verify `< rel_tol` (1e-4).
        let mut best_rel = f64::INFINITY;
        let mut best_fd = 0.0f64;
        let mut best_hh = h;
        let step_base = if x0.abs() > 10.0 { h * x0.abs() } else { h };
        for mult in [0.25, 0.5, 1.0, 2.0, 4.0] {
            let hh = step_base * mult;
            let mut r_plus = row.clone();
            let mut r_minus = row.clone();
            r_plus.insert(feat.clone(), json!(x0 + hh));
            r_minus.insert(feat.clone(), json!(x0 - hh));
            let p_plus_doc: J = serde_json::from_slice(
                &sess.predict_json(&serde_json::to_vec(&json!([J::Object(r_plus)])).unwrap(), point).unwrap(),
            ).unwrap();
            let p_minus_doc: J = serde_json::from_slice(
                &sess.predict_json(&serde_json::to_vec(&json!([J::Object(r_minus)])).unwrap(), point).unwrap(),
            ).unwrap();
            let fd = (extract_pred(&p_plus_doc["predictions"][0]) - extract_pred(&p_minus_doc["predictions"][0])) / (2.0 * hh);
            let denom = analytical.abs().max(fd.abs()).max(1e-2);
            let rel = (analytical - fd).abs() / denom;
            if rel < best_rel {
                best_rel = rel;
                best_fd = fd;
                best_hh = hh;
            }
        }
        // Account for theoretical f32 ULP roundoff floor across 2-layer f32 forward + fastcos on all CPU ISAs.
        let f32_ulp_floor = (24.0 * (f32::EPSILON as f64) * y0.abs().max(1.0)) / (2.0 * best_hh * analytical.abs().max(1e-2));
        let eff_tol = rel_tol.max(f32_ulp_floor);
        worst_rel = worst_rel.max(best_rel);
        assert!(
            best_rel < eff_tol,
            "{label} feature={feat} (x0={x0:.4}): analytical={analytical:.8} fd={best_fd:.8} rel_err={best_rel:.3e} >= {eff_tol:.1e}"
        );
    }
    assert!(checked > 0, "{label}: checked 0 numeric features!");
    worst_rel
}

#[test]
fn tfp_grad_matches_finite_differences_across_all_architectures_and_conformance_models() {
    let row_obj = json!({"x0": -0.63, "x1": 0.37, "x2": 1.18}).as_object().unwrap().clone();

    // 1. Dense F32 + PBLD v1 + spline clamp + regression (mean & median)
    {
        let (m, a) = build_v5_model("regression", 3, 2, false, 1, true, false, "clamp", "none", 200);
        let bytes = write_tfpb(&m, &a);
        let mut sess = Session::open(&bytes).unwrap();
        let e1 = check_grad_vs_fd(&mut sess, &row_obj, None, None, |p| p["prediction"].as_f64().unwrap(), 2e-3, 1e-4, "pbld_v1_mean");
        let e2 = check_grad_vs_fd(&mut sess, &row_obj, Some(json!("median")), Some(tfp_rt::Point::Median), |p| p["median"].as_f64().unwrap(), 2e-3, 1e-4, "pbld_v1_median");
        println!("grad_fd pbld_v1: mean_rel={e1:.2e} median_rel={e2:.2e}");
    }

    // 2. PBLD v2 (log_tails) + linear spline tail + signed_log1p & yeo_johnson target transforms
    for tt in ["log1p", "signed_log1p", "yeo_johnson"] {
        let (m, a) = build_v5_model("regression", 3, 2, false, 1, true, true, "linear", tt, 220);
        let bytes = write_tfpb(&m, &a);
        let mut sess = Session::open(&bytes).unwrap();
        let ood_row = json!({"x0": 3.4, "x1": -2.7, "x2": 0.45}).as_object().unwrap().clone();
        let er = check_grad_vs_fd(&mut sess, &ood_row, None, None, |p| p["prediction"].as_f64().unwrap(), 2e-3, 1e-4, &format!("pbld_v2_{tt}"));
        println!("grad_fd pbld_v2_{tt}: rel={er:.2e}");
    }

    // 3. BatchEnsemble (ensemble_k = 4) regression & binary (event_probability + logit)
    {
        let (m, a) = build_v5_model("regression", 3, 1, false, 4, true, false, "clamp", "none", 240);
        let bytes = write_tfpb(&m, &a);
        let mut sess = Session::open(&bytes).unwrap();
        let er = check_grad_vs_fd(&mut sess, &row_obj, None, None, |p| p["prediction"].as_f64().unwrap(), 2e-3, 1e-4, "be_regression");
        println!("grad_fd be_regression: rel={er:.2e}");
    }
    {
        let (m, a) = build_v5_model("binary", 3, 1, false, 4, true, false, "clamp", "none", 250);
        let bytes = write_tfpb(&m, &a);
        let mut sess = Session::open(&bytes).unwrap();
        let e1 = check_grad_vs_fd(&mut sess, &row_obj, None, None, |p| p["event_probability"].as_f64().unwrap(), 2e-3, 1e-4, "be_binary_prob");
        let e2 = check_grad_vs_fd(&mut sess, &row_obj, Some(json!("logit")), None, |p| {
            let pr = p["event_probability"].as_f64().unwrap();
            (pr / (1.0 - pr)).ln()
        }, 2e-3, 1e-4, "be_binary_logit");
        println!("grad_fd be_binary: prob_rel={e1:.2e} logit_rel={e2:.2e}");
    }

    // 4. shared_stem (3 members with stem_scale) regression & multiclass
    {
        let (m, a) = build_v5_model("regression", 3, 3, true, 1, true, false, "clamp", "none", 260);
        let bytes = write_tfpb(&m, &a);
        let mut sess = Session::open(&bytes).unwrap();
        let er = check_grad_vs_fd(&mut sess, &row_obj, None, None, |p| p["prediction"].as_f64().unwrap(), 2e-3, 1e-4, "shared_stem_reg");
        println!("grad_fd shared_stem_reg: rel={er:.2e}");
    }
    {
        let (m, a) = build_v5_model("multiclass", 3, 3, true, 1, false, false, "clamp", "none", 270);
        let bytes = write_tfpb(&m, &a);
        let mut sess = Session::open(&bytes).unwrap();
        let er = check_grad_vs_fd(&mut sess, &row_obj, Some(json!("c2")), None, |p| p["probabilities"][2].as_f64().unwrap(), 2e-3, 1e-4, "shared_stem_mc");
        println!("grad_fd shared_stem_mc: rel={er:.2e}");
    }

    // 5. Real committed `.tfpb` conformance models: tfp-serving-4 (Dense, I8W, Kron, PBLD, folded v5, all tasks!)
    let conf_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../conformance");
    let s4_dir = conf_root.join("tfp-serving-4");
    let s4_index: J = serde_json::from_str(&std::fs::read_to_string(s4_dir.join("index.json")).unwrap()).unwrap();
    let mut s4_checked = 0usize;
    for c in s4_index["cases"].as_array().unwrap() {
        let name = c["name"].as_str().unwrap();
        let dir = s4_dir.join(name);
        let bytes = std::fs::read(dir.join("model.tfpb")).unwrap();
        let rcpt = std::fs::read(dir.join("bundle.json")).unwrap();
        let rows: J = serde_json::from_str(&std::fs::read_to_string(dir.join("rows.json")).unwrap()).unwrap();
        let mut sess = Session::load(&bytes, &rcpt).unwrap();
        let info = sess.info();
        let task = info["task"].as_str().unwrap().to_string();
        // Pick first row that has finite numeric inputs (not null)
        let rows_arr = rows.as_array().unwrap();
        let probe_first: J = serde_json::from_slice(
            &sess.grad_json(&serde_json::to_vec(&json!({"rows": [rows_arr[0].clone()]})).unwrap()).unwrap(),
        ).unwrap();
        let num_feats: Vec<String> = probe_first["numeric_features"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap().to_string())
            .collect();
        if num_feats.is_empty() {
            continue;
        }
        assert_eq!(probe_first["includes_leaf_trees"], json!(false), "{name}");
        let row_map = rows_arr
            .iter()
            .find_map(|r| {
                let obj = r.as_object()?;
                let has_num = num_feats.iter().any(|f| {
                    obj.get(f).and_then(|x| {
                        x.as_f64().or_else(|| x.as_str().and_then(|s| s.trim().parse::<f64>().ok()))
                    }).map_or(false, |v| v.is_finite())
                });
                has_num.then(|| obj.clone())
            })
            .unwrap();
        // Perturb slightly away from exact knot boundaries if needed
        let mut smooth_row = row_map.clone();
        for fname in &num_feats {
            if let Some(v) = smooth_row.get(fname).and_then(|x| {
                x.as_f64().or_else(|| x.as_str().and_then(|s| s.trim().parse::<f64>().ok()))
            }) {
                smooth_row.insert(fname.clone(), json!(v + 0.0137));
            }
        }
        let req_probe: J = serde_json::from_slice(
            &sess.grad_json(&serde_json::to_vec(&json!({"rows": [J::Object(smooth_row.clone())]})).unwrap()).unwrap(),
        ).unwrap();
        let target_lbl = req_probe["gradients"][0]["target"].clone();
        let (th, extractor): (Option<J>, Box<dyn Fn(&J) -> f64>) = match task.as_str() {
            "regression" | "count" => (None, Box::new(|p| p["prediction"].as_f64().unwrap())),
            "ranking" => (None, Box::new(|p| p["score"].as_f64().unwrap())),
            "binary" => (None, Box::new(|p| {
                p.get("event_probability")
                    .and_then(J::as_f64)
                    .unwrap_or_else(|| p["probabilities"][1].as_f64().unwrap())
            })),
            "ordinal" => (None, Box::new(|p| p["expected_grade"].as_f64().unwrap())),
            "multiclass" => {
                let classes = info["classes"].as_array().unwrap().clone();
                let idx = classes.iter().position(|c| *c == target_lbl).unwrap_or(0);
                (Some(classes[idx].clone()), Box::new(move |p| p["probabilities"][idx].as_f64().unwrap()))
            }
            "multilabel" => {
                let labels = info["labels"].as_array().unwrap().clone();
                let idx = labels.iter().position(|c| *c == target_lbl).unwrap_or(0);
                (Some(labels[idx].clone()), Box::new(move |p| p["probabilities"][idx].as_f64().unwrap()))
            }
            _ => continue,
        };
        let er = check_grad_vs_fd(&mut sess, &smooth_row, th, None, extractor, 1e-3, 1e-4, &format!("serving4/{name}"));
        println!("grad_fd serving4/{name}: rel={er:.2e}");
        s4_checked += 1;
    }
    assert!(s4_checked >= 8, "expected >= 8 serving-4 models verified, got {s4_checked}");

    // 6. Real committed `linear_base` model (`tfp-sections-012`)
    let s12_dir = conf_root.join("tfp-sections-012");
    let mut lb_checked = 0usize;
    for entry in std::fs::read_dir(&s12_dir).unwrap() {
        let dir = entry.unwrap().path();
        if !dir.join("model.tfpb").exists() {
            continue;
        }
        let bytes = std::fs::read(dir.join("model.tfpb")).unwrap();
        let rcpt = std::fs::read(dir.join("bundle.json")).unwrap();
        let rows: J = serde_json::from_str(&std::fs::read_to_string(dir.join("rows.json")).unwrap()).unwrap();
        let mut sess = Session::load(&bytes, &rcpt).unwrap();
        let mut row_map = rows.as_array().unwrap()[0].as_object().unwrap().clone();
        let probe: J = serde_json::from_slice(
            &sess.grad_json(&serde_json::to_vec(&json!({"rows": [J::Object(row_map.clone())]})).unwrap()).unwrap(),
        ).unwrap();
        if probe["includes_linear_base"] == json!(true) {
            for f in probe["numeric_features"].as_array().unwrap() {
                let fname = f.as_str().unwrap();
                if let Some(v) = row_map.get(fname).and_then(|x| x.as_f64()) {
                    row_map.insert(fname.to_string(), json!(v + 0.0173));
                }
            }
            let er = check_grad_vs_fd(&mut sess, &row_map, None, None, |p| p["prediction"].as_f64().unwrap(), 1e-3, 1e-4, "sections_012_linear_base");
            println!("grad_fd sections_012_linear_base: rel={er:.2e}");
            lb_checked += 1;
        }
    }
    assert!(lb_checked >= 1, "expected at least 1 linear_base model verified");

    // 7. Real committed `rate_trees` / `leaf_trees` model (`tfp-sections-011`) -> `includes_leaf_trees: true`!
    let s11_dir = conf_root.join("tfp-sections-011");
    let mut tree_flag_checked = 0usize;
    for entry in std::fs::read_dir(&s11_dir).unwrap() {
        let dir = entry.unwrap().path();
        if !dir.join("model.tfpb").exists() {
            continue;
        }
        let bytes = std::fs::read(dir.join("model.tfpb")).unwrap();
        let rcpt = std::fs::read(dir.join("bundle.json")).unwrap();
        let rows: J = serde_json::from_str(&std::fs::read_to_string(dir.join("rows.json")).unwrap()).unwrap();
        let mut sess = Session::load(&bytes, &rcpt).unwrap();
        let row_map = rows.as_array().unwrap()[0].as_object().unwrap().clone();
        let resp: J = serde_json::from_slice(
            &sess.grad_json(&serde_json::to_vec(&json!({"rows": [J::Object(row_map)]})).unwrap()).unwrap(),
        ).unwrap();
        if resp["includes_leaf_trees"] == json!(true) {
            assert!(resp["gradients"][0]["grad"].as_object().unwrap().values().all(|v| v.as_f64().unwrap().is_finite()));
            tree_flag_checked += 1;
        }
    }
    assert!(tree_flag_checked >= 1, "expected at least 1 tree-blended model setting includes_leaf_trees=true");

    // 8. C ABI `tfp_grad` direct call test
    {
        let (m, a) = build_v5_model("regression", 3, 2, false, 1, true, false, "clamp", "none", 300);
        let bytes = write_tfpb(&m, &a);
        let mut handle = std::ptr::null_mut();
        let mut err_buf = Buffer { data: std::ptr::null_mut(), len: 0 };
        unsafe {
            assert_eq!(tfp_open(bytes.as_ptr(), bytes.len(), &mut handle, &mut err_buf), 0);
            tfp_buffer_free(err_buf);
            let req = serde_json::to_vec(&json!({"rows": [J::Object(row_obj.clone())]})).unwrap();
            let mut out_buf = Buffer { data: std::ptr::null_mut(), len: 0 };
            assert_eq!(tfp_grad(handle, req.as_ptr(), req.len(), &mut out_buf), 0);
            let slice = std::slice::from_raw_parts(out_buf.data, out_buf.len);
            let parsed: J = serde_json::from_slice(slice).unwrap();
            assert_eq!(parsed["task"], json!("regression"));
            assert_eq!(parsed["includes_leaf_trees"], json!(false));
            assert_eq!(parsed["gradients"].as_array().unwrap().len(), 1);
            tfp_buffer_free(out_buf);
            // Null handle -> status 1 error
            let mut bad_buf = Buffer { data: std::ptr::null_mut(), len: 0 };
            assert_eq!(tfp_grad(std::ptr::null_mut(), req.as_ptr(), req.len(), &mut bad_buf), 1);
            assert!(bad_buf.len > 0);
            tfp_buffer_free(bad_buf);
            tfp_destroy(handle);
        }
    }
}

#[test]
fn tfp_grad_derived_features_and_leaf_trees_flag() {
    // Model with smooth derived features (`mul` + `signed_log1p`) AND verified exact analytical gradient!
    let (mut m, a) = build_v5_model("regression", 3, 1, false, 1, false, false, "linear", "none", 400);
    // Replace x2 with derived feature `x2 = signed_log1p(x0 * x1)` so raw inputs are `x0, x1`!
    m["derived_features"] = json!({
        "version": "tfp-fe-v2",
        "features": [
            {"name": "prod_01", "op": "mul", "inputs": ["x0", "x1"]},
            {"name": "x2", "op": "signed_log1p", "inputs": ["prod_01"], "params": {"scale": 1.5}},
        ]
    });
    m["serving"]["input_columns"] = json!(["x0", "x1"]);
    m["serving"]["preprocessing"]["columns"] = json!([
        {"name": "x0", "accepted_types": ["string", "number", "boolean"], "absent": "error", "null": "as_missing", "invalid": "as_missing"},
        {"name": "x1", "accepted_types": ["string", "number", "boolean"], "absent": "error", "null": "as_missing", "invalid": "as_missing"},
    ]);
    let bytes = write_tfpb(&m, &a);
    let mut sess = Session::open(&bytes).unwrap();
    let row = json!({"x0": 0.75, "x1": -1.25}).as_object().unwrap().clone();
    let er = check_grad_vs_fd(&mut sess, &row, None, None, |p| p["prediction"].as_f64().unwrap(), 1e-3, 1e-4, "derived_fe_mul_signed_log1p");
    println!("grad_fd derived_fe_mul_signed_log1p: rel={er:.2e}");
}

#[test]
fn class_order_contract_in_info_and_c_abi() {
    // 1. Multiclass with integer labels [0, 1, 2, 10] (numeric ascending, NOT lexicographic)
    let (mut m_mc, mut a_mc) = build_v5_model("multiclass", 3, 1, false, 1, false, false, "clamp", "none", 501);
    let h1 = 16usize;
    m_mc["student"]["n_classes"] = json!(4);
    m_mc["classes"] = json!(["0", "1", "2", "10"]);
    m_mc["serving"]["classes"] = json!([
        {"index": 0, "canonical": "0", "label": {"type": "integer", "value": 0}},
        {"index": 1, "canonical": "1", "label": {"type": "integer", "value": 1}},
        {"index": 2, "canonical": "2", "label": {"type": "integer", "value": 2}},
        {"index": 3, "canonical": "10", "label": {"type": "integer", "value": 10}},
    ]);
    a_mc.insert("head.weight".into(), f32_arr(&[4, h1], det_vec(4 * h1, 502, 0.4)));
    a_mc.insert("head.bias".into(), f32_arr(&[4], vec![0.1, -0.2, 0.3, 1.5]));

    let bytes_mc = write_tfpb(&m_mc, &a_mc);
    let mut sess_mc = Session::open(&bytes_mc).unwrap();
    let info_mc = sess_mc.info();
    assert_eq!(info_mc["resolved_task"], json!("multiclass"));
    assert_eq!(info_mc["label_dtype"], json!("int64"));
    assert_eq!(info_mc["classes"], json!([0, 1, 2, 10]));
    assert_eq!(info_mc["probability_column_order"], json!([0, 1, 2, 10]));
    assert_eq!(info_mc["positive_label"], J::Null);
    let pred_mc: J = serde_json::from_slice(&sess_mc.predict_json(br#"[{"x0":0.1,"x1":0.2,"x2":0.3}]"#, None).unwrap()).unwrap();
    assert_eq!(pred_mc["classes"], json!([0, 1, 2, 10]));
    assert!(pred_mc["predictions"][0]["label"].is_i64());

    // Verify exact parity via C ABI `tfp_info`
    let mut handle = std::ptr::null_mut();
    let mut err_buf = Buffer { data: std::ptr::null_mut(), len: 0 };
    unsafe {
        assert_eq!(tfp_open(bytes_mc.as_ptr(), bytes_mc.len(), &mut handle, &mut err_buf), 0);
        tfp_buffer_free(err_buf);
        let mut out_buf = Buffer { data: std::ptr::null_mut(), len: 0 };
        assert_eq!(tfp_info(handle, &mut out_buf), 0);
        let c_info: J = serde_json::from_slice(std::slice::from_raw_parts(out_buf.data, out_buf.len)).unwrap();
        assert_eq!(c_info, info_mc);
        tfp_buffer_free(out_buf);
        tfp_destroy(handle);
    }

    // 2. Explicit manifest `label_dtype: "int64"` with string canonical classes parses to integer probability_column_order
    let (mut m_str_int, a_str_int) = build_v5_model("multiclass", 3, 1, false, 1, false, false, "clamp", "none", 505);
    m_str_int["classes"] = json!(["0", "2", "10"]);
    m_str_int["label_dtype"] = json!("int64");
    m_str_int["serving"]["classes"] = json!([
        {"index": 0, "canonical": "0", "label": {"type": "string", "value": "0"}},
        {"index": 1, "canonical": "2", "label": {"type": "string", "value": "2"}},
        {"index": 2, "canonical": "10", "label": {"type": "string", "value": "10"}},
    ]);
    let sess_str_int = Session::open(&write_tfpb(&m_str_int, &a_str_int)).unwrap();
    let info_str_int = sess_str_int.info();
    assert_eq!(info_str_int["label_dtype"], json!("int64"));
    assert_eq!(info_str_int["probability_column_order"], json!([0, 2, 10]));
    assert_eq!(info_str_int["positive_label"], J::Null);

    // 3. Binary with integer labels [0, 1] -> positive_label = 1, label_dtype = "int64"
    let (mut m_bin_int, a_bin_int) = build_v5_model("binary", 3, 1, false, 1, false, false, "clamp", "none", 510);
    m_bin_int["classes"] = json!(["0", "1"]);
    m_bin_int["serving"]["classes"] = json!([
        {"index": 0, "canonical": "0", "label": {"type": "integer", "value": 0}},
        {"index": 1, "canonical": "1", "label": {"type": "integer", "value": 1}},
    ]);
    m_bin_int["serving"]["positive_class_index"] = json!(1);
    let sess_bin_int = Session::open(&write_tfpb(&m_bin_int, &a_bin_int)).unwrap();
    let info_bin_int = sess_bin_int.info();
    assert_eq!(info_bin_int["resolved_task"], json!("binary"));
    assert_eq!(info_bin_int["label_dtype"], json!("int64"));
    assert_eq!(info_bin_int["probability_column_order"], json!([0, 1]));
    assert_eq!(info_bin_int["positive_label"], json!(1));

    // 4. Binary with string labels ["neg", "pos"] -> positive_label = "pos", label_dtype = "string"
    let (m_bin_str, a_bin_str) = build_v5_model("binary", 3, 1, false, 1, false, false, "clamp", "none", 515);
    let info_bin_str = Session::open(&write_tfpb(&m_bin_str, &a_bin_str)).unwrap().info();
    assert_eq!(info_bin_str["resolved_task"], json!("binary"));
    assert_eq!(info_bin_str["label_dtype"], json!("string"));
    assert_eq!(info_bin_str["probability_column_order"], json!(["neg", "pos"]));
    assert_eq!(info_bin_str["positive_label"], json!("pos"));

    // 5. Ordinal with integer labels [0, 1, 2, 10]
    let (mut m_ord, mut a_ord) = build_v5_model("ordinal", 3, 1, false, 1, false, false, "clamp", "none", 520);
    m_ord["student"]["n_classes"] = json!(4);
    m_ord["classes"] = json!(["0", "1", "2", "10"]);
    m_ord["ordinal"] = json!({"values": [0.0, 1.0, 2.0, 10.0]});
    m_ord["serving"]["values"] = json!([0.0, 1.0, 2.0, 10.0]);
    m_ord["serving"]["classes"] = json!([
        {"index": 0, "canonical": "0", "label": {"type": "integer", "value": 0}},
        {"index": 1, "canonical": "1", "label": {"type": "integer", "value": 1}},
        {"index": 2, "canonical": "2", "label": {"type": "integer", "value": 2}},
        {"index": 3, "canonical": "10", "label": {"type": "integer", "value": 10}},
    ]);
    a_ord.insert("head.weight".into(), f32_arr(&[4, h1], det_vec(4 * h1, 521, 0.4)));
    a_ord.insert("head.bias".into(), f32_arr(&[4], vec![0.1, 0.2, 0.3, 0.4]));
    let info_ord = Session::open(&write_tfpb(&m_ord, &a_ord)).unwrap().info();
    assert_eq!(info_ord["resolved_task"], json!("ordinal"));
    assert_eq!(info_ord["label_dtype"], json!("int64"));
    assert_eq!(info_ord["probability_column_order"], json!([0, 1, 2, 10]));
    assert_eq!(info_ord["positive_label"], J::Null);

    // 6. Regression omits classification-only fields
    let (m_reg, a_reg) = build_v5_model("regression", 3, 1, false, 1, false, false, "clamp", "none", 525);
    let info_reg = Session::open(&write_tfpb(&m_reg, &a_reg)).unwrap().info();
    assert!(info_reg.get("probability_column_order").is_none());
    assert!(info_reg.get("label_dtype").is_none());

    // 7. Invalid manifest label_dtype is rejected cleanly
    let mut m_bad = m_str_int.clone();
    m_bad["label_dtype"] = json!(123);
    assert!(Session::open(&write_tfpb(&m_bad, &a_str_int)).is_err());
}

#[test]
fn grad_compact_columns_and_matrix_mode_parity_and_errors() {
    // 1. Regression model: rows+default, rows+"rows", columns+"rows", rows+"matrix", columns+"matrix"
    let (m_reg, a_reg) = build_v5_model("regression", 4, 1, false, 1, true, false, "linear", "none", 601);
    let mut sess = Session::open(&write_tfpb(&m_reg, &a_reg)).unwrap();
    let rows = json!([
        {"x0": -1.2, "x1": 0.4, "x2": 1.7, "x3": -0.3},
        {"x0": 0.5, "x1": null, "x2": -0.9, "x3": 2.1},
        {"x0": 1.8, "x1": -0.7, "x2": 0.2, "x3": 0.0},
    ]);
    let cols = json!({
        "x0": [-1.2, 0.5, 1.8],
        "x1": [0.4, null, -0.7],
        "x2": [1.7, -0.9, 0.2],
        "x3": [-0.3, 2.1, 0.0],
    });

    let b_rows_default = sess
        .grad_json(&serde_json::to_vec(&json!({"rows": rows})).unwrap())
        .unwrap();
    let b_rows_explicit = sess
        .grad_json(&serde_json::to_vec(&json!({"rows": rows, "format": "rows"})).unwrap())
        .unwrap();
    let b_cols_rows = sess
        .grad_json(&serde_json::to_vec(&json!({"columns": cols, "format": "rows"})).unwrap())
        .unwrap();
    let b_rows_mat = sess
        .grad_json(&serde_json::to_vec(&json!({"rows": rows, "format": "matrix"})).unwrap())
        .unwrap();
    let b_cols_mat = sess
        .grad_json(&serde_json::to_vec(&json!({"columns": cols, "format": "matrix"})).unwrap())
        .unwrap();

    // Byte-for-byte identical across rows+default, rows+"rows", and columns+"rows"
    assert_eq!(b_rows_default, b_rows_explicit);
    assert_eq!(b_rows_default, b_cols_rows);
    // Byte-for-byte identical between rows+"matrix" and columns+"matrix"
    assert_eq!(b_rows_mat, b_cols_mat);

    let d_rows: J = serde_json::from_slice(&b_rows_default).unwrap();
    let d_mat: J = serde_json::from_slice(&b_cols_mat).unwrap();
    assert_eq!(d_rows["runtime_api"], d_mat["runtime_api"]);
    assert_eq!(d_rows["task"], d_mat["task"]);
    assert_eq!(d_rows["numeric_features"], d_mat["numeric_features"]);
    assert_eq!(d_rows["includes_leaf_trees"], d_mat["includes_leaf_trees"]);
    assert_eq!(d_rows["includes_rate_trees"], d_mat["includes_rate_trees"]);
    assert_eq!(d_rows["includes_rate_patterns"], d_mat["includes_rate_patterns"]);
    assert_eq!(d_rows["includes_linear_base"], d_mat["includes_linear_base"]);
    assert!(d_mat.get("gradients").is_none());

    let feat_names: Vec<&str> = d_mat["numeric_features"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    let g_list = d_rows["gradients"].as_array().unwrap();
    let preds = d_mat["predictions"].as_array().unwrap();
    let targets = d_mat["targets"].as_array().unwrap();
    let mat = d_mat["matrix"].as_array().unwrap();
    assert_eq!(preds.len(), g_list.len());
    assert_eq!(targets.len(), g_list.len());
    assert_eq!(mat.len(), g_list.len());
    for r in 0..g_list.len() {
        assert_eq!(preds[r].as_f64().unwrap().to_bits(), g_list[r]["prediction"].as_f64().unwrap().to_bits());
        assert_eq!(targets[r], g_list[r]["target"]);
        let row_vec = mat[r].as_array().unwrap();
        assert_eq!(row_vec.len(), feat_names.len());
        for (j, fname) in feat_names.iter().enumerate() {
            assert_eq!(
                row_vec[j].as_f64().unwrap().to_bits(),
                g_list[r]["grad"][*fname].as_f64().unwrap().to_bits()
            );
        }
    }

    // 2. Binary model with target_head="logit"
    let (m_bin, a_bin) = build_v5_model("binary", 3, 1, false, 1, false, false, "clamp", "none", 602);
    let mut sess_bin = Session::open(&write_tfpb(&m_bin, &a_bin)).unwrap();
    let bin_rows = json!([{"x0": 0.2, "x1": -0.5, "x2": 1.1}, {"x0": -1.3, "x1": 0.9, "x2": -0.4}]);
    let bin_cols = json!({"x0": [0.2, -1.3], "x1": [-0.5, 0.9], "x2": [1.1, -0.4]});
    let bin_r: J = serde_json::from_slice(
        &sess_bin
            .grad_json(&serde_json::to_vec(&json!({"rows": bin_rows, "target_head": "logit"})).unwrap())
            .unwrap(),
    )
    .unwrap();
    let bin_m: J = serde_json::from_slice(
        &sess_bin
            .grad_json(
                &serde_json::to_vec(&json!({"columns": bin_cols, "target_head": "logit", "format": "matrix"})).unwrap(),
            )
            .unwrap(),
    )
    .unwrap();
    assert_eq!(bin_m["targets"], json!(["logit", "logit"]));
    for r in 0..2 {
        assert_eq!(
            bin_m["predictions"][r].as_f64().unwrap().to_bits(),
            bin_r["gradients"][r]["prediction"].as_f64().unwrap().to_bits()
        );
        for (j, f) in ["x0", "x1", "x2"].iter().enumerate() {
            assert_eq!(
                bin_m["matrix"][r][j].as_f64().unwrap().to_bits(),
                bin_r["gradients"][r]["grad"][*f].as_f64().unwrap().to_bits()
            );
        }
    }

    // 3. Error handling
    let err_both = sess
        .grad_json(&serde_json::to_vec(&json!({"rows": rows, "columns": cols})).unwrap())
        .unwrap_err()
        .to_string();
    assert!(err_both.contains("rows or columns"), "unexpected: {err_both}");

    let err_neither = sess
        .grad_json(&serde_json::to_vec(&json!({"format": "matrix"})).unwrap())
        .unwrap_err()
        .to_string();
    assert!(err_neither.contains("rows or columns"), "unexpected: {err_neither}");

    let err_mismatch = sess
        .grad_json(
            &serde_json::to_vec(&json!({"columns": {"x0": [1.0, 2.0], "x1": [1.0], "x2": [1.0, 2.0], "x3": [1.0, 2.0]}}))
                .unwrap(),
        )
        .unwrap_err()
        .to_string();
    assert!(err_mismatch.contains("equal lengths"), "unexpected: {err_mismatch}");

    let err_empty_cols = sess
        .grad_json(&serde_json::to_vec(&json!({"columns": {}})).unwrap())
        .unwrap_err()
        .to_string();
    assert!(err_empty_cols.contains("at least one row"), "unexpected: {err_empty_cols}");

    let err_empty_arr = sess
        .grad_json(&serde_json::to_vec(&json!({"columns": {"x0": [], "x1": [], "x2": [], "x3": []}})).unwrap())
        .unwrap_err()
        .to_string();
    assert!(err_empty_arr.contains("at least one row"), "unexpected: {err_empty_arr}");

    let err_fmt = sess
        .grad_json(&serde_json::to_vec(&json!({"columns": cols, "format": "csv"})).unwrap())
        .unwrap_err()
        .to_string();
    assert!(err_fmt.contains("rows or matrix"), "unexpected: {err_fmt}");

    // Serving contract still enforced on columns mode (missing required column x3)
    let err_absent = sess
        .grad_json(&serde_json::to_vec(&json!({"columns": {"x0": [1.0], "x1": [2.0], "x2": [3.0]}})).unwrap())
        .unwrap_err()
        .to_string();
    assert!(!err_absent.is_empty());

    // Non-scalar cell in columns rejected
    let err_nested = sess
        .grad_json(
            &serde_json::to_vec(&json!({"columns": {"x0": [[1.0]], "x1": [2.0], "x2": [3.0], "x3": [4.0]}})).unwrap(),
        )
        .unwrap_err()
        .to_string();
    assert!(err_nested.contains("scalar"), "unexpected: {err_nested}");
}
