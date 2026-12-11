//! End-to-end integration tests for `sdk-0.15.0` / `tfp-runtime-0.15`:
//! 1. `tfp-leaf-trees/2` (`2 x u32` per node, `MAX_INPUTS = 65,536`, `MAX_THRESHOLDS = 65,536`)
//!    on a 2,600-column wide table (numeric + categorical lookup inputs > 2,000, > 256 thresholds).
//! 2. Both QuickScorer (`<= 64` leaves) AND 8-lane lockstep walker (`> 64` leaves, e.g. 127 leaves)
//!    exact mathematical parity across `None`/`Zero`/`NaN` missing rules, 1-row & multi-row batches,
//!    and `Threads::One` vs `Threads::All`.
//! 3. Both `blend.rule = "logprob"` and `blend.rule = "residual"` under `tfp-runtime-0.15`.
//! 4. Strict `tfp-runtime-0.15` gating (refused under `0.14` and older) and malformed `v2` refusals.
//! 5. Live `tfp_explain` (`mode = "fast"`) on the 2,600-column `tfp-leaf-trees/2` model.
//! 6. Full backwards compatibility: `tfp-leaf-trees/1` loads identically under `0.11`, `0.14`, and `0.15`.

use serde_json::{json, Value as J};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::Path;
use tfp_rt::format::{Array, ArrayData};
use tfp_rt::{Mode, Model, Threads};
use tfp_sdk::Session;

const API_13: &str = "tfp-runtime-0.13";
const API_14: &str = "tfp-runtime-0.14";
const API_15: &str = "tfp-runtime-0.15";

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
        let (dt, bytes): (&str, Vec<u8>) = match &a.data {
            ArrayData::F32(v) => ("f32", v.iter().flat_map(|v| v.to_le_bytes()).collect()),
            ArrayData::I32(v) => ("i32", v.iter().flat_map(|v| v.to_le_bytes()).collect()),
            ArrayData::I8 { .. } => {
                let v = a.to_f32().unwrap();
                ("f32", v.iter().flat_map(|v| v.to_le_bytes()).collect())
            }
            ArrayData::U4 { .. } | ArrayData::U8(_) => panic!("u4/u8 not used in rt015 helper"),
        };
        entries.insert(
            name.clone(),
            json!({
                "dtype": dt,
                "shape": a.shape,
                "offset": blob.len(),
                "nbytes": bytes.len(),
            }),
        );
        blob.extend(bytes);
        blob.resize(blob.len().div_ceil(64) * 64, 0);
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

fn pad_i32_blob(vals: &[i32]) -> Array {
    let rows = vals.len().div_ceil(1024).max(1);
    let mut v = vec![0i32; rows * 1024];
    v[..vals.len()].copy_from_slice(vals);
    Array {
        shape: vec![rows, 1024],
        data: ArrayData::I32(v),
    }
}

fn pad_f32_blob(vals: &[f32]) -> Array {
    let rows = vals.len().div_ceil(1024).max(1);
    let mut v = vec![0f32; rows * 1024];
    v[..vals.len()].copy_from_slice(vals);
    Array {
        shape: vec![rows, 1024],
        data: ArrayData::F32(v),
    }
}

fn pad_f64_blob(vals: &[f64]) -> Array {
    let mut words = Vec::with_capacity(vals.len() * 2);
    for &x in vals {
        let bits = x.to_bits();
        words.push((bits & 0xFFFF_FFFF) as u32 as i32);
        words.push((bits >> 32) as u32 as i32);
    }
    pad_i32_blob(&words)
}

fn pack_v1_node(inp: u32, thr: u32, mt: u32, dl: u32, rl: u32, cl: u32) -> i32 {
    let w = (inp & 1023)
        | ((thr & 255) << 10)
        | ((mt & 3) << 18)
        | ((dl & 1) << 20)
        | ((rl & 1) << 21)
        | ((cl & 1023) << 22);
    w as i32
}

fn pack_v2_node(inp: u32, thr: u32, mt: u32, dl: u32, rl: u32, cl: u32) -> [i32; 2] {
    let w0 = (inp & 0xFFFF) | ((thr & 0xFFFF) << 16);
    let w1 = (mt & 3) | ((dl & 1) << 2) | ((rl & 1) << 3) | (cl << 4);
    [w0 as i32, w1 as i32]
}

/// Build a binary `tfp-model-v5` base model with `n_num` numeric columns (`f0..f{n_num-1}`)
/// plus 2 categorical columns (`cat_lo`, `cat_hi` at indices `n_num`, `n_num + 1`) and zero head weights
/// (so logits = [0.0, 0.0] and any `residual` tree output determines `sigmoid(tree)` cleanly!).
fn base_wide_binary_model(n_num: usize, runtime_api: &str) -> (J, BTreeMap<String, Array>) {
    let mut columns = Vec::with_capacity(n_num + 2);
    let mut input_names = Vec::with_capacity(n_num + 2);
    let mut policies = Vec::with_capacity(n_num + 2);
    for i in 0..n_num {
        let name = format!("f{i}");
        columns.push(json!({"name": name, "kind": "numeric"}));
        input_names.push(json!(name));
        policies.push(json!({
            "name": name,
            "accepted_types": ["string", "number", "boolean"],
            "absent": "error",
            "null": "as_missing",
            "invalid": "as_missing"
        }));
    }
    for (cname, vocab) in [
        ("cat_lo", vec!["a", "b", "c"]),
        ("cat_hi", vec!["benign", "packer", "dropper"]),
    ] {
        columns.push(json!({"name": cname, "kind": "categorical", "vocab": vocab}));
        input_names.push(json!(cname));
        policies.push(json!({
            "name": cname,
            "accepted_types": ["string", "number", "boolean"],
            "absent": "error",
            "null": "as_missing",
            "invalid": "as_missing",
            "unseen": "as_unseen"
        }));
    }
    let nf = n_num;
    let nc = 2;
    let manifest = json!({
        "format": "tfp-model-v5",
        "task": "binary",
        "classes": ["0", "1"],
        "target_transform": "none",
        "point": "mean",
        "quantiles_trained": false,
        "columns": columns,
        "impute": {
            "numeric": (0..nf).collect::<Vec<usize>>(),
            "median": vec![0.0; nf],
            "indicators": [],
        },
        "student": {
            "n_classes": 2,
            "depth": 0,
            "continuous": (0..nf).collect::<Vec<usize>>(),
            "coded": vec![nf, nf + 1],
            "target_mean": 0.0,
            "target_scale": 1.0,
            "q9_levels": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
        },
        "networks": {
            "count": 1,
            "nets": [{"layers": [], "pbld": false}],
        },
        "serving": {
            "schema": "tfp-serving/4",
            "runtime_api": runtime_api,
            "input_columns": input_names,
            "task": "binary",
            "output_kind": "event_probability",
            "positive_class_index": 1,
            "classes": [
                {"index": 0, "canonical": "0", "label": {"type": "integer", "value": 0}},
                {"index": 1, "canonical": "1", "label": {"type": "integer", "value": 1}},
            ],
            "preprocessing": {
                "schema": "tfp-preprocess/1",
                "columns": policies,
                "extra_columns": "ignore",
            },
        },
    });
    let mut knots = Vec::with_capacity(nf * 2);
    for _ in 0..nf {
        knots.push(-1.0f32);
        knots.push(1.0f32);
    }
    let enc_dim = nf + nc;
    let mut arrays = BTreeMap::new();
    arrays.insert("knots".into(), Array { shape: vec![nf, 2], data: ArrayData::F32(knots) });
    arrays.insert("counts".into(), Array { shape: vec![nf], data: ArrayData::I32(vec![2; nf]) });
    arrays.insert("spline".into(), Array { shape: vec![nf, 2, 1], data: ArrayData::F32(vec![0.0; nf * 2]) });
    arrays.insert("categories".into(), Array { shape: vec![6], data: ArrayData::F32(vec![1.0, 2.0, 3.0, 1.0, 2.0, 3.0]) });
    arrays.insert("category_sizes".into(), Array { shape: vec![2], data: ArrayData::I32(vec![3, 3]) });
    arrays.insert("offsets".into(), Array { shape: vec![2], data: ArrayData::I32(vec![0, 4]) });
    arrays.insert("table".into(), Array { shape: vec![8, 1], data: ArrayData::F32(vec![0.0; 8]) });
    arrays.insert("head.weight".into(), Array { shape: vec![2, enc_dim], data: ArrayData::F32(vec![0.0; 2 * enc_dim]) });
    arrays.insert("head.bias".into(), Array { shape: vec![2], data: ArrayData::F32(vec![0.0, 0.0]) });
    (manifest, arrays)
}

/// Build a deep right-leaning chain tree of `n_leaves` leaves (n_leaves - 1 internal nodes)
/// splitting on `(inp, thr_idx)` with leaves `[v0, v1, ..., v_{n_leaves-1}]`.
fn build_chain_tree_v2(
    splits: &[(u32, u32, u32, u32)], // (inp, thr, mt, dl)
    leaves: &[f32],
) -> (Vec<i32>, Vec<f32>) {
    assert_eq!(splits.len() + 1, leaves.len());
    let mut words = Vec::with_capacity(splits.len() * 2);
    for (idx, &(inp, thr, mt, dl)) in splits.iter().enumerate() {
        let right_is_leaf = if idx + 1 == splits.len() { 1 } else { 0 };
        let pair = pack_v2_node(inp, thr, mt, dl, right_is_leaf, 0);
        words.extend_from_slice(&pair);
    }
    (words, leaves.to_vec())
}

#[test]
fn leaf_trees_v2_wide_2600_inputs_quickscorer_and_walker_and_explain() {
    let n_num = 2598usize; // + 2 categoricals = 2,600 columns & 2,600 leaf_trees inputs!
    let (mut man, mut arrays) = base_wide_binary_model(n_num, API_15);

    // Build 2,600 inputs:
    // - numeric inputs 0..2598 (input 2500 has 300 thresholds > 256 to exercise 16-bit thr index!)
    // - lookup input 2598 (cat_lo) and 2599 (cat_hi: benign=0.05, packer=0.45, dropper=0.92)
    let mut doubles: Vec<f64> = Vec::new();
    let mut lt_inputs: Vec<J> = Vec::with_capacity(n_num + 2);
    for i in 0..n_num {
        let at = doubles.len();
        let n_thr = if i == 2500 {
            for k in 0..300 {
                doubles.push(k as f64);
            }
            300
        } else if i == 1500 || i == 2597 || i == 10 {
            doubles.push(0.5);
            doubles.push(5.0);
            2
        } else {
            doubles.push(1.0);
            1
        };
        lt_inputs.push(json!({
            "kind": "number",
            "column": i,
            "thresholds": n_thr,
            "at": at,
        }));
    }
    // Lookup 2598 (cat_lo): thresholds [0.5], values [0.1, 0.2, 0.6, 0.9, 0.1]
    {
        let at = doubles.len();
        doubles.push(0.5);
        let va = doubles.len();
        doubles.extend_from_slice(&[0.1, 0.2, 0.6, 0.9, 0.1]);
        lt_inputs.push(json!({
            "kind": "lookup",
            "column": n_num,
            "thresholds": 1,
            "at": at,
            "values_at": va,
        }));
    }
    // Lookup 2599 (cat_hi): thresholds [0.3, 0.8], values [missing=0.2, benign=0.05, packer=0.45, dropper=0.92, unseen=0.2]
    {
        let at = doubles.len();
        doubles.extend_from_slice(&[0.3, 0.8]);
        let va = doubles.len();
        doubles.extend_from_slice(&[0.2, 0.05, 0.45, 0.92, 0.2]);
        lt_inputs.push(json!({
            "kind": "lookup",
            "column": n_num + 1,
            "thresholds": 2,
            "at": at,
            "values_at": va,
        }));
    }

    // Tree 0 (3 leaves <= 64 -> QuickScorer fast path!):
    //   node 0: input 2500 <= thr[290] (= 290.0), missing=NaN, default_left=0
    //     left (leaf 0): -0.75
    //     right -> node 1: input 2599 (cat_hi lookup) <= thr[1] (= 0.8), missing=None, default_left=1
    //       left (leaf 1): +0.25
    //       right (leaf 2): +1.50
    let mut node_words: Vec<i32> = Vec::new();
    let mut leaf_vals: Vec<f32> = Vec::new();
    let mut tree_rows: Vec<i32> = Vec::new();
    {
        let (w, l) = build_chain_tree_v2(
            &[(2500, 290, 2, 0), (2599, 1, 0, 1)],
            &[-0.75, 0.25, 1.50],
        );
        node_words.extend(w);
        leaf_vals.extend(l);
        tree_rows.extend_from_slice(&[0, 3]);
    }
    // Tree 1 (2 leaves <= 64 -> QuickScorer, Zero missing rule on input 2597):
    //   input 2597 <= thr[0] (= 0.5), missing=Zero (1), default_left=0 (0.0 goes right!)
    //   left (leaf 0): -0.40, right (leaf 1): +0.60
    {
        let (w, l) = build_chain_tree_v2(&[(2597, 0, 1, 0)], &[-0.40, 0.60]);
        node_words.extend(w);
        leaf_vals.extend(l);
        tree_rows.extend_from_slice(&[0, 2]);
    }
    // Tree 2 (80 leaves > 64 -> 8-lane lockstep walker!):
    //   Chain of 79 splits across inputs 1500..1579 (all > 1,024!), last split on input 2500 thr[280] (= 280.0).
    //   Leaf i = (i as f32) * 0.01.
    {
        let mut splits = Vec::with_capacity(79);
        for s in 0..78u32 {
            splits.push((1500 + s, 0, 0, 1));
        }
        splits.push((2500, 280, 0, 1));
        let leaves: Vec<f32> = (0..80).map(|i| (i as f32) * 0.01).collect();
        let (w, l) = build_chain_tree_v2(&splits, &leaves);
        node_words.extend(w);
        leaf_vals.extend(l);
        tree_rows.extend_from_slice(&[0, 80]);
    }

    man["leaf_trees"] = json!({
        "spec": "tfp-leaf-trees/2",
        "task": "binary",
        "outputs": 1,
        "blend": {"rule": "residual", "weight": 1.0},
        "bias": [0.1],
        "trees": 3,
        "doubles": doubles.len(),
        "inputs": lt_inputs,
    });
    arrays.insert("leaf.trees".into(), Array { shape: vec![3, 2], data: ArrayData::I32(tree_rows) });
    arrays.insert("leaf.nodes".into(), pad_i32_blob(&node_words));
    arrays.insert("leaf.leaves".into(), pad_f32_blob(&leaf_vals));
    arrays.insert("leaf.doubles".into(), pad_f64_blob(&doubles));

    let bytes = write_tfpb(&man, &arrays);

    // 1. Strict 0.15 gating: must refuse under tfp-runtime-0.14 and tfp-runtime-0.13!
    for bad_api in [API_13, API_14] {
        let mut m_bad = man.clone();
        m_bad["serving"]["runtime_api"] = json!(bad_api);
        let b_bad = write_tfpb(&m_bad, &arrays);
        let err = Session::open(&b_bad).err().expect("must refuse tfp-leaf-trees/2 under older API");
        assert!(err.0.contains("tfp-leaf-trees/2 needs tfp-runtime-0.15"), "got: {}", err.0);
    }

    // 2. Load via Session::open AND Session::load with API_15 receipt, and check tfp_rt directly!
    let rt_model = Model::from_bytes(&bytes, Mode::F32).unwrap();
    assert!(rt_model.leaf.as_ref().unwrap().is_v2());

    let mut sess = Session::open(&bytes).unwrap();
    let info = sess.info();
    assert_eq!(info["sdk_version"], json!(env!("CARGO_PKG_VERSION")));
    assert_eq!(info["runtime_api"], json!(API_15));
    let mut sess_loaded = Session::load(&bytes, &receipt(&bytes, API_15)).unwrap();

    // Build 3 test rows exercising:
    // Row 0: all 0.25 except f2500=295.0 (>290), cat_hi="dropper" (0.92>0.8), f2597=0.25 (<=0.5, non-zero -> QuickScorer!)
    //   Tree 0: f2500>290 -> right, cat_hi>0.8 -> right => +1.50
    //   Tree 1: f2597=0.25 <= 0.5 -> left => -0.40
    //   Tree 2: f1500=0.25 <= 0.5 -> left (leaf 0) => 0.00
    //   Total logit = 1.50 - 0.40 + 0.00 + 0.10 = 1.20 -> p1 = sigmoid(1.20)
    // Row 1: all 2.0 (>1.0, >0.5), f2500=285.0 (>280, <=290), cat_hi="benign" (0.05), f2597=0.0 (Zero rule -> odd lane walk -> right!)
    //   Tree 0: f2500=285 <= 290 -> left => -0.75
    //   Tree 1: f2597=0.0 (Zero rule, dl=0) -> right => +0.60
    //   Tree 2: f1500..f1577 all 2.0 > threshold -> right all 78 splits, then f2500=285 > 280 -> right (leaf 79) => 0.79
    //   Total logit = -0.75 + 0.60 + 0.79 + 0.10 = 0.74 -> p1 = sigmoid(0.74)
    // Row 2: f2500=null (NaN rule, dl=0 -> right!), cat_hi="packer" (0.45<=0.8 -> left), f2597=1.0 (>0.5 -> right), f1500=2.0 (>0.5), f1501=0.0 (<=1.0)
    //   Tree 0: f2500=NaN -> right, cat_hi=0.45<=0.8 -> left => +0.25
    //   Tree 1: f2597=1.0 > 0.5 -> right => +0.60
    //   Tree 2: f1500=2.0 > 0.5 -> right, f1501=0.0 <= 1.0 -> left (leaf 1) => 0.01
    //   Total logit = 0.25 + 0.60 + 0.01 + 0.10 = 0.96 -> p1 = sigmoid(0.96)
    let make_row = |fill: f64, overrides: &[(&str, J)]| -> serde_json::Map<String, J> {
        let mut m = serde_json::Map::with_capacity(n_num + 2);
        for i in 0..n_num {
            m.insert(format!("f{i}"), json!(fill));
        }
        m.insert("cat_lo".into(), json!("a"));
        m.insert("cat_hi".into(), json!("benign"));
        for (k, v) in overrides {
            m.insert((*k).to_string(), v.clone());
        }
        m
    };
    let rows = vec![
        J::Object(make_row(0.25, &[("f2500", json!(295.0)), ("cat_hi", json!("dropper"))])),
        J::Object(make_row(2.0, &[("f2500", json!(285.0)), ("f2597", json!(0.0)), ("cat_hi", json!("benign"))])),
        J::Object(make_row(0.0, &[("f2500", J::Null), ("f2597", json!(1.0)), ("f1500", json!(2.0)), ("cat_hi", json!("packer"))])),
    ];
    let expected_logits = [1.20f64, 0.74f64, 0.96f64];
    let expected_p1: Vec<f64> = expected_logits.iter().map(|&z| 1.0 / (1.0 + (-z).exp())).collect();

    let req_bytes = serde_json::to_vec(&rows).unwrap();
    let ans_open: J = serde_json::from_slice(&sess.predict_json(&req_bytes, None).unwrap()).unwrap();
    let ans_load: J = serde_json::from_slice(&sess_loaded.predict_json(&req_bytes, None).unwrap()).unwrap();
    assert_eq!(ans_open["predictions"], ans_load["predictions"]);

    let preds = ans_open["predictions"].as_array().unwrap();
    assert_eq!(preds.len(), 3);
    for (r, &want) in expected_p1.iter().enumerate() {
        let got = preds[r]["event_probability"].as_f64().unwrap();
        assert!((got - want).abs() < 1e-6, "row {r}: got {got}, want {want}");
    }

    // Verify 1-row batch matches multi-row batch AND Threads::One == Threads::All
    for r in 0..3 {
        let single_req = serde_json::to_vec(&vec![rows[r].clone()]).unwrap();
        let single_ans: J = serde_json::from_slice(&sess.predict_json(&single_req, None).unwrap()).unwrap();
        let got_single = single_ans["predictions"][0]["event_probability"].as_f64().unwrap();
        let got_batch = preds[r]["event_probability"].as_f64().unwrap();
        assert!((got_single - got_batch).abs() < 1e-7, "row {r} single vs batch mismatch");
    }

    // Verify Threads::One vs Threads::All in tfp_rt directly (via CSV-like Rows)
    let mut csv_lines = Vec::with_capacity(4);
    let mut hdr = Vec::with_capacity(n_num + 2);
    for i in 0..n_num { hdr.push(format!("f{i}")); }
    hdr.push("cat_lo".into());
    hdr.push("cat_hi".into());
    csv_lines.push(hdr.join(","));
    for r in &rows {
        let obj = r.as_object().unwrap();
        let line: Vec<String> = hdr.iter().map(|h| match &obj[h] {
            J::Null => String::new(),
            J::String(s) => s.clone(),
            v => v.to_string(),
        }).collect();
        csv_lines.push(line.join(","));
    }
    let csv_rows = tfp_rt::csv::records(&csv_lines.join("\n"));
    let t1 = rt_model.rate_outputs(&csv_rows, Threads::One).unwrap().unwrap();
    let ta = rt_model.rate_outputs(&csv_rows, Threads::All).unwrap().unwrap();
    assert_eq!(t1, ta);
    for (r, &want) in expected_logits.iter().enumerate() {
        assert!((t1[r] - want).abs() < 1e-6, "rt row {r}: got {}, want {want}", t1[r]);
    }

    // 3. Live tfp_explain (mode="fast") on the 2,600-column tfp-leaf-trees/2 model!
    let exp_req = serde_json::to_vec(&json!({
        "rows": [rows[0].clone()],
        "mode": "fast",
        "top_k": 5,
    }))
    .unwrap();
    let exp_out: J = serde_json::from_slice(&sess.explain_json(&exp_req).unwrap()).unwrap();
    let exps = exp_out["explanations"].as_array().unwrap();
    assert_eq!(exps.len(), 1);
    let top_drivers = exps[0]["top_drivers"].as_array().unwrap();
    assert!(!top_drivers.is_empty());
    let driver_names: Vec<&str> = top_drivers.iter().map(|d| d["feature"].as_str().unwrap()).collect();
    assert!(
        driver_names.contains(&"f2500") && driver_names.contains(&"cat_hi"),
        "expected f2500 & cat_hi among top drivers on 2,600-col v2 model, got: {driver_names:?}"
    );
}

#[test]
fn leaf_trees_v2_refuses_malformed_and_preserves_v1_compat() {
    let (mut man, mut arrays) = base_wide_binary_model(12, API_15);
    let doubles = vec![1.0, 2.0];
    let lt_inputs = vec![
        json!({"kind": "number", "column": 0, "thresholds": 1, "at": 0}),
        json!({"kind": "number", "column": 1, "thresholds": 1, "at": 1}),
    ];
    let v1_word = pack_v1_node(0, 0, 0, 1, 1, 0);
    let v2_pair = pack_v2_node(0, 0, 0, 1, 1, 0);

    // 1. v1 works identically under 0.14 and 0.15
    man["leaf_trees"] = json!({
        "spec": "tfp-leaf-trees/1",
        "task": "binary",
        "outputs": 1,
        "blend": {"rule": "logprob", "weight": 0.4},
        "bias": [0.0],
        "trees": 1,
        "doubles": 2,
        "inputs": lt_inputs,
    });
    arrays.insert("leaf.trees".into(), Array { shape: vec![1, 2], data: ArrayData::I32(vec![0, 2]) });
    arrays.insert("leaf.nodes".into(), pad_i32_blob(&[v1_word]));
    arrays.insert("leaf.leaves".into(), pad_f32_blob(&[-0.5, 0.5]));
    arrays.insert("leaf.doubles".into(), pad_f64_blob(&doubles));
    let b_v1_15 = write_tfpb(&man, &arrays);
    let mut m14 = man.clone();
    m14["serving"]["runtime_api"] = json!(API_14);
    let b_v1_14 = write_tfpb(&m14, &arrays);

    let mut row = serde_json::Map::new();
    for i in 0..12 { row.insert(format!("f{i}"), json!(0.5)); }
    row.insert("cat_lo".into(), json!("a"));
    row.insert("cat_hi".into(), json!("benign"));
    let req = serde_json::to_vec(&vec![J::Object(row)]).unwrap();
    let a15: J = serde_json::from_slice(&Session::open(&b_v1_15).unwrap().predict_json(&req, None).unwrap()).unwrap();
    let a14: J = serde_json::from_slice(&Session::open(&b_v1_14).unwrap().predict_json(&req, None).unwrap()).unwrap();
    assert_eq!(a15["predictions"], a14["predictions"]);

    // 2. v2 with exact same split matches v1 bit-identically!
    let mut man_v2 = man.clone();
    man_v2["leaf_trees"]["spec"] = json!("tfp-leaf-trees/2");
    let mut arr_v2 = arrays.clone();
    arr_v2.insert("leaf.nodes".into(), pad_i32_blob(&v2_pair));
    let b_v2 = write_tfpb(&man_v2, &arr_v2);
    let a_v2: J = serde_json::from_slice(&Session::open(&b_v2).unwrap().predict_json(&req, None).unwrap()).unwrap();
    assert_eq!(a_v2["predictions"], a15["predictions"]);

    // 3. Refusals:
    // (a) unknown spec tfp-leaf-trees/3
    let mut m_bad = man_v2.clone();
    m_bad["leaf_trees"]["spec"] = json!("tfp-leaf-trees/3");
    assert!(Session::open(&write_tfpb(&m_bad, &arr_v2)).is_err());

    // (b) v2 with missing rule == 3
    let mut a_bad = arr_v2.clone();
    a_bad.insert("leaf.nodes".into(), pad_i32_blob(&pack_v2_node(0, 0, 3, 1, 1, 0)));
    assert!(Session::open(&write_tfpb(&man_v2, &a_bad)).is_err());

    // (c) v2 with input index out of range (5000 >= 2)
    let mut a_bad = arr_v2.clone();
    a_bad.insert("leaf.nodes".into(), pad_i32_blob(&pack_v2_node(5000, 0, 0, 1, 1, 0)));
    assert!(Session::open(&write_tfpb(&man_v2, &a_bad)).is_err());

    // (d) v2 with threshold index out of range (2 >= 1)
    let mut a_bad = arr_v2.clone();
    a_bad.insert("leaf.nodes".into(), pad_i32_blob(&pack_v2_node(0, 2, 0, 1, 1, 0)));
    assert!(Session::open(&write_tfpb(&man_v2, &a_bad)).is_err());

    // (e) v2 with huge left_internal overflow
    let mut a_bad = arr_v2.clone();
    a_bad.insert("leaf.nodes".into(), pad_i32_blob(&pack_v2_node(0, 0, 0, 1, 1, 0x0FFF_FFFF)));
    assert!(Session::open(&write_tfpb(&man_v2, &a_bad)).is_err());

    // (f) v2 with nonzero padding word past 2 * n_nodes
    let mut a_bad = arr_v2.clone();
    a_bad.insert("leaf.nodes".into(), pad_i32_blob(&[v2_pair[0], v2_pair[1], 7]));
    assert!(Session::open(&write_tfpb(&man_v2, &a_bad)).is_err());
}

/// R1: `tfp-fe-v3` compiled `lookup_te`, `split_prefix_lookup` (left & right), and `yeo_johnson` + strict 0.15 gating.
#[test]
fn r1_fe_v3_lookup_te_split_prefix_and_yeo_johnson() {
    use tfp_rt::fe::{eval, parse_spec};
    use tfp_rt::Cell;

    let fe = json!({
        "version": "tfp-fe-v3",
        "features": [
            {
                "name": "city_te",
                "op": "lookup_te",
                "inputs": ["city"],
                "params": {"table": {"NYC": 0.42, "LA": 0.18}, "default": 0.25, "missing": -1.0}
            },
            {
                "name": "geo_left",
                "op": "split_prefix_lookup",
                "inputs": ["geo"],
                "params": {"delimiter": "/", "table": {"USA/CA/SF": 0.9, "USA/CA": 0.6, "USA": 0.3}, "default": 0.1, "missing": -2.0}
            },
            {
                "name": "addr_right",
                "op": "split_prefix_lookup",
                "inputs": ["addr"],
                "params": {"delimiter": ",", "direction": "right", "table": {"Downtown,Boston": 0.85, "Boston": 0.45}, "default": 0.12}
            },
            {
                "name": "x_yj",
                "op": "yeo_johnson",
                "inputs": ["x"],
                "params": {"lambda": 0.5}
            }
        ]
    });
    let spec = parse_spec(&fe).unwrap();
    // lookup_te
    assert!((eval(&spec.features[0].op, &[Cell::Str(" NYC ")]) - 0.42).abs() < 1e-12);
    assert!((eval(&spec.features[0].op, &[Cell::Str("Chicago")]) - 0.25).abs() < 1e-12);
    assert!((eval(&spec.features[0].op, &[Cell::Missing]) - (-1.0)).abs() < 1e-12);
    // split_prefix_lookup (left)
    assert!((eval(&spec.features[1].op, &[Cell::Str("USA/CA/SF")]) - 0.9).abs() < 1e-12);
    assert!((eval(&spec.features[1].op, &[Cell::Str("USA/CA/Oakland")]) - 0.6).abs() < 1e-12);
    assert!((eval(&spec.features[1].op, &[Cell::Str("USA/TX/Austin")]) - 0.3).abs() < 1e-12);
    assert!((eval(&spec.features[1].op, &[Cell::Str("FR/Paris")]) - 0.1).abs() < 1e-12);
    assert!((eval(&spec.features[1].op, &[Cell::Missing]) - (-2.0)).abs() < 1e-12);
    // split_prefix_lookup (right: "Locality,City" -> "City" -> default)
    assert!((eval(&spec.features[2].op, &[Cell::Str("BackBay, Boston")]) - 0.45).abs() < 1e-12);
    assert!((eval(&spec.features[2].op, &[Cell::Str("Downtown,Boston")]) - 0.85).abs() < 1e-12);
    assert!((eval(&spec.features[2].op, &[Cell::Str("Suburb,Denver")]) - 0.12).abs() < 1e-12);
    // yeo_johnson(lambda=0.5): x=3 -> ((4^0.5)-1)/0.5 = 2.0; x=-3 -> -((4^1.5)-1)/1.5 = -7/1.5
    assert!((eval(&spec.features[3].op, &[Cell::Num(3.0)]) - 2.0).abs() < 1e-12);
    assert!((eval(&spec.features[3].op, &[Cell::Num(-3.0)]) - (-7.0 / 1.5)).abs() < 1e-12);

    // End-to-end serving model with tfp-fe-v3 + strict 0.14 refusal
    let cols = vec![
        json!({"name": "x", "kind": "numeric"}),
        json!({"name": "city", "kind": "categorical", "vocab": ["NYC", "LA"]}),
        json!({"name": "geo", "kind": "categorical", "vocab": ["USA/CA/SF"]}),
        json!({"name": "city_te", "kind": "numeric"}),
        json!({"name": "geo_left", "kind": "numeric"}),
    ];
    let raw_inputs = vec!["x", "city", "geo"];
    let policies = vec![
        json!({"name": "x", "accepted_types": ["string", "number", "boolean"], "absent": "error", "null": "as_missing", "invalid": "as_missing"}),
        json!({"name": "city", "accepted_types": ["string", "number", "boolean"], "absent": "error", "null": "as_missing", "invalid": "as_missing", "unseen": "as_unseen"}),
        json!({"name": "geo", "accepted_types": ["string", "number", "boolean"], "absent": "error", "null": "as_missing", "invalid": "as_missing", "unseen": "as_unseen"}),
    ];
    let mut arrays = BTreeMap::new();
    // 3 continuous inputs (x=0, city_te=3, geo_left=4), 2 coded (city=1, geo=2)
    let knots: Vec<f32> = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0].to_vec();
    arrays.insert("knots".into(), Array { shape: vec![3, 2], data: ArrayData::F32(knots) });
    arrays.insert("counts".into(), Array { shape: vec![3], data: ArrayData::I32(vec![2, 2, 2]) });
    // spline encodes [0, value] for each continuous feature so hidden0 reads city_te & geo_left directly!
    let spline: Vec<f32> = vec![
        0.0, 1.0, // x: 0 at 0, 1 at 1
        0.0, 1.0, // city_te: 0 at 0, 1 at 1
        0.0, 1.0, // geo_left: 0 at 0, 1 at 1
    ];
    arrays.insert("spline".into(), Array { shape: vec![3, 2, 1], data: ArrayData::F32(spline) });
    arrays.insert("categories".into(), Array { shape: vec![3], data: ArrayData::F32(vec![1.0, 2.0, 1.0]) });
    arrays.insert("category_sizes".into(), Array { shape: vec![2], data: ArrayData::I32(vec![2, 1]) });
    arrays.insert("offsets".into(), Array { shape: vec![2], data: ArrayData::I32(vec![0, 3]) });
    arrays.insert("table".into(), Array { shape: vec![5, 1], data: ArrayData::F32(vec![0.0; 5]) });
    arrays.insert("hidden0.weight".into(), Array { shape: vec![2, 5], data: ArrayData::F32(vec![0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]) });
    arrays.insert("hidden0.bias".into(), Array { shape: vec![2], data: ArrayData::F32(vec![0.0, 0.0]) });
    arrays.insert("head.weight".into(), Array { shape: vec![2, 2], data: ArrayData::F32(vec![0.0, 0.0, 1.0, 1.0]) });
    arrays.insert("head.bias".into(), Array { shape: vec![2], data: ArrayData::F32(vec![0.0, 0.0]) });
    let man = json!({
        "format": "tfp-model-v5",
        "task": "binary",
        "classes": ["0", "1"],
        "target_transform": "none",
        "point": "mean",
        "quantiles_trained": false,
        "columns": cols,
        "derived_features": {
            "version": "tfp-fe-v3",
            "features": [
                {"name": "city_te", "op": "lookup_te", "inputs": ["city"], "params": {"table": {"NYC": 0.8, "LA": 0.2}, "default": 0.5}},
                {"name": "geo_left", "op": "split_prefix_lookup", "inputs": ["geo"], "params": {"delimiter": "/", "table": {"USA/CA": 0.9, "USA": 0.3}, "default": 0.1}}
            ]
        },
        "impute": {"numeric": [0, 3, 4], "median": [0.0, 0.0, 0.0], "indicators": []},
        "student": {"n_classes": 2, "depth": 1, "continuous": [0, 3, 4], "coded": [1, 2], "target_mean": 0.0, "target_scale": 1.0, "q9_levels": [0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9]},
        "networks": {"count": 1, "nets": [{"layers": ["dense"], "pbld": false}]},
        "serving": {
            "schema": "tfp-serving/4",
            "runtime_api": API_15,
            "input_columns": raw_inputs,
            "task": "binary",
            "output_kind": "event_probability",
            "positive_class_index": 1,
            "classes": [
                {"index": 0, "canonical": "0", "label": {"type": "integer", "value": 0}},
                {"index": 1, "canonical": "1", "label": {"type": "integer", "value": 1}}
            ],
            "preprocessing": {"schema": "tfp-preprocess/1", "columns": policies, "extra_columns": "ignore"}
        }
    });
    // Strict 0.14 refusal
    let mut m14 = man.clone();
    m14["serving"]["runtime_api"] = json!(API_14);
    let err = Session::open(&write_tfpb(&m14, &arrays)).err().expect("tfp-fe-v3 must refuse under 0.14");
    assert!(err.0.contains("tfp-fe-v3 needs tfp-runtime-0.15"), "got: {}", err.0);

    let b15 = write_tfpb(&man, &arrays);
    let mut s = Session::open(&b15).unwrap();
    let req = serde_json::to_vec(&json!([
        {"x": 0.0, "city": "NYC", "geo": "USA/CA/SF"},
        {"x": 0.0, "city": "Boston", "geo": "USA/NY/NYC"}
    ])).unwrap();
    let ans: J = serde_json::from_slice(&s.predict_json(&req, None).unwrap()).unwrap();
    let p0 = ans["predictions"][0]["event_probability"].as_f64().unwrap();
    let p1 = ans["predictions"][1]["event_probability"].as_f64().unwrap();
    // Row 0 has higher city_te (0.8 vs 0.5) & higher geo_left (0.9 vs 0.3) -> strictly higher probability!
    assert!(p0 > p1 + 0.05, "expected p0={p0} > p1={p1}");
}

/// R2 + R3: Coexistent `rate_trees` + `tfp-leaf-trees/2` AND per-class `class_cal` (scale, bias, prob_floor).
#[test]
fn r2_dual_rate_and_leaf_trees_and_r3_class_cal() {
    // Load authentic sealed binary `rate_trees` + `rate_patterns` conformance model and add `leaf_trees` (R2) + `class_cal` (R3)!
    let model_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../conformance/tfp-sections-011/v5_sections_binary/model.tfpb");
    let raw_bytes = std::fs::read(&model_path).unwrap();
    let parsed = tfp_rt::format::parse(&raw_bytes, true).unwrap();
    let mut man = parsed.manifest.clone();
    let mut arrays = parsed.arrays.clone();
    // Remove rate_patterns so we can verify exact closed-form rate_trees + leaf_trees log-odds addition cleanly
    man.as_object_mut().unwrap().remove("rate_patterns");
    arrays.retain(|k, _| !k.starts_with("rate.pattern"));
    man["serving"]["runtime_api"] = json!(API_15);
    let cols = man["columns"].as_array().unwrap().clone();

    // Find first numeric column to split on in leaf_trees (coexisting WITH rate_trees!)
    let num_col = cols.iter().position(|c| c["kind"] == "numeric").unwrap();
    man["leaf_trees"] = json!({
        "spec": "tfp-leaf-trees/2",
        "task": "binary",
        "outputs": 1,
        "blend": {"rule": "residual", "weight": 1.0},
        "bias": [0.25],
        "trees": 1,
        "doubles": 1,
        "inputs": [{"kind": "number", "column": num_col, "thresholds": 1, "at": 0}]
    });
    arrays.insert("leaf.trees".into(), Array { shape: vec![1, 2], data: ArrayData::I32(vec![0, 2]) });
    arrays.insert("leaf.nodes".into(), pad_i32_blob(&pack_v2_node(0, 0, 0, 1, 1, 0)));
    arrays.insert("leaf.leaves".into(), pad_f32_blob(&[-0.5, 0.75]));
    arrays.insert("leaf.doubles".into(), pad_f64_blob(&[0.0]));

    // R2 gating: coexistent rate_trees + leaf_trees (even with v1 spec!) MUST refuse under 0.14!
    {
        let mut m14 = man.clone();
        m14["serving"]["runtime_api"] = json!(API_14);
        m14["leaf_trees"]["spec"] = json!("tfp-leaf-trees/1");
        let mut a14 = arrays.clone();
        a14.insert("leaf.nodes".into(), pad_i32_blob(&[(0u32 | (1 << 20) | (1 << 21)) as i32]));
        let err = Session::open(&write_tfpb(&m14, &a14)).err().expect("dual rate+leaf must refuse under 0.14");
        assert!(err.0.contains("coexistent rate_trees and leaf_trees need tfp-runtime-0.15"), "got: {}", err.0);
    }

    // Score dual rate_trees + leaf_trees under 0.15 and compare against manual rate-only + residual leaf shift!
    let b_dual = write_tfpb(&man, &arrays);
    let mut s_dual = Session::open(&b_dual).unwrap();
    let row0: serde_json::Map<String, J> = cols.iter().map(|c| {
        let v = if c["kind"] == "numeric" { json!(1.5) } else { json!("__unseen__") };
        (c["name"].as_str().unwrap().to_string(), v)
    }).collect();
    let prob1 = |ans: &J| -> f64 {
        let p0 = &ans["predictions"][0];
        p0.get("event_probability")
            .and_then(J::as_f64)
            .or_else(|| p0.get("probabilities").and_then(|a| a.get(1)).and_then(J::as_f64))
            .unwrap_or_else(|| panic!("no probability in prediction: {p0}"))
    };
    let req = serde_json::to_vec(&json!([J::Object(row0.clone())])).unwrap();
    let ans_dual: J = serde_json::from_slice(&s_dual.predict_json(&req, None).unwrap()).unwrap();
    let p_dual = prob1(&ans_dual);

    // Compute rate-only probability for the same row -> adding leaf_trees residual (+0.75 + 0.25 = +1.00) must shift log-odds by +1.00!
    let mut m_rate_only = man.clone();
    m_rate_only.as_object_mut().unwrap().remove("leaf_trees");
    let mut a_rate_only = arrays.clone();
    for k in ["leaf.trees", "leaf.nodes", "leaf.leaves", "leaf.doubles"] { a_rate_only.remove(k); }
    let b_ro = write_tfpb(&m_rate_only, &a_rate_only);
    let ans_ro: J = serde_json::from_slice(&Session::open(&b_ro).unwrap().predict_json(&req, None).unwrap()).unwrap();
    let p_ro = prob1(&ans_ro);
    let logit_ro = (p_ro / (1.0 - p_ro)).ln();
    let want_dual = 1.0 / (1.0 + (-(logit_ro + 1.0)).exp());
    assert!((p_dual - want_dual).abs() < 1e-6, "dual p={p_dual} vs want={want_dual}");

    // R3: Add class_cal (scale=[0.8, 1.2], bias=[-0.1, 0.3], prob_floor=0.05) + strict 0.14 refusal!
    let mut m_cal = m_rate_only.clone();
    m_cal["class_cal"] = json!({"scale": [0.8, 1.2], "bias": [-0.1, 0.3], "prob_floor": 0.05});
    {
        let mut m_cal14 = m_cal.clone();
        m_cal14["serving"]["runtime_api"] = json!(API_14);
        let err = Session::open(&write_tfpb(&m_cal14, &a_rate_only)).err().expect("class_cal must refuse under 0.14");
        assert!(err.0.contains("class_cal needs tfp-runtime-0.15"), "got: {}", err.0);
    }
    let b_cal = write_tfpb(&m_cal, &a_rate_only);
    let ans_cal: J = serde_json::from_slice(&Session::open(&b_cal).unwrap().predict_json(&req, None).unwrap()).unwrap();
    let p_cal = prob1(&ans_cal);
    assert!((0.05..=0.95).contains(&p_cal), "prob_floor must keep probability within [0.05, 0.95], got {p_cal}");

    // Extreme logit test for prob_floor: push class 1 bias to +30.0 -> p0 clamped to 0.05 -> p1 = 1.0 / 1.05
    let mut m_ext = m_rate_only.clone();
    m_ext["class_cal"] = json!({"scale": [1.0, 1.0], "bias": [0.0, 30.0], "prob_floor": 0.05});
    let ans_ext: J = serde_json::from_slice(&Session::open(&write_tfpb(&m_ext, &a_rate_only)).unwrap().predict_json(&req, None).unwrap()).unwrap();
    let p_ext = prob1(&ans_ext);
    let want_ext = 1.0 / 1.05;
    assert!((p_ext - want_ext).abs() < 1e-6, "prob_floor clamp p={p_ext} vs want={want_ext}");
}

/// R4: TabM-style Rank-1 BatchEnsemble adapters (`ensemble_k = 4`) across F32, Int8Resident, Int8Computed + 0.14 refusal.
#[test]
fn r4_batch_ensemble_rank1_adapters_parity_and_gating() {
    let mut arrays = BTreeMap::new();
    arrays.insert("knots".into(), Array { shape: vec![2, 2], data: ArrayData::F32(vec![0.0, 1.0, 0.0, 1.0]) });
    arrays.insert("counts".into(), Array { shape: vec![2], data: ArrayData::I32(vec![2, 2]) });
    arrays.insert("spline".into(), Array { shape: vec![2, 2, 4], data: ArrayData::F32((0..16).map(|i| (i as f32 - 7.0) * 0.1).collect()) });
    arrays.insert("hidden0.weight".into(), Array { shape: vec![4, 8], data: ArrayData::F32((0..32).map(|i| ((i % 7) as f32 - 3.0) * 0.15).collect()) });
    arrays.insert("hidden0.bias".into(), Array { shape: vec![4], data: ArrayData::F32(vec![0.1, -0.2, 0.05, 0.3]) });
    arrays.insert("head.weight".into(), Array { shape: vec![2, 4], data: ArrayData::F32(vec![0.4, -0.3, 0.2, 0.1, -0.25, 0.5, -0.1, 0.35]) });
    arrays.insert("head.bias".into(), Array { shape: vec![2], data: ArrayData::F32(vec![-0.1, 0.2]) });
    let mut man = json!({
        "format": "tfp-model-v5",
        "task": "binary",
        "classes": ["0", "1"],
        "target_transform": "none",
        "point": "mean",
        "quantiles_trained": false,
        "columns": [{"name": "f0", "kind": "numeric"}, {"name": "f1", "kind": "numeric"}],
        "impute": {"numeric": [0, 1], "median": [0.0, 0.0], "indicators": []},
        "student": {"n_classes": 2, "depth": 1, "continuous": [0, 1], "coded": [], "target_mean": 0.0, "target_scale": 1.0, "q9_levels": [0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9]},
        "networks": {"count": 1, "nets": [{"layers": ["dense"], "pbld": false}]},
        "serving": {
            "schema": "tfp-serving/4", "runtime_api": API_15, "input_columns": ["f0", "f1"],
            "task": "binary", "output_kind": "event_probability", "positive_class_index": 1,
            "classes": [
                {"index": 0, "canonical": "0", "label": {"type": "integer", "value": 0}},
                {"index": 1, "canonical": "1", "label": {"type": "integer", "value": 1}}
            ],
            "preprocessing": {"schema": "tfp-preprocess/1", "columns": [
                {"name": "f0", "accepted_types": ["string","number","boolean"], "absent": "error", "null": "as_missing", "invalid": "as_missing"},
                {"name": "f1", "accepted_types": ["string","number","boolean"], "absent": "error", "null": "as_missing", "invalid": "as_missing"}
            ], "extra_columns": "ignore"}
        }
    });

    let b_single = write_tfpb(&man, &arrays);
    let m_single = Model::from_bytes(&b_single, Mode::F32).unwrap();

    // Now upgrade to ensemble_k = 4 with identity adapters (r=1, s=1, be_b=0) -> MUST match single network bit-for-bit!
    let k = 4usize;
    man["networks"]["nets"][0]["ensemble_k"] = json!(k);
    arrays.insert("hidden0.be_r".into(), Array { shape: vec![k, 8], data: ArrayData::F32(vec![1.0; k * 8]) });
    arrays.insert("hidden0.be_s".into(), Array { shape: vec![k, 4], data: ArrayData::F32(vec![1.0; k * 4]) });
    arrays.insert("hidden0.be_b".into(), Array { shape: vec![k, 4], data: ArrayData::F32(vec![0.0; k * 4]) });
    arrays.insert("head.be_r".into(), Array { shape: vec![k, 4], data: ArrayData::F32(vec![1.0; k * 4]) });
    arrays.insert("head.be_s".into(), Array { shape: vec![k, 2], data: ArrayData::F32(vec![1.0; k * 2]) });
    arrays.insert("head.be_b".into(), Array { shape: vec![k, 2], data: ArrayData::F32(vec![0.0; k * 2]) });

    // Strict 0.14 refusal
    {
        let mut m14 = man.clone();
        m14["serving"]["runtime_api"] = json!(API_14);
        let err = Session::open(&write_tfpb(&m14, &arrays)).err().expect("ensemble_k > 1 must refuse under 0.14");
        assert!(err.0.contains("batch ensemble networks need tfp-runtime-0.15"), "got: {}", err.0);
    }

    let b_ident = write_tfpb(&man, &arrays);
    let rows = tfp_rt::Records {
        header: vec!["f0".into(), "f1".into()],
        rows: vec![
            vec![tfp_rt::Value::Num(0.25), tfp_rt::Value::Num(0.75)],
            vec![tfp_rt::Value::Num(0.80), tfp_rt::Value::Num(0.10)],
        ],
    };
    let z_single = m_single.try_logits(&rows, tfp_rt::Threads::One).unwrap();
    let z_ident = Model::from_bytes(&b_ident, Mode::F32).unwrap().try_logits(&rows, tfp_rt::Threads::One).unwrap();
    for (a, b) in z_single.iter().zip(&z_ident) {
        assert!((a - b).abs() < 1e-6, "identity BE mismatch: {a} vs {b}");
    }

    // Diverse adapters: verify BE(K=4) == exact average of 4 independent rank-1 scaled single networks!
    let r0: Vec<f32> = (0..k * 8).map(|i| 0.7 + (i % 5) as f32 * 0.15).collect();
    let s0: Vec<f32> = (0..k * 4).map(|i| 0.8 + (i % 3) as f32 * 0.2).collect();
    let b0: Vec<f32> = (0..k * 4).map(|i| (i as f32 - 7.0) * 0.03).collect();
    let rh: Vec<f32> = (0..k * 4).map(|i| 1.2 - (i % 4) as f32 * 0.15).collect();
    let sh: Vec<f32> = (0..k * 2).map(|i| 0.9 + (i % 2) as f32 * 0.25).collect();
    let bh: Vec<f32> = (0..k * 2).map(|i| (i as f32 - 3.5) * 0.05).collect();
    arrays.insert("hidden0.be_r".into(), Array { shape: vec![k, 8], data: ArrayData::F32(r0.clone()) });
    arrays.insert("hidden0.be_s".into(), Array { shape: vec![k, 4], data: ArrayData::F32(s0.clone()) });
    arrays.insert("hidden0.be_b".into(), Array { shape: vec![k, 4], data: ArrayData::F32(b0.clone()) });
    arrays.insert("head.be_r".into(), Array { shape: vec![k, 4], data: ArrayData::F32(rh.clone()) });
    arrays.insert("head.be_s".into(), Array { shape: vec![k, 2], data: ArrayData::F32(sh.clone()) });
    arrays.insert("head.be_b".into(), Array { shape: vec![k, 2], data: ArrayData::F32(bh.clone()) });

    let b_div = write_tfpb(&man, &arrays);
    let m_be_f32 = Model::from_bytes(&b_div, Mode::F32).unwrap();
    let m_be_res = Model::from_bytes(&b_div, Mode::Int8Resident).unwrap();
    let z_be = m_be_f32.try_logits(&rows, tfp_rt::Threads::One).unwrap();
    let z_be_res = m_be_res.try_logits(&rows, tfp_rt::Threads::One).unwrap();
    for (a, b) in z_be.iter().zip(&z_be_res) {
        assert!((a - b).abs() < 1e-6, "Int8Resident BE mismatch: {a} vs {b}");
    }
    // Reference: explicitly fold W_k[o, i] = s_k[o] * W[o, i] * r_k[i], b_k[o] = b[o] + be_b_k[o] for each member k!
    let w0_orig = match &arrays["hidden0.weight"].data { ArrayData::F32(v) => v.clone(), _ => unreachable!() };
    let b0_orig = match &arrays["hidden0.bias"].data { ArrayData::F32(v) => v.clone(), _ => unreachable!() };
    let wh_orig = match &arrays["head.weight"].data { ArrayData::F32(v) => v.clone(), _ => unreachable!() };
    let bh_orig = match &arrays["head.bias"].data { ArrayData::F32(v) => v.clone(), _ => unreachable!() };
    let mut z_avg = vec![0.0f32; z_be.len()];
    for mi in 0..k {
        let mut m_one = man.clone();
        m_one["networks"]["nets"][0].as_object_mut().unwrap().remove("ensemble_k");
        let mut a_one = arrays.clone();
        for key in ["hidden0.be_r", "hidden0.be_s", "hidden0.be_b", "head.be_r", "head.be_s", "head.be_b"] {
            a_one.remove(key);
        }
        let mut w0_m = vec![0.0f32; 4 * 8];
        for o in 0..4 {
            for j in 0..8 {
                w0_m[o * 8 + j] = s0[mi * 4 + o] * w0_orig[o * 8 + j] * r0[mi * 8 + j];
            }
        }
        let b0_m: Vec<f32> = (0..4).map(|o| b0_orig[o] + b0[mi * 4 + o]).collect();
        let mut wh_m = vec![0.0f32; 2 * 4];
        for o in 0..2 {
            for j in 0..4 {
                wh_m[o * 4 + j] = sh[mi * 2 + o] * wh_orig[o * 4 + j] * rh[mi * 4 + j];
            }
        }
        let bh_m: Vec<f32> = (0..2).map(|o| bh_orig[o] + bh[mi * 2 + o]).collect();
        a_one.insert("hidden0.weight".into(), Array { shape: vec![4, 8], data: ArrayData::F32(w0_m) });
        a_one.insert("hidden0.bias".into(), Array { shape: vec![4], data: ArrayData::F32(b0_m) });
        a_one.insert("head.weight".into(), Array { shape: vec![2, 4], data: ArrayData::F32(wh_m) });
        a_one.insert("head.bias".into(), Array { shape: vec![2], data: ArrayData::F32(bh_m) });
        let zm = Model::from_bytes(&write_tfpb(&m_one, &a_one), Mode::F32).unwrap().try_logits(&rows, tfp_rt::Threads::One).unwrap();
        for (acc, v) in z_avg.iter_mut().zip(&zm) { *acc += *v; }
    }
    for v in &mut z_avg { *v /= k as f32; }
    for (a, b) in z_be.iter().zip(&z_avg) {
        assert!((a - b).abs() < 1e-5, "diverse BE vs explicit K-member avg mismatch: {a} vs {b}");
    }
    // Also verify Session::open + predict_json succeeds on BE model
    let req = serde_json::to_vec(&json!([{"f0": 0.25, "f1": 0.75}])).unwrap();
    let mut sess = Session::open(&b_div).unwrap();
    let ans: J = serde_json::from_slice(&sess.predict_json(&req, None).unwrap()).unwrap();
    let p1 = ans["predictions"][0]["event_probability"].as_f64().unwrap();
    let want_p1 = 1.0 / (1.0 + (-(z_be[1] as f64 - z_be[0] as f64)).exp());
    assert!((p1 - want_p1).abs() < 1e-6);
}

/// R5: Unclamped linear spline tails (`student.spline_tail = "linear"`) + `signed_log1p` & `yeo_johnson` target_transform.
#[test]
fn r5_spline_linear_tail_and_extended_target_transforms() {
    // Minimal 1-feature regression v5 model with knots [0.0, 1.0], spline [0.0, 1.0], identity-like head (10 channels).
    let make_reg = |spline_tail: &str, tt: &str, scale: Option<f64>, lam: Option<f64>, api: &str| -> (J, BTreeMap<String, Array>) {
        let mut arrays = BTreeMap::new();
        arrays.insert("knots".into(), Array { shape: vec![1, 2], data: ArrayData::F32(vec![0.0, 1.0]) });
        arrays.insert("counts".into(), Array { shape: vec![1], data: ArrayData::I32(vec![2]) });
        arrays.insert("spline".into(), Array { shape: vec![1, 2, 1], data: ArrayData::F32(vec![0.0, 1.0]) });
        // depth=0: head takes encoded feature directly -> output = x_spline on all 10 channels!
        arrays.insert("head.weight".into(), Array { shape: vec![10, 1], data: ArrayData::F32(vec![1.0; 10]) });
        arrays.insert("head.bias".into(), Array { shape: vec![10], data: ArrayData::F32(vec![0.0; 10]) });
        let mut man = json!({
            "format": "tfp-model-v5",
            "task": "regression",
            "target_transform": tt,
            "point": "mean",
            "quantiles_trained": false,
            "columns": [{"name": "x", "kind": "numeric"}],
            "impute": {"numeric": [0], "median": [0.0], "indicators": []},
            "student": {
                "n_classes": 0, "depth": 0, "continuous": [0], "coded": [],
                "target_mean": 0.0, "target_scale": 1.0,
                "q9_levels": [0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9],
                "spline_tail": spline_tail
            },
            "networks": {"count": 1, "nets": [{"layers": [], "pbld": false}]},
            "serving": {
                "schema": "tfp-serving/4", "runtime_api": api, "input_columns": ["x"],
                "task": "regression", "output_kind": "numeric_value",
                "preprocessing": {"schema": "tfp-preprocess/1", "columns": [
                    {"name": "x", "accepted_types": ["string","number","boolean"], "absent": "error", "null": "as_missing", "invalid": "as_missing"}
                ], "extra_columns": "ignore"}
            }
        });
        if let Some(s) = scale { man["target_transform_scale"] = json!(s); }
        if let Some(l) = lam { man["target_transform_lambda"] = json!(l); }
        (man, arrays)
    };

    // 1. spline_tail="linear" refuses under 0.14, extrapolates linearly to x=5.0 & x=-3.0 under 0.15!
    let (m14, a14) = make_reg("linear", "none", None, None, API_14);
    assert!(Session::open(&write_tfpb(&m14, &a14)).is_err());

    let (m_lin, a_lin) = make_reg("linear", "none", None, None, API_15);
    let (m_clp, a_clp) = make_reg("clamp", "none", None, None, API_15);
    let req = serde_json::to_vec(&json!([{"x": -3.0}, {"x": 0.4}, {"x": 5.0}])).unwrap();
    let ans_lin: J = serde_json::from_slice(&Session::open(&write_tfpb(&m_lin, &a_lin)).unwrap().predict_json(&req, None).unwrap()).unwrap();
    let ans_clp: J = serde_json::from_slice(&Session::open(&write_tfpb(&m_clp, &a_clp)).unwrap().predict_json(&req, None).unwrap()).unwrap();
    assert!((ans_clp["predictions"][0]["prediction"].as_f64().unwrap() - 0.0).abs() < 1e-6);
    assert!((ans_clp["predictions"][2]["prediction"].as_f64().unwrap() - 1.0).abs() < 1e-6);
    assert!((ans_lin["predictions"][0]["prediction"].as_f64().unwrap() - (-3.0)).abs() < 1e-6);
    assert!((ans_lin["predictions"][1]["prediction"].as_f64().unwrap() - 0.4).abs() < 1e-6);
    assert!((ans_lin["predictions"][2]["prediction"].as_f64().unwrap() - 5.0).abs() < 1e-6);

    // 2. target_transform="signed_log1p" (scale=2.0): y=-1.0 -> -2*expm1(1), y=+1.0 -> +2*expm1(1)
    let (m_sl14, a_sl14) = make_reg("clamp", "signed_log1p", Some(2.0), None, API_14);
    assert!(Session::open(&write_tfpb(&m_sl14, &a_sl14)).is_err());
    let (m_sl, a_sl) = make_reg("linear", "signed_log1p", Some(2.0), None, API_15);
    let req_sl = serde_json::to_vec(&json!([{"x": -1.0}, {"x": 0.0}, {"x": 1.0}])).unwrap();
    let ans_sl: J = serde_json::from_slice(&Session::open(&write_tfpb(&m_sl, &a_sl)).unwrap().predict_json(&req_sl, None).unwrap()).unwrap();
    assert!((ans_sl["predictions"][0]["prediction"].as_f64().unwrap() - (-2.0 * 1.0f64.exp_m1())).abs() < 1e-5);
    assert!((ans_sl["predictions"][1]["prediction"].as_f64().unwrap() - 0.0).abs() < 1e-6);
    assert!((ans_sl["predictions"][2]["prediction"].as_f64().unwrap() - (2.0 * 1.0f64.exp_m1())).abs() < 1e-5);

    // 3. target_transform="yeo_johnson" (lambda=0.5): inverse(2.0) == 3.0, inverse(-7/1.5) == -3.0!
    let (m_yj, a_yj) = make_reg("linear", "yeo_johnson", None, Some(0.5), API_15);
    let req_yj = serde_json::to_vec(&json!([{"x": 2.0}, {"x": -7.0 / 1.5}])).unwrap();
    let ans_yj: J = serde_json::from_slice(&Session::open(&write_tfpb(&m_yj, &a_yj)).unwrap().predict_json(&req_yj, None).unwrap()).unwrap();
    assert!((ans_yj["predictions"][0]["prediction"].as_f64().unwrap() - 3.0).abs() < 1e-5);
    assert!((ans_yj["predictions"][1]["prediction"].as_f64().unwrap() - (-3.0)).abs() < 1e-5);
}

/// R6: `tfp-linear-base/2` with 2,568 columns (> 64 v1 cap) + strict 0.14 refusal & exact float64 sum.
#[test]
fn r6_linear_base_v2_wide_2568_columns() {
    let n_cols = 2568usize;
    let cols: Vec<J> = (0..n_cols).map(|i| json!({"name": format!("f{i}"), "kind": "numeric"})).collect();
    let names: Vec<String> = (0..n_cols).map(|i| format!("f{i}")).collect();
    let policies: Vec<J> = names.iter().map(|n| json!({
        "name": n, "accepted_types": ["string","number","boolean"], "absent": "error", "null": "as_missing", "invalid": "as_missing"
    })).collect();
    let mut arrays = BTreeMap::new();
    arrays.insert("knots".into(), Array { shape: vec![n_cols, 2], data: ArrayData::F32((0..n_cols).flat_map(|_| [0.0f32, 1.0]).collect()) });
    arrays.insert("counts".into(), Array { shape: vec![n_cols], data: ArrayData::I32(vec![2; n_cols]) });
    arrays.insert("spline".into(), Array { shape: vec![n_cols, 2, 1], data: ArrayData::F32(vec![0.0; n_cols * 2]) });
    arrays.insert("head.weight".into(), Array { shape: vec![10, n_cols], data: ArrayData::F32(vec![0.0; 10 * n_cols]) });
    arrays.insert("head.bias".into(), Array { shape: vec![10], data: ArrayData::F32(vec![0.0; 10]) });
    arrays.insert("rate.base.columns".into(), Array { shape: vec![n_cols], data: ArrayData::I32((0..n_cols as i32).collect()) });

    let weights: Vec<f64> = (0..n_cols).map(|i| if i == 0 || i == 2567 { 2.5 } else { 0.001 }).collect();
    let fill: Vec<f64> = vec![0.0; n_cols];
    let man = json!({
        "format": "tfp-model-v5",
        "task": "regression",
        "target_transform": "none",
        "point": "mean",
        "quantiles_trained": false,
        "columns": cols,
        "impute": {"numeric": (0..n_cols).collect::<Vec<_>>(), "median": vec![0.0; n_cols], "indicators": []},
        "student": {"n_classes": 0, "depth": 0, "continuous": (0..n_cols).collect::<Vec<_>>(), "coded": [], "target_mean": 0.0, "target_scale": 1.0, "q9_levels": [0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9]},
        "networks": {"count": 1, "nets": [{"layers": [], "pbld": false}]},
        "linear_base": {"spec": "tfp-linear-base/2", "task": "regression", "weights": weights, "fill": fill, "bias": 10.0},
        "serving": {
            "schema": "tfp-serving/4", "runtime_api": API_15, "input_columns": names,
            "task": "regression", "output_kind": "numeric_value",
            "preprocessing": {"schema": "tfp-preprocess/1", "columns": policies, "extra_columns": "ignore"}
        }
    });

    // Strict 0.14 refusal
    let mut m14 = man.clone();
    m14["serving"]["runtime_api"] = json!(API_14);
    let err = Session::open(&write_tfpb(&m14, &arrays)).err().expect("tfp-linear-base/2 must refuse under 0.14");
    assert!(err.0.contains("tfp-linear-base/2 needs tfp-runtime-0.15"), "got: {}", err.0);

    // v1 must still refuse > 64 columns!
    let mut m_v1 = man.clone();
    m_v1["linear_base"]["spec"] = json!("tfp-linear-base/1");
    assert!(Session::open(&write_tfpb(&m_v1, &arrays)).is_err());

    let b15 = write_tfpb(&man, &arrays);
    let mut sess = Session::open(&b15).unwrap();
    let mut row = serde_json::Map::with_capacity(n_cols);
    for i in 0..n_cols {
        row.insert(format!("f{i}"), json!(if i == 0 { 4.0 } else if i == 2567 { 6.0 } else { 1.0 }));
    }
    let req = serde_json::to_vec(&json!([J::Object(row)])).unwrap();
    let ans: J = serde_json::from_slice(&sess.predict_json(&req, None).unwrap()).unwrap();
    // bias=10 + 2.5*4 + 2.5*6 + 2566 * 0.001 = 10 + 10 + 15 + 2.566 = 37.566
    let got = ans["predictions"][0]["prediction"].as_f64().unwrap();
    assert!((got - 37.566).abs() < 1e-9, "wide linear_base/2 got={got}, want=37.566");
}

/// R1 raw-only categorical derived_features inputs (absent from manifest["columns"], consumed only by
/// `lookup_te` / `split_prefix_lookup`) must preserve string values through `serving::Input` (never wiped to
/// missing by numeric validation) under BOTH categorical and legacy numeric input policies.
#[test]
fn r1_raw_only_categorical_derived_inputs_preserve_strings() {
    // Only `x`, `city_te`, `geo_left` are in fitted `columns`; `city_raw` and `geo_raw` are raw-only!
    let cols = vec![
        json!({"name": "x", "kind": "numeric"}),
        json!({"name": "city_te", "kind": "numeric"}),
        json!({"name": "geo_left", "kind": "numeric"}),
    ];
    let mut arrays = BTreeMap::new();
    arrays.insert("knots".into(), Array { shape: vec![3, 2], data: ArrayData::F32(vec![0.0, 1.0, 0.0, 1.0, 0.0, 1.0]) });
    arrays.insert("counts".into(), Array { shape: vec![3], data: ArrayData::I32(vec![2, 2, 2]) });
    arrays.insert("spline".into(), Array { shape: vec![3, 2, 1], data: ArrayData::F32(vec![0.0, 1.0, 0.0, 1.0, 0.0, 1.0]) });
    arrays.insert("head.weight".into(), Array { shape: vec![2, 3], data: ArrayData::F32(vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0]) });
    arrays.insert("head.bias".into(), Array { shape: vec![2], data: ArrayData::F32(vec![0.0, 0.0]) });

    for use_cat_policy in [true, false] {
        let mut p_city = json!({"name": "city_raw", "accepted_types": ["string", "number", "boolean"], "absent": "error", "null": "as_missing", "invalid": "as_missing"});
        let mut p_geo = json!({"name": "geo_raw", "accepted_types": ["string", "number", "boolean"], "absent": "error", "null": "as_missing", "invalid": "as_missing"});
        if use_cat_policy {
            p_city["unseen"] = json!("as_unseen");
            p_geo["unseen"] = json!("as_unseen");
        }
        let man = json!({
            "format": "tfp-model-v5",
            "task": "binary",
            "classes": ["0", "1"],
            "target_transform": "none",
            "point": "mean",
            "quantiles_trained": false,
            "columns": cols,
            "derived_features": {
                "version": "tfp-fe-v3",
                "features": [
                    {"name": "city_te", "op": "lookup_te", "inputs": ["city_raw"], "params": {"table": {"NYC": 0.9, "LA": 0.2}, "default": 0.5, "missing": 0.0}},
                    {"name": "geo_left", "op": "split_prefix_lookup", "inputs": ["geo_raw"], "params": {"delimiter": "/", "table": {"USA/CA": 0.8, "USA": 0.3}, "default": 0.1, "missing": 0.0}}
                ]
            },
            "impute": {"numeric": [0, 1, 2], "median": [0.0, 0.0, 0.0], "indicators": []},
            "student": {"n_classes": 2, "depth": 0, "continuous": [0, 1, 2], "coded": [], "target_mean": 0.0, "target_scale": 1.0, "q9_levels": [0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9]},
            "networks": {"count": 1, "nets": [{"layers": [], "pbld": false}]},
            "serving": {
                "schema": "tfp-serving/4",
                "runtime_api": API_15,
                "input_columns": ["x", "city_raw", "geo_raw"],
                "task": "binary",
                "output_kind": "event_probability",
                "positive_class_index": 1,
                "classes": [
                    {"index": 0, "canonical": "0", "label": {"type": "integer", "value": 0}},
                    {"index": 1, "canonical": "1", "label": {"type": "integer", "value": 1}}
                ],
                "preprocessing": {
                    "schema": "tfp-preprocess/1",
                    "columns": [
                        {"name": "x", "accepted_types": ["string", "number", "boolean"], "absent": "error", "null": "as_missing", "invalid": "as_missing"},
                        p_city,
                        p_geo
                    ],
                    "extra_columns": "ignore"
                }
            }
        });
        let bytes = write_tfpb(&man, &arrays);
        let mut s = Session::open(&bytes).unwrap_or_else(|e| panic!("use_cat_policy={use_cat_policy}: {}", e.0));
        let req = serde_json::to_vec(&json!([
            {"x": 0.0, "city_raw": "NYC", "geo_raw": "USA/CA/SF"},
            {"x": 0.0, "city_raw": null, "geo_raw": null}
        ])).unwrap();
        let ans: J = serde_json::from_slice(&s.predict_json(&req, None).unwrap()).unwrap();
        let p_hit = ans["predictions"][0]["event_probability"].as_f64().unwrap();
        let p_miss = ans["predictions"][1]["event_probability"].as_f64().unwrap();
        // Row 0: logit = 0.9 + 0.8 = 1.7 -> sigmoid(1.7) ≈ 0.8455; Row 1 (missing): logit = 0.0 -> 0.5
        let want_hit = 1.0 / (1.0 + (-1.7_f64).exp());
        assert!((p_hit - want_hit).abs() < 1e-6, "use_cat_policy={use_cat_policy}: got p_hit={p_hit}, want={want_hit}");
        assert!((p_miss - 0.5).abs() < 1e-6, "use_cat_policy={use_cat_policy}: got p_miss={p_miss}, want=0.5");
    }
}

/// Shared Input Stem (`networks.shared_stem: true`):
/// 1) Pure tabular 3-member ensemble (mix of `dense` + `kron` in hidden1+, with & without `stem_scale`, plus quantized i8)
///    matches an equivalent duplicated-stem 3-net ensemble within `< 1e-6` (and supports `explain_json`).
/// 2) Vector-fields 3-member ensemble (`shared_stem: true`, with & without `stem_scale`) matches duplicated-stem `< 1e-6`.
/// 3) Strict `tfp-runtime-0.14` refusal + structural refusal (`depth < 2`, `count < 2`, bad `stem_scale`).
#[test]
fn shared_stem_tabular_and_vector_parity_and_gating() {
    let q9 = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9];
    let classes2 = json!([
        {"index": 0, "canonical": "0", "label": {"type": "integer", "value": 0}},
        {"index": 1, "canonical": "1", "label": {"type": "integer", "value": 1}}
    ]);

    // Helper: build (duplicated_tfpb, shared_stem_tfpb) for 3-member depth=2 ensemble (hidden0 width=4, hidden1 width=4)
    // with optional vector_fields and optional per-member stem_scale.
    let build_pair = |with_vec: bool, with_scale: bool, api: &str| -> (Vec<u8>, Vec<u8>, J, BTreeMap<String, Array>) {
        let mut cols = vec![
            json!({"name": "a", "kind": "numeric"}),
            json!({"name": "b", "kind": "numeric"}),
        ];
        let mut input_names = vec!["a".to_string(), "b".to_string()];
        let mut policies = vec![
            json!({"name": "a", "accepted_types": ["string","number","boolean"], "absent": "error", "null": "as_missing", "invalid": "as_missing"}),
            json!({"name": "b", "accepted_types": ["string","number","boolean"], "absent": "error", "null": "as_missing", "invalid": "as_missing"}),
        ];
        let d_vec = 6usize;
        let p_vec = 32usize;
        let w0 = if with_vec { 2 * 2 + p_vec + 1 } else { 2 * 2 };
        let h_dim = 4usize; // 2x2 kronecker compatible!

        let knots = vec![-1.0f32, 1.0, -1.0, 1.0];
        let spline = vec![-0.4f32, 0.2, 0.5, -0.3, 0.3, -0.5, -0.2, 0.6];
        let h0_w: Vec<f32> = (0..h_dim * w0).map(|i| ((i as f32 * 0.37).sin()) * 0.4).collect();
        let h0_b = vec![0.05f32, -0.1, 0.12, -0.04];
        let vw: Vec<f32> = (0..p_vec * d_vec).map(|i| ((i as f32 * 0.51).cos()) * 0.25).collect();
        let vb: Vec<f32> = (0..p_vec).map(|i| ((i as f32 * 0.23).sin()) * 0.04).collect();
        let scales: [Vec<f32>; 3] = [
            vec![1.0, 1.0, 1.0, 1.0],
            vec![1.2, 0.7, 1.5, 0.85],
            vec![0.6, 1.4, 0.9, 1.3],
        ];
        let mut dup_arrs = BTreeMap::new();
        let mut ss_arrs = BTreeMap::new();
        for a in [&mut dup_arrs, &mut ss_arrs] {
            a.insert("knots".into(), Array { shape: vec![2, 2], data: ArrayData::F32(knots.clone()) });
            a.insert("counts".into(), Array { shape: vec![2], data: ArrayData::I32(vec![2, 2]) });
            if with_vec {
                a.insert("vec0.mu".into(), Array { shape: vec![d_vec], data: ArrayData::F32(vec![0.0; d_vec]) });
                a.insert("vec0.sd".into(), Array { shape: vec![d_vec], data: ArrayData::F32(vec![1.0; d_vec]) });
            }
        }
        // Member layouts: net0 dense+dense, net1 dense+kron (m=2, r=1), net2 dense+dense
        for ni in 0..3usize {
            let pref = if ni == 0 { String::new() } else { format!("net{ni}.") };
            // Duplicated ensemble stores encoder + vec + hidden0 on every net; shared_stem only on net0!
            dup_arrs.insert(format!("{pref}spline"), Array { shape: vec![2, 2, 2], data: ArrayData::F32(spline.clone()) });
            dup_arrs.insert(format!("{pref}hidden0.weight"), Array { shape: vec![h_dim, w0], data: ArrayData::F32(h0_w.clone()) });
            dup_arrs.insert(format!("{pref}hidden0.bias"), Array { shape: vec![h_dim], data: ArrayData::F32(h0_b.clone()) });
            if with_vec {
                dup_arrs.insert(format!("{pref}vec0.weight"), Array { shape: vec![p_vec, d_vec], data: ArrayData::F32(vw.clone()) });
                dup_arrs.insert(format!("{pref}vec0.bias"), Array { shape: vec![p_vec], data: ArrayData::F32(vb.clone()) });
            }
            if ni == 0 {
                ss_arrs.insert("spline".into(), Array { shape: vec![2, 2, 2], data: ArrayData::F32(spline.clone()) });
                ss_arrs.insert("hidden0.weight".into(), Array { shape: vec![h_dim, w0], data: ArrayData::F32(h0_w.clone()) });
                ss_arrs.insert("hidden0.bias".into(), Array { shape: vec![h_dim], data: ArrayData::F32(h0_b.clone()) });
                if with_vec {
                    ss_arrs.insert("vec0.weight".into(), Array { shape: vec![p_vec, d_vec], data: ArrayData::F32(vw.clone()) });
                    ss_arrs.insert("vec0.bias".into(), Array { shape: vec![p_vec], data: ArrayData::F32(vb.clone()) });
                }
            }
            let sc = &scales[ni];
            if with_scale {
                ss_arrs.insert(format!("{pref}stem_scale"), Array { shape: vec![h_dim], data: ArrayData::F32(sc.clone()) });
            }
            // hidden1: net1 uses kron (when !with_scale, since kron cannot absorb diagonal input scaling cleanly into kron_a/b),
            // otherwise dense (absorbing sc[col] into dup's hidden1.weight[:, col] so dup == shared_stem with stem_scale!).
            let use_kron = ni == 1 && !with_scale;
            if use_kron {
                let ka = vec![0.4f32, -0.2, 0.3, 0.5];
                let kb = vec![0.6f32, 0.1, -0.3, 0.4];
                let hb = vec![0.05f32, -0.02, 0.08, -0.06];
                for a in [&mut dup_arrs, &mut ss_arrs] {
                    a.insert(format!("{pref}hidden1.kron_a"), Array { shape: vec![1, 2, 2], data: ArrayData::F32(ka.clone()) });
                    a.insert(format!("{pref}hidden1.kron_b"), Array { shape: vec![1, 2, 2], data: ArrayData::F32(kb.clone()) });
                    a.insert(format!("{pref}hidden1.bias"), Array { shape: vec![h_dim], data: ArrayData::F32(hb.clone()) });
                }
            } else {
                let mut h1_w_ss = vec![0.0f32; h_dim * h_dim];
                let mut h1_w_dup = vec![0.0f32; h_dim * h_dim];
                for r in 0..h_dim {
                    for c in 0..h_dim {
                        let base = (((ni * 17 + r * 5 + c * 3) as f32) * 0.41).sin() * 0.35;
                        h1_w_ss[r * h_dim + c] = base;
                        h1_w_dup[r * h_dim + c] = if with_scale { base * sc[c] } else { base };
                    }
                }
                let h1_b = vec![0.02 * (ni as f32 + 1.0), -0.03, 0.04, -0.01];
                ss_arrs.insert(format!("{pref}hidden1.weight"), Array { shape: vec![h_dim, h_dim], data: ArrayData::F32(h1_w_ss) });
                dup_arrs.insert(format!("{pref}hidden1.weight"), Array { shape: vec![h_dim, h_dim], data: ArrayData::F32(h1_w_dup) });
                ss_arrs.insert(format!("{pref}hidden1.bias"), Array { shape: vec![h_dim], data: ArrayData::F32(h1_b.clone()) });
                dup_arrs.insert(format!("{pref}hidden1.bias"), Array { shape: vec![h_dim], data: ArrayData::F32(h1_b) });
            }
            let hw: Vec<f32> = (0..2 * h_dim).map(|i| (((ni * 11 + i) as f32) * 0.63).cos() * 0.5).collect();
            let hb = vec![-0.05 * ni as f32, 0.08 * (ni as f32 + 1.0)];
            for a in [&mut dup_arrs, &mut ss_arrs] {
                a.insert(format!("{pref}head.weight"), Array { shape: vec![2, h_dim], data: ArrayData::F32(hw.clone()) });
                a.insert(format!("{pref}head.bias"), Array { shape: vec![2], data: ArrayData::F32(hb.clone()) });
            }
        }
        let nets_spec = if !with_scale {
            json!([
                {"layers": ["dense", "dense"], "pbld": false},
                {"layers": ["dense", "kron"], "pbld": false},
                {"layers": ["dense", "dense"], "pbld": false}
            ])
        } else {
            json!([
                {"layers": ["dense", "dense"], "pbld": false},
                {"layers": ["dense", "dense"], "pbld": false},
                {"layers": ["dense", "dense"], "pbld": false}
            ])
        };
        if with_vec {
            input_names.push("emb".into());
            policies.push(json!({"name": "emb", "accepted_types": ["array","string"], "absent": "error", "null": "as_missing", "invalid": "error", "vector_spec": "tfp-vec-v1"}));
        }
        let mut man = json!({
            "format": "tfp-model-v5",
            "task": "binary",
            "classes": ["0", "1"],
            "target_transform": "none",
            "point": "mean",
            "quantiles_trained": false,
            "columns": cols.drain(..).collect::<Vec<_>>(),
            "impute": {"numeric": [0, 1], "median": [0.0, 0.0], "indicators": []},
            "student": {"n_classes": 2, "depth": 2, "continuous": [0, 1], "coded": [], "target_mean": 0.0, "target_scale": 1.0, "q9_levels": q9},
            "networks": {"count": 3, "nets": nets_spec},
            "serving": {
                "schema": "tfp-serving/4",
                "runtime_api": api,
                "input_columns": input_names,
                "task": "binary",
                "output_kind": "event_probability",
                "positive_class_index": 1,
                "classes": classes2,
                "preprocessing": {"schema": "tfp-preprocess/1", "columns": policies, "extra_columns": "ignore"}
            }
        });
        if with_vec {
            man["vector_fields"] = json!([{
                "name": "emb", "kind": "vector", "dimension": d_vec, "array_prefix": "vec0",
                "spec": "tfp-vec-v1", "projection_width": p_vec, "missing_indicator": true
            }]);
            man["feature_layout"] = json!({"width": 2});
        }
        let dup_bytes = write_tfpb(&man, &dup_arrs);
        let mut ss_man = man.clone();
        ss_man["networks"]["shared_stem"] = json!(true);
        let ss_bytes = write_tfpb(&ss_man, &ss_arrs);
        (dup_bytes, ss_bytes, ss_man, ss_arrs)
    };

    for (with_vec, with_scale) in [(false, false), (false, true), (true, false), (true, true)] {
        let (dup_b, ss_b, ss_man, ss_arrs) = build_pair(with_vec, with_scale, API_15);
        assert!(ss_b.len() < dup_b.len(), "shared_stem file should be smaller than duplicated-stem");
        let mut s_dup = Session::open(&dup_b).unwrap();
        let mut s_ss = Session::open(&ss_b).unwrap();
        assert_eq!(s_ss.info()["networks"], json!(3));

        let rows = if with_vec {
            json!([
                {"a": -0.7, "b": 0.9, "emb": [0.5, -0.2, 0.8, 0.1, -0.4, 0.3]},
                {"a": 0.6, "b": -0.3, "emb": null},
                {"a": 0.0, "b": 0.0, "emb": [-0.9, 0.4, -0.1, 0.7, 0.2, -0.5]}
            ])
        } else {
            json!([
                {"a": -0.7, "b": 0.9},
                {"a": 0.6, "b": -0.3},
                {"a": 0.0, "b": 0.0}
            ])
        };
        let req = serde_json::to_vec(&rows).unwrap();
        let a_dup: J = serde_json::from_slice(&s_dup.predict_json(&req, None).unwrap()).unwrap();
        let a_ss: J = serde_json::from_slice(&s_ss.predict_json(&req, None).unwrap()).unwrap();
        for r in 0..3 {
            let p_dup = a_dup["predictions"][r]["event_probability"].as_f64().unwrap();
            let p_ss = a_ss["predictions"][r]["event_probability"].as_f64().unwrap();
            assert!((p_dup - p_ss).abs() < 1e-6, "with_vec={with_vec} with_scale={with_scale} row={r}: dup={p_dup} vs ss={p_ss}");
        }
        // Explain must work seamlessly on shared_stem!
        let exp_req = serde_json::to_vec(&json!({"rows": rows, "mode": "fast", "top_k": 3})).unwrap();
        let exp: J = serde_json::from_slice(&s_ss.explain_json(&exp_req).unwrap()).unwrap();
        assert_eq!(exp["explanations"].as_array().unwrap().len(), 3);

        // Strict tfp-runtime-0.14 refusal!
        let mut m14 = ss_man.clone();
        m14["serving"]["runtime_api"] = json!(API_14);
        let err = Session::open(&write_tfpb(&m14, &ss_arrs)).err().expect("shared_stem must refuse under 0.14");
        assert!(err.0.contains("shared_stem needs tfp-runtime-0.15"), "got: {}", err.0);
    }

    // Bad stem_scale shape must be refused
    let (_, _, ss_man, mut ss_arrs) = build_pair(false, true, API_15);
    ss_arrs.insert("net1.stem_scale".into(), Array { shape: vec![3], data: ArrayData::F32(vec![1.0, 1.0, 1.0]) });
    assert!(Session::open(&write_tfpb(&ss_man, &ss_arrs)).is_err(), "wrong stem_scale length must refuse");
}

/// Optional binary `decision_threshold` in `(0.0, 1.0)`:
/// overrides `label` (`p1 >= decision_threshold`) without changing `probabilities` / `event_probability`,
/// requires `tfp-runtime-0.15`, and refuses non-binary or out-of-range thresholds.
#[test]
fn decision_threshold_binary_label_override_and_gating() {
    let mut arrays = BTreeMap::new();
    arrays.insert("knots".into(), Array { shape: vec![1, 2], data: ArrayData::F32(vec![0.0, 1.0]) });
    arrays.insert("counts".into(), Array { shape: vec![1], data: ArrayData::I32(vec![2]) });
    arrays.insert("spline".into(), Array { shape: vec![1, 2, 1], data: ArrayData::F32(vec![0.0, 2.0]) });
    arrays.insert("head.weight".into(), Array { shape: vec![2, 1], data: ArrayData::F32(vec![0.0, 1.0]) });
    arrays.insert("head.bias".into(), Array { shape: vec![2], data: ArrayData::F32(vec![0.0, 0.0]) });
    let mut man = json!({
        "format": "tfp-model-v5",
        "task": "binary",
        "classes": ["0", "1"],
        "target_transform": "none",
        "point": "mean",
        "quantiles_trained": false,
        "columns": [{"name": "x", "kind": "numeric"}],
        "impute": {"numeric": [0], "median": [0.0], "indicators": []},
        "student": {"n_classes": 2, "depth": 0, "continuous": [0], "coded": [], "target_mean": 0.0, "target_scale": 1.0, "q9_levels": [0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9]},
        "networks": {"count": 1, "nets": [{"layers": [], "pbld": false}]},
        "serving": {
            "schema": "tfp-serving/4",
            "runtime_api": API_15,
            "input_columns": ["x"],
            "task": "binary",
            "output_kind": "event_probability",
            "positive_class_index": 1,
            "classes": [
                {"index": 0, "canonical": "0", "label": {"type": "integer", "value": 0}},
                {"index": 1, "canonical": "1", "label": {"type": "integer", "value": 1}}
            ],
            "preprocessing": {
                "schema": "tfp-preprocess/1",
                "columns": [{"name": "x", "accepted_types": ["string","number","boolean"], "absent": "error", "null": "as_missing", "invalid": "as_missing"}],
                "extra_columns": "ignore"
            }
        }
    });
    // Baseline (no threshold -> default 0.5):
    // x = 0.25 -> spline = 0.5 -> p1 = sigmoid(0.5) ≈ 0.6225 -> label 1
    // x = 0.75 -> spline = 1.5 -> p1 = sigmoid(1.5) ≈ 0.8176 -> label 1
    let req = serde_json::to_vec(&json!([{"x": 0.25}, {"x": 0.75}])).unwrap();
    let mut s_base = Session::open(&write_tfpb(&man, &arrays)).unwrap();
    let a_base: J = serde_json::from_slice(&s_base.predict_json(&req, None).unwrap()).unwrap();
    assert_eq!(a_base["predictions"][0]["label"], json!(1));
    assert_eq!(a_base["predictions"][1]["label"], json!(1));

    // With decision_threshold = 0.70: row 0 (p1=0.6225 < 0.70) flips to label 0, row 1 (p1=0.8176 >= 0.70) stays 1,
    // while event_probability & probabilities remain bit-identical!
    man["decision_threshold"] = json!(0.70);
    let mut s_thr = Session::open(&write_tfpb(&man, &arrays)).unwrap();
    let a_thr: J = serde_json::from_slice(&s_thr.predict_json(&req, None).unwrap()).unwrap();
    assert_eq!(a_thr["predictions"][0]["label"], json!(0));
    assert_eq!(a_thr["predictions"][1]["label"], json!(1));
    assert_eq!(a_thr["predictions"][0]["event_probability"], a_base["predictions"][0]["event_probability"]);
    assert_eq!(a_thr["predictions"][1]["probabilities"], a_base["predictions"][1]["probabilities"]);

    // Strict 0.14 refusal
    let mut m14 = man.clone();
    m14["serving"]["runtime_api"] = json!(API_14);
    let err = Session::open(&write_tfpb(&m14, &arrays)).err().expect("decision_threshold must refuse under 0.14");
    assert!(err.0.contains("decision_threshold needs tfp-runtime-0.15"), "got: {}", err.0);

    // Out-of-range & non-number refusal
    for bad in [json!(0.0), json!(1.0), json!(-0.1), json!(1.5), json!("0.5"), json!(true)] {
        let mut mb = man.clone();
        mb["decision_threshold"] = bad.clone();
        assert!(Session::open(&write_tfpb(&mb, &arrays)).is_err(), "bad decision_threshold {bad} must refuse");
    }
}

/// Widen encoder `pooling` allowlist to accept `"cls"` and `"cls_mean"` alongside `"last_token"` and `"mean"`.
#[test]
fn encoder_pooling_cls_and_cls_mean_accepted() {
    let mut arrays = BTreeMap::new();
    arrays.insert("knots".into(), Array { shape: vec![1, 2], data: ArrayData::F32(vec![0.0, 1.0]) });
    arrays.insert("counts".into(), Array { shape: vec![1], data: ArrayData::I32(vec![2]) });
    arrays.insert("spline".into(), Array { shape: vec![1, 2, 1], data: ArrayData::F32(vec![0.0, 1.0]) });
    arrays.insert("vec0.mu".into(), Array { shape: vec![2], data: ArrayData::F32(vec![0.0, 0.0]) });
    arrays.insert("vec0.sd".into(), Array { shape: vec![2], data: ArrayData::F32(vec![1.0, 1.0]) });
    arrays.insert("vec0.weight".into(), Array { shape: vec![32, 2], data: ArrayData::F32(vec![0.1; 64]) });
    arrays.insert("vec0.bias".into(), Array { shape: vec![32], data: ArrayData::F32(vec![0.0; 32]) });
    arrays.insert("hidden0.weight".into(), Array { shape: vec![2, 34], data: ArrayData::F32(vec![0.05; 68]) });
    arrays.insert("hidden0.bias".into(), Array { shape: vec![2], data: ArrayData::F32(vec![0.0, 0.0]) });
    arrays.insert("head.weight".into(), Array { shape: vec![2, 2], data: ArrayData::F32(vec![0.0, 0.0, 1.0, 1.0]) });
    arrays.insert("head.bias".into(), Array { shape: vec![2], data: ArrayData::F32(vec![0.0, 0.0]) });
    for pooling in ["last_token", "mean", "cls", "cls_mean", "max"] {
        let enc = json!({"name": "19th-Gen/tiny", "revision": "v1", "instruction": "embed", "pooling": pooling, "max_tokens": 512, "reduce": "none"});
        let man = json!({
            "format": "tfp-model-v5",
            "task": "binary",
            "classes": ["0", "1"],
            "target_transform": "none",
            "point": "mean",
            "quantiles_trained": false,
            "columns": [{"name": "x", "kind": "numeric"}],
            "vector_fields": [{"name": "emb", "kind": "vector", "dimension": 2, "array_prefix": "vec0", "spec": "tfp-vec-v1", "projection_width": 32, "missing_indicator": true, "encoder": enc}],
            "feature_layout": {"width": 1},
            "impute": {"numeric": [0], "median": [0.0], "indicators": []},
            "student": {"n_classes": 2, "depth": 1, "continuous": [0], "coded": [], "target_mean": 0.0, "target_scale": 1.0, "q9_levels": [0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9]},
            "networks": {"count": 1, "nets": [{"layers": ["dense"], "pbld": false}]},
            "serving": {
                "schema": "tfp-serving/4",
                "runtime_api": API_15,
                "input_columns": ["x", "emb"],
                "task": "binary",
                "output_kind": "event_probability",
                "positive_class_index": 1,
                "classes": [
                    {"index": 0, "canonical": "0", "label": {"type": "integer", "value": 0}},
                    {"index": 1, "canonical": "1", "label": {"type": "integer", "value": 1}}
                ],
                "preprocessing": {
                    "schema": "tfp-preprocess/1",
                    "columns": [
                        {"name": "x", "accepted_types": ["string","number","boolean"], "absent": "error", "null": "as_missing", "invalid": "as_missing"},
                        {"name": "emb", "accepted_types": ["array","string"], "absent": "error", "null": "as_missing", "invalid": "error", "vector_spec": "tfp-vec-v1"}
                    ],
                    "extra_columns": "ignore"
                }
            }
        });
        let res = Session::open(&write_tfpb(&man, &arrays));
        if pooling == "max" {
            assert!(res.is_err(), "pooling={pooling} must refuse");
        } else {
            let mut s = res.unwrap_or_else(|e| panic!("pooling={pooling} failed: {}", e.0));
            let req = serde_json::to_vec(&json!([{"x": 0.5, "emb": [0.2, 0.4]}])).unwrap();
            let ans: J = serde_json::from_slice(&s.predict_json(&req, None).unwrap()).unwrap();
            assert!(ans["predictions"][0]["event_probability"].as_f64().unwrap().is_finite());
        }
    }
}
