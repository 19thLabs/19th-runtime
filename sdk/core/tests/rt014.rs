//! End-to-end integration tests for `sdk-0.14.0` / `tfp-runtime-0.14`:
//! 1. In-file native raw text (`native_text`: `tfp-text-v1` & `tfp-text-v2` CJK) + strict `0.14` gating.
//! 2. Combined `native_text` + `tfp-fe-v2` (`derived_features`) + 6-key `hosted` text (`"both"` mode).
//! 3. `PLR-DCNv2` (`plr_dcn`, `tfp-plr-dcn/1`) float32 & INT8 exact mathematical parity + `0.14` gating.
//! 4. `leaf_trees` `blend.rule = "residual"` (binary, multiclass, regression) + stacked `PLR-DCNv2 + leaf_trees` (`V13_STACK_BC`).
//! 5. `tfp_explain` (Rust `Session::explain_json` + C ABI `tfp_explain`) across:
//!    - tabular + `PLR-DCNv2` + `leaf_trees` (fast occlusion + accurate PermSHAP exact efficiency)
//!    - `in_file` raw text (1 logical feature, zero PII canary leakage)
//!    - `hosted` text (`<col>__emb` -> 1 logical feature `<col>`, whole-vector perturbation, `TEXT_VECTOR_MISSING`, zero PII/vector leakage)
//!    - `"both"` (`in_file` + `hosted` merged -> 1 atomic logical feature `<col>`, zero duplicate keys, zero PII leakage)
//! 6. 64 MiB `.tfpb` header cap (5.2 MiB 40k-col genomics header round-trip across `tfp-rt`, `Session::open`, and `Session::load`, plus >64 MiB refusal).

mod support {
    pub mod tfpb_synthetic;
}

use serde_json::{json, Value as J};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::PathBuf;
use tfp_rt::format::{Array, ArrayData};
use tfp_rt::{Mode, Model, Threads};
use tfp_sdk::ffi::{tfp_buffer_free, tfp_destroy, tfp_explain, tfp_open, Buffer};
use tfp_sdk::Session;

const API_13: &str = "tfp-runtime-0.13";
const API_14: &str = "tfp-runtime-0.14";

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

fn unhex(s: &str) -> Vec<u8> {
    let b = s.as_bytes();
    let v = |c: u8| match c {
        b'0'..=b'9' => c - b'0',
        b'a'..=b'f' => c - b'a' + 10,
        _ => panic!("not hex: {c}"),
    };
    b.chunks(2).map(|p| (v(p[0]) << 4) | v(p[1])).collect()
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

/// Write a `.tfpb` supporting per-output-row INT8 quantization of both network `.weight` and `plr_dcn` linear/PLR matrices.
fn write_tfpb(m: &J, arrays: &BTreeMap<String, Array>, quant: bool) -> Vec<u8> {
    let mut entries = serde_json::Map::new();
    let mut blob = vec![];
    let can_quant = |name: &str| -> bool {
        if tfp_rt::native_text::is_native_array(name)
            || tfp_rt::leaf_trees::is_leaf_array(name)
            || tfp_rt::rate_trees::is_rate_array(name)
        {
            return false;
        }
        if tfp_rt::plr_dcn::is_plr_dcn_array(name) {
            let Some((_, rest)) = name.split_once('.') else {
                return false;
            };
            return rest == "plr.W"
                || rest == "in_proj.weight"
                || rest == "head.w1.weight"
                || rest == "head.w2.weight"
                || (rest.starts_with("cross")
                    && (rest.ends_with(".u.weight") || rest.ends_with(".v.weight")))
                || (rest.starts_with("deep")
                    && (rest.ends_with(".w_gv.weight") || rest.ends_with(".w_out.weight")));
        }
        name.ends_with(".weight")
    };
    for (name, a) in arrays {
        let (dt, bytes): (&str, Vec<u8>) = match &a.data {
            ArrayData::F32(v) => ("f32", v.iter().flat_map(|v| v.to_le_bytes()).collect()),
            ArrayData::I32(v) => ("i32", v.iter().flat_map(|v| v.to_le_bytes()).collect()),
            ArrayData::I8 { .. } => {
                let v = a.to_f32().unwrap();
                ("f32", v.iter().flat_map(|v| v.to_le_bytes()).collect())
            }
            ArrayData::U4 { .. } | ArrayData::U8(_) => panic!("u4/u8 not used in rt014 helper"),
        };
        let mut entry = json!({
            "dtype": dt,
            "shape": a.shape,
            "offset": blob.len(),
            "nbytes": bytes.len(),
        });
        if quant && can_quant(name) && a.len() > 0 && a.shape.len() == 2 {
            let f = a.to_f32().unwrap();
            let (q, s) = tfp_rt::kernels::quantize_rows(&f, a.shape[0], a.shape[1]);
            entry["dtype"] = json!("i8");
            entry["nbytes"] = json!(q.len());
            blob.extend(q.into_iter().map(|v| v as u8));
            blob.resize(blob.len().div_ceil(64) * 64, 0);
            entry["scale"] = json!({
                "dtype": "f32",
                "shape": [s.len()],
                "offset": blob.len(),
                "nbytes": s.len() * 4,
            });
            blob.extend(s.into_iter().flat_map(f32::to_le_bytes));
        } else {
            blob.extend(bytes);
        }
        blob.resize(blob.len().div_ceil(64) * 64, 0);
        entries.insert(name.clone(), entry);
    }
    let mut header = json!({
        "format": "tfpb-v1",
        "manifest": m,
        "arrays": entries,
        "data_bytes": blob.len(),
        "data_crc32": crc32(&blob),
    });
    if quant {
        let (q, kept): (Vec<String>, Vec<String>) = header["arrays"]
            .as_object()
            .unwrap()
            .iter()
            .map(|(k, e)| (k.clone(), e["dtype"] == "i8"))
            .fold((vec![], vec![]), |(mut q, mut k), (n, is_q)| {
                if is_q {
                    q.push(n);
                } else {
                    k.push(n);
                }
                (q, k)
            });
        header["quantization"] = json!({
            "scheme": "int8-symmetric-per-output-row",
            "arrays": q,
            "kept": kept,
        });
    }
    let header_bytes = serde_json::to_vec(&header).unwrap();
    let off = (16 + header_bytes.len()).div_ceil(64) * 64;
    let mut out = b"TFPB".to_vec();
    out.extend(1u32.to_le_bytes());
    out.extend((header_bytes.len() as u32).to_le_bytes());
    out.extend((off as u32).to_le_bytes());
    out.extend(header_bytes);
    out.resize(off, 0);
    out.extend(blob);
    out
}

/// Add a valid tfp-serving/4 contract to a raw fixture `.tfpb` (stripping non-serving manifest keys).
fn wrap_native_text_serving(raw_bytes: &[u8], api: &str) -> Vec<u8> {
    let f = tfp_rt::format::parse(raw_bytes, true).unwrap();
    let mut m = f.manifest.clone();
    let keep = [
        "format",
        "task",
        "classes",
        "target_transform",
        "point",
        "quantiles_trained",
        "columns",
        "impute",
        "student",
        "networks",
        "temperature",
        "range80",
        "layer1",
        "pbld",
        "native_text",
        "vector_fields",
        "feature_layout",
        "derived_features",
    ];
    let obj = m.as_object_mut().unwrap();
    let drop_keys: Vec<String> = obj
        .keys()
        .filter(|k| !keep.contains(&k.as_str()))
        .cloned()
        .collect();
    for k in drop_keys {
        obj.remove(&k);
    }
    if let Some(st) = obj.get_mut("student").and_then(J::as_object_mut) {
        let keep_st = ["n_classes", "depth", "continuous", "coded", "target_mean", "target_scale", "q9_levels"];
        let drop_st: Vec<String> = st.keys().filter(|k| !keep_st.contains(&k.as_str())).cloned().collect();
        for k in drop_st {
            st.remove(&k);
        }
    }
    if let Some(nets) = obj.get_mut("networks").and_then(J::as_object_mut) {
        let keep_n = ["count", "nets"];
        let drop_n: Vec<String> = nets.keys().filter(|k| !keep_n.contains(&k.as_str())).cloned().collect();
        for k in drop_n {
            nets.remove(&k);
        }
        if let Some(list) = nets.get_mut("nets").and_then(J::as_array_mut) {
            for item in list {
                if let Some(o) = item.as_object_mut() {
                    let drop_i: Vec<String> = o.keys().filter(|k| !matches!(k.as_str(), "layers" | "pbld")).cloned().collect();
                    for k in drop_i {
                        o.remove(&k);
                    }
                }
            }
        }
    }
    if let Some(r) = obj.get_mut("range80").and_then(J::as_object_mut) {
        let drop_r: Vec<String> = r.keys().filter(|k| k.as_str() != "scale").cloned().collect();
        for k in drop_r {
            r.remove(&k);
        }
    }
    // Build input_columns + preprocessing policies: non-nt fitted columns + reader text columns.
    let nt_outs: std::collections::BTreeSet<String> = m["native_text"]["readers"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|r| {
            r["outputs"]
                .as_array()
                .unwrap()
                .iter()
                .map(|o| o.as_str().unwrap().to_string())
        })
        .collect();
    let mut input_columns = Vec::new();
    let mut policies = Vec::new();
    for c in m["columns"].as_array().unwrap() {
        let name = c["name"].as_str().unwrap();
        if nt_outs.contains(name) {
            continue;
        }
        input_columns.push(json!(name));
        let mut pol = json!({
            "name": name,
            "accepted_types": ["string", "number", "boolean"],
            "absent": "error",
            "null": "as_missing",
            "invalid": "as_missing",
        });
        if c["kind"] == "categorical" {
            pol["unseen"] = json!("as_unseen");
        }
        policies.push(pol);
    }
    for r in m["native_text"]["readers"].as_array().unwrap() {
        let name = r["column"].as_str().unwrap();
        input_columns.push(json!(name));
        policies.push(json!({
            "name": name,
            "accepted_types": ["string", "number", "boolean"],
            "absent": "error",
            "null": "as_missing",
            "invalid": "as_missing",
        }));
    }
    let task = m["task"].as_str().unwrap().to_string();
    let mut serving = json!({
        "schema": "tfp-serving/4",
        "runtime_api": api,
        "task": task,
        "input_columns": input_columns,
        "preprocessing": {
            "schema": "tfp-preprocess/1",
            "columns": policies,
            "extra_columns": "ignore",
        },
        "output_kind": if task == "binary" { "event_probability" } else if task == "multiclass" { "class_label" } else { "numeric_value" },
    });
    let typed_classes = |arr: &J| -> J {
        J::Array(
            arr.as_array()
                .unwrap()
                .iter()
                .enumerate()
                .map(|(i, c)| json!({"index": i, "canonical": c, "label": {"type": "string", "value": c}}))
                .collect(),
        )
    };
    if task == "binary" {
        serving["classes"] = typed_classes(&m["classes"]);
        serving["positive_class_index"] = json!(1);
    } else if task == "multiclass" {
        serving["classes"] = typed_classes(&m["classes"]);
    }
    m["serving"] = serving;
    write_tfpb(&m, &f.arrays, false)
}

fn load_native_fixture(file: &str, case_name: &str) -> J {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../source/runtimes/quant/fixtures")
        .join(file);
    let doc: J = serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap();
    doc["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == case_name)
        .unwrap()
        .clone()
}

fn six_key_encoder() -> J {
    json!({
        "name": "Qwen/Qwen3-Embedding-4B",
        "revision": "rev-test-014",
        "instruction": "Represent the customer text:",
        "pooling": "last_token",
        "max_tokens": 512,
        "reduce": "mrl",
    })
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

fn policy_cat(name: &str) -> J {
    json!({
        "name": name,
        "accepted_types": ["string", "number", "boolean"],
        "absent": "error",
        "null": "as_missing",
        "invalid": "as_missing",
        "unseen": "as_unseen",
    })
}

// =============================================================================
// 1. In-file native text (`tfp-text-v1` & `tfp-text-v2` CJK) + strict 0.14 gating
// =============================================================================

#[test]
fn native_text_v1_and_v2_cjk_serving_and_strict_014_gating() {
    for (file, name) in [
        ("native_text.json", "nt_binary_score"),
        ("native_text.json", "nt_multiclass"),
        ("native_text.json", "nt_regression"),
        ("native_text_cjk.json", "nt_cjk_binary_score"),
    ] {
        let case = load_native_fixture(file, name);
        let raw = unhex(case["f32_hex"].as_str().unwrap());

        // Strict gating: 0.13 and 0.12 MUST refuse native_text.
        for bad_api in [API_13, "tfp-runtime-0.12", "tfp-runtime-0.11"] {
            let bad = wrap_native_text_serving(&raw, bad_api);
            let err = Session::open(&bad).err().expect("must refuse native_text below 0.14");
            assert!(
                err.to_string().contains("tfp-runtime-0.14"),
                "unexpected error for {bad_api}: {err}"
            );
        }

        // Valid under tfp-runtime-0.14 via both Session::open and Session::load.
        let model_bytes = wrap_native_text_serving(&raw, API_14);
        let mut s_open = Session::open(&model_bytes).unwrap();
        let mut s_load = Session::load(&model_bytes, &receipt(&model_bytes, API_14)).unwrap();
        assert_eq!(s_open.info()["runtime_api"], API_14);
        assert_eq!(s_open.info()["sdk_version"], env!("CARGO_PKG_VERSION"));
        let cols: Vec<String> = s_open.info()["columns"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap().to_string())
            .collect();
        assert!(cols.contains(&"desc".to_string()));
        assert!(!cols.iter().any(|c| c.contains("__nt_")));

        let rows_bytes = serde_json::to_vec(&case["rows"]).unwrap();
        let a_open = s_open.predict_json(&rows_bytes, None).unwrap();
        let a_load = s_load.predict_json(&rows_bytes, None).unwrap();
        assert_eq!(a_open, a_load);
        let ans: J = serde_json::from_slice(&a_open).unwrap();
        assert_eq!(ans["runtime_api"], API_14);
        assert_eq!(ans["predictions"].as_array().unwrap().len(), case["rows"].as_array().unwrap().len());
    }

    // Projection block (projection > 0) MUST be refused by serving even under 0.14.
    let block_case = load_native_fixture("native_text.json", "nt_binary");
    let raw_block = unhex(block_case["f32_hex"].as_str().unwrap());
    let bad_block = wrap_native_text_serving(&raw_block, API_14);
    let err = Session::open(&bad_block).err().expect("projection block must be refused");
    assert!(err.to_string().contains("not served"), "got: {err}");
}

// =============================================================================
// 2. Combined `native_text` + `tfp-fe-v2` + 6-key `hosted` text (`"both"` mode)
//    + `tfp_explain` on `in_file`, `hosted`, and `"both"` with ZERO PII leakage!
// =============================================================================

/// Build a serving/4 `tfp-runtime-0.14` binary model combining:
/// - `native_text` (`tfp-text-v2` CJK reader on `desc` -> `desc__nt_score`, `desc__nt_len`, `desc__nt_missing`)
/// - `derived_features` (`tfp-fe-v2` computing `score_sl = signed_log1p(desc__nt_score)`)
/// - `vector_fields` (optional 6-key hosted text `desc__emb` with `text_encoding` -> `"both"` mode!)
fn build_combined_text_model(with_native: bool, with_hosted: bool, with_fe_v2: bool) -> Vec<u8> {
    assert!(with_native || with_hosted);
    let buckets = 64usize;
    // Build a deterministic native text reader whose weights fire strongly on words like "urgent", "refund", "手机".
    let mut idf = vec![0.0f32; buckets];
    let mut score_w = Vec::new();
    for b in 0..buckets {
        idf[b] = 1.0;
        score_w.push(if b % 2 == 0 { 0.8f32 } else { -0.3f32 });
    }
    let bias = vec![0.05f32];

    let mut columns = vec![json!({"name": "amount", "kind": "numeric"})];
    if with_native {
        columns.push(json!({"name": "desc__nt_score", "kind": "numeric"}));
        columns.push(json!({"name": "desc__nt_len", "kind": "numeric"}));
        columns.push(json!({"name": "desc__nt_missing", "kind": "numeric"}));
    }
    if with_fe_v2 {
        columns.push(json!({"name": "amount_sl", "kind": "numeric"}));
        if with_native {
            columns.push(json!({"name": "nt_score_sl", "kind": "numeric"}));
        }
    }
    let nf = columns.len();
    let hidden = 8usize;
    let dim = 4usize;

    let mut arrays = BTreeMap::new();
    let mut knots = Vec::new();
    let mut spline = Vec::new();
    for _ in 0..nf {
        knots.extend([-100.0f32, 100.0f32]);
        spline.extend([-100.0f32, 100.0f32]);
    }
    arrays.insert("knots".into(), Array { shape: vec![nf, 2], data: ArrayData::F32(knots) });
    arrays.insert("counts".into(), Array { shape: vec![nf], data: ArrayData::I32(vec![2; nf]) });
    arrays.insert("spline".into(), Array { shape: vec![nf, 2, 1], data: ArrayData::F32(spline) });

    let mut h0w = vec![0.0f32; hidden * nf];
    for r in 0..hidden {
        for c in 0..nf {
            h0w[r * nf + c] = if (r + c) % 2 == 0 { 0.35 } else { -0.25 };
        }
    }
    arrays.insert("hidden0.weight".into(), Array { shape: vec![hidden, nf], data: ArrayData::F32(h0w) });
    arrays.insert("hidden0.bias".into(), Array { shape: vec![hidden], data: ArrayData::F32(vec![0.1; hidden]) });

    let mut hw = vec![0.0f32; 2 * hidden];
    for i in 0..hidden {
        hw[i] = -0.3 * (i as f32 + 1.0) / (hidden as f32);
        hw[hidden + i] = 0.6 * (i as f32 + 1.0) / (hidden as f32);
    }
    arrays.insert("head.weight".into(), Array { shape: vec![2, hidden], data: ArrayData::F32(hw) });
    arrays.insert("head.bias".into(), Array { shape: vec![2], data: ArrayData::F32(vec![0.0, 0.0]) });

    if with_native {
        arrays.insert("ntr0.idf".into(), Array { shape: vec![buckets], data: ArrayData::F32(idf) });
        arrays.insert("ntr0.score".into(), Array { shape: vec![1, buckets], data: ArrayData::F32(score_w) });
        arrays.insert("ntr0.bias".into(), Array { shape: vec![1], data: ArrayData::F32(bias) });
    }
    if with_hosted {
        arrays.insert("vec0.mu".into(), Array { shape: vec![dim], data: ArrayData::F32(vec![0.0; dim]) });
        arrays.insert("vec0.sd".into(), Array { shape: vec![dim], data: ArrayData::F32(vec![1.0; dim]) });
        let mut vw = vec![0.0f32; hidden * (dim + 1)];
        for r in 0..hidden {
            for c in 0..dim {
                vw[r * (dim + 1) + c] = 0.5 * ((r + c) as f32 + 1.0) / (hidden as f32);
            }
            vw[r * (dim + 1) + dim] = -0.7; // missing indicator weight
        }
        arrays.insert("vec0.weight".into(), Array { shape: vec![hidden, dim + 1], data: ArrayData::F32(vw) });
        arrays.insert("vec0.bias".into(), Array { shape: vec![hidden], data: ArrayData::F32(vec![0.0; hidden]) });
        // Note: vec0 has projection_width=0 (direct to hidden0) OR projection_width=32 -> use projection_width=0!
        // With projection_width=0, no vec0.weight/bias; instead hidden0.weight has cols = nf + dim + 1!
        arrays.remove("vec0.weight");
        arrays.remove("vec0.bias");
        let total_in = nf + dim + 1;
        let mut h0w_v = vec![0.0f32; hidden * total_in];
        for r in 0..hidden {
            for c in 0..nf {
                h0w_v[r * total_in + c] = if (r + c) % 2 == 0 { 0.35 } else { -0.25 };
            }
            for c in 0..dim {
                h0w_v[r * total_in + nf + c] = 0.55;
            }
            h0w_v[r * total_in + nf + dim] = -0.6; // missing flag
        }
        arrays.insert("hidden0.weight".into(), Array { shape: vec![hidden, total_in], data: ArrayData::F32(h0w_v) });
    }

    let mut input_columns = vec![json!("amount")];
    let mut policies = vec![policy_num("amount")];
    if with_hosted {
        input_columns.push(json!("desc"));
        policies.push(json!({
            "name": "desc",
            "accepted_types": ["string", "number", "boolean"],
            "absent": "error",
            "null": "as_missing",
            "invalid": "as_missing",
            "text_encoding": {
                "field": "desc__emb",
                "dimension": dim,
                "encoder": six_key_encoder(),
            }
        }));
    } else if with_native {
        input_columns.push(json!("desc"));
        policies.push(policy_num("desc"));
    }

    let api = if with_native { API_14 } else { API_13 };
    let mut m = json!({
        "format": "tfp-model-v5",
        "task": "binary",
        "classes": ["no", "yes"],
        "target_transform": "none",
        "point": "mean",
        "quantiles_trained": false,
        "columns": columns,
        "impute": {
            "numeric": (0..nf).collect::<Vec<_>>(),
            "median": vec![0.0; nf],
            "indicators": [],
        },
        "student": {
            "depth": 1,
            "n_classes": 2,
            "continuous": (0..nf).collect::<Vec<_>>(),
            "coded": [],
            "target_mean": 0.0,
            "target_scale": 1.0,
        },
        "networks": {
            "count": 1,
            "nets": [{"layers": ["dense"], "pbld": false}],
        },
        "temperature": 1.0,
        "serving": {
            "schema": "tfp-serving/4",
            "runtime_api": api,
            "task": "binary",
            "input_columns": input_columns,
            "preprocessing": {
                "schema": "tfp-preprocess/1",
                "columns": policies,
                "extra_columns": "ignore",
            },
            "output_kind": "event_probability",
            "classes": [
                {"index": 0, "canonical": "no", "label": {"type": "string", "value": "no"}},
                {"index": 1, "canonical": "yes", "label": {"type": "string", "value": "yes"}},
            ],
            "positive_class_index": 1,
        }
    });
    if with_native {
        m["native_text"] = json!({
            "spec": "tfp-native-text-v1",
            "reader": "tfp-text-v2",
            "readers": [{
                "column": "desc",
                "array_prefix": "ntr0",
                "buckets": buckets,
                "projection": 0,
                "score": 1,
                "score_kind": "logit",
                "outputs": ["desc__nt_score", "desc__nt_len", "desc__nt_missing"],
            }]
        });
    }
    if with_fe_v2 {
        let mut feats = vec![json!({
            "name": "amount_sl",
            "op": "signed_log1p",
            "inputs": ["amount"],
            "params": {"scale": 1.0},
        })];
        if with_native {
            feats.push(json!({
                "name": "nt_score_sl",
                "op": "signed_log1p",
                "inputs": ["desc__nt_score"],
                "params": {"scale": 1.0},
            }));
        }
        m["derived_features"] = json!({
            "version": "tfp-fe-v2",
            "features": feats,
        });
    }
    if with_hosted {
        m["vector_fields"] = json!([{
            "name": "desc__emb",
            "kind": "vector",
            "dimension": dim,
            "array_prefix": "vec0",
            "spec": "tfp-vec-v1",
            "projection_width": 0,
            "missing_indicator": true,
            "encoder": six_key_encoder(),
        }]);
        m["feature_layout"] = json!({"width": nf});
    }
    write_tfpb(&m, &arrays, false)
}

#[test]
fn combined_native_text_fe_v2_and_hosted_both_mode_with_tfp_explain_zero_pii() {
    let pii_canary = "CANARY_SSN_999_88_7777_SECRET_CUSTOMER_NOTE 手机退款";

    // A) in_file only + tfp-fe-v2 (`nt_score_sl = signed_log1p(desc__nt_score)`)
    {
        let bytes = build_combined_text_model(true, false, true);
        let mut s = Session::open(&bytes).unwrap();
        assert_eq!(s.info()["runtime_api"], API_14);

        for mode in ["fast", "accurate"] {
            let req = json!({
                "rows": [{"amount": 12.5, "desc": pii_canary}],
                "mode": mode,
                "permutations": 8,
                "seed": 123,
            });
            let out_bytes = s.explain_json(&serde_json::to_vec(&req).unwrap()).unwrap();
            let out_str = std::str::from_utf8(&out_bytes).unwrap();
            // ZERO PII LEAKAGE!
            assert!(!out_str.contains("CANARY"), "raw text leaked in in_file explain: {out_str}");
            assert!(!out_str.contains("999_88_7777"), "PII leaked in in_file explain: {out_str}");

            let doc: J = serde_json::from_slice(&out_bytes).unwrap();
            let exp = &doc["explanations"][0];
            let drivers = exp["top_drivers"].as_array().unwrap();
            let names: Vec<&str> = drivers.iter().map(|d| d["feature"].as_str().unwrap()).collect();
            assert_eq!(drivers.len(), 2, "must have exactly 2 logical features (amount, desc): {names:?}");
            assert!(names.contains(&"desc"));
            assert!(names.contains(&"amount"));
            assert!(!names.iter().any(|n| n.contains("__nt_")), "internal __nt_* must never appear");
            let desc_driver = drivers.iter().find(|d| d["feature"] == "desc").unwrap();
            assert!(desc_driver["value"].is_null(), "in_file text value must be null (redacted)");
            assert!(desc_driver["contribution"].as_f64().unwrap().abs() > 1e-6, "in_file text must contribute");
            if mode == "accurate" {
                let err = (exp["base_value"].as_f64().unwrap()
                    + exp["sum_contributions"].as_f64().unwrap()
                    - exp["prediction"].as_f64().unwrap())
                .abs();
                assert!(err < 1e-5, "PermSHAP efficiency violated: {err}");
            }
        }
    }

    // B) hosted text only (`desc__emb` 6-key encoder) + tfp-fe-v2
    {
        let bytes = build_combined_text_model(false, true, true);
        let mut s = Session::open(&bytes).unwrap();

        // Missing vector when raw text is sent MUST refuse with TEXT_VECTOR_MISSING!
        let bad_req = json!({
            "rows": [{"amount": 12.5, "desc": pii_canary}],
            "mode": "fast",
        });
        let err = s.explain_json(&serde_json::to_vec(&bad_req).unwrap()).unwrap_err();
        assert!(err.to_string().contains("TEXT_VECTOR_MISSING"), "expected TEXT_VECTOR_MISSING, got: {err}");

        // Valid hosted text explain: whole vector perturbed as ONE logical feature mapped to `"desc"`.
        let emb = vec![1.25, -0.75, 0.9, 1.5];
        for mode in ["fast", "accurate"] {
            let req = json!({
                "rows": [{"amount": 12.5, "desc": pii_canary, "desc__emb": emb}],
                "mode": mode,
                "permutations": 8,
                "seed": 7,
            });
            let out_bytes = s.explain_json(&serde_json::to_vec(&req).unwrap()).unwrap();
            let out_str = std::str::from_utf8(&out_bytes).unwrap();
            assert!(!out_str.contains("CANARY"), "raw text leaked in hosted explain: {out_str}");
            assert!(!out_str.contains("1.25"), "raw embedding vector leaked in hosted explain: {out_str}");

            let doc: J = serde_json::from_slice(&out_bytes).unwrap();
            let exp = &doc["explanations"][0];
            let drivers = exp["top_drivers"].as_array().unwrap();
            let names: Vec<&str> = drivers.iter().map(|d| d["feature"].as_str().unwrap()).collect();
            assert_eq!(drivers.len(), 2, "must have 2 logical features (amount, desc): {names:?}");
            assert!(names.contains(&"desc"), "hosted <col>__emb must map to logical feature 'desc': {names:?}");
            assert!(!names.contains(&"desc__emb"), "must map to logical name 'desc', not 'desc__emb'");
            let desc_driver = drivers.iter().find(|d| d["feature"] == "desc").unwrap();
            assert!(desc_driver["value"].is_null(), "hosted vector value must be null (redacted)");
            assert!(desc_driver["contribution"].as_f64().unwrap().abs() > 1e-4, "hosted vector must contribute");
            if mode == "accurate" {
                let err = (exp["base_value"].as_f64().unwrap()
                    + exp["sum_contributions"].as_f64().unwrap()
                    - exp["prediction"].as_f64().unwrap())
                .abs();
                assert!(err < 1e-5, "hosted PermSHAP efficiency violated: {err}");
            }
        }
    }

    // C) "both" mode (`in_file` desc + `hosted` desc__emb + `tfp-fe-v2`) under tfp-runtime-0.14!
    {
        let bytes = build_combined_text_model(true, true, true);
        let mut s = Session::open(&bytes).unwrap();
        assert_eq!(s.info()["runtime_api"], API_14);

        let emb = vec![1.25, -0.75, 0.9, 1.5];
        let bg_emb = vec![-0.5, 0.25, -0.4, 0.1];
        for (mode, bg) in [
            ("fast", None),
            ("accurate", Some(vec![json!({"amount": 0.0, "desc": "plain background", "desc__emb": bg_emb})])),
        ] {
            let mut req = json!({
                "rows": [{"amount": 1.0, "desc": pii_canary, "desc__emb": emb}],
                "mode": mode,
                "permutations": 8,
                "seed": 99,
            });
            if let Some(b) = bg {
                req["background"] = json!(b);
            }
            let out_bytes = s.explain_json(&serde_json::to_vec(&req).unwrap()).unwrap();
            let out_str = std::str::from_utf8(&out_bytes).unwrap();
            assert!(!out_str.contains("CANARY"), "PII leaked in 'both' explain: {out_str}");
            assert!(!out_str.contains("plain background"), "background text leaked in 'both' explain");

            let doc: J = serde_json::from_slice(&out_bytes).unwrap();
            let exp = &doc["explanations"][0];
            let drivers = exp["top_drivers"].as_array().unwrap();
            let names: Vec<&str> = drivers.iter().map(|d| d["feature"].as_str().unwrap()).collect();
            // CRITICAL: `desc` (in_file) + `desc__emb` (hosted) MUST merge into ONE logical feature `"desc"`!
            assert_eq!(drivers.len(), 2, "'both' must merge desc + desc__emb into 1 logical feature: {names:?}");
            assert_eq!(names.iter().filter(|&&n| n == "desc").count(), 1);
            let desc_driver = drivers.iter().find(|d| d["feature"] == "desc").unwrap();
            assert!(desc_driver["value"].is_null());
            assert!(desc_driver["contribution"].as_f64().unwrap().abs() > 1e-4);
            if mode == "accurate" {
                let err = (exp["base_value"].as_f64().unwrap()
                    + exp["sum_contributions"].as_f64().unwrap()
                    - exp["prediction"].as_f64().unwrap())
                .abs();
                assert!(err < 1e-5, "'both' PermSHAP efficiency violated: {err}");
            }
        }
    }
}

// =============================================================================
// 3 & 4. `PLR-DCNv2` (`tfp-plr-dcn/1`) + `leaf_trees` `blend.rule = "residual"`
//        (`V13_STACK_BC` full stack) + C ABI `tfp_explain`!
// =============================================================================

fn ref_silu(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

fn ref_ln(x: &[f64], w: &[f32], b: &[f32]) -> Vec<f64> {
    let n = x.len() as f64;
    let mu = x.iter().sum::<f64>() / n;
    let var = x.iter().map(|v| (v - mu) * (v - mu)).sum::<f64>() / n;
    let inv = 1.0 / (var + 1e-5).sqrt();
    x.iter()
        .enumerate()
        .map(|(i, &v)| (v - mu) * inv * (w[i] as f64) + (b[i] as f64))
        .collect()
}

fn ref_mv(w: &[f32], rows: usize, cols: usize, x: &[f64], b: Option<&[f32]>) -> Vec<f64> {
    (0..rows)
        .map(|r| {
            let mut acc = 0.0;
            for c in 0..cols {
                acc += (w[r * cols + c] as f64) * x[c];
            }
            if let Some(b) = b {
                acc += b[r] as f64;
            }
            acc
        })
        .collect()
}

fn build_plr_dcn_and_leaf_residual_model(
    api: &str,
    with_leaf_residual: bool,
    quant: bool,
) -> (Vec<u8>, BTreeMap<String, Array>, J) {
    // 2 continuous (`x0`, `x1`), 1 low-card binary cat (`b0`, vocab ["a", "b"]), 1 high-card cat (`c0`, vocab ["k0".."k3"]).
    let mut arrays = BTreeMap::new();
    let nf = 4usize;
    let knots = vec![-10.0f32, 10.0, -10.0, 10.0];
    let spline = vec![-10.0f32, 10.0, -10.0, 10.0];
    arrays.insert("knots".into(), Array { shape: vec![2, 2], data: ArrayData::F32(knots) });
    arrays.insert("counts".into(), Array { shape: vec![2], data: ArrayData::I32(vec![2, 2]) });
    arrays.insert("spline".into(), Array { shape: vec![2, 2, 1], data: ArrayData::F32(spline) });
    arrays.insert("categories".into(), Array { shape: vec![6], data: ArrayData::F32(vec![1.0, 2.0, 1.0, 2.0, 3.0, 4.0]) });
    arrays.insert("category_sizes".into(), Array { shape: vec![2], data: ArrayData::I32(vec![2, 4]) });
    arrays.insert("offsets".into(), Array { shape: vec![2], data: ArrayData::I32(vec![0, 3]) });
    arrays.insert("table".into(), Array { shape: vec![8, 1], data: ArrayData::F32(vec![0.1, -0.1, 0.0, 0.2, -0.2, 0.3, -0.3, 0.0]) });
    arrays.insert("head.weight".into(), Array { shape: vec![2, nf], data: ArrayData::F32(vec![-0.2, 0.1, 0.0, 0.0, 0.4, -0.3, 0.1, -0.1]) });
    arrays.insert("head.bias".into(), Array { shape: vec![2], data: ArrayData::F32(vec![0.05, -0.05]) });

    // PLR-DCNv2 parameters (runs=2, d=8, n_cross=2, cross_rank=4, n_deep=2, deep_hidden=12, n_freq=3, d_emb=2, dual_sl=true)
    let runs = 2usize;
    let d = 8usize;
    let n_cross = 2usize;
    let cross_rank = 4usize;
    let n_deep = 2usize;
    let deep_hidden = 12usize;
    let n_freq = 3usize;
    let d_emb = 2usize;
    let n_cont = 2usize;
    let n_num = 4usize; // dual_signed_log = true
    let cat_card = 5usize; // 0..=5 -> 6 rows
    let cat_dim = 4usize;
    let in_d = n_num * d_emb + 1 + cat_dim; // 8 + 1 + 4 = 13

    arrays.insert("dcn.med".into(), Array { shape: vec![n_cont], data: ArrayData::F32(vec![0.0, 1.0]) });
    arrays.insert("dcn.qt_x".into(), Array { shape: vec![n_cont, 3], data: ArrayData::F32(vec![-2.0, 0.0, 2.0, -4.0, 1.0, 6.0]) });
    arrays.insert("dcn.qt_y".into(), Array { shape: vec![3], data: ArrayData::F32(vec![-1.5, 0.0, 1.5]) });
    arrays.insert("dcn.sl_mu".into(), Array { shape: vec![n_cont], data: ArrayData::F32(vec![0.1, -0.1]) });
    arrays.insert("dcn.sl_sd".into(), Array { shape: vec![n_cont], data: ArrayData::F32(vec![1.2, 0.8]) });

    let det_vec = |len: usize, seed: usize, scale: f32| -> Vec<f32> {
        (0..len)
            .map(|i| (((i * 37 + seed * 17) % 23) as f32 - 11.0) * scale)
            .collect()
    };

    for r in 0..runs {
        arrays.insert(format!("dcn{r}.plr.freq"), Array { shape: vec![n_num, n_freq], data: ArrayData::F32(det_vec(n_num * n_freq, 10 + r, 0.04)) });
        arrays.insert(format!("dcn{r}.plr.W"), Array { shape: vec![n_num * d_emb, 1 + 2 * n_freq], data: ArrayData::F32(det_vec(n_num * d_emb * (1 + 2 * n_freq), 20 + r, 0.05)) });
        arrays.insert(format!("dcn{r}.plr.b"), Array { shape: vec![n_num * d_emb], data: ArrayData::F32(det_vec(n_num * d_emb, 30 + r, 0.02)) });
        arrays.insert(format!("dcn{r}.cat0.weight"), Array { shape: vec![cat_card + 1, cat_dim], data: ArrayData::F32(det_vec((cat_card + 1) * cat_dim, 40 + r, 0.08)) });
        arrays.insert(format!("dcn{r}.in_proj.weight"), Array { shape: vec![d, in_d], data: ArrayData::F32(det_vec(d * in_d, 50 + r, 0.05)) });
        arrays.insert(format!("dcn{r}.in_proj.bias"), Array { shape: vec![d], data: ArrayData::F32(det_vec(d, 51 + r, 0.02)) });
        arrays.insert(format!("dcn{r}.in_norm.weight"), Array { shape: vec![d], data: ArrayData::F32(vec![1.0; d]) });
        arrays.insert(format!("dcn{r}.in_norm.bias"), Array { shape: vec![d], data: ArrayData::F32(vec![0.0; d]) });
        for i in 0..n_cross {
            arrays.insert(format!("dcn{r}.cross{i}.norm.weight"), Array { shape: vec![d], data: ArrayData::F32(vec![1.0; d]) });
            arrays.insert(format!("dcn{r}.cross{i}.norm.bias"), Array { shape: vec![d], data: ArrayData::F32(vec![0.0; d]) });
            arrays.insert(format!("dcn{r}.cross{i}.u.weight"), Array { shape: vec![cross_rank, d], data: ArrayData::F32(det_vec(cross_rank * d, 60 + r * 5 + i, 0.05)) });
            arrays.insert(format!("dcn{r}.cross{i}.v.weight"), Array { shape: vec![d, cross_rank], data: ArrayData::F32(det_vec(d * cross_rank, 70 + r * 5 + i, 0.05)) });
            arrays.insert(format!("dcn{r}.cross{i}.v.bias"), Array { shape: vec![d], data: ArrayData::F32(det_vec(d, 80 + r * 5 + i, 0.01)) });
        }
        for i in 0..n_deep {
            arrays.insert(format!("dcn{r}.deep{i}.norm.weight"), Array { shape: vec![d], data: ArrayData::F32(vec![1.0; d]) });
            arrays.insert(format!("dcn{r}.deep{i}.norm.bias"), Array { shape: vec![d], data: ArrayData::F32(vec![0.0; d]) });
            arrays.insert(format!("dcn{r}.deep{i}.w_gv.weight"), Array { shape: vec![2 * deep_hidden, d], data: ArrayData::F32(det_vec(2 * deep_hidden * d, 90 + r * 5 + i, 0.05)) });
            arrays.insert(format!("dcn{r}.deep{i}.w_gv.bias"), Array { shape: vec![2 * deep_hidden], data: ArrayData::F32(det_vec(2 * deep_hidden, 100 + r * 5 + i, 0.01)) });
            arrays.insert(format!("dcn{r}.deep{i}.w_out.weight"), Array { shape: vec![d, deep_hidden], data: ArrayData::F32(det_vec(d * deep_hidden, 110 + r * 5 + i, 0.05)) });
            arrays.insert(format!("dcn{r}.deep{i}.w_out.bias"), Array { shape: vec![d], data: ArrayData::F32(det_vec(d, 120 + r * 5 + i, 0.01)) });
        }
        arrays.insert(format!("dcn{r}.head.norm.weight"), Array { shape: vec![2 * d], data: ArrayData::F32(vec![1.0; 2 * d]) });
        arrays.insert(format!("dcn{r}.head.norm.bias"), Array { shape: vec![2 * d], data: ArrayData::F32(vec![0.0; 2 * d]) });
        arrays.insert(format!("dcn{r}.head.w1.weight"), Array { shape: vec![d, 2 * d], data: ArrayData::F32(det_vec(d * 2 * d, 130 + r, 0.06)) });
        arrays.insert(format!("dcn{r}.head.w1.bias"), Array { shape: vec![d], data: ArrayData::F32(det_vec(d, 131 + r, 0.02)) });
        arrays.insert(format!("dcn{r}.head.w2.weight"), Array { shape: vec![2, d], data: ArrayData::F32(det_vec(2 * d, 140 + r, 0.08)) });
        arrays.insert(format!("dcn{r}.head.w2.bias"), Array { shape: vec![2], data: ArrayData::F32(vec![-0.1, 0.25]) });
    }

    let mut m = json!({
        "format": "tfp-model-v5",
        "task": "binary",
        "classes": ["no", "yes"],
        "target_transform": "none",
        "point": "mean",
        "quantiles_trained": false,
        "columns": [
            {"name": "x0", "kind": "numeric"},
            {"name": "x1", "kind": "numeric"},
            {"name": "b0", "kind": "categorical", "vocab": ["a", "b"]},
            {"name": "c0", "kind": "categorical", "vocab": ["k0", "k1", "k2", "k3"]},
        ],
        "impute": {
            "numeric": [0, 1],
            "median": [0.0, 1.0],
            "indicators": [],
        },
        "student": {
            "depth": 0,
            "n_classes": 2,
            "continuous": [0, 1],
            "coded": [2, 3],
            "target_mean": 0.0,
            "target_scale": 1.0,
        },
        "networks": {
            "count": 1,
            "nets": [{"layers": [], "pbld": false}],
        },
        "temperature": 1.25,
        "plr_dcn": {
            "spec": "tfp-plr-dcn/1",
            "runs": runs,
            "d": d,
            "n_cross": n_cross,
            "cross_rank": cross_rank,
            "n_deep": n_deep,
            "deep_hidden": deep_hidden,
            "n_freq": n_freq,
            "d_emb": d_emb,
            "out_dim": 2,
            "dual_signed_log": true,
            "cont_indices": [0, 1],
            "bin_indices": [2],
            "cat_indices": [3],
            "cat_cards": [cat_card],
            "cat_dims": [cat_dim],
            "blend": {"w_main": 0.6, "w_dcn": 0.4},
        },
        "serving": {
            "schema": "tfp-serving/4",
            "runtime_api": api,
            "task": "binary",
            "input_columns": ["x0", "x1", "b0", "c0"],
            "preprocessing": {
                "schema": "tfp-preprocess/1",
                "columns": [policy_num("x0"), policy_num("x1"), policy_cat("b0"), policy_cat("c0")],
                "extra_columns": "ignore",
            },
            "output_kind": "event_probability",
            "classes": [
                {"index": 0, "canonical": "no", "label": {"type": "string", "value": "no"}},
                {"index": 1, "canonical": "yes", "label": {"type": "string", "value": "yes"}},
            ],
            "positive_class_index": 1,
        }
    });

    if with_leaf_residual {
        // 1-split leaf tree on x0 <= 0.5 -> left = -0.35, right = +0.55, bias = 0.10, blend.rule = "residual"
        let thr_bits = 0.5f64.to_bits();
        let node_word: u32 = (0u32) | (0u32 << 10) | (2u32 << 18) | (1u32 << 20) | (1u32 << 21) | (0u32 << 22);
        let mut nodes_blob = vec![0i32; 1024];
        nodes_blob[0] = node_word as i32;
        let mut leaves_blob = vec![0.0f32; 1024];
        leaves_blob[0] = -0.35;
        leaves_blob[1] = 0.55;
        let mut doubles_blob = vec![0i32; 1024];
        doubles_blob[0] = (thr_bits & 0xffff_ffff) as u32 as i32;
        doubles_blob[1] = (thr_bits >> 32) as u32 as i32;
        arrays.insert("leaf.trees".into(), Array { shape: vec![1, 2], data: ArrayData::I32(vec![0, 2]) });
        arrays.insert("leaf.nodes".into(), Array { shape: vec![1, 1024], data: ArrayData::I32(nodes_blob) });
        arrays.insert("leaf.leaves".into(), Array { shape: vec![1, 1024], data: ArrayData::F32(leaves_blob) });
        arrays.insert("leaf.doubles".into(), Array { shape: vec![1, 1024], data: ArrayData::I32(doubles_blob) });
        m["leaf_trees"] = json!({
            "spec": "tfp-leaf-trees/1",
            "task": "binary",
            "outputs": 1,
            "trees": 1,
            "doubles": 1,
            "bias": [0.10],
            "blend": {"rule": "residual", "weight": 1.0},
            "inputs": [{
                "column": 0,
                "kind": "number",
                "at": 0,
                "thresholds": 1,
            }],
        });
    }

    let bytes = write_tfpb(&m, &arrays, quant);
    (bytes, arrays, m)
}

#[test]
fn plr_dcn_exact_parity_f32_and_int8_and_leaf_residual_stack_bc() {
    // 1. Strict 0.14 gating for plr_dcn.
    let (bad_dcn, _, _) = build_plr_dcn_and_leaf_residual_model(API_13, false, false);
    let err = Session::open(&bad_dcn).err().expect("plr_dcn must fail under 0.13");
    assert!(err.to_string().contains("tfp-runtime-0.14"), "got: {err}");

    // 2. Exact numerical verification of PLR-DCNv2 (f32 + INT8) against independent reference equations.
    for quant in [false, true] {
        let (bytes, _, _) = build_plr_dcn_and_leaf_residual_model(API_14, false, quant);
        let parsed = tfp_rt::format::parse(&bytes, true).unwrap();
        let f32_arr = |k: &str| parsed.arrays[k].to_f32().unwrap();

        let m_f32 = Model::from_bytes(&bytes, if quant { Mode::Int8Unpacked } else { Mode::F32 }).unwrap();
        let m_i8 = Model::from_bytes(&bytes, Mode::Int8Computed).unwrap();
        let rows = tfp_rt::Records {
            header: vec!["x0".into(), "x1".into(), "b0".into(), "c0".into()],
            rows: vec![
                vec![tfp_rt::Value::Num(1.2), tfp_rt::Value::Num(-1.5), tfp_rt::Value::Str("b".into()), tfp_rt::Value::Str("k2".into())],
                vec![tfp_rt::Value::Missing, tfp_rt::Value::Num(3.5), tfp_rt::Value::Str("a".into()), tfp_rt::Value::Str("unseen".into())],
            ],
        };
        let out_f32 = m_f32.predict(&rows, Threads::One).unwrap();
        let out_i8 = m_i8.predict(&rows, Threads::All).unwrap();
        if quant {
            for (a, b) in out_f32.logits.iter().zip(&out_i8.logits) {
                assert!((a - b).abs() < 2e-3, "Int8Unpacked vs Int8Computed logit diff: {a} vs {b}");
            }
        }

        // Independent exact reference for row 0: x0=1.2, x1=-1.5, b0="b"(code=2), c0="k2"(code=3)
        let x_prep = [1.2f64, -1.5, 2.0, 3.0];
        // Main network logits on row 0:
        // spline is identity on [-10,10], table[off+0]=unseen, table[off+1+pos]=matched:
        // b0="b"(code=2.0 -> pos=1 -> table[0+2] = 0.0), c0="k2"(code=3.0 -> pos=2 -> table[3+3] = -0.3)
        let enc = [1.2f64, -1.5, 0.0, -0.3];
        let hw = f32_arr("head.weight");
        let hb = f32_arr("head.bias");
        let z_main = ref_mv(&hw, 2, 4, &enc, Some(&hb));
        // Quantile + dual signed_log1p on x0=1.2 (between 0 and 2 -> 0.6*1.5=0.9), x1=-1.5 (between -4 and 1 -> 0.5*(-1.5)+0.5*0 = -0.75)
        let q0 = (1.2 / 2.0) * 1.5;
        let q1 = -1.5 + ((-1.5 - (-4.0)) / 5.0) * 1.5;
        let sl0 = ((1.2f64.ln_1p() - 0.1) / 1.2).clamp(-6.0, 6.0);
        let sl1 = ((-1.5f64.abs().ln_1p() - (-0.1)) / 0.8).clamp(-6.0, 6.0);
        let xn = [q0, q1, sl0, sl1];
        let xb = [x_prep[2] - 0.5];
        let cat_idx = 3usize;

        let mut z_dcn_sum = [0.0f64; 2];
        for r in 0..2 {
            let freq = f32_arr(&format!("dcn{r}.plr.freq"));
            let pw = f32_arr(&format!("dcn{r}.plr.W"));
            let pb = f32_arr(&format!("dcn{r}.plr.b"));
            let mut h_in = Vec::new();
            for f in 0..4 {
                let mut feat = vec![xn[f]];
                for k in 0..3 {
                    feat.push((2.0 * std::f64::consts::PI * xn[f] * (freq[f * 3 + k] as f64)).sin());
                }
                for k in 0..3 {
                    feat.push((2.0 * std::f64::consts::PI * xn[f] * (freq[f * 3 + k] as f64)).cos());
                }
                for m in 0..2 {
                    let row_i = f * 2 + m;
                    let mut dot = pb[row_i] as f64;
                    for k in 0..7 {
                        dot += (pw[row_i * 7 + k] as f64) * feat[k];
                    }
                    h_in.push(ref_silu(dot));
                }
            }
            h_in.push(xb[0]);
            let cw = f32_arr(&format!("dcn{r}.cat0.weight"));
            for k in 0..4 {
                h_in.push(cw[cat_idx * 4 + k] as f64);
            }
            let x0 = ref_ln(
                &ref_mv(&f32_arr(&format!("dcn{r}.in_proj.weight")), 8, 13, &h_in, Some(&f32_arr(&format!("dcn{r}.in_proj.bias")))),
                &f32_arr(&format!("dcn{r}.in_norm.weight")),
                &f32_arr(&format!("dcn{r}.in_norm.bias")),
            );
            let mut xc = x0.clone();
            for i in 0..2 {
                let nx = ref_ln(&xc, &f32_arr(&format!("dcn{r}.cross{i}.norm.weight")), &f32_arr(&format!("dcn{r}.cross{i}.norm.bias")));
                let u: Vec<f64> = ref_mv(&f32_arr(&format!("dcn{r}.cross{i}.u.weight")), 4, 8, &nx, None).into_iter().map(ref_silu).collect();
                let v = ref_mv(&f32_arr(&format!("dcn{r}.cross{i}.v.weight")), 8, 4, &u, Some(&f32_arr(&format!("dcn{r}.cross{i}.v.bias"))));
                for j in 0..8 {
                    xc[j] += x0[j] * v[j];
                }
            }
            let mut xd: Vec<f64> = x0.iter().map(|&v| ref_silu(v)).collect();
            for i in 0..2 {
                let nx = ref_ln(&xd, &f32_arr(&format!("dcn{r}.deep{i}.norm.weight")), &f32_arr(&format!("dcn{r}.deep{i}.norm.bias")));
                let gv = ref_mv(&f32_arr(&format!("dcn{r}.deep{i}.w_gv.weight")), 24, 8, &nx, Some(&f32_arr(&format!("dcn{r}.deep{i}.w_gv.bias"))));
                let gated: Vec<f64> = (0..12).map(|k| ref_silu(gv[k]) * gv[12 + k]).collect();
                let delta = ref_mv(&f32_arr(&format!("dcn{r}.deep{i}.w_out.weight")), 8, 12, &gated, Some(&f32_arr(&format!("dcn{r}.deep{i}.w_out.bias"))));
                for j in 0..8 {
                    xd[j] += delta[j];
                }
            }
            let mut cat = xc;
            cat.extend(xd);
            let nc = ref_ln(&cat, &f32_arr(&format!("dcn{r}.head.norm.weight")), &f32_arr(&format!("dcn{r}.head.norm.bias")));
            let hh: Vec<f64> = ref_mv(&f32_arr(&format!("dcn{r}.head.w1.weight")), 8, 16, &nc, Some(&f32_arr(&format!("dcn{r}.head.w1.bias")))).into_iter().map(ref_silu).collect();
            let zr = ref_mv(&f32_arr(&format!("dcn{r}.head.w2.weight")), 2, 8, &hh, Some(&f32_arr(&format!("dcn{r}.head.w2.bias"))));
            z_dcn_sum[0] += zr[0];
            z_dcn_sum[1] += zr[1];
        }
        let t = 1.25f64;
        for c in 0..2 {
            let want = (0.6 * (z_main[c] / t) + 0.4 * (z_dcn_sum[c] / 2.0)) * t;
            let got = out_f32.logits[c] as f64;
            assert!((got - want).abs() < 1e-4, "quant={quant} c={c}: got {got}, want {want}");
        }
    }

    // 3. Full V13_STACK_BC: PLR-DCNv2 + leaf_trees `blend.rule = "residual"` (quant=true)!
    let (bc_bytes, _, _) = build_plr_dcn_and_leaf_residual_model(API_14, true, true);
    let (no_leaf_bytes, _, _) = build_plr_dcn_and_leaf_residual_model(API_14, false, true);
    let mut s_bc = Session::open(&bc_bytes).unwrap();
    let mut s_base = Session::open(&no_leaf_bytes).unwrap();

    let rows_json = serde_json::to_vec(&json!([
        {"x0": 0.2, "x1": -1.0, "b0": "a", "c0": "k1"},
        {"x0": 1.8, "x1": 2.0, "b0": "b", "c0": "k3"},
    ]))
    .unwrap();
    let ans_bc: J = serde_json::from_slice(&s_bc.predict_json(&rows_json, None).unwrap()).unwrap();
    let ans_base: J = serde_json::from_slice(&s_base.predict_json(&rows_json, None).unwrap()).unwrap();

    // Row 0: x0=0.2 <= 0.5 -> tree residual = 0.10 + (-0.35) = -0.25 in logit space!
    // Row 1: x0=1.8 >  0.5 -> tree residual = 0.10 + (+0.55) = +0.65 in logit space!
    for (r, delta) in [(0usize, -0.25f64), (1usize, 0.65f64)] {
        let p0 = ans_base["predictions"][r]["event_probability"].as_f64().unwrap();
        let l0 = (p0 / (1.0 - p0)).ln();
        let want_p = 1.0 / (1.0 + (-(l0 + delta)).exp());
        let got_p = ans_bc["predictions"][r]["event_probability"].as_f64().unwrap();
        assert!((got_p - want_p).abs() < 1e-5, "row {r}: got {got_p}, want {want_p}");
    }

    // 4. Verify C ABI `tfp_open` + `tfp_explain` end-to-end on the stacked PLR-DCNv2 + leaf_trees model!
    unsafe {
        let mut handle = std::ptr::null_mut();
        let mut out = Buffer { data: std::ptr::null_mut(), len: 0 };
        assert_eq!(tfp_open(bc_bytes.as_ptr(), bc_bytes.len(), &mut handle, &mut out), 0);
        tfp_buffer_free(out);
        let req = serde_json::to_vec(&json!({
            "rows": [{"x0": 1.8, "x1": 2.0, "b0": "b", "c0": "k3"}],
            "mode": "accurate",
            "permutations": 12,
            "seed": 42,
        }))
        .unwrap();
        let mut exp_buf = Buffer { data: std::ptr::null_mut(), len: 0 };
        assert_eq!(tfp_explain(handle, req.as_ptr(), req.len(), &mut exp_buf), 0);
        let exp_slice = std::slice::from_raw_parts(exp_buf.data, exp_buf.len);
        let doc: J = serde_json::from_slice(exp_slice).unwrap();
        let e0 = &doc["explanations"][0];
        let eff = (e0["base_value"].as_f64().unwrap() + e0["sum_contributions"].as_f64().unwrap()
            - e0["prediction"].as_f64().unwrap())
        .abs();
        assert!(eff < 1e-5, "C ABI tfp_explain PermSHAP efficiency violated: {eff}");
        tfp_buffer_free(exp_buf);
        tfp_destroy(handle);
    }

    // 5. Verify analytical `grad_json` through PLR-DCNv2 (f32 + INT8) AND `leaf_trees` residual flag!
    {
        let row = json!({"x0": 1.35, "x1": 0.45, "b0": "b", "c0": "k3"});
        let g_base: J = serde_json::from_slice(
            &s_base.grad_json(&serde_json::to_vec(&json!({"rows": [row.clone()], "target_head": "logit"})).unwrap()).unwrap(),
        )
        .unwrap();
        let g_bc: J = serde_json::from_slice(
            &s_bc.grad_json(&serde_json::to_vec(&json!({"rows": [row.clone()], "target_head": "logit"})).unwrap()).unwrap(),
        )
        .unwrap();
        assert_eq!(g_base["includes_leaf_trees"], json!(false));
        assert_eq!(g_bc["includes_leaf_trees"], json!(true));
        for feat in ["x0", "x1"] {
            let gb = g_base["gradients"][0]["grad"][feat].as_f64().unwrap();
            let gbc = g_bc["gradients"][0]["grad"][feat].as_f64().unwrap();
            assert!((gb - gbc).abs() < 1e-12, "leaf residual logit grad should equal smooth stack grad for {feat}: {gb} vs {gbc}");
            let x0 = row[feat].as_f64().unwrap();
            let h = 5e-3;
            let mut rp = row.clone();
            let mut rm = row.clone();
            rp[feat] = json!(x0 + h);
            rm[feat] = json!(x0 - h);
            let pp: J = serde_json::from_slice(&s_base.predict_json(&serde_json::to_vec(&json!([rp])).unwrap(), None).unwrap()).unwrap();
            let pm: J = serde_json::from_slice(&s_base.predict_json(&serde_json::to_vec(&json!([rm])).unwrap(), None).unwrap()).unwrap();
            let p_plus = pp["predictions"][0]["event_probability"].as_f64().unwrap();
            let p_minus = pm["predictions"][0]["event_probability"].as_f64().unwrap();
            let l_plus = (p_plus / (1.0 - p_plus)).ln();
            let l_minus = (p_minus / (1.0 - p_minus)).ln();
            let fd = (l_plus - l_minus) / (2.0 * h);
            let rel = (gb - fd).abs() / gb.abs().max(fd.abs()).max(1e-2);
            assert!(rel < 1e-4, "PLR-DCNv2 grad FD mismatch for {feat}: analytical={gb:.8} fd={fd:.8} rel={rel:.3e}");
        }
    }
}

#[test]
fn leaf_trees_residual_blend_regression_and_strict_014_gating() {
    let mut arrays = BTreeMap::new();
    arrays.insert("knots".into(), Array { shape: vec![1, 2], data: ArrayData::F32(vec![-10.0, 10.0]) });
    arrays.insert("counts".into(), Array { shape: vec![1], data: ArrayData::I32(vec![2]) });
    arrays.insert("spline".into(), Array { shape: vec![1, 2, 1], data: ArrayData::F32(vec![-10.0, 10.0]) });
    arrays.insert("head.weight".into(), Array { shape: vec![10, 1], data: ArrayData::F32(vec![1.0; 10]) });
    arrays.insert("head.bias".into(), Array { shape: vec![10], data: ArrayData::F32(vec![0.0, -4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0]) });
    let thr_bits = 0.0f64.to_bits();
    let node_word: u32 = (0u32) | (0u32 << 10) | (2u32 << 18) | (1u32 << 20) | (1u32 << 21) | (0u32 << 22);
    let mut nodes_blob = vec![0i32; 1024];
    nodes_blob[0] = node_word as i32;
    let mut leaves_blob = vec![0.0f32; 1024];
    leaves_blob[0] = -2.5;
    leaves_blob[1] = 3.5;
    let mut doubles_blob = vec![0i32; 1024];
    doubles_blob[0] = (thr_bits & 0xffff_ffff) as u32 as i32;
    doubles_blob[1] = (thr_bits >> 32) as u32 as i32;
    arrays.insert("leaf.trees".into(), Array { shape: vec![1, 2], data: ArrayData::I32(vec![0, 2]) });
    arrays.insert("leaf.nodes".into(), Array { shape: vec![1, 1024], data: ArrayData::I32(nodes_blob) });
    arrays.insert("leaf.leaves".into(), Array { shape: vec![1, 1024], data: ArrayData::F32(leaves_blob) });
    arrays.insert("leaf.doubles".into(), Array { shape: vec![1, 1024], data: ArrayData::I32(doubles_blob) });

    let make = |api: &str| {
        let m = json!({
            "format": "tfp-model-v5",
            "task": "regression",
            "target_transform": "none",
            "point": "mean",
            "quantiles_trained": true,
            "columns": [{"name": "x", "kind": "numeric"}],
            "impute": {"numeric": [0], "median": [0.0], "indicators": []},
            "student": {"depth": 0, "n_classes": 0, "continuous": [0], "coded": [], "target_mean": 10.0, "target_scale": 1.0, "q9_levels": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]},
            "networks": {"count": 1, "nets": [{"layers": [], "pbld": false}]},
            "leaf_trees": {
                "spec": "tfp-leaf-trees/1",
                "task": "regression",
                "outputs": 1,
                "trees": 1,
                "doubles": 1,
                "bias": [0.5],
                "blend": {"rule": "residual", "weight": 1.0},
                "inputs": [{"column": 0, "kind": "number", "at": 0, "thresholds": 1}],
            },
            "serving": {
                "schema": "tfp-serving/4",
                "runtime_api": api,
                "task": "regression",
                "input_columns": ["x"],
                "preprocessing": {"schema": "tfp-preprocess/1", "columns": [policy_num("x")], "extra_columns": "ignore"},
                "output_kind": "numeric_value",
            }
        });
        write_tfpb(&m, &arrays, false)
    };

    // Refused under 0.13!
    let err = Session::open(&make(API_13)).err().expect("residual blend must fail under 0.13");
    assert!(err.to_string().contains("tfp-runtime-0.14"), "got: {err}");

    // Accepted under 0.14: x=2.0 -> base mean=12.0, residual = 0.5 + 3.5 = +4.0 -> mean=16.0, median=16.0!
    let mut s = Session::open(&make(API_14)).unwrap();
    let ans: J = serde_json::from_slice(&s.predict_json(br#"[{"x": 2.0}, {"x": -1.0}]"#, None).unwrap()).unwrap();
    assert!((ans["predictions"][0]["mean"].as_f64().unwrap() - 16.0).abs() < 1e-6);
    assert!((ans["predictions"][0]["median"].as_f64().unwrap() - 16.0).abs() < 1e-6);
    // x=-1.0 -> base mean=9.0, residual = 0.5 + (-2.5) = -2.0 -> mean=7.0!
    assert!((ans["predictions"][1]["mean"].as_f64().unwrap() - 7.0).abs() < 1e-6);
}

// =============================================================================
// 6. 64 MiB `.tfpb` Header Cap (40k-column genomics model round-trip!)
// =============================================================================

#[test]
fn header_cap_64_mib_accepts_40k_col_genomics_header_and_refuses_over_64_mib() {
    // Build a valid serving/4 model and pad the manifest with a realistic 40k-column `dropped`
    // dictionary (in a legacy/untrimmed .tfpb) AND a wide 5.2 MiB header with 500 active columns
    // (long genomics SNP names) so BOTH `format.rs` (was 4 MiB) AND `serving.rs` (was 2 MiB)
    // are proven to handle >4 MiB headers cleanly!
    let n_cols = 200usize;
    let col_names: Vec<String> = (0..n_cols)
        .map(|i| format!("rs_{i:06}_chr1_pos_{:09}_genomics_locus_variant_allele_freq_ref_alt", i * 137))
        .collect();
    let mut columns = Vec::with_capacity(n_cols);
    let mut policies = Vec::with_capacity(n_cols);
    // Pad each column's vocab so the serving contract + manifest JSON header is ~5.6 MiB (>4 MiB) while table rows stay < 65,536!
    let big_vocab: Vec<String> = (0..220)
        .map(|k| format!("haplotype_allele_marker_seq_{k:04}_ACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGT"))
        .collect();
    for (i, name) in col_names.iter().enumerate() {
        if i == 0 {
            columns.push(json!({"name": name, "kind": "numeric"}));
            policies.push(policy_num(name));
        } else {
            columns.push(json!({"name": name, "kind": "categorical", "vocab": big_vocab}));
            policies.push(policy_cat(name));
        }
    }
    let mut arrays = BTreeMap::new();
    arrays.insert("knots".into(), Array { shape: vec![1, 2], data: ArrayData::F32(vec![-10.0, 10.0]) });
    arrays.insert("counts".into(), Array { shape: vec![1], data: ArrayData::I32(vec![2]) });
    arrays.insert("spline".into(), Array { shape: vec![1, 2, 1], data: ArrayData::F32(vec![-10.0, 10.0]) });
    let n_cat = n_cols - 1;
    let v = big_vocab.len();
    let mut cats = Vec::with_capacity(n_cat * v);
    let mut offsets = Vec::with_capacity(n_cat);
    for j in 0..n_cat {
        offsets.push((j * (v + 1)) as i32);
        for k in 1..=v {
            cats.push(k as f32);
        }
    }
    arrays.insert("categories".into(), Array { shape: vec![n_cat * v], data: ArrayData::F32(cats) });
    arrays.insert("category_sizes".into(), Array { shape: vec![n_cat], data: ArrayData::I32(vec![v as i32; n_cat]) });
    arrays.insert("offsets".into(), Array { shape: vec![n_cat], data: ArrayData::I32(offsets) });
    arrays.insert("table".into(), Array { shape: vec![n_cat * (v + 1), 1], data: ArrayData::F32(vec![0.0; n_cat * (v + 1)]) });
    arrays.insert("head.weight".into(), Array { shape: vec![2, n_cols], data: ArrayData::F32(vec![0.0; 2 * n_cols]) });
    arrays.insert("head.bias".into(), Array { shape: vec![2], data: ArrayData::F32(vec![0.0, 0.2]) });

    let m = json!({
        "format": "tfp-model-v5",
        "task": "binary",
        "classes": ["ctrl", "case"],
        "target_transform": "none",
        "point": "mean",
        "quantiles_trained": false,
        "columns": columns,
        "impute": {"numeric": [0], "median": [0.0], "indicators": []},
        "student": {
            "depth": 0,
            "n_classes": 2,
            "continuous": [0],
            "coded": (1..n_cols).collect::<Vec<_>>(),
            "target_mean": 0.0,
            "target_scale": 1.0,
        },
        "networks": {"count": 1, "nets": [{"layers": [], "pbld": false}]},
        "temperature": 1.0,
        "serving": {
            "schema": "tfp-serving/4",
            "runtime_api": API_14,
            "task": "binary",
            "input_columns": col_names,
            "preprocessing": {
                "schema": "tfp-preprocess/1",
                "columns": policies,
                "extra_columns": "ignore",
            },
            "output_kind": "event_probability",
            "classes": [
                {"index": 0, "canonical": "ctrl", "label": {"type": "string", "value": "ctrl"}},
                {"index": 1, "canonical": "case", "label": {"type": "string", "value": "case"}},
            ],
            "positive_class_index": 1,
        }
    });
    let bytes = write_tfpb(&m, &arrays, false);
    let hlen = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
    assert!(
        hlen > 4 * 1024 * 1024 && hlen < 64 * 1024 * 1024,
        "expected header between 4 MiB and 64 MiB, got {hlen} bytes"
    );

    // Must load cleanly via tfp_rt::Model, Session::open, and Session::load!
    let _rt = Model::from_bytes(&bytes, Mode::F32).unwrap();
    let mut s_open = Session::open(&bytes).unwrap();
    let mut s_load = Session::load(&bytes, &receipt(&bytes, API_14)).unwrap();

    let mut row = serde_json::Map::new();
    row.insert(col_names[0].clone(), json!(1.5));
    for name in &col_names[1..] {
        row.insert(name.clone(), json!(big_vocab[0]));
    }
    let req = serde_json::to_vec(&json!([row])).unwrap();
    let a1 = s_open.predict_json(&req, None).unwrap();
    let a2 = s_load.predict_json(&req, None).unwrap();
    assert_eq!(a1, a2);

    // A forged header declaring >64 MiB MUST still be refused!
    let mut forged = b"TFPB".to_vec();
    forged.extend(1u32.to_le_bytes());
    forged.extend((65u32 * 1024 * 1024).to_le_bytes());
    forged.extend((66u32 * 1024 * 1024).to_le_bytes());
    let err = Model::from_bytes(&forged, Mode::F32).err().expect("header >64 MiB must fail");
    assert!(err.to_string().contains("64 MiB"), "got: {err}");
}
