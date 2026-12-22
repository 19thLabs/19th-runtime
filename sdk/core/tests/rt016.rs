//! End-to-end integration tests for `sdk-0.16.0` / `tfp-runtime-0.16`:
//! - Pure-Rust W4/W8/`TBPE1` embedded text encoders (`text_encoders`, `text_enc.*`, `embedded_text`)
//! - Strict `<= 0.15` refusal & `0.15` feature forward-compatibility under `0.16`
//! - Hybrid `native_text` (`tfp-text-v2`) + `embedded_text` on the same column (closed-manifest merge)
//! - `explain_json` PII redaction & atomic grouping for pure and hybrid `embedded_text`
//! - `networks.shared_stem: true` + `embedded_text` multi-network ensemble
//! - `kind: "pair"` over two `embedded_text` columns sharing one embedded encoder
use serde_json::{json, Value as J};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use tfp_rt::format::{Array, ArrayData};
use tfp_rt::text_enc::{EncExecMode, TextEncoder};
use tfp_sdk::Session;

const API_14: &str = "tfp-runtime-0.14";
const API_15: &str = "tfp-runtime-0.15";
const API_16: &str = "tfp-runtime-0.16";

fn f(shape: &[usize], v: Vec<f32>) -> Array {
    Array { shape: shape.to_vec(), data: ArrayData::F32(v) }
}
fn i(shape: &[usize], v: Vec<i32>) -> Array {
    Array { shape: shape.to_vec(), data: ArrayData::I32(v) }
}
fn crc32_ref(data: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            crc = if crc & 1 != 0 { (crc >> 1) ^ 0xedb8_8320 } else { crc >> 1 };
        }
    }
    !crc
}

fn build_tfpb(manifest: &J, arrays: &BTreeMap<String, Array>) -> Vec<u8> {
    let mut entries = serde_json::Map::new();
    let mut blob = Vec::new();
    for (name, a) in arrays {
        blob.resize(blob.len().div_ceil(64) * 64, 0);
        let entry = match &a.data {
            ArrayData::F32(v) => {
                let off = blob.len();
                for &x in v {
                    blob.extend(x.to_le_bytes());
                }
                json!({"dtype":"f32","shape":a.shape,"offset":off,"nbytes":v.len()*4})
            }
            ArrayData::I32(v) => {
                let off = blob.len();
                for &x in v {
                    blob.extend(x.to_le_bytes());
                }
                json!({"dtype":"i32","shape":a.shape,"offset":off,"nbytes":v.len()*4})
            }
            ArrayData::U8(v) => {
                let off = blob.len();
                blob.extend_from_slice(v);
                json!({"dtype":"u8","shape":a.shape,"offset":off,"nbytes":v.len()})
            }
            ArrayData::I8 { q, scale } => {
                let off = blob.len();
                blob.extend(q.iter().map(|&x| x as u8));
                blob.resize(blob.len().div_ceil(64) * 64, 0);
                let soff = blob.len();
                for &s in scale {
                    blob.extend(s.to_le_bytes());
                }
                json!({
                    "dtype":"i8","shape":a.shape,"offset":off,"nbytes":q.len(),
                    "scale":{"dtype":"f32","shape":[scale.len()],"offset":soff,"nbytes":scale.len()*4}
                })
            }
            ArrayData::U4 { packed, scale, group_size } => {
                let off = blob.len();
                blob.extend_from_slice(packed);
                blob.resize(blob.len().div_ceil(64) * 64, 0);
                let soff = blob.len();
                for &s in scale {
                    blob.extend(s.to_le_bytes());
                }
                let ng = a.shape[1] / group_size;
                json!({
                    "dtype":"u4","shape":a.shape,"group_size":group_size,"offset":off,"nbytes":packed.len(),
                    "scale":{"dtype":"f32","shape":[a.shape[0], ng],"offset":soff,"nbytes":scale.len()*4}
                })
            }
        };
        blob.resize(blob.len().div_ceil(64) * 64, 0);
        entries.insert(name.clone(), entry);
    }
    let header = serde_json::to_vec(&json!({
        "format": "tfpb-v1",
        "manifest": manifest,
        "arrays": entries,
        "data_bytes": blob.len(),
        "data_crc32": crc32_ref(&blob),
    }))
    .unwrap();
    let off = (16 + header.len()).div_ceil(64) * 64;
    let mut out = b"TFPB".to_vec();
    out.extend(1u32.to_le_bytes());
    out.extend((header.len() as u32).to_le_bytes());
    out.extend((off as u32).to_le_bytes());
    out.extend(header);
    out.resize(off, 0);
    out.extend(blob);
    out
}

fn bundle1_receipt(bundle: &[u8]) -> Vec<u8> {
    let digest = format!("{:x}", Sha256::digest(bundle));
    serde_json::to_vec(&json!({
        "schema": "tfp-bundle/1",
        "model": "model.tfpb",
        "compatibility": {"binary": "tfpb-v1"},
        "files": {"model.tfpb": {"bytes": bundle.len(), "sha256": digest}}
    }))
    .unwrap()
}

fn legacy_receipt(bundle: &[u8], runtime_api: &str) -> Vec<u8> {
    let digest = format!("{:x}", Sha256::digest(bundle));
    serde_json::to_vec(&json!({
        "format": "tfp-bundle-v1",
        "runtime_api": runtime_api,
        "model": {"format": "tfpb-v1", "bytes": bundle.len(), "sha256": digest}
    }))
    .unwrap()
}

fn mini_bpe_json_bytes() -> Vec<u8> {
    let mut vocab = serde_json::Map::new();
    let mut is_direct = [false; 256];
    for b in 33usize..=126 {
        is_direct[b] = true;
    }
    for b in 161usize..=172 {
        is_direct[b] = true;
    }
    for b in 174usize..=255 {
        is_direct[b] = true;
    }
    let mut extra = 0u32;
    for b in 0usize..256 {
        let ch = if is_direct[b] {
            char::from_u32(b as u32).unwrap()
        } else {
            let c = char::from_u32(256 + extra).unwrap();
            extra += 1;
            c
        };
        vocab.insert(ch.to_string(), json!(b));
    }
    vocab.insert("lo".into(), json!(256));
    vocab.insert("ss".into(), json!(257));
    vocab.insert("loss".into(), json!(258));
    vocab.insert("Ġloss".into(), json!(259));
    let tok = json!({
        "model": {"type": "BPE", "vocab": vocab, "merges": ["l o", "s s", "lo ss", "Ġ loss"]},
        "added_tokens": [
            {"id": 260, "content": "[CLS]", "special": true},
            {"id": 261, "content": "[SEP]", "special": true}
        ]
    });
    serde_json::to_vec(&tok).unwrap()
}

fn mini_tbpe1_bytes() -> Vec<u8> {
    let mut out = b"TBPE1\0\0\0".to_vec();
    let merges: [(u16, u16, u16); 4] = [
        (b'l' as u16, b'o' as u16, 256),
        (b's' as u16, b's' as u16, 257),
        (256, 257, 258),
        (b' ' as u16, 258, 259),
    ];
    out.extend((merges.len() as u32).to_le_bytes());
    out.extend(260u32.to_le_bytes());
    out.extend(261u32.to_le_bytes());
    for b in 0u32..256 {
        out.extend(b.to_le_bytes());
    }
    for (l, r, m) in merges {
        out.extend(l.to_le_bytes());
        out.extend(r.to_le_bytes());
        out.extend(m.to_le_bytes());
    }
    out
}

fn synth_i8(rows: usize, cols: usize, seed: u64) -> Array {
    let mut q = Vec::with_capacity(rows * cols);
    let mut s = vec![0.01f32; rows];
    let mut x = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    for r in 0..rows {
        s[r] = 0.004 + ((r % 7) as f32) * 0.001;
        for _ in 0..cols {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            q.push(((x % 181) as i32 - 90) as i8);
        }
    }
    Array { shape: vec![rows, cols], data: ArrayData::I8 { q, scale: s } }
}

fn synth_u4(rows: usize, cols: usize, gs: usize, seed: u64) -> Array {
    let mut packed = Vec::with_capacity(rows * (cols / 2));
    let mut scale = vec![0.02f32; rows * (cols / gs)];
    let mut x = seed.wrapping_add(0xD1B5_4A32_D192_ED03);
    for i in 0..scale.len() {
        scale[i] = 0.015 + ((i % 5) as f32) * 0.002;
    }
    for _ in 0..(rows * (cols / 2)) {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        let hi = (2 + (x % 12)) as u8;
        let lo = (2 + ((x >> 8) % 12)) as u8;
        packed.push((hi << 4) | lo);
    }
    Array { shape: vec![rows, cols], data: ArrayData::U4 { packed, scale, group_size: gs } }
}

/// Insert a complete synthetic 2-layer W4+W8 ModernBERT encoder under `text_enc.<id>.` and return its config + standalone ref encoder.
fn insert_synth_encoder(
    arrays: &mut BTreeMap<String, Array>,
    enc_id: &str,
    use_tbpe1: bool,
    dim: usize,
) -> (J, TextEncoder) {
    let d = 32usize;
    let vocab = 264usize;
    let svd_rank = 16usize;
    let p = format!("text_enc.{enc_id}.");
    let tok_bytes = if use_tbpe1 { mini_tbpe1_bytes() } else { mini_bpe_json_bytes() };

    let mut enc_arr = BTreeMap::new();
    enc_arr.insert("tokenizer".into(), Array { shape: vec![tok_bytes.len()], data: ArrayData::U8(tok_bytes) });
    enc_arr.insert("backbone.embeddings.tok_embeddings.emb.weight".into(), synth_u4(vocab, svd_rank, 16, 11));
    enc_arr.insert("backbone.embeddings.tok_embeddings.proj.weight".into(), synth_i8(d, svd_rank, 12));
    enc_arr.insert("backbone.embeddings.norm.weight".into(), f(&[d], vec![1.0; d]));
    for l in 0..2 {
        if l > 0 {
            enc_arr.insert(format!("backbone.layers.{l}.attn_norm.weight"), f(&[d], vec![1.0; d]));
        }
        enc_arr.insert(format!("backbone.layers.{l}.attn.Wqkv.weight"), synth_i8(3 * d, d, 20 + l as u64));
        enc_arr.insert(format!("backbone.layers.{l}.attn.Wo.weight"), synth_i8(d, d, 30 + l as u64));
        enc_arr.insert(format!("backbone.layers.{l}.mlp_norm.weight"), f(&[d], vec![1.0; d]));
        enc_arr.insert(format!("backbone.layers.{l}.mlp.Wi.weight"), synth_i8(2 * d, d, 40 + l as u64));
        enc_arr.insert(format!("backbone.layers.{l}.mlp.Wo.weight"), synth_i8(d, d, 50 + l as u64));
    }
    enc_arr.insert("backbone.final_norm.weight".into(), f(&[d], vec![1.0; d]));
    enc_arr.insert("dense_norm.w".into(), f(&[2 * d], vec![1.0; 2 * d]));
    enc_arr.insert("dense_head.weight".into(), synth_i8(dim, 2 * d, 60));

    let enc_cfg = json!({
        "hidden_size": d, "num_hidden_layers": 2, "num_attention_heads": 2,
        "intermediate_size": d, "vocab_size": vocab, "local_attention": 128,
        "global_attn_every_n_layers": 3, "local_rope_theta": 10000.0,
        "global_rope_theta": 160000.0, "norm_eps": 1e-5, "dense_pool": "mean_cls",
        "dense_dim": dim, "colbert_dim": 0, "has_svd_vocab": true, "svd_rank": svd_rank,
        "max_tokens": 64
    });

    let mut standalone_arr = BTreeMap::new();
    for (k, v) in &enc_arr {
        arrays.insert(format!("{p}{k}"), v.clone());
        standalone_arr.insert(format!("text_enc.{k}"), v.clone());
    }
    let standalone_bytes = build_tfpb(&json!({"format": "tfp-text-enc-v1", "config": enc_cfg}), &standalone_arr);
    let enc = TextEncoder::from_bytes(&standalone_bytes, EncExecMode::Int8Resident).unwrap();
    (enc_cfg, enc)
}

#[test]
fn rt016_embedded_text_tbpe1_json_and_strict_version_gates() {
    let dim = 32usize;
    for use_tbpe1 in [false, true] {
        let mut arrays = BTreeMap::new();
        let (enc_cfg, enc) = insert_synth_encoder(&mut arrays, "shared", use_tbpe1, dim);

        let v0 = enc.encode_text("net loss of -$18.4M", 64).unwrap();
        let v1 = enc.encode_text("net profit of +$18.4M", 64).unwrap();

        arrays.insert("vec0.mu".into(), f(&[dim], vec![0.0; dim]));
        arrays.insert("vec0.sd".into(), f(&[dim], vec![1.0; dim]));
        arrays.insert("vec0.weight".into(), f(&[32, dim], (0..32 * dim).map(|k| ((k % 17) as f32 - 8.0) * 0.02).collect()));
        arrays.insert("vec0.bias".into(), f(&[32], vec![0.01; 32]));
        arrays.insert("knots".into(), f(&[0, 2], vec![]));
        arrays.insert("counts".into(), i(&[0], vec![]));
        arrays.insert("spline".into(), f(&[0, 2, 1], vec![]));
        arrays.insert("hidden0.weight".into(), f(&[8, 33], (0..8 * 33).map(|k| ((k % 13) as f32 - 6.0) * 0.03).collect()));
        arrays.insert("hidden0.bias".into(), f(&[8], vec![0.05; 8]));
        arrays.insert("head.weight".into(), f(&[2, 8], (0..16).map(|k| ((k % 9) as f32 - 4.0) * 0.05).collect()));
        arrays.insert("head.bias".into(), f(&[2], vec![0.1, -0.1]));

        let make_manifest = |runtime_api: &str| json!({
            "format": "tfp-model-v5",
            "task": "binary",
            "classes": ["no", "yes"],
            "columns": [],
            "feature_layout": {"width": 0},
            "networks": {"count": 1, "nets": [{"layers": ["dense"], "pbld": false}]},
            "impute": {"numeric": [], "median": [], "indicators": []},
            "vector_fields": [{
                "name": "review__emb", "kind": "vector", "dimension": dim, "array_prefix": "vec0",
                "spec": "tfp-vec-v1", "projection_width": 32, "missing_indicator": true,
                "embedded_encoder": "shared", "text_column": "review", "max_tokens": 64
            }],
            "text_encoders": {"shared": enc_cfg},
            "decision_threshold": 0.45,
            "student": {"n_classes": 2, "depth": 1, "continuous": [], "coded": [], "target_mean": 0.0, "target_scale": 1.0, "q9_levels": [0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9]},
            "serving": {
                "schema": "tfp-serving/4",
                "runtime_api": runtime_api,
                "input_columns": ["review"],
                "task": "binary",
                "output_kind": "event_probability",
                "classes": [
                    {"index": 0, "canonical": "no", "label": {"type": "string", "value": "no"}},
                    {"index": 1, "canonical": "yes", "label": {"type": "string", "value": "yes"}}
                ],
                "positive_class_index": 1,
                "preprocessing": {
                    "schema": "tfp-preprocess/1",
                    "extra_columns": "ignore",
                    "columns": [{
                        "name": "review",
                        "accepted_types": ["string", "number", "boolean"],
                        "absent": "error",
                        "null": "as_missing",
                        "invalid": "as_missing",
                        "embedded_text": {"field": "review__emb", "dimension": dim, "encoder": "shared"}
                    }]
                }
            }
        });

        // Strict <= 0.15 refusal!
        for old_api in [API_15, API_14, "tfp-runtime-0.13"] {
            let bad_bundle = build_tfpb(&make_manifest(old_api), &arrays);
            let msg = Session::open(&bad_bundle)
                .err()
                .unwrap_or_else(|| panic!("{old_api} must reject text_encoders"))
                .to_string();
            assert!(msg.contains("tfp-runtime-0.16"), "{old_api} error: {msg}");
        }

        // Valid tfp-runtime-0.16 via Session::open, tfp-bundle/1, AND tfp-bundle-v1!
        let bundle = build_tfpb(&make_manifest(API_16), &arrays);
        let mut s_open = Session::open(&bundle).expect("open 0.16");
        let mut s_load1 = Session::load(&bundle, &bundle1_receipt(&bundle)).expect("load bundle/1 0.16");
        let mut s_loadv1 = Session::load(&bundle, &legacy_receipt(&bundle, API_16)).expect("load bundle-v1 0.16");

        let info = s_load1.info();
        assert_eq!(info["runtime_api"], API_16);
        assert_eq!(info["sdk_version"], env!("CARGO_PKG_VERSION"));
        assert_eq!(info["self_contained"], true);
        assert!(info["supported_runtime_apis"].as_array().unwrap().iter().any(|v| v == API_16));
        // Offline downloadable contract: carries `embedded_text`, NOT hosted `text_encoding`.
        let pcol = &info["serving_contract"]["preprocessing"]["columns"][0];
        assert!(pcol.get("embedded_text").is_some());
        assert!(pcol.get("text_encoding").is_none());

        let raw_req = serde_json::to_vec(&json!([
            {"review": "net loss of -$18.4M"},
            {"review": "net profit of +$18.4M"},
            {"review": null}
        ]))
        .unwrap();
        let pre_req = serde_json::to_vec(&json!([
            {"review__emb": v0},
            {"review__emb": v1},
            {"review__emb": null}
        ]))
        .unwrap();

        let raw_ans: J = serde_json::from_slice(&s_load1.predict_json(&raw_req, None).unwrap()).unwrap();
        let open_ans: J = serde_json::from_slice(&s_open.predict_json(&raw_req, None).unwrap()).unwrap();
        let v1_ans: J = serde_json::from_slice(&s_loadv1.predict_json(&raw_req, None).unwrap()).unwrap();
        let pre_ans: J = serde_json::from_slice(&s_load1.predict_json(&pre_req, None).unwrap()).unwrap();
        assert_eq!(raw_ans, open_ans);
        assert_eq!(raw_ans, v1_ans);

        for r in 0..3 {
            let a = raw_ans["predictions"][r]["probabilities"].as_array().unwrap();
            let b = pre_ans["predictions"][r]["probabilities"].as_array().unwrap();
            for c in 0..2 {
                assert!((a[c].as_f64().unwrap() - b[c].as_f64().unwrap()).abs() < 1e-6);
            }
        }
        let p0 = raw_ans["predictions"][0]["probabilities"][1].as_f64().unwrap();
        let p1 = raw_ans["predictions"][1]["probabilities"][1].as_f64().unwrap();
        assert!((p0 - p1).abs() > 1e-5, "distinct texts must yield distinct probs");
    }
}

#[test]
fn rt016_hybrid_native_text_and_embedded_text_and_explain_pii_redaction() {
    let dim = 32usize;
    let mut arrays = BTreeMap::new();
    let (enc_cfg, enc) = insert_synth_encoder(&mut arrays, "shared", true, dim);

    // Hybrid model: numeric `price` + native_text (`tfp-text-v2`, 3 outputs) + embedded_text (`review__emb`) on SAME column `review`!
    // Feature width: 1 (price) + 3 (__nt_review_s0, __nt_review_len, __nt_review_miss) = 4 continuous inputs, 0 indicators.
    let buckets = 16usize;
    arrays.insert("ntr0.idf".into(), f(&[buckets], vec![1.0; buckets]));
    arrays.insert("ntr0.score".into(), f(&[1, buckets], (0..buckets).map(|k| ((k % 5) as f32 - 2.0) * 0.25).collect()));
    arrays.insert("ntr0.bias".into(), f(&[1], vec![0.05]));

    arrays.insert("vec0.mu".into(), f(&[dim], vec![0.0; dim]));
    arrays.insert("vec0.sd".into(), f(&[dim], vec![1.0; dim]));
    arrays.insert("vec0.weight".into(), f(&[32, dim], (0..32 * dim).map(|k| ((k % 19) as f32 - 9.0) * 0.03).collect()));
    arrays.insert("vec0.bias".into(), f(&[32], vec![0.02; 32]));

    // 4 continuous features, 2 knots each -> spline [4, 2, 1], hidden0 input width = 4 + 32 + 1 = 37
    arrays.insert("knots".into(), f(&[4, 2], vec![0.0, 100.0, -5.0, 5.0, 0.0, 200.0, 0.0, 1.0]));
    arrays.insert("counts".into(), i(&[4], vec![2, 2, 2, 2]));
    arrays.insert("spline".into(), f(&[4, 2, 1], vec![0.0, 1.0, -1.0, 1.0, 0.0, 1.0, 0.0, 1.0]));
    arrays.insert("hidden0.weight".into(), f(&[8, 37], (0..8 * 37).map(|k| ((k % 11) as f32 - 5.0) * 0.04).collect()));
    arrays.insert("hidden0.bias".into(), f(&[8], vec![0.02; 8]));
    arrays.insert("head.weight".into(), f(&[2, 8], (0..16).map(|k| ((k % 7) as f32 - 3.0) * 0.1).collect()));
    arrays.insert("head.bias".into(), f(&[2], vec![0.0, 0.0]));

    let nt_outs = tfp_rt::native_text::output_names("review", 0, 1);
    let manifest = json!({
        "format": "tfp-model-v5",
        "task": "binary",
        "classes": ["no", "yes"],
        "columns": [
            {"name": "price", "kind": "numeric"},
            {"name": nt_outs[0], "kind": "numeric"},
            {"name": nt_outs[1], "kind": "numeric"},
            {"name": nt_outs[2], "kind": "numeric"}
        ],
        "feature_layout": {"width": 4},
        "networks": {"count": 1, "nets": [{"layers": ["dense"], "pbld": false}]},
        "impute": {"numeric": [0, 1, 2, 3], "median": [10.0, 0.0, 0.0, 0.0], "indicators": []},
        "native_text": {
            "spec": "tfp-native-text-v1",
            "reader": "tfp-text-v2",
            "readers": [{
                "column": "review",
                "array_prefix": "ntr0",
                "buckets": buckets,
                "projection": 0,
                "score": 1,
                "score_kind": "logit",
                "outputs": nt_outs
            }]
        },
        "vector_fields": [{
            "name": "review__emb", "kind": "vector", "dimension": dim, "array_prefix": "vec0",
            "spec": "tfp-vec-v1", "projection_width": 32, "missing_indicator": true,
            "embedded_encoder": "shared", "text_column": "review", "max_tokens": 64
        }],
        "text_encoders": {"shared": enc_cfg},
        "student": {
            "n_classes": 2, "depth": 1, "continuous": [0, 1, 2, 3], "coded": [],
            "target_mean": 0.0, "target_scale": 1.0,
            "q9_levels": [0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9]
        },
        "serving": {
            "schema": "tfp-serving/4",
            "runtime_api": API_16,
            "input_columns": ["price", "review"],
            "task": "binary",
            "output_kind": "event_probability",
            "classes": [
                {"index": 0, "canonical": "no", "label": {"type": "string", "value": "no"}},
                {"index": 1, "canonical": "yes", "label": {"type": "string", "value": "yes"}}
            ],
            "positive_class_index": 1,
            "preprocessing": {
                "schema": "tfp-preprocess/1",
                "extra_columns": "ignore",
                "columns": [
                    {"name": "price", "accepted_types": ["string", "number", "boolean"], "absent": "error", "null": "as_missing", "invalid": "as_missing"},
                    {
                        "name": "review",
                        "accepted_types": ["string", "number", "boolean"],
                        "absent": "error",
                        "null": "as_missing",
                        "invalid": "as_missing",
                        "embedded_text": {"field": "review__emb", "dimension": dim, "encoder": "shared"}
                    }
                ]
            }
        }
    });

    let bundle = build_tfpb(&manifest, &arrays);
    let mut session = Session::load(&bundle, &bundle1_receipt(&bundle)).expect("hybrid native_text + embedded_text must load");

    let secret_pii = "SECRET_PII_TOKEN_9942_DO_NOT_LEAK net loss of -$18.4M";
    let v_secret = enc.encode_text(secret_pii, 64).unwrap();

    // 1. Raw-text inference matches precomputed vector + raw text (native_text reads raw text too).
    let raw_req = serde_json::to_vec(&json!([
        {"price": 42.5, "review": secret_pii},
        {"price": 42.5, "review": "net profit of +$18.4M"}
    ]))
    .unwrap();
    let pre_req = serde_json::to_vec(&json!([
        {"price": 42.5, "review": secret_pii, "review__emb": v_secret},
        {"price": 42.5, "review": "net profit of +$18.4M", "review__emb": enc.encode_text("net profit of +$18.4M", 64).unwrap()}
    ]))
    .unwrap();
    let raw_ans: J = serde_json::from_slice(&session.predict_json(&raw_req, None).unwrap()).unwrap();
    let pre_ans: J = serde_json::from_slice(&session.predict_json(&pre_req, None).unwrap()).unwrap();
    for r in 0..2 {
        for c in 0..2 {
            let a = raw_ans["predictions"][r]["probabilities"][c].as_f64().unwrap();
            let b = pre_ans["predictions"][r]["probabilities"][c].as_f64().unwrap();
            assert!((a - b).abs() < 1e-6, "hybrid parity row {r} class {c}: {a} vs {b}");
        }
    }

    // 2. Missing required text column `review` is still refused under closed serving contract!
    let missing_req = serde_json::to_vec(&json!([{"price": 42.5}])).unwrap();
    assert!(session.predict_json(&missing_req, None).is_err(), "absent required hybrid text column must refuse");

    // 3. `explain_json` MUST merge `review` + `review__emb` into ONE atomic feature and NEVER leak raw text PII!
    let exp_req = serde_json::to_vec(&json!({
        "rows": [{"price": 42.5, "review": secret_pii}],
        "background": [{"price": 10.0, "review": "net profit of +$18.4M"}],
        "permutations": 8,
        "seed": 42
    }))
    .unwrap();
    let exp_bytes = session.explain_json(&exp_req).expect("hybrid explain_json");
    let exp_text = String::from_utf8(exp_bytes.clone()).unwrap();
    assert!(!exp_text.contains("SECRET_PII_TOKEN_9942_DO_NOT_LEAK"), "PII leaked in hybrid explain_json: {exp_text}");
    let exp: J = serde_json::from_slice(&exp_bytes).unwrap();
    let contribs = exp["explanations"][0]["top_drivers"].as_array().unwrap();
    let review_entries: Vec<&J> = contribs.iter().filter(|c| c["feature"] == "review").collect();
    assert_eq!(review_entries.len(), 1, "hybrid review must be ONE atomic feature group: {contribs:?}");
    assert!(contribs.iter().all(|c| c["feature"] != "review__emb"), "review__emb must merge into review");
    assert!(review_entries[0]["value"].is_null(), "review value must be redacted to null");
    assert!(review_entries[0]["contribution"].as_f64().unwrap().abs() > 1e-6, "review contribution must be nonzero");
}

#[test]
fn rt016_pure_embedded_text_explain_redacts_pii_without_contract() {
    let dim = 32usize;
    let mut arrays = BTreeMap::new();
    let (enc_cfg, _) = insert_synth_encoder(&mut arrays, "shared", true, dim);

    arrays.insert("vec0.mu".into(), f(&[dim], vec![0.0; dim]));
    arrays.insert("vec0.sd".into(), f(&[dim], vec![1.0; dim]));
    arrays.insert("vec0.weight".into(), f(&[32, dim], (0..32 * dim).map(|k| ((k % 17) as f32 - 8.0) * 0.03).collect()));
    arrays.insert("vec0.bias".into(), f(&[32], vec![0.01; 32]));
    arrays.insert("knots".into(), f(&[0, 2], vec![]));
    arrays.insert("counts".into(), i(&[0], vec![]));
    arrays.insert("spline".into(), f(&[0, 2, 1], vec![]));
    arrays.insert("hidden0.weight".into(), f(&[8, 33], (0..8 * 33).map(|k| ((k % 13) as f32 - 6.0) * 0.04).collect()));
    arrays.insert("hidden0.bias".into(), f(&[8], vec![0.05; 8]));
    arrays.insert("head.weight".into(), f(&[2, 8], (0..16).map(|k| ((k % 9) as f32 - 4.0) * 0.08).collect()));
    arrays.insert("head.bias".into(), f(&[2], vec![0.1, -0.1]));

    let manifest = json!({
        "format": "tfp-model-v5",
        "task": "binary",
        "classes": ["no", "yes"],
        "columns": [],
        "feature_layout": {"width": 0},
        "networks": {"count": 1, "nets": [{"layers": ["dense"], "pbld": false}]},
        "impute": {"numeric": [], "median": [], "indicators": []},
        "vector_fields": [{
            "name": "notes__emb", "kind": "vector", "dimension": dim, "array_prefix": "vec0",
            "spec": "tfp-vec-v1", "projection_width": 32, "missing_indicator": true,
            "embedded_encoder": "shared", "text_column": "customer_notes", "max_tokens": 64
        }],
        "text_encoders": {"shared": enc_cfg},
        "student": {"n_classes": 2, "depth": 1, "continuous": [], "coded": [], "target_mean": 0.0, "target_scale": 1.0, "q9_levels": [0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9]}
    });

    let mut session = Session::open(&build_tfpb(&manifest, &arrays)).unwrap();
    let pii = "PRIVATE_SSN_123_45_6789 net loss";
    let exp_req = serde_json::to_vec(&json!({
        "rows": [{"customer_notes": pii}],
        "background": [{"customer_notes": "net profit"}],
        "permutations": 8,
        "seed": 7
    }))
    .unwrap();
    let exp_bytes = session.explain_json(&exp_req).expect("pure embedded explain_json");
    let exp_str = String::from_utf8(exp_bytes.clone()).unwrap();
    assert!(!exp_str.contains("PRIVATE_SSN_123_45_6789"), "PII leaked in explain_json: {exp_str}");
    let exp: J = serde_json::from_slice(&exp_bytes).unwrap();
    let contribs = exp["explanations"][0]["top_drivers"].as_array().unwrap();
    assert_eq!(contribs.len(), 1);
    assert_eq!(contribs[0]["feature"], "customer_notes");
    assert!(contribs[0]["value"].is_null(), "customer_notes value must be redacted");
}

#[test]
fn rt016_shared_stem_ensemble_with_embedded_text_and_pair_field() {
    let dim = 32usize;
    let pair_dim = 2 * dim + 1;
    let mut arrays = BTreeMap::new();
    let (enc_cfg, enc) = insert_synth_encoder(&mut arrays, "shared", true, dim);

    // 2 embedded text columns (`title`, `body`) + 1 pair (`tb_pair`) with `networks.shared_stem: true`, count=2, depth=2!
    for (idx, d_v) in [(0usize, dim), (1usize, dim), (2usize, pair_dim)] {
        arrays.insert(format!("vec{idx}.mu"), f(&[d_v], vec![0.0; d_v]));
        arrays.insert(format!("vec{idx}.sd"), f(&[d_v], vec![1.0; d_v]));
        arrays.insert(
            format!("vec{idx}.weight"),
            f(&[32, d_v], (0..32 * d_v).map(|k| (((k + idx * 7) % 17) as f32 - 8.0) * 0.02).collect()),
        );
        arrays.insert(format!("vec{idx}.bias"), f(&[32], vec![0.01; 32]));
    }
    // 3 vector fields * (32 + 1) = 99 input features into shared hidden0
    arrays.insert("knots".into(), f(&[0, 2], vec![]));
    arrays.insert("counts".into(), i(&[0], vec![]));
    arrays.insert("spline".into(), f(&[0, 2, 1], vec![]));
    arrays.insert("hidden0.weight".into(), f(&[16, 99], (0..16 * 99).map(|k| ((k % 13) as f32 - 6.0) * 0.02).collect()));
    arrays.insert("hidden0.bias".into(), f(&[16], vec![0.03; 16]));
    arrays.insert("hidden1.weight".into(), f(&[8, 16], (0..8 * 16).map(|k| ((k % 11) as f32 - 5.0) * 0.05).collect()));
    arrays.insert("hidden1.bias".into(), f(&[8], vec![0.01; 8]));
    arrays.insert("head.weight".into(), f(&[2, 8], (0..16).map(|k| ((k % 9) as f32 - 4.0) * 0.07).collect()));
    arrays.insert("head.bias".into(), f(&[2], vec![0.05, -0.05]));
    // net1 private tail only (shared_stem omits net1.spline, net1.vec*, net1.hidden0) + optional stem_scale
    arrays.insert("net1.stem_scale".into(), f(&[16], vec![1.05; 16]));
    arrays.insert("net1.hidden1.weight".into(), f(&[8, 16], (0..8 * 16).map(|k| ((k % 7) as f32 - 3.0) * 0.05).collect()));
    arrays.insert("net1.hidden1.bias".into(), f(&[8], vec![-0.02; 8]));
    arrays.insert("net1.head.weight".into(), f(&[2, 8], (0..16).map(|k| ((k % 5) as f32 - 2.0) * 0.09).collect()));
    arrays.insert("net1.head.bias".into(), f(&[2], vec![-0.04, 0.04]));

    let manifest = json!({
        "format": "tfp-model-v5",
        "task": "binary",
        "classes": ["no", "yes"],
        "columns": [],
        "feature_layout": {"width": 0},
        "networks": {
            "count": 2,
            "shared_stem": true,
            "nets": [
                {"layers": ["dense", "dense"], "pbld": false},
                {"layers": ["dense", "dense"], "pbld": false}
            ]
        },
        "impute": {"numeric": [], "median": [], "indicators": []},
        "vector_fields": [
            {
                "name": "title__emb", "kind": "vector", "dimension": dim, "array_prefix": "vec0",
                "spec": "tfp-vec-v1", "projection_width": 32, "missing_indicator": true,
                "embedded_encoder": "shared", "text_column": "title", "max_tokens": 64
            },
            {
                "name": "body__emb", "kind": "vector", "dimension": dim, "array_prefix": "vec1",
                "spec": "tfp-vec-v1", "projection_width": 32, "missing_indicator": true,
                "embedded_encoder": "shared", "text_column": "body", "max_tokens": 64
            },
            {
                "name": "tb_pair", "kind": "pair", "dimension": pair_dim, "array_prefix": "vec2",
                "spec": "tfp-vec-v1", "projection_width": 32, "missing_indicator": true,
                "sources": ["title__emb", "body__emb"]
            }
        ],
        "text_encoders": {"shared": enc_cfg},
        "student": {"n_classes": 2, "depth": 2, "continuous": [], "coded": [], "target_mean": 0.0, "target_scale": 1.0, "q9_levels": [0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9]},
        "serving": {
            "schema": "tfp-serving/4",
            "runtime_api": API_16,
            "input_columns": ["title", "body"],
            "task": "binary",
            "output_kind": "event_probability",
            "classes": [
                {"index": 0, "canonical": "no", "label": {"type": "string", "value": "no"}},
                {"index": 1, "canonical": "yes", "label": {"type": "string", "value": "yes"}}
            ],
            "positive_class_index": 1,
            "preprocessing": {
                "schema": "tfp-preprocess/1",
                "extra_columns": "ignore",
                "columns": [
                    {"name": "title", "accepted_types": ["string", "number", "boolean"], "absent": "error", "null": "as_missing", "invalid": "as_missing", "embedded_text": {"field": "title__emb", "dimension": dim, "encoder": "shared"}},
                    {"name": "body", "accepted_types": ["string", "number", "boolean"], "absent": "error", "null": "as_missing", "invalid": "as_missing", "embedded_text": {"field": "body__emb", "dimension": dim, "encoder": "shared"}}
                ]
            }
        }
    });

    let bundle = build_tfpb(&manifest, &arrays);
    let mut session = Session::load(&bundle, &bundle1_receipt(&bundle))
        .expect("shared_stem + embedded_text + pair must load under tfp-runtime-0.16");

    let raw_req = serde_json::to_vec(&json!([
        {"title": "net loss", "body": "quarterly loss reported"},
        {"title": "net profit", "body": "record profit reported"}
    ]))
    .unwrap();
    let pre_req = serde_json::to_vec(&json!([
        {"title__emb": enc.encode_text("net loss", 64).unwrap(), "body__emb": enc.encode_text("quarterly loss reported", 64).unwrap()},
        {"title__emb": enc.encode_text("net profit", 64).unwrap(), "body__emb": enc.encode_text("record profit reported", 64).unwrap()}
    ]))
    .unwrap();

    let raw_ans: J = serde_json::from_slice(&session.predict_json(&raw_req, None).unwrap()).unwrap();
    let pre_ans: J = serde_json::from_slice(&session.predict_json(&pre_req, None).unwrap()).unwrap();
    for r in 0..2 {
        for c in 0..2 {
            let a = raw_ans["predictions"][r]["probabilities"][c].as_f64().unwrap();
            let b = pre_ans["predictions"][r]["probabilities"][c].as_f64().unwrap();
            assert!((a - b).abs() < 1e-6, "shared_stem+pair parity row {r} class {c}: {a} vs {b}");
        }
    }
    let p0 = raw_ans["predictions"][0]["probabilities"][1].as_f64().unwrap();
    let p1 = raw_ans["predictions"][1]["probabilities"][1].as_f64().unwrap();
    assert!((p0 - p1).abs() > 1e-5, "distinct text pairs must produce distinct probabilities");
}

#[test]
fn rt016_v82_tbpe2_mrl_chunking_and_text_prefix_contract() {
    use tfp_rt::bpe::{TBPE2_FLAG_SPM_METASPACE, TBPE2_MAGIC};

    let dense_dim = 32usize;
    let mrl_dim = 16usize;
    let mut arrays = BTreeMap::new();
    let (mut enc_cfg, _) = insert_synth_encoder(&mut arrays, "shared", true, dense_dim);

    // Replace tokenizer with TBPE2 multilingual SPM-BPE + enable chunking & Matryoshka mrl_dim=16.
    let mut tbpe2 = Vec::new();
    let chars: Vec<(u32, u32)> = vec![
        ('\u{2581}' as u32, 260),
        ('[' as u32, 261),
        (']' as u32, 262),
        ('t' as u32, 263),
        ('b' as u32, 264),
        ('日' as u32, 265),
        ('本' as u32, 266),
    ];
    let merges: Vec<(u32, u32, u32)> = vec![(265, 266, 267)];
    tbpe2.extend_from_slice(TBPE2_MAGIC);
    tbpe2.extend_from_slice(&TBPE2_FLAG_SPM_METASPACE.to_le_bytes());
    tbpe2.extend_from_slice(&(chars.len() as u32).to_le_bytes());
    tbpe2.extend_from_slice(&(merges.len() as u32).to_le_bytes());
    tbpe2.extend_from_slice(&2u32.to_le_bytes());
    tbpe2.extend_from_slice(&1u32.to_le_bytes());
    for b in 0u32..256 {
        tbpe2.extend_from_slice(&(4 + b).to_le_bytes());
    }
    for (cp, tid) in &chars {
        tbpe2.extend_from_slice(&cp.to_le_bytes());
        tbpe2.extend_from_slice(&tid.to_le_bytes());
    }
    for (l, r, m) in &merges {
        tbpe2.extend_from_slice(&l.to_le_bytes());
        tbpe2.extend_from_slice(&r.to_le_bytes());
        tbpe2.extend_from_slice(&m.to_le_bytes());
    }
    arrays.insert("text_enc.shared.tokenizer".into(), Array { shape: vec![tbpe2.len()], data: ArrayData::U8(tbpe2) });
    enc_cfg["max_tokens"] = json!(16);
    enc_cfg["chunk_stride"] = json!(10);
    enc_cfg["max_chunks"] = json!(4);
    enc_cfg["mrl_dim"] = json!(mrl_dim);

    let enc = TextEncoder::from_arrays(&enc_cfg, &arrays, "text_enc.shared.", EncExecMode::Int8Resident).unwrap();
    assert_eq!(enc.output_dim(), mrl_dim);

    // Two vector fields sharing ONE encoder (`shared`) with distinct `text_prefix` values and `dimension = mrl_dim = 16`.
    for idx in 0..2usize {
        arrays.insert(format!("vec{idx}.mu"), f(&[mrl_dim], vec![0.0; mrl_dim]));
        arrays.insert(format!("vec{idx}.sd"), f(&[mrl_dim], vec![1.0; mrl_dim]));
        arrays.insert(
            format!("vec{idx}.weight"),
            f(&[32, mrl_dim], (0..32 * mrl_dim).map(|k| (((k + idx * 5) % 17) as f32 - 8.0) * 0.03).collect()),
        );
        arrays.insert(format!("vec{idx}.bias"), f(&[32], vec![0.01; 32]));
    }
    // 2 vector fields * (32 + 1) = 66 inputs into hidden0
    arrays.insert("knots".into(), f(&[0, 2], vec![]));
    arrays.insert("counts".into(), i(&[0], vec![]));
    arrays.insert("spline".into(), f(&[0, 2, 1], vec![]));
    arrays.insert("hidden0.weight".into(), f(&[8, 66], (0..8 * 66).map(|k| ((k % 13) as f32 - 6.0) * 0.03).collect()));
    arrays.insert("hidden0.bias".into(), f(&[8], vec![0.02; 8]));
    arrays.insert("head.weight".into(), f(&[2, 8], (0..16).map(|k| ((k % 7) as f32 - 3.0) * 0.08).collect()));
    arrays.insert("head.bias".into(), f(&[2], vec![0.0, 0.0]));

    let manifest = json!({
        "format": "tfp-model-v5",
        "task": "binary",
        "classes": ["no", "yes"],
        "columns": [],
        "feature_layout": {"width": 0},
        "networks": {"count": 1, "nets": [{"layers": ["dense"], "pbld": false}]},
        "impute": {"numeric": [], "median": [], "indicators": []},
        "vector_fields": [
            {
                "name": "title__emb", "kind": "vector", "dimension": mrl_dim, "array_prefix": "vec0",
                "spec": "tfp-vec-v1", "projection_width": 32, "missing_indicator": true,
                "embedded_encoder": "shared", "text_column": "title", "max_tokens": 16, "text_prefix": "[t] "
            },
            {
                "name": "body__emb", "kind": "vector", "dimension": mrl_dim, "array_prefix": "vec1",
                "spec": "tfp-vec-v1", "projection_width": 32, "missing_indicator": true,
                "embedded_encoder": "shared", "text_column": "body", "max_tokens": 16, "text_prefix": "[b] "
            }
        ],
        "text_encoders": {"shared": enc_cfg},
        "student": {"n_classes": 2, "depth": 1, "continuous": [], "coded": [], "target_mean": 0.0, "target_scale": 1.0, "q9_levels": [0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9]},
        "serving": {
            "schema": "tfp-serving/4",
            "runtime_api": API_16,
            "input_columns": ["title", "body"],
            "task": "binary",
            "output_kind": "event_probability",
            "classes": [
                {"index": 0, "canonical": "no", "label": {"type": "string", "value": "no"}},
                {"index": 1, "canonical": "yes", "label": {"type": "string", "value": "yes"}}
            ],
            "positive_class_index": 1,
            "preprocessing": {
                "schema": "tfp-preprocess/1",
                "extra_columns": "ignore",
                "columns": [
                    {"name": "title", "accepted_types": ["string", "number", "boolean"], "absent": "error", "null": "as_missing", "invalid": "as_missing", "embedded_text": {"field": "title__emb", "dimension": mrl_dim, "encoder": "shared"}},
                    {"name": "body", "accepted_types": ["string", "number", "boolean"], "absent": "error", "null": "as_missing", "invalid": "as_missing", "embedded_text": {"field": "body__emb", "dimension": mrl_dim, "encoder": "shared"}}
                ]
            }
        }
    });

    let bundle = build_tfpb(&manifest, &arrays);
    let mut session = Session::load(&bundle, &bundle1_receipt(&bundle))
        .expect("V8.2 TBPE2 + mrl_dim + chunk_stride + text_prefix bundle must load");

    // Raw text with shared encoder + prefixes must match precomputed prefixed MRL embeddings bit-for-bit!
    let txt_t = "日本語 テスト";
    let txt_b = format!("{} völlig anders €999", "t ".repeat(14));
    let raw_req = serde_json::to_vec(&json!([{"title": txt_t, "body": txt_b}])).unwrap();
    let pre_req = serde_json::to_vec(&json!([{
        "title__emb": enc.encode_text(&format!("[t] {txt_t}"), 16).unwrap(),
        "body__emb": enc.encode_text(&format!("[b] {txt_b}"), 16).unwrap(),
    }])).unwrap();
    let raw_ans: J = serde_json::from_slice(&session.predict_json(&raw_req, None).unwrap()).unwrap();
    let pre_ans: J = serde_json::from_slice(&session.predict_json(&pre_req, None).unwrap()).unwrap();
    for c in 0..2 {
        let a = raw_ans["predictions"][0]["probabilities"][c].as_f64().unwrap();
        let b = pre_ans["predictions"][0]["probabilities"][c].as_f64().unwrap();
        assert!((a - b).abs() < 1e-6, "V8.2 text_prefix+mrl parity class {c}: {a} vs {b}");
    }

    // Strict gate: `text_prefix` without `embedded_encoder` must be refused, and empty `text_prefix` must be refused.
    let mut bad_empty = manifest.clone();
    bad_empty["vector_fields"][0]["text_prefix"] = json!("");
    let bad_b = build_tfpb(&bad_empty, &arrays);
    assert!(Session::load(&bad_b, &bundle1_receipt(&bad_b)).is_err(), "empty text_prefix must refuse");

    let mut bad_rt15 = manifest.clone();
    bad_rt15["serving"]["runtime_api"] = json!("tfp-runtime-0.15");
    let bad_15 = build_tfpb(&bad_rt15, &arrays);
    assert!(Session::load(&bad_15, &bundle1_receipt(&bad_15)).is_err(), "V8.2 embedded text must refuse under tfp-runtime-0.15");
}

#[test]
fn sdk0161_explain_256_rows_and_vector_pair_metadata() {
    // 1. Verify MAX_EXPLAIN_ROWS = 256, info["limits"]["explain_rows"] = 256,
    //    >50-row explain parity with single-row explain, and 257-row refusal.
    let fixture: J = serde_json::from_str(include_str!("fixtures/serving-v1.json")).unwrap();
    let hex_str = fixture["tfpb_hex"].as_str().unwrap();
    let bytes: Vec<u8> = hex_str
        .as_bytes()
        .chunks(2)
        .map(|c| u8::from_str_radix(std::str::from_utf8(c).unwrap(), 16).unwrap())
        .collect();
    let mut sess = Session::open(&bytes).unwrap();
    let info = sess.info();
    assert_eq!(info["limits"]["explain_rows"], json!(256));
    assert_eq!(tfp_sdk::explain::MAX_EXPLAIN_ROWS, 256);

    let rows_75: Vec<J> = (0..75).map(|i| json!({"reading": (i as f64) * 0.05 - 1.5})).collect();
    let bg = json!([{"reading": -1.0}, {"reading": 0.0}, {"reading": 1.0}]);
    let batch_req = serde_json::to_vec(&json!({
        "rows": rows_75,
        "mode": "accurate",
        "background": bg,
        "permutations": 6,
        "seed": 42,
    }))
    .unwrap();
    let batch_out: J = serde_json::from_slice(&sess.explain_json(&batch_req).unwrap()).unwrap();
    let exps = batch_out["explanations"].as_array().unwrap();
    assert_eq!(exps.len(), 75);

    // Spot-check single-row parity across start, middle (>50), and end rows.
    for idx in [0usize, 50, 74] {
        let one_req = serde_json::to_vec(&json!({
            "rows": [rows_75[idx]],
            "mode": "accurate",
            "background": bg,
            "permutations": 6,
            "seed": 42,
        }))
        .unwrap();
        let one_out: J = serde_json::from_slice(&sess.explain_json(&one_req).unwrap()).unwrap();
        assert_eq!(exps[idx], one_out["explanations"][0], "row {idx} explain mismatch");
    }

    // 257 rows must be refused cleanly.
    let rows_257: Vec<J> = (0..257).map(|_| json!({"reading": 0.25})).collect();
    let too_many = serde_json::to_vec(&json!({"rows": rows_257, "mode": "fast"})).unwrap();
    let err = sess.explain_json(&too_many).unwrap_err();
    assert!(err.0.contains("256"), "unexpected error: {}", err.0);

    // 2. Verify info["raw_vector_fields"] and info["derived_vector_pairs"] cleanly
    //    separate raw vector inputs from derived pair fields on a real serving/3 pair model.
    let pair_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../conformance/tfp-serving-3/multiclass_mixed_pair");
    assert!(pair_dir.join("model.tfpb").exists(), "multiclass_mixed_pair fixture missing");
    let model_b = std::fs::read(pair_dir.join("model.tfpb")).unwrap();
    let receipt_b = std::fs::read(pair_dir.join("bundle.json")).unwrap();
    let pair_sess = Session::load(&model_b, &receipt_b).unwrap();
    let pinfo = pair_sess.info();
    let all_vf = pinfo["vector_fields"].as_array().unwrap();
    let raw_vf = pinfo["raw_vector_fields"].as_array().unwrap();
    let derived_vp = pinfo["derived_vector_pairs"].as_array().unwrap();
    assert!(!raw_vf.is_empty());
    assert!(!derived_vp.is_empty());
    assert!(raw_vf.iter().all(|f| f["kind"] == "vector"));
    assert!(derived_vp.iter().all(|f| f["kind"] != "vector"));
    assert_eq!(raw_vf.len() + derived_vp.len(), all_vf.len());
}

#[test]
fn rt016_v82_en_tbpe1_and_multi_tbpe2_epistemic_grad_and_explain_interop() {
    use tfp_rt::bpe::{TBPE2_FLAG_SPM_METASPACE, TBPE2_MAGIC};

    let f32_arr = |shape: &[usize], vals: Vec<f32>| Array {
        shape: shape.to_vec(),
        data: ArrayData::F32(vals),
    };

    struct SimpleRows {
        header: Vec<String>,
        cells: Vec<Vec<String>>,
    }
    impl tfp_rt::RowSource for SimpleRows {
        fn n_rows(&self) -> usize { self.cells.len() }
        fn header(&self) -> &[String] { &self.header }
        fn cell(&self, row: usize, col: usize) -> tfp_rt::text::Cell<'_> {
            tfp_rt::text::Cell::Str(&self.cells[row][col])
        }
    }

    let build_v82_ensemble = |use_tbpe2: bool, n_nets: usize, net_idx_only: Option<usize>| -> Vec<u8> {
        let dim = 32usize;
        let buckets = 16usize;
        let mut arrays = BTreeMap::new();
        let (mut enc_cfg, _) = insert_synth_encoder(&mut arrays, "shared", true, dim);
        if use_tbpe2 {
            let mut tbpe2 = Vec::new();
            let chars: Vec<(u32, u32)> = vec![
                ('\u{2581}' as u32, 260),
                ('日' as u32, 261),
                ('本' as u32, 262),
                ('語' as u32, 263),
            ];
            let merges: Vec<(u32, u32, u32)> = vec![(261, 262, 264)];
            tbpe2.extend_from_slice(TBPE2_MAGIC);
            tbpe2.extend_from_slice(&TBPE2_FLAG_SPM_METASPACE.to_le_bytes());
            tbpe2.extend_from_slice(&(chars.len() as u32).to_le_bytes());
            tbpe2.extend_from_slice(&(merges.len() as u32).to_le_bytes());
            tbpe2.extend_from_slice(&2u32.to_le_bytes());
            tbpe2.extend_from_slice(&1u32.to_le_bytes());
            for b in 0u32..256 {
                tbpe2.extend_from_slice(&(4 + b).to_le_bytes());
            }
            for (cp, tid) in &chars {
                tbpe2.extend_from_slice(&cp.to_le_bytes());
                tbpe2.extend_from_slice(&tid.to_le_bytes());
            }
            for (l, r, m) in &merges {
                tbpe2.extend_from_slice(&l.to_le_bytes());
                tbpe2.extend_from_slice(&r.to_le_bytes());
                tbpe2.extend_from_slice(&m.to_le_bytes());
            }
            arrays.insert(
                "text_enc.shared.tokenizer".into(),
                Array { shape: vec![tbpe2.len()], data: ArrayData::U8(tbpe2) },
            );
            enc_cfg["max_tokens"] = json!(32);
        }
        // Hybrid native_text + embedded_text + numeric column "price"
        arrays.insert("ntr0.idf".into(), f32_arr(&[buckets], vec![1.0f32; buckets]));
        arrays.insert(
            "ntr0.score".into(),
            f32_arr(&[1, buckets], (0..buckets).map(|k| ((k % 5) as f32 - 2.0) * 0.25).collect()),
        );
        arrays.insert("ntr0.bias".into(), f32_arr(&[1], vec![0.05]));
        arrays.insert("vec0.mu".into(), f32_arr(&[dim], vec![0.0f32; dim]));
        arrays.insert("vec0.sd".into(), f32_arr(&[dim], vec![1.0f32; dim]));
        arrays.insert(
            "vec0.weight".into(),
            f32_arr(&[32, dim], (0..32 * dim).map(|k| ((k % 19) as f32 - 9.0) * 0.03).collect()),
        );
        arrays.insert("vec0.bias".into(), f32_arr(&[32], vec![0.02f32; 32]));
        arrays.insert("knots".into(), f32_arr(&[4, 2], vec![0.0, 100.0, -5.0, 5.0, 0.0, 200.0, 0.0, 1.0]));
        arrays.insert("counts".into(), Array { shape: vec![4], data: ArrayData::I32(vec![2, 2, 2, 2]) });
        arrays.insert("spline".into(), f32_arr(&[4, 2, 1], vec![0.0, 1.0, -1.0, 1.0, 0.0, 1.0, 0.0, 1.0]));

        let members: Vec<usize> = match net_idx_only {
            Some(idx) => vec![idx],
            None => (0..n_nets).collect(),
        };
        let count = members.len();
        let mut nets_meta = Vec::new();
        for (slot, &m) in members.iter().enumerate() {
            let pre = if slot == 0 { String::new() } else { format!("net{slot}.") };
            let shift = (m as f32) * 0.35;
            if slot > 0 {
                arrays.insert(format!("{pre}vec0.weight"), f32_arr(&[32, dim], (0..32 * dim).map(|k| ((k % 19) as f32 - 9.0) * 0.03).collect()));
                arrays.insert(format!("{pre}vec0.bias"), f32_arr(&[32], vec![0.02f32; 32]));
                arrays.insert(format!("{pre}spline"), f32_arr(&[4, 2, 1], vec![0.0, 1.0, -1.0, 1.0, 0.0, 1.0, 0.0, 1.0]));
            }
            arrays.insert(
                format!("{pre}hidden0.weight"),
                f32_arr(&[8, 37], (0..8 * 37).map(|k| ((k % 11) as f32 - 5.0) * 0.04 + 0.01 * shift).collect()),
            );
            arrays.insert(format!("{pre}hidden0.bias"), f32_arr(&[8], vec![0.02 + 0.03 * shift; 8]));
            arrays.insert(
                format!("{pre}head.weight"),
                f32_arr(&[2, 8], (0..16).map(|k| ((k % 7) as f32 - 3.0) * 0.12 + if k < 8 { -0.08 * shift } else { 0.15 * shift }).collect()),
            );
            arrays.insert(format!("{pre}head.bias"), f32_arr(&[2], vec![-0.1 * shift, 0.25 * shift]));
            nets_meta.push(json!({"layers": ["dense"], "pbld": false}));
        }

        let nt_outs = ["review__nt_score", "review__nt_len", "review__nt_missing"];
        let manifest = json!({
            "format": "tfp-model-v5",
            "task": "binary",
            "classes": ["no", "yes"],
            "columns": [
                {"name": "price", "kind": "numeric"},
                {"name": nt_outs[0], "kind": "numeric"},
                {"name": nt_outs[1], "kind": "numeric"},
                {"name": nt_outs[2], "kind": "numeric"},
            ],
            "feature_layout": {"width": 4},
            "networks": {"count": count, "nets": nets_meta},
            "impute": {"numeric": [0, 1, 2, 3], "median": [50.0, 0.0, 0.0, 0.0], "indicators": []},
            "native_text": {
                "spec": "tfp-native-text-v1",
                "reader": "tfp-text-v2",
                "readers": [{
                    "column": "review",
                    "array_prefix": "ntr0",
                    "buckets": buckets,
                    "projection": 0,
                    "score": 1,
                    "score_kind": "logit",
                    "outputs": nt_outs,
                }]
            },
            "vector_fields": [{
                "name": "review__emb",
                "kind": "vector",
                "dimension": dim,
                "array_prefix": "vec0",
                "spec": "tfp-vec-v1",
                "projection_width": 32,
                "missing_indicator": true,
                "embedded_encoder": "shared",
                "text_column": "review",
                "max_tokens": 32,
            }],
            "text_encoders": {"shared": enc_cfg},
            "student": {
                "n_classes": 2,
                "depth": 1,
                "continuous": [0, 1, 2, 3],
                "coded": [],
                "target_mean": 0.0,
                "target_scale": 1.0,
                "q9_levels": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
            },
            "serving": {
                "schema": "tfp-serving/4",
                "runtime_api": "tfp-runtime-0.16",
                "input_columns": ["price", "review"],
                "task": "binary",
                "output_kind": "event_probability",
                "classes": [
                    {"index": 0, "canonical": "no", "label": {"type": "string", "value": "no"}},
                    {"index": 1, "canonical": "yes", "label": {"type": "string", "value": "yes"}},
                ],
                "positive_class_index": 1,
                "preprocessing": {
                    "schema": "tfp-preprocess/1",
                    "extra_columns": "ignore",
                    "columns": [
                        {"name": "price", "accepted_types": ["string", "number", "boolean"], "absent": "error", "null": "as_missing", "invalid": "as_missing"},
                        {"name": "review", "accepted_types": ["string", "number", "boolean"], "absent": "error", "null": "as_missing", "invalid": "as_missing",
                         "embedded_text": {"field": "review__emb", "dimension": dim, "encoder": "shared"}}
                    ]
                }
            }
        });
        build_tfpb(&manifest, &arrays)
    };

    for (label, use_tbpe2, text_a, text_b) in [
        ("v82_en_tbpe1", false, "CONFIDENTIAL_EN_PII net loss of -$18.4M", "record quarterly profit +$25M"),
        ("v82_multi_tbpe2", true, "秘密の日本語テスト €999 net loss", "日本語 利益 テスト +100"),
    ] {
        let ens_bytes = build_v82_ensemble(use_tbpe2, 3, None);
        let mut sess = Session::load(&ens_bytes, &bundle1_receipt(&ens_bytes)).unwrap();
        let rows = json!([
            {"price": 42.5, "review": text_a},
            {"price": 78.0, "review": text_b},
        ]);
        let req_bytes = serde_json::to_vec(&rows).unwrap();
        let ans: J = serde_json::from_slice(&sess.predict_json(&req_bytes, None).unwrap()).unwrap();

        // 1) Exact epistemic_std vs individual single-member binary probabilities sigmoid(z1 - z0)
        let mut member_probs: Vec<Vec<f64>> = vec![Vec::new(); 2];
        for m in 0..3 {
            let mb = build_v82_ensemble(use_tbpe2, 1, Some(m));
            let rt_m = tfp_rt::Model::from_bytes(&mb, tfp_rt::Mode::Int8Resident).unwrap();
            let parsed = SimpleRows {
                header: vec!["price".into(), "review".into()],
                cells: vec![
                    vec!["42.5".into(), text_a.into()],
                    vec!["78.0".into(), text_b.into()],
                ],
            };
            let z = rt_m.try_logits(&parsed, tfp_rt::Threads::One).unwrap();
            for r in 0..2 {
                member_probs[r].push(tfp_rt::sigmoid((z[r * 2 + 1] - z[r * 2]) as f64));
            }
        }
        for r in 0..2 {
            let ep = ans["predictions"][r]["epistemic_std"].as_f64().unwrap();
            let mean = member_probs[r].iter().sum::<f64>() / 3.0;
            let expected = (member_probs[r].iter().map(|v| (v - mean).powi(2)).sum::<f64>() / 3.0).sqrt();
            assert!(expected > 1e-4, "{label} row {r}: expected non-trivial spread");
            assert!(
                (ep - expected).abs() < 1e-6,
                "{label} row {r}: epistemic_std={ep} vs exact={expected}"
            );
        }

        // 2) Exact analytical gradient for numeric column "price" alongside text column "review"
        let g_req = serde_json::to_vec(&json!({"rows": [{"price": 42.5, "review": text_a}]})).unwrap();
        let g_doc: J = serde_json::from_slice(&sess.grad_json(&g_req).unwrap()).unwrap();
        assert_eq!(g_doc["numeric_features"], json!(["price"]), "{label}: only numeric cols in grad");
        let g_price = g_doc["gradients"][0]["grad"]["price"].as_f64().unwrap();
        let eps = 1e-2f64;
        let p_plus: J = serde_json::from_slice(
            &sess.predict_json(&serde_json::to_vec(&json!([{"price": 42.5 + eps, "review": text_a}])).unwrap(), None).unwrap(),
        ).unwrap();
        let p_minus: J = serde_json::from_slice(
            &sess.predict_json(&serde_json::to_vec(&json!([{"price": 42.5 - eps, "review": text_a}])).unwrap(), None).unwrap(),
        ).unwrap();
        let fd = (p_plus["predictions"][0]["probabilities"][1].as_f64().unwrap()
            - p_minus["predictions"][0]["probabilities"][1].as_f64().unwrap())
            / (2.0 * eps);
        let tol = 1e-4_f64.max(1e-3 * fd.abs());
        assert!(
            (g_price - fd).abs() <= tol,
            "{label}: analytical grad={g_price} vs fd={fd}"
        );

        // 3) Explain (fast & accurate) with PII redaction and efficiency
        for mode in ["fast", "accurate"] {
            let e_req = serde_json::to_vec(&json!({
                "rows": [{"price": 42.5, "review": text_a}],
                "background": [{"price": 78.0, "review": text_b}],
                "mode": mode,
                "permutations": 8,
                "seed": 42,
            })).unwrap();
            let e_bytes = sess.explain_json(&e_req).unwrap();
            let e_str = std::str::from_utf8(&e_bytes).unwrap();
            assert!(!e_str.contains("CONFIDENTIAL_EN_PII"), "{label} {mode} leaked EN PII");
            assert!(!e_str.contains("秘密の日本語テスト"), "{label} {mode} leaked CJK PII");
            let e_doc: J = serde_json::from_slice(&e_bytes).unwrap();
            let ex = &e_doc["explanations"][0];
            let pred = ex["prediction"].as_f64().unwrap();
            let base = ex["base_value"].as_f64().unwrap();
            let sum = ex["sum_contributions"].as_f64().unwrap();
            assert!(pred.is_finite() && base.is_finite() && sum.is_finite());
            if mode == "accurate" {
                assert!((base + sum - pred).abs() < 1e-8, "{label} {mode} efficiency violated");
            }
            let drivers = ex["top_drivers"].as_array().unwrap();
            let rev = drivers.iter().find(|d| d["feature"] == "review").expect("review driver");
            assert!(rev["value"].is_null(), "{label} {mode}: text driver value must be null");
        }
    }
}
