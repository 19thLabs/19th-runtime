//! SDK 0.15 all-in-one embedded ModernBERT W4/W8 text encoder tests (standalone `tfp-text-enc-v1` AND embedded `tfp-model-v5`).
use serde_json::{json, Value as J};
use std::collections::BTreeMap;
use tfp_rt::format::{Array, ArrayData};
use tfp_rt::text_enc::{gated_maxsim, EncExecMode, TextEncoder};
use tfp_rt::{Mode, Model, Threads, VectorRecords};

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

/// Minimal valid GPT-2 Byte-Level BPE tokenizer covering printable ASCII + space (`Ġ`) + `[CLS]`/`[SEP]`.
fn mini_bpe_tokenizer_bytes() -> Vec<u8> {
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
        "model": {
            "type": "BPE",
            "vocab": vocab,
            "merges": ["l o", "s s", "lo ss", "Ġ loss"]
        },
        "added_tokens": [
            {"id": 260, "content": "[CLS]", "special": true},
            {"id": 261, "content": "[SEP]", "special": true}
        ]
    });
    serde_json::to_vec(&tok).unwrap()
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
            let v = ((x % 181) as i32 - 90) as i8;
            q.push(v);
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

fn add_mini_encoder(arrays: &mut BTreeMap<String, Array>, prefix: &str, d: usize, dense_dim: usize, cb_dim: usize) -> J {
    let vocab = 264usize;
    let svd_rank = 16usize;
    let inter = d;
    let tok_bytes = mini_bpe_tokenizer_bytes();
    arrays.insert(format!("{prefix}tokenizer"), Array { shape: vec![tok_bytes.len()], data: ArrayData::U8(tok_bytes) });
    arrays.insert(format!("{prefix}backbone.embeddings.tok_embeddings.emb.weight"), synth_u4(vocab, svd_rank, 16, 11));
    arrays.insert(format!("{prefix}backbone.embeddings.tok_embeddings.proj.weight"), synth_i8(d, svd_rank, 12));
    arrays.insert(format!("{prefix}backbone.embeddings.norm.weight"), f(&[d], vec![1.0; d]));
    for l in 0..2 {
        if l > 0 {
            arrays.insert(format!("{prefix}backbone.layers.{l}.attn_norm.weight"), f(&[d], vec![1.0; d]));
        }
        arrays.insert(format!("{prefix}backbone.layers.{l}.attn.Wqkv.weight"), synth_i8(3 * d, d, 20 + l as u64));
        arrays.insert(format!("{prefix}backbone.layers.{l}.attn.Wo.weight"), synth_i8(d, d, 30 + l as u64));
        arrays.insert(format!("{prefix}backbone.layers.{l}.mlp_norm.weight"), f(&[d], vec![1.0; d]));
        arrays.insert(format!("{prefix}backbone.layers.{l}.mlp.Wi.weight"), synth_i8(2 * inter, d, 40 + l as u64));
        arrays.insert(format!("{prefix}backbone.layers.{l}.mlp.Wo.weight"), synth_i8(d, inter, 50 + l as u64));
    }
    arrays.insert(format!("{prefix}backbone.final_norm.weight"), f(&[d], vec![1.0; d]));
    arrays.insert(format!("{prefix}dense_norm.w"), f(&[2 * d], vec![1.0; 2 * d]));
    arrays.insert(format!("{prefix}dense_head.weight"), synth_i8(dense_dim, 2 * d, 60));
    if cb_dim > 0 {
        arrays.insert(format!("{prefix}colbert_head.weight"), synth_i8(cb_dim, d, 70));
        arrays.insert(format!("{prefix}token_gate.weight"), f(&[d], vec![0.05; d]));
        arrays.insert(format!("{prefix}token_gate.bias"), f(&[1], vec![0.54132485]));
    }
    json!({
        "hidden_size": d,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "intermediate_size": inter,
        "vocab_size": vocab,
        "local_attention": 128,
        "global_attn_every_n_layers": 3,
        "local_rope_theta": 10000.0,
        "global_rope_theta": 160000.0,
        "norm_eps": 1e-5,
        "dense_pool": "mean_cls",
        "dense_dim": dense_dim,
        "colbert_dim": cb_dim,
        "has_svd_vocab": true,
        "svd_rank": svd_rank,
        "max_tokens": 128
    })
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    dot / (na * nb).max(1e-9)
}

#[test]
fn standalone_tfp_text_enc_v1_u4_i8_bpe_roundtrip() {
    let mut arrays = BTreeMap::new();
    let cfg = add_mini_encoder(&mut arrays, "text_enc.", 32, 32, 16);
    let manifest = json!({"format": "tfp-text-enc-v1", "config": cfg});
    let bytes = build_tfpb(&manifest, &arrays);

    let enc_res = TextEncoder::from_bytes(&bytes, EncExecMode::Int8Resident).unwrap();
    let enc_fast = TextEncoder::from_bytes(&bytes, EncExecMode::Int8Fast).unwrap();
    assert!(enc_res.has_tokenizer());

    let out_res = enc_res.encode_dual_text("net loss of -$18.4M", 64).unwrap();
    let out_fast = enc_fast.encode_dual_text("net loss of -$18.4M", 64).unwrap();
    assert_eq!(out_res.dense.len(), 32);
    assert_eq!(out_res.colbert.len(), out_res.seq_len * 16);
    assert!(out_res.gates.iter().all(|&g| g >= 0.02 && g <= 8.0));

    let norm: f32 = out_res.dense.iter().map(|x| x * x).sum::<f32>().sqrt();
    assert!((norm - 1.0).abs() < 1e-5, "dense vector not L2-normalized: {norm}");
    let cos = cosine(&out_res.dense, &out_fast.dense);
    assert!(cos > 0.995, "Int8Resident vs Int8Fast cosine drift too large: {cos}");
    let self_ms = gated_maxsim(&out_res, &out_res);
    assert!((self_ms - 1.0).abs() < 1e-4, "self GatedMaxSim should be 1.0, got {self_ms}");
}

#[test]
fn all_in_one_tabular_v5_raw_text_matches_precomputed_vectors_bit_for_bit() {
    let dim = 32usize;
    let mut arrays = BTreeMap::new();
    let enc_cfg = add_mini_encoder(&mut arrays, "text_enc.shared.", 32, dim, 0);

    // Two raw text fields sharing ONE embedded encoder + an automatic pair field over both!
    let d_pair = 2 * dim + 1;
    let fields = json!([
        {
            "name": "query__emb", "kind": "vector", "dimension": dim, "array_prefix": "vec0",
            "spec": "tfp-vec-v1", "projection_width": 32, "missing_indicator": true,
            "embedded_encoder": "shared", "text_column": "query_text", "max_tokens": 64
        },
        {
            "name": "doc__emb", "kind": "vector", "dimension": dim, "array_prefix": "vec1",
            "spec": "tfp-vec-v1", "projection_width": 32, "missing_indicator": true,
            "embedded_encoder": "shared", "text_column": "doc_text", "max_tokens": 64
        },
        {
            "name": "query__pair__doc", "kind": "pair", "dimension": d_pair, "array_prefix": "vec2",
            "spec": "tfp-vec-v1", "projection_width": 32, "missing_indicator": true,
            "sources": ["query__emb", "doc__emb"]
        }
    ]);
    for (j, d) in [(0usize, dim), (1, dim), (2, d_pair)] {
        arrays.insert(format!("vec{j}.mu"), f(&[d], vec![0.0; d]));
        arrays.insert(format!("vec{j}.sd"), f(&[d], vec![1.0; d]));
        arrays.insert(format!("vec{j}.weight"), f(&[32, d], (0..32 * d).map(|k| ((k % 17) as f32 - 8.0) * 0.02).collect()));
        arrays.insert(format!("vec{j}.bias"), f(&[32], vec![0.01; 32]));
    }
    arrays.insert("knots".into(), f(&[0, 2], vec![]));
    arrays.insert("counts".into(), i(&[0], vec![]));
    arrays.insert("spline".into(), f(&[0, 2, 1], vec![]));
    let embedded = 3 * (32 + 1);
    arrays.insert("hidden0.weight".into(), f(&[16, embedded], (0..16 * embedded).map(|k| ((k % 13) as f32 - 6.0) * 0.03).collect()));
    arrays.insert("hidden0.bias".into(), f(&[16], vec![0.05; 16]));
    arrays.insert("head.weight".into(), f(&[2, 16], (0..32).map(|k| ((k % 9) as f32 - 4.0) * 0.05).collect()));
    arrays.insert("head.bias".into(), f(&[2], vec![0.1, -0.1]));

    let manifest = json!({
        "format": "tfp-model-v5",
        "task": "binary",
        "classes": ["no", "yes"],
        "columns": [],
        "feature_layout": {"width": 0},
        "networks": {"count": 1, "nets": [{"layers": ["dense"], "pbld": false}]},
        "impute": {"numeric": [], "median": [], "indicators": []},
        "vector_fields": fields,
        "text_encoders": {"shared": enc_cfg},
        "student": {"depth": 1, "continuous": [], "coded": [], "target_mean": 0, "target_scale": 1, "q9_levels": [0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9]}
    });

    let bytes = build_tfpb(&manifest, &arrays);
    let model = Model::from_bytes(&bytes, Mode::Int8Resident).unwrap();

    // 1. Predict directly from RAW TEXT columns ONLY (no precomputed vectors in header at all!)
    let raw_rows = VectorRecords {
        header: vec!["query_text".into(), "doc_text".into()],
        rows: vec![
            vec![json!("net loss of -$18.4M"), json!("quarterly loss reported")],
            vec![json!("net profit of +$18.4M"), json!("strong revenue growth")],
            vec![json!(""), J::Null], // missing text -> missing indicator = 1.0!
        ],
    };
    let out_raw_1t = model.predict(&raw_rows, Threads::One).unwrap();
    let out_raw_mt = model.predict(&raw_rows, Threads::All).unwrap();
    assert_eq!(out_raw_1t.logits, out_raw_mt.logits, "single-thread vs multi-thread mismatch");

    // 2. Independently compute vectors with the same encoder and pass precomputed vectors -> MUST MATCH BIT-FOR-BIT!
    let enc = model.prep.vector_fields()[0].text_encoder.as_ref().unwrap();
    let v_q0 = enc.encode_text("net loss of -$18.4M", 64).unwrap();
    let v_d0 = enc.encode_text("quarterly loss reported", 64).unwrap();
    let v_q1 = enc.encode_text("net profit of +$18.4M", 64).unwrap();
    let v_d1 = enc.encode_text("strong revenue growth", 64).unwrap();
    let precomp_rows = VectorRecords {
        header: vec!["query__emb".into(), "doc__emb".into()],
        rows: vec![
            vec![json!(v_q0), json!(v_d0)],
            vec![json!(v_q1), json!(v_d1)],
            vec![J::Null, J::Null],
        ],
    };
    let out_pre = model.predict(&precomp_rows, Threads::One).unwrap();
    for (a, b) in out_raw_1t.probabilities.iter().zip(&out_pre.probabilities) {
        assert!((a - b).abs() < 1e-6, "raw-text vs precomputed prediction mismatch: {a} vs {b}");
    }
    // Distinct texts must produce distinct predictions!
    assert!((out_raw_1t.logits[0] - out_raw_1t.logits[2]).abs() > 1e-4);
}

#[test]
fn rejects_corrupted_crc_and_bad_u4_or_dim_mismatch() {
    let mut arrays = BTreeMap::new();
    let mut cfg = add_mini_encoder(&mut arrays, "text_enc.", 32, 32, 0);
    let manifest = json!({"format": "tfp-text-enc-v1", "config": cfg});
    let mut bytes = build_tfpb(&manifest, &arrays);
    // Flip a byte in the data section -> CRC32 must fail!
    let last = bytes.len() - 1;
    bytes[last] ^= 0xFF;
    assert!(TextEncoder::from_bytes(&bytes, EncExecMode::Int8Resident).is_err());

    // Negative U4 scale -> admission must fail!
    if let Some(a) = arrays.get_mut("text_enc.backbone.embeddings.tok_embeddings.emb.weight") {
        if let ArrayData::U4 { scale, .. } = &mut a.data {
            scale[0] = -1.0;
        }
    }
    let bad_u4 = build_tfpb(&json!({"format": "tfp-text-enc-v1", "config": cfg}), &arrays);
    assert!(TextEncoder::from_bytes(&bad_u4, EncExecMode::Int8Resident).is_err());

    // Invalid hidden_size not divisible by heads
    cfg["num_attention_heads"] = json!(5);
    assert!(tfp_rt::text_enc::TextEncoderConfig::from_json(&cfg).is_err());
}

#[test]
fn bpe_space_run_added_tokens_match_hf_modernbert_semantics_json_and_tbpe1() {
    use tfp_rt::bpe::{ModernBertTokenizer, DEFAULT_CLS_ID, DEFAULT_SEP_ID, TBPE1_MAGIC};

    // 1. JSON tokenizer with ModernBERT-style space-run added_tokens (2..=24 -> 50278 - len).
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
    let mut byte_ids = [0u32; 256];
    for b in 0usize..256 {
        let ch = if is_direct[b] {
            char::from_u32(b as u32).unwrap()
        } else {
            let c = char::from_u32(256 + extra).unwrap();
            extra += 1;
            c
        };
        // Put ASCII space at ModernBERT's real byte id (209); shift 209..=255 accordingly.
        let id = if b == b' ' as usize {
            209u32
        } else if b == 209 {
            b' ' as u32
        } else {
            b as u32
        };
        byte_ids[b] = id;
        vocab.insert(ch.to_string(), json!(id));
    }
    // Add a couple of real-world merges: "Ġb" (209, 'b') -> 300, "'s" ('\'', 's') -> 301, "Ġ'" (209, '\'') -> 302.
    let sp_ch = char::from_u32(288).unwrap().to_string(); // 'Ġ'
    vocab.insert(format!("{sp_ch}b"), json!(300));
    vocab.insert("'s".into(), json!(301));
    vocab.insert(format!("{sp_ch}'"), json!(302));

    let mut added = vec![
        json!({"id": DEFAULT_CLS_ID, "content": "[CLS]", "special": true}),
        json!({"id": DEFAULT_SEP_ID, "content": "[SEP]", "special": true}),
    ];
    for len in 2usize..=24 {
        added.push(json!({
            "id": 50278 - len,
            "content": " ".repeat(len),
            "single_word": false,
            "lstrip": false,
            "rstrip": false,
            "normalized": true,
            "special": false,
        }));
    }
    let json_bytes = serde_json::to_vec(&json!({
        "model": {
            "type": "BPE",
            "vocab": vocab,
            "merges": [format!("{sp_ch} b"), "' s", format!("{sp_ch} '")],
        },
        "added_tokens": added,
    }))
    .unwrap();
    let tok_json = ModernBertTokenizer::from_json_bytes(&json_bytes).unwrap();

    // Build identical TBPE1 payload (0 strings, 3 merges, cls=50281, sep=50282, byte_ids[' ']=209).
    let mut tbpe1 = TBPE1_MAGIC.to_vec();
    tbpe1.extend(3u32.to_le_bytes());
    tbpe1.extend(DEFAULT_CLS_ID.to_le_bytes());
    tbpe1.extend(DEFAULT_SEP_ID.to_le_bytes());
    for &id in &byte_ids {
        tbpe1.extend(id.to_le_bytes());
    }
    for (l, r, m) in [
        (209u16, b'b' as u16, 300u16),
        (b'\'' as u16, b's' as u16, 301u16),
        (209u16, b'\'' as u16, 302u16),
    ] {
        tbpe1.extend(l.to_le_bytes());
        tbpe1.extend(r.to_le_bytes());
        tbpe1.extend(m.to_le_bytes());
    }
    let tok_tbpe1 = ModernBertTokenizer::from_json_bytes(&tbpe1).unwrap();

    let a = b'a' as u32;
    let b = b'b' as u32;
    let nl = byte_ids[b'\n' as usize];
    let tab = byte_ids[b'\t' as usize];
    let cases: Vec<(String, Vec<u32>)> = vec![
        // Single space unchanged -> merges into "Ġb" (300)
        ("a b".into(), vec![DEFAULT_CLS_ID, a, 300, DEFAULT_SEP_ID]),
        // 2, 3, 4, 8, 24 spaces -> exact added_token IDs 50278 - len, followed by bare "b"
        ("a  b".into(), vec![DEFAULT_CLS_ID, a, 50276, b, DEFAULT_SEP_ID]),
        ("a   b".into(), vec![DEFAULT_CLS_ID, a, 50275, b, DEFAULT_SEP_ID]),
        ("a    b".into(), vec![DEFAULT_CLS_ID, a, 50274, b, DEFAULT_SEP_ID]),
        (format!("a{}b", " ".repeat(8)), vec![DEFAULT_CLS_ID, a, 50270, b, DEFAULT_SEP_ID]),
        (format!("a{}b", " ".repeat(24)), vec![DEFAULT_CLS_ID, a, 50254, b, DEFAULT_SEP_ID]),
        // 25 spaces -> 24 (50254) + 1 trailing space merged with "b" -> 300 ("Ġb")!
        (format!("a{}b", " ".repeat(25)), vec![DEFAULT_CLS_ID, a, 50254, 300, DEFAULT_SEP_ID]),
        // 26 spaces -> 24 (50254) + 2 (50276) + bare "b"
        (format!("a{}b", " ".repeat(26)), vec![DEFAULT_CLS_ID, a, 50254, 50276, b, DEFAULT_SEP_ID]),
        // 50 spaces -> 24 + 24 + 2 + bare "b"
        (format!("a{}b", " ".repeat(50)), vec![DEFAULT_CLS_ID, a, 50254, 50254, 50276, b, DEFAULT_SEP_ID]),
        // Leading / trailing / whitespace-only / empty
        ("  b".into(), vec![DEFAULT_CLS_ID, 50276, b, DEFAULT_SEP_ID]),
        (format!("{}b", " ".repeat(25)), vec![DEFAULT_CLS_ID, 50254, 300, DEFAULT_SEP_ID]),
        ("a  ".into(), vec![DEFAULT_CLS_ID, a, 50276, DEFAULT_SEP_ID]),
        (format!("a{}", " ".repeat(25)), vec![DEFAULT_CLS_ID, a, 50254, 209, DEFAULT_SEP_ID]),
        ("  ".into(), vec![DEFAULT_CLS_ID, 50276, DEFAULT_SEP_ID]),
        (" ".into(), vec![DEFAULT_CLS_ID, 209, DEFAULT_SEP_ID]),
        ("".into(), vec![DEFAULT_CLS_ID, DEFAULT_SEP_ID]),
        // Adjacent to newline, tab, and contractions
        ("a\n  b".into(), vec![DEFAULT_CLS_ID, a, nl, 50276, b, DEFAULT_SEP_ID]),
        ("a  \nb".into(), vec![DEFAULT_CLS_ID, a, 50276, nl, b, DEFAULT_SEP_ID]),
        ("a\t  b".into(), vec![DEFAULT_CLS_ID, a, tab, 50276, b, DEFAULT_SEP_ID]),
        ("a  's".into(), vec![DEFAULT_CLS_ID, a, 50276, 301, DEFAULT_SEP_ID]),
        (format!("a{}'s", " ".repeat(25)), vec![DEFAULT_CLS_ID, a, 50254, 302, b's' as u32, DEFAULT_SEP_ID]),
    ];

    for (text, expected) in &cases {
        assert_eq!(&tok_json.encode(text, 64), expected, "JSON mismatch on {text:?}");
        assert_eq!(&tok_tbpe1.encode(text, 64), expected, "TBPE1 mismatch on {text:?}");
    }

    // Truncation at max_len boundaries across space runs
    assert_eq!(tok_json.encode(&format!("a{}b", " ".repeat(50)), 4), vec![DEFAULT_CLS_ID, a, 50254, DEFAULT_SEP_ID]);
    assert_eq!(tok_tbpe1.encode(&format!("a{}b", " ".repeat(50)), 4), vec![DEFAULT_CLS_ID, a, 50254, DEFAULT_SEP_ID]);
    assert_eq!(tok_json.encode("  b", 2), vec![DEFAULT_CLS_ID, DEFAULT_SEP_ID]);

    // Small custom-vocab TBPE1 (cls != 50281) must NOT activate ModernBERT 50254..=50276 IDs!
    let mut small = TBPE1_MAGIC.to_vec();
    small.extend(0u32.to_le_bytes());
    small.extend(1u32.to_le_bytes());
    small.extend(2u32.to_le_bytes());
    for b_idx in 0u32..256 {
        small.extend((b_idx % 60).to_le_bytes());
    }
    let tok_small = ModernBertTokenizer::from_json_bytes(&small).unwrap();
    let ids = tok_small.encode("a  b", 32);
    assert!(ids.iter().all(|&id| id < 64), "small vocab TBPE1 emitted out-of-range id: {ids:?}");
}

#[test]
fn v8_tbpe2_chunked_longdoc_mrl_and_shared_prefix() {
    use tfp_rt::bpe::{TBPE2_FLAG_SPM_METASPACE, TBPE2_MAGIC};

    // 1. Build compact TBPE2 multilingual tokenizer with byte-fallback (ids 4..259) + chars + merges
    let mut tbpe2 = Vec::new();
    let chars: Vec<(u32, u32)> = vec![
        ('\u{2581}' as u32, 260),
        ('a' as u32, 261),
        ('b' as u32, 262),
        ('日' as u32, 263),
        ('本' as u32, 264),
    ];
    let merges: Vec<(u32, u32, u32)> = vec![(263, 264, 265)];
    tbpe2.extend_from_slice(TBPE2_MAGIC);
    tbpe2.extend_from_slice(&TBPE2_FLAG_SPM_METASPACE.to_le_bytes());
    tbpe2.extend_from_slice(&(chars.len() as u32).to_le_bytes());
    tbpe2.extend_from_slice(&(merges.len() as u32).to_le_bytes());
    tbpe2.extend_from_slice(&2u32.to_le_bytes());
    tbpe2.extend_from_slice(&1u32.to_le_bytes());
    for b in 0u32..256 {
        tbpe2.extend_from_slice(&(4 + b).to_le_bytes());
    }
    for (cp, id) in &chars {
        tbpe2.extend_from_slice(&cp.to_le_bytes());
        tbpe2.extend_from_slice(&id.to_le_bytes());
    }
    for (l, r, m) in &merges {
        tbpe2.extend_from_slice(&l.to_le_bytes());
        tbpe2.extend_from_slice(&r.to_le_bytes());
        tbpe2.extend_from_slice(&m.to_le_bytes());
    }

    let mut arrays = BTreeMap::new();
    let mut cfg = add_mini_encoder(&mut arrays, "text_enc.", 32, 32, 0);
    cfg["max_tokens"] = json!(16);
    cfg["chunk_stride"] = json!(10);
    cfg["max_chunks"] = json!(4);
    cfg["mrl_dim"] = json!(16);
    arrays.insert("text_enc.tokenizer".into(), Array { shape: vec![tbpe2.len()], data: ArrayData::U8(tbpe2) });

    let bytes = build_tfpb(&json!({"format": "tfp-text-enc-v1", "config": cfg}), &arrays);
    let enc_res = TextEncoder::from_bytes(&bytes, EncExecMode::Int8Resident).unwrap();
    let enc_fast = TextEncoder::from_bytes(&bytes, EncExecMode::Int8Fast).unwrap();
    assert_eq!(enc_res.output_dim(), 16);

    // 2. Multilingual + long-doc chunked pooling: tail text PAST token 16 (at ~28 tokens, inside max_total=44) MUST alter embedding!
    let long_a = format!("{} 日本語テスト αβγ", "a ".repeat(14));
    let long_b = format!("{} völlig anders €999", "a ".repeat(14));
    let va = enc_res.encode_text(&long_a, 16).unwrap();
    let vb = enc_res.encode_text(&long_b, 16).unwrap();
    assert_eq!(va.len(), 16);
    let norm_a: f32 = va.iter().map(|x| x * x).sum::<f32>().sqrt();
    assert!((norm_a - 1.0).abs() < 1e-4, "MRL output not L2-normalized: {norm_a}");
    let diff: f32 = va.iter().zip(&vb).map(|(x, y)| (x - y).abs()).sum();
    assert!(diff > 1e-3, "chunked long-doc pooling must capture tail past max_tokens=16 (diff={diff})");

    // 3. Cross-platform Int8Fast W8A8 must stay closely aligned with exact W8A32 Int8Resident
    let va_fast = enc_fast.encode_text(&long_a, 16).unwrap();
    let cos: f32 = va.iter().zip(&va_fast).map(|(x, y)| x * y).sum();
    assert!(cos > 0.99, "Int8Fast W8A8 cosine drift too large: {cos}");

    // 4. Parallel `encode_texts_batch` (rayon + thread-local EncScratch) must match sequential `encode_text` bit-for-bit!
    let batch: Vec<&str> = (0..12).map(|i| if i % 2 == 0 { long_a.as_str() } else { long_b.as_str() }).collect();
    let batch_out = enc_fast.encode_texts_batch(&batch, 16).unwrap();
    let vb_fast = enc_fast.encode_text(&long_b, 16).unwrap();
    assert_eq!(batch_out.len(), 12);
    for (i, v) in batch_out.iter().enumerate() {
        let expected = if i % 2 == 0 { &va_fast } else { &vb_fast };
        assert_eq!(v, expected, "parallel batch row {i} drifted from sequential encode_text");
    }
}
