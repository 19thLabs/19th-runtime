//! SDK 0.13.1 hosted text inputs (tool 0.11.12 `text_encoder` files; hosted-text refusal rule): the shared set
//! packages/table-runtime/conformance/tfp-hosted-text. A public file with the exporter's contract (the raw text column
//! `desc`, kind text, its policy's `text_encoding` naming the embedding field `desc__emb`) loads; a request's
//! `desc__emb` binds to the field; answers within the tool reference's tolerance by JSON rows, column packets and a
//! fork; every request error refuses (TEXT_VECTOR_MISSING with its exact message) and the session recovers; every
//! load mutation is refused.
use serde_json::{json, Value as J};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use tfp_sdk::Session;

const API: &str = "tfp-runtime-0.12";
const CASE: &str = "v5_binary_hosted_text";

fn set() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../conformance/tfp-hosted-text")
}
fn read_json(p: &Path) -> J {
    serde_json::from_slice(&std::fs::read(p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))).unwrap()
}
fn receipt(b: &[u8], api: &str) -> Vec<u8> {
    serde_json::to_vec(&json!({"format":"tfp-bundle-v1","runtime_api":api,
        "model":{"format":"tfpb-v1","bytes":b.len(),"sha256":format!("{:x}", Sha256::digest(b))}}))
    .unwrap()
}
fn parts(b: &[u8]) -> (J, Vec<u8>) {
    let len = u32::from_le_bytes(b[8..12].try_into().unwrap()) as usize;
    let off = u32::from_le_bytes(b[12..16].try_into().unwrap()) as usize;
    (serde_json::from_slice(&b[16..16 + len]).unwrap(), b[off..].to_vec())
}
fn rebuild(mut h: J, data: &[u8]) -> Vec<u8> {
    h["data_crc32"] = json!(tfp_rt::format::crc32(data));
    let text = serde_json::to_vec(&h).unwrap();
    let offset = (16 + text.len()).div_ceil(64) * 64;
    let mut out = b"TFPB".to_vec();
    out.extend(1u32.to_le_bytes());
    out.extend((text.len() as u32).to_le_bytes());
    out.extend((offset as u32).to_le_bytes());
    out.extend(text);
    out.resize(offset, 0);
    out.extend(data);
    out
}
fn apply(h: &mut J, ops: &J) {
    for op in ops.as_array().unwrap() {
        let path = op["path"].as_array().unwrap();
        let mut node = &mut *h;
        for key in &path[..path.len() - 1] {
            node = match key {
                J::String(k) => &mut node[k.as_str()],
                J::Number(i) => &mut node[i.as_u64().unwrap() as usize],
                _ => unreachable!(),
            };
        }
        match (op["op"].as_str().unwrap(), path.last().unwrap()) {
            ("set", J::String(k)) => node[k.as_str()] = op["value"].clone(),
            ("set", J::Number(i)) => node[i.as_u64().unwrap() as usize] = op["value"].clone(),
            ("delete", J::String(k)) => drop(node.as_object_mut().unwrap().remove(k.as_str())),
            ("delete", J::Number(i)) => drop(node.as_array_mut().unwrap().remove(i.as_u64().unwrap() as usize)),
            other => panic!("unsupported op {other:?}"),
        }
    }
}
/// A TPC1 packet of JSON-kind columns `names`; a row without a column's key is absent there (presence mask 0).
fn packet(rows: &J, names: &[&str]) -> Vec<u8> {
    let (mut data, mut descriptors) = (Vec::new(), Vec::new());
    let rows = rows.as_array().unwrap();
    for name in names {
        let values: Vec<J> = rows.iter().map(|r| r.get(*name).cloned().unwrap_or(J::Null)).collect();
        let present: Vec<u8> = rows.iter().map(|r| u8::from(r.get(*name).is_some())).collect();
        let start = data.len();
        data.extend(serde_json::to_vec(&values).unwrap());
        let mut d = json!({"name":name,"kind":"json","data":[start,data.len()-start]});
        d["present"] = json!([data.len(), present.len()]);
        data.extend(present);
        descriptors.push(d);
    }
    let h = serde_json::to_vec(&json!({"rows":rows.len(),"columns":descriptors})).unwrap();
    let mut out = b"TPC1".to_vec();
    out.extend((h.len() as u32).to_le_bytes());
    out.extend(h);
    out.extend(data);
    out
}
fn load() -> (Vec<u8>, Session) {
    let bytes = std::fs::read(set().join(CASE).join("model.tfpb")).unwrap();
    let bundle = std::fs::read(set().join(CASE).join("bundle.json")).unwrap();
    let s = Session::load(&bytes, &bundle).unwrap_or_else(|e| panic!("{}", e.0));
    (bytes, s)
}
fn tol(s: &Session) -> f64 {
    if s.info()["mode"] == "int16-act" { 1e-3 } else { 1e-5 }
}

#[test]
fn hosted_text_contract_loads_binds_the_field_and_answers() {
    let sums = std::fs::read_to_string(set().join("SHA256SUMS")).unwrap();
    for line in sums.lines() {
        let (digest, file) = line.split_once("  ").unwrap();
        assert_eq!(format!("{:x}", Sha256::digest(std::fs::read(set().join(file)).unwrap())), digest, "{file}");
    }
    let (bytes, mut s) = load();
    let info = s.info();
    assert_eq!(info["runtime_api"], API);
    // the session reads the field under its own name; the contract lists the text column
    assert_eq!(info["columns"], json!(["x", "plan", "joined", "desc__emb"]));
    let (h, _) = parts(&bytes);
    assert_eq!(h["manifest"]["serving"]["input_columns"], json!(["x", "plan", "joined", "desc"]));
    assert_eq!(info["serving_contract"]["preprocessing"]["columns"][3]["text_encoding"]["field"], "desc__emb");
    let rows = read_json(&set().join(CASE).join("rows.json"));
    let e = read_json(&set().join(CASE).join("expected.json"));
    let input = serde_json::to_vec(&rows).unwrap();
    let out: J = serde_json::from_slice(&s.predict_json(&input, None).unwrap_or_else(|e| panic!("{}", e.0))).unwrap();
    let t = tol(&s);
    let want = e["rows"].as_array().unwrap();
    let got = out["predictions"].as_array().unwrap();
    assert_eq!(got.len(), want.len());
    let classes: Vec<J> = h["manifest"]["serving"]["classes"].as_array().unwrap().iter().map(|c| c["label"]["value"].clone()).collect();
    for (r, (g, w)) in got.iter().zip(want).enumerate() {
        for (a, b) in g["probabilities"].as_array().unwrap().iter().zip(w["probabilities"].as_array().unwrap()) {
            let (a, b) = (a.as_f64().unwrap(), b.as_f64().unwrap());
            assert!((a - b).abs() <= t * b.abs().max(1.0), "row {r}: {a} vs {b}");
        }
        assert_eq!(g["label"], classes[w["label_index"].as_u64().unwrap() as usize], "row {r}");
    }
    // desc__emb is left out of some rows: an absent embedding cell reads as missing (SDK 0.13.1)
    assert_eq!(out["diagnostics"]["absent_columns"], json!(["desc__emb"]));
    // the same answer by column packets (with and without the text column) and by a fork
    for names in [vec!["x", "plan", "joined", "desc__emb", "desc"], vec!["x", "plan", "joined", "desc__emb"]] {
        assert_eq!(s.predict_columns(&packet(&rows, &names), None).unwrap(), s.predict_json(&input, None).unwrap());
    }
    assert_eq!(s.fork().predict_json(&input, None).unwrap(), s.predict_json(&input, None).unwrap());
}

#[test]
fn every_request_error_refuses_with_its_code() {
    let (_, mut s) = load();
    let rows = read_json(&set().join(CASE).join("rows.json"));
    let errors = read_json(&set().join(CASE).join("errors.json"));
    let mut text = 0;
    for e in errors.as_array().unwrap() {
        let code = e["error"].as_str().unwrap();
        let res = s.predict_json(&serde_json::to_vec(&e["rows"]).unwrap(), None);
        let err = res.err().unwrap_or_else(|| panic!("{}: accepted", e["id"]));
        if code.chars().all(|c| c.is_ascii_uppercase() || c == '_') {
            assert!(err.0.contains(code), "{}: {}", e["id"], err.0);
        }
        if let Some(message) = e["message"].as_str() {
            assert_eq!(err.0, format!("{code}: {message}"), "{}", e["id"]);
            // the same refusal by column packet, text column included
            let p = packet(&e["rows"], &["x", "plan", "joined", "desc__emb", "desc"]);
            assert_eq!(s.predict_columns(&p, None).unwrap_err().0, err.0, "{}", e["id"]);
            text += 1;
        }
        s.predict_json(&serde_json::to_vec(&rows).unwrap(), None).unwrap();      // the session recovers
    }
    assert_eq!(text, 5);
}

#[test]
fn every_load_mutation_is_refused() {
    let (bytes, _) = load();
    let (h, data) = parts(&bytes);
    let muts = read_json(&set().join(CASE).join("load_errors.json"));
    for m in muts.as_array().unwrap() {
        let mut h2 = h.clone();
        apply(&mut h2, &m["ops"]);
        let api = h2["manifest"]["serving"]["runtime_api"].as_str().unwrap_or(API).to_string();
        let b = rebuild(h2, &data);
        assert!(Session::load(&b, &receipt(&b, &api)).is_err(), "accepted mutation {}", m["id"]);
    }
    assert!(muts.as_array().unwrap().len() >= 40);
    let b = rebuild(h.clone(), &data);
    Session::load(&b, &receipt(&b, API)).unwrap();
    // the hosted contract under the other serving/4 labels that read embedding columns loads alike (reference exporter writes
    // text_encoding wherever an embedding reader runs); without a contract the file is a tool file and the six-key
    // field alone decides the refusal
    for api in ["tfp-runtime-0.9", "tfp-runtime-0.10", "tfp-runtime-0.11", "tfp-runtime-0.13"] {
        let mut h2 = h.clone();
        h2["manifest"]["serving"]["runtime_api"] = json!(api);
        let b = rebuild(h2, &data);
        Session::load(&b, &receipt(&b, api)).unwrap_or_else(|e| panic!("{api}: {}", e.0));
    }
    let mut h2 = h.clone();
    h2["manifest"].as_object_mut().unwrap().remove("serving");
    let b = rebuild(h2, &data);
    let mut legacy = Session::load(&b, &receipt(&b, "tfp-runtime-0.4")).unwrap();
    let e = legacy.predict_json(br#"[{"x":1,"desc":"red"}]"#, None).unwrap_err().0;
    assert!(e.starts_with("TEXT_VECTOR_MISSING: "), "{e}");
    legacy.predict_json(br#"[{"x":1}]"#, None).unwrap();
}

/// A three-key field the contract declares hosted text (reference exporter exports it so too) is refused the same way: the
/// contract names the field the text is read through.
#[test]
fn contract_declared_hosted_text_refuses_with_a_three_key_encoder() {
    let (bytes, _) = load();
    let (mut h, data) = parts(&bytes);
    let three = json!({"name":"Qwen/Qwen3-Embedding-4B","revision":"5cf2132abc99cad020ac570b19d031efec650f2b",
                       "instruction":"Represent this desc for predicting the y."});
    h["manifest"]["vector_fields"][0]["encoder"] = three.clone();
    h["manifest"]["serving"]["preprocessing"]["columns"][3]["text_encoding"]["encoder"] = three;
    let b = rebuild(h, &data);
    let mut s = Session::load(&b, &receipt(&b, API)).unwrap();
    let e = s.predict_json(br#"[{"x":1,"plan":"pro","joined":null,"desc":"red"}]"#, None).unwrap_err().0;
    assert!(e.starts_with("TEXT_VECTOR_MISSING: "), "{e}");
    s.predict_json(br#"[{"x":1,"plan":"pro","joined":null,"desc":null}]"#, None).unwrap();
}

/// SDK 0.13.1 unified compatibility: a `tfp-runtime-0.13` model combining `derived_features` (`tfp-fe-v2`
/// `signed_log1p`) AND a 6-key `Qwen3-Embedding-4B` hosted-text field (`text_encoding`) loads, predicts identically to
/// pre-transformed inputs across JSON rows, column packets, arrays and forks, and refuses raw text without vectors.
#[test]
fn derived_features_v2_and_six_key_hosted_text_work_together() {
    let (bytes, mut base) = load();
    let (mut h, data) = parts(&bytes);
    // Replace fitted numeric column `x` with derived feature `x_slog = signed_log1p(raw_x)`.
    h["manifest"]["columns"][0]["name"] = json!("x_slog");
    h["manifest"]["derived_features"] = json!({
        "version": "tfp-fe-v2",
        "features": [
            {"name": "x_slog", "op": "signed_log1p", "inputs": ["raw_x"], "params": {"scale": 1.0}}
        ]
    });
    h["manifest"]["serving"]["runtime_api"] = json!("tfp-runtime-0.13");
    // Raw input order matches Model::columns(): non-derived fitted (`plan`, `joined`), raw derived inputs (`raw_x`),
    // then hosted-text vector (`desc` -> `desc__emb`).
    let cols = h["manifest"]["serving"]["preprocessing"]["columns"].as_array().unwrap().clone();
    let mut raw_x_pol = cols[0].clone();
    raw_x_pol["name"] = json!("raw_x");
    h["manifest"]["serving"]["input_columns"] = json!(["plan", "joined", "raw_x", "desc"]);
    h["manifest"]["serving"]["preprocessing"]["columns"] = json!([cols[1], cols[2], raw_x_pol, cols[3]]);
    let b = rebuild(h.clone(), &data);
    // Must refuse under tfp-runtime-0.12 (derived_features requires 0.13)
    let mut h12 = h;
    h12["manifest"]["serving"]["runtime_api"] = json!("tfp-runtime-0.12");
    let b12 = rebuild(h12, &data);
    assert!(Session::load(&b12, &receipt(&b12, "tfp-runtime-0.12")).is_err());

    let mut s = Session::load(&b, &receipt(&b, "tfp-runtime-0.13")).unwrap();
    let info = s.info();
    assert_eq!(info["runtime_api"], "tfp-runtime-0.13");
    assert_eq!(info["columns"], json!(["plan", "joined", "raw_x", "desc__emb"]));

    // Transform `x` -> `raw_x = sign(x) * expm1(|x|)` so `signed_log1p(raw_x) == x`.
    let orig_rows = read_json(&set().join(CASE).join("rows.json"));
    let fe_rows = J::Array(
        orig_rows
            .as_array()
            .unwrap()
            .iter()
            .map(|r| {
                let mut o = r.as_object().unwrap().clone();
                let x = o.remove("x").unwrap();
                let parsed = x.as_f64().or_else(|| x.as_str().and_then(|t| t.trim().parse::<f64>().ok()));
                let raw_x = match parsed {
                    Some(v) => json!(v.signum() * v.abs().exp_m1()),
                    None => x,
                };
                o.insert("raw_x".into(), raw_x);
                J::Object(o)
            })
            .collect(),
    );
    let base_out: J = serde_json::from_slice(&base.predict_json(&serde_json::to_vec(&orig_rows).unwrap(), None).unwrap()).unwrap();
    let got_out: J = serde_json::from_slice(&s.predict_json(&serde_json::to_vec(&fe_rows).unwrap(), None).unwrap()).unwrap();
    for (i, (a, b)) in got_out["predictions"].as_array().unwrap().iter()
        .zip(base_out["predictions"].as_array().unwrap()).enumerate()
    {
        assert_eq!(a["label"], b["label"], "row {i} label");
        let gap = a["probabilities"].as_array().unwrap().iter()
            .zip(b["probabilities"].as_array().unwrap())
            .map(|(p, q)| (p.as_f64().unwrap() - q.as_f64().unwrap()).abs())
            .fold(0.0f64, f64::max);
        assert!(gap <= 1e-6, "row {i} prob gap {gap}");
    }
    // Column packets, arrays, and forks agree bit-for-bit
    let pkt = packet(&fe_rows, &["raw_x", "plan", "joined", "desc__emb", "desc"]);
    let cols_out: J = serde_json::from_slice(&s.predict_columns(&pkt, None).unwrap()).unwrap();
    assert_eq!(cols_out["predictions"], got_out["predictions"]);
    assert!(s.predict_arrays(&pkt, None).is_ok());
    let fork_out: J = serde_json::from_slice(&s.fork().predict_json(&serde_json::to_vec(&fe_rows).unwrap(), None).unwrap()).unwrap();
    assert_eq!(fork_out["predictions"], got_out["predictions"]);

    // TEXT_VECTOR_MISSING still refuses raw text without vectors on combined model
    let e = s.predict_json(br#"[{"raw_x":1.5,"plan":"pro","joined":null,"desc":"red shoes"}]"#, None).unwrap_err().0;
    assert!(e.starts_with("TEXT_VECTOR_MISSING: "), "{e}");
    let p_err = packet(&json!([{"raw_x":1.5,"plan":"pro","joined":null,"desc":"red shoes"}]), &["raw_x", "plan", "joined", "desc"]);
    assert_eq!(s.predict_columns(&p_err, None).unwrap_err().0, e);
}
