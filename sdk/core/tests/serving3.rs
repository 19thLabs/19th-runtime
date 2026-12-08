//! SDK 0.8.0 reads tfp-serving/3 / tfp-runtime-0.8 models (tool 0.7.0 embedding columns): the shared conformance set
//! (packages/table-runtime/conformance/tfp-serving-3, every reader's test set): answers within 1e-6 of the tool's
//! reference reader through JSON rows and column packets, the drift flags, every request error and every load
//! mutation.
use serde_json::{json, Value as J};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use tfp_sdk::Session;

const TOL: f64 = 1e-6;

fn set() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../conformance/tfp-serving-3")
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
fn packet(rows: &J, names: &[String]) -> Vec<u8> {
    let (mut data, mut descriptors) = (Vec::new(), Vec::new());
    let rows = rows.as_array().unwrap();
    for name in names {
        let values: Vec<J> = rows.iter().map(|r| r.get(name).cloned().unwrap_or(J::Null)).collect();
        let start = data.len();
        data.extend(serde_json::to_vec(&values).unwrap());
        descriptors.push(json!({"name":name,"kind":"json","data":[start,data.len()-start]}));
    }
    let h = serde_json::to_vec(&json!({"rows":rows.len(),"columns":descriptors})).unwrap();
    let mut out = b"TPC1".to_vec();
    out.extend((h.len() as u32).to_le_bytes());
    out.extend(h);
    out.extend(data);
    out
}
fn close(at: &str, a: &J, b: &J) -> f64 {
    let (x, y) = (a.as_f64().unwrap_or_else(|| panic!("{at}: {a}")), b.as_f64().unwrap());
    let gap = (x - y).abs();
    assert!(gap <= TOL * y.abs().max(1.0), "{at}: {x} vs {y}");
    gap
}
fn close_list(at: &str, a: &J, b: &J) -> f64 {
    let (a, b) = (a.as_array().unwrap(), b.as_array().unwrap());
    assert_eq!(a.len(), b.len(), "{at}");
    a.iter().zip(b).map(|(x, y)| close(at, x, y)).fold(0.0, f64::max)
}
fn cases() -> Vec<String> {
    let index = read_json(&set().join("index.json"));
    index["cases"].as_array().unwrap().iter().map(|c| c["name"].as_str().unwrap().to_string()).collect()
}
fn load_case(name: &str) -> (Vec<u8>, Session) {
    let bytes = std::fs::read(set().join(name).join("model.tfpb")).unwrap();
    let bundle = std::fs::read(set().join(name).join("bundle.json")).unwrap();
    let s = Session::load(&bytes, &bundle).unwrap_or_else(|e| panic!("{name}: {}", e.0));
    (bytes, s)
}

#[test]
fn shared_set_answers_match_the_reference() {
    let mut worst = 0f64;
    let sums = std::fs::read_to_string(set().join("SHA256SUMS")).unwrap();
    for line in sums.lines() {
        let (digest, file) = line.split_once("  ").unwrap();
        assert_eq!(format!("{:x}", Sha256::digest(std::fs::read(set().join(file)).unwrap())), digest, "{file}");
    }
    for name in cases() {
        let (_, mut s) = load_case(&name);
        let info = s.info();
        assert_eq!(info["runtime_api"], "tfp-runtime-0.8", "{name}");
        assert!(info["vector_fields"].as_array().map_or(false, |f| !f.is_empty()), "{name}");
        let rows = read_json(&set().join(&name).join("rows.json"));
        let e = read_json(&set().join(&name).join("expected.json"));
        let out: J = serde_json::from_slice(&s.predict_json(&serde_json::to_vec(&rows).unwrap(), None).unwrap()).unwrap();
        let columns: Vec<String> = info["columns"].as_array().unwrap().iter().map(|c| c.as_str().unwrap().to_string()).collect();
        let by_columns: J = serde_json::from_slice(&s.predict_columns(&packet(&rows, &columns), None).unwrap()).unwrap();
        assert_eq!(out, by_columns, "{name}: rows and column packets");
        assert_eq!(out["runtime_api"], "tfp-runtime-0.8");
        assert_eq!(out["self_contained"], true);
        let classes = out.get("classes").cloned();
        for (r, (row, x)) in out["predictions"].as_array().unwrap().iter().zip(e["rows"].as_array().unwrap()).enumerate() {
            let at = format!("{name} row {r}");
            if let Some(p) = x.get("probabilities") {
                worst = worst.max(close_list(&format!("{at} probabilities"), &row["probabilities"], p));
                let classes = classes.as_ref().unwrap();
                assert_eq!(row["label"], classes[x["label_index"].as_u64().unwrap() as usize], "{at} label");
                if let Some(g) = x.get("expected_grade") {
                    worst = worst.max(close(&format!("{at} expected_grade"), &row["expected_grade"], g));
                    assert_eq!(row["grade"], classes[x["grade_index"].as_u64().unwrap() as usize], "{at} grade");
                }
            } else {
                for k in ["mean", "median"] {
                    worst = worst.max(close(&format!("{at} {k}"), &row[k], &x[k]));
                }
                worst = worst.max(close_list(&format!("{at} q9"), &row["q9"], &x["q9"]));
                worst = worst.max(close_list(&format!("{at} range80"), &row["range80"], &x["range80"]));
            }
        }
        for (field, d) in e["drift"].as_object().unwrap() {
            let got = &out["diagnostics"]["vector_drift"][field];
            assert_eq!(got["drift"], d["drift"], "{name} {field} drift");
            assert_eq!(got["observed"], d["observed"], "{name} {field} observed");
        }
    }
    eprintln!("tfp-serving/3 conformance: worst float gap {worst:e} (tolerance {TOL:e})");
}

#[test]
fn request_errors_refuse_the_whole_request() {
    for name in cases() {
        let (_, mut s) = load_case(&name);
        for e in read_json(&set().join(&name).join("errors.json")).as_array().unwrap() {
            let res = s.predict_json(&serde_json::to_vec(&e["rows"]).unwrap(), None);
            let code = e["error"].as_str().unwrap();
            match res {
                Ok(_) => panic!("{name} {}: accepted", e["id"]),
                Err(err) if code.starts_with("VECTOR_") => assert!(err.0.contains(code), "{name} {}: {}", e["id"], err.0),
                Err(_) => {}
            }
            // the session recovers: the case's own rows still answer
            let rows = read_json(&set().join(&name).join("rows.json"));
            s.predict_json(&serde_json::to_vec(&rows).unwrap(), None).unwrap();
        }
    }
}

/// SDK 0.13.1 (tool 0.11.12): an embedding cell left out of a row reads as missing, exactly as null: every shared-set
/// row with its null and "" embedding cells dropped answers as sent (predictions equal), in JSON rows and column packets;
/// the set's former `absent` request errors (binary_vector_only emb, multiclass_mixed_pair title) now answer too.
#[test]
fn absent_embedding_cells_answer_as_null() {
    for name in cases() {
        let (_, mut s) = load_case(&name);
        let info = s.info();
        let fields: Vec<String> = info["vector_fields"].as_array().unwrap().iter()
            .filter(|f| f["kind"] == "vector").map(|f| f["name"].as_str().unwrap().to_string()).collect();
        let rows = read_json(&set().join(&name).join("rows.json"));
        let dropped: Vec<J> = rows.as_array().unwrap().iter().map(|r| {
            let mut r = r.clone();
            r.as_object_mut().unwrap().retain(|k, v| !(fields.contains(k) && (v.is_null() || *v == json!(""))));
            r
        }).collect();
        assert!(dropped.iter().zip(rows.as_array().unwrap()).any(|(a, b)| a != b), "{name}: no null cell to drop");
        let predictions = |out: Vec<u8>| serde_json::from_slice::<J>(&out).unwrap()["predictions"].clone();
        let want = predictions(s.predict_json(&serde_json::to_vec(&rows).unwrap(), None).unwrap());
        assert_eq!(predictions(s.predict_json(&serde_json::to_vec(&dropped).unwrap(), None).unwrap()), want, "{name}");
        // a column packet without the field's cells marked present: the same answers
        let others: Vec<String> = info["columns"].as_array().unwrap().iter().map(|c| c.as_str().unwrap().to_string())
            .filter(|c| !fields.contains(c)).collect();
        let all_null = J::Array(rows.as_array().unwrap().iter().map(|r| {
            let mut r = r.clone();
            for f in &fields { r[f.as_str()] = J::Null; }
            r
        }).collect());
        let want = predictions(s.predict_json(&serde_json::to_vec(&all_null).unwrap(), None).unwrap());
        if !others.is_empty() {
            assert_eq!(predictions(s.predict_columns(&packet(&rows, &others), None).unwrap()), want, "{name} packet");
        }
        let empty = J::Array(rows.as_array().unwrap().iter().map(|r| {
            let mut r = r.clone();
            r.as_object_mut().unwrap().retain(|k, _| !fields.contains(k));
            r
        }).collect());
        assert_eq!(predictions(s.predict_json(&serde_json::to_vec(&empty).unwrap(), None).unwrap()), want, "{name} no column");
    }
}

#[test]
fn every_load_mutation_is_refused() {
    let mut n = 0;
    for name in cases() {
        let (bytes, _) = load_case(&name);
        let (h, data) = parts(&bytes);
        for m in read_json(&set().join(&name).join("load_errors.json")).as_array().unwrap() {
            let mut h2 = h.clone();
            apply(&mut h2, &m["ops"]);
            let api = h2["manifest"]["serving"]["runtime_api"].as_str().unwrap_or("tfp-runtime-0.8").to_string();
            let b = rebuild(h2, &data);
            assert!(Session::load(&b, &receipt(&b, &api)).is_err(), "{name}: accepted mutation {}", m["id"]);
            n += 1;
        }
        // the unmutated rebuild still loads (the mutations, not the rebuild, are refused)
        let b = rebuild(h.clone(), &data);
        Session::load(&b, &receipt(&b, "tfp-runtime-0.8")).unwrap();
        // a serving/3 file under another receipt is refused
        assert!(Session::load(&bytes, &receipt(&bytes, "tfp-runtime-0.7")).is_err(), "{name}: 0.7 receipt");
    }
    assert!(n >= 70, "{n} mutations");
}
