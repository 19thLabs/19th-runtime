//! SDK 0.7.0 reads tfp-serving/2 / tfp-runtime-0.7 models: the shared conformance set
//! (packages/table-runtime/conformance/tfp-serving-2, every reader's test set), the reference G2 date model, request
//! errors and every load mutation.
use serde_json::{json, Value as J};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use tfp_rt::Point;
use tfp_sdk::Session;

const SET_SHA256SUMS: &str = "00c57a710f7cc9653774ba2696a6c7d07790c2fd0699d809d70886ad27e8423c";
const G2_SHA256: &str = "45c9ca9dcb8287ffaf3fb758e7509e0d50965bd552805d7fda51f0dd02f1a5d8";
const OFFSET: &str = "numeric-offset datetime strings are not preserved; supply UTC datetime values";
const RANKING: &str = "ranking rows need a nonblank scalar group value";

fn conformance() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../conformance")
}
fn sha(b: &[u8]) -> String {
    format!("{:x}", Sha256::digest(b))
}
fn read_json(p: &Path) -> J {
    serde_json::from_slice(&std::fs::read(p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))).unwrap()
}
fn receipt(b: &[u8], api: &str) -> Vec<u8> {
    serde_json::to_vec(&json!({"format":"tfp-bundle-v1","runtime_api":api,
        "model":{"format":"tfpb-v1","bytes":b.len(),"sha256":sha(b)}}))
    .unwrap()
}
fn load(b: &[u8]) -> tfp_rt::Result<Session> {
    Session::load(b, &receipt(b, "tfp-runtime-0.7"))
}
fn parts(b: &[u8]) -> (J, Vec<u8>) {
    let len = u32::from_le_bytes(b[8..12].try_into().unwrap()) as usize;
    let off = u32::from_le_bytes(b[12..16].try_into().unwrap()) as usize;
    (serde_json::from_slice(&b[16..16 + len]).unwrap(), b[off..].to_vec())
}
/// The conformance README's rebuild: compact header, data at the next multiple of 64, zero padding, CRC refreshed.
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
/// G2's {op, path, value} edits on a header.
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
            other => panic!("unsupported op {other:?}"),
        }
    }
}
/// A TPC1 packet of JSON columns; a column whose rows all lack the key is left out (absent).
fn packet(rows: &J, names: &J) -> Vec<u8> {
    let (mut data, mut descriptors) = (Vec::new(), Vec::new());
    let rows = rows.as_array().unwrap();
    for name in names.as_array().unwrap() {
        let name = name.as_str().unwrap();
        if !rows.is_empty() && rows.iter().all(|r| r.get(name).is_none()) {
            continue;
        }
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
fn answer(b: Vec<u8>) -> J {
    serde_json::from_slice(&b).unwrap()
}
/// A TPA1 answer packet as the JSON answer it stands for: fields per row, records per row, constants on every row.
fn array_answer(b: &[u8]) -> J {
    assert_eq!(&b[..4], b"TPA1");
    let len = u32::from_le_bytes(b[4..8].try_into().unwrap()) as usize;
    let h: J = serde_json::from_slice(&b[8..8 + len]).unwrap();
    let data = &b[8 + len..];
    let n = h["rows"].as_u64().unwrap() as usize;
    let mut rows = vec![json!({}); n];
    for (name, field) in h["fields"].as_object().unwrap() {
        let start = field["data"][0].as_u64().unwrap() as usize;
        let width = field["shape"][1].as_u64().unwrap() as usize;
        for (r, row) in rows.iter_mut().enumerate() {
            let mut values: Vec<J> = (0..width)
                .map(|c| {
                    let i = r * width + c;
                    match field["kind"].as_str().unwrap() {
                        "f64" => json!(f64::from_le_bytes(data[start + i * 8..start + i * 8 + 8].try_into().unwrap())),
                        "bool" => json!(data[start + i] != 0),
                        kind => {
                            let v = u32::from_le_bytes(data[start + i * 4..start + i * 4 + 4].try_into().unwrap());
                            if kind == "class_index" {
                                h["metadata"]["classes"][v as usize].clone()
                            } else {
                                json!(v)
                            }
                        }
                    }
                })
                .collect();
            row[name] = if field["vector"] == true { json!(values) } else { values.remove(0) };
        }
    }
    for (name, values) in h["records"].as_object().unwrap() {
        for (r, row) in rows.iter_mut().enumerate() {
            row[name] = values[r].clone();
        }
    }
    for (name, value) in h["constants"].as_object().unwrap() {
        for row in rows.iter_mut() {
            row[name] = value.clone();
        }
    }
    let mut out = h["metadata"].clone();
    out["predictions"] = json!(rows);
    out
}
fn close(what: &str, a: &J, b: &J) -> f64 {
    let (x, y) = (a.as_f64().unwrap_or_else(|| panic!("{what}: {a}")), b.as_f64().unwrap());
    assert!((x - y).abs() <= 1e-6 + 1e-6 * y.abs(), "{what}: {x} vs reference {y}");
    (x - y).abs()
}
fn close_list(what: &str, a: &J, b: &J) -> f64 {
    let (a, b) = (a.as_array().unwrap(), b.as_array().unwrap());
    assert_eq!(a.len(), b.len(), "{what}");
    a.iter().zip(b).enumerate().map(|(k, (x, y))| close(&format!("{what}[{k}]"), x, y)).fold(0.0, f64::max)
}

struct Case {
    name: String,
    dir: PathBuf,
    bytes: Vec<u8>,
    interface: J,
    rows: J,
    expected: J,
}
fn cases() -> Vec<Case> {
    let root = conformance().join("tfp-serving-2");
    let sums = std::fs::read(root.join("SHA256SUMS")).unwrap();
    assert_eq!(sha(&sums), SET_SHA256SUMS, "SHA256SUMS is not the published set");
    for line in std::str::from_utf8(&sums).unwrap().lines() {
        let (want, file) = line.split_once("  ").unwrap();
        assert_eq!(sha(&std::fs::read(root.join(file)).unwrap()), want, "{file}");
    }
    let index = read_json(&root.join("index.json"));
    assert_eq!(index["schema"], "tfp-serving2-conformance/1");
    let cases: Vec<Case> = index["cases"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| {
            let name = c["case"].as_str().unwrap().to_string();
            let dir = root.join(&name);
            Case {
                bytes: std::fs::read(dir.join("model.tfpb")).unwrap(),
                interface: read_json(&dir.join("interface.json")),
                rows: read_json(&dir.join("rows.json")),
                expected: read_json(&dir.join("expected.json")),
                name,
                dir,
            }
        })
        .collect();
    assert_eq!(cases.len(), 8);
    cases
}

/// One case: answers within the published tolerance, discrete fields exact, diagnostics, and the same answer
/// through every transport and a fork. Returns the largest float gap.
fn check_answers(c: &Case, m: &mut Session) -> f64 {
    let (name, e) = (&c.name, &c.expected);
    let task = c.interface["task"].as_str().unwrap();
    let input = serde_json::to_vec(&c.rows).unwrap();
    let out = answer(m.predict_json(&input, None).unwrap_or_else(|e| panic!("{name}: {}", e.0)));
    let rows = out["predictions"].as_array().unwrap();
    let want = e["rows"].as_array().unwrap();
    assert_eq!(rows.len(), want.len(), "{name}");
    assert_eq!(out["runtime_api"], "tfp-runtime-0.7");
    assert_eq!(out["self_contained"], true);
    let classes: Vec<J> = c.interface["classes"]
        .as_array()
        .map(|a| a.iter().map(|k| k["label"]["value"].clone()).collect())
        .unwrap_or_default();
    if !classes.is_empty() {
        assert_eq!(out["classes"], json!(classes), "{name}: typed classes");
    }
    assert_eq!(out["ordinal_values"], e["constants"]["values"], "{name}");
    assert_eq!(out["labels"], e["constants"]["labels"], "{name}");
    let mut worst = 0f64;
    let mut gap = |v: f64| worst = worst.max(v);
    for (r, (row, x)) in rows.iter().zip(want).enumerate() {
        let at = format!("{name} row {r}");
        match task {
            "binary" | "multiclass" | "ordinal" => {
                gap(close_list(&format!("{at} probabilities"), &row["probabilities"], &x["probabilities"]));
                assert_eq!(row["label"], classes[x["label_index"].as_u64().unwrap() as usize], "{at} label");
                if let Some(p) = c.interface["positive_class_index"].as_u64() {
                    assert_eq!(row["event_probability"], row["probabilities"][p as usize], "{at}");
                } else {
                    assert!(row.get("event_probability").is_none(), "{at}");
                }
                if task == "ordinal" {
                    gap(close(&format!("{at} expected_grade"), &row["expected_grade"], &x["expected_grade"]));
                    assert_eq!(row["grade"], classes[x["grade_index"].as_u64().unwrap() as usize], "{at} grade");
                }
            }
            "multilabel" => {
                gap(close_list(&format!("{at} probabilities"), &row["probabilities"], &x["probabilities"]));
                assert_eq!(row["positive"], x["positive"], "{at} positive");
            }
            "ranking" => {
                gap(close(&format!("{at} score"), &row["score"], &x["score"]));
                assert_eq!(row["prediction"], row["score"], "{at}");
                assert_eq!(row["rank"], x["rank"], "{at} rank");
                assert_eq!(row["group"], x["group"], "{at} group");
                assert_eq!(row["candidate"], x["candidate"], "{at} candidate");
            }
            _ => {
                assert_eq!(row["quantiles_available"], x["quantiles_available"], "{at}");
                gap(close(&format!("{at} mean"), &row["mean"], &x["mean"]));
                if x["quantiles_available"] == true {
                    gap(close(&format!("{at} median"), &row["median"], &x["median"]));
                    gap(close_list(&format!("{at} q9"), &row["q9"], &x["q9"]));
                    assert_eq!(row["levels"], e["constants"]["levels"], "{at}");
                    assert_eq!(row["range80_scale"], e["constants"]["range80_scale"], "{at}");
                    if task == "count" {
                        assert_eq!(row["range80"], x["range80"], "{at} range80 (whole numbers)");
                        gap(close(&format!("{at} p_zero"), &row["p_zero"], &x["p_zero"]));
                    } else {
                        gap(close_list(&format!("{at} range80"), &row["range80"], &x["range80"]));
                    }
                }
            }
        }
    }
    // Point overrides for number tasks: the mean and, with quantiles, the median.
    if matches!(task, "regression" | "count") {
        for (point, key) in [(Point::Mean, "prediction_mean"), (Point::Median, "prediction_median")] {
            if point == Point::Median && want[0]["quantiles_available"] != true {
                assert!(m.predict_json(&input, Some(point)).is_err(), "{name}: median without quantiles");
                continue;
            }
            let a = answer(m.predict_json(&input, Some(point)).unwrap());
            for (r, x) in want.iter().enumerate() {
                gap(close(&format!("{name} row {r} {key}"), &a["predictions"][r]["prediction"], &x[key]));
            }
        }
    }
    // Diagnostics: unseen categories and date cells read as missing although a value was sent.
    let mut unseen = serde_json::Map::new();
    let mut invalid = serde_json::Map::new();
    for x in want {
        for (col, flag) in x["unseen"].as_object().unwrap() {
            if flag == true {
                let n = unseen.get(col).and_then(J::as_u64).unwrap_or(0);
                unseen.insert(col.clone(), json!(n + 1));
            }
        }
        for (col, status) in x["datetime_status"].as_object().unwrap() {
            if status == "invalid" {
                let n = invalid.get(col).and_then(J::as_u64).unwrap_or(0);
                invalid.insert(col.clone(), json!(n + 1));
            }
        }
    }
    let d = &out["diagnostics"];
    assert_eq!(d["absent_columns"], json!([]), "{name}");
    assert_eq!(d["unseen_category_counts"], J::Object(unseen), "{name}");
    let dated = c.interface["effective_inputs"].as_array().unwrap().iter().any(|i| i["kind"] == "datetime");
    if dated {
        assert_eq!(d["invalid_datetime_counts"], J::Object(invalid), "{name}");
    } else {
        assert!(d.get("invalid_datetime_counts").is_none(), "{name}: no date inputs, no date diagnostics");
    }
    // Rows = columns = arrays, and a fork answers the same.
    let batch = packet(&c.rows, &m.info()["columns"]);
    assert_eq!(out, answer(m.predict_columns(&batch, None).unwrap()), "{name}: columns");
    assert_eq!(out, array_answer(&m.predict_arrays(&batch, None).unwrap()), "{name}: arrays");
    let mut child = m.fork();
    assert_eq!(out, answer(child.predict_json(&input, None).unwrap()), "{name}: fork");
    worst
}

#[test]
fn shared_set_answers_match_the_reference() {
    for c in cases() {
        let bundle = std::fs::read(c.dir.join("bundle.json")).unwrap();
        let mut m = Session::load(&c.bytes, &bundle).unwrap_or_else(|e| panic!("{}: {}", c.name, e.0));
        let info = m.info();
        let (h, _) = parts(&c.bytes);
        assert_eq!(info["runtime_api"], "tfp-runtime-0.7", "{}", c.name);
        assert_eq!(info["runtime_version"], "0.10.0");
        assert_eq!(info["supported_runtime_apis"], json!(["tfp-runtime-0.4", "tfp-runtime-0.6", "tfp-runtime-0.7", "tfp-runtime-0.8", "tfp-runtime-0.9", "tfp-runtime-0.10", "tfp-runtime-0.11", "tfp-runtime-0.12", "tfp-runtime-0.13", "tfp-runtime-0.14", "tfp-runtime-0.15", "tfp-runtime-0.16", "tfp-runtime-0.17"]));
        assert_eq!(info["self_contained"], true);
        assert_eq!(info["serving_contract"], h["manifest"]["serving"], "{}", c.name);
        assert_eq!(info["task"], c.interface["task"]);
        let worst = check_answers(&c, &mut m);
        println!("{:28} rows {:2}  largest float gap {worst:.2e}", c.name, c.expected["rows"].as_array().unwrap().len());
        // The same bytes with a local receipt (as Python load_file and JS loadBytes build it).
        let mut local = load(&c.bytes).unwrap();
        assert_eq!(
            answer(local.predict_json(&serde_json::to_vec(&c.rows).unwrap(), None).unwrap()),
            answer(m.predict_json(&serde_json::to_vec(&c.rows).unwrap(), None).unwrap())
        );
        // A receipt naming another runtime API is refused; a hosted verifier-style index without one is read.
        for api in ["tfp-runtime-0.6", "tfp-runtime-0.4", "tfp-runtime-0.3"] {
            let e = Session::load(&c.bytes, &receipt(&c.bytes, api)).err().map(|e| e.0);
            assert_eq!(e.as_deref(), Some("unsupported bundle/runtime contract"), "{} {api}", c.name);
        }
        let index = |api: Option<&str>| {
            let mut r = json!({"schema":"tfp-bundle/1","model":"model.tfpb","compatibility":{"binary":"tfpb-v1"},
                "files":{"model.tfpb":{"bytes":c.bytes.len(),"sha256":sha(&c.bytes)}}});
            if let Some(api) = api {
                r["runtime_api"] = json!(api);
            }
            serde_json::to_vec(&r).unwrap()
        };
        assert!(Session::load(&c.bytes, &index(None)).is_ok());
        assert!(Session::load(&c.bytes, &index(Some("tfp-runtime-0.7"))).is_ok());
        assert!(Session::load(&c.bytes, &index(Some("tfp-runtime-0.6"))).is_err());
    }
}

/// The int8 private producer file answers through the same runtime (no contract: the tool reader).
#[test]
fn producer_files_load_without_a_contract() {
    for c in cases() {
        let private = std::fs::read(c.dir.join("producer/private.tfpb")).unwrap();
        let m = Session::load(&private, &receipt(&private, "tfp-runtime-0.4")).unwrap();
        assert_eq!(m.info()["self_contained"], false, "{}", c.name);
        assert!(Session::load(&private, &receipt(&private, "tfp-runtime-0.7")).is_err(), "{}", c.name);
    }
}

#[test]
fn request_errors_refuse_the_whole_request() {
    for c in cases() {
        let mut m = load(&c.bytes).unwrap();
        let names = m.info()["columns"].clone();
        let errors = read_json(&c.dir.join("errors.json"));
        for e in errors.as_array().unwrap() {
            let (id, col) = (e["id"].as_str().unwrap(), e["column"].as_str().unwrap());
            let want = match e["error"].as_str().unwrap() {
                "DATETIME_TIMEZONE_UNSUPPORTED" => format!("DATETIME_TIMEZONE_UNSUPPORTED: {col}: {OFFSET}"),
                "RANKING_METADATA_MISSING" => format!("RANKING_METADATA_MISSING: {col}: {RANKING}"),
                "ABSENT_INPUT" => format!("absent required input: {col}"),
                "NON_SCALAR" => "cells must be scalar".to_string(),
                other => panic!("{other}"),
            };
            let request = serde_json::to_vec(&e["rows"]).unwrap();
            let got = m.predict_json(&request, None).err().map(|e| e.0);
            assert_eq!(got.as_deref(), Some(want.as_str()), "{} {id}", c.name);
            // Each error also refuses a request whose other rows are fine, wherever it sits.
            let mut rows = c.rows.as_array().unwrap().clone();
            rows.insert(rows.len() / 2, e["rows"][0].clone());
            let got = m.predict_json(&serde_json::to_vec(&rows).unwrap(), None).err().map(|e| e.0);
            assert_eq!(got.as_deref(), Some(want.as_str()), "{} {id} among good rows", c.name);
            // Column packets carry the same rules, except that a list or object never reaches a JSON column.
            let nested = e["rows"][0].as_object().unwrap().values().any(|v| v.is_array() || v.is_object());
            if !nested {
                let batch = packet(&e["rows"], &names);
                for got in [m.predict_columns(&batch, None), m.predict_arrays(&batch, None)] {
                    assert_eq!(got.err().map(|e| e.0).as_deref(), Some(want.as_str()), "{} {id} packet", c.name);
                }
            }
        }
        // The session still answers after every refusal.
        assert!(m.predict_json(&serde_json::to_vec(&c.rows).unwrap(), None).is_ok());
    }
}

#[test]
fn every_load_mutation_is_refused() {
    let mut total = 0;
    for c in cases() {
        let (h, data) = parts(&c.bytes);
        // The rebuild itself is accepted, so each refusal below comes from its mutation.
        assert!(load(&rebuild(h.clone(), &data)).is_ok(), "{}", c.name);
        for mutation in read_json(&c.dir.join("load_errors.json")).as_array().unwrap() {
            let mut changed = h.clone();
            apply(&mut changed, &mutation["ops"]);
            assert_ne!(changed, h);
            let b = rebuild(changed, &data);
            let receipt_api = if mutation["id"].as_str().unwrap().starts_with("pair_serving1") {
                "tfp-runtime-0.6" // a serving/1 lookalike is refused by its own pair too
            } else {
                "tfp-runtime-0.7"
            };
            if let Ok(_) = Session::load(&b, &receipt(&b, receipt_api)) {
                panic!("{}: accepted mutation {}", c.name, mutation["id"]);
            }
            if let Ok(_) = load(&b) {
                panic!("{}: accepted mutation {} with a 0.7 receipt", c.name, mutation["id"]);
            }
            total += 1;
        }
    }
    assert_eq!(total, 22 + 22 + 21 + 27 + 15 + 15 + 30 + 30);
}

#[test]
fn g2_date_model_matches_reference() {
    let p = conformance().join("datetime/public_model_contract_datetime_v1.json");
    let raw = std::fs::read(&p).unwrap();
    assert_eq!(sha(&raw), G2_SHA256, "G2 is not the reference byte copy");
    let g: J = serde_json::from_slice(&raw).unwrap();
    let b: Vec<u8> = g["tfpb_hex"]
        .as_str()
        .unwrap()
        .as_bytes()
        .chunks(2)
        .map(|c| u8::from_str_radix(std::str::from_utf8(c).unwrap(), 16).unwrap())
        .collect();
    let mut m = load(&b).unwrap();
    assert_eq!(m.info()["serving_contract"], g["header"]["manifest"]["serving"]);
    let out = answer(m.predict_json(&serde_json::to_vec(&g["rows"]).unwrap(), None).unwrap());
    for (r, row) in out["predictions"].as_array().unwrap().iter().enumerate() {
        // The shared set's float tolerance: float kernels differ in the last bits between platforms, and row 9
        // (0001-01-01, epoch_days near -719162) amplifies them.
        close_list(&format!("G2 row {r} probabilities"), &row["probabilities"], &g["probabilities"][r]);
        close(&format!("G2 row {r} event_probability"), &row["event_probability"], &g["event_probability"][r]);
        assert_eq!(row["label"], g["class_label"][r], "row {r}");
    }
    let invalid = g["datetime_status"].as_array().unwrap().iter().filter(|s| *s == "invalid").count();
    assert_eq!(out["diagnostics"]["invalid_datetime_counts"], json!({"signup": invalid}));
    let neg = &g["negative_cases"];
    for row in neg["offset_rows"].as_array().unwrap() {
        let e = m.predict_json(&serde_json::to_vec(&json!([row])).unwrap(), None).err().unwrap();
        assert_eq!(e.0, format!("DATETIME_TIMEZONE_UNSUPPORTED: signup: {OFFSET}"));
    }
    let e = m.predict_json(&serde_json::to_vec(&json!([neg["absent_row"]])).unwrap(), None).err().unwrap();
    assert_eq!(e.0, "absent required input: signup");
    let (h, data) = parts(&b);
    let mut n = 0;
    for mutation in neg["mutations"].as_array().unwrap() {
        if !matches!(mutation["target"].as_str(), Some("serving" | "manifest")) {
            continue; // export-request mutations are the exporter's to refuse
        }
        let mut changed = h.clone();
        apply(&mut changed, &mutation["ops"]);
        let b = rebuild(changed, &data);
        for api in ["tfp-runtime-0.6", "tfp-runtime-0.7"] {
            assert!(Session::load(&b, &receipt(&b, api)).is_err(), "accepted {} ({api})", mutation["id"]);
        }
        n += 1;
    }
    assert_eq!(n, 12);
}

/// Ranking: ranks span the whole request (across kernel blocks), the group key is canonical text, and a ranking
/// model's metadata columns pass through the contract unchanged.
#[test]
fn ranking_groups_span_the_request() {
    let c = cases().into_iter().find(|c| c.name == "ranking_groups").unwrap();
    let mut m = load(&c.bytes).unwrap();
    assert_eq!(m.info()["columns"], json!(["bm25", "brand", "listed", "price", "query", "item"]));
    let base = c.rows.as_array().unwrap();
    // 70 copies of the request, every copy its own group: each copy ranks as the original did.
    let mut rows = Vec::new();
    for k in 0..70 {
        for r in base {
            let mut r = r.clone();
            r["query"] = json!(format!("{}#{k}", tfp_rt::text::canon(cell(&r["query"])).unwrap()));
            rows.push(r);
        }
    }
    let out = answer(m.predict_json(&serde_json::to_vec(&rows).unwrap(), None).unwrap());
    let want = c.expected["rows"].as_array().unwrap();
    for (i, row) in out["predictions"].as_array().unwrap().iter().enumerate() {
        assert_eq!(row["rank"], want[i % base.len()]["rank"], "row {i}");
    }
    // One group across all copies: ranks run 1..=n by score.
    let mut one = rows.clone();
    for r in &mut one {
        r["query"] = json!(" all ");
    }
    let out = answer(m.predict_json(&serde_json::to_vec(&one).unwrap(), None).unwrap());
    let mut ranks: Vec<u64> = out["predictions"].as_array().unwrap().iter().map(|r| r["rank"].as_u64().unwrap()).collect();
    assert!(out["predictions"].as_array().unwrap().iter().all(|r| r["group"] == "all"));
    ranks.sort_unstable();
    assert_eq!(ranks, (1..=one.len() as u64).collect::<Vec<_>>());
}
fn cell(v: &J) -> tfp_rt::text::Cell<'_> {
    match v {
        J::String(s) => tfp_rt::text::Cell::Str(s),
        J::Number(x) if x.is_i64() => tfp_rt::text::Cell::Int(x.as_i64().unwrap()),
        J::Number(x) => tfp_rt::text::Cell::Num(x.as_f64().unwrap()),
        J::Bool(b) => tfp_rt::text::Cell::Bool(*b),
        _ => tfp_rt::text::Cell::Missing,
    }
}

/// A date cell that is a number, a boolean, unreadable text, now/today or out of range reads as missing and is
/// counted; a zero offset reads as the same instant; text that only looks like an offset is unreadable.
#[test]
fn date_cells_read_as_tfp_datetime_v1() {
    let c = cases().into_iter().find(|c| c.name == "binary_datetime_event").unwrap();
    let mut m = load(&c.bytes).unwrap();
    let row = |signup: J| json!({"reading": 0.5, "plan": "basic", "signup": signup});
    let ask = |m: &mut Session, cells: Vec<J>| {
        let rows: Vec<J> = cells.into_iter().map(row).collect();
        answer(m.predict_json(&serde_json::to_vec(&rows).unwrap(), None).unwrap())
    };
    let missing = ask(&mut m, vec![J::Null])["predictions"][0].clone();
    let read_as_missing = vec![
        json!(20240115),
        json!(true),
        json!("garbage"),
        json!("today"),
        json!("NOW"),
        json!("0000-01-01"),
        json!("9999-12-31T23:59:59.999999"),
        json!("2024-01-15T10:30:00+5"),
        json!("2024-01-15T10:30:00 Z"),
        json!("2024-01-15T10:30:00z"),
        json!("２０２４-０１-１５"),
    ];
    let n = read_as_missing.len();
    let out = ask(&mut m, read_as_missing);
    for (i, p) in out["predictions"].as_array().unwrap().iter().enumerate() {
        assert_eq!(p, &missing, "cell {i}");
    }
    assert_eq!(out["diagnostics"]["invalid_datetime_counts"], json!({"signup": n}));
    let blank = ask(&mut m, vec![json!(""), json!("  "), json!("NaT"), json!(" null ")]);
    assert_eq!(blank["diagnostics"]["invalid_datetime_counts"], json!({}));
    let same = ask(
        &mut m,
        vec![
            json!("2024-01-15T10:30:00"),
            json!("2024-01-15T10:30:00Z"),
            json!("2024-01-15T10:30:00+00:00"),
            json!("2024-01-15T10:30:00+0000"),
            json!("2024-01-15T10:30:00-00:00"),
        ],
    );
    let p = same["predictions"].as_array().unwrap();
    assert!(p.iter().all(|x| x == &p[0]) && p[0] != missing);
    for offset in ["2024-01-15T10:30:00+05:30", "2024-01-15T10+05", " 2024-01-15 10:30:00 -0800 "] {
        let e = m.predict_json(&serde_json::to_vec(&json!([row(json!(offset))])).unwrap(), None).err().unwrap();
        assert_eq!(e.0, format!("DATETIME_TIMEZONE_UNSUPPORTED: signup: {OFFSET}"), "{offset}");
    }
}
