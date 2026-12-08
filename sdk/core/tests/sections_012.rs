//! tfp-runtime-0.12 (tool 0.11.9): tfp-serving/4 regression files with the optional linear base (`linear_base`,
//! tfp-linear-base/1), from the shared set packages/table-runtime/conformance/tfp-sections-012
//! (make_sections012_conformance.py). Answers within 1e-5 (relative to max(1, |reference|)) of the tool's reference
//! reader through JSON rows, column packets and a fork; every request error and every load mutation refused; the
//! linear base needs tfp-runtime-0.12 (its key or its array under 0.11 or older is refused with the reason); every
//! tfp-runtime-0.11 file and every tfp-serving/4 file answers under 0.12 exactly as under its own API. Also against
//! the tool's own fixture (source/runtimes/quant/fixtures/linear_base.json): each row's base bit for bit, and every
//! damaged file of linear_base_refused.json refused.
use serde_json::{json, Value as J};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use tfp_rt::{Mode, Model, Point, Threads};
use tfp_sdk::Session;

const TOL: f64 = 1e-5;
const API: &str = "tfp-runtime-0.9";
const API_10: &str = "tfp-runtime-0.10";
const API_11: &str = "tfp-runtime-0.11";
const API_12: &str = "tfp-runtime-0.12";
const NEEDS_12: &str = "the linear-base section needs tfp-runtime-0.12";

fn set() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../conformance/tfp-sections-012")
}
fn tool_fixture(name: &str) -> J {
    read_json(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../../source/runtimes/quant/fixtures").join(name))
}
fn unhex(s: &str) -> Vec<u8> {
    (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap()).collect()
}
fn sections011() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../conformance/tfp-sections-011")
}
fn serving4() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../conformance/tfp-serving-4")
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
fn packet(rows: &J, names: &J) -> Vec<u8> {
    let (mut data, mut descriptors) = (Vec::new(), Vec::new());
    let rows = rows.as_array().unwrap();
    for name in names.as_array().unwrap() {
        let name = name.as_str().unwrap();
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
fn close(at: &str, a: &J, b: &J) -> f64 {
    let (x, y) = (a.as_f64().unwrap_or_else(|| panic!("{at}: {a}")), b.as_f64().unwrap());
    let gap = (x - y).abs() / y.abs().max(1.0);
    assert!(gap <= TOL, "{at}: {x} vs {y}");
    gap
}
fn close_list(at: &str, a: &J, b: &J) -> f64 {
    let (a, b) = (a.as_array().unwrap_or_else(|| panic!("{at}: {a}")), b.as_array().unwrap());
    assert_eq!(a.len(), b.len(), "{at}");
    a.iter().zip(b).map(|(x, y)| close(at, x, y)).fold(0.0, f64::max)
}
fn cases() -> Vec<String> {
    let index = read_json(&set().join("index.json"));
    assert_eq!(index["schema"], "tfp-sections-012-conformance/1");
    index["cases"].as_array().unwrap().iter().map(|c| c["name"].as_str().unwrap().to_string()).collect()
}
/// The case's runtime API (its receipt's): 0.12 for every file with the linear base.
fn api_of(name: &str) -> String {
    let api = read_json(&set().join(name).join("bundle.json"))["runtime_api"].as_str().unwrap().to_string();
    assert_eq!(api, API_12, "{name}");
    api
}
fn load_case(name: &str) -> (Vec<u8>, Session) {
    let bytes = std::fs::read(set().join(name).join("model.tfpb")).unwrap();
    let bundle = std::fs::read(set().join(name).join("bundle.json")).unwrap();
    let s = Session::load(&bytes, &bundle).unwrap_or_else(|e| panic!("{name}: {}", e.0));
    (bytes, s)
}

/// One case: answers, diagnostics, and the same answer by rows, columns, arrays and a fork. Returns the largest gap.
fn check_answers(name: &str, s: &mut Session) -> f64 {
    let rows = read_json(&set().join(name).join("rows.json"));
    let e = read_json(&set().join(name).join("expected.json"));
    let (h, _) = parts(&std::fs::read(set().join(name).join("model.tfpb")).unwrap());
    let serving = &h["manifest"]["serving"];
    let task = e["task"].as_str().unwrap();
    let input = serde_json::to_vec(&rows).unwrap();
    let out = answer(s.predict_json(&input, None).unwrap_or_else(|err| panic!("{name}: {}", err.0)));
    assert_eq!(out["runtime_api"], api_of(name), "{name}");
    assert_eq!(out["self_contained"], true, "{name}");
    assert_eq!(out["ordinal_values"], e["constants"]["values"], "{name}");
    assert_eq!(out["labels"], e["constants"]["labels"], "{name}");
    let classes: Vec<J> = serving["classes"]
        .as_array()
        .map(|a| a.iter().map(|k| k["label"]["value"].clone()).collect())
        .unwrap_or_default();
    if !classes.is_empty() {
        assert_eq!(out["classes"], json!(classes), "{name}: typed classes");
    }
    let got = out["predictions"].as_array().unwrap();
    let want = e["rows"].as_array().unwrap();
    assert_eq!(got.len(), want.len(), "{name}");
    let mut worst = 0f64;
    let mut gap = |v: f64| worst = worst.max(v);
    for (r, (row, x)) in got.iter().zip(want).enumerate() {
        let at = format!("{name} row {r}");
        match task {
            "binary" | "multiclass" | "ordinal" => {
                gap(close_list(&format!("{at} probabilities"), &row["probabilities"], &x["probabilities"]));
                assert_eq!(row["label"], classes[x["label_index"].as_u64().unwrap() as usize], "{at} label");
                if let Some(p) = serving["positive_class_index"].as_u64() {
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
    if matches!(task, "regression" | "count") {
        for (point, key) in [(Point::Mean, "prediction_mean"), (Point::Median, "prediction_median")] {
            if point == Point::Median && want[0]["quantiles_available"] != true {
                assert!(s.predict_json(&input, Some(point)).is_err(), "{name}: median without quantiles");
                continue;
            }
            let a = answer(s.predict_json(&input, Some(point)).unwrap());
            for (r, x) in want.iter().enumerate() {
                gap(close(&format!("{name} row {r} {key}"), &a["predictions"][r]["prediction"], &x[key]));
            }
        }
    }
    let (mut unseen, mut invalid) = (serde_json::Map::new(), serde_json::Map::new());
    for x in want {
        for (flags, counts) in [(&x["unseen"], &mut unseen), (&x["datetime_invalid"], &mut invalid)] {
            for (col, flag) in flags.as_object().unwrap() {
                if flag == true {
                    let n = counts.get(col).and_then(J::as_u64).unwrap_or(0);
                    counts.insert(col.clone(), json!(n + 1));
                }
            }
        }
    }
    let d = &out["diagnostics"];
    assert_eq!(d["absent_columns"], json!([]), "{name}");
    assert_eq!(d["unseen_category_counts"], J::Object(unseen), "{name}");
    let dated = h["manifest"]["columns"].as_array().unwrap().iter().any(|c| c["kind"] == "datetime");
    if dated {
        assert_eq!(d["invalid_datetime_counts"], J::Object(invalid), "{name}");
    } else {
        assert!(d.get("invalid_datetime_counts").is_none(), "{name}: no date inputs, no date diagnostics");
    }
    let columns = s.info()["columns"].clone();
    let batch = packet(&rows, &columns);
    assert_eq!(out, answer(s.predict_columns(&batch, None).unwrap()), "{name}: columns");
    let mut child = s.fork();
    assert_eq!(out, answer(child.predict_json(&input, None).unwrap()), "{name}: fork");
    worst
}

#[test]
fn shared_set_answers_match_the_reference() {
    let sums = std::fs::read_to_string(set().join("SHA256SUMS")).unwrap();
    for line in sums.lines() {
        let (digest, file) = line.split_once("  ").unwrap();
        assert_eq!(format!("{:x}", Sha256::digest(std::fs::read(set().join(file)).unwrap())), digest, "{file}");
    }
    let mut worst = 0f64;
    let names = cases();
    assert_eq!(names.len(), 2);
    for name in names {
        let (_, mut s) = load_case(&name);
        let info = s.info();
        assert_eq!(info["runtime_api"], API_12, "{name}");
        assert_eq!(info["manifest_format"], "tfp-model-v5", "{name}");
        assert!(info["supported_runtime_apis"].as_array().unwrap().contains(&json!(API_12)));
        let gap = check_answers(&name, &mut s);
        println!("{name:26} largest relative gap {gap:.2e}");
        worst = worst.max(gap);
    }
    eprintln!("tfp-runtime-0.12 linear-base conformance: worst relative gap {worst:e} (tolerance {TOL:e})");
}

#[test]
fn the_set_covers_the_linear_base() {
    let mut columns = std::collections::BTreeSet::new();
    let mut folded = 0;
    for name in cases() {
        let (h, _) = parts(&std::fs::read(set().join(&name).join("model.tfpb")).unwrap());
        let m = &h["manifest"];
        assert_eq!(m["task"], "regression", "{name}: the base on another task");
        assert_eq!(m["linear_base"]["spec"], "tfp-linear-base/1", "{name}");
        assert!(m.get("rate_trees").is_none(), "{name}: the base beside rate trees");
        assert_eq!(h["arrays"]["rate.base.columns"]["dtype"], "i32", "{name}");
        columns.insert(m["linear_base"]["weights"].as_array().unwrap().len());
        folded += m.get("layer1").is_some() as usize;
        assert!(h["quantization"]["arrays"].as_array().unwrap().iter().all(|a| !a.as_str().unwrap().starts_with("rate.")),
                "{name}: a section array quantized");
    }
    assert_eq!(columns.into_iter().collect::<Vec<_>>(), [1, 2]);
    assert_eq!(folded, 1);
}

#[test]
fn request_errors_refuse_the_whole_request() {
    for name in cases() {
        let (_, mut s) = load_case(&name);
        let rows = read_json(&set().join(&name).join("rows.json"));
        for e in read_json(&set().join(&name).join("errors.json")).as_array().unwrap() {
            let res = s.predict_json(&serde_json::to_vec(&e["rows"]).unwrap(), None);
            let code = e["error"].as_str().unwrap();
            match res {
                Ok(_) => panic!("{name} {}: accepted", e["id"]),
                Err(err) if code.chars().all(|c| c.is_ascii_uppercase() || c == '_') => {
                    assert!(err.0.contains(code), "{name} {}: {}", e["id"], err.0)
                }
                Err(_) => {}
            }
            s.predict_json(&serde_json::to_vec(&rows).unwrap(), None).unwrap();
        }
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
            let api = h2["manifest"]["serving"]["runtime_api"].as_str().unwrap_or(API_12).to_string();
            let b = rebuild(h2, &data);
            assert!(Session::load(&b, &receipt(&b, &api)).is_err(), "{name}: accepted mutation {}", m["id"]);
            n += 1;
        }
        let b = rebuild(h.clone(), &data);
        Session::load(&b, &receipt(&b, API_12)).unwrap();
        // the receipt names the file's own API; a legacy receipt is not a way around the contract
        for other in ["tfp-runtime-0.7", "tfp-runtime-0.8", API, API_10, API_11] {
            assert!(Session::load(&bytes, &receipt(&bytes, other)).is_err(), "{name}: {other} receipt");
        }
    }
    assert!(n >= 80, "{n} mutations");
}

/// The linear base is valid only under tfp-runtime-0.12: each case relabelled 0.11 (or 0.10, 0.9) is refused at load
/// with the reason; so is the same file with the manifest entry dropped and only the array left, under each of them
/// (what a projection that drops unknown manifest keys writes: answered, it would return the target minus the base).
#[test]
fn the_linear_base_needs_runtime_012() {
    for name in cases() {
        let (bytes, _) = load_case(&name);
        for api in [API, API_10, API_11] {
            let (mut h, data) = parts(&bytes);
            h["manifest"]["serving"]["runtime_api"] = json!(api);
            let b = rebuild(h.clone(), &data);
            let e = Session::load(&b, &receipt(&b, api)).err().unwrap_or_else(|| panic!("{name}: read under {api}"));
            assert_eq!(e.0, NEEDS_12, "{name} under {api}");
            // a 0.12 receipt is not a way around the file's own label
            assert!(Session::load(&b, &receipt(&b, API_12)).is_err(), "{name}: {api} file under a 0.12 receipt");
            h["manifest"].as_object_mut().unwrap().remove("linear_base");
            let b = rebuild(h, &data);
            let e = Session::load(&b, &receipt(&b, api)).err().unwrap_or_else(|| panic!("{name}: the array read under {api}"));
            assert_eq!(e.0, NEEDS_12, "{name}: the array alone under {api}");
        }
    }
}

/// The same file without its serving object is a legacy tool file: it loads under a 0.4 receipt and answers exactly
/// as the contract reader does (sections included).
#[test]
fn files_without_a_contract_read_as_tool_files() {
    for name in cases() {
        let (bytes, mut s) = load_case(&name);
        let (mut h, data) = parts(&bytes);
        h["manifest"].as_object_mut().unwrap().remove("serving");
        let b = rebuild(h, &data);
        for api in [API, API_10, API_11, API_12] {
            assert!(Session::load(&b, &receipt(&b, api)).is_err(), "{name}: {api} receipt without a contract");
        }
        let mut legacy = Session::load(&b, &receipt(&b, "tfp-runtime-0.4")).unwrap_or_else(|e| panic!("{name}: {}", e.0));
        let input = serde_json::to_vec(&read_json(&set().join(&name).join("rows.json"))).unwrap();
        let (a, b) = (answer(s.predict_json(&input, None).unwrap()), answer(legacy.predict_json(&input, None).unwrap()));
        let probe = |v: &J, key: &str| -> Vec<J> {
            v["predictions"].as_array().unwrap().iter().map(|r| r.get(key).cloned().unwrap_or(J::Null)).collect()
        };
        for key in ["probabilities", "mean", "median", "q9", "range80"] {
            assert_eq!(probe(&a, key), probe(&b, key), "{name} {key}");
        }
    }
}

/// tfp-runtime-0.12 reads every tfp-runtime-0.11 file and every tfp-serving/4 file: each case of tfp-sections-011/
/// (rate trees, pattern sections) and of tfp-serving-4/ (0.9 and 0.10, no sections) relabelled 0.12 answers exactly as
/// under its own API (only the runtime_api in the answer and its echoed contract differs).
#[test]
fn runtime_012_reads_every_011_and_serving4_file_the_same() {
    let mut n = [0, 0];
    for (k, root) in [sections011(), serving4()].into_iter().enumerate() {
        let index = read_json(&root.join("index.json"));
        for c in index["cases"].as_array().unwrap() {
            let name = c["name"].as_str().unwrap();
            let own = c["runtime_api"].as_str().unwrap();
            let bytes = std::fs::read(root.join(name).join("model.tfpb")).unwrap();
            let mut s = Session::load(&bytes, &receipt(&bytes, own)).unwrap_or_else(|e| panic!("{name}: {}", e.0));
            // the unchanged file names its own API: a 0.12 receipt does not read it
            assert!(Session::load(&bytes, &receipt(&bytes, API_12)).is_err(), "{name}: a 0.12 receipt on a {own} file");
            let (mut h, data) = parts(&bytes);
            h["manifest"]["serving"]["runtime_api"] = json!(API_12);
            let b = rebuild(h, &data);
            let mut t = Session::load(&b, &receipt(&b, API_12)).unwrap_or_else(|e| panic!("{name}: {}", e.0));
            assert_eq!(t.info()["runtime_api"], API_12);
            let input = serde_json::to_vec(&read_json(&root.join(name).join("rows.json"))).unwrap();
            let (mut a, mut z) = (answer(s.predict_json(&input, None).unwrap()), answer(t.predict_json(&input, None).unwrap()));
            assert_eq!((a["runtime_api"].take(), z["runtime_api"].take()), (json!(own), json!(API_12)), "{name}");
            let (sa, sz) = (a["serving_contract"].take(), z["serving_contract"].take());
            assert_eq!((&sa["runtime_api"], &sz["runtime_api"]), (&json!(own), &json!(API_12)), "{name}");
            assert_eq!(a, z, "{name}");
            n[k] += 1;
        }
    }
    assert_eq!(n, [6, 16]);
}

/// The session's columns as text cells of the fixture's CSV (a blank cell is null), as JSON rows.
fn csv_rows(text: &str) -> J {
    let mut lines = text.lines();
    let header: Vec<&str> = lines.next().unwrap().split(',').collect();
    J::Array(lines.map(|l| {
        let cells: Vec<&str> = l.split(',').collect();
        assert_eq!(cells.len(), header.len(), "a plain CSV: {l}");
        J::Object(header.iter().zip(cells).map(|(h, c)| (h.to_string(), if c.is_empty() { J::Null } else { json!(c) })).collect())
    }).collect())
}

/// The tool's linear-base fixture through the session (the files as the tool writes them: no serving object, a
/// tfp-runtime-0.4 receipt), f32 and 8-bit: each row's base equals the reference reader's bit for bit, the session's
/// answers equal the native reader's with that base bit for bit (mean, median, the nine quantiles, range80, both
/// points), and they stay within 1e-5 of the reference reader's answers.
#[test]
fn linear_base_matches_the_tool_fixture() {
    let doc = tool_fixture("linear_base.json");
    assert_eq!(doc["format"], "tfp-linear-base-fixture-v1");
    let cases = doc["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 2);
    let floats = |v: &J| -> Vec<f64> { v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect() };
    let bits = |v: &[f64]| -> Vec<u64> { v.iter().map(|x| x.to_bits()).collect() };
    let mut worst = 0f64;
    for c in cases {
        let name = c["name"].as_str().unwrap();
        let text = c["csv"].as_str().unwrap();
        let rows = csv_rows(text);
        let n = rows.as_array().unwrap().len();
        assert_eq!(n as u64, c["n_rows"].as_u64().unwrap(), "{name}");
        let input = serde_json::to_vec(&rows).unwrap();
        let want_base = floats(&c["base_outputs"]);
        for (key, reference) in [("f32_hex", "f32"), ("int8_hex", "int8_unpacked")] {
            let at = format!("{name} {key}");
            let b = unhex(c[key].as_str().unwrap());
            let mut s = Session::load(&b, &receipt(&b, "tfp-runtime-0.4")).unwrap_or_else(|e| panic!("{at}: {}", e.0));
            for api in [API, API_10, API_11, API_12] {
                assert!(Session::load(&b, &receipt(&b, api)).is_err(), "{at}: {api} receipt without a contract");
            }
            // the native reader the session wraps, in the session's mode, on the same cells
            let m = Model::from_bytes(&b, Mode::Int8Resident).unwrap();
            let records = tfp_rt::csv::records(text);
            let base = m.base_outputs(&records, Threads::One).unwrap().expect("a linear-base file");
            assert_eq!(bits(&base), bits(&want_base), "{at}: the base differs from the reference reader's");
            let o = m.answer_base(m.logits(&records, Threads::One), None, None, None, None, Some(want_base.clone())).unwrap();
            assert!(m.answer(m.logits(&records, Threads::One), None).is_err(), "{at}: answered without the base");
            let out = answer(s.predict_json(&input, None).unwrap_or_else(|e| panic!("{at}: {}", e.0)));
            let got = out["predictions"].as_array().unwrap();
            assert_eq!(got.len(), n, "{at}");
            let r = &c["answers"][reference];
            for (i, row) in got.iter().enumerate() {
                let at = format!("{at} row {i}");
                assert_eq!(row["mean"].as_f64().unwrap().to_bits(), o.mean[i].to_bits(), "{at} mean");
                assert_eq!(row["median"].as_f64().unwrap().to_bits(), o.median[i].to_bits(), "{at} median");
                assert_eq!(bits(&floats(&row["q9"])), bits(&o.q9[9 * i..9 * i + 9]), "{at} q9");
                assert_eq!(bits(&floats(&row["range80"])), bits(&o.range80[2 * i..2 * i + 2]), "{at} range80");
                worst = worst.max(close(&format!("{at} mean"), &row["mean"], &r["mean"][i]));
                worst = worst.max(close(&format!("{at} median"), &row["median"], &r["median"][i]));
                worst = worst.max(close_list(&format!("{at} q9"), &row["q9"], &r["q9"][i]));
                worst = worst.max(close_list(&format!("{at} range80"), &row["range80"], &r["range80"][i]));
            }
            for (point, want) in [(Point::Mean, &o.mean), (Point::Median, &o.median)] {
                let a = answer(s.predict_json(&input, Some(point)).unwrap());
                for i in 0..n {
                    assert_eq!(a["predictions"][i]["prediction"].as_f64().unwrap().to_bits(), want[i].to_bits(), "{at} row {i} point");
                }
            }
            // the same answer by column packets and a fork; a request whose base is not finite is refused whole
            let columns = s.info()["columns"].clone();
            assert_eq!(out, answer(s.predict_columns(&packet(&rows, &columns), None).unwrap()), "{at}: columns");
            assert_eq!(out, answer(s.fork().predict_json(&input, None).unwrap()), "{at}: fork");
            // (a column whose weight is above 1 can overflow the sum; the folded file's one weight is -1/3)
            let lb = m.base.as_ref().unwrap();
            if let Some(j) = lb.weights.iter().position(|w| w.abs() > 1.0) {
                let mut huge = rows.clone();
                huge[0][lb.names[j].as_str()] = json!("1e308");
                assert!(s.predict_json(&serde_json::to_vec(&huge).unwrap(), None).is_err(), "{at}: a nonfinite base answered");
                assert_eq!(out, answer(s.predict_json(&input, None).unwrap()), "{at}: after a refused request");
            } else {
                assert_eq!(name, "lb_regression_fold");
            }
        }
    }
    eprintln!("linear-base fixture through the session: worst relative gap {worst:e} (tolerance {TOL:e})");
}

/// Every damaged file of the tool's linear_base_refused.json is refused at load, under every receipt.
#[test]
fn damaged_linear_base_files_are_refused() {
    let doc = tool_fixture("linear_base_refused.json");
    let files = doc["refused"].as_array().unwrap();
    assert_eq!(files.len(), 20);
    for f in files {
        let b = unhex(f["f32_hex"].as_str().unwrap());
        for api in ["tfp-runtime-0.4", API, API_10, API_11, API_12] {
            if f["name"] == "spec" && api == "tfp-runtime-0.4" {
                // Historical 0.12 fixture used "tfp-linear-base/2" as an unknown spec; 0.15 defines tfp-linear-base/2
                // (still strictly refused under serving APIs 0.6..0.12 below).
                continue;
            }
            assert!(Session::load(&b, &receipt(&b, api)).is_err(), "{}: loaded under {api} ({})", f["name"], f["why"]);
        }
    }
}

/// Under its own label too, a file is never answered without the base: the array without the manifest entry, and
/// the entry without the array, are refused under tfp-runtime-0.12 and as a tool file.
#[test]
fn a_linear_base_file_is_never_answered_without_the_base() {
    for name in cases() {
        let (bytes, _) = load_case(&name);
        let (h, data) = parts(&bytes);
        let mut dropped = h.clone();
        dropped["manifest"].as_object_mut().unwrap().remove("linear_base");
        let b = rebuild(dropped.clone(), &data);
        assert!(Session::load(&b, &receipt(&b, API_12)).is_err(), "{name}: read under 0.12 without the section");
        dropped["manifest"].as_object_mut().unwrap().remove("serving");
        let b = rebuild(dropped, &data);
        assert!(Session::load(&b, &receipt(&b, "tfp-runtime-0.4")).is_err(), "{name}: a tool file without the section");
        let mut bare = h.clone();
        bare["arrays"].as_object_mut().unwrap().remove("rate.base.columns");
        let b = rebuild(bare, &data);
        assert!(Session::load(&b, &receipt(&b, API_12)).is_err(), "{name}: the section without its array");
    }
}
