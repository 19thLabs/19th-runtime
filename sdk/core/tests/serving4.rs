//! SDK 0.9.0 reads tfp-serving/4 / tfp-runtime-0.9 models (tool 0.8.0 factored networks, tfp-model-v5), and SDK 0.11.0
//! also tfp-serving/4 / tfp-runtime-0.10 (tool 0.10.0: embedding projections wider than 32): the shared conformance set
//! (packages/table-runtime/conformance/tfp-serving-4, every reader's test set): every task type, per-network layouts
//! with Kronecker layers, the periodic number encoding, folded v5 files, embedding columns and wide projections. Answers
//! within 1e-5 (relative to max(1, |reference|)) of the tool's reference reader through JSON rows, column packets,
//! answer arrays and a fork; discrete answers and diagnostics exact; every request error and every load mutation.
use serde_json::{json, Value as J};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use tfp_rt::Point;
use tfp_sdk::Session;

const TOL: f64 = 1e-5;
const API: &str = "tfp-runtime-0.9";
const API_10: &str = "tfp-runtime-0.10";

fn set() -> PathBuf {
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
    assert_eq!(index["schema"], "tfp-serving-4-conformance/1");
    index["cases"].as_array().unwrap().iter().map(|c| c["name"].as_str().unwrap().to_string()).collect()
}
/// The case's runtime API (its receipt's): 0.9 for tool 0.8.0 files, 0.10 for tool 0.10.0 files.
fn api_of(name: &str) -> String {
    let api = read_json(&set().join(name).join("bundle.json"))["runtime_api"].as_str().unwrap().to_string();
    assert!(api == API || api == API_10, "{name}: {api}");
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
    assert_eq!(names.len(), 16);   // 12 + v5_regression_logtail (tool 0.9.0) + 3 under 0.10 (tool 0.10.0)
    for name in names {
        let (_, mut s) = load_case(&name);
        let info = s.info();
        assert_eq!(info["runtime_api"], api_of(&name), "{name}");
        assert_eq!(info["manifest_format"], "tfp-model-v5", "{name}");
        assert_eq!(info["runtime_version"], "0.10.0");
        assert!(info["supported_runtime_apis"].as_array().unwrap().contains(&json!(API)));
        assert!(info["supported_runtime_apis"].as_array().unwrap().contains(&json!(API_10)));
        let gap = check_answers(&name, &mut s);
        println!("{name:24} largest relative gap {gap:.2e}");
        worst = worst.max(gap);
    }
    eprintln!("tfp-serving/4 conformance: worst relative gap {worst:e} (tolerance {TOL:e})");
}

#[test]
fn every_task_layout_and_container_is_covered() {
    let index = read_json(&set().join("index.json"));
    let c = index["cases"].as_array().unwrap();
    let tasks: std::collections::BTreeSet<&str> = c.iter().map(|c| c["task"].as_str().unwrap()).collect();
    for t in ["binary", "multiclass", "regression", "ordinal", "count", "multilabel", "ranking"] {
        assert!(tasks.contains(t), "{t}");
    }
    assert!(c.iter().any(|c| c["folded"] == true));
    assert!(c.iter().any(|c| c["vector_fields"].as_u64().unwrap() > 0));
    assert!(c.iter().any(|c| c["int8"] == false) && c.iter().any(|c| c["int8"] == true));
    assert!(c.iter().any(|c| c["pbld_networks"].as_u64().unwrap() > 0 && c["pbld_networks"] != c["networks"]));
    // tfp-runtime-0.10: files with no projection (width 0, raw and pair), with whole-length projections (wider than
    // 32), and without embedding columns
    let widths = |c: &J| -> Vec<u64> { c["projection_widths"].as_array().unwrap().iter().map(|w| w.as_u64().unwrap()).collect() };
    let not_32 = |c: &&J| widths(c).iter().any(|&w| w != 32);
    assert!(c.iter().filter(not_32).all(|c| c["runtime_api"] == API_10 && c["task"] == "multilabel"));
    assert!(c.iter().any(|c| widths(c).iter().any(|&w| w > 32)));
    assert!(c.iter().any(|c| !widths(c).is_empty() && widths(c).iter().all(|&w| w == 0)));
    assert!(c.iter().any(|c| c["runtime_api"] == API_10 && c["vector_fields"] == 0));
    assert!(c.iter().filter(|c| c["runtime_api"] == API).count() == 13);   // + v5_regression_logtail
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
            // the session recovers: the case's own rows still answer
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
            let api = h2["manifest"]["serving"]["runtime_api"].as_str().unwrap_or(API).to_string();
            let b = rebuild(h2, &data);
            assert!(Session::load(&b, &receipt(&b, &api)).is_err(), "{name}: accepted mutation {}", m["id"]);
            n += 1;
        }
        // the unmutated rebuild still loads (the mutations, not the rebuild, are refused)
        let api = api_of(&name);
        let b = rebuild(h.clone(), &data);
        Session::load(&b, &receipt(&b, &api)).unwrap();
        // a serving/4 file under another receipt is refused, 0.9 and 0.10 included: the receipt names the file's own
        // API; a legacy receipt is not a way around the contract
        let other_v4 = if api == API { API_10 } else { API };
        for other in ["tfp-runtime-0.7", "tfp-runtime-0.8", other_v4] {
            assert!(Session::load(&bytes, &receipt(&bytes, other)).is_err(), "{name}: {other} receipt");
        }
    }
    assert!(n >= 300, "{n} mutations");
}

/// The same v5 file without its serving object is a legacy tool file: it loads under a 0.4 receipt and answers
/// exactly as the contract reader does.
#[test]
fn v5_files_without_a_contract_read_as_tool_files() {
    for name in cases() {
        let (bytes, mut s) = load_case(&name);
        let (mut h, data) = parts(&bytes);
        h["manifest"].as_object_mut().unwrap().remove("serving");
        let b = rebuild(h, &data);
        for api in [API, API_10] {
            assert!(Session::load(&b, &receipt(&b, api)).is_err(), "{name}: {api} receipt without a contract");
        }
        let mut legacy = Session::load(&b, &receipt(&b, "tfp-runtime-0.4")).unwrap_or_else(|e| panic!("{name}: {}", e.0));
        assert_eq!(legacy.info()["runtime_api"], "tfp-runtime-0.4");
        let rows = read_json(&set().join(&name).join("rows.json"));
        let input = serde_json::to_vec(&rows).unwrap();
        let (a, b) = (answer(s.predict_json(&input, None).unwrap()), answer(legacy.predict_json(&input, None).unwrap()));
        let probe = |v: &J, key: &str| -> Vec<J> {
            v["predictions"].as_array().unwrap().iter().map(|r| r.get(key).cloned().unwrap_or(J::Null)).collect()
        };
        for key in ["probabilities", "score", "mean", "q9"] {
            assert_eq!(probe(&a, key), probe(&b, key), "{name} {key}");
        }
    }
}

/// tfp-runtime-0.10 reads every serving/4 file: each 0.9 case relabelled 0.10 loads under a 0.10 receipt and answers
/// exactly as under 0.9 (only the runtime_api in the answer and its echoed contract differs).
#[test]
fn runtime_010_reads_every_09_file_the_same() {
    for name in cases().into_iter().filter(|n| api_of(n) == API) {
        let (bytes, mut s) = load_case(&name);
        let (mut h, data) = parts(&bytes);
        h["manifest"]["serving"]["runtime_api"] = json!(API_10);
        let b = rebuild(h, &data);
        let mut t = Session::load(&b, &receipt(&b, API_10)).unwrap_or_else(|e| panic!("{name}: {}", e.0));
        assert_eq!(t.info()["runtime_api"], API_10);
        let input = serde_json::to_vec(&read_json(&set().join(&name).join("rows.json"))).unwrap();
        let (mut a, mut c) = (answer(s.predict_json(&input, None).unwrap()), answer(t.predict_json(&input, None).unwrap()));
        assert_eq!((a["runtime_api"].take(), c["runtime_api"].take()), (json!(API), json!(API_10)), "{name}");
        let (sa, sc) = (a["serving_contract"].take(), c["serving_contract"].take());
        assert_eq!((&sa["runtime_api"], &sc["runtime_api"]), (&json!(API), &json!(API_10)), "{name}");
        assert_eq!(a, c, "{name}");
    }
}

/// A projection wider than 32, or none (projection_width 0), is valid only under tfp-runtime-0.10: those cases
/// relabelled 0.9 are refused at load under their own (0.9) receipt, with the reason.
#[test]
fn wide_projections_need_runtime_010() {
    let index = read_json(&set().join("index.json"));
    let wide: Vec<String> = index["cases"].as_array().unwrap().iter()
        .filter(|c| c["projection_widths"].as_array().unwrap().iter().any(|w| w.as_u64().unwrap() != 32))
        .map(|c| c["name"].as_str().unwrap().to_string()).collect();
    assert_eq!(wide.len(), 2);
    for name in wide {
        let (bytes, _) = load_case(&name);
        let (mut h, data) = parts(&bytes);
        h["manifest"]["serving"]["runtime_api"] = json!(API);
        let b = rebuild(h, &data);
        let e = Session::load(&b, &receipt(&b, API)).err().unwrap_or_else(|| panic!("{name}: read under 0.9"));
        assert!(e.0.contains("tfp-runtime-0.10"), "{name}: {}", e.0);
    }
}
