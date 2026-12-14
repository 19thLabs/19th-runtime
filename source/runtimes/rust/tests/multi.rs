//! tfp-model-v3 (0.4.0): several networks in one file, their outputs averaged (summed in order in float32, divided by
//! the count in float32) before the temperature / softmax (classes) or the target scale, quantile sort and range80
//! (numbers). Parity with NumPy on the committed fixture runtimes/quant/fixtures/multi.json (written by
//! runtimes/quant/make_multi_fixture.py, text only, so it runs from the research repo too): binary and multiclass
//! with a temperature, regression with range80 (log1p target; three networks, point median), and (0.4.1, when the
//! default build writes two networks for every task type) ordinal, count, multi-label and ranking, each with two
//! networks, every discrete answer (label, grade, rank, group, positive labels, whole-number count ranges) the same.
//!
//! Bars as tests/tasks.rs: f32 and int8-unpacked within 1e-5 of NumPy (network outputs, probabilities; numbers within
//! 1e-5 relative in target units) with the same labels; int8-computed within 1e-3 of ref_int8.py. Also: the f32
//! outputs are the float32 mean of the per-network outputs NumPy computed one network at a time, and damaged v3 files
//! are refused (v2 with a networks key, a count that disagrees with the arrays, a network that repeats the encoder).

use serde_json::{json, Value as J};
use std::path::PathBuf;
use tfp_rt::{csv, Mode, Model, Output, Task, Threads};

fn multi() -> J {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).parent().unwrap().join("quant/fixtures/multi.json");
    let t = std::fs::read_to_string(&p)
        .unwrap_or_else(|_| panic!("{} missing: run python3.13 runtimes/quant/make_multi_fixture.py", p.display()));
    serde_json::from_str(&t).unwrap()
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

fn flat(v: &J) -> Vec<f64> {
    fn rec(v: &J, o: &mut Vec<f64>) {
        match v {
            J::Array(a) => a.iter().for_each(|x| rec(x, o)),
            J::Number(n) => o.push(n.as_f64().unwrap()),
            _ => {}
        }
    }
    let mut out = vec![];
    rec(v, &mut out);
    out
}

fn texts(v: &J) -> Vec<Option<String>> {
    v.as_array().unwrap().iter().map(|x| x.as_str().map(String::from)).collect()
}

fn max_abs(a: &[f64], b: &[f64], rel: bool) -> f64 {
    assert_eq!(a.len(), b.len(), "length mismatch");
    a.iter().zip(b).map(|(x, y)| {
        assert!(x.is_finite() && y.is_finite(), "prediction/reference must be finite: {x} / {y}");
        (x - y).abs() / if rel { y.abs().max(1.0) } else { 1.0 }
    }).fold(0.0, f64::max)
}

/// (max |d logit|, max |d answer| (relative for target units), discrete answers the same); tests/tasks.rs's rule
fn compare(m: &Model, o: &Output, r: &J) -> (f64, f64, bool) {
    let z: Vec<f64> = o.logits.iter().map(|&x| x as f64).collect();
    let dz = max_abs(&z, &flat(&r["logits"]), false);
    let f32v = |v: &Vec<f32>| v.iter().map(|&x| x as f64).collect::<Vec<_>>();
    match m.task {
        Task::Ranking => {
            let d = max_abs(&o.score, &flat(&r["score"]), true).max(max_abs(&o.prediction, &flat(&r["score"]), true));
            let rank: Vec<f64> = o.rank.iter().map(|&x| x as f64).collect();
            let same = rank == flat(&r["rank"]) && o.group == texts(&r["group"]);
            (dz, d, same)
        }
        Task::Multilabel => {
            let d = max_abs(&f32v(&o.probabilities), &flat(&r["probabilities"]), false);
            let pos: Vec<f64> = o.positive.iter().map(|&b| if b { 1.0 } else { 0.0 }).collect();
            (dz, d, pos == flat(&r["positive"]))
        }
        Task::Binary | Task::Multiclass | Task::Ordinal => {
            let cl = m.classes.as_ref().unwrap();
            let mut d = max_abs(&f32v(&o.probabilities), &flat(&r["probabilities"]), false);
            let labs: Vec<Option<String>> = o.label.iter().map(|&i| Some(cl[i].clone())).collect();
            let mut same = labs == texts(&r["label"]);
            if m.task == Task::Ordinal {
                d = d.max(max_abs(&o.expected_grade, &flat(&r["expected_grade"]), true));
                let g: Vec<Option<String>> = o.grade.iter().map(|&i| Some(cl[i].clone())).collect();
                same = same && g == texts(&r["grade"]);
            }
            (dz, d, same)
        }
        Task::MultiRegression => {
            let d = max_abs(&o.prediction, &flat(&r["prediction"]), true);
            (dz, d, true)
        }
        Task::Regression | Task::Count => {
            let mut d = max_abs(&o.mean, &flat(&r["mean"]), true)
                .max(max_abs(&o.median, &flat(&r["median"]), true))
                .max(max_abs(&o.q9, &flat(&r["q9"]), true))
                .max(max_abs(&o.prediction, &flat(&r["prediction"]), true))
                .max(max_abs(&o.range80, &flat(&r["range80"]), true));
            let mut same = true;
            if m.task == Task::Count {
                d = d.max(max_abs(&o.p_zero, &flat(&r["p_zero"]), false));
                same = o.range80 == flat(&r["range80"]);
            }
            (dz, d, same)
        }
    }
}

#[test]
fn multi_network_fixture_parity() {
    let doc = multi();
    assert_eq!(doc["format"], "tfp-multi-fixture-v1");
    let mut fails = vec![];
    let mut n = 0;
    let mut worst = [0f64; 3];
    let mut seen = std::collections::BTreeSet::new();
    let mut eight = std::collections::BTreeSet::new();
    for c in doc["cases"].as_array().unwrap() {
        let name = c["name"].as_str().unwrap();
        seen.insert(c["task"].as_str().unwrap().to_string());
        let nets = c["networks"].as_u64().unwrap() as usize;
        if nets == 8 {
            eight.insert(c["task"].as_str().unwrap().to_string());
        }
        let rows = csv::records(c["csv"].as_str().unwrap());
        assert_eq!(rows.rows.len() as u64, c["n_rows"].as_u64().unwrap(), "{name}: rows");
        let f32b = unhex(c["f32_hex"].as_str().unwrap());
        let i8b = unhex(c["int8_hex"].as_str().unwrap());
        for (k, (mode, bytes, key)) in [
            (Mode::F32, &f32b, "f32"),
            (Mode::Int8Unpacked, &i8b, "int8_unpacked"),
            (Mode::Int8Computed, &i8b, "int8_computed"),
        ].into_iter().enumerate() {
            let mut m = Model::from_bytes(bytes, mode).unwrap();
            assert_eq!(m.networks(), nets, "{name}/{key}: networks");
            if mode != Mode::F32 {
                // every network's matrices are int8 in the file (network i's prefixed net<i>.)
                let q = m.quantized();
                for i in 1..nets {
                    assert!(q.iter().any(|s| s.starts_with(&format!("net{i}."))), "{name}/{key}: network {i} not int8");
                }
            }
            let o = m.predict(&rows, Threads::All).unwrap();
            assert_eq!(o.logits, m.predict(&rows, Threads::One).unwrap().logits, "{name}/{key}: threads change the answers");
            let (dz, dn, same) = compare(&m, &o, &c["answers"][key]);
            let bar = if mode == Mode::Int8Computed { 1e-3 } else { 1e-5 };
            let mut ok = dz < bar && dn < bar && (same || mode == Mode::Int8Computed);
            if mode == Mode::F32 {
                // the averaging rule: the float32 mean of NumPy's per-network outputs
                let singles: Vec<Vec<f64>> = c["single_logits"].as_array().unwrap().iter().map(flat).collect();
                assert_eq!(singles.len(), nets);
                let mut mean: Vec<f32> = singles[0].iter().map(|&x| x as f32).collect();
                for s in &singles[1..] {
                    for (a, &v) in mean.iter_mut().zip(s) {
                        *a += v as f32;
                    }
                }
                let mean: Vec<f64> = mean.iter().map(|&a| (a / nets as f32) as f64).collect();
                let z: Vec<f64> = o.logits.iter().map(|&x| x as f64).collect();
                let dm = max_abs(&z, &mean, false);
                ok = ok && dm < 1e-5;
                println!("{name:<20} averaging rule: |Rust - float32 mean of NumPy's networks| {dm:.2e}");
            }
            m.set_exact_gelu(true);
            let (ez, en, esame) = compare(&m, &m.predict(&rows, Threads::One).unwrap(), &c["answers"][key]);
            let ok = ok && ez < bar && en < bar && (esame || mode == Mode::Int8Computed);
            worst[k] = worst[k].max(dz.max(ez));
            println!("{name:<20} {key:<14} networks {nets} rows {:>3}  |dz| {dz:.2e}  |d answer| {dn:.2e}  labels same \
                      {same}  exact-GELU |dz| {ez:.2e}  {}", o.n, if ok { "ok" } else { "FAIL" });
            if !ok {
                fails.push(format!("{name}/{key}: |dz| {dz:.2e} |d| {dn:.2e} same {same}"));
            }
            n += 1;
        }
    }
    println!("max |dz| vs NumPy: f32 {:.2e}  int8 unpacked {:.2e}  int8 computed (vs ref_int8.py) {:.2e}",
             worst[0], worst[1], worst[2]);
    assert_eq!(n, 33, "expected eleven models in three modes");
    // 0.4.2: the default build writes eight networks; binary, multiclass and regression have an eight-network case
    let want8: std::collections::BTreeSet<String> = ["binary", "multiclass", "regression"].iter().map(|s| s.to_string()).collect();
    assert_eq!(eight, want8, "multi.json must hold eight-network binary, multiclass and regression cases");
    let want: std::collections::BTreeSet<String> = ["binary", "multiclass", "regression", "ordinal", "count",
                                                     "multilabel", "ranking"].iter().map(|s| s.to_string()).collect();
    assert_eq!(seen, want, "multi.json must cover every task type");
    assert!(fails.is_empty(), "multi-network parity failures:\n{}", fails.join("\n"));
}

// ------------------------------------------------------------------------------------------------ damaged files
fn crc(data: &[u8]) -> u32 {
    let mut c = !0u32;
    for &b in data {
        c ^= b as u32;
        for _ in 0..8 {
            c = if c & 1 != 0 { (c >> 1) ^ 0xedb88320 } else { c >> 1 };
        }
    }
    !c
}

/// A .tfpb with its header changed by f (the data CRC recomputed), as tests/malformed.rs.
fn alter(bytes: &[u8], f: impl FnOnce(&mut J)) -> Vec<u8> {
    let hlen = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
    let doff = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
    let mut h: J = serde_json::from_slice(&bytes[16..16 + hlen]).unwrap();
    let data = bytes[doff..].to_vec();
    f(&mut h);
    h["data_crc32"] = json!(crc(&data));
    let hj = serde_json::to_vec(&h).unwrap();
    let off = (16 + hj.len()).div_ceil(64) * 64;
    let mut b = b"TFPB".to_vec();
    b.extend(1u32.to_le_bytes());
    b.extend((hj.len() as u32).to_le_bytes());
    b.extend((off as u32).to_le_bytes());
    b.extend(hj);
    b.resize(off, 0);
    b.extend(data);
    b
}

fn refused(bytes: &[u8], want: &str, what: &str) {
    for mode in [Mode::F32, Mode::Int8Unpacked, Mode::Int8Computed] {
        let r = std::panic::catch_unwind(|| Model::from_bytes(bytes, mode));
        assert!(r.is_ok(), "{what}: the loader panicked");
        match r.unwrap() {
            Ok(_) => panic!("{what}: accepted"),
            Err(e) => assert!(e.0.contains(want), "{what}: error {:?} does not say {want:?}", e.0),
        }
    }
}

#[test]
fn damaged_multi_network_files_are_refused() {
    let doc = multi();
    let c = &doc["cases"].as_array().unwrap()[0];
    let b = unhex(c["f32_hex"].as_str().unwrap());
    assert_eq!(Model::from_bytes(&b, Mode::F32).unwrap().networks(), 2);
    // the unaltered header round trip loads (the helper itself is sound)
    assert!(Model::from_bytes(&alter(&b, |_| {}), Mode::F32).is_ok());
    refused(&alter(&b, |h| h["manifest"]["format"] = json!("tfp-model-v2")),
            "networks needs format tfp-model-v3", "v2 with a networks key");
    refused(&alter(&b, |h| { h["manifest"].as_object_mut().unwrap().remove("networks"); }),
            "needs networks.count", "v3 without networks");
    refused(&alter(&b, |h| h["manifest"]["networks"]["count"] = json!(17)), "needs networks.count", "count 17");
    refused(&alter(&b, |h| h["manifest"]["networks"]["count"] = json!("2")), "needs networks.count", "count as text");
    refused(&alter(&b, |h| h["manifest"]["networks"]["count"] = json!(1)), "undeclared network", "count 1, two networks");
    refused(&alter(&b, |h| h["manifest"]["networks"]["count"] = json!(3)), "network 2", "count 3, two networks");
    // renamed entries (an entry pointing at another one's bytes is refused earlier, as overlapping ranges)
    let rename = |from: &'static str, to: &'static str| move |h: &mut J| {
        let a = h["arrays"].as_object_mut().unwrap().remove(from).unwrap();
        h["arrays"][to] = a;
    };
    refused(&alter(&b, rename("net1.head.bias", "net0.head.bias")), "undeclared network", "a net0. array");
    refused(&alter(&b, rename("net1.spline", "net1.knots")), "the file holds the encoder once",
            "network 1 repeats the encoder");
    refused(&alter(&b, rename("net1.head.bias", "net2.head.bias")), "undeclared network", "a net2. array, count 2");
    refused(&alter(&b, |h| { h["arrays"].as_object_mut().unwrap().remove("net1.head.weight"); }),
            "network 1", "network 1 without its head");
}
