//! tfp-model-v5 (0.8.0): per-network layouts (Kronecker-factored hidden layers, the periodic number encoding PBLD),
//! and a v5 file without the encoding folded (`layer1`). Parity with NumPy on the committed fixture
//! runtimes/quant/fixtures/v5.json (written by runtimes/quant/make_v5_fixture.py): thirteen models, every task type,
//! mixed layouts (some networks with the encoding, some without), Kronecker rank 1 and 2, a coded-only table, plain
//! dense v5, two folded v5 files and (0.9.0) two files whose encoding reads log-tail inputs (tfp-pbld-v2). The
//! encoding's input squash alone (net::pbld_squash) matches predict.pbld_squash to float32 on the fixture's table.
//!
//! Bars as tests/multi.rs: f32 and int8-unpacked within 1e-5 of NumPy (network outputs, probabilities; numbers within
//! 1e-5 relative in target units) with the same discrete answers; int8-computed within 1e-3 of ref_int8.py. Also:
//! every network's own outputs within 1e-5 of NumPy's (`single_logits`), the f32 outputs are their float32 mean, the
//! tfp-json-v1 exports answer as the .tfpb files, an f32 file asked for an int8 mode answers exactly as the int8 file,
//! and damaged v5 files are refused.

use serde_json::{json, Value as J};
use std::path::PathBuf;
use tfp_rt::{csv, Mode, Model, Output, Task, Threads};

fn fixture() -> J {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).parent().unwrap().join("quant/fixtures/v5.json");
    let t = std::fs::read_to_string(&p)
        .unwrap_or_else(|_| panic!("{} missing: run python3.13 runtimes/quant/make_v5_fixture.py", p.display()));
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

/// (max |d logit|, max |d answer| (relative for target units), discrete answers the same); tests/multi.rs's rule
fn compare(m: &Model, o: &Output, r: &J) -> (f64, f64, bool) {
    let z: Vec<f64> = o.logits.iter().map(|&x| x as f64).collect();
    let dz = max_abs(&z, &flat(&r["logits"]), false);
    let f32v = |v: &Vec<f32>| v.iter().map(|&x| x as f64).collect::<Vec<_>>();
    match m.task {
        Task::Ranking => {
            let d = max_abs(&o.score, &flat(&r["score"]), true).max(max_abs(&o.prediction, &flat(&r["score"]), true));
            let rank: Vec<f64> = o.rank.iter().map(|&x| x as f64).collect();
            (dz, d, rank == flat(&r["rank"]) && o.group == texts(&r["group"]))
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

/// Each network's own outputs on the rows (Net::forward on the prepared rows, one network at a time).
fn per_network(m: &Model, rows: &tfp_rt::Records) -> Vec<Vec<f64>> {
    let plan = m.plan(&rows.header);
    let n = rows.rows.len();
    let w = m.prep.width;
    let mut ps = m.prep.scratch();
    let mut x = vec![0f32; n * w];
    for r in 0..n {
        m.prep.try_row(&plan, rows, r, &mut ps, &mut x[r * w..(r + 1) * w]).unwrap();
    }
    std::iter::once(&m.net).chain(m.more_nets.iter()).map(|net| {
        let mut s = net.scratch(n);
        let mut out = vec![0f32; n * net.n_out];
        net.forward(&x, w, n, &mut s, &mut out);
        out.iter().map(|&v| v as f64).collect()
    }).collect()
}

#[test]
fn v5_fixture_parity() {
    let doc = fixture();
    assert_eq!(doc["format"], "tfp-v5-fixture-v1");
    let mut fails = vec![];
    let mut n = 0;
    let mut worst = [0f64; 3];
    let (mut seen, mut kinds) = (std::collections::BTreeSet::new(), std::collections::BTreeSet::new());
    for c in doc["cases"].as_array().unwrap() {
        let name = c["name"].as_str().unwrap();
        seen.insert(c["task"].as_str().unwrap().to_string());
        for lay in c["layouts"].as_array().unwrap() {
            for k in lay["layers"].as_array().unwrap() {
                kinds.insert(k.as_str().unwrap().to_string());
            }
            if lay["pbld"] == json!(true) {
                kinds.insert("pbld".into());
            }
        }
        let nets = c["networks"].as_u64().unwrap() as usize;
        let rows = csv::records(c["csv"].as_str().unwrap());
        assert_eq!(rows.rows.len() as u64, c["n_rows"].as_u64().unwrap(), "{name}: rows");
        let f32b = unhex(c["f32_hex"].as_str().unwrap());
        let i8b = unhex(c["int8_hex"].as_str().unwrap());
        let jf32 = serde_json::to_vec(&c["json_f32"]).unwrap();
        let ji8 = serde_json::to_vec(&c["json_int8_unpacked"]).unwrap();
        let singles: Vec<Vec<f64>> = c["single_logits"].as_array().unwrap().iter().map(flat).collect();
        assert_eq!(singles.len(), nets, "{name}: single_logits");
        for (k, (mode, bytes, key, what)) in [
            (Mode::F32, &f32b, "f32", "tfpb f32"),
            (Mode::Int8Unpacked, &i8b, "int8_unpacked", "tfpb int8 unpacked"),
            (Mode::Int8Computed, &i8b, "int8_computed", "tfpb int8 computed"),
            (Mode::F32, &jf32, "f32", "json f32"),
            (Mode::F32, &ji8, "int8_unpacked", "json int8 unpacked"),
        ].into_iter().enumerate() {
            let mut m = Model::from_bytes(bytes, mode).unwrap_or_else(|e| panic!("{name}/{what}: {}", e.0));
            assert_eq!(m.networks(), nets, "{name}/{what}: networks");
            assert_eq!(m.net.folded, name.ends_with("_fold"), "{name}/{what}: folded");
            if k == 1 || k == 2 {
                // every Kronecker factor of the int8 file is int8 (network i's prefixed net<i>.)
                let q = m.quantized();
                for (i, lay) in c["layouts"].as_array().unwrap().iter().enumerate() {
                    for (j, kind) in lay["layers"].as_array().unwrap().iter().enumerate() {
                        if kind == "kron" {
                            let pre = if i > 0 { format!("net{i}.") } else { String::new() };
                            for f in ["kron_a", "kron_b"] {
                                let want = format!("{pre}hidden{j}.{f}");
                                assert!(q.contains(&want), "{name}/{what}: {want} not int8");
                            }
                        }
                    }
                }
            }
            let o = m.predict(&rows, Threads::All).unwrap();
            assert_eq!(o.logits, m.predict(&rows, Threads::One).unwrap().logits, "{name}/{what}: threads change the answers");
            let (dz, dn, same) = compare(&m, &o, &c["answers"][key]);
            let bar = if mode == Mode::Int8Computed { 1e-3 } else { 1e-5 };
            let mut ok = dz < bar && dn < bar && (same || mode == Mode::Int8Computed);
            if k == 0 || k == 3 {
                // every network's own outputs (NumPy one network at a time), and the averaging rule
                let mine = per_network(&m, &rows);
                let dsingle = mine.iter().zip(&singles).map(|(a, b)| max_abs(a, b, false)).fold(0.0, f64::max);
                let mut mean: Vec<f32> = singles[0].iter().map(|&x| x as f32).collect();
                for s in &singles[1..] {
                    for (a, &v) in mean.iter_mut().zip(s) {
                        *a += v as f32;
                    }
                }
                let mean: Vec<f64> = mean.iter().map(|&a| (a / nets as f32) as f64).collect();
                let z: Vec<f64> = o.logits.iter().map(|&x| x as f64).collect();
                let dm = max_abs(&z, &mean, false);
                ok = ok && dsingle < 1e-5 && dm < 1e-5;
                println!("{name:<22} {what:<20} each network vs NumPy {dsingle:.2e}  |Rust - float32 mean of NumPy's networks| {dm:.2e}");
            }
            m.set_exact_gelu(true);
            let (ez, en, esame) = compare(&m, &m.predict(&rows, Threads::One).unwrap(), &c["answers"][key]);
            let ok = ok && ez < bar && en < bar && (esame || mode == Mode::Int8Computed);
            worst[k.min(2)] = worst[k.min(2)].max(dz.max(ez));
            println!("{name:<22} {what:<20} networks {nets} rows {:>3}  |dz| {dz:.2e}  |d answer| {dn:.2e}  labels same \
                      {same}  exact-GELU |dz| {ez:.2e}  {}", o.n, if ok { "ok" } else { "FAIL" });
            if !ok {
                fails.push(format!("{name}/{what}: |dz| {dz:.2e} |d| {dn:.2e} same {same}"));
            }
            n += 1;
        }
        // an f32 file asked for an int8 mode is quantised at load as the .tfpb exporter --int8 does: the int8 file's answers exactly
        for mode in [Mode::Int8Unpacked, Mode::Int8Computed] {
            let a = Model::from_bytes(&f32b, mode).unwrap().predict(&rows, Threads::One).unwrap().logits;
            let b = Model::from_bytes(&i8b, mode).unwrap().predict(&rows, Threads::One).unwrap().logits;
            if a != b {
                fails.push(format!("{name}: f32 file in {} differs from the int8 file", mode.name()));
            }
        }
    }
    println!("max |dz| vs NumPy: f32 {:.2e}  int8 unpacked {:.2e}  int8 computed (vs ref_int8.py) {:.2e}",
             worst[0], worst[1], worst[2]);
    assert_eq!(n, 65, "expected thirteen models, five ways");
    let want: std::collections::BTreeSet<String> = ["binary", "multiclass", "regression", "ordinal", "count",
                                                     "multilabel", "ranking"].iter().map(|s| s.to_string()).collect();
    assert_eq!(seen, want, "v5.json must cover every task type");
    let want: std::collections::BTreeSet<String> = ["dense", "kron", "pbld"].iter().map(|s| s.to_string()).collect();
    assert_eq!(kinds, want, "v5.json must hold dense and Kronecker layers and the periodic encoding");
    assert!(fails.is_empty(), "v5 parity failures:\n{}", fails.join("\n"));
}

// ------------------------------------------------------------------------------------------------ damaged files
/// 0.9.0: the encoding's input squash on its own, both specs, against predict.pbld_squash (v5.json pbld_squash):
/// float32-rounded values within 1e-6 (in practice identical).
#[test]
fn pbld_squash_matches_numpy() {
    let doc = fixture();
    let sq = &doc["pbld_squash"];
    let clip = sq["clip"].as_f64().unwrap();
    let u = flat(&sq["u"]);
    assert!(u.len() > 40);
    for (key, log_tails) in [("v1", false), ("v2", true)] {
        let want = flat(&sq[key]);
        assert_eq!(want.len(), u.len());
        let mut worst = 0f64;
        for (x, w) in u.iter().zip(&want) {
            let v = tfp_rt::net::pbld_squash(*x, clip, log_tails) as f32;
            worst = worst.max((v as f64 - w).abs());
        }
        println!("pbld_squash {key}: {} values, max |d| vs NumPy {worst:.2e}", u.len());
        assert!(worst <= 1e-6, "pbld_squash {key}: max |d| {worst:.2e}");
    }
}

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

/// A .tfpb with its header changed by f (the data CRC recomputed), as tests/multi.rs.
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

fn case<'a>(doc: &'a J, name: &str) -> &'a J {
    doc["cases"].as_array().unwrap().iter().find(|c| c["name"] == name).unwrap()
}

#[test]
fn damaged_v5_files_are_refused() {
    let doc = fixture();
    let rename = |from: &'static str, to: &'static str| move |h: &mut J| {
        let a = h["arrays"].as_object_mut().unwrap().remove(from).unwrap();
        h["arrays"][to] = a;
    };
    for hex in ["f32_hex", "int8_hex"] {
        let fact = unhex(case(&doc, "v5_ordinal_fact2")[hex].as_str().unwrap());
        let r2 = unhex(case(&doc, "v5_multiclass_r2")[hex].as_str().unwrap());
        let mid = unhex(case(&doc, "v5_count_mid2")[hex].as_str().unwrap());
        let fold = unhex(case(&doc, "v5_multiclass_r2_fold")[hex].as_str().unwrap());
        for b in [&fact, &r2, &mid, &fold] {
            assert!(Model::from_bytes(&alter(b, |_| {}), Mode::F32).is_ok(), "the unaltered round trip loads");
        }
        refused(&alter(&fact, |h| h["manifest"]["networks"]["nets"][0]["layers"][0] = json!("kron")),
                "the first layer dense", "a kron first layer");
        refused(&alter(&fact, |h| h["manifest"]["networks"]["nets"][1]["layers"] = json!(["dense", "kron"])),
                "one kind per hidden layer", "a layout of the wrong depth");
        refused(&alter(&fact, |h| h["manifest"]["networks"]["nets"][1]["layers"][1] = json!("lowrank")),
                "one kind per hidden layer", "an unknown layer kind");
        refused(&alter(&fact, |h| h["manifest"]["networks"]["nets"][1]["pbld"] = json!(1)),
                "invalid network layout", "pbld not a boolean");
        refused(&alter(&fact, |h| { h["manifest"]["networks"]["nets"].as_array_mut().unwrap().pop(); }),
                "one layout per network", "one layout fewer than networks");
        refused(&alter(&fact, |h| { h["manifest"]["networks"].as_object_mut().unwrap().remove("nets"); }),
                "one layout per network", "v5 without networks.nets");
        refused(&alter(&fact, |h| { h["manifest"].as_object_mut().unwrap().remove("pbld"); }),
                "invalid pbld block", "a network using the encoding without the block");
        refused(&alter(&fact, |h| h["manifest"]["pbld"]["spec"] = json!("tfp-pbld-v9")), "invalid pbld block", "pbld spec");
        refused(&alter(&fact, |h| h["manifest"]["pbld"]["outputs"] = json!(4)), "pbld arrays disagree", "pbld outputs 4");
        refused(&alter(&fact, |h| h["manifest"]["pbld"]["clip"] = json!(0)), "invalid pbld block", "pbld clip 0");
        refused(&alter(&r2, |h| h["manifest"]["pbld"] = json!({"spec": "tfp-pbld-v1", "frequencies": 16, "outputs": 3, "clip": 3.0})),
                "a pbld block with no network using it", "an unused pbld block");
        refused(&alter(&r2, |h| h["manifest"]["networks"]["nets"][1]["pbld"] = json!(true)),
                "invalid pbld block", "a network using the encoding, no block");
        refused(&alter(&fact, |h| h["manifest"]["format"] = json!("tfp-model-v3")),
                "per-network layouts need format tfp-model-v5", "v3 with layouts");
        refused(&alter(&fact, rename("net1.hidden1.kron_a", "net1.hidden1.weight")),
                if hex == "f32_hex" { "invalid v5 model array inventory" } else { "one f32 scale per row" },
                "a dense weight where the layout says kron");
        refused(&alter(&fact, |h| { h["arrays"].as_object_mut().unwrap().remove("net1.hidden2.kron_b"); }),
                "invalid v5 model array inventory", "a missing Kronecker factor");
        refused(&alter(&fact, |h| { h["arrays"].as_object_mut().unwrap().remove("net1.pbld.w2"); }),
                "invalid v5 model array inventory", "a missing encoding array");
        refused(&alter(&mid, rename("net1.pbld.w1", "pbld.w1")), "invalid v5 model array inventory",
                "network 0 holds an encoding it does not use");
        refused(&alter(&fact, rename("net1.pbld.w1", "net1.pbld.centre")), "the file holds the encoder once",
                "a network repeats the shared scaling");
        refused(&alter(&r2, |h| h["manifest"]["networks"]["nets"][1]["layers"][2] = json!("dense")),
                "invalid v5 model array inventory", "a dense layer stored as factors");
        if hex == "f32_hex" {
            // the factors' shapes: [2, 4, 4] read as [8, 2, 2] (same bytes): m * m = 4, not the width 16
            refused(&alter(&r2, |h| {
                for f in ["kron_a", "kron_b"] { h["arrays"][format!("hidden1.{f}")]["shape"] = json!([8, 2, 2]); }
            }), "invalid Kronecker layer dimensions", "m * m differs from the width");
            refused(&alter(&r2, |h| h["arrays"]["hidden1.kron_b"]["shape"] = json!([1, 4, 8])),
                    "invalid Kronecker layer dimensions", "kron_a and kron_b of different shapes");
        } else {
            refused(&alter(&r2, |h| h["arrays"]["hidden1.kron_a"]["scale"]["shape"] = json!([8])),
                    "one f32 scale per row", "a Kronecker factor with one scale per factor");
        }
        // a folded v5 file never has the encoding
        refused(&alter(&fold, |h| {
            h["manifest"]["pbld"] = json!({"spec": "tfp-pbld-v1", "frequencies": 16, "outputs": 3, "clip": 3.0});
            h["manifest"]["networks"]["nets"][0]["pbld"] = json!(true);
        }), "a folded v5 file has no periodic encoding", "a folded file with the encoding");
        refused(&alter(&fold, |h| { h["manifest"].as_object_mut().unwrap().remove("layer1"); }),
                "invalid v5 model array inventory", "a folded file without layer1");
        refused(&alter(&fold, |h| h["manifest"]["networks"]["nets"][1]["layers"][1] = json!("dense")),
                "invalid v5 model array inventory", "a folded file whose layout disagrees");
    }
}

// ------------------------------------------------------------------------------------- v5 with an embedding column
// v5.json holds no embedding column. A synthetic v5 file with one (and a numeric column with the periodic encoding)
// whose second layer is Kronecker-factored must answer as the same file with that layer stored dense
// (W = sum_q kron(A_q, B_q)): both are ordered float64 products rounded to float32 (predict.portable_vector_linear).
mod with_vectors {
    use super::*;
    use std::collections::BTreeMap;
    use tfp_rt::format::{Array, ArrayData};
    use tfp_rt::{VectorRecords};

    fn f(shape: &[usize], v: Vec<f32>) -> Array { Array { shape: shape.to_vec(), data: ArrayData::F32(v) } }
    fn i(shape: &[usize], v: Vec<i32>) -> Array { Array { shape: shape.to_vec(), data: ArrayData::I32(v) } }

    fn tfpb(m: &J, arrays: &BTreeMap<String, Array>) -> Vec<u8> {
        let mut entries = serde_json::Map::new();
        let mut blob = vec![];
        for (name, a) in arrays {
            let (dt, bytes): (&str, Vec<u8>) = match &a.data {
                ArrayData::F32(v) => ("f32", v.iter().flat_map(|v| v.to_le_bytes()).collect()),
                ArrayData::I32(v) => ("i32", v.iter().flat_map(|v| v.to_le_bytes()).collect()),
                _ => unreachable!(),
            };
            entries.insert(name.clone(), json!({"dtype": dt, "shape": a.shape, "offset": blob.len(), "nbytes": bytes.len()}));
            blob.extend(bytes);
            blob.resize(blob.len().div_ceil(64) * 64, 0);
        }
        let header = serde_json::to_vec(&json!({"format": "tfpb-v1", "manifest": m, "arrays": entries,
                                               "data_bytes": blob.len(), "data_crc32": crc(&blob)})).unwrap();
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

    fn wave(n: usize, a: f32, b: f32) -> Vec<f32> {
        (0..n).map(|k| ((k as f32 * a + b).sin() * 0.6) as f32).collect()
    }

    /// (manifest, arrays) with hidden1 Kronecker-factored (kron = true) or the same matrix dense.
    fn model(kron: bool) -> (J, BTreeMap<String, Array>) {
        let (d, m, r) = (3usize, 4usize, 2usize);
        let mut a = BTreeMap::new();
        let field = json!({"name": "emb", "kind": "vector", "dimension": d, "array_prefix": "vec0", "spec": "tfp-vec-v1",
                           "projection_width": 32, "missing_indicator": true});
        let kind = if kron { "kron" } else { "dense" };
        let man = json!({"format": "tfp-model-v5", "task": "binary", "classes": ["no", "yes"],
            "columns": [{"name": "x", "kind": "numeric"}], "feature_layout": {"width": 1},
            "networks": {"count": 2, "nets": [{"layers": ["dense", kind], "pbld": true}, {"layers": ["dense", kind], "pbld": false}]},
            "pbld": {"spec": "tfp-pbld-v1", "frequencies": 2, "outputs": 1, "clip": 3.0},
            "impute": {"numeric": [0], "median": [0.5], "indicators": []}, "vector_fields": [field],
            "student": {"depth": 2, "width": m * m, "continuous": [0], "coded": [], "target_mean": 0, "target_scale": 1,
                        "q9_levels": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]}});
        a.insert("vec0.mu".into(), f(&[d], vec![0.1, -0.2, 0.3]));
        a.insert("vec0.sd".into(), f(&[d], vec![0.8, 1.1, 0.9]));
        a.insert("knots".into(), f(&[1, 2], vec![0.0, 1.0]));
        a.insert("counts".into(), i(&[1], vec![2]));
        a.insert("pbld.centre".into(), f(&[1], vec![0.4]));
        a.insert("pbld.scale".into(), f(&[1], vec![1.7]));
        for net in 0..2usize {
            let pre = if net == 0 { String::new() } else { format!("net{net}.") };
            let s = net as f32;
            let width0 = 2 + if net == 0 { 2 } else { 0 } + 33;
            a.insert(format!("{pre}spline"), f(&[1, 2, 2], wave(4, 0.7, s)));
            a.insert(format!("{pre}vec0.weight"), f(&[32, d], wave(32 * d, 0.37, 1.0 + s)));
            a.insert(format!("{pre}vec0.bias"), f(&[32], wave(32, 0.11, 2.0 + s)));
            if net == 0 {
                a.insert("pbld.w1".into(), f(&[1, 2], vec![0.3, 1.1]));
                a.insert("pbld.b1".into(), f(&[1, 2], vec![-0.5, 2.0]));
                a.insert("pbld.w2".into(), f(&[1, 2, 1], vec![0.6, -0.4]));
                a.insert("pbld.b2".into(), f(&[1, 1], vec![0.05]));
            }
            a.insert(format!("{pre}hidden0.weight"), f(&[m * m, width0], wave(m * m * width0, 0.23, 3.0 + s)));
            a.insert(format!("{pre}hidden0.bias"), f(&[m * m], wave(m * m, 0.5, 4.0 + s)));
            let (fa, fb) = (wave(r * m * m, 0.61, 5.0 + s), wave(r * m * m, 0.43, 6.0 + s));
            if kron {
                a.insert(format!("{pre}hidden1.kron_a"), f(&[r, m, m], fa));
                a.insert(format!("{pre}hidden1.kron_b"), f(&[r, m, m], fb));
            } else {
                // W[i1*m + i2, j1*m + j2] = sum_q A_q[i1, j1] B_q[i2, j2]
                let mm = m * m;
                let mut w = vec![0f32; mm * mm];
                for (row, wr) in w.chunks_mut(mm).enumerate() {
                    let (i1, i2) = (row / m, row % m);
                    for (col, v) in wr.iter_mut().enumerate() {
                        let (j1, j2) = (col / m, col % m);
                        *v = (0..r).map(|q| fa[q * mm + i1 * m + j1] * fb[q * mm + i2 * m + j2]).sum();
                    }
                }
                a.insert(format!("{pre}hidden1.weight"), f(&[mm, mm], w));
            }
            a.insert(format!("{pre}hidden1.bias"), f(&[m * m], wave(m * m, 0.3, 7.0 + s)));
            a.insert(format!("{pre}head.weight"), f(&[2, m * m], wave(2 * m * m, 0.17, 8.0 + s)));
            a.insert(format!("{pre}head.bias"), f(&[2], vec![0.1, -0.1]));
        }
        (man, a)
    }

    fn rows() -> VectorRecords {
        VectorRecords { header: vec!["x".into(), "emb".into()], rows: vec![
            vec![json!(0.25), json!([1, -2, 0.5])], vec![json!(-3.0), json!([0.1, 0.2, 0.3])], vec![J::Null, J::Null],
            vec![json!(7.5), json!("[2, 2, -1]")], vec![json!("abc"), json!([0, 0, 0])]] }
    }

    #[test]
    fn kronecker_layer_with_an_embedding_column_equals_the_dense_matrix() {
        let (mk, ak) = model(true);
        let (md, ad) = model(false);
        let (bk, bd) = (tfpb(&mk, &ak), tfpb(&md, &ad));
        if let Ok(dir) = std::env::var("TFP_V5_VECTOR_DUMP") {
            // for a one-off check against predict.py (the .tfpb exporter to_npz, then Model.logits on the rows)
            std::fs::write(format!("{dir}/v5_vec_kron.tfpb"), &bk).unwrap();
            std::fs::write(format!("{dir}/v5_vec_dense.tfpb"), &bd).unwrap();
        }
        let rs = rows();
        for mode in [Mode::F32, Mode::Int8Unpacked] {
            let k = Model::from_bytes(&bk, mode).unwrap();
            let d = Model::from_bytes(&bd, mode).unwrap();
            assert_eq!(k.networks(), 2);
            let zk = k.try_logits(&rs, Threads::One).unwrap();
            let zd = d.try_logits(&rs, Threads::One).unwrap();
            let diff = zk.iter().zip(&zd).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            println!("v5 + embedding column, {}: Kronecker vs dense |dz| {diff:.2e}; logits {:?}", mode.name(), &zk[..4]);
            if mode == Mode::F32 {
                assert!(diff <= 1e-6, "Kronecker and dense layers disagree: {diff}");
            }
            assert!(zk.iter().all(|v| v.is_finite()));
        }
        // embedding columns are optional in v5, but their arrays need the declaration
        let (mut m2, a2) = model(true);
        m2.as_object_mut().unwrap().remove("vector_fields");
        refused(&tfpb(&m2, &a2), "vector arrays without vector_fields", "v5 vector arrays without vector_fields");
        // a folded v5 file never has embedding columns
        let (mut m3, a3) = model(true);
        m3["layer1"] = json!({"factored": [0]});
        refused(&tfpb(&m3, &a3), "a folded v5 file has no periodic encoding", "a folded v5 file with embedding columns");
    }
}
