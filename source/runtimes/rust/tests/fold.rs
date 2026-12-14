//! tfp-model-v3.1 (0.4.4): each network's first layer folded into the input encoder (tfp/fold.py, `the .tfpb exporter
//! --fold-layer1`). Parity with NumPy on the committed fixture runtimes/quant/fixtures/fold.json (written by
//! runtimes/quant/make_fold_fixture.py): seven multi.json models (every task type; 2, 3 and 8 networks) folded two
//! ways (every input, so hidden0 has no columns; and the byte rule, a mix) and mini.json's three v1 models folded (one
//! network). Bars as tests/multi.rs: f32 and int8-unpacked within 1e-5 of NumPy with the same discrete answers;
//! int8-computed within 1e-3 of ref_int8.py. Also: the folded file's f32 answers are the unfolded model's within 1e-5
//! (folding is an exact rewrite), and damaged folded files are refused.

use serde_json::Value as J;
use std::path::PathBuf;
use tfp_rt::{csv, Mode, Model, Output, Task, Threads};

fn fixture() -> J {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).parent().unwrap().join("quant/fixtures/fold.json");
    let t = std::fs::read_to_string(&p)
        .unwrap_or_else(|_| panic!("{} missing: run python3.13 runtimes/quant/make_fold_fixture.py", p.display()));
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
fn folded_fixture_parity() {
    let doc = fixture();
    assert_eq!(doc["format"], "tfp-fold-fixture-v1");
    let (mut fails, mut n, mut worst, mut worst_unfolded) = (vec![], 0, [0f64; 3], 0f64);
    let mut seen = std::collections::BTreeSet::new();
    let mut no_columns = 0;
    for c in doc["cases"].as_array().unwrap() {
        let name = c["name"].as_str().unwrap();
        seen.insert(c["task"].as_str().unwrap().to_string());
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
            assert!(m.net.folded, "{name}: not read as folded");
            assert_eq!(m.networks() as u64, c["networks"].as_u64().unwrap(), "{name}/{key}: networks");
            if k == 0 && c["factored"].as_u64() == Some(0) {
                no_columns += 1;
                assert_eq!(m.net.width0, 0, "{name}: every input folded, so hidden0 has no columns");
            }
            let o = m.predict(&rows, Threads::All).unwrap();
            assert_eq!(o.logits, m.predict(&rows, Threads::One).unwrap().logits, "{name}/{key}: threads change the answers");
            let (dz, dn, same) = compare(&m, &o, &c["answers"][key]);
            let bar = if mode == Mode::Int8Computed { 1e-3 } else { 1e-5 };
            let mut ok = dz < bar && dn < bar && (same || mode == Mode::Int8Computed);
            if mode == Mode::F32 {
                // folding is an exact rewrite: the source (unfolded) model's answers, to float32 rounding
                let (uz, un, usame) = compare(&m, &o, &c["unfolded"]);
                ok = ok && uz < 1e-5 && un < 1e-5 && usame;
                worst_unfolded = worst_unfolded.max(uz.max(un));
                println!("{name:<24} vs the unfolded model: |dz| {uz:.2e}  |d answer| {un:.2e}  same {usame}");
            }
            m.set_exact_gelu(true);
            let (ez, en, esame) = compare(&m, &m.predict(&rows, Threads::One).unwrap(), &c["answers"][key]);
            let ok = ok && ez < bar && en < bar && (esame || mode == Mode::Int8Computed);
            worst[k] = worst[k].max(dz.max(ez));
            println!("{name:<24} {key:<14} rows {:>3}  |dz| {dz:.2e}  |d answer| {dn:.2e}  labels same {same}  {}",
                     o.n, if ok { "ok" } else { "FAIL" });
            if !ok {
                fails.push(format!("{name}/{key}: |dz| {dz:.2e} |d| {dn:.2e} same {same}"));
            }
            n += 1;
        }
    }
    println!("max |dz| vs NumPy: f32 {:.2e}  int8 unpacked {:.2e}  int8 computed (vs ref_int8.py) {:.2e}; folded vs \
              unfolded {:.2e}", worst[0], worst[1], worst[2], worst_unfolded);
    assert_eq!(n, 51, "expected seventeen models in three modes");
    assert!(no_columns >= 7, "expected the fold-everything cases");
    let want: std::collections::BTreeSet<String> = ["binary", "multiclass", "regression", "ordinal", "count",
                                                     "multilabel", "ranking"].iter().map(|s| s.to_string()).collect();
    assert_eq!(seen, want, "fold.json must cover every task type");
    assert!(fails.is_empty(), "folded parity failures:\n{}", fails.join("\n"));
}

#[test]
fn damaged_folded_files_are_refused() {
    let doc = fixture();
    let d = doc["damaged"].as_array().unwrap();
    assert!(d.len() >= 7);
    for x in d {
        let (name, want) = (x["name"].as_str().unwrap(), x["rust"].as_str().unwrap());
        let b = unhex(x["hex"].as_str().unwrap());
        for mode in [Mode::F32, Mode::Int8Unpacked, Mode::Int8Computed] {
            let r = std::panic::catch_unwind(|| Model::from_bytes(&b, mode));
            assert!(r.is_ok(), "{name}: the loader panicked");
            match r.unwrap() {
                Ok(_) => panic!("{name}: accepted"),
                Err(e) => assert!(e.0.contains(want), "{name}: error {:?} does not say {want:?}", e.0),
            }
        }
        println!("refused: {name}");
    }
}
