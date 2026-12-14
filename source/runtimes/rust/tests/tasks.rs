//! Parity with NumPy for the 0.3.0 task types (tfp-model-v2) on the committed fixture
//! runtimes/quant/fixtures/tasks.json (written by runtimes/quant/make_task_fixture.py, text only, so it runs from the
//! research repo too): ranking (group + candidate columns), multi-label (one temperature per label, derived
//! features), ordinal (expected grade and nearest grade), count (log1p with the quantile mean; raw near zero) and
//! regression with a stored range80 scale.
//!
//! Bars as tests/mini.rs: f32 and int8-unpacked within 1e-5 of NumPy (network outputs, probabilities; numbers within
//! 1e-5 relative in target units) with every discrete answer the same (label, grade, rank, group, positive labels,
//! whole-number count ranges); int8-computed within 1e-3 of ref_int8.py (discrete answers not required to match).

use serde_json::Value as J;
use std::path::PathBuf;
use tfp_rt::{csv, Mode, Model, Output, Task, Threads};

fn tasks() -> J {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).parent().unwrap().join("quant/fixtures/tasks.json");
    let t = std::fs::read_to_string(&p)
        .unwrap_or_else(|_| panic!("{} missing: run python3.13 runtimes/quant/make_task_fixture.py", p.display()));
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

/// (max |d logit|, max |d number| (relative for target units), discrete answers the same)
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
fn task_fixture_parity() {
    let doc = tasks();
    assert_eq!(doc["format"], "tfp-task-fixture-v1");
    let mut fails = vec![];
    let mut seen = std::collections::BTreeSet::new();
    let mut n = 0;
    for c in doc["cases"].as_array().unwrap() {
        let name = c["name"].as_str().unwrap();
        let rows = csv::records(c["csv"].as_str().unwrap());
        assert_eq!(rows.rows.len() as u64, c["n_rows"].as_u64().unwrap(), "{name}: rows");
        let f32b = unhex(c["f32_hex"].as_str().unwrap());
        let i8b = unhex(c["int8_hex"].as_str().unwrap());
        for (mode, bytes, key) in [
            (Mode::F32, &f32b, "f32"),
            (Mode::Int8Unpacked, &i8b, "int8_unpacked"),
            (Mode::Int8Computed, &i8b, "int8_computed"),
        ] {
            let mut m = Model::from_bytes(bytes, mode).unwrap();
            seen.insert(format!("{:?}", m.task));
            let o = m.predict(&rows, Threads::All).unwrap();
            assert_eq!(o.logits, m.predict(&rows, Threads::One).unwrap().logits, "{name}/{key}: threads change the answers");
            let (dz, dn, same) = compare(&m, &o, &c["answers"][key]);
            let bar = if mode == Mode::Int8Computed { 1e-3 } else { 1e-5 };
            let ok = dz < bar && dn < bar && (same || mode == Mode::Int8Computed);
            m.net.exact_gelu = true;
            let (ez, en, esame) = compare(&m, &m.predict(&rows, Threads::One).unwrap(), &c["answers"][key]);
            let ok = ok && ez < bar && en < bar && (esame || mode == Mode::Int8Computed);
            println!("{name:<26} {key:<14} rows {:>3}  |dz| {dz:.2e}  |d answer| {dn:.2e}  discrete same {same}  \
                      exact-GELU |dz| {ez:.2e}  {}", o.n, if ok { "ok" } else { "FAIL" });
            if !ok {
                fails.push(format!("{name}/{key}: |dz| {dz:.2e} |d| {dn:.2e} same {same}"));
            }
            n += 1;
        }
    }
    assert_eq!(n, 18, "expected six models in three modes");
    for t in ["Ranking", "Multilabel", "Ordinal", "Count", "Regression"] {
        assert!(seen.contains(t), "tasks.json lacks a {t} model");
    }
    assert!(fails.is_empty(), "task fixture parity failures:\n{}", fails.join("\n"));
}

/// A ranking model: the rank within a group is the order of the score (ties by input order), rows without the group
/// column form one group, and the answer's score equals the prediction.
#[test]
fn ranking_groups_and_ranks() {
    let doc = tasks();
    let c = doc["cases"].as_array().unwrap().iter().find(|c| c["task"] == "ranking").unwrap();
    let m = Model::from_bytes(&unhex(c["f32_hex"].as_str().unwrap()), Mode::F32).unwrap();
    assert_eq!(m.group_column.as_deref(), Some("query"));
    assert_eq!(m.candidate_column.as_deref(), Some("item"));
    let rows = csv::records(c["csv"].as_str().unwrap());
    let o = m.predict(&rows, Threads::One).unwrap();
    for i in 0..o.n {
        let better = (0..o.n).filter(|&j| o.group[j] == o.group[i] && (o.score[j] > o.score[i] || (o.score[j] == o.score[i] && j < i))).count();
        assert_eq!(o.rank[i], better + 1);
    }
    let gi = rows.header.iter().position(|h| h == "query").unwrap();
    let mut no_group = rows.clone();
    no_group.header[gi] = "not_the_group".into();
    let o2 = m.predict(&no_group, Threads::One).unwrap();
    assert!(o2.group.iter().all(|g| g.is_none()));
    let mut ranks = o2.rank.clone();
    ranks.sort();
    assert_eq!(ranks, (1..=o2.n).collect::<Vec<_>>());
}

/// Version rules: a new task in a v1 manifest is refused; v1 files (mini.json) keep loading (tests/mini.rs).
#[test]
fn new_task_needs_v2() {
    let doc = tasks();
    let c = &doc["cases"][0];
    let bytes = unhex(c["f32_hex"].as_str().unwrap());
    let text = String::from_utf8_lossy(&bytes).to_string();
    assert!(text.contains("\"tfp-model-v2\""));
    let hdr_len = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
    let header = std::str::from_utf8(&bytes[16..16 + hdr_len]).unwrap();
    let patched = header.replacen("\"tfp-model-v2\"", "\"tfp-model-v1\"", 1);
    assert_eq!(patched.len(), header.len(), "same length replacement expected");
    let mut b2 = bytes.clone();
    b2[16..16 + hdr_len].copy_from_slice(patched.as_bytes());
    let e = Model::from_bytes(&b2, Mode::F32).err().expect("a v1 manifest with a new task must be refused");
    assert!(e.0.contains("task needs format tfp-model-v2"), "{}", e.0);
}
