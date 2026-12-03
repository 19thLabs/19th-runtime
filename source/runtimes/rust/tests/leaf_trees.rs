//! The leaf-wise trees section (`leaf_trees`, `tfp-leaf-trees/1`; ../../FORMAT.md "The leaf-wise trees section").
//! Parity on the committed fixture runtimes/quant/fixtures/leaf_trees.json (written by
//! runtimes/quant/make_leaf_trees_fixture.py): real LightGBM models (multiclass with NaN rules, binary with Zero rules
//! and a NaN lookup value, regression in target units) in synthetic files, .tfpb f32 and 8-bit, in every mode.
//!
//! Bars:
//! - the trees' outputs equal NumPy's (`leaf_outputs`) exactly, on one and all threads, and are within 1e-6 of
//!   LightGBM's own raw scores (relative to max(1, |v|));
//! - the answers against NumPy's: f32 and int8-unpacked within 1e-5, int8-computed within 1e-3, every label the same;
//! - no leaf.* array is quantized; files without the section have no leaf trees.

use serde_json::Value as J;
use std::path::PathBuf;
use tfp_rt::{csv, Mode, Model, Output, Task, Threads};

fn fixture(name: &str) -> J {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).parent().unwrap().join("quant/fixtures").join(name);
    let t = std::fs::read_to_string(&p)
        .unwrap_or_else(|_| panic!("{} missing: run runtimes/quant/make_leaf_trees_fixture.py", p.display()));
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

fn max_abs(a: &[f64], b: &[f64], rel: bool) -> f64 {
    assert_eq!(a.len(), b.len(), "length mismatch");
    a.iter().zip(b).map(|(x, y)| (x - y).abs() / if rel { y.abs().max(1.0) } else { 1.0 }).fold(0.0, f64::max)
}

fn f64s(v: &[f32]) -> Vec<f64> {
    v.iter().map(|&x| x as f64).collect()
}

fn compare(m: &Model, o: &Output, r: &J) -> (f64, bool) {
    match m.task {
        Task::Binary | Task::Multiclass => {
            let cl = m.classes.as_ref().unwrap();
            let d = max_abs(&f64s(&o.probabilities), &flat(&r["probabilities"]), false);
            let labs: Vec<&str> = o.label.iter().map(|&i| cl[i].as_str()).collect();
            let want: Vec<&str> = r["label"].as_array().unwrap().iter().map(|x| x.as_str().unwrap()).collect();
            (d, labs == want)
        }
        Task::Regression => {
            let d = max_abs(&o.mean, &flat(&r["mean"]), true)
                .max(max_abs(&o.median, &flat(&r["median"]), true))
                .max(max_abs(&o.q9, &flat(&r["q9"]), true))
                .max(max_abs(&o.range80, &flat(&r["range80"]), true));
            (d, true)
        }
        t => panic!("no leaf trees on {t:?}"),
    }
}

#[test]
fn leaf_trees_match_numpy_and_lightgbm() {
    let doc = fixture("leaf_trees.json");
    assert_eq!(doc["format"], "tfp-leaf-trees-fixture-v1");
    let (mut fails, mut runs, mut worst_lgb, mut worst_ans) = (vec![], 0, 0f64, 0f64);
    let modes: Vec<(Mode, &str, bool)> = [("f32", "f32", false), ("int8-unpacked", "int8_unpacked", true),
                                          ("int8-computed", "int8_computed", true), ("int8-resident", "int8_unpacked", true)]
        .iter().filter_map(|&(m, k, i8)| Mode::parse(m).map(|m| (m, k, i8))).collect();
    for c in doc["cases"].as_array().unwrap() {
        let name = c["name"].as_str().unwrap();
        let rows = csv::records(c["csv"].as_str().unwrap());
        assert_eq!(rows.rows.len() as u64, c["n_rows"].as_u64().unwrap(), "{name}: rows");
        let want = flat(&c["leaf_outputs"]);
        let lgb = flat(&c["lightgbm_raw"]);
        let f32b = unhex(c["f32_hex"].as_str().unwrap());
        let i8b = unhex(c["int8_hex"].as_str().unwrap());
        for &(mode, key, use_i8) in &modes {
            let what = format!("{name}/{}{}", mode.name(), if use_i8 { " (8-bit file)" } else { "" });
            let m = Model::from_bytes(if use_i8 { &i8b } else { &f32b }, mode).unwrap_or_else(|e| panic!("{what}: {}", e.0));
            assert!(m.leaf.is_some() && m.rate.is_none(), "{what}: the leaf section");
            assert!(m.quantized().iter().all(|q| !q.starts_with("leaf.")), "{what}: a leaf array quantized");
            let t1 = m.rate_outputs(&rows, Threads::One).unwrap().unwrap();
            let ta = m.rate_outputs(&rows, Threads::All).unwrap().unwrap();
            assert_eq!(t1, ta, "{what}: threads change the tree outputs");
            let exact = t1 == want;
            let dl = max_abs(&t1, &lgb, true);
            let o = m.predict(&rows, Threads::All).unwrap();
            let (da, same) = compare(&m, &o, &c["answers"][key]);
            let bar = if mode.name() == "int8-computed" { 1e-3 } else { 1e-5 };
            let ok = exact && dl <= 1e-6 && da < bar && same;
            worst_lgb = worst_lgb.max(dl);
            worst_ans = worst_ans.max(da);
            println!("{what:<40} numpy-exact {exact}  |d LightGBM| {dl:.2e}  |d answer| {da:.2e}  labels same {same}{}",
                     if ok { "" } else { "  FAIL" });
            if !ok { fails.push(what); }
            runs += 1;
        }
    }
    println!("{runs} runs; worst |d LightGBM| {worst_lgb:.2e}, |d answer| {worst_ans:.2e}");
    assert!(fails.is_empty(), "leaf-trees parity failed: {fails:?}");
}

#[test]
fn leaf_outputs_are_required_and_only_for_the_section() {
    let doc = fixture("leaf_trees.json");
    let c = &doc["cases"][0];
    let m = Model::from_bytes(&unhex(c["f32_hex"].as_str().unwrap()), Mode::F32).unwrap();
    let rows = csv::records(c["csv"].as_str().unwrap());
    let z = m.logits(&rows, Threads::One);
    assert!(m.answer_sections(z.clone(), None, None, None, None).is_err(), "a leaf file answered without its outputs");
    let t = m.rate_outputs(&rows, Threads::One).unwrap().unwrap();
    assert!(m.answer_sections(z, None, None, Some(t[..t.len() - 1].to_vec()), None).is_err(), "short outputs accepted");
}
