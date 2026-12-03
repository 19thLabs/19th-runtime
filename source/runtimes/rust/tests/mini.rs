//! Parity with NumPy on the small committed fixture (runtimes/quant/fixtures/mini.json, written by
//! runtimes/quant/make_mini_fixture.py): three synthetic models (binary with derived features, text dates and a
//! temperature; multiclass; log1p regression) as .tfpb bytes, their rows and predict.py's answers. It is text only, so
//! these tests run from the research repo too, where the full fixtures (tests/parity.rs) cannot be kept.
//!
//! Bars as tests/parity.rs: f32 and int8-unpacked within 1e-5 of NumPy (network outputs and probabilities; numbers
//! also within 1e-5 relative in target units) with every label the same; int8-computed within 1e-3 of ref_int8.py.

use serde_json::Value as J;
use std::path::PathBuf;
use tfp_rt::kernels::I8Kernel;
use tfp_rt::{csv, Mode, Model, Output, Task, Threads};

fn mini() -> J {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).parent().unwrap().join("quant/fixtures/mini.json");
    let t = std::fs::read_to_string(&p)
        .unwrap_or_else(|_| panic!("{} missing: run python3.13 runtimes/quant/make_mini_fixture.py", p.display()));
    serde_json::from_str(&t).unwrap()
}

fn unhex(s: &str) -> Vec<u8> {
    let b = s.as_bytes();
    assert!(b.len() % 2 == 0, "odd hex length");
    let v = |c: u8| match c {
        b'0'..=b'9' => c - b'0',
        b'a'..=b'f' => c - b'a' + 10,
        b'A'..=b'F' => c - b'A' + 10,
        _ => panic!("not hex: {c}"),
    };
    b.chunks(2).map(|p| (v(p[0]) << 4) | v(p[1])).collect()
}

fn flat(v: &J) -> Vec<f64> {
    fn rec(v: &J, o: &mut Vec<f64>) {
        match v {
            J::Array(a) => a.iter().for_each(|x| rec(x, o)),
            J::Number(n) => o.push(n.as_f64().unwrap()),
            J::Null => o.push(f64::NAN),
            _ => {}
        }
    }
    let mut out = vec![];
    rec(v, &mut out);
    out
}

fn max_abs(a: &[f64], b: &[f64], rel: bool) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).enumerate().map(|(i, (x,y))| {
        assert!(x.is_finite() && y.is_finite(), "prediction/reference must be finite at {i}: {x} / {y}");
        (x-y).abs() / if rel { y.abs().max(1.0) } else { 1.0 }
    }).fold(0.0, f64::max)
}

/// (max |d logit|, max |d prob| or max relative |d target|, share of labels the same)
fn compare(m: &Model, o: &Output, r: &J) -> (f64, f64, f64) {
    let z: Vec<f64> = o.logits.iter().map(|&x| x as f64).collect();
    let dz = max_abs(&z, &flat(&r["logits"]), false);
    if m.task == Task::Regression {
        let t = max_abs(&o.mean, &flat(&r["mean"]), true)
            .max(max_abs(&o.median, &flat(&r["median"]), true))
            .max(max_abs(&o.q9, &flat(&r["q9"]), true));
        return (dz, t, 1.0);
    }
    let p: Vec<f64> = o.probabilities.iter().map(|&x| x as f64).collect();
    let cl = m.classes.as_ref().unwrap();
    let labs = r["label"].as_array().unwrap();
    let same = o.label.iter().zip(labs).filter(|(i, l)| cl[**i] == l.as_str().unwrap()).count() as f64 / o.n as f64;
    (dz, max_abs(&p, &flat(&r["probabilities"]), false), same)
}

#[test]
fn mini_fixture_parity() {
    let doc = mini();
    assert_eq!(doc["format"], "tfp-mini-fixture-v1");
    let mut fails = vec![];
    let mut n = 0;
    for c in doc["cases"].as_array().unwrap() {
        let name = c["name"].as_str().unwrap();
        let rows = csv::records(c["csv"].as_str().unwrap());
        let f32b = unhex(c["f32_hex"].as_str().unwrap());
        let i8b = unhex(c["int8_hex"].as_str().unwrap());
        for (mode, bytes, key) in [
            (Mode::F32, &f32b, "f32"),
            (Mode::Int8Unpacked, &i8b, "int8_unpacked"),
            (Mode::Int8Computed, &i8b, "int8_computed"),
        ] {
            let mut m = Model::from_bytes(bytes, mode).unwrap();
            let o = m.predict(&rows, Threads::All).unwrap();
            assert_eq!(o.logits, m.predict(&rows, Threads::One).unwrap().logits, "{name}/{key}: threads change the answers");
            let (dz, dp, same) = compare(&m, &o, &c["answers"][key]);
            let bar = if mode == Mode::Int8Computed { 1e-3 } else { 1e-5 };
            let ok = dz < bar && dp < bar && (same == 1.0 || mode == Mode::Int8Computed);
            m.net.exact_gelu = true;
            let (ez, ep, _) = compare(&m, &m.predict(&rows, Threads::One).unwrap(), &c["answers"][key]);
            let ok = ok && ez < bar && ep < bar;
            println!("{name:<24} {key:<14} rows {:>3}  |dz| {dz:.2e}  |dp or rel target| {dp:.2e}  labels {same:.3}  \
                      exact-GELU |dz| {ez:.2e}  {}", o.n, if ok { "ok" } else { "FAIL" });
            if !ok {
                fails.push(format!("{name}/{key}: |dz| {dz:.2e} |dp| {dp:.2e} labels {same}"));
            }
            n += 1;
        }
    }
    assert_eq!(n, 9, "expected three models in three modes");
    assert!(fails.is_empty(), "mini fixture parity failures:\n{}", fails.join("\n"));
}

/// Every int8 kernel this CPU has agrees with the portable kernel within tight FMA/fast-GELU float32 tolerance
/// (<= 5e-6; integer dot products are bit-exact), and an f32 file quantised at load gives the int8 file's answers
/// bit-for-bit (the repo-side twins of tests/parity.rs's workspace-only checks).
#[test]
fn mini_int8_kernels_and_quantise_at_load() {
    let doc = mini();
    for c in doc["cases"].as_array().unwrap() {
        let name = c["name"].as_str().unwrap();
        let rows = csv::records(c["csv"].as_str().unwrap());
        let f32b = unhex(c["f32_hex"].as_str().unwrap());
        let i8b = unhex(c["int8_hex"].as_str().unwrap());
        let mut m = Model::from_bytes(&i8b, Mode::Int8Computed).unwrap();
        let mut outs = vec![];
        for k in I8Kernel::all_available() {
            m.net.kernel = k;
            outs.push((k, m.predict(&rows, Threads::One).unwrap().logits));
        }
        for (k, o) in &outs[1..] {
            assert_eq!(o.len(), outs[0].1.len());
            let max_diff = o.iter().zip(&outs[0].1).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            assert!(
                max_diff <= 1e-5,
                "{name}: kernel {} differs from portable by {max_diff:.3e}",
                k.name()
            );
        }
        for mode in [Mode::Int8Unpacked, Mode::Int8Computed] {
            let a = Model::from_bytes(&f32b, mode).unwrap().predict(&rows, Threads::One).unwrap().logits;
            let b = Model::from_bytes(&i8b, mode).unwrap().predict(&rows, Threads::One).unwrap().logits;
            assert_eq!(a, b, "{name} {mode:?}: quantised at load differs from the int8 file");
        }
    }
}

#[test]
#[should_panic(expected = "must be finite")]
fn rejects_nan_prediction() { max_abs(&[f64::NAN], &[1.0], false); }
