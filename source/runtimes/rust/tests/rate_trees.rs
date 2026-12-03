//! The rate-trees section (`rate_trees`, `tfp-rate-trees/1`; ../../FORMAT.md "The rate-trees section"). Parity with
//! NumPy on the committed fixture runtimes/quant/fixtures/rate_trees.json (written by
//! runtimes/quant/make_rate_trees_fixture.py): binary, multiclass, regression (log1p target), a folded binary file and
//! a depth-0 file, each as .tfpb (f32 and 8-bit) and tfp-json-v1 (f32 and 8-bit unpacked), in every mode.
//!
//! Bars:
//! - the trees' outputs within 1e-9 of NumPy's `rate_outputs` in every mode and container (one and all threads);
//! - the blend: the answers equal the blend formula applied to this runtime's own network and tree outputs within
//!   1e-6 (target-unit numbers relative to max(1, |v|));
//! - the answers against NumPy's: f32 and int8-unpacked within 1e-5, int8-computed within 1e-3 (as tests/v5.rs; the
//!   network part differs by CPU), every label the same;
//! - every damaged file in rate_trees_refused.json is refused at load, in every mode.

use serde_json::Value as J;
use std::path::PathBuf;
use tfp_rt::{csv, Mode, Model, Output, Task, Threads};

fn fixture(name: &str) -> J {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).parent().unwrap().join("quant/fixtures").join(name);
    let t = std::fs::read_to_string(&p)
        .unwrap_or_else(|_| panic!("{} missing: run python3.13 runtimes/quant/make_rate_trees_fixture.py", p.display()));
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
    a.iter().zip(b).map(|(x, y)| {
        assert!(x.is_finite() && y.is_finite(), "values must be finite: {x} / {y}");
        (x - y).abs() / if rel { y.abs().max(1.0) } else { 1.0 }
    }).fold(0.0, f64::max)
}

fn f64s(v: &[f32]) -> Vec<f64> {
    v.iter().map(|&x| x as f64).collect()
}

/// (max |d logit|, max |d answer| (relative for target units), labels the same) against NumPy's answers.
fn compare(m: &Model, o: &Output, r: &J) -> (f64, f64, bool) {
    let dz = max_abs(&f64s(&o.logits), &flat(&r["logits"]), false);
    match m.task {
        Task::Binary | Task::Multiclass => {
            let cl = m.classes.as_ref().unwrap();
            let d = max_abs(&f64s(&o.probabilities), &flat(&r["probabilities"]), false);
            let labs: Vec<&str> = o.label.iter().map(|&i| cl[i].as_str()).collect();
            let want: Vec<&str> = r["label"].as_array().unwrap().iter().map(|x| x.as_str().unwrap()).collect();
            (dz, d, labs == want)
        }
        Task::Regression => {
            let d = max_abs(&o.mean, &flat(&r["mean"]), true)
                .max(max_abs(&o.median, &flat(&r["median"]), true))
                .max(max_abs(&o.q9, &flat(&r["q9"]), true))
                .max(max_abs(&o.prediction, &flat(&r["prediction"]), true))
                .max(max_abs(&o.range80, &flat(&r["range80"]), true));
            (dz, d, true)
        }
        t => panic!("no rate trees on {t:?}"),
    }
}

fn log_softmax(z: &[f64]) -> Vec<f64> {
    let mx = z.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let s: f64 = z.iter().map(|v| (v - mx).exp()).sum();
    z.iter().map(|v| v - mx - s.ln()).collect()
}

/// The blend written out from FORMAT.md, applied to this runtime's own network outputs `o.logits` and tree outputs
/// `t`: max |answer - formula| (relative for target units).
fn blend_gap(m: &Model, o: &Output, t: &[f64]) -> f64 {
    let rt = m.rate.as_ref().unwrap();
    let (w, d) = (rt.weight, rt.outputs);
    let mf = &m.manifest;
    let no = o.n_out;
    let mut gap = 0f64;
    for r in 0..o.n {
        let z = &o.logits[r * no..(r + 1) * no];
        let tr = &t[r * d..(r + 1) * d];
        match m.task {
            Task::Binary | Task::Multiclass => {
                let zt: Vec<f64> = z.iter().map(|&v| m.temperature.map_or(v, |tt| v / tt) as f64).collect();
                let lf = log_softmax(&zt);
                let lt = log_softmax(&if d == 1 { vec![0.0, tr[0]] } else { tr.to_vec() });
                let mix: Vec<f64> = lf.iter().zip(&lt).map(|(a, b)| w * a + (1.0 - w) * b).collect();
                let p: Vec<f64> = log_softmax(&mix).iter().map(|v| v.exp()).collect();
                let got = f64s(&o.probabilities[r * no..(r + 1) * no]);
                gap = gap.max(max_abs(&got, &p, false));
                let best = (0..no).fold(0, |b, i| if p[i] > p[b] { i } else { b });
                assert_eq!(o.label[r], best, "label is the blended argmax");
            }
            Task::Regression => {
                let st = &mf["student"];
                let (sc, mu) = (st["target_scale"].as_f64().unwrap(), st["target_mean"].as_f64().unwrap());
                let log1p = mf["target_transform"] == "log1p";
                let tf = |v: f64| if log1p { v.exp_m1() } else { v };
                let mean = tf(z[0] as f64 * sc + mu);
                let moved = w * mean + (1.0 - w) * tr[0];
                let mut q: Vec<f32> = z[1..10].to_vec();
                q.sort_by(|a, b| a.total_cmp(b));
                let q: Vec<f64> = q.iter().map(|&v| tf(v as f64 * sc + mu) + (moved - mean)).collect();
                let s = mf.get("range80").and_then(|r| r.get("scale")).and_then(|v| v.as_f64()).unwrap_or(1.0);
                let med = q[4];
                let range = [med - s * (med - q[0]), med + s * (q[8] - med)];
                let rel = |a: f64, b: f64| (a - b).abs() / b.abs().max(1.0);
                gap = gap.max(rel(o.mean[r], moved)).max(rel(o.median[r], med)).max(rel(o.range80[2 * r], range[0]))
                    .max(rel(o.range80[2 * r + 1], range[1]));
                for i in 0..9 {
                    gap = gap.max(rel(o.q9[9 * r + i], q[i]));
                }
            }
            _ => unreachable!(),
        }
    }
    gap
}

#[test]
fn rate_trees_fixture_parity() {
    let doc = fixture("rate_trees.json");
    assert_eq!(doc["format"], "tfp-rate-trees-fixture-v1");
    let (mut fails, mut runs) = (vec![], 0);
    let (mut worst_tree, mut worst_blend, mut worst) = (0f64, 0f64, [0f64; 3]);
    for c in doc["cases"].as_array().unwrap() {
        let name = c["name"].as_str().unwrap();
        let rows = csv::records(c["csv"].as_str().unwrap());
        assert_eq!(rows.rows.len() as u64, c["n_rows"].as_u64().unwrap(), "{name}: rows");
        let want_tree = flat(&c["rate_outputs"]);
        let f32b = unhex(c["f32_hex"].as_str().unwrap());
        let i8b = unhex(c["int8_hex"].as_str().unwrap());
        let jf32 = serde_json::to_vec(&c["json_f32"]).unwrap();
        let ji8 = serde_json::to_vec(&c["json_int8_unpacked"]).unwrap();
        for (k, (mode, bytes, key, what)) in [
            (Mode::F32, &f32b, "f32", "tfpb f32"),
            (Mode::Int8Unpacked, &i8b, "int8_unpacked", "tfpb int8 unpacked"),
            (Mode::Int8Computed, &i8b, "int8_computed", "tfpb int8 computed"),
            (Mode::Int8Resident, &i8b, "int8_unpacked", "tfpb int8 resident (SDK)"),
            (Mode::Int8Unpacked, &f32b, "int8_unpacked", "tfpb f32 as int8 unpacked"),
            (Mode::Int8Computed, &f32b, "int8_computed", "tfpb f32 as int8 computed"),
            (Mode::F32, &jf32, "f32", "json f32"),
            (Mode::F32, &ji8, "int8_unpacked", "json int8 unpacked"),
        ].into_iter().enumerate() {
            let m = Model::from_bytes(bytes, mode).unwrap_or_else(|e| panic!("{name}/{what}: {}", e.0));
            let rt = m.rate.as_ref().unwrap_or_else(|| panic!("{name}/{what}: no section"));
            assert!(m.quantized().iter().all(|q| !q.starts_with("rate.")), "{name}/{what}: a rate array quantized");
            let t1 = m.rate_outputs(&rows, Threads::One).unwrap().unwrap();
            let ta = m.rate_outputs(&rows, Threads::All).unwrap().unwrap();
            assert_eq!(t1, ta, "{name}/{what}: threads change the tree outputs");
            assert_eq!(t1.len(), rows.rows.len() * rt.outputs);
            let dt = max_abs(&t1, &want_tree, false);
            let o = m.predict(&rows, Threads::All).unwrap();
            let o1 = m.predict(&rows, Threads::One).unwrap();
            assert_eq!(o.logits, o1.logits, "{name}/{what}: threads change the answers");
            // logits stay the network outputs
            assert_eq!(o.logits, m.logits(&rows, Threads::One), "{name}/{what}: logits are not the network outputs");
            let db = blend_gap(&m, &o, &t1);
            let (dz, dn, same) = compare(&m, &o, &c["answers"][key]);
            let bar = if mode == Mode::Int8Computed { 1e-3 } else { 1e-5 };
            let ok = dt < 1e-9 && db < 1e-6 && dz < bar && dn < bar && same;
            worst_tree = worst_tree.max(dt);
            worst_blend = worst_blend.max(db);
            let slot = match mode { Mode::F32 => 0, Mode::Int8Unpacked | Mode::Int8Resident => 1, Mode::Int8Computed => 2 };
            worst[slot] = worst[slot].max(dz.max(dn));
            println!("{name:<15} {what:<28} |d tree| {dt:.2e}  blend gap {db:.2e}  |dz| {dz:.2e}  |d answer| {dn:.2e}  \
                      labels same {same}{}", if ok { "" } else { "  FAIL" });
            if !ok { fails.push(format!("{name}/{what}")); }
            runs += 1;
            let _ = k;
        }
    }
    println!("{runs} runs; worst |d tree| {worst_tree:.2e}, blend gap {worst_blend:.2e}, |d| f32 {:.2e} int8-unpacked {:.2e} \
              int8-computed {:.2e}", worst[0], worst[1], worst[2]);
    assert!(fails.is_empty(), "rate-trees parity failed: {fails:?}");
    assert_eq!(runs, 8 * doc["cases"].as_array().unwrap().len());   // every case in all 8 mode / container runs
}

#[test]
fn tree_outputs_are_required_and_only_for_the_section() {
    let doc = fixture("rate_trees.json");
    let c = &doc["cases"][0];
    let rows = csv::records(c["csv"].as_str().unwrap());
    let m = Model::from_bytes(&unhex(c["f32_hex"].as_str().unwrap()), Mode::F32).unwrap();
    let z = m.logits(&rows, Threads::One);
    assert!(m.answer(z.clone(), None).is_err(), "a rate-trees file answered without its tree outputs");
    let t = m.rate_outputs(&rows, Threads::One).unwrap().unwrap();
    assert!(m.answer_rate(z.clone(), None, None, Some(t[1..].to_vec())).is_err(), "wrong tree-output shape");
    let mut bad = t.clone();
    bad[0] = f64::NAN;
    assert!(m.answer_rate(z.clone(), None, None, Some(bad)).is_err(), "nonfinite tree outputs");
    assert!(m.answer_rate(z, None, None, Some(t)).is_ok());
    // a file without the section: no tree outputs, and none accepted
    let v5 = fixture("v5.json");
    let c = &v5["cases"][0];
    let rows = csv::records(c["csv"].as_str().unwrap());
    let m = Model::from_bytes(&unhex(c["f32_hex"].as_str().unwrap()), Mode::F32).unwrap();
    assert!(m.rate.is_none());
    assert!(m.rate_outputs(&rows, Threads::All).unwrap().is_none());
    let z = m.logits(&rows, Threads::One);
    assert!(m.answer_rate(z, None, None, Some(vec![0.0; rows.rows.len()])).is_err(), "tree outputs on a file without the section");
}

#[test]
fn damaged_rate_trees_files_are_refused() {
    let doc = fixture("rate_trees_refused.json");
    let files = doc["refused"].as_array().unwrap();
    assert!(files.len() >= 19);
    for f in files {
        let name = f["name"].as_str().unwrap();
        let bytes = unhex(f["f32_hex"].as_str().unwrap());
        for mode in [Mode::F32, Mode::Int8Unpacked, Mode::Int8Computed] {
            match Model::from_bytes(&bytes, mode) {
                Ok(_) => panic!("{name} ({}) loaded in {mode:?}", f["why"]),
                Err(e) => if mode == Mode::F32 { println!("{name:<16} refused: {}", e.0) },
            }
        }
    }
    println!("{} damaged files refused in every mode", files.len());
}

// ------------------------------------------------------------------------------------------------ pattern sections
// The pattern sections (`rate_patterns`, key kind `pattern` of `tfp-rate-trees/1`; ../../FORMAT.md "Pattern
// sections"), on runtimes/quant/fixtures/rate_patterns.json (cut-down sections in every container, key_bits 32 and
// 64, an exact-number column), rate_patterns_golden.json (the research's golden sections whole: .tfpb f32 and
// tfp-json-v1 f32 only), rate_patterns_golden_compact.json (the research's layout-3 sections) and
// rate_patterns_refused.json (runtimes/quant/make_rate_patterns_fixture.py). Bars:
// - golden keys bit for bit (every table, the first 5 golden rows) and the golden logits within 1e-6 of
//   expected_logit (the section applied to the given file logit);
// - the sections' outputs within 1e-9 of NumPy's `pattern_outputs`, the rate trees' (where present) within 1e-9;
// - the answers equal FORMAT.md's formula applied to this runtime's own network, tree and section outputs within
//   1e-6, label the argmax;
// - the answers against NumPy's as the rate-trees cases (f32 / int8 unpacked 1e-5, int8 computed 1e-3);
// - every damaged file is refused at load, in every mode.

fn sec_softmax_gap(m: &Model, o: &Output, t: Option<&[f64]>, po: &[f64]) -> f64 {
    let ps = m.patterns.as_ref().unwrap();
    let k = ps.sections.len();
    let mut gap = 0f64;
    for r in 0..o.n {
        let z = &o.logits[r * 2..(r + 1) * 2];
        let zt = |v: f32| m.temperature.map_or(v, |tt| v / tt) as f64;
        let mut l = zt(z[1]) - zt(z[0]);
        if let (Some(rt), Some(t)) = (&m.rate, t) {
            l = rt.weight * l + (1.0 - rt.weight) * t[r];
        }
        for (q, s) in ps.sections.iter().enumerate() {
            l = s.combine(l, po[r * k + q]);
        }
        let p = log_softmax(&[0.0, l]).iter().map(|v| v.exp()).collect::<Vec<f64>>();
        gap = gap.max(max_abs(&f64s(&o.probabilities[r * 2..(r + 1) * 2]), &p, false));
        assert_eq!(o.label[r], if p[1] > p[0] { 1 } else { 0 }, "label is the argmax");
    }
    gap
}

fn pattern_cases(file: &str, full: bool) -> usize {
    let doc = fixture(file);
    assert_eq!(doc["format"], "tfp-rate-patterns-fixture-v1");
    let (mut fails, mut runs) = (vec![], 0);
    for c in doc["cases"].as_array().unwrap() {
        let name = c["name"].as_str().unwrap();
        let rows = csv::records(c["csv"].as_str().unwrap());
        assert_eq!(rows.rows.len() as u64, c["n_rows"].as_u64().unwrap(), "{name}: rows");
        let want_p = flat(&c["pattern_outputs"]);
        let want_t = if c["rate_outputs"].is_null() { None } else { Some(flat(&c["rate_outputs"])) };
        let f32b = unhex(c["f32_hex"].as_str().unwrap());
        let jf32 = serde_json::to_vec(&c["json_f32"]).unwrap();
        let mut runs_c: Vec<(Mode, Vec<u8>, &str, &str)> = vec![
            (Mode::F32, f32b.clone(), "f32", "tfpb f32"),
            (Mode::F32, jf32, "f32", "json f32"),
        ];
        if full {
            let i8b = unhex(c["int8_hex"].as_str().unwrap());
            let ji8 = serde_json::to_vec(&c["json_int8_unpacked"]).unwrap();
            runs_c.extend([
                (Mode::Int8Unpacked, i8b.clone(), "int8_unpacked", "tfpb int8 unpacked"),
                (Mode::Int8Resident, i8b.clone(), "int8_unpacked", "tfpb int8 resident (SDK)"),
                (Mode::Int8Computed, i8b, "int8_computed", "tfpb int8 computed"),
                (Mode::Int8Unpacked, f32b.clone(), "int8_unpacked", "tfpb f32 as int8 unpacked"),
                (Mode::Int8Computed, f32b, "int8_computed", "tfpb f32 as int8 computed"),
                (Mode::F32, ji8, "int8_unpacked", "json int8 unpacked"),
            ]);
        } else {
            assert!(c["int8_hex"].is_null() && c["json_int8_unpacked"].is_null(), "{name}: a golden case is f32 only");
        }
        for (mode, bytes, key, what) in runs_c {
            let m = Model::from_bytes(&bytes, mode).unwrap_or_else(|e| panic!("{name}/{what}: {}", e.0));
            let ps = m.patterns.as_ref().unwrap_or_else(|| panic!("{name}/{what}: no pattern sections"));
            assert!(m.quantized().iter().all(|q| !q.starts_with("rate.")), "{name}/{what}: a rate array quantized");
            assert_eq!(m.rate.is_some(), want_t.is_some(), "{name}/{what}: rate trees");
            // golden: keys bit for bit, the section applied to the given file logit
            let mut dg = 0f64;
            for g in c["golden"].as_array().unwrap() {
                let q = g["section"].as_u64().unwrap() as usize;
                let grows = csv::records(g["csv"].as_str().unwrap());
                assert_eq!(g["key_bits"].as_u64(), Some(ps.sections[q].key_bits as u64), "{name}: golden key_bits");
                let keys = ps.keys_of(q, &grows);
                let want: Vec<Vec<u64>> = g["keys"].as_array().unwrap().iter()
                    .map(|r| r.as_array().unwrap().iter().map(|k| k.as_str().unwrap().parse::<u64>().unwrap()).collect())
                    .collect();
                assert_eq!(want.len(), 5);
                assert_eq!(&keys[..5], &want[..], "{name}/{what}: golden {} keys", g["name"]);
                let fl = flat(&g["file_logit"]);
                let l = ps.apply_logit(q, &grows, &fl);
                dg = dg.max(max_abs(&l, &flat(&g["expected_logit"]), false));
            }
            let p1 = m.pattern_outputs(&rows, Threads::One).unwrap().unwrap();
            let pa = m.pattern_outputs(&rows, Threads::All).unwrap().unwrap();
            assert_eq!(p1, pa, "{name}/{what}: threads change the section outputs");
            let dp = max_abs(&p1, &want_p, false);
            let t1 = m.rate_outputs(&rows, Threads::One).unwrap();
            let dt = match (&t1, &want_t) { (Some(a), Some(b)) => max_abs(a, b, false), _ => 0.0 };
            let o = m.predict(&rows, Threads::All).unwrap();
            let o1 = m.predict(&rows, Threads::One).unwrap();
            assert_eq!(o.probabilities, o1.probabilities, "{name}/{what}: threads change the answers");
            assert_eq!(o.logits, m.logits(&rows, Threads::One), "{name}/{what}: logits are not the network outputs");
            let db = sec_softmax_gap(&m, &o, t1.as_deref(), &p1);
            let (dz, dn, same) = compare(&m, &o, &c["answers"][key]);
            let bar = if mode == Mode::Int8Computed { 1e-3 } else { 1e-5 };
            let ok = dg < 1e-6 && dp < 1e-9 && dt < 1e-9 && db < 1e-6 && dz < bar && dn < bar && same;
            println!("{name:<16} {what:<26} golden {dg:.2e}  |d sections| {dp:.2e}  |d tree| {dt:.2e}  formula gap {db:.2e}  \
                      |dz| {dz:.2e}  |d answer| {dn:.2e}  labels same {same}{}", if ok { "" } else { "  FAIL" });
            if !ok { fails.push(format!("{name}/{what}")); }
            runs += 1;
        }
    }
    assert!(fails.is_empty(), "pattern-section parity failed ({file}): {fails:?}");
    runs
}

#[test]
fn pattern_sections_fixture_parity() {
    let runs = pattern_cases("rate_patterns.json", true);
    assert_eq!(runs, 8 * fixture("rate_patterns.json")["cases"].as_array().unwrap().len());
    println!("{runs} runs");
}

#[test]
fn pattern_sections_golden_parity() {
    let runs = pattern_cases("rate_patterns_golden.json", false);
    assert_eq!(runs, 2 * fixture("rate_patterns_golden.json")["cases"].as_array().unwrap().len());
    println!("{runs} runs");
}

#[test]
fn pattern_sections_golden_compact_parity() {
    // the research's layout-3 sections (key_bits 32, exact-number q100 columns) as files
    let runs = pattern_cases("rate_patterns_golden_compact.json", false);
    assert_eq!(runs, 2 * fixture("rate_patterns_golden_compact.json")["cases"].as_array().unwrap().len());
    println!("{runs} runs");
}

#[test]
fn pattern_outputs_are_required_and_only_for_the_sections() {
    let doc = fixture("rate_patterns.json");
    for c in doc["cases"].as_array().unwrap() {
        let rows = csv::records(c["csv"].as_str().unwrap());
        let m = Model::from_bytes(&unhex(c["f32_hex"].as_str().unwrap()), Mode::F32).unwrap();
        let z = m.logits(&rows, Threads::One);
        let t = m.rate_outputs(&rows, Threads::One).unwrap();
        let p = m.pattern_outputs(&rows, Threads::One).unwrap().unwrap();
        assert!(m.answer_rate(z.clone(), None, None, t.clone()).is_err(), "answered without the section outputs");
        assert!(m.answer_sections(z.clone(), None, None, t.clone(), Some(p[1..].to_vec())).is_err(), "wrong shape");
        let mut bad = p.clone();
        bad[0] = f64::NAN;
        assert!(m.answer_sections(z.clone(), None, None, t.clone(), Some(bad)).is_err(), "nonfinite outputs");
        let o = m.answer_sections(z, None, None, t, Some(p)).unwrap();
        assert_eq!(o.probabilities, m.predict(&rows, Threads::One).unwrap().probabilities);
    }
    // a file without them: no outputs, and none accepted
    let v5 = fixture("v5.json");
    let c = &v5["cases"][0];
    let rows = csv::records(c["csv"].as_str().unwrap());
    let m = Model::from_bytes(&unhex(c["f32_hex"].as_str().unwrap()), Mode::F32).unwrap();
    assert!(m.patterns.is_none());
    assert!(m.pattern_outputs(&rows, Threads::All).unwrap().is_none());
    let z = m.logits(&rows, Threads::One);
    assert!(m.answer_sections(z, None, None, None, Some(vec![0.0; rows.rows.len()])).is_err(),
            "section outputs on a file without them");
}

#[test]
fn damaged_pattern_files_are_refused() {
    let doc = fixture("rate_patterns_refused.json");
    let files = doc["refused"].as_array().unwrap();
    assert!(files.len() >= 35);
    for f in files {
        let name = f["name"].as_str().unwrap();
        let bytes = unhex(f["f32_hex"].as_str().unwrap());
        for mode in [Mode::F32, Mode::Int8Unpacked, Mode::Int8Computed] {
            match Model::from_bytes(&bytes, mode) {
                Ok(_) => panic!("{name} ({}) loaded in {mode:?}", f["why"]),
                Err(e) => if mode == Mode::F32 { println!("{name:<16} refused: {}", e.0) },
            }
        }
    }
    println!("{} damaged pattern files refused in every mode", files.len());
}
