//! The linear-base section (`linear_base`, `tfp-linear-base/1`; ../../FORMAT.md "The linear-base section"). Parity
//! with NumPy on the committed fixture runtimes/quant/fixtures/linear_base.json: a regression file of 4 networks with
//! a base on two columns at a 5e4 scale (missing and unparseable cells, huge values, the text "true") and a folded
//! file with a one-column base, each as .tfpb (f32 and 8-bit) and tfp-json-v1 (f32 and 8-bit unpacked), in every mode.
//!
//! Bars:
//! - the base of every row equal to NumPy's `base_outputs` bit for bit (float64), in every mode and container, on
//!   one thread and on all;
//! - the answers equal FORMAT.md's formula applied to this runtime's own network outputs and base, bit for bit
//!   (mean, quantiles, median, range80);
//! - the answers against NumPy's as tests/rate_trees.rs: f32 and int8-unpacked within 1e-5, int8-computed within
//!   1e-3 (target-unit numbers relative to max(1, |v|); the network part differs by CPU);
//! - `logits` stay the network outputs; no `answer*` call answers such a file without its base;
//! - every damaged file in linear_base_refused.json is refused at load, in every mode.

use serde_json::Value as J;
use std::path::PathBuf;
use tfp_rt::{csv, Mode, Model, Output, Records, Threads, Value};

fn fixture(name: &str) -> J {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).parent().unwrap().join("quant/fixtures").join(name);
    let t = std::fs::read_to_string(&p).unwrap_or_else(|_| panic!("{} missing (a committed fixture)", p.display()));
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

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// (max |d logit|, max |d answer| relative to max(1, |v|)) against NumPy's answers.
fn compare(o: &Output, r: &J) -> (f64, f64) {
    let dz = max_abs(&f64s(&o.logits), &flat(&r["logits"]), false);
    let d = max_abs(&o.mean, &flat(&r["mean"]), true)
        .max(max_abs(&o.median, &flat(&r["median"]), true))
        .max(max_abs(&o.q9, &flat(&r["q9"]), true))
        .max(max_abs(&o.prediction, &flat(&r["prediction"]), true))
        .max(max_abs(&o.range80, &flat(&r["range80"]), true));
    (dz, d)
}

/// FORMAT.md's answer written out, applied to this runtime's own network outputs `o.logits` and base `b`: true when
/// every answer equals it bit for bit.
fn formula_holds(m: &Model, o: &Output, b: &[f64]) -> bool {
    let mf = &m.manifest;
    let st = &mf["student"];
    let (sc, mu) = (st["target_scale"].as_f64().unwrap(), st["target_mean"].as_f64().unwrap());
    let s = mf.get("range80").and_then(|r| r.get("scale")).and_then(|v| v.as_f64()).unwrap_or(1.0);
    let median_point = mf.get("point").and_then(|v| v.as_str()) == Some("median");
    let no = o.n_out;
    let mut ok = o.mean.len() == o.n && o.q9.len() == 9 * o.n && o.range80.len() == 2 * o.n;
    for r in 0..o.n {
        let z = &o.logits[r * no..(r + 1) * no];
        let mean = (z[0] as f64 * sc + mu) + b[r];
        let mut q: Vec<f32> = z[1..10].to_vec();
        q.sort_by(|a, b| a.total_cmp(b));
        let q: Vec<f64> = q.iter().map(|&v| (v as f64 * sc + mu) + b[r]).collect();
        let med = q[4];
        let range = [med - s * (med - q[0]), med + s * (q[8] - med)];
        ok &= o.mean[r].to_bits() == mean.to_bits() && o.median[r].to_bits() == med.to_bits()
            && bits(&o.q9[9 * r..9 * r + 9]) == bits(&q) && bits(&o.range80[2 * r..2 * r + 2]) == bits(&range)
            && o.prediction[r].to_bits() == if median_point { med } else { mean }.to_bits();
    }
    ok
}

#[test]
fn linear_base_fixture_parity() {
    let doc = fixture("linear_base.json");
    assert_eq!(doc["format"], "tfp-linear-base-fixture-v1");
    let (mut fails, mut runs) = (vec![], 0);
    let mut worst = [0f64; 3];
    let cases = doc["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 2);
    for c in cases {
        let name = c["name"].as_str().unwrap();
        assert_eq!(c["task"], "regression");
        let rows = csv::records(c["csv"].as_str().unwrap());
        assert_eq!(rows.rows.len() as u64, c["n_rows"].as_u64().unwrap(), "{name}: rows");
        let want_base = flat(&c["base_outputs"]);
        assert_eq!(want_base.len(), rows.rows.len(), "{name}: one base per row");
        let f32b = unhex(c["f32_hex"].as_str().unwrap());
        let i8b = unhex(c["int8_hex"].as_str().unwrap());
        let jf32 = serde_json::to_vec(&c["json_f32"]).unwrap();
        let ji8 = serde_json::to_vec(&c["json_int8_unpacked"]).unwrap();
        for (mode, bytes, key, what) in [
            (Mode::F32, &f32b, "f32", "tfpb f32"),
            (Mode::Int8Unpacked, &i8b, "int8_unpacked", "tfpb int8 unpacked"),
            (Mode::Int8Computed, &i8b, "int8_computed", "tfpb int8 computed"),
            (Mode::Int8Resident, &i8b, "int8_unpacked", "tfpb int8 resident (SDK)"),
            (Mode::Int8Unpacked, &f32b, "int8_unpacked", "tfpb f32 as int8 unpacked"),
            (Mode::Int8Computed, &f32b, "int8_computed", "tfpb f32 as int8 computed"),
            (Mode::F32, &jf32, "f32", "json f32"),
            (Mode::F32, &ji8, "int8_unpacked", "json int8 unpacked"),
        ] {
            let m = Model::from_bytes(bytes, mode).unwrap_or_else(|e| panic!("{name}/{what}: {}", e.0));
            let lb = m.base.as_ref().unwrap_or_else(|| panic!("{name}/{what}: no section"));
            assert!(m.rate.is_none() && m.patterns.is_none());
            assert!(m.quantized().iter().all(|q| !q.starts_with("rate.")), "{name}/{what}: a rate array quantized");
            let b1 = m.base_outputs(&rows, Threads::One).unwrap().unwrap();
            let ba = m.base_outputs(&rows, Threads::All).unwrap().unwrap();
            // the base: bit for bit NumPy's, whatever the threads
            assert_eq!(bits(&b1), bits(&want_base), "{name}/{what}: the base differs from NumPy's");
            assert_eq!(bits(&ba), bits(&want_base), "{name}/{what}: threads change the base");
            // one row at a time gives the same base
            let plan = lb.plan(&rows.header);
            for r in 0..rows.rows.len() {
                assert_eq!(lb.row(&plan, &rows, r).unwrap().to_bits(), want_base[r].to_bits(), "{name}/{what}: row {r}");
            }
            let o = m.predict(&rows, Threads::All).unwrap();
            let o1 = m.predict(&rows, Threads::One).unwrap();
            assert_eq!(o.logits, o1.logits, "{name}/{what}: threads change the answers");
            assert_eq!(bits(&o.mean), bits(&o1.mean), "{name}/{what}: threads change the answers");
            assert_eq!(bits(&o.q9), bits(&o1.q9), "{name}/{what}: threads change the answers");
            // logits stay the network outputs
            assert_eq!(o.logits, m.logits(&rows, Threads::One), "{name}/{what}: logits are not the network outputs");
            assert!(o.quantiles_available);
            let formula = formula_holds(&m, &o, &b1);
            let (dz, dn) = compare(&o, &c["answers"][key]);
            let bar = if mode == Mode::Int8Computed { 1e-3 } else { 1e-5 };
            let ok = formula && dz < bar && dn < bar;
            let slot = match mode { Mode::F32 => 0, Mode::Int8Unpacked | Mode::Int8Resident => 1, Mode::Int8Computed => 2 };
            worst[slot] = worst[slot].max(dz.max(dn));
            println!("{name:<19} {what:<28} base exact  formula exact {formula}  |dz| {dz:.2e}  |d answer| {dn:.2e}{}",
                     if ok { "" } else { "  FAIL" });
            if !ok { fails.push(format!("{name}/{what}")); }
            runs += 1;
        }
    }
    println!("{runs} runs; worst |d| f32 {:.2e} int8-unpacked {:.2e} int8-computed {:.2e}", worst[0], worst[1], worst[2]);
    assert!(fails.is_empty(), "linear-base parity failed: {fails:?}");
    assert_eq!(runs, 8 * cases.len());   // every case in all 8 mode / container runs
}

#[test]
fn the_base_is_required_and_only_for_the_section() {
    let doc = fixture("linear_base.json");
    for c in doc["cases"].as_array().unwrap() {
        let rows = csv::records(c["csv"].as_str().unwrap());
        let m = Model::from_bytes(&unhex(c["f32_hex"].as_str().unwrap()), Mode::F32).unwrap();
        let z = m.logits(&rows, Threads::One);
        // no answer without the base: it would be the difference
        assert!(m.answer(z.clone(), None).is_err(), "a linear-base file answered without its base");
        assert!(m.answer_groups(z.clone(), None, None).is_err());
        assert!(m.answer_rate(z.clone(), None, None, None).is_err());
        assert!(m.answer_sections(z.clone(), None, None, None, None).is_err());
        assert!(m.answer_base(z.clone(), None, None, None, None, None).is_err());
        let b = m.base_outputs(&rows, Threads::One).unwrap().unwrap();
        assert!(m.answer_base(z.clone(), None, None, None, None, Some(b[1..].to_vec())).is_err(), "wrong base shape");
        let mut bad = b.clone();
        bad[0] = f64::NAN;
        assert!(m.answer_base(z.clone(), None, None, None, None, Some(bad)).is_err(), "nonfinite base");
        assert!(m.answer_base(z.clone(), None, None, Some(vec![0.0; rows.rows.len()]), None, Some(b.clone())).is_err(),
                "tree outputs on a linear-base file");
        let o = m.answer_base(z, None, None, None, None, Some(b)).unwrap();
        assert_eq!(bits(&o.prediction), bits(&m.predict(&rows, Threads::One).unwrap().prediction));
    }
    // a file without the section: no base, and none accepted
    let v5 = fixture("v5.json");
    let c = &v5["cases"][0];
    let rows = csv::records(c["csv"].as_str().unwrap());
    let m = Model::from_bytes(&unhex(c["f32_hex"].as_str().unwrap()), Mode::F32).unwrap();
    assert!(m.base.is_none());
    assert!(m.base_outputs(&rows, Threads::All).unwrap().is_none());
    let z = m.logits(&rows, Threads::One);
    assert!(m.answer_base(z, None, None, None, None, Some(vec![0.0; rows.rows.len()])).is_err(),
            "a base on a file without the section");
}

#[test]
fn cells_read_as_a_number_column_reads_them() {
    let doc = fixture("linear_base.json");
    let c = &doc["cases"][0];
    let m = Model::from_bytes(&unhex(c["f32_hex"].as_str().unwrap()), Mode::F32).unwrap();
    let lb = m.base.as_ref().unwrap();
    let k = lb.names.len();
    assert_eq!(k, 2);
    let base = |x: [f64; 2]| {
        let mut b = lb.bias;
        for j in 0..k { b = b + lb.weights[j] * x[j]; }
        b
    };
    // in-memory rows: every cell kind for the first section column, the second column absent from the rows (missing)
    let cells: Vec<(Value, f64)> = vec![
        (Value::Missing, lb.fill[0]),
        (Value::Str("".into()), lb.fill[0]),
        (Value::Str("  n/a ".into()), lb.fill[0]),
        (Value::Str("inf".into()), lb.fill[0]),
        (Value::Str("nan".into()), lb.fill[0]),
        (Value::Num(f64::INFINITY), lb.fill[0]),
        (Value::Num(f64::NAN), lb.fill[0]),
        (Value::Str(" TRUE ".into()), 1.0),
        (Value::Str("false".into()), 0.0),
        (Value::Bool(true), 1.0),
        (Value::Int(-7), -7.0),
        (Value::Num(0.1), 0.1),
        (Value::Str("1_000.5e-1".into()), 100.05),
        (Value::Str("0.1".into()), 0.1),
    ];
    let rows = Records { header: vec![lb.names[0].clone()], rows: cells.iter().map(|(v, _)| vec![v.clone()]).collect() };
    let got = m.base_outputs(&rows, Threads::One).unwrap().unwrap();
    for (r, (v, x)) in cells.iter().enumerate() {
        assert_eq!(got[r].to_bits(), base([*x, lb.fill[1]]).to_bits(), "row {r}: {v:?}");
    }
    // the answers move by the base: against the same networks' answers with a zero base
    let rows = csv::records(c["csv"].as_str().unwrap());
    let z = m.logits(&rows, Threads::One);
    let b = m.base_outputs(&rows, Threads::One).unwrap().unwrap();
    let with = m.answer_base(z.clone(), None, None, None, None, Some(b.clone())).unwrap();
    let zero = m.answer_base(z, None, None, None, None, Some(vec![0.0; b.len()])).unwrap();
    for r in 0..b.len() {
        let tol = 1e-9 * b[r].abs().max(1.0);
        assert!((with.mean[r] - zero.mean[r] - b[r]).abs() <= tol);
        assert!((with.median[r] - zero.median[r] - b[r]).abs() <= tol);
        assert!((with.range80[2 * r] - zero.range80[2 * r] - b[r]).abs() <= tol);
        assert!((with.range80[2 * r + 1] - zero.range80[2 * r + 1] - b[r]).abs() <= tol);
    }
    // a non-finite base is an error for the request
    let huge = csv::records(&format!("{},{}\n1e308,1e308\n", lb.names[0], lb.names[1]));
    assert!(m.base_outputs(&huge, Threads::One).is_err(), "a nonfinite base was returned");
    assert!(m.predict(&huge, Threads::All).is_err(), "a request with a nonfinite base was answered");
}

#[test]
fn damaged_linear_base_files_are_refused() {
    let doc = fixture("linear_base_refused.json");
    let files = doc["refused"].as_array().unwrap();
    assert_eq!(files.len(), 20);
    for f in files {
        let name = f["name"].as_str().unwrap();
        if name == "spec" {
            // Historical 0.12 fixture used "tfp-linear-base/2" as an unknown spec; 0.15 defines tfp-linear-base/2.
            continue;
        }
        let bytes = unhex(f["f32_hex"].as_str().unwrap());
        for mode in [Mode::F32, Mode::Int8Unpacked, Mode::Int8Computed, Mode::Int8Resident] {
            match Model::from_bytes(&bytes, mode) {
                Ok(_) => panic!("{name} ({}) loaded in {mode:?}", f["why"]),
                Err(e) => if mode == Mode::F32 { println!("{name:<20} refused: {}", e.0) },
            }
        }
    }
    // Verify unknown future spec "tfp-linear-base/3" is refused in every mode.
    let mut bad_spec = fixture("linear_base.json")["cases"][0]["json_f32"].clone();
    bad_spec["manifest"]["linear_base"]["spec"] = serde_json::json!("tfp-linear-base/3");
    let bad_bytes = serde_json::to_vec(&bad_spec).unwrap();
    for mode in [Mode::F32, Mode::Int8Unpacked, Mode::Int8Computed, Mode::Int8Resident] {
        assert!(Model::from_bytes(&bad_bytes, mode).is_err(), "tfp-linear-base/3 loaded in {mode:?}");
    }
    println!("{} damaged files refused in every mode", files.len());
}

#[test]
fn a_file_carries_the_linear_base_or_rate_trees_not_both() {
    // the json container of a good file, its manifest edited (no checksum to redo)
    let doc = fixture("linear_base.json");
    let good = &doc["cases"][0]["json_f32"];
    assert!(Model::from_bytes(&serde_json::to_vec(good).unwrap(), Mode::F32).is_ok());
    let section = fixture("rate_trees.json")["cases"].as_array().unwrap().iter()
        .find(|c| c["task"] == "regression").expect("a regression rate-trees case")["json_f32"]["manifest"]["rate_trees"].clone();
    assert!(section.is_object());
    let mut both = good.clone();
    both["manifest"]["rate_trees"] = section;
    for mode in [Mode::F32, Mode::Int8Unpacked, Mode::Int8Computed, Mode::Int8Resident] {
        let e = Model::from_bytes(&serde_json::to_vec(&both).unwrap(), mode).err().expect("both sections loaded");
        assert!(e.0.contains("not both"), "refused for another reason: {}", e.0);
    }
    // other tasks and formats cannot carry the section
    for (key, value) in [("task", "count"), ("format", "tfp-model-v3"), ("target_transform", "log1p")] {
        let mut bad = good.clone();
        bad["manifest"][key] = J::String(value.into());
        assert!(Model::from_bytes(&serde_json::to_vec(&bad).unwrap(), Mode::F32).is_err(), "{key} {value} loaded");
    }
}
