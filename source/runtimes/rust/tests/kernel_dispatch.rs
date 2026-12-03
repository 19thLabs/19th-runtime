//! Kernel dispatch parity and thread determinism: every fixture model in every mode (f32, int8-unpacked,
//! int8-resident, int8-computed) gives bit-identical outputs between one thread and all threads on every kernel this
//! CPU runs (I8Kernel::all_available), and every SIMD kernel (AVX2+FMA / AVX-512 VNNI / NEON) matches the portable
//! kernel within tight FMA/fast-GELU float32 tolerance (<= 1e-5) for every prefix length 1..=5 and all rows.
//! On the committed fixtures runtimes/quant/fixtures/{mini,tasks,multi,v5,fold}.json (synthetic models).

use serde_json::Value as J;
use std::path::PathBuf;
use tfp_rt::kernels::I8Kernel;
use tfp_rt::{csv, Mode, Model, Records, Threads};

const KERNEL_MAX_ABS_TOL: f32 = 1e-5;

fn fixture(name: &str) -> J {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).parent().unwrap().join("quant/fixtures").join(name);
    serde_json::from_str(&std::fs::read_to_string(&p).unwrap_or_else(|_| panic!("{} missing", p.display()))).unwrap()
}

fn unhex(s: &str) -> Vec<u8> {
    let v = |c: u8| match c {
        b'0'..=b'9' => c - b'0',
        b'a'..=b'f' => c - b'a' + 10,
        b'A'..=b'F' => c - b'A' + 10,
        _ => panic!("not hex: {c}"),
    };
    s.as_bytes().chunks(2).map(|p| (v(p[0]) << 4) | v(p[1])).collect()
}

/// Runs every prefix 1..=5 and all rows on Threads::One and Threads::All, asserting strict bit-identical
/// thread determinism on the active kernel and returning the float32 outputs.
fn logits(m: &Model, rows: &Records, label: &str) -> Vec<Vec<f32>> {
    let mut out = vec![];
    for n in (1..=5.min(rows.rows.len())).chain([rows.rows.len()]) {
        let r = Records { header: rows.header.clone(), rows: rows.rows[..n].to_vec() };
        let one = m.try_logits(&r, Threads::One).unwrap();
        let all = m.try_logits(&r, Threads::All).unwrap();
        assert!(
            one.len() == all.len() && one.iter().zip(&all).all(|(a, b)| a.to_bits() == b.to_bits()),
            "{label} n={n}: Threads::All differs from Threads::One"
        );
        out.push(one);
    }
    out
}

fn max_abs_diff(a: &[Vec<f32>], b: &[Vec<f32>]) -> f32 {
    assert_eq!(a.len(), b.len());
    let mut best = 0f32;
    for (va, vb) in a.iter().zip(b) {
        assert_eq!(va.len(), vb.len());
        for (&x, &y) in va.iter().zip(vb) {
            assert!(x.is_finite() && y.is_finite(), "non-finite logit: {x} vs {y}");
            best = best.max((x - y).abs());
        }
    }
    best
}

#[test]
fn every_kernel_gives_the_same_answers() {
    let kernels = I8Kernel::all_available();
    let (mut runs, mut models, mut worst_diff) = (0, 0, 0f32);
    for file in ["mini.json", "tasks.json", "multi.json", "v5.json", "fold.json"] {
        let doc = fixture(file);
        for c in doc["cases"].as_array().unwrap() {
            let name = format!("{file}/{}", c["name"].as_str().unwrap());
            let rows = csv::records(c["csv"].as_str().unwrap());
            for hex in ["f32_hex", "int8_hex"] {
                let Some(h) = c[hex].as_str() else { continue };
                let b = unhex(h);
                for mode in [Mode::F32, Mode::Int8Unpacked, Mode::Int8Resident, Mode::Int8Computed] {
                    let Ok(mut m) = Model::from_bytes(&b, mode) else { continue };
                    m.set_kernel(I8Kernel::Portable);
                    let want = logits(&m, &rows, &format!("{name} {hex} {} portable", mode.name()));
                    for &k in &kernels[1..] {
                        m.set_kernel(k);
                        let got = logits(&m, &rows, &format!("{name} {hex} {} {}", mode.name(), k.name()));
                        let d = max_abs_diff(&got, &want);
                        worst_diff = worst_diff.max(d);
                        assert!(
                            d <= KERNEL_MAX_ABS_TOL,
                            "{name} {hex} {}: kernel {} differs from portable by {d:.3e} (> {KERNEL_MAX_ABS_TOL:.1e})",
                            mode.name(),
                            k.name()
                        );
                        runs += 1;
                    }
                    models += 1;
                }
            }
        }
    }
    assert!(models >= 100, "only {models} fixture models");
    println!("{models} fixture models x modes; {runs} kernel comparisons (max |diff| {worst_diff:.2e}, kernels: {:?})",
             kernels.iter().map(|k| k.name()).collect::<Vec<_>>());
}
