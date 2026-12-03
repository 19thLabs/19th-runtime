//! Mode::Int8Resident: an int8 file's matrices stay int8 in memory and are widened to float32(q) * scale inside the
//! multiply, so every answer equals F32 on the dequantised weights bit for bit (every kernel, every thread count, the
//! 4-row tile and the row tail), at a quarter of the dense weight bytes. An f32 file runs exactly as F32.
//! On the committed fixtures runtimes/quant/fixtures/{mini,tasks,multi,v5,fold}.json (synthetic models).

use serde_json::Value as J;
use std::path::PathBuf;
use tfp_rt::kernels::I8Kernel;
use tfp_rt::{csv, Mode, Model, Records, Threads};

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

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// The logits of every prefix length 1..=5 and of all rows, one thread and all threads.
fn logits(m: &Model, rows: &Records) -> Vec<Vec<u32>> {
    let mut out = vec![];
    for n in (1..=5.min(rows.rows.len())).chain([rows.rows.len()]) {
        let r = Records { header: rows.header.clone(), rows: rows.rows[..n].to_vec() };
        out.push(bits(&m.try_logits(&r, Threads::One).unwrap()));
        out.push(bits(&m.try_logits(&r, Threads::All).unwrap()));
    }
    out
}

#[test]
fn resident_equals_f32_bit_for_bit() {
    let mut n = 0;
    for file in ["mini.json", "tasks.json", "multi.json", "v5.json", "fold.json"] {
        let doc = fixture(file);
        for c in doc["cases"].as_array().unwrap() {
            let name = format!("{file}/{}", c["name"].as_str().unwrap());
            let rows = csv::records(c["csv"].as_str().unwrap());
            let (f32b, i8b) = (unhex(c["f32_hex"].as_str().unwrap()), unhex(c["int8_hex"].as_str().unwrap()));

            // int8 file: resident vs the weights F32 dequantises at load (bit-identical per kernel)
            let mut reference = Model::from_bytes(&i8b, Mode::F32).unwrap();
            let mut m = Model::from_bytes(&i8b, Mode::Int8Resident).unwrap();
            assert_eq!(m.mode(), Mode::Int8Resident);
            assert!(!m.quantized().is_empty(), "{name}: no int8 matrix");
            assert!(m.weight_bytes() < reference.weight_bytes(), "{name}: resident {} >= f32 {}", m.weight_bytes(),
                    reference.weight_bytes());
            for k in I8Kernel::all_available() {
                reference.set_kernel(k);
                m.set_kernel(k);
                assert!(logits(&m, &rows) == logits(&reference, &rows), "{name}: kernel {} differs from f32", k.name());
            }
            let mut r = Model::from_bytes(&i8b, Mode::F32).unwrap();
            r.set_exact_gelu(true);
            m.set_exact_gelu(true);
            for k in I8Kernel::all_available() {
                r.set_kernel(k);
                m.set_kernel(k);
                assert!(logits(&m, &rows) == logits(&r, &rows), "{name}: exact GELU kernel {} differs from f32", k.name());
            }

            // f32 file: nothing quantised at load, F32 exactly
            let f = Model::from_bytes(&f32b, Mode::F32).unwrap();
            let fr = Model::from_bytes(&f32b, Mode::Int8Resident).unwrap();
            assert!(fr.quantized().is_empty(), "{name}: an f32 file was quantised");
            assert_eq!(fr.weight_bytes(), f.weight_bytes(), "{name}: f32 file weight bytes");
            assert!(logits(&fr, &rows) == logits(&f, &rows), "{name}: f32 file differs");
            n += 1;
        }
    }
    assert!(n >= 40, "only {n} fixture models");
}

#[test]
fn resident_mode_names() {
    for s in ["int8-resident", "int8_resident", "resident"] {
        assert_eq!(Mode::parse(s), Some(Mode::Int8Resident));
    }
    assert_eq!(Mode::Int8Resident.name(), "int8-resident");
}
