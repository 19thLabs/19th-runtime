//! Integer-only files (0.4.4, `the .tfpb exporter --int-only`; src/intonly.rs). On the committed fixture
//! runtimes/quant/fixtures/int_only.json (runtimes/quant/make_int_fixture.py: every multi.json model converted, its raw
//! rows, the encoded rows plus edge rows, and NumPy's integer scores):
//!   - the scores are bit-identical to NumPy's (encoded rows, raw rows on one thread and on all threads, one row at a
//!     time), their FNV-1a 64 matches, and so do the device softmax weights;
//!   - the answers (host side) match NumPy's int_only.IntOnly.predict;
//!   - damaged or out-of-bound files are refused, and the float and integer loaders refuse each other's files.

use serde_json::Value as J;
use std::path::PathBuf;
use tfp_rt::intonly::{fnv1a64, is_int_file, IntModel};
use tfp_rt::{csv, Mode, Model, Threads};

fn fixture() -> J {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).parent().unwrap().join("quant/fixtures/int_only.json");
    let t = std::fs::read_to_string(&p)
        .unwrap_or_else(|_| panic!("{} missing: run python3.13 runtimes/quant/make_int_fixture.py", p.display()));
    serde_json::from_str(&t).unwrap()
}

fn unhex(s: &str) -> Vec<u8> {
    let v = |c: u8| match c {
        b'0'..=b'9' => c - b'0',
        b'a'..=b'f' => c - b'a' + 10,
        _ => panic!("not hex"),
    };
    s.as_bytes().chunks(2).map(|p| (v(p[0]) << 4) | v(p[1])).collect()
}

fn xenc(v: &J) -> Vec<f32> {
    v.as_array().unwrap().iter().flat_map(|r| r.as_array().unwrap().iter()).map(|x| match x {
        J::String(s) if s == "NaN" => f32::NAN,
        J::String(s) if s == "Infinity" => f32::INFINITY,
        J::String(s) if s == "-Infinity" => f32::NEG_INFINITY,
        _ => x.as_f64().unwrap() as f32,
    }).collect()
}

fn ints(v: &J) -> Vec<i64> {
    v.as_array().unwrap().iter().flat_map(|r| r.as_array().unwrap().iter()).map(|x| x.as_i64().unwrap()).collect()
}

fn floats(v: &J) -> Vec<f64> {
    fn rec(v: &J, o: &mut Vec<f64>) {
        match v {
            J::Array(a) => a.iter().for_each(|x| rec(x, o)),
            J::Number(n) => o.push(n.as_f64().unwrap()),
            _ => {}
        }
    }
    let mut o = vec![];
    rec(v, &mut o);
    o
}

#[test]
fn scores_bit_identical_to_numpy() {
    let f = fixture();
    let cases = f["cases"].as_array().unwrap();
    assert!(cases.len() >= 11);
    for c in cases {
        let name = c["name"].as_str().unwrap();
        let bytes = unhex(c["int_hex"].as_str().unwrap());
        assert!(is_int_file(&bytes));
        let m = IntModel::from_bytes(&bytes).unwrap_or_else(|e| panic!("{name}: {e}"));
        let want: Vec<i32> = ints(&c["scores"]).into_iter().map(|v| v as i32).collect();
        let x = xenc(&c["x_enc"]);
        let n = x.len() / m.width();
        let got = m.scores_enc(&x, n);
        assert_eq!(got, want, "{name}: scores from the encoded rows");
        assert_eq!(format!("{:016x}", fnv1a64(&got)), c["fnv1a64"].as_str().unwrap(), "{name}: hash");
        let rows = csv::records(c["csv"].as_str().unwrap());
        let nr = c["n_rows"].as_u64().unwrap() as usize;
        let no = m.n_out();
        assert_eq!(rows.rows.len(), nr);
        assert_eq!(m.scores(&rows, Threads::One), want[..nr * no], "{name}: raw rows, one thread");
        assert_eq!(m.scores(&rows, Threads::All), want[..nr * no], "{name}: raw rows, all threads");
        let plan = m.plan(&rows.header);
        let mut s = m.scratch_one();
        let mut one = vec![0i32; no];
        for r in 0..nr {
            m.scores_block(&plan, &rows, r, 1, &mut s, &mut one);
            assert_eq!(one, want[r * no..(r + 1) * no], "{name}: row {r} alone");
        }
        if let Some(e) = c.get("exp2") {
            let w: Vec<u32> = m.device_weights(&got);
            assert_eq!(w.iter().map(|&v| v as i64).collect::<Vec<_>>(), ints(e), "{name}: device softmax weights");
        }
        println!("{name}: {} rows ({} raw) x {no}: bit-identical, fnv1a64 {:016x}", n, nr, fnv1a64(&got));
    }
}

#[test]
fn answers_match_numpy() {
    let f = fixture();
    for c in f["cases"].as_array().unwrap() {
        let name = c["name"].as_str().unwrap();
        let m = IntModel::from_bytes(&unhex(c["int_hex"].as_str().unwrap())).unwrap();
        let rows = csv::records(c["csv"].as_str().unwrap());
        let o = m.predict(&rows, Threads::All).unwrap();
        let a = &c["answers"];
        let close = |got: &[f64], want: &[f64], what: &str| {
            assert_eq!(got.len(), want.len(), "{name}: {what} length");
            for (g, w) in got.iter().zip(want) {
                assert!((g - w).abs() <= 1e-5 * w.abs().max(1.0), "{name}: {what} {g} vs {w}");
            }
        };
        if let Some(p) = a.get("probabilities") {
            close(&o.probabilities.iter().map(|&v| v as f64).collect::<Vec<_>>(), &floats(p), "probabilities");
        }
        if let Some(l) = a.get("label") {
            let classes = m.classes().unwrap();
            let want: Vec<&str> = l.as_array().unwrap().iter().map(|v| v.as_str().unwrap()).collect();
            let got: Vec<&str> = o.label.iter().map(|&i| classes[i].as_str()).collect();
            assert_eq!(got, want, "{name}: labels");
        }
        for (k, v) in [("prediction", &o.prediction), ("mean", &o.mean), ("score", &o.score), ("expected_grade", &o.expected_grade)] {
            if let Some(w) = a.get(k) {
                close(v, &floats(w), k);
            }
        }
        if let Some(r) = a.get("rank") {
            assert_eq!(o.rank.iter().map(|&v| v as f64).collect::<Vec<_>>(), floats(r), "{name}: ranks");
        }
    }
}

fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            crc = if crc & 1 != 0 { 0xEDB8_8320 ^ (crc >> 1) } else { crc >> 1 };
        }
    }
    !crc
}

/// The file with one int32 of an array replaced (header CRC recomputed).
fn patch_i32(bytes: &[u8], array: &str, index: usize, value: i32) -> Vec<u8> {
    let hlen = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
    let doff = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
    let h: J = serde_json::from_slice(&bytes[16..16 + hlen]).unwrap();
    let off = h["arrays"][array]["offset"].as_u64().unwrap() as usize + 4 * index;
    let mut b = bytes.to_vec();
    b[doff + off..doff + off + 4].copy_from_slice(&value.to_le_bytes());
    let crc = crc32(&b[doff..]);
    let old = h["data_crc32"].as_u64().unwrap();
    let mut hs = String::from_utf8(bytes[16..16 + hlen].to_vec()).unwrap();
    let (a, z) = (format!("\"data_crc32\":{old}"), format!("\"data_crc32\":{crc}"));
    assert!(hs.contains(&a));
    hs = hs.replace(&a, &z);
    let mut out = bytes[..8].to_vec();
    out.extend_from_slice(&(hs.len() as u32).to_le_bytes());
    let doff2 = (16 + hs.len()).div_ceil(64) * 64;
    out.extend_from_slice(&(doff2 as u32).to_le_bytes());
    out.extend_from_slice(hs.as_bytes());
    out.resize(doff2, 0);
    out.extend_from_slice(&b[doff..]);
    out
}

#[test]
fn refuses_damaged_and_foreign_files() {
    let f = fixture();
    let c = &f["cases"][0];
    let good = unhex(c["int_hex"].as_str().unwrap());
    // a flipped data byte
    let mut bad = good.clone();
    let n = bad.len();
    bad[n - 100] ^= 0x40;
    assert!(IntModel::from_bytes(&bad).err().unwrap().0.contains("CRC"));
    // a bias that would overflow int32 sums: refused by the load-time bound check
    let tampered = patch_i32(&good, "hidden0.rescale", 0, i32::MAX);
    let e = IntModel::from_bytes(&tampered).err().expect("refused").0;
    assert!(e.contains("overflow"), "{e}");
    // a multiplier past 2^22
    let tampered = patch_i32(&good, "head.rescale", 1, 1 << 23);
    assert!(IntModel::from_bytes(&tampered).is_err());
    // the float loader refuses an integer file, and the integer loader a float file
    assert!(Model::from_bytes(&good, Mode::F32).is_err());
    let multi: J = serde_json::from_str(&std::fs::read_to_string(
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).parent().unwrap().join("quant/fixtures/multi.json")).unwrap()).unwrap();
    let float = unhex(multi["cases"][0]["f32_hex"].as_str().unwrap());
    assert!(!is_int_file(&float));
    assert!(IntModel::from_bytes(&float).is_err());
}
