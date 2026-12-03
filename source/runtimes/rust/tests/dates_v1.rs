//! tfp-datetime/1 (0.4.6): the four admission rules over the tool's date parser, checked bit for bit against
//! reference G1 vectors (byte copy, sha256 asserted) and the SDK-side extra vectors, which hold the six cells where
//! %f microseconds must become seconds with one correct rounding (dates::micros_to_seconds).

use serde_json::Value as J;
use std::path::PathBuf;
use tfp_rt::dates::{
    classify_v1, date_part, micros_to_seconds, numeric_offset, offset_v1, parse_datetime_v1, DateStatus, Part,
    DATE_FORMATS, MAX_SECONDS, MIN_SECONDS,
};
use tfp_rt::text::Cell;

const G1_SHA256: &str = "aa5866f3a59fcc39ce4ff59ac1d575f2062585cc3ec176d82cf054970cc6616a";
const EXTRA_SHA256: &str = "0ad5c84d37b87816e5e8b4748fd7bd831dbeb186ad020e237777b1c4b48a67c7";

/// SHA-256 (FIPS 180-4), so the test needs no extra crate: the runtime's lock stays as tested (lock.sh).
fn sha256(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98,
        0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786,
        0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8,
        0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
        0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819,
        0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a,
        0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] =
        [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19];
    let mut msg = data.to_vec();
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend(((data.len() as u64) * 8).to_be_bytes());
    for block in msg.chunks(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes(block[i * 4..i * 4 + 4].try_into().unwrap());
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let mut v = h;
        for i in 0..64 {
            let s1 = v[4].rotate_right(6) ^ v[4].rotate_right(11) ^ v[4].rotate_right(25);
            let ch = (v[4] & v[5]) ^ (!v[4] & v[6]);
            let t1 = v[7].wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = v[0].rotate_right(2) ^ v[0].rotate_right(13) ^ v[0].rotate_right(22);
            let maj = (v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]);
            let t2 = s0.wrapping_add(maj);
            v = [t1.wrapping_add(t2), v[0], v[1], v[2], v[3].wrapping_add(t1), v[4], v[5], v[6]];
        }
        for (a, b) in h.iter_mut().zip(v) {
            *a = a.wrapping_add(b);
        }
    }
    h.iter().map(|x| format!("{x:08x}")).collect()
}

fn vectors(name: &str, sha: &str) -> J {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../conformance/datetime").join(name);
    let bytes = std::fs::read(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
    assert_eq!(sha256(&bytes), sha, "{name} is not the pinned byte copy");
    serde_json::from_slice(&bytes).unwrap()
}

fn cell(v: &J) -> Cell<'_> {
    match v {
        J::Null => Cell::Missing,
        J::String(s) => Cell::Str(s),
        J::Bool(b) => Cell::Bool(*b),
        J::Number(x) if x.is_i64() => Cell::Int(x.as_i64().unwrap()),
        J::Number(x) => Cell::Num(x.as_f64().unwrap()),
        other => panic!("not a scalar cell: {other}"),
    }
}

/// Every case of a G1-shaped file: status, then seconds and every part bit for bit.
fn check(doc: &J) -> usize {
    let parts: Vec<(String, Part)> = doc["parts"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| (p.as_str().unwrap().to_string(), Part::parse(p.as_str().unwrap()).unwrap()))
        .collect();
    let mut bad = Vec::new();
    let mut n = 0;
    for case in doc["cases"].as_array().unwrap() {
        if case.get("absent").is_some() {
            continue; // an absent column is a request error before the parser (the SDK's contract)
        }
        n += 1;
        let formats: Vec<&str> = case["formats"].as_array().unwrap().iter().map(|f| f.as_str().unwrap()).collect();
        let c = cell(&case["value"]);
        let got = classify_v1(c, &formats);
        let want = case["status"].as_str().unwrap();
        let same = match (got, want) {
            (DateStatus::Missing, "missing") | (DateStatus::Invalid, "invalid") | (DateStatus::Offset, "offset") => true,
            (DateStatus::Valid(sec), "valid") => {
                sec.to_bits() == case["seconds"].as_f64().unwrap().to_bits()
                    && parts.iter().all(|(name, p)| {
                        date_part(sec, *p).to_bits() == case["parts"][name].as_f64().unwrap().to_bits()
                    })
            }
            _ => false,
        };
        // The cheap offset test and the reading the runtime uses agree with the classification.
        let read = parse_datetime_v1(c, &formats);
        let consistent = offset_v1(c) == (got == DateStatus::Offset)
            && match got {
                DateStatus::Valid(sec) => read.to_bits() == sec.to_bits(),
                _ => read.is_nan(),
            };
        if !same || !consistent {
            bad.push(format!("{} {formats:?}: got {got:?}, want {want} {}", case["value"], case["seconds"]));
        }
    }
    assert!(bad.is_empty(), "{} of {n} cells differ:\n{}", bad.len(), bad.join("\n"));
    n
}

#[test]
fn g1_vectors_bit_for_bit() {
    let doc = vectors("tfp_datetime_v1_vectors.json", G1_SHA256);
    assert_eq!(doc["parser"], "tfp-datetime/1");
    assert_eq!(doc["cases"].as_array().unwrap().len(), 435);
    assert_eq!(check(&doc), 430); // and 5 absent-column cases, which the SDK's contract refuses before parsing
}

#[test]
fn extra_vectors_bit_for_bit_including_microsecond_rounding() {
    let doc = vectors("tfp_datetime_v1_extra.json", EXTRA_SHA256);
    assert!(check(&doc) >= 600);
    let cases = doc["cases"].as_array().unwrap();
    let rounding = doc["micros_rounding"].as_array().unwrap();
    assert_eq!(rounding.len(), 6);
    for r in rounding {
        let case = &cases[r["case"].as_u64().unwrap() as usize];
        let formats: Vec<&str> = case["formats"].as_array().unwrap().iter().map(|f| f.as_str().unwrap()).collect();
        assert!(formats.iter().any(|f| f.ends_with("%f")), "{case}");
        let want = case["seconds"].as_f64().unwrap();
        let double = r["double_rounded_seconds"].as_f64().unwrap();
        assert_ne!(want.to_bits(), double.to_bits());
        assert!((want - double).abs() <= 2.0 * f64::EPSILON * want.abs(), "one ulp apart: {want} {double}");
        assert_eq!(classify_v1(cell(&case["value"]), &formats), DateStatus::Valid(want));
    }
}

/// Exactly a / 10^6 against the midpoint of two neighbouring doubles: Less, Equal or Greater.
fn cmp_mid(a: u128, lo: f64, hi: f64) -> std::cmp::Ordering {
    let split = |x: f64| {
        let bits = x.to_bits();
        let exp = ((bits >> 52) & 0x7ff) as i32;
        let frac = (bits & ((1u64 << 52) - 1)) as u128;
        (frac | (1u128 << 52), exp - 1075) // normal numbers only
    };
    let ((ml, el), (mh, eh)) = (split(lo), split(hi));
    let e = el.min(eh);
    let mid = (ml << (el - e)) + (mh << (eh - e)); // mid = this * 2^(e - 1)
    assert!(e <= 1, "only fractional spacings are reached here");
    (a << (1 - e)).cmp(&(mid * 1_000_000))
}

#[test]
fn micros_to_seconds_is_one_correct_rounding() {
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut checked = 0;
    for i in 0..200_000u64 {
        // Microsecond counts of years 0001-9999 (|n| < 2^58), most of them beyond 2^53 where one rounding matters.
        let bits = 53 + (i % 6) as u32;
        let a = ((next() as u128) & ((1u128 << bits) - 1)) | (1u128 << (bits - 1));
        for n in [a as i128, -(a as i128)] {
            let got = micros_to_seconds(n);
            assert_eq!(got.is_sign_negative(), n < 0);
            let r = got.abs();
            let (prev, succ) = (f64::from_bits(r.to_bits() - 1), f64::from_bits(r.to_bits() + 1));
            let below = cmp_mid(a, prev, r);
            let above = cmp_mid(a, r, succ);
            let even = r.to_bits() & 1 == 0;
            assert!(
                (below.is_gt() || (below.is_eq() && even)) && (above.is_lt() || (above.is_eq() && even)),
                "{n} us -> {got}"
            );
            checked += 1;
        }
    }
    assert_eq!(checked, 400_000);
    // Below 2^53 microseconds the plain division is already one rounding.
    for n in [1i128, 999_999, 1_705_314_600_123_456, (1 << 53) - 1, -(1 << 53) + 1] {
        assert_eq!(micros_to_seconds(n).to_bits(), (n as f64 / 1e6).to_bits());
    }
    // The design's two fuzz examples (DESIGN 1.5).
    let us = |s: &str| {
        let c: Vec<char> = s.chars().collect();
        tfp_rt::dates::strptime_seconds(&c, "%Y-%m-%d %H:%M:%S.%f").unwrap()
    };
    assert_eq!(us("1600-01-01 00:00:00.000001"), -11676095999.999998);
    assert_eq!(format!("{}", us("2300-06-15 12:00:00.123457")), "10428091200.123457");
}

#[test]
fn numeric_offsets_and_bounds() {
    for (s, offset) in [
        ("2024-01-15T10:30:00+05:30", true),
        ("2024-01-15 10:30:00 -0500", true),
        ("2024-01-15T10+05", true),
        ("2024-01-15t10+05", true),
        ("2024-01-15T10:30:00+00:30", true),
        ("2024-01-15T10:30:00.5-03:00", true),
        ("2024-01-15T10:30:00.123+01", true),
        ("2024-01-15T10:30:00\x1f-0800", true),
        ("2024-01-15T10:30:00+00:00", false),
        ("2024-01-15T10:30:00+0000", false),
        ("2024-01-15T10:30:00+00", false),
        ("2024-01-15T10:30:00-00:00", false),
        ("2024-01-15T10+00", false),
        ("2024-01-15T10:30:00+5", false),
        ("2024-01-15T10:30:00+05:3", false),
        ("2024-01-15+05:00", false),
        ("2024-01-15 +05:00", false),
        ("+05:00", false),
        ("10:30:00+05:00", true),
        ("", false),
    ] {
        assert_eq!(numeric_offset(s), offset, "{s:?}");
    }
    // Stripped first (Python str.strip): Unicode spaces around the text do not hide an offset.
    assert!(offset_v1(Cell::Str("\u{a0}2024-01-15T10:30:00+05:30\u{3000}")));
    assert!(!offset_v1(Cell::Int(5)));
    let iso: [&str; 0] = [];
    assert_eq!(classify_v1(Cell::Str("0001-01-01"), &iso), DateStatus::Valid(MIN_SECONDS));
    assert_eq!(classify_v1(Cell::Str("9999-12-31T23:59:59.999999"), &iso), DateStatus::Invalid);
    assert_eq!(classify_v1(Cell::Str("0000-01-01"), &iso), DateStatus::Invalid);
    assert_eq!(classify_v1(Cell::Str(" NaT "), &iso), DateStatus::Missing);
    assert_eq!(classify_v1(Cell::Num(f64::NAN), &iso), DateStatus::Missing);
    assert_eq!(classify_v1(Cell::Num(1.5), &iso), DateStatus::Invalid);
    assert_eq!(classify_v1(Cell::Bool(true), &iso), DateStatus::Invalid);
    assert_eq!(classify_v1(Cell::Str("Today"), &iso), DateStatus::Invalid);
    assert_eq!(classify_v1(Cell::Str("2024-01-15T10+05"), &iso), DateStatus::Offset);
    assert!(MAX_SECONDS > 0.0);
    assert_eq!(DATE_FORMATS.len(), 17);
}

/// A model's date column reads under tfp-datetime/1 once switched, and the tool's legacy reading stays the default.
#[test]
fn prep_switch_reads_dates_under_the_v1_rule() {
    use tfp_rt::prep::{Prep, Records};
    use tfp_rt::text::Value;
    let m: J = serde_json::from_str(
        r#"{"format":"tfp-model-v2","columns":[{"name":"d","kind":"datetime","formats":["%Y-%m-%d"],
            "parts":["epoch_days","year","month","day","dayofweek"]}],
            "impute":{"numeric":[0,1,2,3,4],"median":[1.0,2.0,3.0,4.0,5.0],"indicators":[0]}}"#,
    )
    .unwrap();
    let rows = Records {
        header: vec!["d".into()],
        rows: ["2024-01-15", "today", "10000-01-01", "2024-01-15T10:30:00"]
            .iter()
            .map(|s| vec![Value::Str(s.to_string())])
            .chain([vec![Value::Int(20240115)]])
            .collect(),
    };
    let read = |prep: &Prep| {
        let plan = prep.plan(&rows.header);
        let mut s = prep.scratch();
        (0..5)
            .map(|r| {
                let mut out = vec![0f32; prep.width];
                prep.row(&plan, &rows, r, &mut s, &mut out);
                out
            })
            .collect::<Vec<_>>()
    };
    let legacy = read(&Prep::from_manifest(&m).unwrap());
    let mut v1 = Prep::from_manifest(&m).unwrap();
    v1.set_datetime_v1();
    let v1 = read(&v1);
    let missing = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 1.0];
    assert_eq!(v1[0], legacy[0]);
    assert_eq!(v1[0][5], 0.0);
    assert_eq!(legacy[1][5], 0.0, "the tool reads today as today");
    assert_eq!(v1[1], missing, "tfp-datetime/1 reads today as missing");
    assert_eq!(v1[2], missing);
    assert_eq!(v1[3], legacy[3]);
    assert_eq!(v1[4], missing);
}

/// Differential fuzz: TFP_DATETIME_VECTORS=<a G1-shaped file> checks every cell of it the same way, for example the
/// output of sdk-070 fuzz_datetime_v1.py (reference exporter datetime_v1.classify over the pinned parser). Skipped when unset.
#[test]
fn vectors_file_from_the_environment() {
    let Some(paths) = std::env::var_os("TFP_DATETIME_VECTORS") else { return };
    for p in std::env::split_paths(&paths) {
        let doc: J = serde_json::from_slice(&std::fs::read(&p).unwrap()).unwrap();
        let n = check(&doc);
        println!("{}: {n} cells, 0 mismatches", p.display());
    }
}
