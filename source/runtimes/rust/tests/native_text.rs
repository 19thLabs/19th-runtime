//! The native text section (`native_text`, `tfp-native-text-v1`; ../../FORMAT.md "The native text section"). Parity
//! with NumPy on the committed fixtures runtimes/quant/fixtures/native_text.json and native_text_cjk.json: dense layout
//! files of fake-teacher Ultra builds of synthetic text tables (a 16-projection block + logit score at 4,096 buckets; the same table
//! score-only; a score-only number table at 16,384; three classes with centred logits, score-only; tool 0.11.12: a
//! Chinese / Japanese table read with tfp-text-v2, binary and three classes, and the binary one read with
//! tfp-text-v1), each as .tfpb f32 and 8-bit, on JSON rows and on the same rows as CSV text.
//!
//! Bars:
//! - every reader output column equal to NumPy's bit for bit (float64 of the float32 value), f32 and 8-bit files, JSON
//!   and CSV rows, one thread and all;
//! - logits and answers within 1e-5 of NumPy (f32 file; 8-bit file unpacked against NumPy on the dequantised file);
//! - the text changes the answer, and a damaged section is refused at load.

use serde_json::Value as J;
use std::path::PathBuf;
use tfp_rt::native_text::NativeRows;
use tfp_rt::prep::RowSource;
use tfp_rt::text::Cell;
use tfp_rt::{csv, Mode, Model, Threads, VectorRecords};

/// Both committed fixture files (native_text.json: tfp-text-v1 cases; native_text_cjk.json: the CJK cases), as one
/// document.
fn fixture() -> J {
    let mut doc = J::Null;
    for f in ["native_text.json", "native_text_cjk.json"] {
        let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).parent().unwrap().join("quant/fixtures").join(f);
        let t = std::fs::read_to_string(&p).unwrap_or_else(|_| panic!("{} missing (a committed fixture)", p.display()));
        let d: J = serde_json::from_str(&t).unwrap();
        assert_eq!(d["format"], "tfp-native-text-fixture-v1");
        if doc.is_null() {
            doc = d;
        } else {
            let more = d["cases"].as_array().unwrap().clone();
            doc["cases"].as_array_mut().unwrap().extend(more);
        }
    }
    doc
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

fn max_abs(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len(), "length mismatch");
    a.iter().zip(b).map(|(x, y)| { assert!(x.is_finite() && y.is_finite()); (x - y).abs() }).fold(0.0, f64::max)
}

fn json_rows(c: &J) -> VectorRecords {
    let header: Vec<String> = ["x", "z", "desc"].iter().map(|s| s.to_string()).collect();
    let rows = c["rows"].as_array().unwrap().iter()
        .map(|r| header.iter().map(|h| r[h.as_str()].clone()).collect()).collect();
    VectorRecords { header, rows }
}

fn reader_columns(m: &Model, rows: &dyn RowSource) -> Vec<(String, Vec<f64>)> {
    let nt = m.native.as_ref().expect("the file has a native text section");
    let nr = NativeRows::new(nt, rows, 0, rows.n_rows()).unwrap();
    let w = rows.header().len();
    nt.output_names().into_iter().enumerate().map(|(j, name)| {
        let v = (0..rows.n_rows()).map(|r| match nr.cell(r, w + j) { Cell::Num(x) => x, _ => panic!("not a number") }).collect();
        (name, v)
    }).collect()
}

#[test]
fn reader_columns_bit_for_bit() {
    let fx = fixture();
    for c in fx["cases"].as_array().unwrap() {
        for kind in ["f32", "int8"] {
            let m = Model::from_bytes(&unhex(c[format!("{kind}_hex").as_str()].as_str().unwrap()), Mode::F32).unwrap();
            let want = &c["expected"][kind]["reader"];
            let js = json_rows(c);
            let cs = csv::records(c["csv"].as_str().unwrap());
            for (rows, what) in [(&js as &dyn RowSource, "json"), (&cs as &dyn RowSource, "csv")] {
                for (name, got) in reader_columns(&m, rows) {
                    let w = flat(&want[name.as_str()]);
                    assert_eq!(got.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), w.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                               "{} {kind} {what} {name}", c["name"]);
                }
            }
        }
    }
}

#[test]
fn answers_match_numpy() {
    let fx = fixture();
    for c in fx["cases"].as_array().unwrap() {
        for (kind, mode) in [("f32", Mode::F32), ("int8", Mode::Int8Unpacked)] {
            let m = Model::from_bytes(&unhex(c[format!("{kind}_hex").as_str()].as_str().unwrap()), mode).unwrap();
            let e = &c["expected"][kind];
            let js = json_rows(c);
            let cs = csv::records(c["csv"].as_str().unwrap());
            for (rows, what) in [(&js as &dyn RowSource, "json"), (&cs as &dyn RowSource, "csv")] {
                for threads in [Threads::One, Threads::All] {
                    let o = m.predict(rows, threads).unwrap();
                    let dz = max_abs(&o.logits.iter().map(|&x| x as f64).collect::<Vec<_>>(), &flat(&e["logits"]));
                    assert!(dz <= 1e-5, "{} {kind} {what}: logits differ by {dz}", c["name"]);
                    if e.get("probabilities").is_some() {
                        let d = max_abs(&o.probabilities.iter().map(|&x| x as f64).collect::<Vec<_>>(), &flat(&e["probabilities"]));
                        assert!(d <= 1e-5, "{} {kind} {what}: probabilities differ by {d}", c["name"]);
                    } else {
                        let d = max_abs(&o.mean, &flat(&e["mean"]));
                        assert!(d <= 1e-5 * flat(&e["mean"]).iter().fold(1.0, |a: f64, b| a.max(b.abs())), "{} {kind} {what}: mean differs by {d}", c["name"]);
                    }
                }
            }
        }
    }
}

#[test]
fn text_moves_the_answer_and_columns_lists_the_text() {
    let fx = fixture();
    let c = &fx["cases"][0];
    let m = Model::from_bytes(&unhex(c["f32_hex"].as_str().unwrap()), Mode::F32).unwrap();
    assert!(m.columns().contains(&"desc".to_string()));
    assert!(!m.columns().iter().any(|n| n.contains("__nt_")));
    let js = json_rows(c);
    let mut blank = js.clone();
    for r in &mut blank.rows { r[2] = J::Null; }
    let a = m.predict(&js, Threads::One).unwrap();
    let b = m.predict(&blank, Threads::One).unwrap();
    assert_ne!(a.logits, b.logits);
}

#[test]
fn damaged_sections_are_refused() {
    let fx = fixture();
    let c = &fx["cases"][0];
    let bytes = unhex(c["f32_hex"].as_str().unwrap());
    let f = tfp_rt::format::parse(&bytes, true).unwrap();
    let man = f.manifest.clone();
    let mut bad = vec![];
    let mut m1 = man.clone();
    m1["native_text"]["spec"] = J::from("tfp-native-text-v0");
    bad.push(m1);
    let mut m2 = man.clone();
    m2["native_text"]["readers"][0]["buckets"] = J::from(4095);
    bad.push(m2);
    let mut m3 = man.clone();
    m3["native_text"]["readers"][0]["outputs"][0] = J::from("other");
    bad.push(m3);
    let mut m4 = man.clone();
    m4.as_object_mut().unwrap().remove("native_text");
    bad.push(m4);
    for m in bad {
        assert!(tfp_rt::native_text::Native::from_model(&m, &f.arrays.iter()
            .filter(|(k, _)| tfp_rt::native_text::is_native_array(k)).map(|(k, v)| (k.clone(), v.clone())).collect()).is_err());
    }
}

/// tfp-text-v2 (tool 0.11.12): every Chinese / Japanese character a word on its own. The bucket lists at 4,096
/// buckets are the reference tfp-text-v2 V2_BUCKETS_4096 vectors.
#[test]
fn text_v2_bucket_lists() {
    use tfp_rt::text_v1::{read_buckets_with, Reader};
    let want: &[(&str, &[u32])] = &[
        ("中文", &[1000, 2019, 2140, 3332, 3621]),
        ("这个手机很好用", &[39, 376, 449, 487, 714, 774, 781, 1572, 1589, 1804, 1971, 1971, 2062, 2224, 2369, 3300, 3396,
                            3698, 3796, 3989]),
        ("東京タワーに行きました。", &[160, 292, 496, 560, 627, 688, 912, 970, 975, 1104, 1364, 1368, 1842, 1843, 1878,
                                     1881, 2067, 2194, 2224, 2240, 2465, 2480, 2500, 2549, 2603, 3115, 3405, 3780, 3902,
                                     3928, 3930, 4068]),
        ("iPhone手机OK", &[316, 487, 643, 703, 774, 1039, 1303, 1449, 1589, 1896, 2276, 2369, 2383, 2430, 2540, 2554,
                           2584, 2670, 2900, 3172, 3234, 3322, 3344, 3397, 3507, 3796, 3865]),
        ("ＡＢＣ漢字ｶﾀｶﾅ", &[349, 481, 481, 862, 877, 1692, 1893, 1973, 2020, 2173, 2319, 2736, 2744, 2780, 2878, 3087,
                            3337, 3347, 3417, 3417, 3462, 3830, 3896, 3957, 3957]),
        ("人々は𠀀𪚥と豈", &[80, 147, 432, 448, 1360, 1466, 1846, 1895, 2090, 2102, 2270, 2355, 2619, 3532, 3550, 3595,
                            3630, 3733, 3900, 3925]),
        ("ㇰㇱ ﾞ", &[384, 400, 861, 1278, 1451, 2325, 2874, 3358]),
        ("Hello, World", &[113, 506, 656, 673, 681, 1005, 1213, 1339, 1367, 1426, 1549, 1900, 2043, 2248, 2278, 2834,
                           2834, 2934, 2988, 3031, 3112, 3113, 3511, 3543, 3683, 3788, 3842]),
    ];
    let flat = |c: Vec<(u32, u32)>| c.into_iter().flat_map(|(b, n)| std::iter::repeat(b).take(n as usize)).collect::<Vec<_>>();
    for (t, w) in want {
        assert_eq!(flat(read_buckets_with(Some(t), 4096, Reader::V2).0), w.to_vec(), "{t}");
    }
    assert_eq!(flat(read_buckets_with(Some("中文"), 4096, Reader::V1).0), vec![967, 1573, 2861, 3730]);
    // without a CJK character v1 and v2 agree (Latin, Greek, Hangul, emoji, fullwidth Latin, CJK punctuation, the
    // code points just outside the ranges)
    for t in ["Hello, World", "Σοφία café 🙂", "한국어 텍스트는 그대로", "ＡＢＣ　ｄｅｆ、。", "\u{3004}\u{3006}\u{31ef}\u{4dc0}\u{ff65}\u{ffa0}\u{2ebf0}\u{30000}",
              &("Ω".repeat(1500) + " " + &"ß".repeat(900))] {
        assert_eq!(read_buckets_with(Some(t), 4096, Reader::V1), read_buckets_with(Some(t), 4096, Reader::V2), "{t}");
    }
    assert_eq!(Reader::from_name("tfp-text-v1"), Some(Reader::V1));
    assert_eq!(Reader::from_name("tfp-text-v2"), Some(Reader::V2));
    assert_eq!(Reader::from_name("tfp-text-v3"), None);
}

/// A file names its reader: tfp-text-v1 and tfp-text-v2 load (and read differently on CJK text), any other is refused.
#[test]
fn section_reader_names() {
    let fx = fixture();
    let c = fx["cases"].as_array().unwrap().iter().find(|c| c["name"] == "nt_cjk_binary_score").expect("a v2 case");
    let f = tfp_rt::format::parse(&unhex(c["f32_hex"].as_str().unwrap()), true).unwrap();
    let arrays: std::collections::BTreeMap<_, _> = f.arrays.iter()
        .filter(|(k, _)| tfp_rt::native_text::is_native_array(k)).map(|(k, v)| (k.clone(), v.clone())).collect();
    assert_eq!(f.manifest["native_text"]["reader"], "tfp-text-v2");
    let mut scores = vec![];
    for reader in ["tfp-text-v1", "tfp-text-v2"] {
        let mut m = f.manifest.clone();
        m["native_text"]["reader"] = J::from(reader);
        let nt = tfp_rt::native_text::Native::from_model(&m, &arrays).unwrap().unwrap();
        let mut out = vec![0f64; nt.readers[0].outputs.len()];
        nt.readers[0].compute(Cell::Str("这个手机很好用，物流也很快！"), &mut out);
        scores.push(out[0]);
    }
    assert_ne!(scores[0], scores[1]);
    for bad in [J::from("tfp-text-v3"), J::from("tfp-text-v0"), J::from(""), J::Null, J::from(2)] {
        let mut m = f.manifest.clone();
        m["native_text"]["reader"] = bad;
        assert!(tfp_rt::native_text::Native::from_model(&m, &arrays).is_err());
    }
}
