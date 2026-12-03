use serde_json::{json, Value as J};
use tfp_rt::{Mode, Model, Point};
fn fixture(name: &str) -> Vec<u8> {
    let doc: J = serde_json::from_str(include_str!("../../quant/fixtures/mini.json")).unwrap();
    let case = doc["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"].as_str().unwrap().contains(name))
        .unwrap();
    case["f32_hex"]
        .as_str()
        .unwrap()
        .as_bytes()
        .chunks(2)
        .map(|b| u8::from_str_radix(std::str::from_utf8(b).unwrap(), 16).unwrap())
        .collect()
}
fn crc(data: &[u8]) -> u32 {
    let mut c = !0u32;
    for &b in data {
        c ^= b as u32;
        for _ in 0..8 {
            c = if c & 1 != 0 {
                (c >> 1) ^ 0xedb88320
            } else {
                c >> 1
            };
        }
    }
    !c
}
fn alter(bytes: Vec<u8>, f: impl FnOnce(&mut J, &mut Vec<u8>)) -> Vec<u8> {
    let hlen = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
    let doff = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
    let mut h: J = serde_json::from_slice(&bytes[16..16 + hlen]).unwrap();
    let mut data = bytes[doff..].to_vec();
    f(&mut h, &mut data);
    h["data_crc32"] = json!(crc(&data));
    let hj = serde_json::to_vec(&h).unwrap();
    let off = (16 + hj.len()).div_ceil(64) * 64;
    let mut b = b"TFPB".to_vec();
    b.extend(1u32.to_le_bytes());
    b.extend((hj.len() as u32).to_le_bytes());
    b.extend((off as u32).to_le_bytes());
    b.extend(hj);
    b.resize(off, 0);
    b.extend(data);
    b
}
fn rejected(bytes: &[u8]) {
    for mode in [Mode::F32, Mode::Int8Unpacked, Mode::Int8Computed, Mode::Int8Resident] {
        let result = std::panic::catch_unwind(|| Model::from_bytes(bytes, mode));
        assert!(result.is_ok(), "loader panicked");
        assert!(result.unwrap().is_err(), "accepted malformed model");
    }
}
fn set_i32(h: &J, data: &mut [u8], name: &str, n: i32) {
    let off = h["arrays"][name]["offset"].as_u64().unwrap() as usize;
    data[off..off + 4].copy_from_slice(&n.to_le_bytes());
}
#[test]
fn invalid_structure_returns_errors_with_valid_crc() {
    for name in [
        "spline",
        "knots",
        "counts",
        "head.weight",
        "head.bias",
        "table",
        "category_sizes",
        "offsets",
        "categories",
    ] {
        rejected(&alter(fixture("binary"), |h, _| {
            let n: u64 = h["arrays"][name]["shape"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap())
                .product();
            h["arrays"][name]["shape"] = json!([n, 1, 1, 1]);
        }));
    }
    for (name, value) in [
        ("counts", 0),
        ("counts", 17),
        ("counts", -1),
        ("category_sizes", -1),
        ("category_sizes", 99),
        ("offsets", -1),
        ("offsets", i32::MAX),
    ] {
        rejected(&alter(fixture("binary"), |h, d| set_i32(h, d, name, value)));
    }
    for value in [
        json!([u64::MAX, u64::MAX]),
        json!([65536, 65536]),
        json!([0, 16, 4]),
    ] {
        rejected(&alter(fixture("binary"), |h, _| {
            h["arrays"]["spline"]["shape"] = value
        }));
    }
    for field in ["offset", "nbytes"] {
        rejected(&alter(fixture("binary"), |h, _| {
            h["arrays"]["head.weight"][field] = json!(u64::MAX)
        }));
    }
    rejected(&alter(fixture("binary"), |h, _| {
        h["manifest"]["student"]["depth"] = json!(u64::MAX)
    }));
    rejected(&alter(fixture("binary"), |h, _| {
        h["manifest"]["student"]["continuous"][0] = json!(u64::MAX)
    }));
    rejected(&alter(fixture("binary"), |h, _| {
        h["manifest"]["student"]["continuous"][0] = json!(1)
    }));
    rejected(&alter(fixture("binary"), |h, d| {
        let off = h["arrays"]["head.weight"]["offset"].as_u64().unwrap() as usize;
        d[off..off + 4].copy_from_slice(&f32::NAN.to_le_bytes());
    }));
    rejected(&alter(fixture("binary"), |h, _| {
        h["manifest"]["impute"]["median"] = json!([])
    }));
    rejected(&alter(fixture("binary"), |h, _| {
        h["manifest"]["temperature"] = json!(1e300)
    }));
}
#[test]
fn truncated_and_corrupt_files_return_errors() {
    let b = fixture("binary");
    for n in (0..b.len()).step_by(53) {
        rejected(&b[..n]);
    }
    let mut corrupt = b.clone();
    let n = corrupt.len();
    corrupt[n - 1] ^= 1;
    rejected(&corrupt);
}
#[test]
fn unavailable_quantiles_are_empty_and_median_is_an_error() {
    let b = alter(fixture("regression"), |h, _| {
        h["manifest"]["quantiles_trained"] = json!(false)
    });
    let m = Model::from_bytes(&b, Mode::F32).unwrap();
    let mut z = vec![0f32; 10];
    z[1..].fill(5.0);
    let out = m.answer(z.clone(), Some(Point::Mean)).unwrap();
    assert!(!out.quantiles_available);
    assert!(out.q9.is_empty() && out.median.is_empty());
    assert_eq!(out.prediction, out.mean);
    assert!(m.answer(z, Some(Point::Median)).is_err());
    rejected(&alter(b, |h, _| h["manifest"]["point"] = json!("median")));
    let legacy = alter(fixture("regression"), |h, _| {
        h["manifest"]
            .as_object_mut()
            .unwrap()
            .remove("quantiles_trained");
    });
    assert!(
        Model::from_bytes(&legacy, Mode::F32)
            .unwrap()
            .quantiles_trained
    );
}
#[test]
fn answer_rejects_bad_rows_and_nonfinite_outputs() {
    let m = Model::from_bytes(&fixture("regression"), Mode::F32).unwrap();
    assert!(m.answer(vec![0.0; 9], None).is_err());
    assert!(m.answer(vec![f32::NAN; 10], None).is_err());
    assert!(m.answer(vec![f32::MAX; 10], None).is_err());
}
#[test]
fn cli_quotes_class_headers_and_labels() {
    for special in ["no,thanks", "say \"yes\"", "a\rb", "a\nb", "東京"] {
        let b = alter(fixture("binary"), |h, _| {
            h["manifest"]["classes"] = json!([special, format!("{special}2")])
        });
        let td = std::env::temp_dir().join(format!("tfp-csv-{}", std::process::id()));
        std::fs::create_dir_all(&td).unwrap();
        std::fs::write(td.join("m.tfpb"), b).unwrap();
        std::fs::write(td.join("rows.csv"), "amount\n1\n").unwrap();
        let o = std::process::Command::new(env!("CARGO_BIN_EXE_tfp"))
            .arg(td.join("m.tfpb"))
            .arg(td.join("rows.csv"))
            .output()
            .unwrap();
        assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
        let rows = tfp_rt::csv::parse(&String::from_utf8(o.stdout).unwrap());
        assert_eq!(rows.len(), 2);
        assert_eq!(
            rows[0],
            vec![
                "label".to_string(),
                format!("p_{special}"),
                format!("p_{special}2")
            ]
        );
        assert_eq!(rows[1].len(), 3);
        assert!(rows[1][0] == special || rows[1][0] == format!("{special}2"));
        std::fs::remove_dir_all(td).unwrap();
    }
}

#[test]
fn extreme_int8_scale_is_rejected_before_packing() {
    let doc:J=serde_json::from_str(include_str!("../../quant/fixtures/mini.json")).unwrap();
    let s=doc["cases"][0]["int8_hex"].as_str().unwrap();
    let bytes=s.as_bytes().chunks(2).map(|b|u8::from_str_radix(std::str::from_utf8(b).unwrap(),16).unwrap()).collect();
    rejected(&alter(bytes,|h,data| {
        let off=h["arrays"]["head.weight"]["scale"]["offset"].as_u64().unwrap() as usize;
        data[off..off+4].copy_from_slice(&f32::MAX.to_le_bytes());
    }));
}
